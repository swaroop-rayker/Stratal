# pyright: basic, reportMissingImports=false
# PyTorch exists only in the worker images, so this module is checked in basic mode
# (DECISIONS.md, "untyped libraries behind one module each").
"""Compile a v2 graph spec to a multi-input, multi-output PyTorch module (ADR-0029 rule 17).

Validated first with the same pure-Python code ``api`` uses (:func:`validate_graph_v2`).
Supports named input/output ports, route/merge layers, repeated blocks (own or shared
weights), weight sharing (``share_weights_with``), freezing (``freeze``), custom init,
dead-tensor freeing in ``forward()``, and MoE auxiliary loss collection.
"""

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from stratal.build import compile as compile_v1
from stratal.build import compile_layers_v2
from stratal.build import layers as L1
from stratal.build.library import core as C
from stratal.build.library import routes as R
from stratal.build.library.base import normalise_axis
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import (
    BlockCall,
    BlockDef,
    EdgeV2,
    GraphSpecV2,
    InitKind,
    InputSpec,
    NodeV2,
    OutputSpec,
    _substitute_params,
    canonical_v2,
    validate_graph_v2,
)
from stratal.core.errors import ValidationFailed

# ---------------------------------------------------------------------------- v2 runtime modules


class _Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _StopGradient(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.detach()


class _MultiInput(nn.Module):
    """Marker base for modules whose ``forward`` takes ``dict[str, list[Tensor]]``."""


class _AddV2(_MultiInput):
    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        tensors = _flat_merge(inputs)
        out = tensors[0]
        for t in tensors[1:]:
            out = out + t
        return out


class _MultiplyV2(_MultiInput):
    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        tensors = _flat_merge(inputs)
        out = tensors[0]
        for t in tensors[1:]:
            out = out * t
        return out


class _ConcatV2(_MultiInput):
    def __init__(self, sample_dim: int) -> None:
        super().__init__()
        self.dim = sample_dim + 1  # shift past batch axis

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        return torch.cat(_flat_merge(inputs), dim=self.dim)


class _StackV2(_MultiInput):
    def __init__(self, sample_dim: int) -> None:
        super().__init__()
        self.dim = sample_dim + 1

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        return torch.stack(_flat_merge(inputs), dim=self.dim)


class _SwitchV2(_MultiInput):
    def __init__(self, active_branch: int) -> None:
        super().__init__()
        self.active_branch = active_branch

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        return _flat_merge(inputs)[self.active_branch]


class _WeightedSumV2(_MultiInput):
    def __init__(self, count: int, learnable: bool) -> None:
        super().__init__()
        self.count = count
        if learnable:
            self.weights = nn.Parameter(torch.zeros(count))
        else:
            self.register_parameter("weights", None)

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        tensors = _flat_merge(inputs)
        if self.weights is None:
            return sum(tensors) / len(tensors)
        w = torch.softmax(self.weights, dim=0)
        out = w[0] * tensors[0]
        for i in range(1, len(tensors)):
            out = out + w[i] * tensors[i]
        return out


class _GateV2(nn.Module):
    def __init__(self, mode: str, width: int, init_value: float, fixed_weight: float) -> None:
        super().__init__()
        self.mode = mode
        self.fixed_weight = fixed_weight
        if mode == "tanh_alpha":
            self.alpha = nn.Parameter(torch.tensor(float(init_value)))
        elif mode == "sigmoid_input":
            self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "tanh_alpha":
            return torch.tanh(self.alpha) * x
        if self.mode == "sigmoid_input":
            return torch.sigmoid(self.proj(x)) * x
        return self.fixed_weight * x


class _CrossAttentionV2(_MultiInput):
    """Multi-head cross-attention supporting GQA, different kv_width and optional pre-norm."""

    def __init__(
        self,
        dq: int,
        dkv: int,
        num_heads: int,
        kv_heads: int,
        norm: str,
        bias: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = dq // num_heads
        self.dropout = dropout
        self.norm_kind = norm
        if norm == "pre_layer":
            self.q_norm: nn.Module | None = nn.LayerNorm(dq)
            self.kv_norm: nn.Module | None = nn.LayerNorm(dkv)
        elif norm == "pre_rms":
            self.q_norm = _SimpleRMSNorm(dq)
            self.kv_norm = _SimpleRMSNorm(dkv)
        else:
            self.q_norm = None
            self.kv_norm = None
        kv_dim = kv_heads * self.head_dim
        self.q_proj = nn.Linear(dq, dq, bias=bias)
        self.k_proj = nn.Linear(dkv, kv_dim, bias=bias)
        self.v_proj = nn.Linear(dkv, kv_dim, bias=bias)
        self.o_proj = nn.Linear(dq, dq, bias=bias)

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        q_in = inputs["q"][0]
        kv_in = inputs["kv"][0]
        if self.q_norm is not None and self.kv_norm is not None:
            q_in = self.q_norm(q_in)
            kv_in = self.kv_norm(kv_in)
        bsz, lq, dq = q_in.shape
        lkv = kv_in.shape[1]
        q = self.q_proj(q_in).reshape(bsz, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(bsz, lkv, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(bsz, lkv, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.num_heads:
            repeat = self.num_heads // self.kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        if self.training and self.dropout > 0:
            weights = nn.functional.dropout(weights, p=self.dropout)
        mixed = (weights @ v).transpose(1, 2).reshape(bsz, lq, dq)
        return self.o_proj(mixed)


class _SimpleRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _Patchify(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, patch_size: int, bias: bool) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, out_channels, kernel_size=patch_size, stride=patch_size, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _LearnedPositions(nn.Module):
    def __init__(self, length: int, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, length, dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.weight[:, : x.shape[1], :]


class _PoolTokens(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self._eos_indices: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "mean":
            return x.mean(dim=1)
        if self.mode == "cls":
            return x[:, 0, :]
        if self.mode == "last":
            if self._eos_indices is not None and self._eos_indices.shape[0] == x.shape[0]:
                idx = self._eos_indices.to(x.device).clamp(0, x.shape[1] - 1)
                return x[torch.arange(x.shape[0], device=x.device), idx, :]
            return x[:, -1, :]
        return x.max(dim=1).values


class _ContrastiveHead(_MultiInput):
    """Returns symmetric (B, B) similarity logits scaled by clamped exp(logit_scale)."""

    def __init__(self, init_temperature: float, learnable: bool) -> None:
        super().__init__()
        init_val = math.log(1.0 / init_temperature)
        if learnable:
            self.logit_scale = nn.Parameter(torch.tensor(init_val))
        else:
            self.register_buffer("logit_scale", torch.tensor(init_val))
        self.last_image_embeds: torch.Tensor | None = None
        self.last_text_embeds: torch.Tensor | None = None

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        img = nn.functional.normalize(inputs["image"][0].float(), dim=-1)
        txt = nn.functional.normalize(inputs["text"][0].float(), dim=-1)
        self.last_image_embeds = img
        self.last_text_embeds = txt
        max_ls = math.log(100.0)
        scale = self.logit_scale.float().clamp(min=-max_ls, max=max_ls).exp()
        return scale * (img @ txt.T)


class _SplitV2(nn.Module):
    """Multi-output module returning ``{"out_0": ..., "out_1": ...}``."""

    multi_output = True

    def __init__(self, sizes: list[int], sample_axis: int) -> None:
        super().__init__()
        self.sizes = sizes
        self.dim = sample_axis + 1

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pieces = torch.split(x, self.sizes, dim=self.dim)
        return {f"out_{i}": p for i, p in enumerate(pieces)}


class _RepeatedBlock(nn.Module):
    """Runs a compiled sub-graph ``repeat`` times with own or shared weights (BUILD-2.7)."""

    def __init__(
        self,
        sub_spec: GraphSpecV2,
        input_shapes: Mapping[str, Shape],
        *,
        repeat: int,
        share_across_repeats: bool,
        in_names: list[str],
        out_names: list[str],
    ) -> None:
        super().__init__()
        self.repeat = repeat
        self.share_across_repeats = share_across_repeats
        self.in_names = in_names
        self.out_names = out_names
        self.last_aux_loss: torch.Tensor | None = None
        if share_across_repeats:
            self.shared = GraphModuleV2(sub_spec, input_shapes)
            self.copies = nn.ModuleList()
        else:
            self.shared = None
            self.copies = nn.ModuleList(
                [GraphModuleV2(sub_spec, input_shapes) for _ in range(repeat)]
            )

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
        current: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(self.in_names):
            if name in inputs:
                current[name] = inputs[name][0]
            elif idx == 0 and "in" in inputs:
                current[name] = inputs["in"][0]
        last_out: dict[str, torch.Tensor] = {}
        aux_losses: list[torch.Tensor] = []
        for i in range(self.repeat):
            mod = self.shared if self.shared is not None else self.copies[i]
            assert mod is not None
            last_out = mod(current)
            aux = getattr(mod, "last_aux_loss", None)
            if isinstance(aux, torch.Tensor):
                aux_losses.append(aux)
            # Feed outputs back into matching inputs for the next repeat
            for in_name, out_name in zip(self.in_names, self.out_names, strict=False):
                if out_name in last_out:
                    current[in_name] = last_out[out_name]
        self.last_aux_loss = sum(aux_losses) if aux_losses else None
        if len(last_out) == 1 and "out" not in last_out:
            last_out["out"] = next(iter(last_out.values()))
        return last_out


def _flat_merge(inputs: dict[str, list[torch.Tensor]]) -> list[torch.Tensor]:
    ordered: list[torch.Tensor] = []
    for key in sorted(inputs, key=lambda k: (k == "in", k)):
        ordered.extend(inputs[key])
    return ordered


def _apply_init(module: nn.Module, kind: InitKind) -> None:
    if kind == "default":
        return
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in name or p.ndim < 2:
            if kind == "zeros":
                nn.init.zeros_(p)
            continue
        if kind == "xavier_uniform":
            nn.init.xavier_uniform_(p)
        elif kind == "xavier_normal":
            nn.init.xavier_normal_(p)
        elif kind == "kaiming_normal":
            nn.init.kaiming_normal_(p, nonlinearity="relu")
        elif kind == "normal_002":
            nn.init.normal_(p, std=0.02)
        elif kind == "zeros":
            nn.init.zeros_(p)


def _apply_weight_share(module: nn.Module, target: nn.Module) -> None:
    if isinstance(module, nn.Linear) and isinstance(target, nn.Embedding | nn.Linear):
        module.weight = target.weight
        return
    for name, param in list(module.named_parameters(recurse=False)):
        tgt_param: Any = getattr(target, name, None)
        if (
            tgt_param is not None
            and isinstance(tgt_param, nn.Parameter)
            and tgt_param.shape == param.shape
        ):
            setattr(module, name, tgt_param)


def _build_layer_v2(layer: Any, inputs: dict[str, list[Shape]]) -> nn.Module:
    # Routes & merges
    if isinstance(layer, R.Branch | R.Skip):
        return _Identity()
    if isinstance(layer, R.StopGradient):
        return _StopGradient()
    if isinstance(layer, R.AddV2):
        return _AddV2()
    if isinstance(layer, R.Multiply):
        return _MultiplyV2()
    if isinstance(layer, R.ConcatV2):
        first = _first_shape(inputs)
        return _ConcatV2(normalise_axis(layer.axis, first.rank, "Concat"))
    if isinstance(layer, R.Stack):
        first = _first_shape(inputs)
        return _StackV2(normalise_axis(layer.axis, first.rank + 1, "Stack"))
    if isinstance(layer, R.Switch):
        return _SwitchV2(layer.active_branch)
    if isinstance(layer, R.WeightedSum):
        count = sum(len(v) for v in inputs.values())
        return _WeightedSumV2(count, layer.learnable)
    if isinstance(layer, R.Gate):
        shape = inputs["in"][0]
        return _GateV2(layer.mode, shape.dims[-1], layer.init_value, layer.fixed_weight)

    # Part 1 core v2 layers
    if isinstance(layer, C.CrossAttentionV2):
        q, kv = inputs["q"][0], inputs["kv"][0]
        kvh = layer.kv_heads if layer.kv_heads is not None else layer.num_heads
        return _CrossAttentionV2(
            q.dims[1], kv.dims[1], layer.num_heads, kvh, layer.norm, layer.bias, layer.dropout
        )
    if isinstance(layer, C.Patchify):
        img = inputs["in"][0]
        return _Patchify(img.dims[0], layer.out_channels, layer.patch_size, layer.bias)
    if isinstance(layer, C.LearnedPositions):
        seq = inputs["in"][0]
        return _LearnedPositions(layer.max_len or seq.dims[0], seq.dims[1])
    if isinstance(layer, C.PoolTokens):
        return _PoolTokens(layer.mode)
    if isinstance(layer, C.ContrastiveHead):
        return _ContrastiveHead(layer.init_temperature, layer.learnable)
    if isinstance(layer, C.TiedLinear):
        shape = inputs["in"][0]
        return nn.Linear(shape.dims[-1], layer.out_features, bias=layer.bias)
    if isinstance(layer, C.Split):
        shape = inputs["in"][0]
        return _SplitV2(list(layer.sizes), normalise_axis(layer.axis, shape.rank, "Split"))

    extended = compile_layers_v2.build_extended_layer(layer, inputs)
    if extended is not None:
        return extended

    # Adapted v1 layers -> reuse compile_v1.build_layer directly!
    from pydantic import TypeAdapter

    v1_layer = TypeAdapter(L1.Layer).validate_python(layer.model_dump())
    return compile_v1.build_layer(v1_layer, [inputs["in"][0]])


def _first_shape(inputs: dict[str, list[Shape]]) -> Shape:
    for key in sorted(inputs, key=lambda k: (k == "in", k)):
        if inputs[key]:
            return inputs[key][0]
    raise ValueError("no input shapes")


def _build_block_node(
    block_def: BlockDef,
    call: BlockCall,
    port_inputs: dict[str, list[Shape]],
    all_blocks: Mapping[str, BlockDef],
) -> _RepeatedBlock:
    from stratal.build.library import parse_layer_v2

    bindings = {p.name: p.default for p in block_def.params}
    bindings.update(call.args)
    sub_inputs: dict[str, Shape] = {}
    for idx, inp_name in enumerate(block_def.inputs):
        if port_inputs.get(inp_name):
            sub_inputs[inp_name] = port_inputs[inp_name][0]
        elif idx == 0 and port_inputs.get("in"):
            sub_inputs[inp_name] = port_inputs["in"][0]

    resolved_nodes: list[NodeV2] = []
    for n in block_def.nodes:
        if n.layer is not None:
            raw_layer = dict(n.layer) if isinstance(n.layer, dict) else n.layer.model_dump()
            raw = _substitute_params(raw_layer, bindings)
            resolved_nodes.append(NodeV2(id=n.id, layer=parse_layer_v2(raw), advanced=n.advanced))
        elif n.block is not None:
            raw_args = _substitute_params(n.block.args, bindings)
            resolved_nodes.append(
                NodeV2(
                    id=n.id,
                    block=n.block.model_copy(update={"args": raw_args}),
                    advanced=n.advanced,
                )
            )

    block_out_names = set(block_def.outputs)
    inner_edges: list[EdgeV2] = []
    out_specs: dict[str, OutputSpec] = {}
    for name, (src, port) in block_def.output_sources.items():
        out_specs[name] = OutputSpec(source=src, source_port=port)
    for e in block_def.edges:
        if e.dst in block_out_names:
            out_specs[e.dst] = OutputSpec(source=e.src, source_port=e.src_port)
        else:
            inner_edges.append(e)

    sub_spec = GraphSpecV2(
        label=call.name,
        inputs={k: InputSpec(kind=v.kind) for k, v in sub_inputs.items()},
        blocks=dict(all_blocks),
        nodes=resolved_nodes,
        edges=inner_edges,
        outputs=out_specs,
    )
    return _RepeatedBlock(
        sub_spec,
        sub_inputs,
        repeat=call.repeat,
        share_across_repeats=call.share_across_repeats,
        in_names=list(block_def.inputs),
        out_names=list(block_def.outputs),
    )


class GraphModuleV2(nn.Module):
    """Multi-input, multi-output compiled v2 graph (ADR-0029 rule 17)."""

    def __init__(self, spec: GraphSpecV2, input_shapes: Mapping[str, Shape]) -> None:
        super().__init__()
        form = canonical_v2(spec)
        report = validate_graph_v2(form, input_shapes=input_shapes)
        if not report.valid:
            raise ValidationFailed(
                "The model spec has problems: " + "; ".join(p.message for p in report.problems),
                suggested_action="Fix them on SCR-08 (or POST /model-specs/validate) first.",
            )

        port_shapes: dict[tuple[str, str], Shape] = {(k, "out"): v for k, v in input_shapes.items()}
        for rep in report.nodes:
            for p_name, s_json in rep.shapes.items():
                port_shapes[(rep.id, p_name)] = Shape.from_json(s_json)

        incoming: dict[str, list[EdgeV2]] = defaultdict(list)
        for e in form.edges:
            incoming[e.dst].append(e)

        self.input_names: tuple[str, ...] = tuple(input_shapes)
        self.order: list[str] = [n.id for n in form.nodes]
        self.in_edges: dict[str, list[EdgeV2]] = {nid: incoming.get(nid, []) for nid in self.order}
        self.output_map: dict[str, tuple[str, str]] = {
            name: (o.source, o.source_port) for name, o in form.outputs.items()
        }
        self.last_aux_loss: torch.Tensor | None = None

        modules: dict[str, nn.Module] = {}
        for node in form.nodes:
            node_in_shapes: dict[str, list[Shape]] = defaultdict(list)
            for e in self.in_edges[node.id]:
                node_in_shapes[e.dst_port].append(port_shapes[(e.src, e.src_port)])
            if node.layer is not None:
                mod = _build_layer_v2(node.layer, dict(node_in_shapes))
            else:
                assert node.block is not None
                mod = _build_block_node(
                    form.blocks[node.block.name],
                    node.block,
                    dict(node_in_shapes),
                    form.blocks,
                )
            _apply_init(mod, node.advanced.init)
            modules[node.id] = mod

        self.nodes = nn.ModuleDict(modules)

        # Apply weight sharing and freezing after all modules exist
        for node in form.nodes:
            mod = self.nodes[node.id]
            if node.advanced.share_weights_with is not None:
                _apply_weight_share(mod, self.nodes[node.advanced.share_weights_with])
            if node.advanced.freeze:
                for p in mod.parameters():
                    p.requires_grad_(False)

        # Free intermediate tensors after their last reader has run
        output_keys = set(self.output_map.values())
        last_use: dict[tuple[str, str], int] = {}
        for index, nid in enumerate(self.order):
            for e in self.in_edges[nid]:
                last_use[(e.src, e.src_port)] = index
        self.free_after: list[list[tuple[str, str]]] = [[] for _ in self.order]
        for key, index in last_use.items():
            if key not in output_keys:
                self.free_after[index].append(key)

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        eos_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if eos_indices is not None and "tpool" in self.nodes:
            tpool = self.nodes["tpool"]
            if isinstance(tpool, _PoolTokens):
                tpool._eos_indices = eos_indices
        try:
            return self._forward_impl(inputs)
        finally:
            if eos_indices is not None and "tpool" in self.nodes:
                tpool = self.nodes["tpool"]
                if isinstance(tpool, _PoolTokens):
                    tpool._eos_indices = None

    def _forward_impl(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        values: dict[tuple[str, str], torch.Tensor] = {
            (name, "out"): tensor for name, tensor in inputs.items()
        }
        aux_losses: list[torch.Tensor] = []

        batch_size = next(iter(inputs.values())).shape[0]
        for index, nid in enumerate(self.order):
            mod = self.nodes[nid]
            port_tensors: dict[str, list[torch.Tensor]] = defaultdict(list)
            for e in self.in_edges[nid]:
                port_tensors[e.dst_port].append(values[(e.src, e.src_port)])

            if isinstance(mod, _MultiInput | _RepeatedBlock | compile_layers_v2._MultiInputBase):
                out = mod(dict(port_tensors))
            elif not port_tensors:
                out = mod(batch_size=batch_size)
            else:
                out = mod(port_tensors["in"][0])

            if isinstance(out, dict):
                for p_name, tensor in out.items():
                    values[(nid, p_name)] = tensor
            else:
                values[(nid, "out")] = out

            aux = getattr(mod, "last_aux_loss", None)
            if isinstance(aux, torch.Tensor):
                aux_losses.append(aux)

            for done in self.free_after[index]:
                values.pop(done, None)

        self.last_aux_loss = sum(aux_losses) if aux_losses else None
        return {name: values[key] for name, key in self.output_map.items()}


def compile_graph_v2(spec: GraphSpecV2, input_shapes: Mapping[str, Shape]) -> GraphModuleV2:
    return GraphModuleV2(spec, input_shapes)


def is_generative_spec(spec: GraphSpecV2) -> str | None:
    """Return ``'gan'``, ``'dit'``, or ``'unet'`` for generative v2 specs, else ``None``."""
    if spec.template is not None and spec.template.id in ("gan", "dit", "unet"):
        return spec.template.id
    if "generated" in spec.outputs and "score" in spec.outputs:
        return "gan"
    if "timestep" in spec.inputs and "noise" in spec.outputs:
        has_dit = any(
            n.layer is not None and getattr(n.layer, "type", None) == "dit_block"
            for n in spec.nodes
        ) or any("dit" in name.lower() for name in spec.blocks)
        return "dit" if has_dit else "unet"
    return None


class GanPairModule(nn.Module):
    """Wraps split Generator ``g`` and Discriminator ``d`` for unified weight persistence."""

    def __init__(self, g: GraphModuleV2, d: GraphModuleV2) -> None:
        super().__init__()
        self.g = g
        self.d = d

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        eos_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if eos_indices is not None and "tpool" in self.nodes:
            tpool = self.nodes["tpool"]
            if isinstance(tpool, _PoolTokens):
                tpool._eos_indices = eos_indices
        try:
            return self._forward_impl(inputs)
        finally:
            if eos_indices is not None and "tpool" in self.nodes:
                tpool = self.nodes["tpool"]
                if isinstance(tpool, _PoolTokens):
                    tpool._eos_indices = None

    def _forward_impl(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        gen = self.g(inputs)["generated"]
        d_in: dict[str, torch.Tensor] = {"image": gen}
        if "label" in inputs and "label" in self.d.input_names:
            d_in["label"] = inputs["label"]
        score = self.d(d_in)["score"]
        return {"generated": gen, "score": score}


def _ancestors(target: str, edges: list[EdgeV2]) -> set[str]:
    parents: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        parents[e.dst].append(e.src)
    seen: set[str] = {target}
    stack = [target]
    while stack:
        cur = stack.pop()
        for p in parents.get(cur, ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def compile_gan_pair(
    spec: GraphSpecV2, input_shapes: Mapping[str, Shape]
) -> tuple[GraphModuleV2, GraphModuleV2]:
    """Split a ``gan`` v2 graph into Generator and Discriminator sub-modules (ADR-0032 §2).

    Preserves exact M16 parameter counts and applies real ``spectral_norm`` on all
    Discriminator ``Conv2d`` layers when ``dnorm == 'spectral'``.
    """
    form = canonical_v2(spec)
    gen_out = form.outputs["generated"].source
    g_keep = _ancestors(gen_out, list(form.edges))
    g_node_ids = {n.id for n in form.nodes if n.id in g_keep}
    g_nodes = [n for n in form.nodes if n.id in g_node_ids]
    g_edges = [e for e in form.edges if e.dst in g_node_ids]
    g_inputs = {k: v for k, v in form.inputs.items() if k in g_keep}
    g_spec = GraphSpecV2(
        label=f"{form.label}_g",
        inputs=g_inputs,
        outputs={"generated": form.outputs["generated"]},
        blocks=form.blocks,
        nodes=g_nodes,
        edges=g_edges,
    )
    g_shapes = {k: input_shapes[k] for k in g_inputs}
    g_mod = GraphModuleV2(g_spec, g_shapes)

    # Infer generated image shape for D's image input
    g_report = validate_graph_v2(g_spec, input_shapes=g_shapes)
    gen_shape_json = next(r.shapes["out"] for r in g_report.nodes if r.id == gen_out)
    gen_shape = Shape.from_json(gen_shape_json)

    d_nodes = [n for n in form.nodes if n.id not in g_node_ids]
    d_node_ids = {n.id for n in d_nodes}
    d_edges: list[EdgeV2] = []
    uses_label = False
    for e in form.edges:
        if e.dst not in d_node_ids:
            continue
        if e.src == gen_out:
            d_edges.append(EdgeV2(src="image", src_port="out", dst=e.dst, dst_port=e.dst_port))
        else:
            if e.src == "label":
                uses_label = True
            d_edges.append(e)

    d_inputs: dict[str, InputSpec] = {
        "image": InputSpec(kind=gen_shape.kind, dims=gen_shape.dims, source="image")
    }
    d_shapes: dict[str, Shape] = {"image": gen_shape}
    if uses_label and "label" in form.inputs:
        d_inputs["label"] = form.inputs["label"]
        d_shapes["label"] = input_shapes["label"]

    d_spec = GraphSpecV2(
        label=f"{form.label}_d",
        inputs=d_inputs,
        outputs={"score": form.outputs["score"]},
        blocks=form.blocks,
        nodes=d_nodes,
        edges=d_edges,
    )
    d_mod = GraphModuleV2(d_spec, d_shapes)

    # Apply real PyTorch spectral_norm to D convs when template specifies dnorm='spectral'
    dnorm = str((spec.template.params or {}).get("dnorm", "")) if spec.template else ""
    if dnorm == "spectral":
        for nid, mod in list(d_mod.nodes.items()):
            if isinstance(mod, nn.Conv2d):
                d_mod.nodes[nid] = nn.utils.parametrizations.spectral_norm(mod)

    return g_mod, d_mod


def strip_frozen_vae_for_latent_training(spec: GraphSpecV2) -> GraphSpecV2:
    """Return a latent-input copy of a latent-space DiT spec (ADR-0032 §3 rule 5).

    Skips the frozen ``venc``/``vdec`` stub nodes so DiT trains directly on ``(4, H/8, W/8)``
    latents from ``gen_encode``, keeping all trainable parameter names identical.
    """
    if not any(n.id == "venc" for n in spec.nodes):
        return spec
    img_inp = spec.inputs.get("image")
    if img_inp is None or img_inp.dims is None or len(img_inp.dims) != 3:
        return spec
    _, h, w = img_inp.dims
    skip_ids = {"venc", "vdec", "vdec_slice"}
    nodes = [n for n in spec.nodes if n.id not in skip_ids]
    edges = [
        EdgeV2(
            src="x" if e.src == "venc" else e.src,
            src_port=e.src_port,
            dst=e.dst,
            dst_port=e.dst_port,
        )
        for e in spec.edges
        if e.dst not in skip_ids and e.src not in {"vdec", "vdec_slice"}
    ]
    inputs = {k: v for k, v in spec.inputs.items() if k != "image"}
    inputs["x"] = InputSpec(kind="image", dims=(4, h // 8, w // 8), source="x")
    outputs = {k: v for k, v in spec.outputs.items() if k != "decoded"}
    return GraphSpecV2(
        label=spec.label,
        inputs=inputs,
        outputs=outputs,
        blocks=spec.blocks,
        nodes=nodes,
        edges=edges,
        template=spec.template,
    )
