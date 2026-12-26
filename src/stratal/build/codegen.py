"""Read-only PyTorch code generator & safe JSON spec import (BUILD-2.10, ADR-0029 §7).

Pure Python throughout: imported by ``api`` without PyTorch. Generated PyTorch code is
strictly read-only and NEVER executed by Stratal (NFR-8). Imported specs are parsed only
as strict JSON and validated via Pydantic (never ``eval`` / ``exec`` / pickle).
"""

import json
import re
from collections import defaultdict
from typing import Any, cast

from pydantic import TypeAdapter, ValidationError

from stratal.build.library.base import BaseLayerV2
from stratal.build.spec import GraphSpec, SpecReport, canonical, structure_hash
from stratal.build.spec_v2 import (
    AnyGraphSpec,
    BlockDef,
    EdgeV2,
    GraphSpecV2,
    SpecReportV2,
    canonical_v2,
    structure_hash_v2,
)
from stratal.core.errors import FieldProblem, ValidationFailed

MAX_IMPORT_BYTES = 2 * 1024 * 1024
"""Refuse oversized pasted/uploaded JSON specs above 2 MiB before parsing."""

_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")
_ANY_SPEC_ADAPTER: TypeAdapter[AnyGraphSpec] = TypeAdapter(AnyGraphSpec)


def _camel(name: str) -> str:
    parts = [p for p in _CAMEL_SPLIT_RE.split(name) if p]
    if not parts:
        return "CustomModel"
    joined = "".join(p[0].upper() + p[1:] for p in parts)
    return f"Model{joined}" if joined[0].isdigit() else joined


def _safe_ident(name: str) -> str:
    cleaned = _IDENT_RE.sub("_", name).strip("_") or "x"
    return f"n_{cleaned}" if cleaned[0].isdigit() else cleaned


def _fmt_args(data: dict[str, Any], *, skip: set[str] | None = None) -> str:
    skip_keys = (skip or set()) | {"type"}
    items: list[str] = []
    for k, v in data.items():
        if k in skip_keys or v is None:
            continue
        if isinstance(v, dict) and set(cast(dict[str, Any], v)) == {"$param"}:
            items.append(f"{k}={cast(dict[str, Any], v)['$param']}")
        else:
            items.append(f"{k}={v!r}")
    return ", ".join(items)


def _layer_ctor(layer_data: dict[str, Any]) -> str:
    ltype = str(layer_data.get("type", "layer"))
    # Clean idiomatic PyTorch constructor names where standard nn.* exists
    mapping: dict[str, str] = {
        "linear": "nn.Linear",
        "bilinear": "nn.Bilinear",
        "embedding": "nn.Embedding",
        "conv1d": "nn.Conv1d",
        "conv2d": "nn.Conv2d",
        "conv_transpose1d": "nn.ConvTranspose1d",
        "conv_transpose2d": "nn.ConvTranspose2d",
        "max_pool2d": "nn.MaxPool2d",
        "avg_pool2d": "nn.AvgPool2d",
        "adaptive_pool2d": "nn.AdaptiveAvgPool2d",
        "global_avg_pool": "nn.AdaptiveAvgPool2d",
        "batch_norm": "nn.BatchNorm2d",
        "layer_norm": "nn.LayerNorm",
        "group_norm": "nn.GroupNorm",
        "instance_norm": "nn.InstanceNorm2d",
        "relu": "nn.ReLU",
        "leaky_relu": "nn.LeakyReLU",
        "gelu": "nn.GELU",
        "silu": "nn.SiLU",
        "mish": "nn.Mish",
        "elu": "nn.ELU",
        "softplus": "nn.Softplus",
        "tanh": "nn.Tanh",
        "sigmoid": "nn.Sigmoid",
        "softmax": "nn.Softmax",
        "dropout": "nn.Dropout",
        "flatten": "nn.Flatten",
        "rnn": "nn.RNN",
        "lstm": "nn.LSTM",
        "gru": "nn.GRU",
        "upsample": "nn.Upsample",
        "pixel_shuffle": "nn.PixelShuffle",
        "cross_attention": "CrossAttention",
        "attention": "SelfAttention",
        "causal_attention": "CausalAttention",
        "gqa": "GroupedQueryAttention",
        "rms_norm": "RMSNorm",
        "swiglu": "SwiGLU",
        "adaln": "AdaLNZero",
        "moe_ffn": "MoEFFN",
        "topk_router": "TopKRouter",
        "window_attention": "WindowAttention",
        "linear_attention": "LinearAttention",
        "rope": "RotaryPositionEmbedding",
        "alibi": "ALiBi",
        "patchify": "Patchify",
        "learned_positions": "LearnedPositions",
        "pool_tokens": "PoolTokens",
        "gate": "Gate",
        "contrastive_head": "ContrastiveHead",
        "tied_linear": "TiedLinear",
    }
    ctor = mapping.get(ltype, _camel(ltype))
    if ltype == "global_avg_pool":
        return "nn.AdaptiveAvgPool2d(1)"
    args = _fmt_args(layer_data)
    return f"{ctor}({args})"


def _emit_block_class(name: str, bdef: BlockDef) -> list[str]:
    cls_name = _camel(name)
    param_sig = ", ".join(
        f"{p.name}={p.default!r}" if p.default is not None else p.name for p in bdef.params
    )
    init_sig = f"self, {param_sig}" if param_sig else "self"
    lines = [
        f"class {cls_name}(nn.Module):",
        f"    def __init__({init_sig}):",
        "        super().__init__()",
    ]
    if not bdef.nodes:
        lines.append("        pass")
    for n in bdef.nodes:
        nid = _safe_ident(n.id)
        if n.layer is not None:
            raw: dict[str, Any] = (
                n.layer.model_dump() if isinstance(n.layer, BaseLayerV2) else dict(n.layer)
            )
            if raw.get("type") in ("add", "multiply", "branch", "skip", "stop_gradient"):
                continue
            lines.append(f"        self.{nid} = {_layer_ctor(raw)}")
        elif n.block is not None:
            bargs = _fmt_args(n.block.args, skip=set())
            inner = f"{_camel(n.block.name)}({bargs})"
            if n.block.repeat > 1:
                shared = ", shared=True" if n.block.share_across_repeats else ""
                lines.append(f"        self.{nid} = Repeat({inner}, {n.block.repeat}{shared})")
            else:
                lines.append(f"        self.{nid} = {inner}")

    in_sig = ", ".join(_safe_ident(x) for x in bdef.inputs)
    lines.append("")
    lines.append(f"    def forward(self, {in_sig}):")
    incoming: dict[str, list[EdgeV2]] = defaultdict(list)
    out_edges: dict[str, str] = {}
    out_names = set(bdef.outputs)
    for e in bdef.edges:
        if e.dst in out_names:
            out_edges[e.dst] = _safe_ident(e.src)
        else:
            incoming[e.dst].append(e)
    for k, (src, _port) in bdef.output_sources.items():
        out_edges[k] = _safe_ident(src)

    for n in bdef.nodes:
        nid = _safe_ident(n.id)
        in_e = incoming.get(n.id, [])
        layer_dict: dict[str, Any] | None = (
            (n.layer.model_dump() if isinstance(n.layer, BaseLayerV2) else dict(n.layer))
            if n.layer is not None
            else None
        )
        ltype: Any = layer_dict.get("type") if layer_dict is not None else None
        lines.append("        " + _emit_call_expr(nid, ltype, in_e))

    if len(bdef.outputs) == 1:
        only = bdef.outputs[0]
        lines.append(f"        return {out_edges.get(only, _safe_ident(bdef.inputs[0]))}")
    else:
        ret = ", ".join(f"{k!r}: {out_edges.get(k, 'None')}" for k in bdef.outputs)
        lines.append(f"        return {{{ret}}}")
    lines.append("")
    return lines


def _src_expr(e: EdgeV2) -> str:
    base = _safe_ident(e.src)
    return base if e.src_port == "out" else f"{base}[{e.src_port!r}]"


def _emit_call_expr(
    nid: str, ltype: Any, in_edges: list[EdgeV2], *, tied_to: str | None = None
) -> str:
    if ltype == "add" and len(in_edges) >= 2:
        expr = " + ".join(_src_expr(e) for e in in_edges)
        return f"{nid} = {expr}"
    if ltype == "multiply" and len(in_edges) >= 2:
        expr = " * ".join(_src_expr(e) for e in in_edges)
        return f"{nid} = {expr}"
    if ltype in ("branch", "skip") and in_edges:
        return f"{nid} = {_src_expr(in_edges[0])}"
    if ltype == "stop_gradient" and in_edges:
        return f"{nid} = {_src_expr(in_edges[0])}.detach()"
    if tied_to is not None and ltype in ("linear", "tied_linear") and in_edges:
        src = _src_expr(in_edges[0])
        return f"{nid} = {src} @ self.{_safe_ident(tied_to)}.weight.T  # tied to {tied_to}"

    if not in_edges:
        return f"{nid} = self.{nid}()"
    named_ports = any(e.dst_port != "in" for e in in_edges)
    if named_ports:
        by_port: dict[str, list[str]] = defaultdict(list)
        for e in in_edges:
            by_port[e.dst_port].append(_src_expr(e))
        args = ", ".join(
            f"{_safe_ident(p)}={vals[0] if len(vals) == 1 else '[' + ', '.join(vals) + ']'}"
            for p, vals in by_port.items()
        )
        return f"{nid} = self.{nid}({args})"
    if len(in_edges) == 1:
        return f"{nid} = self.{nid}({_src_expr(in_edges[0])})"
    joined = ", ".join(_src_expr(e) for e in in_edges)
    return f"{nid} = self.{nid}([{joined}])"


def _generate_v2(spec: GraphSpecV2, report: SpecReportV2 | None) -> str:
    form = canonical_v2(spec)
    digest = structure_hash_v2(form)
    cls_name = _camel(form.label)
    params_by_id: dict[str, int | None] = (
        {n.id: n.parameters for n in report.nodes} if report is not None else {}
    )

    lines: list[str] = [
        f"# Generated from {form.label} · spec {digest[:8]} · read only",
        "import torch",
        "from torch import nn",
        "",
    ]

    for bname, bdef in form.blocks.items():
        lines.extend(_emit_block_class(bname, bdef))

    lines.append(f"class {cls_name}(nn.Module):")
    lines.append("    def __init__(self):")
    lines.append("        super().__init__()")

    tied_nodes: dict[str, str] = {}
    has_init_body = False
    for node in form.nodes:
        nid = _safe_ident(node.id)
        pcount = params_by_id.get(node.id)
        comment_parts: list[str] = []
        if pcount is not None:
            comment_parts.append(f"{pcount:,}")
        if node.advanced.freeze:
            comment_parts.append("frozen")
        if node.advanced.share_weights_with:
            comment_parts.append(f"tied to {node.advanced.share_weights_with}")
            tied_nodes[node.id] = node.advanced.share_weights_with
        comment = f"  # {' · '.join(comment_parts)}" if comment_parts else ""

        if node.layer is not None:
            raw = node.layer.model_dump()
            if raw.get("type") in ("add", "multiply", "branch", "skip", "stop_gradient"):
                continue
            if node.advanced.share_weights_with and raw.get("type") in ("linear", "tied_linear"):
                continue
            lines.append(f"        self.{nid} = {_layer_ctor(raw)}{comment}")
            has_init_body = True
        elif node.block is not None:
            bargs = _fmt_args(node.block.args, skip=set())
            inner = f"{_camel(node.block.name)}({bargs})"
            if node.block.repeat > 1:
                shared = ", shared=True" if node.block.share_across_repeats else ""
                lines.append(
                    f"        self.{nid} = Repeat({inner}, {node.block.repeat}{shared}){comment}"
                )
            else:
                lines.append(f"        self.{nid} = {inner}{comment}")
            has_init_body = True

    if not has_init_body:
        lines.append("        pass")

    in_names = list(form.inputs)
    fwd_sig = ", ".join(_safe_ident(k) for k in in_names)
    lines.append("")
    lines.append(f"    def forward(self, {fwd_sig}):")

    incoming: dict[str, list[EdgeV2]] = defaultdict(list)
    for e in form.edges:
        incoming[e.dst].append(e)

    for node in form.nodes:
        nid = _safe_ident(node.id)
        ltype = node.layer.model_dump().get("type") if node.layer is not None else None
        expr = _emit_call_expr(
            nid,
            ltype,
            incoming.get(node.id, []),
            tied_to=tied_nodes.get(node.id),
        )
        lines.append(f"        {expr}")

    ret_entries: list[str] = []
    for out_name, out_spec in form.outputs.items():
        src = _safe_ident(out_spec.source)
        val = src if out_spec.source_port == "out" else f"{src}[{out_spec.source_port!r}]"
        ret_entries.append(f'"{out_name}": {val}')
    lines.append("        return {" + ", ".join(ret_entries) + "}")
    return "\n".join(lines) + "\n"


def _generate_v1(spec: GraphSpec, report: SpecReport | None) -> str:
    form = canonical(spec)
    digest = structure_hash(form)
    cls_name = _camel(form.label)
    params_by_id: dict[str, int | None] = (
        {n.id: n.parameters for n in report.nodes} if report is not None else {}
    )

    lines: list[str] = [
        f"# Generated from {form.label} · spec {digest[:8]} · read only",
        "import torch",
        "from torch import nn",
        "",
        f"class {cls_name}(nn.Module):",
        "    def __init__(self, out_features: int):",
        "        super().__init__()",
    ]
    for node in form.nodes:
        nid = _safe_ident(node.id)
        raw = node.layer.model_dump()
        if raw.get("type") == "add":
            continue
        pcount = params_by_id.get(node.id)
        comment = f"  # {pcount:,}" if pcount is not None else ""
        lines.append(f"        self.{nid} = {_layer_ctor(raw)}{comment}")
    head_in = (
        report.head.in_features if report is not None and report.head is not None else "in_dim"
    )
    lines.append(f"        self.head = nn.Linear({head_in}, out_features)")
    lines.append("")
    lines.append("    def forward(self, input):")

    incoming: dict[str, list[str]] = defaultdict(list)
    for src, dst in form.edges:
        incoming[dst].append(_safe_ident(src))
    for node in form.nodes:
        nid = _safe_ident(node.id)
        ins = incoming.get(node.id, [])
        ltype = node.layer.model_dump().get("type")
        if ltype == "add" and len(ins) >= 2:
            lines.append(f"        {nid} = " + " + ".join(ins))
        elif ltype == "concat" and len(ins) >= 2:
            axis = int(node.layer.model_dump().get("axis", 1))
            lines.append(f"        {nid} = torch.cat([{', '.join(ins)}], dim={axis})")
        elif len(ins) == 1:
            lines.append(f"        {nid} = self.{nid}({ins[0]})")
        else:
            lines.append(f"        {nid} = self.{nid}({', '.join(ins)})")
    out_src = incoming.get("output", ["input"])[0]
    lines.append(f"        return self.head({out_src})")
    return "\n".join(lines) + "\n"


def generate_pytorch_code(
    spec: AnyGraphSpec, *, report: SpecReport | SpecReportV2 | None = None
) -> str:
    """Generate readable, read-only PyTorch ``nn.Module`` code from a canonical v1 or v2 spec."""
    if isinstance(spec, GraphSpecV2):
        rep_v2 = report if isinstance(report, SpecReportV2) else None
        return _generate_v2(spec, rep_v2)
    rep_v1 = report if isinstance(report, SpecReport) else None
    return _generate_v1(spec, rep_v1)


def import_spec_json(raw: str | dict[str, Any]) -> tuple[AnyGraphSpec, str]:
    """Strictly parse and validate an exported JSON spec without executing code (NFR-8).

    Returns ``(canonical_spec, structure_hash)``.
    """
    if isinstance(raw, str):
        encoded = raw.encode("utf-8")
        if len(encoded) > MAX_IMPORT_BYTES:
            raise ValidationFailed(
                f"Imported spec is {len(encoded):,} bytes; limit is {MAX_IMPORT_BYTES:,} bytes.",
                suggested_action="Export a valid Stratal JSON spec and import that file.",
            )
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValidationFailed(
                f"Imported spec is not valid JSON ({exc.msg} at line {exc.lineno}).",
                suggested_action="Paste or upload a JSON spec exported from Stratal (Python code "
                "is never executed).",
            ) from exc
    else:
        parsed = raw

    if not isinstance(parsed, dict):
        raise ValidationFailed(
            "Imported spec must be a JSON object.",
            suggested_action="Paste or upload a Stratal model spec JSON object.",
        )

    try:
        spec = _ANY_SPEC_ADAPTER.validate_python(parsed)
    except ValidationError as exc:
        problems = [
            FieldProblem(
                loc=[str(x) for x in err["loc"]],
                msg=str(err["msg"]),
                code=str(err["type"]),
            )
            for err in exc.errors()
        ]
        raise ValidationFailed(
            "Imported spec failed schema validation.",
            suggested_action="Fix the invalid fields in the JSON spec.",
            errors=problems,
        ) from exc

    if isinstance(spec, GraphSpecV2):
        form_v2 = canonical_v2(spec)
        return form_v2, structure_hash_v2(form_v2)
    form_v1 = canonical(spec)
    return form_v1, structure_hash(form_v1)


__all__ = [
    "MAX_IMPORT_BYTES",
    "generate_pytorch_code",
    "import_spec_json",
]
