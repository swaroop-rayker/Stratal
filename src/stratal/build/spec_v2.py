"""Graph spec v2: multi-input, multi-output DAGs, named ports, blocks and BUILD-2.4 caps.

Implements ADR-0029 rules 1–9 and 13–16 in pure Python (zero PyTorch imports so
``api`` validates every edit). ``GraphSpec`` v1 in :mod:`stratal.build.spec` is
left completely untouched so every M9–M15 lineage keeps its exact ``structure_hash()``.
"""

import hashlib
import heapq
import json
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

from stratal.build.fixes import GraphFix
from stratal.build.library import LayerV2, parse_layer_v2
from stratal.build.library.base import AppliedV2, BaseLayerV2
from stratal.build.shapes import Kind, Shape, SpecProblem
from stratal.build.spec import (
    BYTES,
    NODE_ID,
    OPTIMIZER_BYTES_PER_PARAMETER,
    GraphSpec,
    Memory,
    Optimizer,
)

MAX_NODES_V2 = 500
MAX_EDGES_V2 = 1000
MAX_REPEAT = 96
MAX_BLOCK_DEPTH = 4
MAX_IO = 64

TRAINABLE_PARAM_LIMIT = 100_000_000
"""SPEC §5: designs over 100 M trainable parameters build and inspect, never train."""
DEFAULT_CARD_CAP_BYTES = int(5.1 * 1024**3)
"""0.85 × 6 GB RTX 4050 VRAM cap for static weights + gradients + optimizer."""

LossKind = Literal[
    "cross_entropy",
    "mse",
    "next_token",
    "contrastive",
    "bce",
    "l1",
    "huber",
    "none",
]
MetricKind = Literal[
    "accuracy",
    "macro_f1",
    "rmse",
    "mae",
    "perplexity",
    "recall_at_5",
    "none",
]
InitKind = Literal[
    "default",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_normal",
    "normal_002",
    "zeros",
]
PrecisionKind = Literal["inherit", "fp32", "fp16", "bf16"]


class InputSpec(BaseModel):
    """One named model input (dataset column/slot, noise, or constant)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Kind = "vector"
    dims: tuple[int, ...] | None = None
    vocab: int | None = None
    source: str | None = None
    """Dataset field feeding this input (e.g. 'image', 'caption', 'source')."""


class OutputSpec(BaseModel):
    """One named model output with its training loss, dataset target, weight and metric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(pattern=NODE_ID, description="Node ID producing this output.")
    source_port: str = Field(default="out", min_length=1, max_length=32)
    loss: LossKind = "cross_entropy"
    target: str = Field(default="label", min_length=1, max_length=64)
    weight: float = Field(default=1.0, gt=0.0, le=1000.0)
    metric: MetricKind = "accuracy"


class NodeAdvanced(BaseModel):
    """Per-node advanced controls shown in SCR-08's inspector (ADR-0029 rule 11)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    init: InitKind = "default"
    freeze: bool = False
    share_weights_with: str | None = Field(default=None, pattern=NODE_ID)
    precision: PrecisionKind = "inherit"
    allow_unused: bool = False


class BlockParam(BaseModel):
    """One exposed parameter on a reusable block (BUILD-2.7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    type: Literal["int", "float", "bool", "str", "enum"] = "int"
    default: Any = None
    min: float | None = None
    max: float | None = None
    options: list[Any] | None = None
    description: str = ""


class BlockCall(BaseModel):
    """A node invoking a named block, repeated ×N with own or shared weights."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    block_id: str | None = None
    """Optional live link to ``model_blocks.id``; stripped on train/export snapshot."""
    repeat: int = Field(default=1, ge=1, le=MAX_REPEAT)
    share_across_repeats: bool = False
    args: dict[str, Any] = Field(default_factory=dict)


class EdgeV2(BaseModel):
    """Directed edge with named source and destination ports (ADR-0029 rule 3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    src: str = Field(pattern=NODE_ID)
    src_port: str = Field(default="out", min_length=1, max_length=32)
    dst: str = Field(pattern=NODE_ID)
    dst_port: str = Field(default="in", min_length=1, max_length=32)

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, value: Any) -> Any:
        if isinstance(value, list | tuple):
            seq = cast(list[Any] | tuple[Any, ...], value)
            if len(seq) == 2:
                raw_src, raw_dst = str(seq[0]), str(seq[1])
                src, src_port = raw_src.split(".", 1) if "." in raw_src else (raw_src, "out")
                dst, dst_port = raw_dst.split(".", 1) if "." in raw_dst else (raw_dst, "in")
                return {"src": src, "src_port": src_port, "dst": dst, "dst_port": dst_port}
        return cast(Any, value)


class NodeV2(BaseModel):
    """One node in a v2 graph: either a library layer or a block call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=NODE_ID, description="Unique node ID in this graph or block.")
    layer: LayerV2 | None = None
    block: BlockCall | None = None
    advanced: NodeAdvanced = Field(default_factory=NodeAdvanced)

    @model_validator(mode="after")
    def _layer_xor_block(self) -> "NodeV2":
        if (self.layer is None) == (self.block is None):
            raise ValueError("a node must set exactly one of 'layer' or 'block'")
        return self


def _has_param_ref(value: Any) -> bool:
    if isinstance(value, dict):
        mapping = cast(dict[str, Any], value)
        if set(mapping) == {"$param"}:
            return True
        return any(_has_param_ref(v) for v in mapping.values())
    if isinstance(value, list):
        items = cast(list[Any], value)
        return any(_has_param_ref(v) for v in items)
    return False


def _validate_block_layer(value: Any) -> dict[str, Any] | BaseLayerV2:
    """Validate a layer inside a ``BlockDef``, allowing ``{"$param": "<name>"}`` bindings."""
    from stratal.build.library import BY_TYPE

    if isinstance(value, BaseLayerV2):
        return value
    if not isinstance(value, dict):
        raise ValueError("layer must be an object with a 'type' field")
    data = cast(dict[str, Any], value)
    if not _has_param_ref(data):
        return parse_layer_v2(data)
    layer_type = data.get("type")
    if not isinstance(layer_type, str) or layer_type not in BY_TYPE:
        raise ValueError(f"unknown layer type {layer_type!r}")
    allowed = set(BY_TYPE[layer_type].model_fields)
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            f"unknown field(s) {', '.join(sorted(unknown))} for layer type {layer_type!r}"
        )
    return dict(data)


class BlockNodeV2(BaseModel):
    """One node inside a :class:`BlockDef`; layer fields may hold ``{"$param": "name"}``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=NODE_ID, description="Unique node ID in this block.")
    layer: dict[str, Any] | LayerV2 | None = None
    block: BlockCall | None = None
    advanced: NodeAdvanced = Field(default_factory=NodeAdvanced)

    @model_validator(mode="before")
    @classmethod
    def _check_layer(cls, value: Any) -> Any:
        if isinstance(value, dict):
            mapping = cast(dict[str, Any], value)
            if mapping.get("layer") is not None:
                return {**mapping, "layer": _validate_block_layer(mapping["layer"])}
        return cast(Any, value)

    @model_validator(mode="after")
    def _layer_xor_block(self) -> "BlockNodeV2":
        if (self.layer is None) == (self.block is None):
            raise ValueError("a node must set exactly one of 'layer' or 'block'")
        return self


class BlockDef(BaseModel):
    """Reusable sub-graph with exposed parameters (BUILD-2.7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    params: list[BlockParam] = Field(default_factory=list[BlockParam])
    inputs: list[str] = Field(default_factory=lambda: ["x"], min_length=1, max_length=16)
    outputs: list[str] = Field(default_factory=lambda: ["y"], min_length=1, max_length=16)
    nodes: list[BlockNodeV2] = Field(default_factory=list[BlockNodeV2], max_length=MAX_NODES_V2)
    edges: list[EdgeV2] = Field(default_factory=list[EdgeV2], max_length=MAX_EDGES_V2)
    output_sources: dict[str, tuple[str, str]] = Field(
        default_factory=dict,
        description=(
            "Optional map of block output name -> (node_id, port); "
            "defaults to edges targeting output names."
        ),
    )


class TemplateOrigin(BaseModel):
    """Optional UI metadata recording which template generated this graph (not hashed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    params: dict[str, Any] = Field(default_factory=dict)
    preset: str | None = None


class GraphSpecV2(BaseModel):
    """Free-form acyclic multi-input, multi-output model graph (ADR-0029 rule 2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    spec_version: Literal[2] = 2
    label: str = Field(default="model", min_length=1, max_length=64)
    inputs: dict[str, InputSpec] = Field(min_length=1, max_length=MAX_IO)
    blocks: dict[str, BlockDef] = Field(default_factory=dict)
    nodes: list[NodeV2] = Field(default_factory=list[NodeV2], max_length=MAX_NODES_V2)
    edges: list[EdgeV2] = Field(default_factory=list[EdgeV2], max_length=MAX_EDGES_V2)
    outputs: dict[str, OutputSpec] = Field(min_length=1, max_length=MAX_IO)
    template: TemplateOrigin | None = None


# ---------------------------------------------------------------------------- report


class ProblemV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str | None = None
    port: str | None = None
    edge: tuple[str, str] | None = None
    field: str | None = None
    code: str
    message: str
    fixes: list[GraphFix] = Field(default_factory=list[GraphFix])


class NodeReportV2(BaseModel):
    id: str
    kind: Literal["layer", "block"]
    type: str
    inputs: dict[str, list[str]]
    shapes: dict[str, dict[str, Any]]
    shape: dict[str, Any] | None
    shape_text: str | None
    parameters: int | None
    frozen_parameters: int = 0
    fixed_parameters: int = 0
    inactive_parameters: int = 0


class SpecReportV2(BaseModel):
    spec_version: Literal[2] = 2
    valid: bool
    buildable: bool
    trainable: bool
    inputs: dict[str, dict[str, Any]]
    outputs: dict[str, dict[str, Any]]
    nodes: list[NodeReportV2]
    trainable_parameters: int | None
    active_parameters: int | None
    frozen_parameters: int
    fixed_parameters: int
    total_parameters: int | None
    memory: Memory | None
    problems: list[ProblemV2]
    train_problems: list[ProblemV2]
    structure_hash: str | None


# ---------------------------------------------------------------------------- topology & canonical


def topo_v2(
    node_ids: list[str], edges: list[EdgeV2], input_names: set[str]
) -> tuple[list[str], set[str]]:
    known = set(node_ids)
    indegree = dict.fromkeys(node_ids, 0)
    after: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.dst in known and e.src in known:
            after[e.src].append(e.dst)
            indegree[e.dst] += 1
    ready = [i for i in node_ids if indegree[i] == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        curr = heapq.heappop(ready)
        order.append(curr)
        for nxt in after[curr]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    return order, known - set(order)


def _find_cycles(stuck: set[str], edges: list[EdgeV2]) -> list[tuple[EdgeV2, list[str]]]:
    """Deterministic DFS over ``stuck`` returning ``(closing_edge, cycle_path)``."""
    adj: dict[str, list[EdgeV2]] = defaultdict(list)
    for e in sorted(edges, key=lambda x: (x.src, x.dst, x.src_port, x.dst_port)):
        if e.src in stuck and e.dst in stuck:
            adj[e.src].append(e)

    state: dict[str, int] = {}  # 0 unvisited, 1 visiting, 2 done
    found: list[tuple[EdgeV2, list[str]]] = []
    seen_edges: set[tuple[str, str, str, str]] = set()
    stack: list[str] = []

    def dfs(u: str) -> None:
        state[u] = 1
        stack.append(u)
        for e in adj.get(u, []):
            v = e.dst
            if state.get(v, 0) == 1:
                key = (e.src, e.src_port, e.dst, e.dst_port)
                if key not in seen_edges:
                    seen_edges.add(key)
                    idx = stack.index(v)
                    found.append((e, [*stack[idx:], v]))
            elif state.get(v, 0) == 0:
                dfs(v)
        stack.pop()
        state[u] = 2

    for node in sorted(stuck):
        if state.get(node, 0) == 0:
            dfs(node)
    return found


def canonical_v2(spec: GraphSpecV2) -> GraphSpecV2:
    """Canonical JSON form: nodes topologically sorted (ties by ID), edges sorted, maps sorted."""
    ids = [n.id for n in spec.nodes]
    input_names = set(spec.inputs)
    order, stuck = topo_v2(ids, spec.edges, input_names)
    sequence = order + sorted(stuck)
    rank: dict[str, int] = {name: -1 for name in input_names}
    for i, node_id in enumerate(sequence):
        rank[node_id] = i
    by_id = {n.id: n for n in spec.nodes}
    unique_edges = list(dict.fromkeys(spec.edges))
    edges = sorted(
        unique_edges,
        key=lambda e: (
            rank.get(e.src, 10**6),
            e.src,
            e.src_port,
            rank.get(e.dst, 10**6),
            e.dst,
            e.dst_port,
        ),
    )
    return spec.model_copy(
        update={
            "inputs": dict(sorted(spec.inputs.items())),
            "blocks": dict(sorted(spec.blocks.items())),
            "nodes": [by_id[i] for i in sequence],
            "edges": edges,
            "outputs": dict(sorted(spec.outputs.items())),
        }
    )


def strip_block_ids(data: Any) -> Any:
    """Strip live ``block_id`` references when computing canonical identity/hash."""
    if isinstance(data, dict):
        mapping = cast(dict[str, Any], data)
        return {k: strip_block_ids(v) for k, v in mapping.items() if k != "block_id"}
    if isinstance(data, list):
        items = cast(list[Any], data)
        return [strip_block_ids(v) for v in items]
    return data


def identity_v2(spec: GraphSpecV2) -> dict[str, Any]:
    """Canonical identity dict without cosmetic ``label``, ``template`` or ``block_id``."""
    dumped = canonical_v2(spec).model_dump(mode="json")
    dumped.pop("label", None)
    dumped.pop("template", None)
    return strip_block_ids(dumped)


def structure_hash_v2(spec: GraphSpecV2) -> str:
    """SHA-256 of canonical resolved structure (ADR-0029 rule 5, BUILD-2.10.AC1)."""
    body = identity_v2(spec)
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# ---------------------------------------------------------------------------- helpers


def _substitute_params(value: Any, bindings: Mapping[str, Any]) -> Any:
    """Resolve ``{"$param": "heads"}`` placeholders inside a block's layer fields."""
    if isinstance(value, dict):
        mapping = cast(dict[str, Any], value)
        if set(mapping) == {"$param"}:
            name = str(mapping["$param"])
            if name not in bindings:
                raise SpecProblem("unknown_block_param", f"block parameter '{name}' is not defined")
            return bindings[name]
        return {k: _substitute_params(v, bindings) for k, v in mapping.items()}
    if isinstance(value, list):
        items = cast(list[Any], value)
        return [_substitute_params(v, bindings) for v in items]
    return value


def _shared_weight_parameters(
    node: NodeV2,
    applied: AppliedV2,
    target: NodeV2,
    node_inputs: Mapping[str, list[Shape]],
    target_inputs: Mapping[str, list[Shape]],
) -> tuple[int, ProblemV2 | None]:
    """Compute remaining untied parameters for ``node`` sharing weights with ``target``."""
    if node.layer is None or target.layer is None:
        return applied.parameters, ProblemV2(
            node_id=node.id,
            field="share_weights_with",
            code="invalid_weight_share",
            message="weight sharing is supported between layer nodes only",
        )
    src_t, dst_t = node.layer.model_dump().get("type"), target.layer.model_dump().get("type")
    # Linear/tied_linear tied to Embedding: (out_features, in_features) == (vocab, dim)
    if src_t in ("linear", "tied_linear") and dst_t == "embedding":
        in_shape = node_inputs.get("in", [None])[0]
        tgt_in = target_inputs.get("in", [None])[0]
        out_f = int(node.layer.model_dump()["out_features"])
        emb_dim = int(target.layer.model_dump()["embedding_dim"])
        if (
            in_shape is None
            or tgt_in is None
            or tgt_in.vocab is None
            or in_shape.dims[-1] != emb_dim
            or out_f != tgt_in.vocab
        ):
            return applied.parameters, ProblemV2(
                node_id=node.id,
                field="share_weights_with",
                code="weight_share_mismatch",
                message=(
                    f"'{node.id}' cannot share weights with '{target.id}': matrix shapes differ"
                ),
            )
        bias = bool(node.layer.model_dump().get("bias", False))
        return (out_f if bias else 0), None
    if src_t == dst_t:
        return 0, None
    return applied.parameters, ProblemV2(
        node_id=node.id,
        field="share_weights_with",
        code="weight_share_mismatch",
        message=f"'{node.id}' ({src_t}) cannot share weights with '{target.id}' ({dst_t})",
    )


def _fixes_from_problem(node_id: str, prob: SpecProblem) -> list[GraphFix]:
    out: list[GraphFix] = []
    for raw in prob.fixes:
        out.append(
            GraphFix(
                kind=raw["kind"],
                label=raw["label"],
                node_id=raw.get("node_id", node_id),
                edge=raw.get("edge"),
                params=raw.get("params", {}),
            )
        )
    return out


def _primary_size_field(node: NodeV2) -> str:
    if node.block is not None:
        return "repeat"
    assert node.layer is not None
    data = node.layer.model_dump()
    for candidate in ("out_features", "out_channels", "embedding_dim", "hidden_size"):
        if candidate in data:
            return candidate
    return "type"


# ---------------------------------------------------------------------------- validation


def _evaluate_block(
    block_def: BlockDef,
    call: BlockCall,
    port_inputs: Mapping[str, list[Shape]],
    all_blocks: Mapping[str, BlockDef],
    block_resolver: Callable[[str], BlockDef | None] | None,
    *,
    depth: int,
    stack: frozenset[str],
) -> AppliedV2:
    if depth > MAX_BLOCK_DEPTH:
        raise SpecProblem(
            "block_depth_exceeded",
            f"block nesting exceeds the maximum depth of {MAX_BLOCK_DEPTH}",
        )
    if call.name in stack:
        raise SpecProblem("block_cycle", f"block '{call.name}' recursively references itself")

    bindings = {p.name: p.default for p in block_def.params}
    bindings.update(call.args)

    # Map caller's incoming ports to block_def.inputs
    sub_inputs: dict[str, Shape] = {}
    for idx, inp_name in enumerate(block_def.inputs):
        if port_inputs.get(inp_name):
            sub_inputs[inp_name] = port_inputs[inp_name][0]
        elif idx == 0 and port_inputs.get("in"):
            sub_inputs[inp_name] = port_inputs["in"][0]
        else:
            raise SpecProblem(
                "missing_input", f"block '{call.name}' input '{inp_name}' is not connected"
            )

    # Instantiate inner nodes with substituted params
    resolved_nodes: list[NodeV2] = []
    for n in block_def.nodes:
        if n.layer is not None:
            raw_layer = n.layer.model_dump() if isinstance(n.layer, BaseLayerV2) else dict(n.layer)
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

    # Identify block output sources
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
    if not out_specs:
        raise SpecProblem("missing_output", f"block '{call.name}' has no connected output")

    sub_spec = GraphSpecV2(
        label=call.name,
        inputs={k: InputSpec(kind=v.kind) for k, v in sub_inputs.items()},
        blocks=dict(all_blocks),
        nodes=resolved_nodes,
        edges=inner_edges,
        outputs=out_specs,
    )
    sub_report = _validate_core(
        sub_spec,
        input_shapes=sub_inputs,
        block_resolver=block_resolver,
        depth=depth,
        block_stack=stack | {call.name},
    )
    if not sub_report.valid:
        first = sub_report.problems[0]
        raise SpecProblem(first.code, f"inside block '{call.name}': {first.message}")

    out_shapes: dict[str, Shape] = {}
    for out_name, out_data in sub_report.outputs.items():
        out_shapes[out_name] = Shape.from_json(out_data)
    if call.repeat > 1:
        for in_name, out_name in zip(block_def.inputs, block_def.outputs, strict=False):
            in_s = sub_inputs.get(in_name)
            out_s = out_shapes.get(out_name)
            if (
                in_s is not None
                and out_s is not None
                and (in_s.kind != out_s.kind or in_s.dims != out_s.dims)
            ):
                raise SpecProblem(
                    "shape_mismatch",
                    f"block '{call.name}' repeated ×{call.repeat} changes shape from "
                    f"{in_s.describe()} to {out_s.describe()}; repeated blocks must preserve shape",
                )
    if len(out_shapes) == 1 and "out" not in out_shapes:
        only = next(iter(out_shapes.values()))
        out_shapes["out"] = only

    mult = 1 if call.share_across_repeats else call.repeat
    per_copy_train = sub_report.trainable_parameters or 0
    return AppliedV2(
        outputs=out_shapes,
        parameters=per_copy_train * mult,
        fixed_parameters=sub_report.fixed_parameters * mult,
        frozen_parameters=sub_report.frozen_parameters * mult,
        inactive_parameters=(
            ((sub_report.trainable_parameters or 0) - (sub_report.active_parameters or 0)) * mult
        ),
    )


def _validate_core(
    spec: GraphSpecV2,
    *,
    input_shapes: Mapping[str, Shape],
    block_resolver: Callable[[str], BlockDef | None] | None,
    depth: int,
    block_stack: frozenset[str],
) -> SpecReportV2:
    problems: list[ProblemV2] = []
    input_names = set(spec.inputs)

    # 1. Duplicate node IDs and collisions with inputs
    seen_ids: set[str] = set()
    for n in spec.nodes:
        if n.id in input_names:
            problems.append(
                ProblemV2(
                    node_id=n.id,
                    code="duplicate_id",
                    message=f"'{n.id}' is already the name of an input",
                )
            )
        if n.id in seen_ids:
            problems.append(
                ProblemV2(
                    node_id=n.id,
                    code="duplicate_id",
                    message=f"two nodes are called '{n.id}'",
                )
            )
        seen_ids.add(n.id)

    endpoints = seen_ids | input_names
    seen_edges: set[EdgeV2] = set()
    for e in spec.edges:
        if e.src not in endpoints:
            problems.append(
                ProblemV2(
                    code="unknown_node",
                    edge=(e.src, e.dst),
                    message=f"edge source '{e.src}' is not an input or node",
                )
            )
        if e.dst not in seen_ids:
            if e.dst in input_names:
                problems.append(
                    ProblemV2(
                        code="edge_direction",
                        edge=(e.src, e.dst),
                        message=f"{e.src} → {e.dst}: nothing may enter an input",
                    )
                )
            else:
                problems.append(
                    ProblemV2(
                        code="unknown_node",
                        edge=(e.src, e.dst),
                        message=f"edge destination '{e.dst}' is not a node",
                    )
                )
        if e.src == e.dst:
            problems.append(
                ProblemV2(
                    node_id=e.src,
                    edge=(e.src, e.dst),
                    code="cycle",
                    message=f"{e.src} → {e.dst}: this edge makes a cycle: {e.src} → {e.dst}",
                    fixes=[
                        GraphFix(
                            kind="remove_edge",
                            label="Remove the edge",
                            edge=(e.src, e.dst),
                            params={"src_port": e.src_port, "dst_port": e.dst_port},
                        )
                    ],
                )
            )
        if e in seen_edges:
            problems.append(
                ProblemV2(
                    edge=(e.src, e.dst),
                    code="duplicate_edge",
                    message=f"duplicate edge {e.src}.{e.src_port} → {e.dst}.{e.dst_port}",
                )
            )
        seen_edges.add(e)

    for out_name, out_spec in spec.outputs.items():
        if out_spec.source not in endpoints:
            problems.append(
                ProblemV2(
                    code="unknown_node",
                    message=f"output '{out_name}' references unknown node '{out_spec.source}'",
                )
            )

    for inp_name in spec.inputs:
        if inp_name not in input_shapes:
            problems.append(
                ProblemV2(
                    code="missing_input_shape",
                    message=f"input '{inp_name}' has no shape provided by the dataset",
                )
            )

    form = canonical_v2(spec) if not problems else spec
    nodes = {n.id: n for n in form.nodes}
    edges = form.edges

    # 2. Topological sort & deterministic cycle reporting (BUILD-2.5.AC2)
    order, stuck = topo_v2(list(nodes), edges, input_names)
    if stuck:
        cycles = _find_cycles(stuck, edges)
        if cycles:
            for closing, path in cycles:
                problems.append(
                    ProblemV2(
                        node_id=closing.src,
                        edge=(closing.src, closing.dst),
                        code="cycle",
                        message=(
                            f"{closing.src} → {closing.dst}: this edge makes a cycle: "
                            + " → ".join(path)
                        ),
                        fixes=[
                            GraphFix(
                                kind="remove_edge",
                                label="Remove the edge",
                                edge=(closing.src, closing.dst),
                                params={
                                    "src_port": closing.src_port,
                                    "dst_port": closing.dst_port,
                                },
                            )
                        ],
                    )
                )
        else:
            for nid in sorted(stuck):
                problems.append(
                    ProblemV2(node_id=nid, code="cycle", message=f"'{nid}' is part of a cycle")
                )

    # 3. Reachability & unused outputs (frame E)
    incoming_edges: dict[str, list[EdgeV2]] = defaultdict(list)
    outgoing_edges: dict[str, list[EdgeV2]] = defaultdict(list)
    for e in edges:
        incoming_edges[e.dst].append(e)
        outgoing_edges[e.src].append(e)

    def _reach_forward(starts: set[str]) -> set[str]:
        seen = set(starts)
        q = list(starts)
        while q:
            u = q.pop()
            for e in outgoing_edges.get(u, []):
                if e.dst not in seen:
                    seen.add(e.dst)
                    q.append(e.dst)
        return seen

    def _reach_backward(starts: set[str]) -> set[str]:
        seen = set(starts)
        q = list(starts)
        while q:
            u = q.pop()
            for e in incoming_edges.get(u, []):
                if e.src not in seen:
                    seen.add(e.src)
                    q.append(e.src)
        return seen

    source_nodes = {
        nid
        for nid, n in nodes.items()
        if n.layer is not None and all(not p.required for p in n.layer.input_ports())
    }
    from_inputs = _reach_forward(input_names | source_nodes)
    to_outputs = _reach_backward({o.source for o in form.outputs.values()})
    for nid in order:
        if nid not in from_inputs:
            problems.append(
                ProblemV2(
                    node_id=nid,
                    code="unreachable",
                    message=f"no input reaches '{nid}'",
                )
            )
        elif nid not in to_outputs and not nodes[nid].advanced.allow_unused:
            problems.append(
                ProblemV2(
                    node_id=nid,
                    code="unused_output",
                    message=f"'{nid}' output goes nowhere, so it would be computed for nothing",
                    fixes=[
                        GraphFix(kind="remove_node", label=f"Remove {nid}", node_id=nid),
                        GraphFix(kind="keep_unused", label="Keep it, unused", node_id=nid),
                    ],
                )
            )

    # 4. Shape inference & parameter accounting in topological order
    port_shapes: dict[tuple[str, str], Shape] = {
        (name, "out"): shape for name, shape in input_shapes.items()
    }
    node_port_inputs: dict[str, dict[str, list[Shape]]] = {}
    node_reports: list[NodeReportV2] = []
    trainable_by_node: dict[str, int] = {}
    frozen_total = 0
    fixed_total = 0
    inactive_total = 0

    for nid in order + sorted(stuck):
        node = nodes[nid]
        in_edges = incoming_edges.get(nid, [])
        by_port_names: dict[str, list[str]] = defaultdict(list)
        for e in in_edges:
            by_port_names[e.dst_port].append(
                f"{e.src}.{e.src_port}" if e.src_port != "out" else e.src
            )
        kind_tag: Literal["layer", "block"] = "layer" if node.layer is not None else "block"
        type_name = (
            str(node.layer.model_dump()["type"])
            if node.layer is not None
            else (node.block.name if node.block is not None else "unknown")
        )
        rep = NodeReportV2(
            id=nid,
            kind=kind_tag,
            type=type_name,
            inputs=dict(by_port_names),
            shapes={},
            shape=None,
            shape_text=None,
            parameters=None,
        )
        node_reports.append(rep)
        is_source_node = node.layer is not None and all(
            not p.required for p in node.layer.input_ports()
        )
        if nid in stuck or (not in_edges and not is_source_node):
            continue

        # Gather incoming shapes per destination port
        resolved_inputs: dict[str, list[Shape]] = defaultdict(list)
        missing_upstream = False
        for e in in_edges:
            key = (e.src, e.src_port)
            if key not in port_shapes:
                if e.src in nodes and any((e.src, p) in port_shapes for p in ("out", "out_0")):
                    problems.append(
                        ProblemV2(
                            node_id=nid,
                            port=e.dst_port,
                            edge=(e.src, e.dst),
                            code="unknown_port",
                            message=f"'{e.src}' has no output port '{e.src_port}'",
                        )
                    )
                missing_upstream = True
                break
            resolved_inputs[e.dst_port].append(port_shapes[key])
        if missing_upstream:
            continue
        node_port_inputs[nid] = dict(resolved_inputs)

        try:
            if node.layer is not None:
                # Verify unknown destination ports
                allowed_ports = {p.name for p in node.layer.input_ports()}
                for dst_p in resolved_inputs:
                    if dst_p not in allowed_ports:
                        raise SpecProblem(
                            "unknown_port",
                            f"'{nid}' has no input port '{dst_p}' "
                            f"(expected {', '.join(sorted(allowed_ports))})",
                            port=dst_p,
                        )
                applied = node.layer.apply_ports(resolved_inputs)
            else:
                assert node.block is not None
                bdef: BlockDef | None = None
                if node.block.block_id and block_resolver is not None:
                    bdef = block_resolver(node.block.block_id)
                if bdef is None:
                    bdef = form.blocks.get(node.block.name)
                if bdef is None:
                    raise SpecProblem(
                        "unknown_block",
                        f"block '{node.block.name}' is not defined in this spec or library",
                    )
                applied = _evaluate_block(
                    bdef,
                    node.block,
                    resolved_inputs,
                    {**form.blocks, node.block.name: bdef},
                    block_resolver,
                    depth=depth + 1,
                    stack=block_stack,
                )
        except SpecProblem as prob:
            problems.append(
                ProblemV2(
                    node_id=nid,
                    port=prob.port,
                    field=prob.field,
                    code=prob.code,
                    message=f"{nid}: {prob.message}",
                    fixes=_fixes_from_problem(nid, prob),
                )
            )
            continue

        # Weight sharing (counted once)
        params = applied.parameters
        if node.advanced.share_weights_with is not None:
            target_id = node.advanced.share_weights_with
            if target_id == nid or target_id not in nodes:
                problems.append(
                    ProblemV2(
                        node_id=nid,
                        field="share_weights_with",
                        code="unknown_node",
                        message=f"share_weights_with names unknown node '{target_id}'",
                    )
                )
            else:
                params, share_err = _shared_weight_parameters(
                    node,
                    applied,
                    nodes[target_id],
                    resolved_inputs,
                    node_port_inputs.get(target_id, {}),
                )
                if share_err is not None:
                    problems.append(share_err)

        # Frozen node moves its parameters into frozen_parameters (BUILD-2.4)
        node_frozen = applied.frozen_parameters
        node_trainable = params
        if node.advanced.freeze:
            node_frozen += node_trainable
            node_trainable = 0

        for out_p, shape in applied.outputs.items():
            port_shapes[(nid, out_p)] = shape
        primary = applied.primary_shape
        rep.shapes = {k: v.as_json() for k, v in applied.outputs.items()}
        rep.shape = primary.as_json()
        rep.shape_text = primary.describe()
        rep.parameters = node_trainable
        rep.frozen_parameters = node_frozen
        rep.fixed_parameters = applied.fixed_parameters
        rep.inactive_parameters = applied.inactive_parameters

        trainable_by_node[nid] = node_trainable
        frozen_total += node_frozen
        fixed_total += applied.fixed_parameters
        inactive_total += applied.inactive_parameters

    # 5. Output shapes
    resolved_outputs: dict[str, dict[str, Any]] = {}
    for out_name, out_spec in form.outputs.items():
        key = (out_spec.source, out_spec.source_port)
        if key in port_shapes:
            resolved_outputs[out_name] = port_shapes[key].as_json()

    valid = (
        not problems
        and len(trainable_by_node) == len(nodes)
        and len(resolved_outputs) == len(form.outputs)
    )
    trainable_total = sum(trainable_by_node.values()) if valid else None
    active_total = (trainable_total - inactive_total) if trainable_total is not None else None
    total_all = (trainable_total + frozen_total) if trainable_total is not None else None

    return SpecReportV2(
        valid=valid,
        buildable=valid,
        trainable=valid,
        inputs={k: v.as_json() for k, v in input_shapes.items() if k in form.inputs},
        outputs=resolved_outputs,
        nodes=node_reports,
        trainable_parameters=trainable_total,
        active_parameters=active_total,
        frozen_parameters=frozen_total,
        fixed_parameters=fixed_total,
        total_parameters=total_all,
        memory=None,
        problems=problems,
        train_problems=[],
        structure_hash=structure_hash_v2(form) if valid else None,
    )


def validate_graph_v2(
    spec: GraphSpecV2,
    *,
    input_shapes: Mapping[str, Shape],
    optimizer: Optimizer = "adam",
    card_cap_bytes: int = DEFAULT_CARD_CAP_BYTES,
    block_resolver: Callable[[str], BlockDef | None] | None = None,
    pulled_models: Collection[str] | None = None,
) -> SpecReportV2:
    """Validate ``spec`` against ``input_shapes``, compute memory and BUILD-2.4 training caps."""
    report = _validate_core(
        spec,
        input_shapes=input_shapes,
        block_resolver=block_resolver,
        depth=0,
        block_stack=frozenset(),
    )
    if not report.valid or report.trainable_parameters is None:
        return report

    trainable_p = report.trainable_parameters
    frozen_p = report.frozen_parameters
    weights = BYTES * trainable_p
    grads = BYTES * trainable_p
    opt_bytes = OPTIMIZER_BYTES_PER_PARAMETER[optimizer] * trainable_p
    frozen_bytes = BYTES * frozen_p
    static_total = weights + grads + opt_bytes + frozen_bytes

    act_elems = sum(Shape.from_json(n.shape).elements for n in report.nodes if n.shape is not None)
    memory = Memory(
        optimizer=optimizer,
        weights_bytes=weights + frozen_bytes,
        gradients_bytes=grads,
        optimizer_bytes=opt_bytes,
        total_bytes=static_total,
        activation_bytes_per_sample=2 * BYTES * act_elems,
    )

    # Identify largest trainable node to name a concrete field to shrink (BUILD-2.4.AC1)
    by_id = {n.id: n for n in spec.nodes}
    largest_rep = max(
        (r for r in report.nodes if (r.parameters or 0) > 0),
        key=lambda r: r.parameters or 0,
        default=None,
    )
    largest_id = largest_rep.id if largest_rep is not None else None
    largest_field = _primary_size_field(by_id[largest_id]) if largest_id is not None else "d"

    train_problems: list[ProblemV2] = []
    if pulled_models is not None:
        pulled_set = set(pulled_models)
        for node in spec.nodes:
            if node.layer is None:
                continue
            cat_name = getattr(node.layer, "catalog_name", None)
            if isinstance(cat_name, str) and cat_name not in pulled_set:
                train_problems.append(
                    ProblemV2(
                        node_id=node.id,
                        field="type",
                        code="pretrained_not_pulled",
                        message=(
                            f"'{node.id}' needs pretrained model '{cat_name}', which is not "
                            "pulled locally: pull it with 'stratal.cli models pull' first"
                        ),
                    )
                )
    if trainable_p > TRAINABLE_PARAM_LIMIT:
        train_problems.append(
            ProblemV2(
                node_id=largest_id,
                field=largest_field,
                code="over_param_limit",
                message=(
                    f"{trainable_p:,} trainable parameters exceeds Stratal's "
                    f"{TRAINABLE_PARAM_LIMIT:,} limit (SPEC §5): reduce '{largest_field}' "
                    f"on '{largest_id}' (can be built and saved, not trained)"
                ),
            )
        )
    if static_total > card_cap_bytes:
        need_gb = static_total / 1024**3
        cap_gb = card_cap_bytes / 1024**3
        train_problems.append(
            ProblemV2(
                node_id=largest_id,
                field=largest_field,
                code="over_vram_cap",
                message=(
                    f"weights, gradients and {optimizer} need {need_gb:.2f} GB, above the "
                    f"card's {cap_gb:.2f} GB cap: reduce '{largest_field}' on '{largest_id}' "
                    "(can be built and saved, not trained)"
                ),
            )
        )

    return report.model_copy(
        update={
            "memory": memory,
            "train_problems": train_problems,
            "trainable": not train_problems,
        }
    )


def _spec_version_tag(value: Any) -> str:
    if isinstance(value, dict):
        return "2" if cast(dict[str, Any], value).get("spec_version") == 2 else "1"
    return "2" if getattr(value, "spec_version", 1) == 2 else "1"


AnyGraphSpec = Annotated[
    Annotated[GraphSpec, Tag("1")] | Annotated[GraphSpecV2, Tag("2")],
    Discriminator(_spec_version_tag),
]
"""Union of v1 and v2 graph specs; defaults to v1 when ``spec_version`` is omitted."""


__all__ = [
    "DEFAULT_CARD_CAP_BYTES",
    "MAX_BLOCK_DEPTH",
    "MAX_EDGES_V2",
    "MAX_IO",
    "MAX_NODES_V2",
    "MAX_REPEAT",
    "TRAINABLE_PARAM_LIMIT",
    "AnyGraphSpec",
    "BaseLayerV2",
    "BlockCall",
    "BlockDef",
    "BlockNodeV2",
    "BlockParam",
    "EdgeV2",
    "GraphSpecV2",
    "InitKind",
    "InputSpec",
    "LossKind",
    "MetricKind",
    "NodeAdvanced",
    "NodeReportV2",
    "NodeV2",
    "OutputSpec",
    "PrecisionKind",
    "ProblemV2",
    "SpecReportV2",
    "TemplateOrigin",
    "canonical_v2",
    "identity_v2",
    "strip_block_ids",
    "structure_hash_v2",
    "topo_v2",
    "validate_graph_v2",
]
