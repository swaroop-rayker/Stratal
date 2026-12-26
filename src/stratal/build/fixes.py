"""Stateless one-click graph fixes for BUILD-2.8 (ADR-0029 rule 9).

Validation attaches typed :class:`GraphFix` suggestions to problems (matching
mockup ``SCR-08freeform_v1`` frame E). :func:`apply_fix` returns a new
:class:`~stratal.build.spec_v2.GraphSpecV2` with that fix applied so tests can
verify ``BUILD-2.8.AC1`` directly and the API/frontend apply identical transforms.
"""

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from stratal.build.spec_v2 import GraphSpecV2

FixKind = Literal[
    "insert_linear",
    "set_field",
    "change_axis",
    "insert_pool",
    "remove_edge",
    "remove_node",
    "keep_unused",
]


class GraphFix(BaseModel):
    """One actionable fix attached to a validation problem."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: FixKind
    label: str
    node_id: str | None = None
    edge: tuple[str, str] | None = None
    params: dict[str, Any] = Field(default_factory=dict)


def _fresh_id(base: str, used: set[str]) -> str:
    candidate = base[:32]
    if candidate not in used:
        return candidate
    for i in range(1, 1000):
        suffix = f"_{i}"
        trial = f"{base[: 32 - len(suffix)]}{suffix}"
        if trial not in used:
            return trial
    raise ValueError(f"could not allocate a unique node ID from {base!r}")


def apply_fix(spec: "GraphSpecV2", fix: GraphFix) -> "GraphSpecV2":
    """Return a copy of ``spec`` with ``fix`` applied (BUILD-2.8.AC1)."""
    from stratal.build.library import parse_layer_v2
    from stratal.build.spec_v2 import EdgeV2, NodeV2

    nodes = list(spec.nodes)
    edges = list(spec.edges)
    outputs = dict(spec.outputs)
    used_ids = set(spec.inputs) | {n.id for n in nodes}

    if fix.kind == "remove_edge":
        if fix.edge is None:
            return spec
        src, dst = fix.edge
        src_port = fix.params.get("src_port")
        dst_port = fix.params.get("dst_port")
        kept: list[EdgeV2] = []
        removed = False
        for e in edges:
            match_ports = (src_port is None or e.src_port == src_port) and (
                dst_port is None or e.dst_port == dst_port
            )
            if not removed and e.src == src and e.dst == dst and match_ports:
                removed = True
                continue
            kept.append(e)
        return spec.model_copy(update={"edges": kept})

    if fix.kind == "remove_node":
        target = fix.node_id
        if target is None:
            return spec
        nodes = [n for n in nodes if n.id != target]
        edges = [e for e in edges if e.src != target and e.dst != target]
        outputs = {k: v for k, v in outputs.items() if v.source != target}
        return spec.model_copy(update={"nodes": nodes, "edges": edges, "outputs": outputs})

    if fix.kind == "keep_unused":
        target = fix.node_id
        if target is None:
            return spec
        updated_nodes: list[NodeV2] = []
        for n in nodes:
            if n.id == target:
                adv = n.advanced.model_copy(update={"allow_unused": True})
                updated_nodes.append(n.model_copy(update={"advanced": adv}))
            else:
                updated_nodes.append(n)
        return spec.model_copy(update={"nodes": updated_nodes})

    if fix.kind in ("set_field", "change_axis"):
        target = fix.node_id
        field_name = "axis" if fix.kind == "change_axis" else str(fix.params["field"])
        new_value = fix.params["axis"] if fix.kind == "change_axis" else fix.params["value"]
        updated: list[NodeV2] = []
        for n in nodes:
            if n.id == target and n.layer is not None:
                data = n.layer.model_dump()
                data[field_name] = new_value
                updated.append(n.model_copy(update={"layer": parse_layer_v2(data)}))
            else:
                updated.append(n)
        return spec.model_copy(update={"nodes": updated})

    if fix.kind == "insert_linear":
        target = fix.node_id
        port = str(fix.params.get("port", "in"))
        out_features = int(fix.params["out_features"])
        if target is None:
            return spec
        new_edges: list[EdgeV2] = []
        inserted = False
        for e in edges:
            if not inserted and e.dst == target and e.dst_port == port:
                proj_id = _fresh_id(f"{target}_{port}_proj", used_ids)
                used_ids.add(proj_id)
                proj = NodeV2(
                    id=proj_id,
                    layer=parse_layer_v2({"type": "linear", "out_features": out_features}),
                )
                nodes.append(proj)
                new_edges.append(EdgeV2(src=e.src, src_port=e.src_port, dst=proj_id, dst_port="in"))
                new_edges.append(EdgeV2(src=proj_id, src_port="out", dst=target, dst_port=port))
                inserted = True
            else:
                new_edges.append(e)
        return spec.model_copy(update={"nodes": nodes, "edges": new_edges})

    if fix.kind == "insert_pool":
        target = fix.node_id
        mode = str(fix.params.get("mode", "mean"))
        if target is None:
            return spec
        rewired: list[EdgeV2] = []
        for e in edges:
            if e.dst == target:
                pool_id = _fresh_id(f"{e.src}_pool", used_ids)
                used_ids.add(pool_id)
                pool_node = NodeV2(
                    id=pool_id,
                    layer=parse_layer_v2({"type": "pool_tokens", "mode": mode}),
                )
                nodes.append(pool_node)
                rewired.append(EdgeV2(src=e.src, src_port=e.src_port, dst=pool_id, dst_port="in"))
                rewired.append(EdgeV2(src=pool_id, src_port="out", dst=target, dst_port=e.dst_port))
            else:
                rewired.append(e)
        return spec.model_copy(update={"nodes": nodes, "edges": rewired})

    return spec
