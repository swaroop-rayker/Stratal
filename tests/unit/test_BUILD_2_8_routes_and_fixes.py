"""BUILD-2.8: routes, merges, per-port shape checks and one-click fixes (ADR-0029 rules 6–9).

Each problem from mockup SCR-08freeform_v1 frame E is tested, and every offered fix is
applied to prove it resolves the problem at that place (BUILD-2.8.AC1).
"""

from typing import Any

from stratal.build.fixes import apply_fix
from stratal.build.library import parse_layer_v2
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import (
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)


def _node(node_id: str, layer: dict[str, Any]) -> NodeV2:
    return NodeV2(id=node_id, layer=parse_layer_v2(layer))


def test_BUILD_2_8_all_route_and_merge_layers_validate_and_infer_shapes() -> None:
    """branch, add, concat, multiply, stack, gate, switch, weighted_sum, stop_gradient, skip."""
    spec = GraphSpecV2(
        label="routes_all",
        inputs={"x": InputSpec(kind="sequence")},
        nodes=[
            _node("br", {"type": "branch"}),
            _node("sk", {"type": "skip"}),
            _node("sg", {"type": "stop_gradient"}),
            _node("gt", {"type": "gate", "mode": "tanh_alpha"}),
            _node("ad", {"type": "add"}),
            _node("ml", {"type": "multiply"}),
            _node("ws", {"type": "weighted_sum", "learnable": True}),
            _node("sw", {"type": "switch", "by": "task", "active_branch": 0}),
            _node("cc", {"type": "concat", "axis": -1}),
            _node("st", {"type": "stack", "axis": 0}),
        ],
        edges=[
            EdgeV2.model_validate(["x", "br"]),
            EdgeV2.model_validate(["br", "sk"]),
            EdgeV2.model_validate(["br", "sg"]),
            EdgeV2.model_validate(["sk", "gt"]),
            EdgeV2.model_validate(["gt", "ad.a"]),
            EdgeV2.model_validate(["sg", "ad.b"]),
            EdgeV2.model_validate(["ad", "ml.a"]),
            EdgeV2.model_validate(["sk", "ml.b"]),
            EdgeV2.model_validate(["ad", "ws.a"]),
            EdgeV2.model_validate(["ml", "ws.b"]),
            EdgeV2.model_validate(["ws", "sw.a"]),
            EdgeV2.model_validate(["ad", "sw.b"]),
            EdgeV2.model_validate(["sw", "cc.a"]),
            EdgeV2.model_validate(["ws", "cc.b"]),
            EdgeV2.model_validate(["sw", "st.a"]),
            EdgeV2.model_validate(["ws", "st.b"]),
        ],
        outputs={
            "cat_out": OutputSpec(source="cc", loss="mse", target="y1", weight=1.0),
            "stk_out": OutputSpec(source="st", loss="mse", target="y2", weight=1.0),
        },
    )
    report = validate_graph_v2(spec, input_shapes={"x": Shape("sequence", (10, 16))})
    assert report.valid, report.problems
    by_id = {n.id: n for n in report.nodes}
    assert by_id["cc"].shape_text == "sequence 10×32"
    assert by_id["st"].shape is not None and by_id["st"].shape["dims"] == [2, 10, 16]
    assert by_id["gt"].parameters == 1
    assert by_id["ws"].parameters == 2


def test_BUILD_2_8_cross_attention_kv_mismatch_offers_insert_linear_and_set_kv_width() -> None:
    """Frame E problem 1: kv width 192 != attention width 256 -> both offered fixes work."""
    spec = GraphSpecV2(
        label="kv_mismatch",
        inputs={
            "img": InputSpec(kind="sequence"),
            "txt": InputSpec(kind="sequence"),
        },
        nodes=[_node("fuse", {"type": "cross_attention", "num_heads": 4, "kv_width": 256})],
        edges=[
            EdgeV2.model_validate(["txt", "fuse.q"]),
            EdgeV2.model_validate(["img", "fuse.kv"]),
        ],
        outputs={"out": OutputSpec(source="fuse", loss="mse", target="y", weight=1.0)},
    )
    shapes = {"img": Shape("sequence", (64, 192)), "txt": Shape("sequence", (48, 256))}
    report = validate_graph_v2(spec, input_shapes=shapes)
    assert not report.valid
    mismatch = next(
        p for p in report.problems if p.node_id == "fuse" and p.code == "shape_mismatch"
    )
    assert mismatch.port == "kv"
    kinds = {f.kind for f in mismatch.fixes}
    assert {"insert_linear", "set_field"} <= kinds

    for fix in mismatch.fixes:
        fixed = apply_fix(spec, fix)
        after = validate_graph_v2(fixed, input_shapes=shapes)
        assert after.valid, (fix, after.problems)


def test_BUILD_2_8_concat_sequence_mismatch_offers_change_axis_and_insert_pool() -> None:
    """Frame E problem 2: Concat on last axis with 64×256 and 48×256 -> change_axis & pool."""
    spec = GraphSpecV2(
        label="concat_mismatch",
        inputs={
            "img": InputSpec(kind="sequence"),
            "txt": InputSpec(kind="sequence"),
        },
        nodes=[_node("both", {"type": "concat", "axis": -1})],
        edges=[
            EdgeV2.model_validate(["img", "both.a"]),
            EdgeV2.model_validate(["txt", "both.b"]),
        ],
        outputs={"out": OutputSpec(source="both", loss="mse", target="y", weight=1.0)},
    )
    shapes = {"img": Shape("sequence", (64, 256)), "txt": Shape("sequence", (48, 256))}
    report = validate_graph_v2(spec, input_shapes=shapes)
    assert not report.valid
    mismatch = next(
        p for p in report.problems if p.node_id == "both" and p.code == "shape_mismatch"
    )
    kinds = {f.kind for f in mismatch.fixes}
    assert {"change_axis", "insert_pool"} <= kinds

    for fix in mismatch.fixes:
        fixed = apply_fix(spec, fix)
        after = validate_graph_v2(fixed, input_shapes=shapes)
        assert after.valid, (fix, after.problems)


def test_BUILD_2_8_unused_output_offers_remove_node_and_keep_unused() -> None:
    """Frame E problem 4: dangling node -> remove_node or keep_unused both clear the problem."""
    spec = GraphSpecV2(
        label="unused",
        inputs={"x": InputSpec(kind="sequence")},
        nodes=[
            _node("used", {"type": "pool_tokens", "mode": "mean"}),
            _node("img_pool", {"type": "pool_tokens", "mode": "max"}),
        ],
        edges=[
            EdgeV2.model_validate(["x", "used"]),
            EdgeV2.model_validate(["x", "img_pool"]),
        ],
        outputs={"out": OutputSpec(source="used", loss="mse", target="y", weight=1.0)},
    )
    shapes = {"x": Shape("sequence", (16, 32))}
    report = validate_graph_v2(spec, input_shapes=shapes)
    assert not report.valid
    unused = next(
        p for p in report.problems if p.node_id == "img_pool" and p.code == "unused_output"
    )
    kinds = {f.kind for f in unused.fixes}
    assert {"remove_node", "keep_unused"} <= kinds

    for fix in unused.fixes:
        fixed = apply_fix(spec, fix)
        after = validate_graph_v2(fixed, input_shapes=shapes)
        assert after.valid, (fix, after.problems)
