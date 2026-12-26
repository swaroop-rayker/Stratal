# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""BUILD-2.7: PyTorch compilation parity for reusable blocks, repeats and shared weights."""

import pytest

torch = pytest.importorskip("torch")

from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.build.spec_v2 import (  # noqa: E402
    BlockCall,
    BlockDef,
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)

pytestmark = pytest.mark.torch


def _res_block() -> BlockDef:
    return BlockDef.model_validate(
        {
            "params": [{"name": "hidden", "type": "int", "default": 32}],
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [
                {"id": "norm", "layer": {"type": "layer_norm"}},
                {"id": "fc1", "layer": {"type": "linear", "out_features": {"$param": "hidden"}}},
                {"id": "act", "layer": {"type": "gelu"}},
                {"id": "fc2", "layer": {"type": "linear", "out_features": 16}},
                {"id": "add", "layer": {"type": "add"}},
            ],
            "edges": [
                ["x", "norm"],
                ["norm", "fc1"],
                ["fc1", "act"],
                ["act", "fc2"],
                ["x", "add.a"],
                ["fc2", "add.b"],
                ["add", "y"],
            ],
        }
    )


def test_BUILD_2_7_AC2_shared_repeats_hold_one_set_of_weights_and_run_n_times() -> None:
    """BUILD-2.7.AC2: share_across_repeats=True compiles ONE copy and applies it 4 times."""
    shapes = {"x": Shape("vector", (16,))}
    bdef = _res_block()
    spec_own = GraphSpecV2(
        label="own_4",
        inputs={"x": InputSpec(kind="vector")},
        blocks={"Res": bdef},
        nodes=[
            NodeV2(
                id="stack",
                block=BlockCall(
                    name="Res", repeat=4, share_across_repeats=False, args={"hidden": 32}
                ),
            )
        ],
        edges=[EdgeV2.model_validate(["x", "stack"])],
        outputs={"out": OutputSpec(source="stack", loss="mse", target="y")},
    )
    spec_shared = spec_own.model_copy(
        update={
            "label": "shared_4",
            "nodes": [
                NodeV2(
                    id="stack",
                    block=BlockCall(
                        name="Res", repeat=4, share_across_repeats=True, args={"hidden": 32}
                    ),
                )
            ],
        }
    )

    rep_own = validate_graph_v2(spec_own, input_shapes=shapes)
    rep_shared = validate_graph_v2(spec_shared, input_shapes=shapes)
    assert rep_own.valid and rep_shared.valid

    mod_own = compile_graph_v2(spec_own, shapes)
    mod_shared = compile_graph_v2(spec_shared, shapes)

    own_params = sum(p.numel() for p in mod_own.parameters())
    shared_params = sum(p.numel() for p in mod_shared.parameters())
    assert own_params == rep_own.trainable_parameters
    assert shared_params == rep_shared.trainable_parameters
    assert own_params == 4 * shared_params

    # Verify the shared module actually applies its single block 4 times sequentially
    x = torch.randn(3, 16)
    with torch.no_grad():
        y_actual = mod_shared({"x": x})["out"]
        single = mod_shared.nodes["stack"].shared
        y_manual = x
        for _ in range(4):
            y_manual = single({"x": y_manual})["y"]
    assert torch.allclose(y_actual, y_manual, atol=1e-6)


def test_BUILD_2_7_nested_blocks_and_moe_aux_loss_propagate() -> None:
    """Nested blocks compile, match exact param count, and bubble MoE last_aux_loss up."""
    inner = BlockDef.model_validate(
        {
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [
                {
                    "id": "moe",
                    "layer": {"type": "moe_ffn", "num_experts": 4, "top_k": 1, "hidden_dim": 32},
                }
            ],
            "edges": [["x", "moe"], ["moe", "y"]],
        }
    )
    outer = BlockDef.model_validate(
        {
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [{"id": "in_blk", "block": {"name": "InnerMoE", "repeat": 2}}],
            "edges": [["x", "in_blk"], ["in_blk", "y"]],
        }
    )
    spec = GraphSpecV2(
        label="nested_moe",
        inputs={"x": InputSpec(kind="sequence")},
        blocks={"InnerMoE": inner, "Outer": outer},
        nodes=[NodeV2(id="top", block=BlockCall(name="Outer", repeat=1))],
        edges=[EdgeV2.model_validate(["x", "top"])],
        outputs={"out": OutputSpec(source="top", loss="mse", target="y")},
    )
    shapes = {"x": Shape("sequence", (6, 16))}
    rep = validate_graph_v2(spec, input_shapes=shapes)
    assert rep.valid and rep.trainable_parameters is not None

    mod = compile_graph_v2(spec, shapes)
    assert sum(p.numel() for p in mod.parameters()) == rep.trainable_parameters

    out = mod({"x": torch.randn(2, 6, 16)})["out"]
    assert tuple(out.shape) == (2, 6, 16)
    assert mod.last_aux_loss is not None
    (out.mean() + mod.last_aux_loss).backward()
