"""BUILD-2.7: reusable blocks — parameter binding, repeats, nesting, cycles, snapshotting.

Pure-Python unit tests run in ``dev``; PyTorch compilation & weight-sharing parity tests
live in ``tests/unit/test_BUILD_2_7_blocks_parity.py`` and Postgres/API tests live in
``tests/integration/test_BUILD_2_7_blocks_api.py``.
"""

from typing import Any

import pytest

from stratal.build.blocks_store import (
    block_structure_hash,
    canonical_block,
    detach_block_node,
    resolve_and_snapshot_blocks,
)
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import (
    BlockCall,
    BlockDef,
    BlockParam,
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeV2,
    OutputSpec,
    structure_hash_v2,
    validate_graph_v2,
)
from stratal.core.errors import ValidationFailed


def _mlp_block() -> BlockDef:
    """Parameterised residual MLP block: LayerNorm -> Linear({hidden}) -> GELU -> Linear + x."""
    return BlockDef.model_validate(
        {
            "params": [
                {"name": "hidden", "type": "int", "default": 128, "min": 8, "max": 4096},
                {"name": "width", "type": "int", "default": 64, "min": 8, "max": 4096},
            ],
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [
                {"id": "norm", "layer": {"type": "layer_norm"}},
                {"id": "fc1", "layer": {"type": "linear", "out_features": {"$param": "hidden"}}},
                {"id": "act", "layer": {"type": "gelu"}},
                {"id": "fc2", "layer": {"type": "linear", "out_features": {"$param": "width"}}},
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


def _graph_calling_block(
    *,
    repeat: int = 1,
    share_across_repeats: bool = False,
    block_id: str | None = None,
    inline: bool = True,
    args: dict[str, Any] | None = None,
) -> GraphSpecV2:
    bdef = _mlp_block()
    return GraphSpecV2(
        label="block_demo",
        inputs={"x": InputSpec(kind="vector")},
        blocks={"MlpBlock": bdef} if inline else {},
        nodes=[
            NodeV2(
                id="enc",
                block=BlockCall(
                    name="MlpBlock",
                    block_id=block_id,
                    repeat=repeat,
                    share_across_repeats=share_across_repeats,
                    args=args or {"hidden": 128, "width": 64},
                ),
            )
        ],
        edges=[EdgeV2.model_validate(["x", "enc"])],
        outputs={"out": OutputSpec(source="enc", loss="mse", target="y", weight=1.0)},
    )


def test_BUILD_2_7_AC1_block_round_trip_preserves_canonical_structure_and_hash() -> None:
    """BUILD-2.7.AC1: saving/reloading a block and a graph using it preserves exact structure."""
    b1 = _mlp_block()
    # Permute node & edge order and check canonicalisation produces identical hash
    b2 = BlockDef.model_validate(
        {
            **b1.model_dump(mode="json"),
            "nodes": list(reversed(b1.model_dump(mode="json")["nodes"])),
            "edges": list(reversed(b1.model_dump(mode="json")["edges"])),
        }
    )
    assert block_structure_hash(b1) == block_structure_hash(b2)
    assert canonical_block(b1) == canonical_block(b2)

    spec = _graph_calling_block(repeat=3)
    dumped = spec.model_dump(mode="json")
    reloaded = GraphSpecV2.model_validate(dumped)
    assert structure_hash_v2(spec) == structure_hash_v2(reloaded)


def test_BUILD_2_7_AC2_shared_vs_own_repeats_parameter_count() -> None:
    """BUILD-2.7.AC2: repeat=4 with share_across_repeats=True counts 1x params; False counts 4x."""
    shape = {"x": Shape("vector", (64,))}
    single = validate_graph_v2(_graph_calling_block(repeat=1), input_shapes=shape)
    own4 = validate_graph_v2(
        _graph_calling_block(repeat=4, share_across_repeats=False), input_shapes=shape
    )
    shared4 = validate_graph_v2(
        _graph_calling_block(repeat=4, share_across_repeats=True), input_shapes=shape
    )
    assert single.valid and single.trainable_parameters is not None
    assert own4.valid and own4.trainable_parameters == 4 * single.trainable_parameters
    assert shared4.valid and shared4.trainable_parameters == single.trainable_parameters


def test_BUILD_2_7_nesting_up_to_depth_4_allowed_and_depth_5_refused() -> None:
    """ADR-0029 rule 14: block nesting up to depth 4 validates; depth 5 fails."""
    # B4 is leaf (depth 4); B3 -> B4 (depth 3); B2 -> B3 (depth 2); B1 -> B2 (depth 1)
    leaf = BlockDef.model_validate(
        {
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [{"id": "l", "layer": {"type": "linear", "out_features": 16}}],
            "edges": [["x", "l"], ["l", "y"]],
        }
    )

    def wrap(child: str) -> BlockDef:
        return BlockDef.model_validate(
            {
                "inputs": ["x"],
                "outputs": ["y"],
                "nodes": [{"id": "c", "block": {"name": child, "repeat": 1}}],
                "edges": [["x", "c"], ["c", "y"]],
            }
        )

    blocks_4 = {
        "B4": leaf,
        "B3": wrap("B4"),
        "B2": wrap("B3"),
        "B1": wrap("B2"),
    }
    spec_4 = GraphSpecV2(
        label="depth4",
        inputs={"x": InputSpec(kind="vector")},
        blocks=blocks_4,
        nodes=[NodeV2(id="top", block=BlockCall(name="B1", repeat=1))],
        edges=[EdgeV2.model_validate(["x", "top"])],
        outputs={"out": OutputSpec(source="top", loss="mse", target="y")},
    )
    rep_4 = validate_graph_v2(spec_4, input_shapes={"x": Shape("vector", (16,))})
    assert rep_4.valid, rep_4.problems
    assert rep_4.trainable_parameters == 16 * 16 + 16

    blocks_5 = {**blocks_4, "B0": wrap("B1")}
    spec_5 = spec_4.model_copy(
        update={
            "blocks": blocks_5,
            "nodes": [NodeV2(id="top", block=BlockCall(name="B0", repeat=1))],
        }
    )
    rep_5 = validate_graph_v2(spec_5, input_shapes={"x": Shape("vector", (16,))})
    assert not rep_5.valid
    assert any(p.code == "block_depth_exceeded" for p in rep_5.problems)


def test_BUILD_2_7_block_cycle_is_refused() -> None:
    """Direct and mutual block recursion must fail with ``block_cycle``."""
    a = BlockDef.model_validate(
        {
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [{"id": "sub", "block": {"name": "BlockB", "repeat": 1}}],
            "edges": [["x", "sub"], ["sub", "y"]],
        }
    )
    b = BlockDef.model_validate(
        {
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [{"id": "sub", "block": {"name": "BlockA", "repeat": 1}}],
            "edges": [["x", "sub"], ["sub", "y"]],
        }
    )
    spec = GraphSpecV2(
        label="cyclic_blocks",
        inputs={"x": InputSpec(kind="vector")},
        blocks={"BlockA": a, "BlockB": b},
        nodes=[NodeV2(id="top", block=BlockCall(name="BlockA", repeat=1))],
        edges=[EdgeV2.model_validate(["x", "top"])],
        outputs={"out": OutputSpec(source="top", loss="mse", target="y")},
    )
    rep = validate_graph_v2(spec, input_shapes={"x": Shape("vector", (16,))})
    assert not rep.valid
    assert any(p.code == "block_cycle" for p in rep.problems)


def test_BUILD_2_7_live_block_resolution_detach_and_snapshot_strip_block_id() -> None:
    """ADR-0029 rule 15: live resolver tracks edits; detach & snapshot inline into spec.blocks
    and strip block_id so lineage/exports are immutable (INV-01)."""
    b_v1 = _mlp_block()
    b_v2 = BlockDef.model_validate(
        {
            **b_v1.model_dump(mode="json"),
            "params": [
                BlockParam(name="hidden", type="int", default=256).model_dump(),
                BlockParam(name="width", type="int", default=64).model_dump(),
            ],
        }
    )
    store: dict[str, BlockDef] = {"mb_000000000001": b_v1}
    spec = _graph_calling_block(
        repeat=2, block_id="mb_000000000001", inline=False, args={"width": 64}
    )

    rep1 = validate_graph_v2(
        spec, input_shapes={"x": Shape("vector", (64,))}, block_resolver=store.get
    )
    assert rep1.valid and rep1.trainable_parameters is not None

    # Updating the block in the store updates live validation immediately
    store["mb_000000000001"] = b_v2
    rep2 = validate_graph_v2(
        spec, input_shapes={"x": Shape("vector", (64,))}, block_resolver=store.get
    )
    assert rep2.valid and rep2.trainable_parameters is not None
    assert rep2.trainable_parameters > rep1.trainable_parameters

    # Snapshot resolves block_id into spec.blocks and strips block_id
    snap = resolve_and_snapshot_blocks(spec, store.get)
    assert "MlpBlock" in snap.blocks
    assert snap.nodes[0].block is not None and snap.nodes[0].block.block_id is None
    # Snapshot validates without any resolver (self-contained)
    rep_snap = validate_graph_v2(snap, input_shapes={"x": Shape("vector", (64,))})
    assert rep_snap.valid and rep_snap.trainable_parameters == rep2.trainable_parameters

    # Detach inlines one node's block and strips its block_id
    detached = detach_block_node(spec, "enc", store.get)
    assert "MlpBlock" in detached.blocks
    assert detached.nodes[0].block is not None and detached.nodes[0].block.block_id is None

    # Missing block_id on snapshot raises ValidationFailed
    with pytest.raises(ValidationFailed):
        resolve_and_snapshot_blocks(spec, lambda _bid: None)
