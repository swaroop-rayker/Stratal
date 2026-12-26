"""BUILD-2.5: free-form v2 graph engine — multi-input, multi-output, named ports, cycles.

Pure-Python validation tests run in ``dev``; PyTorch compilation & parity tests
live in ``tests/unit/test_BUILD_2_5_parity.py`` (torch image).
"""

from typing import Any

from stratal.build import layers as L1
from stratal.build.fixes import apply_fix
from stratal.build.library import parse_layer_v2
from stratal.build.shapes import Shape
from stratal.build.spec import GraphSpec, chain, structure_hash
from stratal.build.spec_v2 import (
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
    TemplateOrigin,
    canonical_v2,
    structure_hash_v2,
    validate_graph_v2,
)

IMAGE = Shape("image", (3, 64, 64))
CAPTION = Shape("tokens", (48,), vocab=16_000)


def _node(node_id: str, layer: dict[str, Any], *, advanced: NodeAdvanced | None = None) -> NodeV2:
    return NodeV2(
        id=node_id,
        layer=parse_layer_v2(layer),
        advanced=advanced or NodeAdvanced(),
    )


def two_input_two_loss_spec(*, label: str = "image_text_demo") -> GraphSpecV2:
    """Two inputs (image + caption), cross-attention with named q/kv ports, gate,
    residual add, tied lm_head, and contrastive match head (two weighted losses)."""
    return GraphSpecV2(
        label=label,
        inputs={
            "image": InputSpec(kind="image", source="image"),
            "caption": InputSpec(kind="tokens", source="caption"),
        },
        nodes=[
            _node("patchify", {"type": "patchify", "patch_size": 8, "out_channels": 128}),
            _node("img_pos", {"type": "learned_positions"}),
            _node("img_pool", {"type": "pool_tokens", "mode": "mean"}),
            _node("img_proj", {"type": "linear", "out_features": 64, "bias": False}),
            _node("embed", {"type": "embedding", "embedding_dim": 128}),
            _node("fuse", {"type": "cross_attention", "num_heads": 4, "norm": "pre_layer"}),
            _node("gate", {"type": "gate", "mode": "tanh_alpha", "init_value": 0.0}),
            _node("residual", {"type": "add"}),
            _node(
                "lm_head",
                {"type": "linear", "out_features": 16_000, "bias": False},
                advanced=NodeAdvanced(share_weights_with="embed"),
            ),
            _node("txt_pool", {"type": "pool_tokens", "mode": "last"}),
            _node("txt_proj", {"type": "linear", "out_features": 64, "bias": False}),
            _node("match", {"type": "contrastive_head"}),
        ],
        edges=[
            EdgeV2.model_validate(["image", "patchify"]),
            EdgeV2.model_validate(["patchify", "img_pos"]),
            EdgeV2.model_validate(["img_pos", "fuse.kv"]),
            EdgeV2.model_validate(["img_pos", "img_pool"]),
            EdgeV2.model_validate(["img_pool", "img_proj"]),
            EdgeV2.model_validate(["caption", "embed"]),
            EdgeV2.model_validate(["embed", "fuse.q"]),
            EdgeV2.model_validate(["fuse", "gate"]),
            EdgeV2.model_validate(["embed", "residual.a"]),
            EdgeV2.model_validate(["gate", "residual.b"]),
            EdgeV2.model_validate(["residual", "lm_head"]),
            EdgeV2.model_validate(["residual", "txt_pool"]),
            EdgeV2.model_validate(["txt_pool", "txt_proj"]),
            EdgeV2.model_validate(["img_proj", "match.image"]),
            EdgeV2.model_validate(["txt_proj", "match.text"]),
        ],
        outputs={
            "lm_head": OutputSpec(
                source="lm_head",
                loss="next_token",
                target="caption",
                weight=0.5,
                metric="perplexity",
            ),
            "match": OutputSpec(
                source="match",
                loss="contrastive",
                target="pair",
                weight=1.0,
                metric="recall_at_5",
            ),
        },
    )


def test_BUILD_2_5_two_inputs_two_outputs_and_named_ports_validate() -> None:
    spec = two_input_two_loss_spec()
    report = validate_graph_v2(spec, input_shapes={"image": IMAGE, "caption": CAPTION})

    assert report.valid, report.problems
    assert report.buildable and report.trainable
    by_id = {n.id: n for n in report.nodes}
    assert by_id["patchify"].shape_text == "sequence 64×128"
    assert by_id["fuse"].shape_text == "sequence 48×128"
    assert by_id["lm_head"].shape_text == "sequence 48×16000"
    assert by_id["lm_head"].parameters == 0, "tied to embed: counted once"
    assert by_id["gate"].parameters == 1
    assert by_id["match"].parameters == 1
    assert set(report.outputs) == {"lm_head", "match"}
    assert report.structure_hash is not None


def test_BUILD_2_5_named_ports_distinguish_q_and_kv_direction() -> None:
    """Swapping q and kv changes the output sequence length (48 vs 64), proving ports
    are resolved by port name rather than sorted alphabetically as v1's input_order did."""
    spec = two_input_two_loss_spec()
    isolated = GraphSpecV2(
        label="swapped",
        inputs=spec.inputs,
        nodes=[
            n for n in spec.nodes if n.id in {"patchify", "img_pos", "embed", "fuse", "txt_pool"}
        ],
        edges=[
            EdgeV2.model_validate(["image", "patchify"]),
            EdgeV2.model_validate(["patchify", "img_pos"]),
            EdgeV2.model_validate(["caption", "embed"]),
            EdgeV2.model_validate(["img_pos", "fuse.q"]),
            EdgeV2.model_validate(["embed", "fuse.kv"]),
            EdgeV2.model_validate(["fuse", "txt_pool"]),
        ],
        outputs={"out": OutputSpec(source="txt_pool", loss="mse", target="y", weight=1.0)},
    )
    report = validate_graph_v2(isolated, input_shapes={"image": IMAGE, "caption": CAPTION})
    assert report.valid, report.problems
    by_id = {n.id: n for n in report.nodes}
    assert by_id["fuse"].shape_text == "sequence 64×128"


def test_BUILD_2_5_multi_output_ports_split_and_recombine() -> None:
    """A node with named output ports (split -> out_0, out_1) feeds downstream branches."""
    spec = GraphSpecV2(
        label="split_demo",
        inputs={"x": InputSpec(kind="vector")},
        nodes=[
            _node("s", {"type": "split", "sizes": [8, 16], "axis": -1}),
            _node("a", {"type": "linear", "out_features": 10}),
            _node("b", {"type": "linear", "out_features": 10}),
            _node("join", {"type": "add"}),
        ],
        edges=[
            EdgeV2.model_validate(["x", "s"]),
            EdgeV2.model_validate(["s.out_0", "a"]),
            EdgeV2.model_validate(["s.out_1", "b"]),
            EdgeV2.model_validate(["a", "join.a"]),
            EdgeV2.model_validate(["b", "join.b"]),
        ],
        outputs={"out": OutputSpec(source="join", loss="mse", target="y", weight=1.0)},
    )
    report = validate_graph_v2(spec, input_shapes={"x": Shape("vector", (24,))})
    assert report.valid, report.problems
    by_id = {n.id: n for n in report.nodes}
    assert by_id["a"].shape_text == "vector 10"
    assert by_id["join"].shape_text == "vector 10"


def test_BUILD_2_5_cycle_is_refused_naming_closing_edge_and_offers_fix() -> None:
    """BUILD-2.5.AC2: a cycle is refused, naming the exact edge that closes it, and
    applying its one-click remove_edge fix resolves the cycle."""
    spec = GraphSpecV2(
        label="cyclic",
        inputs={"x": InputSpec(kind="vector")},
        nodes=[
            _node("a", {"type": "linear", "out_features": 16}),
            _node("b", {"type": "linear", "out_features": 16}),
            _node("c", {"type": "add"}),
        ],
        edges=[
            EdgeV2.model_validate(["x", "a"]),
            EdgeV2.model_validate(["a", "b"]),
            EdgeV2.model_validate(["b", "c.a"]),
            EdgeV2.model_validate(["a", "c.b"]),
            EdgeV2.model_validate(["c", "a"]),  # closes cycle a -> b -> c -> a
        ],
        outputs={"out": OutputSpec(source="c", loss="mse", target="y", weight=1.0)},
    )
    report = validate_graph_v2(spec, input_shapes={"x": Shape("vector", (16,))})

    assert not report.valid
    cycles = [p for p in report.problems if p.code == "cycle"]
    assert len(cycles) >= 1
    cycle = cycles[0]
    assert cycle.edge is not None
    assert "→" in cycle.message
    remove_fixes = [f for f in cycle.fixes if f.kind == "remove_edge"]
    assert remove_fixes, "cycle problem must offer a one-click remove_edge fix"

    fixed = apply_fix(spec, remove_fixes[0])
    after = validate_graph_v2(fixed, input_shapes={"x": Shape("vector", (16,))})
    assert after.valid, after.problems


def test_BUILD_2_5_canonical_hash_ignores_label_and_template_metadata() -> None:
    s1 = two_input_two_loss_spec(label="first_name")
    s2 = two_input_two_loss_spec(label="renamed").model_copy(
        update={
            "nodes": list(reversed(s1.nodes)),
            "edges": list(reversed(s1.edges)),
            "template": TemplateOrigin(id="multimodal", params={"variant": "dual"}),
        }
    )

    assert canonical_v2(s1).nodes == canonical_v2(s2).nodes
    assert canonical_v2(s1).edges == canonical_v2(s2).edges
    assert structure_hash_v2(s1) == structure_hash_v2(s2)


def test_BUILD_2_5_v1_structure_hash_is_unchanged() -> None:
    """ADR-0029 rule 1: existing v1 specs must keep their exact canonical structure_hash."""
    v1 = chain("mlp", L1.Flatten(), L1.Linear(out_features=64), L1.ReLU())
    assert isinstance(v1, GraphSpec)
    assert v1.spec_version == 1
    expected = structure_hash(v1)
    reloaded = GraphSpec.model_validate(v1.model_dump(mode="json"))
    assert structure_hash(reloaded) == expected
