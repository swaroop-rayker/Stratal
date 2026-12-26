# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""BUILD-2.5, BUILD-2.8: PyTorch compilation & parity tests for GraphModuleV2 (ADR-0029)."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.library import parse_layer_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.build.spec_v2 import (  # noqa: E402
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)

pytestmark = pytest.mark.torch

IMAGE = Shape("image", (3, 64, 64))
CAPTION = Shape("tokens", (48,), vocab=16_000)


def _node(node_id: str, layer: dict[str, Any], *, advanced: NodeAdvanced | None = None) -> NodeV2:
    return NodeV2(
        id=node_id,
        layer=parse_layer_v2(layer),
        advanced=advanced or NodeAdvanced(),
    )


def _two_input_two_loss_spec() -> GraphSpecV2:
    return GraphSpecV2(
        label="image_text_demo",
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


def test_BUILD_2_5_graph_v2_compiles_matches_param_count_and_runs_backward() -> None:
    """Compiles the two-input, two-output spec to GraphModuleV2 and checks exact parameter
    parity (including tied weights counted once) and multi-output forward/backward."""
    spec = _two_input_two_loss_spec()
    shapes = {"image": IMAGE, "caption": CAPTION}
    report = validate_graph_v2(spec, input_shapes=shapes)
    assert report.valid and report.trainable_parameters is not None

    model = compile_graph_v2(spec, shapes)
    actual_params = sum(p.numel() for p in model.parameters())
    assert actual_params == report.trainable_parameters

    # Verify weight sharing actually shares the same Parameter object
    assert model.nodes["lm_head"].weight is model.nodes["embed"].weight

    batch: dict[str, Any] = {
        "image": torch.randn(2, 3, 64, 64),
        "caption": torch.randint(0, 16_000, (2, 48)),
    }
    outputs = model(batch)
    assert set(outputs) == {"lm_head", "match"}
    assert tuple(outputs["lm_head"].shape) == (2, 48, 16_000)
    assert tuple(outputs["match"].shape) == (2, 2)

    loss = outputs["lm_head"].mean() * 0.5 + outputs["match"].mean() * 1.0
    loss.backward()
    assert model.nodes["embed"].weight.grad is not None
    assert model.nodes["patchify"].proj.weight.grad is not None


def test_BUILD_2_8_stop_gradient_blocks_backward_and_routes_match_counts() -> None:
    spec = GraphSpecV2(
        label="stop_grad_test",
        inputs={"x": InputSpec(kind="vector")},
        nodes=[
            _node("teacher", {"type": "linear", "out_features": 8}),
            _node("sg", {"type": "stop_gradient"}),
            _node("student", {"type": "linear", "out_features": 8}),
            _node("sum", {"type": "weighted_sum", "learnable": True}),
        ],
        edges=[
            EdgeV2.model_validate(["x", "teacher"]),
            EdgeV2.model_validate(["teacher", "sg"]),
            EdgeV2.model_validate(["x", "student"]),
            EdgeV2.model_validate(["sg", "sum.a"]),
            EdgeV2.model_validate(["student", "sum.b"]),
        ],
        outputs={"out": OutputSpec(source="sum", loss="mse", target="y", weight=1.0)},
    )
    shapes = {"x": Shape("vector", (8,))}
    report = validate_graph_v2(spec, input_shapes=shapes)
    assert report.valid and report.trainable_parameters is not None

    model = compile_graph_v2(spec, shapes)
    assert sum(p.numel() for p in model.parameters()) == report.trainable_parameters

    out = model({"x": torch.randn(4, 8)})["out"]
    out.sum().backward()
    assert model.nodes["student"].weight.grad is not None
    assert model.nodes["teacher"].weight.grad is None, "stop_gradient must block grad flow"
