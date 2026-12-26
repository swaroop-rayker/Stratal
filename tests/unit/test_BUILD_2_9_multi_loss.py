# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""BUILD-2.9: multi-output weighted loss computation, MoE aux loss, and gradient verification."""

import pytest

torch = pytest.importorskip("torch")

from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.library import parse_layer_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.build.spec_v2 import (  # noqa: E402
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeV2,
    OutputSpec,
)
from stratal.train.multi_loss import compute_multi_loss  # noqa: E402

pytestmark = pytest.mark.torch


def _node(nid: str, layer: dict[str, object]) -> NodeV2:
    return NodeV2(id=nid, layer=parse_layer_v2(layer))


def test_BUILD_2_9_all_loss_kinds_compute_weighted_sum_plus_aux_loss() -> None:
    """Verify cross_entropy, mse, next_token, contrastive, bce, l1, huber, weights & aux_loss."""
    spec = GraphSpecV2(
        label="all_losses",
        inputs={"x": InputSpec(kind="vector")},
        nodes=[_node("id", {"type": "linear", "out_features": 4})],
        edges=[EdgeV2.model_validate(["x", "id"])],
        outputs={
            "ce": OutputSpec(source="id", loss="cross_entropy", target="cls", weight=1.0),
            "reg_mse": OutputSpec(source="id", loss="mse", target="y_reg", weight=0.5),
            "reg_l1": OutputSpec(source="id", loss="l1", target="y_reg", weight=0.25),
            "reg_huber": OutputSpec(source="id", loss="huber", target="y_reg", weight=0.25),
            "bin": OutputSpec(source="id", loss="bce", target="y_bin", weight=2.0),
            "lm": OutputSpec(source="id", loss="next_token", target="tok", weight=0.5),
            "clip": OutputSpec(source="id", loss="contrastive", target="pair", weight=1.5),
        },
    )
    torch.manual_seed(0)
    preds = {
        "ce": torch.randn(4, 3, requires_grad=True),
        "reg_mse": torch.randn(4, 1, requires_grad=True),
        "reg_l1": torch.randn(4, 1, requires_grad=True),
        "reg_huber": torch.randn(4, 1, requires_grad=True),
        "bin": torch.randn(4, 1, requires_grad=True),
        "lm": torch.randn(4, 6, 10, requires_grad=True),
        "clip": torch.randn(4, 4, requires_grad=True),
    }
    targets = {
        "cls": torch.tensor([0, 1, 2, 1]),
        "y_reg": torch.tensor([0.5, -1.0, 2.0, 0.0]),
        "y_bin": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "tok": torch.tensor([[2, 3, 4, 5, 0, 0]] * 4),
        "pair": torch.arange(4),
    }
    aux = torch.tensor(0.125, requires_grad=True)
    res = compute_multi_loss(spec, preds, targets, aux_loss=aux)

    expected = (
        1.0 * res.per_output["ce"]
        + 0.5 * res.per_output["reg_mse"]
        + 0.25 * res.per_output["reg_l1"]
        + 0.25 * res.per_output["reg_huber"]
        + 2.0 * res.per_output["bin"]
        + 0.5 * res.per_output["lm"]
        + 1.5 * res.per_output["clip"]
        + aux
    )
    assert torch.allclose(res.total, expected, atol=1e-6)
    res.total.backward()
    for t in preds.values():
        assert t.grad is not None
    assert aux.grad is not None and float(aux.grad) == pytest.approx(1.0)


def test_BUILD_2_9_AC1_weighted_multi_output_training_reduces_both_losses() -> None:
    """BUILD-2.9.AC1: optimizing weighted sum of two losses updates trunk and reduces both."""
    spec = GraphSpecV2(
        label="two_heads",
        inputs={"x": InputSpec(kind="vector")},
        nodes=[
            _node("trunk", {"type": "linear", "out_features": 16}),
            _node("act", {"type": "relu"}),
            _node("cls_head", {"type": "linear", "out_features": 3}),
            _node("reg_head", {"type": "linear", "out_features": 1}),
        ],
        edges=[
            EdgeV2.model_validate(["x", "trunk"]),
            EdgeV2.model_validate(["trunk", "act"]),
            EdgeV2.model_validate(["act", "cls_head"]),
            EdgeV2.model_validate(["act", "reg_head"]),
        ],
        outputs={
            "cls": OutputSpec(
                source="cls_head", loss="cross_entropy", target="cls", weight=1.0, metric="accuracy"
            ),
            "reg": OutputSpec(
                source="reg_head", loss="mse", target="reg", weight=0.5, metric="rmse"
            ),
        },
    )
    torch.manual_seed(42)
    model = compile_graph_v2(spec, {"x": Shape("vector", (8,))})
    opt = torch.optim.Adam(model.parameters(), lr=5e-2)

    x = torch.randn(16, 8)
    y_cls = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    y_reg = x[:, 0] * 2.0 - x[:, 1]

    first = compute_multi_loss(spec, model({"x": x}), {"cls": y_cls, "reg": y_reg})
    init_cls = float(first.per_output["cls"].detach())
    init_reg = float(first.per_output["reg"].detach())
    for _ in range(40):
        opt.zero_grad()
        res = compute_multi_loss(spec, model({"x": x}), {"cls": y_cls, "reg": y_reg})
        res.total.backward()
        opt.step()
    final = compute_multi_loss(spec, model({"x": x}), {"cls": y_cls, "reg": y_reg})
    assert float(final.per_output["cls"].detach()) < init_cls * 0.5
    assert float(final.per_output["reg"].detach()) < init_reg * 0.5
