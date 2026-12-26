"""BUILD-2.4: trainable parameter cap (>100 M), card VRAM cap, and frozen parts counted apart.

A design over §5's 100 M trainable parameters or exceeding the card's static training
memory (weights + gradients + AdamW) can be built, saved and inspected (``buildable=True``),
but cannot be trained (``trainable=False``, ``train_problems`` names the field to change).
"""

from stratal.build.library import parse_layer_v2
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import (
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)


def _linear_spec(in_dim: int, hidden: int, *, freeze_first: bool = False) -> GraphSpecV2:
    del in_dim
    return GraphSpecV2(
        label="big_mlp",
        inputs={"x": InputSpec(kind="vector")},
        nodes=[
            NodeV2(
                id="fc1",
                layer=parse_layer_v2({"type": "linear", "out_features": hidden, "bias": False}),
                advanced=NodeAdvanced(freeze=freeze_first),
            ),
            NodeV2(
                id="fc2",
                layer=parse_layer_v2({"type": "linear", "out_features": 10, "bias": False}),
            ),
        ],
        edges=[
            EdgeV2.model_validate(["x", "fc1"]),
            EdgeV2.model_validate(["fc1", "fc2"]),
        ],
        outputs={"out": OutputSpec(source="fc2", loss="cross_entropy", target="label")},
    )


def test_BUILD_2_4_over_100m_is_buildable_but_refused_for_training() -> None:
    """BUILD-2.4.AC1: > 100 M trainable params -> buildable, not trainable, names field."""
    # 10,000 * 11,000 = 110,000,000 trainable parameters
    spec = _linear_spec(10_000, 11_000)
    report = validate_graph_v2(spec, input_shapes={"x": Shape("vector", (10_000,))})

    assert report.valid and report.buildable
    assert not report.trainable
    assert report.trainable_parameters == 110_000_000 + 11_000 * 10
    codes = [p.code for p in report.train_problems]
    assert "over_param_limit" in codes
    problem = next(p for p in report.train_problems if p.code == "over_param_limit")
    assert problem.field is not None or problem.node_id is not None


def test_BUILD_2_4_exceeding_card_cap_under_100m_is_refused_for_training() -> None:
    """Under 100 M params but exceeding a tight card cap -> over_vram_cap."""
    # 50 M params * 16 bytes (AdamW: weights+grads+opt) = 800 MB > 512 MB test cap
    spec = _linear_spec(5_000, 10_000)
    report = validate_graph_v2(
        spec,
        input_shapes={"x": Shape("vector", (5_000,))},
        card_cap_bytes=512 * 1024 * 1024,
    )

    assert report.valid and report.buildable
    assert not report.trainable
    assert "over_vram_cap" in [p.code for p in report.train_problems]


def test_BUILD_2_4_frozen_parameters_are_counted_apart_from_100m_limit() -> None:
    """Frozen weights do not count toward the 100 M trainable limit or gradients/AdamW."""
    # 110 M frozen in fc1 + 110 K trainable in fc2 -> trainable is 110 K (well under 100 M)
    spec = _linear_spec(10_000, 11_000, freeze_first=True)
    report = validate_graph_v2(spec, input_shapes={"x": Shape("vector", (10_000,))})

    assert report.valid and report.buildable
    assert report.frozen_parameters == 110_000_000
    assert report.trainable_parameters == 110_000
    assert report.trainable, report.train_problems
