"""LABEL-1.7 (ADR-0025 rule 19): 👤 the paired comparison of CLIP scores.

``compare_captions`` is the owner's unit, written by the agent at the owner's request
(2026-12-02). The expected numbers are worked out by hand in the comments.
"""

import math
import random

import pytest

from stratal.eval.caption_compare import compare_captions

RAW = [0.30, 0.25, 0.20, 0.28]
REFINED = [0.32, 0.25, 0.26, 0.24]


def test_LABEL_1_7_matches_hand_computed_values() -> None:
    # d = 0.02, 0, 0.06, -0.04; mean 0.01; squared deviations 1 + 1 + 25 + 25 (e-4) = 0.0052;
    # s = sqrt(0.0052 / 3) = 0.04163332; s / sqrt(4) = 0.02081666; x 1.95996398 = 0.04079990
    result = compare_captions(RAW, REFINED)
    assert result.rows == 4
    assert result.mean_raw == pytest.approx(0.2575) and result.mean_refined == pytest.approx(0.2675)
    assert result.difference.estimate == pytest.approx(0.01, abs=1e-9)
    assert result.difference.low == pytest.approx(-0.03079990, abs=1e-7)
    assert result.difference.high == pytest.approx(0.05079990, abs=1e-7)
    assert result.difference.confidence == 0.95
    assert (result.improved, result.tied, result.worsened) == (2, 1, 1)


def test_LABEL_1_7_the_interval_is_paired() -> None:
    """Scores that vary a lot between images, all improved by the same 0.01: the pairs say so
    with certainty, where two independent means would not."""
    raw = [0.10, 0.35, 0.20, 0.30, 0.15, 0.25]
    result = compare_captions(raw, [r + 0.01 for r in raw])
    assert result.difference.low == pytest.approx(0.01, abs=1e-9)
    assert result.difference.high == pytest.approx(0.01, abs=1e-9)
    assert (result.improved, result.tied, result.worsened) == (6, 0, 0)


def test_LABEL_1_7_equal_inputs_differ_by_exactly_zero() -> None:
    result = compare_captions(RAW, RAW)
    interval = result.difference
    assert (interval.estimate, interval.low, interval.high) == (0.0, 0.0, 0.0)
    assert (result.improved, result.tied, result.worsened) == (0, 4, 0)


def test_LABEL_1_7_the_tie_band_and_the_confidence() -> None:
    result = compare_captions([0.2, 0.2, 0.2], [0.205, 0.195, 0.23], tie=0.01)
    assert (result.improved, result.tied, result.worsened) == (1, 2, 0)
    wide = compare_captions(RAW, REFINED, confidence=0.99).difference
    narrow = compare_captions(RAW, REFINED, confidence=0.5).difference
    assert wide.high - wide.low > narrow.high - narrow.low > 0


def test_LABEL_1_7_order_does_not_matter_and_inputs_are_kept() -> None:
    raw, refined = list(RAW), list(REFINED)
    once = compare_captions(raw, refined)
    assert raw == RAW and refined == REFINED
    pairs = list(zip(RAW, REFINED, strict=True))
    random.Random(1).shuffle(pairs)
    again = compare_captions([p[0] for p in pairs], [p[1] for p in pairs])
    assert again.difference.low == pytest.approx(once.difference.low, abs=1e-12)
    assert again.mean_refined == pytest.approx(once.mean_refined, abs=1e-12)


@pytest.mark.parametrize(
    ("raw", "refined", "options"),
    [
        ([0.1, 0.2], [0.1], {}),
        ([0.1], [0.2], {}),
        ([0.1, math.nan], [0.1, 0.2], {}),
        ([0.1, 0.2], [0.1, math.inf], {}),
        ([0.1, 0.2], [0.1, 0.2], {"confidence": 1.0}),
        ([0.1, 0.2], [0.1, 0.2], {"tie": -0.1}),
    ],
    ids=["lengths", "one pair", "nan", "inf", "confidence", "tie"],
)
def test_LABEL_1_7_a_broken_input_is_refused(
    raw: list[float], refined: list[float], options: dict[str, float]
) -> None:
    with pytest.raises(ValueError):
        compare_captions(raw, refined, **options)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_LABEL_1_7_a_confidence_outside_0_to_1_is_named(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence must be strictly between 0 and 1"):
        compare_captions(RAW, REFINED, confidence=confidence)
