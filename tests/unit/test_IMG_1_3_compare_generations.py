"""IMG-1.3 (OC-19, ADR-0026 rule 24): the before/after statistics, checked against values
worked out by hand on planted scores.

👤 ``compare_generations`` is the owner's (handed to the agent on 2026-12-04); strict
expected failures until it is written.
"""

import math

import pytest

from stratal.eval.img_compare import PairScore, compare_generations

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0026 r33")

# d = lora - base = 0.02, -0.01, 0.0, 0.004, 0.03
BASE = [0.30, 0.31, 0.29, 0.32, 0.28]
LORA = [0.32, 0.30, 0.29, 0.324, 0.31]
PAIRS = [PairScore(i // 2, i % 2, b, lo) for i, (b, lo) in enumerate(zip(BASE, LORA, strict=True))]


@OWNER
def test_IMG_1_3_means_difference_and_interval_match_the_hand_values() -> None:
    result = compare_generations(PAIRS).to_prompt
    assert result.pairs == 5
    assert result.base_mean == pytest.approx(0.30)
    assert result.lora_mean == pytest.approx(0.3088)
    assert result.mean_difference == pytest.approx(0.0088)
    # s = sqrt(0.0010288 / 4) = 0.0160375; half-width 1.96 * s / sqrt(5) = 0.0140575
    assert result.ci_low == pytest.approx(-0.0052575, abs=1e-6)
    assert result.ci_high == pytest.approx(0.0228575, abs=1e-6)


@OWNER
def test_IMG_1_3_better_same_worse_use_the_threshold() -> None:
    result = compare_generations(PAIRS).to_prompt
    assert (result.better, result.same, result.worse) == (2, 2, 1)  # 0.004 and 0.0 are "same"
    edge = [PairScore(0, 0, 0.3, 0.305), PairScore(0, 1, 0.3, 0.295), PairScore(1, 0, 0.3, 0.31)]
    counted = compare_generations(edge, same_within=0.005).to_prompt
    assert (counted.better, counted.same, counted.worse) == (1, 2, 0)  # |d| = 0.005 is same


@OWNER
def test_IMG_1_3_the_photo_measure_is_compared_on_its_own_pairs() -> None:
    photo = [PairScore(0, 0, 0.5, 0.6), PairScore(0, 1, 0.5, 0.4)]
    result = compare_generations(PAIRS, photo)
    assert result.to_photo is not None
    assert result.to_photo.pairs == 2
    assert result.to_photo.mean_difference == pytest.approx(0.0)
    assert (result.to_photo.better, result.to_photo.same, result.to_photo.worse) == (1, 0, 1)
    assert compare_generations(PAIRS).to_photo is None


@OWNER
def test_IMG_1_3_z_sets_the_interval_width() -> None:
    wide = compare_generations(PAIRS, z=2.0 * 1.96).to_prompt
    assert wide.ci_high - wide.ci_low == pytest.approx(2 * 0.0281149, abs=1e-6)


@OWNER
@pytest.mark.parametrize(
    "pairs",
    [
        [PairScore(0, 0, 0.3, 0.31)],
        [PairScore(0, 0, 0.3, 0.31), PairScore(0, 0, 0.3, 0.32)],
        [PairScore(0, 0, 0.3, math.nan), PairScore(0, 1, 0.3, 0.32)],
        [PairScore(0, 0, math.inf, 0.3), PairScore(0, 1, 0.3, 0.32)],
    ],
    ids=["one-pair", "duplicate", "nan", "inf"],
)
def test_IMG_1_3_refuses_what_cannot_be_compared(pairs: list[PairScore]) -> None:
    with pytest.raises(ValueError):
        compare_generations(pairs)
