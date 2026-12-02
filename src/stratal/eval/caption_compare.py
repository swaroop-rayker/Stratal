"""Raw against refined captions by CLIP score (LABEL-1.7, ADR-0025 rule 19).

👤 :func:`compare_captions` is the owner's unit (SPEC §9.1, evaluation), written by the agent at
the owner's request on 2026-12-02 ("do all of it yourself"). The report around it is the
agent's. Tests: ``tests/unit/test_LABEL_1_7_compare_captions.py``.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from stratal.eval.report_stats import Interval

TIE = 1e-6
"""Two scores this close count as equal."""


@dataclass(frozen=True)
class CaptionComparison:
    rows: int
    mean_raw: float
    mean_refined: float
    difference: Interval
    """Mean of (refined - raw), paired, with its confidence interval. It can be negative."""
    improved: int
    tied: int
    worsened: int


def compare_captions(
    raw: Sequence[float],
    refined: Sequence[float],
    *,
    confidence: float = 0.95,
    tie: float = TIE,
) -> CaptionComparison:  # 👤 owner
    """Compare the CLIP scores of the same images' raw and refined captions.

    Must satisfy:

    1. The comparison is **paired**: with ``d_i = refined[i] - raw[i]``, the difference's
       estimate is the mean of ``d`` and its interval is ``mean ± z · s / sqrt(n)``, where
       ``s`` is the sample standard deviation of ``d`` (``n - 1`` in the divisor) and ``z``
       the standard normal quantile at ``1 - (1 - confidence) / 2``, computed and not
       rounded, as in :func:`stratal.eval.report_stats.wilson_interval`.
       (Not the interval of two independent means: an image's two scores move together.)
    2. ``improved`` counts ``d > tie``, ``worsened`` ``d < -tie``, ``tied`` the rest; the
       three add up to ``rows``.
    3. Equal inputs give a difference of exactly 0 with a zero-width interval.
    4. Does not change its inputs, and gives the same result whatever the order of the pairs
       (within 1e-12).
    5. ``ValueError`` when the sequences differ in length, hold fewer than 2 pairs, a value
       is not finite, ``confidence`` is not strictly between 0 and 1, or ``tie`` is
       negative.

    How: the differences are computed once, and every sum is ``math.fsum``, which is exact
    to the last bit whatever the order, so shuffling the pairs changes nothing. Equal inputs
    give differences of exactly 0.0, so the mean and the deviation are 0.0 and the interval
    has no width. Why paired: an image whose captions both score low stays low with either,
    so most of the spread between images cancels in ``d``; two independent means would
    count that spread twice and give a much wider interval.
    """
    if len(raw) != len(refined):
        raise ValueError(f"{len(raw)} raw scores but {len(refined)} refined ones")
    if len(raw) < 2:
        raise ValueError("a paired interval needs at least 2 pairs")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be strictly between 0 and 1, not {confidence}")
    if tie < 0:
        raise ValueError(f"the tie band cannot be negative: {tie}")
    a = [float(x) for x in raw]
    b = [float(x) for x in refined]
    if not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError("every score must be a finite number")
    n = len(a)
    d = [y - x for x, y in zip(a, b, strict=True)]
    mean = math.fsum(d) / n
    s = math.sqrt(math.fsum((x - mean) ** 2 for x in d) / (n - 1))
    z = statistics.NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    half = z * s / math.sqrt(n)
    return CaptionComparison(
        rows=n,
        mean_raw=math.fsum(a) / n,
        mean_refined=math.fsum(b) / n,
        difference=Interval(mean, mean - half, mean + half, confidence),
        improved=sum(x > tie for x in d),
        tied=sum(-tie <= x <= tie for x in d),
        worsened=sum(x < -tie for x in d),
    )
