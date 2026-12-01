"""Raw against refined captions by CLIP score (LABEL-1.7, ADR-0025 rule 19).

👤 :func:`compare_captions` is the owner's (SPEC §9.1, evaluation). The report around it is
the agent's. Tests: ``tests/unit/test_LABEL_1_7_compare_captions.py``.
"""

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
    """
    raise NotImplementedError("LABEL-1.7: owner unit, ADR-0025")
