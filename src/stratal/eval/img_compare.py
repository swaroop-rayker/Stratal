"""The before/after statistics of an image LoRA (IMG-1.3, OC-19, ADR-0026 rule 24).

Owner unit (ADR-0012, ADR-0026 rule 33): :func:`compare_generations`. Written by the agent
at the owner's request on 2026-12-04 ("You write them"), to the contract below.

The ``img_compare`` stage generates each prompt with each seed twice, base and LoRA, scores
every image with CLIP, and passes the scores here. Nothing here touches a model, so it is
tested on planted numbers.

Tests: ``tests/unit/test_IMG_1_3_compare_generations.py`` (dev).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

SAME_WITHIN = 0.005
"""A pair whose LoRA score is within this of the base's counts as the same (rule 24)."""
Z_95 = 1.96
ROUNDING = 1e-12
"""How far past the threshold a difference must be to count: 0.305 - 0.3 is
0.0050000000000000044 in floating point, and is the threshold, so it is "same"."""


@dataclass(frozen=True)
class PairScore:
    """One prompt with one seed: the base's image and the LoRA's, scored the same way."""

    prompt_index: int
    seed: int
    base: float
    lora: float


@dataclass(frozen=True)
class MeasureComparison:
    pairs: int
    base_mean: float
    lora_mean: float
    mean_difference: float
    """Mean of ``lora - base`` over the pairs."""
    ci_low: float
    ci_high: float
    """95 % interval of the mean difference."""
    better: int
    same: int
    worse: int


@dataclass(frozen=True)
class GenerationComparison:
    to_prompt: MeasureComparison
    """CLIP image against its prompt (OC-19's "CLIP score")."""
    to_photo: MeasureComparison | None
    """CLIP image against the real photo of that caption, when given."""


def compare_generations(
    to_prompt: Sequence[PairScore],
    to_photo: Sequence[PairScore] | None = None,
    *,
    same_within: float = SAME_WITHIN,
    z: float = Z_95,
) -> GenerationComparison:
    """Compare base and LoRA, pair by pair, for each measure given (rule 24).

    Must satisfy, for each measure:

    1. ``d = lora - base`` per pair; ``mean_difference`` is the mean of ``d``;
       ``base_mean`` and ``lora_mean`` the means of each side.
    2. The interval is ``mean_difference ± z * s / sqrt(n)``, ``s`` the sample standard
       deviation of ``d`` (divisor ``n - 1``).
    3. ``better`` counts ``d > same_within``, ``worse`` counts ``d < -same_within``,
       ``same`` the rest (``|d| <= same_within``); the three add up to ``pairs``. A
       difference equal to the threshold up to floating-point rounding (``ROUNDING``)
       counts as same.
    4. Raises ``ValueError`` for fewer than 2 pairs, a ``(prompt_index, seed)`` given
       twice, or a score that is not finite.
    5. ``to_photo`` is compared the same way when given, independently of ``to_prompt``
       (it may hold fewer pairs: a photo vector can be missing); ``None`` gives ``None``.
    6. Each (prompt, seed) pair is one observation. Two seeds of one prompt are not
       independent, so the interval is somewhat too narrow; the report says so.
    """
    return GenerationComparison(
        to_prompt=_compare(to_prompt, same_within, z),
        to_photo=None if to_photo is None else _compare(to_photo, same_within, z),
    )


def _compare(pairs: Sequence[PairScore], same_within: float, z: float) -> MeasureComparison:
    if len(pairs) < 2:
        raise ValueError(f"At least 2 pairs are needed to compare; got {len(pairs)}.")
    seen: set[tuple[int, int]] = set()
    for pair in pairs:
        key = (pair.prompt_index, pair.seed)
        if key in seen:
            raise ValueError(f"Prompt {key[0]} with seed {key[1]} is given twice.")
        seen.add(key)
        if not (math.isfinite(pair.base) and math.isfinite(pair.lora)):
            raise ValueError(f"Prompt {key[0]} with seed {key[1]} has a score that is not finite.")
    n = len(pairs)
    differences = [p.lora - p.base for p in pairs]
    mean = sum(differences) / n
    spread = math.sqrt(sum((d - mean) ** 2 for d in differences) / (n - 1))
    half = z * spread / math.sqrt(n)
    better = sum(d > same_within + ROUNDING for d in differences)
    worse = sum(d < -same_within - ROUNDING for d in differences)
    return MeasureComparison(
        pairs=n,
        base_mean=sum(p.base for p in pairs) / n,
        lora_mean=sum(p.lora for p in pairs) / n,
        mean_difference=mean,
        ci_low=mean - half,
        ci_high=mean + half,
        better=better,
        same=n - better - worse,
        worse=worse,
    )
