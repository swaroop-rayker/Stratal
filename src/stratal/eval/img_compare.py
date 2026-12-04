"""The before/after statistics of an image LoRA (IMG-1.3, OC-19, ADR-0026 rule 24).

Owner unit (ADR-0012, ADR-0026 rule 33): :func:`compare_generations`. Handed to the agent
on 2026-12-04 ("You write them"); the stub, contract and tests come first.

The ``img_compare`` stage generates each prompt with each seed twice, base and LoRA, scores
every image with CLIP, and passes the scores here. Nothing here touches a model, so it is
tested on planted numbers.

Tests: ``tests/unit/test_IMG_1_3_compare_generations.py`` (dev).
"""

from collections.abc import Sequence
from dataclasses import dataclass

SAME_WITHIN = 0.005
"""A pair whose LoRA score is within this of the base's counts as the same (rule 24)."""
Z_95 = 1.96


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
       ``same`` the rest (``|d| <= same_within``); the three add up to ``pairs``.
    4. Raises ``ValueError`` for fewer than 2 pairs, a ``(prompt_index, seed)`` given
       twice, or a score that is not finite.
    5. ``to_photo`` is compared the same way when given, independently of ``to_prompt``
       (it may hold fewer pairs: a photo vector can be missing); ``None`` gives ``None``.
    6. Each (prompt, seed) pair is one observation. Two seeds of one prompt are not
       independent, so the interval is somewhat too narrow; the report says so.
    """
    raise NotImplementedError("IMG-1.3: compare_generations is the owner's")
