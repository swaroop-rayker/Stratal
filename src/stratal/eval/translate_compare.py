# pyright: basic, reportMissingImports=false
# sacreBLEU and NumPy are installed only in the worker images.
"""The translation report's statistics (TRANS-1.2.AC1, EVAL-1.4.AC1; ADR-0028 rules 30 and 31).

Owner unit (ADR-0012, ADR-0028 rule 41): :func:`compare_translations`. Handed to the agent
at the owner's request on 2026-12-11 ("You write them"), to the contract below.

The ``translate_compare`` stage translates the test pairs with each system and passes the
texts here; nothing here touches a model, so it is tested on planted sentences. OC-25:
TRANS-1.2.AC1 passes when the adapter's BLEU is above the base's and the paired
bootstrap's 95 % interval for the difference excludes 0.

Tests: ``tests/unit/test_TRANS_1_2_compare_translations.py`` (marker ``ml``, sacreBLEU).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

RESAMPLES = 1000
SEED = 20261211
SAME_WITHIN = 1.0
"""Rule 31: a sentence whose chrF is within this of the base's counts as the same."""
EXAMPLES = 10
"""Rule 31: this many largest gains and this many largest losses, per system."""


@dataclass(frozen=True)
class Interval:
    difference: float
    """The system's corpus score minus the base's."""
    low: float
    high: float
    """The 2.5th and 97.5th percentiles of the resampled differences."""

    @property
    def verdict(self) -> str:
        """``better``, ``same`` (the interval holds 0) or ``worse``, for the report's tag."""
        if self.low > 0:
            return "better"
        if self.high < 0:
            return "worse"
        return "same"


@dataclass(frozen=True)
class Example:
    index: int
    """The pair's position in the test set."""
    gain: float
    """Sentence chrF, system minus base."""


@dataclass(frozen=True)
class SystemScore:
    name: str
    bleu: float
    chrf: float
    bleu_vs_base: Interval | None
    """``None`` for the base."""
    chrf_vs_base: Interval | None
    better: int
    same: int
    worse: int
    """By sentence chrF against the base, within ``SAME_WITHIN``; all 0 for the base."""
    examples: tuple[Example, ...]
    """The largest gains, then the largest losses; empty for the base."""


@dataclass(frozen=True)
class TranslationComparison:
    pairs: int
    base: str
    systems: tuple[SystemScore, ...]
    """The base first, then the others in the order given."""
    bleu_signature: str
    chrf_signature: str


def compare_translations(
    systems: Mapping[str, Sequence[str]],
    references: Sequence[str],
    *,
    base: str,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    same_within: float = SAME_WITHIN,
    examples: int = EXAMPLES,
) -> TranslationComparison:
    """Score every system on the same pairs and compare each with the base (rules 30, 31).

    Must satisfy:

    1. Raises ``ValueError`` when ``base`` is not in ``systems``, a system's outputs are
       not as many as ``references``, there are fewer than 2 references, or
       ``resamples < 100``.
    2. ``bleu`` and ``chrf`` are sacreBLEU's corpus scores with its defaults (BLEU: 13a
       tokeniser, exponential smoothing; chrF: character 6-grams, β 2), the same as
       ``sacrebleu.corpus_bleu`` and ``corpus_chrf``; the signatures are sacreBLEU's.
    3. Paired bootstrap: ``resamples`` draws of ``len(references)`` sentence indices with
       replacement from ``numpy.random.default_rng(seed)``, the same draws for every
       system; each draw's corpus score is computed from the drawn sentences' sufficient
       statistics, so it equals sacreBLEU's score on those sentences. The interval is the
       2.5th to 97.5th percentile of (system − base) over the draws; ``difference`` is the
       full-set difference.
    4. ``better``, ``same`` and ``worse`` compare sentence chrF (sacreBLEU's
       ``sentence_chrf``) with the base's: better above ``+same_within``, worse below
       ``-same_within``, same otherwise; they add up to ``pairs``.
    5. ``examples``: the ``examples`` largest gains with gain > 0, then the ``examples``
       largest losses with gain < 0, by sentence chrF, ties by index.
    6. The same inputs and seed give the same result.
    """
    import numpy as np
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF

    n = len(references)
    if base not in systems:
        raise ValueError(f"The base {base!r} is not one of the systems.")
    if n < 2:
        raise ValueError(f"At least 2 reference sentences are needed; got {n}.")
    if resamples < 100:
        raise ValueError(f"At least 100 resamples are needed; got {resamples}.")
    for name, outputs in systems.items():
        if len(outputs) != n:
            raise ValueError(f"{name!r} has {len(outputs)} outputs for {n} references.")

    refs = [list(references)]
    bleu, chrf = BLEU(), CHRF()
    # The same draws for every system: counts[r, i] is how often draw r took sentence i, so
    # a draw's summed statistics are counts @ per-sentence statistics (sufficient statistics).
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    counts = np.zeros((resamples, n))
    np.add.at(counts, (np.arange(resamples)[:, None], draws), 1)

    def scores(metric: Any, outputs: Sequence[str]) -> tuple[float, Any]:
        stats = np.asarray(metric._extract_corpus_statistics(list(outputs), refs), dtype=float)
        full = metric._compute_score_from_stats(list(stats.sum(axis=0))).score
        resampled = np.array(
            [metric._compute_score_from_stats(list(row)).score for row in counts @ stats]
        )
        return float(full), resampled

    def sentence_chrf(outputs: Sequence[str]) -> list[float]:
        pairs = zip(outputs, references, strict=True)
        return [sacrebleu.sentence_chrf(h, [r]).score for h, r in pairs]

    def interval(full: float, base_full: float, values: Any, base_values: Any) -> Interval:
        low, high = np.percentile(values - base_values, [2.5, 97.5])
        return Interval(full - base_full, float(low), float(high))

    base_bleu, base_bleu_draws = scores(bleu, systems[base])
    base_chrf, base_chrf_draws = scores(chrf, systems[base])
    base_sentences = sentence_chrf(systems[base])
    results = [SystemScore(base, base_bleu, base_chrf, None, None, 0, 0, 0, ())]
    for name, outputs in systems.items():
        if name == base:
            continue
        system_bleu, bleu_draws = scores(bleu, outputs)
        system_chrf, chrf_draws = scores(chrf, outputs)
        gains = [s - b for s, b in zip(sentence_chrf(outputs), base_sentences, strict=True)]
        better = sum(g > same_within for g in gains)
        worse = sum(g < -same_within for g in gains)
        up = sorted((i for i in range(n) if gains[i] > 0), key=lambda i: (-gains[i], i))
        down = sorted((i for i in range(n) if gains[i] < 0), key=lambda i: (gains[i], i))
        results.append(
            SystemScore(
                name=name,
                bleu=system_bleu,
                chrf=system_chrf,
                bleu_vs_base=interval(system_bleu, base_bleu, bleu_draws, base_bleu_draws),
                chrf_vs_base=interval(system_chrf, base_chrf, chrf_draws, base_chrf_draws),
                better=better,
                same=n - better - worse,
                worse=worse,
                examples=tuple(Example(i, gains[i]) for i in up[:examples] + down[:examples]),
            )
        )
    return TranslationComparison(
        pairs=n,
        base=base,
        systems=tuple(results),
        bleu_signature=str(bleu.get_signature()),
        chrf_signature=str(chrf.get_signature()),
    )
