"""Pure-Python/NumPy base-vs-adapter paired evaluation & bootstrap CIs (EVAL-1.5).

Owner unit (ADR-0012, ADR-0034). Runs in ``api``, ``dev``, and workers without PyTorch.

Contract:
- ``paired_bootstrap_ci(base_scores, adapter_scores, *, resamples=1000, seed=0,
  higher_is_better=True)`` computes the mean paired delta (``adapter - base``), a seeded
  95 % percentile bootstrap confidence interval ``(ci_low, ci_high)``, and per-item
  ``better`` / ``same`` / ``worse`` counts (exact tie within ``1e-12``).
- ``compare_classification(truth, base_preds, adapter_preds, *, labels, seed=0,
  base_head_untrained=False)`` computes accuracy, macro F1, per-class F1, confusion
  matrices, paired accuracy & macro-F1 bootstrap CIs, and better/same/worse item counts.
- ``compare_regression(truth, base_preds, adapter_preds, *, seed=0,
  base_head_untrained=False)`` computes RMSE, MAE, R², paired ``delta_rmse`` with 95 %
  bootstrap CI (negative = improvement), and better/same/worse item counts (lower squared
  error = better).
- ``compare_token_loss(base_losses, adapter_losses, *, token_counts, seed=0)`` computes
  token-weighted base/adapter loss & perplexity, paired per-item delta & 95 % CI, and
  better/same/worse counts (lower loss = better).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PairedBootstrap:
    """Paired base-vs-adapter difference summary on identical test items."""

    delta: float
    ci_low: float
    ci_high: float
    better: int
    same: int
    worse: int
    improved: bool


@dataclass(frozen=True)
class AdapterComparison:
    """Structured ``adapter_eval`` report body persisted in ``eval_reports.report``."""

    task: str
    primary_metric: str
    higher_is_better: bool
    rows: int
    base_metrics: dict[str, Any]
    adapter_metrics: dict[str, Any]
    delta: float
    ci_low: float
    ci_high: float
    better: int
    same: int
    worse: int
    improved: bool
    base_head_untrained: bool = False

    def to_report(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "primary_metric": self.primary_metric,
            "higher_is_better": self.higher_is_better,
            "rows": self.rows,
            "base": self.base_metrics,
            "adapter": self.adapter_metrics,
            "delta": self.delta,
            "ci_95": [self.ci_low, self.ci_high],
            "better": self.better,
            "same": self.same,
            "worse": self.worse,
            "improved": self.improved,
            "base_head_untrained": self.base_head_untrained,
        }


def paired_bootstrap_ci(
    base_scores: Sequence[float],
    adapter_scores: Sequence[float],
    *,
    resamples: int = 1000,
    seed: int = 0,
    higher_is_better: bool = True,
) -> PairedBootstrap:
    """Compute paired mean delta, seeded 95 % bootstrap CI, and better/same/worse counts."""
    raise NotImplementedError("owner unit: paired_bootstrap_ci")


def compare_classification(
    truth: Sequence[str],
    base_preds: Sequence[str],
    adapter_preds: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    resamples: int = 1000,
    seed: int = 0,
    base_head_untrained: bool = False,
) -> AdapterComparison:
    """Evaluate base vs adapter classification predictions on identical test rows."""
    raise NotImplementedError("owner unit: compare_classification")


def compare_regression(
    truth: Sequence[float],
    base_preds: Sequence[float],
    adapter_preds: Sequence[float],
    *,
    resamples: int = 1000,
    seed: int = 0,
    base_head_untrained: bool = False,
) -> AdapterComparison:
    """Evaluate base vs adapter regression predictions on identical test rows."""
    raise NotImplementedError("owner unit: compare_regression")


def compare_token_loss(
    base_losses: Sequence[float],
    adapter_losses: Sequence[float],
    *,
    token_counts: Sequence[int] | None = None,
    resamples: int = 1000,
    seed: int = 0,
) -> AdapterComparison:
    """Evaluate base vs adapter per-item cross-entropy losses on identical test rows."""
    raise NotImplementedError("owner unit: compare_token_loss")
