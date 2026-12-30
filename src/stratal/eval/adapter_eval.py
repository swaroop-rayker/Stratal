"""Pure-Python/NumPy base-vs-adapter paired evaluation & bootstrap CIs (EVAL-1.5).

Owner unit (ADR-0012, ADR-0034), implemented by the agent at the owner's request
(2026-12-30). Runs in ``api``, ``dev``, and workers without PyTorch.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

TIE_EPS = 1e-12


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


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _bootstrap_interval(
    n: int,
    stat: Callable[[list[int]], float],
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    if n <= 1 or resamples <= 0:
        val = stat(list(range(n))) if n > 0 else 0.0
        return (val, val)
    rng = random.Random(seed)
    samples = sorted(stat([rng.randrange(n) for _ in range(n)]) for _ in range(resamples))
    return (_percentile(samples, 0.025), _percentile(samples, 0.975))


def _item_counts(
    base_scores: Sequence[float],
    adapter_scores: Sequence[float],
    *,
    higher_is_better: bool,
) -> tuple[int, int, int]:
    better = same = worse = 0
    for b, a in zip(base_scores, adapter_scores, strict=True):
        diff = a - b
        if abs(diff) <= TIE_EPS:
            same += 1
        elif (diff > 0) == higher_is_better:
            better += 1
        else:
            worse += 1
    return better, same, worse


def paired_bootstrap_ci(
    base_scores: Sequence[float],
    adapter_scores: Sequence[float],
    *,
    resamples: int = 1000,
    seed: int = 0,
    higher_is_better: bool = True,
) -> PairedBootstrap:
    """Compute paired mean delta, seeded 95 % bootstrap CI, and better/same/worse counts."""
    if len(base_scores) != len(adapter_scores):
        raise ValueError("base_scores and adapter_scores must have the same length.")
    if not base_scores:
        raise ValueError("Cannot compute paired bootstrap on empty inputs.")
    diffs = [float(a) - float(b) for b, a in zip(base_scores, adapter_scores, strict=True)]
    n = len(diffs)
    delta = sum(diffs) / n
    ci_low, ci_high = _bootstrap_interval(
        n, lambda idxs: sum(diffs[i] for i in idxs) / n, resamples=resamples, seed=seed
    )
    better, same, worse = _item_counts(
        base_scores, adapter_scores, higher_is_better=higher_is_better
    )
    improved = (delta > TIE_EPS) if higher_is_better else (delta < -TIE_EPS)
    return PairedBootstrap(
        delta=round(delta, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        better=better,
        same=same,
        worse=worse,
        improved=improved,
    )


def _classification_stats(
    truth: Sequence[str],
    preds: Sequence[str],
    label_list: Sequence[str],
) -> dict[str, Any]:
    n = len(truth)
    idx = {label: i for i, label in enumerate(label_list)}
    k = len(label_list)
    matrix = [[0] * k for _ in range(k)]
    correct = 0
    for t, p in zip(truth, preds, strict=True):
        if t == p:
            correct += 1
        if t in idx and p in idx:
            matrix[idx[t]][idx[p]] += 1
    per_class_f1: dict[str, float] = {}
    for i, label in enumerate(label_list):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(k)) - tp
        fn = sum(matrix[i][c] for c in range(k)) - tp
        denom = 2 * tp + fp + fn
        per_class_f1[label] = round((2 * tp / denom) if denom > 0 else 0.0, 6)
    macro_f1 = sum(per_class_f1.values()) / max(1, len(per_class_f1))
    accuracy = correct / max(1, n)
    return {
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class_f1": per_class_f1,
        "confusion_matrix": matrix,
        "labels": list(label_list),
    }


def _macro_f1_indexed(
    truth: Sequence[str],
    preds: Sequence[str],
    label_list: Sequence[str],
    idxs: Sequence[int],
) -> float:
    k = len(label_list)
    lmap = {label: i for i, label in enumerate(label_list)}
    tp = [0] * k
    fp = [0] * k
    fn = [0] * k
    for i in idxs:
        t = lmap[truth[i]]
        p = lmap[preds[i]]
        if t == p:
            tp[t] += 1
        else:
            fn[t] += 1
            fp[p] += 1
    total = 0.0
    for c in range(k):
        denom = 2 * tp[c] + fp[c] + fn[c]
        if denom > 0:
            total += 2 * tp[c] / denom
    return total / max(1, k)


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
    n = len(truth)
    if not (n and len(base_preds) == n and len(adapter_preds) == n):
        raise ValueError("truth, base_preds, and adapter_preds must be non-empty and equal length.")
    label_list = (
        list(labels) if labels is not None else sorted({*truth, *base_preds, *adapter_preds})
    )
    # Ensure every observed label is present in label_list for safe indexing.
    for extra in sorted({*truth, *base_preds, *adapter_preds} - set(label_list)):
        label_list.append(extra)

    base_stats = _classification_stats(truth, base_preds, label_list)
    adapter_stats = _classification_stats(truth, adapter_preds, label_list)
    delta = float(adapter_stats["macro_f1"]) - float(base_stats["macro_f1"])
    ci_low, ci_high = _bootstrap_interval(
        n,
        lambda idxs: (
            _macro_f1_indexed(truth, adapter_preds, label_list, idxs)
            - _macro_f1_indexed(truth, base_preds, label_list, idxs)
        ),
        resamples=resamples,
        seed=seed,
    )
    base_hits = [1.0 if p == t else 0.0 for t, p in zip(truth, base_preds, strict=True)]
    adapter_hits = [1.0 if p == t else 0.0 for t, p in zip(truth, adapter_preds, strict=True)]
    better, same, worse = _item_counts(base_hits, adapter_hits, higher_is_better=True)
    return AdapterComparison(
        task="classification",
        primary_metric="macro_f1",
        higher_is_better=True,
        rows=n,
        base_metrics=base_stats,
        adapter_metrics=adapter_stats,
        delta=round(delta, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        better=better,
        same=same,
        worse=worse,
        improved=delta > TIE_EPS,
        base_head_untrained=base_head_untrained,
    )


def _regression_stats(truth: Sequence[float], preds: Sequence[float]) -> dict[str, Any]:
    n = len(truth)
    errs = [float(p) - float(t) for t, p in zip(truth, preds, strict=True)]
    mse = sum(e * e for e in errs) / n
    rmse = math.sqrt(mse)
    mae = sum(abs(e) for e in errs) / n
    mean_t = sum(float(t) for t in truth) / n
    ss_tot = sum((float(t) - mean_t) ** 2 for t in truth)
    ss_res = sum(e * e for e in errs)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > TIE_EPS else 0.0
    return {
        "rmse": round(rmse, 6),
        "mse": round(mse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
    }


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
    n = len(truth)
    if not (n and len(base_preds) == n and len(adapter_preds) == n):
        raise ValueError("truth, base_preds, and adapter_preds must be non-empty and equal length.")
    base_stats = _regression_stats(truth, base_preds)
    adapter_stats = _regression_stats(truth, adapter_preds)
    base_sq = [(float(p) - float(t)) ** 2 for t, p in zip(truth, base_preds, strict=True)]
    adapter_sq = [(float(p) - float(t)) ** 2 for t, p in zip(truth, adapter_preds, strict=True)]
    delta = float(adapter_stats["rmse"]) - float(base_stats["rmse"])
    ci_low, ci_high = _bootstrap_interval(
        n,
        lambda idxs: (
            math.sqrt(sum(adapter_sq[i] for i in idxs) / n)
            - math.sqrt(sum(base_sq[i] for i in idxs) / n)
        ),
        resamples=resamples,
        seed=seed,
    )
    better, same, worse = _item_counts(base_sq, adapter_sq, higher_is_better=False)
    return AdapterComparison(
        task="regression",
        primary_metric="rmse",
        higher_is_better=False,
        rows=n,
        base_metrics=base_stats,
        adapter_metrics=adapter_stats,
        delta=round(delta, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        better=better,
        same=same,
        worse=worse,
        improved=delta < -TIE_EPS,
        base_head_untrained=base_head_untrained,
    )


def compare_token_loss(
    base_losses: Sequence[float],
    adapter_losses: Sequence[float],
    *,
    token_counts: Sequence[int] | None = None,
    resamples: int = 1000,
    seed: int = 0,
) -> AdapterComparison:
    """Evaluate base vs adapter per-item cross-entropy losses on identical test rows."""
    n = len(base_losses)
    if not (n and len(adapter_losses) == n):
        raise ValueError("base_losses and adapter_losses must be non-empty and equal length.")
    weights = [max(1, int(c)) for c in token_counts] if token_counts is not None else [1] * n
    if len(weights) != n:
        raise ValueError("token_counts length must match losses.")
    total_tokens = sum(weights)

    def _weighted(vals: Sequence[float], idxs: Sequence[int]) -> float:
        w_sum = sum(weights[i] for i in idxs)
        return sum(float(vals[i]) * weights[i] for i in idxs) / max(1, w_sum)

    all_idxs = list(range(n))
    base_mean = _weighted(base_losses, all_idxs)
    adapter_mean = _weighted(adapter_losses, all_idxs)
    delta = adapter_mean - base_mean
    ci_low, ci_high = _bootstrap_interval(
        n,
        lambda idxs: _weighted(adapter_losses, idxs) - _weighted(base_losses, idxs),
        resamples=resamples,
        seed=seed,
    )
    better, same, worse = _item_counts(base_losses, adapter_losses, higher_is_better=False)
    return AdapterComparison(
        task="lm",
        primary_metric="held_out_loss",
        higher_is_better=False,
        rows=n,
        base_metrics={
            "held_out_loss": round(base_mean, 6),
            "perplexity": round(math.exp(min(base_mean, 50.0)), 4),
            "tokens": total_tokens,
        },
        adapter_metrics={
            "held_out_loss": round(adapter_mean, 6),
            "perplexity": round(math.exp(min(adapter_mean, 50.0)), 4),
            "tokens": total_tokens,
        },
        delta=round(delta, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        better=better,
        same=same,
        worse=worse,
        improved=delta < -TIE_EPS,
        base_head_untrained=False,
    )
