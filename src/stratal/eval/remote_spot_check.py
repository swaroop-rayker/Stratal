"""Remote eval & batch-inference spot-check and metric recomputation (EVAL-1.6, RUN-1.15).

Owner unit (ADR-0012, ADR-0035 §6), implemented by the agent at the owner's request
(2026-12-31). Pure Python stdlib (zero NumPy/PyTorch import) so it runs cleanly in ``api``,
``dev``, ``worker-cpu``, and ``worker-gpu``.
"""

from __future__ import annotations

import importlib
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

SpotTask = Literal["classification", "regression", "loss", "text"]
SpotStatus = Literal["passed", "failed", "skipped_too_large_for_local"]


@dataclass(frozen=True)
class SpotCheckResult:
    """Outcome of comparing a deterministic local sample against remote per-row outputs."""

    passed: bool
    status: SpotStatus
    task: SpotTask
    sample_size: int
    matched_count: int
    agreement_rate: float
    max_abs_diff: float
    tolerance: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "status": self.status,
            "task": self.task,
            "sample_size": self.sample_size,
            "matched_count": self.matched_count,
            "agreement_rate": round(self.agreement_rate, 6),
            "max_abs_diff": round(self.max_abs_diff, 6),
            "tolerance": round(self.tolerance, 6),
            "detail": self.detail,
        }


def verify_row_key_coverage(
    expected_keys: Sequence[str],
    actual_keys: Sequence[str],
) -> tuple[bool, str]:
    """Verify exact 1-to-1 ``row_key`` coverage with zero duplicates (EVAL-1.6.AC2)."""
    if not expected_keys:
        return False, "Expected split has zero rows."
    exp_counts = Counter(expected_keys)
    act_counts = Counter(actual_keys)
    dups = sorted(k for k, count in act_counts.items() if count > 1)
    if dups:
        return False, f"Duplicate row_key in remote result: {dups[0]!r} ({len(dups)} duplicates)."
    exp_set = set(exp_counts)
    act_set = set(act_counts)
    missing = sorted(exp_set - act_set)
    extra = sorted(act_set - exp_set)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"{len(missing)} missing (first: {missing[0]!r})")
        if extra:
            parts.append(f"{len(extra)} unexpected (first: {extra[0]!r})")
        return False, "row_key mismatch against split: " + ", ".join(parts) + "."
    return True, f"All {len(exp_set):,} row_keys verified."


def select_spot_check_keys(
    row_keys: Sequence[str],
    *,
    seed: int,
    sample_size: int = 16,
) -> list[str]:
    """Deterministically sample ``min(sample_size, len(row_keys))`` keys without replacement."""
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if not row_keys:
        raise ValueError("row_keys cannot be empty.")
    unique_sorted = sorted(set(row_keys))
    if len(unique_sorted) != len(row_keys):
        raise ValueError("row_keys contains duplicates.")
    count = min(sample_size, len(unique_sorted))
    rng = random.Random(seed)
    return rng.sample(unique_sorted, count)


def _float_of(row: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if key in row and row[key] is not None:
            val = float(row[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value for {key!r}: {row[key]!r}")
            return val
    raise KeyError(f"Missing numeric field (tried {keys}).")


def _char_ngram_f1(a: str, b: str, max_n: int = 4) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    scores: list[float] = []
    for n in range(1, max_n + 1):
        if len(a) < n or len(b) < n:
            if n == 1:
                scores.append(0.0)
            continue
        ca = Counter(a[i : i + n] for i in range(len(a) - n + 1))
        cb = Counter(b[i : i + n] for i in range(len(b) - n + 1))
        overlap = sum((ca & cb).values())
        if overlap == 0:
            scores.append(0.0)
            continue
        prec = overlap / sum(cb.values())
        rec = overlap / sum(ca.values())
        scores.append(2.0 * prec * rec / (prec + rec))
    return sum(scores) / len(scores) if scores else 0.0


def compare_spot_check(
    *,
    task: SpotTask,
    local_rows: Mapping[str, Mapping[str, Any]],
    remote_rows: Mapping[str, Mapping[str, Any]],
    target_std: float = 1.0,
    min_label_agreement: float = 0.90,
    max_prob_diff: float = 0.05,
    clear_margin: float = 0.15,
    rel_loss_tol: float = 0.05,
    abs_loss_tol: float = 0.05,
    min_text_similarity: float = 0.90,
) -> SpotCheckResult:
    """Compare local vs remote predictions on sampled ``row_key``s within cross-GPU tolerances."""
    if not local_rows:
        raise ValueError("local_rows cannot be empty.")
    keys = sorted(local_rows)
    missing = [k for k in keys if k not in remote_rows]
    if missing:
        return SpotCheckResult(
            passed=False,
            status="failed",
            task=task,
            sample_size=len(keys),
            matched_count=0,
            agreement_rate=0.0,
            max_abs_diff=float("inf"),
            tolerance=0.0,
            detail=f"Remote output missing sampled row_key {missing[0]!r}.",
        )

    n = len(keys)
    if task == "classification":
        label_matches = 0
        max_diff = 0.0
        prob_failures = 0
        for key in keys:
            loc = local_rows[key]
            rem = remote_rows[key]
            loc_label = str(loc.get("label") if "label" in loc else loc.get("prediction", ""))
            rem_label = str(rem.get("label") if "label" in rem else rem.get("prediction", ""))
            if loc_label == rem_label:
                label_matches += 1
            loc_probs = loc.get("probs") or loc.get("probabilities")
            rem_probs = rem.get("probs") or rem.get("probabilities")
            if isinstance(loc_probs, Sequence) and isinstance(rem_probs, Sequence):
                lp = [float(x) for x in cast(Sequence[Any], loc_probs)]
                rp = [float(x) for x in cast(Sequence[Any], rem_probs)]
                if len(lp) == len(rp) and lp:
                    if not all(math.isfinite(x) for x in (*lp, *rp)):
                        return SpotCheckResult(
                            passed=False,
                            status="failed",
                            task=task,
                            sample_size=n,
                            matched_count=0,
                            agreement_rate=0.0,
                            max_abs_diff=float("inf"),
                            tolerance=max_prob_diff,
                            detail=f"Non-finite probability on row {key!r}.",
                        )
                    top_idx = max(range(len(lp)), key=lambda idx: lp[idx])
                    sorted_lp = sorted(lp, reverse=True)
                    margin = sorted_lp[0] - (sorted_lp[1] if len(sorted_lp) > 1 else 0.0)
                    diff = abs(lp[top_idx] - rp[top_idx])
                    max_diff = max(max_diff, diff)
                    if margin > clear_margin and diff > max_prob_diff:
                        prob_failures += 1

        rate = label_matches / n
        passed = (rate >= min_label_agreement) and (prob_failures == 0)
        detail = (
            f"Matched {label_matches}/{n} labels ({rate * 100:.1f}%, "
            f"min {min_label_agreement * 100:.1f}%), max prob Δ {max_diff:.4f} "
            f"(tol {max_prob_diff:.4f}, {prob_failures} margin violations)."
        )
        return SpotCheckResult(
            passed=passed,
            status="passed" if passed else "failed",
            task=task,
            sample_size=n,
            matched_count=label_matches,
            agreement_rate=rate,
            max_abs_diff=max_diff,
            tolerance=max_prob_diff,
            detail=detail,
        )

    if task == "regression":
        tol = max(1e-2, 0.05 * max(float(target_std), 1e-6))
        matched = 0
        max_diff = 0.0
        try:
            for key in keys:
                lv = _float_of(local_rows[key], "prediction", "value")
                rv = _float_of(remote_rows[key], "prediction", "value")
                diff = abs(lv - rv)
                max_diff = max(max_diff, diff)
                if diff <= tol:
                    matched += 1
        except (KeyError, ValueError) as exc:
            return SpotCheckResult(
                passed=False,
                status="failed",
                task=task,
                sample_size=n,
                matched_count=0,
                agreement_rate=0.0,
                max_abs_diff=float("inf"),
                tolerance=tol,
                detail=str(exc),
            )
        passed = matched == n
        return SpotCheckResult(
            passed=passed,
            status="passed" if passed else "failed",
            task=task,
            sample_size=n,
            matched_count=matched,
            agreement_rate=matched / n,
            max_abs_diff=max_diff,
            tolerance=tol,
            detail=f"{matched}/{n} regression rows within tol {tol:.4f} (max Δ {max_diff:.4f}).",
        )

    if task == "loss":
        matched = 0
        max_diff = 0.0
        try:
            for key in keys:
                lv = _float_of(local_rows[key], "loss", "nll")
                rv = _float_of(remote_rows[key], "loss", "nll")
                diff = abs(lv - rv)
                row_tol = max(abs_loss_tol, rel_loss_tol * max(abs(lv), 1.0))
                max_diff = max(max_diff, diff)
                if diff <= row_tol:
                    matched += 1
        except (KeyError, ValueError) as exc:
            return SpotCheckResult(
                passed=False,
                status="failed",
                task=task,
                sample_size=n,
                matched_count=0,
                agreement_rate=0.0,
                max_abs_diff=float("inf"),
                tolerance=abs_loss_tol,
                detail=str(exc),
            )
        passed = matched == n
        return SpotCheckResult(
            passed=passed,
            status="passed" if passed else "failed",
            task=task,
            sample_size=n,
            matched_count=matched,
            agreement_rate=matched / n,
            max_abs_diff=max_diff,
            tolerance=rel_loss_tol,
            detail=(
                f"{matched}/{n} per-row losses within {rel_loss_tol * 100:.1f}% tol "
                f"(max Δ {max_diff:.4f})."
            ),
        )

    if task == "text":
        sims: list[float] = []
        matched = 0
        for key in keys:
            lt = str(local_rows[key].get("text") or local_rows[key].get("prediction") or "")
            rt = str(remote_rows[key].get("text") or remote_rows[key].get("prediction") or "")
            sim = _char_ngram_f1(lt, rt)
            sims.append(sim)
            if sim >= min_text_similarity:
                matched += 1
        mean_sim = sum(sims) / n
        max_diff = 1.0 - min(sims)
        passed = mean_sim >= min_text_similarity
        return SpotCheckResult(
            passed=passed,
            status="passed" if passed else "failed",
            task=task,
            sample_size=n,
            matched_count=matched,
            agreement_rate=mean_sim,
            max_abs_diff=max_diff,
            tolerance=1.0 - min_text_similarity,
            detail=(
                f"Mean char-F1 similarity {mean_sim:.4f} across {n} rows "
                f"(min {min_text_similarity:.4f})."
            ),
        )

    raise ValueError(f"Unsupported spot-check task {task!r}.")


def _macro_and_per_class_f1(
    targets: Sequence[str],
    preds: Sequence[str],
    label_list: Sequence[str],
) -> tuple[float, dict[str, float], list[list[int]]]:
    idx_of = {c: i for i, c in enumerate(label_list)}
    k = len(label_list)
    cm = [[0 for _ in range(k)] for _ in range(k)]
    for t, p in zip(targets, preds, strict=True):
        if t in idx_of and p in idx_of:
            cm[idx_of[t]][idx_of[p]] += 1
    per_class: dict[str, float] = {}
    for i, label in enumerate(label_list):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k) if r != i)
        fn = sum(cm[i][c] for c in range(k) if c != i)
        denom = 2 * tp + fp + fn
        per_class[label] = round((2.0 * tp / denom) if denom > 0 else 0.0, 6)
    macro = sum(per_class.values()) / k if k > 0 else 0.0
    return round(macro, 6), per_class, cm


def recompute_metrics_from_rows(
    *,
    task: SpotTask,
    rows: Sequence[Mapping[str, Any]],
    classes: Sequence[str] = (),
) -> dict[str, Any]:
    """Recompute aggregate metrics locally from imported ``per_row`` records (EVAL-1.6.AC2)."""
    if not rows:
        raise ValueError("rows cannot be empty.")
    n = len(rows)

    if task == "classification":
        targets = [str(r["target"]) for r in rows]
        preds = [str(r["prediction"]) for r in rows]
        label_list = list(classes) if classes else sorted(set(targets) | set(preds))
        correct = sum(1 for t, p in zip(targets, preds, strict=True) if t == p)
        acc = round(correct / n, 6)
        macro_f1, per_class, cm = _macro_and_per_class_f1(targets, preds, label_list)
        out: dict[str, Any] = {
            "n": n,
            "classes": label_list,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "per_class_f1": per_class,
            "confusion_matrix": cm,
        }
        if any("base_prediction" in r and r["base_prediction"] is not None for r in rows):
            base_preds = [str(r["base_prediction"]) for r in rows]
            base_acc = round(
                sum(1 for t, bp in zip(targets, base_preds, strict=True) if t == bp) / n, 6
            )
            base_f1, _, _ = _macro_and_per_class_f1(targets, base_preds, label_list)
            better = same = worse = 0
            for t, p, bp in zip(targets, preds, base_preds, strict=True):
                ft_ok = int(p == t)
                bs_ok = int(bp == t)
                if ft_ok > bs_ok:
                    better += 1
                elif ft_ok < bs_ok:
                    worse += 1
                else:
                    same += 1
            out.update(
                {
                    "base_accuracy": base_acc,
                    "base_macro_f1": base_f1,
                    "delta_accuracy": round(acc - base_acc, 6),
                    "delta_macro_f1": round(macro_f1 - base_f1, 6),
                    "better": better,
                    "same": same,
                    "worse": worse,
                }
            )
        return out

    if task == "regression":
        y_true = [_float_of(r, "target") for r in rows]
        y_pred = [_float_of(r, "prediction", "value") for r in rows]
        errs = [p - t for t, p in zip(y_true, y_pred, strict=True)]
        sq_errs = [e * e for e in errs]
        mse = sum(sq_errs) / n
        rmse = math.sqrt(mse)
        mae = sum(abs(e) for e in errs) / n
        mean_y = sum(y_true) / n
        ss_tot = sum((t - mean_y) ** 2 for t in y_true)
        r2 = (1.0 - sum(sq_errs) / ss_tot) if ss_tot > 0 else 0.0
        out = {
            "n": n,
            "mse": round(mse, 6),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "r2": round(r2, 6),
        }
        if any("base_prediction" in r and r["base_prediction"] is not None for r in rows):
            y_base = [_float_of(r, "base_prediction") for r in rows]
            base_sq = [(b - t) ** 2 for t, b in zip(y_true, y_base, strict=True)]
            base_rmse = math.sqrt(sum(base_sq) / n)
            better = same = worse = 0
            for e, t, b in zip(errs, y_true, y_base, strict=True):
                ft_e = abs(e)
                bs_e = abs(b - t)
                if ft_e + 1e-9 < bs_e:
                    better += 1
                elif ft_e > bs_e + 1e-9:
                    worse += 1
                else:
                    same += 1
            out.update(
                {
                    "base_rmse": round(base_rmse, 6),
                    "delta_rmse": round(rmse - base_rmse, 6),
                    "better": better,
                    "same": same,
                    "worse": worse,
                }
            )
        return out

    if task == "loss":
        losses = [_float_of(r, "loss", "nll") for r in rows]
        tokens: list[float] = []
        for r in rows:
            tok = max(1.0, float(r.get("tokens", 1)))
            if not math.isfinite(tok):
                raise ValueError("Non-finite token count.")
            tokens.append(tok)
        total_tok = sum(tokens)
        mean_loss = sum(lv * tk for lv, tk in zip(losses, tokens, strict=True)) / total_tok
        ppl = math.exp(min(mean_loss, 50.0))
        out = {
            "n": n,
            "held_out_loss": round(mean_loss, 6),
            "perplexity": round(ppl, 6),
        }
        if any("base_loss" in r and r["base_loss"] is not None for r in rows):
            base_losses = [_float_of(r, "base_loss") for r in rows]
            base_mean = sum(bl * tk for bl, tk in zip(base_losses, tokens, strict=True)) / total_tok
            better = sum(1 for lv, bl in zip(losses, base_losses, strict=True) if lv + 1e-6 < bl)
            worse = sum(1 for lv, bl in zip(losses, base_losses, strict=True) if lv > bl + 1e-6)
            same = n - better - worse
            out.update(
                {
                    "base_held_out_loss": round(base_mean, 6),
                    "base_perplexity": round(math.exp(min(base_mean, 50.0)), 6),
                    "delta_loss": round(mean_loss - base_mean, 6),
                    "better": better,
                    "same": same,
                    "worse": worse,
                }
            )
        return out

    if task == "text":
        targets_txt = [str(r.get("target") or "") for r in rows]
        preds_txt = [str(r.get("prediction") or r.get("text") or "") for r in rows]
        exact = sum(1 for t, p in zip(targets_txt, preds_txt, strict=True) if t == p) / n
        char_f1 = sum(_char_ngram_f1(t, p) for t, p in zip(targets_txt, preds_txt, strict=True)) / n
        out = {
            "n": n,
            "exact_match": round(exact, 6),
            "mean_char_f1": round(char_f1, 6),
        }
        try:
            sacrebleu: Any = importlib.import_module("sacrebleu")
            bleu = float(sacrebleu.corpus_bleu(preds_txt, [targets_txt]).score)
            chrf = float(sacrebleu.corpus_chrf(preds_txt, [targets_txt]).score)
            out["bleu"] = round(bleu, 4)
            out["chrf"] = round(chrf, 4)
        except Exception:
            pass
        return out

    raise ValueError(f"Unsupported task {task!r}.")
