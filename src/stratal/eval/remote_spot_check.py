"""Remote eval & batch-inference spot-check and metric recomputation (EVAL-1.6, RUN-1.15).

Owner unit (ADR-0012, ADR-0035 §6). Pure Python + NumPy (no PyTorch import) so it runs in
``dev``, ``worker-cpu``, and ``worker-gpu``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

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
    raise NotImplementedError("Owner unit EVAL-1.6.AC2: verify_row_key_coverage")


def select_spot_check_keys(
    row_keys: Sequence[str],
    *,
    seed: int,
    sample_size: int = 16,
) -> list[str]:
    """Deterministically sample ``min(sample_size, len(row_keys))`` keys without replacement."""
    raise NotImplementedError("Owner unit EVAL-1.6.AC1: select_spot_check_keys")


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
    """Compare local vs remote predictions on sampled ``row_key``s within cross-GPU tolerances.

    Contract (EVAL-1.6.AC1, RUN-1.15.AC1, ADR-0035 §6):
    - ``classification``: top-1 ``label`` agreement ``>= min_label_agreement`` AND on rows where
      local top-1 vs top-2 margin ``> clear_margin`` (when probabilities are supplied), top-1
      probability diff ``<= max_prob_diff``.
    - ``regression``: finite values and
      ``|local - remote| <= max(1e-2, 0.05 * max(target_std, 1e-6))`` for every sampled row.
    - ``loss``: finite values and
      ``|local - remote| <= max(abs_loss_tol, rel_loss_tol * max(|local|, 1.0))``.
    - ``text``: mean character 1..4-gram F1 similarity ``>= min_text_similarity``.
    """
    raise NotImplementedError("Owner unit EVAL-1.6.AC1: compare_spot_check")


def recompute_metrics_from_rows(
    *,
    task: SpotTask,
    rows: Sequence[Mapping[str, Any]],
    classes: Sequence[str] = (),
) -> dict[str, Any]:
    """Recompute aggregate metrics locally from imported ``per_row`` records (EVAL-1.6.AC2).

    Raises ``ValueError`` on empty rows or non-finite numeric values.
    """
    raise NotImplementedError("Owner unit EVAL-1.6.AC2: recompute_metrics_from_rows")
