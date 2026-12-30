"""Owner unit (EVAL-1.10, ADR-0033 Addendum A): Hybrid VLM retention & dual-modality metrics.

Implemented by the agent at the owner's request (2026-12-29, ADR-0012).
Pure Python so ``api`` and ``dev`` can import and test without PyTorch or NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ForgettingStatus = Literal["preserved", "mild_drift", "degraded", "no_baseline"]


@dataclass(frozen=True)
class HybridRetention:
    """Text/knowledge retention relative to a text-only baseline on the same split."""

    text_bpb: float
    baseline_bpb: float | None
    bpb_delta: float | None
    status: ForgettingStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_text_bpb": round(self.text_bpb, 5),
            "baseline_text_bpb": (
                round(self.baseline_bpb, 5) if self.baseline_bpb is not None else None
            ),
            "bpb_delta": round(self.bpb_delta, 5) if self.bpb_delta is not None else None,
            "forgetting_status": self.status,
        }


def compute_hybrid_retention(
    text_bpb: float,
    baseline_bpb: float | None = None,
    *,
    preserved_threshold: float = 0.05,
    drift_threshold: float = 0.20,
) -> HybridRetention:
    """Classify catastrophic forgetting by ``bpb_delta = text_bpb - baseline_bpb``.

    - ``baseline_bpb is None`` -> ``"no_baseline"``
    - ``bpb_delta <= preserved_threshold`` -> ``"preserved"``
    - ``bpb_delta <= drift_threshold`` -> ``"mild_drift"``
    - ``bpb_delta > drift_threshold`` -> ``"degraded"``
    """
    tb = float(text_bpb)
    if baseline_bpb is None:
        return HybridRetention(text_bpb=tb, baseline_bpb=None, bpb_delta=None, status="no_baseline")
    bb = float(baseline_bpb)
    delta = tb - bb
    if delta <= preserved_threshold:
        status: ForgettingStatus = "preserved"
    elif delta <= drift_threshold:
        status = "mild_drift"
    else:
        status = "degraded"
    return HybridRetention(text_bpb=tb, baseline_bpb=bb, bpb_delta=delta, status=status)
