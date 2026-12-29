"""Owner unit tests for M19b hybrid VLM retention & evaluation metrics (EVAL-1.10)."""

from __future__ import annotations

import pytest

from stratal.eval.hybrid_metrics import compute_hybrid_retention

_XFAIL = pytest.mark.xfail(strict=True, raises=NotImplementedError)


@_XFAIL
def test_EVAL_1_10_compute_hybrid_retention_classifies_forgetting() -> None:
    no_base = compute_hybrid_retention(1.50, None)
    assert no_base.status == "no_baseline"
    assert no_base.bpb_delta is None

    preserved = compute_hybrid_retention(1.48, 1.46)
    assert preserved.status == "preserved"
    assert preserved.bpb_delta == pytest.approx(0.02, abs=1e-6)

    mild = compute_hybrid_retention(1.60, 1.46)
    assert mild.status == "mild_drift"
    assert mild.bpb_delta == pytest.approx(0.14, abs=1e-6)

    degraded = compute_hybrid_retention(1.80, 1.46)
    assert degraded.status == "degraded"
    assert degraded.bpb_delta == pytest.approx(0.34, abs=1e-6)
