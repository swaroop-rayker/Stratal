"""Deterministic fakes for M19b hybrid VLM training, evaluation, and serving (ADR-0012)."""

from __future__ import annotations

from typing import Any


def fake_hybrid_eval_report(
    model_version_id: str,
    *,
    text_bpb: float = 1.48,
    baseline_bpb: float | None = 1.46,
    bleu: float = 19.2,
    cider_d: float = 0.54,
) -> dict[str, Any]:
    delta = None if baseline_bpb is None else round(text_bpb - baseline_bpb, 5)
    status = (
        "no_baseline"
        if delta is None
        else ("preserved" if delta <= 0.05 else ("mild_drift" if delta <= 0.20 else "degraded"))
    )
    return {
        "model_version_id": model_version_id,
        "variant": "hybrid",
        "test_text_bpb": round(text_bpb, 5),
        "test_text_perplexity": 14.1,
        "baseline_text_bpb": baseline_bpb,
        "bpb_delta": delta,
        "forgetting_status": status,
        "bleu": bleu,
        "cider_d": cider_d,
        "clip_score": None,
        "samples": [{"pred": "a red bus on a street", "ref": "a red bus driving"}],
        "text_samples": [{"prompt": "Stratal", "completion": "versions datasets cleanly."}],
        "comparison": [
            {
                "model_version_id": model_version_id,
                "test_text_bpb": round(text_bpb, 5),
                "bleu": bleu,
                "cider_d": cider_d,
            }
        ],
    }
