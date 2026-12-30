"""Contract tests for owner unit ``adapter_compare_metrics`` (EVAL-1.5)."""

import math

import pytest

from stratal.eval.adapter_eval import (
    compare_classification,
    compare_regression,
    compare_token_loss,
    paired_bootstrap_ci,
)

pytestmark = pytest.mark.xfail(strict=True, reason="owner unit stub")


def test_EVAL_1_5_paired_bootstrap_deterministic_and_exact() -> None:
    base = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    adapter = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    r1 = paired_bootstrap_ci(base, adapter, resamples=500, seed=42, higher_is_better=True)
    r2 = paired_bootstrap_ci(base, adapter, resamples=500, seed=42, higher_is_better=True)
    assert r1 == r2
    assert math.isclose(r1.delta, 0.5, abs_tol=1e-9)
    assert r1.better == 4 and r1.same == 4 and r1.worse == 0
    assert r1.ci_low > 0.0
    assert r1.improved is True


def test_EVAL_1_5_compare_classification_metrics_and_counts() -> None:
    truth = ["cat", "dog", "cat", "dog", "cat", "dog"]
    base = ["cat", "cat", "dog", "cat", "cat", "cat"]
    adapter = ["cat", "dog", "cat", "dog", "cat", "cat"]
    res = compare_classification(truth, base, adapter, labels=["cat", "dog"], seed=0)
    assert res.task == "classification"
    assert res.primary_metric == "macro_f1"
    assert res.adapter_metrics["macro_f1"] > res.base_metrics["macro_f1"]
    assert res.better == 3 and res.same == 3 and res.worse == 0
    assert res.improved is True


def test_EVAL_1_5_compare_regression_lower_rmse_is_better() -> None:
    truth = [1.0, 2.0, 3.0, 4.0, 5.0]
    base = [3.0, 4.0, 5.0, 6.0, 7.0]  # error 2.0 everywhere
    adapter = [1.1, 2.1, 3.1, 4.1, 5.1]  # error 0.1 everywhere
    res = compare_regression(truth, base, adapter, seed=0)
    assert res.task == "regression"
    assert res.primary_metric == "rmse"
    assert res.higher_is_better is False
    assert math.isclose(res.base_metrics["rmse"], 2.0, abs_tol=1e-6)
    assert math.isclose(res.adapter_metrics["rmse"], 0.1, abs_tol=1e-6)
    assert res.delta < 0.0
    assert res.better == 5 and res.worse == 0
    assert res.improved is True


def test_EVAL_1_5_compare_token_loss_weighted_and_perplexity() -> None:
    res = compare_token_loss(
        [3.0, 2.5, 2.8, 3.2],
        [1.5, 1.4, 1.6, 1.5],
        token_counts=[10, 20, 10, 10],
        seed=0,
    )
    assert res.task == "lm"
    assert res.primary_metric == "held_out_loss"
    assert res.adapter_metrics["held_out_loss"] < res.base_metrics["held_out_loss"]
    assert res.adapter_metrics["perplexity"] < res.base_metrics["perplexity"]
    assert res.better == 4 and res.worse == 0
    assert res.improved is True
