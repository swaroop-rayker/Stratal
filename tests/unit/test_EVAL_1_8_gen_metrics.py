"""Strict expected-failure contract tests for EVAL-1.8 owner unit: gen_metrics."""

import pytest

np = pytest.importorskip("numpy")

from stratal.eval.gen_metrics import (  # noqa: E402
    frechet_distance,
    intra_sample_diversity,
    memorization_scores,
)

pytestmark = [pytest.mark.ml, pytest.mark.xfail(strict=True, reason="EVAL-1.8 owner unit stub")]


def test_EVAL_1_8_frechet_distance_gaussians_and_monotonicity() -> None:
    rng = np.random.default_rng(0)
    real = rng.normal(loc=0.0, scale=1.0, size=(200, 16))
    same = real.copy()
    shifted_small = rng.normal(loc=0.5, scale=1.0, size=(200, 16))
    shifted_large = rng.normal(loc=3.0, scale=2.0, size=(200, 16))

    d_same = frechet_distance(real, same)
    d_small = frechet_distance(real, shifted_small)
    d_large = frechet_distance(real, shifted_large)
    assert d_same == pytest.approx(0.0, abs=1e-5)
    assert d_small > 1.0
    assert d_large > d_small


def test_EVAL_1_8_diversity_and_memorization_bounds() -> None:
    collapsed = np.ones((10, 8), dtype=np.float32)
    assert intra_sample_diversity(collapsed) == pytest.approx(0.0, abs=1e-6)

    ortho = np.eye(8, dtype=np.float32)
    assert intra_sample_diversity(ortho) == pytest.approx(1.0, abs=1e-6)

    mem_exact = memorization_scores(ortho, ortho)
    assert mem_exact["mean_nn_sim"] == pytest.approx(1.0, abs=1e-6)
    assert mem_exact["p95_nn_sim"] == pytest.approx(1.0, abs=1e-6)
    assert mem_exact["max_nn_sim"] == pytest.approx(1.0, abs=1e-6)
