"""Generative evaluation metrics: Fréchet Distance (FID), diversity & memorization (EVAL-1.8).

Pure NumPy/SciPy (no PyTorch import), so it runs in dev, worker-cpu, and worker-gpu.
Owner unit 👤 (handed to the agent 2026-12-27, ADR-0012).
"""

from typing import Any


def frechet_distance(
    real_features: Any,
    gen_features: Any,
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Distance between two 2-D feature matrices ``(N, D)`` and ``(M, D)``.

    Contract:
    - Computes empirical means ``mu_r, mu_g`` and sample covariances ``cov_r, cov_g`` in float64.
    - Returns ``||mu_r - mu_g||_2^2 + Tr(cov_r + cov_g - 2 * sqrtm(cov_r @ cov_g))``.
    - Identical distributions return ``0.0`` (within ``1e-5``); shifting mean or covariance
      strictly increases the distance; result is always finite and ``>= 0.0``.
    - Raises ``ValueError`` if feature dimensions mismatch or either set has ``< 2`` rows.
    """
    raise NotImplementedError("EVAL-1.8 owner unit: frechet_distance")


def intra_sample_diversity(
    features: Any,
    *,
    max_pairs: int = 10_000,
    seed: int = 0,
) -> float:
    """Mean pairwise cosine distance ``1 - cos(f_i, f_j)`` among generated feature vectors.

    Contract:
    - Identical vectors (total mode collapse) return ``0.0``.
    - Orthogonal unit vectors return ``1.0``.
    - Deterministic for a given ``seed`` when subsampling pairs.
    """
    raise NotImplementedError("EVAL-1.8 owner unit: intra_sample_diversity")


def memorization_scores(
    gen_features: Any,
    train_features: Any,
) -> dict[str, float]:
    """Nearest-neighbor cosine similarity from each generated image to the training set.

    Contract:
    - Returns ``{"mean_nn_sim": float, "p95_nn_sim": float, "max_nn_sim": float}`` in ``[-1, 1]``.
    - If generated features are exact copies of training features, all three equal ``1.0``.
    """
    raise NotImplementedError("EVAL-1.8 owner unit: memorization_scores")
