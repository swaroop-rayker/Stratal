# pyright: basic, reportMissingImports=false
# NumPy and SciPy are installed in the CPU and GPU worker images, not in dev/api.
"""Generative evaluation metrics: Fréchet Distance (FID), diversity & memorization (EVAL-1.8).

Pure NumPy/SciPy (no PyTorch import), so it runs in dev, worker-cpu, and worker-gpu.
Owner unit 👤 (implemented by the agent at the owner's request, 2026-12-27, ADR-0012).
"""

from typing import Any


def frechet_distance(
    real_features: Any,
    gen_features: Any,
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Distance between two 2-D feature matrices ``(N, D)`` and ``(M, D)``."""
    import numpy as np

    r = np.asarray(real_features, dtype=np.float64)
    g = np.asarray(gen_features, dtype=np.float64)
    if r.ndim != 2 or g.ndim != 2:
        raise ValueError(f"Expected 2-D feature matrices, got {r.shape} and {g.shape}")
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"Feature dimensions differ: {r.shape[1]} vs {g.shape[1]}")
    if r.shape[0] < 2 or g.shape[0] < 2:
        raise ValueError("Need at least 2 samples in each set to compute covariance")

    mu_r = np.mean(r, axis=0)
    mu_g = np.mean(g, axis=0)
    cov_r = np.cov(r, rowvar=False)
    cov_g = np.cov(g, rowvar=False)
    if cov_r.ndim == 0:
        cov_r = cov_r.reshape(1, 1)
        cov_g = cov_g.reshape(1, 1)

    diff = mu_r - mu_g
    # Symmetric PSD trace identity:
    # Tr((Sigma_r Sigma_g)^{1/2}) = sum(sqrt(eigvalsh(S_r^{1/2} S_g S_r^{1/2}))).
    # Guaranteed real, numerically stable even for rank-deficient covariances, and pure NumPy.
    eigvals_r, eigvecs_r = np.linalg.eigh(cov_r)
    sqrt_r = (eigvecs_r * np.sqrt(np.maximum(eigvals_r, 0.0))) @ eigvecs_r.T
    prod_sym = sqrt_r @ cov_g @ sqrt_r
    prod_sym = 0.5 * (prod_sym + prod_sym.T)
    eigvals_prod = np.linalg.eigvalsh(prod_sym)
    trace_sqrt = float(np.sum(np.sqrt(np.maximum(eigvals_prod, 0.0))))
    if not np.isfinite(trace_sqrt):
        offset = np.eye(cov_r.shape[0], dtype=np.float64) * eps
        eigvals_r, eigvecs_r = np.linalg.eigh(cov_r + offset)
        sqrt_r = (eigvecs_r * np.sqrt(np.maximum(eigvals_r, 0.0))) @ eigvecs_r.T
        prod_sym = sqrt_r @ (cov_g + offset) @ sqrt_r
        prod_sym = 0.5 * (prod_sym + prod_sym.T)
        trace_sqrt = float(np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh(prod_sym), 0.0))))

    fid = float(diff @ diff + np.trace(cov_r) + np.trace(cov_g) - 2.0 * trace_sqrt)
    return max(0.0, fid)


def intra_sample_diversity(
    features: Any,
    *,
    max_pairs: int = 10_000,
    seed: int = 0,
) -> float:
    """Mean pairwise cosine distance ``1 - cos(f_i, f_j)`` among generated feature vectors."""
    import numpy as np

    f = np.asarray(features, dtype=np.float64)
    if f.ndim != 2 or f.shape[0] < 2:
        return 0.0
    norms = np.linalg.norm(f, axis=1, keepdims=True)
    f_norm = f / np.maximum(norms, 1e-12)
    n = f_norm.shape[0]
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        sim = f_norm @ f_norm.T
        iu = np.triu_indices(n, k=1)
        mean_sim = float(np.mean(sim[iu]))
    else:
        rng = np.random.default_rng(seed)
        idx_a = rng.integers(0, n, size=max_pairs)
        idx_b = (idx_a + rng.integers(1, n, size=max_pairs)) % n
        mean_sim = float(np.mean(np.sum(f_norm[idx_a] * f_norm[idx_b], axis=1)))
    return max(0.0, min(2.0, 1.0 - mean_sim))


def memorization_scores(
    gen_features: Any,
    train_features: Any,
) -> dict[str, float]:
    """Nearest-neighbor cosine similarity from each generated image to the training set."""
    import numpy as np

    g = np.asarray(gen_features, dtype=np.float64)
    t = np.asarray(train_features, dtype=np.float64)
    if g.ndim != 2 or t.ndim != 2 or g.shape[0] == 0 or t.shape[0] == 0:
        return {"mean_nn_sim": 0.0, "p95_nn_sim": 0.0, "max_nn_sim": 0.0}
    g_norm = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    t_norm = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)

    # Chunked matmul to keep memory flat for large train splits (NFR-2)
    max_sims: list[Any] = []
    chunk = 256
    for i in range(0, g_norm.shape[0], chunk):
        sims = g_norm[i : i + chunk] @ t_norm.T
        max_sims.append(np.max(sims, axis=1))
    all_max = np.concatenate(max_sims, axis=0)
    return {
        "mean_nn_sim": round(float(np.mean(all_max)), 6),
        "p95_nn_sim": round(float(np.percentile(all_max, 95)), 6),
        "max_nn_sim": round(float(np.max(all_max)), 6),
    }
