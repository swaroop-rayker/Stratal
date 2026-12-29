# pyright: basic, reportMissingImports=false
"""EVAL-1.9 owner unit contract tests: pure-NumPy multimodal retrieval Recall@k & MedR."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.torch

from stratal.eval.multimodal_metrics import compute_retrieval_metrics  # noqa: E402
from stratal.testing.fake_m19 import fake_compute_retrieval_metrics  # noqa: E402


def test_EVAL_1_9_multimodal_fake_matches_contract() -> None:
    arr = np.eye(4, dtype=np.float32)
    res = fake_compute_retrieval_metrics(arr, arr)
    assert res.num_pairs == 4


def test_EVAL_1_9_perfect_retrieval_gives_recall_one_and_medr_one() -> None:
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(12, 16)).astype(np.float32)
    res = compute_retrieval_metrics(emb, emb.copy())
    assert abs(res.i2t_r1 - 1.0) < 1e-5
    assert abs(res.i2t_r5 - 1.0) < 1e-5
    assert abs(res.t2i_r1 - 1.0) < 1e-5
    assert abs(res.i2t_medr - 1.0) < 1e-5
    assert abs(res.t2i_medr - 1.0) < 1e-5
    assert res.pos_sim_mean > 0.999


def test_EVAL_1_9_inverted_retrieval_ranks_correctly() -> None:
    # 6 orthogonal unit vectors; text embeddings are cyclically shifted by 1
    # Every query's true match is at cosine 0 while one wrong match is at cosine 1 -> R@1 == 0
    eye = np.eye(6, dtype=np.float32)
    # Give true match a small positive dot (0.5) and one decoy a larger dot (0.9) -> true rank = 2
    img = eye.copy()
    txt = np.zeros_like(eye)
    for i in range(6):
        txt[i, i] = 0.5
        txt[i, (i + 1) % 6] = 0.9
    res = compute_retrieval_metrics(img, txt)
    assert abs(res.i2t_r1 - 0.0) < 1e-5
    assert abs(res.i2t_r5 - 1.0) < 1e-5
    assert abs(res.i2t_medr - 2.0) < 1e-5
