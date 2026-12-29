# pyright: basic, reportMissingImports=false
"""Owner unit tests for M19b hybrid VLM training & decoding core (RUN-1.22)."""

from __future__ import annotations

from typing import Any

import pytest

from stratal.train.hybrid_vlm_core import (
    choose_modality,
    generate_hybrid_tokens,
    hybrid_causal_lm_loss,
)

_XFAIL = pytest.mark.xfail(strict=True, raises=NotImplementedError)


@_XFAIL
def test_RUN_1_22_choose_modality_is_deterministic_and_matches_ratio() -> None:
    seq_a = [choose_modality(s, 0.5, seed=7) for s in range(200)]
    seq_b = [choose_modality(s, 0.5, seed=7) for s in range(200)]
    assert seq_a == seq_b
    text_share = sum(1 for m in seq_a if m == "text") / len(seq_a)
    assert 0.40 <= text_share <= 0.60
    assert all(choose_modality(s, 0.0, seed=1) == "vision" for s in range(20))


@_XFAIL
def test_RUN_1_22_hybrid_causal_lm_loss_masks_visual_prefix_and_ignored_tokens() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.zeros(2, 4 + 5, 16, requires_grad=True)  # prefix=4, text=5
    labels = torch.tensor([[1, 2, 3, 4, -100], [-100, -100, 5, 6, 7]], dtype=torch.long)
    loss, active = hybrid_causal_lm_loss(logits, labels, prefix_len=4, ignore_index=-100)
    assert active == 6  # (2,3,4) from row 0 + (5,6,7) from row 1 after causal shift
    assert float(loss.detach()) == pytest.approx(2.7725887, rel=1e-4)  # ln(16)
    loss.backward()
    # Positions strictly inside the visual prefix before the last prefix token get zero grad
    assert float(logits.grad[:, :3, :].abs().sum()) == 0.0


@_XFAIL
def test_RUN_1_22_generate_hybrid_tokens_greedy_and_seeded_sampling() -> None:
    torch = pytest.importorskip("torch")

    def fake_logits(ids: list[int]) -> Any:
        out = torch.full((10,), -5.0)
        nxt = min(len(ids) + 1, 9)
        out[nxt] = 5.0
        return out

    greedy = generate_hybrid_tokens(
        fake_logits, [1, 2], eos_id=6, max_new_tokens=10, temperature=0.0
    )
    assert greedy == [3, 4, 5]

    s1 = generate_hybrid_tokens(
        fake_logits, [1], eos_id=9, max_new_tokens=4, temperature=0.8, top_k=3, seed=42
    )
    s2 = generate_hybrid_tokens(
        fake_logits, [1], eos_id=9, max_new_tokens=4, temperature=0.8, top_k=3, seed=42
    )
    assert s1 == s2
