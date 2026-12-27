# pyright: basic, reportMissingImports=false
"""PyTorch unit tests for M17 generation owner unit (LLM-6.1)."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from stratal.train.generate import generate_tokens, sample_next_token  # noqa: E402


class _TinyCausalLM(nn.Module):
    """Deterministic toy LM returning logits from a tiny embedding + linear head."""

    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, tokens: Any) -> Any:
        return self.head(self.emb(tokens))


@pytest.mark.torch
def test_LLM_6_1_sample_next_token_greedy_and_seeded() -> None:
    logits = torch.tensor([0.1, 2.5, 1.0, -0.5, 2.4])
    assert sample_next_token(logits, temperature=0.0) == 1

    # Repetition penalty suppresses already-seen token 1 so token 4 wins greedily
    assert sample_next_token(logits, temperature=0.0, repetition_penalty=2.0, past_tokens=[1]) == 4

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    t1 = sample_next_token(logits, temperature=0.9, top_k=3, top_p=0.9, generator=g1)
    t2 = sample_next_token(logits, temperature=0.9, top_k=3, top_p=0.9, generator=g2)
    assert t1 == t2


@pytest.mark.torch
def test_LLM_6_1_generate_tokens_deterministic_with_seed() -> None:
    model = _TinyCausalLM(vocab=32, dim=16).eval()
    r1 = generate_tokens(
        model,
        [1, 4, 7],
        max_new_tokens=12,
        eos_id=2,
        ctx_len=16,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        seed=42,
    )
    r2 = generate_tokens(
        model,
        [1, 4, 7],
        max_new_tokens=12,
        eos_id=2,
        ctx_len=16,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        seed=42,
    )
    assert r1.generated_tokens == r2.generated_tokens
    assert 1 <= len(r1.generated_tokens) <= 12
    assert r1.stopped_by in {"eos", "max_new_tokens"}


@pytest.mark.torch
def test_LLM_6_1_generate_tokens_stops_on_callback() -> None:
    model = _TinyCausalLM(vocab=32, dim=16).eval()
    seen: list[int] = []
    res = generate_tokens(
        model,
        [1, 4],
        max_new_tokens=20,
        eos_id=None,
        ctx_len=16,
        temperature=0.0,
        on_token=seen.append,
        should_stop=lambda: len(seen) >= 3,
    )
    assert res.stopped_by == "stopped"
    assert len(res.generated_tokens) == 3
    assert seen == list(res.generated_tokens)
