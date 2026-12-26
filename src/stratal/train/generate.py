# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""Autoregressive next-token sampling and generation loop for M17 (LLM-6.1).

Owner unit (ADR-0012), handed to the agent on 2026-12-26 ("you write it fully").
Supports repetition penalty, temperature, top-k, nucleus top-p, deterministic
seeded sampling, and incremental KV-cache decoding for ``GroupedQueryAttention``
with automatic sliding-window fallback for arbitrary free-form v2 graphs.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

StopReason = Literal["eos", "max_new_tokens", "stopped"]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Result of autoregressive token generation."""

    prompt_tokens: tuple[int, ...]
    generated_tokens: tuple[int, ...]
    stopped_by: StopReason
    used_kv_cache: bool


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    past_tokens: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one next token ID from 1-D vocabulary logits.

    Contract:
    - ``logits`` is a 1-D float tensor of shape ``(vocab_size,)``.
    - Applies ``repetition_penalty`` (> 1.0) to distinct IDs in ``past_tokens``
      (dividing positive logits and multiplying negative logits).
    - When ``temperature <= 0``, returns deterministic ``argmax``.
    - Otherwise scales by ``1.0 / temperature``, keeps top ``top_k`` logits
      (if ``0 < top_k < V``), applies nucleus ``top_p`` filter (if ``0 < top_p < 1.0``,
      always keeping at least the highest-probability token), and samples via
      ``torch.multinomial`` with ``generator``.
    """
    raise NotImplementedError("Owner unit sample_next_token (LLM-6.1)")


def generate_tokens(
    model: nn.Module,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 128,
    eos_id: int | None = None,
    ctx_len: int = 256,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
    on_token: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> GenerationResult:
    """Autoregressively generate up to ``max_new_tokens`` from ``model``.

    Contract:
    - Runs under ``torch.no_grad()`` without mutating caller tensors.
    - Deterministic for identical ``seed`` and model weights (LLM-6.1.AC1).
    - Stops early when ``eos_id`` is generated (``stopped_by == "eos"``) or
      ``should_stop()`` returns ``True`` (``stopped_by == "stopped"``).
    - Uses KV-caching when the model exposes compatible ``GroupedQueryAttention``
      caching hooks, otherwise falls back to sliding-window causal forward
      capped at ``ctx_len`` tokens.
    """
    raise NotImplementedError("Owner unit generate_tokens (LLM-6.1)")
