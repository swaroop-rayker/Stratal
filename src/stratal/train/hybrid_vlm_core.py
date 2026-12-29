# pyright: basic, reportMissingImports=false
"""Owner unit (RUN-1.22, ADR-0033 Addendum A): Hybrid VLM training & decoding core.

Contracts:
- :func:`choose_modality`: deterministic step-level modality selector ("text" vs "vision")
  achieving the configured ``text_mix_ratio`` in ``[0.0, 0.9]`` with exact seed reproducibility.
- :func:`hybrid_causal_lm_loss`: shifted causal cross-entropy masking visual prefix and
  optional prompt positions (``ignore_index=-100``), returning ``(loss, active_token_count)``.
- :func:`generate_hybrid_tokens`: unified autoregressive decoding for text-only, image-only,
  and image+text prompts with greedy (``temperature <= 0``) or seeded top-k/top-p sampling.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

Modality = Literal["text", "vision"]


def choose_modality(step: int, text_mix_ratio: float, *, seed: int = 0) -> Modality:
    """Return ``"text"`` or ``"vision"`` deterministically for training step ``step``."""
    raise NotImplementedError("Owner unit: hybrid_vlm_core.choose_modality (RUN-1.22)")


def hybrid_causal_lm_loss(
    logits: Any,
    labels: Any,
    *,
    prefix_len: int = 0,
    ignore_index: int = -100,
) -> tuple[Any, int]:
    """Compute shifted causal LM cross-entropy masking the first ``prefix_len`` positions.

    ``logits`` has shape ``(B, P + T, V)`` and ``labels`` has shape ``(B, T)`` where ``P``
    is the visual prefix length (``0`` for text-only batches). Returns ``(loss_tensor, n_tokens)``.
    """
    raise NotImplementedError("Owner unit: hybrid_vlm_core.hybrid_causal_lm_loss (RUN-1.22)")


def generate_hybrid_tokens(
    forward_next_logits: Callable[[list[int]], Any],
    prompt_ids: list[int],
    *,
    eos_id: int,
    max_new_tokens: int = 48,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
) -> list[int]:
    """Autoregressively decode up to ``max_new_tokens`` given a next-token logits callback."""
    raise NotImplementedError("Owner unit: hybrid_vlm_core.generate_hybrid_tokens (RUN-1.22)")
