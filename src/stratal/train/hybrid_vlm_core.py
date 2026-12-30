# pyright: basic, reportMissingImports=false
"""Owner unit (RUN-1.22, ADR-0033 Addendum A): Hybrid VLM training & decoding core.

Implemented by the agent at the owner's request (2026-12-29, ADR-0012):
- :func:`choose_modality`: deterministic low-discrepancy / seeded step modality selector
  achieving ``text_mix_ratio`` in ``[0.0, 0.9]`` with exact pause/resume reproducibility;
- :func:`hybrid_causal_lm_loss`: shifted causal cross-entropy masking visual prefix and
  ignored prompt/pad positions (``ignore_index=-100``), returning ``(loss, active_tokens)``;
- :func:`generate_hybrid_tokens`: unified autoregressive decoding for text-only, image-only,
  and image+text prompts with greedy or seeded top-k/top-p sampling.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, Literal

Modality = Literal["text", "vision"]


def choose_modality(step: int, text_mix_ratio: float, *, seed: int = 0) -> Modality:
    """Return ``"text"`` or ``"vision"`` deterministically for training step ``step``.

    Uses a stateless SHA-256 hash of ``(seed, step)`` mapped uniformly onto ``[0, 1)`` so
    any paused/resumed run starting at ``step`` picks the exact same modality sequence
    without relying on mutable RNG state (NFR-4).
    """
    ratio = float(text_mix_ratio)
    if ratio <= 0.0:
        return "vision"
    if ratio >= 1.0:
        return "text"
    digest = hashlib.sha256(f"{seed}:{step}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "text" if u < ratio else "vision"


def hybrid_causal_lm_loss(
    logits: Any,
    labels: Any,
    *,
    prefix_len: int = 0,
    ignore_index: int = -100,
) -> tuple[Any, int]:
    """Compute shifted causal LM cross-entropy masking the first ``prefix_len`` positions.

    ``logits`` has shape ``(B, P + T, V)`` and ``labels`` has shape ``(B, T)`` where ``P``
    is ``prefix_len`` (``0`` for text-only batches). Positions ``P .. P + T - 2`` predict
    ``labels[:, 1:]``; positions marked ``ignore_index`` do not contribute to loss.
    """
    import torch.nn.functional as F

    if prefix_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}")
    seq_t = int(labels.shape[1])
    if seq_t < 2:
        raise ValueError(f"labels sequence length must be >= 2, got {seq_t}")
    if int(logits.shape[1]) < prefix_len + seq_t:
        raise ValueError(
            f"logits length {int(logits.shape[1])} < prefix_len ({prefix_len}) + T ({seq_t})"
        )

    shift_logits = (
        logits[:, prefix_len : prefix_len + seq_t - 1, :].float().reshape(-1, int(logits.shape[-1]))
    )
    shift_labels = labels[:, 1:].long().reshape(-1)
    active_mask = shift_labels != ignore_index
    active = int(active_mask.sum().item())
    if active == 0:
        # Return zero loss attached to graph so backward() remains well-defined on edge batches
        return shift_logits.sum() * 0.0, 0
    loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=ignore_index, reduction="mean")
    return loss, active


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
    import torch

    from stratal.train.generate import sample_next_token

    seq = list(prompt_ids)
    generated: list[int] = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    for _ in range(max(0, int(max_new_tokens))):
        raw = forward_next_logits(seq)
        logits_1d = raw.detach().float().cpu()
        if logits_1d.ndim > 1:
            logits_1d = logits_1d.reshape(-1)
        nxt = sample_next_token(
            logits_1d,
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=1.0,
            past_tokens=seq,
            generator=gen,
        )
        if nxt == eos_id:
            break
        generated.append(nxt)
        seq.append(nxt)
    return generated
