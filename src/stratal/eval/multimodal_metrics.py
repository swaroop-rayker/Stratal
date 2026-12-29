# pyright: basic, reportMissingImports=false
"""Owner unit (RUN-1.20, EVAL-1.9, ADR-0033): multimodal contrastive & captioning algorithms.

Retrieval metrics (``compute_retrieval_metrics``) are pure NumPy so ``dev`` and ``api`` can
test them without PyTorch. Contrastive loss helpers and autoregressive caption decoding use
PyTorch lazily when called from workers/inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_LOGIT_SCALE: float = math.log(100.0)


@dataclass(frozen=True)
class RetrievalMetrics:
    """Full-split bidirectional image<->text retrieval evaluation metrics."""

    i2t_r1: float
    i2t_r5: float
    i2t_r10: float
    t2i_r1: float
    t2i_r5: float
    t2i_r10: float
    i2t_medr: float
    t2i_medr: float
    pos_sim_mean: float
    neg_sim_mean: float
    num_pairs: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "i2t_r1": round(self.i2t_r1, 5),
            "i2t_r5": round(self.i2t_r5, 5),
            "i2t_r10": round(self.i2t_r10, 5),
            "t2i_r1": round(self.t2i_r1, 5),
            "t2i_r5": round(self.t2i_r5, 5),
            "t2i_r10": round(self.t2i_r10, 5),
            "i2t_medr": round(self.i2t_medr, 2),
            "t2i_medr": round(self.t2i_medr, 2),
            "pos_sim_mean": round(self.pos_sim_mean, 5),
            "neg_sim_mean": round(self.neg_sim_mean, 5),
            "num_pairs": self.num_pairs,
        }


def _ranks_from_similarity(sim: np.ndarray) -> np.ndarray:
    """Return 1-indexed rank of diagonal element ``sim[i, i]`` in row ``i`` (descending)."""
    diag = np.diag(sim)[:, None]
    # Count items strictly higher than true match; ties broken conservatively
    higher = (sim > diag + 1e-12).sum(axis=1)
    return (higher + 1).astype(np.float64)


def compute_retrieval_metrics(
    image_embeds: np.ndarray,
    text_embeds: np.ndarray,
) -> RetrievalMetrics:
    """Compute exact bidirectional Recall@1/5/10, MedR, and pos/neg cosine similarity gap."""
    img = np.asarray(image_embeds, dtype=np.float64)
    txt = np.asarray(text_embeds, dtype=np.float64)
    n = int(img.shape[0])
    if n == 0:
        return RetrievalMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    img_norm = img / np.maximum(np.linalg.norm(img, axis=-1, keepdims=True), 1e-12)
    txt_norm = txt / np.maximum(np.linalg.norm(txt, axis=-1, keepdims=True), 1e-12)
    sim = img_norm @ txt_norm.T

    i2t_ranks = _ranks_from_similarity(sim)
    t2i_ranks = _ranks_from_similarity(sim.T)

    pos_mean = float(np.diag(sim).mean())
    if n > 1:
        off_sum = float(sim.sum() - np.trace(sim))
        neg_mean = off_sum / float(n * (n - 1))
    else:
        neg_mean = 0.0

    return RetrievalMetrics(
        i2t_r1=float((i2t_ranks <= 1).mean()),
        i2t_r5=float((i2t_ranks <= 5).mean()),
        i2t_r10=float((i2t_ranks <= 10).mean()),
        t2i_r1=float((t2i_ranks <= 1).mean()),
        t2i_r5=float((t2i_ranks <= 5).mean()),
        t2i_r10=float((t2i_ranks <= 10).mean()),
        i2t_medr=float(np.median(i2t_ranks)),
        t2i_medr=float(np.median(t2i_ranks)),
        pos_sim_mean=pos_mean,
        neg_sim_mean=neg_mean,
        num_pairs=n,
    )


def eos_token_indices(token_ids: Any, *, eos_id: int, pad_id: int = 0) -> Any:
    """Return ``(B,)`` int64 index of the first ``eos_id`` (or last non-pad token) per row."""
    import torch

    toks: torch.Tensor = token_ids
    bsz, seq_len = toks.shape
    device = toks.device
    positions = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

    is_eos = toks == eos_id
    has_eos = is_eos.any(dim=1)
    first_eos = (
        torch.where(is_eos, positions, torch.full_like(positions, seq_len)).min(dim=1).values
    )

    non_pad = toks != pad_id
    last_non_pad = torch.where(non_pad, positions, torch.zeros_like(positions)).max(dim=1).values
    return torch.where(has_eos, first_eos, last_non_pad)


def clamped_contrastive_loss(
    image_embeds: Any,
    text_embeds: Any,
    logit_scale: Any,
    *,
    max_logit_scale: float = MAX_LOGIT_SCALE,
) -> tuple[Any, float]:
    """Compute symmetric InfoNCE with L2 normalization and clamped ``logit_scale <= ln(100)``."""
    import torch
    import torch.nn.functional as F

    img = F.normalize(image_embeds.float(), dim=-1)
    txt = F.normalize(text_embeds.float(), dim=-1)
    clamped = logit_scale.float().clamp(min=-max_logit_scale, max=max_logit_scale)
    scale = clamped.exp()
    logits = scale * (img @ txt.T)
    labels = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    effective_temp = float(torch.exp(-clamped.detach()).item())
    return loss, effective_temp


def generate_caption(
    model: Any,
    image_tensor: Any,
    *,
    bos_id: int,
    eos_id: int,
    pad_id: int = 0,
    max_len: int = 48,
    image_key: str = "image",
    caption_key: str = "caption",
    output_key: str = "caption",
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
) -> list[int]:
    """Autoregressively decode caption token IDs from ``bos_id`` until ``eos_id`` or ``max_len``."""
    import torch
    import torch.nn.functional as F

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    device = (
        next(model.parameters()).device
        if any(True for _ in model.parameters())
        else image_tensor.device
    )
    img = image_tensor.to(device)
    if img.ndim == 3:
        img = img.unsqueeze(0)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    seq = [int(bos_id)]
    generated: list[int] = []

    with torch.no_grad():
        for _ in range(max(1, max_len - 1)):
            buf = seq + [pad_id] * max(0, max_len - len(seq))
            cap_t = torch.tensor([buf[:max_len]], dtype=torch.long, device=device)
            out = model({image_key: img, caption_key: cap_t})
            logits_all = out[output_key] if isinstance(out, dict) else out
            step_logits = logits_all[0, len(seq) - 1].float()

            if temperature <= 0.0:
                next_id = int(step_logits.argmax(dim=-1).item())
            else:
                scaled = step_logits / float(temperature)
                if top_k > 0 and top_k < scaled.numel():
                    vals, _ = torch.topk(scaled, top_k)
                    scaled = scaled.masked_fill(scaled < vals[-1], float("-inf"))
                probs = F.softmax(scaled, dim=-1).cpu()
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    drop = cdf - sorted_p > top_p
                    sorted_p = sorted_p.masked_fill(drop, 0.0)
                    sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
                    choice = int(torch.multinomial(sorted_p, 1, generator=gen).item())
                    next_id = int(sorted_idx[choice].item())
                else:
                    next_id = int(torch.multinomial(probs, 1, generator=gen).item())

            if next_id == eos_id:
                break
            generated.append(next_id)
            seq.append(next_id)
            if len(seq) >= max_len:
                break

    if was_training and hasattr(model, "train"):
        model.train()
    return generated
