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
from typing import Any, Literal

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
    """Sample one next token ID from 1-D vocabulary logits."""
    if logits.ndim != 1:
        raise ValueError(f"logits must be 1-D (vocab_size,), got shape {tuple(logits.shape)}")
    vocab_size = int(logits.shape[0])
    if vocab_size < 1:
        raise ValueError("logits vocabulary size must be >= 1")

    scores = logits.detach().float().clone()

    if repetition_penalty != 1.0 and past_tokens:
        seen = {int(t) for t in past_tokens if 0 <= int(t) < vocab_size}
        if seen:
            idx = torch.tensor(sorted(seen), dtype=torch.long, device=scores.device)
            vals = scores[idx]
            scores[idx] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )

    if temperature <= 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / float(temperature)

    if 0 < top_k < vocab_size:
        kth_vals = torch.topk(scores, top_k).values
        threshold = kth_vals[-1]
        scores = torch.where(
            scores < threshold, torch.tensor(float("-inf"), device=scores.device), scores
        )

    if 0.0 < top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        sorted_probs = torch.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative probability over top_p (always keep >= 1)
        remove = cumulative - sorted_probs > top_p
        remove[0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, sorted_indices, sorted_scores)

    probs = torch.softmax(scores, dim=-1)
    if torch.isnan(probs).any() or probs.sum().item() <= 0.0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _extract_last_logits(raw_out: Any) -> torch.Tensor:
    """Extract the final sequence position's 1-D logits from a model output."""
    tensor = next(iter(raw_out.values())) if isinstance(raw_out, dict) else raw_out
    if tensor.ndim == 3:
        return tensor[0, -1, :]
    if tensor.ndim == 2:
        return tensor[0, :]
    if tensor.ndim == 1:
        return tensor
    raise ValueError(f"unsupported LM output shape {tuple(tensor.shape)}")


def _call_lm(model: nn.Module, token_tensor: torch.Tensor) -> torch.Tensor:
    """Invoke either a GraphModuleV2 (dict input) or a plain nn.Module."""
    spec = getattr(model, "spec", None)
    if spec is not None and hasattr(spec, "inputs") and len(spec.inputs) == 1:
        in_name = next(iter(spec.inputs))
        out = model({str(in_name): token_tensor})
    else:
        input_names = getattr(model, "input_names", None)
        if isinstance(input_names, (list, tuple)) and len(input_names) == 1:
            out = model({str(input_names[0]): token_tensor})
        else:
            out = model(token_tensor)
    return _extract_last_logits(out)


def _find_kv_attention_modules(model: nn.Module) -> list[nn.Module]:
    """Return GroupedQueryAttention modules that expose KV-cache control hooks."""
    mods: list[nn.Module] = []
    for mod in model.modules():
        if hasattr(mod, "set_kv_cache") and callable(mod.set_kv_cache):
            mods.append(mod)
    return mods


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
    """Autoregressively generate up to ``max_new_tokens`` from ``model``."""
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if ctx_len < 1:
        raise ValueError("ctx_len must be >= 1")

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    generator: Any = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        generator = gen

    prompt_tuple = tuple(int(t) for t in prompt_ids)
    # Trim prompt to fit context window if needed
    window = list(prompt_tuple[-ctx_len:])
    generated: list[int] = []
    stopped_by: StopReason = "max_new_tokens"

    kv_mods = _find_kv_attention_modules(model)
    # Use KV-cache only when the entire generation fits within ctx_len
    use_kv = bool(kv_mods) and (len(window) + max_new_tokens <= ctx_len)

    was_training = model.training
    model.eval()
    try:
        if use_kv:
            for mod in kv_mods:
                mod.set_kv_cache(True)
        with torch.no_grad():
            for step in range(max_new_tokens):
                if should_stop is not None and should_stop():
                    stopped_by = "stopped"
                    break

                step_ids = (window if step == 0 else [window[-1]]) if use_kv else window[-ctx_len:]

                inp = torch.tensor([step_ids], dtype=torch.long, device=device)
                last_logits = _call_lm(model, inp)
                next_id = sample_next_token(
                    last_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    past_tokens=window,
                    generator=generator,
                )
                generated.append(next_id)
                window.append(next_id)
                if on_token is not None:
                    on_token(next_id)
                if eos_id is not None and next_id == eos_id:
                    stopped_by = "eos"
                    break
    finally:
        if use_kv:
            for mod in kv_mods:
                mod.set_kv_cache(False)
        if was_training:
            model.train()

    return GenerationResult(
        prompt_tokens=prompt_tuple,
        generated_tokens=tuple(generated),
        stopped_by=stopped_by,
        used_kv_cache=use_kv,
    )
