# pyright: basic, reportMissingImports=false
# PyTorch and PEFT are installed only in worker images.
"""Core PEFT adapter attachment, builder LoRA, and base-weight invariance (RUN-1.12, RUN-1.13).

Owner unit (ADR-0012, ADR-0034), implemented by the agent at the owner's request
(2026-12-30).
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

BUILDER_LORA_MIN_PARAMS = 1_000_000


@dataclass(frozen=True)
class AttachedAdapter:
    """PEFT-wrapped model plus parameter counts and frozen-weight fingerprint."""

    model: Any
    trainable_parameters: int
    frozen_parameters: int
    target_modules: tuple[str, ...]
    modules_to_save: tuple[str, ...]
    base_fingerprint: str


def _canonical_base_name(name: str) -> str:
    """Normalize a parameter name so it matches before and after PEFT wrapping."""
    cleaned = name
    for prefix in ("base_model.model.", "base_model."):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    cleaned = cleaned.replace(".base_layer.", ".")
    cleaned = cleaned.replace(".original_module.", ".")
    return cleaned


def _is_excluded(raw_name: str, canonical: str, exclude_prefixes: Sequence[str]) -> bool:
    if "lora_" in raw_name or "modules_to_save." in raw_name:
        return True
    for prefix in exclude_prefixes:
        if canonical == prefix or canonical.startswith(f"{prefix}.") or f".{prefix}." in canonical:
            return True
    return False


def fingerprint_base_weights(model: Any, *, exclude_prefixes: Sequence[str] = ()) -> str:
    """Deterministic SHA-256 over all frozen base parameter tensors (excluding LoRA/head)."""
    entries: list[tuple[str, Any]] = []
    for raw_name, param in model.named_parameters():
        canonical = _canonical_base_name(raw_name)
        if _is_excluded(raw_name, canonical, exclude_prefixes):
            continue
        entries.append((canonical, param))
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for canonical, param in entries:
        tensor = param.detach().cpu().contiguous()
        digest.update(canonical.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(b"\0")
        # Convert bf16/fp16 to raw uint8 view so numpy() works on every dtype.
        digest.update(
            tensor.view(tensor.new_empty(0, dtype=tensor.dtype).dtype)
            .untyped_storage()
            .tolist()
            .__repr__()
            .encode("utf-8")
            if tensor.numel() == 0
            else bytes(tensor.untyped_storage())
        )
    return digest.hexdigest()


def verify_base_weights_unchanged(
    model: Any, expected_fingerprint: str, *, exclude_prefixes: Sequence[str] = ()
) -> bool:
    """Verify frozen base weights still match ``expected_fingerprint`` (RUN-1.13.AC2)."""
    return (
        fingerprint_base_weights(model, exclude_prefixes=exclude_prefixes) == expected_fingerprint
    )


def _existing_modules(model: Any, candidates: Sequence[str]) -> list[str]:
    """Return candidate module names present in ``model`` (preserving order, deduplicated)."""
    names = {name for name, _ in model.named_modules() if name}
    leaf_names = {name.rsplit(".", 1)[-1] for name in names}
    found: list[str] = []
    for candidate in candidates:
        if (candidate in names or candidate in leaf_names) and candidate not in found:
            found.append(candidate)
    return found


def attach_pretrained_adapter(
    base_model: Any,
    *,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Sequence[str],
    modules_to_save: Sequence[str] = (),
) -> AttachedAdapter:
    """Attach PEFT LoRA + trainable ``modules_to_save`` task head to a pretrained model."""
    from peft import LoraConfig, get_peft_model

    if not target_modules:
        raise ValueError("target_modules must be non-empty for pretrained adapter attachment.")
    save_heads = _existing_modules(base_model, modules_to_save)
    base_fp = fingerprint_base_weights(base_model, exclude_prefixes=save_heads)
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(target_modules),
        modules_to_save=save_heads or None,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    return AttachedAdapter(
        model=peft_model,
        trainable_parameters=trainable,
        frozen_parameters=total - trainable,
        target_modules=tuple(target_modules),
        modules_to_save=tuple(save_heads),
        base_fingerprint=base_fp,
    )


def resolve_builder_target_modules(
    base_model: Any,
    *,
    target_kinds: Sequence[str] = ("linear",),
    exclude_head: bool = False,
) -> list[str]:
    """Find leaf module names in a builder GraphModule matching ``target_kinds``."""
    import torch.nn as nn

    kind_map: dict[str, type[nn.Module]] = {
        "linear": nn.Linear,
        "conv2d": nn.Conv2d,
        "embedding": nn.Embedding,
    }
    wanted = tuple(kind_map[k] for k in target_kinds if k in kind_map)
    if not wanted:
        raise ValueError(f"Unsupported target_kinds: {list(target_kinds)}")
    targets: list[str] = []
    for name, module in base_model.named_modules():
        if not name or not isinstance(module, wanted):
            continue
        if exclude_head and (name == "head" or name.startswith("head.")):
            continue
        targets.append(name)
    return targets


def attach_builder_lora(
    base_model: Any,
    *,
    total_parameters: int,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_kinds: Sequence[str] = ("linear",),
    reset_head: bool = False,
) -> AttachedAdapter:
    """Attach PEFT LoRA to a builder GraphModule with ``total_parameters > 1_000_000``."""
    from peft import LoraConfig, get_peft_model

    if total_parameters <= BUILDER_LORA_MIN_PARAMS:
        raise ValueError(
            f"Builder LoRA requires a model above 1,000,000 parameters (1 M); this model has "
            f"{total_parameters:,}. Use full fine-tuning (RUN-1.10) instead."
        )
    targets = resolve_builder_target_modules(
        base_model, target_kinds=target_kinds, exclude_head=reset_head
    )
    if not targets:
        raise ValueError(
            f"No {', '.join(target_kinds)} layers found in this builder model to wrap with LoRA."
        )
    save_heads = _existing_modules(base_model, ("head",)) if reset_head else []
    base_fp = fingerprint_base_weights(base_model, exclude_prefixes=save_heads)
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        modules_to_save=save_heads or None,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    return AttachedAdapter(
        model=peft_model,
        trainable_parameters=trainable,
        frozen_parameters=total - trainable,
        target_modules=tuple(targets),
        modules_to_save=tuple(save_heads),
        base_fingerprint=base_fp,
    )


def adapter_train_step(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    batch: Any,
    *,
    amp_dtype: Any = None,
    scaler: Any = None,
    grad_clip: float = 1.0,
    accumulate: int = 1,
    is_update_step: bool = True,
) -> tuple[float, float]:
    """Run one micro-step; returns ``(loss_value, grad_norm)``."""
    import torch

    device_type = "cuda" if next(model.parameters()).is_cuda else "cpu"
    ctx = (
        torch.autocast(device_type, dtype=amp_dtype)
        if amp_dtype is not None and device_type == "cuda"
        else contextlib.nullcontext()
    )
    with ctx:
        loss = loss_fn(model, batch)
    scaled = loss / max(1, accumulate)
    if scaler is not None:
        scaler.scale(scaled).backward()
    else:
        scaled.backward()

    grad_norm = 0.0
    if is_update_step:
        trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if scaler is not None:
            scaler.unscale_(optimizer)
        if grad_clip > 0 and trainable:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, grad_clip))
        elif trainable:
            grad_norm = float(
                sum(float(p.grad.detach().float().pow(2).sum()) for p in trainable) ** 0.5
            )
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return float(loss.detach()), grad_norm
