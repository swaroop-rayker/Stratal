# pyright: basic, reportMissingImports=false
# PyTorch and PEFT are installed only in worker images.
"""Core PEFT adapter attachment, builder LoRA, and base-weight invariance (RUN-1.12, RUN-1.13).

Owner unit (ADR-0012, ADR-0034).

Contract:
- ``BUILDER_LORA_MIN_PARAMS = 1_000_000``: builder models at or below 1 M parameters are
  refused for LoRA (``ValueError`` naming the parameter count and pointing to full
  continuation RUN-1.10).
- ``fingerprint_base_weights(model)`` computes a deterministic SHA-256 hex digest over all
  non-LoRA, non-head base parameter tensors so ``verify_base_weights_unchanged`` can prove
  RUN-1.13.AC2 (frozen base weights byte-identical before and after training).
- ``attach_pretrained_adapter(base_model, *, rank, alpha, dropout, target_modules,
  modules_to_save)`` attaches PEFT LoRA with trainable ``modules_to_save`` task heads and
  returns an :class:`AttachedAdapter`.
- ``attach_builder_lora(base_model, *, total_parameters, rank, alpha, dropout,
  target_kinds, reset_head)`` validates ``total_parameters > BUILDER_LORA_MIN_PARAMS``,
  resolves matching ``nn.Linear`` / ``nn.Conv2d`` / ``nn.Embedding`` module names, attaches
  PEFT LoRA (with ``modules_to_save=["head"]`` when ``reset_head=True``), and returns an
  :class:`AttachedAdapter` whose ``base_fingerprint`` records the frozen base state.
- ``adapter_train_step(model, optimizer, loss_fn, batch, *, amp_dtype, scaler, grad_clip,
  accumulate, is_update_step)`` runs one forward/backward micro-step with optional mixed
  precision and gradient clipping.
"""

from __future__ import annotations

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


def fingerprint_base_weights(model: Any, *, exclude_prefixes: Sequence[str] = ()) -> str:
    """Deterministic SHA-256 over all frozen base parameter tensors (excluding LoRA/head)."""
    raise NotImplementedError("owner unit: fingerprint_base_weights")


def verify_base_weights_unchanged(
    model: Any, expected_fingerprint: str, *, exclude_prefixes: Sequence[str] = ()
) -> bool:
    """Verify frozen base weights still match ``expected_fingerprint`` (RUN-1.13.AC2)."""
    raise NotImplementedError("owner unit: verify_base_weights_unchanged")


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
    raise NotImplementedError("owner unit: attach_pretrained_adapter")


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
    raise NotImplementedError("owner unit: attach_builder_lora")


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
    raise NotImplementedError("owner unit: adapter_train_step")
