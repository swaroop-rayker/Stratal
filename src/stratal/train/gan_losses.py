# pyright: basic, reportMissingImports=false
# PyTorch is installed in the GPU and ML worker images.
"""GAN adversarial loss functions and WGAN-GP gradient penalty (RUN-1.17, ADR-0032 §2).

Owner unit 👤 (handed to the agent 2026-12-27, ADR-0012).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

GanLossKind = Literal["non-saturating", "hinge", "wgan-gp"]


@dataclass(frozen=True)
class GanLossResult:
    """Scalar discriminator loss tensor plus detached diagnostic scalars."""

    loss: Any
    d_real: float
    d_fake: float
    gp: float = 0.0


def discriminator_loss(
    real_logits: Any,
    fake_logits: Any,
    *,
    kind: GanLossKind = "hinge",
) -> GanLossResult:
    """Compute the discriminator loss for ``non-saturating``, ``hinge``, or ``wgan-gp``.

    Contract:
    - ``non-saturating``: ``softplus(-real_logits).mean() + softplus(fake_logits).mean()``
      (numerically stable equivalent of BCEWithLogitsLoss against 1 and 0).
    - ``hinge``: ``relu(1 - real_logits).mean() + relu(1 + fake_logits).mean()``.
    - ``wgan-gp``: ``fake_logits.mean() - real_logits.mean()`` (gradient penalty is added
      separately via :func:`gradient_penalty`).
    - Returns :class:`GanLossResult` with detached mean ``d_real`` and ``d_fake`` floats.
    - Raises ``ValueError`` for an unknown ``kind``.
    """
    raise NotImplementedError("RUN-1.17 owner unit: discriminator_loss")


def generator_loss(
    fake_logits: Any,
    *,
    kind: GanLossKind = "hinge",
) -> Any:
    """Compute the generator loss for ``non-saturating``, ``hinge``, or ``wgan-gp``.

    Contract:
    - ``non-saturating``: ``softplus(-fake_logits).mean()``.
    - ``hinge`` or ``wgan-gp``: ``-fake_logits.mean()``.
    - Raises ``ValueError`` for an unknown ``kind``.
    """
    raise NotImplementedError("RUN-1.17 owner unit: generator_loss")


def gradient_penalty(
    discriminator_fn: Callable[[Any], Any],
    real_images: Any,
    fake_images: Any,
    *,
    lambda_gp: float = 10.0,
    generator: Any | None = None,
) -> Any:
    """Compute WGAN-GP interpolated gradient penalty ``lambda_gp * E[(||grad||_2 - 1)^2]``.

    Contract:
    - Draws per-sample interpolation weights ``alpha ~ Uniform(0, 1)`` shaped
      ``(B, 1, ..., 1)`` (using ``generator`` when provided for determinism).
    - Forms ``interp = (alpha * real + (1 - alpha) * fake).detach().requires_grad_(True)``.
    - Evaluates ``scores = discriminator_fn(interp)`` and computes gradients with respect
      to ``interp`` with ``create_graph=True, retain_graph=True``.
    - Returns scalar ``lambda_gp * ((grad_norm - 1.0) ** 2).mean()``.
    """
    raise NotImplementedError("RUN-1.17 owner unit: gradient_penalty")
