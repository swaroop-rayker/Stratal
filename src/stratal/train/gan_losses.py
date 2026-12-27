# pyright: basic, reportMissingImports=false
# PyTorch is installed in the GPU and ML worker images.
"""GAN adversarial loss functions and WGAN-GP gradient penalty (RUN-1.17, ADR-0032 §2).

Owner unit 👤 (implemented by the agent at the owner's request, 2026-12-27, ADR-0012).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F

GanLossKind = Literal["non-saturating", "hinge", "wgan-gp"]


@dataclass(frozen=True)
class GanLossResult:
    """Scalar discriminator loss tensor plus detached diagnostic scalars."""

    loss: Any
    d_real: float
    d_fake: float
    gp: float = 0.0


def discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    *,
    kind: GanLossKind = "hinge",
) -> GanLossResult:
    """Compute the discriminator loss for ``non-saturating``, ``hinge``, or ``wgan-gp``."""
    d_real = float(real_logits.detach().float().mean().item())
    d_fake = float(fake_logits.detach().float().mean().item())
    if kind == "non-saturating":
        loss = F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
    elif kind == "hinge":
        loss = F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
    elif kind == "wgan-gp":
        loss = fake_logits.mean() - real_logits.mean()
    else:
        raise ValueError(f"Unknown GAN loss kind: {kind!r}")
    return GanLossResult(loss=loss, d_real=d_real, d_fake=d_fake, gp=0.0)


def generator_loss(
    fake_logits: torch.Tensor,
    *,
    kind: GanLossKind = "hinge",
) -> torch.Tensor:
    """Compute the generator loss for ``non-saturating``, ``hinge``, or ``wgan-gp``."""
    if kind == "non-saturating":
        return F.softplus(-fake_logits).mean()
    if kind in ("hinge", "wgan-gp"):
        return -fake_logits.mean()
    raise ValueError(f"Unknown GAN loss kind: {kind!r}")


def gradient_penalty(
    discriminator_fn: Callable[[torch.Tensor], torch.Tensor],
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    *,
    lambda_gp: float = 10.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute WGAN-GP interpolated gradient penalty ``lambda_gp * E[(||grad||_2 - 1)^2]``."""
    batch = real_images.shape[0]
    shape = (batch,) + (1,) * (real_images.ndim - 1)
    alpha = torch.rand(
        shape,
        device=real_images.device,
        dtype=real_images.dtype,
        generator=generator,
    )
    interp = (alpha * real_images + (1.0 - alpha) * fake_images).detach().requires_grad_(True)
    scores = discriminator_fn(interp)
    grad_outputs = torch.ones_like(scores)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interp,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads_flat = grads.reshape(batch, -1)
    grad_norm = torch.sqrt(torch.sum(grads_flat * grads_flat, dim=1) + 1e-12)
    return float(lambda_gp) * ((grad_norm - 1.0) ** 2).mean()
