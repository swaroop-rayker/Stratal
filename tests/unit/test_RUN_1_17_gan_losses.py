"""Strict expected-failure contract tests for RUN-1.17 owner unit: gan_losses."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from stratal.train.gan_losses import (  # noqa: E402
    discriminator_loss,
    generator_loss,
    gradient_penalty,
)

pytestmark = [pytest.mark.torch, pytest.mark.xfail(strict=True, reason="RUN-1.17 owner unit stub")]


def test_RUN_1_17_discriminator_and_generator_losses_all_modes() -> None:
    real = torch.tensor([[2.0], [1.5], [0.5], [3.0]], requires_grad=True)
    fake = torch.tensor([[-1.5], [-0.5], [0.2], [-2.0]], requires_grad=True)
    for kind in ("non-saturating", "hinge", "wgan-gp"):
        res = discriminator_loss(real, fake, kind=kind)  # type: ignore[arg-type]
        assert res.loss.ndim == 0
        assert torch.isfinite(res.loss)
        assert abs(res.d_real - float(real.mean().item())) < 1e-5
        assert abs(res.d_fake - float(fake.mean().item())) < 1e-5

        g_loss = generator_loss(fake, kind=kind)  # type: ignore[arg-type]
        assert g_loss.ndim == 0
        assert torch.isfinite(g_loss)


def test_RUN_1_17_hinge_loss_is_zero_beyond_margin() -> None:
    real = torch.tensor([[2.0], [1.2]])
    fake = torch.tensor([[-2.0], [-1.5]])
    res = discriminator_loss(real, fake, kind="hinge")
    assert float(res.loss.item()) == pytest.approx(0.0, abs=1e-6)


def test_RUN_1_17_wgan_gp_gradient_penalty_matches_linear_norm() -> None:
    # For f(x) = w^T x with ||w||_2 = 2, ||grad_x f||_2 == 2 -> penalty = lambda * (2 - 1)^2
    d_lin = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        d_lin.weight.copy_(torch.tensor([[2.0, 0.0, 0.0, 0.0]]))
    real = torch.randn(8, 4)
    fake = torch.randn(8, 4)
    gen = torch.Generator().manual_seed(7)
    gp = gradient_penalty(d_lin, real, fake, lambda_gp=10.0, generator=gen)
    assert float(gp.item()) == pytest.approx(10.0, abs=1e-4)
    gp.backward()
    assert d_lin.weight.grad is not None
