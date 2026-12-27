# pyright: basic, reportMissingImports=false
"""Contract tests for RUN-1.18 & IMG-1.5 owner unit: diffusion."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from stratal.train.diffusion import (  # noqa: E402
    NoiseSchedule,
    diffusion_training_loss,
    sample_ddim,
    sample_ddpm,
    sample_flow_ode,
)

pytestmark = [pytest.mark.torch]


def test_RUN_1_18_noise_schedule_linear_and_cosine_invariants() -> None:
    for kind in ("linear", "cosine"):
        sched = NoiseSchedule(num_steps=100, kind=kind)  # type: ignore[arg-type]
        assert sched.betas.shape == (100,)
        assert bool((sched.betas > 0).all() and (sched.betas <= 0.999).all())
        assert bool((sched.alphas_cumprod[:-1] > sched.alphas_cumprod[1:]).all())

        x0 = torch.randn(4, 3, 8, 8)
        eps = torch.randn_like(x0)
        t = torch.tensor([0, 25, 50, 90])
        xt = sched.q_sample(x0, t, eps)
        x0_rec = sched.predict_x0_from_eps(xt, t, eps)
        assert torch.allclose(x0_rec, x0, atol=1e-3)

        ab = sched.alphas_cumprod[t].view(-1, 1, 1, 1)
        v = ab.sqrt() * eps - (1.0 - ab).sqrt() * x0
        assert torch.allclose(sched.predict_x0_from_v(xt, t, v), x0, atol=1e-4)
        assert torch.allclose(sched.predict_eps_from_v(xt, t, v), eps, atol=1e-4)


def test_RUN_1_18_diffusion_and_flow_training_losses() -> None:
    sched = NoiseSchedule(num_steps=50, kind="linear")
    x0 = torch.randn(4, 4, 8, 8)

    def zero_model(xt: Any, _t: Any) -> Any:
        return torch.zeros_like(xt)

    for pred in ("epsilon", "v", "flow"):
        gen = torch.Generator().manual_seed(123)
        loss, buckets = diffusion_training_loss(
            zero_model,
            x0,
            pred=pred,
            schedule=sched,
            generator=gen,  # type: ignore[arg-type]
        )
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert len(buckets) >= 1


def test_IMG_1_5_samplers_are_deterministic_with_seed() -> None:
    sched = NoiseSchedule(num_steps=40, kind="cosine")

    def tiny_model(xt: Any, _t: Any) -> Any:
        return 0.1 * xt

    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    a_ddim = sample_ddim(tiny_model, (2, 3, 8, 8), schedule=sched, steps=8, generator=g1)
    b_ddim = sample_ddim(tiny_model, (2, 3, 8, 8), schedule=sched, steps=8, generator=g2)
    assert torch.equal(a_ddim, b_ddim)

    g3 = torch.Generator().manual_seed(42)
    g4 = torch.Generator().manual_seed(42)
    a_ddpm = sample_ddpm(tiny_model, (2, 3, 8, 8), schedule=sched, steps=10, generator=g3)
    b_ddpm = sample_ddpm(tiny_model, (2, 3, 8, 8), schedule=sched, steps=10, generator=g4)
    assert torch.equal(a_ddpm, b_ddpm)

    for method in ("euler", "heun"):
        g5 = torch.Generator().manual_seed(42)
        g6 = torch.Generator().manual_seed(42)
        a_flow = sample_flow_ode(
            tiny_model,
            (2, 3, 8, 8),
            steps=8,
            method=method,
            generator=g5,  # type: ignore[arg-type]
        )
        b_flow = sample_flow_ode(
            tiny_model,
            (2, 3, 8, 8),
            steps=8,
            method=method,
            generator=g6,  # type: ignore[arg-type]
        )
        assert torch.equal(a_flow, b_flow)
