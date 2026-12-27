# pyright: basic, reportMissingImports=false
# PyTorch is installed in the GPU and ML worker images.
"""Diffusion noise schedules, flow-matching objectives, and samplers (RUN-1.18, IMG-1.5, ADR-0032).

Owner unit 👤 (implemented by the agent at the owner's request, 2026-12-27, ADR-0012).
"""

import math
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn.functional as F

ScheduleKind = Literal["linear", "cosine"]
PredictionKind = Literal["epsilon", "v", "flow"]
SamplerKind = Literal["ddpm", "ddim", "euler", "heun"]


def _extract(arr: torch.Tensor, t: torch.Tensor, ref_ndim: int) -> torch.Tensor:
    """Gather 1-D schedule values at indices ``t`` and reshape for broadcasting."""
    vals = arr.to(device=t.device)[t.long()]
    return vals.view(t.shape[0], *([1] * (ref_ndim - 1)))


class NoiseSchedule:
    """Discrete DDPM/DDIM noise schedule (``linear`` or ``cosine``) computed in fp64."""

    def __init__(
        self,
        num_steps: int = 1000,
        kind: ScheduleKind = "linear",
        *,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        if num_steps < 2:
            raise ValueError(f"num_steps must be >= 2, got {num_steps}")
        self.num_steps = int(num_steps)
        self.kind: ScheduleKind = kind

        if kind == "linear":
            betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float64)
        elif kind == "cosine":
            # Nichol & Dhariwal (2021) cosine schedule
            s = 0.008
            steps = torch.arange(num_steps + 1, dtype=torch.float64)
            f_t = torch.cos(((steps / num_steps) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
            alphas_bar = f_t / f_t[0]
            betas = 1.0 - (alphas_bar[1:] / alphas_bar[:-1])
            betas = torch.clamp(betas, min=1e-6, max=0.999)
        else:
            raise ValueError(f"Unknown schedule kind: {kind!r}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]], dim=0
        )

        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alphas_cumprod = alphas_cumprod.float()
        self.alphas_cumprod_prev = alphas_cumprod_prev.float()
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).float()
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).float()
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / torch.clamp(1.0 - alphas_cumprod, min=1e-12)
        ).float()

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        s1 = _extract(self.sqrt_alphas_cumprod, t, x0.ndim).to(x0.dtype)
        s2 = _extract(self.sqrt_one_minus_alphas_cumprod, t, x0.ndim).to(x0.dtype)
        return s1 * x0 + s2 * noise

    def predict_x0_from_eps(
        self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        s1 = _extract(self.sqrt_alphas_cumprod, t, xt.ndim).to(xt.dtype)
        s2 = _extract(self.sqrt_one_minus_alphas_cumprod, t, xt.ndim).to(xt.dtype)
        return (xt - s2 * eps) / torch.clamp(s1, min=1e-6)

    def predict_x0_from_v(self, xt: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        s1 = _extract(self.sqrt_alphas_cumprod, t, xt.ndim).to(xt.dtype)
        s2 = _extract(self.sqrt_one_minus_alphas_cumprod, t, xt.ndim).to(xt.dtype)
        return s1 * xt - s2 * v

    def predict_eps_from_v(
        self, xt: torch.Tensor, t: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        s1 = _extract(self.sqrt_alphas_cumprod, t, xt.ndim).to(xt.dtype)
        s2 = _extract(self.sqrt_one_minus_alphas_cumprod, t, xt.ndim).to(xt.dtype)
        return s2 * xt + s1 * v


def _apply_cfg(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    xt: torch.Tensor,
    t_in: torch.Tensor,
    *,
    guidance_scale: float,
    uncond_model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    out_channels: int,
) -> torch.Tensor:
    pred = model_fn(xt, t_in)
    if pred.shape[1] == 2 * out_channels:
        pred = pred[:, :out_channels]
    if uncond_model_fn is not None and abs(guidance_scale - 1.0) > 1e-6:
        uncond = uncond_model_fn(xt, t_in)
        if uncond.shape[1] == 2 * out_channels:
            uncond = uncond[:, :out_channels]
        pred = uncond + float(guidance_scale) * (pred - uncond)
    return pred


def diffusion_training_loss(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    *,
    pred: PredictionKind = "epsilon",
    schedule: NoiseSchedule | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute one denoising or rectified-flow training step loss and quartile MSE buckets."""
    batch = x0.shape[0]
    device = x0.device
    noise = torch.randn(x0.shape, device=device, dtype=x0.dtype, generator=generator)

    if pred == "flow":
        # Logit-normal timestep sampling (Esser et al., SD3 / Rectified Flow)
        u = torch.randn((batch,), device=device, dtype=torch.float32, generator=generator)
        t_cont = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
        t_view = t_cont.view(batch, *([1] * (x0.ndim - 1))).to(x0.dtype)
        xt = (1.0 - t_view) * x0 + t_view * noise
        target = noise - x0
        t_model = (t_cont * 1000.0).view(batch, 1)
        t_norm = t_cont
    elif pred in ("epsilon", "v"):
        sched = schedule if schedule is not None else NoiseSchedule()
        t_idx = torch.randint(
            0, sched.num_steps, (batch,), device=device, generator=generator, dtype=torch.long
        )
        xt = sched.q_sample(x0, t_idx, noise)
        if pred == "epsilon":
            target = noise
        else:
            s1 = _extract(sched.sqrt_alphas_cumprod, t_idx, x0.ndim).to(x0.dtype)
            s2 = _extract(sched.sqrt_one_minus_alphas_cumprod, t_idx, x0.ndim).to(x0.dtype)
            target = s1 * noise - s2 * x0
        t_model = t_idx.float().view(batch, 1)
        t_norm = t_idx.float() / max(float(sched.num_steps - 1), 1.0)
    else:
        raise ValueError(f"Unknown prediction kind: {pred!r}")

    out = model_fn(xt, t_model)
    channels = x0.shape[1]
    var_reg = torch.tensor(0.0, device=device, dtype=out.dtype)
    if out.shape[1] == 2 * channels:
        pred_main = out[:, :channels]
        pred_var = out[:, channels:]
        var_reg = 0.001 * F.mse_loss(pred_var, torch.zeros_like(pred_var))
    else:
        pred_main = out

    per_sample = ((pred_main - target) ** 2).reshape(batch, -1).mean(dim=1)
    loss = per_sample.mean() + var_reg

    buckets: dict[str, float] = {}
    with torch.no_grad():
        ps = per_sample.detach().float()
        tn = t_norm.detach().float()
        for q_idx, (lo, hi) in enumerate(
            ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)), start=1
        ):
            mask = (tn >= lo) & (tn < hi)
            if bool(mask.any()):
                buckets[f"q{q_idx}"] = round(float(ps[mask].mean().item()), 6)
    return loss, buckets


@torch.no_grad()
def sample_ddpm(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    *,
    schedule: NoiseSchedule,
    pred: PredictionKind = "epsilon",
    steps: int | None = None,
    guidance_scale: float = 1.0,
    uncond_model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
    device: Any = "cpu",
    on_step: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Ancestral DDPM reverse sampling with optional classifier-free guidance (IMG-1.5)."""
    n_steps = schedule.num_steps if steps is None else min(int(steps), schedule.num_steps)
    ts = torch.linspace(schedule.num_steps - 1, 0, n_steps, dtype=torch.long)
    x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    batch, channels = shape[0], shape[1]

    for i, t_val in enumerate(ts):
        t_int = int(t_val.item())
        t_batch = torch.full((batch,), t_int, device=device, dtype=torch.long)
        t_in = t_batch.float().view(batch, 1)
        out = _apply_cfg(
            model_fn,
            x,
            t_in,
            guidance_scale=guidance_scale,
            uncond_model_fn=uncond_model_fn,
            out_channels=channels,
        )
        eps = schedule.predict_eps_from_v(x, t_batch, out) if pred == "v" else out

        alpha = float(schedule.alphas[t_int].item())
        alpha_bar = float(schedule.alphas_cumprod[t_int].item())
        beta = float(schedule.betas[t_int].item())
        mean = (1.0 / math.sqrt(max(alpha, 1e-12))) * (
            x - (beta / math.sqrt(max(1.0 - alpha_bar, 1e-12))) * eps
        )
        if t_int > 0 and i < n_steps - 1:
            var = float(schedule.posterior_variance[t_int].item())
            z = torch.randn(shape, device=device, dtype=x.dtype, generator=generator)
            x = mean + math.sqrt(max(var, 1e-12)) * z
        else:
            x = mean
        if on_step is not None:
            on_step(i + 1, n_steps)
    return x


@torch.no_grad()
def sample_ddim(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    *,
    schedule: NoiseSchedule,
    pred: PredictionKind = "epsilon",
    steps: int = 25,
    eta: float = 0.0,
    guidance_scale: float = 1.0,
    uncond_model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
    device: Any = "cpu",
    on_step: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Deterministic (eta=0) or stochastic DDIM sampling with optional CFG (IMG-1.5)."""
    n_steps = max(1, min(int(steps), schedule.num_steps))
    ts = torch.linspace(schedule.num_steps - 1, 0, n_steps, dtype=torch.long)
    x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    batch, channels = shape[0], shape[1]

    for i in range(n_steps):
        t_int = int(ts[i].item())
        t_prev = int(ts[i + 1].item()) if i + 1 < n_steps else -1
        t_batch = torch.full((batch,), t_int, device=device, dtype=torch.long)
        t_in = t_batch.float().view(batch, 1)
        out = _apply_cfg(
            model_fn,
            x,
            t_in,
            guidance_scale=guidance_scale,
            uncond_model_fn=uncond_model_fn,
            out_channels=channels,
        )
        if pred == "v":
            x0_pred = schedule.predict_x0_from_v(x, t_batch, out)
            eps_pred = schedule.predict_eps_from_v(x, t_batch, out)
        else:
            eps_pred = out
            x0_pred = schedule.predict_x0_from_eps(x, t_batch, out)

        # Bound x0_pred so early/unconverged models cannot explode geometrically across DDIM steps
        # while leaving normal pixel [-1, 1] and scaled SD 1.5 latent [-4, 4] ranges untouched.
        x0_pred = torch.nan_to_num(x0_pred, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        eps_pred = torch.nan_to_num(eps_pred, nan=0.0, posinf=10.0, neginf=-10.0)

        ab_t = float(schedule.alphas_cumprod[t_int].item())
        ab_prev = float(schedule.alphas_cumprod[t_prev].item()) if t_prev >= 0 else 1.0
        sigma = (
            float(eta)
            * math.sqrt(max((1.0 - ab_prev) / max(1.0 - ab_t, 1e-12), 0.0))
            * math.sqrt(max(1.0 - ab_t / max(ab_prev, 1e-12), 0.0))
        )
        dir_xt = math.sqrt(max(1.0 - ab_prev - sigma * sigma, 0.0)) * eps_pred
        x = math.sqrt(max(ab_prev, 0.0)) * x0_pred + dir_xt
        if sigma > 0.0 and t_prev >= 0:
            z = torch.randn(shape, device=device, dtype=x.dtype, generator=generator)
            x = x + sigma * z
        if on_step is not None:
            on_step(i + 1, n_steps)
    return x


@torch.no_grad()
def sample_flow_ode(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    *,
    steps: int = 25,
    method: Literal["euler", "heun"] = "euler",
    guidance_scale: float = 1.0,
    uncond_model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
    device: Any = "cpu",
    on_step: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Rectified-flow ODE integration from t=1 (noise) to t=0 (data) via Euler or Heun (IMG-1.5)."""
    n_steps = max(1, int(steps))
    ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device, dtype=torch.float32)
    x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    batch, channels = shape[0], shape[1]

    for i in range(n_steps):
        t_cur = float(ts[i].item())
        t_next = float(ts[i + 1].item())
        dt = t_next - t_cur  # negative (integrating from 1 -> 0)
        t_in = torch.full((batch, 1), t_cur * 1000.0, device=device, dtype=torch.float32)
        v1 = _apply_cfg(
            model_fn,
            x,
            t_in,
            guidance_scale=guidance_scale,
            uncond_model_fn=uncond_model_fn,
            out_channels=channels,
        )
        x_euler = x + dt * v1
        if method == "heun" and i + 1 < n_steps:
            t_next_in = torch.full((batch, 1), t_next * 1000.0, device=device, dtype=torch.float32)
            v2 = _apply_cfg(
                model_fn,
                x_euler,
                t_next_in,
                guidance_scale=guidance_scale,
                uncond_model_fn=uncond_model_fn,
                out_channels=channels,
            )
            x = x + 0.5 * dt * (v1 + v2)
        else:
            x = x_euler
        if on_step is not None:
            on_step(i + 1, n_steps)
    return x
