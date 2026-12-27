# Spike S-21 — Generative VRAM, throughput, and convergence on RTX 4050

**Date:** 2026-12-27 · **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB, 0.85 per-process VRAM cap = 5,100 MiB) inside `worker-gpu` (2,400 MiB RAM limit) · **Script:** [spike_s21_generative.py](../../scripts/spike_s21_generative.py)

## Verdict

**All stop rules passed with generous headroom.** No default architecture needs downsizing, and no container memory limits change (`NFR-1`, `NFR-2`).

1. **GAN (64×64, 6.57 M params):** 206–330 MiB VRAM reserved across all three loss modes (`non-saturating`, `hinge` + spectral norm, `wgan-gp`) at batch 32 and 64, 18.9–35.8 ms/step, `RssAnon` 834–873 MiB.
2. **Latent & text pre-encoding (`gen_encode`):** SD 1.5 fp16 VAE encodes 256×256 images at `16.1 img/s` (1,252 MiB VRAM reserved, 1,352 MiB `RssAnon`); CLIP ViT-B/32 text encoder runs at `44.3 img/s` (216 MiB VRAM). Extrapolated `coco10k` cache: `61.5 MB` for fp16 latents (`4×32×32`) and `591.8 MB` for full `77×512` fp16 text sequences (below the 700 MB stop rule).
3. **DiT (256 px latent → `4×32×32`, 32.5 M params):** `bf16` is 1.75× faster than `fp32` (`109.5` vs `191.3 ms/step` at batch 16) and uses **1,910 MiB VRAM** (37% of the 5.1 GB cap). At batch 32 `bf16`, VRAM is 3,260 MiB. Rectified Flow loss fell smoothly from `1.2464 → 0.7340` over 40 steps.
4. **UNet (256 px latent → `4×32×32`, text-conditioned `xdim=512`, 41.6 M params):** `bf16` batch 8 uses **1,126 MiB VRAM** (`95.0 ms/step`), batch 16 uses **1,726 MiB VRAM** (`115.4 ms/step`, 34% of cap). Rectified Flow loss fell from `1.3471 → 0.8057` over 30 steps.
5. **Pixel-space DiT (32×32, 7.4 M params, zero VAE):** `bf16` batch 32 uses **316 MiB VRAM** at `27.4 ms/step`.

## Measurements

| Family | Precision | Batch | Trainable params | Step (ms) | Peak VRAM reserved (MiB) | Peak VRAM alloc (MiB) | Convergence | Status |
|---|---|---:|---:|---:|---:|---:|---|---|
| GAN (`non-saturating`, batch norm) | fp32 | 32 / 64 | 6,571,648 | 22.1 / 35.8 | 216 / 330 | 189 / 264 | — | OK |
| GAN (`hinge`, spectral norm) | fp32 | 32 / 64 | 6,569,856 | 18.9 / 34.8 | 206 / 322 | 193 / 263 | — | OK |
| GAN (`wgan-gp`, no norm) | fp32 | 32 / 64 | 6,569,856 | 18.9 / 34.6 | 230 / 328 | 194 / 263 | — | OK |
| `gen_encode` (SD 1.5 VAE fp16) | fp16 | 8 | 83.7 M frozen | 16.1 img/s | 1,252 | 936 | — | OK |
| `gen_encode` (CLIP B/32 text fp16) | fp16 | 64 | 63.2 M frozen | 44.3 img/s | 216 | 185 | — | OK |
| DiT (256 px latent, `flow`) | bf16 | 16 / 32 | 32,474,512 | 109.5 / 208.1 | 1,910 / 3,260 | 1,801 / 3,144 | 1.2464 → 0.7340 (40 steps) | OK |
| DiT (256 px latent, `flow`) | fp32 | 16 / 32 | 32,474,512 | 191.3 / 378.5 | 2,320 / 4,242 | 2,163 / 3,925 | 1.2514 → 1.2047 (8 steps) | OK |
| UNet (256 px latent, text, `flow`) | bf16 | 8 / 16 | 41,619,460 | 95.0 / 115.4 | 1,126 / 1,726 | 1,108 / 1,648 | 1.3471 → 0.8057 (30 steps) | OK |
| DiT (32 px pixel, zero VAE) | bf16 | 32 | 7,388,976 | 27.4 | 316 | 284 | — | OK |

*Host RAM note:* Running all five benchmarks sequentially in one Python process peaked at `2,132 MiB RssAnon` because diffusers + transformers + all models accumulated in one process. In production, each stage runs in its own child process (`ADR-0003`): `gan` peaks around `873 MiB`, `gen_encode` around `1,352 MiB`, and `dit`/`unet` around `1,200–1,500 MiB` — all well inside `worker-gpu`'s `2,400 MiB` limit.

## Recommended M18 defaults from S-21

- **GAN:** `batch_size = 64`, `loss = "hinge"`, `dnorm = "spectral"`, `fp32`, `ema_decay = 0.999`.
- **DiT (256 px latent):** `batch_size = 16`, `precision = "bf16"`, `ema_decay = 0.999`.
- **UNet (256 px latent, text):** `batch_size = 16`, `precision = "bf16"`, `ema_decay = 0.999`.
