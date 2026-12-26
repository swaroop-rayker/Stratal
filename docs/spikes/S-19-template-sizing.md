# Spike S-19 — Template sizing, VRAM and host memory

**Date:** 2026-12-26 · **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB, 0.85 per-process VRAM cap = 5,100 MiB) inside `worker-gpu` (2,400 MiB RAM limit) · **Script:** [spike_s19_template_sizing.py](../../scripts/spike_s19_template_sizing.py)

## Verdict

**All stop rules passed.**

1. **Exact parameter parity (`BUILD-2.1.AC1`):** Every one of the 10 architecture templates at Stratal's defaults and all 12 known-model presets (up to Mixtral 8×7B's `46,702,792,704` trainable parameters, verified under `torch.device("meta")`) matched compiled PyTorch `sum(p.numel())` to the exact single parameter (`12/12` presets, `10/10` defaults, `34/34` parity tests passing in `worker-gpu`).
2. **VRAM & host memory under limits (`NFR-1`, `NFR-2`):** All 10 defaults plus mockup frame A (`image_text_moe`) trained forward + backward + AdamW on the RTX 4050 well below both the 5.1 GB VRAM cap (highest: `encdec` at `1,856.0 MiB` reserved, 36% of cap) and `worker-gpu`'s `2,400 MiB` RAM limit (highest `RssAnon`: `1,475.6 MiB`). No template default needs downsizing or marking design-only.

## 1. Meta-device parameter parity (all 12 known models)

| Template | Preset | Expected trainable | Compiled `sum(p.numel())` | Frozen | Fixed | Match |
|---|---|---:|---:|---:|---:|---|
| `vit` | ViT-B/16 | 86,567,656 | 86,567,656 | 0 | 0 | Exact |
| `detect` | ResNet-18 (classify) | 11,689,512 | 11,689,512 | 0 | 0 | Exact |
| `detect` | ResNet-34 (classify) | 21,797,672 | 21,797,672 | 0 | 0 | Exact |
| `encoder` | BERT-base | 109,482,240 | 109,482,240 | 0 | 0 | Exact |
| `decoder` | GPT-2 small | 124,439,808 | 124,439,808 | 0 | 0 | Exact |
| `decoder` | Qwen3-1.7B shape | 1,720,574,976 | 1,720,574,976 | 0 | 0 | Exact |
| `encdec` | EVAL-1.4 (default) | 23,364,096 | 23,364,096 | 0 | 0 | Exact |
| `moe` | Mixtral 8×7B shape | 46,702,792,704 | 46,702,792,704 | 0 | 0 | Exact |
| `gan` | DCGAN (PyTorch tutorial) | 6,342,272 | 6,342,272 | 0 | 0 | Exact |
| `unet` | Stable Diffusion 1.5 UNet | 859,520,964 | 859,520,964 | 206,714,343 | 0 | Exact |
| `dit` | DiT-XL/2 | 674,834,720 | 674,834,720 | 83,653,863 | 294,912 | Exact |
| `multimodal` | CLIP ViT-B/32 | 151,277,313 | 151,277,313 | 0 | 0 | Exact |

*Note:* For `DiT-XL/2`, `trainable (674,834,720) + fixed 2-D sin/cos positions (294,912) = 675,129,632`, matching the published count while counting non-trainable buffers separately as `fixed_parameters`. All 6 presets over 100 M trainable parameters (`BERT-base`, `GPT-2 small`, `Qwen3-1.7B`, `Mixtral 8×7B`, `SD 1.5 UNet`, `DiT-XL/2`, plus `CLIP ViT-B/32` — 7 total) are flagged `over_param_limit` by `BUILD-2.4` and refused before training while remaining buildable and inspectable.

## 2. Live RTX 4050 measurements (Stratal defaults + frame A)

Measured with `torch.cuda.set_per_process_memory_fraction(0.85, 0)`, fp32 weights + AdamW, forward + backward + optimizer step (1 warmup + 2–3 timed steps):

| Model | Batch | Trainable params | Frozen params | Step (ms) | Peak VRAM reserved (MiB) | Peak VRAM alloc (MiB) | `RssAnon` (MiB) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vit` | 2 | 2,693,578 | 0 | 12.9 | 74.0 | 51.5 | 907.7 | OK |
| `detect` | 2 | 12,423,701 | 0 | 43.0 | 598.0 | 438.3 | 1,055.8 | OK |
| `encoder` | 2 | 7,324,684 | 0 | 11.0 | 150.0 | 140.8 | 1,083.6 | OK |
| `decoder` | 2 | 15,586,176 | 0 | 50.5 | 922.0 | 857.4 | 1,186.0 | OK |
| `encdec` | 2 | 23,364,096 | 0 | 88.8 | 1,856.0 | 1,698.6 | 1,214.9 | OK |
| `moe` | 2 | 26,212,224 | 0 | 69.1 | 1,192.0 | 956.5 | 1,404.1 | OK |
| `gan` | 2 | 6,569,856 | 0 | 6.6 | 130.0 | 125.4 | 1,415.4 | OK |
| `unet` | 2 | 41,619,460 | 146,819,815 | 63.1 | 822.0 | 806.9 | 1,417.2 | OK |
| `dit` | 2 | 32,511,776 | 83,653,863 | 45.0 | 820.0 | 658.2 | 1,417.2 | OK |
| `multimodal` | 2 | 12,204,545 | 0 | 25.1 | 246.0 | 234.0 | 1,475.6 | OK |
| `image_text_moe` (frame A) | 4 | 12,383,490 | 0 | 30.8 | 310.0 | 250.0 | 1,216.4 | OK |

*Note on `unet` and `dit` frozen parts:* In M16, frozen SD 1.5 VAE / CLIP parts are represented by shape-faithful stubs during template sizing (`compile_layers_v2._FrozenStub`); in M18, latent pre-encoding runs in a separate stage (matching M14's `encode` stage) so the VAE is never co-resident with UNet/DiT training weights on the 6 GB card.
