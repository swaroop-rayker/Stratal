# Spike S-24 — Pretrained encoder, vision, and builder LoRA sizing on the RTX 4050

| | |
|---|---|
| Date | 2026-12-30 |
| Hardware | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, `0.85` per-process cap = `5,100 MiB`), `worker-gpu` `2,400 MiB` RAM limit |
| Script | `scripts/spike_s24_adapters.py` |
| Bases tested | `distilbert/distilbert-base-uncased` (Apache-2.0, 268 MB, pulled via `models propose --approve` + `models pull`), `google/vit-base-patch16-224` (Apache-2.0, 346 MB, pulled via `models propose --approve` + `models pull`), and a 4.21 M-parameter builder network |

## Measurements (10 steps each, `bf16` mixed precision)

| Config | Trainable params | Adapter MB | Peak alloc (MiB) | Peak reserved + ctx (MiB) | `RssAnon` (MiB) | ms/step | Loss (step 1 → 10) | Base unchanged | Post-unload alloc |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `distilbert` r=8, bs=16, seq=128 | 893,194 | 3.41 | 493.2 | **624.0** | **1,195.4** | 409.1* | 2.290 → 0.951 | Yes | 0.0 MiB |
| `distilbert` r=16, bs=32, seq=128 | 1,188,106 | 4.53 | 842.0 | **1,012.0** | **1,314.6** | 89.3 | 2.307 → 0.841 | Yes | 0.0 MiB |
| `vit-base` r=8, bs=16, 224 px | 597,514 | 2.28 | 1,217.0 | **1,426.0** | **1,493.1** | 221.4 | 2.414 → 1.317 | Yes | 0.0 MiB |
| `vit-base` r=16, bs=32, 224 px | 1,187,338 | 4.53 | 2,265.9 | **2,552.0** | **1,561.7** | 249.8 | 2.437 → 1.108 | Yes | 0.0 MiB |
| `builder-lora` (4.21 M) r=8, bs=32 | 59,402 | 0.23 | — | **134.0** | **1,639.9** | 60.2 | 2.305 → 1.361 | Yes | 0.0 MiB |

*\*First run includes CUDA kernel compilation warmup.*

## Stop-rule check

- **VRAM (`< 5.0 GB` / target `< 4.6 GB`):** **PASS.** Highest peak was `vit-base r=16 bs=32` at `2,552 MiB` (~2.49 GB), leaving > 2.5 GB headroom under the 5.1 GB cap.
- **`worker-gpu` `RssAnon` (`< 2,100 MiB`):** **PASS.** All 5 configs stayed between `1,195 MiB` and `1,640 MiB`.
- **VRAM unload (`RUN-1.4` / `BUG5`):** **PASS.** Every config returned to `0.0 MiB` allocated after unload.
- **Frozen base invariance (`RUN-1.13.AC2`):** **PASS.** SHA-256 fingerprint of all base weights matched before and after training on all 5 runs.

## Engineering findings caught & fixed during S-24

1. **`transformers 5.x` ViT/DeiT/Swin module names:** `ViTForImageClassification`, `DeiTForImageClassification`, and `SwinForImageClassification` standardized attention layers to `q_proj`, `k_proj`, `v_proj`, `o_proj` (replacing v4's `query`, `key`, `value`, `dense`). Updated `_VIT_TARGETS` in `src/stratal/pretrained/families.py`.
2. **Base-weight fingerprinting speed (`adapter_core.py`):** Converting `UntypedStorage` via Python `bytes(...)` iterated byte-by-byte in Python over 132 M bytes; replaced with C-speed `tensor.reshape(-1).view(torch.uint8).numpy().tobytes()`, cutting fingerprinting time from minutes to milliseconds.
3. **Estimator calibration (`memory_estimate.py`):** Initial formula estimated `464 MiB` vs measured `624 MiB` (DistilBERT r=8 bs=16) and `728 MiB` vs measured `1,426 MiB` (ViT r=8 bs=16). Calibrated activation/allocator factors in `memory_estimate.py` upward to match reserved peaks on the safe side so `RUN-1.12.AC2` never under-estimates.
