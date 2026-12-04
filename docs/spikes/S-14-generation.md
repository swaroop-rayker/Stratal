# S-14 — Does SD 1.5 generate at 512 px on this laptop?

| | |
|---|---|
| For | M14; IMG-1.1; K3 (where generation runs), K15 (defaults); ADR-0026 (to be written); the stop rule in [MILESTONES.md](../MILESTONES.md#spikes) |
| Run | 2026-12-04, RTX 4050 Laptop (6,141 MiB); torch 2.15.0+cu132, diffusers 0.43.0, transformers 5.23.0 |
| Model | `sd-1.5` (stable-diffusion-v1-5 @ `451f4fe1`), the fp16 diffusers folders, no safety checker, loaded with `local_files_only` and `HF_HUB_OFFLINE=1` |
| Settings | DPM-Solver++ (diffusers' `DPMSolverMultistepScheduler` from the model's config), guidance 7.5, 512 × 512, one `torch.Generator` per image |
| Prompts | the first 20 accepted test-split captions of coco1k (split `ds_5eb29915668d`), by row key: [`S-14-prompts.json`](S-14-prompts.json) |
| Script | `scripts/spikes/s14_generate.py`; every row in `S-14-results.jsonl` |
| Status | **Reported 2026-12-04. The stop rule is not triggered: SD 1.5 generates locally, at 512 px, with batches up to 4** |

## How it was run

- Two runs, each in a fresh container holding the GPU lease, with PyTorch capped at 0.85 of the card (ADR-0006):
  - in `worker-gpu`, under its 2,650 MiB memory limit;
  - in the same image under 1,550 MiB, `inference`'s limit (a Compose override), for K3's alternative of holding SD in `inference`.
- **VRAM, as NFR-1 is checked:** PyTorch's reserved peak plus 90 MiB of CUDA context, against 5,632 MiB.
- **Host memory:** the process's anonymous memory, sampled every 50 ms, and the cgroup's peak, limit hits and OOM kills (S-12 showed the cgroup's figure includes page cache, which the kernel reclaims at the limit).
- Each batch size has one 5-step warm-up first; times are wall-clock with `cuda.synchronize`.

## Results

### Loading (cold start)

| | `worker-gpu` (2,650 MiB) | under 1,550 MiB |
|---|---|---|
| Load to the card | 10.1 s | 9.7 s |
| On the card after loading | 2,056 MiB allocated, NFR-1 2,198 MiB | the same |
| Anonymous memory | 619 MiB | 616 MiB |
| cgroup | at its limit 5,741 times while reading 2 GB of weights (page cache), no OOM kill | 7,437 times, no OOM kill |

### Generation

| Batch | Steps | Seconds | Per image | NFR-1 peak | Anonymous memory |
|---|---|---|---|---|---|
| 1 | 20 | 2.48 | 2.48 s | 3,326 MiB | 1,323 MiB |
| **1** | **25** | **3.05** | **3.05 s** | **3,326 MiB** | **1,326 MiB** |
| 1 | 30 | 3.63 | 3.63 s | 3,326 MiB | 1,326 MiB |
| 4 | 20 | 8.83 | 2.21 s | 4,252 MiB | 1,362 MiB |
| 4 | 25 | 10.78 | 2.69 s | 4,252 MiB | 1,362 MiB |
| 4 | 30 | 12.96 | 3.24 s | 4,252 MiB | 1,372 MiB |

Under 1,550 MiB the times differed by under 1 % and the VRAM was identical; the anonymous peak was 1,369 MiB. No OOM kill in either run.

- **Stop rule: not triggered.** 512 px with batch 1 peaks at 3,326 MiB, 2.3 GB under 5.5 GB; batch 4 at 4,252 MiB still fits.
- **K15's defaults cost about 3 s an image** (25 steps). Batch 4 saves 12 % per image. The card is near 100 % busy while generating, so time grows almost linearly with steps.
- **The process's own memory doubles at the first image**, from about 620 to 1,320 MiB. Loading the weights does not do that; the first convolution does. It is probably cuDNN's and cuBLAS's kernels and plans loaded into host memory (not measured further). It stays there until the process exits.
- The 20-image sheet took 61 s (3.07 s an image, one at a time): [`S-14-sheet.jpg`](S-14-sheet.jpg). Every image matches its caption. The same caption appears twice (7th and 14th, skiing), and with the same seed it gave the same picture.

### Same seed, same image (IMG-1.1.AC2's question)

Two images with seed 7 had the same pixel hash (`0eb22c28ac05165d`), and seed 8 a different one. **Both runs, in different containers, produced the same hash**: on this card and these library versions, generation is bit-for-bit repeatable. (A different GPU, driver or library may differ; NFR-4's proposed OC-22 says "here".)

### The card after unloading

`del pipe`, `gc.collect()` and `empty_cache()` left PyTorch with 0 MiB reserved, and the card at 340 MiB used against 229 MiB before loading. The remaining 111 MiB is the process's CUDA context, which only process exit frees. So a generation job that exits returns the card to baseline (ADR-0006 rule 1), and one that stays loaded keeps about 110 MiB even when idle.

## What this decides, for the owner

1. **The stop rule is not triggered.** SD 1.5 generates locally at 512 px; bk-sdm-small (K1's fallback) is not needed.
2. **K3 stands: generation is a short `generate` job in `worker-gpu`, not a model held in `inference`.**
   - SD alone needs about 1,370 MiB of host memory once generating, 88 % of `inference`'s 1,550 MiB, before anything `inference` already holds (the router's embedder, CLIP, and Florence-2 for chat, which alone took it to 93 % of its earlier 1,350 MiB in M13).
   - Holding SD in `inference` would mean about 1.4 GB more for it, which the 9 GB sum (NFR-2) does not have.
   - In `worker-gpu` it uses 1,370 of 2,650 MiB: 52 %, well inside K4's 10 % rule.
3. **The cost of a job per request is the cold start: about 10 s** to load, then 3 s an image. So a chat generation of one image takes about 13–15 s with the process start. Batches of up to 4 images per request fit (K15) and share the load.
4. **Proposed for ADR-0026:** DPM-Solver++, 25 steps, guidance 7.5, 512 px (K15 unchanged); `local_files_only` with the hub offline; one generator per image seeded `seed + i`, the seed stored; the VRAM estimate for a `generate` job 3.4 GB at batch 1 and 4.3 GB at batch 4.

Not measured: heat over many images, generating while another process holds part of the card, 768 px, and LoRA training (S-15).
