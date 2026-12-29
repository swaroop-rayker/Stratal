# Spike S-23 — Hybrid Text/Knowledge + Image–Caption VLM on RTX 4050 (M19b)

**Date:** 2026-12-29  
**Hardware / Container:** RTX 4050 Laptop GPU (6 GB VRAM, `0.85` per-process cap = 5.10 GB), `worker-gpu` (`2,400 MiB` RAM cap), PyTorch `bf16` autocast, isolated child process per benchmark (`RUN-1.4`).  
**Script:** [`scripts/spike_s23_hybrid_vlm.py`](../../scripts/spike_s23_hybrid_vlm.py)  
**Stop rules:** Peak VRAM `< 4,800 MiB` and `RssAnon < 2,100 MiB` for each mode.

## Results

| Mode | Trainable params | ms / step | Peak VRAM alloc | Peak VRAM reserved | Host `RssAnon` | Text loss (start → end) | Vision loss (start → end) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Mode A** (Scratch ViT patch encoder + 2-layer MLP + 4L Decoder, `128×128`, `patch=16`, `d=256`, `bs=16`, `ctx=256`, `bf16`, 100 steps) | 7.26 M | 45.0 ms | 720.0 MiB | 912.0 MiB | 1,068.0 MiB | 153.14 → 18.37 | 147.60 → 18.56 | **PASS** |
| **Mode B2** (Pre-cached CLIP patches `50×768` + 2-layer MLP + 4-bit `qwen3-1.7b` + LoRA `r=8`, `bs=1`, `ctx≈200`, `bf16`, 20 steps) | 7.38 M | 237.2 ms | 2,217.6 MiB | 2,390.0 MiB | 1,091.1 MiB | 11.00 → 10.73 | 11.19 → 10.47 | **PASS** |
| **Mode B1** (Live frozen `clip-vit-b-32-laion2b` + 2-layer MLP + 4-bit `qwen3-1.7b` + LoRA `r=8`, `bs=1`, `ctx≈200`, `bf16`, 20 steps) | 7.38 M | 287.6 ms | 2,385.6 MiB | 2,508.0 MiB | 1,326.4 MiB | 11.00 → 10.76 | 11.92 → 10.25 | **PASS** |

## Findings & Design Impact for M19b

1. **Both Mode A and Mode B pass with > 2× VRAM headroom:**
   - **Mode A** runs at 45 ms/step using only **912 MiB** reserved VRAM and **1,068 MiB** `RssAnon` at `bs=16`, converging smoothly on both text and vision losses.
   - **Mode B1 (live frozen CLIP ViT-B/32 + 2-layer MLP projector + 4-bit Qwen3-1.7B + rank-8 LoRA)** peaks at only **2,508 MiB** reserved VRAM (under half of the 5.10 GB cap) and **1,326 MiB** `RssAnon` (well under the 2,400 MiB container cap) at 287.6 ms/step!
2. **Zero pre-caching stage needed for Mode B:** Because live frozen CLIP adds only `+118 MiB` reserved VRAM and `+50 ms/step` over pre-cached patches (B1 vs B2), Mode B can run CLIP's vision tower live inside `run_hybrid_vlm_train` (and `m19_serve.py`) with zero extra cache stage or disk footprint.
3. **Zero new dependencies or downloads:** Both `clip-vit-b-32-laion2b` and `qwen3-1.7b` are already pulled and verified in `/data/models/` (`HF_HUB_OFFLINE=1`).
4. **Recommendation:** Ship **both Mode A (default, from-scratch)** and **Mode B (live frozen CLIP + MLP + 4-bit Qwen3-1.7B + LoRA)** in M19b under **ADR-0033 Addendum A**.
