# Spike S-25 — Multi-family remote bundles, `--resume`, T4 `fp16` spot-check drift, and 0-VRAM shape checks

**Date:** 2027-01-02 · **Milestone:** M21 (Phase 11) · **ADR:** [ADR-0035](../decisions/ADR-0035-remote-compute.md) · **Script:** `scripts/spike_s25_remote_compute.py`

## Hardware & environment

- Local GPU: `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GB VRAM, Ada Lovelace SM 8.9) inside `worker-gpu` (`2,400 MiB` container RAM limit).
- Offline guards active (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- Remote T4 proxy: SM 7.5 lacks native `bf16` Tensor Cores, so `run_v2.py` / `remote_runner.py` auto-map `bf16 → fp16 + GradScaler` on SM `< 8.0`.

## Questions answered

1. **Data/Weights Pack build & streaming SHA-256 verification speed (`DATA-1.6`)**: Does `packs.py` build and verify packs quickly with low anonymous RAM?
2. **Isolated standalone execution & `--resume` across all 5 new families (`RUN-1.14.AC1`)**: Do `builder`, `encoder_adapter`, `vision_adapter`, `seq2seq_adapter`, and `qlora` run via `python -I run.py --tiny` with zero `/app/src` on `sys.path` and zero network access, stop mid-run, and resume cleanly from safetensors + JSON checkpoints?
3. **Cross-precision (`fp16` T4 vs `bf16` RTX 4050) spot-check drift (`EVAL-1.6.AC1`, `RUN-1.15.AC1`)**: What is the actual probability and top-1 label drift on real pulled bases (`distilbert-base-uncased` and `vit-base-patch16-224`)?
4. **0-VRAM `torch.device("meta")` shape verification & large (`> 250 MB`) folder import memory (`REG-1.8`)**: Can `worker-gpu` verify a 4B QLoRA adapter's exact shapes at `0.0 MiB` VRAM and check a `260 MB` safetensors file inside `2,400 MiB` container RAM?

## Measured results

### 1. Pack build & streaming SHA-256 verification (`DATA-1.6`)

| Metric | Value |
|---|---|
| Synthetic pack size (200 files + `rows.parquet`) | `3.18 MB` |
| `build_pack_manifest` + `write_pack_zip` | `66.1 ms` |
| `verify_pack` (zip + SHA-256 every member) | `13.5 ms` |
| Process `RssAnon` (after importing PyTorch/Transformers) | `537.6 MiB` |

### 2. Isolated `python -I` (`--tiny`) + `--resume` across all 5 new families (`RUN-1.14.AC1`)

Each family ran twice in a fresh `python -I` subprocess with `PYTHONPATH` stripped and `HF_HUB_OFFLINE=1`: Run 1 stopped after 1 step (`--max-steps 1`) writing safetensors + JSON checkpoints into `work/checkpoints/`; Run 2 ran with `--resume` and completed training + `output.zip`.

| Family | Steps | Resumed | Total elapsed (2 cold subprocesses) | `output.zip` size |
|---|---:|---|---:|---:|
| `builder` | 3 | Yes | `18.1 s` | `32.5 KB` |
| `encoder_adapter` | 3 | Yes | `17.6 s` | `9.3 KB` |
| `vision_adapter` | 3 | Yes | `17.5 s` | `9.2 KB` |
| `seq2seq_adapter` | 3 | Yes | `17.4 s` | `24.1 KB` |
| `qlora` | 3 | Yes | `19.1 s` | `8.6 KB` |

**Bugs caught & fixed during S-25:**
- `stratal.train.reference.build_model` imported `stratal.train.config` (pulling in `ml` & `translate` configs) and only accepted 3D image tuples; `remote_runner.py` now compiles `GraphSpec` v1/v2 directly via `stratal.build.compile*` and builds standalone `mlp`/`small_cnn`/vector-MLP reference models with zero `stratal.train.config` dependency.
- Fallback LoRA target discovery originally included `nn.Embedding`, which wrapped `MarianSinusoidalPositionalEmbedding` (`embed_positions`) in `seq2seq_adapter` and raised `TypeError: embedding(): argument 'indices' must be Tensor, not torch.Size`. Restricting fallback discovery to `(nn.Linear, nn.Conv2d)` with attention-projection priority fixed `seq2seq_adapter` cleanly.

### 3. Real RTX 4050 `fp16` (T4 proxy) vs `bf16` (local) spot-check calibration (`EVAL-1.6`)

16-row forward pass on pulled bases in `/data/models/`:

| Base model | Matched labels | Agreement rate | Max prob Δ | Configured tolerance | Verdict |
|---|---:|---:|---:|---:|---|
| `distilbert-base-uncased` | `16 / 16` | `100.0 %` | `0.000204` | `0.05` (`>= 90 %` match) | **PASS** (245× margin) |
| `vit-base-patch16-224` | `16 / 16` | `100.0 %` | `0.001621` | `0.05` (`>= 90 %` match) | **PASS** (30× margin) |

The `0.05` probability tolerance / `>= 90 %` label-match threshold in `src/stratal/eval/remote_spot_check.py` leaves a >30× safety margin against legitimate `fp16` vs `bf16` hardware drift while cleanly catching tampered or mismatched outputs.

### 4. 0-VRAM `torch.device("meta")` 4B shape check & large folder safetensors (`REG-1.8`)

| Metric | Value | Budget / target |
|---|---|---|
| 4B Qwen2 (`hidden=2560`, 36 layers) PEFT LoRA tensors verified | `504` tensors | Exact count & shapes |
| Meta-device shape-check latency | `624.6 ms` | `< 5 s` |
| CUDA VRAM delta during meta shape check | **`0.000 MiB`** | `0 MiB` (works for remote-only 4B–7B models) |
| Synthetic `260.0 MB` folder `model.safetensors` load + `isfinite` check | `190.7 ms` | Fast in-place read |
| Peak process `RssAnon` after loading `260 MB` tensor + PyTorch | `1,263.1 MiB` | `< 2,400 MiB` (`worker-gpu`) & `< 1,900 MiB` (`worker-cpu`) |

## Stop-rule verdict

All stop rules passed with large margins. Ready to proceed to Part 2 (general remote training bundles & 3-path import), Part 3 (remote evaluation & batch inference), and Part 4 (frontend UI & G3 visual review). One real owner Colab/Kaggle T4 round trip remains to close `RUN-1.14.AC3` once Part 2/3 are complete.
