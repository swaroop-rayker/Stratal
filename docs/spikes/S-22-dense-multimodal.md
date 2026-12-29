# Spike S-22 — Dense prediction & multimodal VRAM, throughput, and convergence on RTX 4050

| | |
|---|---|
| Date | 2026-12-29 |
| Hardware | RTX 4050 Laptop GPU (6,141 MiB), `worker-gpu` (`0.85` VRAM cap = `5,100 MiB`, `2,400 MiB` RAM cap) |
| Script | `scripts/spike_s22_dense_multimodal.py` (`bf16` autocast, 8 steps per config) |
| Stop rules | Peak VRAM ≤ **4,600 MiB** and `RssAnon` ≤ **2,100 MiB** |
| Outcome | **All 12 benchmarks PASSED** well below both stop rules. Zero container limit changes needed (`NFR-2`). |

## Measurements

| Config | Params (M) | Peak VRAM reserved (MiB) | Peak VRAM alloc (MiB) | `RssAnon` (MiB) | ms / step | Loss (step 1 → 8) |
|---|---:|---:|---:|---:|---:|---|
| FCOS `256×256` bs=8 | 12.42 | 462.0 | 392.5 | 1,538.5 | 701.0 *(1st CUDA warmup)* | 644.3 → 62.7 |
| FCOS `256×256` bs=16 | 12.42 | 664.0 | 612.6 | 1,566.2 | 83.1 | 583.8 → 57.5 |
| FCOS `512×512` bs=4 | 12.42 | 692.0 | 611.5 | 1,589.5 | 80.8 | 649.4 → 52.4 |
| FCOS `512×512` bs=8 | 12.42 | 1,140.0 | 1,050.5 | 1,635.6 | 108.9 | 675.6 → 51.7 |
| CenterNet `256×256` bs=8 | 12.19 | 382.0 | 347.0 | 1,626.0 | 37.1 | 14,970.7 → 779.0 |
| CenterNet `512×512` bs=4 | 12.19 | 548.0 | 528.5 | 1,667.0 | 46.9 | 57,271.3 → 5,519.1 |
| Segmentation `256×256` bs=8 | 12.04 | 1,552.0 | 1,460.6 | 1,671.5 | 91.7 | 5.449 → 5.364 |
| Segmentation `512×512` bs=4 | 12.04 | 3,014.0 | 2,758.1 | 1,671.7 | 200.7 | 5.449 → 5.363 |
| CLIP Dual `64×64` bs=64 | 12.20 | 714.0 | 610.4 | 1,748.5 | 56.3 | 4.165 → 3.163 |
| CLIP Dual `128×128` bs=64 | 12.35 | 730.0 | 624.3 | 1,749.6 | 42.6 | 4.163 → 1.876 |
| Captioner `64×64` bs=32 | 13.19 | 848.0 | 711.1 | 1,814.8 | 48.5 | 222.7 → 48.7 |
| Captioner `128×128` bs=32 | 13.34 | 872.0 | 719.0 | 1,815.6 | 52.1 | 219.2 → 47.5 |

## Findings & engineering actions taken

1. **Pre-NMS top-K guard in `decode_fcos`:** Untrained step-0 FCOS classification/centerness logits start near `0.0` (`sigmoid(0) = 0.5 > 0.25`), which initially passed all ~430 k grid cells into pure-PyTorch NMS. Adding a standard `pre_nms_topk = max(1000, max_detections * 10)` cap before NMS reduced single-image decode time to `307–445 ms` even on untrained weights (and `< 10 ms` once trained).
2. **Focal-loss prior bias initialization for Part 2:** Initial FCOS/CenterNet focal losses start high (`675` / `57,271`) with zero-initialized classification biases because every background cell predicts `p = 0.5`. Initializing FCOS `cls_out.bias = -4.595` (`p = 0.01`) and CenterNet `heat_out.bias = -2.19` (`p = 0.10`) at training start avoids step-0 gradient spikes and accelerates convergence without changing parameter counts.
3. **Segmentation memory scaling:** `512×512` 81-class logits + Soft Dice one-hot tensors reach `3,014 MiB` at `batch_size = 4` (`~1,552 MiB` at `256×256` `batch_size = 8`). Default batch sizes of `8` (detection `512 px`), `4` (segmentation `512 px`), `64` (CLIP dual), and `32` (captioner) fit comfortably with `> 2 GB` VRAM headroom.
4. **COCO 2017 boxes subsets prepared:** `scripts/prepare_coco_boxes.py` joined `annotations_trainval2017.zip` against existing local images with hardlinks: `sources/coco1k-boxes` (1,000 images, 7,190 annotations) and `sources/coco10k-boxes` (10,000 images, 73,960 annotations).
