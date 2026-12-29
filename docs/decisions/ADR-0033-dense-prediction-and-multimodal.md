# ADR-0033 — Dense prediction (`boxes_masks`, detection, segmentation) and multimodal (CLIP contrastive, captioner) training, serving, and evaluation

| | |
|---|---|
| Status | **Accepted** (2026-12-28) |
| Milestone | M19 (Phase 9: `DATA-5.7`, `RUN-1.19`, `RUN-1.20`, `EVAL-1.9`) |
| Supersedes / Extends | Extends [ADR-0029](ADR-0029-free-form-builder-and-templates.md) (`detect` & `multimodal` templates, `GraphModuleV2`), [ADR-0004](ADR-0004-immutable-content-addressed-storage.md) (manifest schema & blob store), [ADR-0024](ADR-0024-deleting-data.md) (`purge` blob reference scanning), [ADR-0014](ADR-0014-training-jobs.md) (`train` stage), [ADR-0015](ADR-0015-model-registry-and-retention.md) (`eval_reports`), and [ADR-0016](ADR-0016-inference-service.md) (`/predict` serving) |

## Context

M16 delivered the `detect` (`fcos`, `centernet`, `segment`, `classify`) and `multimodal` (`dual`, `caption`) templates with exact `BUILD-2.1` parameter parity, plus generic multi-output loss support in `train/multi_loss.py`. Four architectural gaps remain for Phase 9:

1. Stratal has no `boxes_masks` dataset type, manifest columns, mask blob GC wiring, or COCO/YOLO ingestion (`DATA-5.7`).
2. `build_detect` attaches FCOS towers to `p3` and exposes `p4_feat`/`p5_feat` as `"loss": "none"` outputs, with placeholder losses (`bce`/`l1`/`mse`) and no multi-level FCOS assignment, GIoU/Focal/Dice losses, or pure-PyTorch decoding/NMS (`RUN-1.19`).
3. `build_multimodal` pools text with `PoolTokens(mode="last")` (reading `<pad>` instead of `<eos>`), lacks temperature clamping (`ln(100)`), does not persist `CaptionVocab` into checkpoints/registry for offline inference (`NFR-7`), computes `recall_at_5` only per micro-batch, and has no autoregressive caption decoding (`RUN-1.20`).
4. No held-out `mAP`/`mIoU`/`Recall@k`/`BLEU`/`CIDEr-D`/`CLIP` evaluation jobs or interactive SCR-11 *Try it* endpoints exist (`EVAL-1.9`).

This ADR specifies all four areas with **zero new Python or npm dependencies** and unchanged container memory limits (`NFR-2`).

## Decisions

### 1. `boxes_masks` dataset type, manifest schema & GC (`DATA-5.7`, K2)

1. **Manifest schema extension (`src/stratal/storage/manifest.py`):**
   - Append four nullable columns to `_FIELDS` (appended and nullable so no existing version ID changes, `INV-01`):
     - `annotations` (`pa.string()`): compact JSON array of normalized boxes `[{"x1": float, "y1": float, "x2": float, "y2": float, "class_id": int, "iscrowd": bool}]` with coordinates in `[0.0, 1.0]` relative to `(width, height)`. Normalized coordinates stay exact across `preprocess` aspect-preserving resizes.
     - `num_boxes` (`pa.int32()`): count of valid boxes on the row (enables fast summary/filtering without JSON parsing).
     - `mask_sha256` (`pa.string()`): content-addressed 8-bit single-channel (`L` mode) PNG semantic mask stored in `BlobStore` (`0 = background`, `1..C = class_id + 1`, optional `255 = ignore`). `None` for boxes-only datasets.
     - `derived_mask_sha256` (`pa.string()`): nearest-neighbor resized mask written by `preprocess` when resizing images (`DATA-6.1`), keeping the original mask blob untouched.
   - Parquet file metadata records `stratal.classes` (JSON list of class names ordered by `class_id` `0..C-1`) and `stratal.has_masks` (`"true" | "false"`).
2. **Ingest formats & validation (`src/stratal/data/boxes_ingest.py`, `dataset_types.py`):**
   - Auto-detects **COCO JSON** (`annotations.json` or `instances_*.json` alongside image files: parses `categories`, `images`, `annotations` with `[x, y, w, h]` boxes and optional polygon/RLE masks rasterized via `PIL.ImageDraw.polygon` into indexed PNG masks) or **YOLO format** (`classes.txt` + `<stem>.txt` lines `class_id cx cy w h` + optional `masks/<stem>.png`).
   - Validation rejects rows with explicit reason codes (`INV-07`): `missing_file`, `invalid_box` (non-finite, `w <= 0` or `h <= 0`, or out of bounds), `unknown_class`, `missing_mask`, `mask_size_mismatch`, and `empty_annotations` (configurable `allow_empty_images: bool = False`).
3. **Pipeline stages (`ingest → clean → preprocess → split`):**
   - `clean`: reuses exact + pHash near-duplicate removal (`DATA-2.1`, `DATA-2.2`).
   - `preprocess`: resizes accepted images (longer side ≤ `max_side`) and, when `mask_sha256` is present, rescales the mask to the exact `(derived_width, derived_height)` with `Image.Resampling.NEAREST` into `derived_mask_sha256`.
   - `split`: reuses leakage-safe pHash split groups (`DATA-4.2`) stratified on each image's **rarest object class** (or `"background"` if empty) so rare categories appear across `train`, `val`, and `test`.
4. **Purge / GC safety (`src/stratal/purge/`, `INV-02`):**
   - Extend blob reference scanning to include `mask_sha256` and `derived_mask_sha256` alongside `sha256` and `derived_sha256`, guarded by a unit/integration test so purging another dataset never deletes a live mask blob (preventing E-029-style regressions).

### 2. Detection & semantic segmentation training (`RUN-1.19`, K3, K4)

5. **Preserving M16 `detect` `GraphSpecV2` & exact parameter parity (`BUILD-2.1`):**
   - `build_detect` keeps its exact graph structure and parameter counts unchanged.
   - `template_fits_dataset` unlocks `detect` (`task="detect"` and `task="segment"`) for `boxes_masks` (refusing `task="segment"` with a clear field message if `stratal.has_masks != "true"`), while keeping `task="classify"` compatible with `labelled_images`. `build/io.py` adds `TRAINS_ON["boxes_masks"] = "split"` and derives `classes` from `stratal.classes`.
6. **FCOS multi-level shared head (`head == "fcos"`):**
   - A thin runtime wrapper (`DenseDetectAdapter` in `src/stratal/train/dense_runtime.py`) executes the compiled `GraphModuleV2` backbone + FPN to obtain `(P3, P4, P5)` (strides `8, 16, 32`) and applies the **same** compiled `cls_tower`/`cls_out`, `box_tower`/`box_out`, and `ctr_out` sub-modules to all three levels (zero extra trainable parameters).
   - Target assignment (`src/stratal/train/dense_losses.py`, owner unit): assigns ground-truth boxes to level `l` by max distance range scaled by `image_size / 512` (`P3: [0, 64]`, `P4: [64, 128]`, `P5: [128, ∞)`), picking the smallest-area box when multiple overlap; computes **Sigmoid Focal Loss** ($\alpha=0.25, \gamma=2.0$) on `cls`, **centerness-weighted GIoU Loss** on `box` (`F.relu` / `softplus` positive `(l, t, r, b)` distances), and **BCE** on `centerness`.
   - Decoding: thresholds `sqrt(sigmoid(cls) * sigmoid(ctr))` and runs pure-PyTorch class-wise `nms` (zero `torchvision` dependency).
7. **CenterNet (`head == "centernet"`):**
   - Runs on `P3` (stride `8`). Renders per-class 2-D Gaussian center heatmaps (radius derived from box size at IoU `0.7`), trains `heat` with **penalty-reduced Focal Loss** ($\alpha=2, \beta=4$) and `wh` / `off` with masked **L1 Loss** at positive centers; decodes via `3×3` max-pool local peak extraction + top-K (no NMS).
8. **Semantic segmentation (`task == "segment"`):**
   - Bilinearly upsamples `seg_out` (`(B, C+1, H/8, W/8)`) to target mask resolution `(H, W)` and optimizes `ce_weight * CrossEntropy(ignore_index=255) + dice_weight * SoftMultiClassDice` (defaults `1.0` and `1.0`).
9. **Training loop, telemetry & live overlays (`train/stage.py`, K6):**
   - Uses `bf16` autocast (RTX 4050 native), cosine warmup, `grad_accum_steps`, `grad_clip_norm = 1.0`, exact checkpoint pause/resume (including RNG + dataloader position), VRAM `0.85` cap + OOM batch suggestion, and thermal pause safety (`E-039`).
   - Emits per-component losses (`loss_cls`/`loss_box`/`loss_ctr`, `loss_heat`/`loss_wh`/`loss_off`, or `loss_ce`/`loss_dice`) and validation `val_map50` (detection) or `val_miou` (segmentation).
   - Every `sample_every_steps` (and each epoch), renders a fixed-val 2×2 PNG overlay grid (detection: predicted boxes + scores over dashed GT boxes; segmentation: image / GT mask / predicted mask triptych) into `jobs/<job_id>/samples/step-<step:07d>/` served via existing `GET /jobs/{id}/samples`.

### 3. CLIP-style contrastive & captioner training (`RUN-1.20`, K5)

10. **Dual encoder (`multimodal`, `variant == "dual"`):**
    - **EOS-indexed text pooling:** `compile_v2.py` (`_PoolTokens`) accepts an optional `eos_indices` (derived from the input token IDs: index of first `EOS_ID`, else last non-`PAD_ID` token) so `tpool` gathers the true end-of-sequence representation instead of trailing `<pad>` tokens, with zero parameter-count change.
    - **Temperature stability:** `_ContrastiveHead` initializes `logit_scale = ln(1 / 0.07) ≈ 2.659` and clamps `logit_scale.clamp(max=math.log(100.0))` in forward, logging effective `temperature = exp(-logit_scale)` and `logit_scale` to SCR-04.
    - **Full validation-split Recall@k:** At each validation pass, embeds all accepted `val` images and captions into `(N_val, proj)` L2-normalized matrices and computes full-split `val_i2t_r1`, `val_i2t_r5`, `val_t2i_r1`, `val_t2i_r5`, and `val_medr` (replacing misleading micro-batch `R@5`), plus periodic top-3 retrieval preview grids into `jobs/<job_id>/samples/`.
11. **Image captioner (`multimodal`, `variant == "caption"`):**
    - Trains with shifted `next_token` cross-entropy (`ignore_index=PAD_ID`), `bf16` autocast, cosine warmup, and exact pause/resume.
    - Autoregressive decoding (`generate_caption` in `src/stratal/eval/multimodal_metrics.py`, owner unit): encodes image patches once through the vision tower + `vproj`, then decodes tokens causally from `BOS_ID` until `EOS_ID` or `max_tokens` (greedy, temperature, top-k, top-p).
    - Periodically renders a 2×2 PNG strip of fixed val images with predicted vs reference captions into `jobs/<job_id>/samples/` plus structured sample events.
12. **Persisted tokenizer artifact (`NFR-7`):**
    - `train/stage.py` writes `vocab.json` (for `CaptionVocab`, deterministic from train split) or `{"kind": "clip_b32", "model": "clip-vit-b-32-laion2b", "vocab_limit": ...}` into both checkpoints and `registry/<lineage>/<version>/vocab.json` (referenced in `model.json`) so offline inference and evaluation always use the exact training vocabulary.

### 4. Interactive serving (`REG-1.4`, K7) & held-out evaluation (`EVAL-1.9`, K8)

13. **Serving in `inference` (`src/stratal/inference/`):**
    - Models (`detect` ~12 M, `multimodal` ~12–15 M) load under the GPU lease with CPU fallback when GPU is busy (`≤ 50 M` params, matching M8/M17) so `inference` stays well inside its `1,800 MiB` cap.
    - Extends `POST /api/v1/models/{version_id}/predict` with typed task payloads:
      - `detect`: `{image_base64 | dataset_row_key, conf_threshold (0.25), nms_iou (0.5)}` → `{boxes: [{x1, y1, x2, y2, class_id, label, score}], width, height, device}`.
      - `segment`: `{image_base64 | dataset_row_key}` → `{mask_png_base64, classes, class_area_pct, width, height, device}`.
      - `multimodal_dual`: `{mode: "retrieve" | "zero_shot", query?, top_k?, image_base64 | dataset_row_key?, candidate_labels?}` → `{results: [{row_key, score, caption?}] | scores: [{label, score}], device}`.
      - `multimodal_caption`: `{image_base64 | dataset_row_key, temperature (0.0), top_k (40), top_p (0.95), max_tokens (48), seed (0)}` → `{caption, clip_score?, device}`.
14. **Evaluation reports (`dense_eval`, `multimodal_eval`) & Alembic migration:**
    - One Alembic migration widens `eval_reports.kind` check constraint to add `'dense_eval'` and `'multimodal_eval'`.
    - Auto-queued after `detect`/`segment`/`multimodal` training completes (and on demand via `POST /model-versions/{id}/reports` with optional `{"others": [version_ids]}` for side-by-side comparison):
      - **`dense_eval` (detect):** pure-NumPy COCO `mAP@[0.50:0.95]` (101-point interpolation), `mAP@0.50`, `mAP@0.75`, `AR@100`, per-class AP table, and GT-vs-predicted grid (`reports/<id>/grid.jpg`).
      - **`dense_eval` (segment):** `mIoU`, pixel accuracy, mean class accuracy, macro Dice, per-class IoU table, and GT-vs-predicted mask grid (`reports/<id>/grid.jpg`).
      - **`multimodal_eval` (dual):** full held-out test `I2T`/`T2I` `Recall@1/5/10`, `MedR`, mean pos/neg cosine similarity gap, and retrieval gallery (`reports/<id>/grid.jpg`).
      - **`multimodal_eval` (caption):** test `BLEU` (sacreBLEU), in-house `CIDEr-D` (reusing `stratal.eval.task_metrics`), `CLIP` similarity (via already-pulled `clip-vit-b-32-laion2b`), test perplexity, and image + predicted/reference caption gallery (`reports/<id>/grid.jpg`).

## Consequences

- **Zero new Python or npm dependencies**; `api` remains at `400 MiB` (no ML imports) and all `compose.yaml` memory limits remain unchanged (`NFR-2`).
- **One small Alembic migration:** widens `eval_reports.kind` (+ `'dense_eval'`, `'multimodal_eval'`).
- **Four nullable columns appended to `manifest.py`**; zero breaking changes to existing dataset version IDs, model lineages, or M16 template parameter counts.

## Alternatives

| Option | Why not |
|---|---|
| Store raw polygon arrays or base64 masks inside Parquet rows | Bloats manifest RAM on `api` (risking E-024/E-025 OOM); content-addressed PNG blobs stream cleanly |
| Add `torchvision` (NMS) and `pycocotools` (mAP) | New C/Cython dependencies with slim-container build risk; pure PyTorch/NumPy covers both cleanly |
| Duplicate FCOS head towers for P4 and P5 in `build_detect` | Triples head parameters and breaks M16 `BUILD-2.1` parity |
| Keep `PoolTokens(mode="last")` for CLIP text tower | Pools `<pad>` tokens on short captions instead of `<eos>`, degrading retrieval accuracy |

## As built (2026-12-29)

- **Spike S-22 finding:** Untrained step-0 FCOS logits (`sigmoid(0) = 0.5 > 0.25`) produced ~430 k candidate boxes before NMS. Added a `pre_nms_topk = max(1000, max_detections * 10)` cap inside `decode_fcos` and focal prior bias initialization (`cls_out.bias = -4.595`, CenterNet `heat_out.bias = -2.19`) in `dense_train.py`.
- **Lazy ML imports in eval stages:** `dense_eval.py` and `multimodal_eval.py` keep `DenseEvalConfig` / `MultimodalEvalConfig` pure Python at module top level so `stages.py` registers both stages cleanly inside `api` without importing `torch` or `numpy`.
- **SCR-03 mask overlays & SCR-04 live visual previews:** Added `GET /blobs/{sha256}?colorize_mask=true` (pure Pillow RGBA palette rendering in `api`, immutable cache headers) for SCR-03 overlays, and extended `GET /jobs/{id}/samples` / `GET /jobs/{id}/samples/{step}/0.png` to recognize `grid.png` snapshots written by `dense_train.py` and `multimodal_train.py`.
- **Interactive serving endpoint:** Added `POST /api/v1/models/{id}/m19-predict` forwarding to `inference`'s `POST /m19-predict` (GPU lease + CPU fallback below 50 M params) so existing `POST /models/{id}/predict` `Prediction` schemas stay 100% backward compatible.
