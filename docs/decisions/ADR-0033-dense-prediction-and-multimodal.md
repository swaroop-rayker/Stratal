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

---

## Addendum A — Hybrid Text/Knowledge + Image–Caption VLM (`RUN-1.22`, `EVAL-1.10`, M19b)

**Status:** **Accepted** (2026-12-29; Spike S-23 passed for both Mode A and Mode B1 live CLIP; owner also requested adding `variant="hybrid"` + `"Hybrid VLM (Text + Image)"` preset to the `multimodal` template in SCR-08).

### Context

M19's `multimodal` (`caption`) model trains on `image_caption` splits only, using a caption-only vocabulary. To preserve text fluency/knowledge while learning visual grounding on a single laptop GPU without adding new dataset types or external downloads, M19b introduces joint training on a primary `image_caption` split paired with a secondary `text_corpus` (`train_tokenizer`) or `instruction_pairs` split.

### Decisions

15. **Dual-split `TrainConfig` without a new dataset type (H2):**
    - Extend `TrainConfig` with optional fields (all omitted from `config_hash` when `None` so existing runs keep identical hashes):
      - `secondary_dataset_version: str | None = None` — a `train_tokenizer` version of a `text_corpus` or a `split` version of `instruction_pairs`.
      - `text_mix_ratio: float | None = Field(default=None, ge=0.0, le=0.9)` — fraction of training steps drawn from the text split (default `0.5` when hybrid training is active).
      - `hybrid_mode: Literal["scratch", "pretrained"] | None = None` — `"scratch"` (Mode A, default) or `"pretrained"` (Mode B, gated on Spike S-23).
    - Both primary (`dataset_version_id`) and secondary (`secondary_dataset_version`) IDs are stored in `model_versions.config`, `model.json`, and checkpoint metadata (`INV-01`).
16. **Mode A — From-scratch Hybrid VLM (H1):**
    - `HybridVlmModule` (`src/stratal/train/hybrid_vlm_model.py`) composes:
      1. Trainable ViT patch encoder (`Conv2d` patchify + 2-layer Transformer blocks, default `128×128`, `patch=16` → 64 visual tokens);
      2. 2-layer GELU MLP visual projector (`vision_dim → d_model → d_model`);
      3. Causal Decoder backbone reusing M17's `RMSNorm`, `RoPE`, `GroupedQueryAttention`, and `SwiGLU` sharing the secondary split's `train_tokenizer` vocabulary (persisted as `tokenizer.json` in checkpoints and registry folders, `NFR-7`).
    - **Text-only steps:** pass `[t_0..t_{L-1}]` through token embeddings + causal Decoder; standard next-token CE loss (`loss_text`).
    - **Image–text steps:** concatenate projected visual prefix `[v_1..v_V]` with text embeddings `[<bos>, prompt..., caption..., <eos>]`; mask the visual prefix (and any prompt prefix) with `ignore_index=-100` so CE loss (`loss_vision`) applies strictly to target text tokens.
17. **Mode B — Pretrained CLIP + Qwen3-1.7B Projector / QLoRA (H1, gated on Spike S-23):**
    - Uses already-pulled `clip-vit-b-32-laion2b` vision encoder (`49 × 768` patch tokens, live or pre-cached in `bf16` per S-23 measurement) + trainable 2-layer GELU MLP projector (`768 → 2048 → 2048`) feeding `inputs_embeds` into 4-bit `qwen3-1.7b` (`bf16` embeddings/norms, gradient checkpointing, optional rank-8 LoRA on attention projections, `AdamW8bit`).
    - Saves only trainable projector (`projector.safetensors`) + optional LoRA weights in the registry folder (`weights_kind="full"` or `"adapter"` with `base_model="qwen3-1.7b@70d244c"`), never duplicating the 4 GB base weights.
18. **Catastrophic forgetting guard & SCR-04 telemetry (H3):**
    - Every validation interval scores **both** the secondary text val split (`val_text_loss`, `val_text_bpb`, `val_text_perplexity`) and the primary image–caption val split (`val_vision_loss`, `val_vision_perplexity`).
    - Periodically writes a dual preview snapshot (`step-NNNNNNN/grid.png`) showing both a text-only prompt continuation and 2 image-grounded prompt responses.
19. **Dual-modality evaluation (`hybrid_eval`) & unified serving (`EVAL-1.10`):**
    - One Alembic migration widens `ck_eval_reports_kind` to add `'hybrid_eval'`.
    - `hybrid_eval` stage (`src/stratal/eval/hybrid_eval.py`) computes held-out `test_text_bpb`, `test_text_perplexity`, optional `bpb_delta` and `forgetting_status` (`preserved` if `bpb_delta <= 0.05`, `mild_drift` if `<= 0.20`, `degraded` if `> 0.20`) against same-split baselines, plus vision `bleu`, `cider_d`, optional local `clip_score`, and `reports/<id>/grid.jpg`.
    - Extends `POST /api/v1/models/{id}/m19-predict` (`task: "multimodal_hybrid"`) to accept optional `image_b64` / `blob` and optional `prompt` (supporting text-only, image-only captioning, and image+text grounded generation) with `max_tokens`, `temperature`, `top_k`, `top_p`, and `seed`.

### Addendum A — As built (2026-12-29)

- **Model template (`BUILD-2.1`, owner request):** Added `variant="hybrid"` + `"Hybrid VLM (Text + Image)"` preset inside `multimodal` (`src/stratal/build/arch_templates.py`, `src/stratal/build/arch_templates_builders.py`) so users can build and inspect the Mode A ViT + 2-layer GELU MLP projector + causal Decoder directly in SCR-08 while keeping `len(TEMPLATE_ORDER) == 10`.
- **Owner units (`ADR-0012`):** Delivered stubs, strict xfail tests, and fakes (`3c761dd`), then implemented `src/stratal/train/hybrid_vlm_core.py` (`choose_modality`, `hybrid_causal_lm_loss`, `generate_hybrid_tokens`) and `src/stratal/eval/hybrid_metrics.py` (`HybridRetention`, `compute_hybrid_retention`) (`2750677`).
- **Training, evaluation & serving (`6c868c2`):**
  - Migration `20261229_b9e4d12a7c31_m19b_hybrid_eval.py` widens `ck_eval_reports_kind` with `'hybrid_eval'`.
  - `src/stratal/train/hybrid_train.py` implements both Mode A (scratch compiled v2 graph, exact checkpoint/resume via `ckpt.Checkpoint`, persisted `hybrid_tokenizer.json`, dual validation `val_text_bpb` + `val_vision_loss` + 3-tile preview grids) and Mode B (live frozen `clip-vit-b-32-laion2b` + 2-layer GELU MLP projector + 4-bit `qwen3-1.7b` + rank-8 LoRA saving ~15 MB of trainable `projector.*` + `lora.*` weights).
  - `src/stratal/eval/hybrid_eval.py` implements `hybrid_eval` (auto-discovering latest `lm_eval` baseline BPB on the secondary split when `baseline_version_id` is omitted, scoring text retention + vision BLEU/CIDEr-D/CLIP + `grid.jpg`), auto-queued after `multimodal_hybrid` runs in `report_after_lora`.
  - `src/stratal/inference/m19_serve.py` serves `task == "multimodal_hybrid"` across text-only, image-only, and image+text modes for both Mode A and Mode B.
- **UI (`6f9b270`):** SCR-09 optional Hybrid VLM dual-split setup (`RunScreen.tsx`), SCR-04 dual-modality telemetry & compact `≤320px` previews (`Training.tsx`), and SCR-11 unified *Try it* + `hybrid_eval` retention/vision report (`M19Panel.tsx`). Verified by Vitest (`50` files / `362` tests) and `no-raw-hex`.

