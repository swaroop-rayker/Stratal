# ADR-0032 — Generative models from scratch: GAN, DiT, and UNet training, sampling, and evaluation

| | |
|---|---|
| Status | **Accepted** (2026-12-27) |
| Milestone | M18 (Phase 8: `RUN-1.17`, `RUN-1.18`, `IMG-1.5`, `EVAL-1.8`) |
| Supersedes / Extends | Extends [ADR-0029](ADR-0029-free-form-builder-and-templates.md) (`gan`, `dit`, `unet` templates & `GraphModuleV2`), [ADR-0026](ADR-0026-image-generation-and-lora.md) (`encode` cache, `generations` table, SCR-04 live sample grids), [ADR-0014](ADR-0014-training-jobs.md) (`train` stage), and [ADR-0015](ADR-0015-model-registry-and-retention.md) (`eval_reports`) |

## Context

M16 delivered the `gan`, `dit`, and `unet` architecture templates, their parameter parity against known models (DCGAN, DiT-XL/2, SD 1.5 UNet), and the `AdaLNZero`, `DiTBlockLayer`, `UNetLevelBlock`, `TimestepEmbedding`, `ClassEmbedding`, `SD15VAELayer`, and `CLIPB32TextLayer` library entries. However:

1. `gan` compiles as a single sequential graph (`g_tanh → d_in`) with no `G`/`D` training split, no real PyTorch `spectral_norm` on discriminator convolutions, and no adversarial training loop.
2. `SD15VAELayer` and `CLIPB32TextLayer` compile to shape-faithful `_FrozenStub` placeholders; loading SD 1.5's VAE alongside a 41.6 M UNet during training would waste VRAM on the 6 GB RTX 4050.
3. `dit` and `unet` have no denoising or flow-matching training loop, no EMA shadow weights, no classifier-free guidance (CFG) dropout, no iterative sampler, and no generative evaluation report.

This ADR defines the exact stage contracts, graph compilation hooks, checkpoint/weight layouts, serving path, and evaluation schema for M18 with **zero new Python or npm dependencies**.

## Decisions

### 1. Pre-encoding cache (`gen_encode` stage, K3)

1. **When `gen_encode` runs:** When `POST /jobs` starts a training run for a `dit` or `unet` spec with `space == "latent"` or `cond == "text"`, the job queues a two-stage GPU pipeline: `gen_encode → train` (mirroring M14's `encode → lora` split). Pixel-space unconditioned/class-conditioned `dit`, `unet`, and all `gan` runs queue only `train`.
2. **Cache key & storage (`cache/gen-encode/<key>.safetensors`):**
   - Key = `sha256({split_version_id, image_size, space, cond, xdim, vae_rev, text_rev, v: GEN_ENCODE_VERSION})[:24]`.
   - For `space == "latent"`: encodes accepted `train` rows and up to `VALIDATION_ROWS = 64` `val`/`test` rows (sorted by `row_key` for `NFR-4` determinism) with the pulled frozen `sd-1.5` fp16 VAE (`AutoencoderKL.encode().latent_dist.mean * 0.18215` + `.std * 0.18215`), stored as fp16 `(N, 4, H/8, W/8)` tensors.
   - For `cond == "text"`: encodes each row's caption with pulled frozen `clip-vit-b-32-laion2b` (`xdim == 512`, `CLIPTextModel`, `(N, 77, 512)` fp16) or `sd-1.5` CLIP text encoder (`xdim == 768`, `(N, 77, 768)` fp16), plus the empty-string unconditional embedding `(1, 77, xdim)` for CFG dropout.
   - The `gen_encode` child process exits immediately after writing the cache file, releasing 100% of VAE/CLIP VRAM before `train` starts (`ADR-0006`).
   - Re-running with the same split/size/conditioning is an instant cache hit.

### 2. GAN training (`RUN-1.17`, K2)

3. **`G`/`D` sub-graph split without changing M16 specs:**
   - A `gan` `GraphSpecV2` (identified by `spec.template.id == "gan"` or presence of outputs `generated` and `score`) is split cleanly in `compile_v2.py` (`compile_gan_pair(spec, input_shapes)`) at the `generated` output node (`g_tanh`):
     - **Generator (`G`)**: all ancestors of `generated` (including `z`, optional `label` → `gclass`).
     - **Discriminator (`D`)**: all nodes downstream of `generated` feeding `score` (including optional `dproj` class projection), with `d_in` reading either `G(z)` (fake) or a real image batch scaled to `[-1, 1]`.
   - When `dnorm == "spectral"` in template params, `compile_gan_pair` wraps every `Conv2d` in `D` with `torch.nn.utils.parametrizations.spectral_norm` (zero extra trainable parameters, preserving exact `BUILD-2.1` counts).
   - **Validation guard:** `wgan-gp` with `dnorm == "batch"` is refused in `check_template_config` / `POST /jobs` naming `dnorm` (BatchNorm couples batch samples and invalidates per-sample gradient penalties).
4. **Alternating training loop & owner unit (`src/stratal/train/gan_losses.py`):**
   - Separate optimizers `opt_g` and `opt_d` (Adam with configurable `lr_g`, `lr_d`, `gan_beta1` defaulting to `0.5` for `non-saturating` and `0.0` for `hinge`/`wgan-gp`, `gan_beta2 = 0.999` or `0.9`).
   - Each step runs `dsteps` discriminator updates (detaching fake images `fake.detach()`; computing `gradient_penalty` with `λ = 10.0` for `wgan-gp`) followed by 1 generator update (freezing `D` params via `requires_grad_(False)` during the `G` backward pass to save compute and memory).
   - Optional generator EMA (`ema_decay`, default `0.999`; `0.0` disables), updated after each `G` step.
   - **Live telemetry & sample grids (`K6`):** Emits `loss_g`, `loss_d`, `d_real`, `d_fake`, and `gp` (for `wgan-gp`) in `stage_progress` events. Saves a fixed-noise 4×4 PNG grid (`jobs/<job_id>/samples/step-<step:07d>/grid.png` + individual `0.png..3.png`) using a fixed `z_fixed` (saved in checkpoints so resumed runs evolve the exact same images).
   - **Checkpoints & weights:** Checkpoints save `G`, `D`, `G_ema`, `opt_g`, `opt_d`, `sched_g`, `sched_d`, RNG states, `z_fixed`, and `(epoch, batches_done, global_step)`. Final registered weights store `model.safetensors` (both `G` and `D` state dicts with prefixes `g.` / `d.`) plus `ema.safetensors` (`G_ema` weights when enabled) and `model.json` (`kind: "gan"`, `spec`, `classes`, `has_ema`).

### 3. DiT & UNet diffusion / flow-matching training (`RUN-1.18`, K4)

5. **Template extensions (backward-compatible with M16):**
   - `dit` template gains `pred: Literal["epsilon", "v", "flow"] = "epsilon"` (default `"epsilon"` preserves all M16 counts and hashes).
   - `unet` template widens `pred` from `["epsilon", "v"]` to `["epsilon", "v", "flow"]`.
   - `dit` compilation for latent training skips the frozen `venc`/`vdec` wrapper nodes and accepts `(4, H/8, W/8)` noisy latents directly from `gen_encode`, while keeping the full graph spec intact for parameter/diagram parity.
6. **Unified schedules & objectives (`src/stratal/train/diffusion.py`, owner unit):**
   - **Diffusion (`epsilon` / `v`):** `NoiseSchedule(steps, kind="linear" | "cosine")` computes $\beta_t, \alpha_t, \bar\alpha_t$ in fp64 (cast to model dtype). Forward noising: $x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1 - \bar\alpha_t} \epsilon$. Targets: $\epsilon$ (for `epsilon`) or $v = \sqrt{\bar\alpha_t}\epsilon - \sqrt{1 - \bar\alpha_t}x_0$ (for `v`). If DiT `sigma=True` (output channels = $2C$), MSE is computed on the first $C$ channels (mean/noise prediction) plus a small VLB/variance regularization term on the variance channels.
   - **Rectified Flow / Flow Matching (`flow`):** Continuous $t \in [0, 1]$ sampled from a logit-normal distribution (`sigmoid(randn)`) or uniform; straight-line path $x_t = (1 - t) x_0 + t \epsilon$; target velocity $u_t = \epsilon - x_0$; timestep passed to `timestep_embedding` as $t \cdot 1000$.
   - **CFG dropout:** When `cond != "none"`, drop conditioning with probability `cfg_drop_prob` (default `0.1`): for `class`, replace with `null_class` index (`classes`); for `text`, replace with the pre-encoded empty-prompt embedding.
   - **Precision, memory & EMA:** `bf16` autocast default on RTX 4050 (`fp32` fallback on CPU), `grad_accum_steps`, `grad_clip_norm = 1.0`, optional `grad_checkpointing` on DiT/UNet blocks, and EMA shadow weights (`ema_decay = 0.999`, stored in `ema.safetensors`).
   - **Validation & periodic samples:** Computes validation loss over the fixed validation set (reporting overall `val_loss`, `ema_val_loss`, and 4 timestep-quartile MSE buckets `q1..q4`). Every `sample_every_steps` (default `500`), generates a fixed-seed 2×2 (256 px latent) or 4×4 (32/64 px pixel) preview using EMA weights (25 DDIM or Euler steps); for latent models, temporarily loads frozen `sd-1.5` fp16 VAE decoder only to decode the 4 latents, then immediately deletes it and calls `torch.cuda.empty_cache()` before resuming training.

### 4. Reproducible sampling (`IMG-1.5`, K5)

7. **Short GPU job (`sample_gen` stage on `worker-gpu`):**
   - `POST /api/v1/models/{version_id}/sample` accepts:
     `{count (1..16, default 4), seed?, sampler ("gan" | "ddpm" | "ddim" | "euler" | "heun"), steps (1..200, default 25), guidance_scale (1.0..15.0, default 3.5 for conditioned / 1.0 for unconditioned), class_label?, prompt?, use_ema (default true), session_id?}`.
   - Validates `version.weights_status == "present"` (else `409 weights_deleted`) and model family (`gan`/`dit`/`unet`).
   - Creates a `generations` row (Alembic migration adds nullable `model_version_id` FK `ON DELETE SET NULL`, `sampler`, `class_label` to `generations`) and queues a `sample_gen` job on `gpu`.
   - Inside `sample_gen`: acquires `gpu_lease`, sets `0.85` VRAM cap, loads the trained safetensors (`ema.safetensors` if `use_ema` and present, else `model.safetensors`), runs deterministic per-image `torch.Generator(seed + i)` sampling, unloads the denoiser before loading the frozen `sd-1.5` VAE decoder (for latent models), writes atomic PNGs to `generated/<gen_id>/<n>.png`, updates `generations`, and exits (guaranteeing baseline VRAM return, `RUN-1.4`).
   - Because generated files live in `generated/<gen_id>/` and `generations`, M12c/M14 purge and chat session deletion clean them up automatically.

### 5. Generative evaluation (`EVAL-1.8`, K8)

8. **`gen_eval` report job (`src/stratal/eval/gen_eval.py`):**
   - Alembic migration widens `eval_reports.kind` check constraint to add `'gen_eval'`.
   - Auto-queued after GAN/DiT/UNet training completes (or on demand via `POST /model-versions/{id}/reports` with optional `{"others": [version_ids], "num_samples": 500}`).
   - Generates `num_samples` images (default `500`, configurable `64..2048`) with fixed deterministic seeds and computes features on both generated images and held-out test images (plus train features for memorization check):
     - **CLIP-FID** (always computed, zero downloads): Fréchet Distance on `clip-vit-b-32-laion2b` 512-d L2-unnormalized image features.
     - **Inception-v3 FID** (computed when `inception-v3-tv` is pulled): standard 2048-d Fréchet Distance using a pure-PyTorch Inception-v3 feature extractor loading the allow-listed safetensors weights (zero `timm` dep, zero pickle, `NFR-8`).
     - **Intra-sample diversity:** mean pairwise cosine distance among generated CLIP embeddings (flags mode collapse if near 0).
     - **Train-memorization check:** 95th-percentile and max cosine similarity between generated images and train-split images (flags verbatim copying).
     - **CLIP prompt score:** mean CLIP image–text cosine for text-conditioned UNets.
     - **Visual grid:** `reports/<id>/grid.jpg` showing real test images (top rows) vs generated samples (bottom rows).
9. **Allow-list entry for Inception-v3 (only upon explicit download approval):**
   - Add `inception-v3-tv` (`role="fid_encoder"`, safetensors only, pinned revision & SHA-256) to `src/stratal/pretrained/catalog.py`, and add `"fid_encoder"` to `USES`, `STOPS`, and `ROLE_STAGES` (`("gen_eval",)`) in `src/stratal/pretrained/status.py` (guarding against E-034).

## Consequences

- **Zero new Python or npm dependencies**; `api` stays at `400 MiB` (no ML imports) and `inference` stays at `1,800 MiB`.
- **One small Alembic migration:** widens `eval_reports.kind` (+ `'gen_eval'`) and adds nullable `model_version_id`, `sampler`, `class_label` to `generations`.
- **No breaking changes** to M8–M17 lineages, config hashes, or template parameter counts.

## Alternatives

| Option | Why not |
|---|---|
| Keep SD 1.5 VAE loaded in VRAM during DiT/UNet training | Wastes ~1.2 GB VRAM and 3–4× step time; `gen_encode` mirrors M14's proven K4 pattern |
| Serve scratch GAN/DiT/UNet inside long-lived `inference` | Risks breaching `inference`'s `1,800 MiB` cap when combined with SD 1.5 VAE decoder |
| Add `clean-fid` or `torchmetrics` + pickle `.pth` Inception weights | Violates `NFR-8` (no unpickling) and adds unnecessary dependencies when `scipy`/`torch` are already locked |
| Split GAN into two separate `GraphSpecV2` objects | Breaks M16's single-spec `gan` template and `BUILD-2.1` parameter parity |
