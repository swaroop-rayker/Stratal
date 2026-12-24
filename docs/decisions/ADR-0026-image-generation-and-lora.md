# ADR-0026 — Image generation, LoRA training and the before/after report

**Status:** Addendum A (the image LoRA set up by the user) accepted 2026-12-23. Accepted by the owner on 2026-12-04, as proposed, with departures D1 to D3 and OC-19, OC-21 and OC-22 ("Approve as proposed"). It applies the M14 kickoff decisions K3 to K7, K11, K12 and K15 (approved 2026-12-02, "approved and M13b first. then M14"), with the numbers of spikes [S-14](../spikes/S-14-generation.md) and [S-15](../spikes/S-15-lora.md). Three points depart from what was approved and are listed apart under *Departures from the kickoff*. Bundles (IMG-1.4, K8, K9) are ADR-0027's; adapters on a pulled base (REG-1.3, K10) are ADR-0015 Addendum B's. Builds on [ADR-0006](ADR-0006-gpu-ownership-and-vram-policy.md), [ADR-0007](ADR-0007-memory-budget.md), [ADR-0014](ADR-0014-training-jobs.md) (Addendum B, QLoRA, is the pattern followed here), [ADR-0016](ADR-0016-inference-service.md), [ADR-0021](ADR-0021-llm-serving.md) and [ADR-0025](ADR-0025-router-and-refinement.md); amends ADR-0025's fallback table for `image_gen`.

## Context

- **What is required:**
  - IMG-1.1 (P0): text to image with an SD 1.5-class model; a 512 px image within the VRAM limit.
  - IMG-1.2 (P0): LoRA on a phase-1 dataset version, with fp16, gradient checkpointing and 8-bit Adam; completes locally or remotely.
  - IMG-1.3 (P1): CLIP score of generated images against their prompts, base against LoRA; a report.
  - MON-3.1's Fine-tuning row: "Loading base SD 1.5 + LoRA rank 8", "Gradient checkpointing on", "Step 400/2000 · saving adapter"; loss, learning rate, VRAM headroom, step time, adapter size, sample generations every N steps.
  - The phase-4 done-definition: a LoRA trained on the phase-1 dataset; before/after samples and CLIP score.
- **What exists:**
  - `sd-1.5` pulled and verified (role `image_gen`); diffusers 0.43.0 in `worker-gpu`.
  - M13b's QLoRA: a GPU stage inside a `train` job, adapters registered on a pulled base (`weights_kind`, `base_model`), the purge's refusal for a pulled base with adapters, `/predict` refusing adapters.
  - The router's `image_gen` route, answered `route_unavailable` (ADR-0025).
- **What the spikes measured** (RTX 4050, 6 GB):

| | NFR-1 peak | Time | Host memory (anonymous) |
|---|---|---|---|
| Load SD 1.5 fp16 (cold start) | 2,198 MiB | 10 s | 620 MiB |
| Generate, batch 1, 25 steps | 3,326 MiB | 3.05 s an image | 1,370 MiB |
| Generate, batch 4, 25 steps | 4,252 MiB | 2.69 s an image | 1,370 MiB |
| Encode 788 images at 512 px, VAE batches of 8 | 4,770 MiB | 84 s | 1,545 MiB |
| Train LoRA, 512 px, rank 8, batch 1 | 2,142 MiB | 0.30 s a step | 1,382 MiB |
| 20 samples with the trained UNet | 3,288 MiB | 3.5 s an image | 1,492 MiB |

  Same seed, same image, bit for bit, in two containers. A resume replays the missed steps' losses to 1e-5.

## Decision

### Generation (IMG-1.1)

1. **A generation is a short GPU job** (K3), kind `generate`, one stage `generate`, on the GPU queue, under the lease and the 0.85 cap, in one child process that exits when done (ADR-0006 rule 1). S-14: SD needs about 1.4 GB of host memory while generating, which `inference`'s 1,550 MiB cannot also hold beside the router and Florence-2. The price is a cold start of about 10 s per request.
2. **The request** (`GenerateRequest`, validated in `api`, every field stored with the job, NFR-4):

   | Field | Default | Allowed |
   |---|---|---|
   | `prompt` | – | 1 to 1,000 characters |
   | `negative_prompt` | empty | up to 1,000 characters |
   | `seed` | drawn and stored | 0 to 2³¹ − 1 |
   | `images` | 1 | 1 to 4 (K15) |
   | `steps` | 25 | 10 to 50 |
   | `guidance` | 7.5 | 1 to 15 |
   | `size` | 512 | 512 only in M14 |
   | `adapter_version_id` | none | a trained `adapter` version whose `base_model` is `sd-1.5`'s, weights present |

   The scheduler is DPM-Solver++ (diffusers' `DPMSolverMultistepScheduler`, from the model's own config) and is not a field. The model is `sd-1.5` at the catalog's revision.
3. **Seeds:** image *i* of a request uses its own `torch.Generator("cuda")` seeded `seed + i`. So image 3 of a request is the same whether it was made alone or in a batch, and any image can be made again from its row.
4. **Offline:** the child loads with `local_files_only` and `HF_HUB_OFFLINE=1`. A model that is not pulled fails with `model_not_pulled`, before the lease.
5. **Batches:** the images of a request are made in one batch of up to 4. The job's VRAM estimate for the lease is 3.4 GB for one image and 4.3 GB for four (S-14).
6. **An adapter** is loaded onto the UNet before generating (PEFT, the same target modules it was trained with), checked against its `adapter_config.json`, and unloaded with the process.
7. **Output:** PNG files in `generated/<generation_id>/<n>.png`, and a `generations` row (rule 26). Progress events: "Loading SD 1.5 (fp16)…", the cold start, "Image 2 of 4 · step 18/25", the VRAM peak.
8. **Busy:** from chat, a generation while another job holds the lease (or is queued for the GPU) is refused at once with `gpu_busy`, naming that job, as the LLM is (ADR-0021). `POST /generations` behaves the same. A generation does not queue behind a training run.

### LoRA training (IMG-1.2)

9. **A LoRA run is a `train` job with two stages, `encode` and `lora`** (see *Departures*, D1). `TrainRequest` gains a fourth choice, `lora: LoraConfig`, beside `config`, `classical` and `qlora`. Both stages run on the GPU queue, under the lease and the cap, each in its own child process.
10. **The input is a split version of an image dataset whose rows have captions** (the `label` stage has run). Anything else is refused by `POST /jobs` and `POST /jobs/validate` with `422 validation_error`, `loc: ["lora", "dataset_version"]`. K6: the raw Florence-2 `caption`, not the refined one and not COCO's own (not in the manifest). coco10k's split for the real run, coco1k's for tests and demos.
11. **`encode`** (K4): for every accepted train row, and for the first 64 accepted test rows by row key:
    - the preprocessed image's centre square, resized to 512 with bicubic resampling, to the VAE in fp16 in batches of 4 (S-15: batches of 8 peaked at 4.8 GB); the latent distribution's mean and standard deviation are kept;
    - the caption through CLIP's text encoder (77 tokens, truncated), the last hidden state kept;
    - all fp16, in one safetensors file with the row keys in its metadata.

    The file is stored at `cache/lora-encode/<key>.safetensors`, the key a hash of the split version, the base's name and revision, the size and the encoder's algorithm version, so a second run on the same split reuses it (the idea of ADR-0004 rules 6 and 7, for one file per split rather than one result per item). It is written atomically and checked by its row count before reuse. Its metrics: rows, test rows, images upscaled (most of COCO at 512: 723 of 788 on coco1k), seconds, file size.
12. **`lora`** (K5), the settings in `LoraConfig`, every field stored with the run:

    | Field | Default | Allowed | Note |
    |---|---|---|---|
    | `base` | `sd-1.5` | that only | an `image_gen` model on the allow-list |
    | `rank` | 8 | 4, 8, 16 | S-15: rank barely changes time or memory |
    | `alpha` | 8 | 1 to 64 | LoRA's scale is alpha / rank |
    | `size` | 512 | 512 only in M14 | |
    | `batch_size` | 1 | 1 to 4 | |
    | `accumulate` | 1 | 1 to 16 | updates every N steps |
    | `epochs` | 1 | 1 to 20 | over the encoded train rows |
    | `learning_rate` | 1e-4 | 1e-6 to 1e-3 | |
    | `schedule` | `constant` | `constant`, `cosine` | with `warmup_steps` (default 0) |
    | `weight_decay` | 0.01 | 0 to 0.1 | |
    | `seed` | drawn and stored | | |
    | `checkpoint_every_s` | 300 | 60 to 3,600 | also on pause, and every `checkpoint_every_steps` (500) |
    | `validate_every_steps` | 250 | 50 to 5,000 | rule 15 |
    | `sample_every_steps` | 500 | 0 (off) to 10,000 | rule 16 |

    Fixed, not fields: LoRA on the UNet's attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) with Gaussian initialisation, nothing on the text encoder; the UNet frozen in fp16 with gradient checkpointing; LoRA weights in fp32; fp16 autocast with a `GradScaler`; bitsandbytes' `AdamW8bit`. These three are IMG-1.2's "fp16, gradient checkpointing and 8-bit Adam", named in the config and the setup events.
13. **Everything random comes from the seed and the step** (S-15), so a resume replays exactly the steps it missed:
    - each epoch's order of rows from `random.Random(f"lora:{seed}:{epoch}")`;
    - each step's latent sample (mean + std × ε, times the VAE's scaling factor 0.18215), its noise and its timestep from a CUDA generator seeded from (seed, step).
14. **The loss** is the mean-squared error between the predicted and the true noise (SD 1.5 predicts ε), averaged over the batch.
15. **The validation loss replaces the training loss as the measure of progress.** S-15: a step's training loss depends mostly on its random timestep (0.003 to 0.43), so a few hundred steps of it show nothing. Every `validate_every_steps` steps, and before step 1 and after the last:
    - the 64 encoded test rows, each with 4 timesteps spread evenly over 0–999 and noise and latent samples fixed by the seed, with the LoRA in eval mode and no gradients;
    - their mean squared error, the same inputs every time, so values are comparable within a run and between runs with the same seed.

    It is stored in the run's history and as `val_loss`; the base's (before step 1) as `base_val_loss`.
16. **Samples** (MON-3.1): every `sample_every_steps` steps and after the last, 4 fixed prompts (the first 4 accepted test captions by row key), seed fixed, 25 steps. The VAE and text encoder are loaded for the sample and freed after it, so training itself holds only the UNet and the LoRA. S-15: the sample step peaks at about 3.3 GB, so it, not training, sets the job's VRAM estimate (3.4 GB). Samples are PNGs in `jobs/<job>/samples/step-<n>/`, shown on SCR-04 and kept with the job's folder.
17. **Pause, cancel and heat** are checked between optimizer updates, never inside an accumulation (as QLoRA, ADR-0014 Addendum B). A pause writes a checkpoint and exits; a resume continues from it. RUN-1.6's thermal pause applies.
18. **Checkpoints:** the LoRA weights and the 8-bit optimizer's state in safetensors (bitsandbytes' nested state flattened to `/`-joined keys, as S-12), the scaler, the schedule, the position (epoch, step) and the validation history in JSON. Nothing pickled. About 11 MB at rank 8. Written to `jobs/<job>/checkpoints/` atomically, the last two kept.
19. **Out of memory** fails the stage with `gpu_oom`, the peak and the size reached, and a suggestion (rank 4, or batch 1 if it was larger). Training never changes its own settings (ADR-0014 rule 10).
20. **Registration** (ADR-0015 Addendum B):
    - the result is an `adapter` version on the pulled `sd-1.5` base: `adapter_model.safetensors`, `adapter_config.json` and `run.json` (config, seed, dataset version, base and revision, the licence's name), a few MB;
    - the lineage is named "SD 1.5 · LoRA · <dataset>";
    - its metrics: `val_loss`, `base_val_loss`, `steps`, `trainable_parameters`, `adapter_bytes`, `peak_vram_reserved_mb`, `peak_anon_mb`, `upscaled_rows`;
    - `/predict` refuses it with `adapter_not_servable`, as the QLoRA adapter (it is used through generation, rule 6).
21. **The VRAM estimates for the lease:** `encode` 3.0 GB (VAE batches of 4), `lora` 3.4 GB (the sample step). The stages' measured peaks are logged per job (NFR-1.AC1).

### The before/after report (IMG-1.3)

22. **An `img_compare` report** (K7) is made by a report job after every completed LoRA run, and on demand from the adapter's page. It runs on the GPU queue, one stage, `img_compare`, in one child process.
23. **What it generates:**
    - 100 prompts: the captions of up to 100 accepted test-split rows of the run's split version, the first 100 by row key;
    - each with 2 seeds (fixed from the report's seed), base and LoRA: 400 images, 512 px, DPM-Solver++, 25 steps, guidance 7.5, through rule 3's generators. About 20 minutes on this laptop.
24. **What it measures:**
    - the **CLIP score**: the cosine similarity of CLIP ViT-B/32's (`clip-vit-b-32-laion2b`, pulled) image and text vectors, image against its prompt;
    - a second measure: the image against the **real photo** of that caption, by the same image tower (the label stage's stored vector of the photo when it was made by the same model and revision, otherwise computed);
    - for each measure: the means of base and LoRA; the paired difference per (prompt, seed), its mean and 95 % interval (mean ± 1.96 × s / √n); counts of better, same (|d| < 0.005) and worse;
    - a grid: the first 8 prompts, base above and LoRA below, the same seed.
25. **Storage:** an `eval_reports` row of kind `img_compare` (a new value of `REPORT_KINDS`) on the adapter's version, the report as JSON, and the grid as `reports/<report_id>/grid.jpg`. The 400 images are not kept. Shown on the adapter's page on SCR-11.

### Storage of generated images (K12)

26. **`generations`**, one row per request: `id` (`gen_` + 12 hex), `job_id`, `session_id` (FK to `chat_sessions`, nullable, cascade on delete), `prompt`, `negative_prompt`, `seed`, `images`, `steps`, `guidance`, `scheduler`, `size`, `base_model` (`name@revision`), `adapter_version_id` (FK, nullable, set null on delete), `files` (jsonb: each `{n, path, sha256, bytes}`), `seconds`, `peak_vram_reserved_mb`, `created_at`. Its folder is `generated/<id>/`.
27. **Deleting:** a chat's deletion deletes its generations' rows and folders. The purge (ADR-0024) gains generations: all, or older than a date, as a plan line with their bytes. They are not blobs, so the blob sweep never touches them. An adapter whose version is deleted leaves its generations, with `adapter_version_id` null and the adapter's name kept in the row's `details`.

### Chat (K11)

28. **SCR-12 gains a *Generate* mode** (`chat_messages.mode` `generate`; `inference_requests.kind` `generate`). It sends `{prompt, images, seed?, adapter_version_id?}`. `api` creates the `generate` job, streams its progress events and then the images into the conversation over the same SSE stream, and stores the message with `details.generation_id`.
29. **In *Auto*, the router's `image_gen` node hands off.** The classifier is unchanged, so LLM-3.1's frozen 47 of 50 stands. `inference` answers the route with a `handoff` event (`{to: "generate", prompt}`); `api` then does what rule 28 does. This replaces ADR-0025's `route_unavailable` for `image_gen`; `translator` keeps it until phase 5 (LLM-3.2's test is updated).
30. **When *Search images* and *Generate* are each other's runner-up**, the answer carries `details.alternative` and SCR-12 offers *Search instead* or *Generate instead*. (ADR-0025's test missed two picture requests sent to image search.) SCR-12's *Images* mode is renamed *Search images*.
31. **NFR-6's record:** a chat generation's `inference_requests` row has `model` `sd-1.5`, its revision, `cold_start` true, `load_ms`, `total_ms`, `status`, and `route` `image_gen` in *Auto*.

### Memory (K4, NFR-2)

32. **No limit changes.** `worker-gpu`'s highest host-memory peak in the spikes is the encode stage's, 1,545 MiB of 2,650 (58 %); generation and training stay near 1,380 MiB. Every stage records `peak_anon_mb` (ADR-0014 Addendum B rule 19). A peak within 10 % of a limit comes back to the owner as an ADR-0007 table.

### Who writes what (ADR-0012)

33. The four owner units, handed to the agent on 2026-12-04 ("You write them"); stubs with these contracts, strict expected-failure tests and fakes come first:
    - **`generate_batches(pipe, request, *, on_step, should_stop) -> list[GeneratedImage]`** (`stratal.image.generate`): rule 3's generators, rule 5's batch, progress through `on_step(image, step)`, a stop between steps; an out-of-memory error becomes `gpu_oom` naming the images and size tried.
    - **`LoraTrainingState.open(base_dir, config) -> LoraOpened` and `close()`** (`stratal.image.lora_state`): rule 12's setup on the card under the cap; `close()` returns VRAM to the baseline it found (RUN-1.4's check); out of memory while opening is rule 19's error.
    - **`train_lora_steps(state, cache, start, stop, *, config, on_update, should_stop) -> StepsDone`** and **`validation_loss(state, cache, *, seed) -> float`** (`stratal.image.lora_train`): rules 13 to 15, with updates only at accumulation boundaries.
    - **`compare_generations(pairs) -> GenerationComparison`** (`stratal.eval.img_compare`): rule 24's statistics from per-pair scores, without models, so it is tested on planted numbers (`test_IMG_1_3_*`).

    The agent writes the stages around them: requests and validation, the jobs, encode, checkpoints, registration, events, storage, chat and the screens.

## As built (in progress)

- **The owner units** (rule 33), written by the agent at the owner's request on 2026-12-04: stubs and 30 strict expected-failure tests in `c8a534b`, the units in `b2b5538`. Two contract points were made explicit then: `close()` also empties the fields of the `LoraOpened` it returned, so a caller still holding it does not keep the card; and in `compare_generations` a difference equal to the threshold up to floating-point rounding counts as same. `lora_train` imports `LoraOutOfMemory` relatively (`from .lora_state import …`), which works both in `stratal.image` and in a bundle's `stratal_lora/`.
- **Generation** (rules 1–8, 26), 2026-12-04: `stratal.image.config` (`GenerateRequest`, `GenerateStageConfig`), `stratal.image.generate_stage`, `POST/GET /generations` (`stratal.api.generations`), `create_generate_job` and `gpu_job_in_the_way` in `stratal.runtime.jobs`, the `generations` table and the `generate` mode (migration `2be625efe0df`). An adapter is loaded with PEFT from its `adapter_config.json` and `adapter_model.safetensors` (read by `read_tensors`, NFR-8), refused if a weight does not fit. Tested by `test_IMG_1_1_request.py` (14), `test_IMG_1_1_generations_api.py` (8, the real database) and `test_IMG_1_1_generate.py` (2, the card, a tiny pipeline saved as `sd-1.5`). First live run with the real SD 1.5: `job_0219`, 2 images in 37 s, VRAM peak 3,560 MiB reserved.
- **Chat** (rules 27–31), 2026-12-04: *Generate* mode in `POST /chat` (`stratal.api.chat_generate`: `api` creates the job with `create_generate_job` and follows it, polling the job and its stage every 0.5 s, so `progress` comes from the stage row the collector writes; closing the stream cancels the job); `inference`'s `image_gen` route answers with one `handoff` event, after which `api` continues the same way; the `alternative` offer after `route`; a conversation's deletion removes its image folders. Tested by `test_IMG_1_1_chat_generate.py` (6 on the real database; 1 on the card, the whole stream) and the router's hand-off test. Not yet: the purge's line for generations (rule 27).
- **LoRA training** (rules 9–21), 2026-12-04: `LoraConfig` and `TrainRequest.lora` (`stratal.train.config`), `_create_lora_job` (the seed drawn at creation; both stages carry the split's ID, since `encode` makes no version for `lora` to read); `stratal.image.encode` and `encode_stage` (the cache, reused on a second run); `stratal.image.lora_checkpoint` (LoRA, 8-bit optimizer, scaler, step, update, history; the last two kept); `stratal.image.lora_plan` (where a chunk of steps ends, the learning rate); `stratal.image.lora_stage` (the base's validation loss first, then chunks of `train_lora_steps` ending at the next validation, sample or checkpoint step; samples with the VAE and text encoder loaded for them; the adapter registered on the pulled base). The modules a bundle copies (`encode`, `lora_state`, `lora_train`, `lora_checkpoint`, `lora_plan`) import nothing from Stratal, checked by a test. The adapter's `adapter_config.json` is written by the stage (`r`, `lora_alpha`, `target_modules`, `init_lora_weights`, `base_model_name_or_path`). Tested by `test_IMG_1_2_lora_run.py` (dev) and `test_IMG_1_2_lora.py` (3 on the card: a kill at the first checkpoint, the retry resuming at step 4, the adapter registered and used by a generation; the encode cache reused).
- **The before/after report** (rules 22–25), 2026-12-04: `stratal.eval.img_compare_stage` (and its settings in `img_compare_config`), `create_img_compare_job` and `report_after_lora` (queued by the supervisor when an image LoRA run completes), `POST/GET /model-versions/{id}/reports`, `GET /reports/{id}/grid.jpg`; `eval_reports.model_version_id` (migration `f4a3736582d4`). SD 1.5 and CLIP are loaded together; the base side is the same UNet with its LoRA turned off (`disable_adapters`), so both sides share every other weight. The photo measure computes each photo's vector with the same CLIP rather than reading the label stage's stored one (always the same model, one encode per prompt). A report needs 2 pairs, not 2 prompts: one test caption with 2 seeds is enough. Tested by `test_IMG_1_3_report_parts.py` (dev) and `test_IMG_1_3_img_compare.py` (the card: queued by itself after a run, built on demand, refused for a base).
- **The screens** (SCREENS v8 §3e; mockups `SCR-04finetune_v1` and `M14-sheets_v1`, G2 2026-12-04), 2026-12-04: the drawer's *Image LoRA (SD 1.5)* kind, SCR-09's LoRA setup (`LoraRunScreen`), SCR-04's LoRA view (`LoraView`), SCR-11's adapter lineage, version drawer and before/after report (`ImgReport`). For them: `POST /jobs/validate` estimates an image LoRA (`stratal.image.lora_estimate`: rows, steps, the encode cache, trainable parameters at 199,296 per rank as measured on job_0235, VRAM against the cap, time at the measured 0.55 s a step); `GET /config/schemas/lora` is the request's `LoraConfig`; `GET /jobs/{id}/samples` and its PNGs; `main_metric_name` (`val_loss` for an image LoRA); `adapters` on `GET /pretrained-models`; `building` on a version's reports. **Rule 16, amended to match SCREENS v8's approved slider ("0 = the base"):** a run that starts fresh also writes the base's samples at step 0, with the LoRA off, right after the base's validation loss (one more sample step, about 14 s). Tested by `test_IMG_1_2_setup_api.py` (4, the real database), `test_IMG_1_2_main_metric.py`, and the Vitest files `LoraRun.test.tsx` and `LoraView.test.tsx`.
- **The purge** (rule 27 and the encode cache), 2026-12-05: `generations: {before?}` and `encode_caches: "all" | "orphaned"` in the purge request (ADR-0024); a generation a running job is making is kept; a purged split takes its encode caches. The dialog lists them, and bundles, as lines with their bytes (SCREENS v8). No screen asks for "all generations" or "all caches" yet: the request is the API's; the dialog shows these lines when a split is purged. Tested in `test_M12c_purge.py` (`test_IMG_1_1_*`, `test_IMG_1_2_*`) and `purge.test.tsx`.

- **Addendum A** (2026-12-23):
  - `LoraConfig` gains A1's fields; `LoraSettings.targets` carries the module names to `open`, in Stratal and in a bundle's `run.py`; a run's `adapter_config.json` names its own targets, so generation and import read them from the files.
  - **Trainable parameters per unit of rank,** counted by PEFT on SD 1.5's own UNet config: attention 199,296 (as measured on `job_0235`), feed-forward 174,720, ResNet convolutions 489,600. Convolution adapters are about 2.5 times the attention's.
  - **C9 on the real UNet (2026-12-23), coco1k, rank 8 on all three groups, 160 steps, then cancelled (`job_0333`):** 6,908,928 trainable parameters, as the estimate gives. The training peak was about 2,490 MiB reserved, under the 3.4 GB the sample step sets, so the estimate stands.
  - **A bundle may continue an adapter (A4):** the export copies its weights into the bundle (`parent`, listed and hashed in the manifest); `run.py` checks the hash with every other file, loads them and says so; the import registers the result with that adapter as parent. ADR-0027 rule 7 kept every weights file out of bundles; the agent missed that conflict when drafting A4, the scan caught it, and the owner allowed this one file on 2026-12-23 (ADR-0027 Addendum B).
  - Tested on the card with the tiny SD (`test_RUN_1_10_AC4_an_image_lora_continues_and_its_targets_run`, `test_RUN_1_10_AC4_a_bundle_continues_a_local_adapter`). Memory with the new targets is measured on the real UNet in C9.

## Departures from the kickoff

| # | Approved | Proposed | Why |
|---|---|---|---|
| D1 | K5: "Job kind `lora`, stages `encode` and `train`" | A `train` job with `TrainRequest.lora`, stages `encode` and `lora` (rule 9) | M13b did QLoRA the same way: a `train` job keeps everything built for training (pause, resume, retry, heat, SCR-04's training view, the registry's run version) without a new kind. A stage named `train` already exists and stage names are unique |
| D2 | K14's OC-22: "two LoRA runs' last-100-step losses within 2 %" | Two runs' final **validation** losses within 2 % (rule 15) | S-15: the training loss over a few hundred steps is dominated by the random timestep, so it cannot show two runs agree |
| D3 | K7: 100 test-split captions | Up to 100, and the first 100 by row key | coco1k's split has 98 accepted test rows; "first by row key" makes the set the same every time |

## SPEC changes (entered 2026-12-04)

| ID | Changes | Proposed |
|---|---|---|
| OC-19 | IMG-1.3's "CLIP score" | CLIP ViT-B/32 (`clip-vit-b-32-laion2b`) cosine of each image against its prompt, on up to 100 test-split captions × 2 seeds, base against LoRA with the same prompt, seed and settings; the report gives the means, the paired difference with its 95 % interval, better/same/worse counts and a grid. IMG-1.3.AC1 is met when that report is generated |
| OC-21 | NFR-7.AC1 covers phases 1–3 | Also phase 4's local features: generation, LoRA training and the before/after report run with the network disabled. A bundle's remote run (IMG-1.4) is outside it |
| OC-22 | NFR-4 for phase 4 | Generation: the same request (prompt, seed, settings, model, adapter) gives the same image on this machine. LoRA: two runs with the same data, config and seed give final validation losses within 2 % and CLIP-score means within 0.005; `encode`'s cache key is the same |

OC-20 (IMG-1.4.AC1) is ADR-0027's.

## New dependency

None beyond K2's diffusers 0.43.0 (locked 2026-12-03). bitsandbytes and PEFT are M13b's.

## Alternatives

- **SD held in `inference`** (K3's alternative): no cold start, but 1.4 GB more host memory for `inference` and a GPU model that must give way to every job. S-14 measured it; NFR-2's 9 GB has no room.
- **Encoding images in the training loop:** no cache to manage, but the VAE (160 MB, 4.8 GB peak at batches of 8) on the card during training and every image decoded every epoch. K4's cache costs one pass and about 185 MB per 1,000 images.
- **diffusers' `train_text_to_image_lora.py`:** proven, but its loop, checkpoints and logging are its own; Stratal's pause, resume, heat, events and registry would wrap a script they cannot see into. K2 chose Stratal's own loop.
- **The training loss as the progress measure:** free, but meaningless over hundreds of steps (S-15). The validation loss costs 256 forward passes every 250 steps (an estimate of 10 to 25 s, not measured).
- **A LoRA on the text encoder as well:** more capacity, and twice the setup. Not needed for captions of COCO's kind; can be added as a field later.

## Consequences

- One new job kind (`generate`), two new stages in `train` jobs (`encode`, `lora`), one report kind (`img_compare`), one table (`generations`), one chat mode (`generate`). `worker-gpu` runs all of them; no service changes.
- A chat image takes about 13–15 s (10 s of load). Repeated generations pay it each time; that is the price of not holding SD in memory.
- The encode cache is the largest new data: about 185 MB per 1,000 images at 512 px (coco1k: 145 MB for 788), so about 1.5 GB for coco10k's ~7,900 train rows. Most of it is the captions' text states. The purge gains it as a line (all, or those of deleted split versions), beside the generations.
- Generated images live outside the blob store and are deleted with their chat or by the purge.
- The adapter files carry CreativeML OpenRAIL-M's use restrictions, named in `run.json` and on SCR-11.

## Addendum A — the image LoRA set up by the user (IMG-1.2, RUN-1.10.AC4), proposed 2026-12-23

**Status:** Accepted by the owner on 2026-12-23 ("Approved, you write"): the agent writes every change, the QLoRA loading and its VRAM estimate (owner units, ADR-0014 rule 15) included. It applies the shared rules C1–C9 of [ADR-0028 Addendum C](ADR-0028-translation-and-seq2seq.md) to the image LoRA. *Image LoRA (SD 1.5)* leaves the drawer and is reached from *Fine-tune (LoRA, QLoRA)* by choosing Stable Diffusion 1.5 or one of its adapters.

### Decision

A1. **New fields in `LoraConfig`.** Defaults are today's fixed behaviour (rule 12):

   | Field | Default | Allowed | Today |
   |---|---|---|---|
   | `rank` | 8 | 1–64 (was 4, 8, 16) | |
   | `alpha` | 8 | 1–256 (was 1–64) | |
   | `target_modules` | `["attention"]` | any non-empty subset of `attention` (`to_q`, `to_k`, `to_v`, `to_out.0`), `feed_forward` (`ff.net.0.proj`, `ff.net.2`), `resnet_convs` (`conv1`, `conv2`) | attention, fixed |
   | `schedule` | `constant` | `constant`, `linear`, `cosine` | |
   | `init_from` | none | an image LoRA of the same base (ADR-0028 C3) | |

   `batch_size`, `accumulate`, `epochs`, `learning_rate`, `warmup_steps`, `weight_decay`, `seed` and the checkpoint, validation and sample intervals keep their ranges.

A2. **Rule 12's invariants stay fixed:** the UNet frozen in fp16 with gradient checkpointing, LoRA weights in fp32, fp16 autocast with a `GradScaler`, `AdamW8bit`, nothing on the text encoder. IMG-1.2 names them.

A3. **`resnet_convs`** adds LoRA to convolutions: PEFT supports it, but the adapter is larger (its size is measured in the build, C9) and the generation path must load it. The import checks (ADR-0027 rule 12) accept those keys, and SCR-12's *Generate* loads them. All three are tested with a tiny UNet.

A4. **Continuing an image adapter** (C3) is allowed on this laptop and in a Kaggle or Colab bundle. The bundle carries the parent adapter's files, a few MB, checked by hash on import.

A5. **The estimate** (rule 21) stays set by the sample step (3.4 GB) unless the targets or rank push training above it. It is measured with `feed_forward` targets during the build (C9).

### Consequences

- Image adapters made before this keep working; their `adapter_config.json` names their targets.
- The bundle manifest and `run.py` gain the new fields and the parent adapter. Old bundles still import, without them.
