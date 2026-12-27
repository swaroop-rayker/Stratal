# Stratal

A local, end-to-end ML lifecycle platform that runs on consumer hardware. It turns raw data into versioned datasets, trains and fine-tunes models, evaluates them, and serves them through a chat UI and an engineer dashboard.

**Status:** phases 1 to 7 (milestones M0 to M17) are built; phase 7 (from-scratch language modeling: subword tokenizers, Decoder & MoE training, KV-cached generation, and BPB evaluation, milestone M17) is ready on `m17-language-lm`. Progress is tracked in [docs/MILESTONES.md](docs/MILESTONES.md).

## Target machine

One laptop: RTX 4050 (6 GB VRAM), about 15 GB of RAM, Windows 11 with Docker Desktop on WSL2. Everything is designed to fit inside that: under 5.5 GB of VRAM per job and under 9 GB of RAM in total.

## Setup

You need Docker Desktop (WSL2 backend) and git. Python runs only inside containers.

1. Cap WSL's memory. Create `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown` and start Docker Desktop again:

   ```ini
   [wsl2]
   memory=10GB
   swap=4GB
   ```

2. If your antivirus or network inspects HTTPS, put its root certificate in `docker/certs/` as a `.crt` file. See [docker/certs/README.md](docker/certs/README.md). Skip this otherwise.

3. Build and start:

   ```bash
   docker build --target base -t stratal-base -f docker/Dockerfile .
   ```

   ```bash
   docker compose --profile dev --profile gpu build
   ```

   ```bash
   docker compose up -d
   ```

4. Check it: open `http://127.0.0.1:8000/api/v1/health`. It returns `{"status":"ok", ...}` when postgres, redis and the data volume are reachable.

## Everyday commands

| Purpose | Command |
|---|---|
| Start / stop the stack | `docker compose up -d` / `docker compose down` |
| All quality gates | `.\scripts\check.ps1` |
| Quality gates without integration tests | `.\scripts\check.ps1 -Fast` |
| Check the GPU from a container | `docker compose run --rm worker-gpu python scripts/spikes/s01_gpu_check.py` |
| Quality gates plus GPU tests | `.\scripts\check.ps1 -Gpu` |
| Quality gates plus the timing benchmarks (NFR-11) | `.\scripts\check.ps1 -Bench` |
| Phase-1 acceptance run on the live stack | `docker compose run --rm dev pytest -q -s -m acceptance tests/acceptance` |
| Phase-5 acceptance: chat's four model types, translation and a fine-tune (about 30 minutes, longer if the card gets hot; quiet machine) | `docker compose --profile gpu up -d`, then `docker compose run --rm dev pytest -q -s -m acceptance tests/acceptance/test_M15_phase5_acceptance.py` |
| Store a job's events the database missed | `docker compose run --rm dev python -m stratal.cli events backfill --job job_0042` (or `--all`) |
| Logs | `docker compose logs -f api` (or `worker-cpu`, `monitor`, `beat`) |
| Apply database migrations | `docker compose run --rm dev alembic upgrade head` |
| Start a pipeline job | `POST http://127.0.0.1:8000/api/v1/jobs` (see docs/API.md §3.3); sources go under `.\sources` |
| Review a sample of a version | `POST http://127.0.0.1:8000/api/v1/versions/{id}/reviews` with `{"sample_size": 50}`, then `PUT …/reviews/{rev}/items/{n}` and `POST …/reviews/{rev}/close` (docs/API.md §3.5) |
| Build or read a report | `POST http://127.0.0.1:8000/api/v1/versions/{id}/reports`; `GET …/versions/{id}/reports/latest` (docs/API.md §3.6) |
| Open the web UI | http://127.0.0.1:5173 (the `frontend` service, started with the stack) |
| Frontend checks (also in `check.ps1`) | `docker compose run --rm frontend-tools sh -c "npm run typecheck && npm run lint && npm test && npm run build"` |
| Regenerate the frontend's API types after an API change | `docker compose run --rm frontend-tools npm run api:types` |
| Keep Windows awake while jobs or tests run | `.\host\stratal-host.ps1` |

### Training an image LoRA on Colab (IMG-1.4, ADR-0027)

1. **Models → Train a model…**, a captioned split, *Image LoRA*, then *Kaggle/Colab bundle* and **Export bundle**.
2. On the export job's page: **Download bundle** and **Colab notebook**. Put the zip in Google Drive (any folder) or keep it on the laptop.
3. In Colab: **File → Upload notebook**, then **Runtime → Run all**. Allow Drive when Colab asks, or pick the zip when the notebook asks. About 10–15 minutes on the free T4.
4. Save the `rr_…-output.zip` it downloads into **`.\imports`**. Within a minute Stratal imports it (the same eight checks as an upload) and moves the file to `.\imports\done\`, or to `.\imports\refused\` with a `.txt` giving the reason. Or upload it on **Models → Import LoRA…**

### Translating, and fine-tuning a translator (TRANS-1.1, TRANS-1.2)

1. Pull the models once: `docker compose run --rm dev python -m stratal.cli models pull --all`.
2. **Chat → Translate**: *Fast* (MarianMT) translates between English and Hindi, Kannada, Malayalam, Tamil or Telugu. *Better* (NLLB-200) translates between any of 202 languages, as a GPU job of about 20 to 40 seconds. NLLB's licence is CC BY-NC: no commercial use.
3. **To fine-tune:** put a folder of sentence pairs in `.\sources`, ingest it as *Parallel text*, then choose *Train a model…* on its split. The report compares the result with the model it started from.

### Free-form model builder, architecture templates & model inspector (M16: BUILD-2, REG-1.9, REG-1.10)

- **Build → Architecture templates**: 10 parameterised templates (Decoder, Encoder, Encoder–Decoder, MoE, ViT, CNN, UNet, DiT, GAN, Multimodal) with 12 known-model presets (from DCGAN 6.34 M up to Mixtral 8×7B 46.7 B) that compile through the same v2 graph engine and match `sum(p.numel())` exactly.
- **Build → Free-form**: multi-input / multi-output DAG canvas with 112 layer entries across 13 groups, reusable blocks (`×N` repeats with own or shared weights), one-click shape/route fixes, weighted multi-loss training, and a read-only PyTorch code view + safe JSON import/export.
- **Models → Inspect**: drop any `.safetensors`, `.gguf`, or `config.json` folder into **`.\inspect\`** (mounted read-only at `/inspect`) or inspect any pulled allow-list model. Reads headers only (refusing pickle/ZIP files and symlink escapes), shows exact tensor/parameter breakdowns, generates universal structural diagrams for any architecture (`REG-1.11`), and maps matching architectures to *Open in the builder*.

### Language modeling from scratch (M17: DATA-4.9, RUN-1.16, RUN-1.21, LLM-6.1, EVAL-1.7)

- **Tokenizer pipeline:** In *Start pipeline* on a *Text corpus*, switch target to **Language modeling** (`ingest → clean_text → split → train_tokenizer`) to train a deterministic Byte-level BPE or Unigram tokenizer strictly on `train`, pack `uint32` token streams, and test subword splits live on SCR-03's *Tokenizer* tab.
- **Decoder & MoE training:** Select a `train_tokenizer` version in *Train a model → Network* to auto-fill `vocab` and `ctx` on the `decoder` or `moe` template, train with `bf16` mixed precision, linear warmup + cosine decay, gradient accumulation, live perplexity/BPB, MoE router-health bars, and periodic sample completions on SCR-04.
- **Generation & BPB evaluation:** Generate completions with `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, and incremental KV-cache on SCR-11 (*Try it — Generate*), and compare models fairly across tokenizers by held-out **bits-per-byte (BPB)** in `lm_eval`.

### Template sizing & VRAM benchmark (Spike S-19, 2026-12-26)

Measured on the RTX 4050 (6 GB) with the 0.85 VRAM cap ([docs/spikes/S-19-template-sizing.md](docs/spikes/S-19-template-sizing.md)): all 12 known-model presets match compiled `sum(p.numel())` to the exact parameter on PyTorch's `meta` device, and all 10 template defaults plus the multimodal `image_text_moe` design train within **74–1,856 MiB peak VRAM** (cap 5,100 MiB) and **908–1,476 MiB `RssAnon`** (`worker-gpu` cap 2,400 MiB).

## Benchmarks (NFR-3)

Measured on 2026-11-15 on the RTX 4050 Laptop GPU (6 GB) in the M4 demo (`job_0006`): 1,000 COCO 2017 images through the whole phase-1 pipeline as one job, in about 2 minutes 20 seconds. Florence-2-base with `<CAPTION>`, fp16, three beams, batch 16; CLIP ViT-B/32.

| Stage | Throughput | Notes |
|---|---|---|
| ingest | 91 files/s | reads through the Windows mount (spike S-04) |
| clean | 202 images/s | pHash, exact and near duplicates |
| preprocess | 139 images/s | COCO images are already ≤ 640 px, so nothing was resized |
| label | 8.9 images/s overall | captioning about 10 images/s, CLIP scoring about 100 pairs/s; model loads 1.5 s and 0.6 s |
| filter | under 0.1 s | with schema validation (DATA-5.1), 0.28 s on 994 rows (M5, `job_0008`) |
| split | 0.17 s for 985 rows | including the all-pairs leakage check over 148,683 cross-split pairs (M5, `job_0010`) |
| evaluate | 0.03 s | the phase-1 report (M5, `job_0010`) |

- **NFR-3 (captioning ≥ 2 images/s):** met five times over; no change to the target is needed.
- **Peak VRAM while labelling:** 4.20 GB in use on the card (NVML, the Windows desktop's 0.22 GB included); PyTorch allocated at most 3.55 GB. NFR-1's limit is 5.5 GB.
- **Peak RAM of the label process:** 2.5 GB, under the GPU worker's 4.5 GB container limit.
- **At 2,000 images** (spike S-07, `job_0007`): 4 minutes 56 seconds end to end, labelling at 8.7 images/s; every container under half its memory limit.
- **At 10,000 images** (M5, `job_0013`): 17 minutes end to end. 2,983 images came from the cache (they are also in coco1k and coco2k); the other 6,949 were captioned at 8.7 images/s, with no out-of-memory retry at batch 16. The split took 5.6 s, including its leakage check over 16.5 million cross-split pairs.
- Spike S-06 has the same captioners at batch sizes 4, 8 and 16 ([docs/RISKS.md](docs/RISKS.md)).

### Phase-1 acceptance (M7, 2026-11-17)

`job_0026` ran **20,000** COCO 2017 images (`coco20k`: coco10k plus 10,000 images never captioned) through all seven stages in **27.4 minutes**, measured by `tests/acceptance` from the stack's own telemetry:

| Stage | Minutes | Notes |
|---|---|---|
| ingest | 4.37 | 76 files/s; no per-item cache, so a crash here restarts it (NFR-5 bound: 10 minutes) |
| clean | 1.00 | 19,873 rows hashed or read from the pHash cache |
| preprocess | 1.54 | |
| label | 19.86 | **9,917 new captions, 8.3 images/s** over the whole stage (model loads and CLIP scoring included); 9,926 from the cache; batch 16 throughout |
| filter, split, evaluate | 0.48 together | 19,644 rows kept; split `ds_005e3e700ee8`; report 13 |

- **NFR-2 (RAM under 9 GB):** the WSL VM's used memory peaked at **3.9 GB**.
- **NFR-1 (VRAM under 5.5 GB):** the job's PyTorch reserve peaked at **3.87 GB**; the card's total at 4.20 GB.
- **NFR-3 (captioning ≥ 2 images/s):** 8.3 images/s on uncached images, four times the target.
- **NFR-5 (no more than 10 minutes lost to a crash):** clean, preprocess and label resume from per-batch caches (the kill tests, `test_NFR_5_*`); the stages without one take at most 4.4 minutes on 20,000 images.
- **coco10k again** (`job_0025`): the same versions as M5's `job_0013`, from the ingest version to the split, in 2 minutes 21 seconds (ingest reread every file; every later stage was a memoized hit).

### Monitoring overhead (NFR-11, M7)

`check.ps1 -Bench`: a CPU-bound synthetic stage with one event per item (about 50 events a second, far above a real stage), three runs with monitoring off and three on. On a quiet machine: runtime **+0.02 %**; the `monitor` process used **1.58 % of the machine's 16 logical CPUs, which is 25 % of one core**, mostly the collector storing and publishing each event. That is within NFR-11, which the owner reads as a share of the machine (SPEC OC-6).

**Again in M11 (2026-11-22)**, with the alerts run on every sample, the diagnostics every 5 s and the job's CPU in its memory reports (ADR-0020): runtime **+0.35 %** (median of three: 23.36 s on, 23.28 s off), and the `monitor` process at **1.54 % of the machine**, 24.7 % of one core. Still within both limits; the added runtime is mostly the reporter reading the job's process tree each second.

### Training demo (M8, 2026-11-19)

`job_0051` trained the reference CNN (`small_cnn`, 0.29 M parameters) on CIFAR-10 (`ds_f8e67211dd94`) on the GPU for 30 epochs: **84.3 %** validation accuracy in 108 s of training.

- **Pause and resume from SCR-07:** the pause saved a checkpoint at global step 3,244 (epoch 9, step 260; 3.3 MB in 124 ms), and the resumed attempt started at step 3,244. While paused, SCR-11 showed the run as `partial`, with its weights in the checkpoint; once complete, it was `trained` and the lineage's latest version, `mv_359e979462ab`. Each epoch's checkpoint took about 28 ms.
- **NFR-1:** PyTorch's peak reserve was **420 MB**. `test_NFR_1_*` measures 0.79 GB for the same CNN at batch 512.
- **Retention:** run automatically after the run completed (`job_0052`). Under `keep_intermediate = 0` it deleted the weights of `job_0030` and `job_0031` (2.3 MB, as the dry run predicted) and kept the base, the latest and the pinned `mv_e80834ce01b0`; the deleted versions keep their metrics. The disk report matches the bytes on disk with no orphans.
- **Prediction:** SCR-11's try-out answered in 146 ms, on the CPU, since RUN-1.4 was not written yet. A deleted version answers `409 weights_deleted`. With RUN-1.4 written (the same day), `/predict` runs on the GPU: 3.3 s to load the model the first time, then 2 ms a prediction; switching versions unloads back to the baseline.

### Model builder demo (M9, 2026-11-19)

On SCR-08 a CNN was built layer by layer from the palette on the CIFAR-10 split `ds_f8e67211dd94`: two 3×3 convolutions of 32 channels, each with batch norm and ReLU, a max pool and a global average pool, then the locked head to 10 classes: **10,602 parameters**, checked by the server on every edit. SCR-09 started it with the defaults (10 epochs, batch 128, Adam): `job_0053` timed both devices and chose the **GPU (6.9 ms a step against 74.6 ms on the CPU)**, trained in **65 s** to **53.6 %** validation accuracy and peaked at **302 MB** of VRAM. It registered `mv_0cfa1ce88a16` in a new lineage, `my_model · cifar10`, found on SCR-11.

### Phase-2 acceptance (M11, 2026-11-22)

`tests/acceptance/test_M11_phase2_acceptance.py` ran on the live stack, through the API as SCR-08 and SCR-09 do. It took the built-in *Small CNN* template's spec, checked by `POST /model-specs/validate` against the CIFAR-10 split `ds_f8e67211dd94`, and trained it for 10 epochs with seed 11, batch 128, on the GPU:

| Run | Job | Version | Minutes | Val accuracy | Test accuracy | PyTorch VRAM peak | RAM peak (VM) |
|---|---|---|---|---|---|---|---|
| A | `job_0116` | `mv_889c2071d7a5` | 1.0 | 83.4 % | **83.97 %** | 422 MB | 4.25 GB |
| B | `job_0118` | `mv_a038110eecdb` | 1.0 | 83.3 % | **84.00 %** | 422 MB | 4.26 GB |
| C, killed | `job_0114` | `mv_ebaa40d9620f` | 1.8 | 83.4 % | 83.78 % | 422 MB | 4.25 GB |

- **NFR-4 (one seed, test accuracy within 1 point, OC-11):** A and B differ by **0.03 points**. An earlier pair (`job_0110`, `job_0112`) differed by 0.29.
- **NFR-1 (VRAM under 5.5 GB):** PyTorch's peak reserve was **422 MB**, and the card's total 758 MB.
- **NFR-2 (RAM under 9 GB):** the VM's used memory peaked at **4.26 GB**.
- **NFR-5 (at most 10 minutes lost):** the GPU worker of run C was killed with `docker kill` at epoch 4. The watchdog requeued the run, a new worker resumed it from its epoch-7 checkpoint ("Resuming from checkpoint: epoch 7/10"), and it completed. Work lost, from that checkpoint to the worker's last event: **35 s**.
- **The registry and Try it (SCR-11):** every run registered a trained version with test metrics. `/predict` answered for a test image from the latest version, on the GPU, or on the CPU while a run held the card. A first run's version had its weights deleted by retention (`keep_intermediate` 0), and `/predict` refused it with `409 weights_deleted`, as REG-2.7 asks.
- **Container memory (K12):** `memory.peak` was **2.08 GiB** for `worker-gpu` (limit 3.25 GB), and **851 MiB** for `inference` serving on the GPU (limit 1.25 GB). That is about 15 % under the old 1.0 GB limit, which is why it moved.

### Phase-3 acceptance (M13, 2026-12-02)

`tests/acceptance/test_M13_phase3_acceptance.py` and `test_M12_llm_acceptance.py` ran together on the live stack, through the API as SCR-12 does, with Qwen3-1.7B (Q4_K_M) in Ollama on the GPU: 5 of 5 passed in 7 minutes.

| Requirement | Measured |
|---|---|
| **LLM-3.1** (the router, 45 of 50) | **47 of 50** on SPEC's five routes (95 % Wilson 84–98 %), each of the 70 test requests routed exactly as in the router's one recorded run; image search 9 of 10, the assistant 8 of 10 (reported apart). Choosing a route: median 46 ms, max 1.2 s (the first, loading the embedder) |
| **LLM-2.1** (citations, decision 11) | **39 of 42** answers whose sources held a labelled section cite it (93 %; 90 % needed); no citation of a source the model was not given; 4 answered "I don't know" |
| **NFR-6** (decision 11) | **20 of 20** met: chat first token median 24 ms (max 50 ms; under 2 s needed), RAG answers median 0.58 s (max 1.5 s; under 8 s needed), the model warm |
| **NFR-1** (VRAM under 5.5 GB) | The card peaked at **2.0 GB** while the LLM refined coco1k's 912 captions (`job_0193`, 5.5 min, 2.8 captions/s, none failed, none from the cache), and at **1.9 GB** while chat ran |
| **NFR-2** (RAM under 9 GB) | The WSL VM peaked at **4.2 GB** while refining and **3.7 GB** while chat ran |

- **The test set is the agent's.** The owner asked the agent to write it, and `routing_report`, on 2026-12-02. Its author had seen the router's dev set and mistakes, so 47 of 50 is weaker evidence than an independent set (ADR-0025, *As built*).
- **Refined captions do not match their images better** (LABEL-1.7): on coco1k, mean CLIP score 0.302 refined against 0.314 raw, paired difference −0.012 (95 % −0.014 to −0.010). The LLM drops the objects that tie a caption to its picture.
- **Rebuilt for this run.** coco1k, coco10k and stratal-docs were deleted on 2026-12-01 and rebuilt from `sources/`; the 128-token index came back with its old ID, `ds_710b60b40962`.

### Phase-4 acceptance (M14, 2026-12-09)

`tests/acceptance/test_M14_img_acceptance.py` ran on the live stack, through the API as the screens do, with SD 1.5 (fp16) on the GPU: 3 of 3 passed in 2 h 18 min.

| Requirement | Measured |
|---|---|
| **IMG-1.1** (a 512 px image within the VRAM limit) | The same request twice gave **the same image, bit for bit** (SHA-256 `7e77b7424400…`); one image in about 14 s, 8 s of it loading SD 1.5 |
| **IMG-1.2** (a LoRA on the phase-1 dataset) | coco10k's split, rank 8, one epoch: **7,870 steps in 56 min** (0.43 s a step), the encode cache reused (1.4 GB); a 6.4 MB adapter, `mv_801689365f40`. Validation loss 0.14409 for the base, **0.14395** after training |
| **IMG-1.3** (before/after, CLIP score) | Report 31, 200 pairs (100 test captions × 2 seeds), 22.5 min. CLIP score to the prompt: base 0.3414, LoRA 0.3334, **difference −0.0080** (95 % −0.0122 to −0.0038; better 60, same 23, worse 117). CLIP score to the real photo: **+0.0333** (95 % +0.0251 to +0.0415; better 132, worse 52). The grid is stored |
| **NFR-4** (as OC-22) | Two coco1k runs with one seed: validation loss **0.145518 and 0.145518** (gap 0.0000 %; 2 % allowed); CLIP-score means 0.3425 and 0.3416 (gap **0.00089**; 0.005 allowed); the same encode cache |
| **NFR-1** (VRAM under 5.5 GB) | The card peaked at **3.6 GB** generating and training, **4.2 GB** building the report |
| **NFR-2** (RAM under 9 GB) | The WSL VM peaked at **4.4 GB** |

- **The LoRA moves SD 1.5 very little.** One epoch at rank 8 and learning rate 1e-4 lowers the validation loss by 0.1 %. Its pictures look more like COCO's photos (+0.033) and match their captions slightly less (−0.008). The requirements ask for the report, not for an improvement; stronger settings are a question for later.
- **The first attempt, on 2026-12-08, hung** at step 3,866 after an NVIDIA driver error (ERRORS E-036). This run is the second, the next day.

### Phase-5 acceptance (M15, 2026-12-23)

`tests/acceptance/test_M15_phase5_acceptance.py` ran on the live stack, through the API as the screens do. Every check passed, in about 16 minutes over two runs (see the last note).

| Requirement | Measured |
|---|---|
| **UI-1.1** (every model type, by hand and through *Auto*) | 8 of 8. By hand, model loads included: LLM 8.5 s, caption 19.4 s, one image 34.5 s, translation 2.6 s. *Auto* chose the right route each time |
| **TRANS-1.1** (every supported pair) | *Fast*: 10 of 10 directions, 0.5–2.9 s. *Better*: 6 of 6 among English, Hindi and Kannada, 18–25 s with NLLB's load. Hindi→Kannada through *Auto*: 20 s |
| **`gpu_busy`** | While the LoRA trained, the LLM, both translation engines and image generation refused and named the job |
| **TRANS-1.2** (a LoRA beats its base) | iitb50k, 3,073 steps in 8 min (`job_0348`, `mv_fa3dbe00f08d`). Report 40, 2,506 test pairs: **BLEU 9.87 → 11.27**, +1.40 (95 % +1.08 to +1.76); chrF 32.3 → 34.6; 1,321 sentences better, 383 the same, 802 worse |
| **EVAL-1.4** (scratch against pretrained, one split) | Report 39: BLEU **1.17** from scratch, **9.87** for MarianMT |
| **NFR-4** (one seed, final validation losses within 2 %) | **3.991115 and 3.991115**, against the first run of 2026-12-12. BLEU 11.29 and 11.27. *Fast* from English and *Better*'s Hindi→Kannada gave the same text twice |
| **NFR-1** (VRAM under 5.5 GB) | The card peaked at **3.7 GB** (drawing an image) and 3.6 GB (training) |
| **NFR-2** (RAM under 9 GB) | The WSL VM peaked at **5.2 GB** |

- **The checks test the script, not the meaning.** "Every pair translates" means an answer in the right script. Quality is measured for English→Hindi only.
- **Two runs.** In the first, two very short answers fell between the monitor's 10 s samples, and the training check looked for the new version in the wrong field. Both were mistakes in the test. It was corrected, and those three checks then passed, the last on the same trained LoRA.

## Documentation

| | |
|---|---|
| [docs/KICKOFF.md](docs/KICKOFF.md) | What was agreed and what happens next |
| [docs/SPEC.md](docs/SPEC.md) | Requirements |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How it is built |
| [docs/DATA_MODEL.md](docs/DATA_MODEL.md) | Schema and invariants |
| [docs/API.md](docs/API.md) | Interfaces |
| [docs/MILESTONES.md](docs/MILESTONES.md) | Plan and current status |
| [docs/RISKS.md](docs/RISKS.md) | Risks and spike results |
| [docs/decisions/](docs/decisions/) | Architecture decision records |

## Phases

1. Data operations, image→text auto-labeling, evaluation
2. Training runtime, model builder, classical ML, hyperparameter search
3. LLM: caption refinement, RAG, router, tools
4. Text→image LoRA fine-tuning
5. Translation, full chat UI, dashboard polish
