# Stratal — Architecture

| | |
|---|---|
| Status | Built through M2 (2026-11-14): storage and ingestion (M1); job runtime, events, telemetry, watchdog and host script (M2). Later stages and the UI are not built yet |
| Detail level | Phase 1 is specified. Phases 2–5 are outlined and get detailed at each phase kickoff |
| Decisions | Each major choice has an ADR in [decisions/](decisions/). This document describes the result; the ADRs hold the reasoning |

Requirement IDs refer to [SPEC.md](SPEC.md). Schemas are in [DATA_MODEL.md](DATA_MODEL.md) and interfaces in [API.md](API.md).

## 1. What shapes the design

Five facts about the target machine and the project decide most of what follows.

1. **One 6 GB GPU.** Only one large model fits at a time (RUN-1.4), and local jobs must stay under 5.5 GB (NFR-1).
2. **About 10 GB of RAM for everything.** The laptop has 15.2 GB usable and Windows needs a share, so the WSL VM is capped at 10 GB and all Stratal containers together must stay under 9 GB (NFR-2).
3. **A laptop that sleeps.** It supports only Modern Standby, which suspends the whole Linux VM mid-job (BUG4).
4. **Linux in a VM on Windows.** Everything runs in Docker on WSL2. Files on Windows drives are slow to reach from Linux, and C: is nearly full.
5. **The owner writes the core logic.** Dedupe, version hashing, splits, batching and VRAM handling, scoring and evaluation statistics are implemented by the owner (SPEC §9.1). The architecture keeps those pieces small, pure and separately testable, with the plumbing around them.

Two rules follow and recur throughout:

- **A process is the unit of cleanup.** The only unload that is guaranteed to free VRAM and RAM is the process exiting. Every job therefore runs in its own process.
- **Data is immutable and addressed by content.** Stages never hand data to each other in memory. Each one reads a version and writes a new version.

## 2. Components

```mermaid
flowchart LR
  subgraph WIN["Windows host"]
    BROWSER["Browser (dashboard)"]
    HOST["Host script (keep-awake, sleep events)"]
    SRC[("Source folders")]
  end
  subgraph WSL["WSL2 VM, Docker Compose"]
    API["api (FastAPI)"]
    PG[("postgres")]
    REDIS[("redis")]
    WCPU["worker-cpu"]
    WGPU["worker-gpu"]
    MON["monitor (collector, sampler, watchdog)"]
    INF["inference (models, LLM adapter, RAG, image search)"]
    VOL[("stratal-data volume")]
    subgraph LLMNET["network llm (internal, no gateway)"]
      OLL["ollama"]
    end
  end
  GPU["RTX 4050"]

  BROWSER -->|HTTP and SSE| API
  HOST -->|power events| API
  API --> PG
  API -->|enqueue job| REDIS
  REDIS -->|tasks| WCPU
  REDIS -->|tasks| WGPU
  WCPU -->|events| REDIS
  WGPU -->|events| REDIS
  REDIS -->|event stream| MON
  MON -->|durable rows| PG
  MON -->|live fan-out| REDIS
  REDIS -->|live| API
  WCPU --> VOL
  WGPU --> VOL
  API --> VOL
  SRC -->|read-only mount| WCPU
  WGPU -.->|CUDA| GPU
  MON -.->|NVML| GPU
  API -->|predict, chat| INF
  INF -->|"/api/chat"| OLL
  INF --> VOL
  INF -.->|CUDA| GPU
  OLL -.->|CUDA| GPU
```

| Service | Job | From | GPU | Memory limit (initial) |
|---|---|---|---|---|
| `postgres` | System of record: jobs, events, telemetry, dataset versions, lineage, reviews, reports | M0 | no | 0.5 GB |
| `redis` | Celery broker, event stream buffer, live fan-out, control flags | M0 | no | 0.25 GB |
| `api` | HTTP and SSE. Loads no models and does not import PyTorch | M0 | no | 0.4 GB |
| `worker-cpu` | CPU stages: ingest, clean, preprocess, filter, split, evaluate; since M8 also training on the CPU, from its own image with PyTorch's CPU build (`ml-cpu` extra, ADR-0014 rule 11; 1.97 GB against `api`'s 650 MB); since M12 the corpus stages `chunk`, `index` (bge embeddings) and `retrieval_eval`; since M14 `bundle`, which exports a LoRA run as a zip to train on Kaggle or Colab ([ADR-0027](decisions/ADR-0027-remote-offload-bundles.md)) | M2 | no | 1.9 GB (2.5 GB until M12) |
| `worker-gpu` | GPU stages, one at a time: label and training; since M13b `qlora`, the LLM's 4-bit fine-tune with LoRA, whose adapter registers on the pulled base ([ADR-0014](decisions/ADR-0014-training-jobs.md) Addendum B); since M14 SD 1.5's `generate`, `encode` and `lora` (text→image and its LoRA, [ADR-0026](decisions/ADR-0026-image-generation-and-lora.md)), `img_compare` (the adapter's report against the base) and `lora_import` (a remote run's result, checked and registered, ADR-0027); since M15 `seq2seq` (a translation LoRA or a model from scratch), `translate_compare` (its report) and `translate` (NLLB for chat's *Better*, [ADR-0028](decisions/ADR-0028-translation-and-seq2seq.md)) | M2 | yes | 2,400 MiB (4.5 GB until M8, 3.25 GB until M12, 2,650 MiB until M15) |
| `monitor` | Collector (events to Postgres), sampler (psutil + NVML) with the resource alerts, watchdog (dead and stalled jobs, heat, bottleneck diagnostics; M11) | M2 | NVML only | 0.25 GB |
| `frontend` | Vite dev server for the web UI (React, SPEC §7.4); proxies `/api` to `api`. Its checks run on demand in `frontend-tools` (1.5 GB, profile `dev`, like `dev`) | M6 | no | 0.4 GB |
| `beat` | Scheduled maintenance: telemetry downsampling (NFR-12); since M14b, the drop folder's pickup every 30 s (IMG-1.4.AC2, [ADR-0027](decisions/ADR-0027-remote-offload-bundles.md) Addendum A3), with the drop folder mounted at `/imports` (read-write) and the data volume, to copy a result into `bundles/` | M7 | no | 0.2 GB |
| `inference` | Long-lived process that holds at most one model for `/predict` (REG-1.4, ADR-0016); since M12 also Ollama's adapter (the LLM's lease, load and unload), RAG's retrieval and image search, with bge-small and CLIP's text tower on the CPU ([ADR-0021](decisions/ADR-0021-llm-serving.md), [ADR-0022](decisions/ADR-0022-corpora-and-retrieval.md)); since M13 the router and Florence-2 for chat; since M15 MarianMT, for chat's *Fast* translation (ADR-0028); the `worker-gpu` image, profile `gpu`, port 8100 on the Compose network only | M8 | yes | 1,800 MiB (1.25 GB until M12, 1,350 MiB until M13, 1,550 MiB until M15) |
| `ollama` | Local LLM serving (LLM-1.1): Qwen3-1.7B Q4_K_M, built from the allow-list's verified file. Pinned image, profile `gpu`, only on the internal network `llm` with `inference`, so it reaches nothing outside the host (NFR-7); `inference` decides when it loads and unloads (ADR-0021) | M12 | yes | 1.0 GB |
| Host script | PowerShell on Windows: keeps the laptop awake while jobs run, reports sleep and resume | M2 | – | – |

The limits sum to 9.0 GB, which is how NFR-2 is enforced. Spike S-07 ([RISKS.md](RISKS.md)) measured them while labelling 2,000 images on 2026-11-15: every container stayed under half its limit (worker-gpu 2.2 of 4.5 GB, worker-cpu 0.9 of 2.5 GB), so they are kept, with worker-gpu's headroom left for training in phase 2.

**Revised in M12 (2026-11-27, ADR-0021 rule 11).** `ollama` takes 1.0 GB, from `worker-gpu` (−500 MiB) and `worker-cpu` (−600 MiB), and `inference` gains 100 MiB for the CPU models; the sum stays 9,024 MiB. Ollama's runner peaked at 563 MiB of anonymous memory over 60 RAG questions once its prompt cache was turned off (ERRORS E-023).

**Revised in M15 (2026-12-11, ADR-0028 rule 8, the owner: "Move 250 from worker-gpu").** `inference` goes from 1,550 to 1,800 MiB, now that it also serves MarianMT (TRANS-1.1). Measured on the live service after a restart, with a Florence-2 caption, an image search, a RAG question and all four translation directions: `memory.peak` reached the 1,550 MiB limit with 16,141 limit hits and no kill. A rerun at 1,800 MiB, step by step, showed the cause: the Florence-2 caption step takes `inference` from 694 to 1,621 MiB, while the four translations add 35 MiB. The container also swaps (343 MiB in WSL's swap at 1,800 MiB), which the earlier figures did not count, so `inference` needs about 1.9–2.0 GB once it has used the GPU. Spike S-17c traced 860 MiB of it to the first Florence-2 caption: the host side of the GPU kernels it loads, which stays until the process exits and which no allocator or CUDA setting reduced. The owner chose "Keep 1,800, accept swap": `inference` runs at 1,800 MiB and may keep 150–350 MiB in WSL's swap after a caption, as it has since M13. The 250 MiB come from `worker-gpu` (2,650 to 2,400 MiB; S-17's MarianMT LoRA peaked at 2,169 MiB, labelling at 2.2 GB). The sum stays 9,024 MiB.

**Revised in M13 (2026-12-02, ADR-0025 rule 23, the owner).** `inference` goes from 1,350 to 1,550 MiB: with Florence-2 loaded for chat it held 1,257 MiB, 93 % of its limit. The 200 MiB come from `redis` (256 to 156 MiB; it peaked at 86) and `worker-gpu` (2,750 to 2,650 MiB; 2.2 GB labelling). The sum stays 9,024 MiB.

**Revised in M8 (2026-11-18, ADR-0016 rule 7).** `inference` takes 1 GB from `worker-gpu`, so the sum stays 9.0 GB. Measured from each container's cgroup (`memory.peak`): `worker-gpu` peaked at 1,631 MiB training on CIFAR-10 with 4 loader workers (job_0033, a 2-epoch MLP; the per-process RSS sum said 6.3 GB, counting shared pages once per worker), against 2.2 GB while labelling; `inference` at 397 MiB serving `small_cnn` on the CPU.

## 3. The phase-1 pipeline

A pipeline run is one **job**. It has one **stage** per step, and each stage runs in its own process on the queue that suits it.

| # | Stage | Queue | What it does | Requirements | Core logic by |
|---|---|---|---|---|---|
| 0 | `ingest` | cpu | Scan the source folder, copy files into the blob store, read metadata, reject corrupt and undersized files | DATA-1.1–1.3 | agent |
| 1 | `clean` | cpu | Mark exact duplicates and near duplicates (pHash) | DATA-2.1, 2.2 | agent, at the owner's request (ADR-0012); owner for the thresholds (OC-5) |
| 2 | `preprocess` | cpu | Write resized copies, keep originals | DATA-6.1 | agent |
| 3 | `label` | gpu | Caption each image, then CLIP-score each pair. From M11, also semantic-duplicate clusters from the same CLIP vectors ([ADR-0013](decisions/ADR-0013-semantic-duplicates.md)) | LABEL-1.1–1.3, DATA-2.3 | agent, at the owner's request (ADR-0012) |
| 4 | `filter` | cpu | Mark pairs below the CLIP threshold; validate the image–caption schema | LABEL-1.4, DATA-5.1 | agent for the rule, at the owner's request (ADR-0012); owner for the threshold (OC-5) |
| 5 | `split` | cpu | Group near-copies (12 bits), stratify, assign train / val / test carrying the previous split over, check for leaks, report | DATA-4.1–4.7 | agent, at the owner's request (ADR-0012); shell, lookup, leakage check and report by the agent |
| 6 | `evaluate` | cpu | Build the phase-1 report and store it in `eval_reports`; makes no version and passes its input on | EVAL-1.1 | agent for the statistics, at the owner's request (ADR-0012), and for the assembly |

A **labelled-images** dataset (DATA-5.2, M8, [ADR-0014](decisions/ADR-0014-training-jobs.md) rule 3) runs `ingest → clean → preprocess → split`: ingest records each image's class from its first folder (`label_from: folder`), there is no label, filter or evaluate stage, and the split takes the preprocess version and stratifies by that folder. The request's `dataset_type` picks the order and these defaults (API.md §3.3); clean, preprocess and split keep their parent's `dtype`.

**Tabular** and **labelled-text** datasets (DATA-1.4, M10, [ADR-0019](decisions/ADR-0019-tabular-and-text-models.md)) have one manifest row per record. A tabular source is one CSV or Parquet table; it runs `ingest → clean_table → split`, and its schema (columns, kinds, the target, the task) travels with every version as manifest metadata. *Since M11b* ([ADR-0019](decisions/ADR-0019-tabular-and-text-models.md) Addendum B): a `transform` stage between `ingest` and `clean_table` applies an ordered list of row-local operations (drop, rename, reorder, set_kind, set_target, set_encoding, derive, filter) to a raw table version only, when the request gives them; the operations and the row step are a pure module (`stratal.data.transform`, expressions in `stratal.data.expressions`, parsed by `ast` with a whitelist and never evaluated as code) shared by the stage and the API's preview, so the preview equals the stage's output. A column's `encoding` in the schema (`one_hot`, `embedding`, `ordinal`, `ignore`) reaches classical pipelines (`OrdinalEncoder`, one-hot) and networks (`table_prep`; an `Embedding` input layer, `stratal.train.table_input`, only when a version has embedding columns). A table saved as delimited text (`.txt`, `.tsv`, `.dat`, `.data`) is detected when a tabular source has no `.csv` or `.parquet` (`stratal.data.delimited`: the separator and header from the first 64 KiB) and converted once to Parquet under `converted/` (DATA-1.4.AC2). Ingest and transform stream a table in batches (Parquet 65,536 rows; CSV in two passes), and `clean_table` and `split` record their input's schema hash in their config, so a schema-only change gives new versions. A text source is JSONL or TXT files; it runs `ingest → clean_text → split → tokenize`. `clean_text` normalises (NFKC, whitespace) and drops empty and over-long texts (DATA-2.4); both clean stages mark exact duplicates with the image stage's exact-duplicate unit. The split takes its own path for records inside the same stage: groups by `text_group`, strata by class or target quintile, the owner's assignment unit, and a leakage check by group and content hash. `tokenize` fits a word vocabulary on the train rows only and writes L token IDs per row; the vocabulary is a blob named in the manifest's metadata (`stratal.data.records`, `tables`, `texts`, `record_clean`, `tokenize`).

A **training run** (RUN-1.1, M8, [ADR-0014](decisions/ADR-0014-training-jobs.md)) is a job of kind `train` with one stage, `train`, run by the same supervisor and child process as any pipeline stage. It reads a labelled split, builds a reference model (`stratal.train.reference`), and trains it on the GPU under the lease and the 0.85 cap, or on the CPU. A checkpoint is written after every epoch and every `checkpoint_every_s` (`stratal.train.checkpoint`: safetensors plus JSON, temporary name then rename, only the latest kept); a retry of a killed run resumes from it and replays the rest of the epoch in the same order. With `device: auto`, a model under 1 M parameters times 20 training steps on each device inside the GPU lease and keeps the faster (RUN-1.9); the timings are cached in `cache/device_choice/` per model, input shape and batch size. If the CPU wins, the stage raises `StageHandoff`, the child records the stage's new queue and exits with code 5, and the supervisor requeues the stage on the CPU queue (`running → queued`), where `worker-cpu` trains it. PyTorch is imported only inside the stage, so the API, monitor and beat stay without it.

*Since M12b* ([ADR-0023](decisions/ADR-0023-streaming-training.md), NFR-2.AC2 to AC4): a table or a text is never loaded whole for training. A table's preprocessing is fitted in one streamed pass (`stratal.train.table_stream.fit_streamed`, equal to `table_prep.fit` bit for bit); each split's rows are written once as **compact files** in the job's `rows/` folder (`encode_compact`: per row, the numeric and ordinal values, one slot index per one-hot column, the embedding indices; little-endian float32, targets int64 or float32; texts store their token IDs as int32), then read a row at a time through a memory map (`stratal.train.compact_rows.CompactRows`), and the loader's collate step expands one-hot columns per batch (`expand_batch`). `TablePrep.encode` is `compact` plus that expansion, so training, `/predict` and the files share one encoder. The seeded epoch order is unchanged, so batches and resumes are as before. The files are kept across a pause, a handoff or a wait (`rows/rows.json` records what they were made from; a resume reuses them only if it matches), and deleted when the run completes, fails or is cancelled. The stage reports a `prepare` substage ("Fitting the preprocessing", "Encoding rows") and its process's `peak_rss_mb`.

Manual review (LABEL-1.5) is not a stage. It is a human activity attached to a version (API.md §3.5), and the report uses the version's newest closed review. A report can be built again at any time without a pipeline: `POST /versions/{id}/reports` runs `evaluate` alone, as a job of kind `report`.

**Every stage ends with a commit step**: write the manifest, compute the version ID, record lineage. This is where the "Staging" messages in MON-3 come from (OC-1, accepted by the owner on 2026-11-14).

**Stages are memoized.** Before running, a stage looks for an existing version with the same stage name, parent version and config hash. If one exists it is reused and the stage is marked skipped. Two consequences:

- A crashed pipeline resumes from the last finished stage without redoing earlier ones (NFR-5).
- Changing one setting reruns only what depends on it. A new CLIP threshold reruns `filter` and later stages, and does not caption anything again.

As built in M3, memoization applies to every stage that consumes a version (`run_derived_stage`); ingest has no parent version and always runs, which costs little because its blobs are stored by content. The config hash for the lookup comes from the same function that names versions. Owner code that changes its results bumps `ALGORITHM_VERSION`, which is part of the config, so an old version is not reused for new code.

**Expensive per-item results are cached by content.** Captions, CLIP scores, pHashes and image metadata are stored in a derivation cache keyed by the file's content hash plus the parameters that produced the result. A caption batch is committed to the cache as soon as it finishes. That is how LABEL-1.2 is met: after a kill at 60%, the restarted stage finds 60% of its work in the cache and computes only the rest.

**Corpora (M12, [ADR-0022](decisions/ADR-0022-corpora-and-retrieval.md)).** A `text_corpus` (a folder of Markdown and text) runs `ingest → clean_text → chunk → index` on the CPU worker: one row per document, then one per chunk cut at headings and then by size with overlap, then a version whose manifest names a FAISS index blob of the chunks' bge-small vectors (each vector a `text_embedding` derivation, so re-indexing reuses them). An `instruction_pairs` source (JSONL) runs `ingest → clean_text → split`; M13's fine-tuning reads it through the pairs' adapter. `retrieval_eval` scores an index version on a frozen question set (hit@k) and writes a `retrieval` report, with no LLM call. RAG and image search read these versions from `inference`; chat is `api`'s `POST /chat`, streamed over SSE from `inference` and Ollama.

**The router (M13, [ADR-0025](decisions/ADR-0025-router-and-refinement.md)).** In *Auto*, `inference` runs a LangGraph graph: `classify` (an attached image goes to the captioner; otherwise the nearest of three centroids per route over bge vectors of the frozen dev set, on the CPU, about 20 ms), a node per route that *starts* that route's service, and `fallback`. The graph leaves behind the service's event iterator, streamed as in manual mode, so *Stop* closes the same chain. Only `stratal.inference.router` imports LangGraph; `api` does not have it.

**Caption refinement (M13, ADR-0025).** An optional `refine` stage between `filter` and `split`, on the GPU queue. Each distinct caption goes once through the LLM, its output constrained to a schema and checked, cached by the caption's text. The job holds the GPU lease and drives Ollama itself (`worker-gpu` is on the `llm` network); Ollama is told to unload after 30 s without a call, and `inference` clears what a killed job leaves.

**The assistant (M13, LLM-4.1).** The LLM with six fixed, read-only look-ups (`stratal.inference.tools`), each one `READ ONLY` transaction with a 2 s timeout, at most three per answer, in one answer slot. The answer's numbers and IDs are checked against the look-ups.

**Parallel text (M15, DATA-5.4, [ADR-0028](decisions/ADR-0028-translation-and-seq2seq.md)).** A `parallel_text` dataset runs `ingest → clean_text → split` on the CPU worker, one row per sentence pair. Ingest can keep a random sample of the training pairs and the split each source file's name gives; `clean_text` rejects pairs with an empty side, a side too long, very different lengths or the wrong script. The language pair is manifest metadata that every later stage inherits.

**Translation in chat (M15, TRANS-1.1, ADR-0028).** There are two engines:
- ***Fast*** is MarianMT inside `inference`, loaded through the same holder and GPU lease as every other model there. It covers English with Hindi, Kannada, Malayalam, Tamil and Telugu, ten directions, and can use an adapter trained here.
- ***Better*** is NLLB-200, any pair of its 202 languages. It needs more host memory than `inference` has, so `api` queues a one-stage `translate` job, follows its progress and streams the answer. *Auto* hands Hindi↔Kannada to it.

Either way the text is split into sentences, batched by length, and put back in order (`stratal.translate.batches`).

**Translation training (M15, TRANS-1.2, EVAL-1.4, ADR-0028).** One GPU stage, `seq2seq`, trains a LoRA on MarianMT or NLLB, or a small Transformer from random weights built only from Stratal's own layers. A finished run queues a `translate_compare` job, which translates the split's test pairs with each system and compares BLEU and chrF with a paired bootstrap.

**Dense prediction & multimodal (M19, DATA-5.7, RUN-1.19, RUN-1.20, EVAL-1.9, [ADR-0033](decisions/ADR-0033-dense-prediction-and-multimodal.md)).** A `boxes_masks` dataset (COCO JSON or YOLO `.txt` + optional polygon/RLE or PNG masks) runs `ingest → clean → preprocess → split` on `worker-cpu`, carrying `stratal.classes` and `stratal.has_masks` manifest metadata and resizing semantic masks with nearest-neighbor interpolation (`derived_mask_sha256`, protected by `purge/sweep.py`). Training runs dispatch dense `detect` v2 graphs (`fcos` multi-level P3–P5 shared head, `centernet` P3, `segment` CE + Soft Dice) to `stratal.train.dense_train` and `multimodal` v2 graphs (CLIP dual encoder with EOS-indexed pooling & clamped `logit_scale <= ln(100)`, cross-attention captioner with persisted `vocab.json`) to `stratal.train.multimodal_train`, writing visual validation snapshots (`grid.png`) to the job's `samples/` folder. Completed runs auto-queue `dense_eval` (COCO mAP / mIoU) or `multimodal_eval` (full test-split Recall@k / BLEU / CIDEr-D / CLIP), and `inference` serves all four tasks interactively via `POST /api/v1/models/{id}/m19-predict` under the GPU lease with CPU fallback below 50 M parameters.

## 4. Running a job

```mermaid
sequenceDiagram
  participant UI as Browser
  participant API as api
  participant PG as postgres
  participant R as redis
  participant S as Supervisor (Celery task)
  participant C as Job child process
  participant M as monitor

  UI->>API: POST /api/v1/jobs
  API->>PG: insert job (queued) and stages
  API->>R: enqueue run_stage(job, 0)
  R->>S: deliver task
  S->>PG: claim (queued to running), heartbeat
  S->>C: spawn child process
  C->>R: events (stream)
  R->>M: collector reads stream
  M->>PG: insert events
  M->>R: publish live
  R->>API: live events
  API->>UI: SSE
  C->>PG: commit version, report outcome
  C-->>S: exit code
  S->>PG: stage completed
  S->>R: enqueue next stage
```

### 4.1 Supervisor and child

The Celery task does no real work. It is a **supervisor** that:

1. Claims the stage with a conditional update in Postgres. If the claim fails (the job was cancelled, or the message was delivered twice) it exits. Duplicate deliveries are therefore harmless.
2. Spawns the **child process** that runs the stage.
3. Sends a heartbeat every few seconds and watches for a cancel request.
4. When the child exits, records the outcome. If the child died without reporting (segfault, or killed by the kernel for using too much RAM), the supervisor reads the exit status and records a clear reason. The worker itself stays healthy.
5. Enqueues the next stage on its queue.

The child process sets up structured logging with the job and version IDs bound (NFR-10), an event emitter, and a small reporter thread for its own memory figures. It then calls the stage's code with a **job context**: the object stage code uses to emit events, report progress, and ask "should I stop?".

Postgres is the truth for job state. Celery only delivers "run this stage" messages. Tasks are acknowledged on receipt, so a Redis redelivery after a long run cannot start a second copy.

### 4.2 Job states

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> running: worker claims
  queued --> cancelled: cancel
  running --> completed
  running --> failed
  running --> cancelled: cancel
  running --> paused: pause, or the GPU too hot
  running --> stalled: no progress for T seconds
  running --> queued: interrupted, will resume
  paused --> queued: resume (or cooled, if paused for heat)
  paused --> cancelled: cancel
  stalled --> running: progress resumes
  stalled --> failed: gave up
  stalled --> cancelled: cancel
  stalled --> queued: killed and requeued
  failed --> queued: retry
  completed --> [*]
  cancelled --> [*]
```

Any transition not drawn is rejected, and every transition is written to `job_transitions` with its reason and who caused it (RUN-1.1.AC1). A separate `desired_state` field holds a pause or cancel request until the job reaches a safe point, so the UI can show "cancelling" honestly.

Stages have their own simpler status: pending, queued, running, paused (M8), waiting (M10: a network study's stage between its steps, while the job stays running; ADR-0018 rule 5), completed, failed, skipped, cancelled. A `stalled` job's stage stays `running`: the stage has not stopped, it has gone quiet.

### 4.3 Stopping and recovering

| Situation | What happens |
|---|---|
| User cancels | `desired_state` is set and a Redis flag raised. The child stops at the next safe point. If it has not stopped after a grace period, the supervisor kills the child's process group |
| User pauses (M8, RUN-1.2) | Same flag, set to `pause`. A pipeline stage stops at its next safe point and exits with code 4; a training stage checkpoints at its current step first. The supervisor moves the stage and the job to `paused` and clears the flag. Paused between stages, the next stage waits as `paused`. There is no grace-period kill: the work since the last safe point would be lost. Resume is a new attempt that starts from the checkpoint or the caches |
| Child crashes | Supervisor records `failed` with the reason. Finished stages and cached batches are kept |
| Worker container dies | The watchdog in `monitor` sees the heartbeat go stale and either requeues the job (work is resumable) or marks it failed |
| No progress for T seconds (M8, RUN-1.7) | The watchdog marks the job `stalled` when its running stage has reported no progress or activity for `stall_timeout_s` (300 s, OC-3) while the heartbeat is fresh, so the worker is alive. Progress or activity moves it back to `running`; if the stage ends meanwhile, the supervisor finishes it as usual. The supervisor keeps heartbeating a stalled job, and a stalled job with a stale heartbeat is requeued like a running one. Cancel works as for a running job |
| GPU too hot (M8, RUN-1.6; M11, ADR-0020) | The sampler's `gpu_hot` alert fires once the GPU has been at `thermal_pause_c` (83 °C) for 5 s and asks the watchdog to pause the running GPU job as a user pause would, with `pause_reason: thermal`; the pause records the alert in `caused_by`. The watchdog reads the GPU temperature from the monitor's newest sample for the resume. Below `thermal_resume_c` (75 °C) it resumes the jobs paused for heat, and only those; between the two nothing changes, so the job does not flap. The three limits are the `training` settings saved on SCR-14 (DATA_MODEL §4.13), read before every check |
| Laptop sleeps | See [§8](#8-sleep-and-suspend) |

## 5. Events and telemetry

### 5.1 Events

Stage code calls the job context. It never talks to Redis or Postgres directly.

- **Emit.** The emitter writes each event to the job's local log file and adds it to a Redis Stream from a background thread with a bounded queue. Emitting never blocks the job and never raises into it. If Redis is unreachable the job keeps running and the events remain in the local file (NFR-13).
- **Collect.** The collector reads the stream in batches, inserts into Postgres (idempotent on the event's unique ID), acknowledges, and publishes each event for live viewers. If the collector is down, events wait in the stream and are picked up when it returns. Events that never reached the stream (Redis down, or a lost entry) are backfilled from the job's local file by the supervisor after each stage, on the same unique ID, so each is stored once (M7, ADR-0005).
- **Derive.** From stage events the collector keeps each stage's row current: status, progress, latest activity message, throughput and ETA. The timeline view (MON-4.2) reads those rows instead of replaying events.
- **Deliver.** The API streams to the browser over SSE. A reconnecting client sends the last event ID it saw; the API replays the gap from Postgres and then switches to live. Live uses the same query: a pub/sub message only tells the API to read Postgres again, so nothing can be missed or sent twice. This meets the 1-second target in MON-1.4.

The event shape is the one in SPEC MON-1, plus a unique ID, an event type, and `reason` and `suggested_action`, which are required on WARN and ERROR (MON-1.3). **ETA** (MON-1.5) is remaining items divided by a moving average of throughput.

### 5.2 Telemetry

Two sources, because no single process can see everything:

| Source | Measures | Why there |
|---|---|---|
| Sampler in `monitor` | CPU overall and per core, RAM, disk I/O (psutil); GPU utilization, memory-controller %, VRAM used/total, temperature, power (NVML) | System-wide numbers, independent of any job |
| Reporter thread in the job child | The job's own RSS, and PyTorch `memory_allocated` / `memory_reserved` | Only the owning process can read its allocator (SPEC CL-11) |

The sampler runs every second while any job is active and every 10 seconds when idle (MON-2.2; both settings since M11). It learns which job and stage are active from a small registry the supervisors maintain, and tags each sample (MON-2.3). When a stage completes, the collector computes its peaks from the samples in its time window and stores them in the job summary (MON-2.5). Since M11 the reporter also sends the job's CPU in cores (`cpu_cores`: its process tree's CPU time per wall second, DataLoader workers included).

**Alerts and diagnostics (M11, [ADR-0020](decisions/ADR-0020-alerts-and-diagnostics.md)).** The sampler runs a pure state machine (`stratal.mon.alerts`) on each sample it takes, with no database read: VRAM above 90 % of the card, RAM above 85 % of the VM and the GPU at the pause temperature each fire after 5 s, once per crossing, and re-arm below their re-arm point (5 points lower; temperature at the resume limit). A firing and its clearing are `alert` events; `gpu_hot` also pauses the GPU job through the watchdog. The watchdog raises the fourth alert, `no_progress`, with its stall check. Every action an alert causes records it in `events.caused_by`, and `insert_events` links a `gpu_oom` or `host_oom_killed` failure to a VRAM or RAM alert of its job that is firing or cleared less than a minute before. Every 5 s the watchdog also compares each running GPU stage's last 30 s with MON-3's expected resource (`stratal.mon.diagnose`): with the GPU under 30 %, the job's CPU saturated means data loading, disk reads at the threshold mean the disk, and otherwise the GPU is waiting; a diagnosis is a `diagnostic` event. If the monitor stops, alerts, heat pauses and diagnostics stop with it and jobs carry on (NFR-13). The VRAM manager's loads and unloads are `model_loaded` and `model_unloaded` events with PyTorch's and the card's figures; the inference service now sends its events to the stream with no job, so its loads reach SCR-13 too.

Two things the dashboard must say plainly:

- RAM figures are the **WSL VM's** view, not Windows'.
- NVML "GPU utilization" is the share of time any kernel was running, not how much of the GPU was used (SPEC MON-2 interpretation note).

## 6. Storage

Everything Stratal owns lives on one Docker volume, `stratal-data`, on the Linux side.

```text
/data
├── blobs/sha256/ab/cd/<hash>     immutable files, named by content hash
├── converted/<key>.parquet       delimited-text tables converted for ingest (DATA-1.4.AC2), named by
│                                 the text's hash and dialect; derived, so safe to delete
├── manifests/<version_id>.parquet  one immutable manifest per dataset version
├── jobs/<job_id>/                per-job log, event spool; for training, checkpoints/ (in-run, latest only)
│                                 and, for a table or a text, rows/ (compact files, M12b, ADR-0023); for a
│                                 translation report, report/ (finished translations, until it is stored; E-039)
├── models/<name>/<revision>/     pretrained models from the allow-list, verified by `models pull`
├── registry/<lineage>/<version>/ model.safetensors + model.json for a base or trained version (M8,
│                                 ADR-0015); written as <version>.part/ and renamed into place; an adapter
│                                 (M13b, M14) holds only its LoRA weights and names its base (REG-1.3)
├── generated/<id>/               one text→image request's PNGs and settings (M14, IMG-1.1)
├── translated/<job_id>.json      a chat translation by NLLB, from its job to the API, which deletes it once
│                                 read (M15, ADR-0028 Addendum A)
├── cache/lora-encode/<key>       a split's latents and text embeddings for SD 1.5 at 512 px (M14, IMG-1.2);
│                                 derived, so safe to delete
├── bundles/<run>.zip             an exported LoRA bundle, and <run>-import.zip, the result uploaded back (M14)
└── tmp/                          staging area for atomic writes
```

- **Ingest copies each source file into the blob store once.** After that the source folder can move or disappear without breaking any version, and later stages read from fast Linux storage. Byte-identical files have the same hash and are stored once.
- **A version is a manifest plus references.** The manifest is a Parquet file with one row per item: its content hash, status, the reason for any rejection, and the columns each stage adds. A new version costs only its manifest plus any files that did not exist before (DATA-3.4).
- **Rows are never dropped, only marked.** A manifest carries every row forward with a status (`accepted`, `rejected`, `duplicate`, `filtered`), the stage that decided it, and a reason. Any version can therefore report rejection counts for every stage (EVAL-1.1), and nothing silently disappears (BUG1).
- **Writes are atomic.** A file is written under `tmp/`, flushed, then renamed into place. A crash leaves either the old state or the new one. A version row is inserted in Postgres only after its manifest is in place.
- **One read path.** All code reads a dataset through `load_version(version_id)`, which streams the manifest in batches. Nothing loads a whole dataset into memory (NFR-2).
- **Model weights are registered after they are in place** (M8, ADR-0015). The first run of a lineage writes its base before step 1; every later run of the lineage loads it. At the end the stage writes the version's folder, then marks the version `trained` and commits, and only then removes its checkpoints. A crash in between leaves a registered version and stale checkpoints, which the retry removes without training again.
- **Retention is a job** (M8, ADR-0015 rule 4). After a training run completes or is cancelled, the supervisor queues a `retention` job for its lineage on the CPU queue; `POST /retention/run` queues one on demand. The keep rule (`stratal.registry.policy`) is a pure function, so the dry run, the confirmation of a smaller `keep_intermediate` and the real run work from the same list. Each delete marks the version `deleting` and commits, removes the folder, then records `weights_deleted`; a run first finishes any `deleting` left by a crash and ends by sweeping folders no row accounts for. Writers of registry files and retention share one advisory lock per lineage, so a sweep never removes a folder whose row is still uncommitted.
- **Deleting is a job too** (M12c, ADR-0024). `POST /purge/plan` is a dry run; `POST /purge/run` queues a one-stage `purge` job on the CPU queue with the plan's token, and the job computes the plan again and refuses if it differs. It asks `inference` to release what goes (`POST /release`: an LLM is unloaded and its Ollama copy deleted, cached embedders, towers and indexes dropped), deletes the rows in one transaction in foreign-key order, then the files (registry folders under their lineage locks), then sweeps `blobs/`: it marks every hash named by a remaining manifest's `sha256` or `derived_sha256` column or its metadata, and by the cached derivations it keeps, and deletes unmarked files older than the oldest unfinished job. `BlobStore` refreshes a reused file's time, so a job that reuses a blob during a sweep keeps it. A crash leaves only files nothing names, which the next sweep removes.

- **A remote run keeps its record** (M14, ADR-0027). Exporting a bundle writes a `remote_runs` row with the zip's size and SHA-256; importing a result checks it in eight steps (a safe zip, only allowed files, safetensors, the run it came from, its config, tensor shapes, finite values, a smoke image) before an adapter version is registered with `remote_run_id`. A purge takes a split's encode caches and bundle files, and the row stays with no split (ERRORS E-035).

The version ID is derived from the manifest's content hash and the stage's config hash (DATA-3.2). The exact derivation is the owner's to implement; the contract it must satisfy is in [DATA_MODEL.md](DATA_MODEL.md#3-identifiers).

## 7. GPU and memory policy

VRAM handling is owner-implemented (RUN-1.4, RUN-1.5). The architecture fixes the rules it works within.

- **One process per GPU job.** When the child exits, the operating system reclaims all of its VRAM. No in-process unload has to be trusted for training or pipeline jobs (BUG5).
- **One GPU lease.** A single cross-process lock says who may use the GPU. A job's child holds it for its lifetime. From phase 2 the `inference` service must take it before loading a model and release it after unloading, and from phase 3 the Ollama adapter does the same. The lock is tied to a database connection, so it is released automatically if its holder dies (BUG6).
- **A hard cap below the card's limit.** Each GPU process limits PyTorch to a fraction of VRAM chosen so the driver-reported peak stays under 5.5 GB. PyTorch then raises a catchable out-of-memory error at a known point, whatever the Windows driver would have done (NFR-1, BUG2).
- **OOM is handled at the batch boundary.** For inference-style stages such as captioning, the batch is halved and retried, with a WARN event that says so. For training (phase 2) the job fails cleanly with a suggested batch size (RUN-1.5).
- **Unload is verified, not assumed.** Where a process outlives a model (the phase-2 `inference` service), every unload is followed by a check that allocated VRAM returned to baseline. If it did not, the process restarts itself (RUN-1.4.AC1).
- **Training uses the same manager (M8).** A GPU run loads its model and optimizer as one `TrainingState` and unloads it at the end; `close()` sets gradients to `None` and empties the optimizer's state, and the unload proves allocated memory is back at its baseline before the process exits. A training OOM is caught outside the failed step, once its tensors are gone: what stays allocated is the fixed part, the rest of the step's peak is divided per sample, and the run fails with `gpu_oom` and the largest power of two below the batch that fits 90 % of the cap (RUN-1.5). When the step fails early, its peak is only a lower bound, so the suggestion tends to half the batch; it fit on the card. The inference service probes `close()` once and uses the GPU only if it works.
- **The LLM takes the same lease (M12, ADR-0021).** `inference` takes it before Ollama loads the model, checks the card's free VRAM and that every layer went to the GPU, and gives it back after 60 s idle or at once when a job waits. An unload is checked on the card (NVML) against the baseline measured before the load; if the memory does not come back, the lease is kept and chat refuses with `llm_unavailable`. Chat never falls back to the CPU; retrieval, abstention and image search run on the CPU and need no lease.
- **SD 1.5 is the heaviest user (M14, ADR-0026).** Generation and LoRA hold the model in fp16. LoRA training first encodes the split once (VAE latents and CLIP text embeddings, cached on disk), so the training step holds only the UNet, its rank-8 adapter and 8-bit AdamW over the adapter's parameters. Before a run is queued, `/jobs/validate` estimates its VRAM in parts against the 5.5 GB cap, and the setup drawer shows whether it fits.
- **RAM is bounded from outside.** Each container has a memory limit. A job that exceeds it is killed by the kernel, which cannot be caught in-process, so the supervisor detects it from the exit status and reports "killed: out of memory" with the peak it reached (BUG2, BUG3).
- **Loading is streamed and bounded.** Decoders feed the GPU through bounded queues, so a slow GPU slows the loader instead of filling RAM. Worker counts are derived from the container's memory limit (BUG3).

## 8. Sleep and suspend

Containers cannot keep Windows awake and cannot see it go to sleep. A small PowerShell script on the host does both ([ADR-0008](decisions/ADR-0008-sleep-and-suspend-handling.md)):

- **Prevent.** While the API reports active jobs, the script holds a Windows keep-awake request. This stops idle sleep. It cannot stop a lid-close or power-button sleep.
- **Observe.** The script posts suspend and resume events to the API, so the gap is visible on the job timeline.
- **Recover.** After a resume, the next GPU operation either works or raises. If it raises, the child reports "interrupted" and exits; the job is requeued and resumes from its last committed work in a fresh process. If a fresh process cannot reach the GPU either, GPU jobs are held and an ERROR event tells the user to restart WSL.
- **Limit the loss.** Work is committed per batch (pipelines) or checkpointed by elapsed time as well as by step (training, phase 2), which bounds what a sleep can cost (NFR-5).

Spike S-03 (one run, 705 s of Modern Standby) found the job and the GPU unharmed and the wall clock ahead of the monotonic clock by the length of the sleep. The supervisor and the watchdog use that jump to detect a sleep, and the watchdog then gives every job a grace period before judging its heartbeat.

## 9. Cross-cutting concerns

| Concern | Approach |
|---|---|
| **Configuration** | Pydantic v2 models with validated ranges and defaults; YAML files in `configs/`; environment via pydantic-settings. Every stage stores its fully resolved config and a hash of it. The same models produce JSON Schema for generated forms (UI-2.3) |
| **Logging** | structlog, JSON lines, with `job_id` and `version_id` on every line (NFR-10). One log file per job plus container stdout |
| **Errors** | One exception hierarchy with stable codes. The API maps it to RFC 9457 problem details. Job failures store the same code, a reason and a suggested action ([ADR-0011](decisions/ADR-0011-error-model.md)) |
| **IDs** | Human-readable prefixes: `job_0142`, `ds_7f3a9c21b04e`, `rev_0007`. See [DATA_MODEL.md](DATA_MODEL.md#3-identifiers) |
| **Reproducibility** | Locked dependencies (uv), pinned model revisions, seeds in config, deterministic row order in manifests, version IDs from content and config (NFR-4) |
| **Security** | No `trust_remote_code`, safetensors for weights, skops for scikit-learn models, no pickle from outside. Models are downloaded only by an explicit pull command from an allow-list; at run time the model hub is offline (NFR-7, NFR-8). Since M8 every read of a weights or checkpoint file goes through `train.weights.read_tensors`, which refuses anything that is not safetensors with `weights_unreadable`. Two tests keep it that way: a scan of `src/` and `scripts/` for any call that unpickles, and a tripwire (`stratal.testing.no_pickle`) that fails a whole training run, its resume and a `/predict` if anything unpickles |
| **Testing** | Unit tests for domain logic on synthetic fixtures. Integration tests against real Postgres and Redis. GPU tests behind a marker, run locally. Kill tests for resilience. A meta-test checks every finished P0 has a `test_<ID>_*` (NFR-9) |
| **Dependencies** | None added without naming the requirement that needs it. The API image carries no ML libraries |

## 10. Known bugs and what prevents each

| Bug | Design answer | Proven by |
|---|---|---|
| **BUG1** data lost between stages | Stages pass version IDs, never in-memory data. Immutable manifests written atomically, files stored once by content hash, one read path ([§6](#6-storage)) | Round-trip test per stage |
| **BUG2** OOM crash | Own process per job, hard VRAM cap so OOM is catchable, supervisor reports kernel kills ([§7](#7-gpu-and-memory-policy)) | `test_RUN_1_5_*`, kill test |
| **BUG3** RAM contention | Streamed reads, bounded queues, loader workers sized from the memory limit, per-container limits ([§7](#7-gpu-and-memory-policy)) | Memory profile on a 20k-image run |
| **BUG4** sleep | Keep-awake while jobs run, sleep events on the timeline, per-batch commits, resume in a fresh process ([§8](#8-sleep-and-suspend)) | Freeze/unfreeze test; real sleep test in spike S-03 |
| **BUG5** stale weights in VRAM | Process exit is the unload for jobs; verified unload plus self-restart for the inference service ([§7](#7-gpu-and-memory-policy)) | `test_RUN_1_4_*` |
| **BUG6** VRAM bloat | One GPU lease across training, inference and Ollama; free-VRAM check before every load ([§7](#7-gpu-and-memory-policy)) | Lease contention test |
| **BUG7** disk bloat | REG-2 retention as a job after every run, one rolling in-run checkpoint, content-addressed files never duplicated, orphan sweep and crash recovery in every retention run, a dry run | NFR-14 disk audit (`GET /models/{id}/disk`), `test_NFR_14_*`, `test_BUG7_*`, `test_NFR_15_*` |

## 11. Code layout

```text
Stratal/
├── CLAUDE.md, AGENTS.md, README.md
├── pyproject.toml, uv.lock, compose.yaml
├── configs/            default YAML configs
├── docker/             Dockerfiles
├── host/               Windows host script
├── src/stratal/
│   ├── core/           config, errors, logging, ids, hashing
│   ├── db/             SQLAlchemy models, Alembic migrations
│   ├── storage/        blob store, manifest I/O, derivation cache
│   ├── data/           ingest, clean, preprocess, split, dataset types, versioning
│   ├── label/          captioning, CLIP scoring, filter, review
│   ├── eval/           reports and metrics; since M12 hit@k and the frozen RAG question sets (`eval/rag/`)
│   ├── train/          training: config, reference models, image loader, checkpoints, weights, the train stage (M8)
│   ├── image/          text→image and LoRA for SD 1.5: generate, encode, train, checkpoints, the estimate (M14)
│   ├── translate/      translation: languages, MarianMT and NLLB, batching, chat's job, seq2seq fine-tuning and the from-scratch model, the report (M15)
│   ├── bundles/        Remote offload & compute: format-1 image LoRA and format-2 multi-family train/eval/infer bundles, Data & Weights Packs (`packs.py`, `pack_stage.py`), GPU profiles (`profiles.py`), Colab notebook v1/v2, drop-folder & `.\\remote\\` folder import checks (`checks.py`, `checks_v2.py`) (M14, M21)
│   ├── purge/          deleting as a job: the plan, its token and the run (M12c)
│   ├── build/          the model builder: v1 and v2 multi-input/multi-output graph specs, 112-entry layer library, reusable blocks, one-click fixes, read-only PyTorch codegen, 10 architecture templates + 12 presets (plain Python); compile and from-scratch layers (PyTorch) (M9, M16)
│   ├── registry/       model registry store, the retention keep rule and the retention job (M8)
│   ├── inference/      the inference service: the model holder and its /predict app (M8); the LLM adapter, RAG, citations and image search (M12)
│   ├── pretrained/     the pretrained-model allow-list + dynamic external registry, pull/propose/import-local, pure-Python family table & memory estimator, and header-only model inspector for pulled models, `/inspect`, and `/local-models` (M4, M16, M20)
│   ├── runtime/        job model, state machine, supervisor, child, context, GPU lease, VRAM manager
│   ├── mon/            event schema, emitter, collector, sampler, watchdog
│   ├── api/            FastAPI app, routers, schemas, SSE
│   ├── cli/            command-line entry points
│   └── testing/        fakes, harness and fixtures shared by the tests (shipped so integration tests run in every image)
├── tests/              unit, integration, gpu, chaos, bench, meta
├── frontend/           React app (from M6)
└── docs/
```

Domain code in `data/`, `label/` and `eval/` does not import Celery, Redis or FastAPI. It receives a job context and returns results, which is what lets the owner's logic be tested with plain function calls.

## 12. Later phases (outline)

| Phase | Adds | Architectural effect |
|---|---|---|
| 2 | Training runtime, model builder, classical ML, HPO, registry, retention | `inference` service; checkpoints and pause/resume; registry tables; retention as a job; thermal and stall actions in the watchdog |
| 3 | LLM, RAG, router, tools | Built in M12: the `ollama` service behind the GPU lease, on its own internal network; corpora and FAISS indexes as dataset versions; chat over SSE. M13: the LangGraph router in the API, tools, QLoRA |
| 4 | Text→image and LoRA | Built in M14: SD 1.5 generation and LoRA in `worker-gpu`, the heaviest VRAM user; adapters stored as deltas on the pulled base (REG-1.3); bundles exported on the CPU queue for Kaggle or Colab and their results imported through eight checks, recorded in `remote_runs` (ADR-0026, ADR-0027) |
| 7 | Language modeling from scratch | Built in M17 (ADR-0031): `text_corpus` LM branch (`ingest → clean_text → split → train_tokenizer`) with Rust `tokenizers` in `worker-cpu`, immutable `tokenizer.json` + packed `uint32` blobs protected by blob GC, pure-Python `SampleTokenizer` in `api`, `bf16` + cosine warmup + grad accum + `TopKRouter.last_expert_counts` MoE telemetry + periodic samples in `train/stage.py`, KV-cached `POST /models/{id}/generate` in `inference`, and `lm_eval` BPB/PPL reports |
| 5 | Translation, chat UI | Built in M15: MarianMT in `inference` and NLLB as a short GPU job; the `parallel_text` dataset type; translation LoRAs and a seq2seq model from scratch as one stage, `seq2seq`; chat with every model type in manual and *Auto* mode (ADR-0028) |
| 6 | Free-form model builder, architecture templates, model inspector | Built in M16: `spec_version: 2` multi-input/multi-output DAG beside v1; 112-entry layer library + 9 from-scratch PyTorch units; reusable `model_blocks` snapshotted on train/export (`INV-01`); multi-output weighted-loss training; 10 architecture templates + 12 presets; pure-Python header-only model inspector with read-only `./inspect:/inspect:ro` mount (ADR-0029, ADR-0030) |
| 8 | Generative models from scratch | Built in M18 (ADR-0032): `gen_encode` latent/CLIP pre-encoding stage, GAN (`non-saturating`/`hinge`/`wgan-gp`, spectral norm, EMA) & DiT/UNet (`epsilon`/`v`/`flow`, CFG, EMA) training, `sample_gen` short GPU sampling job, and `gen_eval` (CLIP-FID / Inception-v3 FID, diversity, memorization) |
| 9 | Dense prediction, multimodal & Hybrid VLM | Built in M19 + M19b (ADR-0033 & Addendum A): `boxes_masks` dataset type (`ingest → clean → preprocess → split`), FCOS/CenterNet/Segmentation & CLIP/Captioner training, `dense_eval`/`multimodal_eval`, and **Hybrid VLM** (`RUN-1.22`, `EVAL-1.10`) training jointly on primary `image_caption` + secondary `text_corpus`/`instruction_pairs` (Mode A scratch ViT+MLP+Decoder with `"Hybrid VLM (Text + Image)"` template preset; Mode B live frozen CLIP-B/32 + MLP + 4-bit Qwen3-1.7B + LoRA), forgetting guard (`val_text_bpb`), `hybrid_eval`, and unified text/image/image+text `/m19-predict` |
| 10 | Adapters for every pretrained model type & external models | Built in M20 (ADR-0034): 3 new pretrained roles (`encoder_base`, `vision_base`, `seq2seq_base`), pure-Python family & VRAM estimator, `external_models` DB table + `/data/models/external-registry.json` dynamic catalog, Hub metadata-only `models propose` + local PC drop-folder (`./local-models:/local-models:ro`) & browser chunked upload onboarding (`REG-1.6`), unified `adapter` stage + widened `qlora`/`seq2seq` (`RUN-1.12`), opt-in builder LoRA `> 1 M` (`RUN-1.13`), classical `warm_start`/`partial_fit` continuation (`ML-1.6`), family-aware `/predict` adapter serving in `inference` (`REG-1.7`), and paired `adapter_eval` reports (`EVAL-1.5`) |
| 11 | Remote compute (training, evaluation & batch inference on Kaggle/Colab) | Built in M21 (ADR-0035): `data_packs` table & widened `remote_runs` (`kind`, `family`, `target_profile`, `format_version`, `model_version_id`, `pack_ids`, `output_dataset_version_id`, `eval_report_id`), read-only `./remote:/remote:ro` mount on `api`/`worker-cpu`/`worker-gpu`/`dev`, pure-Python `packs.py` (SHA-256 Data/Weights Packs, `DATA-1.6`) + `profiles.py` (`t4_16gb`/`p100_16gb`/`l4_24gb`/`a100_40gb` & SM 7.5 `fp16` policy, `RUN-1.14.AC2`) + `remote_spot_check.py` (seeded 16-row cross-precision spot-check & local metric recomputation, `EVAL-1.6`), byte-identical standalone `remote_runner.py`/`run_v2.py` (`bundle_v2` stage, `RUN-1.14`), and 3-path `remote_import` (streamed HTTP upload, cap-free `.\imports\`, unlimited in-place `.\remote\<id>\`, 0-VRAM `torch.device("meta")` shape verification, `remote_infer` immutable dataset versions `RUN-1.15`, and `computed_remotely` eval provenance `EVAL-1.6`, `REG-1.8`) |

## 13. Not decided yet

- Hibernate, battery, and a sleep in the middle of a large allocation (spike S-03 covered one clean Modern Standby run).
- Everything marked as an open clarification in [SPEC.md Appendix B](SPEC.md#appendix-b--open-clarifications-not-yet-approved).
