# ADR-0034 — Adapters across pretrained model families, external model proposals, builder LoRA, and classical continuation

**Status:** Accepted by the owner on 2026-12-30 ("approved"; M20 kickoff `K1`–`K10` approved 2026-12-30). Accompanying short addenda: [ADR-0014 Addendum D](ADR-0014-training-jobs.md), [ADR-0015 Addendum C](ADR-0015-model-registry-and-retention.md), [ADR-0016 Addendum A](ADR-0016-inference-service.md).

## Context

- Phase 10 requirements approved on 2026-12-30: `RUN-1.12` (pretrained transformer LoRA/QLoRA across supported families), `RUN-1.13` (opt-in LoRA for builder models `> 1 M` parameters), `ML-1.6` (classical `warm_start` / `partial_fit` continuation), `REG-1.6` (Hub-metadata-only `models propose` allow-list review flow), `REG-1.7` (serving encoder, vision, seq2seq, and builder adapters via `/predict`), `EVAL-1.5` (base-vs-adapter evaluation on the same test split), and `REG-1.3` (amended to cover all adapter fine-tunes).
- Existing foundations: M13b (`qlora` stage, `model_versions.weights_kind` & `base_model`), M14 (`ADR-0015` Addendum B adapters on any pulled base, `lora_checkpoint`), M15 (`seq2seq` stage, `FAMILIES` table, `GET /fine-tune/bases`, `adapter_parent.py`, `RUN-1.10.AC4` adapter continuation), M16 (`GraphSpecV2`, header-only model inspector `REG-1.9`).
- Constraints: RTX 4050 6 GB VRAM (`NFR-1`, `0.85` per-process cap = `5,100 MiB`), container RAM budget `9,024 MiB` (`NFR-2`: `api` 400 MiB PyTorch-free, `worker-cpu` 1,900 MiB, `worker-gpu` 2,400 MiB, `inference` 1,800 MiB), offline execution after pull (`NFR-7`), safetensors-only / zero `trust_remote_code` (`NFR-8`), and zero new Python or npm dependencies.

## Decision

### 1. Pretrained model roles & family registry (`K2`, E-034 guard)

1. **Allow-list roles (`src/stratal/pretrained/catalog.py`).** Widen `Role` from 7 to 10 roles by adding:
   - `encoder_base`: text encoder transformers fine-tuned for classification or regression (`labelled_text`, or a `tabular` split's designated text column);
   - `vision_base`: vision encoder transformers/ConvNets fine-tuned for image classification or regression (`labelled_images`);
   - `seq2seq_base`: general encoder–decoder seq2seq transformers (e.g. T5, Flan-T5, BART) fine-tuned with LoRA alongside existing `translator` bases (MarianMT, NLLB-200).
2. **E-034 completeness (`src/stratal/pretrained/status.py`).** Add `encoder_base`, `vision_base`, and `seq2seq_base` to all three dictionaries (`USES`, `STOPS`, `ROLE_STAGES`) in the same commit:
   - `ROLE_STAGES["encoder_base"] = ("adapter", "adapter_eval")`
   - `ROLE_STAGES["vision_base"] = ("adapter", "adapter_eval")`
   - `ROLE_STAGES["seq2seq_base"] = ("seq2seq", "adapter_eval")`
   - `ROLE_STAGES["llm_base"] = ("qlora", "adapter_eval")`
   - `ROLE_STAGES["translator"] = ("translate", "seq2seq", "adapter_eval")`
   `test_REG_1_5_every_role_has_its_uses_stops_and_stages` enforces that every `Role` value appears in all three tables.
3. **Pure-Python family registry (`src/stratal/pretrained/families.py`).** Single source of truth (no PyTorch import, usable in `api` and `dev`) mapping Hugging Face `config.json` `model_type` to a `ModelFamily` dataclass:

   | Family group | Catalog role | Supported `model_type`s | Default LoRA `target_modules` | `modules_to_save` head | Method & precision |
   |---|---|---|---|---|---|
   | Decoder LLM | `llm_base` | `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `phi3` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (or `qkv_proj`/`gate_up_proj` for `phi3`) | — | 4-bit QLoRA (`nf4`/`fp4`, `bf16`/`fp16` compute) |
   | Seq2Seq | `translator`, `seq2seq_base` | `marian`, `m2m_100`, `t5`, `bart` | `q_proj`/`k_proj`/`v_proj`/`out_proj` (`marian`, `m2m_100`, `bart`); `q`/`k`/`v`/`o` (`t5`) | — | LoRA (`fp32`/`bf16`) |
   | Text Encoder | `encoder_base` | `bert`, `roberta`, `distilbert`, `deberta-v2`, `modernbert`, `electra` | `query`/`key`/`value` (`bert`, `roberta`, `electra`), `q_lin`/`k_lin`/`v_lin`/`out_lin` (`distilbert`), `query_proj`/`key_proj`/`value_proj` (`deberta-v2`), `Wqkv`/`Wo` (`modernbert`) | `classifier`, `pre_classifier`, `score` (matched to HF model class) | LoRA (`bf16`/`fp32`) + trainable task head |
   | Vision Encoder | `vision_base` | `vit`, `deit`, `swin`, `convnext` | `query`/`key`/`value`/`dense` (`vit`, `deit`, `swin`), `pwconv1`/`pwconv2` (`convnext`) | `classifier` | LoRA (`bf16`/`fp32`) + trainable task head |

### 2. External model onboarding — Hugging Face & Local PC (`REG-1.6`, `K3`)

Stratal supports **three** ways to bring in external models — all funneling through the exact same pure-Python security & auto-configuration verifier (`src/stratal/pretrained/propose.py` + `src/stratal/pretrained/local_import.py`) and the same owner review step, with **zero container rebuilds** needed afterward:

1. **Dynamic approved-model registry (`external_models` table + atomic mirror).**
   - New PostgreSQL table `external_models` (added in M20's single Alembic migration alongside `eval_reports.kind`) stores every owner-approved external model: `name` (unique slug), `display`, `role`, `family`, `source_kind` (`"local_folder"`, `"local_upload"`, `"huggingface"`), `repo_id`, `revision` (40-char HF commit SHA or deterministic SHA-256 content fingerprint of all imported files' hashes), `licence`, `purpose`, `files` (JSONB list of `{path, size, sha256, git_oid}`), `config_summary` (JSONB snapshot of `model_type`, dimensions, `target_modules`, `modules_to_save`, `id2label`, `vram_estimate_mb`), `created_at`, `approved_at`.
   - Whenever an external model is approved or removed, Stratal atomically updates `/data/models/external-registry.json` alongside the DB transaction. `catalog.get_model()`, `catalog.all_models()`, `status.states()`, `local_path()`, `GET /fine-tune/bases`, `worker-gpu`, and `inference` read `CATALOG ∪ external-registry` automatically — so an approved model is **immediately ready for fine-tuning, inferencing, and serving across every running container** without editing Python code or rebuilding Docker images. (An optional *Copy `catalog.py` snippet* button is still provided for models the owner wants pinned in git.)
2. **Path A — Online Hugging Face proposal (metadata-only, never downloads weights pre-approval).**
   - CLI `python -m stratal.cli models propose REPO [--revision SHA] [--role ROLE] [--name SLUG]` and API `POST /api/v1/pretrained-models/propose`.
   - Fetches only `/api/models/{repo_id}`, `/tree/{sha}?recursive=1`, and raw `config.json` (≤ 1 MiB) using system CA certs (preserving Norton TLS inspection).
   - After owner review, clicking **Approve** registers the pinned entry in `external_models` and displays/runs `models pull <name>` (which verifies every pinned SHA-256 / git OID as today).
3. **Path B — Local PC drop folder (`.\local-models\` & `.\inspect\`, zero upload overhead).**
   - `compose.yaml` adds a read-only mount `${STRATAL_LOCAL_MODELS_DIR:-./local-models}:/local-models:ro` to `api` and `dev` (matching `.\sources` and `.\inspect`).
   - User places any downloaded model folder (weights, `config.json`, tokenizer/preprocessor files, `LICENSE`, `README.md`) into `.\local-models\<folder>\` (or `.\inspect\<folder>\`).
   - `GET /api/v1/pretrained-models/local/folders` lists discovered folders; `POST /api/v1/pretrained-models/local/scan` inspects headers/configs only (symlink-safe via `PathOutsideRoot`, zero weight loading) and returns the auto-configured review summary; `POST /api/v1/pretrained-models/local/import` (and CLI `python -m stratal.cli models import-local <path> --approve`) streams only approved safe files in 1 MiB chunks into `/data/models/<name>/<revision>/` while computing SHA-256s, writes `stratal-model.json`, and registers the model in `external_models`.
4. **Path C — Browse PC folder / files directly in the browser UI (no manual move needed).**
   - SCR-11 *Add external model → Browse PC* lets the user pick any local model folder (`webkitdirectory`) or set of files directly on Windows.
   - **Preflight first (0 weight bytes transferred):** the browser sends only filenames, sizes, `config.json` (≤ 10 MiB), optional `LICENSE`/`README.md` snippet, and the first 64 KiB header slice of `.safetensors`/`.gguf` files to `POST /api/v1/pretrained-models/local/preflight`. Stratal validates architecture, pickle refusal, remote-code refusal, and VRAM fit and returns the full auto-configured review + a short-lived upload session ID.
   - **Streamed import on owner approval:** the UI uploads only the approved safe files one by one (`PUT /api/v1/pretrained-models/local/sessions/{id}/files?path=...`), streamed in 1 MiB chunks straight to `/data/models/.staging/<session>/` (keeping `api` well within `400 MiB` RAM even for multi-GB weights), verified by `inspect.py` header validation + SHA-256 hashing, atomically moved into `/data/models/<name>/<revision>/`, stamped, and registered in `external_models` (`POST /api/v1/pretrained-models/local/sessions/{id}/commit`).
5. **Unified security & auto-config rules across all three paths (`REG-1.6.AC1`, `NFR-8`).**
   - **Automatic refusals:**
     - `gated_repo` (Hub path): gated repository requires an account/token.
     - `remote_code_required`: `auto_map` in `config.json` or custom `.py` modeling files required (`trust_remote_code` banned). `.py` files are never copied.
     - `no_safetensors`: zero `.safetensors` or `.gguf` weight files; all `.bin`, `.pt`, `.pth`, `.ckpt`, `.h5`, `.pkl` files are listed under `refused_files` and never copied/downloaded.
     - `pickle_disguised`: every `.safetensors` file is checked by `inspect.py` (refuses pickle magic bytes `PK\x03\x04` / `\x80\x02..\x05`, oversize `> 100 MiB` headers, or malformed JSON headers); every `.gguf` file is verified as valid GGUF v2/v3.
     - `unsupported_architecture`: `model_type` outside `families.py` (for safetensors) or unsupported role.
     - `exceeds_vram_budget`: minimum training VRAM estimate `> 5,100 MiB` (refused for fine-tuning; for GGUF `role="llm"`, checked against Ollama's local VRAM budget instead).
   - **Automatic configuration & immediate readiness:**
     - Auto-detects `family`, `role` (`encoder_base`, `vision_base`, `llm_base`, `seq2seq_base`, `translator`, or `llm` for GGUF), `target_modules`, `modules_to_save`, `licence` (from `LICENSE*` / `README.md` frontmatter / HF card, confirmable by owner), and `id2label` (if pre-finetuned).
     - Immediately available in: **SCR-09** (fine-tuning `RUN-1.12`), **SCR-11** (Model Inspector `REG-1.9`, direct base `/predict` if task head present, and adapter `/predict` `REG-1.7`), and **SCR-12 Chat** (for imported GGUF `llm` models via Ollama).
     - Removal (`REG-1.5`) enforces the same `REG-2.8b` adapter-dependant and active-job guards, then deletes `/data/models/<name>/` and removes the `external_models` row.

### 3. Unified pretrained adapter training (`RUN-1.12`, `K4`)

1. **Generalized `qlora` (`llm_base`).** `QloraConfig.base` accepts any allow-listed `llm_base` model name (default `"qwen3-1.7b"`). `adapter_memory_estimate` reads dimensions from the model's `config.json` (falling back to measured `qwen3-1.7b` constants when matching `qwen3-1.7b` so existing estimates are unchanged).
2. **Generalized `seq2seq` (`translator` + `seq2seq_base`).** `FAMILIES` gains `t5` and `bart` entries alongside `marian` and `nllb`.
3. **New `adapter` stage (`src/stratal/train/adapter_stage.py`, `AdapterConfig`, `TrainRequest.adapter`).** Handles `encoder_base` and `vision_base` on the `gpu` queue in one child process under `gpu_lease` and the `0.85` VRAM cap:
   - **Dataset inputs:**
     - `encoder_base` trains on `labelled_text` splits (classification or regression) OR on a `tabular` split by specifying `text_column` (validated against the split's `META_TABLE_SCHEMA` string/categorical columns).
     - `vision_base` trains on `labelled_images` splits (classification or regression), loading preprocessed images from `BlobStore` and applying the base's `preprocessor_config.json` resize/normalization.
   - **Model & PEFT head (`adapter_core.py`, owner unit 👤):**
     - Loads `AutoModelForSequenceClassification` (`encoder_base`) or `AutoModelForImageClassification` (`vision_base`) with `num_labels = len(classes)` (classification) or `num_labels = 1` (regression, `problem_type="regression"`), `local_files_only=True`.
     - Attaches PEFT `LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=..., modules_to_save=head_modules)`.
     - Only LoRA matrices and the small task head train; frozen backbone runs in `bf16` (default) or `fp32`, with optional `grad_checkpointing=True`.
   - **Pre-run VRAM check (`RUN-1.12.AC2`):** `POST /jobs` and `POST /jobs/validate` call `estimate_adapter_memory()` (`memory_estimate.py`, owner unit 👤). If `vram_mb > 5100.0`, `POST /jobs` returns `422 validation_error` (`code="vram_exceeds_nfr1"`) with concrete smaller settings (`batch_size`, `max_tokens`, `rank`, `grad_checkpointing`).
   - **Checkpoints, pause/resume, thermal safety (E-039), OOM (`RUN-1.5`):** Saves LoRA + `modules_to_save` weights, AdamW state, LR scheduler, RNG states, epoch/step, and history as `safetensors` + JSON (zero pickle, `NFR-8`). Distinguishes `pause` (checkpoint + `partial` version + `JobPaused`) from `cancel` (`JobCancelled`). OOM raises `GpuOom` suggesting halving `batch_size` or enabling `grad_checkpointing`.
   - **Continuation (`RUN-1.10.AC4`):** `adapter_parent.py` adds `"adapter"` shape locking `(rank, alpha, target_modules, base, task, classes)` when `init_from` names an existing adapter on the same base.
   - **Registry (`REG-1.3`):** Saves `adapter_model.safetensors`, `adapter_config.json`, `model.json` (classes, task, input kind, `text_column`, base revision, preprocessor settings), and `run.json`. Typical size: 1–12 MB.

### 4. Opt-in builder LoRA (`RUN-1.13`, `K5`)

1. **Config (`TrainConfig.lora`).** Optional `BuilderLoraConfig(rank=8, alpha=16, dropout=0.05, target_kinds=["linear"], modules_to_save=None)` on `TrainConfig`, omitted during serialization when `None` so existing config hashes do not change.
2. **Validation:**
   - Requires `init_from` naming a `trained` full-weight builder (`GraphSpec` v1 or v2) version with `weights_status == "present"`.
   - Requires `parent_lineage.parameters > 1_000_000` (refused with `422 builder_lora_too_small` at or below 1 M parameters, recommending `RUN-1.10` full fine-tuning).
   - Cannot be combined with `freeze` (all non-LoRA base weights are frozen automatically; `reset_head=True` adds the output head to `modules_to_save`).
3. **Training & verification (`adapter_core.py`, owner unit 👤):**
   - Loads parent full weights, computes SHA-256 fingerprint of all base tensors before training, wraps matching `nn.Linear` / `nn.Conv2d` / `nn.Embedding` modules in PEFT `LoraConfig`, trains only adapter (+ optional reset head) parameters, and verifies base tensor SHA-256 is byte-identical after training (`RUN-1.13.AC2`).
   - Registers version with `weights_kind = "adapter"`, `parent_version_id = parent.id`, and `base_model = f"version:{parent.id}"` (satisfies `ck_model_versions_base_model_named`, engages `REG-2.8b` parent protection, stores only MBs of adapter weights + `model.json` — `RUN-1.13.AC1`).

### 5. Classical ML continuation (`ML-1.6`, `K6`)

1. **Config (`ClassicalConfig.init_from`).** Optional `init_from: str | None = None` (`^mv_[0-9a-f]{12}$`), omitted when `None` so existing hashes stay identical.
2. **Validation:** Parent must be a `trained` `sklearn` version with `weights_status == "present"`, matching `estimator`, `task`, and tabular column schema (`features.numeric`, `features.categorical`, `features.ordinal`, `classes` for classification).
3. **Continuation strategy:** Loads parent `skops` `Pipeline` (`preprocess` + `model`), keeps the parent's fitted `preprocess` `ColumnTransformer` so feature column mapping matches existing model state, and continues:
   - `random_forest`: sets `warm_start=True`, requires `n_estimators > parent.n_estimators` (adds `n_estimators - parent.n_estimators` new trees); records `continuation_mode = "warm_start"`.
   - `gradient_boosting` (`HistGradientBoosting`): sets `warm_start=True`, requires `max_iter > parent.max_iter` (adds boosting iterations); records `continuation_mode = "warm_start"`.
   - `logistic_regression` (solvers `lbfgs`, `saga`, `newton-cg`): sets `warm_start=True` and fits from parent's `coef_`/`intercept_`; records `continuation_mode = "warm_start"`.
   - `naive_bayes` (`ChunkedGaussianNB`): calls `partial_fit` on new train split chunks; records `continuation_mode = "partial_fit"`.
   - **All other estimators** (`linear`, `ridge`, `lasso`, `svm`, `decision_tree`, `knn`, `kmeans`, `dbscan`, `hdbscan`, `pca`, `logistic_regression` with `liblinear`, or `random_forest`/`gradient_boosting` where target count ≤ parent): fits a fresh pipeline, emits an `INFO`/`WARN` event explaining why continuation is not supported for that estimator/config, and records `continuation_mode = "refit"` + `continuation_reason` on the version's metadata and `metrics`.

### 6. Serving adapters via `/predict` (`REG-1.7`, `K7`)

- Detailed in [ADR-0016 Addendum A](ADR-0016-inference-service.md):
  - `api/models.py` checks the adapter's family/base before refusing:
    - `encoder_base`, `vision_base`, builder LoRA (`version:<mv_id>`), and small `translator`/`seq2seq_base` (`weights_bytes <= 500 MB`, e.g. MarianMT, T5-small) forward to `inference` (`ModelHolder`), which loads base + PEFT adapter under `gpu_lease` (or CPU fallback within `inference_cpu_max_parameters`) and verifies GPU unload to baseline (`RUN-1.4`).
    - Heavy `translator`/`seq2seq_base` adapters exceeding `inference`'s RAM budget (e.g. `nllb-200-distilled-600m`) execute via a short GPU job (`adapter_predict`) under `gpu_lease` so process exit frees VRAM and `inference` stays at `1,800 MiB`.
    - `llm_base` stays `422 adapter_not_servable` (Ollama serves GGUF; LoRA GGUF conversion is out of scope); `image_gen` stays `422 adapter_not_servable` directing to Chat *Generate*.

### 7. Base-vs-adapter evaluation (`EVAL-1.5`, `K8`)

1. **Migration.** One Alembic migration widening `eval_reports.kind` (`ck_eval_reports_kind`) with `'adapter_eval'`.
2. **Paired comparison (`src/stratal/eval/adapter_eval.py`, owner unit 👤).** Evaluates base (`model.disable_adapter()`) and fine-tuned adapter on the **identical held-out test split rows** (and, when `init_from` continued an earlier adapter, optionally compares against the parent adapter too):
   - **Classification (`encoder_base`, `vision_base`, builder LoRA):** accuracy, macro F1, per-class F1, confusion matrix, `delta_accuracy`, `delta_macro_f1`, 95 % paired bootstrap CI (1,000 resamples, seeded `NFR-4`), and `better` / `same` / `worse` counts.
   - **Regression:** RMSE, MAE, R², `delta_rmse` (negative = improvement), 95 % paired bootstrap CI, and `better` / `same` / `worse` counts.
   - **Decoder LLM (`qlora`):** base vs adapter `held_out_loss` and perplexity, paired per-example token loss delta, 95 % bootstrap CI, and `better` / `same` / `worse` counts.
   - **Seq2Seq (`seq2seq_base` / `translator`):** preserves existing `translate_compare` for MarianMT/NLLB and writes matching `adapter_eval` summary (BLEU, chrF, paired delta & 95 % CI) for `seq2seq_base` (`t5`/`bart`).
   - Notes transparently (`base_head_untrained: true`) whenever an `encoder_base`/`vision_base` base used a freshly initialized classification/regression head.

## Owner units 👤 (handed to the agent on 2026-12-30, ADR-0012)

1. `adapter_memory_estimate` (`src/stratal/pretrained/memory_estimate.py`): pure-Python VRAM & trainable-parameter estimator + NFR-1 refusal suggestions.
2. `adapter_train_and_head` (`src/stratal/train/adapter_core.py`): PEFT wrapping for pretrained encoders/vision (`modules_to_save`) and builder graphs (`> 1 M`), mixed-precision step helper, and base-weight invariance verification.
3. `adapter_compare_metrics` (`src/stratal/eval/adapter_eval.py`): pure-Python/NumPy paired base-vs-adapter evaluation, seeded 95 % bootstrap CI, and better/same/worse counts.

Stubs raising `NotImplementedError`, contracts, strict expected-failure tests (`@pytest.mark.xfail(strict=True)`), and fakes are delivered first, then implemented and explained in `docs/learning/`.

## Alternatives considered

| Option | Why not |
|---|---|
| Dynamic DB table of external models editable from the browser | Actually **adopted in hardened form** at the owner's request (2026-12-30): `external_models` + `/data/models/external-registry.json` enables local PC imports to work immediately across `api`, `worker-gpu`, and `inference` with zero container rebuilds, while preserving every `NFR-8` guard (safetensors/GGUF header + pickle-magic check, zero `trust_remote_code`, per-file SHA-256 verification, and explicit owner approval) |
| One monolithic stage replacing `qlora` and `seq2seq` | High risk of regressing M13b's token-budget 4-bit QLoRA and M15's MarianMT/NLLB BLEU pipeline; sharing pure-Python family/memory/parent/eval helpers gives clean reuse with zero regressions |
| Merge builder LoRA weights into full copies on disk | Violates `REG-1.3` (MBs not GBs) |
| Increase `inference` container memory above `1,800 MiB` for NLLB-600M adapters | Breaks `NFR-2` / `ADR-0007` 9 GB budget; short GPU job fallback keeps `inference` lean |

## Consequences

- Zero new Python or npm dependencies; container memory limits (`ADR-0007`) stay unchanged.
- One Alembic migration (`eval_reports.kind` += `'adapter_eval'` AND new `external_models` table); `model_versions` needs no schema migration.
- `compose.yaml` adds read-only `${STRATAL_LOCAL_MODELS_DIR:-./local-models}:/local-models:ro` to `api` and `dev` (matching `.\sources` and `.\inspect`).
- Spike S-24 verifies all VRAM (`< 5.0 GB`), `RssAnon` (`< 2,100 MiB`), and `inference` (`< 1,800 MiB`) numbers before Part 2 training code lands.

## As built (2026-12-30)

- **Spike S-24 findings folded into code (`docs/spikes/S-24-adapters.md`):**
  1. `transformers` 5.x renamed ViT attention projections in `ViTSelfAttention` from `query/key/value` to `q_proj/k_proj/v_proj/o_proj`. `families.py` now lists `("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value", "dense")` and `adapter_core.py` filters `target_modules` to those actually present as `nn.Linear` submodules on the instantiated model before constructing `LoraConfig`.
  2. `fingerprint_base_weights` hashes C-speed `tensor.detach().cpu().contiguous().numpy().tobytes()` (rather than Python `.tolist()`), reducing a 4.21 M-parameter builder model fingerprint from > 30 s to < 10 ms.
  3. `memory_estimate.py` was calibrated against S-24 RTX 4050 measurements so `distilbert-base-uncased` and `vit-base-patch16-224` estimates stay conservatively above peak reserved VRAM while refusing configs above `5,100 MiB` with `422 vram_exceeds_nfr1`.
- **PEFT `target_modules` JSON serialization:** PEFT stores `LoraConfig.target_modules` internally as a Python `set`; `json.dumps(..., default=str)` wrote `"{'q_lin', ...}"` into `adapter_config.json`, breaking offline reload in `ModelHolder`. Both `adapter_stage.py` and `train/stage.py` normalize `set` → `sorted(list)` when serializing `adapter_config.json`, and `holder.py` normalizes any legacy set/string cleanly on load.
- **Endpoints as implemented (`src/stratal/api/pretrained.py`):** `/pretrained-models/propose`, `/pretrained-models/approve`, `/pretrained-models/local-folders`, `/pretrained-models/local-scan`, `/pretrained-models/local-import`, `/pretrained-models/local-upload/preflight`, `/pretrained-models/local-upload/{session_id}/file`, `/pretrained-models/local-upload/{session_id}/commit`, `/pretrained-models/external/{name}`. Migration revision: `d4e7f81a2b50`.
