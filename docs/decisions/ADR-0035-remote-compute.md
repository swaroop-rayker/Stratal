# ADR-0035 — General remote compute: multi-family bundles, verified data & weights packs, remote evaluation & batch inference, and folder import

**Status:** Accepted by the owner on 2026-12-31 ("Approved"; M21 kickoff `K1`–`K10` approved 2026-12-31). Accompanying short addenda: [ADR-0027 Addendum C](ADR-0027-remote-offload-bundles.md), [ADR-0015 Addendum D](ADR-0015-model-registry-and-retention.md).

## Context

- Phase 11 requirements approved on 2026-12-31: `RUN-1.14` (general remote training bundles across builder networks, pretrained adapters/QLoRA/seq2seq, and image LoRA with byte-identical standalone code and remote-GPU VRAM cap check), `RUN-1.15` (remote batch inference imported as a linked immutable dataset version), `EVAL-1.6` (remote test-split scoring with local metric recomputation, seeded local spot-check where the model fits, and `"computed_remotely"` provenance), `REG-1.8` (streamed upload + cap-free `.\imports\` pickup + unlimited in-place `.\remote\<id>\` folder import with per-family 8-step `NFR-8` checks), and `DATA-1.6` (reusable SHA-256-verified Data Packs and Weights Packs), plus amendments to `IMG-1.4`, `SPEC §5 Out of Scope`, and `NFR-7`.
- Existing foundation: M14/M14b (`ADR-0027` + Addenda A & B: `src/stratal/bundles/`, `remote_runs`, `allow.py` leak scan, `checks.py`, `notebook.py`, `drop_folder.py`); M15–M20 (`pretrained/families.py`, `memory_estimate.py`, `adapter_core.py`, `adapter_eval.py`, `external_models`, `GraphSpecV2`, `inspect.py`).
- Fixed invariants:
  - Stratal stays strictly local and offline (`NFR-7`, `HF_HUB_OFFLINE=1`). Stratal never logs into Kaggle, Colab, or Google Drive, holds zero cloud credentials, and makes zero outbound API calls (`ADR-0027` K9).
  - Untrusted remote results are never unpickled or executed (`NFR-8`).
  - Container RAM budget stays `9,024 MiB` (`NFR-2`: `api` `400 MiB` PyTorch-free, `worker-cpu` `1,900 MiB`, `worker-gpu` `2,400 MiB`, `beat` `200 MiB`), and zero new Python or npm dependencies are added.

## Decision

### 1. Bundle kinds, families, format v2 & schema (`K2`)

1. **Three bundle kinds:** `kind ∈ {"train", "eval", "infer"}`.
2. **Six supported model families:**
   - `image_lora`: SD 1.5 LoRA (M14 `format: 1`, untouched & backward compatible for `train`; `format: 2` supported for `infer` batch image generation).
   - `builder`: `GraphSpec` v1/v2 networks (`train` full or LoRA `RUN-1.13`, `eval`, `infer`) on `labelled_images`, `tabular`, `labelled_text`, `text_corpus` (LM/MoE), `boxes_masks`, `image_caption`.
   - `encoder_adapter`: `encoder_base` pretrained text encoders (`train`, `eval`, `infer`) on `labelled_text` or a `tabular` split's `text_column`.
   - `vision_adapter`: `vision_base` pretrained vision encoders (`train`, `eval`, `infer`) on `labelled_images`.
   - `seq2seq_adapter`: `translator` / `seq2seq_base` (`marian`, `nllb`, `t5`, `bart`; `train`, `eval`, `infer`) on `parallel_text`.
   - `qlora`: `llm_base` decoder LLMs (`qwen2`/`qwen3`, `llama`, `mistral`, `gemma`/`gemma2`, `phi3`; `train` 4-bit QLoRA, `eval` held-out loss/perplexity, `infer` batch completions) on `instruction_pairs`.
   - *Classical ML* (`scikit-learn`) remains local-only on `worker-cpu` (fast, CPU-bound, no remote GPU advantage).
3. **Database migration (one Alembic revision):**
   - Widen `remote_runs` with:
     - `kind` (`Text`, server default `'train'`, CHECK in `('train', 'eval', 'infer')`)
     - `family` (`Text`, server default `'image_lora'`, CHECK in `('image_lora', 'builder', 'encoder_adapter', 'vision_adapter', 'seq2seq_adapter', 'qlora')`)
     - `target_profile` (`Text`, server default `'t4_16gb'`)
     - `format_version` (`Integer`, server default `1`)
     - `model_version_id` (`Text`, nullable FK `model_versions.id ON DELETE SET NULL` — target model for `eval`/`infer`, or starting parent for `train`)
     - `pack_ids` (`JSONB`, server default `'[]'`)
     - `output_dataset_version_id` (`Text`, nullable FK `dataset_versions.version_id ON DELETE SET NULL` — committed version for `infer`)
     - `eval_report_id` (`BigInteger`, nullable FK `eval_reports.id ON DELETE SET NULL` — persisted report for `eval`)
   - Add `data_packs` table:
     - `id` (`Text` PK, `pk_` + 12 hex)
     - `kind` (`Text`, CHECK in `('data', 'weights')`)
     - `dataset_version_id` (`Text`, nullable FK `dataset_versions.version_id ON DELETE SET NULL`)
     - `model_version_id` (`Text`, nullable FK `model_versions.id ON DELETE SET NULL`)
     - `external_model_name` (`Text`, nullable — for M20 local-only external bases)
     - `pack_path` (`Text`, nullable — `packs/<id>.zip` under `data_dir`, set null on purge)
     - `pack_bytes` (`BigInteger`)
     - `pack_sha256` (`Text`)
     - `manifest_summary` (`JSONB` — row/split counts, dtype, weights bytes, file count, content hash)
     - `export_job_id` (`Text`, nullable FK `jobs.id ON DELETE SET NULL`)
     - `created_at` (`DateTime(timezone=True)`)
4. **Format v2 bundle layout (`bundles/<rr_id>.zip`):**
   - `manifest.json`: `format: 2`, `bundle_id`, `kind`, `family`, `target_profile`, `dataset_version_id`, `dataset`, `config`, `seed`, `base` (for Hub-backed models: `repo_id`, `revision`, pinned file list with SHA-256/git OIDs), `packs` (referenced `data_pack` and/or `weights_pack` `{pack_id, kind, sha256, manifest_sha256}`), `inline_data` / `inline_weights` metadata when embedded, `expected_output` contract (tensor patterns / `row_key` count / classes / task), `stratal_commit`, `created_at`, and `files` (`{path, bytes, sha256}` for every file in the zip).
   - `run.py`: unified v2 standalone entry point (`--resume`, `--data-pack`, `--weights-pack`, `--tiny`, `--output-dir`).
   - `stratal_remote/*.py`: byte-identical local Stratal core modules (rule 4 below).
   - `data/*` *(optional, when inline `<= 250 MB` and no `data_pack` is referenced)*: `rows.parquet` (accepted rows only, `row_key` + `split` + content fields, zero host paths) and `files/<n>.<ext>` (stripped of EXIF metadata for images).
   - `weights/*` *(optional, when inline `<= 500 MB` and no `weights_pack` is referenced)*: safetensors weights + `model.json` / `adapter_config.json` / `vocab.json` / `tokenizer/*`.
   - `requirements.txt` (pinned to `uv.lock`; PyTorch remains platform-provided ≥ 2.5), `ATTRIBUTION.txt`, `README.md`.
   - Every path is validated against `bundles/allow.py`'s strict format-2 allow-list and rule-7 leak scan (zero `.env`, host paths, certs, DB URLs, rejected rows, EXIF, or pickles); any scan hit fails the export job.

### 2. Reusable Data Packs & Weights Packs (`DATA-1.6`, `K3`)

1. **Pure-Python pack engine (`src/stratal/bundles/packs.py`, owner unit 👤):**
   - Deterministic `build_pack_manifest(root, *, pack_id, kind, source_id, summary)` listing relative POSIX paths sorted lexicographically with exact byte sizes and SHA-256 digests, rejecting symlinks, `..`, forbidden weight/secret extensions, and host-path strings.
   - Streaming `verify_pack(pack_dir_or_zip, expected_pack_id, expected_manifest_sha256)` checking `pack_manifest.json` digest and every listed file's size + SHA-256 in 1 MiB chunks before any compute starts. Copied byte-identically into `stratal_remote/packs.py` for `run.py`.
2. **Inline vs Pack thresholds:**
   - Datasets estimated `<= 250 MB` default to inline for single-zip simplicity; datasets `> 250 MB` require or auto-suggest a **Data Pack**. Users may always explicitly reference an existing Data Pack for any size.
   - Starting weights (builder models, continued adapters, or M20 local-only `external_models` with no Hub `repo_id`) `<= 500 MB` may travel inline (safetensors only, verified by header); above `500 MB` (or for reuse) they move as a **Weights Pack**.
   - **Pretrained Hub models** (`CATALOG` + Hub `external_models`) are **never** bundled or packed: `run.py` downloads them directly from Hugging Face at the pinned `revision` and verifies every file's SHA-256 / git OID.
3. **Endpoints:** `POST /api/v1/packs` (queues `pack_export` job on `worker-cpu`, returns `202`), `GET /api/v1/packs` (filterable by `kind`, `dataset_version_id`, `model_version_id`), `GET /api/v1/packs/{id}`, `GET /api/v1/packs/{id}/download` (streamed `FileResponse`).

### 3. Remote GPU target profiles & pre-export VRAM check (`RUN-1.14.AC2`, `K4`)

1. **Pure-Python profile table (`src/stratal/bundles/profiles.py`, owner unit 👤):**

   | Profile ID | Display | Total VRAM | Safe cap (`0.85 × usable`) | Compute cap | Precision & bitsandbytes policy |
   |---|---|---|---|---|---|
   | `t4_16gb` *(default)* | Kaggle / Colab T4 (16 GB) | 15,360 MiB | **13,056 MiB** | SM 7.5 (Turing) | Native `fp16` + `GradScaler`; warns if `bf16` requested (auto-switches to `fp16` on SM < 8.0); 4-bit/8-bit `bitsandbytes` supported |
   | `p100_16gb` | Kaggle P100 (16 GB) | 16,384 MiB | **13,926 MiB** | SM 6.0 (Pascal) | `fp16` / `fp32`; **refuses** `qlora` and `image_lora` (8-bit AdamW) at export with note to pick `t4_16gb` |
   | `l4_24gb` | Colab L4 (24 GB) | 24,000 MiB | **20,400 MiB** | SM 8.9 (Ada) | Native `bf16` & `fp16`; `bitsandbytes` supported |
   | `a100_40gb` | Colab A100 (40 GB) | 40,960 MiB | **34,816 MiB** | SM 8.0 (Ampere) | Native `bf16` & `fp16`; `bitsandbytes` supported |

2. **Pre-export refusal (`RUN-1.14.AC2`):** `estimate_remote_vram(family, config, model_meta, profile_id)` delegates to `pretrained/memory_estimate.py` or `build/memory.py` using the profile's `safe_cap_mb`. If `vram_mb > safe_cap_mb`, `POST /api/v1/bundles` returns `422 validation_error` (`code = "vram_exceeds_remote_budget"`) with concrete smaller-setting suggestions (`batch_size`, `max_tokens`/`token_budget`, `rank`, `grad_checkpointing`) or a larger GPU profile.
3. **Automatic precision handling inside `run.py`:** On CUDA SM `< 8.0` (e.g. T4 SM 7.5), `run.py` automatically runs mixed precision as `fp16` + `GradScaler` even when a config specifies `bf16`, recording the actual runtime precision in `result.json`.

### 4. Byte-identical standalone code & `--resume` checkpointing (`RUN-1.14.AC1`, `K5`)

1. **Zero-Stratal-import core modules:** Every exported family's training, eval, and inference core lives in pure-Python/PyTorch modules with zero imports from `stratal.db`, `stratal.runtime`, `stratal.api`, or `stratal.mon`:
   - `bundles/packs.py` → `stratal_remote/packs.py`
   - `image/{encode,lora_state,lora_train,lora_checkpoint,lora_plan}.py` → `stratal_lora/*.py` (`format: 1` preserved)
   - `train/remote_core.py` (clean standalone runners shared by both local stages and remote bundles: builder `GraphSpec` v1/v2 loop, encoder/vision PEFT `adapter_core.py` loop, seq2seq LoRA loop, QLoRA loop, plus `eval` and `infer` runners) + `build/spec.py`, `build/compile.py`, `build/layers.py`, `train/adapter_core.py`, `eval/adapter_eval.py` → `stratal_remote/*.py`.
2. **Byte-identity & isolation test (`RUN-1.14.AC1`):** `test_RUN_1_14_bundle_code_is_byte_identical_and_standalone` verifies SHA-256 byte-equality between every `.py` file inside an exported zip's `stratal_remote/` and its source file under `src/stratal/`, AND runs `python -I run.py --tiny` in an isolated subprocess with no `stratal` package on `PYTHONPATH` and outbound connections blocked (`--network none` equivalent).
3. **Checkpointing & `--resume` (`NFR-5`):** Every `train` family checkpoints model/adapter tensors + optimizer + scheduler + RNG states + step/epoch/history (`safetensors` + JSON, zero pickle) into `work/checkpoints/` at epoch boundaries and at least every 10 minutes. Re-running `python run.py --resume` restores state and continues cleanly after Colab disconnects or Kaggle 12 h limits.

### 5. Three ingress paths & per-family 8-step import checks (`REG-1.8`, `K6`, `K8`)

1. **Ingress paths (all enqueue the same family-aware import stage):**
   - **Streamed HTTP upload:** `POST /api/v1/bundles/{id}/import` (`application/zip`, default cap `200 MB`, configurable via `STRATAL_BUNDLE_UPLOAD_MAX_MB`; streamed to disk in 1 MiB chunks so `api` stays well under `400 MiB`).
   - **Drop folder (`.\imports\`):** `beat`'s `DropFolder` picks up `<rr_id>*.zip` of **any size** (200 MB cap lifted per ADR-0027 Addendum C2) and routes to the import job.
   - **Unlimited in-place folder import (`.\remote\<rr_id>\`):** `compose.yaml` adds read-only `${STRATAL_REMOTE_DIR:-./remote}:/remote:ro` to `api`, `worker-cpu`, `worker-gpu`, and `dev` (matching `.\sources`, `.\inspect`, `.\local-models`). `GET /api/v1/bundles/remote-folders` lists ready folders (matching `rr_[0-9a-f]{12}`, showing file count & total bytes, rejecting symlinks outside `/remote`). `POST /api/v1/bundles/{id}/import-folder` queues the import job with `source = "remote_folder"` reading directly in place inside the worker (zero browser upload, zero intermediate zip copy, no size cap beyond disk).
2. **Ordered 8-step checks (`src/stratal/bundles/checks.py`):** First failure refuses with `422 bundle_invalid` (`reason`, `detail`, `suggested_action`) and records `remote_runs.refusal`:

   | Step | `reason` | Enforced across `train`, `eval`, `infer` |
   |---|---|---|
   | 1 | `unsafe_zip` / `unsafe_folder` | No absolute/`..` paths, symlinks, devices, or zip bombs (ratio > 100); folder containment via `resolve()` under `/remote` |
   | 2 | `unexpected_file` | Exact per-(kind, family) allow-list (`adapter_model.safetensors`, `model.safetensors`, `adapter_config.json`, `result.json`, `per_row.parquet`, `outputs/<n>.png`, etc.); `.pkl`/`.pt`/`.bin`/`.py` always refused |
   | 3 | `not_safetensors` | For `train`: `inspect.py` header + pickle-magic check + `read_tensors` (`NFR-8`); for `eval`/`infer`: strict Pydantic JSON (≤ 256 KB) & PyArrow Parquet schema check (streamed `pre_buffer=False`) |
   | 4 | `unknown_bundle` | `result.json.bundle_id` matches run, run not already imported, split/model still exists |
   | 5 | `config_mismatch` | `kind`, `family`, rank/alpha/targets, base revision, task, classes, or `GraphSpec.structure_hash` match exported bundle |
   | 6 | `shape_mismatch` | **0-VRAM meta-device verification:** rebuilds expected architecture from local `GraphSpec` or base `config.json` + PEFT `LoraConfig` under `torch.device("meta")` and asserts exact tensor names & shapes — runs even for 7B+ remote-only models |
   | 7 | `bad_values` | Every tensor dtype in `{fp32, fp16, bf16}` and finite (zero NaN/Inf); for `eval`/`infer`: 100% `row_key` coverage of target split, valid class IDs, finite scores |
   | 8 | `smoke_failed` / `spot_check_mismatch` | For `train`: 1-item forward/generation smoke test when model fits local VRAM (`<= 5,100 MiB` or CPU-eligible), else records `smoke_skipped: "exceeds_local_vram"` explicitly after checks 1–7 pass. For `eval`/`infer`: seeded local spot-check (§6) |

### 6. Remote evaluation (`EVAL-1.6`) & remote batch inference (`RUN-1.15`, `K7`)

1. **Local metric recomputation (`EVAL-1.6.AC2`):** Remote `eval` writes `per_row.parquet` (streamed with `pre_buffer=False`, containing `row_key`, `target`, `prediction`, optional `probabilities`/`loss`/`generated_text`) and `result.json` (`bundle_id`, `kind="eval"`, `family`, `gpu`, `versions`, `seconds`, `precision`). Stratal verifies `set(per_row.row_key) == set(local_test_split.row_key)` and recomputes all aggregate metrics (`accuracy`, `macro_f1`, confusion matrix, `rmse`/`mae`/`r2`, `bleu`/`chrf`, `held_out_loss`/`perplexity`, and paired base-vs-adapter deltas + 95 % bootstrap CI) locally using Stratal's `eval/` code.
2. **Seeded local spot-check (`src/stratal/eval/remote_spot_check.py`, owner unit 👤):**
   - When the evaluated/inferred model fits local hardware (`<= 5,100 MiB` VRAM or CPU-eligible), Stratal deterministically selects `sample_size = min(16, len(split))` rows using `seed = bundle.seed`, runs local forward/generation on those rows under `gpu_lease` (or CPU), and verifies agreement within S-25-calibrated family tolerances:
     - Classification: top-1 label match rate `>= 0.90` AND max probability diff `<= 0.05` on rows with margin `> 0.15`
     - Regression: `max(|local - remote|) <= max(1e-2, 0.05 * max(target_std, 1e-6))`
     - Per-row loss / LM NLL: `max(|local - remote| / max(|local|, 1.0)) <= 0.05` (or `<= 0.05` nats)
     - Seq2seq / text (greedy): mean chrF agreement `>= 90.0`
   - Any failure refuses the import with `422 bundle_invalid` (`reason = "spot_check_mismatch"`).
   - When the model exceeds local hardware, `spot_check` records `{"status": "skipped_too_large_for_local", "reason": "estimated_vram_mb > 5100"}`.
3. **Provenance (`EVAL-1.6`):** Persisted `eval_reports.report["provenance"]` records `computed_remotely: true`, `remote_run_id`, `gpu`, `precision`, `versions`, `spot_check`, and `recomputed_locally: true`.
4. **Remote batch inference (`RUN-1.15`):** `infer_import` runs checks 1–8 (including the local spot-check on `N = 16` rows where the model fits), stores any generated files (e.g. batch images) in `BlobStore`, and commits a new immutable `DatasetVersion` (`stage = "remote_infer"`, `parent_version_id = source_split_id`, `config = {"remote_run_id": ..., "model_version_id": ..., "gpu": ..., "spot_check": ...}`) with deterministic content-addressed version ID (`DATA-3.2`, `INV-01`–`INV-04`), linking `remote_runs.output_dataset_version_id`.

### 7. Colab notebook v2 (`notebook.py`)

`GET /api/v1/bundles/{id}/colab.ipynb` generalizes ADR-0027 Addendum A1 for `format: 2` (`train`, `eval`, `infer`):
- Sets Colab T4 metadata, checks GPU (`nvidia-smi`), finds & SHA-256-verifies the bundle zip **and** any referenced Data Pack / Weights Pack in Google Drive (or via `files.upload()`), runs the visible `torchao < 0.16` guard (E-038), installs `requirements.txt`, runs `python run.py --data-pack ... --weights-pack ...` (auto-passing `--resume` for `train` when checkpoints exist), and downloads `<id>-output.zip` (or prints Google Drive save path for large `> 200 MB` outputs meant for `.\remote\<id>\`).
- Always scanned by `notebook_problems()` (rule 7) before serving.

## Owner units 👤 (handed to the agent on 2026-12-31, ADR-0012)

1. `pack_manifest_and_verify` (`src/stratal/bundles/packs.py`): deterministic Data/Weights Pack manifest builder and streaming SHA-256 verifier (shared byte-identically with `run.py`).
2. `remote_vram_profiles` (`src/stratal/bundles/profiles.py`): pure-Python remote GPU profile catalog, SM/precision compatibility checks, and pre-export remote VRAM estimation with smaller-setting suggestions.
3. `remote_spot_check` (`src/stratal/eval/remote_spot_check.py`): deterministic sample selection, cross-GPU family tolerance comparison, and local aggregate metric recomputation from per-row remote outputs.

Stubs raising `NotImplementedError`, contracts, strict expected-failure tests (`@pytest.mark.xfail(strict=True)`), and fakes are delivered first, then implemented and explained in `docs/learning/`.

## Alternatives considered

| Option | Why not |
|---|---|
| Stratal calls Kaggle/Colab APIs directly | Requires storing cloud credentials and outbound API calls, violating `NFR-7` and `ADR-0027` K9 |
| Live remote `/predict` or chat serving | Colab/Kaggle sessions time out, cannot accept inbound traffic reliably, and break `NFR-7` (explicitly placed in `SPEC §5 Out of Scope`) |
| Separate tables for remote evals and remote inference | Duplicates `remote_runs` lifecycle, drop-folder routing, purge logic, and SCR-04/SCR-11 UI |
| Trust remote scalar eval metrics without `per_row.parquet` | Violates `EVAL-1.6.AC2`, prevents `row_key` coverage validation, and makes local CIs/spot-checks impossible |
| Raise browser HTTP upload limit to multi-GB | Exhausts browser memory, risks `api`'s 400 MiB RAM cap, and duplicates multi-GB files on disk; `.\remote\<id>\` folder import reads in place with zero overhead |

## Consequences

- One Alembic migration (`data_packs` table + widened `remote_runs`), one read-only mount (`.\remote\` → `/remote:ro` on `api`, `worker-cpu`, `worker-gpu`, `dev`), zero new dependencies, zero container RAM changes (`9,024 MiB` unchanged).
- All existing M14/M14b `format: 1` `image_lora` bundles, notebooks, and tests stay 100% backward compatible.
- Spike S-25 validates pack build/verify RAM, isolated `--tiny` + `--resume` across families, T4 SM 7.5 `fp16` precision drift, and folder-import memory before Part 2/3 code ships.

## As built (2027-01-02)

- **Owner units implemented (handed over 2026-12-31, ADR-0012):** `src/stratal/bundles/packs.py` (zero `stratal.*` imports; `FORBIDDEN_PACK_STRINGS` built from segments so byte-identical copy in `stratal_remote/packs.py` passes `allow.scan_zip` without false positives), `src/stratal/bundles/profiles.py` (with `estimate_remote_vram_from_config` & `to_dict()`), and `src/stratal/eval/remote_spot_check.py` (pure Python stdlib, optional dynamic `sacrebleu`).
- **Spike S-25 (`docs/spikes/S-25-remote-compute.md`):** Verified pack build (`66.1 ms`) & streaming verify (`13.5 ms`), isolated `python -I --tiny` + `--resume` across all 5 new families (`builder`, `encoder_adapter`, `vision_adapter`, `seq2seq_adapter`, `qlora`), RTX 4050 `fp16` vs `bf16` spot-check drift (`0.000204` on DistilBERT, `0.001621` on ViT, 16/16 exact label match), and 4B Qwen2 504-tensor `torch.device("meta")` check in `624.6 ms` at `0.000 MiB` VRAM delta plus `260 MB` folder safetensors verification at `1,263.1 MiB` `RssAnon`. Caught & fixed `seq2seq_adapter` fallback LoRA target discovery excluding `nn.Embedding` (`MarianSinusoidalPositionalEmbedding`).
- **Backend stages & API:** Migration `20261231_e8b4a19c6d20_m21_remote_compute_and_packs.py`, stages `pack_export`, `bundle_v2`, and `remote_import` (`src/stratal/bundles/{pack_stage,export_v2_stage,checks_v2,import_v2_stage}.py`), standalone `src/stratal/train/remote_runner.py` + `src/stratal/bundles/files/run_v2.py`, cap-free `drop_folder.py`, and API routes in `src/stratal/api/{packs,bundles,purge}.py`.
- **Frontend UI:** `frontend/src/api/remoteCompute.ts`, generalized SCR-09 *Where to train* (`FineTuneRun.tsx`), SCR-03 `RemoteDatasetPanels.tsx` (*Export data pack…*, *Predict remotely…* drawer, `stage: remote_infer` provenance banner), SCR-11 `RemoteModelActions.tsx` (*Score/Predict/Fine-tune remotely…*, *Export weights pack…*, local-fit vs remote-only guidance), `AdapterEvalCard.tsx` (`Computed remotely` + spot-check badges), 3-tab `ImportDialog.tsx` (`.\remote\` folder picker), and generalized SCR-04 `BundleView.tsx`.
