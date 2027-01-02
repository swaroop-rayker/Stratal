# Stratal — Interfaces

| | |
|---|---|
| Status | Built: health (M0); jobs, events, telemetry, live streams and host endpoints (M2, 2026-11-14); the clean and preprocess stages and `from_version` (M3, 2026-11-15); review and evaluation (M5, 2026-11-16); datasets, versions, blobs, sources, configuration, `GET /system` and the SCR-07 job filters (M6, 2026-11-16) |
| Detail level | Phase-1 HTTP interface and the internal contracts for owner-implemented logic. Later phases are listed in [§7](#7-later-phases) |
| Authority | This file states the intended contract. Once code exists, the generated OpenAPI document at `/api/v1/openapi.json` gives field-level detail. If the two disagree, stop and ask |

## 1. Conventions

- **Base path:** `/api/v1`. No authentication (single user, local only; SPEC §5).
- **Bodies:** JSON, UTF-8. Field names are `snake_case`.
- **Times:** RFC 3339 in UTC, e.g. `2026-11-20T14:03:11.204Z`.
- **Lists:** cursor pagination with `?limit=` (default 50, maximum 500) and `?cursor=`. Responses have the form `{"items": [...], "next_cursor": "..." | null}`.
- **Long work:** anything that can take more than a moment returns `202 Accepted` with a job, and progress is followed through the job endpoints.
- **Frontend types:** generated from OpenAPI with openapi-typescript (SPEC §7.3), so they cannot drift from the backend.

## 2. Errors

Every error response uses RFC 9457 problem details with media type `application/problem+json`, plus a stable `code` ([ADR-0011](decisions/ADR-0011-error-model.md)).

```json
{
  "type": "https://stratal.local/errors/invalid_state_transition",
  "title": "Invalid state transition",
  "status": 409,
  "code": "invalid_state_transition",
  "detail": "Job job_0142 is completed and cannot be cancelled.",
  "suggested_action": "Start a new run instead.",
  "request_id": "req_01JCX5M2",
  "errors": []
}
```

`errors` lists field-level problems for validation failures, each as `{"loc": ["stages", "ingest", "min_size"], "msg": "must be at least 1", "code": "greater_than_equal"}`.

| Code | HTTP | Meaning |
|---|---|---|
| `validation_error` | 422 | The request body or a config value failed validation |
| `not_found` | 404 | No such dataset, version, job, review or report |
| `invalid_state_transition` | 409 | The requested action is not allowed in the job's current state |
| `conflict` | 409 | The resource already exists, e.g. a dataset slug; or settings changed since they were read (the problem then carries `version`) |
| `confirmation_required` | 409 | The change would delete data. The problem carries `plan`; send the request again with `confirm` set to `plan.token` (REG-2.10, §3.10) |
| `source_not_found` | 422 | The source folder does not exist or is not readable from the workers |
| `dependency_unavailable` | 503 | Postgres, Redis or the data volume is unreachable |
| `model_not_allowed` | 422 | A model name that is not on the allow-list (NFR-8) |
| `model_integrity_failed` | 502 | A downloaded model file did not match its pinned size or hash; it was not kept (NFR-8) |
| `vram_insufficient` | 409 | A model load was refused: free VRAM is below its estimate (ADR-0006) |
| `bundle_invalid` | 422 | An uploaded remote-run result failed one of ADR-0027 rule 12's checks; `reason` names it (`unsafe_zip`, `unexpected_file`, `not_safetensors`, `unknown_bundle`, `config_mismatch`, `shape_mismatch`, `bad_values`, `smoke_failed`) and the detail starts with it (M14, IMG-1.4) |
| `gpu_busy` | 409 | Another process holds the GPU lease; the detail names it (BUG6) |
| `weights_deleted` | 409 | The version's weights were deleted by retention; re-train it (REG-2.7) |
| `weights_unreadable` | 409 | A weights or checkpoint file is not valid safetensors (a planted pickle, say); it was refused before any of it was used. Re-train the version, or cancel the run and start it again (NFR-8) |
| `model_not_pulled` | 409 | An allowed model that has not been downloaded; run time never downloads (NFR-7) |
| `llm_unavailable` | 503 | The LLM service is down, timed out, is still preparing its model, or did not give VRAM back after an unload (M12, ADR-0021) |
| `llm_busy` | 503 | Answers run one at a time and four already wait; try again in a few seconds (M12, ADR-0021 rule 8) |
| `route_unavailable` | 501 | *Auto* chose a route `inference` has no model for; ask the LLM instead (M13, LLM-3.2). Every route has one since M15 |
| `adapter_not_servable` | 422 | `/predict` on an LLM adapter or its pulled base: the LLM is served by Ollama from a GGUF file, and an adapter would first need converting (M13b, LLM-5.1, ADR-0014 Addendum B rule 17) |
| `pair_unsupported` | 422 | The translation model does not cover this direction, or source and target are the same language; the message names *Better* when it does (M15, TRANS-1.1) |
| `text_too_long` | 422 | More than 2,000 characters to translate at once (M15, TRANS-1.1) |
| `no_text` | 422 | Nothing to translate, or a text without letters whose language cannot be found (M15, TRANS-1.1) |
| `image_required` | 422 | *Auto* chose the captioner and no image is attached (M13, LLM-3.2) |
| `no_image_embeddings` | 409 | Image search on a version with no CLIP image vectors; the label stage computes them, a query never does (M12, LLM-2.4) |
| `plan_changed` | 409 | What a purge would delete changed since its plan was shown; the problem carries the new `plan` to confirm (M12c, ADR-0024 rule 1, §3.15) |
| `model_busy` | 409 | A purge asked `inference` to let go of a downloaded model it is answering with; nothing was removed (M12c, ADR-0024 rule 6) |
| `internal_error` | 500 | Anything unexpected. The detail carries the request ID, not a stack trace |

A problem may carry extension members (RFC 9457 §3.2) beside the standard ones, such as `plan` or `version` above; each is named where the error is described.

Jobs that fail carry the same idea in `job.error`. These codes appear there and in ERROR events, never as HTTP statuses:

| Code | Meaning | Suggested action given |
|---|---|---|
| `gpu_oom` | PyTorch ran out of VRAM | A concrete smaller batch size |
| `host_oom_killed` | The kernel killed the job for exceeding its memory limit | Fewer loader workers or a smaller batch, with the peak RSS reached |
| `worker_lost` | The supervisor disappeared | Retry; finished work is kept |
| `cuda_unavailable` | The GPU cannot be reached, e.g. after sleep | Restart WSL, then retry |
| `interrupted` | The job was cut short and will resume | None needed |
| `stage_failed` | The stage's own logic raised | Depends on the stage |

## 3. Endpoints (phase 1)

### 3.1 System

| Method and path | Purpose | Success |
|---|---|---|
| `GET /health` | Liveness and dependency checks | `200 {"status": "ok", "checks": {"postgres": "ok", "redis": "ok", "data_volume": "ok"}, "version": "…"}`; `503` problem if a check fails |
| `GET /system` | Hardware and limits as Stratal sees them: GPU name, VRAM total, RAM total (the VM's), VRAM cap | `200` |

`GET /system` built in M6 (2026-11-16): `{gpu_name, gpu_error, vram_total_mb, vram_cap_fraction, vram_cap_mb, ram_total_mb, cpu_count}`. The API has no NVML, so the monitor describes the machine when it starts (Redis key `stratal:system`); the latest resource sample fills in the totals if it has not. Unknown values are null, never zero. The cap is the label stage's default `vram_fraction` of the card. Container memory limits are not included: the API can read only its own, and they are fixed in `compose.yaml`. M8 adds `thermal_pause_c`, `thermal_resume_c` and `stall_timeout_s`, the limits the watchdog applies (RUN-1.6, RUN-1.7; as saved on SCR-14, §3.10), so SCR-07 and SCR-04 can say when a paused job resumes, and `gpu_slowdown_c`, the card's slowdown temperature from NVML (null without a GPU).

### 3.2 Datasets and versions

| Method and path | Purpose | Success |
|---|---|---|
| `POST /datasets` | Create a dataset. Body: `{slug, display_name?, modality}` | `201` Dataset |
| `GET /datasets` | List datasets with their latest version | `200` list |
| `GET /datasets/{slug}` | One dataset | `200` Dataset |
| `GET /datasets/{slug}/versions` | Versions, newest first | `200` list of Version |
| `GET /versions/{version_id}` | One version: stage, parent, config, counts, bytes, creating job | `200` Version |
| `GET /versions/{version_id}/lineage` | Ancestors back to raw, and descendants (DATA-3.3) | `200 {"ancestors": [...], "descendants": [...]}` |
| `GET /versions/{version_id}/rows` | Page through manifest rows. Filters: `status`, `reason_code`, `split`, `dup_group_id` (the members of one duplicate group, for SCR-03's row drawer; accepted 2026-11-15), `semantic_cluster_id` and `semantic=true` (rows in a semantic cluster; M11, DATA-2.3), `q` (row-key substring), `document` (a corpus's chunks of one document) and `text` (a substring of the row's text, any case; both M12, SCR-03 for corpora). A filter on a column an older manifest lacks matches nothing. A Row carries the corpus columns `text`, `token_count`, `title`, `document`, `section`, `char_start`, `char_end` (M12); an instruction pair's Row also has `chat_format`, the pair as the model will see it (the pairs' adapter and Qwen3's chat template, made when the rows are read, not stored) | `200` list of Row |
| `GET /versions/{version_id}/stats` | Counts by status, reason and deciding stage; size and CLIP-score distributions | `200` Stats |
| `GET /versions/{version_id}/pairs` | M15 (DATA-5.4; SCR-03's tiles, SCREENS.md v9 §3f): a parallel-text version's accepted pairs in figures: `{version_id, languages: {source, target}, pairs, by_split (null before the split), mean_chars: {source, target}, ratio: {edges (1.0 … 3.0 by 0.25), counts, median}}`. The ratio is the longer side over the shorter, in characters; one over 3 (before `clean_text`) counts in the last bin | `200` PairFacts; `404 not_found` for a version that is not parallel text |
| `GET /versions/{version_id}/pairs/sample` | M15 (*Translate a sample*, SCREENS.md v9 §3f): one accepted pair, drawn at random, from `?split=train\|val\|test` when given (`?seed=` draws the same one again), or the one at `?row_key=`: `{version_id, dataset, languages, row_key, row (the record's number in its file), split, source, target}` | `200` PairSample; `404 not_found` (not parallel text, no such row, no accepted pair in the split) |
| `GET /versions/{version_id}/index` | An index version's facts (M12, DATA-5.3, LLM-2.1; SCR-03 for corpora): `{version_id, vectors, dimension, model, revision, query_prefix, metric, sha256, size_bytes, documents, characters}` from the manifest's `stratal.rag_index`; `size_bytes` is null if the index file is gone; `characters` sums each document's last chunk end | `200` IndexFacts; `404 not_found` for a version that is not an index |
| `GET /versions/{version_id}/distributions` | M11 (UI-2.2, SCR-03 v2): the funnel from raw to this version (`{stage, version_id, rows_in, removed: [{reason_code, status, rows}], rows_out, parts}` per stage of the lineage, from each row's `decided_at_stage`), then each column raw (every row) against here (accepted rows) and the removed rows: five numbers and shared bins `{low, high, raw, here}`; `classes` per split, `formats`, `markers` (the filter's `clip_score` threshold) and `token_cut`. Columns by type: images' width, height, file size, preprocessed long side, caption length, CLIP score; texts' length and tokens; a table's numeric target. Cached in the API process by version ID (K10) | `200` Distributions |
| `GET /versions/{version_id}/diff?with=` | M11 (DATA-3.5): this version (B) against another of the same dataset (A), rows matched by `row_key`: `added`, `removed`, `changed` (status, reason code, content or a derived field), `wording_only` (`reason_detail` alone), `same`, `by_field`, fields only one side has (`only_in_a`, `only_in_b`), up to 200 `changed_rows` and `wording_rows`, `config_diff` along both lineages, and `stages_differ` | `200` VersionDiff; `422` for another dataset's version |
| `GET /versions/{version_id}/models` | M11 (UI-2.1): model versions trained on this version, newest first, with lineage, kind (`run`, `fine-tune`, `study`, `classical`), the main metric and its split (test once scored, else validation), weights | `200 {items}` |
| `GET /versions/{version_id}/clusters/{cluster_id}` | M11 (DATA-2.3, DATA-4.8): a semantic cluster's rows, each pair's CLIP similarity (from the cached vectors) and pHash distance, and their split groups | `200` SemanticClusterView; `404` for no such cluster |
| `GET /blobs/{sha256}` | The file's bytes. `?w=` returns a thumbnail of that width | `200` image |
| `POST /pipelines/preview` | M15 (DATA-5.4; the *Start pipeline* drawer, M15-sheets_v1 frame A): what a parallel-text ingest would read, before *Start*; nothing is written. Body `{dataset_type: "parallel_text", source: {kind: "folder", path}, pairs_text?: {source_column?, target_column?, source_lang?, target_lang?}}`; an unset column or language gets the folder's default (`src` and `tgt`, or a nested `translation` column's two language codes, English first). Returns `{path, files: [{path, format, bytes, rows, split}], columns (a struct's fields as dotted paths), source_column, target_column, source_lang, target_lang, own_split (every file's name gives a split), pairs (the first 5 of the first training file, before cleaning), script: {source, target: {share, looks_like}}, problem: {title, detail} \| null}`. `script` and `problem` come from the first 200 pairs of each file, as the ingest checks them: a column under half in its language's script is the ingest's refusal ("The target column is 3 % Devanagari: is it Hindi?") | `200` PipelinePreview; `422 validation_error` for a folder outside the sources mount, a missing folder, one with no TSV, CSV, JSONL or Parquet file (`loc` `["body", "source", "path"]`), or another `dataset_type` |
| `GET /sources` | Folders directly under the sources mount (`/sources`), each with its file count, so the Start pipeline drawer (SCR-02) can offer them. Accepted with the SCR-02 wireframe on 2026-11-15. M11b: a folder holding exactly one table (`.csv` or `.parquet`; or, with neither, one delimited-text file that reads as a table, DATA-1.4.AC2) also lists its `columns`, read from the header or the Parquet schema without reading records, for the drawer's target select (approved with the drawer's low-fi, 2026-11-24); `null` otherwise | `200 {"items": [{"name": "wine", "path": "/sources/wine", "files": 1, "columns": ["alcohol", "…", "cultivar"]}]}` |
| `GET /versions/{version_id}/columns` | M11b (DATA-7.5, ADR-0019 Addendum B rule 32): a tabular version as a table of columns, over its accepted rows: `{version_id, task, target, counted, not_counted: {reason_code: rows}, distinct_cap: 10000, columns: [{name, kind, role, encoding, order, missing, distinct, distinct_capped, distribution}]}`. A number's `distribution` is `{type: "numeric", min, median, max, sparkline: 12 counts, histogram: {edges: 21, counts: 20}}`; a category's `{type: "categorical", top: [{value, count}] (at most 50), more}`. `distinct` is exact up to 10,000, then `distinct_capped` (approved with the Columns tab's low-fi). Not a table: `422 validation_error`. Cached in the API process by version ID, like `distributions` | `200` VersionColumns |
| `POST /versions/{version_id}/transform/preview` | M11b (DATA-7.5.AC1, rule 32): `{operations, limit ≤ 50}` (operations as in `stages.transform.operations`; empty shows the raw rows). The first `limit` rows of the raw version after the operations, computed by the transform stage's own plan and row step: `{version_id, columns, steps: [{index, op, summary, columns, cast_failed, filtered, filtered_null, examples}], rows: [{row_key, status, reason_code, reason_detail, values}], counts}`. `steps` gives each operation's columns and what it did on these rows (SCREENS.md open point 6c). A refused operation is `422 validation_error` with the same `errors[].loc` as `POST /jobs`; a version that is not a table's raw version is `422` | `200` TransformPreview |

Built in M6 (2026-11-16). Details:

- **Dataset:** `{slug, display_name, modality, source_uri, created_at, updated_at, version_count, stored_bytes, latest_version}`. `updated_at` is the latest version's creation time (the dataset's own without versions); `stored_bytes` sums manifest and new-file bytes over its versions (DATA-3.4). `GET /datasets` sorts by `updated_at`, newest first. `POST /datasets` gives `409 conflict` for a slug that exists and `422` for one that does not match `[a-z0-9][a-z0-9_-]{1,62}`.
- **Version** adds to the example below `manifest_path`, `schema_version`, `code_version` and `created_by_job_state` (the creating job's state, for SCR-02's icon). M15: `languages` (`{source, target}`, e.g. `en`, `hi`) for a parallel-text version, read from its manifest's `stratal.languages`; null for every other type (SCR-02's language pill).
- **Cursors** of `GET /datasets` and `GET /datasets/{slug}/versions` are opaque; both lists are short and sorted in memory.
- **Lineage:** `{version_id, ancestors, descendants, in_progress}`. `ancestors` run nearest first and end at the raw version; `descendants` are breadth first, each with its `parent_version_id` so the graph can be drawn. `in_progress` lists active jobs whose next version will be a child of this one, `{job_id, state, stage, step, total}` (SCR-03's running child).
- **Rows** are manifest rows with every column of DATA_MODEL.md §5, in `row_key` order. Filters combine with *and*; `status` and `split` take one value each. The response adds `matched`, the rows that pass the filters across all pages, and `next_cursor` is the last row key of a full page.
- **Stats:** `{version_id, row_count, by_status, reasons, by_stage, by_split, size_bytes, clip_score}`. `reasons` lists each `(reason_code, decided_at_stage, status)` with `rows` and `share` of all rows, largest first. `by_split` is null before a split. `size_bytes` and `clip_score` are distributions of the accepted rows in the report's shape (§3.6): sizes on fixed doubling edges from 1 KiB to 64 MiB, scores on the report's edges; `clip_score` is null before labelling.
- **Blobs:** `sha256` must be 64 lowercase hex characters (else `422`); an unknown blob is `404 not_found`. Without `w` the stored file is returned with its image media type; with `w` (16 to 2048) an upright RGB JPEG at most `w` wide. Both are cached as immutable.
- **Sources:** hidden folders are left out; `files` counts files recursively, hidden ones excluded.

Version (abridged):

```json
{
  "version_id": "ds_7f3a9c21b04e",
  "dataset": "coco10k",
  "stage": "label",
  "parent_version_id": "ds_1c44e09ab7d2",
  "content_hash": "9f86d081884c7d65…",
  "config_hash": "2c26b46b68ffc68f…",
  "config": {"model": "florence-community/Florence-2-base", "batch_size": 16},
  "dtype": null,
  "row_count": 10000,
  "counts": {"accepted": 9512, "rejected": 148, "duplicate": 340, "filtered": 0},
  "manifest_bytes": 1632004,
  "new_blob_bytes": 0,
  "created_by_job_id": "job_0142",
  "created_at": "2026-11-20T14:21:40.118Z"
}
```

### 3.3 Jobs

| Method and path | Purpose | Success |
|---|---|---|
| `POST /jobs` | Start a job. Body is a union on `kind`: `pipeline`, and since M8 `train` (below) | `202` Job |
| `GET /jobs` | List. Filters: `state` (one or a comma-separated list, `running,queued`), `kind`, `dataset` (slug), `q` (job-ID substring, for SCR-07's search). `counts` beside `items` gives jobs per state under the other filters, every state present. An unknown state is `422 validation_error`. The SCR-07 additions were accepted 2026-11-15 and built in M6 | `200` list of Job |
| `GET /jobs/{job_id}` | One job with its stages | `200` Job |
| `POST /jobs/validate` | Check a network's `kind: train` request as `POST /jobs` would, and create nothing (M11, RUN-1.10, ADR-0014 Addendum A rule 12). Returns `{parent_version_id, checks, lineage, freeze_problems, trainable_parameters, frozen_parameters, memory}`: for a fine-tune one check per rule `{rule, ok, parent, here, message, code}` (`Dataset type`, `Task`, `Input`, `Output`, `Spec`), all at once; `lineage` `{id, name, joins}` says whether the run joins a lineage or founds one; `memory` is the builder's estimate with gradients and optimizer state for trainable parameters only. **An image LoRA** (`lora`, M14, IMG-1.2; SCR-09's estimate) is checked as `POST /jobs` checks it and comes back with `lora`: `{train_rows, validation_rows, steps, updates, trainable_parameters, adapter_bytes, cache_hit, cache_bytes, encode_seconds, train_seconds, seconds, step_seconds, vram: {unet_bytes, lora_bytes, rest_bytes, total_bytes, cap_bytes, card_bytes, fits}}`; its times use this laptop's measured step (0.55 s per image) and encode (0.128 s per image), its VRAM the run's 3,400 MiB estimate (ADR-0026 rule 16) against 0.85 of the card. A classical or QLoRA run is not validated here (`422`). Any other problem is the `422` of `POST /jobs`; a parent whose weights were deleted is `409 weights_deleted` | `200` TrainValidation |
| `POST /jobs/{job_id}/cancel` | Request cancellation | `202` Job; `409` if already finished |
| `POST /jobs/{job_id}/retry` | Requeue a failed job; finished stages are reused | `202` Job; `409` if not failed |
| `GET /jobs/{job_id}/events` | Page through events. Filters: `level`, `stage`, `after` (event ID), `min_level` (that level and above) and `tail` (the newest `limit` matching events, still oldest first; added in M6 for SCR-04) | `200` list of Event |
| `GET /jobs/{job_id}/samples` | An image LoRA run's samples (M14, MON-3.1, ADR-0026 rule 16): `{items: [{step, prompts}]}`, oldest first; step 0 is the base, with the LoRA off. A step whose `prompts.json` is not written yet is left out. Empty for any other job; `404` for an unknown job | `200` |
| `GET /jobs/{job_id}/samples/{step}/{index}.png` | One sample image, by its step and its prompt's index; cached a day | `200` PNG, `404` |
| `GET /jobs/{job_id}/smoke.png` | An import job's smoke image (M14, IMG-1.4, ADR-0027 rule 13), once its check passed | `200` PNG, `404` |
| `GET /jobs/{job_id}/telemetry` | Samples for charts. Params: `from`, `to`, `stage`, `max_points`. Samples older than 7 days come from the 1-minute averages (NFR-12, DATA_MODEL §4.8a): one point a minute, `cpu_per_core` empty | `200 {"resource": [...], "process": [...]}` |
| `GET /jobs/{job_id}/stream` | Live feed for one job (SSE, [§4](#4-live-streams)) | `200 text/event-stream` |
| `POST /jobs/{job_id}/pause` | Ask a running job to pause at its next safe point (M8, RUN-1.2, ADR-0014 rule 6). Sets `desired_state: "paused"` and the Redis control flag. A pipeline stage stops at its next safe point and runs again on resume from its caches; a training run writes a checkpoint at its current step first; a job between stages pauses before the next one starts. The supervisor then moves the job to `paused` and the stage to `paused` | `202` Job; `409 invalid_state_transition` if not running, `409 conflict` if being cancelled |
| `POST /jobs/{job_id}/resume` | Requeue a paused job from its paused stage (M8, RUN-1.2): `paused → queued`, the next attempt continues from the checkpoint or the caches | `202` Job; `409 invalid_state_transition` if not paused |

A paused job can be cancelled (`paused → cancelled`, at once). Pausing a queued job is refused: cancel it instead.

The Job also carries `heartbeat_at`, the supervisor's last heartbeat, and each stage `last_progress_at`, its last progress or activity; a stage's `status` can be `paused` (M8). The Job carries `pause_reason` (M8, RUN-1.6): `user` for a pause asked through the API, `thermal` for one the watchdog made when the GPU reached `thermal_pause_c` (83 °C); null when the job is not paused. The watchdog resumes `thermal` pauses below `thermal_resume_c` (75 °C) and never a `user` one. A job whose stage is alive but silent for `stall_timeout_s` (300 s) is `stalled` (RUN-1.7) and returns to `running` when the stage reports again; it can be cancelled like a running job. Each of these actions is an `action` event with `metrics.code` `thermal_pause`, `thermal_resume` or `stalled`.

Training request (M8, RUN-1.1, [ADR-0014](decisions/ADR-0014-training-jobs.md)):

```json
{
  "kind": "train",
  "dataset_version": "ds_f8e67211dd94",
  "config": {"model": {"name": "small_cnn"}, "epochs": 10, "batch_size": 128, "device": "auto"}
}
```

- **`dataset_version`** must be a `split` version of a `labelled_images` or (M10) `tabular` dataset, or a `tokenize` version of a `labelled_text` one; anything else, or an unknown ID, is a `validation_error` at `["dataset_version"]`. Tables and texts train builder graphs only: a reference model (`mlp`, `small_cnn`) on them is a `validation_error` at `["config", "model", "name"]`. A table with a numeric target trains a regression: a one-wide head, MSE on the standardised target ([ADR-0019](decisions/ADR-0019-tabular-and-text-models.md) rule 14).
- **`config`** is the `train` stage's config (`GET /config/schemas/train`): `model` (`mlp` or `small_cnn` until M9), `epochs`, `batch_size`, `optimizer` (`adam`, `sgd`), `learning_rate`, `momentum`, `weight_decay`, `schedule` (`cosine`, `constant`), `seed`, `deterministic`, `device` (`auto`, `cpu`, `gpu`; `auto` times a model under 1 M parameters on both devices and trains on the faster, RUN-1.9), `loader_workers` (null: 4 on the GPU worker, 1 on the CPU worker), `checkpoint_every_s` (300) and a read-only `algorithm_version`. Every field is recorded in the stage's config.
- **Fine-tuning** (M11, RUN-1.10, [ADR-0014 Addendum A](decisions/ADR-0014-training-jobs.md)): `config.init_from` (a trained version's ID, `mv_` and 12 hex) starts the run from that version's weights; `reset_head` (default false) re-initialises only the locked head; `freeze` (graph node IDs, or `head`; stored sorted and once each) keeps those layers' weights and BatchNorm statistics. `reset_head` and `freeze` need `init_from`. A run without `init_from` serializes without the three fields, so its config hash is as before M11. `config.model` must be the parent's spec (label ignored). The parent must be `trained` (`422 invalid` otherwise, `not_found` for an unknown ID) with its weights (`409 weights_deleted`). Each mismatch with the split is a `422 validation_error` at `["config", "init_from"]` naming both values: `init_from_type`, `init_from_task`, `init_from_input` (image shape; a table's columns by name, kind and role; a text's vocabulary and maximum length), `init_from_output` (classes by name and order, unless `reset_head`), `init_from_spec`. Freeze problems are at `["config", "freeze", i]`: `freeze_invalid` (an unknown node, one without weights, `head` with `reset_head`, or every layer frozen) and `freeze_unsupported` (a reference model, which has no node IDs). A table's run keeps the parent's fitted preprocessing. The stage runs the checks again before step 1.
- The job has kind `train` and one stage, `train`, on the `gpu` queue for `gpu` and `auto` and the `cpu` queue for `cpu` (CPU training needs the ml-cpu image, ADR-0014 rule 11). The stage makes no dataset version, so the job's `output_version_id` is null; its metrics are `epochs`, `steps`, `parameters`, `device`, `val_accuracy` (classification only), `val_loss`, `train_loss`, `checkpoint_bytes`, `weights_bytes`, `seconds`, and since M10 `task` with EVAL-1.2's metrics on validation and test once the run ends (`val_`/`test_` `accuracy`, `macro_f1`; for regression `mse`, `rmse`, `mae`, `r2` on the target's scale; the version's `metrics.detail` adds per-class F1 and the confusion matrix) and, on the GPU, `peak_vram_allocated_mb` and `peak_vram_reserved_mb`. With `device: auto` and a small model they also carry `device_choice` (`gpu` or `cpu`), `device_gpu_step_ms`, `device_cpu_step_ms` and `device_benchmark_cached` (0 or 1). When the CPU wins, the job goes `running → queued` and the stage's `queue` becomes `cpu`; an `action` event with `metrics.code` `device_handoff` says why. The run registers a model version (§3.9): the job's `model_version_id` names it, `partial` while the job is paused and `trained` once it completes; the weights are in `registry/<lineage>/<version>/`, not in the job's folder. A retry of a run that had already registered its weights returns that result without training again.
- **Events** (RUN-1.8): `substage` `setup` (model, device, rows), `train` progress reports at most once a second (`step`/`total` are global steps; metrics `epoch`, `loss`, `accuracy`, `learning_rate`, `grad_norm`, `step_ms`, `samples_per_s`), `validate` once per epoch (`train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`), `checkpoint` (`checkpoint_step`, `checkpoint_bytes`), `resume` when a retry continues from a checkpoint (`resumed_at_step`, `resumed_epoch`), `device` when `auto` chose a device (the timings), a second `setup` event naming the lineage and its base (`lineage_id`, `base_version_id`, and since M11 `parent_version_id`), for a fine-tune a `setup` event with `init_from` and `frozen_parameters` and a `validate` event for epoch 0 before step 1 (`epoch: 0`, `val_loss`, `val_accuracy` or `val_rmse`, and `parent_val_loss` when it validates on the parent's own split with its own head; the version's `history` starts with that entry), `registry` when a pause records the version as partial, and `finish` (`model_version_id`).
- `GET /config/schemas` and `/config/defaults` list pipeline stages only, so the Start pipeline drawer does not show `train`.

**QLoRA of the LLM** (M13b, LLM-5.1, [ADR-0014](decisions/ADR-0014-training-jobs.md) Addendum B) is the same `kind: train` with `qlora` in place of `config` (exactly one of `config`, `classical` and `qlora`):

```json
{
  "kind": "train",
  "dataset_version": "ds_5f7730b1d682",
  "qlora": {"rank": 8, "alpha": 16, "max_tokens": 512, "token_budget": 512, "accumulate": 8, "epochs": 1}
}
```

- **`dataset_version`** must be a split of an `instruction_pairs` dataset (`422` at `["dataset_version"]` otherwise), and `qlora.base` (`qwen3-1.7b`, read-only) must be pulled (`422` at `["qlora", "base"]`, code `not_pulled`).
- **Fields** (all recorded with the run): `rank` 1–64 (8), `alpha` 1–256 (16), `dropout` 0–0.5 (0.05), `max_tokens` 64–1,024 (512: longer pairs are left out, never cut), `token_budget` 64–1,024 (512: a batch's longest pair × its pairs), `accumulate` 1–64 (8), `epochs` 1–10 (1), `learning_rate` (2e-4), `schedule` `constant`, `linear` or `cosine` (`cosine`), `warmup_steps` (20), and since ADR-0014 Addendum C: `target_modules` (a non-empty subset of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; all seven), `quant_type` (`nf4` or `fp4`; `nf4`), `double_quant` (on), `compute_dtype` (`bf16` or `fp16`, which adds a gradient scaler; `bf16`), `weight_decay` (0–0.1, 0), `init_from` (a QLoRA adapter of this base to continue: its `rank`, `alpha`, `target_modules` and quantisation are kept, `422` at the field otherwise; the run adds `start_held_out_loss`), `seed`, `checkpoint_every_s` (300). `max_tokens` above `token_budget` is `422`.
- **The job** has one stage, `qlora`, on the GPU queue. Its result is an `adapter` version (`weights_kind`, `base_model`) whose metrics hold `held_out_loss`, `base_held_out_loss`, `held_out_tokens`, `held_out_pairs`, `left_out_train`, `left_out_test`, `trainable_parameters`, `adapter_bytes`. Its lineage's base is the pulled model (`weights_kind: pulled`). `POST /models/{id}/predict` on either is `422 adapter_not_servable`; re-training an adapter repeats its `qlora` config.

- **The pairs' `chat_format`** (`GET /versions/{id}/rows`) is Qwen3's rendering with thinking off, an empty `<think></think>` before the answer, as the model is served and trained (rule 3).

**An image LoRA of SD 1.5** (M14, IMG-1.2, [ADR-0026](decisions/ADR-0026-image-generation-and-lora.md) rules 9–21) is `kind: train` with `lora` (exactly one of `config`, `classical`, `qlora` and `lora`):

```json
{
  "kind": "train",
  "dataset_version": "ds_5eb29915668d",
  "lora": {"rank": 8, "alpha": 8, "epochs": 1, "learning_rate": 1e-4, "seed": 1234}
}
```

- **`dataset_version`** must be a `split` version of an `image_caption` dataset (`422` at `["lora", "dataset_version"]` otherwise), and `lora.base` (`sd-1.5`, read-only) must be pulled (`422` at `["lora", "base"]`, code `not_pulled`).
- **`lora`**: `rank` (1–64, 8), `alpha` (1–256, 8), `target_modules` (a non-empty subset of `attention`, `feed_forward`, `resnet_convs`; `attention`), `size` (512, read-only), `batch_size` (1–4), `accumulate` (1–16), `epochs` (1–20), `learning_rate` (1e-6–1e-3), `schedule` (`constant`, `linear`, `cosine`) and `warmup_steps`, `init_from` (an image LoRA of this base to continue, here or in a bundle: its rank, alpha and targets are kept, `422` at the field otherwise; the run adds `start_val_loss`; a bundle carries the adapter as `parent/adapter_model.safetensors`, named in the manifest's `parent`), `weight_decay` (0–0.1), `seed` (drawn and stored when left out), `checkpoint_every_s` (60–3,600) and `checkpoint_every_steps`, `validate_every_steps` (50–5,000), `sample_every_steps` (0 = only at the end). Both stages' configs are the request resolved with `seed` and `split_version_id`.
- **The job** has two stages on the GPU queue. `encode` caches the train rows' latents and caption states, and the first 64 test rows', in `cache/lora-encode/<key>.safetensors` (key: split, base and revision, size, encoder version); a second run on the same split is a cache hit ("Cached: … (reused)"), metrics `rows`, `validation_rows`, `upscaled`, `file_mb`. `lora` trains and reports `Step n/N · loss` (metrics `loss`, `learning_rate`, `update_s`, `vram_headroom_mb`, `rss_anon_mb`), "Validation loss … (base …)", "Samples at step n", "Step n/N · saving adapter"; it pauses and resumes from its checkpoint, and a retry after a kill resumes too. Samples are PNGs in `jobs/<job>/samples/step-<n>/`. Its result is an `adapter` version on the pulled `sd-1.5` with metrics `val_loss`, `base_val_loss`, `steps`, `updates`, `trainable_parameters`, `train_rows`, `validation_rows`, `adapter_bytes`, `peak_vram_reserved_mb`, `peak_anon_mb`; `POST /generations` with its `adapter_version_id` uses it.

**`GET /fine-tune/bases`** (ADR-0028 Addendum C2, C4; SCR-09's step 1) lists every allow-listed base a fine-tune adapts, pulled or not: `{items: [{name, display, family: marian|qwen|sd|nllb|network|scratch, group: translation|language|images|trained, pulled, pull_command, weights_bytes, data (the dataset type it learns from), directions ([[source, target]] for a translator), languages (NLLB's 202 codes, any pair of which it learns; else empty), note (what to know first; NLLB's S-17b result), task (a trained model's), methods: [{method: lora|qlora|full|continue, allowed, shape: seq2seq|lora|qlora|scratch|network|null (the request shape POST /jobs takes; `scratch` is sent as `seq2seq` with `method: scratch`; `network` is RUN-1.10's `config` on the network page), reason}], lineages: [{lineage_id, name, method, versions: [{version_id, created_at, dataset_version_id, rank, epochs, metric, value, parent_version_id}]}]}]}`, translation first, then language, images and, last, "Trained here" (Addendum D7). A refused method gives its reason in words: QLoRA on MarianMT, LoRA on Qwen (its estimate against the 5.1 GB cap), QLoRA on SD 1.5, QLoRA on NLLB (S-17b: no saving at the peak, 2.5 times slower); a base not pulled says to download it first. `lineages` holds the trained adapters with weights, newest first: the starting points `init_from` takes. "Trained here" lists, as items named by their lineage ID, the builder networks (`family: network`, method `full`) and the from-scratch seq2seq models (`family: scratch`, method `continue`) that have trained versions with weights; classical models and downloaded models no stage trains are not listed.

**A translation fine-tune** (M15, TRANS-1.2, REG-1.3, [ADR-0028](decisions/ADR-0028-translation-and-seq2seq.md) rules 15–24) is `kind: train` with `seq2seq` (exactly one of `config`, `classical`, `qlora`, `lora` and `seq2seq`):

```json
{
  "kind": "train",
  "dataset_version": "ds_9acf9ce02c78",
  "seq2seq": {"method": "lora", "rank": 16, "alpha": 16, "batch_size": 16, "epochs": 1, "seed": 17}
}
```

- **`dataset_version`** must be a `split` of a `parallel_text` dataset whose language pair has a MarianMT base (*Fast*'s ten directions), and that base must be pulled; otherwise `422` at `["seq2seq", "dataset_version"]` ("Download opus-mt-en-hi first", "no MarianMT base for this direction", code `not_pulled` for the base). With `family: nllb` (ADR-0028 Addendum D) the base is `nllb-200-distilled-600m` and the split's two languages must both be NLLB's ("NLLB-200 does not know …").
- **`seq2seq`** (`GET /config/schemas/seq2seq`, SCR-09's form): `method` (`lora`, or `scratch`, below), `rank` (1–64, 16), `alpha` (1–256, 16), `target_modules` (a non-empty subset of `self_attn`, `cross_attn`, `feed_forward`; default the first two), `dropout` (0–0.5), `learning_rate` (1e-6–1e-2, 5e-4), `warmup_steps` (100), `schedule` (`constant`, `linear`, `cosine`; `constant`), `weight_decay` (0–0.1, 0), `accumulate` (1–64 batches per update, 1), `label_smoothing` (0–0.3, 0), `grad_clip` (0 for none to 10, 1.0), `family` (`marian`, or `nllb` for a LoRA on NLLB-200: batch at most 4, default 4; the schema's `nllb_defaults`), `init_from` (an adapter version to continue, or with `method: scratch` a from-scratch version, below), `batch_size` (1–16), `max_tokens` (32–256, 128), `epochs` (1–10; from scratch 1–50), `validate_every_steps` (500), `checkpoint_every_steps` (1,000) and `checkpoint_every_s` (300), `seed` (drawn and stored when left out). The stage's config adds `split_version_id`, `base`, `source_lang`, `target_lang` and `prefix` (a multi-target base's tag).
- **The job** has one stage, `seq2seq`, on the GPU queue: "Loading MarianMT en→hi (fp32) + LoRA rank 16", "Batch 16 · 128 tokens · 3,073 steps · 1.18 M trainable parameters", "Validation loss of the base", `Step n/N · loss` (metrics `loss`, `learning_rate`, `step_s`, `grad_norm`, `vram_headroom_mb`, `rss_anon_mb`, `truncated`), "Validation loss … at step n (base …)", "Saving adapter". It pauses and resumes from its checkpoint, and a retry after a kill resumes; out of memory is `gpu_oom` ("Train with batch_size 8, or max_tokens 96"). Its result is an `adapter` version on the pulled base with metrics `val_loss`, `base_val_loss`, `steps`, `trainable_parameters`, `train_rows`, `validation_rows`, `truncated`, `adapter_bytes`, `peak_vram_reserved_mb`, `peak_anon_mb`; its folder holds `adapter_model.safetensors`, `adapter_config.json` and `run.json`. A completed run queues its translation report.
- **Continuing an adapter** (RUN-1.10.AC4, ADR-0028 Addendum C3): `init_from` names a translation LoRA trained here on the same base, revision and direction, with its weights kept; anything else is `422` at `["seq2seq", "init_from"]`. Its `rank`, `alpha` and `target_modules` are taken from it; a request setting one of them to another value is `422` at that field (code `locked`). The run loads the adapter, adds `start_val_loss` (the adapter's validation loss before step 1) to its metrics and history, and registers with it as parent in the same lineage. Its report compares the base, the parent (when trained on the same split) and the new adapter.
- **Continuing a model from scratch** (RUN-1.10.AC4, Addendum D7): `method: scratch` with `init_from` naming a from-scratch version trained here with the same tokenizer (base and revision) and direction, weights kept; anything else is `422` at `["seq2seq", "init_from"]`. Its `layers`, `width` and `heads` are taken from it (another value is `422` at that field, code `locked`). The run loads its `model.safetensors`, records `start_val_loss` (the parent's validation loss before step 1) and registers with it as parent in the same lineage.
- **An NLLB LoRA** (Addendum D1–D5): the base in bf16 with bf16 autocast, the LoRA in fp32, the tokenizer given the pair's NLLB codes. It registers an adapter on NLLB's base; its report is NLLB with and without the adapter (beam 4, the target token forced). Chat's adapter menu (`GET /translate/adapters`) offers MarianMT adapters only, so an NLLB adapter is never offered there.
- **`POST /jobs/validate`** with `seq2seq` returns the checks above (`parent_version_id` is `init_from`) and `seq2seq`: `{base, base_revision, family, source_lang, target_lang, train_rows, validation_rows (≤ 500), test_rows, steps, trainable_parameters, adapter_bytes, step_seconds, seconds, vram_estimate_mb (MarianMT 3,260 at the defaults, measured; NLLB 4,490, measured by job_0336), report_seconds}`, with the lineage it joins ("MarianMT en→hi · LoRA · iitb50k").
- **From scratch** (EVAL-1.4, rules 25–29): `"method": "scratch"` trains a small Transformer from random weights with the base's tokenizer. Its fields are `layers` (1–8 each side, 4), `width` (128, 256 or 512; 256), `heads` (must divide the width, 4) and `label_smoothing` (0–0.3, 0.1); `rank` and `alpha` are not used. Fields left out take its own defaults: `learning_rate` 7e-4 (cosine to zero after the warm-up), `warmup_steps` 400, `epochs` 5, `dropout` 0.1. The first message is "Building a 23.4 M-parameter Transformer from random weights"; there is no base loss. The result is a `full` version with no parent, in the lineage "Seq2seq from scratch", with `model_bytes` in place of `adapter_bytes` and no `base_val_loss`; its folder holds `model.safetensors`, `config.json` and `run.json`. The estimate's `method` is `scratch`, with `vocab`, `embedding_parameters`, `model_bytes` and `vram_estimate_mb` 2,800. It is not offered in chat (rule 6).
- **`GET /translate/adapters?source=&target=`**: *Fast*'s trained adapters for that direction, newest first, `{items: [{version_id, name, val_loss, trained_at, weights_bytes}]}` (SCR-12's *Adapter* menu). `translate.adapter_version_id` in `POST /chat` serves one, merged into the base (rule 6); one on another base or direction is `validation_error`. The answer carries `adapter_version_id` and `adapter_name`.

**A classical model** (M10, ML-1.1 to ML-1.5, [ADR-0019](decisions/ADR-0019-tabular-and-text-models.md) part D) is the same `kind: train` with `classical` in place of `config` (exactly one of the two; both or neither is `422`):

```json
{
  "kind": "train",
  "dataset_version": "ds_98c3fdfd7edc",
  "classical": {"model": {"kind": "sklearn", "estimator": "random_forest", "params": {"max_depth": 9}}, "seed": 0}
}
```

- **`dataset_version`** must be a `split` version of a `tabular` dataset (`validation_error` at `["dataset_version"]` otherwise).
- **`estimator`**: `linear`, `ridge`, `lasso` (regression); `logistic_regression`, `naive_bayes` (classification); `svm`, `decision_tree`, `random_forest`, `gradient_boosting` (scikit-learn's histogram boosting), `knn` (either, by the dataset's task); `kmeans`, `dbscan`, `hdbscan`, `pca` (any table; the target is ignored). `params` are checked against the estimator's schema (`GET /ml/estimators/schema`) and its cross-field rules (ML-1.4): a broken one is `422` at `["classical", "model"]` with the fields named in the message. Rules that depend on the data are checked against the split before queueing: an estimator for the other task (`["classical", "model", "estimator"]`), `n_neighbors` or `n_clusters` above the train rows, `n_components` above the encoded width (`["classical", "model", "params", <field>]`).
- The job has kind `train` and one stage, `train_classical`, on the `cpu` queue; its config records every parameter, defaults filled in (NFR-4). Metrics: `task`; for classification `val_accuracy`, `val_macro_f1`, `test_accuracy`, `test_macro_f1`; for regression `val_`/`test_` `mse`, `rmse`, `mae`, `r2`; for clustering `clusters`, `noise_points`, `silhouette`, `davies_bouldin` on train; for PCA `explained_variance`; and `fit_s`, `weights_bytes`, `model_version_id`. The version's `metrics.detail` adds per-class F1 and the confusion matrix with its labels (EVAL-1.2).
- **Registry:** the lineage is the estimator on the dataset (its parameters are not part of the key, so a study's runs and re-runs share it); its base is the unfitted pipeline. Each version's folder holds `model.skops` and `model.json`. Re-training a classical version (`POST /model-versions/{id}/retrain`) repeats its `classical` config.
- **`GET /ml/estimators/schema`** returns, per estimator, `{title, tasks, schema}` (the parameters' JSON Schema), for SCR-09's classical form (UI-2.3).

Pipeline request:

```json
{
  "kind": "pipeline",
  "dataset": "coco10k",
  "source": {"kind": "folder", "path": "/sources/coco10k"},
  "stages": {
    "ingest": {"min_size": 256},
    "label": {"batch_size": 16}
  },
  "until_stage": null
}
```

Every key under `stages` is optional and overrides the stage's defaults. As of M4 the stages are `ingest`, `clean`, `preprocess`, `label` (GPU queue) and `filter`; M5 added `split` and `evaluate`; M10 `clean_table`, `clean_text` and `tokenize`; M11b `transform` (below). Which of them a request runs depends on its `dataset_type` (below); a key that names any other stage is rejected with `validation_error`. `until_stage` stops the pipeline after the named stage (`"ingest"` runs ingestion alone); `null` runs every available stage.

Give exactly one of `source` and `from_version`:

- **`source`**: start from a folder. The pipeline begins with `ingest`, and `dataset` is required.
- **`"from_version": "ds_…"`**: continue from an existing version. The stages after the one that made it run, and its output is the first stage's input. `dataset` may be left out; if given it must be the version's dataset. A version made by the last available stage has nothing after it and is rejected. An unknown version is a `validation_error` with `loc: ["from_version"]`.

With either, a key under `stages` or an `until_stage` that names a stage the request would not run is rejected. A stage whose input and config match an existing version reuses it (`cache_hit: true`) instead of running again.

**Tabular transforms (M11b, DATA-7.1 to DATA-7.4, [ADR-0019](decisions/ADR-0019-tabular-and-text-models.md) Addendum B).** A `tabular` pipeline runs `ingest → transform → clean_table → split`; `transform` runs only when `stages.transform.operations` is given, and only from a raw (`ingest`) version: from anything else it is `422 validation_error` at `loc: ["stages", "transform"]`. The operations are a list of objects with an `op`: `drop {columns}`, `rename {from, to}`, `reorder {columns}`, `set_kind {column, kind}`, `set_target {column}`, `set_encoding {column, encoding, order}`, `derive {name, expression, kind}`, `filter {expression}`; their schema is `GET /config/schemas/transform`. From a version they are checked against its schema before the job is queued: a problem is `422` with `loc: ["stages", "transform", "operations", i, field]` naming the column. A fitted operation (`scale`, `standardize`, `normalize`, `impute`, `fill_mean`, `fill_median`, `target_encode`, `bin`) is refused with `loc` ending at its index and the pointer to the model's preprocessing; a structural error carries the operation's tag before the field (`[…, "operations", 1, "rename", "to"]`). `clean_table` and `split` fill a read-only `input_schema` (the input's schema hash) into their config; a request that sets another value is refused.

**`dataset_type`** (M8, DATA-5.2) decides which stages run and some of their defaults:

| `dataset_type` | Stages | Defaults it changes |
|---|---|---|
| `image_caption` | `ingest`, `clean`, `preprocess`, `label`, `filter`, `split`, `evaluate` | none |
| `labelled_images` | `ingest`, `clean`, `preprocess`, `split` | `ingest.label_from: "folder"` (each image's class is its first folder); `clean.phash_max_distance: 4` and `split.leakage_distance: 6`, since pHash on small images is coarse (OC-5, the owner's choice 2026-11-18); `split.stratum_keys: ["source_folder"]`, so the split stratifies by class |
| `tabular` (M10) | `ingest`, `clean_table`, `split` | `split.stratum_keys: []` and `split.leakage_distance: 0`: the stratum is the class, or the target's quintile for a numeric target, and there is no pHash. The request must give `stages.ingest.table.target` |
| `labelled_text` (M10) | `ingest`, `clean_text`, `split`, `tokenize` | `ingest.text: {}` (JSONL keys `text`, `label`, `group`); the split as for `tabular`, grouped by `text_group` |

Left out or null, it is the `from_version`'s type if that version has one, else `image_caption`. A request's own `stages` override the type's defaults. Each type needs exactly one ingest setting and refuses the others: `label_from` for `labelled_images`, `table` for `tabular`, `text` for `labelled_text`, none for `image_caption`; a mismatch is a `validation_error` at `["stages", "ingest", <field>]`, and two of them at once at `["stages", "ingest"]`. Continuing a version with another type is a `validation_error` at `["dataset_type"]`. The job's spec records the resolved type. CIFAR-10 at 32 px also needs `"ingest": {"min_size": 32}`.

**Ingest settings for M10** ([ADR-0019](decisions/ADR-0019-tabular-and-text-models.md)):

| Field | Shape | Meaning |
|---|---|---|
| `label_from` | `"folder"` or `{csv, path_column: "path", label_column: "label"}` | Labelled images' classes from their first folder, or from a CSV in the source folder (DATA-1.5). With a CSV: an image without a row is `no_label`, one listed twice with different labels `conflicting_labels`; rows whose file is missing, paths listed twice and empty labels are counted and named, with their line numbers, under the ingest version's `counts.labels_csv`, and announced as WARN events |
| `table` | `{target, kinds: {column: "numeric" \| "categorical"}}` | One CSV or Parquet table (DATA-1.4). `kinds` overrides the inferred kinds. A missing target or a value that breaks the schema rejects the record (`missing_target`, `not_a_number`, `not_a_category`); other files in the folder are `unsupported_format` rows |
| `text` | `{text_field: "text", label_field: "label", group_field: "group"}` | JSONL files (one object per line) and TXT files in class folders (one text per line) (DATA-1.4). A line that is not JSON or has no text is `unreadable`; no class, `missing_label` (or `no_label` for a TXT file at the root) |

Stage configs: `clean_table` has only `algorithm_version`; `clean_text` `{max_chars: 10000, unicode_form: "NFKC"}` (DATA-2.4); `tokenize` `{vocab_size: 20000, min_freq: 2, max_length: null}`, null meaning the train split's 95th-percentile length rounded up to a multiple of 8, at most 512. A tokenize version's `counts.tokenize` holds the vocabulary's size and hash, L, and the train lengths' distribution with the share cut.

Job (abridged):

```json
{
  "id": "job_0142",
  "kind": "pipeline",
  "state": "running",
  "desired_state": null,
  "pause_reason": null,
  "heartbeat_at": "2026-11-14T13:58:02Z",
  "attempt": 1,
  "dataset": "coco10k",
  "current_stage": "label",
  "stages": [
    {"idx": 0, "name": "ingest", "queue": "cpu", "status": "completed",
     "output_version_id": "ds_0b1f9e77a3c4", "cache_hit": false,
     "started_at": "2026-11-20T13:57:01Z", "finished_at": "2026-11-20T13:58:13Z",
     "peaks": {"ram_used_mb": 3120, "vram_used_mb": 0, "gpu_temp_c": 41}},
    {"idx": 3, "name": "label", "queue": "gpu", "status": "running",
     "step": 42, "total": 313, "throughput": 2.4, "eta_seconds": 872,
     "activity": "Captioning batch 42/313 · Florence-2-base · bs=16 · fp16"}
  ],
  "error": null,
  "created_at": "2026-11-20T13:57:00Z",
  "started_at": "2026-11-20T13:57:01Z",
  "finished_at": null
}
```

A job's and a stage's `error` is `{code, reason, suggested_action, detail}`; `detail` is text or an object of facts, such as `{"signal": "SIGKILL", "peak_rss_mb": 2410, "limit_mb": 2560}` for a killed process (E-013). A training job also has `model_version_id` and `model_lineage_id` (§3.9), null for other kinds. Since M10 a job also has `study`: for an `hpo_study` job `{id}` and for an `hpo_trial` job `{id, trial, study_job}` (§3.12), null for other kinds.

### 3.4 Activity log and telemetry

| Method and path | Purpose | Success |
|---|---|---|
| `GET /events` | Events across all jobs (MON-4.3). Filters: `level`, `stage`, `job_id`, `after`, `min_level`, `tail` (as for one job) | `200` list of Event |
| `GET /telemetry/latest` | The most recent resource sample | `200` Sample; `204` before the first sample exists |
| `GET /stream` | Global live feed: job state changes, alerts, idle telemetry (SSE) | `200 text/event-stream` |

Event: the shape in SPEC MON-1, plus `id`, `event_uid`, `type`, `reason`, `suggested_action` and `attempt`. Progress events carry `items_per_s` and `eta_s` in `metrics` (MON-1.5). Event lists are oldest first; `next_cursor` is the last event ID of a full page.

### 3.5 Review (LABEL-1.5)

| Method and path | Purpose | Success |
|---|---|---|
| `POST /versions/{version_id}/reviews` | Draw a sample. Body: `{sample_size, seed?}` | `201` ReviewSession with its items |
| `GET /versions/{version_id}/reviews` | The version's reviews, newest first, each with `progress` and without items (added in M6 for SCR-06: the review a report will use, and whether a newer one exists) | `200` list |
| `GET /reviews/{review_id}` | Session, items and progress | `200` |
| `PUT /reviews/{review_id}/items/{position}` | Record a decision. Body: `{decision: "accept" | "reject", note?}` | `200` item |
| `POST /reviews/{review_id}/close` | Close the session and return the acceptance summary | `200` |

Built in M5 (2026-11-16). Details:

- **Sampling.** `sample_size` is 1 to 1,000 and at most the version's accepted rows. The sample is drawn from the accepted row keys, sorted, with `random.Random(seed).sample`, so the same version and seed always give the same rows in the same order. Without `seed` the server draws one below 2³¹ and records it.
- **ReviewSession:** `{id, version_id, sample_size, seed, status, created_at, closed_at, progress, items}`. `progress` is `{sampled, decided, accept, reject, undecided, by_split: {split: {sampled, accept, reject}}}`. Each item is `{position, row_key, split, decision, note, decided_at, row: {sha256, derived_sha256, caption, clip_score, split_stratum, caption_model, caption_model_revision, width, height, size_bytes, derived_width, derived_height}}` (the last seven added in M6 for SCR-05). `row` is read from the manifest so SCR-05 can show the image and caption. `split` is the row's split when it was sampled (DATA-4.7).
- **Decisions** can be changed while the session is open. A decision on a closed session gives `409 conflict`, an unknown position `404 not_found`, and a value other than `accept` or `reject` gives `422 validation_error`. No decision changes a manifest, a split or a status.
- **Close** returns the session without its items, with `progress`, `acceptance` and `acceptance_unavailable`. `acceptance` is the owner's `review_acceptance` result (EVAL-1.1): overall and per split, each with a Wilson interval. While that unit is not written, `acceptance` is null and `acceptance_unavailable` says why. Closing a session twice gives `409 conflict`.

### 3.6 Evaluation (EVAL-1.1)

| Method and path | Purpose | Success |
|---|---|---|
| `POST /versions/{version_id}/reports` | Build a report. Body: `{kind: "phase1_dataset" \| "retrieval" \| "caption_compare", review_id?, question_set?}` | `202` Job |
| `GET /versions/{version_id}/reports/latest` | The newest report of a kind (`?kind=`) | `200` Report |
| `GET /reports/{report_id}` | One report | `200` Report |
| `GET /datasets/{slug}/reports?kind=retrieval` | The latest retrieval report of each index version of a corpus, newest first: `{items: [{report_id, version_id, question_set, question_set_sha256, chunk_tokens, overlap_tokens, chunks, hits, created_at}]}` (M12, SCR-06) | `200` |

Built in M5 (2026-11-16). Details:

- **Jobs.** `POST /versions/{id}/reports` queues a one-stage job of kind `report`, whose only stage is `evaluate` (cpu queue). A pipeline also ends with `evaluate`, after `split`. The stage makes no dataset version. Its output is the version it reported on, so a pipeline's output version is still the split version, and its metrics carry `report_id`.
- **Review.** With `review_id`, the report uses that review, which must belong to the version (otherwise `422 validation_error`). Without one, it uses the version's newest closed review, or none if there is none.
- **Report:** `{id, version_id, kind, review_session_id, job_id, created_at, report}`. `report` is `{kind, version_id, stage, algorithm_version, confidence, rows: {total, accepted, by_split}, rejections: {total, accepted, by_stage: {stage: {reason: rows}}}, filter_rate, clip_scores: {edges, labelled, accepted, by_split: {split: …}}, review}`. Each distribution is `{count, mean, std, minimum, maximum, quantiles: {p05…p95}, edges, histogram, below, above}`. `review` is `{review_id, status, sample_size, seed, decided, acceptance: {sampled, undecided, overall, by_split}}`, or null. Each rate is `{decided, accepted, interval: {estimate, low, high, confidence}}`. `by_split` is null for a version that has not been split. The statistics are the owner's (§5), so the stage fails with the usual owner-unit message until they are written.
- **Config** (`stages.evaluate`): `kind`, `review_id`, `score_edges` (default 0 to 0.5 in steps of 0.025, strictly increasing), `confidence` (0.95).
- `GET …/reports/latest` gives `404 not_found` until the version has a report.
- **Caption comparisons** (M13, LABEL-1.7; ADR-0025 rule 19): `kind: "caption_compare"` on a refine version (another stage is `422` on `kind`) queues a job whose one stage, `caption_compare` (cpu queue), scores both captions of every accepted row that has a refined one against its image's stored CLIP vector. `no_image_embeddings` when fewer than 2 rows have one; a report never computes it. Body of the report: `clip`, `refine`, `rows` (`{accepted, compared, not_refined, no_vector}`), `comparison` (what `compare_captions` returned: both means, the paired `difference` with its interval, `improved`, `tied`, `worsened`), `distributions` (`{raw, refined}`, on the same bins), `largest` (`{improved, worsened}`, ten rows each), `texts` (`{distinct, from_cache}`), `seconds`. Text vectors are cached by text.
- **The image LoRA's before/after report** (M14, IMG-1.3, OC-19; ADR-0026 rules 22–25): kind `img_compare`, on an adapter rather than a dataset version. `POST /model-versions/{version_id}/reports` with `{prompts? (1–100, 100), seeds? (1–4, 2), seed? (0), steps? (25), guidance? (7.5)}` queues a `report` job with one stage, `img_compare`, on the GPU queue; it is also queued by itself when an image LoRA run completes. `422` for anything but a trained SD 1.5 adapter with its weights, or a split whose test captions times seeds make fewer than 2 pairs. `GET /model-versions/{version_id}/reports` lists its reports, newest first, as `{items, building}`, `building` being the newest queued, running or paused `img_compare` job for it (or null); `GET /reports/{report_id}/grid.jpg` is the grid. The row's `version_id` is the split (whose test captions, the first by row key, are the prompts) and `model_version_id` the adapter. Body: `adapter_version_id`, `adapter`, `base_model`, `split_version_id`, `clip_model`, `settings` (with `scheduler`), `prompts` (`{index, row_key, caption}`), `seeds`, `to_prompt` and `to_photo` (each what `compare_generations` returned: `pairs`, `base_mean`, `lora_mean`, `mean_difference`, `ci_low`, `ci_high`, `better`, `same`, `worse`), `pairs` (every `{prompt, seed, base, lora, base_photo, lora_photo}`), `note`, `grid`, `seconds`, `peak_vram_reserved_mb`. The generated images are not kept.
- **The translation report** (M15, TRANS-1.2, EVAL-1.4; ADR-0028 rules 30–32): kind `translate_compare`. `POST /model-versions/{version_id}/reports` on a trained translation adapter or a model from scratch queues a `report` job with one stage, `translate_compare`, on the GPU queue; it is also queued by itself after every completed seq2seq run. An optional body `{"others": [version IDs]}` (one or two) adds systems; `GET /model-versions/{version_id}/report-systems` lists those allowed, `[{version_id, kind: adapter|scratch, label}]`: from the same split only, since a model from another split may have trained on these test pairs. After a scratch run the report includes the split's newest adapter. It translates the split's accepted test pairs (up to 3,000, by row key) with each system (MarianMT fp16, beam 4; a scratch model fp32, greedy), then scores them with sacreBLEU. Its `report` is `{split_version_id, base, base_revision, source_lang, target_lang, pairs, decoding, systems: [{name, label, kind: base|adapter|scratch, decoding, version_id, bleu, chrf, bleu_vs_base, chrf_vs_base: {difference, low, high, verdict: better|same|worse} | null, better, same, worse}], bleu_signature, chrf_signature, examples: [{index, row_key, gain, source, reference, outputs: {system: text}}], seconds, peak_vram_reserved_mb}`, stored on the split with `model_version_id` the version it was built for, the last system; `GET /model-versions/{version_id}/reports` lists it and the job still building. TRANS-1.2.AC1 passes when the adapter's `bleu_vs_base.low` is above 0 (OC-25).
- **Retrieval reports** (M12, LLM-2.2, LLM-2.3; ADR-0022 rule 11): `kind: "retrieval"` on an index version queues a job whose one stage, `retrieval_eval` (cpu queue), scores the frozen question set (`question_set`, default `stratal-docs-questions-v1`) with no LLM call. Its `report` is `{ks, hits: {"hit@k": {hits, share, questions}}, index: {version_id, model, revision, chunks, chunk_tokens, overlap_tokens}, missed: [{id, question, labels, retrieved}], relevance: {bin_edges, answerable, unanswerable, answerable_bins, unanswerable_bins}, thresholds: [{threshold, answered, abstained}], per_question, question_set: {name, sha256, answerable, unanswerable}}`. On a version that is not an index it is `422 validation_error`.

### 3.9 Model registry (M8, REG-1.1, REG-1.2, [ADR-0015](decisions/ADR-0015-model-registry-and-retention.md))

Since M11 a version's detail has `children` (`[{id, lineage_id, lineage_name, weights_status}]`, the versions started from it with `init_from`, in any lineage; empty for a base) and a lineage's detail has `founded_from` (`{version_id, lineage_id, lineage_name, reset_head}` when its first fine-tune started from another lineage's version, else null) (RUN-1.10, SCR-11 v2).

| Method and path | Purpose | Success |
|---|---|---|
| `GET /models?state=&task=&q=` | Lineages, most recently updated first. `state` (`base`, `partial`, `trained`) keeps lineages with a version in that state; `q` matches the name | `200 {items, next_cursor}` |
| `GET /models/{lineage_id}?state=&weights=` | One lineage and its versions, newest first. `weights` is `present` or `deleted` | `200` lineage with `versions` |
| `GET /model-versions/{version_id}` | Everything that made a version (REG-1.1) | `200` version detail |
| `GET /models/{lineage_id}/disk` | Disk use measured on disk (REG-2.11) | `200 {lineage_id, parts: {base, latest, intermediate, pinned, checkpoints}, disk_bytes, registry_bytes, matches, orphans, missing}` |
| `POST /model-versions/{version_id}/pin` | Exempt from retention (REG-2.5); `409 conflict` unless trained with weights on disk | `200` version detail |
| `DELETE /model-versions/{version_id}/pin` | Unpin; deletes nothing now | `200` version detail |
| `GET /models/compare?split=&v=&v=` | Two to six versions scored on one split version, side by side (M11, EVAL-1.3, SCR-11 v2). `{split: {version_id, dataset, dataset_type, test_rows, task, classes}, versions: [{id, lineage_id, lineage_name, kind, model, parameters, trained_at, job_id, weights_status, parent_version_id, parent_is_base, study_id, metrics, correct, accuracy_low, accuracy_high, per_class_f1}], best: {metric: [version ids]}, overlap}`, versions in the order asked. `metrics` are the task's test metrics without the prefix (`accuracy`, `macro_f1`; `mse`, `rmse`, `mae`, `r2`); `accuracy_low`/`high` the Wilson 95 % interval of `correct` of `test_rows` (EVAL-1.1's function); `best` lists the versions with the best value of each metric, ties sharing it, none when all tie; `overlap` is true when any two intervals overlap. An unknown version, one scored on another split or one without test metrics is `422 validation_error` at `["v", i]`; fewer than 2, more than 6 or a repeat at `["v"]` | `200` Comparison |
| `GET /models/compare/candidates?split=` | The trained versions on a split, newest first, for the comparison's picker: `{split, items: [{id, lineage_id, lineage_name, test_metric, test_value, weights_status, trained_at, study_id, scoring_job_id, can_score, why_not}]}`. `test_value` is null for a version without test metrics (trained before M10); `can_score` when it has weights and is a network; `scoring_job_id` names a queued or running Score on test job | `200` CompareCandidates |
| `POST /model-versions/{version_id}/score-test` | Score on test, once (M11, EVAL-1.3; the owner's exception to K8): a job of kind `score_test` runs the `test_eval` stage for a trained network version without test metrics, on its own split, and writes `test_*` and `metrics.detail.test` with a conditional update. `409 conflict` if it has test metrics, is being scored, is classical or is not trained; `409 weights_deleted` without weights | `202` Job |
| `POST /model-versions/{version_id}/retrain` | A run with the version's exact config and dataset version (REG-2.7); `409 conflict` for a base or partial version | `202` Job |
| `POST /models/{version_id}/predict` | A prediction (REG-1.4). Body: exactly one input, the one the version takes: `{image_b64}` or `{blob}` (a data-folder SHA-256, e.g. a row's `derived_sha256`) for images; since M10 `{record}` for a table (one value per feature column by name, `null` to impute, no target) and `{text}` for text. Another input is `422 wrong_input`, as is a record with a missing, unknown or ill-typed field or the target (each in `errors` by name); DBSCAN and HDBSCAN versions are `409 not_servable` | `200 {version_id, lineage_id, device, fallback_reason, task, top: [{class, probability}] \| value \| cluster \| components, load_ms, total_ms}`: `top` for classification (a classical SVM's probability is null), `value` for regression on the target's scale, `cluster` for k-means, `components` for PCA. Since M11 a text's answer has `input: {tokens, unknown, truncated_at}`: the tokens before cutting (punctuation counts), those outside the vocabulary, and L when it was cut (SCR-11 v2). Classical models run on the CPU and never take the GPU lease ([ADR-0019](decisions/ADR-0019-tabular-and-text-models.md) rules 20 and 21) |
| `POST /retention/plan` | The dry run, answered at once (REG-2.9). Body `{lineage_id?, values?}`; `values` plans with other settings than the saved ones | `200` plan |
| `POST /retention/run` | Queue a retention job with the saved settings. Body `{lineage_id?, dry_run?}` | `202` Job |

- **Lineage:** `{id, name, task, model, dataset, input_shape, classes, parameters, counts: {base, partial, trained}, latest_version_id, latest_state, main_metric, weights_bytes, checkpoint_bytes, created_at, updated_at}`. `latest` is the newest trained version, or the base before any run completes (REG-2.2). `main_metric` is its `val_accuracy` until EVAL-1.2; `main_metric_name` says which (`val_accuracy`, or `val_loss` for an image LoRA without accuracy, M14). `weights_bytes` sums the registry's records of weights on disk; `checkpoint_bytes` the lineage's in-run checkpoints. The measured disk use (REG-2.11) comes with retention.
- **Version (in a lineage's list):** `{id, lineage_id, state, is_latest, weights_status, weights_bytes, weights_kind, base_model, pinned, parent_version_id, job_id, job_state, dataset_version_id, config_hash, main_metric, main_metric_name, note, created_at, trained_at, remote_run_id}`; `remote_run_id` is set for an adapter imported from a bundle (M14, IMG-1.4). A partial version has no `weights_bytes`: its weights are its run's checkpoint. `weights_kind` is `full`, `adapter` (LoRA's weights only) or `pulled` (a base referenced in `models/`, never copied); for the last two `base_model` names the pulled model as `<name>@<revision>`, otherwise it is null (LLM-5.1, ADR-0014 Addendum B rule 12).
- **Version detail** adds `{lineage_name, config, metrics, history, weights_path, weights_deleted_at, study_id}`; since M10 `metrics` holds EVAL-1.2's `val_*` and `test_*` scores and their `detail` by split (per-class F1, confusion matrix, labels, rows), and `study_id` names the study a version is the best trial of.
- Each version also carries `weights_deleted_by_job_id`, `retention_action` (`keep`, `delete` at the next cleanup, `blocked`, or `none` once deleted) and `retention_reason`, under the saved settings. A lineage's detail adds `retention: {keep_intermediate, source: global | lineage, last_run: {job_id, finished_at, versions_deleted, bytes_freed} | null}`.
- **Plan:** `{lineages: [{lineage_id, name, keep_intermediate, source, latest_version_id, delete, keep, blocked, checkpoints, bytes_to_free}], versions_to_delete, bytes_to_free, token, settings_version}`. Each decision is `{version_id, reason, weights_bytes, main_metric, created_at}`; `blocked` lists versions the policy would delete that are in use or a parent (REG-2.8); `checkpoints` those of completed and cancelled runs (`{job_id, bytes, reason}`). `token` names this exact plan.
- **Retention jobs** have kind `retention` and one `retention` stage on the CPU queue. The supervisor queues one for a run's lineage after every training run that completes or is cancelled; cancelling a paused run through the API does too. Events: `plan` (per lineage, and each would-be deletion in a dry run), `blocked` (WARN, with `reason` and `suggested_action`), `deleting` and `delete` (`version_id`, `lineage_id`, `bytes_freed`), `checkpoint` (`checkpoint_job_id`, `bytes_freed`), `recover` and `orphan` (WARN). Metrics: `lineages`, `dry_run`, and `versions_deleted`, `bytes_freed`, `checkpoints_removed`, `blocked`, `orphans_removed`, `recovered`, or for a dry run `would_delete` and `bytes_to_free`.
- **Predict** (ADR-0016). The API forwards to the `inference` service (`inference_url`) with the standard library; the service holds one model. A model already on the GPU is used there; otherwise the GPU lease is tried once. While a job holds it, a model under `inference_cpu_max_parameters` (50 M) runs on the CPU and `fallback_reason` says why; a larger one is `409 gpu_busy` naming the job. If `TrainingState.close` (RUN-1.4) fails its probe at the service's first decision, the GPU is not used at all and `fallback_reason` says so (it was the case until 2026-11-19, when `close()` was written). A version whose weights were deleted is `409 weights_deleted`; a partial one `409 conflict`; an undecodable image `422`; the service not running `503 dependency_unavailable`, saying how to start it. The image is resized to the model's input with LANCZOS and normalised as in training.
- Unknown IDs are `404 not_found`.

### 3.10 Settings (M8, OC-9; SCR-14)

| Method and path | Purpose | Success |
|---|---|---|
| `GET /settings` | Every section: `{sections: [{name, title, requirements, values, schema, version, lineages}]}` | `200` |
| `PUT /settings` | Save one section. Body `{section, values, version, confirm?}` | `200 {section, job_id}` |

- **Retention** (`retention`, REG-2.3, REG-2.4, REG-2.10): `values` is `{keep_intermediate: 0–100 | "all", overrides: {lineage_id: 0–100 | "all"}}`; `schema` is its JSON Schema, with `x-applies` on each field; `lineages` lists each lineage's `keep_intermediate` in force, its `source` and its current `intermediates` and `intermediates_bytes`. 
- **Training** (`training`, RUN-1.3, RUN-1.6, RUN-1.7): `values` is `{checkpoint_interval_min: 1–60, thermal_pause_c: 60–100, thermal_resume_c, stall_timeout_s: 60–3600}`; `thermal_resume_c` must be at least 5 below `thermal_pause_c`, and `thermal_pause_c` at most the card's slowdown point. A field's problem is `422 validation_error` with `errors[].loc` = `["values", field]`. `context` is `{gpu_slowdown_c, gpu_temp_high_7d: {celsius, job_id, at} | null, running_jobs}`; `lineages` is null. The section is the retention section's sibling in `sections`; retention's `context` is null. The watchdog applies a saved section from its next check; the checkpoint interval applies to new runs (NFR-4).
- **Monitoring** (`monitoring`, MON-2.2, MON-2.6, MON-3.2; M11, ADR-0020 rule 14): `values` is `{sample_interval_active_s: 0.5–10, sample_interval_idle_s: 2–60 and at least the active one, vram_alert_percent: 50–99, ram_alert_percent: 50–99, disk_bottleneck_mb_s: 5–2000}`; `context` and `lineages` are null. The alerts use a save within 5 s, the sampler within 30 s.
- **Retrieval** (`retrieval`, LLM-2.3; M12, ADR-0022 rule 8): `values` is `{embedding_model (read-only), abstention_threshold: 0–1 | null, threshold_source: an index version | null, default_k: 1–20}`; `context` and `lineages` are null. With no threshold RAG never abstains; the threshold is the owner's to set (M12 decision 6). RAG reads the section for every question.
- `version` must be the one read; otherwise `409 conflict` with the current `version`.
- A save that would delete weights is refused with `409 confirmation_required` and the `plan`; the same body with `confirm: plan.token` saves it and queues a retention job that deletes only that plan's versions (`job_id`). If anything changed in between, the token no longer matches and a new plan is returned the same way (ADR-0015 rule 7).
- An unknown lineage in `overrides` is `422 validation_error`.

### 3.12 Studies (M10, HPO-1.1 to HPO-1.5; [ADR-0018](decisions/ADR-0018-hpo-execution.md))

`POST /jobs` with `kind: hpo_study` starts one:

```json
{
  "kind": "hpo_study",
  "dataset_version": "ds_98c3fdfd7edc",
  "classical": {"model": {"kind": "sklearn", "estimator": "random_forest"}},
  "space": [
    {"path": "/classical/model/params/n_estimators", "type": "int", "low": 50, "high": 500, "step": 10},
    {"path": "/classical/model/params/max_features", "type": "categorical", "choices": ["sqrt", "log2", "1.0"]}
  ],
  "objective": "cv_accuracy", "n_trials": 50, "timeout_s": 600, "pruning": true, "cv_folds": 5, "seed": 0
}
```

- **The base** is `classical` for a classical model or `config` for a network, checked as a single run would be (`POST /jobs` with `kind: train`). **`space`** holds 1 to 20 markers `{path, type: int | float | log_float | categorical, low, high, step?, choices?}`; a path is a JSON pointer into the base (`/classical/model/params/<field>`, `/config/<training field>`, `/config/model/graph/nodes/<node id>/layer/<field>`). A marker outside its field's own range, on a field that cannot be tuned, tuned twice, or none of whose values could be valid with the fixed fields is a `validation_error` at `["space", i, "path"]` (HPO-1.1).
- **`objective`**: `cv_accuracy` (default) or `cv_macro_f1` for a classical classifier, `cv_r2` (default) or `cv_rmse` for a regressor; for a network, `val_accuracy` (default) or `val_loss` for a classifier, `val_rmse` (default) or `val_loss` for a regressor. The direction follows. Clustering and PCA are refused: they have no score to tune. `n_trials` 1–200 (20), `timeout_s` 60–86,400 (3,600, running time, pauses excluded), whichever comes first ends the study (HPO-1.2); `pruning` (true: the median pruner, HPO-1.3); `cv_folds` 2–10 (5); `seed`.
- **A classical study** is a job of kind `hpo_study` with one stage, `study`, on the `cpu` queue; its config and spec carry the `study_id`.
- **A network's study** has two stages: `study` on the `cpu` queue, then `test_eval` on the run's queue (`gpu`, or `cpu` for `device: cpu`). The `study` stage runs in short steps; after each it is `waiting` (a stage status) while the job stays `running`, and the trial it waits for is a job of kind `hpo_trial`, a `train` run whose spec carries `study_id`, `study_job` and `trial` (its number). A trial's job is listed and controlled like any other.
- **Pause, resume and cancel** are the study job's. On a network's study waiting for its trial, pause pauses the trial (a checkpoint first) and the study follows; a trial not yet started is withdrawn (`interrupted`). Resume resumes the trial. Cancel cancels the study at once and its trial at its next safe point, and keeps no trial's weights.

| Method and path | Purpose | Success |
|---|---|---|
| `GET /studies?limit=` | Studies, newest first | `200 {items}` |
| `GET /studies/{id}` | `{id, job_id, kind, dataset_version, objective, direction, limits, pruning, cv_folds, seed, space, base, state, ended_by, elapsed_s, trials: {started, complete, pruned, failed, running, interrupted}, best: {trial, value, params} \| null, importance, best_version_id, test_metrics, test_evaluated_at, created_at, finished_at}` | `200` |
| `GET /studies/{id}/trials` | `{items: [{number, state, params, value, step, prune_reason, code, intermediate: [[step, value]], duration_s, job_id, started_at, finished_at}]}`, oldest first | `200` |
| `GET /studies/{id}/best-config` | The base with the best trial's values set, for SCR-09 to prefill (`/runs/new?study=`, HPO-1.5); `404` before a trial completes | `200` |

- **States:** a study is `running`, then `closed` (no further trial; `ended_by` `n_trials` or `timeout`), then `completed` once its best configuration is registered (`best_version_id`) and tested once (`test_metrics`, HPO-1.4); or `cancelled`. For a network the registration happens when the study closes and the test in `test_eval`. A trial is `complete`, `pruned` (`prune_reason` `median` or `budget`, `step` the fold or epoch it stopped at), `failed` (`code` `invalid_combination` or `over_vram`, never trained; a trial job's error code, such as `gpu_oom`; `cancelled`; or `interrupted` by a pause or crash, which does not count against `n_trials`) or `running`.
- **`importance`** is `{method: "fanova", values: {path: share}}`, or `{reason}` when it cannot be computed (one field tuned, fewer than two complete trials, or every trial scoring the same).

### 3.11 Model builder (M9, BUILD-1, UI-2.3, DATA-5.5; [ADR-0017](decisions/ADR-0017-model-spec.md); M16, BUILD-2.1 to BUILD-2.10; [ADR-0029](decisions/ADR-0029-free-form-builder-and-templates.md))

| Method and path | Purpose | Success |
|---|---|---|
| `GET /model-specs/schema` | JSON Schemas for SCR-08's forms: v1 `layer` and `graph` plus M16 `v2` (112 active layer entries + 5 `later` display-only entries across 13 groups, port schemas, limits: 500 nodes, 1,000 edges, repeat ≤ 96, block depth ≤ 4) (UI-2.3, BUILD-2.6) | `200` |
| `POST /model-specs/validate` | Shapes, counts (`trainable_parameters`, `frozen_parameters`, `total_parameters`), memory estimate, every problem, and stateless one-click `fixes` for v2 graphs. Body `{graph, dataset_version?, optimizer?, batch_size?}` | `200 {dataset, report}` |
| `POST /model-specs/apply-fix` | Apply one typed fix action from `validate` to a v2 graph and return the updated graph (BUILD-2.8) | `200 {graph}` |
| `POST /model-specs/code` | Generate read-only PyTorch `nn.Module` source code from a canonical v1 or v2 spec; never executed (BUILD-2.10, NFR-8) | `200 {code, structure_hash}` |
| `POST /model-specs/import` | Validate and canonicalise an imported JSON model spec (v1 or v2) without executing code; rejects invalid or unsafe payloads (BUILD-2.10, NFR-8) | `200 {graph, structure_hash}` |
| `GET /model-specs/templates` | List all 10 architecture templates (`transformer_decoder`, `transformer_encoder`, `encoder_decoder`, `moe_transformer`, `vit`, `cnn`, `unet`, `dit`, `gan`, `multimodal`) with their parameter schemas, toggles, and 12 known-model presets (BUILD-2.1) | `200 {items}` |
| `POST /model-specs/templates/{id}/build` | Build a v2 `GraphSpec`, structured diagram (columns, repeats ×N, cross-links, shapes, per-block counts), and validation report from one template's parameters and toggles; cross-field problems are `422` naming the field (BUILD-2.1–2.3) | `200 {spec, diagram, report}` |
| `GET`, `POST /model-blocks` | List reusable blocks (`model_blocks`); create a new block (`409 conflict` on duplicate name) (BUILD-2.7) | `200`, `201` |
| `GET`, `PUT`, `DELETE /model-blocks/{id}` | Read (with templates/specs using it); update; delete (`?detach=true` inlines copies into referencing templates first) (BUILD-2.7) | `200`, `200`, `204` |
| `GET /dataset-types` | Each type's `{name, title, input_kind, families, default_metrics, trainable, note, source, stages}` (DATA-5.5). M11b, for the Start pipeline drawer (SCREENS.md open point 7b): `source`, one line on what the type's folder holds, and `stages: [{name, optional}]`, the type's pipeline in the order `POST /jobs` runs it (`transform` optional) | `200` list |
| `GET /model-templates?dataset_type=` | Built-in templates first, then saved ones, by name | `200` list |
| `POST /model-templates` | Save a spec. Body `{name, description?, dataset_type, spec}`; a taken name is `409 conflict` | `201` template |
| `GET`, `PUT`, `DELETE /model-templates/{id}` | Read; change `name`, `description` or `spec`; delete. A built-in template is `409 conflict` for `PUT` and `DELETE` | `200`, `200`, `204` |

- **A v2 graph (M16)** uses `spec_version: 2` beside v1 (v1 is untouched). It adds named `inputs` and `outputs` (each output with `loss`, `target`, `weight`, `metric`), named ports on `edges`, reusable or inline `blocks` (`block_id`, `repeat`, `share_weights`), node advanced fields (`init`, `freeze`, `share_weights_with`, `precision`), and optional `template` origin metadata. `POST /jobs` and export always snapshot referenced `model_blocks` into `spec.blocks` and strip `block_id` (`INV-01`). Designs above 100 M trainable parameters or the card's VRAM cap validate and save for inspection but are refused at `POST /jobs` naming the field (`BUILD-2.4`); frozen allow-list parts (`sd15_vae`, `clip_b32_text`, `clip_b32_image`) are counted apart in `frozen_parameters` and refused at train time if not pulled locally. Multi-output training optimises `sum(w_i * L_i) + aux_loss` and emits `loss_<name>` / `val_loss_<name>` alongside total loss (`BUILD-2.9`).

- **A graph** is `{spec_version: 1, label, nodes: [{id, layer: {type, ...}}], edges: [[from, to]]}`, between the fixed nodes `input` and `output` (ADR-0017 rule 1). Layer types and fields are in the schema; a field out of range, an unknown type or an unknown field is `422 validation_error` with `errors[].loc` naming it (BUILD-1.2).
- **`dataset`** is the version's two locked ends: `{version_id, dataset_type, input: {kind, dims, vocab}, input_text, output_size, classes, families, trainable, problem}`. When the version cannot feed the builder (not a split, or a type not trained until M10), `problem` says why in words and `report` is null.
- **`report`** is `{valid, input, output_size, nodes: [{id, type, inputs, shape, shape_text, parameters}], head: {in_features, out_features, parameters}, total_parameters, family, memory: {optimizer, weights_bytes, gradients_bytes, optimizer_bytes, total_bytes, activation_bytes_per_sample}, problems: [{node_id, code, message}], structure_hash}`. A spec with problems is still `200`; `valid` is false and `total_parameters`, `memory` and `structure_hash` are null. Nodes are in canonical order (topological, ties by ID); a node whose shape could not be worked out has `shape: null`.
- **Problem codes:** `shape_mismatch`, `rank_mismatch`, `below_one_pixel`, `invalid_padding`, `heads_do_not_divide`, `odd_model_dim`, `sequence_too_long`, `dropout_needs_layers`, `tokens_need_embedding`, `invalid_padding_idx`, `merge_needs_two`, `merge_shape_mismatch`, `too_many_inputs`, `output_not_vector`, `output_inputs`, `cycle`, `unreachable`, `dangling`, `duplicate_id`, `unknown_node`, `edge_direction`, `duplicate_edge`, `incompatible_family`.
- **A template** is `{id, name, description, dataset_type, builtin, spec, structure_hash, created_at, updated_at}`; `spec` is stored in canonical form, so it reloads identically however it was listed (BUILD-1.7).
- **Training a graph:** `POST /jobs` with `config.model` = `{name: "graph", graph}`. A graph with problems is `422 validation_error`, each problem an error with `loc` `["config", "model", "graph", node_id?]` and its `code`. The lineage is named after the graph's `label` and keyed without it (ADR-0017 rule 1).

### 3.7 Configuration

| Method and path | Purpose | Success |
|---|---|---|
| `GET /config/schemas` | Names of the config models | `200` list |
| `GET /config/schemas/{name}` | JSON Schema for one config model, for generated forms. `lora` is the image LoRA request's `LoraConfig` (SCR-09's form, M14), not the stage's resolved config | `200` JSON Schema |
| `GET /config/defaults` | Current defaults | `200` |

Built in M6 (2026-11-16) for the Start pipeline drawer. The names are the stage names, in pipeline order: `GET /config/schemas` gives `{items: [{name, queue, title}]}`, `title` being the config model's class. `GET /config/defaults` gives `{stage: config}`, each as a pipeline with no overrides would resolve it. With `?dataset_type=` (M12), that type's own defaults are applied too, as its pipeline resolves them (a text corpus's `clean_text.max_chars` of 1,000,000). An unknown name is `404 not_found`.

### 3.13 System monitor (M11, SCR-13; MON-2.6, MON-2.7, MON-3.2, MON-3.3, MON-4.4, MON-4.5; [ADR-0020](decisions/ADR-0020-alerts-and-diagnostics.md) rule 13)

| Method and path | Purpose | Success |
|---|---|---|
| `GET /telemetry?from=&to=&max_points=` | The machine over a range (default the last hour): at most `max_points` time buckets (10–2000, default 600), each the mean of its samples, with `minute_average` true for points from the one-minute table (NFR-12); and the jobs that ran in the range with their stages | `200 {from, to, bucket_s, points, jobs}` |
| `GET /system/alerts?from=&to=&job_id=&limit=` | Alerts fired in the range, newest first: `{code, firing, fired, cleared, actions, lasted_s}`, `actions` being the events whose `caused_by` is the alert; with the `thresholds` in force | `200 {items, thresholds}` |
| `GET /system/diagnostics?from=&to=&limit=` | `live`: every running stage's expected resource (MON-3's table), what was observed over the last 30 s (GPU %, the job's CPU in cores against its capacity, disk reads) and the diagnosis the watchdog would give; `items`: past diagnoses with their clearing and duration | `200 {live, logical_cpus, items}` |
| `GET /system/models?from=&to=&limit=` | Model loads and unloads, newest first (MON-3.3) | `200` list of Event |
| `GET /system/history?stage=&queue=&group=&n=&reused=` | The last `n` (1–100, default 20) completed runs of one stage in one group of like runs, newest first (MON-4.5, SCR-13 History): rate in the stage's own unit (`rate_unit`; training samples/s from its moving average times the batch, `label` captions computed per second of running, `ingest` files/s, `clean` and `preprocess` images/s, none for other stages), time (`time_unit` `s/epoch` for training: running time across attempts ÷ epochs; else `s`), the MON-2.5 peaks, attempts and `notes` (`paused`, `resumed`, `fine_tune`, `pruned`, `reused_work`, `peaks_missing`). `stages` lists every stage and queue with completed runs, newest first; `groups` the stage's groups (training: model structure without labels, dataset and batch; `label`: captioner and batch; others one group). Without `stage`, the most recent; without `group`, the latest run's; `group=all` for every group. Stages reused from the cache are left out unless `reused=true` | `200 {stages, stage, queue, rate_unit, time_unit, groups, group, n, runs}`; `404 not_found` for an unknown stage or group |
| `GET /system/compare?a=&b=&align=time\|epoch&max_points=` | Two jobs' machine and process series on one axis: seconds spent running (pauses and queueing removed), or the epoch reached for two training runs over the epochs both ran; each side's means and peaks. `epoch_unavailable` says why epoch alignment cannot be used | `200 {align, common_epochs, epoch_unavailable, a, b}`; `422 validation_error` for `align=epoch` when it cannot be used; `404 not_found` for an unknown job |

Built in M11 (2026-11-22). A range whose `from` is not before `to` is `422 validation_error`. New alerts, diagnoses and loads are ordinary events on the global stream (§4). Every Event gains `caused_by` (DATA_MODEL.md §4.6), and process samples gain `cpu_cores`. The settings gain a `monitoring` section (§3.10).

### 3.14 Chat (M12, LLM-1.1, LLM-2.1, LLM-2.3, LLM-2.4, NFR-6; SCR-12; [ADR-0021](decisions/ADR-0021-llm-serving.md), [ADR-0022](decisions/ADR-0022-corpora-and-retrieval.md))

| Method and path | Purpose | Success |
|---|---|---|
| `POST /chat` | Ask: the answer streams as server-sent events. Body `{session_id?, mode: "auto" \| "llm" \| "rag" \| "images" \| "generate", message, index_version_id?, labelled_version_id?, model?, image_b64?, generate?}`; `auto` (M13, LLM-3.1) lets the router pick, with the latest index and labelled version when none is named; `image_b64`, in `auto` only, is a JPEG, PNG or WebP file of at most 8 MB and 16 megapixels, not stored (the message keeps a thumbnail); `model` (M12c, UI-1.1) is the LLM that answers *LLM* and *RAG*, by catalog name, one of `llms` below (`422` on `model` otherwise); left out, the default. A version that was deleted is `404 not_found` before anything is stored | `200 text/event-stream` |
| `GET /translate/languages` | M15 part 1b (TRANS-1.1, UI-1.1; ADR-0028 Addendum B; SCREENS.md v10's menus): `{languages: [{code, name, nllb, script, rtl, measured}] (NLLB-200's 202, A to Z by English name), fast: [{source, target, model, score}] (*Fast*'s ten directions, the score the model card's Tatoeba BLEU or this app's own), script_defaults: {script: code}, script_names: {script: name}}`. `measured` is true for en, hi and kn (OC-24); the rest are offered, not measured. Fixed by the code: no model is loaded | `200` TranslateLanguages |
| `GET /chat/sources` | What *RAG* and *Images* can ask: `{indexes: [{version_id, dataset, chunks, chunk_tokens, created_at}], images: [{version_id, dataset, stage, images, created_at}], llms: [{name, display, revision, bytes, default}]}`; image versions with no accepted image left out; `llms` the pulled allow-list models of role `llm` (M12c) | `200` |
| `GET /chat/sessions` | Conversations, newest first: `{items: [{id, title, mode, created_at, updated_at}], next_cursor}` | `200` |
| `GET /chat/sessions/{session_id}` | One conversation with its messages, each `{id, role, mode, content, citations, details, request, created_at}`; `request` is the answer's timings (route, model, revision, device, index version, cold start, load, first token, total, tokens, tokens/s, status, error code) | `200` |
| `DELETE /chat/sessions/{session_id}` | Delete a conversation and its messages; its requests' timings stay (NFR-6) | `204` |
| `POST /chat/sessions/delete` | Delete several (M12c, LLM-1.2): body `{ids?, updated_from?, updated_to?}`, by ID, or every conversation last active in `[updated_from, updated_to)` (a period's group; both ends needed), or both. Messages go, timings stay. `{deleted, ids}` | `200` |

- **The stream.** `api` forwards to `inference`'s `/chat` and relays it. Events, in order: `session` (`{session_id, message_id}`, the conversation created or continued), `meta` (route, model, revision, device, cold start and load time; for RAG the index), `token` (`{text}`, repeated), then `citations` for RAG (`{citations, sources, removed, uncited, abstained, nearest, threshold}`) or `images` for image search (`{images: [{row_key, sha256, derived_sha256, similarity}], searched, version_id}`), and `done` (first token, total, prompt and output tokens, tokens/s). A refusal or failure after the stream began is an `error` event carrying the problem; it is stored as `refused` or `failed`.
- **Modes.** *LLM* sends the conversation's earlier *LLM* turns, up to about 4,000 characters; *RAG* and *Images* send the message only. *RAG* needs `index_version_id` and *Images* `labelled_version_id` (`422 validation_error` otherwise).
- **Stop.** Closing the stream stops the answer: `inference` closes Ollama's stream and frees the LLM at once, and `api` stores the partial answer as `stopped`, timed with its own clock.
- ***Auto*'s events** (M13, ADR-0025): after `session`, `route` (`{route, by, score, runner_up, runner_up_score, choose_ms}`, `by` being `rule`, `classifier` or `unavailable`), then `fallback` (`{from, to, code, detail}`) when the route failed before its first event and another answered, then the answering route's own events. RAG's passages without an answer are a `citations` event with `unanswered: {code, detail}`. The assistant (LLM-4.1) streams a `tool` event per look-up (`{name, arguments, columns, rows, note, found, ms}`; `columns` is the order of the rows' keys, which a stored row does not keep), then its answer as one `token`, then `checked` (`{unverified, look_ups}`): the numbers and IDs of the answer that are in no look-up. A refusal after `route` is an `error` event. Timings count from the request, so choosing is in them.
- **Refusals** before any token: `gpu_busy` (a job holds the GPU, named), `llm_busy` (four answers already wait), `llm_unavailable`, `vram_insufficient`; for *Images*, `no_image_embeddings`.
- ***Generate*** (M14, IMG-1.1, ADR-0026 rules 28–31): the message is the prompt (at most 1,000 characters, `422` at `["body", "message"]` otherwise) and `generate` holds *Settings…*: `{negative_prompt?, seed?, images? (1–4), steps? (10–50), guidance? (1–15), adapter_version_id?}`. `inference` is not called: `api` makes the `generate` job as `POST /generations` does and follows it. Events: `session`, `meta` (`{route: "image_gen", model, revision, device, cold_start, generation_id, job_id, images}`), `progress` (`{step, total, images, activity}`, from the job's stage), `generated` (`{generation_id, images: [{n, seed, url}], steps, guidance, scheduler, negative_prompt, adapter, seconds, peak_vram_reserved_mb}`, kept as the answer's `details.generation`), `done` (`{total_ms, load_ms, seconds, peak_vram_reserved_mb}`); or `error`: `gpu_busy`, `model_not_pulled` or `validation_error` before the job exists, the job's own error if it fails, `cancelled` or `paused` if it was stopped elsewhere. Closing the stream cancels the job. The answer is stored with `details.generation`; its request has kind `generate`, route `image_gen`.
- ***Auto* hands image requests to *Generate*** (rule 29): `inference`'s `image_gen` route answers with `handoff` (`{to: "generate", prompt}`), and `api` continues as *Generate* does with the request's `generate` settings or the defaults. When `images` and `image_gen` are each other's runner-up, an `alternative` event (`{mode: "generate"}` or `{mode: "images"}`) follows `route` (rule 30), stored as `details.alternative`.
- ***Auto* translates** (M15, ADR-0025 Addendum A, ADR-0028 Addendum A6): `inference`'s `translator` route reads what to translate (quoted text, the text after a colon, "translate X into Hindi", "how do you say X in Kannada", or a request not in English with the instruction taken out) and into which language (one named, in English or in its own name; else English for a text not in English). It then answers with *Fast*'s events, whose `meta` and `answer` carry `how` ("English → Hindi, found from the script; translated the quoted text, into Hindi, as you asked"); or, for Hindi↔Kannada, `handoff` (`{to: "translate", text, source, target, how}`), after which `api` continues as *Better* does; or it asks back: `asked` (`{question, text, target}`, kept as `details.asked`), the question as a `token`, then `done`. When `translator` and `llm` are each other's runner-up, `alternative` is `{mode: "llm"}` or `{mode: "translate"}`. A service started without the handler still answers `route_unavailable`.
- ***Caption*** (M15, ADR-0028 rule 34): `image_b64` is required (`422` at `["body", "image_b64"]` otherwise; an image in any mode other than *Auto* and *Caption* is refused there too). `inference` is sent `{mode: "caption", image_b64}` alone: the message is a note kept with the question, not sent. The answer is Florence-2's caption as it comes (*Auto*'s captioner events: `meta` with route `captioner`, one `token`, `done`), with no LLM rewrite; the question keeps the thumbnail as in *Auto*.
- ***Translate*** (M15, TRANS-1.1, UI-1.1; ADR-0028 rule 33, Addendum A1–A5): the message is the text, and `translate` holds the row under the box: `{target, source? (null: found from the script), engine?: fast|better (default fast), adapter_version_id?, sample?: {version_id, row_key}}`. `sample` (SCR-03's *Translate a sample*, SCREENS.md v9 §3f) names the parallel-text pair whose source is the message: `api` reads the pair's own translation from the version and sends a `sample` event (`{version_id, dataset, row_key, row, split, reference}`) right after `session`, stored as `details.sample`; a version that is not parallel text is `422` (`["body", "translate", "sample", "version_id"]`), a missing row `404 not_found`, both before anything is stored. Refused with `422` before anything is stored: no `translate` (`["body", "translate", "target"]`), `no_text`, `text_too_long` (over 2,000 characters), a target equal to the source (same `loc`), an adapter with `better` (`["body", "translate", "adapter_version_id"]`). **Fast** (MarianMT's ten directions: English with Hindi, Kannada, Malayalam, Tamil and Telugu, each way) is `inference`'s `/chat` in mode `translate` (`{question, target, source?, adapter_version_id?}`; a detected source is sent as null, so `inference` finds it again and says so). Events: `session`, `meta` (`{route: "translator", engine, model, revision, device, cold_start, load_ms, source, target, detected, adapter_version_id}`), `answer` (`{text, pairs: [{source, text}], engine, source, target, detected, model, revision, display, licence, adapter_version_id, sentences, stopped}`), `done` (`{total_ms, load_ms, translate_ms, sentences}`); `inference`'s refusals (`gpu_busy`, `pair_unsupported`) come as `error`. A direction *Fast* lacks (Hindi↔Kannada, or any language outside its six) is not sent: `error` `pair_unsupported` ("Fast does not translate Marathi." or "Fast translates to and from English only, not Tamil to Hindi."), then `alternative` `{mode: "translate", engine: "better"}`. **Better** (NLLB-200, any of its 202 languages to any other) is a `translate` job that `api` makes and follows: `session`, `meta` (as above with `engine: "better"`, `display`, `cold_start: true`, `job_id`), `progress` (`{step, total, activity}`: "Loading NLLB-200 distilled 600M (fp16)…", then "Sentence 3 of 5"), `answer`, `done` (`{total_ms, load_ms, seconds, sentences, peak_vram_reserved_mb}`); or `error`: `gpu_busy` (another GPU job holds or waits for the card; Better never queues behind one) or `model_not_pulled` before the job exists, the job's own error if it fails. Closing the stream cancels the job; the sentences it finished within 5 s are stored, marked `stopped`. The answer is stored with its text as `content` and the rest of `answer` as `details.translation`; its request has kind `translate`, route `translator`, the engine's model and revision.
- **Languages** (M15 part 1b, ADR-0028 Addendum B, OC-28): `target` and `source` are codes from `GET /translate/languages`: ISO 639-1 where the language has one and one script in NLLB (`en`, `hi`, `mr`, `ar` for Modern Standard Arabic), else NLLB's own (`ace_Arab`, `kas_Deva`, `zho_Hans`). A code NLLB does not know is `422 validation_error` (`["body", "translate", "target"]`), before anything is stored. A detected source is found from the script (rule B3): with *Fast*, among its six languages; with *Better*, among all, a shared script giving its default (Latin → `en`, Devanagari → `hi`, Arabic → `ar`, Cyrillic → `ru`, Han → `zho_Hans`). Sentences also end after `。 ？ ！ ؟ ۔ ። ॥` (rule B4). *Auto* still names English, Hindi and Kannada only.
- **Deleting a conversation** deletes its generations' rows and their image folders (rule 27).

### 3.15 Deleting data, and the downloaded models (M12c, DATA-3.6, RUN-1.11, REG-3.1, REG-1.5; SCR-02, SCR-07, SCR-11; [ADR-0024](decisions/ADR-0024-deleting-data.md))

| Method and path | Purpose | Success |
|---|---|---|
| `POST /purge/plan` | The dry run: what a deletion takes, what it keeps and why, and the space. Body `{datasets?, versions?, jobs?, job_range?: {created_from, created_to}, lineages?, model_versions?, pretrained?, generations?: {before?}, encode_caches?: "all" | "orphaned", bundles?: "all" | "imported"}`, at least one. The last three are M14's files (ADR-0026 rule 27, ADR-0027 rule 10): generated images (all, or made before a date; one a running job is making is kept), encode caches (all, or those whose split is gone) and bundle zips (all, or the imported; their remote runs stay; one being imported is kept). A purged split takes its encode caches and bundles with it in any case. The plan lists them as `generations` (`[{count, bytes, first, last}]`), `encode_caches` (`[{path, split_version_id, bytes, why}]`) and `bundles` (`[{id, state, bytes, created_at, why}]`), with their counts. Changes nothing | `200` the plan |
| `POST /purge/run` | Queue the `purge` job (CPU queue, one stage) for a plan. Body `{request, token}`: the same request and the plan's `token`. `409 plan_changed` with the new `plan` when what it would delete changed; `422 validation_error` when everything was refused | `202` the job |
| `GET /pretrained-models` | The allow-list's models, pulled or not (REG-1.5): `{items: [{name, display, role, uses, stops, repo_id, revision, licence, purpose, catalog_bytes, weights_bytes, files, pulled, pulled_at, disk_bytes, folder, pull_command, adapters}], disk_bytes}`; `adapters` lists the adapter versions trained on the model that still hold weights, `{version_id, lineage_id, lineage_name}` (REG-1.3, M14: SCR-11's "used by"). `pulled` means verified (the stamp file); `disk_bytes` over 0 with `pulled` false is a pull that stopped | `200` |
| `GET /pretrained-models/{name}/inspect` | M16 (REG-1.9, REG-1.10; [ADR-0030](decisions/ADR-0030-model-inspector.md)): pure-Python header-only inspection of a pulled model (safetensors, GGUF v2/v3, JSON configs, diffusers `model_index.json`): `{source, format, summary, components, diagram, tensors, template_mapping, warnings}`. Tied tensors are counted once; never loads weights into RAM | `200`; `404` if not pulled; `422` on refused/malformed file |
| `GET /inspect-files` | M16 (REG-1.9): list inspectable model files and folders under the read-only `./inspect` mount (`/inspect`), with size, format, and refusal flags (pickle/symlink) | `200 {root_shown, items}` |
| `GET /inspect-files/{path}/inspect` | M16 (REG-1.9, REG-1.10): inspect a model file or folder inside `/inspect` by relative path (or `?path=`). Refuses pickle/ZIP magic, symlink escapes (`path_outside_root`), oversize headers (>100 MiB safetensors / >10 MiB JSON), and malformed headers with `422` without reading further (NFR-8) | `200`; `404`; `422` |

- **The plan** is `{datasets, versions, jobs, lineages, model_versions, pretrained, blocked, counts, bytes_to_free, blob_bytes_estimate, sweep, token}`. Each version says `why` it goes: `selected`, `in <dataset>`, or `a later version of <id>`. Each `blocked` item is `{kind, id, label, reason, by}`, `by` the IDs that cause it (models, studies, jobs, a later version kept).
- **What goes with what.** A version takes its later versions. A dataset goes whole, or not at all. A lineage takes every version, the base included. A job's history is its row, stages, transitions, events, samples and folder; what it made stays, its link nulled. A downloaded model's files only, its catalog entry stays.
- **What is refused**: a version a model or study used (delete those first), or an unfinished job reads or writes, and every selected version above a refused one; unfinished jobs, and finished trials of a running study; a model version loaded for inference, a fine-tune's parent in another lineage, a lineage a run trains into, a base on its own; a downloaded model a running stage loads.
- **The run** deletes rows in one transaction, then files, then sweeps the blob store; it is reported in the job's events, one line per kind deleted, then `Freed N MB`, and its stage metrics (`datasets_deleted`, …, `bytes_freed`).

### 3.16 Generated images (M14, IMG-1.1; [ADR-0026](decisions/ADR-0026-image-generation-and-lora.md) rules 1–8, 26)

| Method and path | Purpose | Success |
|---|---|---|
| `POST /generations` | Queue one request's images: a `generate` job (one stage, GPU queue) and its `generations` row. Body `GenerateRequest`: `prompt` (1–1,000 characters), `negative_prompt` (up to 1,000), `seed` (0–2³¹−1; drawn and stored when left out), `images` (1–4, default 1), `steps` (10–50, default 25), `guidance` (1–15, default 7.5), `size` (512 only), `adapter_version_id?`, `session_id?`. Refused before anything is written: `409 model_not_pulled` without SD 1.5; `409 gpu_busy` naming the job when another job holds the lease or an active job has a GPU stage (a generation never queues behind one; the inference service's own hold does not count); `422 validation_error` at `loc: ["adapter_version_id"]` for an adapter that is not a trained, present adapter of this SD 1.5 revision; `404` for an unknown `session_id` | `202` `{generation, job}` |
| `GET /generations` | The latest, newest first; `?session_id=` one conversation's, `?limit=` (1–500, 50) | `200` `{items: [Generation]}` |
| `GET /generations/{id}` | One request, its job's state and its images once made | `200` Generation; `404` |
| `GET /generations/{id}/images/{n}` | Image `n` as a PNG, cached for good (its bytes never change) | `200` `image/png`; `404` before it exists or when its file is gone |

- **Generation:** `{id, job_id, job_state, session_id, prompt, negative_prompt, seed, images, steps, guidance, scheduler, size, base_model, adapter_version_id, adapter, files: [{n, seed, bytes, sha256, url}], seconds, load_s, peak_vram_reserved_mb, created_at}`. `scheduler` is `dpm_solver_pp`; `base_model` is `sd-1.5@<revision>`; image `n`'s `seed` is `seed + n` (rule 3); `adapter` is the adapter's lineage name, kept when its version is deleted.
- **The job** has kind `generate` and one stage, `generate`, whose config is the request resolved (the seed drawn, `generation_id`, `scheduler`, `base`). Its events: the load and unload of "SD 1.5 (fp16)" (MON-3.3), progress "2 images · step 18 of 25", then "Saved 2 image(s) in 13.4 s (load 10.1 s), VRAM peak 3.3 GB". Its metrics: `images`, `seconds`, `load_s`, `peak_vram_reserved_mb`, `peak_anon_mb`, `peak_rss_mb`. Cancelling stops between denoising steps; nothing is kept from a stopped batch.

### 3.17 Remote-offload bundles (M14, IMG-1.4; [ADR-0027](decisions/ADR-0027-remote-offload-bundles.md))

| Method and path | Purpose | Success |
|---|---|---|
| `POST /bundles` | Queue an `export` job: one stage, `bundle`, on the CPU queue. Body `{dataset_version, lora?}`, `lora` a `LoraConfig` (its seed drawn when left out). `422` for anything but a split of image-caption pairs (`loc: ["dataset_version"]`) or an invalid `lora` (`loc: ["lora", …]`); SD 1.5 need not be pulled here. The remote run's ID is the stage's `config.remote_run_id` | `202` Job |
| `GET /remote-runs` | Every exported bundle, newest first; `?state=exported` for those waiting for their result. Each has `importing` (`{job_id, source, dropped, step, total}` while its import job is queued or running; `source` is `upload` or `drop_folder`) and `refusal` (with `source` and `dropped` since M14b). `drop_folder` is where to save a result, as the owner sees it (`STRATAL_IMPORTS_DIR_SHOWN`, default `.\imports`) | `200` `{items: [RemoteRun], drop_folder}` |
| `GET /remote-runs/{id}` | One | `200` RemoteRun; `404` |
| `GET /bundles/{id}/download` | The zip, streamed, `application/zip`, named `<id>.zip` | `200`; `404` once the purge deleted it |
| `GET /bundles/{id}/colab.ipynb` | A Colab notebook for this bundle, made on request and scanned like a bundle (IMG-1.4.AC2, ADR-0027 Addendum A1): *Run all* checks the GPU, finds the zip in My Drive or asks for it, checks its SHA-256, sets aside Colab's old torchao, runs `run.py` and downloads `<id>-output.zip` | `200` `application/x-ipynb+json`, named `<id>-colab.ipynb`; `404` once the purge deleted the zip |
| `POST /bundles/{id}/import` | Upload the remote run's `output.zip` **as the request body** (`application/zip`, at most 200 MB; not multipart, ADR-0027 rule 11 as amended). It is streamed to `bundles/<id>-import.zip` and an `import` job queued: one stage, `lora_import`, on the GPU queue. `404` for an unknown run; `409` once it is imported; `422 bundle_invalid` (`unsafe_zip`) for an empty or oversized body. Every other check is the job's | `202` Job |

- **RemoteRun:** `{id, export_job_id, dataset_version_id, dataset, config, seed, base_model, bundle_bytes, bundle_sha256, downloadable, state, import_job_id, version_id, refusal, created_at, imported_at}`. `state` is `exported`, `imported` or `refused`; `downloadable` says the zip is still on disk.
- **The bundle** is `bundles/<id>.zip` on the data volume, stored (not compressed: its JPEGs are). It holds exactly ADR-0027 rule 2's paths: `manifest.json` (`bundle_id`, `format` 1, `split_version_id`, `dataset`, `rows` `{train, validation, upscaled}`, `config`, `seed`, `base` `{model, repo_id, revision, files: [{path, size, sha256, git_oid}]}`, `adapter` `{rank, alpha, target_modules, tensor_names}`, `stratal_commit`, `created_at`, `files: [{path, bytes, sha256}]`), `images/<n>.jpg` and `validation/<n>.jpg` (512 px centre squares, JPEG 92, no metadata, numbered from 1), `captions.jsonl`, `ATTRIBUTION.txt`, `requirements.txt`, `run.py`, `stratal_lora/` (`encode`, `lora_state`, `lora_train`, `lora_checkpoint`, `lora_plan`, copied unchanged), `README.md`. The stage scans the zip before offering it (rule 7); a finding fails the job. coco1k's bundle (788 + 64 images) is 72.6 MB, about 85 KB an image.
- **The job's events** (stage `bundle`): `images` (`step` of `total`), `zip`, `scan`, `done` (metrics `remote_run_id`, `bundle_bytes`, `train_rows`, `validation_rows`, `upscaled`, `files`).
- **`run.py`** (in the bundle): `python run.py`, `--resume` (continue from `work/checkpoints`), `--out`, `--work`, and `--tiny` (Stratal's test: a two-block random SD, no download). It writes `output/` (`adapter_model.safetensors`, `adapter_config.json`, `result.json`: `bundle_id`, `steps`, `history`, `base_val_loss`, `val_loss`, `gpu`, `seconds`, `versions`) and `output.zip` of those three.
- **The import job** (stage `lora_import`): rule 12's checks in order, each a `check` event (`metrics: {check, result: checking | passed | failed, index}`, `step` of 8); the first failure fails the job with `bundle_invalid` and records `refusal` and state `refused` on the remote run (a later upload may still succeed). Then the smoke image (`jobs/<job>/samples/smoke/0.png` with its `prompts.json`), the validation loss measured here (`validate`), and registration (`finish`, metrics `model_version_id`, `remote_run_id`, `val_loss`, `remote_val_loss`, `base_val_loss`, `gpu`): an `adapter` version in the split's "SD 1.5 · LoRA" lineage with `remote_run_id`, its folder `adapter_model.safetensors`, `adapter_config.json`, `run.json`; the remote run becomes `imported`. The upload is deleted either way. Its before/after report is queued after the job, as after a local run.

### 3.8 Host script

| Method and path | Purpose | Success |
|---|---|---|
| `GET /host/keep-awake` | Should Windows be kept awake right now? Polled by the host script | `200 {"keep_awake": true, "active_jobs": ["job_0142"]}` |
| `POST /host/power-events` | Report a suspend or resume. Body: `{type: "suspend" | "resume", at}` | `202` |

## 4. Live streams

Server-sent events (OC-2, accepted by the owner on 2026-11-14). Each message carries an `id` so a client that reconnects with `Last-Event-ID` receives what it missed, replayed from Postgres, before the stream switches to live. `?after=<event id>` does the same for clients that cannot set the header. A job stream opened without a cursor starts with the job's whole history and a `job` snapshot; the global stream starts at "now".

```text
id: 18342
event: event
data: {"id":18342,"ts":"2026-11-20T14:03:11.204Z","job_id":"job_0142","stage":"label","level":"INFO","step":42,"total":313,"message":"Captioning batch 42/313 · Florence-2-base · bs=16 · fp16","metrics":{"img_per_s":2.4,"batch_ms":6650}}

event: sample
data: {"ts":"2026-11-20T14:03:12Z","cpu_percent":38.0,"ram_used_mb":7372,"gpu_util_percent":94,"vram_used_mb":3994,"gpu_temp_c":71,"gpu_power_w":48,"torch_allocated_mb":3174,"torch_reserved_mb":3686}
```

| SSE event name | Payload | On which stream |
|---|---|---|
| `event` | An Event | job, global |
| `job` | A Job snapshot, sent whenever state or stage status changes | job, global |
| `sample` | One merged resource + process sample | job; global when idle |
| comment line `: ping` | Keep-alive every 15 seconds | both |

## 5. Internal contracts for owner-implemented logic

These are the seams between the agent's plumbing and the owner's core logic. Each is a plain function or small class with no dependency on Celery, Redis or FastAPI. Exact signatures are fixed when the stubs are written in each milestone, and this table is updated in the same change.

| Unit | Requirement | Contract in one line | Milestone |
|---|---|---|---|
| Version ID derivation | DATA-3.2 | Manifest rows + resolved config → content hash, config hash, version ID, per [DATA_MODEL.md §3](DATA_MODEL.md#3-identifiers) | M1 |
| Exact-duplicate grouping | DATA-2.1 | `group_exact_duplicates(items: Sequence[ExactItem]) -> list[DuplicateGroup]`: rows with content hashes → groups of identical files, one deterministic keeper each | M3; written by the agent at the owner's request (ADR-0012) |
| Perceptual hash and near-duplicate grouping | DATA-2.2 | `perceptual_hash(image, *, hash_size) -> str` (lowercase hex of the hash's bits); `group_near_duplicates(items: Sequence[HashedItem], *, max_distance) -> list[DuplicateGroup]` by Hamming distance, grouped transitively | M3; written by the agent at the owner's request (ADR-0012); threshold 8, chosen by the owner (OC-5) |
| Caption batching loop | LABEL-1.1, LABEL-1.2 | `caption_items(items: Sequence[CaptionItem], *, captioner, batch_size, open_image, commit, sink, checkpoint) -> CaptionReport`: uncached items → captions committed per batch, surviving `CudaOutOfMemory` by halving the batch | M4; written by the agent at the owner's request (ADR-0012) |
| VRAM manager | RUN-1.4, RUN-1.5 | `VramManager(gpu: GpuBackend, *, sink)`: `load(loader, *, name, estimate_mb)`, `unload() -> UnloadReport`; one model at a time, refuse what does not fit, prove allocated memory is back at baseline | M4; written by the agent at the owner's request (ADR-0012) |
| CLIP scoring | LABEL-1.3 | `clip_similarity(image_vectors, text_vectors) -> list[float]`: raw CLIP embeddings → one score per pair: plain cosine | M4; written by the agent at the owner's request (ADR-0012) |
| Filter rule | LABEL-1.4 | `filter_decisions(items: Sequence[ScoredItem], *, threshold) -> dict[row_key, reason]`: rows to mark `filtered` (`clip_below_threshold`, `missing_caption`) | M4; written by the agent at the owner's request (ADR-0012); threshold 0.2, chosen by the owner (OC-5) |
| Leakage grouping | DATA-4.2 | `group_for_split(items: Sequence[LeakageItem], *, max_distance) -> list[SplitGroup]` in `stratal.data.splitting`: accepted rows (`row_key`, `sha256`, `phash`, `dup_group_id`) → every row in exactly one group, joined transitively by a shared duplicate group or a pHash distance ≤ `max_distance`; `SplitGroup(anchor, members)`, anchor = smallest member `sha256` | M5; written by the agent at the owner's request, 2026-11-16 (ADR-0012) |
| Stratification | DATA-4.3 | `strata_for(items: Sequence[StratumItem], *, keys: Sequence[StratumKey]) -> dict[row_key, stratum]`: `clip_quartile` (`q1`–`q4`, interpolated boundaries, ties down), `orientation` of the upright image, `source_folder` (first `row_key` component, `.` at the root), joined by `\|` in key order; `all` without keys | M5; written by the agent at the owner's request, 2026-11-16 (ADR-0012) |
| Split assignment | DATA-4.1, 4.4, 4.5 | `assign_splits(groups: Sequence[GroupToAssign], *, proportions: Proportions, seed) -> dict[anchor, split]`: each `GroupToAssign(anchor, stratum, members: Member(row_key, previous))` carries its split where members agree, merges to the side with more members, and new groups fill each stratum's shortfall to within one group, per stratum and in total. The shell looks up `previous` and lists moved rows | M5; written by the agent at the owner's request, 2026-11-16 (ADR-0012) |
| Report statistics | EVAL-1.1 | In `stratal.eval.report_stats`: `rejection_counts(rows: Iterable[RowStatus]) -> RejectionCounts`, `filter_rate(counts) -> float \| None`, `score_distribution(scores, *, edges) -> ScoreDistribution` (type-7 quantiles, fixed bins), `wilson_interval(successes, trials, *, confidence=0.95) -> Interval`, `review_acceptance(items: Sequence[ReviewedItem], *, confidence) -> Acceptance` (overall and per split) | M5; written by the agent at the owner's request, 2026-11-16 (ADR-0012) |
| Training state close | RUN-1.4 (v2) | `TrainingState(model, optimizer, *, info).close()` in `stratal.train.memory`: gradients set to `None`, optimizer state emptied, own references dropped, harmless twice; after it the v1 `VramManager.unload` finds allocated memory back at baseline | M8; stub, strict expected-failure tests and `FakeTrainingState` delivered 2026-11-17 |
| Training out-of-memory | RUN-1.5 | `suggest_batch_size(*, failed_batch, fixed_mb, per_sample_mb, cap_mb) -> int \| None` (largest power of two below the failed batch that fits 90 % of the cap) and `training_oom_error(*, failed_batch, suggested, peak_mb, cap_mb) -> GpuOom` ("reduce batch size from 32 → 16") | M8; stubs, tests and fakes delivered 2026-11-17 |
| From-scratch layers | BUILD-1.8 | `MultiHeadSelfAttention`, `PositionalEncoding`, `ScratchLSTMCell` in `stratal.build.scratch`, with PyTorch's parameter layout; each matches PyTorch's own layer within 1e-5 (attention) or 1e-6 | M9; written by the agent at the owner's request, 2026-11-19 (ADR-0012) |
| Task metrics | EVAL-1.2 | In `stratal.eval.task_metrics`: `classification`, `regression`, `clustering`, `perplexity`, `translation` (BLEU, chrF), `cider_d`, `mean_clip_score`; pure functions; `metric_set(task)` names each task's metrics | M10; stubs and tests delivered 2026-11-17 (M8); written 2026-11-19 by the agent at the owner's request (ADR-0012), on scikit-learn's metrics and sacreBLEU (K2), CIDEr-D, perplexity and the mean CLIP score in house. The libraries load inside the functions, so `api` imports the module for `metric_set` without them |
| Semantic-duplicate clustering | DATA-2.3, DATA-4.8 (P2) | CLIP image vectors → clusters in the label stage, joined by the split ([ADR-0013](decisions/ADR-0013-semantic-duplicates.md)) | M11 |
| Modern architecture layers | BUILD-2.6 | `RMSNorm`, `RoPE`, `GroupedQueryAttention`, `SwiGLU`, `AdaLNZero`, `TopKRouter` + `MoEFFN` (with load-balancing aux loss), `WindowAttention`, `LinearAttention`, `ALiBi` in `stratal.build.scratch_v2` (PyTorch images only) | M16; written by the agent at the owner's request, 2026-12-26 (ADR-0012) |
| Adapter memory estimation | RUN-1.12.AC2, REG-1.6 | `estimate_adapter_memory(...)` in `stratal.pretrained.memory_estimate`: pure-Python VRAM & trainable-parameter estimator + concrete NFR-1 refusal suggestions (`vram_mb <= 5100`) | M20; written by the agent at the owner's request, 2026-12-30 (ADR-0012) |
| Adapter attachment & base invariance | RUN-1.12, RUN-1.13 | `attach_pretrained_adapter`, `attach_builder_lora`, `fingerprint_base_weights`, `verify_base_weights_unchanged` in `stratal.train.adapter_core` (PyTorch images only) | M20; written by the agent at the owner's request, 2026-12-30 (ADR-0012) |
| Base-vs-adapter paired metrics | EVAL-1.5 | `compare_classification`, `compare_regression`, `compare_token_losses` in `stratal.eval.adapter_eval`: paired delta, seeded 95 % bootstrap CI, better/same/worse counts (pure Python/NumPy) | M20; written by the agent at the owner's request, 2026-12-30 (ADR-0012) |

What the plumbing gives each unit: a `JobContext` (emit an event, report progress, ask whether to stop), the derivation cache (`get_many`, `put_many`), `load_version` (stream manifest batches), the blob store (open a file by hash), and a model handle from the VRAM manager.

## 6. Command line

The CLI calls the same domain functions as the workers. It prints its result as JSON on standard output and logs to standard error. Exit code 0 means success, 1 a typed error (printed as `{"error": {code, detail, suggested_action}}`), 2 an owner unit that is not implemented yet.

| Command | Does | Since |
|---|---|---|
| `python -m stratal.cli ingest --dataset NAME --source PATH [--min-size N] [--label-from folder]` | Ingests a folder as a raw version and registers it; `--label-from folder` records each image's class from its first folder (M8, DATA-5.2) | M1 |
| `python -m stratal.cli versions --dataset NAME` | Lists a dataset's versions, newest first | M1 |
| `python -m stratal.cli lineage VERSION_ID` | Shows a version's ancestry back to raw | M1 |

| `python -m stratal.cli models list` | Lists the allowed models and whether each is pulled | M4 |
| `python -m stratal.cli models pull NAME... \| --all` | Downloads and verifies allowed models; the only hub access (NFR-8) | M4 |
| `python -m stratal.cli models propose REPO [--revision SHA] [--role ROLE] [--name SLUG] [--approve]` | Fetches Hub metadata only (never weights), verifies safetensors/remote-code/VRAM rules (`REG-1.6`), and optionally registers into `external_models` | M20 |
| `python -m stratal.cli models import-local PATH [--name SLUG] [--role ROLE] [--licence TEXT] [--approve]` | Scans a local PC model folder (safetensors/GGUF headers only, zero pickle/remote code), streams safe files into `/data/models/`, and registers into `external_models` (`REG-1.6`) | M20 |
| `python -m stratal.cli registry backfill [--dry-run]` | Registers training runs that finished before the registry: rebuilds a missing base from the run's seed, moves `jobs/<id>/weights/` into `registry/`, and gives a run a parent only if its initial weights equal the base. Needs PyTorch: run it in `worker-cpu` | M8 |

Still planned for phase 1: run a pipeline.

### Internal interfaces added in M1

| Interface | Where | Shape |
|---|---|---|
| `VersionDeriver` (owner implements `derive_version_identity`) | `stratal.data.versioning` | `(rows: Iterator[Row], config: Mapping) -> VersionIdentity(content_hash, config_hash, version_id)` |
| `EventSink` | `stratal.mon.sink` | `emit(*, stage, message, level, substage, step, total, metrics)` |
| `BlobStore` | `stratal.storage.blobs` | `put_file(path) -> StoredBlob(sha256, size_bytes, created)`, `path_for`, `exists` |
| Manifest I/O | `stratal.storage.manifest` | `write_manifest(path, rows, metadata=)`, `iter_rows(path)`, `read_metadata(path)` |
| Commit step | `stratal.data.commit` | `commit_version(...) -> VersionRecord` |
| Version registry | `stratal.data.registry` | `ensure_dataset`, `register_version`, `lineage`, `list_versions` |

### Internal interfaces added in M2

| Interface | Where | Shape |
|---|---|---|
| `Event` | `stratal.mon.events` | The validated event model; a WARN or ERROR without `reason` and `suggested_action` cannot be constructed (MON-1.3). `oom_event(...)` builds the out-of-memory event with a smaller batch size |
| `EventSink.emit` | `stratal.mon.sink` | Gained optional `reason` and `suggested_action` |
| `JobContext` | `stratal.runtime.context` | An `EventSink` plus `should_stop()`, `raise_if_cancelled()`, `set_version(version_id)` and `event(type, message, ...)` |
| Stage registry | `stratal.runtime.stages` | `register(StageDef(name, queue, config_model, run))`; `run(StageRun) -> StageResult(output_version_id, cache_hit, metrics)` |
| State machine | `stratal.runtime.states` | `transition(session, job, to_state, reason=, actor=)`; `TRANSITIONS` |
| Supervisor | `stratal.runtime.supervisor` | `run_stage(job_id, idx, enqueue=) -> "completed" \| "failed" \| "cancelled" \| "not_claimed" \| "superseded"` |
| Child | `python -m stratal.runtime.child --job --stage --attempt` | Exit code 0 completed, 1 failed (error written to `job_stages.error`), 3 stopped on request |
| `Bus` | `stratal.core.bus` | Every Redis operation: stream, pub/sub, control flags, active-job registry |
| `EtaEstimator` | `stratal.mon.eta` | `update(monotonic_seconds, step, total) -> Estimate(throughput, eta_seconds) \| None` |
| Monitor | `python -m stratal.mon` | Collector, sampler and watchdog threads |
| Host script | `host\stratal-host.ps1` | Polls `/host/keep-awake` and lists the project's `docker compose run` containers (ADR-0008 rule 9); reports suspend and resume |

### Internal interfaces added in M4

| Interface | Where | Shape |
|---|---|---|
| Model protocols | `stratal.label.models` | `Captioner.caption(images) -> list[str]`, `ClipEncoder.encode_images/encode_texts -> list[Vector]`, `GpuBackend` (allocated, reserved, free, total MB; `synchronize`, `empty_cache`); adapters raise `CudaOutOfMemory(batch_size, detail)` |
| Model adapters | `stratal.label.hf` (GPU image only) | `load_captioner(name, models_dir, *, dtype, task, max_new_tokens, num_beams)`, `load_clip(name, models_dir, *, dtype)`, `TorchGpu`, `set_vram_cap(fraction)`, `library_versions()` |
| Label stage | `stratal.label.stage` | `run_label(*, parent_manifest, parent_version_id, data_dir, config: LabelConfig, derive, sink, cache, models: LabelModels, units: LabelUnits = OWNER_UNITS, lease, checkpoint) -> LabelResult` |
| Filter stage | `stratal.label.filter_stage` | `run_filter(*, parent_manifest, parent_version_id, data_dir, config: FilterConfig, derive, sink, rule = filter_decisions) -> FilterResult`; since M5 it also validates the image–caption schema (DATA-5.1), rejecting rows without a caption or file, and sets `dtype` and `counts.validation`. `VersionRecord` gained `dtype`, registered by `register_version`; `run_split` gained `dtype` (the parent's) |
| GPU lease | `stratal.runtime.gpu_lease` | `with gpu_lease(engine, *, holder, wait_s=0)`: raises `GpuBusy` naming the holder; `current_holder(engine)` |
| Pretrained models | `stratal.pretrained` | `catalog.get_model(name)`, `catalog.local_path(models_dir, name)`, `pull.pull(model, models_dir)` |

### Internal interfaces added in M3

| Interface | Where | Shape |
|---|---|---|
| Dedupe units (DATA-2.1, DATA-2.2) | `stratal.data.dedupe` | `ExactItem(row_key, sha256)`, `HashedItem(row_key, phash, width, height, size_bytes)`, `DuplicateGroup(keeper, members)`, the three functions above, and `ALGORITHM_VERSION` |
| Clean stage | `stratal.data.clean` | `run_clean(*, parent_manifest, parent_version_id, data_dir, config: CleanConfig, derive, sink, cache, units: DedupeUnits = OWNER_UNITS, checkpoint) -> CleanResult(record, metrics, seconds)`; raises `ContractBroken` when an owner unit breaks its contract |
| Preprocess stage | `stratal.data.preprocess` | `run_preprocess(*, parent_manifest, parent_version_id, data_dir, config: PreprocessConfig, derive, sink, cache, checkpoint) -> PreprocessResult`; `transform(path, config) -> (jpeg_bytes, width, height)`; `target_size(w, h, max_side)` |
| Derivation cache | `stratal.storage.derivations` | `DerivationCache` protocol: `get_many(kind, params_hash, input_hashes) -> {input_hash: value}`, `put_many(kind, params_hash, {input_hash: value})`; `PgDerivationCache(engine, job_id=)`, `MemoryDerivationCache()`, `params_hash(params)` |
| Blob store | `stratal.storage.blobs` | gained `put_bytes(data) -> StoredBlob` |
| Version loading | `stratal.data.registry` | `manifest_for(session, data_dir, version_id) -> (DatasetVersion, Path)`, checked against the registration (`VersionDataMissing`); `load_version(...) -> Iterator[Row]`; `find_memoized(session, data_dir, *, stage, parent_version_id, config, derive)` |
| Derived-stage frame | `stratal.runtime.stages` | `run_derived_stage(run, *, stage, config_model, body)`: resolve the input by ID, reuse a memoized version, otherwise run `body` and register; `make_clean_runner(units)` |
| Job creation | `stratal.runtime.jobs` | `create_job_from_plan(..., input_version_id=None)` |
| Test helpers | `stratal.testing` | `fakes`: `no_exact_duplicates`, `fake_perceptual_hash`, `no_near_duplicates`, `ScriptedGroups`; `fake_clean` (registers clean with fakes when named in `STRATAL_EXTRA_STAGES`); `stagekit` (stages as library calls); `synthetic` gained `exif_rotated` and `odd_modes` |

### Internal interfaces added in M5

| Interface | Where | Shape |
|---|---|---|
| Split units (DATA-4.1 to 4.5) | `stratal.data.splitting` | `LeakageItem`, `SplitGroup`, `StratumItem`, `StratumKey`, `Member`, `GroupToAssign`, `Proportions`, `SPLITS`, the three functions in §5, `targets(rows, proportions)` and `ALGORITHM_VERSION` |
| Split stage | `stratal.data.split_stage` | `run_split(*, parent_manifest, parent_version_id, data_dir, config: SplitConfig, derive, sink, previous: PreviousSplit \| None, units: SplitUnits = OWNER_UNITS, checkpoint) -> SplitResult(record, report, metrics, seconds)`; raises `ContractBroken` when a unit breaks its contract; `leakage_check(rows, *, max_distance)` |
| Split config | `stratal.data.split_stage.SplitConfig` | `train`, `val`, `test` (0.8 / 0.1 / 0.1, finite, not negative, summing to 1), `seed` (0), `leakage_distance` (12), `stratum_keys` (all three), `continues_version_id` (set by the stage; a different value from the user fails the stage), `algorithm_version`. Set per job as `stages.split` |
| Previous split | `stratal.data.registry` | `find_previous_split(session, *, dataset_id, parent_version_id, config) -> DatasetVersion \| None`: the dataset's newest split with the same proportions and seed, not made from the same parent |
| Split runner | `stratal.runtime.stages` | `make_split_runner(units)`: looks up the previous split, writes it into the config, then the derived-stage frame |
| Report statistics (EVAL-1.1) | `stratal.eval.report_stats` | `RowStatus`, `RejectionCounts`, `ScoreDistribution`, `Interval`, `ReviewedItem`, `AcceptanceRate`, `Acceptance`, `QUANTILES` and the five functions in §5 |
| Test helpers | `stratal.testing` | `fakes`: `singleton_split_groups`, `one_stratum`, `hashed_splits`, `lumped_rejection_counts`, `no_filter_rate`, `crude_score_distribution`, `vacuous_interval`, `overall_only_acceptance`; `fake_split` (registers split with fakes); `stagekit.split(data_dir, parent, units, *, config, previous, sink)` |

### Internal interfaces added in M8

| Interface | Where | Shape |
|---|---|---|
| Training config (RUN-1.1) | `stratal.train.config` | `ModelSpec(name: "mlp", "small_cnn" or "graph", graph?)` (since M9; `display`, `identity()`), `TrainConfig` (fields in §3.3), `TrainRequest(kind, dataset_version, config)`; torch-free |
| Reference models | `stratal.train.reference` | `build_model(spec, input_shape: (C, H, W), num_classes) -> nn.Module`, `parameter_count(model)` (PyTorch images only) |
| Image loader | `stratal.train.data` | `split_items(rows, blobs) -> SplitItems(classes, by_split)`, `LabelledImages(items)`, `EpochOrder(size, *, seed, epoch, start=0)`, `to_tensor(image)` |
| Checkpoints (RUN-1.3) | `stratal.train.checkpoint` | `Position(epoch, batches_done, global_step)`, `Checkpoint(position, config_hash, history)`, `save(folder, *, model, optimizer, scheduler, checkpoint)`, `latest(folder)`, `load(path) -> Loaded`, `restore(loaded, *, model, optimizer, scheduler)`, `remove_all(folder) -> bytes freed`, `checkpoint_dir(data_dir, job_id)` |
| Train stage | `stratal.train.stage` | `run_train(run: StageRun, units: TrainUnits = OWNER_UNITS) -> StageResult`; `TrainUnits(state, suggest, oom_error)` are the RUN-1.4 and RUN-1.5 units (owner units, written by the agent at the owner's request, ADR-0012) |
| Train jobs | `stratal.runtime.jobs` | `create_train_job(session, request) -> (Job, Enqueue)`; `create_job_from_plan` gained `queues` (a stage's queue by name) |
| Test helpers | `stratal.testing.labelled` | `class_folders(root, *, per_class, size)`, `labelled_split(runner, root, slug) -> version_id` |
| Registry rows (REG-1.1) | `stratal.registry.store` | `lineage_key(...) -> (lineage_id, key_hash)`, `ensure_lineage(session, ...)` (creates and locks), `base_of`, `run_version(session, job_id)`, `add_base`, `record_run(..., state)`, `record_checkpoint`, `drop_checkpoint`, `version_folder(lineage_id, version_id)`; views `list_lineages`, `lineage_detail`, `version_detail`; torch-free |
| Registry files | `stratal.train.weights` | `write(folder, model, meta) -> bytes` (temporary folder, then rename), `load_into(model, folder)`, `size(folder)` (PyTorch images only) |
| Backfill | `stratal.train.backfill` | `backfill(engine, data_dir, *, dry_run) -> list[report]` |
| Crash point | `stratal.runtime.context` | `STRATAL_TEST_CRASH_AT` also takes `<stage>:substage:<name>` |
| Keep rule (REG-2) | `stratal.registry.policy` | `plan_lineage(versions: [VersionFacts], keep_intermediate: int | None) -> LineagePlan(latest, delete, keep, blocked)`; pure |
| Retention | `stratal.registry.retention` | `RetentionValues`, `read_values`, `write_values`, `values_version`, `effective_keep`; `in_use(session, loaded, *, redis_ok) -> InUse`; `build_plan(session, *, use, lineage_ids, values)`; `run(engine, data_dir, emit, *, job_id, lineage_ids, dry_run, confirmed, loaded, redis_ok)`; `disk_report`, `last_run`, `decisions` |
| Lineage lock | `stratal.registry.store` | `lock_lineage(session, id)` (transaction), `holding_lineage(engine, id)` (a block): one Postgres advisory lock per lineage, taken by every writer of registry files and by retention |
| Registry jobs | `stratal.runtime.jobs` | `create_retention_job(session, *, lineage_ids, dry_run, confirmed, reason)`, `retention_after_run(session, job)`, `create_retrain_job(session, version_id)` |
| GPU lease for a long-lived holder | `stratal.runtime.gpu_lease` | `HeldLease(engine, *, holder)`: `try_acquire() -> bool` (never waits), `release()`, `held`; `gpu_lease(..., on_wait=)` calls `on_wait(holder)` while it waits, by default setting `stratal:gpu:wanted` |
| Inference service | `stratal.inference` | `holder.ModelHolder(*, engine, settings, bus, gpu, state_cls, on_leak)`: `predict(version_id, image)`, `predict_values(version_id, *, record=None, text=None)` (M10), `status()`, `tick()`, `run_checks(stop)`, `shutdown()`; `holder.decode_image`, `prepare_input`, `close_written`; `app.create_inference_app(holder, decode)` (`POST /predict`, `GET /status`); `python -m stratal.inference` |
| Inference holdings | `stratal.core.bus` | `set_inference_loaded({version_id, device, since} | None)`, `get_inference_loaded()`: Redis key `stratal:inference:loaded`, written by the inference service (ADR-0016 rule 6), read by retention |

### Internal interfaces added in M9

| Interface | Where | Shape |
|---|---|---|
| Shapes | `stratal.build.shapes` | `Shape(kind: image, vector, sequence or tokens, dims, vocab?)`, `SpecProblem(code, message)` |
| Layer specs (BUILD-1.1, 1.2) | `stratal.build.layers` | One Pydantic model per type, the `Layer` union on `type`; `apply(inputs: [Shape]) -> Applied(shape, parameters)`, `family()`; `LAYER_TYPES`, `head_parameters` |
| Graph specs (BUILD-1.4 to 1.6, 1.9) | `stratal.build.spec` | `GraphSpec`, `Node`; `validate_graph(spec, *, input_shape, output_size, optimizer, families) -> SpecReport`; `canonical`, `structure_hash`, `identity`, `family_of`, `input_order`, `chain(label, *layers)` |
| Locked ends (BUILD-1.3) | `stratal.build.io` | `version_io(engine, data_dir, version_id) -> VersionIo` (cached per version), `image_shape(rows)`, `image_classes(rows)`, `check_train_graph(...)` |
| Tabular input block | `stratal.build.tabular` | `TabularColumn(name, kind, categories, encoding, embedding_dim)`, `input_block(columns) -> (width, parameters)` |
| Compilation | `stratal.build.compile` | `compile_graph(spec, input_shape, num_classes) -> GraphModule` (PyTorch images only); called by `build_model` for `name: "graph"` |
| Templates (BUILD-1.7) | `stratal.build.store`, `stratal.build.templates` | `ensure_builtins`, `list_templates`, `get_template`, `create_template`, `update_template`, `delete_template`, `template_view`; `BUILTINS` |
| Dataset types (DATA-5.2, 5.5) | `stratal.data.dataset_types` | `TYPE_INFO[name] -> TypeInfo(input_kind, families, default_metrics, trainable, note)`; `TableSchema`, `Column`, `validate_tabular`, `validate_labelled_text` |
| From-scratch layers (BUILD-1.8) | `stratal.build.scratch` | `MultiHeadSelfAttention(embed_dim, num_heads, *, dropout, causal)`, `PositionalEncoding(d_model, *, max_len, dropout)`, `ScratchLSTMCell(input_size, hidden_size)` (PyTorch images only) |
| Unpickling tripwire (NFR-8) | `stratal.testing.no_pickle`, `stratal.runtime.child` | `forbid_unpickling(report=None)`, `plant_pickle`; `STRATAL_TEST_FORBID_UNPICKLING` (M8) |

## 7. Later phases

Listed so the phase-1 design leaves room. Each is specified at its phase kickoff.

| Phase | Interfaces |
|---|---|
| 2 | `hpo_study` and `eval` jobs; comparison views. Train jobs, pause and resume (§3.3), the registry and retention (§3.9), settings (§3.10) and the model builder (§3.11) are built |
| 3 | Router decisions (M13). Chat with token streaming over SSE, RAG corpora and indexes, and image search are built in M12 (§3.14, §3.6, §3.2) |
| 4 | Image generation; LoRA jobs; export and import of remote bundles |
| 5 | Built in M15: parallel text (§3.2, §3.3), translation runs and their report (§3.3, §3.6), chat's *Translate* and *Caption* and *Auto* over every model type (§3.14) |
| 6 | Built in M16: free-form v2 builder, 112-entry layer library, reusable blocks, multi-loss training, code view & JSON import, 10 architecture templates (§3.11), and pure-Python header-only model inspector (§3.15) |
| 7 | Built in M17 (ADR-0031): `POST /jobs` `target: "lm"` on `text_corpus`, `GET /versions/{id}/tokenizer`, `POST /versions/{id}/tokenize-sample` (pure Python in `api`), `POST /models/{id}/generate` (KV-cached autoregressive completion in `inference`), and `POST /model-versions/{id}/reports` for `lm_eval` (held-out BPB/PPL comparison) |
| 8 | Built in M18 (ADR-0032): `gen_encode` / `train` GAN, DiT & UNet runs, `POST /models/{id}/sample` (`sample_gen` deterministic sampling), and `POST /model-versions/{id}/reports` for `gen_eval` (CLIP-FID, Inception-v3 FID, diversity, memorization) |
| 9 | Built in M19 (ADR-0033): `boxes_masks` dataset type (`GET /versions/{id}` adds `classes` & `has_masks`; `GET /blobs/{sha}?colorize_mask=true` returns RGBA mask overlays), `POST /models/{id}/m19-predict` (interactive detection, segmentation, CLIP zero-shot/retrieval, and captioner serving via `inference`), and `POST /model-versions/{id}/reports` + `GET /model-versions/{id}/report-systems` for `dense_eval` (`mAP`/`mIoU`) & `multimodal_eval` (`Recall@k`/`BLEU`/`CIDEr-D`/`CLIP`) |
| 9b | Built in M19b (ADR-0033 Addendum A): `TrainConfig` accepts optional `secondary_dataset_version` (`text_corpus` `train_tokenizer`/`split` or `instruction_pairs` `split`), `text_mix_ratio` (`0.0–0.9`), and `hybrid_mode` (`"scratch"` \| `"pretrained"`); `POST /models/{id}/m19-predict` adds optional `prompt` supporting `task: "multimodal_hybrid"` (text-only, image-only, and image+text); `POST /model-versions/{id}/reports` queues `hybrid_eval` (text BPB retention + `forgetting_status` + vision `BLEU`/`CIDEr-D`/`CLIP` + `grid.jpg`) |
| 10 | Built in M20 (ADR-0034): external model onboarding (`POST /pretrained-models/propose` with `approve`, `GET /pretrained-models/inspect-hf` remote HTTP-Range header-only inspector, `GET /pretrained-models/local/folders`, `POST /pretrained-models/local/scan`, `POST /pretrained-models/local/import`, `POST /pretrained-models/local/preflight`, `PUT /pretrained-models/local/sessions/{session_id}/files`, `POST /pretrained-models/local/sessions/{session_id}/commit`); unified `adapter` training (`TrainRequest.adapter`, `422 vram_exceeds_nfr1`, widened `qlora`/`seq2seq`, `GET /fine-tune/bases` `encoders`/`vision`); opt-in builder LoRA (`TrainConfig.lora` `> 1 M` params); classical continuation (`ClassicalConfig.init_from`); family-aware `/models/{id}/predict` for encoder/vision/seq2seq/builder adapters (`REG-1.7`, `Prediction.text`); and paired `adapter_eval` reports (`EVAL-1.5`) |
| 11 | Built in M21 (ADR-0035): reusable Data & Weights Packs (`POST /packs`, `GET /packs`, `GET /packs/{id}`, `GET /packs/{id}/download`, `POST /purge/plan` `packs: "all"`); remote GPU target profiles & live sizing (`GET /bundles/profiles`, `POST /bundles/estimate`, `422 vram_exceeds_remote_budget`); generalized format-2 `POST /bundles` (`kind ∈ {train, eval, infer}`, 6 families, `target_profile`, `model_version_id`, `data_pack_id`, `weights_pack_id`, `bundle_v2` stage) & Colab notebook v2 (`GET /bundles/{id}/colab.ipynb`); unlimited in-place folder import (`GET /bundles/remote-folders`, `POST /bundles/{id}/import-folder`), cap-free `.\imports\` pickup, configurable `STRATAL_BUNDLE_UPLOAD_MAX_MB` streamed zip upload, and `remote_import` stage (per-family 8-step checks, 0-VRAM meta-device shape verification, local metric recomputation + seeded spot-check + `computed_remotely` eval reports, and `remote_infer` immutable dataset versions) |
