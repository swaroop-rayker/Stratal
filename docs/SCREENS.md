# Stratal — Screens and flows

| | |
|---|---|
| Status | **v20 approved by the owner on 2026-12-31** ("Approved"): M21 remote compute — training, fine-tuning, evaluation & batch inference on Kaggle/Colab (`RUN-1.14`, `RUN-1.15`, `EVAL-1.6`, `REG-1.8`, `DATA-1.6`; ADR-0035) — SCR-09 *Where to train* generalized across scratch training, pretrained adapter fine-tuning (`RUN-1.12`/`LLM-5.1`/`TRANS-1.2`/`IMG-1.2`), builder full/LoRA fine-tuning (`RUN-1.10`/`RUN-1.13`), and `init_from` continuation with remote GPU profiles & Data/Weights Packs; SCR-03 *Export data pack…* & *Predict remotely…* setup drawer + `remote_infer` lineage; SCR-06/SCR-11 *Score remotely…*, *Predict remotely…*, *Fine-tune remotely…*, remote-only oversized-model guidance (local `/predict` disabled with direct remote actions), `Computed remotely` + spot-check badges, *Export weights pack…*, and generalized 3-tab *Import remote result…* (upload / drop folder / unlimited `.\remote\` folder); SCR-04 generalized `BundleView` + Colab notebook v2 (open point 22). **v19 approved by the owner on 2026-12-30** ("approved"): M20 adapters for every pretrained model type & external models (`RUN-1.12`, `RUN-1.13`, `ML-1.6`, `REG-1.6`, `REG-1.7`, `EVAL-1.5`; ADR-0034) — SCR-11 *Add external model…* (local folder + browse PC + Hugging Face), `adapter_eval` base-vs-adapter card, and adapter *Try it* (`/predict`); SCR-09 pretrained encoder/vision/llm/seq2seq adapter setup, opt-in builder LoRA (`> 1 M`), and classical `warm_start`/`partial_fit` continuation; SCR-04 adapter live view (open point 21). **v18 approved by the owner on 2026-12-29** ("Approved"): M19b hybrid text/knowledge + image–caption VLM (`RUN-1.22`, `EVAL-1.10`; ADR-0033 Addendum A). **v17 approved by the owner on 2026-12-28** ("Approved"): M19 dense prediction & multimodal (`DATA-5.7`, `RUN-1.19`, `RUN-1.20`, `EVAL-1.9`; ADR-0033) — *Start pipeline* `boxes_masks` option & SCR-03 box/mask overlay drawer; SCR-08/SCR-09 dense & multimodal setup; SCR-04 live box/mask overlay & retrieval/caption preview views; SCR-11 interactive *Try it* (Detection, Segmentation, CLIP Retrieval/Zero-shot, Captioner) & `dense_eval`/`multimodal_eval` reports (open point 19). **v16 approved by the owner on 2026-12-27** ("Approved"): M18 generative models from scratch (`RUN-1.17`, `RUN-1.18`, `IMG-1.5`, `EVAL-1.8`; ADR-0032) — SCR-08/SCR-09 dataset-aware GAN/DiT/UNet setup & Flow Matching objective; SCR-04 GAN (`G/D` losses, `d_real`/`d_fake`/`gp`) and Diffusion/Flow (`loss`, `val_loss`, timestep-quartile MSE) live views with fixed-seed sample grid slider; SCR-11 *Try it (Sample)* + `gen_eval` FID/diversity/memorization report & comparison; SCR-12 *Generate* → *Trained here (scratch)* selector (open point 18). **v15 approved by the owner on 2026-12-27** ("approve"): SCR-02 run-grouping cards with vertical stage rail (open point 17). **v14 approved by the owner on 2026-12-26** ("approved"): M17 language modeling from scratch (open point 16). **v13 approved by the owner on 2026-12-26** ("approved"): architecture eligibility gate between choosing a dataset and selecting/editing a model architecture, moving seq2seq from scratch into the builder with full parameter editing, structure diagram, and free-form editing (open point 15, recommended options 15a–15d). **v11 and v12 approved by the owner on 2026-12-23** (v11: fine-tuning set up by the user, open point 14; v12: the free-form builder, architecture templates and the model inspector). **v10 approved by the owner on 2026-12-12** (M15 part 1b: TRANS-1.1, UI-1.1; ADR-0028 Addendum B, OC-28): §3f's v10 subsection, open point 13, with the recommended option in each of its choices. **v9 approved by the owner on 2026-12-11** (phase 5, M15: TRANS-1.1, TRANS-1.2, DATA-5.4, EVAL-1.4, UI-1.1; ADR-0028 and Addendum A, ADR-0025 Addendum A): §3f, Flows 10 and 11, open point 12, with the recommended option in each of its choices. **v8 approved by the owner on 2026-12-04** (phase 4, M14: IMG-1.1–1.4, REG-1.3; ADR-0026, ADR-0027, ADR-0015 Addendum B): §3e, Flows 8 and 9, open point 11. **v7 approved by the owner on 2026-12-01** (phase 3, M13: LLM-3.1, LLM-3.2, LLM-4.1, LABEL-1.6, LABEL-1.7; ADR-0025): §3d, open point 10. **v6 approved by the owner on 2026-11-29**: M12c, housekeeping and model choice (DATA-3.6, DATA-3.7, RUN-1.11, REG-3.1, REG-1.5, LLM-1.2, a slice of UI-1.1; ADR-0024): §3c, open point 9. **v5 approved by the owner on 2026-11-27** (phase 3, M12: SCR-12's phase-3 slice, corpora and indexes on SCR-02 and SCR-03, the retrieval report on SCR-06, Flow 5 in steps, Flow 7; open point 8). **v4, amended on 2026-11-24 at the owner's request, the amendment approved the same day**: the *Start pipeline* drawer, type first (DATA-1.4, DATA-5.2, DATA-7.1; M11b scope, commit `3c9e48e`; open point 7). **v4 approved by the owner on 2026-11-24** (tabular transforms, M11b, DATA-7.1–7.5: SCR-15 the transform editor, SCR-03's *Columns* tab and *Transform…* action, Flow 6; open point 6). **v3, approved by the owner on 2026-11-20** (Gate 1 revision: choosing the model kind after the split — the *Train a model* drawer, SCR-03, SCR-08, SCR-09, SCR-11, Flow 4 steps 1–3; open point 5). v2 approved by the owner on 2026-11-17 (phase-2 screens detailed in §3a, Flow 4 in steps, Flow 3's phase-2 part). v1 approved 2026-11-15. Changes from here on are new versions and need approval |
| Builds on | [DESIGN-SYSTEM.md](DESIGN-SYSTEM.md) v1 (Gate 0, approved 2026-11-15) |
| Data sources | Endpoints are from [API.md](API.md). Phase-2 screens name the endpoints their milestone adds (*planned*). Phase-3 to phase-5 interfaces are not specified yet, so those screens are outlines and are detailed at their phase kickoff |
| Approvals | Logged in [design/APPROVALS.md](design/APPROVALS.md) |

This file lists every screen with its purpose, the requirements it serves, the data it shows and its main actions, then the core user flows. It decides **what is on each screen and how the screens connect**, not what they look like: layout and styling are Gate 2, one screen at a time, low-fi first.

## 1. Rules that apply to every screen

- **Four states.** Each screen's Gate 2 mockup shows empty, loading, error and populated, in dark and light (DESIGN-SYSTEM principle 8). The empty state named below for each screen is the one with an action.
- **Errors** show the problem's `code`, `detail` and `suggested_action` from the API's problem details, with a retry (ADR-0011).
- **Live data** arrives over SSE ([API.md §4](API.md#4-live-streams)). A screen that shows live data says so in its table below, and shows "Reconnecting…" while the stream is down; values older than three sample intervals are dimmed.
- **Deep links.** Every screen and every selected object has a URL, so a job, version or review can be pasted into a note and reopened.
- **Unbuilt screens are hidden**, not shown as dead links. The navigation grows as phases land.
- **IDs** (`job_…`, `ds_…`, `rev_…`) are always mono, always copyable, and always link to their screen.

## 2. Inventory

| ID | Screen | Route | Phase | Requirements | Built in |
|---|---|---|---|---|---|
| SCR-01 | App shell and navigation | (wraps all) | 1 | all; UI-2.1 slice, MON-1.4, MON-2.1 | M6 |
| SCR-02 | Datasets and versions | `/datasets`, `/datasets/:slug` | 1 | DATA-3.1, DATA-3.2, DATA-3.4, UI-2.1; DATA-1.4, DATA-5.2 (*Start pipeline* drawer, v4); DATA-5.3, LLM-2.1 (corpora, v5); DATA-3.6, DATA-3.7 (deleting, versions by run, v6); DATA-5.4 (parallel text, v9) | M6; drawer type first in M11b; corpus types in M12; deleting and runs in M12c; parallel text in M15 |
| SCR-03 | Version detail and lineage | `/versions/:version_id` | 1 (UI-2.2 part in 2) | DATA-3.3, DATA-2.1, DATA-2.2, DATA-6.1, DATA-5.1, UI-2.1, UI-2.2; DATA-3.5, DATA-2.3; DATA-7.5 (*Columns*); DATA-5.3, LLM-2.1 (documents, chunks, indexes, v5); DATA-5.4 (pairs, v9) | M6; v2 additions in M11; *Columns* tab in M11b; corpora in M12; pairs in M15 |
| SCR-04 | Live job view | `/jobs/:job_id` | 1 | MON-4.1, MON-4.2, MON-4.3, MON-1.1–1.5, MON-2.1, 2.3, 2.4, 2.5, MON-3.1; RUN-1.1/1.2 slice; IMG-1.2, IMG-1.4 (the fine-tuning view, export and import, v8); TRANS-1.2, EVAL-1.4 (seq2seq runs, the NLLB and report jobs, v9) | M6; fine-tuning, export and import in M14; seq2seq in M15 |
| SCR-05 | Labeling review | `/reviews/:review_id` | 1 | LABEL-1.5 | M6 |
| SCR-06 | Eval report | `/versions/:version_id/report` | 1 (EVAL-1.2 in 2; retrieval in 3) | EVAL-1.1, EVAL-1.2; LLM-2.2, LLM-2.3 (the retrieval report, v5) | M6; retrieval report in M12 |
| SCR-07 | Jobs list and queue control | `/jobs` | phase-1 slice, completed in 2 ([open point 1](#6-open-points-for-the-owner)) | RUN-1.1, RUN-1.2; RUN-1.11 (deleting history by period, v6) | slice in M6; pause, resume and queue control in M8; deleting in M12c |
| SCR-08 | Model builder canvas | `/models/build` | 2 | BUILD-1.1–1.9, UI-2.3, DATA-5.5 | M9 |
| SCR-09 | Training config and HPO setup | `/runs/new` | 2 | BUILD-1.2, BUILD-1.3, HPO-1.1–1.4, ML-1.1, ML-1.4, RUN-1.9, UI-2.3; IMG-1.2, IMG-1.4 (an image LoRA, here or as a bundle, v8); TRANS-1.2, EVAL-1.4 (translation fine-tune, seq2seq from scratch, v9) | M9–M10; image LoRA in M14; seq2seq in M15 |
| SCR-10 | HPO results | `/studies/:study_id` | 2 | HPO-1.3, HPO-1.4, HPO-1.5 | M10 |
| SCR-11 | Model registry and comparison | `/models`, `/models/:lineage` | 2 (adapters in 4) | REG-1.1–1.4, REG-2.1–2.11, EVAL-1.2, EVAL-1.3, EVAL-1.4; REG-3.1, REG-1.5 (deleting, the downloaded models; `/models` redesigned, v6); REG-1.3, IMG-1.3, IMG-1.4 (adapters, the before/after report, *Import LoRA…*, v8); TRANS-1.2, EVAL-1.4 (translation versions and report, v9) | M8, M11; M12c; adapters in M14; translation in M15 |
| SCR-12 | Chat (manual and auto mode) | `/chat`, `/chat/:session_id` | 3 (a slice, v5), completed in 5 | UI-1.1, LLM-1.1, LLM-2.1, LLM-2.3, LLM-2.4, LLM-3.1, LLM-3.2, IMG-1.1, TRANS-1.1, NFR-6; LLM-1.2 (sessions by period, v6) | manual mode (*LLM*, *RAG*, *Images*) in M12; the LLM picker and sessions by period in M12c; *Auto* in M13; *Generate* in M14 (v8); *Translate* and *Caption* in M15 (v9) |
| SCR-13 | System monitor | `/system` | 2 | MON-2.1–2.7, MON-3.2, MON-3.3, MON-4.4, MON-4.5, RUN-1.6 | M11 |
| SCR-14 | Settings | `/settings` | 2 | UI-2.3; thresholds for MON-2.2, MON-2.6, RUN-1.6, RUN-1.7; REG-2.3, REG-2.4; LLM-2.3 (the abstention threshold, v5) | M8–M11; retrieval section in M12 |
| SCR-15 | Transform editor (v4) | `/versions/:version_id/transform` | 2 | DATA-7.1–7.5, UI-2.3 | M11b |

SCR-15 is not in SPEC §9.4's initial inventory, which ends at SCR-14; it was added at M11b's kickoff (K8) and in ADR-0019 Addendum B rule 33. Gate 2 order follows SPEC §9.5: SCR-01, 02, 03, 04, 05, 06 first, then the SCR-07 slice.

### Navigation map

```text
┌ SCR-01 shell ───────────────────────────────────────────────────────────┐
│ Data ─── SCR-02 Datasets ──► SCR-03 Version ──► SCR-05 Review            │
│                                 │ │  ▲  │                                │
│               SCR-15 Transform ◄┘ │  │  └──────► SCR-06 Eval report      │
│               (Run → SCR-04)      ▼  │                                   │
│ Jobs ─── (SCR-07 Jobs list) ──► SCR-04 Live job ──► output version       │
│ Models ─ SCR-11 Registry ◄── SCR-10 HPO ◄── SCR-09 Run setup ◄── SCR-08  │
│ Chat ─── SCR-12 ──► citation → SCR-03 (chunk) · image → SCR-03 (row)     │
│ System ─ SCR-13          Settings ─ SCR-14                               │
│                                                                          │
│ Always visible: active-job indicator → SCR-04 · resource strip · health  │
└──────────────────────────────────────────────────────────────────────────┘
```

Phase-1 navigation shows Data and Jobs only. Jobs opens the SCR-07 slice.

**Into chat and retrieval (v5).** SCR-12 opens from the sidebar's *Chat*, or from an index version on SCR-03 with *Ask this index* (`/chat?index=ds_…`). A citation opens SCR-03 on the cited chunk (`/versions/:id?row=<row key>`). *Build the retrieval report* on an index version leads to SCR-06 (`?kind=retrieval`), and SCR-06's threshold action to SCR-14's retrieval section.

**Into a transform (v4).** SCR-15 has no sidebar entry. It is opened from SCR-03 on a table's raw version (*Transform…*), or on a version made by a transform, or downstream of one, with *Edit the transform…* (open point 6b); *Run* leads to SCR-04, and the output version back to SCR-03.

**Into generation (v8).** SCR-12's *Generate* mode, or *Generate with this LoRA* on an adapter's page in SCR-11, which opens SCR-12 with the adapter chosen. An image LoRA starts from the *Train a model* drawer like any run; a bundle's result comes back through SCR-11's *Import LoRA…*.

**Into training (v3).** SCR-11 and SCR-03 open the *Train a model* drawer; it leads to SCR-08 (a network) or straight to SCR-09 (a classical model). *Train again…* (SCR-11), *Start a run from the best configuration* (SCR-10) and *Start again with N* (SCR-04) keep going straight to SCR-09.

## 3. Phase-1 screens in detail

Each table says which endpoint feeds each piece of data. "Live" marks what updates without a reload.

### SCR-01 — App shell and navigation

**Purpose.** The frame every screen sits in: where am I, is anything running, is the machine healthy. Answers "is a job running and is it OK?" from any screen.

| Region | Shows | Source | Live |
|---|---|---|---|
| Sidebar | Navigation groups (Data, Jobs; more as phases land), keyboard hint | static | |
| Active-job indicator | Job ID, state pill, current stage, percent. Several running jobs show a count | `GET /jobs?state=running`, then `job` messages on `GET /stream` | yes |
| Resource strip | CPU %, RAM used / total, GPU %, VRAM used / total, GPU °C, in the fixed resource colours | `GET /telemetry/latest`, then `sample` messages on `GET /stream`; totals from `GET /system` | yes |
| Health dot | Postgres, Redis, data volume; a failed check names itself | `GET /health`, polled every 30 s | polled |
| Toasts | A job completed, failed or stalled, with a link to it; failures keep the suggested action | `job` messages on `GET /stream` | yes |

**Actions.** Navigate (`g d` datasets, `g j` jobs); open the active job; switch theme; `?` shortcut help.

**Empty / error.** No job running: the indicator reads "Idle" and the strip shows idle telemetry (10 s interval). API unreachable: a full-width banner with the health problem and "Retry"; the screen under it stays as last loaded.

### SCR-02 — Datasets and versions

**Purpose.** Everything Stratal holds, and the way in for new data. One dataset is selected at a time; its versions are listed beside it.

| Region | Shows | Source | Live |
|---|---|---|---|
| Dataset list | Slug, modality, latest version ID and stage, row count, accepted share, updated | `GET /datasets` | job completions refresh it |
| Versions of the selected dataset | Version ID, stage, parent ID, rows, counts by status (accepted / rejected / duplicate / filtered), manifest bytes, new blob bytes, created, creating job with its state | `GET /datasets/{slug}/versions` | as above |

**Actions.**

- **Ingest a folder** → the *Start pipeline* drawer (below). Creates the dataset if the slug is new (`POST /datasets`), then `POST /jobs`, then opens SCR-04.
- Open a version → SCR-03. Open its creating job → SCR-04. Copy an ID.
- Filter datasets by name (`/`); move through rows (`j` / `k`, `Enter`).

**Empty.** "No datasets yet. Put a folder under `.\sources` and ingest it." with the *Ingest a folder* button.

**Start pipeline drawer** (shared by SCR-02 and SCR-03, not a separate screen). *Phase 1, superseded by v4 below:* Fields: dataset slug; source folder (a path under `/sources`) **or** the version to continue from (`from_version`); the last stage to run (`until_stage`); per-stage overrides generated from each stage's config schema (`GET /config/schemas/{name}`, the DESIGN-SYSTEM forms pattern). Validation errors land on their fields from `errors[].loc`.

**Start pipeline drawer, type first (v4, M11b).** Two faults in the built drawer (reported by the owner on 2026-11-22): it sends no `dataset_type`, so the API takes every folder as image–caption pairs (a CSV is saved as image–caption pairs and runs `label` and `filter`, which fail on it); and it lists every registered stage, of every type, and turns the ticks into `until_stage`, so unticking one stage unticks every stage after it. The cause, confirmed: `StartPipelineDrawer.tsx` builds its stage list from all stage schemas and sends `until_stage` and no `dataset_type`. In v4 the drawer asks for the type first and shows only that type's stages:

| Part | Shows | Source |
|---|---|---|
| Start from | A folder under `/sources`, or a version to continue from (`from_version`), as today | `GET /sources` (with `columns` for a folder holding one table, added with the drawer's low-fi, 2026-11-24); `GET /datasets/{slug}/versions` |
| Type | **From a folder:** a required choice of the four types, each with what its folder must hold: *Image–caption pairs* (image files), *Labelled images* (class folders, or images and a CSV of labels), *Tabular* (one `.csv` or `.parquet` table), *Labelled text* (`.jsonl`, or `.txt` files in class folders). No default and no guess (open point 7d); nothing below it shows until a type is chosen. **From a version:** the version's own type, read-only | `GET /dataset-types` (titles; `stages` and `source` added, open point 7b) |
| Dataset | The slug, from a folder only (as today) | `GET /datasets` |
| Stages | Only the chosen type's stages, in its order (a table: `ingest → transform → clean_table → split`); from a version, only those after the stage that made it. Each row: the stage, one line on what it does, and its fields from its config schema (UI-2.3); `ingest` shows only the type's own fields (a table's `target` and `kinds`, the target required and chosen from the table's columns; `label_from` for labelled images; `text` for labelled text). How a run stops early, and how `transform` appears: open points 7a and 7c | `GET /config/schemas/{name}`; the type's `stages` |

**Request.** `POST /jobs` with `kind: pipeline`, `dataset_type` (always sent from a folder; from a version, the version's own), `source` or `from_version`, the changed settings in `stages`, and the stop (open point 7a). Errors land on their fields from `errors[].loc`, `dataset_type` included.

**Behaviour.** Changing the type clears the settings of stages the new type does not run, and says so in one line ("Settings for label and filter were cleared"). Opened from a version with nothing left to run ("ds_6448d354c9c6 is a split, the last tabular stage"), the stage list is replaced by that sentence and *Start* is disabled with it.

**States.** As the phase-1 drawer (loading, the error state with *Retry*, validation errors on their fields), plus: no type chosen yet, "Choose what the folder holds." in place of the stage list.

### SCR-03 — Version detail and lineage

**Purpose.** Everything about one version: where it came from, what each stage decided and why, and the rows themselves. The starting point for review and reports.

| Region | Shows | Source | Live |
|---|---|---|---|
| Header | Version ID, dataset, stage, created, creating job (link), content hash, config hash | `GET /versions/{id}` | |
| Lineage | Ancestors back to raw, this version, descendants, as lineage nodes (stage, version ID, one fact such as rows accepted). Click a node to open it | `GET /versions/{id}/lineage` | |
| Counts | Rows by status; non-accepted rows by reason code and by the stage that decided them | `GET /versions/{id}/stats` | |
| Config | The resolved config of the stage that made this version, e.g. the preprocess maximum side (DATA-6.1) | `GET /versions/{id}` | |
| Rows | Thumbnail, row key, status, reason, size, format, dimensions (original and preprocessed), caption and CLIP score once labelled. Filter by status, reason, split. Virtualised | `GET /versions/{id}/rows`, `GET /blobs/{sha256}?w=` | |
| Duplicate group | For a duplicate row: the group's members side by side, the kept one marked, the kind (exact / near) and pHash distance | `GET /versions/{id}/rows` filtered by `dup_group_id` | |

**Actions.**

- **Continue the pipeline from this version** → *Start pipeline* drawer with `from_version` set.
- **Start a review** (sample size, optional seed) → `POST /versions/{id}/reviews` → SCR-05. Offered once the version has captions.
- **Build the eval report** → `POST /versions/{id}/reports` → SCR-06, which shows the build in progress (link to SCR-04) and then the report. Open the latest report if one exists. (Changed at SCR-06's G3, 2026-11-17: the mockup sent builds through SCR-04.)
- **Train a model…** (v3, M11) → the *Train a model* drawer with this version as step 1, opened at step 2. Offered on a version a model trains on: a `split` version, or a `tokenize` version for labelled text; on any other stage it is disabled and says "Training needs a split version (a tokenize version for text)".
- **Transform…** (v4, M11b) → SCR-15 for this version. Shown on a `tabular` version only (hidden on other types). A transform always starts from the raw (`ingest`) version (ADR-0019 rule 25: a transform of a transform is refused), so SCR-15 always opens on the raw version in the lineage: on the raw version itself, with an empty list; on a version a transform made, or one downstream of it, the action reads **Edit the transform…** and loads that transform's operations (open point 6b); on a `clean_table` or `split` version made straight from ingest, with an empty list. When SCR-15 opens on an ancestor, its header says so ("Starts from the raw version ds_b3f4ff09de8a").
- Open the creating job; copy IDs.

**Empty.** A version whose rows were all rejected shows the counts and reasons, and the row table opens filtered to `rejected`. **Phase 2 adds** the UI-2.2 distributions (raw vs cleaned, per stage) and the diff with another version (DATA-3.5).

### SCR-04 — Live job view

**Purpose.** What one job is doing right now, how far along it is, what it costs, and, when it fails, why and what to do. The layout in SPEC MON-4 is the starting point for its Gate 2 wireframe.

| Region | Shows | Source | Live |
|---|---|---|---|
| Header | Job ID, state pill, current stage, dataset, version, attempt, ETA. "Cancelling…" while `desired_state` is set | `GET /jobs/{id}`, then `job` messages on `GET /jobs/{id}/stream` | yes |
| Activity line | The latest activity message in plain language | `event` messages | yes |
| Progress | Bar in the state colour, percent, step / total, rate, ETA ("—" until known) | stage `step`, `total`, `throughput`, `eta_seconds` | yes |
| Timeline | One bar per stage: name, state, duration; pending stages dashed; a reused stage marked "cached". Click → drawer with that stage's events and resource charts | `GET /jobs/{id}` stages | yes |
| Resource tiles and charts | CPU, RAM, GPU (with the NVML-utilisation tooltip from MON-2), VRAM as NVML used beside PyTorch allocated and reserved (MON-2.4), temperature and power. Filterable by stage | `sample` messages; history from `GET /jobs/{id}/telemetry` | yes |
| Activity log | Time, level, stage, message; WARN and ERROR rows show *Why* and *Do*. Filter by level and stage. A scope switch **This job / All jobs** adds a job filter (MON-4.3) | `GET /jobs/{id}/events` or `GET /events`, then `event` messages | yes |
| Failure panel | Error `code`, reason, suggested action, the stage that failed, and what was kept | `job.error`, the ERROR event | yes |
| Summary (finished) | Duration per stage, peaks per stage (VRAM, RAM, temperature), output version | `GET /jobs/{id}` stage `peaks` | |

**Actions.** Cancel (destructive confirm: says finished stages are kept); retry a failed job (`POST /jobs/{id}/retry`; finished stages are reused); open the output version → SCR-03; pause log auto-scroll; filter the log (`/`).

**Empty / edge.** Queued: header and timeline with every stage pending, "Waiting for a cpu worker" or "…gpu worker". No GPU job running: the GPU tiles show idle values, not zero. A metric that cannot be read shows "unavailable" (principle 6). Stream lost: "Reconnecting…", and replay fills the gap on return (`Last-Event-ID`).

### SCR-05 — Labeling review

**Purpose.** A person checks a random sample of captioned rows and records accept or reject, quickly and from the keyboard. The result feeds the acceptance figure in the eval report.

| Region | Shows | Source | Live |
|---|---|---|---|
| Session bar | Review ID, version, sample size, seed, progress (decided / total), accepted and rejected so far | `GET /reviews/{id}` | updates on each decision |
| Current item | The preprocessed image large; caption; caption model and revision; CLIP score; row key | `GET /reviews/{id}`, `GET /blobs/{sha256}` | |
| Decision | Accept / Reject, optional note | `PUT /reviews/{id}/items/{position}` | |
| Item strip | Every position with its decision (✔ / ✖ / undecided), to jump back | `GET /reviews/{id}` | |

**Actions.** `a` accept, `r` reject, `n` add a note, `j` / `k` previous and next, change an earlier decision; **Close session** (confirm if items are undecided) → `POST /reviews/{id}/close` → acceptance summary with a link to *Build the eval report*.

**Empty / edge.** A version without captions cannot start a review (the action on SCR-03 is disabled and says why). A closed session opens read-only with its summary.

### SCR-06 — Eval report

**Purpose.** The phase-1 report for one version, the evidence that the dataset is usable.

| Region | Shows | Source | Live |
|---|---|---|---|
| Report header | Version, report ID, review session used, building job, created | `GET /versions/{id}/reports/latest?kind=phase1_dataset` or `GET /reports/{id}` | |
| Rejections per stage | Count and share per stage and reason, as a table and a bar chart | report body | |
| CLIP score distribution | Histogram with the filter threshold drawn on it | report body | |
| Filter rate | Share of labelled rows filtered, with the threshold | report body | |
| Manual-review acceptance | Accepted / reviewed, the rate, and the 95% Wilson interval drawn as a range | report body | |

**Actions.** Rebuild the report (`POST /versions/{id}/reports`); open the version, the review session or the building job. Every chart has a text table beside or under it (accessibility rule).

**Empty.** "No report for this version yet." with *Build report*; if no review is closed, the report is built without the acceptance part and says so. **Phase 2 adds** the task-metric sets of EVAL-1.2 for model evaluations.

## 3a. Phase-2 screens in detail (v2)

Detailed at phase 2's kickoff (2026-11-17) from the approved plan (MILESTONES.md, M8–M11) and ADR-0014 to ADR-0016. Endpoints marked *planned* are added to API.md by the milestone named; their exact shape is settled there, and a G2 mockup shows them as planned. Each screen still goes through Gate 2 (low-fi, then hi-fi) before it is built.

### SCR-04 v2 — Live job view, training runs (M8)

**Purpose.** Follow a training run the way a pipeline run is followed: what it is doing, how far it is, how well it is learning, and what it costs.

| Region | Shows | Source | Live |
|---|---|---|---|
| Header | Job, state pill, model and dataset version, device and why ("auto: GPU 12 ms/step, CPU 41 ms/step"), attempt | `GET /jobs/{id}` (training fields *planned*, M8) | yes |
| Progress | Epoch e/E and step s/S with a bar, samples/s, ETA | job stream progress events | yes |
| Training charts | Loss (train per step, validation per epoch), accuracy, learning rate, gradient norm, step time; each with a table view | job stream event metrics; `GET /jobs/{id}/events` for the history | yes |
| Resource tiles | As phase 1: CPU, RAM, GPU, VRAM (allocated vs reserved), temperature | job stream samples | yes |
| Timeline | Epochs as segments, checkpoints as markers (only the latest kept), pauses as gaps with their reason | events | yes |
| Activity log | As phase 1, with checkpoint, pause, resume and out-of-memory events | events | yes |
| State banners | Paused: by whom (user or heat, "GPU 84 °C, resumes below 75 °C"); stalled: "no progress for 5 min" with the last activity | job and events | yes |

**Actions.** Pause, resume, cancel (RUN-1.2; `POST /jobs/{id}/pause`, `/resume` *planned*, M8); open the registered version (SCR-11) when the run completes. *Compare with…* opens SCR-13's *Compare two jobs* with this job as A (M11 addendum, approved with SCR-13's low-fi, 2026-11-22); the activity log's alert, diagnostic and action lines carry their link ("← GPU hot 84 °C", ADR-0020). An out-of-memory failure shows MON-1.3's "reduce batch size from 32 → 16" with *Start again with 16*.

**Empty.** Not applicable (a job exists). Before the first step: "Preparing data…" or "Benchmarking devices…" with the activity message.

### SCR-07 v2 — Jobs list (M8)

**Changes from the phase-1 slice.** *Pause* on running jobs and *Resume* on paused ones, as row actions beside *Cancel* (RUN-1.2, OC-8: pipelines too). Paused and stalled jobs count as Active, with the pause reason in "Now / outcome". The kind filter gains `train` and `retention`; a training row's Dataset column reads "model on dataset version". Everything else is the approved slice.

### *Train a model* drawer (v3, M11; shared by SCR-11 and SCR-03)

**Purpose.** Choose what to train on first, then the kind of model that data allows, so a classical model never needs a network built and thrown away (ML-1.1, BUILD-1.3, UI-2.1). A drawer, not a separate screen, like the *Start pipeline* drawer.

| Step | Shows | Source |
|---|---|---|
| 1. Data | Dataset select, then the versions a model trains on, newest first, with row counts: `split` versions, and `tokenize` versions for labelled text (which trains on its tokens and vocabulary, not on its split). Once chosen: the version's type (e.g. *labelled images*, *tabular*), its task (classification with N classes, or regression) and its input → output (e.g. `image 3×32×32 → 10 classes`, `13 features → 3 classes`) | `GET /datasets`, `GET /datasets/{slug}/versions`, `GET /versions/{id}` (`dtype`); the version's ends from `POST /model-specs/validate`, as SCR-08 and SCR-09 read them today. No API change |
| 2. Kind | One line per kind, each a radio with what it leads to. **Network**: build one or start from a template → SCR-08; offered for every trainable type. **Classical**: an estimator from scikit-learn → SCR-09 in classical mode, no builder; offered for tables only. A kind the split does not allow stays in the list, greyed and not selectable, with its reason in words beside it ("Classical models train on tables"). The primary button names where it goes: *Open the builder* or *Set up the run* | `GET /dataset-types` (`trainable`, `families`) |

**Behaviour.** Opened from SCR-11 it starts at step 1, empty. Opened from SCR-03 (or from SCR-09, below) step 1 is filled with that version and the drawer opens at step 2, with step 1 shown as one line and *Change* to go back. Network goes to `/models/build?version=…`; Classical to `/runs/new?version=…&kind=classical`. Nothing is created until a run is started on SCR-09.

**States.** *Loading*: skeleton lines for the version's type and the kinds. *Empty*: no dataset yet → "No datasets yet." with a link to SCR-02; a dataset with no split version → "No split version of wine yet. Run the pipeline to its split stage." with *Continue the pipeline* (the *Start pipeline* drawer). *Error*: the version or the types cannot be loaded → the error state with *Retry* inside the drawer, step 1 kept. *Not trainable*: a split whose type nothing can train (`trainable = false`) shows both kinds greyed with the type's own note as the reason, and the primary button stays disabled.

### SCR-08 — Model builder canvas (M9)

**Purpose.** Build a model by stacking layers, with mistakes caught before training starts.

| Region | Shows | Source | Live |
|---|---|---|---|
| Dataset and type | The dataset version and its type; input shape and output size, locked (BUILD-1.3); only compatible model families offered (DATA-5.5). v3: the two selects are filled from the drawer's step 1 (`?version=`) and can still be changed | `GET /versions/{id}`; type registry *planned*, M9 | |
| Layer palette | Linear, Conv2d, MaxPool, BatchNorm, Dropout, Flatten, Embedding, RNN, LSTM, GRU, attention block, activations (BUILD-1.1) | spec schema *planned*, M9 | |
| Canvas | Layer nodes in order; edges for skip connections (BUILD-1.9); each node shows its output shape and parameter count (BUILD-1.4) | `POST /model-specs/validate` *planned*, M9 | on every edit |
| Layer inspector | The selected layer's fields, generated from its schema with ranges and defaults (BUILD-1.2, UI-2.3) | spec schema | |
| Summary bar | Total parameters; memory estimate split into weights, gradients and optimizer state for the chosen optimizer (BUILD-1.5) | validate response | on every edit |
| Problems | Cross-field errors in words, each linked to its node (BUILD-1.6) | validate response | on every edit |

**Actions.** Add, configure, reorder and remove layers; save and load templates (BUILD-1.7); *Continue to training* (SCR-09 with the kind *Network*), disabled while there are problems. The canvas has an equivalent list view, so every action works from the keyboard (accessibility rule).

**Empty.** "Start from a template, or add a first layer." with the template list.

### SCR-09 — Training run and HPO setup (M9; HPO part M10)

**Purpose.** Configure one training run, or a study of many, and start it.

| Region | Shows | Source | Live |
|---|---|---|---|
| Model | v3: the kind arrives chosen (from the drawer, from SCR-08, or from the job or study it starts from) and shows as a label, not a switch, with *Change…*, which opens the drawer at step 2 over this page; when a network spec would be left behind, step 2 says so before going on ("The network from job_0067 will not be used. A builder draft stays in the builder."). *Network*: the spec from SCR-08 (or a template), its parameters and memory estimate. *Classical* (M10): an estimator picked here, with its parameter form and cross-field rules (ML-1.1, ML-1.4; ADR-0019 rule 15; added with the owner's approval of the study part's low-fi wireframe, 2026-11-19). The select lists every estimator in groups: the split's task, *Any table · ignores the target*, and *Not for this split*, disabled with "classification only" or "regression only"; each option reads name · title, and a line under the select names what is ruled out and why. With a study on, the four that ignore the target are disabled ("not in a study") and *Turn on* waits for a supervised estimator (DATA-5.5; addendum approved 2026-11-22, `design/screens/SCR-09v2-estimators_v1.html`) | spec; `GET /ml/estimators/schema` *planned*, M10 | |
| Data | The split dataset version; per-split row counts | `GET /versions/{id}` | |
| Training config | Epochs, batch size, optimizer, learning rate and schedule, seed: a form from the config schema (UI-2.3) | `GET /config/schemas/train` *planned*, M8 | |
| Start from | The lineage's base, or a chosen version (ADR-0015) | `GET /models/{lineage}` *planned*, M8 | |
| Device | Auto, CPU or GPU, with what auto will do (RUN-1.9) | | |
| VRAM check | The estimate against the cap, before starting | validate response | |
| Study (M10) | A *tunable* toggle on each field with its range or choices and scale (HPO-1.1), model parameters included; trial count and time budget (HPO-1.2); pruning (HPO-1.3); the metric to optimise on validation, or cross-validation folds for a classical model (HPO-1.4); the VRAM check for the worst case in the space | study schema *planned*, M10 | |

**Actions.** *Start run* (`POST /jobs` with kind `train`) → SCR-04; *Start study* (*planned*, M10) → SCR-10.

**Entry (v3).** `/runs/new?version=…&kind=network|classical` opens the page with that kind. `?from=job_…` and `?study=…` take the kind of that run or study, and `?init_from=mv_…` (fine-tuning, RUN-1.10) is always *Network*. With a trained version to start from, the Data card's split select offers only splits of the parent's dataset type, so the kind stays valid; another type goes through *Change…* (approved with the fine-tuning low-fi, 2026-11-20). `/runs/new?version=…` without a kind opens the drawer at step 2 for that version; `/runs/new` with nothing opens it at step 1.

**Empty.** The drawer closed without a choice, or *Network* with no spec yet: "Choose what to train first." with *Choose…* (the drawer) and, for a network, *Open the builder*. It replaces v2's "Build or pick a model first."

### SCR-10 — HPO results (M10)

**Purpose.** Read a study, running or finished, and act on its best configuration.

| Region | Shows | Source | Live |
|---|---|---|---|
| Header | Study, objective and metric, trials done of the limit, time used of the budget, state | `GET /studies/{id}` *planned*, M10 | yes |
| Trial table | Parameters, value, state (complete, pruned at step n, failed), duration; sortable, virtualised (HPO-1.3) | study trials | yes |
| Best configuration | Its parameters and validation value | study | yes |
| Parameter importance | Chart with a table view (HPO-1.5) | study | at the end |
| Optimisation history | Value per trial, best so far | study | yes |
| Test evaluation | The single test result of the best configuration, labelled "computed once" (HPO-1.4) | study | at the end |

**Actions.** Open the best model (SCR-11); *Start a run from the best configuration* (prefills SCR-09, straight there with the study's kind, v3); pause, resume and cancel a running study (they act on its current trial). A trial's row opens a drawer with its values per step against the median the pruner used.

**Reached from** a study job on SCR-07, a trial's header on SCR-04 and a registered version on SCR-11; there is no list of studies (approved with the low-fi wireframe, 2026-11-19). SCR-07 gains a *study* kind with its trials grouped under it, and SCR-04 "Trial n of st_…" for a trial: drawn as addenda at their Gate 3.

**Empty.** A study with no finished trial: "No trial has finished yet." with the first trial's job link.

### SCR-11 — Model registry and comparison (M8; comparison M11)

**Purpose.** Every trained model: where it came from, how good it is, what its weights cost on disk, and what retention will do.

| Region | Shows | Source | Live |
|---|---|---|---|
| Lineages | Name, task, versions, latest metrics, disk use; filter by state (REG-1.2) | `GET /models` *planned*, M8 | |
| Versions of a lineage | Version, state (base, partial, trained), weights status, dataset version, config hash, key metrics, created, pinned | `GET /models/{lineage}` *planned*, M8 | |
| Version detail (drawer) | Full resolved config, dataset version, job, parent, metrics (EVAL-1.2 sets once written) (REG-1.1) | `GET /model-versions/{id}` *planned*, M8 | |
| Disk use | Base, latest, intermediate, pinned and checkpoints for the lineage, against the bytes on disk (REG-2.11) | registry *planned*, M8 | |
| Retention | The lineage's `keep_intermediate` (or the global one), a dry-run preview of what would go and the bytes, and the last run's deletions (REG-2.9) | retention plan *planned*, M8 | |
| Try it | A sample input, the prediction, and the device that served it (REG-1.4, ADR-0016) | `POST /models/{version}/predict` *planned*, M8 | |
| Comparison (M11) | Three or more versions on one test split, side by side, with per-class detail (EVAL-1.3) | *planned*, M11 | |

**Actions.** Pin and unpin (REG-2.5); run retention after its preview, with a confirmation that lists the exact versions and sizes when N is lowered (REG-2.10); *Re-train* a version whose weights were deleted (REG-2.7); open the job, the dataset version or the parent. v3: *Train a model…* opens the *Train a model* drawer at step 1 (it replaces *Build a model…*); *Train again…* on a lineage still opens SCR-09 straight away with that lineage's last run.

**Empty.** "No models yet." with *Train a model…* (the drawer).

### SCR-13 — System monitor (M11)

**Purpose.** The machine over time, beyond any one job: where the resources went, what alerted, and why things were slow.

As approved with the low-fi wireframe and the hi-fi mockup on 2026-11-22 (`design/screens/SCR-13-lofi_v1.html`, `SCR-13_v1.html`): three tabs, *Overview*, *Compare two jobs* and *History* (MON-4.5, P2: the tab appears only if built), under a header with the range and the monitor's health. Sources from [ADR-0020](decisions/ADR-0020-alerts-and-diagnostics.md) rule 13.

| Tab · region | Shows | Source | Live |
|---|---|---|---|
| Header: range | Presets *1 h* (the default), *6 h*, *24 h*, *7 d* and *Custom…*, kept in the URL; a range ending now extends live | – | – |
| Header: monitor health | Reporting, or "not reporting since …" when the newest sample is over 30 s old (alerts and heat pauses stop with it, NFR-13) | `GET /system`, `/telemetry/latest` | yes |
| Overview: resource history | Five lanes on one time axis (CPU, RAM, GPU, VRAM, temperature) with the thresholds as labelled dashed lines; a jobs strip above with each job's stages, ▲ alerts and ◆ loads; a click on a job's band narrows the range to it; one-minute averages beyond 7 days (NFR-12), said in the lane's label | `GET /telemetry?from=&to=` *planned*, M11; jobs from `GET /jobs` | yes |
| Overview: alerts | One row per alert: when, what and its value against the threshold, job and stage or "no job", the action it caused, how long it lasted; a row opens a drawer with what it caused (`caused_by`), its clearing and a link to the job's log (MON-2.6, MON-2.7) | `GET /system/alerts` *planned* | yes |
| Overview: diagnostics | *Now*: per running stage, the expected resource and GPU %, the job's CPU in cores against its capacity and disk reads over 30 s, each against its threshold, with the diagnosis and its action; *Earlier*: past diagnoses with their duration (MON-3.2) | `GET /system/diagnostics` *planned* | yes, every 5 s |
| Overview: loads and unloads | PyTorch allocated and the card's figure, before → after, and the time taken; reserved in the tooltip (MON-3.3, MON-2.4) | `GET /system/models` *planned* | yes |
| Compare two jobs | Two pickers (training runs first), *By time running* or *By epoch* (two training runs only; otherwise disabled with its reason), small multiples of GPU, card VRAM, the job's RSS and temperature, A solid and B dashed, and a table of means and peaks (MON-4.4) | `GET /system/compare?a=&b=&align=` *planned* | |
| History (P2) | One stage at a time, the last N runs (10, 20, 50, 100) of one group of like runs, the latest run's by default, or *All groups* against each group's median: a lane per figure (rate in the stage's unit, time per epoch or running time, the card's VRAM, PyTorch's peak, the VM's RAM, the temperature) with the median and thresholds dashed and tags on unusual runs; the runs as a table; two ticked runs open *Compare two jobs* (MON-4.5; low-fi and hi-fi approved 2026-11-22 and 2026-11-24, `design/screens/SCR-13history-lofi_v1.html`, `SCR-13history_v1.html`) | `GET /system/history?stage=&queue=&group=&n=&reused=` (built M11) | a completed run joins |

**Actions.** Pick a range; zoom to a job from its band; open an alert's drawer; pick two jobs to compare; open any job. NVML's "GPU utilisation" keeps its tooltip (MON-2 interpretation note). New alerts, diagnoses and loads join the top of their tables without moving the rows below; each table holds the 50 most recent in the range, with *Show more*. At 1024 px Alerts and Diagnostics stack.

**Reached from** the side navigation (*System*), and from SCR-04's *Compare with…*, which opens *Compare two jobs* with that job as A (approved with the low-fi, 2026-11-22; part of SCR-04's M11 addendum).

**Empty.** Before any sample: "No telemetry yet: the monitor has not reported." with the monitor's health. The monitor stopped: "The monitor stopped reporting at …", the lanes stopping there. No alerts in the range: the thresholds in force. Compare with no jobs picked: "Pick two jobs to compare."

### SCR-14 — Settings (M8; thresholds M11)

**Purpose.** The defaults and thresholds the owner can change, with validation from the API.

| Section | Settings | Requirement |
|---|---|---|
| Training | Checkpoint interval (5 min), temperature pause and resume (83 °C, 75 °C), stall timeout (300 s) | RUN-1.3, RUN-1.6, RUN-1.7 (OC-3) |
| Retention | Global `keep_intermediate`; per-lineage overrides; lowering N asks first, with the versions and sizes | REG-2.3, REG-2.4, REG-2.10 (OC-9) |
| Monitoring (M11) | Sampling intervals; alert thresholds (VRAM 90 % of the card, RAM 85 % of the VM) | MON-2.2, MON-2.6 (OC-7) |
| Appearance | Theme | – |

Every section is a form generated from its schema (UI-2.3), saved with `PUT /settings` (*planned*, M8).

### SCR-03 v2 additions (M11)

Raw against cleaned distributions and the rejection reasons per stage (UI-2.2); the difference from another version: rows added, removed and changed (DATA-3.5, P2); semantic-duplicate clusters, shown like duplicate groups (DATA-2.3, ADR-0013).

As approved with the low-fi wireframe on 2026-11-21 (`design/screens/SCR-03v2-lofi_v1.html`) and the hi-fi mockup the same day (`design/screens/SCR-03v2_v1.html`), three tabs join Rows, Reasons and Config, in the order Rows, Reasons, Distributions, Compare, Models, Config:

| Tab | Shows | Source |
|---|---|---|
| Distributions | The funnel from raw to this version (rows in, removed by reason, out, per stage; a split's parts), then per column raw (the ingest version) against here (accepted rows) and the removed rows: a histogram on shared edges and min, p10, median, p90, max. By type: images' width, height, file size, preprocessed long side, caption length, CLIP score; class counts per split; text lengths and tokens cut at L; a table's target | `GET /versions/{id}/distributions`, cached by version ID (K10; built M11) |
| Compare | Another version of the dataset (the parent preselected; any stage, said when they differ), the config difference along both lineages, rows added, removed, changed (status, reason code, content or derived fields) and reason-wording-only on its own line, changed by field, the changed rows before → after; a field only one side has listed once as "only in B" | `GET /versions/{id}/diff?with=`, by `row_key` (built M11) |
| Models | On a version models train on: the model versions trained on it, by lineage, with the metric (test once scored, else validation, said which), weights and links to SCR-11; the lineage strip ends with "→ N models" | registry |

Semantic clusters: a tile (clusters, rows, largest), a Rows filter, a cluster chip in the row, and the members side by side in the row drawer with each pair's similarity and their shared split group; every member stays accepted.

### SCR-03 v4 addition: the *Columns* tab (M11b)

**Purpose.** Any tabular version (raw, transformed, cleaned or split) as a table of its columns, so its schema and its data can be read before transforming or training (DATA-7.5). It is the second tab, after Rows: Rows, Columns, Reasons, Distributions, Compare, Models, Config. It is shown on `tabular` versions only; other types do not have it.

| Region | Shows | Source | Live |
|---|---|---|---|
| Summary line | Columns, features and target ("14 columns · 13 features · target `cultivar`, classification, 3 classes"), the rows counted ("178 accepted rows", open point 6d), and on a transformed version the operations that made it, as one line with a link to SCR-15 | `GET /versions/{id}/columns` *planned*, M11b; `GET /versions/{id}` | |
| Columns table | One row per column in the schema's order: name (mono), kind (*numeric* or *categorical*), role (*feature* or *target*), encoding (*one_hot*, *embedding*, *ordinal* with its order, *ignore*; a default shown as "one_hot · default", a numeric feature "—" unless *ignore*), missing count and share, distinct count, distribution: for a number a small histogram with min · median · max, for a category its top 5 with counts and "+N more". Sortable by any column; filter by kind and role | `GET /versions/{id}/columns` (rule 32) | |
| Column detail (row expanded) | The histogram large (20 bins) or every category's count (top 50, then "+N more"), with a text table of the same figures beside it (accessibility rule); for an *ordinal* column its order; for the target, the class counts or the target's histogram | same | |

**Actions.** Sort; filter; expand a column (`Enter`, `j` / `k` to move); copy a column's name; *Transform…* or *Edit the transform…* (as in the header's actions above).

**States.** *Loading*: skeleton rows, one per column once the schema is known. *Empty*: no accepted rows ("Every row of this version was rejected.") with a link to Rows filtered to `rejected`; the columns stay listed with kind and role, their figures "—". *Error*: the error state with its `code`, `detail` and *Retry*, in the tab. Values are computed once per version and cached by its ID (as the version's distributions, M11 K10), so a second visit is immediate.

### SCR-15 — Transform editor (M11b)

**Purpose.** Build the ordered list of operations for a table's raw version, see what they do to the first rows before running anything, and run them (DATA-7.1, DATA-7.2, DATA-7.3, DATA-7.4, DATA-7.5). The preview is computed in the API by the stage's own code (`stratal.data.transform`), so what it shows is what the stage writes (DATA-7.5.AC1; ADR-0019 rule 32).

| Region | Shows | Source | Live |
|---|---|---|---|
| Header | "Transform" and the raw version (ID, dataset, rows, accepted rows, columns), with a link back to SCR-03; when opened from a later version, "Starts from the raw version ds_…" and *Loaded from ds_…* | `GET /versions/{id}` | |
| Operations list | The operations in order, each a card with its number, its `op` (a select of the operation types) and its fields, generated from the stage's config schema, a discriminated union (UI-2.3): `drop` (columns), `rename` (from, to), `reorder` (the full order), `set_kind` (column, kind), `set_target` (column), `set_encoding` (column, encoding; for *ordinal* the order, prefilled with the categories seen and reorderable), and, if built, `derive` (name, expression, kind) and `filter` (expression) (DATA-7.4, P2). A column field is a select of the columns as they are at that step (open point 6c). Under each card, what it did on the sample ("drops ash · 13 → 12 features"; "magnesium → categorical, 0 of 50 cast_failed"); a refused operation shows its message on its field, from `errors[].loc` (`["stages", "transform", "operations", i, field]`) | `GET /config/schemas/transform`; `POST /versions/{id}/transform/preview` *planned*, M11b | on every edit |
| Add operation | A menu of the operation types, each with one line on what it does, and a note: "Scaling, imputing and target encoding are fitted on the train split by the model, not here (ML-1.3)" (DATA-7.1.AC2) | schema | |
| Resulting schema | The columns after the last operation as chips: name, kind, role, encoding; those the list added, renamed, recast or re-encoded marked, a dropped one struck through at its old place | preview response | on every edit |
| Preview | The first 50 rows of the raw version after the operations (`limit` ≤ 50): row key, status, reason, then the resulting columns. A `cast_failed` row shows the value that would not convert with its reason; a row the new target re-admits is marked "re-admitted"; a filtered row stays in the list as `filtered · transform_filter`. Counts over the sample above it ("50 rows: 48 accepted, 2 cast_failed"), said to be the sample's, not the table's. The row key column stays pinned when the table scrolls sideways | preview response | on every edit (debounced 300 ms; the last preview stays, dimmed, while the next loads, so nothing moves) |
| Run | What *Run* does (open point 6a), the later stages' settings folded under *Later stages* (the split's proportions and seed, generated from their config schemas, as in the *Start pipeline* drawer), and the button. Disabled, saying why, while the list is empty or has a problem | `GET /config/schemas/{stage}` | |

**Actions.**

- *Add operation*; remove one; move one up or down (`Alt+↑` / `Alt+↓`, and buttons, so drag is never the only way); every field from the keyboard.
- *Run* → `POST /jobs` with `kind: pipeline`, `from_version` the raw version, `stages.transform.operations` and `until_stage` (open point 6a) → SCR-04. The same raw version and operations reuse the version already made (DATA-7.1.AC1): the job shows the stage "cached" and its output, as for any memoized stage.
- *Reset* (back to the list it opened with; confirm if edited); open the raw version (SCR-03).
- The list is kept as a draft in the browser's session storage per raw version until it runs, as the builder keeps its draft, so leaving the page loses nothing.

**States.** *Empty* (no operations): "No operations yet. The preview shows the raw version's first rows." with *Add operation*; the preview shows the raw rows. *Loading*: the header, then skeleton cards and preview rows. *Error*: the preview cannot be computed (the API is down, a timeout) → the error state in the preview with *Retry*, the list kept and *Run* disabled; a refused operation is not an error state but a problem on its card, with *Run* disabled and the count of problems beside it. *Not a raw table*: a URL for a version that is not a `tabular` `ingest` version shows "Transforms apply to a table's raw version." with a link to the raw version in its lineage, or to SCR-03 for a version of another type.

**Not on this screen.** Fitted operations (scaling, imputation, target encoding) are the model's preprocessing (ML-1.3). Editing many tables at once, or a transform of a transformed version (ADR-0019 rule 25). The full table: the preview shows at most 50 rows, and the output version's Rows and Columns tabs on SCR-03 show the rest after the run.

**Other screens touched by v4, with no new region.** SCR-03's lineage strip shows the `transform` node with one fact ("4 operations"); its Config tab shows the operations. SCR-04's timeline shows the `transform` stage like any other, and its stage drawer lists what each operation changed (columns dropped, renamed, recast with the number `cast_failed`, rows re-admitted, rows filtered; rule 28). SCR-08's locked input width and SCR-09's estimator pipeline follow the schema's encodings (rule 29). *Corrected 2026-11-25:* SCR-08 has no one-hot / embedding switch per column (it was never built); the schema's encoding is the one a network uses, and a per-model switch is left for later (ADR-0019 Addendum B, *As built*). The *Start pipeline* drawer does not offer the transform's operations (open point 6e).

## 3b. Phase-3 screens in detail (v5, M12)

From [ADR-0021](decisions/ADR-0021-llm-serving.md) (LLM serving) and [ADR-0022](decisions/ADR-0022-corpora-and-retrieval.md) (corpora and retrieval), both accepted on 2026-11-27, and M12's decisions 8 and 9. Endpoints marked *planned* are added in M12 and specified in API.md as they are built. Open point 8 lists the choices these screens need.

### SCR-12 — Chat, the phase-3 slice (M12)

**Purpose.** Ask the local LLM, ask a question of an index of documents and see where each answer came from, or find images from a description. The slice is manual mode: the person picks *LLM*, *RAG* or *Images*. *Auto* (the router, LLM-3.1) joins in M13 and is hidden until then (rule: unbuilt parts are hidden). UI-1.1's test stays owed in phase 5, when every model type exists (decision 9; SPEC CL-20).

| Region | Shows | Source | Live |
|---|---|---|---|
| Sessions | Past conversations, newest first: title (the first question, cut), mode of the last message, when (open point 8a). *New chat* at the top | `GET /chat/sessions` *planned* | a new session appears when its first answer starts |
| Conversation | The person's messages and the answers as chat bubbles. An answer streams in token by token, with a caret while it streams. A RAG answer shows its `[n]` markers as links. An answer the person stopped is marked "stopped" (open point 8f); an `uncited` RAG answer says "No source cited" under it | `POST /chat` *planned*, streamed (SSE: `meta`, `token`, `citations`, `done`, `error`; ADR-0021 rule 8); `GET /chat/sessions/{id}` *planned* | yes, while streaming |
| Sources (RAG) | Under a RAG answer, the numbered sources it was given: `[n]`, document › section, relevance (cosine, two decimals), the first lines of the chunk; the cited ones first and marked, the uncited ones folded under "N more sources given". Each opens SCR-03 on its chunk | the `citations` event; the chunk rows | after `done` |
| Abstention (RAG) | "I don't know." in place of an answer, with the nearest source, its relevance and the threshold ("0.41, below the threshold 0.55"), and a link to it. No LLM was asked, so it also appears while a job holds the GPU (ADR-0022 rule 8). An answer where the model said it doesn't know looks like any answer | the `meta` and `citations` events | |
| Images | For an *Images* request, the 10 nearest images as a grid: thumbnail, similarity, row key; each opens SCR-03 on its row | `POST /chat` with `mode: images` *planned* (ADR-0022 rule 12) | |
| Answer footer | Under every answer, small and mono: route (*LLM*, *RAG*, *Images*), model and revision (`qwen3-1.7b · d7f544e`), device, "cold start 3.2 s" when the model had to load, time to the first token, total time, tokens/s; for RAG the index version | the `meta` and `done` events | yes |
| Composer | The message box; the mode as a segmented control (*LLM* · *RAG* · *Images*); in *RAG*, the index version (a select of index versions, the latest preselected); in *Images*, the labelled version (a select of versions with CLIP vectors); *Send*, or *Stop* while an answer streams | `GET /datasets?type=text_corpus` and the index versions; `GET /datasets?type=image_caption` with CLIP vectors | |
| GPU line | Above the composer, only when it matters: "The GPU is in use by job_0131 (train). LLM and RAG answers wait for it; questions below the threshold and *Images* still work." with a link to SCR-04; or "Loading the LLM…" during a cold start | `GET /system`, the `error` event `gpu_busy` | yes |

**Actions.**

- *Send* (`Enter`; `Shift+Enter` for a new line); *Stop* (`Esc`) cancels the stream, and the partial answer is kept.
- Change the mode and the version for the next message; a session may mix modes (open point 8b says what context each mode sends).
- Open a citation or an image → SCR-03; copy an answer; *New chat*; delete a session (confirm: "Delete this conversation? Its messages are removed; the requests' timings stay for NFR-6.").
- Keyboard: `/` focuses the composer; `Alt+1`, `Alt+2`, `Alt+3` pick the mode; `j` / `k` move between sessions.

**States.**

- *Empty, no session:* "Ask the local model, ask your documents, or find images." with the three modes explained in one line each, and the composer.
- *Empty, no index:* *RAG* is disabled with "No index yet. Ingest a corpus and run it to `index` (Datasets)." and a link to SCR-02; *Images* likewise when no labelled version has CLIP vectors.
- *Loading:* the session list's skeleton; a session's messages' skeleton.
- *Streaming:* the caret, *Stop*, the footer filling in as `done` arrives.
- *Refused or failed:* the answer bubble shows the problem's `code`, `detail` and `suggested_action` (ADR-0011) with *Retry*: `gpu_busy` naming the job (link), `llm_busy` ("Two answers are ahead of this one"), `llm_unavailable`, `vram_insufficient`, `no_image_embeddings`. The person's message stays, so *Retry* resends it.
- *Stream lost:* "Reconnecting…", then the answer is fetched from the session when it has finished.

**Not on this screen in M12.** *Auto* and the router's fallback messages (M13); the assistant's tools (LLM-4.1, M13); image generation and translation (phases 4 and 5); a choice of LLM (one model, decision 1; added in M12c, v6 §3c); editing or regenerating an answer.

### SCR-02 and the *Start pipeline* drawer: corpora (v5, M12)

The drawer's type choice gains the two DATA-5.3 types (ADR-0022 rules 1 and 2), each with what its folder holds:

| Type | What the folder holds | Stages |
|---|---|---|
| *Text corpus* | `.md` and `.txt` files, at any depth | `ingest → clean_text → chunk → index` |
| *Instruction pairs* | `.jsonl`, one pair per line: `instruction`, an optional `input`, `output` | `ingest → clean_text → split` |

The stage fields come from the stages' config schemas, as for every type: `chunk`'s `chunk_tokens`, `overlap_tokens` and `min_tokens`; `index`'s embedding model, shown read-only (one model, decision 4). The dataset list shows the modality *text corpus* or *instruction pairs*. Nothing else on SCR-02 changes.

### SCR-03 for corpora (v5, M12)

A corpus's versions use SCR-03's existing regions; what they show by stage:

| Stage | Rows tab | Header facts |
|---|---|---|
| `ingest`, `clean_text` (documents) | Path (mono), title (the first heading or the file name), characters, status and reason (`not_utf8`, `empty_text`, `unsupported_format`) | documents, characters |
| `chunk` | Chunk key (`docs/SPEC.md#0042`), document, section path (`SPEC.md › LLM-2 RAG`), tokens, the text's first line; the row drawer shows the whole chunk with its offsets in the document | chunks, chunk size and overlap |
| `index` | As `chunk` | vectors, dimension (384), the embedding model and revision, the index's size on disk |
| instruction pairs | Instruction, input, output (each cut to a line); the row drawer adds the chat format the pairs' adapter makes (ADR-0022 rule 2) | pairs |

- **Lineage strip:** `ingest → clean_text → chunk` ("1,482 chunks · 256 tokens") `→ index` ("1,482 vectors").
- **A citation's link** opens the chunk's row drawer directly (`?row=`), with the cited chunk's section path in its title.
- **Actions on an index version:** *Ask this index* → SCR-12 in *RAG* with this version; *Build the retrieval report* → SCR-06 (`?kind=retrieval`), which shows the build and then the report. *Train a model…* and *Transform…* are not shown on corpora.
- **Distributions tab:** tokens per chunk and chunks per document, as the text lengths are shown today.

### SCR-06 — the retrieval report (v5, M12)

**Purpose.** How well an index version finds the section that answers each question, and where to put the abstention threshold (LLM-2.2, LLM-2.3; ADR-0022 rules 9 to 11). A report of kind `retrieval` on the index version.

| Region | Shows | Source | Live |
|---|---|---|---|
| Header | Index version, its chunk settings, the question set (file name, version, SHA-256, answerable and unanswerable counts), k, the building job, created | `GET /versions/{id}/reports/latest?kind=retrieval` *planned* | |
| hit@k | Three tiles: hit@1, hit@5, hit@10, each as a share and a count ("44 of 50") | report body | |
| Other index versions | Every retrieval report on the same corpus and question set: index version, chunk size, overlap, hit@1, hit@5, hit@10, created; this one marked. The demo reads its two index versions here | `GET /datasets/{slug}/reports?kind=retrieval` *planned* | |
| Relevance | The top-1 relevance of the answerable questions and of the unanswerable ones, as two histograms on one axis, with the current threshold drawn; under it a table: for thresholds 0.30 to 0.80 in steps of 0.05, how many answerable questions would still be answered and how many unanswerable ones would abstain | report body | |
| Missed questions | Each answerable question with no hit in the top 5: the question, its labelled section, and what was retrieved instead (section, relevance). Sorted by relevance | report body | |

**Actions.** Rebuild the report; open the index version, the question set (its file on SCR-03 is not a version; the header shows its path) or the building job; **Set as the abstention threshold…** on a row of the threshold table, with a confirmation that names the value and what it does ("Below 0.55, RAG answers 'I don't know' without asking the model; 46 of 50 answerable questions are above it, 13 of 15 unanswerable below") → `PUT /settings`, the retrieval section (open point 8e). Every chart has its text table (accessibility rule).

**Empty.** "No retrieval report for this index yet." with *Build report*. A corpus version that is not an index (documents or chunks) has no report and says "Retrieval reports are built on an index version." with a link to it.

### SCR-14: the retrieval section (v5, M12)

One section, generated from its schema like the others: the abstention threshold per embedding model (0 to 1, no default until the owner sets one; until then RAG never abstains and the chat's *RAG* mode says so in its empty state), and the default k (5).

### Other screens touched by v5, with no new region

SCR-04's timeline shows `chunk`, `index` and `retrieval_eval` like any other stage; `index` reports progress per batch of embedded chunks and how many vectors came from the cache. SCR-13's load and unload events (MON-3.3) include the LLM's, with NVML's figures and "no PyTorch figure for Ollama" (ADR-0021 rule 6).

## 3c. Housekeeping and model choice (v6, M12c)

M12c adds deleting, grouping and the LLM picker to screens that exist, with **no redesign of those screens** (the owner's instruction, 2026-11-29): only checkboxes, group headers, buttons, one dialog and their states. The one redesign is SCR-11's `/models` page, which gains the downloaded models. Everything follows ADR-0024 (deleting) and the design system v1; nothing new is coloured outside its tokens.

### Shared parts

| Part | What it is | States |
|---|---|---|
| Row checkbox | A native checkbox in the accent colour, as on SCR-11's compare picker (approved M11), in its own first column. Clicking it selects; clicking the row still opens it | unchecked, checked, focus, disabled with its reason as a tooltip and in the accessible name ("job_0164 is running: finish or cancel it first") |
| Group header | A section row (SCR-07's section row, approved M8) with a checkbox for the whole group, the group's name and count, and *Delete all…* on the right | unchecked, partly selected (indeterminate), checked; *Delete all…* disabled when nothing in the group can go |
| Bulk bar | Replaces the toolbar's right side while anything is selected: "3 selected · 1.2 GB", *Clear*, *Delete…* (danger). `Esc` clears | hidden (nothing selected), shown, busy (a purge is queued: *Delete…* disabled, "Deleting… job_0164") |
| Deletion warning | The approved `ConfirmDeletion` (SCR-11, REG-2.10), generalised: the title names what goes; **What goes** lists it, each with why ("selected", "a later version of ds_7cd1…", "in scale-2m"); **Kept** lists each refusal with its reason and the IDs causing it, as links; **Space** gives the bytes freed now and "up to N more" from the blob sweep; whole datasets and whole models need the name typed; focus starts on *Keep them* | loading (the plan), ready, nothing to delete (everything refused: *Delete permanently* disabled), plan changed (409 `plan_changed`: the new plan replaces the old under a warning line, to confirm again), error with *Retry* |
| Toasts | Queued ("Deleting scale-2m… job_0164", a link to SCR-04), done ("Deleted scale-2m: 6 versions; freed 2.1 GB"), refused (`model_busy`, or `plan_changed` after the dialog closed) | info, success, danger |
| Periods | Today, Yesterday, Previous 7 days, Previous 30 days, Older, in local time, computed in the browser; *Delete all…* sends the period's exact start and end, so it covers rows not loaded yet | a period with nothing in it is not shown |

### Per screen

| Screen | Adds | Endpoints |
|---|---|---|
| SCR-02 dataset list | A checkbox per dataset and the bulk bar (*Delete…* takes whole datasets). A dataset models were trained on is refused in the warning, which names the models as links. One selection at a time per screen: checking a dataset clears a version selection, and back | `POST /purge/plan`, `POST /purge/run` |
| SCR-02 versions | **Group by run** (DATA-3.7), on by default: one group per creating job, newest first, its header "job_0145 · pipeline · completed · ingest → clean_table → split · 3 versions · 895 MB", linking to SCR-04; versions with no job recorded (made before M2, or their job deleted) under "No run recorded". A switch turns grouping off (today's flat list). A checkbox per version; checking one checks its later versions too, shown checked and disabled with "goes with ds_7cd1…" | `GET /datasets/{slug}/versions` (`created_by_job_id`), as today |
| SCR-07 | Rows grouped by period under group headers with *Delete all…*; a checkbox per row, disabled on queued, running, paused and stalled jobs; the bulk bar. What a job made stays: SCR-02 and SCR-11 show its link as "deleted job" | `POST /purge/plan` with `jobs` or `job_range` |
| SCR-11 lineage page | *Delete model…* (danger) beside *Train again…*; a checkbox per version (the base's disabled: "The base goes with the whole model"); the bulk bar | `POST /purge/plan` with `lineages` or `model_versions` |
| SCR-11 `/models` | Redesigned (below) | |
| SCR-12 sessions | Sessions grouped by period, each header with its checkbox and *Delete all…*; *Select* at the top of the list turns the checkboxes on (a click then selects instead of opening); the bulk bar at the list's foot. Deleting one session stays as it is | `POST /chat/sessions/delete` (`ids`, or `updated_from` and `updated_to`) |
| SCR-12 composer | **Model** select beside the mode control, in *LLM* and *RAG* (hidden in *Images*, which uses CLIP): the pulled LLMs, the default marked; with one LLM it shows that one and "1 pulled". A model removed since is refused with its reason (422 on `model`) | `GET /chat/sources` (`llms`), `POST /chat` (`model`) |

### SCR-11 `/models`, redesigned (REG-3.1, REG-1.5)

**Purpose.** Everything that holds model weights on this laptop: what was trained here and what was downloaded, and what each costs on disk.

| Region | Shows | Source | Live |
|---|---|---|---|
| Disk summary | Three tiles: trained weights (lineages, versions), checkpoints, downloaded models (pulled of the allow-list); one bar of the three against each other | `GET /models`, `GET /pretrained-models` | after a purge or a retention run |
| Trained here | Today's lineage table (filters, search, open a lineage), with a checkbox per lineage and the bulk bar; a lineage that cannot go now says why (loaded for inference, a run training into it) | `GET /models` | as today |
| Downloaded | One row per allow-list model: display name and catalog name, role, what uses it, revision, licence, size on disk, when pulled, state (*Verified*, *Not pulled*, *In use by job_…*); *Remove files…* on each pulled row; *Pull command* (copy) on each row not pulled, since a pull is a download the owner runs | `GET /pretrained-models` | |

**Actions.** *Remove files…* opens the deletion warning, which names what stops working until the model is pulled again ("chat answers (LLM and RAG)") and gives the pull command. *Delete…* for lineages as above. *Compare…* and *Train a model…* as today.

**States.** Loading (each section's skeleton); nothing trained ("No models trained yet", *Train a model…*); nothing pulled ("No downloaded models", with the pull command); an error per section with *Retry*; a removal queued (the row reads "Removing… job_0165").

## 3d. Router, tools and refined captions (v7, M13)

From [ADR-0025](decisions/ADR-0025-router-and-refinement.md) (accepted 2026-12-01). **Additions to screens that exist; no screen is redesigned**, and nothing uses a colour outside the design system. Endpoints marked *planned* are specified in API.md as they are built.

### SCR-12 — Auto, an attached image, fallbacks and the assistant

| Region | Added | Source | Live |
|---|---|---|---|
| Composer | *Auto* as the first segment (*Auto* · *LLM* · *RAG* · *Images*). In *Auto* the index version, the labelled version and the LLM are kept behind one *Sources* button, the latest of each preselected | `POST /chat` with `mode: auto` *planned*; `GET /chat/sources` | |
| Attach | In *Auto*, an *Attach image* button (also paste and drop): JPEG, PNG or WebP, at most 8 MB; a thumbnail with *Remove* above the box | `image_b64` *planned* | |
| Route line | Above each *Auto* answer: "Auto → RAG", or "Auto → Captioner (an image is attached)"; the runner-up in the tooltip. While classifying: "Choosing…" | the `route` event *planned* | yes |
| Person's message | The attached image's thumbnail | `chat_messages.details` | |
| Caption answer | The caption as the answer's text, with "Florence-2 describes an image; it does not answer questions about one." | `meta`, `token`, `done` | yes |
| Fallback notice | A warning line inside the answer naming what failed and what answered: "No index could be read, so the LLM answered without sources." For RAG without the LLM: "The GPU is in use by job_0181 (refine). These are the passages found; no answer was written.", with the sources | the `fallback` event *planned* | yes |
| Route unavailable | "Image generation arrives in phase 4." or "Translation arrives in phase 5.", with *Ask the LLM instead*, which resends the message in *LLM* mode | the `error` event, `route_unavailable` | |
| Tool results (assistant) | Under the answer, one folded row per call: tool, arguments, rows found. Opened, a small table; IDs link to their screens. A number not found in any result is marked "unverified" with an icon and text | the `tool` events *planned* | yes |
| Answer footer | The route that answered; in *Auto* the time spent choosing ("chose in 20 ms") | `meta`, `done` | yes |
| Answer with… | On an *Auto* answer: a menu that resends the message in another mode, when the route was wrong | `POST /chat` | |

**States.** *Classifying*; *swapping models* ("Loading Florence-2…", "Loading the LLM…"); *image refused* (type or size, before sending); *image_required* ("Attach the image to describe."); *router unavailable* ("The router is unavailable, so the LLM answered."); *failed mid-answer* (the partial answer is kept, with the error under it). Empty state: a fourth line for *Auto*, "Auto picks for you". Keyboard: `Alt+1` becomes *Auto* and the other modes move to `Alt+2`–`Alt+4`.

### SCR-03 — a refined version

The Rows tab gains *Refined caption*; the row drawer shows the raw caption and, beside it, subject, attributes, setting, style and the refined caption, with the model and revision; a row that was not refined says why. Header facts: refined, not refined. Lineage: `filter → refine → split`. Source: `GET /versions/{id}/rows` (new columns).

### SCR-06 — the caption comparison

A report of kind `caption_compare` on a refine version (LABEL-1.7).

| Region | Shows |
|---|---|
| Header | Version, CLIP model, rows compared, the building job, created; *Build* when there is none |
| Scores | Two tiles, mean CLIP score raw and refined, and the difference with its 95 % interval; improved, tied and worsened counts |
| Distributions | Both score distributions on one axis, with a legend and patterns, not colour alone |
| Largest changes | The ten most improved and ten most worsened: thumbnail, both captions, both scores; each opens SCR-03 |

States: not built, building (progress from the job), built, no CLIP vectors (the reason and the stage to run), error.

### Other screens touched by v7, with no new region

SCR-02's *Start pipeline* drawer lists `refine` with its own switch, as `transform` has; SCR-04 shows it like any stage, with progress per caption and cache hits; SCR-13's load and unload events include the captioner's.

## 3e. Image generation, LoRA and bundles (v8, M14)

From [ADR-0026](decisions/ADR-0026-image-generation-and-lora.md), [ADR-0027](decisions/ADR-0027-remote-offload-bundles.md) and [ADR-0015](decisions/ADR-0015-model-registry-and-retention.md) Addendum B (all accepted 2026-12-04), and the kickoff's K13. **Additions to screens that exist; no new screen** (K13: none for bundles either), and nothing uses a colour outside the design system. Endpoints marked *planned* are specified in API.md as they are built.

### SCR-12 — Generate, and *Auto* handing off

| Region | Added | Source | Live |
|---|---|---|---|
| Composer | A fifth segment, *Generate* (*Auto* · *LLM* · *RAG* · *Search images* · *Generate*): *Images* is renamed *Search images*. In *Generate*, a row under the box: images (1–4, default 1) and *Settings…* | `POST /chat` with `mode: generate` *planned* | |
| *Settings…* | A small popover: negative prompt, seed (empty = drawn), steps (25), guidance (7.5), and *LoRA* (none, or an SD 1.5 adapter by its lineage and version, latest first). Size shows "512 × 512" as text, not a field. The values stay for the session; *Reset* restores the defaults | `GET /models?weights_kind=adapter&base=sd-1.5` *planned* | |
| Progress | In the answer, while it runs: "Loading SD 1.5 (fp16)…", then "2 images · step 18 of 25" with a progress bar, and *Stop*. One line per request: its images are made in one batch (ADR-0026 rule 5; *amended with the Gate 2 approval, 2026-12-04*) | the generation's `progress` events *planned* | yes |
| Images | The images in a row of up to 4, each 256 px, opening a full-size viewer. Under each: its seed; *Download* (PNG); *Again* (same prompt and settings, a new seed drawn); *Use this seed* (fills *Settings…*) | the `image` events, `GET /generations/{id}/images/{n}` *planned* | yes |
| Answer footer | Generate · SD 1.5 (+ the LoRA's name) · DPM-Solver++ 25 steps · guidance 7.5 · cold start 10.1 s · 13.4 s in all · VRAM peak 3.3 GB | `done`; `inference_requests` | yes |
| Route line (*Auto*) | "Auto → Generate" when the router chose `image_gen`; the generation follows as above | the `route` and `handoff` events *planned* | yes |
| Alternative offer | When *Search images* and *Generate* were each other's runner-up: under the answer, *Search instead* or *Generate instead*, which resends the message in that mode | `details.alternative` *planned* | |
| GPU busy | "The GPU is in use by job_0231 (lora, step 1,200 of 7,900). Try again when it ends.", the job a link; nothing is queued (ADR-0026 rule 8) | `gpu_busy` | |

**States.** *Loading the model* (the cold start, about 10 s; the first generation of a session says why it takes longer); *generating* (as above); *stopped* (the images finished so far are kept, marked "stopped"); *GPU busy*; *model not pulled* ("SD 1.5 is not downloaded", with the pull command); *adapter refused* (its base revision differs, ADR-0015 Addendum B rule 5); *out of memory* (the error's suggestion: fewer images); *failed*. Empty state: a fifth line, "Generate makes images from a description". Keyboard: `Alt+5` for *Generate*. A deleted conversation deletes its images; the confirmation says how many.

### The *Train a model* drawer and SCR-09 — an image LoRA

| Where | Added | Source |
|---|---|---|
| Drawer, step 2 | For a split version of an image dataset with captions: a kind *Image LoRA (SD 1.5)*, "Teaches Stable Diffusion this dataset's look from its captions." Greyed, with its reason, when SD 1.5 is not downloaded ("Download SD 1.5 first: the command") or the version has no captions ("Run label first") | `GET /dataset-types`, `GET /pretrained-models` |
| SCR-09, the form | Generated from `LoraConfig`'s schema (UI-2.3): rank, alpha, epochs, learning rate, schedule, batch size, accumulation, seed, and an *Advanced* fold with checkpoint, validation and sample intervals. Fixed facts as text, not fields: "SD 1.5 @451f4fe · 512 px · UNet attention · fp16 · gradient checkpointing · 8-bit AdamW" | `GET /schemas/lora` *planned* |
| SCR-09, the estimate | Steps, the time at 0.3 s a step on this laptop ("about 40 min an epoch"), the encode cache's size (and "cached already" when it exists), VRAM about 3.4 GB | `POST /jobs/validate` |
| SCR-09, where | *Where to train:* **This laptop** (the default) or **Kaggle/Colab bundle**. The second changes the button to *Export bundle* and shows: what the bundle holds and its size, "You will upload the result back on Models → *Import LoRA…*", and "N bundles exported, waiting for their result" (a link to that list) | `POST /jobs` or `POST /bundles` *planned* |

States: the version not suitable (the reason and the stage to run); SD 1.5 missing; the GPU busy (the run queues, as any training); validation errors at their fields.

### SCR-04 — the fine-tuning view, the export and the import

**A LoRA run** (a `train` job, stages `encode` and `lora`). It is the training view with MON-3.1's Fine-tuning row:

| Region | Shows | Source | Live |
|---|---|---|---|
| Timeline | `encode` then `lora`; `encode` shows "Cached: 7,893 images, 1.4 GB (reused)" when it was a cache hit | the job | yes |
| Activity | "Loading base SD 1.5 + LoRA rank 8", "Gradient checkpointing on · fp16 · 8-bit AdamW", "Step 400 of 7,900 · saving adapter", "Validation loss 0.1104 (base 0.1162)", "Samples at step 500" | events | yes |
| Metric tiles | Validation loss (and the base's), training loss (a moving average, labelled "noisy: varies with the noise level drawn"), learning rate, step time, VRAM headroom, adapter size | progress events | yes |
| Validation chart | The validation loss over steps, the base's as a dashed line; training loss on its own small chart below | `GET /jobs/{id}/history` | yes |
| Samples | The 4 fixed prompts in a row, for the latest sample step; a step slider goes back through earlier ones (0 = the base). Each opens full size | `GET /jobs/{id}/samples` *planned* | yes |

**The export job** (`export`, stage `bundle`): progress per image; when done, the bundle's size and *Download bundle*, then the README's steps for Kaggle and for Colab in short form, the remote run's ID, and "When it finishes, upload `output.zip` on Models → *Import LoRA…*".

**The import job** (`import`, stage `lora_import`): ADR-0027 rule 12's checks as a list, each passed, failed (with its reason and suggested action) or not reached; then the smoke image; then the registered version as a link to SCR-11.

### SCR-11 — adapters, the before/after report, import, dependants

| Where | Added | Source |
|---|---|---|
| Version rows | An adapter shows "delta on SD 1.5 @451f4fe · 6.4 MB" and "trained here" or "trained remotely" | `GET /models/{lineage}` (`weights_kind`, `base_model`, `remote_run_id`) |
| Adapter's page | *Generate with this LoRA*, which opens SCR-12 in *Generate* with the adapter chosen. *Try it* (`/predict`) is not shown for adapters | |
| Before/after report | Two tiles, mean CLIP score to the prompt, base and LoRA, and the difference with its 95 % interval; the same for the real-photo measure; better, same and worse counts; both distributions on one axis (patterns as well as colour); the 8-prompt grid, base above and LoRA below. *Build* when there is none, *Rebuild* otherwise | `GET /models/versions/{id}/reports?kind=img_compare` *planned* |
| `/models`, header | *Import LoRA…*: a dialog listing the exported bundles waiting for a result (ID, dataset, when exported), each with *Upload output.zip*; it starts the import job and opens it on SCR-04 | `GET /remote-runs`, `POST /bundles/{id}/import` *planned* |
| `/models`, *Downloaded* | SD 1.5's row says "used by 3 adapters" (links); its *Remove* is refused while they hold weights, the refusal naming them | `GET /pretrained-models`, `POST /purge/plan` |

Report states: not built, building (progress from the job, about 20 min), built, error. The import dialog's states: none waiting ("Export a bundle from *Train a model* first"), uploading (a bar), refused (the reason).

### Other screens touched by v8, with no new region

- **The purge dialog** (v6) lists generated images, bundles and encode caches as lines with their bytes.
- **SCR-13**'s load and unload events include SD 1.5's, with VRAM before and after.
- **SCR-07** lists the new kinds (`generate`, `export`, `import`) and filters by them.

## 3f. Translation, the full chat and polish (v9, M15)

**Source.** This section comes from:
- [ADR-0028](decisions/ADR-0028-translation-and-seq2seq.md) and its Addendum A (NLLB as a GPU job);
- [ADR-0025](decisions/ADR-0025-router-and-refinement.md) Addendum A (the translator route, manual *Caption*);
- the kickoff's K10, K12 and K13 (all accepted 2026-12-11).

**Scope.** These are additions to screens that exist. There is no new screen (K13), and nothing uses a colour outside the design system. Endpoints marked *planned* are specified in API.md as they are built.

### SCR-12: *Translate*, *Caption*, and *Auto* translating

| Region | Added | Source | Live |
|---|---|---|---|
| Composer | **Two more segments:** *Auto* · *LLM* · *RAG* · *Search images* · *Generate* · *Translate* · *Caption*. Shortcuts `Alt+6` and `Alt+7`. At 1,024 px the segments collapse into a menu showing the current mode (open point 12a) | | |
| *Translate*, the row under the box | **From:** detected and shown as "Hindi (detected)", with a menu to override it (English, Hindi, Kannada). **To:** English, Hindi or Kannada; it cannot equal *From*. **Engine:** *Fast* (MarianMT, the default) or *Better* (NLLB-600M), and when *Fast* has a fine-tuned adapter for this direction, an *Adapter* menu (none, or an adapter by lineage and version, latest first). A counter "412 / 2,000 characters" | `POST /chat` with `mode: translate` *planned*; adapters from `GET /models?weights_kind=adapter&base=opus-mt-…` | the detection, as the person types |
| *Translate*, Hindi↔Kannada | With *Fast* chosen, a line under the row: "Fast translates to and from English only. *Use Better (NLLB)*". The send button stays enabled and sends with *Better* after one click on the line (open point 12b) | ADR-0028 Addendum A1 | |
| Translation answer | **The translation** in the target language's font stack. Each sentence is a span, and hovering one highlights its source sentence in the question bubble. **Actions:** *Copy*; *Swap* (puts the translation in the box with *From* and *To* swapped); *Try Better* or *Try Fast*, which resends with the other engine | the `answer` event *planned* | yes |
| Progress, *Better* | **While the NLLB job runs:** "Loading NLLB-200 (fp16)…", the cold start (about 10 s), then "Sentence 3 of 5" with a bar, and *Stop*. *Fast* shows only the usual typing dots (about 0.2 s a sentence) | the job's `progress` events *planned* | yes |
| Answer footer | **The engine and model,** for example "Translate · Hindi → Kannada · NLLB-200 distilled 600M (CC BY-NC 4.0) · cold start 9.6 s · 11.2 s in all · 3 sentences". *Fast* reads "Translate · English → Hindi · MarianMT opus-mt-en-hi (+ the adapter's name) · 0.4 s". **Detection:** "found from the script" when the source was detected | `done`; `inference_requests` | yes |
| *Caption* | **An attach area** (drop, paste or browse; JPEG, PNG or WebP up to 8 MB) instead of a text box; an optional note is not sent to the model. **The answer:** the thumbnail and Florence-2's caption as it comes, with the footer "Caption · Florence-2-base · GPU · 1.1 s". *Ask about it in Auto* puts the image in *Auto*'s box | `POST /chat` with `mode: caption` *planned* | |
| Route line (*Auto*) | **"Auto → Translate (English → Hindi, Fast)"**, or "Auto → Translate (Hindi → Kannada, Better)" when it hands off to the NLLB job, which then shows its progress as above. **The answer** says what was translated and how the target was chosen ("into Hindi, as you asked") | the `route` and `handoff` events | yes |
| Asked back (*Auto*) | **When it cannot tell what to translate or into what:** "What should I translate, and into which language?" with three chips (*into Hindi*, *into Kannada*, *into English*) that resend with the choice | `details.asked` | |
| Alternative offer | **When `translator` and `llm` were each other's runner-up:** *Ask the LLM instead* or *Translate instead* under the answer | `details.alternative` | |
| GPU busy | **For *Better*:** "The GPU is in use by job_0231 (seq2seq, step 1,200 of 3,125). Try *Fast*, or again when it ends." *Fast* answers anyway unless the card is busy for it too, then the same line without *Try Fast* | `gpu_busy` | |

**States.**
- *Translate:* *detecting* (no text yet: "From" shows "—"); *loading* (Better's cold start); *translating*; *stopped* (the sentences done so far are kept, marked "stopped"); *GPU busy*; *model not pulled* ("NLLB-200 is not downloaded", with the pull command); *text too long* (the counter turns warning, and sending is disabled over 2,000); *no text* (only digits or symbols); *Hindi↔Kannada with Fast* (as above); *failed*.
- *Caption:* *no image*; *too large or wrong type*; *GPU busy*; *failed*.
- **The empty state** gains two lines, "Translate between English, Hindi and Kannada" and "Caption describes an attached image".
- **Deleting a conversation** deletes its translations and captions like any other message.

### SCR-02, the *Start pipeline* drawer and SCR-03: parallel text

| Where | Added | Source |
|---|---|---|
| Drawer, the type | **A type *Parallel text*,** described as "Sentence pairs in two languages, for translation." Its stages: ingest, clean_text, split | `GET /dataset-types` |
| Drawer, ingest | **The fields** (generated from the ingest schema):<br>• the source file (TSV, CSV, JSONL or Parquet);<br>• the source and target columns, defaulting to `src` and `tgt`, or the language codes for nested `translation` files;<br>• *Source language* and *Target language* (English, Hindi, Kannada);<br>• *Use the file's own split* with the column's name;<br>• *Sample* (a number of training pairs and a seed) under *Advanced*.<br>**A preview** of the first 5 pairs, side by side, before *Start* | `GET /schemas/stages/ingest` *planned*; `POST /pipelines/preview` |
| SCR-02, the list | **A version of this type** shows a language pill, "en → hi", beside its type | |
| SCR-03, *Rows* | **Pairs side by side** in two columns, each with its language badge and the script's font, the row number from the file, and the split. A search box finds text on either side. The row drawer shows both sides in full and their lengths | `GET /versions/{id}/rows` |
| SCR-03, *Rejected* | **The pair checks** by count, each with examples: *empty side*, *length ratio* ("41 chars against 160"), *script mismatch* ("Hindi side has 12 % Devanagari"), *too long*, *duplicate* | the version's rejection counts |
| SCR-03, overview | **Tiles:** pairs per split, mean length in characters per side, the length-ratio distribution (a histogram), and the language pair | the version's stats |
| SCR-03, actions | ***Train a model…*** on a split version of this type (below); ***Translate a sample*** opens SCR-12 in *Translate* with a random test pair, its reference shown under the answer | |

States: the type's usual ones. An ingest whose languages do not match the text's script fails at ingest with the share found ("the target column is 3 % Devanagari: is it Hindi?").

### The *Train a model* drawer and SCR-09: translation fine-tune, seq2seq from scratch

| Where | Added | Source |
|---|---|---|
| Drawer, step 2 | **Two kinds** for a split version of *Parallel text*:<br>• ***Translation fine-tune (MarianMT LoRA)***, "Adapts MarianMT en→hi to this dataset; stores a small adapter";<br>• ***Seq2seq from scratch***, "Trains a small translation Transformer from random weights, to compare with MarianMT (EVAL-1.4)".<br>**The fine-tune is greyed** with its reason when the base for the version's direction is not downloaded ("Download opus-mt-en-hi first: the command"). There is no MarianMT base for a direction such as Hindi→Kannada (Addendum A7), and then the reason says so | `GET /dataset-types`, `GET /pretrained-models` |
| SCR-09, the fine-tune form | **The form** is generated from `Seq2SeqConfig`'s schema (UI-2.3): rank, alpha, epochs, learning rate, batch size (at most 16), max tokens, seed, and an *Advanced* fold with the validation and checkpoint intervals.<br>**Fixed facts** shown as text, not fields: "opus-mt-en-hi @43211ff · LoRA on every attention · fp32 · AdamW" | `GET /schemas/seq2seq` *planned* |
| SCR-09, the scratch form | **Layers, width, heads, epochs and learning rate,** with the parameter count live ("23.4 M, of which 15.9 M is the embedding").<br>**Fixed facts** as text: "Tokenizer: opus-mt-en-hi's (61,950 tokens) · tied embeddings · pre-norm" | `POST /jobs/validate` |
| SCR-09, the estimate | **Steps, the time on this laptop** ("about 5 min an epoch of 50,000 pairs"; scratch "about 3.6 min an epoch"), VRAM about 2.7 GB, and "the GPU is free" or the job holding it | `POST /jobs/validate` |

There is no *Where to train* choice: seq2seq runs are local only in M15. States: the version not suitable (the reason), the base missing, validation errors at their fields.

### SCR-04: a seq2seq run and an NLLB job

**A seq2seq run** (a `train` job, stage `seq2seq`) is the training view with MON-3.1's Fine-tuning row:

| Region | Shows | Source | Live |
|---|---|---|---|
| Activity | "Loading MarianMT en→hi (fp32) + LoRA rank 16", "Batch 16 · 128 tokens · 3,125 steps", "Validation loss 2.91 at step 1,000 (base 3.27)", "Saving adapter". Scratch reads "Building a 23.4 M-parameter Transformer from random weights" | events | yes |
| Metric tiles | Validation loss (and the base's, for LoRA), training loss, learning rate, step time, VRAM headroom, the adapter's or model's size | progress events | yes |
| Validation chart | The validation loss over steps, the base's as a dashed line for LoRA; training loss smaller below, as v8 | `GET /jobs/{id}/history` | yes |
| Afterwards | "A translation report was queued: job_…" with a link | | |

**An NLLB `translate` job** started from chat is a one-stage job page: "Loading NLLB-200 (fp16)", the sentences done, the VRAM and host-memory peaks, and a link back to the conversation. **The report job** (`translate_compare`) shows its systems, then "Scoring 2,507 pairs · system 2 of 3", then a link to the report.

### SCR-11: translation versions and the comparison report

| Where | Added | Source |
|---|---|---|
| Version rows | **An adapter** shows "delta on opus-mt-en-hi @43211ff · 4.5 MB · trained here". **A scratch model** shows "from scratch · 23.4 M parameters · 89 MB" | `GET /models/{lineage}` |
| Adapter's page | ***Translate with this adapter***, which opens SCR-12 in *Translate* with *Fast*, the direction and the adapter chosen | |
| The translation report | **The systems' table:** BLEU and chrF per system, with the sacreBLEU signature in mono below.<br>**The difference from the base** with its 95 % interval, as a bar with whiskers, and "clearly better", "within the noise" or "worse" in words.<br>**The counts:** better, same and worse against the base.<br>**20 examples:** source, each system and the reference, with the differing words underlined in each system's line, not coloured only.<br>*Build* when there is none, *Rebuild* otherwise, and *Add a system…* (another adapter or scratch model on the same dataset) | `GET /models/versions/{id}/reports?kind=translate_compare` *planned* |
| EVAL-1.4 | **The same report** with a scratch model in it, headed "Scratch against pretrained", plus one line of reading: "Scratch: 1.1 BLEU · MarianMT: 10.8 · fine-tuned: 12.0" | as above |
| `/models`, *Downloaded* | **The four MarianMT rows and NLLB's,** each with its licence. NLLB's says "CC BY-NC 4.0 · non-commercial use" and "used by *Translate (Better)*". MarianMT en→hi's says "used by 2 adapters" (links); its *Remove* is refused while they hold weights, as SD 1.5's | `GET /pretrained-models` |

Report states: not built, building (the job's progress, about 3 min for 2,507 pairs with three systems), built, error.

### Polish (K12)

| Where | Change |
|---|---|
| Every chart (SCR-04, SCR-06, SCR-10, SCR-11, SCR-13) | **No visible change.** The chart library is pre-bundled (ADR-0028 rule 37). If the measurement sends it to lazy loading instead, each chart area shows the design system's skeleton for up to a second on first load |
| SCR-02 and SCR-07 at 1,280 px | **Columns get a priority.** Below 1,440 px the lowest ones are hidden (SCR-02: created by, the run; SCR-07: attempt, the worker), and each row's drawer shows them. A *Columns* menu brings any back for the session. No horizontal scroll at 1,280 (open point 12d) |
| Screens whose contrast was not measured | **Measured** in both themes (WCAG 2.1 AA), and fixed with existing tokens only; listed in G3's report |

### Other screens touched by v9, with no new region

- **The purge dialog** (v6) lists translation reports and seq2seq checkpoints with their bytes.
- **SCR-13**'s load and unload events include MarianMT's (in `inference`) and NLLB's (in its job), with VRAM before and after.
- **SCR-07** lists the new kind (`translate`) and filters by it; seq2seq runs are `train` jobs, shown with "seq2seq" as their kind's detail.

### v10: every language the translators know (M15 part 1b)

**Source.** [ADR-0028](decisions/ADR-0028-translation-and-seq2seq.md) Addendum B and OC-28 (accepted 2026-12-12, at the owner's request). This revision changes SCR-12's *Translate* row only. There is no new screen, and no new token beyond fallbacks in `--font-script`.

| Region | Changed | Source | Live |
|---|---|---|---|
| *From* and *To* | **Searchable menus** (a combobox: type to filter by name or code; arrow keys and Enter to choose).<br>• **With *Fast*:** its six languages, English, Hindi, Kannada, Malayalam, Tamil and Telugu. Each shows the model card's BLEU in its tooltip ("opus-mt-en-dra · Tatoeba BLEU 13.1 into Malayalam").<br>• **With *Better*:** a group "Measured here" (English, Hindi, Kannada), then "All NLLB languages" (202 entries, A to Z, by English name). Each entry shows its name and, in mono, its code ("Marathi `mr`", "Acehnese (Arabic script) `ace_Arab`").<br>The *To* menu leaves out the chosen *From* | `GET /translate/languages` *planned*: each engine's languages with name, code, script and measured flag | |
| *From*, detected | **As v9 for a script one language uses** ("Tamil (detected)").<br>**For a shared script:** the script's default, marked so: "English (detected from Latin script)", with the line under the row "Many languages use this script: choose *From* if it is another one". Choosing *From* by hand removes the line | rule B3 | the detection, as the person types |
| A direction *Fast* lacks | **v9's Hindi↔Kannada line, widened:**<br>• for a language *Fast* lacks: "Fast does not translate Marathi. *Use Better (NLLB)*";<br>• for two non-English languages *Fast* has: "Fast translates to and from English only. *Use Better (NLLB)*".<br>One click on the line switches to *Better* and sends, as v9 | rule B1 | |
| Switching engine | **From *Better* to *Fast*:** a chosen language *Fast* lacks is kept and the line above shows; nothing is changed silently | | |
| Answer and footer | **As v9.** The footer names the direction by the languages' English names. An answer in a language not measured here adds "not measured here" after the model's name | `done` | yes |
| Text | **The script's font:** `--font-script` gains fallbacks: the system's fonts first ("Nirmala UI" for Indic scripts, "Segoe UI" for others), then Noto Sans where installed. Nothing is downloaded; a script the system cannot draw shows as boxes. Right-to-left languages (Arabic, Hebrew, Urdu and others) set `dir="rtl"` on the question and answer text | | |

**States added:** the menu filtered to nothing ("No language matches 'xyz'"); a shared script detected (the line above); a language *Fast* lacks (the line above); the language list loading or failed (the menus show English, Hindi and Kannada only, with "Languages could not be loaded").

**Not changed:** *Auto* (its route line and asking back keep English, Hindi and Kannada); *Caption*; parallel text on SCR-02 and SCR-03.

### v11 (approved 2026-12-23): fine-tuning you set up yourself, and the seq2seq structure

**Approved by the owner on 2026-12-23**, with the recommended option in each of open point 14's choices; the seq2seq structure frames (F–H) are built as the encoder–decoder template (v12), not in M15. Asked by the owner on 2026-12-23. It replaces the two seq2seq kinds above and the image LoRA's kind (v8). Mockup: `design/screens/M15-finetune_v1.html`.

**Changed by ADR-0028 Addendum D** (approved by the owner on 2026-12-23, "Approved"), to frame B of the mockup: NLLB-200 is no longer greyed. Choosing it shows S-17b's result as a warning note in step 1, LoRA is allowed (QLoRA refused with its reason), and step 2 takes any split whose two languages NLLB knows. Step 1 also ends with a fourth group, **Trained here**: the seq2seq models from scratch (method *Continue training*, which starts from the newest version and keeps the layers, width and heads) and the builder networks (method *Full fine-tune*, whose button reads "Fine-tune on the network page" and opens SCR-09's network page with `?init_from=`). A trained model has no "downloaded base" line.

**Changed at the owner's request on 2026-12-23** ("Choose the method earlier"): the method cards (LoRA, QLoRA, or for a trained model *Continue training* or *Full fine-tune*) move from step 3 (frames C and D) to step 1, above *Start from*. Choosing a method lists only that method's adapters to continue, and step 1's summary names the method. Step 3 becomes *Settings · <method>*. The settings show the model's own defaults and limits (NLLB: batch 1–4, default 4; the scratch model: its own learning rate and schedule), so "reset to" offers the value the server will use.

| Where | Change | Source |
|---|---|---|
| Drawer, step 2 | *Translation fine-tune (MarianMT LoRA)* and *Image LoRA (SD 1.5)* become one kind, ***Fine-tune (LoRA, QLoRA)***. *Seq2seq from scratch* leads to the builder | `GET /dataset-types` |
| Drawer, step 1 | *Fine-tune a model*: choose the model before the dataset | |
| SCR-09, fine-tune | Three numbered steps on one page:<br>1. **Model** and where to start in its lineage: the base, or an adapter trained here;<br>2. **Dataset**: the splits that model learns from, the others with the reason they do not fit;<br>3. **Method** (LoRA or QLoRA, a method that does not work for the model greyed with its reason) **and every setting**: adapter, target modules, training, schedule, quantisation, run | `GET /pretrained-models`, `GET /models`, `GET /config/schemas/{name}`, `POST /jobs/validate` |
| SCR-08, seq2seq | The structure as a diagram: encoder, decoder, cross-attention, repeated layers drawn once with their count, shapes and parameter counts. One template. Editable: layers, heads, feed-forward size and activation per side; width, positions and dropout for the whole model | `POST /jobs/validate`, extended |
| SCR-09, seq2seq | The structure as one line with *Edit the structure*; the training settings as now | `POST /jobs/validate` |

Kaggle/Colab bundles stay for the image LoRA, in step 3.

### v12 (approved 2026-12-23): the free-form builder, architecture templates and the model inspector

**Approved by the owner on 2026-12-23**: the free-form row first (BUILD-2.5–2.10), then the template and inspector rows (BUILD-2.1–2.4, REG-1.9, 1.10), with the draft's recommended options T-A to T-I. Asked by the owner on 2026-12-23. Requirements and milestones are in `drafts/architecture-templates-and-inspector-proposal-v1.md`; the mockup is `design/screens/SCR-08templates_v1.html`.

| Where | Change | Source |
|---|---|---|
| SCR-08, start | A gallery of the ten templates in four groups, each with its default size and the data it trains on. A template the split cannot train is greyed, with its reason | `GET /model-specs/templates` *planned*, `GET /dataset-types` |
| SCR-08, builder | A *Template* and *Start from* selector (known models' shapes). The left panel has whole-model fields, the right the selected block's fields by section. The diagram is generated: a repeat drawn once with ×N, links between columns (memory, skips, generated images, image vector). The summary shows trainable, active (MoE), frozen and fixed parameters, and weights, gradients and AdamW. Over §5 or the card is a problem: the design saves, it does not train | `POST /model-specs/validate`, extended |
| SCR-08, free form (`design/screens/SCR-08freeform_v1.html`) | **Layers:** the library by group, searchable, with your blocks first. **Graph:** any graph without cycles, several inputs and outputs, named ports, shapes on edges, blocks ×N, routes in blue, outputs in green. **Inspector:** every field, plus init, freeze, shared weights and precision. **Views:** *Canvas*, *List* (the keyboard path) and *Code* (generated PyTorch and the spec). Problems are listed with one-click fixes. A block editor shows the block's graph, its exposed fields, each use and where it is used | `POST /model-specs/validate`, extended; the block library *planned* |
| SCR-11, *Downloaded* | *Inspect* on each row, and a list of files in `.\inspect\` | `GET /pretrained-models/{name}/inspect` *planned* |
| SCR-11, inspect page | Files and metadata; each config key and the template field it fills; the parameter check (template against headers, tied tensors explained); tensors grouped by repeated name; the template's diagram, read only, or a module tree from tensor names; *Open in the builder…*. Refused files (pickle, oversize headers) give their reason | the same |

### v13 (approved 2026-12-26): Architecture eligibility gate & seq2seq inside the builder

**Requested by the owner on 2026-12-26.** Moves *Seq2seq from scratch* out of the *Train a model* drawer into the **Network** builder path, and adds an explicit **Architecture eligibility gate** between choosing a dataset split and entering the template editor or free-form canvas so every datatype and dataset shows which architectures fit, which one is recommended, and *why* every other architecture cannot be chosen for that split.

| Where | Change | Source |
|---|---|---|
| *Train a model* drawer, step 2 | **Three kinds** only: *Network*, *Classical*, and *Fine-tune (LoRA, QLoRA)*. The separate *Seq2seq from scratch* radio is removed: *Network* is now **enabled for `parallel_text`** (as well as `labelled_images`, `tabular`, `labelled_text`, and `image_caption`). Selecting *Network* shows "Next: choose an architecture in the builder" and opens SCR-08 at the **Architecture gate** (`/models/build?version=…`) | `GET /dataset-types`, `GET /model-specs/templates?dataset_version=…` |
| SCR-08, **Architecture eligibility gate** (new default entry when a split is selected) | **1. Dataset context strip:** dataset slug, split version ID (mono), datatype badge, and dataset facts (e.g. for `iitb50k`: `English → Hindi · 50,000 train / 520 val / 2,507 test · MarianMT vocab 61,950`; for `cifar10`: `image 3×32×32 · 10 classes`; for `wine`: `13 features · classification, 3 classes`; for `coco10k`: `image + caption`), with *Change split…*.<br>**2. Saved-draft banner (when a draft exists for this split):** offers *Resume draft* without hiding the gate (open point 15b).<br>**3. Eligible for this split (top section):** shows the **Recommended** architecture first with a clear `Recommended` badge (icon + text) and a one-line explanation of *why* it fits this dataset (e.g. *Encoder–Decoder* for `parallel_text`), followed by any other eligible templates (plus **Classic v1** where applicable) and **Free-form canvas** ("Build any acyclic graph from the 112-layer library").<br>**4. Not eligible for this split (separated section below, with count):** lists every ineligible template with an explicit `Not eligible` badge (icon + text, never colour alone) and a **dataset- and datatype-specific reason** naming what the template needs vs. what this split holds (e.g. *"Needs labelled images (e.g. CIFAR-10); `iitb50k` is parallel text (`en → hi`)."* or *"Needs bounding boxes or masks, which Stratal does not ingest yet."*). See open point 15a for *Design only →* access | `GET /versions/{id}`, `GET /model-specs/templates?dataset_version=…` (extended with `recommended`, `recommended_reason`, and dataset-aware `incompatible_reason`) |
| SCR-08, **Encoder–Decoder template & free-form for `parallel_text`** | Selecting *Encoder–Decoder* for a `parallel_text` split (such as `iitb50k`) opens the interactive template builder pre-populated with that split's language pair and tokenizer vocab (e.g. `opus-mt-en-hi` 61,950 tokens if pulled, or train word vocab fallback). Shows the full live **Encoder ×N / Decoder ×N structure diagram** (cross-attention memory link, tied embeddings, shapes, per-block & total parameter counts) + keyboard **List** view, lets the user edit every parameter and toggle (`vocab`, `ctx`, `d`, `pos`, `norm`, `tie`, `enc`, `dec`, `heads`, `ff`, `mlp`, `bias`), lets them click **Open in free-form** to edit the full v2 graph freely (112 layers, blocks, code view, JSON import/export), and lets them click **Continue to training** → SCR-09 | `POST /model-specs/templates/encdec/build`, `POST /model-specs/validate` |
| SCR-09, training run setup | Receiving a v2 `encdec` (or free-form `parallel_text`) spec from SCR-08 configures and starts training (see open point 15c for wiring `parallel_text` into `build/io.py` and `train/stage.py`) | `POST /jobs/validate`, `POST /jobs` |

**Eligibility matrix shown by the gate (per datatype):**

| Datatype | Recommended | Other eligible | Example ineligible reasons |
|---|---|---|---|
| `parallel_text` (e.g. `iitb50k`) | **Encoder–Decoder** ("Paired source → target sequences with cross-attention; matches EVAL-1.4") | Free-form | ViT / CNN / UNet / DiT / GAN: *"Needs images; `iitb50k` is parallel text (`en → hi`)."* · Decoder / MoE: *"Needs a single text stream (`text_corpus`); `iitb50k` is paired source→target sentences."* · Encoder: *"Classifies single texts; `iitb50k` maps source sentences to target sentences."* · Multimodal: *"Needs image–caption pairs; `iitb50k` has no images."* |
| `labelled_images` (e.g. `cifar10`) | **CNN / ResNet** (in *classify* mode) | Vision Transformer (ViT), Classic v1 CNN/MLP, Free-form | UNet / DiT / GAN: generative image tasks not yet wired in training (or shown eligible as design-only until M18) · Language templates: *"Needs text tokens; this split holds 3×32×32 labelled images."* · Multimodal: *"Needs image captions; these images have class labels only."* |
| `image_caption` (e.g. `coco10k`) | **Multimodal (Image + Text)** ("Dual image + caption inputs with contrastive / caption heads") | Free-form (e.g. `image_text_moe`) | Labelled-image classifiers (ViT, CNN): *"Needs class labels; `coco10k` has captions, not classes."* · Language templates: *"Needs text-only data; `coco10k` pairs images with captions."* |
| `labelled_text` | **Transformer Encoder** ("Encodes token sequences into a class prediction") | Classic v1 MLP/RNN, Free-form | Vision & generative templates: *"Needs images; this split holds labelled text tokens."* · Encoder–Decoder: *"Needs paired source→target sentences."* |
| `tabular` (e.g. `wine`) | **Classic v1 MLP** (or **Free-form**) | Free-form (plus hint: *"For trees, SVMs or boosting, use Classical in the Train drawer."*) | Vision, Language, Generative & Multimodal templates: *"Needs images or token sequences; `wine` is a 13-feature table."* |
| `text_corpus` / `instruction_pairs` | *(Design-only note until M17)* **Transformer Decoder** / **MoE** (if eligible for design-only) | Free-form | Clear notice naming M17 tokenizer/LM training when no direct training loop exists yet |

**States of the Architecture eligibility gate:**
- *Populated:* dataset context strip + Eligible/Recommended section + Not eligible section with count and dataset-specific reasons.
- *Empty (no split selected, e.g. visiting `/models/build` directly):* prompt bar "Pick a dataset split to check which architectures can train on it, or browse all 10 templates in design mode" + dataset/split pickers + all 10 templates browsable with "Select a split to check training eligibility".
- *Loading:* skeleton cards for the dataset strip and the two sections while `GET /versions/{id}` and `GET /model-specs/templates` resolve.
- *Error:* `ErrorState` with `code`, `detail`, `suggested_action` and *Retry*, keeping the selected split.
- *Missing tokenizer notice (for `parallel_text` when the direction's MarianMT model is not pulled):* inline info callout on the Encoder–Decoder card explaining whether it falls back to a train-split word vocabulary or needs `models pull`.

**Keyboard & accessibility:** All cards are focusable buttons in logical DOM order (Recommended → Eligible → Not eligible), status badges always combine icon + text (never colour alone), and both dark and light themes meet WCAG 2.1 AA contrast.

### v14 (proposed for Gate 1 review): M17 — Language modeling from scratch

**Source.** M17 kickoff plan (approved 2026-12-26) and [ADR-0031](decisions/ADR-0031-language-modeling-from-scratch.md). Adds the UI for `DATA-4.9`, `RUN-1.16`, `RUN-1.21`, `LLM-6.1`, and `EVAL-1.7` using existing screens and tokens only (no new top-level navigation item).

| Where | Change | Source | Live |
|---|---|---|---|
| *Start pipeline* drawer (`text_corpus`) | A target switch for *Text corpus*: **RAG index** (`ingest → clean_text → chunk → index`, default) or **Language modeling** (`ingest → clean_text → split → train_tokenizer`). Choosing *Language modeling* shows the `split` and `train_tokenizer` config forms (`kind: bpe\|unigram`, `vocab_size`, `min_frequency`, `max_length`, `seed`) | `GET /dataset-types`, `GET /config/schemas/train_tokenizer` | |
| SCR-03, *Tokenizer* tab (on `train_tokenizer` versions) | **Summary tiles:** kind (`Byte-level BPE` / `Unigram`), vocab size, compression (`bytes / token`), fertility (`tokens / word`), `<unk>` rate, packed train/val/test token counts and UTF-8 bytes.<br>**Token length distribution:** histogram + quantiles (p50, p90, p95, max) with table view.<br>**Try tokenizing a sample:** input box showing colour-coded + bordered token chips with token IDs in mono (never relying on colour alone) and exact token count + bytes/token | `GET /versions/{id}`, `POST /versions/{id}/tokenize-sample` | on edit (debounced) |
| SCR-04, LM & MoE training runs | **Metric tiles:** validation perplexity (`PPL`), bits-per-byte (`BPB`), training loss, tokens/s, learning rate, VRAM headroom.<br>**MoE router health card** (shown whenever the spec has a `TopKRouter`/`MoEFFN`): normalized routing entropy (`0–1`), max expert load, dead-expert count (warn pill if `> 0`), auxiliary loss, and a live per-expert load bar chart (with table view).<br>**Sample completions card:** latest periodic generation from the fixed validation prompt with a step slider back to step 0 (matching M14's sample slider pattern) | job stream progress events, `GET /jobs/{id}/history` | yes |
| SCR-11, *Try it (Generate)* panel (on trained LM/MoE versions) | Replaces image/record *Try it* for `language_modeling` versions: prompt textarea, decoding controls (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_new_tokens`, `seed`), **Generate** / **Stop** button, streaming completion output box, and footer (`device`, `prompt → generated tokens`, `tokens/s`, `load_ms`, `stopped_by`). Deleted weights show `409 weights_deleted` + *Re-train* | `POST /models/{id}/generate` | streams SSE |
| SCR-11, *LM evaluation report* (`lm_eval`) | **Metrics tiles:** Test NLL, Perplexity, **Bits-per-byte (BPB)** (highlighted as primary cross-tokenizer metric), tokens/s, peak VRAM, vocab size; plus MoE test router-health summary if applicable.<br>**Side-by-side comparison:** *Add a model…* picker listing other trained LM/MoE versions on the same corpus split, ranking systems by BPB.<br>**Held-out prefix samples:** 5 fixed test prefixes showing prompt, ground-truth continuation, and each system's completion | `GET /model-versions/{id}/reports?kind=lm_eval`, `POST /model-versions/{id}/reports` | builds via job |
| SCR-12, Chat manual mode | Under *LLM* mode's model selector, adds a **Trained here (completion)** group listing trained LM/MoE versions with weights on disk (badged `base completion · not instruction-tuned`), streaming completions via `POST /models/{id}/generate` | `GET /chat/sources`, `POST /models/{id}/generate` | streams SSE |

**States (all shown in Gate 2 mockup `M17-language_v1.html`, dark & light):**
- SCR-03 *Tokenizer*: empty sample input, tokenized chips populated, loading, API error.
- SCR-04 *MoE router health*: healthy balanced experts (`entropy 0.98, 0 dead`), warning state with collapsed expert (`dead_experts: 1`, warn badge + icon), pre-step-1 loading.
- SCR-11 *Try it (Generate)* & *LM report*: idle prompt, streaming generation, `weights_deleted` / `gpu_busy` refusal, report building vs built vs error.

## 4. Later screens (outline)

Detailed at each phase kickoff, when their interfaces are specified. Listed now so the shell and the phase-1 screens leave room.

| ID | Purpose | Key data | Main actions |
|---|---|---|---|
| SCR-07 | Every job, its state and its place in the queue | Job ID, kind, state pill, dataset or model, current stage, progress, attempt, created, duration; filters by state and kind | Open; cancel; retry; pause and resume (RUN-1.2, phase 2) |
| SCR-08 | Build a model by stacking layers | Layer nodes with parameters, inferred output shapes and parameter counts; locked input and output from the dataset type (BUILD-1.3); live total parameters and memory estimate (BUILD-1.5); cross-field errors in words (BUILD-1.6) | Add, configure, reorder, remove layers; save and load templates (BUILD-1.7); continue to SCR-09 |
| SCR-09 | Configure a training run or an HPO study | Forms generated from the config schemas (UI-2.3); device choice (RUN-1.9); tunable parameters with ranges or choices (HPO-1.1); trial count and time budget (HPO-1.2) | Start run or study → SCR-04 |
| SCR-10 | Read a finished or running study | Trial table, pruned trials with their step (HPO-1.3), best config, parameter importance (HPO-1.5), the single test evaluation (HPO-1.4) | Open the best model in SCR-11; start a run from the best config |
| SCR-11 | Every trained model, its lineage, its weights and its metrics | Versions with config, dataset version, metrics, state (base / partial / trained), weights status; disk use per lineage (REG-2.11); side-by-side comparison of ≥3 models on one split (EVAL-1.3) | Pin and unpin (REG-2.5); retention dry-run and run with confirmation (REG-2.9, 2.10); re-train a version whose weights were deleted (REG-2.7); try `/predict` (REG-1.4) |
| SCR-12 | Talk to the models | Chat bubbles; assistant footer with route, latency and speed; citations for RAG answers (LLM-2.1); abstentions (LLM-2.3); generated images and translations inline | Pick a model or Auto (router); send; stop; open a citation |
| SCR-13 | The machine over time, beyond one job | Resource history, alerts with the action taken (MON-2.6, 2.7), bottleneck diagnostics (MON-3.2), load and unload events with VRAM before and after (MON-3.3), two runs overlaid (MON-4.4), trends across past jobs (MON-4.5) | Pick a time range; pick jobs to compare; open a job |
| SCR-14 | Defaults and thresholds | Sampling intervals, alert thresholds, temperature limit, stall timeout, retention defaults and overrides, theme — all as schema-generated forms | Edit and save, with validation from the API |

**Placed in v8:** remote-offload bundles (IMG-1.4) have no screen of their own: they are chosen on SCR-09, followed on SCR-04 and imported on SCR-11 (§3e, K13). *Placed in v5:* corpora and indexes are dataset versions on SCR-02 and SCR-03, and hit@k is SCR-06's retrieval report (M12 decisions 7 and 8).

## 5. Core flows

Each step names the screen, what the person does, and the call behind it. Flows 1 to 3 are phase 1; 4 and 5 are later and stay at this level until their phases.

### Flow 1 — Raw folder → versioned dataset (phase 1)

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-02 | clicks *Ingest a folder*, enters `coco10k` and `/sources/coco10k`, picks *Image–caption pairs* (v4), leaves the stages at their defaults | `POST /datasets`, `POST /jobs` (`kind: pipeline`) → `202` job |
| 2 | SCR-04 | watches the timeline: ingest → clean → preprocess (→ label, filter from M4); activity, progress, ETA, resources | `GET /jobs/{id}/stream` |
| 3 | SCR-04 | sees *completed*, the summary with peaks, and the output version | `job` snapshot |
| 4 | SCR-03 | opens the version: lineage back to raw, counts by reason, the rows, a near-duplicate group | `GET /versions/{id}`, `/lineage`, `/stats`, `/rows` |
| 5 | SCR-03 | later continues from it with a new preprocess maximum, which gives a new version ID | *Start pipeline* with `from_version` |

### Flow 2 — Version → review → eval report (phase 1)

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-03 | opens a labelled and filtered version, clicks *Start a review*, sample 50 | `POST /versions/{id}/reviews` |
| 2 | SCR-05 | decides 50 items with `a` and `r`, fixes one earlier decision, closes the session | `PUT …/items/{position}`, `POST /reviews/{id}/close` |
| 3 | SCR-05 | clicks *Build the eval report* in the summary, and lands on SCR-06 while it builds | `POST /versions/{id}/reports` → `202` job, followed on `GET /stream` |
| 4 | SCR-06 | reads rejections per stage, the CLIP distribution with the threshold, the filter rate, acceptance with its interval | `GET /versions/{id}/reports/latest` |

### Flow 3 — Job failure → diagnose → retry (phase 1; resume in phase 2)

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | any (SCR-01) | gets a toast: *job_0142 failed in label: gpu_oom*, with a link | `job` message on `GET /stream` |
| 2 | SCR-04 | reads the failure panel: code, reason, suggested action ("reduce batch size from 32 → 16"), and that ingest, clean and preprocess are kept | `job.error`, ERROR event |
| 3 | SCR-04 | opens the failed stage in the timeline: its events and the VRAM curve up to the failure | drawer: `GET /jobs/{id}/events?stage=label`, `/telemetry?stage=label` |
| 4 | SCR-04 | clicks *Retry*; finished stages show "cached", the failed stage runs again | `POST /jobs/{id}/retry` |

In phase 1 a retry reuses the stage's own config; changing a value means starting a new run from the last good version (*Start pipeline* with `from_version`, also reused). Pause and resume from a checkpoint, and stalled-job handling, join this flow in phase 2 (RUN-1.2, RUN-1.3, RUN-1.7).

**Phase 2 (v2).** A training job that runs out of memory fails with a suggested batch size and *Start again with 16* on SCR-04, which opens SCR-09 prefilled, since a training retry with the same batch would fail the same way. A job paused for heat resumes by itself below 75 °C; one paused by the person waits for *Resume*. A job with no progress for 5 minutes turns `stalled`: SCR-04's banner shows its last activity, and SCR-13 (M11) says which resource it is waiting on. A crash or a lost worker resumes from the last checkpoint, at most 5 minutes back.

### Flow 4 — Dataset → build model → train → evaluate (phase 2)

SCR-03 (pick a split version) → *Train a model* drawer (the kinds that split allows) → SCR-08 for a network (stack layers; input and output locked from the dataset type; invalid stacks blocked; a classical model skips it) → SCR-09 (training config, device, optionally an HPO study) → SCR-04 (live run: loss, metrics, VRAM, checkpoints) → SCR-10 (if HPO: best trial, one test evaluation) → SCR-11 (the registered version with test metrics; compare with others).

Step by step (v2; steps 1–3 rewritten in v3), as the phase-2 acceptance runs it on CIFAR-10:

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-02, SCR-03 → drawer | opens the split version of the CIFAR-10 dataset (`ds_f8e67211dd94`, labelled images) and clicks *Train a model…*; the drawer opens at step 2 with the version filled: *Network* is offered and *Classical* is greyed with "Classical models train on tables"; picks *Network*, then *Open the builder* | `GET /versions/{id}`, `GET /dataset-types` |
| 2 | SCR-08 | finds the dataset selects already set; stacks convolution, pooling and linear layers; input is locked at 3×32×32 and output at 10; a mismatched layer is flagged before going on | `POST /model-specs/validate` |
| 3 | SCR-09 | sees *Network* as the chosen kind; sets epochs, batch size and learning rate, leaves device on auto, clicks *Start run* | `POST /jobs` (kind `train`) → `202` |
| 4 | SCR-04 | watches loss and accuracy; pauses and resumes once | job stream; `POST /jobs/{id}/pause`, `/resume` |
| 5 | SCR-11 | finds the trained version, with its test metrics and the dataset version it came from | `GET /models/{lineage}` |
| 6 | SCR-09 → SCR-10 (M10) | tunes the learning rate in a study and reads the single test evaluation of the best trial | studies |
| 7 | SCR-11 (M11) | compares three versions on the same test split | comparison |

**A table (v3).** On SCR-11 the person clicks *Train a model…*, picks the wine dataset's split (`ds_6448d354c9c6`, tabular, classification with 3 classes), then *Classical* and *Set up the run*; SCR-09 opens in classical mode with an estimator to choose. SCR-08 is never opened.

### Flow 5 — Chat request → router → model → answer (phases 3–5)

SCR-12: the person types a request in Auto mode → the router classifies it and picks LLM, RAG, image generation, captioner or translator (LLM-3.1) → the answer streams back with its route, latency and, for RAG, citations → if the chosen model fails, the fallback answer or a clear error appears with the reason (LLM-3.2). In manual mode the person picks the model and the router is skipped.

**Manual mode, step by step (v5, M12).** On the documentation corpus `stratal-docs`, index version `ds_…` (chunk size 256):

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-12 | picks *RAG* (the latest index preselected) and asks "How are dataset version IDs computed?"; sees "Loading the LLM…" (a cold start, 3–5 s), then the answer streams with `[1]` and `[2]` | `POST /chat` (`mode: rag`, `index_version_id`): retrieval on the CPU, the lease, Ollama |
| 2 | SCR-12 | reads the footer (RAG · qwen3-1.7b · GPU · cold start 3.4 s · first token 0.9 s · 4.1 s · 98 tokens/s) and the sources, cited ones first | the `meta`, `citations` and `done` events |
| 3 | SCR-12 → SCR-03 | opens `[1]`: SCR-03 on the chunk `docs/DATA_MODEL.md#0017`, its section *Version identity*, its lineage back to the source file | `GET /versions/{id}/rows?row=` |
| 4 | SCR-12 | asks "What is the capital of Peru?"; gets "I don't know." with the nearest source and "0.38, below the threshold 0.55"; no model was asked | retrieval only |
| 5 | SCR-12 | picks *Images*, the coco10k labelled version, and types "dogs at night"; sees 10 thumbnails with similarities | `POST /chat` (`mode: images`) |
| 6 | SCR-09 → SCR-12 | starts a training run, comes back and asks in *LLM*; the answer bubble says the GPU is in use by the job (link); a question below the threshold still gets its "I don't know" | `gpu_busy`; ADR-0021 rule 4 |

### Flow 7 — Documents → index → hit@k → threshold (v5, M12)

The M12 demo's retrieval part (MILESTONES.md, M12 *Done when*).

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-02 | clicks *Ingest a folder*, picks `/sources/stratal-docs` and *Text corpus*, leaves `chunk` at 256 tokens | `POST /jobs` (`dataset_type: text_corpus`) |
| 2 | SCR-04 | watches ingest → clean_text → chunk → index; `index` says how many vectors came from the cache | job stream |
| 3 | SCR-03 | opens the index version: 1,482 chunks, their sections; clicks *Build the retrieval report* | `POST /versions/{id}/reports` (`kind: retrieval`) |
| 4 | SCR-03 → SCR-04 | continues from the clean version with `chunk_tokens` 128, which gives a second chunk and index version | *Start pipeline* with `from_version` |
| 5 | SCR-06 | reads hit@5 for both index versions in *Other index versions*, the missed questions, and the two relevance histograms | `GET /versions/{id}/reports/latest?kind=retrieval` |
| 6 | SCR-06 → SCR-14 | picks a threshold from the table and confirms *Set as the abstention threshold…* | `PUT /settings` |

### Flow 6 — Raw table → transform → train (v4, M11b)

The M11b demo on the wine table (MILESTONES.md, M11b *Done when*), from its raw version `ds_b3f4ff09de8a` (178 rows, 13 numeric features, target `cultivar`).

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-03 | opens the raw version's *Columns* tab: 13 numeric features, `magnesium` with 53 distinct values, no missing values; clicks *Transform…* | `GET /versions/{id}/columns` |
| 2 | SCR-15 | adds `drop ash`, `rename od280/od315_of_diluted_wines → od280_od315`, `set_kind magnesium → categorical` and `set_encoding magnesium → embedding`; the preview shows 12 features, `magnesium` as text (`"127"`), 0 `cast_failed` | `POST /versions/{id}/transform/preview` on every edit |
| 3 | SCR-15 → SCR-04 | clicks *Run*; watches transform → clean_table → split | `POST /jobs` (`kind: pipeline`, `from_version`, `stages.transform.operations`) |
| 4 | SCR-03 | opens the output split: the lineage reads raw → transform → clean_table → split; *Columns* shows `magnesium` categorical with *embedding*; clicks *Train a model…* → *Network* | `GET /versions/{id}/lineage`, `/columns` |
| 5 | SCR-08 → SCR-09 → SCR-04 | finds `magnesium` going through an `Embedding` in the input block and `ash` absent from the input; trains | `POST /model-specs/validate`, `POST /jobs` (kind `train`) |
| 6 | SCR-11 → SCR-03 | opens the trained version's dataset version and follows the lineage back to raw | `GET /model-versions/{id}`, `GET /versions/{id}/lineage` |

### Flow 8 — Split → image LoRA → samples → before/after → generate (v8, M14)

On coco10k's split version (`ds_…`, about 7,900 accepted train rows with Florence-2 captions); SD 1.5 pulled.

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-03 → drawer | clicks *Train a model…*, picks *Image LoRA (SD 1.5)* | `GET /dataset-types`, `GET /pretrained-models` |
| 2 | SCR-09 | keeps rank 8, 1 epoch, *This laptop*; reads "about 40 min, cache 1.4 GB, VRAM 3.4 GB"; clicks *Start* | `POST /jobs/validate`, `POST /jobs` (`kind: train`, `lora`) |
| 3 | SCR-04 | watches `encode` (about 15 min the first time), then `lora`: the validation loss against the base's dashed line, the 4 samples at steps 500, 1,000, … | `GET /jobs/{id}/stream`, `/history`, `/samples` |
| 4 | SCR-04 | pauses it at step 3,000 (a checkpoint is written), resumes later; it continues at step 3,000 | `POST /jobs/{id}/pause`, `/resume` |
| 5 | SCR-11 | opens the new adapter: "delta on SD 1.5 @451f4fe · 6.4 MB"; the before/after report builds by itself (about 20 min) | the `img_compare` report job |
| 6 | SCR-11 | reads the two CLIP tiles and the interval, the counts, the grid | `GET …/reports?kind=img_compare` |
| 7 | SCR-11 → SCR-12 | clicks *Generate with this LoRA*, types "a kitchen with a cat on the counter", gets the image in about 13 s; *Again* for another seed | `POST /chat` (`mode: generate`, `adapter_version_id`) |

### Flow 9 — The remote round trip (v8, M14; IMG-1.4, S-16)

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-09 | as Flow 8 step 2, but *Kaggle/Colab bundle*, on coco1k; clicks *Export bundle* | `POST /bundles` → the `export` job |
| 2 | SCR-04 | sees the bundle built (about 50 MB), clicks *Download bundle* | `GET /bundles/{id}/download` |
| 3 | (Kaggle or Colab) | uploads the zip, runs the README's two cells, waits for training, downloads `output.zip` | `run.py`; nothing in Stratal |
| 4 | SCR-11 | clicks *Import LoRA…*, picks the waiting bundle, uploads `output.zip` | `POST /bundles/{id}/import` → the `import` job |
| 5 | SCR-04 | watches the checks pass one by one and the smoke image appear | the job's events |
| 6 | SCR-11 | sees the adapter "trained remotely", its before/after report building | as Flow 8 steps 5–6 |

### Flow 10: parallel text → MarianMT LoRA → report → translate (v9, M15)

On IIT Bombay English–Hindi (`sources/iitb-en-hi-raw`), opus-mt-en-hi pulled.

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-02 → drawer | clicks *Start pipeline*, picks *Parallel text* and the folder; sets English → Hindi, *Use the file's own split* (column `split`), *Sample* 50,000 training pairs, seed 17; checks the 5-pair preview; *Start* | `POST /pipelines/preview`, `POST /jobs` (`kind: pipeline`) |
| 2 | SCR-04 → SCR-03 | watches ingest, clean_text and split; opens the version: 50,000 / 520 / 2,507 pairs, the rejections by reason | the job's stream; `GET /versions/{id}` |
| 3 | SCR-03 → drawer → SCR-09 | clicks *Train a model…*, picks *Translation fine-tune (MarianMT LoRA)*; keeps rank 16, 1 epoch; reads "about 5 min, VRAM 2.7 GB"; *Start* | `POST /jobs/validate`, `POST /jobs` (`seq2seq`) |
| 4 | SCR-04 | watches the validation loss fall below the base's dashed line; the report job is queued when it ends | `GET /jobs/{id}/stream`, `/history` |
| 5 | SCR-11 | opens the adapter; reads the report: BLEU 10.8 → 12.0, "clearly better", the interval, the examples | `GET …/reports?kind=translate_compare` |
| 6 | SCR-03 → drawer → SCR-11 | trains *Seq2seq from scratch* on the same version (about 18 min); *Add a system…* puts it in the report: "Scratch against pretrained" (EVAL-1.4) | the scratch run; the report job |
| 7 | SCR-11 → SCR-12 | clicks *Translate with this adapter*, types an English sentence, gets the Hindi in under a second; *Try Better* resends with NLLB (about 10 s) | `POST /chat` (`mode: translate`) |

### Flow 11: translating in chat, manual and *Auto* (v9, M15; UI-1.1)

| # | Screen | The person… | Behind it |
|---|---|---|---|
| 1 | SCR-12 | picks *Translate*, pastes a Hindi paragraph; *From* shows "Hindi (detected)"; picks *To* English, *Fast*; the translation appears sentence by sentence in about a second | `inference`'s `/translate` |
| 2 | SCR-12 | picks *To* Kannada; the line "Fast translates to and from English only. *Use Better*" appears; clicks it; sees "Loading NLLB-200…", then the Kannada | the `translate` job (Addendum A) |
| 3 | SCR-12 | switches to *Auto* and types "translate 'where is the station?' into Hindi"; the route line says "Auto → Translate (English → Hindi, Fast)" | the router's `translator` hand-off |
| 4 | SCR-12 | types "translate this" alone; gets "What should I translate, and into which language?" with three chips | `details.asked` |
| 5 | SCR-12 | picks *Caption*, drops a photo; reads Florence-2's caption; *Ask about it in Auto* | `mode: caption` |
| 6 | SCR-09 → SCR-12 | starts a training run, comes back and asks *Better* for a translation; gets "The GPU is in use by job_… Try *Fast*"; *Fast* answers | `gpu_busy`; *Fast* in `inference` |

## 6. Open points for the owner

1. **Finding jobs in phase 1.** SCR-07 is tagged phase 2 (RUN-1.1, RUN-1.2), but phase 1 already has job states, cancel and retry (CL-04). Without SCR-07 a past job is reached only from a version's "creating job" link or the shell's active-job indicator. Two options:
   - **(a)** Build a phase-1 slice of SCR-07 in M6 (list, filters, open, cancel, retry). This adds one screen to M6 and to Gate 2. *Recommended.*
   - **(b)** Keep M6 at six screens and add a "recent jobs" list to the shell's job indicator.

   **Decided 2026-11-15 by the owner: (a).** The slice shows the list with state and kind filters, opens a job in SCR-04, and offers cancel and retry. The cross-job activity log stays in SCR-04 (point 2), as approved.
2. **Where the cross-job activity log lives.** MON-4.3 needs a job filter. I put it in SCR-04 as a *This job / All jobs* switch, so it is covered by a phase-1 screen. If you choose 1(a), it could move to SCR-07 instead.
3. **`GET /system` becomes needed.** The shell's "VRAM 3.9 / 6 GB" needs the totals. It is an M2 loose end; I propose building it in M3 as plumbing so M6 is not blocked.
4. **The *Start pipeline* drawer** is the only way to start work in phase 1 and is not in SPEC's inventory. I placed it as a shared drawer of SCR-02 and SCR-03, mocked up with SCR-02 in Gate 2. Say if you want it as its own screen.
5. **Choosing the model kind after the split (v3, open for Gate 1).**
   - **(a) Drawer or screen.** A drawer shared by SCR-11 and SCR-03, like *Start pipeline*. *Recommended*: two short steps, nothing to save, and it can open over SCR-09 for *Change…*. A screen (`/train/new`) would add an address, which `/runs/new?version=` already gives.
   - **(b) The button label.** *Train a model…* (*recommended*: it names the goal, not the builder). Alternatives: *New model…*, *Start training…*.
   - **(c) From SCR-03,** open at step 2 with the version filled and *Change* back to step 1 (*recommended*), or always at step 1, prefilled.
   - **(d) Templates.** *Network* always goes through SCR-08, where templates are loaded (*recommended*: one way in). The alternative is a third line, *Network from a template*, straight to SCR-09.
   - **(e) SCR-08's dataset selects** stay changeable after being prefilled (*recommended*, as with `?version=` today), or are locked to step 1's choice.
   - **(f) *Change…* on SCR-09** reopens the drawer at step 2 and warns only when a network spec would be left behind (*recommended*). A builder draft stays in session storage either way, so the warning says whether it stays.
   - **(g) Gate order with fine-tuning (RUN-1.10, K11).** A low-fi of SCR-09 v2's fine-tuning form already exists, not yet approved (`design/screens/SCR-09v2-lofi_v1.html`, commit `7700fa3`). I propose one SCR-09 v2 gate covering both: this entry as its own low-fi file (`SCR-09v2-entry-lofi_v1.html`), then one hi-fi mockup with both. The alternative is this entry first, fine-tuning after.

   **Decided 2026-11-20 by the owner: the recommended option in each of (a) to (g)** ("Approved"). A drawer; *Train a model…*; from SCR-03 at step 2; *Network* always through SCR-08; SCR-08's selects stay changeable; *Change…* warns only when a spec would be left behind; one SCR-09 v2 gate, the entry's low-fi reviewed first.
6. **Tabular transforms (v4, M11b, open for Gate 1).**
   - **(a) What *Run* does.** (1) *Recommended:* a choice of two beside the button, **Through clean and split** (the default: `transform → clean_table → split`, ready to train) or **Transform only** (`until_stage: transform`, to look at the result on SCR-03 first). Training needs a split version, the demo trains on the result, and unchanged later stages are cache hits, so the default costs nothing extra. (2) Transform only, and the person continues from the output with the *Start pipeline* drawer: one more step for the common case. (3) A select of the last stage: the same as (1) with a third option nobody needs (stopping after `clean_table`).
   - **(b) Editing a transform later.** *Recommended:* on a version a transform made, or one downstream of it, SCR-03 offers *Edit the transform…*, which opens SCR-15 on the raw version with those operations loaded (`/versions/{raw}/transform?from={version}`). Running the edited list makes a new version beside the old one, as K2 says. The alternative is to start again from the raw version each time, retyping the list.
   - **(c) The columns at each step.** A column field lists the columns as they are at that operation's step (after a rename, the new name). *Recommended:* the preview response also returns `steps`, one per operation: the columns after it and what it did on the sample (rule 28's report, on the sample rows). This adds a field to the response rule 32 describes, recorded in the addendum's *As built*, and keeps the logic in the stage's code (K8). The alternative computes the columns in the browser, a second copy of the rules that could disagree with the stage.
   - **(d) What the *Columns* tab counts.** *Recommended:* accepted rows, the ones a model trains on, as the Distributions tab's "here (accepted rows)" does; the summary line says so, and names how many rows are not counted. Alternatives: all rows; or a switch between the two.
   - **(e) The *Start pipeline* drawer.** *Recommended:* it does not offer `stages.transform`; operations are written on SCR-15 only, where they are checked and previewed. The alternative shows the operations as a generated form in the drawer too, with no preview. (The drawer's own bugs are a separate item, not part of M11b.)

   **Decided 2026-11-24 by the owner: the recommended option in each of (a) to (e)** ("Approved"). *Run* offers *Through clean and split* (the default) or *Transform only*; *Edit the transform…* on transformed versions and their descendants; the preview returns `steps` (recorded in Addendum B's *As built* when built); the *Columns* tab counts accepted rows; the *Start pipeline* drawer does not offer the operations.
7. **The *Start pipeline* drawer, type first (v4 amendment, M11b, open for Gate 1).**
   - **(a) Stopping early, or each stage on its own.** I checked whether a stage can run without the one before it, and in general it cannot: the stages are a chain. `label` captions the files `preprocess` wrote (`derived_sha256`); `filter` reads `label`'s captions and CLIP scores; an image–caption `split` stratifies on the CLIP score; `tokenize` must follow the `split`, since its vocabulary comes from train; and the clean stages are the duplicate checks that keep one record out of two splits (DATA-2.1, ADR-0019 rule 5), so skipping one breaks a guarantee rather than failing. The one stage that can be left out on its own is `transform`, which runs when it has operations (rule 25).
     - (1) *Recommended:* **keep `until_stage`**, with no API change, and draw it for what it is. The stage list is a chain with one *Stop after* choice: each row has a radio "Stop after this stage" (the last stage by default), and the stages after the chosen one read "not run", dimmed. There are no checkboxes, so nothing unticks behind the person's back, and one line says why the order is fixed ("Each stage reads the one before it"). `transform` is the only stage with a switch of its own (7c).
     - (2) A list of stages in the API (`stages_to_run`) instead of `until_stage`, each stage declaring what it needs, a gap refused naming the missing stage ("label needs preprocess's files"); checkboxes in the drawer, each on its own, would show that refusal on the row. It is more API and more tests for a choice refused in almost every case; all it adds over (1) is running a stage without its clean stage, which the guarantees above rule out.
     - (1) differs from the scope's wording "each optional stage ticked on its own, as far as the API allows" (MILESTONES.md, M11b) only in that the one optional stage is `transform`; the chain stops at one point.
   - **(b) Where the drawer gets a type's stages.** *Recommended:* `GET /dataset-types` gains, per type, `stages` (its order, each with `optional`) and `source` (one line on what its folder holds). Fields are added, none renamed (ADR-0011), and the order comes from the same `PIPELINE_ORDERS` the API runs, so the drawer cannot disagree with it. The alternative writes the orders into the frontend, a second copy.
   - **(c) `transform` in the drawer** (the scope: the stage reachable from the drawer), without the drawer writing operations (6e). *Recommended:* the tabular chain shows `transform` between `ingest` and `clean_table` with a switch, off by default. From a folder it cannot be switched on and says "Runs on the raw version once it exists: stop after ingest, then *Transform…*", with *Stop after ingest* as a one-click shortcut. From a raw tabular version, switching it on closes the drawer and opens SCR-15 for that version, where the operations are written and *Run* goes on through `clean_table` and `split` (6a). The alternative is a link only, with no switch.
   - **(d) The type from a folder.** *Recommended:* required, with no default and no guess, since `GET /sources` reports only a file count. The alternative guesses from the files (one `.csv` → *Tabular*), which needs `GET /sources` to report extensions.

   **Decided 2026-11-24 by the owner: the recommended option in each of (a) to (d)** ("Approved"). `until_stage` kept, drawn as one *Stop after* choice with later stages "not run", `transform` the only stage with its own switch; `GET /dataset-types` gains `stages` and `source`; `transform` reachable from the drawer through SCR-15 (a raw table version) or *Stop after ingest* (a folder); the type required, no default, no guess.

8. **Phase 3's screens (v5, M12, open for Gate 1).**
   - **(a) Sessions.** *Recommended:* conversations are kept (ADR-0021 rule 9's `chat_sessions`) and listed on the left, titled by their first question; a session can be deleted, with a confirmation. The alternative is one conversation per visit, nothing listed (the requests' timings are stored either way, for NFR-6).
   - **(b) What context each mode sends.** *Recommended:* *LLM* sends the last turns of the session, up to 1,000 tokens, so a follow-up question works; *RAG* answers each question alone, retrieving on that message only, so its citations always match the sources of that answer; *Images* uses the message only. The alternative sends the history in *RAG* too, which makes "what about X?" work but lets an answer draw on an earlier answer's sources without citing them.
   - **(c) Citations.** *Recommended:* the `[n]` markers in the text are links, and the sources are listed under the answer, cited first (as above). The alternative is a side panel of sources beside the conversation, which takes width from the answers on a 1280 px screen.
   - **(d) Image search.** *Recommended:* a third mode of SCR-12, *Images*, with the labelled version chosen in the composer; in M13 the router sends "show me pictures of…" there. The alternative is its own screen, or a search box on SCR-03.
   - **(e) Setting the threshold.** *Recommended:* from SCR-06's threshold table, with a confirmation that states what it does, and on SCR-14 like every setting. The alternative is SCR-14 only, typing the value read off SCR-06.
   - **(f) Stopping an answer.** *Recommended:* *Stop* and `Esc` cancel the stream; the partial answer is kept and marked "stopped"; the request is stored with status `stopped`. The alternative discards the partial answer.
   - **(g) Gate 2 order.** *Recommended:* SCR-12 first (low-fi, then hi-fi), then SCR-03 for corpora, then SCR-06's retrieval report; the drawer's two new types and SCR-14's section follow their screens' existing patterns and are shown in the SCR-03 and SCR-06 mockups rather than gated on their own. The alternative gates each of the five.

   **Decided 2026-11-27 by the owner: the recommended option in each of (a) to (g)** ("Approved"). Sessions kept and listed, deletable with a confirmation; *LLM* sends the last turns up to 1,000 tokens, *RAG* and *Images* the message only; `[n]` links with the sources under the answer; *Images* a third mode; the threshold set from SCR-06 with a confirmation, and on SCR-14; *Stop* keeps the partial answer, marked "stopped"; Gate 2 in the order SCR-12, SCR-03 for corpora, SCR-06's retrieval report.

9. **M12c's controls (v6, open for Gate 1).**
   - **(a) Selecting a version selects its later versions.** *Recommended:* yes, shown checked and disabled, since they go with it anyway (INV-03); the warning lists them again. The alternative leaves them unchecked and lists them only in the warning.
   - **(b) Versions grouped by run by default.** *Recommended:* on, with a switch back to the flat list. The alternative is off by default.
   - **(c) Selecting chats.** *Recommended:* a *Select* button turns the checkboxes on, so a click still opens a conversation. The alternative shows the checkboxes always, in a narrow list.
   - **(d) Typing a phrase.** *Recommended:* only for whole datasets and whole models, like retention's typed phrase today, in the form `delete 2 datasets` or `delete 8 versions` (a model's name holds a " · ", awkward to type); versions, jobs, chats and downloaded models (which can be pulled again) are confirmed with the button. The alternative types a phrase for every deletion.
   - **(e) Gate 2.** One hi-fi sheet of the controls in place on each screen (`M12c-controls_v1.html`) and the `/models` hi-fi (`SCR-11models_v1.html`), no low-fi (the owner's choice, 2026-11-29).

   **Decided 2026-11-29 by the owner: the recommended option in each of (a) to (d)**, and (e) as chosen ("Approved"). Later versions selected with a version, shown checked and disabled; grouped by run by default; *Select* for chats; a typed phrase only for whole datasets and models.

10. **M13's additions (v7).**
   - **(a) The default mode.** *Recommended:* *Auto* for a new chat, the last mode used afterwards. The alternative keeps *LLM* as the default.
   - **(b) Correcting the router.** *Recommended:* *Answer with…* on an *Auto* answer. The alternative has the person change the mode and type again.
   - **(c) Tool results.** *Recommended:* folded under the answer. The alternative shows them open, which pushes the answer up the page.
   - **(d) RAG without the LLM.** *Recommended:* in *Auto* only, so manual *RAG* keeps its clear `gpu_busy`. The alternative does it in both.
   - **(e) Gate 2.** Straight to hi-fi (kickoff, 2026-12-01): `SCR-12auto_v1.html` first, then one sheet `M13-sheets_v1.html` for SCR-03 and SCR-06. Each shows all its states in both themes.

   **Decided 2026-12-01 by the owner: the recommended option in each of (a) to (e)** ("Approved, all three"). *Auto* by default for a new chat; *Answer with…*; tool results folded; RAG's sources without the LLM in *Auto* only; straight to hi-fi.

11. **M14's additions (v8).**
   - **(a) Where a bundle's result is uploaded.** *Recommended:* *Import LoRA…* on `/models`, listing the bundles waiting, as K13 planned; SCR-09 only counts them, with a link. The alternative puts the upload on the export job's page in SCR-04, which is harder to find days later.
   - **(b) Samples on SCR-04.** *Recommended:* the latest sample step, with a slider back through earlier ones (step 0 is the base). The alternative shows every sample step at once, a long grid on a 7,900-step run.
   - **(c) The training loss.** *Recommended:* shown, smaller, below the validation loss, labelled "noisy", since S-15 showed it says little; the validation loss is the main chart. The alternative hides it.
   - **(d) Generation settings in chat.** *Recommended:* behind *Settings…*, with only the number of images always visible, so *Generate* looks like the other modes. The alternative shows seed, steps and guidance always.
   - **(e) Renaming *Images* to *Search images*.** *Recommended:* yes, as K13 says, so *Search images* and *Generate* cannot be confused. The alternative keeps *Images*.
   - **(f) Gate 2.** *Recommended:* straight to hi-fi, as for M13 (additions to approved screens): `SCR-12generate_v1.html` first, then `SCR-04finetune_v1.html` (the fine-tuning view, export and import jobs), then one sheet `M14-sheets_v1.html` for the drawer, SCR-09 and SCR-11. Each shows all its states in both themes. The alternative is low-fi first for each.

   **Decided 2026-12-04 by the owner: the recommended option in each of (a) to (f)** ("Approved"). *Import LoRA…* on `/models`, SCR-09 only counting; the latest samples with a step slider; the validation loss the main chart, the training loss smaller and labelled noisy; generation settings behind *Settings…*; *Images* renamed *Search images*; straight to hi-fi in the order SCR-12, SCR-04, then the sheet.

12. **M15's additions (v9).**
   - **(a) Seven chat modes.** *Recommended:* all seven as segments at 1,280 px and wider, collapsing into one menu (showing the current mode) at 1,024 px. The alternative groups *Generate*, *Translate* and *Caption* under a *More* segment at every width, which hides them.
   - **(b) Hindi↔Kannada with *Fast*.** *Recommended:* a line offering *Use Better*, sending with NLLB after one click. The alternatives are to switch to *Better* silently, which hides a 10 s wait, or to refuse.
   - **(c) The detected source language.** *Recommended:* shown as "Hindi (detected)" with a menu to override. The alternative asks for *From* every time.
   - **(d) Wide tables.** *Recommended:* column priorities hidden below 1,440 px, shown in the row drawer and a *Columns* menu. The alternative is horizontal scrolling, which hides the row's actions at 1,280.
   - **(e) The translation report's examples.** *Recommended:* the differing words underlined in each system's line, so the difference does not rely on colour. The alternative shows the lines plain.
   - **(f) Gate 2.** *Recommended:* straight to hi-fi, as for M13 and M14: `SCR-12translate_v1.html` first (*Translate*, *Caption*, *Auto*'s hand-off, all states), then one sheet `M15-sheets_v1.html` for the drawer, SCR-03's pairs, SCR-09, SCR-04 and SCR-11's report and rows, with the polish. Each shows all its states in both themes. The alternative is low-fi first for each.

   **Decided 2026-12-11 by the owner: the recommended option in each of (a) to (f)** ("Approved"). Seven segments, one menu at 1,024 px; *Use Better* offered for Hindi↔Kannada with *Fast*; the source detected and overridable; column priorities for wide tables; differences underlined in the report; straight to hi-fi, `SCR-12translate_v1.html` then `M15-sheets_v1.html`.

13. **M15 part 1b's more languages (v10).**
   - **(a) The language menus.** *Recommended:* one searchable combobox for *From* and one for *To*, *Better*'s grouped "Measured here" then A to Z. The alternative is a two-step choice, region first and then language, which is slower when the name is known.
   - **(b) A shared script.** *Recommended:* the script's default, marked "detected from Latin script", with a line asking to choose *From* if it is another language. The alternative asks for *From* whenever the script is shared, which adds a step to every English translation.
   - **(c) Gate 2.** *Recommended:* straight to hi-fi, one file `SCR-12translate_v2.html` with only what changes: both menus open (*Fast* and *Better*, one filtered), the shared-script line, the line for a language *Fast* lacks, a Tamil answer and a right-to-left Arabic one, the empty filter, both themes. The alternative is a low-fi first.

   **Decided 2026-12-12 by the owner: the recommended option in each of (a) to (c)** ("Approved"). One searchable menu each for *From* and *To*; a shared script's default marked and the line to choose *From*; straight to hi-fi, `SCR-12translate_v2.html`.
14. **Fine-tuning you set up yourself, and the seq2seq structure (v11). Decided 2026-12-23: the recommended option in each, (a) to (e).**
    - (a) *Which models?* **Those Stratal can fine-tune today** (four MarianMT, Qwen3-1.7B, Stable Diffusion 1.5), or wait for M16's adapters for every model type.
    - (b) *Continue an adapter?* **Yes: a run may start from an adapter version** and records it as parent. This widens RUN-1.10, which covers full weights only.
    - (c) *QLoRA on MarianMT?* **Greyed**, since a 0.3 GB base gains almost nothing, or build and measure it. LoRA on Qwen does not fit the card by estimate (7.0 GB against the 5.1 GB cap).
    - (d) *More settings:* **target modules, schedule, weight decay, accumulation and quantisation become fields.** They need addenda to ADR-0014, ADR-0026 and ADR-0028 before any code.
    - (e) *How free is the structure?* **Sizes and counts, with fixed wiring.** Free wiring of an encoder–decoder stays with M16 (BUILD-1.11).
15. **Architecture eligibility gate & seq2seq inside the builder (v13). Decided 2026-12-26 by the owner: the recommended option in each of (a) to (d) ("approved").**
    - **(a) Ineligible templates in the gate.**
      - **(1) *Recommended:*** Shown in a separate *"Not eligible for this split"* section below the eligible ones, each with an explicit `Not eligible` badge and a dataset-specific plain-language reason. The primary card action is disabled for training, with a subtle secondary **"Design only →"** button so the user can still inspect/edit/export any architecture (with *Continue to training* disabled and explaining why).
      - **(2)** Strictly non-clickable / locked whenever a split is selected (only openable when no split is chosen).
    - **(b) Landing on the gate when a builder draft already exists for that split.**
      - **(1) *Recommended:*** Always show the Architecture eligibility gate when coming from *Train a model → Network*, with a compact **"Resume your saved draft…"** banner at the top so no work is lost and the gate is never silently bypassed.
      - **(2)** Skip the gate automatically whenever a draft exists for that split.
    - **(c) Training customised / free-form `parallel_text` (`iitb50k`) graphs from SCR-08.**
      - **(1) *Recommended:*** Wire `parallel_text` (`source` + `target` token inputs using the split's pulled MarianMT tokenizer, or a train-split word vocab fallback if none is pulled) into `src/stratal/build/io.py` and `src/stratal/train/stage.py` (`GraphModuleV2` + `next_token` loss, documented in a short **ADR-0029 Addendum A** before backend code) so every customised Encoder–Decoder parameter/toggle **and** any free-form graph edit trains end-to-end on `iitb50k` through the standard `train` stage.
      - **(2)** Route unmodified `encdec` defaults to the M15 `seq2seq` stage and mark structural/free-form edits on `parallel_text` as design-only until M17.
    - **(d) Gate 2 mockup scope.**
      - **(1) *Recommended:*** Straight to one hi-fi HTML mockup (`docs/design/screens/SCR-08gate_v1.html`) covering: Frame A (*Train a model* drawer step 2 for `iitb50k`), Frame B (**Architecture eligibility gate** with dataset switcher for `iitb50k`, `cifar10`, `wine`, `coco10k`, `labelled_text`), Frame C (**Encoder–Decoder builder** for `iitb50k` with structure diagram, editable params & *Open in free-form*), and Frame D (empty, loading, error, and saved-draft states), in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi mockup.
16. **M17 language modeling UI (v14). Decided 2026-12-26 by the owner: the recommended option in each of (a) to (d) ("approved").**
    - **(a) Where the LM corpus pipeline lives in *Start pipeline*.**
      - **(1) *Recommended:*** A two-option target switch (*RAG index* vs *Language modeling*) inside *Text corpus*, keeping one dataset type for documents and reusing existing ingested/cleaned versions.
      - **(2)** A separate *Language corpus* entry in the type picker.
    - **(b) Sample completions on SCR-04.**
      - **(1) *Recommended:*** Latest step shown with a step slider back through earlier checkpoints (matching M14's image sample slider), so long runs stay compact.
      - **(2)** Show every step's text stacked in a scrolling feed.
    - **(c) Scratch LMs in SCR-12 Chat.**
      - **(1) *Recommended:*** Included in manual *LLM* mode's model selector under a *Trained here (completion)* group with a clear `base completion` badge (never routed to by *Auto*, since base models are not instruction-tuned).
      - **(2)** Keep scratch LM generation on SCR-11 *Try it* only.
    - **(d) Gate 2 mockup.**
      - **(1) *Recommended:*** Straight to one hi-fi HTML sheet (`docs/design/screens/M17-language_v1.html`) showing all 4 areas (*Start pipeline* LM branch, SCR-03 *Tokenizer* tab + sample tester, SCR-04 LM/MoE router health + sample slider, SCR-11 *Try it* + LM BPB report) and all states in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi.
17. **SCR-02 datasets run-grouping readability (v15). Decided 2026-12-27 by the owner: the recommended option in each of (a) to (d) ("approve").**
    - **(a) Run separation & stage hierarchy.**
      - **(1) *Recommended:*** Each run renders as a distinct **run card** separated by vertical spacing, with a state-coloured left accent bar, a clear run header (`job_XXXX`, status icon + badge, pipeline stage chain, timestamp, total size, *Delete run…*), and **indented stage rows** connected by a vertical **stage rail** (`●` nodes joined by a 2 px connector line) so every stage clearly belongs to its run. Toggling *Group by run* off switches back to the flat table.
      - **(2)** Single continuous table with blank spacer rows and left-padded stage cells (no separate run cards).
    - **(b) Stage order inside each run.**
      - **(1) *Recommended:*** Pipeline order **top → bottom** (`ingest` → `clean_text` → `split` → `train_tokenizer`), with the final output stage badged `output` — reads naturally along the vertical rail while keeping runs themselves newest-first.
      - **(2)** Keep newest-first inside each run (final stage at the top, `ingest` at the bottom).
    - **(c) Collapsible runs.**
      - **(1) *Recommended:*** Each run card can collapse/expand (newest 3 runs expanded by default; collapsed header still shows the stage chain, status, and final version ID), with *Expand all / Collapse all* beside *Group by run*.
      - **(2)** Always expanded (no collapse toggle).
    - **(d) Gate 2 mockup.**
      - **(1) *Recommended:*** Straight to one hi-fi HTML mockup (`docs/design/screens/SCR-02runs_v1.html`) showing multi-run cards (completed, failed/partial, CLI/no-job), collapsed/expanded states, selection cascade, flat-table mode, and empty/loading/error states in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi.
18. **M18 generative models UI (v16). Decided 2026-12-27 by the owner: the recommended option in each of (a) to (d) ("Approved").**
    - **(a) SCR-04 generative layout (GAN vs Diffusion/Flow).**
      - **(1) *Recommended:*** Reuse M14's live sample grid + step slider right beside the loss/diagnostic charts: GAN shows `G loss` vs `D loss`, `D(real)` / `D(fake)` (plus `GP` for WGAN-GP), and a 4×4 fixed-noise grid; DiT/UNet shows `train_loss` / `val_loss` / `ema_val_loss`, a 4-bucket timestep MSE bar chart (`q1..q4`), and a 2×2 (256 px) or 4×4 (32/64 px) decoded grid.
      - **(2)** Put samples on a separate tab away from the loss curves.
    - **(b) SCR-11 *Try it (Sample)* & `gen_eval` report.**
      - **(1) *Recommended:*** Place *Try it (Sample)* directly on the model version page (matching M17's *Try it (Generate)*) with sampler (`gan`/`ddpm`/`ddim`/`euler`/`heun`), steps, CFG scale, class/prompt, count (1–16), seed, EMA toggle, and PNG download; show the `gen_eval` card below with CLIP-FID, optional Inception-v3 FID, diversity, train-memorization p95, CLIP prompt score, real-vs-generated grid, and *Compare models…* table.
      - **(2)** Separate `/models/:lineage/sample` sub-page.
    - **(c) Scratch generative models in SCR-12 *Generate*.**
      - **(1) *Recommended:*** Add a *Trained here (scratch)* group in SCR-12 *Generate*'s model picker beside SD 1.5 + LoRAs, badged with family and resolution (e.g. `GAN · 64 px`, `DiT · 256 px`, `UNet · 256 px`) and showing the matching conditioning control (class dropdown, text prompt, or unconditional). Never routed to by *Auto* (SD 1.5 stays *Auto*'s default image generator).
      - **(2)** Keep scratch sampling on SCR-11 *Try it* only.
    - **(d) Gate 2 mockup.**
      - **(1) *Recommended:*** Straight to one hi-fi HTML sheet (`docs/design/screens/M18-generative_v1.html`) covering all four surfaces (SCR-08/SCR-09 generative setup, SCR-04 GAN & Diffusion/Flow live views, SCR-11 *Try it* & `gen_eval` report, SCR-12 *Trained here* generator) plus empty, loading, error, and populated states in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi.
19. **M19 dense prediction & multimodal UI (v17). Decided 2026-12-28 by the owner: the recommended option in each of (a) to (d) ("Approved").**
    - **(a) `boxes_masks` overlays on SCR-03.**
      - **(1) *Recommended:*** Render bounding boxes (color-coded + class text label, never color alone) and optional semi-transparent mask overlay directly in SCR-03's row drawer with a *Show boxes* / *Show mask* toggle, mask opacity slider, and class legend, plus a compact class-count & box-count summary strip at the top of SCR-03.
      - **(2)** Show raw box coordinates JSON only without visual overlays.
    - **(b) Live SCR-04 previews for dense & multimodal runs.**
      - **(1) *Recommended:*** Reuse M14/M18's live sample grid + step slider beside the loss/metric charts: Detection shows `loss_cls`/`loss_box`/`loss_ctr` (or `heat`/`wh`/`off`) + `val_map50` and a 2×2 predicted-vs-GT box overlay grid; Segmentation shows `loss_ce`/`loss_dice` + `val_miou` and image/GT/pred triptychs; CLIP dual shows `loss`/`val_loss`, `temperature`, `I2T`/`T2I` `Recall@1`/`@5` + retrieval strip; Captioner shows `loss`/`val_perplexity` + 2×2 image & predicted/GT caption strip.
      - **(2)** Scalar loss curves only on SCR-04.
    - **(c) SCR-11 *Try it* & `dense_eval` / `multimodal_eval` reports.**
      - **(1) *Recommended:*** Place the task-specific *Try it* panel directly on the model version page (Detection: test-image picker or upload + confidence & NMS sliders + live box overlay; Segmentation: image picker/upload + opacity slider + class area %; CLIP Dual: *Retrieve images* by text query OR *Zero-shot classify* image against candidate labels; Captioner: image picker/upload + decoding controls + generated caption & CLIP score) directly above the `dense_eval` / `multimodal_eval` report card and *Compare models…* table.
      - **(2)** Put interactive *Try it* on a separate `/models/:lineage/try` route.
    - **(d) Gate 2 mockup.**
      - **(1) *Recommended:*** Straight to one hi-fi HTML sheet (`docs/design/screens/M19-dense-multimodal_v1.html`) covering all four surfaces (SCR-02/SCR-03 `boxes_masks`, SCR-04 dense & multimodal live views, SCR-11 *Try it* & `dense_eval`/`multimodal_eval` reports, and empty/loading/error states) in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi.
20. **M19b hybrid text + image–caption VLM UI (v18). Decided 2026-12-29 by the owner: the recommended option in each of (a) to (c) ("Approved").**
    - **(a) Secondary text split & mix ratio on SCR-09.**
      - **(1) *Recommended:*** Show an optional *Hybrid VLM (Text + Image)* card on SCR-09 whenever the primary split is `image_caption`: choose an optional secondary `text_corpus` (`train_tokenizer`) or `instruction_pairs` split, `text_mix_ratio` slider (`0.0–0.9`, default `0.50`), and Mode A (*From-scratch VLM*) vs Mode B (*Pretrained CLIP + Qwen3-1.7B*, if Spike S-23 passes). Leaving secondary blank runs standard M19 image-only multimodal training.
      - **(2)** Create a separate route `/runs/new?kind=hybrid_vlm`.
    - **(b) Dual-modality telemetry & forgetting guard on SCR-04.**
      - **(1) *Recommended:*** Extend SCR-04's `M19TrainingPanels` with a 4-card KPI strip (`Text BPB`, `Text loss`, `Vision loss`, `Mix ratio`), separate `loss_text` / `loss_vision` curves, and a compact (`maxHeight: 320px`) step-slider preview showing both a text-only continuation and image-grounded prompt outputs.
      - **(2)** Show combined loss only.
    - **(c) Unified *Try it* & `hybrid_eval` card on SCR-11.**
      - **(1) *Recommended:*** Extend `M19Panel.tsx` for `task === "multimodal_hybrid"`: one *Try it* card with a prompt textarea + optional image uploader + decoding controls (`max_tokens`, `temperature`, `top_k`, `top_p`, `seed`) so users can run text-only, image-only, or image+text inference without switching tabs; below it, a `hybrid_eval` report card showing text retention (`Test BPB`, `Perplexity`, `BPB delta` + `preserved`/`mild_drift`/`degraded` badge with icon + text), vision grounding (`BLEU`, `CIDEr-D`, `CLIP`), compact (`≤320px`) sample gallery, and side-by-side comparison table.
      - **(2)** Separate Text and Vision tabs inside SCR-11.
21. **M20 adapters across pretrained families, external models, builder LoRA, and classical continuation (v19). Decided 2026-12-30 by the owner: the recommended option in each of (a) to (d) ("approved").**
    - **(a) *Add external model…* on SCR-11 (`REG-1.6`).**
      - **(1) *Recommended:*** A slide-over drawer opened from *Downloaded models* on SCR-11 with **three source tabs**:
        - **Local folder (`.\local-models\` / `.\inspect\`):** lists model folders you manually moved to Stratal on disk; click *Scan* to inspect headers/config only, review auto-detected family/role/licence/VRAM/safe-vs-skipped files, and click **Approve & Import** to stream-copy, SHA-256 verify, and make immediately ready (zero upload overhead for multi-GB models).
        - **Browse PC files:** pick any model folder (`webkitdirectory`) or files directly from your PC; runs a lightweight preflight check (filenames + `config.json` + safetensors/GGUF headers only) before streaming approved files in 1 MiB chunks into `/data/models/` and registering immediately.
        - **Hugging Face (online):** enter `repo_id` + optional `revision` → metadata-only review (zero weights downloaded before approval) → **Approve & register** (plus pull command / optional copyable `catalog.py` snippet).
        All three tabs enforce the identical NFR-8 refusals (`no_safetensors`, `pickle_disguised`, `remote_code_required`, `gated_repo`, `unsupported_architecture`, `exceeds_vram_budget`) and make approved models immediately usable in SCR-09, SCR-11, and SCR-12 Chat (for GGUF LLMs) with zero container rebuilds.
      - **(2)** Online Hugging Face `models propose` only with manual `catalog.py` edits.
    - **(b) SCR-09 setup for pretrained encoders/vision, builder LoRA, and classical continuation (`RUN-1.12`, `RUN-1.13`, `ML-1.6`).**
      - **(1) *Recommended:*** Keep SCR-09's existing flows and extend them in place: (i) *Fine-tune (LoRA, QLoRA)* step 1 adds *Text encoders* (`encoder_base`) and *Vision encoders* (`vision_base`) groups alongside *Translation*, *Language*, and *Images*, with live NFR-1 VRAM estimate & refusal banner (plus `text_column` selector when paired with a `tabular` split); (ii) builder fine-tuning (`init_from`) adds a **Method** toggle (*Full continuation* vs *LoRA adapter*, disabled with explanation when parent `≤ 1 M` params); (iii) classical training adds an optional **Continue from version (`init_from`)** selector showing a live badge (`warm_start`, `partial_fit`, or `re-fit fallback` with reason).
      - **(2)** Add separate top-level routes for encoder adapters, builder LoRA, and classical continuation.
    - **(c) SCR-11 `adapter_eval` base-vs-adapter card & adapter *Try it* (`EVAL-1.5`, `REG-1.7`).**
      - **(1) *Recommended:*** Every `RUN-1.12` and `RUN-1.13` adapter version page displays: (i) a **Base vs Adapter (`adapter_eval`)** card with side-by-side metrics, paired delta + 95 % bootstrap CI, better/same/worse bar, and transparent note if the encoder/vision base head was untrained; (ii) an interactive ***Try it*** card wired to `POST /api/v1/models/{id}/predict` (text input for `encoder_base`/`seq2seq`, image upload/picker for `vision_base`, record/text/image for builder LoRA; clear `adapter_not_servable` info callout for `llm_base`); (iii) a `warm_start` / `partial_fit` / `refit` continuation badge on classical versions.
      - **(2)** Put base-vs-adapter reports on SCR-06 only.
    - **(d) Gate 2 mockup.**
      - **(1) *Recommended:*** Straight to one hi-fi HTML sheet (`docs/design/screens/M20-adapters-external_v1.html`) covering SCR-11 *Propose a model…* (valid & refused), SCR-09 pretrained encoder/vision + builder LoRA + classical warm-start setup, SCR-04 adapter live view, and SCR-11 `adapter_eval` + *Try it* + empty/loading/error states in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi.
22. **M21 remote compute — training, fine-tuning, evaluation, batch inference, packs & folder import (v20, rev 2). Decided 2026-12-31 by the owner: the recommended option in each of (a) to (d) ("Approved"):**
    - **(a) SCR-09 *Where to train* for training & fine-tuning (`RUN-1.14`, `DATA-1.6`).**
      - **(1) *Recommended:*** Extend SCR-09's existing *This laptop* vs *Kaggle / Colab bundle* toggle across every supported PyTorch training and fine-tuning flow (scratch builder, builder `init_from` full continuation & LoRA `> 1 M`, `encoder_base`, `vision_base`, `seq2seq_base`/`translator`, `llm_base` QLoRA, adapter `init_from` continuation, and `image_lora`), adding a **Remote GPU profile** select (`T4 16 GB` default, `P100 16 GB`, `L4 24 GB`, `A100 40 GB`), live remote VRAM headroom bar + one-click smaller-setting fixes when over budget (plus T4 `fp16` auto-note and P100 4-bit refusal), and a **Data / Weights Pack** picker (`Inline in bundle`, `Reuse existing pack`, or `Export pack first`, auto-requiring a Weights Pack for full models `> 500 MB` or M20 local-only external bases). Classical ML keeps *This laptop* only with a brief note.
      - **(2)** Create a separate top-level `/remote` page duplicating SCR-09's training & fine-tuning forms.
    - **(b) SCR-03 *Export data pack…* & *Predict remotely…* batch-inference drawer (`DATA-1.6`, `RUN-1.15`).**
      - **(1) *Recommended:*** Place *Export data pack…* and *Predict remotely…* in SCR-03's version actions bar (and show existing Data Packs in a compact card with pack ID, size, SHA-256, and *Download zip*). Clicking *Predict remotely…* opens a slide-over setup drawer to pick any compatible registered model/adapter (including remote-only models `> 6 GB`), configure inference settings (`batch_size`, `max_new_tokens` / sampling steps, `seed`), pick GPU profile & packs, check remote VRAM fit, and export an `infer` bundle. Imported `remote_infer` versions appear in SCR-02/SCR-03 with a provenance banner linking source dataset version, model version, remote GPU, and spot-check result.
      - **(2)** Put batch-inference export only inside SCR-11.
    - **(c) SCR-06 & SCR-11 *Score remotely…*, *Predict remotely…*, *Fine-tune remotely…*, remote-only model guidance, `Computed remotely` badges, *Export weights pack…*, and *Import remote result…* (`EVAL-1.6`, `REG-1.8`).**
      - **(1) *Recommended:*** On SCR-11 version pages, add *Score remotely…* (pick test split + GPU profile → export `eval` bundle), *Predict remotely…* (jump to batch-inference drawer prefilled with this model), *Fine-tune remotely…* (jump to SCR-09 prefilled with `init_from` & *Kaggle/Colab bundle*), and *Export weights pack…* (for full-weight models and local-only external bases). When an imported model fits locally (`<= 5.1 GB`), local *Try it* (`/predict`) works immediately; when it exceeds local 6 GB VRAM, local *Try it* shows a calm info banner directing to *Score remotely…* and *Predict remotely…* (live remote `/predict` stays out of scope per `SPEC §5`). On both SCR-06 and SCR-11, remote evaluation reports display a **`Computed remotely`** badge (icon + text) with GPU name, library versions, `remote_run_id`, and a spot-check pill (`✓ Spot-check passed (16/16)` or `ℹ Not spot-checked · exceeds local 6 GB GPU`). Generalize SCR-11's *Import LoRA…* dialog into ***Import remote result…*** handling `train`, `eval`, and `infer` bundles with three tabs: **Upload zip (`≤ 200 MB`)**, **Drop folder (`.\imports\`, automatic pickup)**, and **Import from folder (`.\remote\<id>\`, unlimited size)** with live folder discovery and 8-step check progress.
      - **(2)** Keep separate *Import LoRA…*, *Import Eval…*, and *Import Predictions…* dialogs.
    - **(d) Gate 2 mockup (v2).**
      - **(1) *Recommended:*** Updated hi-fi HTML sheet (`docs/design/screens/M21-remote-compute_v2.html`) covering Frame A (SCR-09 *Where to train* for pretrained QLoRA/adapter fine-tuning + `init_from` builder continuation + Weights Pack + over-budget refusal), Frame B (SCR-03 *Export data pack…* + interactive *Predict remotely…* batch-inference setup drawer + imported `remote_infer` version lineage), Frame C (SCR-06/SCR-11 local-fitting vs remote-only oversized model actions + *Score remotely…* + `Computed remotely` & spot-check badges), Frame D (SCR-11 *Import remote result…* 3-tab dialog with `.\remote\` folder pickup + SCR-04 generalized `BundleView` + Colab notebook v2), and Frame E (empty, loading, and error states) in dark and light themes.
      - **(2)** Low-fi wireframe first, then hi-fi.

## Revision history

| Version | Date | Changes |
|---|---|---|
| v1 | 2026-11-15 | First version, for Gate 1 review. Approved the same day; open point 1 then decided by the owner as option (a), recorded in place |
| v2 | 2026-11-17 | Phase-2 kickoff: §3a details SCR-04 v2 (training runs), SCR-07 v2 (pause, resume), SCR-08 to SCR-11, SCR-13, SCR-14 and SCR-03's M11 additions, from the approved phase-2 plan and ADR-0014 to ADR-0016; Flow 4 in steps; Flow 3's phase-2 part. Approved by the owner the same day |
| v3 | 2026-11-20 | Choosing the model kind after the split (ML-1.1, BUILD-1.3, UI-2.1; the owner's request of 2026-11-20): the *Train a model* drawer (step 1 the split version with its type and task, step 2 the kinds it allows, *Classical* greyed with its reason off tables); SCR-03 and SCR-11 open it, replacing *Build a model…*; SCR-08's dataset selects filled from step 1; SCR-09 receives the chosen kind with *Change…* and entry rules, its empty state reworded; *Train again…*, SCR-10's and SCR-04's starts unchanged; Flow 4's summary and steps 1–3 rewritten, with a table variant; open point 5. Approved by the owner the same day, with the recommended option in each of point 5's choices. Corrected with the approval of the entry's low-fi wireframe (same day): step 1 and SCR-03's button take `tokenize` versions for labelled text as well as `split` versions |
| v5 | 2026-11-27 | Phase 3, M12 (LLM-1.1, LLM-2.1–2.4, DATA-5.3, NFR-6; ADR-0021 and ADR-0022, M12 decisions 7–9): §3b details SCR-12's phase-3 slice (manual mode *LLM*, *RAG*, *Images*; sessions, streaming answers, sources and citations, abstention, image results, the answer footer, the GPU line, its states; *Auto* hidden until M13), the *Start pipeline* drawer's two corpus types, SCR-03 for documents, chunks, indexes and instruction pairs, SCR-06's retrieval report (hit@k, other index versions, relevance against the threshold, missed questions), SCR-14's retrieval section; the inventory and navigation map; §4's *Not yet placed* updated; Flow 5's manual mode in steps; Flow 7, the retrieval demo; open point 8 (a)–(g). Approved by the owner the same day, with the recommended option in each of point 8's choices |
| v6 | 2026-11-29 | M12c, housekeeping and model choice (DATA-3.6, DATA-3.7, RUN-1.11, REG-3.1, REG-1.5, LLM-1.2, UI-1.1's slice; ADR-0024): §3c with the shared parts (row checkbox, group header, bulk bar, the generalised deletion warning, toasts, periods), the controls per screen (SCR-02, SCR-07, SCR-11's lineage page, SCR-12's sessions and composer) and SCR-11 `/models` redesigned with *Downloaded*; the inventory rows of SCR-02, SCR-07, SCR-11 and SCR-12; open point 9 (a)–(e). Approved by the owner the same day, with the recommended option in each of point 9's choices |
| v4 | 2026-11-24 | Tabular transforms (M11b, DATA-7.1–7.5; kickoff K8, ADR-0019 Addendum B rules 32–33): SCR-15, the transform editor at `/versions/:version_id/transform` (operations list generated from the stage's schema, column fields per step, the resulting schema, a 50-row preview from the stage's own code, *Run*), with its states; SCR-03's *Columns* tab for any tabular version (kind, role, encoding, missing, distinct, distribution) and its *Transform…* / *Edit the transform…* action, always opening on the raw version; the inventory row and navigation map; the screens the new stage touches without a new region; Flow 6, the wine demo; open point 6 (a)–(e). Approved by the owner the same day, with the recommended option in each of point 6's choices. **Amended the same day** at the owner's request (MILESTONES.md M11b scope, `3c9e48e`): the *Start pipeline* drawer, type first (the type before the stages, only its stages in its order, the stop, `transform` reachable, `dataset_type` always sent); the inventory's SCR-02 row; Flow 1 step 1; open point 7 (a)–(d). The amendment approved by the owner the same day, with the recommended option in each of point 7's choices |
| v7 | 2026-12-01 | Phase 3, M13 (LLM-3.1, LLM-3.2, LLM-4.1, LABEL-1.6, LABEL-1.7; ADR-0025): §3d with SCR-12's *Auto* mode, attached image, route line, fallbacks and tool results; SCR-03's refined captions; SCR-06's caption comparison; open point 10 (a)–(e). Approved by the owner the same day, with the recommended option in each of point 10's choices |
| v8 | 2026-12-04 | Phase 4, M14 (IMG-1.1–1.4, REG-1.3; ADR-0026, ADR-0027, ADR-0015 Addendum B; kickoff K13): §3e with SCR-12's *Generate* mode and *Auto*'s hand-off (*Images* renamed *Search images*), the drawer's *Image LoRA (SD 1.5)* and SCR-09's form with *This laptop* or *Kaggle/Colab bundle*, SCR-04's fine-tuning view and the export and import jobs, SCR-11's adapters, before/after report, *Import LoRA…* and dependants; the inventory rows of SCR-04, SCR-09, SCR-11 and SCR-12; Flows 8 and 9; open point 11 (a)–(f). Approved by the owner the same day, with the recommended option in each of point 11's choices |
| v10 | 2026-12-12 | M15 part 1b, more languages (TRANS-1.1, UI-1.1; ADR-0028 Addendum B, OC-28; the owner's request of 2026-12-12): §3f's v10 subsection, SCR-12's *From* and *To* as searchable menus with *Fast*'s six languages and *Better*'s 202, detection for shared scripts, the line for a direction *Fast* lacks, script fonts and right-to-left text; open point 13 (a)–(c). Approved by the owner the same day ("Approved"), with the recommended option in each of point 13's choices |
| v9 | 2026-12-11 | Phase 5, M15 (TRANS-1.1, TRANS-1.2, DATA-5.4, EVAL-1.4, UI-1.1, REG-1.3; ADR-0028 and Addendum A, ADR-0025 Addendum A; kickoff K10, K12, K13): §3f with SCR-12's *Translate* (Fast and Better engines, detection, Hindi↔Kannada, adapters) and *Caption*, *Auto*'s translator hand-off and asking back; *Parallel text* in the drawer and on SCR-02 and SCR-03; the drawer's two seq2seq kinds and SCR-09's forms; SCR-04's seq2seq run, NLLB job and report job; SCR-11's translation versions, the comparison report and the downloaded translators; the polish (charts, wide tables, contrast); the inventory rows; Flows 10 and 11; open point 12 (a)–(f). Approved by the owner the same day ("Approved"), with the recommended option in each of point 12's choices |
| v13 | 2026-12-26 | Architecture eligibility gate between choosing a dataset and selecting/editing a model architecture; moves *Seq2seq from scratch* into the *Network* builder path with recommended architecture, dataset-specific ineligible reasons, full Encoder–Decoder structure diagram + parameter editing + *Open in free-form*; open point 15 (a)–(d). Approved by the owner the same day ("approved"), with the recommended option in each of point 15's choices |
| v14 | 2026-12-26 | M17 language modeling from scratch (`DATA-4.9`, `RUN-1.16`, `RUN-1.21`, `LLM-6.1`, `EVAL-1.7`; ADR-0031): *Start pipeline* LM branch on `text_corpus`, SCR-03 *Tokenizer* tab + sample tester, SCR-04 LM/MoE perplexity + expert-load chart + sample slider, SCR-11 *Try it (Generate)* + BPB/PPL evaluation report, SCR-12 *Trained here* manual entry; open point 16 (a)–(d). Approved by the owner the same day ("approved"), with the recommended option in each of open point 16's choices |
| v15 | 2026-12-27 | SCR-02 datasets run-grouping readability: distinct run cards with state-coloured left rail, indented stage rows with vertical connector rail, chronological stage order top → bottom inside each run, collapsible run cards, and flat-table toggle; open point 17 (a)–(d). Approved by the owner the same day ("approve"), with the recommended option in each of open point 17's choices |
| v16 | 2026-12-27 | M18 generative models from scratch (`RUN-1.17`, `RUN-1.18`, `IMG-1.5`, `EVAL-1.8`; ADR-0032): SCR-08/SCR-09 dataset-aware GAN/DiT/UNet setup & Flow Matching; SCR-04 GAN & Diffusion/Flow live charts + fixed-seed sample grid slider; SCR-11 *Try it (Sample)* & `gen_eval` FID/diversity/memorization report; SCR-12 *Generate* → *Trained here (scratch)* selector; open point 18 (a)–(d). Approved by the owner the same day ("Approved") |
| v17 | 2026-12-28 | M19 dense prediction & multimodal (`DATA-5.7`, `RUN-1.19`, `RUN-1.20`, `EVAL-1.9`; ADR-0033): *Start pipeline* `boxes_masks` type & SCR-03 box/mask overlays; SCR-08/SCR-09 dense & multimodal setup; SCR-04 live box/mask overlay & retrieval/caption views; SCR-11 interactive *Try it* (Detection, Segmentation, CLIP Retrieval/Zero-shot, Captioner) & `dense_eval`/`multimodal_eval` reports; open point 19 (a)–(d). Approved by the owner the same day ("Approved") |
| v18 | 2026-12-29 | M19b hybrid text/knowledge + image–caption VLM (`RUN-1.22`, `EVAL-1.10`; ADR-0033 Addendum A): SCR-09 optional secondary text split & `text_mix_ratio` + Mode A/B card; SCR-04 dual `loss_text`/`loss_vision`/`val_text_bpb` telemetry + dual previews (`≤320px`); SCR-11 unified *Try it* (text / image / image+text) & `hybrid_eval` retention + grounding report; open point 20 (a)–(c). Approved by the owner 2026-12-29 |
| v19 | 2026-12-30 | M20 adapters across pretrained families, external model onboarding (local PC drop folder + browse PC + Hugging Face), builder LoRA, and classical continuation (`RUN-1.12`, `RUN-1.13`, `ML-1.6`, `REG-1.6`, `REG-1.7`, `EVAL-1.5`; ADR-0034): SCR-11 *Add external model…* 3-tab drawer, `adapter_eval` base-vs-adapter card, and adapter *Try it*; SCR-09 encoder/vision/llm/seq2seq adapter setup, opt-in builder LoRA (`> 1 M`), and classical `warm_start`/`partial_fit` continuation; SCR-04 adapter live view; open point 21 (a)–(d). Approved by the owner 2026-12-30 |
| v20 | 2026-12-31 | M21 remote compute (`RUN-1.14`, `RUN-1.15`, `EVAL-1.6`, `REG-1.8`, `DATA-1.6`; ADR-0035): SCR-09 *Where to train* generalized across scratch training, pretrained adapter fine-tuning, builder full/LoRA fine-tuning, and `init_from` continuation with remote GPU profiles & Data/Weights Packs; SCR-03 *Export data pack…* & *Predict remotely…* batch-inference setup drawer + `remote_infer` provenance; SCR-06/SCR-11 *Score remotely…*, *Predict remotely…*, *Fine-tune remotely…*, remote-only oversized-model guidance, `Computed remotely` + spot-check badges, *Export weights pack…*, and 3-tab *Import remote result…* with unlimited `.\remote\` folder import; SCR-04 generalized `BundleView` + Colab notebook v2; open point 22 (a)–(d); mockup v2 (`M21-remote-compute_v2.html`). Approved by the owner 2026-12-31 |
