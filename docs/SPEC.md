# Stratal — Requirements Specification

| | |
|---|---|
| Version | 0.2 (kickoff baseline) |
| Date | 2026-11-13 |
| Status | Approved by the owner at kickoff |
| Source | [SPEC-INPUT-v0.1.txt](SPEC-INPUT-v0.1.txt) — the owner's input, copied byte-for-byte |

This document is the source of truth for what Stratal must do. It restates everything in the v0.1 input and adds the clarifications approved at kickoff. Nothing from the input has been dropped. Every place where the wording differs from the input is flagged and listed in [Appendix A](#appendix-a--change-log-v01--v02).

## How to read this document

- **Requirement IDs (F-IDs).** A functional requirement is identified by its module ID, for example `DATA-2.2`. These are the IDs used in commits, tests and pull requests.
- **Acceptance criteria (AC-IDs).** Each criterion is the requirement ID plus `.AC<n>`, for example `DATA-2.2.AC1`.
- **Tags.** `[P0][1]` means priority P0, delivered in phase 1. P0 is must-have, P1 should-have, P2 nice-to-have.
- **Flags.** `⚑ CL-nn` marks text reworded from the input. `✚ CL-nn` marks text added. `⊕ CL-nn` marks duplicated input blocks merged into one. The number points at the change-log entry that shows the original wording and the reason.
- **Tests.** Every P0 requirement needs at least one automated test named with its ID (NFR-9), for example `test_DATA_2_2_near_duplicates`.
- **Owner-implemented.** Requirements marked 👤 contain core logic the owner writes (see [§9.1](#91-general-rules)). The agent supplies typed stubs and failing ID-named tests for them.

## 1. Overview

**Problem.** Building ML models involves many separate tools: data cleaning, labeling, training, tuning, evaluation and serving. Stratal is a local, end-to-end ML lifecycle platform that runs on consumer hardware. It turns raw data into versioned datasets, trains and fine-tunes models, evaluates them, and serves them through a chat UI and an engineer dashboard.

**Users.**

- End user: chats with models, generates images, translates text
- AI engineer: manages data, builds and trains models, tunes, evaluates, monitors jobs

## 2. Phases

| Phase | Scope | Done when |
|---|---|---|
| 1 | Data ops + image→text auto-labeling + eval | 10k raw images → captioned, filtered, versioned, split dataset with an eval report |
| 2 | Training runtime + model builder + classical ML + HPO | User builds a CNN in the UI, trains it on a dataset version, sees test metrics |
| 3 | LLM: caption refinement, RAG, router, tools | Chat answers grounded in the corpus, with citations; router picks the correct model |
| 4 | Text→image LoRA fine-tune | LoRA trained on the phase-1 dataset; before/after samples + CLIP score |
| 5 | Translation + full chat UI + dashboard polish | All 4 model types reachable from chat (manual + auto mode) |

**Phase-1 slice of phase-2 items** `⚑ CL-04`. Several phase-1 P0 requirements (events for every job, resumable captioning, the live job view) depend on items tagged phase 2. Phase 1 therefore delivers a thin slice of them. The tags below are unchanged, and the full requirements and their tests are still owed in phase 2.

| Tagged phase 2 | Slice delivered in phase 1 |
|---|---|
| RUN-1.1 | Job states with logged, validated transitions, for pipeline jobs |
| RUN-1.2 | Start and cancel. Pause and resume arrive in phase 2 |
| RUN-1.3 | Resumable pipeline stages (finished stages and finished caption batches are never redone). Training checkpoints arrive in phase 2 |
| RUN-1.4, RUN-1.5 | Model load/unload with a baseline check, and OOM handling, for the labeling path only |
| UI-2.1 | App shell, dataset and version list, lineage view, live job view (SCR-01 to SCR-04) |

**Phase-3 slice of phase-5 items** `⚑ CL-20`. Phase 3 is done when chat answers are grounded and cited and the router picks the model, so it delivers a slice of the chat UI. The tags are unchanged, and UI-1.1's test is still owed in phase 5.

| Tagged phase 5 | Slice delivered in phase 3 |
|---|---|
| UI-1.1 | SCR-12 in manual mode (LLM, RAG, image search) and *Auto* mode (the router) |

## 3. Functional requirements

### Module DATA — Data Operations

#### DATA-1 Ingestion

- **DATA-1.1** `[P0][1]` The system shall ingest all files from a source folder into stage 0 (raw), recording path, size, format and dimensions.
  - `DATA-1.1.AC1` 10k-file folder → stage0 manifest has 10k rows.
- **DATA-1.2** `[P0][1]` The system shall reject corrupt or unreadable files and record the reason.
  - `DATA-1.2.AC1` 5 planted corrupt files → 5 rows with status=rejected and a reason.
- **DATA-1.3** `[P1][1]` The system shall reject images below a configurable minimum size (default 256px).
  - `DATA-1.3.AC1` threshold can be changed via config; undersized images flagged.
- **DATA-1.4** `[P1][2]` The system shall ingest tabular (CSV/Parquet) and text (TXT/JSONL) sources.
  - `DATA-1.4.AC1` sample CSV and JSONL ingest without errors.

> **Approved by the owner on 2026-11-26** ("Approved … let it be automatic"; added to M11b at the owner's request, after `household_power_consumption.txt` had to be converted by hand).

  - `DATA-1.4.AC2` a table saved as delimited text (`.txt`, `.tsv`, `.dat` or `.data`, separated by `,` `;` tab or `|`) is detected automatically when a tabular source holds no `.csv` or `.parquet`: its separator and header row are detected, `?` is a missing value (as are the CSV null words in a number column, as for a CSV), and it is converted once to Parquet and ingested with the same rows and values as the same table saved as CSV. The source file is not changed. A `.txt` in a text source is still read as text.

> **Approved by the owner on 2026-11-19** ("Approve all three"; M10's open points 11–13, added to the plan at the owner's request). Before it, a labelled image's class came only from its first folder (`label_from: folder`, DATA-5.2).

- **DATA-1.5** `[P1][2]` The system shall take labelled images' classes from a CSV in the source folder that maps each image's path to its label (`label_from: {csv, path_column, label_column}`), as an alternative to class folders. Paths in the CSV are relative to the source folder. Single-label classification only: several labels per image, and a number per image, are not covered.
  - `DATA-1.5.AC1` a flat folder of images with a labels CSV ingests with each image's label from its row; an image with no row is rejected as `no_label`; a row whose file is missing, and a path listed twice, are reported in the ingest summary with their row numbers, not silently dropped.
  - `DATA-1.5.AC2` the CSV's content is part of the version's identity: the same images and CSV give the same version ID, and changing one label gives a new one.
- **DATA-1.6** `[P2][11]` 👤 A dataset version shall be exportable as a reusable **data pack** (accepted rows and referenced files plus `pack_manifest.json` with per-file SHA-256 hashes, zero rejected rows, host paths, or secrets), and a registered model's starting weights (or a local-only external base with no Hub repo) as a reusable **weights pack** (safetensors + config + SHA-256 manifest), so remote bundles can reference packs by `pack_id` and `pack_sha256` instead of duplicating GBs into each zip; `run.py` verifies every referenced pack file's SHA-256 before use. Approved 2026-12-31 (M21 kickoff).
  - `DATA-1.6.AC1` exporting the same dataset or model version produces a deterministic, rule-7-clean pack manifest; multiple bundles reference it without embedding the data/weights; and `run.py` refuses any modified, missing, or mismatched pack file before starting compute.

#### DATA-2 Cleaning & Deduplication

- **DATA-2.1** `[P0][1]` 👤 The system shall remove byte-identical duplicates.
  - `DATA-2.1.AC1` 20 planted exact copies removed.
- **DATA-2.2** `[P0][1]` 👤 The system shall remove near-duplicates using perceptual hashing with a configurable distance threshold.
  - `DATA-2.2.AC1` the same image saved at JPEG 90 and 70 → one kept.
- **DATA-2.3** `[P2][1]` 👤 The system shall detect semantic duplicates by clustering CLIP embeddings.
  - `DATA-2.3.AC1` cropped variants grouped together; report generated.
- **DATA-2.4** `[P1][2]` The system shall clean text: normalize whitespace and Unicode, and drop empty or over-length rows.
  - `DATA-2.4.AC1` planted bad rows removed and logged.

> **Clarification** `✚ CL-17`. "Remove" means excluded from the accepted set. The row stays in the manifest, marked as a duplicate with its duplicate-group ID and the kept item. This matches LABEL-1.4 ("marked with a reason, not deleted") and lets DATA-4 keep a duplicate group on one side of a split.

#### DATA-3 Versioning & Lineage

- **DATA-3.1** `[P0][1]` Each stage shall write a manifest (Parquet) containing per-row status and a content hash.
  - `DATA-3.1.AC1` every stage produces a manifest file.
- **DATA-3.2** `[P0][1]` 👤 Each dataset version shall get a version ID derived from its content hash and config hash.
  - `DATA-3.2.AC1` same input + config → same ID; any change → new ID.
- **DATA-3.3** `[P0][1]` The system shall record lineage (parent version, stage, config, timestamp) for each version.
  - `DATA-3.3.AC1` lineage can be followed from any version back to raw.
- **DATA-3.4** `[P1][1]` The system shall store versions as manifests pointing to files, not as full copies of the data.
  - `DATA-3.4.AC1` a new version adds only manifest bytes plus any new files.
- **DATA-3.5** `[P2][2]` The system shall show a diff between two versions (rows added/removed/changed).
  - `DATA-3.5.AC1` diff report lists the changes correctly.
- **DATA-3.6** `[P1][2]` `⚑ CL-19` The user shall be able to delete datasets and dataset versions permanently, after a dry run that lists what goes. A version's later versions go with it; a version any model or study was trained or tuned on is refused, with those listed, until they are deleted first; files no remaining version, index or vocabulary uses are removed, and the bytes freed are reported ([ADR-0024](decisions/ADR-0024-deleting-data.md)).
  - `DATA-3.6.AC1` after a purge, INV-02, INV-03 and INV-04 hold, a blob another dataset still uses is kept, and the plan's bytes are freed.
  - `DATA-3.6.AC2` a version a model was trained on is refused, and so is every selected version above it.
- **DATA-3.7** `[P2][2]` `⚑ CL-19` SCR-02 shall group a dataset's versions by the run (job) that made them, so one ingest → clean → … cycle reads as one group.
  - `DATA-3.7.AC1` versions made by one pipeline job share a group, whose header names the job and its stages.

#### DATA-4 Train/Val/Test Splits

> **Approved by the owner on 2026-11-15** (draft v1, written by the agent at the owner's request: [drafts/DATA-4_v1.md](drafts/DATA-4_v1.md), which also gives the reasoning and measurements). It answers the four questions the input set: stratification without class labels (DATA-4.3), duplicates and near copies on one side (DATA-4.2, DATA-4.8), stability when rows are added (DATA-4.5), and the place of the split relative to the filter and the review (DATA-4.1, DATA-4.7). The manifest gains `split_group` and `split_stratum` (DATA_MODEL.md).

- **DATA-4.1** `[P0][1]` 👤 The system shall assign every accepted row of a filtered version to exactly one of `train`, `val` and `test`, in configurable proportions (default 0.8 / 0.1 / 0.1), in a `split` stage that runs after `filter` and before `evaluate`. Rows that are not accepted get no split.
  - `DATA-4.1.AC1` on the COCO 10k version, every accepted row has a split and no other row has one, and each split's row count differs from its target by less than the size of one split group.
  - `DATA-4.1.AC2` proportions that are negative or do not sum to 1 are refused with `validation_error`.
- **DATA-4.2** `[P0][1]` 👤 Rows that show the same picture or the same moment shall land in the same split (leakage prevention). Accepted rows are joined into split groups when they share a duplicate group (CL-17) or their perceptual hashes are within a configurable leakage distance (default 12 bits, wider than the dedupe threshold of 8). Each group is assigned as a whole.
  - `DATA-4.2.AC1` planted near pairs (re-encoded, resized, and shots of one scene at 10 to 12 bits) always land in the same split.
  - `DATA-4.2.AC2` on the COCO 10k version, an independent all-pairs check finds no two rows within the leakage distance in different splits.
- **DATA-4.3** `[P0][1]` 👤 The split shall be stratified on row attributes, since image–caption rows have no class label. The stratum keys are configurable from: CLIP-score quartile, image orientation (landscape, portrait, square), and top-level source folder. The default uses all three.
  - `DATA-4.3.AC1` in every stratum, each split's row count differs from its target share by less than the size of one split group.
- **DATA-4.4** `[P0][1]` 👤 Splits shall be reproducible: the same parent version, configuration and seed always give the same assignments and the same version ID. The seed and the earlier split it continues (DATA-4.5) are recorded in the version's config (NFR-4).
  - `DATA-4.4.AC1` running the split twice gives identical manifests and version IDs; a different seed changes the assignments and the version ID.
- **DATA-4.5** `[P0][1]` 👤 A new version shall keep existing assignments. The split stage continues the dataset's most recent split made with the same proportions and seed:
  - rows already assigned there, matched by content hash, keep their split;
  - a row that has become the kept copy of a duplicate group inherits the split of the copy it replaced;
  - only new split groups are assigned, filling each stratum towards its target.

  The one exception is a new row that joins two existing groups from different splits. The smaller group moves to the larger one's split, and every moved row is listed in the split report.
  - `DATA-4.5.AC1` split a 9,500-row version, add 500 new images and split again: all 9,500 rows keep their split, and each split is again within one group of its target.
  - `DATA-4.5.AC2` a planted image that joins a train group and a test group moves the smaller group, and the report lists exactly the moved rows.
- **DATA-4.6** `[P0][1]` The split stage shall report the rows per split and per stratum, the number and size of split groups, the rows carried over, newly assigned and moved, and the result of the leakage check (DATA-4.2.AC2).
  - `DATA-4.6.AC1` the report's counts add up to the accepted rows and match the manifest.
- **DATA-4.7** `[P0][1]` Manual review (LABEL-1.5) shall sample from a split version and record each sampled row's split. Review decisions shall not change any row's split or status.
  - `DATA-4.7.AC1` every review item carries its row's split, and the phase-1 report (EVAL-1.1) gives the acceptance rate overall and for the test split.
- **DATA-4.8** `[P2][1]` 👤 When semantic-duplicate clusters exist (DATA-2.3), rows in one cluster shall also join one split group.
  - `DATA-4.8.AC1` two photos of one scene from different angles (far apart by pHash, close by CLIP embedding) land in the same split.
- **DATA-4.9** `[P1][7]` 👤 The pipeline shall split a `text_corpus` by document (no document split across train/val/test) and train a subword tokenizer (Byte-level BPE or Unigram) on the train split only, storing the tokenizer as an immutable content-addressed artifact with compression and vocabulary diagnostics. Approved 2026-12-26 (M17 kickoff).
  - `DATA-4.9.AC1` two runs with the same corpus, config and seed produce identical tokenizer artifacts and packed token streams; zero documents leak across splits; test-only rare words never merge into the trained vocabulary.
- **DATA-4.10** `[P1][7]` `text_corpus` ingest shall automatically detect `.parquet` and `.jsonl` files alongside `.md` and `.txt`, inspect each file's schema to find a text column (`text`, `content`, `document`, `body`, `article`, `passage`, `story`, or the single string column), stream rows directly into the corpus manifest without loading the whole file in memory, and reject files with no identifiable text column with a clear reason (`missing_text_column`). Approved 2026-12-27 (owner request).
  - `DATA-4.10.AC1` `.parquet` and `.jsonl` files with a text column stream into accepted corpus rows with deterministic `row_key` and content hashes; files with no identifiable text column or corrupt data are rejected with explicit reason codes (`missing_text_column`, `invalid_parquet`, `invalid_json`).

#### DATA-5 Dataset Types

- **DATA-5.1** `[P0][1]` The system shall support the image–caption pairs dataset type, with schema validation.
  - `DATA-5.1.AC1` rows missing a caption or with a missing file are rejected with a report.
- **DATA-5.2** `[P0][2]` The system shall support labeled images, tabular, and labeled text types.
  - `DATA-5.2.AC1` each validates against its schema.
- **DATA-5.3** `[P1][3]` The system shall support text corpus and instruction pairs types.
  - `DATA-5.3.AC1` validation + adapter work on a sample.
- **DATA-5.4** `[P1][5]` The system shall support parallel text (src, tgt, languages).
  - `DATA-5.4.AC1` empty or mismatched pairs rejected.
- **DATA-5.5** `[P0][2]` Each dataset type shall declare its compatible model families and default metrics.
  - `DATA-5.5.AC1` UI only offers compatible combinations.
- **DATA-5.7** `[P1][9]` The system shall support the boxes & masks dataset type (`boxes_masks`), ingesting images with bounding-box annotations (COCO JSON or YOLO `.txt`) and optional per-pixel semantic segmentation masks (COCO polygons or indexed PNG masks), validating boxes and masks against image dimensions, preserving annotations through `clean`, `preprocess`, and leakage-safe `split`, and rendering box/mask overlays on SCR-03. Approved 2026-12-28 (M19 kickoff).
  - `DATA-5.7.AC1` valid COCO JSON and YOLO sources ingest into a `boxes_masks` manifest with deterministic version IDs; out-of-bounds or zero-area boxes, unknown class IDs, and missing/dimension-mismatched masks are rejected with explicit reason codes (`invalid_box`, `unknown_class`, `missing_mask`, `mask_size_mismatch`); `preprocess` rescales masks with nearest-neighbor interpolation while keeping originals intact (`DATA-6.1`).

#### DATA-6 Preprocessing `✚ CL-05`

- **DATA-6.1** `[P1][1]` The system shall write a preprocessed copy of every accepted image, resized so its longer side does not exceed a configurable maximum, keep the original, and record the transform in the version's config.
  - `DATA-6.1.AC1` every accepted row points at a preprocessed file that exists and respects the maximum; originals are still present; re-running with the same config adds no new files; changing the maximum produces a new version ID.

#### DATA-7 Tabular transforms

> **Added at the owner's request on 2026-11-19** ("yes add that as well in the requirements"), for M11b. Edits apply to a table's raw version only, through a `transform` stage between `ingest` and `clean`: the raw version itself never changes, and cleaned and split versions stay read-only, since they are stage outputs. Only row-local operations belong here; anything fitted on the data (scaling, imputation values, target encoding) stays in the model pipeline, fitted on the train split (ML-1.3).

- **DATA-7.1** `[P1][2]` The system shall apply an ordered list of column and row operations to a tabular raw version in a `transform` stage that runs after `ingest` and before `clean`, producing a new version whose parent is the raw version.
  - `DATA-7.1.AC1` the raw version's manifest is unchanged after a transform; the same raw version and operations give the same version ID (a cache hit); changing one operation gives a new ID.
  - `DATA-7.1.AC2` an operation fitted on the data (e.g. scale, impute with the mean) is refused before the run, with a reason pointing to the model's preprocessing.
- **DATA-7.2** `[P1][2]` The operations shall include dropping, renaming and reordering columns, changing a column's kind (numeric or categorical), and choosing the target column.
  - `DATA-7.2.AC1` each operation has its own test; an invalid one (unknown column, a dropped or duplicated target, a rename onto an existing name) is refused before the run naming the column; a value that cannot be converted to its new kind is rejected with the reason `cast_failed`, kept in the manifest and counted.
- **DATA-7.3** `[P1][2]` The user shall choose each feature column's encoding for training (`one_hot`, `embedding`, `ordinal` or `ignore`), stored in the version's table schema and used by the tabular input block (ADR-0017 rule 6) and the classical pipelines (ADR-0019 rule 17).
  - `DATA-7.3.AC1` an `ignore` column is absent from the model's input; an `embedding` choice reaches the input block; `ordinal` keeps the category order given.
- **DATA-7.4** `[P2][2]` The operations shall include derived columns from a formula over the same row's columns and row filters by a condition, written in a restricted expression language that is parsed, never evaluated as code.
  - `DATA-7.4.AC1` a derived column's values match the formula on sample rows; a filter keeps exactly the matching rows and marks the others `filtered` with the reason `transform_filter`; an expression using anything outside the language is refused.
- **DATA-7.5** `[P1][2]` The UI shall show any tabular version (raw, transformed or cleaned) as a table with each column's kind, encoding, missing count and distribution, and shall let the user build a raw version's operations with a preview on sample rows before running them.
  - `DATA-7.5.AC1` the column summary matches the manifest for any version; the preview of a list of operations equals the first rows of the version the stage then produces.

### Module LABEL — Auto-labeling

- **LABEL-1.1** `[P0][1]` 👤 The system shall caption images in batches using a configurable image→text model (default Florence-2-base).
  - `LABEL-1.1.AC1` every row gets a caption + model_version.
- **LABEL-1.2** `[P0][1]` 👤 Captioning shall checkpoint progress and resume after a crash without redoing finished images.
  - `LABEL-1.2.AC1` kill at 60% → restart → completes, no duplicate work.
- **LABEL-1.3** `[P0][1]` 👤 The system shall compute a CLIP image–text similarity score for each pair.
  - `LABEL-1.3.AC1` score column present for every row.
- **LABEL-1.4** `[P0][1]` 👤 The system shall filter pairs below a configurable CLIP threshold.
  - `LABEL-1.4.AC1` filtered rows marked with a reason, not deleted.
- **LABEL-1.5** `[P1][1]` The system shall support manual review: sample N rows and record accept/reject.
  - `LABEL-1.5.AC1` review results stored and linked to the version.
- **LABEL-1.6** `[P1][3]` The system shall refine captions with an LLM into a structured schema (subject, attributes, setting, style).
  - `LABEL-1.6.AC1` output validates against the Pydantic schema; raw caption kept alongside.
- **LABEL-1.7** `[P2][3]` The system shall compare CLIP scores for raw vs refined captions.
  - `LABEL-1.7.AC1` comparison report generated.

### Module RUN — Training Runtime

- **RUN-1.1** `[P0][2]` `⚑ CL-06` The system shall run training jobs from a queue with states (queued, running, paused, completed, failed, cancelled, stalled).
  - `RUN-1.1.AC1` state transitions logged; invalid transitions rejected.
- **RUN-1.2** `[P0][2]` The user shall be able to start, pause, resume and cancel jobs.
  - `RUN-1.2.AC1` each action works on a running job.
- **RUN-1.3** `[P0][2]` Jobs shall checkpoint every N steps/epochs and resume from the latest checkpoint.
  - `RUN-1.3.AC1` kill mid-training → resume continues from the checkpoint with matching metrics.
- **RUN-1.4** `[P0][2]` 👤 The VRAM manager shall keep at most one large model on the GPU and fully free memory on unload.
  - `RUN-1.4.AC1` torch.cuda.memory_allocated returns to baseline after unload.
- **RUN-1.5** `[P0][2]` 👤 The system shall detect OOM, catch it, mark the job failed with a clear reason, and suggest a smaller batch size.
  - `RUN-1.5.AC1` a deliberately oversized batch → clean failure, no crash.
- **RUN-1.6** `[P1][2]` The system shall monitor GPU temperature and pause jobs above a configurable limit, resuming when it cools.
  - `RUN-1.6.AC1` simulated high temperature → job pauses then resumes.
- **RUN-1.7** `[P1][2]` The system shall detect hung jobs (no progress for T seconds) and mark them stalled.
  - `RUN-1.7.AC1` simulated hang → stalled status.
- **RUN-1.8** `[P0][2]` Jobs shall stream live metrics: loss, accuracy, step time, VRAM, RAM.
  - `RUN-1.8.AC1` dashboard updates live during a run.
- **RUN-1.9** `[P1][2]` The runtime shall choose CPU or GPU per job (auto or manual).
  - `RUN-1.9.AC1` tiny models default to the faster device, based on a benchmark.
- **RUN-1.10** `[P1][2]` A training run shall be able to start from a registered trained version (`init_from`) instead of fresh weights, on the same or another dataset version of the same type, optionally with chosen layers frozen. The new version records that version as its parent (REG-1.1), and retention never deletes a parent in use (REG-2.8).
  - `RUN-1.10.AC1` a run started from a version begins with that version's exact weights (its first validation loss equals the parent's on the same data) and registers with it as parent.
  - `RUN-1.10.AC2` frozen layers' weights are unchanged after the run; the other layers' are changed.
  - `RUN-1.10.AC3` a version whose output size or input shape differs from the new dataset's is refused before the run with the mismatch named, unless the head is reset (`reset_head: true`), which re-initialises only the locked head.
  - `RUN-1.10.AC4` (approved 2026-12-23, SCREENS v11 open point 14 (b)) a LoRA or QLoRA fine-tune may start from an adapter version trained here, not only from the downloaded base; it keeps the adapter's rank and target layers and registers with it as parent. Widened on 2026-12-23 (ADR-0028 Addendum D): a from-scratch seq2seq model may continue from its own trained version too, keeping its layers, width and heads.
- **RUN-1.11** `[P1][2]` `⚑ CL-19` The user shall be able to delete finished jobs' history (the job, its stages, transitions, events, process samples and folder): one job, a selection, or every job of a time period. Queued, running, paused and stalled jobs are refused. What a job made stays, its "made by" link shown as a deleted job ([ADR-0024](decisions/ADR-0024-deleting-data.md)).
  - `RUN-1.11.AC1` deleting a period's jobs removes exactly the finished jobs created in it, including ones not loaded on the page, and nulls every reference to them.
- **RUN-1.12** `[P1][10]` 👤 The user shall fine-tune an allow-listed pretrained transformer of a supported family (`llm_base`, `translator`/`seq2seq_base`, `encoder_base`, `vision_base`) with LoRA (QLoRA for decoder LLMs over 1B parameters), on a dataset version of a matching task: `instruction_pairs`, `parallel_text`, `labelled_text`, `labelled_images`, or a `tabular` split's designated text column. Approved 2026-12-30 (M20 kickoff).
  - `RUN-1.12.AC1` a held-out metric of the task (`held_out_loss`, `BLEU` and `chrF`, `macro_f1`, or `RMSE`) after fine-tuning beats the base's on the same test split.
  - `RUN-1.12.AC2` a model and config whose estimated VRAM exceeds NFR-1 (`5.1 GB` cap) is refused before the run starts, and the refusal names concrete smaller settings (`batch_size`, `max_tokens`/`token_budget`, `rank`, or `grad_checkpointing`).
- **RUN-1.13** `[P2][10]` 👤 A builder model (`GraphSpec` v1 or v2) above 1 M parameters may be fine-tuned with LoRA (`TrainConfig.lora`) as well as `RUN-1.10`'s full-weight continuation; models at or below 1 M parameters are refused with a clear note pointing to full continuation. Approved 2026-12-30 (M20 kickoff).
  - `RUN-1.13.AC1` only the adapter delta (plus a reset head if `reset_head=true`) is stored in the new version (`weights_kind = 'adapter'`, MBs not full weight copy).
  - `RUN-1.13.AC2` the parent model's frozen weights are unchanged before and after training, verified by tensor hash/equality check.
- **RUN-1.14** `[P1][11]` The user shall export any supported PyTorch training or fine-tuning run Stratal can run locally — builder networks (`RUN-1.1`, `RUN-1.10`, `RUN-1.13`), pretrained transformer adapters (`RUN-1.12`, `LLM-5.1`, `TRANS-1.2`), and image LoRA (`IMG-1.2`) — as a self-contained remote bundle for Kaggle or Colab, including runs too large for this laptop's 6 GB card when they fit the chosen remote GPU target profile (default T4 16 GB), executing the same training code as the local stage with `--resume` checkpointing and an on-demand Colab notebook. Approved 2026-12-31 (M21 kickoff).
  - `RUN-1.14.AC1` every bundle's training code modules are byte-identical to Stratal's local modules and importable in an isolated Python process without the `stratal` package installed, enforced by automated test.
  - `RUN-1.14.AC2` a run whose estimated peak VRAM exceeds the chosen remote GPU profile's safe budget (default T4 16 GB cap) is refused before building the zip (`422`), naming concrete smaller settings (`batch_size`, `max_tokens`/`token_budget`, `rank`, or `grad_checkpointing`).
  - `RUN-1.14.AC3` the isolated automated round trip (`run.py --tiny` with no network or database, `--resume` continuation, import checks, and registration) passes for each supported family (`image_lora`, `builder`, `encoder_adapter`, `vision_adapter`, `seq2seq_adapter`, `qlora`), plus one real Kaggle or Colab T4 round trip by the owner (recorded in Spike S-25 / closing check).
- **RUN-1.15** `[P2][11]` The user shall export a remote batch-inference bundle to run a registered model version (or adapter) over a dataset version remotely and import its predictions (or generated files) back into Stratal as a new immutable dataset version (`stage="remote_infer"`) linked in lineage to the source dataset version, model version, and remote run. Approved 2026-12-31 (M21 kickoff).
  - `RUN-1.15.AC1` imported batch-inference outputs commit a valid content-addressed dataset version (`INV-01`–`INV-04`) whose lineage links the source version, model version, and `remote_run_id`; where the model fits locally, Stratal recomputes a seeded random sample of rows locally and refuses the import (`spot_check_mismatch`) if predictions disagree beyond the family's tolerance.
- **RUN-1.16** `[P1][7]` 👤 The system shall train Decoder-only language models built in SCR-08 (from template or free-form v2 graph) on tokenized `text_corpus` splits with mixed precision, cosine warmup schedule, gradient accumulation, exact checkpoint pause/resume, VRAM cap enforcement, and periodic sample generations logged to SCR-04. Approved 2026-12-26 (M17 kickoff).
  - `RUN-1.16.AC1` validation loss and perplexity decrease on a real corpus within NFR-1 and NFR-2 budgets; pause + resume matches an uninterrupted run; OOM fails cleanly with a smaller batch suggestion.
- **RUN-1.21** `[P1][7]` 👤 The system shall train Mixture-of-Experts (MoE) language models built in SCR-08 with configurable load-balancing auxiliary loss weight and live router-health telemetry (expert utilization distribution, normalized entropy, max load, dead-expert count, auxiliary loss) on SCR-04. Approved 2026-12-26 (M17 kickoff).
  - `RUN-1.21.AC1` training an MoE model with `aux_loss_weight > 0` logs per-step routing balance metrics to SCR-04 and keeps all experts active (zero dead experts).
- **RUN-1.17** `[P1][8]` 👤 The system shall train GAN models built in SCR-08 (unconditional or class-conditional) with alternating discriminator and generator updates, supporting non-saturating, hinge, and WGAN-GP losses, optional spectral normalization and generator EMA, exact checkpoint pause/resume, and a fixed-noise sample grid logged to SCR-04. Approved 2026-12-27 (M18 kickoff).
  - `RUN-1.17.AC1` each loss mode (`non-saturating`, `hinge`, `wgan-gp`) trains within NFR-1 and NFR-2 budgets, emits `loss_g`, `loss_d`, `d_real`, `d_fake` (and `gp` for WGAN-GP) plus fixed-noise sample grids to SCR-04, and a paused + resumed run matches an uninterrupted run (`NFR-4`).
- **RUN-1.18** `[P1][8]` 👤 The system shall train DiT and UNet diffusion / flow-matching models built in SCR-08 under noise (`epsilon`), velocity (`v`), or rectified-flow (`flow`) objectives with linear or cosine schedules, in latent space (using pre-encoded latents from the frozen allow-listed SD 1.5 VAE) or pixel space, with optional class or text conditioning (classifier-free guidance dropout), EMA weights, exact checkpoint pause/resume, and periodic sample grids on SCR-04. Approved 2026-12-27 (M18 kickoff).
  - `RUN-1.18.AC1` both DiT and UNet reduce held-out validation denoising/flow loss below epoch 1 within NFR-1 and NFR-2 budgets, log per-step loss and periodic decoded sample grids to SCR-04, and pause + resume reproduces the training trajectory (`NFR-4`).
- **RUN-1.19** `[P1][9]` 👤 The system shall train detection (FCOS multi-level P3–P5 and CenterNet P3) and semantic segmentation models built in SCR-08 on `boxes_masks` splits with dense-prediction losses (Sigmoid Focal + GIoU + centerness for FCOS; penalty-reduced Gaussian Focal + masked L1 for CenterNet; Cross-Entropy + Soft Dice for segmentation), `bf16` mixed precision, cosine warmup, exact checkpoint pause/resume, VRAM cap enforcement, and periodic validation box/mask overlay grids logged to SCR-04. Approved 2026-12-28 (M19 kickoff).
  - `RUN-1.19.AC1` FCOS, CenterNet, and semantic segmentation each reduce validation loss below epoch 1 within NFR-1 and NFR-2 budgets, emit per-component losses plus periodic validation overlay grids (`val_map50` or `val_miou`) to SCR-04, and pause + resume matches an uninterrupted run (`NFR-4`).
- **RUN-1.20** `[P1][9]` 👤 The system shall train CLIP-style dual-encoder contrastive models (EOS-indexed text pooling, L2-normalized projections, clamped learned temperature, symmetric InfoNCE, full validation-split Recall@k) and cross-attention image captioners (teacher-forced next-token cross-entropy, persisted tokenizer, autoregressive caption previews) built in SCR-08 on `image_caption` splits, with `bf16` mixed precision, exact checkpoint pause/resume, and live retrieval/caption previews on SCR-04. Approved 2026-12-28 (M19 kickoff).
  - `RUN-1.20.AC1` both `dual` (CLIP-style) and `caption` variants reduce validation loss and improve validation retrieval Recall@5 or caption perplexity within NFR-1 and NFR-2 budgets, persist their tokenizer artifact for offline inference (`NFR-7`), log live previews to SCR-04, and pause + resume reproduces training (`NFR-4`).
- **RUN-1.22** `[P1][9]` 👤 The system shall train a hybrid vision-language model jointly on a primary `image_caption` split and a secondary text split (`text_corpus` `train_tokenizer` or `instruction_pairs` split) with configurable `text_mix_ratio`, supporting from-scratch ViT/CNN + 2-layer MLP projector into an M17 Decoder/MoE sharing `train_tokenizer` (Mode A) and optional frozen local `clip-vit-b-32-laion2b` + 2-layer MLP projector into 4-bit local `qwen3-1.7b` + LoRA (Mode B, gated on Spike S-23), with `bf16` mixed precision, exact pause/resume, persisted tokenizer metadata (`NFR-7`), and live SCR-04 `loss_text` / `loss_vision` / `val_text_bpb` / `val_vision_loss` telemetry and dual previews. Approved 2026-12-29 (M19b kickoff).
  - `RUN-1.22.AC1` both `val_text_bpb` and `val_vision_loss` improve over epoch 1 within NFR-1 and NFR-2 budgets; a paused and resumed run reproduces the training trajectory (`NFR-4`); checkpoints and registered models persist tokenizer metadata for offline inference (`NFR-7`).

> **Added at the owner's request on 2026-11-19** ("add it as a requirement"), for M11: fine-tuning models built in the builder, which the plan otherwise covers only for SD 1.5, the LLM and MarianMT (IMG-1.2, LLM-5.1, TRANS-1.2). Amended on 2026-12-30 (M20 kickoff): `RUN-1.12` widens pretrained adapter fine-tuning across supported families, and `RUN-1.13` adds opt-in LoRA for builder models above 1 M parameters (`REG-1.3`).

### Module BUILD — Model Builder

- **BUILD-1.1** `[P0][2]` The user shall build models by stacking layers in the UI. Supported: Linear, Conv2d, MaxPool, BatchNorm, Dropout, Flatten, Embedding, RNN, LSTM, GRU, custom attention block, activations.
  - `BUILD-1.1.AC1` each layer type can be added and configured.
- **BUILD-1.2** `[P0][2]` Every layer and training parameter shall be configurable, with validated ranges and defaults.
  - `BUILD-1.2.AC1` out-of-range values rejected with a message.
- **BUILD-1.3** `[P0][2]` Input shape and output size shall be derived from the dataset type and shown as locked.
  - `BUILD-1.3.AC1` changing the dataset updates input/output automatically.
- **BUILD-1.4** `[P0][2]` The system shall infer each layer’s output shape and block invalid stacks before training.
  - `BUILD-1.4.AC1` a mismatched linear input is caught at build time.
- **BUILD-1.5** `[P0][2]` The UI shall show live parameter count and estimated memory (weights + gradients + optimizer state).
  - `BUILD-1.5.AC1` values match sum(p.numel()) and the formula.
- **BUILD-1.6** `[P0][2]` The system shall validate across fields (e.g., d_model % num_heads == 0; the conv stack can’t shrink the image below 1×1).
  - `BUILD-1.6.AC1` each rule has a test.
- **BUILD-1.7** `[P1][2]` Users shall be able to save and load model specs as templates.
  - `BUILD-1.7.AC1` saved spec reloads identically.
- **BUILD-1.8** `[P1][2]` 👤 The attention block, positional encoding and one LSTM cell shall be implemented from scratch.
  - `BUILD-1.8.AC1` unit tests match PyTorch reference outputs within tolerance.
- **BUILD-1.9** `[P2][2]` Graph (non-sequential) architectures with skip connections.
  - `BUILD-1.9.AC1` a residual block builds and trains.

> **Added at the owner's request on 2026-12-23 and approved the same day** ("Approved"; the templates and the inspector approved later that day): the free-form model builder and the architecture templates (`docs/drafts/architecture-templates-and-inspector-proposal-v1.md` §2a; mockup `docs/design/screens/SCR-08freeform_v1.html`). Phase `[6]` is provisional; its milestone is set at that milestone's kickoff. The draft's training objectives per family (RUN-1.17–1.21, IMG-1.5, EVAL-1.8, DATA-5.7) are agreed in direction and specified at each family's kickoff. Which new layers are owner units 👤 is decided at the kickoff (ADR-0012).

- **BUILD-2.1** `[P1][6]` Architecture templates: ViT; detection and dense heads; encoder-only, decoder-only and encoder–decoder LMs; mixture of experts; GAN; latent diffusion (UNet); DiT; multimodal (dual encoder or captioner). Each is a graph of repeated blocks with typed fields, built on the free-form builder (BUILD-2.5).
  - `BUILD-2.1.AC1` for every template, at its defaults and at each preset, the shown parameter count equals `sum(p.numel())` of the compiled model, and the presets equal their published or file-header counts.
- **BUILD-2.2** `[P1][6]` Every field and toggle of a template shall be editable, with ranges and cross-field checks (heads divide width, key/value heads divide heads, the patch divides the image, top-k ≤ experts, GroupNorm channels, U-Net levels fit the grid).
  - `BUILD-2.2.AC1` each check has a test that names the field.
  - `BUILD-2.2.AC2` each toggle changes the compiled model as its help says.
- **BUILD-2.3** `[P1][6]` A template's structure shall be drawn as a diagram generated from its spec: a repeat drawn once with ×N; cross-attention, skips and conditioning between columns; each block's output shape and parameters.
  - `BUILD-2.3.AC1` the diagram's per-block counts sum to the total.
- **BUILD-2.4** `[P1][6]` A design over §5's 100 M trainable parameters, or whose weights, gradients and AdamW alone exceed the card's cap, can be built, saved and inspected, not trained. Frozen pretrained parts are counted apart and must be on the allow-list.
  - `BUILD-2.4.AC1` the run is refused before it starts, with the field to change.
- **BUILD-2.5** `[P1][6]` The free-form builder: any directed graph without cycles of library layers and blocks, with several inputs and outputs and named ports (such as cross-attention's `q` and `kv`).
  - `BUILD-2.5.AC1` a design with two inputs and two losses (the mockup's frame A) compiles, its parameter count equals `sum(p.numel())`, and it trains on `coco10k`.
  - `BUILD-2.5.AC2` a cycle is refused, naming the edge that closes it.
- **BUILD-2.6** `[P1][6]` A layer library in groups: inputs and losses; dense and embedding; convolution and pooling; normalisation; activations; attention and positions; recurrent; transformations; routes and merges; regularisation; generative parts; template blocks; frozen pretrained parts from the allow-list. Each entry has a schema, shape inference and a parameter formula.
  - `BUILD-2.6.AC1` each entry has a test against its PyTorch equivalent where one exists, and a test of its inferred shape.
- **BUILD-2.7** `[P1][6]` Blocks: a group of nodes saved with exposed fields; repeated ×N with own or shared weights; nested; reused across models.
  - `BUILD-2.7.AC1` a block saved and reloaded rebuilds identically.
  - `BUILD-2.7.AC2` shared repeats hold one set of weights.
- **BUILD-2.8** `[P1][6]` Routes and merges (branch, add, concat, multiply, gate, top-k router, switch, weighted sum, stop gradient), with shape checks per port; each problem offers one-click fixes.
  - `BUILD-2.8.AC1` each fix leaves a graph with no problem at that place.
- **BUILD-2.9** `[P1][6]` Each output carries a loss, a target, a weight and a metric; a run optimises the weighted sum and records each loss.
  - `BUILD-2.9.AC1` a model with two outputs reports both losses and their total on SCR-04.
- **BUILD-2.10** `[P2][6]` A code view: the generated PyTorch (read only) and the spec; export and import of specs. An import is validated, never executed. No user-written code runs (NFR-8).
  - `BUILD-2.10.AC1` an exported spec imported elsewhere gives the same structure hash.

### Module ML — Classical ML

- **ML-1.1** `[P0][2]` The system shall support Linear/Ridge/Lasso, Logistic Regression, SVM, Decision Tree, Random Forest, Gradient Boosting, KNN, Naive Bayes.
  - `ML-1.1.AC1` each trains on a tabular dataset.
- **ML-1.2** `[P1][2]` The system shall support k-means, DBSCAN/HDBSCAN and PCA.
  - `ML-1.2.AC1` each runs and reports its metrics.
- **ML-1.3** `[P0][2]` Preprocessing (scaling, encoding, imputation) shall be part of the model pipeline and fitted on train only.
  - `ML-1.3.AC1` test shows the scaler’s statistics come from the train split.
- **ML-1.4** `[P0][2]` The system shall validate parameter combinations (e.g., LogReg l1 needs a compatible solver).
  - `ML-1.4.AC1` invalid combinations rejected.
- **ML-1.5** `[P1][2]` Models shall be saved in a safe format (skops), never unpickled from unknown sources.
  - `ML-1.5.AC1` save/load round-trip works with skops.
- **ML-1.6** `[P2][10]` A classical model (`ClassicalConfig` with `init_from`) whose estimator supports continuation (`warm_start` on `random_forest`, `gradient_boosting`, and compatible `logistic_regression`; `partial_fit` on `naive_bayes`) shall continue training on a new split version of the same tabular schema while reusing the parent's fitted preprocessor. Any other estimator re-fits from scratch and records both an event and version metadata stating why. Approved 2026-12-30 (M20 kickoff).
  - `ML-1.6.AC1` continuing `random_forest` (more trees), `gradient_boosting` (more rounds), or `naive_bayes` (`partial_fit`) preserves prior trees/rounds/class statistics and records `continuation_mode = 'warm_start'` or `'partial_fit'`; continuing an unsupported estimator (e.g. `knn`, `svm`, `decision_tree`) succeeds by re-fitting and explicitly records `continuation_mode = 'refit'` with the reason.

### Module HPO — Hyperparameter Search

- **HPO-1.1** `[P0][2]` The user shall mark parameters as tunable, with ranges or choices (int, float, log-float, categorical).
  - `HPO-1.1.AC1` search space builds from the UI selections.
- **HPO-1.2** `[P0][2]` The system shall run Optuna studies (TPE) with a trial count and time budget.
  - `HPO-1.2.AC1` study stops at whichever limit is hit first.
- **HPO-1.3** `[P1][2]` Bad trials shall be pruned early.
  - `HPO-1.3.AC1` pruned trials logged with the step at which they were stopped.
- **HPO-1.4** `[P0][2]` Tuning shall optimize on validation (or CV for classical ML); test is used once, on the best config.
  - `HPO-1.4.AC1` test metrics computed exactly once per study.
- **HPO-1.5** `[P1][2]` Results shall show a trial table, best config and parameter importance.
  - `HPO-1.5.AC1` all three render.

### Module REG — Model Registry & Inference

#### REG-1 Registry and inference `⊕ CL-14`

- **REG-1.1** `[P0][2]` Each trained model shall be versioned with its full resolved config, dataset version, metrics and checkpoint.
  - `REG-1.1.AC1` any model can be traced to its exact data + config.
- **REG-1.2** `[P0][2]` Models shall have states: base, partial (paused), fully trained.
  - `REG-1.2.AC1` states displayed and filterable.
- **REG-1.3** `[P1][4]` Fine-tunes (`IMG-1.2`, `LLM-5.1`, `TRANS-1.2`, `RUN-1.12`, and `RUN-1.13`) shall store only adapters/deltas (e.g., LoRA weights, plus any `modules_to_save` task head), not full weight copies. Amended 2026-12-30 (M20 kickoff).
  - `REG-1.3.AC1` a fine-tune version is MBs, not GBs.
- **REG-1.4** `[P0][2]` The system shall expose inference via FastAPI endpoints for each registered model.
  - `REG-1.4.AC1` /predict returns results for a sample input.
- **REG-1.5** `[P1][2]` `⚑ CL-19` The registry screen shall list the pretrained models on the allow-list: role and use, revision, licence, size, and whether each is pulled and verified; and remove a pulled model's files after a warning that names what stops working until it is pulled again. Refused while a running job uses it or inference is answering with it; pulling again is a download, shown as its command.
  - `REG-1.5.AC1` the list matches the catalog and the stamp files; a removal frees the folder and refuses a model in use.
- **REG-1.6** `[P1][10]` An external pretrained model shall be added through an owner-reviewed onboarding flow supporting both **(a) Hugging Face metadata-only proposal** (`stratal.cli models propose` / SCR-11) and **(b) local PC import** via either a host drop folder (`.\local-models\` or `.\inspect\`) or browsing/selecting local model files/folders in the UI (and `stratal.cli models import-local`). Stratal shall inspect headers/configs only (never downloading weights before approval and never unpickling), auto-detect family, role, licence, target modules, and NFR-1 VRAM fit, verify and hash every safe file into `/data/models/`, and register the approved model so it is immediately ready for fine-tuning, inferencing, and serving without rebuilding containers (`NFR-7`, `NFR-8`). Approved 2026-12-30 (M20 kickoff).
  - `REG-1.6.AC1` a Hub repository or local folder/upload with pickle-only weights (no `.safetensors`/`.gguf`), renamed pickle bytes masquerading as safetensors, `auto_map` / remote code (`trust_remote_code`), symlink escapes, an unsupported `model_type`, gated access, or a training memory estimate exceeding NFR-1 is refused automatically with the exact reason; an approved local safetensors or GGUF model is hashed, stored under `/data/models/`, and immediately selectable for fine-tuning (`RUN-1.12`) and serving (`REG-1.7` / Chat).
- **REG-1.7** `[P1][10]` An adapter on an `encoder_base`, `vision_base`, `translator`/`seq2seq_base`, or builder (`RUN-1.13`) base shall be served by `POST /api/v1/models/{id}/predict`: base plus adapter loaded in `inference` under the GPU lease (with CPU fallback within `inference_cpu_max_parameters`) when it fits `inference`'s memory budget, else executed as a short GPU job. Decoder-LLM (`llm_base`) adapters remain `422 adapter_not_servable` with a clear message unless GGUF LoRA conversion tools are separately approved. Approved 2026-12-30 (M20 kickoff).
  - `REG-1.7.AC1` `/predict` returns valid predictions for trained encoder, vision, seq2seq, and builder-LoRA adapters, verifies GPU unload back to baseline (`RUN-1.4`), returns `409 weights_deleted` if adapter weights were purged, and refuses `llm_base` adapters with `422 adapter_not_servable`.
- **REG-1.8** `[P1][11]` A remote result (`train`, `eval`, or `infer`) shall be importable either as a streamed HTTP zip upload (up to a configurable cap, 200 MB by default), via `beat`'s `.\imports\` drop folder, or directly from a host folder under `.\remote\<id>\` with no size limit beyond disk; all three paths run ADR-0027 rule 12's ordered safety checks extended per bundle kind and model family (zip/path/symlink safety, allow-listed file list, safetensors-only / zero pickle / zero remote code per `NFR-8`, bundle ID and state match, config match, meta-device architecture tensor name & shape verification, finite floating-point values, and family smoke test or local spot-check). Approved 2026-12-31 (M21 kickoff).
  - `REG-1.8.AC1` both streamed upload and folder import (including multi-file / `> 200 MB` results without browser upload) enforce every per-family check in order, refusing symlink escapes, unexpected/pickle files, wrong bundle IDs, mismatched configs/shapes, NaN/Inf tensors, and failed smoke/spot-checks with `422 bundle_invalid` (`reason` + `suggested_action`).
- **REG-1.9** `[P1][6]` A downloaded model, or one placed in `.\inspect\`, shall be inspected without loading its weights: metadata, config, tensors grouped by name, a parameter check (template against headers, tied tensors counted once), and a diagram from its template or from its tensor names. Approved 2026-12-23 (draft `architecture-templates-and-inspector-proposal-v1.md` §4).
  - `REG-1.9.AC1` only headers and metadata are read (safetensors JSON header, capped at 100 MB; `config.json`; GGUF metadata with caps); pickle is refused; an oversize or malformed header is refused without reading further.
  - `REG-1.9.AC2` every pulled model's inspected count matches its headers, with tied tensors counted once.
- **REG-1.10** `[P2][6]` An inspected model whose architecture maps to a template shall open in the builder as a from-scratch design (BUILD-2.4's limits apply).
  - `REG-1.10.AC1` the builder's count equals the inspector's.
- **REG-1.11** `[P1][6]` The model inspector shall generate a structural architecture diagram directly from any model's tensor headers and shapes — without matching hardcoded architecture patterns — grouping identical repeated blocks (`×N`), splitting multi-branch or multi-stage hierarchies into columns with cross-column links, and preserving exact parameter counts even for unique or complex models. Approved 2026-12-26 (owner request).
  - `REG-1.11.AC1` every inspected model (including arbitrary custom/hybrid architectures and every pulled model on disk) produces a generated diagram whose block/node parameter totals equal `unique_parameters` exactly, with identical repeated blocks folded into `×N` groups and heterogeneous stages kept distinct.

#### REG-2 Weight Retention Policy

Default rule: per model lineage, store ONLY

1. the ORIGINAL weights (base / pretrained model, or the initial weights of a from-scratch model), and
2. the MOST RECENT trained / fine-tuned weights.

Everything in between is deleted unless the user opts to keep it.

- **REG-2.1** `[P0][2]` The system shall always retain the original (base) weights of every model lineage. They can never be deleted by retention.
  - `REG-2.1.AC1` base weights still present after 10 training runs.
- **REG-2.2** `[P0][2]` After a training / fine-tuning run completes, the system shall retain its weights as the new "latest" and delete the previous latest, unless it is kept by REG-2.3 or pinned (REG-2.5).
  - `REG-2.2.AC1` default config, 3 runs -> only base + run-3 weights on disk.
- **REG-2.3** `[P0][2]` The user shall configure how many intermediate versions to keep: keep_intermediate = N (default 0 = keep none; "all" = keep every version). Retained = the N most recent versions before "latest".
  - `REG-2.3.AC1` N=2, 5 runs -> base + runs 3, 4 (intermediate) + run 5 (latest) on disk.
- **REG-2.4** `[P1][2]` keep_intermediate shall be settable globally and overridable per model lineage.
  - `REG-2.4.AC1` global N=0, lineage X N=3 -> only X keeps intermediates.
- **REG-2.5** `[P1][2]` The user shall be able to pin any version; pinned versions are exempt from retention until unpinned.
  - `REG-2.5.AC1` pinned run-2 survives N=0 cleanup.
- **REG-2.6** `[P0][2]` In-run checkpoints (RUN-1.3) are temporary: during a run keep only the latest checkpoint (for resume); delete it when the run completes successfully. A paused/partial run keeps its checkpoint until it is resumed or cancelled.
  - `REG-2.6.AC1` completed run leaves no checkpoint files; paused run still resumable after cleanup.
- **REG-2.7** `[P0][2]` When weights are deleted, metadata is kept: config, dataset version, metrics, lineage, and a "weights_deleted" status, so the version can be inspected or re-trained (reproducible via NFR-4).
  - `REG-2.7.AC1` deleted version still shows in registry with metrics and a "re-train" action.
- **REG-2.8** `[P0][2]` Retention shall never delete weights that are: (a) in use by a running/queued job or loaded for inference, (b) the parent of an existing adapter/fine-tune (e.g. the base model a LoRA depends on).
  - `REG-2.8.AC1` attempt to prune an in-use or parent version is blocked and logged.
- **REG-2.9** `[P1][2]` Retention runs automatically after each completed run and on demand; it logs every deletion (version, size freed) as a MON event, with a dry-run preview option.
  - `REG-2.9.AC1` dry-run lists what would be deleted; real run frees the reported bytes.
- **REG-2.10** `[P1][2]` Changing keep_intermediate to a smaller N shall show a confirmation with the versions and disk space affected before deleting.
  - `REG-2.10.AC1` confirmation lists exact versions + MB/GB.
- **REG-2.11** `[P1][2]` The registry UI shall show disk usage per lineage (base / latest / intermediate / pinned / checkpoints).
  - `REG-2.11.AC1` totals match actual bytes on disk.

#### REG-3 Deleting models `⚑ CL-19`

Retention (REG-2) deletes weights and keeps every version's metadata. REG-3 is the owner's own, permanent deletion ([ADR-0024](decisions/ADR-0024-deleting-data.md)).

- **REG-3.1** `[P1][2]` The user shall be able to delete model lineages, or chosen versions, permanently (weights and metadata), after a warning that lists them and the space freed. REG-2.8's guards apply (loaded for inference, an active run starts from it, a fine-tune's parent); a lineage's base goes only with the whole lineage; a deleted version's successors are re-linked to its parent.
  - `REG-3.1.AC1` a deleted lineage leaves no row, pin, override, checkpoint link or registry folder; a guarded version is refused with its reason.

Config example (`configs/retention.yaml`):

```yaml
retention:
  keep_intermediate: 0        # 0 = only base + latest; "all" = keep every version
  overrides:
    sd15_lora_captions: 3     # keep 3 intermediates for this lineage
  delete_checkpoints_on_success: true
  dry_run: false
```

### Module EVAL — Evaluation

- **EVAL-1.1** `[P0][1]` 👤 Phase-1 report: rejection counts per stage, CLIP score distribution, filter rate, manual-review acceptance with a 95% Wilson CI.
  - `EVAL-1.1.AC1` report generated per dataset version.
- **EVAL-1.2** `[P0][2]` 👤 Task metrics by type: classification (accuracy, F1, confusion matrix), regression (MSE, MAE, R²), clustering (silhouette, Davies–Bouldin), LM (perplexity), translation (BLEU, chrF), captioning (CLIP score, CIDEr).
  - `EVAL-1.2.AC1` correct metric set appears for each task.
- **EVAL-1.3** `[P1][2]` Comparison panel: multiple models on the same test split, side by side.
  - `EVAL-1.3.AC1` ≥3 models compared in one view.
- **EVAL-1.4** `[P1][5]` Scratch vs pretrained comparison on the same split.
  - `EVAL-1.4.AC1` tiny seq2seq vs MarianMT, both BLEU scores shown.
- **EVAL-1.5** `[P1][10]` 👤 Every adapter fine-tuning run (`RUN-1.12` and `RUN-1.13`) shall evaluate base against fine-tuned on the exact same held-out test split, persisting an `adapter_eval` report (metrics, paired delta with 95 % bootstrap CI, and better/same/worse counts) and rendering both side by side on SCR-11. Approved 2026-12-30 (M20 kickoff).
  - `EVAL-1.5.AC1` paired delta and 95 % bootstrap CI match an independent reference implementation on synthetic per-item fixtures; `adapter_eval` persists in `eval_reports` linked to `model_version_id` and renders base vs adapter side by side on SCR-11.
- **EVAL-1.6** `[P1][11]` 👤 The user shall export a remote evaluation bundle to score a registered model version (or base-vs-adapter pair) on a dataset version's held-out test split remotely; the imported result is stored as an `eval_reports` row like any local evaluation report, explicitly marked `"computed_remotely": true` with the remote GPU, library versions, bundle ID, and spot-check status. Approved 2026-12-31 (M21 kickoff).
  - `EVAL-1.6.AC1` where the model fits this laptop (`<= 5,100 MiB` VRAM or CPU-eligible), Stratal recomputes a seeded random sample of held-out test rows locally and refuses the report (`spot_check_mismatch`) if per-row predictions or losses disagree beyond the family's cross-GPU tolerance; where the model exceeds local hardware, the report explicitly records `spot_check.status = "skipped_too_large_for_local"`.
  - `EVAL-1.6.AC2` per-row predictions/scores are preserved in the imported artifact, verified against the test split's exact `row_key` set, and Stratal recomputes all aggregate report metrics locally from those per-row results rather than trusting remote summary scalars alone.
- **EVAL-1.7** `[P1][7]` 👤 The system shall evaluate a trained language model once on its held-out test split, reporting token cross-entropy loss, perplexity, tokenizer-independent bits-per-byte (BPB), throughput (tokens/s), and fixed held-out prefix continuations, with side-by-side comparison against other LMs trained on the same split. Approved 2026-12-26 (M17 kickoff).
  - `EVAL-1.7.AC1` test evaluation runs without leaking into training; BPB matches an independent reference formula (`NLL_total / (utf8_bytes * ln(2))`); comparing models with different tokenizers ranks them fairly by BPB.
- **EVAL-1.8** `[P1][8]` 👤 The system shall evaluate a trained generative model against its split's held-out test images, computing Fréchet Distance (CLIP-FID on the pulled CLIP ViT-B/32 image encoder, plus Inception-v3 FID if approved and pulled), intra-sample diversity, nearest-neighbor train-memorization check, CLIP prompt alignment (when text-conditioned), and a real-vs-generated visual grid, with side-by-side comparison across generative models on the same split. Approved 2026-12-27 (M18 kickoff).
  - `EVAL-1.8.AC1` Fréchet Distance matches an independent reference implementation on synthetic Gaussians (0 for identical distributions, monotonic increase with mean/covariance shift); the `gen_eval` report persists per model version and renders comparison metrics on SCR-11.
- **EVAL-1.9** `[P1][9]` 👤 The system shall evaluate trained dense-prediction and multimodal models once on their held-out test splits, computing COCO-style `mAP@[0.50:0.95]`, `mAP@0.50`, `mAP@0.75`, `AR@100`, and per-class AP for detection; `mIoU`, pixel accuracy, macro Dice, and per-class IoU for segmentation; full-split `I2T` / `T2I` `Recall@1/5/10` and `MedR` for CLIP dual encoders; and `BLEU`, in-house `CIDEr-D`, and `CLIP` similarity for captioners — persisting visual test grids and rendering side-by-side model comparison and interactive *Try it* on SCR-11. Approved 2026-12-28 (M19 kickoff).
  - `EVAL-1.9.AC1` `mAP`, `mIoU`, and `Recall@k` match independent reference implementations on synthetic ground-truth/prediction fixtures (perfect predictions = `1.0`, known partial overlaps within `1e-5`); `dense_eval` and `multimodal_eval` reports persist per model version and render comparison tables and visual galleries on SCR-11.
- **EVAL-1.10** `[P1][9]` 👤 The system shall evaluate a trained hybrid VLM once on both held-out test splits (`hybrid_eval` report), measuring text/knowledge retention (`test_bpb`, `perplexity`, `bpb_delta`, and forgetting status against an optional text-only baseline) alongside vision-language grounding (`BLEU`, in-house `CIDEr-D`, optional local `CLIP` alignment, and a visual+text gallery), and serve unified text-only, image-only, and image+text interactive *Try it* inference on SCR-11 via `POST /api/v1/models/{id}/m19-predict`. Approved 2026-12-29 (M19b kickoff).
  - `EVAL-1.10.AC1` `hybrid_eval` persists both text BPB retention metrics and vision BLEU/CIDEr-D scores on one report with side-by-side comparison on SCR-11; `POST /models/{id}/m19-predict` handles text-only, image-only, and image+text inputs deterministically with `temperature=0` or fixed `seed` (`NFR-4`), returning `409 weights_deleted` if weights were purged.

### Module LLM — Language Model, RAG, Router

- **LLM-1.1** `[P0][3]` The system shall serve a 1–3B LLM locally (4-bit, via Ollama/llama.cpp).
  - `LLM-1.1.AC1` chat responses within latency NFR.
- **LLM-1.2** `[P2][3]` `⚑ CL-19` SCR-12 shall group conversations by time period (Today, Yesterday, Previous 7 days, Previous 30 days, Older), and let the user select and delete them, or delete every conversation of a period.
  - `LLM-1.2.AC1` deleting a period removes exactly its conversations and their messages; their requests' timings stay (NFR-6).
- **LLM-2.1** `[P0][3]` RAG: ingest a text corpus, chunk it, embed it, index it (FAISS), retrieve top-k, generate an answer with citations.
  - `LLM-2.1.AC1` answers cite the correct source chunks.
- **LLM-2.2** `[P0][3]` RAG retrieval shall be evaluated with hit@k on a hand-labeled question set.
  - `LLM-2.2.AC1` hit@5 reported per index version.
- **LLM-2.3** `[P1][3]` The system shall answer “I don’t know” when retrieval relevance is below a threshold.
  - `LLM-2.3.AC1` out-of-corpus questions get an abstention.
- **LLM-2.4** `[P1][3]` Image search: text → CLIP → nearest dataset images.
  - `LLM-2.4.AC1` “dogs at night” returns relevant images.
- **LLM-3.1** `[P0][3]` Router (LangGraph): classify each request and dispatch it to LLM / RAG / image-gen / captioner / translator.
  - `LLM-3.1.AC1` ≥90% correct routing on a labeled test set of 50 requests.
- **LLM-3.2** `[P1][3]` Router fallback: if a model fails, return a clear error or use an alternative.
  - `LLM-3.2.AC1` simulated model failure is handled.
- **LLM-4.1** `[P2][3]` Suite assistant with tool calling (query runs, configs, metrics).
  - `LLM-4.1.AC1` “best F1 on dataset v3?” answered correctly from metadata.
- **LLM-5.1** `[P2][3]` QLoRA fine-tuning of the LLM on instruction pairs.
  - `LLM-5.1.AC1` held-out loss improves over base.
- **LLM-6.1** `[P1][7]` 👤 Any trained from-scratch Decoder or MoE version in the registry shall serve autoregressive text generation with configurable decoding (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_new_tokens`, `seed`) under the GPU lease (with CPU fallback for models ≤ 50 M parameters). Approved 2026-12-26 (M17 kickoff).
  - `LLM-6.1.AC1` greedy decoding or seeded sampling returns identical tokens across repeated calls (`NFR-4`); `POST /models/{id}/generate` returns or streams generated text, token count and tokens/s; a deleted-weights version returns `409 weights_deleted`.

### Module IMG — Text→Image

- **IMG-1.1** `[P0][4]` Generate images from text with an SD 1.5-class model.
  - `IMG-1.1.AC1` 512px image generated within the VRAM limit.
- **IMG-1.2** `[P0][4]` LoRA fine-tuning on a phase-1 dataset version (fp16, gradient checkpointing, 8-bit Adam).
  - `IMG-1.2.AC1` training completes locally or on a remote GPU.
- **IMG-1.3** `[P1][4]` Before/after evaluation: CLIP score of generated images vs prompts, base vs LoRA.
  - `IMG-1.3.AC1` comparison report generated.
- **IMG-1.4** `[P1][4]` Remote offload: export a job + dataset bundle for Kaggle/Colab, and import the resulting LoRA back. Amended 2026-12-31 (M21 kickoff): `IMG-1.4` is the first (`image_lora`, `format: 1`) instance of `RUN-1.14`; existing M14/M14b bundle format, Colab notebook (`IMG-1.4.AC2`), and `.\imports\` drop-folder workflow remain unchanged and backward-compatible.
  - `IMG-1.4.AC1` round trip works end to end.
  - `⚑ CL-21` `IMG-1.4.AC2` `[P2]` For Colab, a bundle comes with a notebook that runs every step after *Run all*, and a result saved into the drop folder is imported without the upload dialog; Stratal holds no credential.
- **IMG-1.5** `[P1][8]` 👤 Any trained GAN, DiT, or UNet version in the registry shall support reproducible image sampling (GAN single-pass; DiT/UNet DDPM, DDIM, and Flow-Matching Euler/Heun ODE samplers with configurable step count, CFG guidance scale, optional class label or text prompt, image count, and seed) as a short GPU job under the GPU lease, accessible from SCR-11 and SCR-12. Approved 2026-12-27 (M18 kickoff).
  - `IMG-1.5.AC1` repeating a request with the same model version, sampler, steps, conditioning, and seed produces byte-identical PNGs (`NFR-4`); VRAM returns to baseline after the job exits (`RUN-1.4`); deleted weights return `409 weights_deleted`.

### Module TRANS — Translation

- **TRANS-1.1** `[P0][5]` Serve a pretrained translation model (MarianMT / NLLB-600M distilled).
  - `TRANS-1.1.AC1` translates the supported language pairs.
- **TRANS-1.2** `[P1][5]` Fine-tune MarianMT on a parallel-text dataset version.
  - Widened on 2026-12-23 at the owner's request (ADR-0028 Addendum D): NLLB-200-distilled-600M is fine-tuned with LoRA too, on any pair of its languages; its adapters are not served in chat.
  - `TRANS-1.2.AC1` BLEU on test improves over base.

### Module UI

- **UI-1.1** `[P0][5]` Chat UI with manual model selection and auto (router) mode.
  - `UI-1.1.AC1` both modes work for all model types.
  - `⚑ CL-19` Its manual LLM choice is pulled forward to M12c: `UI-1.1.AC2` the chat lists the pulled LLMs on the allow-list, and an answer comes from the one picked, named in its footer.
- **UI-2.1** `[P0][2]` Engineer dashboard: datasets and versions, lineage graph, jobs with live metrics.
  - `UI-2.1.AC1` all three views render real data.
- **UI-2.2** `[P1][2]` Raw vs cleaned data analysis: distributions and rejection reasons per stage.
  - `UI-2.2.AC1` charts for any dataset version.
- **UI-2.3** `[P0][2]` Model builder and HPO forms generated from Pydantic JSON schemas.
  - `UI-2.3.AC1` adding a new parameter needs no UI code change.

### Module MON — Monitoring & Observability

**Goal:** At any moment, the AI engineer can see which stage is running, what the software is doing right now, how far along it is, how healthy it is, and what it’s costing in CPU, RAM, GPU and VRAM. Every number is tied to a job ID and stage, so spikes can be traced to their cause.

#### MON-1 Event Model (what the software is doing)

- **MON-1.1** `[P0][1]` Every job shall emit structured stage events: stage_started, stage_progress, stage_completed, stage_failed, each with job ID, dataset/model version, stage, step and timestamp.
  - `MON-1.1.AC1` an event log can rebuild the full timeline of a job.
- **MON-1.2** `[P0][1]` Every job shall emit activity messages that say in plain language what it’s doing right now, including the key parameters.
  - `MON-1.2.AC1` messages like “Captioning batch 42/313 · Florence-2-base · bs=16 · fp16” appear live.
- **MON-1.3** `[P0][1]` Events shall have levels (DEBUG, INFO, WARN, ERROR); warnings and errors include the reason and a suggested action.
  - `MON-1.3.AC1` an OOM event shows “reduce batch size from 32 → 16”.
- **MON-1.4** `[P0][1]` `⚑ CL-02` Events shall be stored durably (PostgreSQL, with a Parquet/DuckDB archive) and streamed live to the UI (WebSocket or SSE).
  - `MON-1.4.AC1` the UI updates within 1 s; events survive an app restart.
- **MON-1.5** `[P1][1]` Each stage shall report ETA from a moving average of throughput.
  - `MON-1.5.AC1` ETA within ±20% once 10% is complete.

Event schema:

```json
{
  "ts": "2026-11-20T14:03:11.204Z",
  "job_id": "job_0142",
  "stage": "labeling",
  "substage": "caption_batch",
  "version_id": "ds_7f3a9c",
  "level": "INFO",
  "step": 42, "total": 313,
  "message": "Captioning batch 42/313 · Florence-2-base · bs=16 · fp16",
  "metrics": {"img_per_s": 2.4, "batch_ms": 6650}
}
```

#### MON-2 Resource Telemetry

- **MON-2.1** `[P0][1]` The system shall sample CPU (overall % and per core), RAM (used, available, process RSS), GPU (utilization %, memory controller %), VRAM (used, total, process allocated vs reserved), GPU temperature, GPU power draw, and disk I/O (read/write MB/s).
  - `MON-2.1.AC1` all metrics visible live during a job.
- **MON-2.2** `[P0][1]` Sampling: once per second during jobs, once every 10 s when idle; interval configurable.
  - `MON-2.2.AC1` sample timestamps match the configured interval.
- **MON-2.3** `[P0][1]` Every sample shall be tagged with the active job ID and stage.
  - `MON-2.3.AC1` resource charts can be filtered by stage.
- **MON-2.4** `[P0][1]` VRAM shall be reported both from NVML (driver view) and from PyTorch (memory_allocated vs memory_reserved).
  - `MON-2.4.AC1` both shown side by side; the gap explains the caching allocator.
- **MON-2.5** `[P1][1]` Peak values per stage (peak VRAM, peak RAM, max temperature) shall be saved in the job summary.
  - `MON-2.5.AC1` summary lists peaks for every stage.
- **MON-2.6** `[P1][2]` Thresholds with alerts: VRAM > 90%, RAM > 85%, GPU temp > configurable limit, no progress for T seconds.
  - `MON-2.6.AC1` each alert fires in a simulated test.
- **MON-2.7** `[P1][2]` Alerts shall link to the action taken (pause, fail, smaller batch) per RUN-1.5 to RUN-1.7.
  - `MON-2.7.AC1` alert + action shown together in the event log.

**Tooling:** psutil for CPU/RAM/disk; nvidia-ml-py (NVML) for GPU utilization, VRAM, temperature and power; torch.cuda for allocator stats. Monitor only the RTX 4050, not the integrated Radeon GPU.

**Interpretation note for the UI:** NVML “GPU utilization” means the % of time at least one kernel was running. It doesn’t measure how much of the GPU is actually used. A job can show 100% while using the GPU inefficiently [Established]. Add a tooltip saying so.

#### MON-3 Stage-Specific Monitoring

Each pipeline stage shows what it’s doing, its own metrics, and the resources it should be stressing. That last one tells the engineer where the bottleneck is.

| Stage | “What it’s doing” messages | Stage metrics | Main resource (expected bottleneck) |
|---|---|---|---|
| Ingestion | “Scanning folder… 8,412 files found” · “Reading metadata 4,200/8,412” | Files/s, accepted vs rejected, rejection reasons | Disk I/O, CPU |
| Cleaning | “Hashing images (pHash) 3,100/8,000” · “Comparing hashes: 212 near-duplicate groups found” | Duplicates removed (exact / near / semantic), rejected by reason | CPU (hashing), RAM (hash index) |
| Preprocessing | “Resizing to 384px · normalizing” · “Tokenizing corpus, vocab 12,480” | Items/s, output shape stats, vocab size, length distributions | CPU, RAM |
| Labeling | “Loading Florence-2-base to GPU (0.9 GB)” · “Captioning batch 42/313” · “CLIP scoring batch 10/313” · “Unloading captioner, freeing VRAM” | Img/s, batch latency, CLIP score running mean, filter rate | GPU, VRAM |
| Staging | “Writing manifest stage2.parquet” · “Computing version hash” · “Recording lineage → ds_7f3a9c” | Rows per stage, version ID, bytes written | Disk I/O |
| Training | “Epoch 7/20 · step 140/250” · “Saving checkpoint ckpt_e7” · “Early stopping: val loss stalled for 5 epochs” | Train/val loss, accuracy/F1, LR, gradient norm, step time, samples/s | GPU/VRAM (or CPU for tiny models) |
| Fine-tuning | “Loading base SD 1.5 + LoRA rank 8” · “Gradient checkpointing on” · “Step 400/2000 · saving adapter” | Loss, LR, VRAM headroom, step time, adapter size, sample generations every N steps | VRAM (tightest), GPU temp |
| Inference | “Request r_918 → router → captioner” · “Loading LLM (cold start 3.2 s)” · “Generating 128 tokens” | Latency (p50/p95), tokens/s or img/s, cold vs warm starts, queue depth | GPU/VRAM, RAM (LLM offload) |
| Evaluation | “Running test split (1,200 items)” · “Computing BLEU/chrF” · “Writing eval report” | Metric values, CIs, per-class breakdown, comparison vs baseline | GPU or CPU, depending on model |

- **MON-3.1** `[P0][1]` Each stage shall emit the activity messages and stage metrics listed for it above.
  - `MON-3.1.AC1` running each stage produces its messages and metrics.
- **MON-3.2** `[P1][2]` The dashboard shall flag mismatches between expected and observed bottleneck (e.g., labeling with GPU < 30% while CPU is at 100% → “data loading is the bottleneck: increase DataLoader workers”).
  - `MON-3.2.AC1` the diagnostic fires in a simulated slow-loader test.
- **MON-3.3** `[P1][2]` Model load/unload events (RUN-1.4) shall show VRAM before and after.
  - `MON-3.3.AC1` event shows e.g. “VRAM 4.1 → 0.3 GB after unload”.

#### MON-4 Dashboard Views

- **MON-4.1** `[P0][1]` Live job view: current stage, activity message, progress bar with ETA, and live charts for CPU, RAM, GPU, VRAM and temperature.
  - `MON-4.1.AC1` renders and updates during a job.
- **MON-4.2** `[P0][1]` Pipeline timeline: a horizontal bar per stage showing duration and status, color-coded. Clicking a stage shows its events and resource charts.
  - `MON-4.2.AC1` a full phase-1 run shows all stages.
- **MON-4.3** `[P1][1]` Activity log: a filterable stream of events (by level, stage, job).
  - `MON-4.3.AC1` filters work.
- **MON-4.4** `[P1][2]` Job comparison: two runs’ resource curves overlaid (e.g., bs=16 vs bs=32).
  - `MON-4.4.AC1` overlay renders.
- **MON-4.5** `[P2][2]` Historical view: throughput and peaks across all past jobs.
  - `MON-4.5.AC1` trends shown for the last N jobs.

Live job view layout:

```text
┌ job_0142 · LABELING · ds_7f3a9c ─────────────────────────── ETA 14m 32s ┐
│ ▶ Captioning batch 42/313 · Florence-2-base · bs=16 · fp16              │
│ [████████░░░░░░░░░░░░░░░░░░░░░░] 13%     2.4 img/s                       │
├─────────────── Timeline ────────────────────────────────────────────────┤
│ ingest ✔ 1m12s │ clean ✔ 3m40s │ preprocess ✔ 0m50s │ label ▶ │ stage ○   │
├──── CPU 38% ────┬──── RAM 7.2/16 GB ──┬── GPU 94% ───┬── VRAM 3.9/6 GB ─┤
│  ▁▂▃▂▃▂▃▂▂▃▂▃   │  ▅▅▅▅▅▆▆▆▆▆▆▆       │  ▇▇▇█▇▇█▇▇▇  │  ▆▆▆▆▆▆▆▆▆▆▆     │
│                 │                     │  71°C · 48 W │  alloc 3.1 · rsv 3.6 │
├──── Activity log ───────────────────────────────────────────────────────┤
│ 14:03:11 INFO  Captioning batch 42/313                                  │
│ 14:02:58 INFO  Loaded Florence-2-base to GPU (0.9 GB, 2.1 s)            │
│ 14:02:55 WARN  212 near-duplicate groups removed (2.6% of input)        │
└─────────────────────────────────────────────────────────────────────────┘
```

#### Architecture note

```text
 job process ──events──►┐
                        ├──► collector ──► PostgreSQL (durable)      ⚑ CL-02
 sampler (psutil+NVML) ─┘         │
   tags samples with              └──► WebSocket/SSE ──► dashboard (live)
   active job_id + stage
```

The sampler runs as a separate process/thread from the jobs (this is what NFR-13 requires). It learns which job and stage is active from the event stream, so every resource sample can be tagged without the training loop knowing anything about monitoring.

> **Clarification** `⚑ CL-11`. NVML and psutil numbers come from the sampler. PyTorch's allocated and reserved figures (MON-2.4) can only be read inside the process that owns them, so the job runtime wrapper reports those. The training loop itself still knows nothing about monitoring.

## 4. Non-Functional Requirements

- **NFR-1** VRAM: peak usage < 5.5 GB for any local job.
  - `NFR-1.AC1` logged peak per job.
- **NFR-2** `⚑ CL-03` RAM: peak < 9 GB across all Stratal containers, with the WSL VM capped at 10 GB; datasets are streamed, never fully loaded.
  - `NFR-2.AC1` memory profile on a 20k-image run.
  - `NFR-2.AC2` `⚑ CL-18` 👤 A network trains on a table and on a text with the train stage's memory bounded by the batch and by per-column statistics, not by the rows: on synthetic tables of 100,000 and 2,000,000 rows with the same columns, the stage's peak RSS differs by at most (rows × numeric columns × 8 bytes) + 64 MiB.
  - `NFR-2.AC3` `⚑ CL-18` 👤 On the household power split, with `Date` and `Time` one-hot (2,881 inputs), a network trains for one epoch inside `worker-gpu`'s memory limit, and its peak RSS is recorded in the run's events.
  - `NFR-2.AC4` `⚑ CL-18` 👤 Streaming changes no result: on the same table, seed and config, the fitted preprocessing and every batch's tensors equal those of the in-memory path, and a paused run resumes into the same batches (RUN-1.2).
- **NFR-3** Throughput: captioning ≥ 2 img/s on the RTX 4050 (benchmark, then adjust the target).
  - `NFR-3.AC1` benchmark in README.
- **NFR-4** Reproducibility: same data + config + seed → same splits, same version IDs, and metrics within tolerance.
  - `NFR-4.AC1` two runs compared automatically.
- **NFR-5** Resilience: no job loses more than N minutes of work to a crash, with N = 10 (OC-3, accepted by the owner 2026-11-17).
  - `NFR-5.AC1` kill tests in the test suite.
- **NFR-6** Latency: LLM first token < 2 s; RAG answer < 8 s on local hardware.
  - `NFR-6.AC1` measured on 20 queries.
- **NFR-7** Local-first: works fully offline after models are downloaded; remote is optional. Clarified 2026-12-31 (M21 kickoff): everything that runs on this laptop works fully offline (`HF_HUB_OFFLINE=1`); a bundle's remote execution on Kaggle or Colab (`IMG-1.4`, `RUN-1.14`, `RUN-1.15`, `EVAL-1.6`) is explicitly outside the offline boundary, generalizing `OC-21`.
  - `NFR-7.AC1` phase 1–3 features run with the network disabled.
- **NFR-8** Security: no unsafe deserialization of untrusted files; model downloads only from configured sources.
  - `NFR-8.AC1` code review checklist.
- **NFR-9** Testability: every P0 requirement has at least one automated test named with its ID.
  - `NFR-9.AC1` test_<ID>_* exists for each P0.
- **NFR-10** Observability: structured logs (JSON) with job ID and version ID on every line.
  - `NFR-10.AC1` logs can be filtered by ID.
- **NFR-11** `⊕ CL-15` Monitoring overhead: monitoring shall use < 2% CPU and add < 1% to job runtime.
  - `NFR-11.AC1` benchmark with monitoring on vs off.
- **NFR-12** `⊕ CL-15` Telemetry retention: per-second samples kept 7 days, then downsampled to 1-minute averages.
  - `NFR-12.AC1` retention job verified.
- **NFR-13** `⊕ CL-15` Independence: if the monitoring process crashes, jobs must not crash, and the reverse.
  - `NFR-13.AC1` kill the monitor mid-job → job continues.
- **NFR-14** Storage: with default retention (keep_intermediate = 0), disk use per lineage <= base weights + latest weights + one in-progress checkpoint.
  - `NFR-14.AC1` disk audit after 10 runs matches the bound.
- **NFR-15** Deletion safety: retention deletes are atomic per version (metadata updated only after files are removed; a crash mid-delete leaves a recoverable, consistent state).
  - `NFR-15.AC1` kill during cleanup -> rerun completes without orphaned files or dangling registry rows.

## 5. Out of Scope (all phases)

- Multi-user accounts, authentication, multi-tenancy
- Cloud deployment and distributed / multi-GPU training
- Training large models (>100M params) from scratch
- SDXL-class training
- Production-grade serving (autoscaling, load balancing)
- Live inference served from a remote GPU (chat, *Generate*, `/predict` routed to Kaggle/Colab; added 2026-12-31, M21 kickoff)
- Stratal driving Kaggle's, Colab's, or Google Drive's APIs itself or storing cloud credentials (`ADR-0027` K9; added 2026-12-31, M21 kickoff)

## 6. Open Questions

| Question (as written in the input) | Status |
|---|---|
| Which image dataset for phase 1 (license, size, domain)? | **Resolved 2026-11-15:** a 10k subset of COCO 2017, accepted by the owner (DECISIONS.md, M4) |
| Florence-2 vs BLIP: decide after a 50-image quality + speed test. | **Resolved 2026-11-15:** Florence-2-base with the `<CAPTION>` task, chosen by the owner after spike S-06 (RISKS.md) |
| Translation language pairs (EN<->HI? EN<->KN?). | **Resolved 2026-12-11:** EN↔HI and EN↔KN, chosen by the owner with the M15 plan ("Approved as recommended", MILESTONES K2). EN↔HI is the main pair (fine-tuning and EVAL-1.4); EN↔KN is served through a multi-language MarianMT, not fine-tuned |
| Environment: DECIDED — Docker Compose on WSL2 (required by Celery and Redis). Verify GPU passthrough works on day 1 before any pipeline code. | Decided. WSL-level passthrough verified 2026-11-13; the container-level check is spike S-01 in M0 |

The input ends this section with: "Next: write DATA-4 yourself and send it to me for review. Then start building DATA-1." At the owner's request the agent drafted DATA-4; the owner approved draft v1 on 2026-11-15. DATA-1 is milestone M1.

### Technical constraints

- Target hardware and Dev environment : RTX 4050 laptop (6 GB VRAM) dgpu, 16 GB RAM, Ryzen 7 7840HS with radeon 780M igpu. Optional offload to free remote GPUs (Kaggle/Colab) for heavy fine-tuning jobs.
- Deploy target: Docker + local
- Budget: free tier only
- External services/DB/APIs: has to be fully free. ask if whether email/key is required.

## 7. Tech Stack

Constraints driving choices: local-first, 6 GB VRAM, Windows laptop, resume relevance. Pin exact versions in the lockfile.

### 7.1 Foundation

| | |
|---|---|
| Language | Python 3.11 / 3.12 (verify wheel support per library) |
| Env + deps | uv (lockfile -> reproducibility, NFR-4) |
| Quality | ruff (lint+format), pyright, pre-commit |
| Tests | pytest (+ pytest-xdist); GPU tests behind a marker |
| Config | Pydantic v2 + YAML; pydantic-settings for env |
| Logging | structlog (JSON) -> NFR-10 |

### 7.2 By module

- **DATA** : Pandas + PyArrow, Parquet manifests, DuckDB (SQL on Parquet), Pillow, imagehash (pHash), xxhash/hashlib, PyMuPDF (PDFs)
- **LABEL** : PyTorch, HF transformers (Florence-2 / BLIP, CLIP), open_clip (alt). `⚑ CL-08` Use the native transformers Florence-2 implementation (`florence-community/Florence-2-base`) with a pinned model revision and without `trust_remote_code`.
- **RUN** : Celery workers with Redis as broker.
  - `⚑ CL-01` Queues: "gpu" (prefork pool, concurrency=1) and "cpu" (prefork) for hashing, classical ML, eval. The Celery task only supervises: every job runs in its own child process, which exits when the job ends, so VRAM is fully released.
  - Never initialize CUDA before a fork.
  - Pause/resume: cooperative Redis flag checked every N steps -> checkpoint -> exit; resume = new task from checkpoint. `⚑ CL-01` Hard cancel is the supervisor killing the job's child process; `revoke()` is not relied on.
  - Celery Beat for scheduled jobs (telemetry downsampling, NFR-12).
  - Runs inside Docker/WSL2 (Celery has no official Windows support).
- **BUILD** : PyTorch nn.Module registry, Pydantic layer configs, torchinfo (to verify your own shape/param counts)
- **ML** : scikit-learn (incl. HDBSCAN, HistGradientBoosting), LightGBM, skops (safe persistence)
- **HPO** : Optuna (TPE + MedianPruner); optuna-dashboard optional. Each trial = a job in the RUN queue.
- **EVAL** : torchmetrics, sklearn.metrics, sacrebleu (BLEU/chrF), statsmodels (Wilson CI). `⚑ CL-13` CIDEr is implemented in-house as CIDEr-D, with no Java dependency, and is computed only for datasets that have reference captions.
- **REG** : `⚑ CL-02` PostgreSQL registry tables + checkpoint files; safetensors for weights (cannot execute code, unlike pickle .pt) -> NFR-8
- **LLM** : Ollama (llama.cpp) serving, LangChain + LangGraph, sentence-transformers, FAISS (faiss-cpu)
- **LLM FT** : PEFT (LoRA/QLoRA), bitsandbytes (4-bit), TRL (SFTTrainer), accelerate. Verify bitsandbytes Windows+CUDA support; else WSL2.
- **IMG** : diffusers (SD 1.5), PEFT LoRA, accelerate, 8-bit Adam
- **TRANS** : HF transformers (MarianMT / NLLB-distilled-600M), sentencepiece
- **MON** : psutil, nvidia-ml-py (NVML), torch.cuda memory stats
- **STORE** : PostgreSQL (jobs, events, versions, registry, configs as JSONB) via SQLAlchemy 2.x / SQLModel + Alembic migrations; LISTEN/NOTIFY optional for change events. Redis: Celery broker + pub/sub fan-out of live events and telemetry to WebSockets + job control flags. Parquet + DuckDB: dataset manifests and telemetry archive.

### 7.3 API

FastAPI + Uvicorn; WebSockets (job streams), SSE (one-way feeds); Pydantic -> OpenAPI -> auto-generated TypeScript client (openapi-typescript) so frontend types always match backend.

> **OC-2, accepted by the owner 2026-11-14:** job streams are delivered over SSE, not WebSockets. Where §7.2 and §7.7 say "fan-out to WebSockets", read "fan-out to SSE subscribers". See Appendix B and ADR-0005.

### 7.4 Frontend (React, not Streamlit)

| | |
|---|---|
| Base | React + TypeScript + Vite |
| Styling | Tailwind CSS + shadcn/ui |
| Data fetching | TanStack Query |
| Schema forms | react-jsonschema-form (rjsf) -> UI-2.3 |
| Graph canvas | React Flow (model builder, lineage graph, router view) |
| Charts | Apache ECharts (echarts-for-react) for live streaming |
| Chat | custom components + SSE token streaming |
| Streamlit | throwaway prototypes only |

### 7.5 Ops / tooling

- **CI** : GitHub Actions — ruff, pyright, pytest (CPU), frontend build + typecheck
- **Containers** : Docker Compose on WSL2 from day 1: postgres, redis, api (FastAPI), worker-gpu, worker-cpu, beat, frontend. GPU passthrough via NVIDIA Container Toolkit on WSL2. `⚑ CL-07` Added services: `monitor` (sampler + collector, phase 1), `inference` (phase 2), `ollama` (phase 3). A small PowerShell host script on Windows handles keep-awake and sleep/resume events.
- **Docs** : README, docs/ (this spec, DECISIONS.md, Mermaid architecture diagram)

### 7.6 Deliberately NOT using

| | |
|---|---|
| MLflow / DVC / W&B | they ARE what this project builds; optional "export to MLflow" later |
| RabbitMQ | Redis already serves as broker + pub/sub |
| Airflow/Prefect/Kubeflow | distributed-team orchestration; out of scope |
| Kubernetes | single laptop |
| vLLM | Linux/multi-user throughput focus; Ollama is simpler locally |

### 7.7 Why Postgres + Redis + Celery

"Designed so workers and users can scale out; each component has a specific job":

- **Postgres** : concurrent durable state (sampler + workers + API write simultaneously), JSONB configs/events, migrations.
- **Redis** : Celery broker, live pub/sub fan-out to WebSockets, cooperative job-control flags.
- **Celery** : isolates long GPU jobs from the API, separate gpu/cpu queues, retries, Beat scheduling.

## 8. Engineering standards, known bugs, documentation `⚑ CL-16`

### 8.1 Engineering standards

- Typed everywhere, strict mode; linter + formatter enforced in CI
- Tests: unit for domain logic, integration for API + DB; no mocking the DB in integration tests
- Error handling: `⚑ CL-10` typed errors mapped to one JSON error shape (RFC 9457 problem details plus a stable `code`). See [ADR-0011](decisions/ADR-0011-error-model.md).
- No new dependency without justification
- Conventional commits; one PR per milestone

### 8.2 Known bugs

These are failure modes the design must prevent. Each has a design answer in [ARCHITECTURE.md](ARCHITECTURE.md#10-known-bugs-and-what-prevents-each) and an entry in [ERRORS.md](ERRORS.md).

- **BUG1** - Data after preprocessing and cleaning not being stored,handled and retrieved properly.
- **BUG2** - OOM error due to which program crashes
- **BUG3** - RAM contention during data loading,data processing phases(ram-cpu-ram-gpu-vram) or (ram-cpu-ram)
- **BUG4** - Training interrupted when laptop goes into sleep mode and improper handling of this situation.
- **BUG5** - Stale weights persist in the VRAM after training completion,tests,evals,model transfers or changes during inferencing.
- **BUG6** - improper handling of vram occupancy ,bloated by stale weights.
- **BUG7** - Data bloat during model training runs,pauses or checkpoints and poor versioning issues.

### 8.3 Documentation (only after final approval)

As listed in the input:

| File | Purpose |
|---|---|
| docs/KICKOFF.md | Right after approval, to kickstart the implementation |
| docs/SPEC.md | Everything from PROJECT INPUT plus clarifications, with F-IDs and AC-IDs (F1.AC1...). Nothing from my input may be dropped; flag anything you reworded. |
| docs/ARCHITECTURE.md | Components, data flow diagram, cross-cutting concerns. |
| docs/DATA_MODEL.md | Schema, relations, indexes, invariants. |
| docs/API.md | Interfaces with request/response/error shapes. |
| docs/decisions/ADR-000N-<slug>.md | One per major decision: Context / Decision / Alternatives / Consequences / Status. |
| docs/MILESTONES.md | M0..Mn, each with scope, linked F/AC-IDs, size, and a done-checklist (tests pass, docs updated, demoable). |
| docs/RISKS.md | Risks and spike plans. |
| docs/ERRORS.md | Errors/bugs encountered and solved/fixed |
| docs/DESIGN-SYSTEM.md | (Gate 0 deliverable) |
| docs/SCREEN.md or docs/PAGES.md | (Gate 1 deliverable) |
| CLAUDE.md | Agent instructions |

Inside docs a separate folder (this is not be committed to sent to GitHub, it remains locally on my device ONLY) called learning is for the owner so that I can learn while you build about decisions you and I took and why, how everything is implemented, the structure and workings of the whole system and technical reviews of what algos, codes, dependencies, libraries, models, design was used and why and brief on how they work. Then few questions (an interviewer might ask about my project) with answers.

- docs/learning/Decisions.md
- docks/learning/sys design.md

> **File names used in this repo.** The F-ID scheme is `DATA-2.2.AC1`, not `F1.AC1` `✚ CL-09`. The screen inventory is `docs/SCREENS.md`. The second learning file is `docs/learning/sys-design.md` (typo and space fixed). `docs/learning/` is in `.gitignore`.

### 8.4 Doc maintenance rules (copy into CLAUDE.md)

- Docs are the source of truth. If code and docs disagree, stop and ask.
- Any change to schema, interfaces, or architecture → update the relevant doc in the same change; architectural changes need a new ADR first.
- After each milestone: tick MILESTONES.md, update affected docs.
- Never silently change a requirement; propose the change and wait.

### 8.5 Conventions

- Commit messages reference IDs: `feat(DATA-2.2): pHash near-dup removal`
- Tests reference IDs: `test_DATA_2_2_near_duplicates`
- Every component gets 3 lines in DECISIONS.md: What / How / Why

## 9. AI Agent Working Instructions

(Mirror this section into AGENTS.md / CLAUDE.md at the repo root so coding agents load it automatically.)

### 9.1 General rules

- Every change references a requirement ID (commit, PR, test name).
- Do NOT add a dependency unless a requirement needs it; state which.
- Human owns core logic (dedupe, versioning, batching/VRAM handling, scoring, evaluation, from-scratch layers). Agent may write plumbing (routes, configs, Docker, UI wiring, plots) and must explain any code it writes on request.
- Never mark a requirement done without a passing test_<ID>_* test.
- Record every non-trivial decision in DECISIONS.md (What/How/Why).

### 9.2 UI/UX workflow — DESIGN BEFORE CODE (mandatory gates) `⚑ CL-16`

No UI page or component is implemented until its design is APPROVED by the human. Order:

- GATE 0 Design system -> must be approved before ANY screen design.
- GATE 1 Screen inventory + user flows -> approved.
- GATE 2 Per-screen mockup -> approved (one screen at a time).
- GATE 3 Implementation -> visually matches approved mockup.

Approval protocol:

- After producing a design artifact, the agent STOPS and asks: "Screen <ID> ready for review: <link/path>. Approve, or list changes?"
- Only an explicit "approved" from the human passes the gate. Silence, "looks ok-ish", or partial feedback = NOT approved.
- Each revision is versioned (v1, v2...) and its changes listed.
- Approved mockups are stored in docs/design/screens/<ID>_vN.(html|png) and logged in docs/design/APPROVALS.md: `<date> | <screen ID> | vN | approved by | notes`
- If implementation needs to deviate from an approved mockup, the agent asks first; it never silently diverges.

### 9.3 GATE 0 — Design system (docs/design-system.md + code tokens) `⚑ CL-16`

The agent writes the design system FIRST, covering:

a) **Principles**

- Information-dense but calm: an engineering tool, not a marketing site. Data first, chrome second.
- Status must be readable at a glance (running/paused/failed).
- Avoid generic template look: distinct type pairing, deliberate color, consistent iconography.
- Every screen has defined empty, loading, error, success states.

b) **Tokens** (defined once; exposed as CSS variables + Tailwind theme)

- Color: neutral scale (bg, surface, border, text-primary/secondary/muted), brand/accent, semantic (success, warning, danger, info), job-state colors (queued, running, paused, completed, failed, cancelled, stalled).
- Data-viz palette: categorical (8 colors), sequential, diverging; resource colors fixed app-wide (CPU, RAM, GPU, VRAM, temp).
- Light + dark themes from the same tokens (dark is default for a monitoring tool; both must pass contrast).
- Typography: UI font + monospace font (logs, IDs, metrics); type scale; tabular numerals for all live numbers.
- Spacing scale (4px base), radii, borders, elevation/shadows, z-index layers.
- Motion: durations/easings; respect prefers-reduced-motion.
- Breakpoints: desktop-first (>=1280), usable at 1024.

c) **Components** (each with variants + states: default, hover, focus, active, disabled, loading, error)

Buttons, inputs, selects, toggles, sliders, tabs, tables (sortable, virtualized), cards, badges/status pills, progress bar with ETA, toasts, modals, drawers, tooltips, code/log viewer, metric tile, sparkline, live chart, timeline bar, lineage node, layer node (model builder), chat bubble, empty state, error state.

d) **Patterns**

Forms generated from JSON schema (UI-2.3) styling rules; live-updating numbers (no layout shift); long-running job feedback; destructive-action confirmation; keyboard shortcuts.

e) **Accessibility**

WCAG 2.1 AA contrast; full keyboard navigation; visible focus rings; never encode meaning by color alone (icons/text on status); aria-live for activity log and job status updates.

f) **Deliverables for approval**

- docs/design-system.md
- docs/design/system-preview.html (all tokens + components rendered, light and dark)
- tokens.css / tailwind theme file (implemented only AFTER approval)

### 9.4 GATE 1 — Screen inventory & flows (docs/design/screens.md)

The agent lists every screen with ID, purpose, requirement IDs served, key data shown, and main actions; plus 3-5 core user flows.

Initial inventory:

| ID | Screen | Requirements |
|---|---|---|
| SCR-01 | App shell & navigation | (all) |
| SCR-02 | Datasets list + versions | (DATA-3, UI-2.1) |
| SCR-03 | Dataset version detail + lineage | (DATA-3.3, UI-2.1, UI-2.2) |
| SCR-04 | Pipeline run: live job view | (MON-4.1, MON-4.2, MON-4.3) |
| SCR-05 | Labeling review (accept/reject) | (LABEL-1.5) |
| SCR-06 | Eval report | (EVAL-1.1, EVAL-1.2) |
| SCR-07 | Jobs list / queue control | (RUN-1.1, RUN-1.2) |
| SCR-08 | Model builder canvas | (BUILD-1.*, UI-2.3) |
| SCR-09 | Training config + HPO setup | (BUILD-1.2, HPO-1.*) |
| SCR-10 | HPO results | (HPO-1.5) |
| SCR-11 | Model registry + comparison | (REG-1.*, EVAL-1.3) |
| SCR-12 | Chat (manual + auto/router mode) | (UI-1.1, LLM-*) |
| SCR-13 | System monitor (resources/history) | (MON-2, MON-4.4, MON-4.5) |
| SCR-14 | Settings | (config, thresholds) |

Core flows to diagram: raw folder -> versioned dataset; dataset -> build model -> train -> evaluate; job failure -> diagnose -> resume; chat request -> router -> model -> answer.

### 9.5 GATE 2 — Per-screen mockups

For each screen, in priority order (Phase-1 screens first: SCR-01, 02, 03, 04, 05, 06):

- Low-fi wireframe first (layout + hierarchy only) -> approve.
- Then hi-fi mockup using ONLY design-system tokens/components, with realistic data (real-looking IDs, numbers, log lines).
- Show all states: empty, loading, populated, error; plus dark/light.
- Annotate: which API endpoint feeds each region, what updates live.
- Format: static HTML (preferred, uses real tokens) or PNG export.

### 9.6 GATE 3 — Implementation

- Build only approved screens, using design-system components; no one-off colors/spacing (lint for raw hex values).
- After building, the agent captures a screenshot and compares it to the approved mockup; lists any differences for human sign-off.
- Accessibility check (contrast, keyboard path) before marking done.

END OF SPEC

---

## Appendix A — Change log v0.1 → v0.2

Every difference from the input. All entries were approved by the owner on 2026-11-13 unless marked otherwise.

| ID | Where | Original wording | Now | Why |
|---|---|---|---|---|
| CL-01 | §7.2 RUN | `Queues: "gpu" (--pool=solo, concurrency=1, worker_max_tasks_per_child=1 -> fresh process per job, VRAM fully released)` and `revoke() only for hard cancel.` | gpu queue uses the prefork pool with concurrency 1; the task supervises one child process per job; hard cancel kills the child | The solo pool runs jobs inside the worker process and Celery ignores `max_tasks_per_child` outside prefork, so VRAM was never released. [ADR-0003](decisions/ADR-0003-job-execution-model.md) |
| CL-02 | MON-1.4, §7.2 REG, architecture note | `stored durably (SQLite/DuckDB)`; `SQLite registry tables`; `collector ──► SQLite/DuckDB (durable)` | PostgreSQL is the system of record; Parquet + DuckDB hold manifests and the telemetry archive | The input named two different stores; §7.2 STORE and §7.7 choose PostgreSQL. [ADR-0002](decisions/ADR-0002-postgres-system-of-record.md) |
| CL-03 | NFR-2 | `RAM: peak < 12 GB; datasets are streamed, never fully loaded.` | peak < 9 GB across all Stratal containers, WSL VM capped at 10 GB | The laptop has 15.2 GB usable and WSL saw 7.4 GB by default. [ADR-0007](decisions/ADR-0007-memory-budget.md) |
| CL-04 | §2 Phases | (no slice table) | Phase-1 slice of RUN-1.1–1.5 and UI-2.1 | Phase-1 P0s depend on them. Tags unchanged |
| CL-05 | DATA-6 | (absent) | DATA-6.1 added | MON-3 and the live-view mock show a preprocess stage and BUG1 concerns it, but no requirement defined it |
| CL-06 | RUN-1.1 | `states (queued, running, paused, completed, failed, cancelled)` | `stalled` added as the seventh state | RUN-1.7 and the design tokens already use it |
| CL-07 | §7.5 Containers | `postgres, redis, api (FastAPI), worker-gpu, worker-cpu, beat, frontend` | plus `monitor`, `inference` (phase 2), `ollama` (phase 3) and a Windows host script | NFR-13 needs monitoring in its own process; a per-job GPU worker cannot serve `/predict`; containers cannot see Windows sleep events. [ADR-0005](decisions/ADR-0005-event-and-telemetry-pipeline.md), [ADR-0008](decisions/ADR-0008-sleep-and-suspend-handling.md) |
| CL-08 | §7.2 LABEL | `Pin Florence-2 model revision (trust_remote_code).` | Native transformers implementation, pinned revision, no `trust_remote_code` | Removes remote code execution (NFR-8). [ADR-0009](decisions/ADR-0009-florence-2-native-transformers.md) |
| CL-09 | ID scheme | `F-IDs and AC-IDs (F1.AC1...)` | Module IDs are the F-IDs; criteria are `<ID>.AC<n>` | The input's own conventions use `DATA-2.2` in commits and tests. [ADR-0010](decisions/ADR-0010-requirement-ids-and-traceability.md) |
| CL-10 | §8.1 | `Error handling: <pattern, e.g. typed errors → consistent JSON error shape>` | Typed errors → RFC 9457 problem details with a stable `code` | The placeholder was unfilled. [ADR-0011](decisions/ADR-0011-error-model.md) |
| CL-11 | MON architecture note | (allocator stats source unstated) | PyTorch allocator stats are reported by the job runtime wrapper | Another process cannot read them |
| CL-12 | Storage (no requirement text changed) | (unstated) | Datasets live on a Linux-side Docker volume; raw files are copied in once at ingest | Windows-mounted folders are slow from Linux. [ADR-0004](decisions/ADR-0004-immutable-content-addressed-storage.md) |
| CL-13 | §7.2 EVAL | `pycocoevalcap (CIDEr — needs Java; else implement CIDEr-D yourself or demote to P2)` | In-house CIDEr-D, computed only where reference captions exist | Avoids a Java runtime; CIDEr is undefined without references |
| CL-14 | REG-1 | Two REG-1 blocks. The first reads: `REG-1.1 Version every trained model with full resolved config, dataset version, metrics, checkpoint. -- AC: any model traceable to exact data + config.` `REG-1.2 Model states: base, partial (paused), fully trained. -- AC: states shown and filterable.` `REG-1.3 Fine-tunes store only adapters/deltas (e.g. LoRA), not full weight copies. -- AC: fine-tune version is MBs, not GBs.` `REG-1.4 FastAPI inference endpoint per registered model. -- AC: /predict returns results for sample input.` | One REG-1 block, using the second block's full-sentence wording | Same meaning stated twice |
| CL-15 | NFR-11 to NFR-13 | Stated three times, in two wordings. Long form (twice): `NFR-11 Overhead: monitoring shall use < 2% CPU and add < 1% to job runtime. — AC: benchmark with monitoring on vs off.` `NFR-12 Retention: per-second samples kept 7 days, then downsampled to 1-minute averages. — AC: retention job verified.` `NFR-13 Independence: if the monitoring process crashes, jobs must not crash, and the reverse. — AC: kill the monitor mid-job → job continues.` Short form (once): `NFR-11 Monitoring overhead: < 2% CPU, < 1% added job runtime. -- AC: benchmark monitoring on vs off.` `NFR-12 Telemetry retention: per-second samples kept 7 days, then downsampled to 1-minute averages. -- AC: retention job verified.` `NFR-13 Independence: monitor crash must not crash jobs, and vice versa. -- AC: kill monitor mid-job -> job continues.` | One statement each, in §4, using the long form's sentence and the short form's label | Same meaning stated three times |
| CL-16 | Section numbers | Section 8 absent; "UI/UX workflow" and "GATE 0" unnumbered | Numbered §8, §9.2 and §9.3 | So every part can be cited |
| CL-17 | DATA-2 | (unstated) | "Remove" means mark and keep, with duplicate-group IDs | Needed for leakage-safe splits in DATA-4 |
| CL-18 | NFR-2 | (no acceptance criterion for training) | `NFR-2.AC2` to `AC4`: the train stage streams tables and texts (owner-implemented) | Accepted 2026-11-28. A 2-million-row table could not be trained: the stage loaded and encoded every row first. E-024 to E-026 fixed the same flaw elsewhere. [ADR-0023](decisions/ADR-0023-streaming-training.md) |
| CL-19 | DATA-3, RUN-1, REG-1, REG-3 (new), LLM-1, UI-1.1 | (no way to delete data; versions listed flat; chats in Today and Earlier; one LLM, not choosable; downloaded models not shown) | DATA-3.6, DATA-3.7, RUN-1.11, REG-1.5, REG-3.1, LLM-1.2 added; UI-1.1's manual LLM choice pulled forward | Accepted 2026-11-29 with the M12c plan: the owner asked to delete datasets, versions, jobs, models and chats, to group versions by run and chats by period, to pick the LLM, and to see the downloaded models. [ADR-0024](decisions/ADR-0024-deleting-data.md) |
| CL-20 | §2 | (no phase-3 slice of phase-5 items) | §2 *Phase-3 slice of phase-5 items* added: SCR-12 in manual and *Auto* mode | Accepted with M12's decision 9 on 2026-11-27 but not entered then (MILESTONES.md and SCREENS.md cited CL-18 for it); entered 2026-12-01 with [ADR-0025](decisions/ADR-0025-router-and-refinement.md) |
| CL-21 | IMG-1.4 | (one criterion: the round trip works end to end) | `IMG-1.4.AC2` `[P2]`: a Colab notebook per bundle and a drop-folder import, no credential in Stratal | Accepted 2026-12-09 ("Approved"), after the owner asked for the Colab round trip to be automated and chose option B, and after S-16. [ADR-0027](decisions/ADR-0027-remote-offload-bundles.md) Addendum A; built in M14b |

## Appendix B — Open clarifications (not yet approved)

These are the agent's interpretations. They do not change any requirement text, and each will be confirmed with the owner before the milestone that depends on it.

| ID | Topic | Proposed reading | Needed by |
|---|---|---|---|
| OC-1 | MON-3 "Staging" row | **Resolved 2026-11-14, accepted by the owner:** every stage ends with a commit step (write manifest, compute version ID, record lineage) that emits the Staging messages; it is not a separate pipeline stage | done |
| OC-2 | Job streams: WebSocket or SSE | **Resolved 2026-11-14, accepted by the owner:** job streams use SSE, not the WebSockets listed in §7.3 (MON-1.4 allows either). The feed is one-way and SSE resumes after a disconnect. [ADR-0005](decisions/ADR-0005-event-and-telemetry-pipeline.md) | done |
| OC-3 | Unspecified parameter defaults | **DATA-6.1 part resolved 2026-11-15, accepted by the owner:** the preprocess maximum side defaults to 768 px (MON-3's "384px" is an example message). NFR-5 N = 10 minutes accepted by the owner 2026-11-17. RUN-1.7 T = 300 s accepted by the owner 2026-11-17 (M8 kickoff), with RUN-1.3's checkpoint cadence: every epoch and at least every 5 minutes of training; and RUN-1.6's limits: pause at 83 °C, resume below 75 °C | done |
| OC-4 | Version ID length | **Resolved 2026-11-14:** twelve hex characters, set when DATA-3.2 was implemented at the owner's request. The examples' six (`ds_7f3a9c`) collide too easily | done |
| OC-7 | MON-2.6's thresholds | **Resolved 2026-11-17, accepted by the owner:** "VRAM > 90 %" is 90 % of the card's total (NVML), about NFR-1's 5.5 GB; "RAM > 85 %" is 85 % of the WSL VM's 10 GB | M8 kickoff |
| OC-8 | RUN-1.2's "jobs" | **Resolved 2026-11-17, accepted by the owner:** pause and resume apply to pipeline jobs as well as training jobs. A pipeline pauses cooperatively between batches and resumes from its per-batch caches | M8 kickoff |
| OC-9 | REG-2's `configs/retention.yaml` example | **Resolved 2026-11-17, accepted by the owner:** the retention settings are stored in the database and edited on SCR-14; the YAML example shows their shape, not a file to edit | M8 kickoff |
| OC-10 | §7.2 HPO "Each trial = a job" | **Resolved 2026-11-17, accepted by the owner:** each deep-learning trial is its own job; a classical-ML study runs its trials inside one job (as ADR-0003 foresaw), each trial still logged as events and stored by Optuna | M8 kickoff |
| OC-6 | NFR-11's "2 % CPU" | **Resolved 2026-11-17, accepted by the owner:** a share of the whole machine (all logical CPUs), measured at a worst-case event rate. On this laptop's 16 logical CPUs, 2 % is about a third of one core | M7 done |
| OC-5 | Thresholds owned by the owner | pHash distance (DATA-2.2) and CLIP cut-off (LABEL-1.4) are chosen by the owner from measured distributions. **pHash part resolved 2026-11-15:** 8 of 64 bits, chosen by the owner (measurements in DECISIONS.md). **CLIP part resolved 2026-11-15:** 0.2 on the plain-cosine scale, chosen by the owner from the M4 demo's distribution. **Small images, 2026-11-18:** labelled-images pipelines use 4 bits for near duplicates and 6 for split groups, chosen by the owner from CIFAR-10 measurements (DECISIONS.md, M8) **Semantic duplicates (DATA-2.3, DATA-4.8), 2026-11-21:** a CLIP image similarity of 0.90, chosen by the owner from spike S-10's measurement on coco10k (78 % of 80 % crops grouped, clusters of at most 22 rows); a run that removes them should use 0.95 or more | M3 done / M4 done |
| OC-11 | NFR-4's "metrics within tolerance" for training | **Resolved 2026-11-20, accepted by the owner (M11 kickoff, K12):** two training runs with the same data, config and seed, cuDNN's deterministic mode off (ADR-0014), give test accuracy within 1 percentage point of each other | M11 done |
| OC-12 | MON-3.2's "CPU at 100 %" | **Resolved 2026-11-20, accepted by the owner (M11 kickoff, K5):** the job process's own CPU, in cores, against what it can use, not the whole machine's share (on 16 logical CPUs a saturated loader core is about 6 % of the machine) | M11 done |
| OC-13 | NFR-6's "measured on 20 queries" | **Resolved 2026-11-27, accepted by the owner (M12 decision 11; entered 2026-12-01):** with the GPU free and the model loaded, 19 of 20 queries meet each target: the first token in under 2 s for 10 chat queries, the whole answer in under 8 s for 10 RAG queries. The first query after a load is reported apart. While a job holds the GPU, chat is refused, so NFR-6 does not apply | M12 done |
| OC-14 | LLM-2.1's "correct source chunks" | **Resolved 2026-11-27, accepted by the owner (M12 decision 11; entered 2026-12-01):** on the question set, at least 90 % of the answers whose retrieval found the labelled section cite a chunk of it, and no answer cites a chunk it was not given | M12 done |
| OC-15 | LLM-2.4's "relevant images" | **Resolved 2026-11-27, accepted by the owner (M12 decision 11; entered 2026-12-01):** the owner's judgement of the top 10 for "dogs at night" on coco10k, beside an automated test on planted images | M12 |
| OC-16 | LLM-4.1.AC1's "best F1 on dataset v3" | **Resolved 2026-12-01, accepted by the owner (ADR-0025):** "dataset" stands for a dataset's name; "v3" is its third split version by creation time; "F1" is `test_macro_f1` | M13 |
| OC-17 | LLM-3.1.AC1's "50 requests" | **Resolved 2026-12-01, accepted by the owner (ADR-0025):** 10 for each of SPEC's five routes; image search and the assistant are measured apart | M13 |
| OC-18 | The `phase-3` tag and LLM-5.1 (P2) | **Resolved 2026-12-01, accepted by the owner (ADR-0025):** the tag may come before LLM-5.1, which M13b delivers | M13 |
| OC-19 | IMG-1.3's "CLIP score" | **Resolved 2026-12-04, accepted by the owner (ADR-0026):** CLIP ViT-B/32 (`clip-vit-b-32-laion2b`) cosine of each image against its prompt, on up to 100 test-split captions (the first by row key) × 2 seeds, base against LoRA with the same prompt, seed and settings. The report gives both means, the paired difference with its 95 % interval, better/same/worse counts and a grid; IMG-1.3.AC1 is met when it is generated | M14 |
| OC-20 | IMG-1.4.AC1's "round trip works end to end" | **Resolved 2026-12-04, accepted by the owner (ADR-0027):** met by (a) an automated round trip: export, the bundle's `run.py` in an isolated process with no network and a tiny random model, import and registration; and (b) one real round trip on Kaggle or Colab by the owner, recorded as S-16. Runs on different GPUs are not expected to give the same weights; NFR-4 (OC-22) applies within one machine | M14 |
| OC-21 | NFR-7.AC1 and phase 4 | **Resolved 2026-12-04, accepted by the owner (ADR-0026):** NFR-7.AC1 also covers phase 4's local features: generation, LoRA training and the before/after report run with the network disabled. A bundle's remote run (IMG-1.4) is outside it | M14 |
| OC-22 | NFR-4 for phase 4 | **Resolved 2026-12-04, accepted by the owner (ADR-0026):** generation: the same request (prompt, seed, settings, model, adapter) gives the same image on this machine. LoRA: two runs with the same data, config and seed give final validation losses within 2 % and CLIP-score means within 0.005; the `encode` cache key is the same | M14 |
| OC-23 | Automating the Colab round trip | **Resolved 2026-12-09, accepted by the owner (ADR-0027 Addendum A):** entered as CL-21, `IMG-1.4.AC2`. Met by Addendum A's tests (the notebook, the drop-folder watcher, the round trip through the folder) and one owner run on Colab (S-16b) | M14b |
| OC-24 | TRANS-1.1.AC1's "the supported language pairs" | **Resolved 2026-12-11, accepted by the owner (ADR-0028); amended the same day (ADR-0028 Addendum A, after S-17b):** en↔hi and en↔kn with MarianMT (M15 K2), and all six directions among en, hi and kn with NLLB-200-distilled-600M, Hindi↔Kannada included, run as a short GPU job. Hindi↔Kannada with MarianMT offers NLLB instead. Each direction translates its test pairs: IITB's test set for Hindi, OPUS-100's `en-kn` test for Kannada. Kannada's BLEU on OPUS-100 is not a quality measure (S-17: its test strings very likely overlap MarianMT's training data) | M15 |
| OC-25 | TRANS-1.2.AC1's "BLEU on test improves over base" | **Resolved 2026-12-11, accepted by the owner (ADR-0028 rule 31):** on IITB's official test set, sacreBLEU's corpus BLEU with its signature; the paired bootstrap's 95 % interval for the difference from the base excludes 0 | M15 |
| OC-26 | EVAL-1.4.AC1's "tiny seq2seq" | **Resolved 2026-12-11, accepted by the owner (ADR-0028 rule 25):** a Transformer encoder–decoder of 4 + 4 layers, width 256, with MarianMT's tokenizer (about 23 M parameters), trained from random weights on the same split version as the MarianMT it is compared with; BLEU and chrF of both in one report | M15 |
| OC-27 | NFR-4 for phase 5 | **Resolved 2026-12-11, accepted by the owner (ADR-0028):** the same text, direction, model and adapter give the same translation on this machine. Two seq2seq runs with the same data, config and seed give final validation losses within 2 % | M15 |
| OC-28 | TRANS-1.1's languages beyond OC-24 | **Resolved 2026-12-12, accepted by the owner (ADR-0028 Addendum B), at the owner's request:** *Translate* offers every language the pulled translators know: *Fast* (MarianMT) English, Hindi, Kannada, Malayalam, Tamil and Telugu, each with English; *Better* (NLLB-200-distilled-600M) its 202 language codes, any to any. OC-24's measured directions are unchanged (en↔hi, en↔kn, each with its test set). The others are offered, not measured, and the screen says so. *Auto* and parallel-text datasets keep English, Hindi and Kannada | M15 |

## Appendix C — Requirement counts

| Phase | Numbered requirements |
|---|---|
| 1 | 31, plus DATA-4.1 to DATA-4.8 (written 2026-11-15) and DATA-6.1 (added) |
| 2 | 58 |
| 3 | 12 |
| 4 | 5 |
| 5 | 5 |
| Total from the input | 111, plus NFR-1 to NFR-15; 120 numbered requirements with DATA-4 and DATA-6.1 |
