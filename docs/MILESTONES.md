# Stratal — Milestones

| | |
|---|---|
| Status | M0 merged 2026-11-14. M1 merged 2026-11-14. M2 merged 2026-11-15. M3 merged 2026-11-15 (DATA-2.1 and DATA-2.2 written by the agent at the owner's request; OC-5 threshold 8). M4 merged 2026-11-15 (all four owner units written by the agent at the owner's request; Florence-2 `<CAPTION>`; CLIP threshold 0.2). M5 merged 2026-11-16 (DATA-4 drafted, and its units and the EVAL-1.1 statistics written, by the agent at the owner's request; DATA-4.8 moved to M7). M6 merged 2026-11-17 (SCR-01 to SCR-07 slice, each through G3; two contrast rules added to the design system). M7 merged 2026-11-17: phase 1 accepted on a measured 20,000-image run, tagged `phase-1`; DATA-2.3 and DATA-4.8 moved to M11. M8 merged 2026-11-19 (training runtime, registry, retention and inference; SCR-07 v2, SCR-04 v2, SCR-11 and SCR-14 through G3; RUN-1.4 and RUN-1.5 written by the agent at the owner's request). M9 merged 2026-11-19 (the model builder: graph specs checked in plain Python, compiled to PyTorch, templates; SCR-08 and SCR-09 through G3; BUILD-1.8 written by the agent at the owner's request). M10 merged 2026-11-20 (tables and texts, classical ML, EVAL-1.2's task metrics, HPO with Optuna; SCR-09's study part, SCR-10 and SCR-11's task metrics through G3; EVAL-1.2 written by the agent at the owner's request, K1). M11 merged 2026-11-24: phase 2 accepted (the Small CNN template trained through the API on CIFAR-10, test 83.97 % and 84.00 % with one seed), tagged `phase-2`; MON-4.5 built; the phase-3 plan (M12–M13) approved. M11b merged 2026-11-26: table transforms (SCR-15), the Columns tab, encodings incl. the network embedding, streaming ingest, the *Start pipeline* drawer fixed; reopened 2026-11-26 at the owner's request for DATA-1.4.AC2 (tables saved as delimited text, detected and converted automatically) and merged again the same day. G0 and G1 approved 2026-11-15; G2 passed for every phase-1 screen (SCR-01 to SCR-06, SCR-07 slice) 2026-11-15. Phase-2 plan (M8–M11) approved 2026-11-17 |
| Planning style | Phases 1 and 2 (M0–M11) are planned in detail; phase 2's detail was approved on 2026-11-17. Phases 3–5 (M12–M15) are outlined and get detailed, with the owner's approval, when the previous phase closes |

## Rules

- A box is ticked only when its test passes or its evidence exists. A requirement is never marked done without a passing `test_<ID>_*` (SPEC §9.1).
- Every milestone ends with: tests pass, docs updated, demo shown, owner's OK to merge its branch into `main`.
- After each milestone: tick this file and update affected docs (SPEC §8.4).
- Sizes are relative (S, M, L), not durations.
- 👤 marks work the owner implements ([ADR-0012](decisions/ADR-0012-working-model-and-git-workflow.md)).

## Overview

| | Milestone | Phase | Size | Status |
|---|---|---|---|---|
| M0 | Environment proof, skeleton, docs | 1 | M | Done 2026-11-14 |
| M1 | Ingestion, manifests, versions, lineage | 1 | M | Done 2026-11-14 |
| M2 | Job and event spine | 1 | L | Done 2026-11-15 |
| M3 | Cleaning and preprocessing | 1 | M | Done 2026-11-15 |
| M4 | Labeling | 1 | L | Done 2026-11-15 |
| M5 | Splits, review, eval report | 1 | M | Done 2026-11-16 |
| M6 | Phase-1 screens | 1 | L | Done 2026-11-17 |
| M7 | Phase-1 acceptance | 1 | M | Done 2026-11-17 |
| M8 | Training runtime and registry | 2 | L | Done 2026-11-19 |
| M9 | Model builder | 2 | L | Done 2026-11-19 |
| M10 | Classical ML, HPO, task metrics | 2 | L | Done 2026-11-20 |
| M11 | Dashboards and monitoring completion | 2 | L | Done 2026-11-24 |
| M11b | Tabular transforms | 2 | M | Done 2026-11-26 (with DATA-1.4.AC2, delimited-text tables) |
| M12 | LLM serving and RAG | 3 | L | Merged 2026-11-27; the owner's threshold and "dogs at night" verdict still open |
| M12b | Streaming training | – | M | Done 2026-11-28 |
| M12c | Housekeeping and model choice | – | M | Done 2026-12-01 |
| M13 | Router, tools, caption refinement | 3 | L | Merged 2026-12-02: phase 3 accepted, tagged `phase-3`; M14's plan waits for approval |
| M13b | QLoRA | 3 | M | Done (merged into `main` 2026-12-03; held-out loss 3.587 → 1.945 on dolly15k) |
| M14 | Text→image and LoRA | 4 | L | Merged 2026-12-09: phase 4 accepted, tagged `phase-4`; ADR-0027 Addendum A (a Colab notebook and a drop folder) accepted the same day for M14b |
| M14b | Colab notebook and drop folder | 4 | S | Merged 2026-12-11: the Colab notebook and the drop folder (IMG-1.4.AC2); S-16b on a T4 picked up and imported |
| M15 | Translation, chat UI, polish | 5 | L | Merged 2026-12-24: phase 5 accepted, tagged `phase-5` |

## Design gates (run alongside the backend milestones)

No UI is implemented before its design is approved (SPEC §9.2). The gates wait on the owner, so they start early.

| Gate | Deliverable | Starts | Unblocks |
|---|---|---|---|
| G0 | `docs/DESIGN-SYSTEM.md` and `docs/design/system-preview.html` | alongside M1 | every screen design |
| G1 | `docs/SCREENS.md`: screen inventory and core flows | after G0 is approved | G2 |
| G2 | Mockups, one screen at a time, low-fi then hi-fi: SCR-01, 02, 03, 04, 05, 06 | alongside M2–M5 | M6 |
| G3 | Implementation that matches the approved mockups | M6 | – |

Approvals are logged in `docs/design/APPROVALS.md`. Only an explicit "approved" passes a gate.

- [x] G0 approved (v1, 2026-11-15)
- [x] G1 approved (v1, 2026-11-15)
- [x] G2 approved: SCR-01 (low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-01_v1.html`)
- [x] G2 approved: SCR-02 (low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-02_v1.html`)
- [x] G2 approved: SCR-03 (low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-03_v1.html`)
- [x] G2 approved: SCR-04 (low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-04_v1.html`)
- [x] G2 approved: SCR-05 (low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-05_v1.html`)
- [x] G2 approved: SCR-06 (low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-06_v1.html`)
- [x] G2 approved: SCR-07 phase-1 slice (added by the owner's choice on SCREENS.md open point 1; low-fi v1 and hi-fi v1, 2026-11-15; `docs/design/screens/SCR-07_v1.html`)

---

## M0 — Environment proof, skeleton, docs

**Size** M · **Branch** `m0-environment` · **Serves** NFR-8, NFR-9, NFR-10; ADR-0001, ADR-0007, ADR-0011

**Scope**

- The documentation set.
- The owner's four setup steps (see [KICKOFF.md](KICKOFF.md#what-the-owner-does-next)).
- Spikes S-01 to S-05 ([RISKS.md](RISKS.md#spike-plans)), run before any pipeline code, as the input requires.
- Project skeleton: Python 3.12 with uv and a lockfile; ruff, pyright in strict mode, pytest, pre-commit; `stratal.core` with settings, JSON logging and the error model; a FastAPI app with a health endpoint; Compose with postgres, redis and api; a worker image that can use the GPU; Alembic initialised; the CI workflow file; the NFR-9 meta-test.

**Done when**

- [x] Documentation set written and committed
- [x] Docker Desktop running, disk image on D:, `.wslconfig` in place, downloads approved (done by the agent on the owner's instruction, 2026-11-13)
- [x] S-01: the GPU is visible in a container and PyTorch reports CUDA available
- [x] S-02: behaviour at the VRAM limit recorded; cap fraction chosen (0.85)
- [x] S-03: sleep and wake behaviour recorded (one run; a GPU job survived a 705 s sleep)
- [x] S-04: file I/O speed recorded
- [x] S-05: metric availability inside containers recorded
- [x] `docker compose up` brings postgres, redis and api to healthy
- [x] `GET /api/v1/health` returns ok, and an error response has the problem-details shape (`test_API_health_*`, `test_ADR_0011_*`)
- [x] `test_NFR_10_*`: every log line is JSON and carries the bound IDs
- [x] `test_NFR_9_*`: the meta-test runs and reports no done-but-untested P0
- [x] ruff, pyright (strict) and pytest pass locally; CI workflow file present (first green run on GitHub 2026-11-15, after E-009 was fixed)
- [x] README has real setup and run steps
- [x] RISKS.md, ERRORS.md and affected ADRs updated with spike results
- [x] The old 84.6 GB Docker disk image on C: deleted on the owner's instruction; the D: image compacted from 89.7 GB to 40.9 GB
- [x] Demo: stack up, health endpoint, GPU check output (shown in the session of 2026-11-13)
- [x] Owner's OK to merge into `main` ("go ahead and finish M0", 2026-11-14)

**Carried forward, not blocking:** the Mermaid diagrams in ARCHITECTURE.md and DATA_MODEL.md have not been rendered. The CI workflow first ran on 2026-11-15, when `main` was pushed to GitHub. It was rejected for a workflow-file error (`runner.temp` in job-level `env`), then failed on a real deadlock (E-009); both are fixed and CI has been green since.

## M1 — Ingestion, manifests, versions, lineage

**Size** M · **Branch** `m1-ingest-versioning` · **Serves** DATA-1.1, DATA-1.2, DATA-1.3, DATA-3.1, DATA-3.2, DATA-3.3, DATA-3.4, DATA-5.1

**Scope**

- A deterministic synthetic fixture generator: images with planted corrupt files, exact copies, JPEG 90/70 pairs and undersized images. Used by tests in every later milestone.
- Blob store; manifest reader and writer (atomic, streamed).
- Ingest stage as a library function: scan, copy and hash, read metadata, reject corrupt and undersized files.
- `datasets` and `dataset_versions` tables with the first migration; version registration and lineage.
- Dataset-type registry with image–caption schema validation.
- CLI: ingest a folder, list versions, show lineage.
- 👤 Version-ID derivation (DATA-3.2). Stub and tests supplied; open clarification OC-4 settled by the owner.

**Done when**

- [x] `test_DATA_1_1_*`: a 10k-file folder gives a stage-0 manifest with 10k rows
- [x] `test_DATA_1_2_*`: 5 planted corrupt files give 5 rejected rows, each with a reason
- [x] `test_DATA_1_3_*`: the minimum size comes from config; undersized images are flagged
- [x] `test_DATA_3_1_*`: the stage writes a manifest with a status and content hash per row
- [x] `test_DATA_3_2_*`: same input and config give the same ID; any change gives a new one — implemented by the agent at the owner's request on 2026-11-14 (24 tests)
- [x] `test_DATA_3_3_*`: lineage can be walked from any version back to raw
- [x] `test_DATA_3_4_*`: a second version adds only manifest bytes plus new files
- [x] `test_DATA_5_1_*`: rows missing a caption or a file are rejected with a report
- [x] Invariants INV-01 to INV-04 and INV-07 covered by tests. INV-06 (a stage keeps its parent's row count) is first exercised by a real second stage in M3
- [x] Demo: ingest from the CLI; rerun gives the same version ID; lineage printed (76-file folder: `ds_252406f6f2a9` twice, then `ds_dc71db1c8a78` with a different minimum size)
- [x] Docs updated (DATA_MODEL, API, DECISIONS, learning notes)
- [x] Owner's OK to merge (2026-11-14)

**Note on DATA-3.1, DATA-3.3 and DATA-3.4.** Their unit tests still use a stand-in for the version identity, so they prove the plumbing in isolation. The end-to-end path with the real identity is covered by the CLI demo above, not yet by an automated test.

## M2 — Job and event spine

**Size** L · **Branch** `m2-job-event-spine` · **Serves** MON-1.1–1.5, MON-2.1–2.5, MON-3.1 (ingestion, staging), NFR-10, NFR-13, the phase-1 slice of RUN-1.1 and RUN-1.2; BUG2, BUG4

**Before starting:** ADR-0005 accepted; open clarifications OC-1 and OC-2 confirmed. All three accepted by the owner on 2026-11-14.

**Scope**

- Tables: `jobs`, `job_stages`, `job_transitions`, `events`, `resource_samples`, `process_samples`.
- State machine with validated, logged transitions; cancel.
- Celery `cpu` and `gpu` workers; supervisor and child; the job context.
- Event emitter (stream plus spool), collector, SSE endpoints with replay.
- Sampler (psutil + NVML) with tagging and interval switching; the job's own reporter thread; ETA; stage peaks and job summary.
- Watchdog v1: dead-job detection from heartbeats.
- Host script v1: keep-awake and power events.
- Jobs, events and telemetry endpoints. Ingestion runs as a pipeline job.

**Done when**

- [x] `test_MON_1_1_*`: a job's full timeline is rebuilt from the event log alone
- [x] `test_MON_1_2_*`: activity messages with key parameters appear live
- [x] `test_MON_1_3_*`: a WARN or ERROR without reason and action is rejected; an OOM-style event carries its suggested action
- [x] `test_MON_1_4_*`: events survive a restart of api and monitor; SSE delivers within 1 s
- [x] `test_MON_1_5_*`: ETA within ±20% once 10% is complete, on a steady synthetic stage
- [x] `test_MON_2_1_*`: every listed metric is recorded (GPU fields under the gpu marker)
- [x] `test_MON_2_2_*`: sample timestamps match the configured interval, active and idle
- [x] `test_MON_2_3_*`: samples are tagged with job and stage
- [x] `test_MON_2_4_*` (gpu): NVML and PyTorch figures recorded side by side
- [x] `test_MON_2_5_*`: the job summary lists peaks for every stage
- [x] `test_MON_3_1_*`: ingestion and staging emit their listed messages and metrics
- [x] `test_RUN_1_1_*` (slice): transitions logged; invalid transitions rejected
- [x] `test_NFR_10_*`: job logs carry job ID and version ID on every line
- [x] `test_NFR_13_*`: kill the monitor mid-job and the job continues; kill the job and the monitor continues
- [x] `test_BUG2_*`: a child killed by a signal leaves the job failed with a reason and the worker healthy
- [x] `test_BUG4_*`: a frozen worker container resumes or recovers when unfrozen
- [x] Demo: start an ingest job through the API, watch events and samples arrive, kill things (2026-11-14: 1,535 files to `ds_389dd9b94119`; monitor killed mid-job; child killed then retried; worker frozen 45 s and recovered on attempt 2)
- [x] Docs updated; ADR-0003 and ADR-0005 confirmed or amended

**Not built in M2, carried forward:** `GET /system` (API.md §3.1); `from_version` in the pipeline request (no stage consumes a version until M3); the host script is v1 and its sleep detection has not been tried against a real sleep.

- [x] Owner's OK to merge (2026-11-15, after the MON-2.4 GPU test was fixed for E-008)

## M3 — Cleaning and preprocessing

**Size** M · **Branch** `m3-clean-preprocess` · **Serves** DATA-2.1, DATA-2.2, DATA-6.1, MON-3.1 (cleaning, preprocessing); BUG1

**Before starting:** open clarification OC-3 (preprocess size) confirmed. **Done 2026-11-15:** 768 px, accepted by the owner.

**Scope**

- Clean stage shell; pHash values kept in the derivation cache.
- Exact-duplicate grouping (DATA-2.1) and near-duplicate detection (DATA-2.2). Owner units, written by the agent at the owner's request on 2026-11-15 (ADR-0012). 👤 The threshold is the owner's: 8, chosen 2026-11-15 (OC-5).
- Preprocess stage: resize, apply EXIF orientation, convert to RGB, store the copy.
- Carried from M2: `from_version` in the pipeline request.

**Agent's part built 2026-11-15:** stubs, strict expected-failure tests and fakes for DATA-2.1 and DATA-2.2 (`src/stratal/data/dedupe.py`; 16 tests in `tests/unit/test_DATA_2_1_*.py` and `test_DATA_2_2_*.py`); the clean shell; the preprocess stage; the derivation cache; stage memoization; `from_version`.

**DATA-2.1 and DATA-2.2 written 2026-11-15** by the agent, at the owner's request ("you write it"). The expected-failure markers are removed and the 16 contract tests pass. Twelve more tests (`test_DATA_2_dedupe_decisions.py`) pin the choices the contract left open: the keepers, transitive grouping, unusual image modes, the threshold's edges. An integration test runs the real units in a pipeline job. The owner accepted the threshold of 8 on 2026-11-15 from the measured distances in DECISIONS.md.

**Done when**

- [x] `test_DATA_2_1_*`: 20 planted exact copies are marked, one kept per group (units written by the agent at the owner's request)
- [x] `test_DATA_2_2_*`: the same image at JPEG 90 and 70 leaves one kept (same; at the chosen threshold of 8)
- [x] 👤 Near-duplicate threshold chosen from the measured distances (OC-5): 8, accepted by the owner 2026-11-15 (`test_DATA_2_2_default_threshold_is_the_owners_choice`)
- [x] `test_DATA_6_1_*`: copies exist and respect the maximum; originals kept; a rerun adds nothing; a new maximum gives a new version ID
- [x] `test_MON_3_1_*`: cleaning and preprocessing emit their listed messages and metrics (the clean stage's with fakes for the owner's units)
- [x] `test_BUG1_*`: every stage's output reloads by version ID and equals what was written
- [x] Invariant INV-05 holds after clean: the stage refuses to commit a version that breaks it (`test_INV_05_*`)
- [x] Demo: ingest → clean → preprocess as one pipeline job (2026-11-15, `job_0005` on the live stack). 595 planted files in `sources/demo-m3`: 580 ingested; 20 exact and 20 near duplicates marked, with every JPEG 90 kept over its JPEG 70; 540 copies at ≤ 768 px. Final version `ds_ad9a39e33ab5`
- [x] Docs updated (2026-11-15, including the OC-5 choice; learning notes §5e and §20)
- [x] Owner's OK to merge (2026-11-15, "Yes, merge and push")

## M4 — Labeling

**Size** L · **Branch** `m4-labeling` · **Serves** LABEL-1.1–1.4, MON-3.1 (labeling), NFR-1, NFR-3, NFR-7, NFR-8, the phase-1 slice of RUN-1.4 and RUN-1.5; BUG2, BUG5, BUG6

**Before starting:** phase-1 dataset chosen (open question); model-weight downloads approved. **Dataset chosen 2026-11-15:** a 10k subset of COCO 2017, accepted by the owner. Downloads approved 2026-11-15: COCO annotations and 10,000 images; Florence-2-base, CLIP ViT-B/32 (LAION) and BLIP-large.

**Scope**

- Model allow-list and an explicit pull command; the hub is offline at run time.

**Agent's part built 2026-11-15:** allow-list and pull command; captioner and CLIP adapters (`stratal.label.hf`) with fakes; spike S-06; the GPU lease; label and filter stage shells, run end to end as one job with fakes (`test_M4_pipeline.py`); stubs, strict expected-failure tests and fakes for the four owner units. Until they are written, a pipeline job fails at `label` with a reason naming the missing unit; `"until_stage": "preprocess"` stops before it.
- Captioner interface with Florence-2 and BLIP adapters and a deterministic fake for CPU tests.
- Spike S-06: Florence-2 vs BLIP on 50 images, quality and speed.
- GPU lease primitive; label and filter stage shells.
- Caption batching loop with resume (LABEL-1.1, LABEL-1.2). Owner unit, written by the agent at the owner's request on 2026-11-15 (ADR-0012).
- VRAM manager v1: load under the cap, unload and verify, OOM backoff (slice of RUN-1.4, RUN-1.5). Owner unit, written by the agent at the owner's request.
- CLIP scoring (LABEL-1.3) and the filter rule (LABEL-1.4). Owner units, written by the agent at the owner's request. 👤 The threshold is the owner's: 0.2, chosen 2026-11-15 (OC-5).
- Spike S-07: memory under the container limits. **Done 2026-11-15:** every container under half its limit on 2,000 images; limits kept (RISKS.md).

**Done when**

- [x] S-06 report delivered; owner decides Florence-2 vs BLIP (2026-11-15: Florence-2-base, `<CAPTION>`)
- [x] `test_LABEL_1_1_*`: every accepted row has a caption and a model version (units written by the agent at the owner's request)
- [x] `test_LABEL_1_2_*`: kill at 60%, restart, completes; no finished image is captioned twice
- [x] `test_LABEL_1_3_*`: a score is present for every pair
- [x] `test_LABEL_1_4_*`: rows below the threshold are marked with a reason, not deleted
- [x] 👤 CLIP threshold chosen from the measured distribution (OC-5): 0.2, kept by the owner 2026-11-15 (`test_LABEL_1_4_default_threshold_is_the_owners_choice`)
- [x] `test_MON_3_1_*`: labeling emits its listed messages and metrics (the shell's, with fakes; the caption loop's and VRAM manager's are in the owner's tests)
- [x] `test_BUG5_*` (gpu): VRAM returns to baseline after unload and after the stage's process exits
- [x] `test_BUG6_*`: a second process cannot take the GPU lease (also: a dead holder releases it)
- [x] `test_BUG2_*` (gpu): an oversized batch produces a WARN with a smaller batch and the stage completes
- [x] `test_NFR_1_*` (gpu): logged peak VRAM is under 5.5 GB (test: 3.78 GB reserved + context; demo log: 4.20 GB card-wide)
- [x] NFR-3 benchmark recorded; target adjusted with the owner if needed (README: about 10 img/s captioning, five times the target; no change needed)
- [x] `test_NFR_7_*`: the label stage runs with the network disabled after models are pulled (every socket connection refused)
- [x] `test_NFR_8_*`: no `trust_remote_code` in source; a model outside the allow-list is refused (also: every file pinned by hash, a mismatched file is not kept)
- [x] Demo: label 1,000 images and watch it live through the API (2026-11-15, `job_0006`: 1,000 COCO images through all five stages in about 2 min 20 s; 994 labelled, 9 filtered at 0.2; final version `ds_ef5728d21725`)
- [x] Docs updated (2026-11-15; learning notes §5f and §21)
- [x] Owner's OK to merge (2026-11-15, "Yes, merge and push")

## M5 — Splits, review, eval report

**Size** M · **Branch** `m5-split-review-eval` · **Serves** DATA-4, LABEL-1.5, EVAL-1.1, DATA-5.1 (in the pipeline), NFR-4

**Before starting:** 👤 DATA-4 written by the owner and reviewed. **Done 2026-11-15:** drafted by the agent at the owner's request, v1 approved by the owner and moved into SPEC.md.

**Scope**

- Split stage shell. 👤 Split assignment and leakage grouping per DATA-4.
- Review sessions: sampling, decisions, storage, endpoints.
- Report assembly. 👤 Report statistics, including the Wilson interval.
- Evaluate stage; schema validation applied in the filter stage.

**Done when**

- [x] DATA-4 is in SPEC.md with IDs and criteria, approved (2026-11-15, v1)
- [x] 👤 `test_DATA_4_*`: one test per criterion in DATA-4. **2026-11-16:** the units were written by the agent at the owner's request. 65 unit and 7 integration `test_DATA_4_*` tests pass, covering every criterion of DATA-4.1 to DATA-4.7. The two criteria worded "on the COCO 10k version" were checked on it (`job_0013`, split `ds_3f6fcc420a27`). DATA-4.1.AC1: all 9,838 accepted rows have one split and no other row has one; 7,870 / 984 / 984 against 7,870.4 / 983.8 / 983.8; all 12 strata within one group. DATA-4.2.AC2: 0 of 16,456,416 cross-split pairs within 12 bits or in one duplicate group. DATA-4.8 (P2) moved to M7 with DATA-2.3, which it needs, by the owner's decision of 2026-11-16
- [x] `test_LABEL_1_5_*`: N rows sampled; decisions stored and linked to the version (2026-11-16; 4 unit and 4 integration tests, with `test_DATA_4_7_*` for the split on each item)
- [x] 👤 `test_EVAL_1_1_*`: a report per version with all four parts; the interval checked against known values (2026-11-16; statistics written by the agent at the owner's request; Wilson against Newcombe 1998, table I; a report per version in the integration tests)
- [x] `test_NFR_4_*`: two runs with the same data, config and seed give the same splits and version IDs (2026-11-16; with the owner's DATA-4 units. The test found E-010, fixed)
- [x] Demo: the full pipeline on 1,000 images, a 50-row review, the report (2026-11-16). `job_0012` ran coco1k from its source folder through all seven stages in 35 s, reusing cached work (computed in `job_0006` and `job_0010`). Split `ds_7ffe080f799f`: 788 / 99 / 98, all 12 strata within one group, 0 leaks. Review `rev_0002` (50 rows, seed 143108104) was judged by the agent at the owner's request, from the images: 45 accepted, 90 %, Wilson 95 % interval 78.6–95.7 %; all 5 rejects in train (test 8/8, val 4/4). Report 5 has all four parts, with the review
- [x] Docs updated (2026-11-16: API, DATA_MODEL, DECISIONS, ERRORS, ARCHITECTURE, README; learning notes)
- [x] Owner's OK to merge ("Move it, then merge", 2026-11-16)

## M6 — Phase-1 screens

**Size** L · **Branch** `m6-phase1-ui` · **Serves** MON-4.1, MON-4.2, MON-4.3, the phase-1 slice of UI-2.1; screens for DATA-3, LABEL-1.5, EVAL-1.1

**Before starting:** G0, G1 and G2 approved for SCR-01 to SCR-06 and the SCR-07 slice.

**Scope**

- Frontend scaffold with the stack in SPEC §7.4; tokens from the approved design system; generated TypeScript client.
- SCR-01 app shell, SCR-02 datasets and versions, SCR-03 version detail and lineage, SCR-04 live job view, SCR-05 labeling review, SCR-06 eval report.
- SCR-07 phase-1 slice: jobs list with state and kind filters, open, cancel, retry (owner's choice, 2026-11-15; uses the phase-1 slice of RUN-1.1 and RUN-1.2 already built in M2).

**Done when**

- [x] Each screen built only after its G2 approval is logged (all G2 rows 2026-11-15, before any screen code)
- [x] `test_MON_4_1_*`: the live job view renders and updates during a job (2026-11-17; `test_MON_4_1_live_view_renders_and_updates_during_a_job`, Vitest with a fake event source)
- [x] `test_MON_4_2_*`: the timeline shows every stage; clicking one shows its events and charts (2026-11-17)
- [x] `test_MON_4_3_*`: filters by level, stage and job work (2026-11-17; two Vitest tests, and `test_MON_4_3_events_tail_and_minimum_level` against the API)
- [x] Per screen: screenshot compared with the approved mockup, differences listed and signed off (G3): SCR-01 to SCR-07, 2026-11-16 to 2026-11-17, in `docs/design/g3/` and `docs/design/APPROVALS.md`
- [x] Per screen: contrast and keyboard path checked. Two design-system contrast rules came out of it: light state text on its tint (SCR-04) and dark pills on selected rows (SCR-07)
- [x] No raw hex colours outside the token files (lint: `scripts/no-raw-hex.mjs`, in `check.ps1`)
- [x] Frontend typecheck and build pass (in `check.ps1`; the bundle is 1.5 MB, code-splitting left for later)
- [x] Demo: run a pipeline and follow it in the browser (2026-11-17). From SCR-02, "Continue the pipeline from here" on demo's preprocess version `ds_be4049a8a755` started `job_0024` (label, filter, split, evaluate); SCR-04 followed it live to completion in 18 s (captions reused from cache), and SCR-06 showed report 11: 1,500 of 1,535 rows kept, acceptance not measured. Earlier, SCR-06 built report 10 and followed `job_0021` in place, and SCR-07 cancelled and retried live jobs. The SCR-07 check found two identical jobs racing to commit one version (`job_0022`, reported to the owner)
- [x] Docs updated (2026-11-17: API, DATA_MODEL, DECISIONS, ARCHITECTURE, README, CLAUDE.md, SCREENS, DESIGN-SYSTEM, APPROVALS, the G3 records; learning notes)
- [x] Owner's OK to merge ("OK to merge", 2026-11-17)

## M7 — Phase-1 acceptance

**Size** M · **Branch** `m7-phase1-acceptance` · **Serves** the phase-1 done-definition; NFR-1, NFR-2, NFR-3, NFR-4, NFR-5, NFR-11, NFR-12, NFR-13; DATA-2.3 and DATA-4.8 (P2, if time; moved to M11 on 2026-11-17)

**Scope**

- The full 10k run on the chosen dataset.
- `beat` and telemetry downsampling.
- Benchmarks, the kill-test suite, the memory profile.
- Event backfill from spool files.
- 👤 Semantic duplicates (DATA-2.3), and rows of one semantic cluster joining one split group (DATA-4.8, moved from M5 on 2026-11-16), if time allows. **Moved to M11 by the owner on 2026-11-17**, with ADR-0013 accepted.
- README with the benchmark; phase-2 plan.

**Done when**

- [x] 10k raw images → captioned, filtered, versioned, split dataset with an eval report (2026-11-17: `job_0026`, 20,000 images in 27.4 minutes, split `ds_005e3e700ee8`, report 13; `job_0025` reproduced M5's coco10k versions exactly)
- [x] `test_NFR_2_*`: memory profile on a 20k-image run stays within budget (2026-11-17, `tests/acceptance`: VM RAM peak 3.9 GB; job VRAM peak 3.87 GB)
- [x] `test_NFR_5_*`: a kill test for every stage; lost work is bounded (2026-11-17: seven kill tests; stages without a per-item cache take at most 4.4 minutes on 20k, against N = 10)
- [x] `test_NFR_11_*`: monitoring overhead measured on vs off (2026-11-17, `check.ps1 -Bench`: runtime +0.02 %; monitor 1.58 % of the machine, 25 % of one core. Passes, with "2 % CPU" read as a share of the machine: the owner's reading, 2026-11-17, SPEC OC-6)
- [x] `test_NFR_12_*`: the downsampling job is verified (2026-11-17; the `beat` service ran it on the live stack)
- [x] NFR-3 benchmark in the README (2026-11-17: 8.3 images/s on 9,917 uncached images)
- [x] Meta-test green: every phase-1 P0 has a passing ID-named test (2026-11-17: `test_NFR_9_every_phase_1_p0_requirement_has_a_named_test`, 31 of 31)
- [x] BUG1 to BUG6 regression tests green, BUG3 through `test_NFR_2_*` (2026-11-17: the 23 BUG tests pass, GPU ones included). Reworded by the owner on 2026-11-17 from "all seven": BUG7's guard, the NFR-14 disk audit, needs training and is built in M8
- Moved to M11 by the owner on 2026-11-17, with [ADR-0013](decisions/ADR-0013-semantic-duplicates.md) accepted: 👤 `test_DATA_4_8_*` (P2), two photos of one scene from different angles land in the same split
- [x] M8–M11 detailed and approved by the owner (2026-11-17, "Approved"; the eight decisions listed for M8's kickoff stay open until then)
- [x] Owner's OK to merge; tag `phase-1` ("OK to merge", 2026-11-17)

---

## Phase 2 in detail (M8–M11)

| | |
|---|---|
| Status | **Approved by the owner on 2026-11-17** ("Approved"). The eight decisions below are still open: they are put to the owner at M8's kickoff, and until then each recommendation is only a recommendation |
| Done when (SPEC §2) | The user builds a CNN in the UI, trains it on a dataset version and sees its test metrics |
| Requirements | All 58 phase-2 requirements (32 P0, 23 P1, 3 P2), plus NFR-14 and NFR-15. Each stays in the milestone the outline gave it; nothing is added or dropped. M11 also carries two phase-1 P2 requirements, DATA-2.3 and DATA-4.8, moved from M7 by the owner on 2026-11-17 |

### Decisions needed before M8 starts

**Decided by the owner on 2026-11-17, at M8's kickoff:**

| # | Decision |
|---|---|
| 1 | CIFAR-10 for the CNN (download approved); scikit-learn's bundled datasets for tabular; COCO captions labelled with their image's category for text |
| 2 | `/predict` falls back to the CPU while training holds the GPU; models too large for it fail fast |
| 3 | A `worker-cpu` image target with an `ml-cpu` extra; `api` and `monitor` stay free of ML libraries |
| 4 | All four defaults as proposed (SPEC OC-3, OC-7) |
| 5 | Pause and resume for pipeline jobs too (SPEC OC-8) |
| 6 | Retention settings in the database, edited on SCR-14 (SPEC OC-9) |
| 7 | Classical-ML trials grouped in one job; each deep-learning trial its own job (SPEC OC-10) |
| 8 | **Not split:** M8 stays one milestone, one branch and one merge |

The proposals as they were put to the owner:

1. **Phase-2 datasets.**
   - **Labelled images, for the CNN (needed from M8).** (a) *Recommended:* CIFAR-10, about 170 MB from the University of Toronto: 60,000 images of 32×32 px in 10 classes with clean labels. A small CNN's accuracy on it is well known, so a wrong result points at a bug in the training loop rather than at the data. Ingest's 256 px minimum (DATA-1.3) is lowered for this dataset in its config. (b) COCO 2017 classes derived from the annotations already on disk, no download: each image labelled with the category covering most of it. Multi-object photos make those labels noisy, so a low accuracy would prove little.
   - **Tabular (M10).** *Recommended:* scikit-learn's bundled datasets (breast cancer for classification, diabetes for regression, wine). They are installed with the package, so no download.
   - **Labelled text (M9 schema, M10 ingestion).** *Recommended:* the COCO captions already in `sources/coco10k-meta`, labelled with their image's category. No download.
2. **Inference while a training job holds the GPU** (the open consequence of ADR-0006). Requests can wait, fail fast, or run on the CPU. *Recommended:* run on the CPU for models small enough for it and say so in the response (`"device": "cpu"`); fail fast with a clear reason otherwise.
3. **Where CPU training and classical ML run.** *Recommended:* a `worker-cpu` image target with an `ml-cpu` extra (CPU-only PyTorch, scikit-learn, skops, Optuna). `api` and `monitor` keep no ML libraries, as already decided ("API image has no ML libraries", DECISIONS.md). The CPU queue then runs CPU training (RUN-1.9) and classical ML (M10); the image grows by several hundred MB.
4. **Defaults.**
   - RUN-1.7: T = 300 s without progress before `stalled` (OC-3's remaining proposal).
   - RUN-1.3: a checkpoint every epoch and at least every 5 minutes of training, so a crash loses less than NFR-5's 10 minutes.
   - RUN-1.6: pause at 83 °C, resume below 75 °C. The highest so far is 74 °C, after 20 minutes of captioning in `job_0026`.
   - MON-2.6: "VRAM > 90 %" read as 90 % of the card (NVML, about NFR-1's 5.5 GB); "RAM > 85 %" as 85 % of the VM's 10 GB.
5. **Pause and resume for pipeline jobs too** (RUN-1.2 says "jobs"). *Recommended:* yes. Pipeline stages already resume from their per-batch caches, so a pause is a cooperative stop between batches.
6. **Retention settings.** *Recommended:* stored in the database and edited on SCR-14, reading SPEC's `configs/retention.yaml` example as the shape of the settings rather than a file to edit.
7. **HPO trials (M10).** SPEC §7.2 says each trial is a job; ADR-0003 notes that sub-second classical-ML trials would be grouped. *Recommended:* each deep-learning trial is one job; a classical-ML study runs its trials inside one job, each trial still logged as events and stored by Optuna.
8. **M8's size.** M8 carries 23 requirements, NFR-14, NFR-15, three ADRs and four screens: about twice a phase-1 milestone. *Recommended:* split it into **M8a** (training runtime) and **M8b** (registry, retention and inference), each with its own branch, review and merge. The letters keep M9–M15's numbers. M8 below is written in those two parts either way.

Carried from M7, as the owner decided on 2026-11-17: BUG7's guard, the NFR-14 disk audit, lands in M8 as `test_BUG7_*`; ADR-0013 is accepted, and DATA-2.3 and DATA-4.8 are built in M11; NFR-11's "2 % CPU" is a share of the machine (SPEC OC-6), which M11's re-measurement uses.

Still parked by the owner, not scheduled here: the other OC-3 proposals, the M2 loose ends, dedupe only within a version, version IDs shared across datasets, `caption_vram_estimate_mb` in the label identity, Florence relation errors, and `ubuntu-latest` moving to Ubuntu 26.

### Architecture to settle first

Each ADR is written at the start of its milestone and approved before anything it covers is built.

| ADR | Covers | Milestone |
|---|---|---|
| ADR-0014 Training jobs | Training as a job kind; the model factory (reference models in M8, builder specs from M9); input pipeline; checkpoint contents (model, optimizer, scheduler, random states, data position) and cadence; pause, resume, thermal pause, stall; device choice; the images and queues of decision 3 | M8 |
| ADR-0015 Model registry and weight retention | Tables (DATA_MODEL §9), weight files as safetensors, version states, retention as a job, atomic deletes (NFR-15) | M8 |
| ADR-0016 Inference service | One model at a time, the GPU lease, decision 2, verified unloads, its memory limit (ADR-0007 revised, the 9 GB sum kept) | M8 |
| ADR-0017 Model spec | Layer specs, graph form (BUILD-1.9), compilation to PyTorch, parameter and memory estimates | M9 |
| ADR-0018 HPO execution | Optuna's storage in its own PostgreSQL schema, trials per decision 7, pruning, the single test evaluation | M10 |

### Owner units in phase 2 (👤)

The agent delivers each unit's typed stub, strict expected-failure tests named with its ID, and a fake for the code around it before the milestone that needs it (ADR-0012).

| Unit | Requirement | Needed in | Stub delivered |
|---|---|---|---|
| VRAM manager v2: training models loaded under the cap, unloaded back to baseline | RUN-1.4 | M8 | start of M8 |
| Out-of-memory in training: clean failure with a suggested smaller batch | RUN-1.5 | M8 | start of M8 |
| From-scratch attention block, positional encoding and LSTM cell | BUILD-1.8 | M9 | start of M9 |
| Task metrics by type, CIDEr-D in house (CL-13) | EVAL-1.2 | M10 | start of M8, so the CNN can be scored as soon as the owner has written it |

### New dependencies

Each is named in SPEC §7 and added only when its milestone needs it.

| Package | For | Milestone | Where |
|---|---|---|---|
| safetensors | Weights (REG-1.1, NFR-8) | M8 | worker images; already installed with transformers in the GPU image |
| PyTorch, CPU build (about 200 MB) | CPU training (RUN-1.9) | M8 | `worker-cpu`, if decision 3 |
| torchinfo | Cross-checking parameter counts (BUILD-1.5), tests only | M9 | `dev` |
| React Flow (npm; asked for at the time) | SCR-08 canvas | M9 | `frontend` |
| scikit-learn, skops | ML-1.1 to ML-1.5 | M10 | `worker-cpu` |
| Optuna | HPO-1.2 | M10 | worker images |
| sacrebleu, torchmetrics | EVAL-1.2, only if the owner prefers libraries to own code | M10 | worker images |

Not planned: LightGBM (scikit-learn's gradient boosting meets ML-1.1), torchvision (Pillow and PyTorch cover the input pipeline), optuna-dashboard (SCR-10 shows the study).

### Design gates for phase 2

No screen is built before its design is approved (SPEC §9.2). The gates wait on the owner, so they run ahead of the backend, as in phase 1.

| Gate | Deliverable | Starts | Unblocks |
|---|---|---|---|
| G1 revision | SCREENS.md §3 detail for SCR-04 (training runs), SCR-07 (pause and resume), SCR-08 to SCR-11, SCR-13 and SCR-14; Flow 4 step by step | M8 kickoff | phase-2 G2 |
| G2 | SCR-07 v2, SCR-04 v2, SCR-11, SCR-14 | alongside M8 | M8's screens |
| G2 | SCR-08, SCR-09 | alongside M8 | M9's screens |
| G2 | SCR-10, SCR-09's HPO part | alongside M9 | M10's screens |
| G2 | SCR-13, SCR-03 v2 (distributions, diff and semantic clusters), SCR-11 v2 (comparison) | alongside M10 | M11's screens |
| G3 | Each screen compared with its mockup, contrast and keyboard checked | in the milestone that builds it | – |

- [x] G1 revision approved (SCREENS.md v2, 2026-11-17)
- [x] G2: SCR-04 v2 (low-fi v1 and hi-fi v1 approved 2026-11-17; `docs/design/screens/SCR-04v2_v1.html`)
- [x] G2: SCR-07 v2 (low-fi v1 and hi-fi v1 approved 2026-11-17; `docs/design/screens/SCR-07v2_v1.html`)
- [x] G2: SCR-11 (low-fi v1 and hi-fi v1 approved 2026-11-17; `docs/design/screens/SCR-11_v1.html`)
- [x] G2: SCR-14 (low-fi v1 approved 2026-11-17, hi-fi v1 approved 2026-11-18; `docs/design/screens/SCR-14_v1.html`)
- [x] G2: SCR-08 (low-fi v1 and hi-fi v1 approved 2026-11-19; `docs/design/screens/SCR-08_v1.html`)
- [x] G2: SCR-09 (low-fi v1 and hi-fi v1 approved 2026-11-19; `docs/design/screens/SCR-09_v1.html`; the HPO part with SCR-10, M10)
- [x] G2: SCR-10 and SCR-09's study part (low-fi v1 and hi-fi v1 approved 2026-11-19; `docs/design/screens/SCR-10_v1.html`, `docs/design/screens/SCR-09hpo_v1.html`)

## M8 — Training runtime and registry

**Size** L (one milestone, the owner's decision 8) · **Branch** `m8-training-registry` · **Serves** RUN-1.1–1.9, REG-1.1, REG-1.2, REG-1.4, REG-2.1–2.11, NFR-14, NFR-15; BUG7; NFR-1, NFR-4, NFR-5 and NFR-8 for training

**Before starting:** decisions 1 to 7; ADR-0014, ADR-0015 and ADR-0016 approved; the G1 revision approved; the phase-2 image dataset downloaded if decision 1 is CIFAR-10.

**Scope, part A: training runtime**

- Training as a job kind, one child process per run on the GPU or CPU queue, under the GPU lease and the 0.85 cap with a baseline check (ADR-0003, ADR-0006). Until the builder exists (M9), runs use reference models from code: an MLP and a small CNN.
- Input pipeline from a labelled-images dataset version: the labelled-images part of DATA-5.2, delivered early (the requirement is ticked in M9). Images are read from the blob store, resized once and cached as a derivation; loader workers are derived from the container's memory limit (ADR-0007, decision 4).
- Live metrics (RUN-1.8): loss, accuracy, learning rate, gradient norm, step time and samples/s as progress metrics; VRAM and RAM from the existing telemetry. Accuracy is the only quality metric until EVAL-1.2 exists.
- Checkpoints (RUN-1.3) on the decision-4 cadence, holding everything an exact resume needs; only the latest is kept during a run (REG-2.6).
- Pause and resume (RUN-1.2): the cooperative flag (SPEC §7.2), then a checkpoint, an exit and `paused`; resume queues a new attempt from the checkpoint. Pipeline jobs too, if decision 5.
- Thermal pause and resume (RUN-1.6) and stall detection (RUN-1.7) in the watchdog.
- Device choice (RUN-1.9): `auto` times a few steps on each device for small models and picks the faster; `cpu` and `gpu` force it. The choice and its timings are recorded on the run.
- 👤 VRAM manager v2 (RUN-1.4) and training out-of-memory handling (RUN-1.5).
- Spike S-08: the reference CNN on the chosen dataset, GPU against CPU: step time, peak VRAM and RAM, checkpoint size and save time. It sets the checkpoint cadence, RUN-1.9's threshold and the memory limits.
- Screens: SCR-07 v2 (pause, resume, training jobs) and SCR-04 v2 (loss and accuracy charts, checkpoints on the timeline).

**Scope, part B: registry, retention, inference**

- Registry tables (DATA_MODEL §9: lineages, versions, checkpoints, pins, retention settings). Every run registers a version with its resolved config, dataset version, metrics and weights (REG-1.1), and a state: base, partial or trained (REG-1.2).
- Weights as safetensors under `registry/` (NFR-8). A lineage's original weights are written first and never deleted by retention (REG-2.1).
- Retention as a job (REG-2.2 to REG-2.9): after every completed run and on demand, with a dry run. It logs each deletion and the bytes freed, never deletes weights in use or a parent's (REG-2.8), and deletes atomically per version: an intent row, then the files, then the metadata (NFR-15). Settings are global and per lineage (REG-2.4); pins exempt a version (REG-2.5); lowering N asks for confirmation with the versions and sizes affected (REG-2.10); a version whose weights were deleted keeps its metadata and can be re-trained (REG-2.7).
- Inference service (REG-1.4): the `inference` container (SPEC CL-07) holds at most one model, takes the GPU lease, verifies every unload, and serves `/predict` for every registered version, following decision 2.
- Screens: SCR-11 (versions, states, disk use per lineage, pins, retention dry run and confirmation, a `/predict` try-out) and SCR-14 (retention defaults and overrides, temperature limit, stall timeout).

**Done when**

- [x] Decisions 1 to 7 recorded; ADR-0014, ADR-0015 and ADR-0016 approved (2026-11-17; decision 8 too: M8 not split)
- [x] S-08 report delivered (2026-11-18, `docs/spikes/S-08-training.md`): the GPU is faster for both reference models; no tensor cache; checkpoint cadence kept. ADR-0007's limits not revised; per-container RAM with loader workers is measured with the training stage
- [x] `test_RUN_1_1_*`: a training job moves through every state; invalid transitions are rejected and every transition is logged (2026-11-18: `test_M8_training.py`, `test_M8_pause_resume.py`, `test_M8_watchdog.py`, with the state machine's unit tests)
- [x] `test_RUN_1_2_*`: start, pause, resume and cancel each work on a running job (2026-11-18: `test_M8_pause_resume.py` for pipeline jobs, `test_M8_training.py` for a training run, whose resumed weights match an uninterrupted run)
- [x] `test_RUN_1_3_*`: kill mid-training, resume from the checkpoint; the metrics match an uninterrupted run within NFR-4's tolerance (2026-11-18: the weights match within 1e-6 on the CPU, `test_M8_training.py`)
- [x] 👤 `test_RUN_1_4_*` (gpu): after a training model is unloaded, `torch.cuda.memory_allocated` is back at baseline (2026-11-19, written by the agent at the owner's request, ADR-0012: on the card after Adam steps; a GPU training run's own unload is proven too; inference now uses the GPU, `test_REG_1_4_an_inference_model_unloads_to_baseline_on_the_card`)
- [x] 👤 `test_RUN_1_5_*` (gpu): a deliberately oversized batch fails cleanly with a smaller batch suggested, and nothing crashes (2026-11-19, written by the agent at the owner's request: the CNN on 256-px images at batch 128 fails with `gpu_oom`, "reduce batch size from 128 → 64"; the next run at 64 completes in the same worker)
- [x] `test_RUN_1_6_*`: a simulated high temperature pauses the job; it resumes when the temperature falls (2026-11-18, `test_M8_watchdog.py`: 84 °C pauses the GPU job, 78 °C keeps it paused, 72 °C resumes it; CPU jobs and user pauses are left alone)
- [x] `test_RUN_1_7_*`: a simulated hang becomes `stalled` after T seconds (2026-11-18, `test_M8_watchdog.py`, T shortened to 1 s; it becomes running again when progress returns)
- [x] `test_RUN_1_8_*`: SCR-04 updates live during a training run (2026-11-18: progress events carry the metrics, `Training.test.tsx` derives the charts from them; checked live at SCR-04 v2's Gate 3)
- [x] `test_RUN_1_9_*`: a tiny model defaults to the faster device measured by the benchmark; a forced device is used as given (2026-11-18, `test_M8_training.py`: planted timings send a run to either device, a real measurement keeps the faster and is cached, a forced device skips the benchmark)
- [x] `test_REG_1_1_*`: any trained version traces to its exact dataset version and config (2026-11-18, `test_M8_registry.py`: the version's dataset version, config and hash match the run's; its safetensors load; later runs start from the base; a retry after registration trains nothing; job_0030–0032 backfilled)
- [x] `test_REG_1_2_*`: the three states are shown and filterable (2026-11-18, `test_M8_registry.py`: a paused run is `partial`, then `trained`, and both list filters work; 2026-11-19, `Models.test.tsx`: SCR-11 shows the three labels and filters by state and weights; checked live)
- [x] `test_REG_1_4_*`: `/predict` returns a result for a sample input, also while a training job holds the GPU (2026-11-18, `test_M8_inference.py`: on the CPU while a job holds the lease, `gpu_busy` for a model over the limit, one model at a time, unloads verified and the lease given back, on a fake card; checked live with job_0032's model. The GPU path on the real card waits for RUN-1.4: `tests/gpu/test_REG_1_4_inference_gpu.py`, a strict expected failure)
- [x] `test_REG_2_1_*`: base weights are still present after 10 training runs (2026-11-18, `test_M8_retention.py`: byte-identical after 10 runs)
- [x] `test_REG_2_2_*`: default settings, 3 runs: only base and run-3 weights on disk (2026-11-18, `test_M8_retention.py`; each deletion logged with its bytes)
- [x] `test_REG_2_3_*`: N = 2, 5 runs: base, runs 3 and 4, and run 5 on disk (2026-11-18, `test_M8_retention.py`, with the keep rule's unit tests)
- [x] `test_REG_2_4_*`: global N = 0 with lineage X at N = 3: only X keeps intermediates (2026-11-18, `test_M8_retention.py`: an MLP and a small CNN on one dataset)
- [x] `test_REG_2_5_*`: a pinned run 2 survives N = 0 cleanup (2026-11-18, `test_M8_retention.py`; unpinning deletes nothing by itself)
- [x] `test_REG_2_6_*`: a completed run leaves no checkpoint; a paused run is still resumable after cleanup (2026-11-18, `test_M8_retention.py`; a cancelled paused run's checkpoint is removed)
- [x] `test_REG_2_7_*`: a version whose weights were deleted still shows its metrics and offers re-training (2026-11-18, `test_M8_retention.py`: the re-train has the same config hash, data and base, and the same val loss on the CPU)
- [x] `test_REG_2_8_*`: pruning an in-use or parent version is blocked and logged (2026-11-18, `test_M8_retention.py`: loaded for inference, parent of a fine-tune, and Redis unreachable)
- [x] `test_REG_2_9_*`: the dry run lists what would go; the real run frees the bytes it reported (2026-11-18, `test_M8_retention.py`)
- [x] `test_REG_2_10_*`: the confirmation lists the exact versions and their sizes (2026-11-18, `test_M8_retention.py`: the API's `confirmation_required`; a changed plan is refused with a new one. SCR-11's dialog comes with its Gate 3)
- [x] `test_REG_2_11_*`: disk use per lineage matches the bytes on disk (2026-11-18, `test_M8_retention.py`: all five parts, against a walk of the folders)
- [x] `test_NFR_14_*` and `test_BUG7_*`: after 10 runs with default retention, the disk audit matches base + latest + one in-progress checkpoint (2026-11-18, `test_M8_retention.py`; BUG7's guard adds a cancelled pause and a crash with retry)
- [x] `test_NFR_15_*`: a kill during cleanup, then a rerun: no orphaned files and no dangling registry rows (2026-11-18, `test_M8_retention.py`: killed after marking `deleting`, plus an orphan folder; the retry recovers both)
- [x] `test_NFR_1_*` (gpu) and `test_NFR_8_*` extended to training: peak VRAM under 5.5 GB; weights only as safetensors, never unpickled (2026-11-19, `test_M8_nfr.py`: on the card, the job's logged peak reserved is 0.04 GB for the MLP and 0.23 GB for the CNN at batch 128, 0.79 GB for the CNN at batch 512, each plus 0.09 GB of context. A run and its resume, and a `/predict`, unpickle nothing under a tripwire; checkpoints and the registry hold only safetensors and JSON; a pickle planted as weights or a checkpoint fails with `weights_unreadable` and its payload never runs; `test_NFR_8_no_unpickling.py` scans `src/` and `scripts/` for any call that unpickles)
- [x] G3 for SCR-07 v2, SCR-04 v2, SCR-11 and SCR-14 (SCR-07 v2 and SCR-04 v2 approved 2026-11-18; SCR-11, SCR-14 and the registry additions to SCR-07 v2 and SCR-04 v2 approved 2026-11-19: `docs/design/g3/SCR-11.md`, `SCR-14.md`, the addenda in `SCR-07.md` and `SCR-04.md`)
- [x] Demo: train the reference CNN on the phase-2 image dataset; pause and resume it from the UI; find it in the registry; run retention; get a prediction (2026-11-19, README "Training demo": `job_0051`, 30 epochs on the GPU, 84.3 %; paused and resumed on SCR-07 at the checkpoint's step 3,244; `partial`, then `trained` and latest on SCR-11; retention `job_0052` deleted job_0030's and job_0031's weights and kept the pinned `mv_e80834ce01b0`, as the owner chose; the dry run and disk report on SCR-11 agree; SCR-11's try-out predicted on the CPU in 146 ms)
- [ ] Docs updated (ARCHITECTURE, DATA_MODEL, API, ERRORS for BUG7; learning notes)
- [x] Owner's OK to merge ("Merge M8", 2026-11-19)

## M9 — Model builder

**Size** L · **Branch** `m9-model-builder` · **Serves** BUILD-1.1–1.9, UI-2.3, DATA-5.2, DATA-5.5

**Before starting:** ADR-0017 approved, including the tabular input width and categorical embeddings (M10's open points 8 and 10); G2 for SCR-08 and SCR-09 approved; React Flow approved as a frontend dependency (SPEC §7.4 names it; `@xyflow/react` 13.0.1 is already installed).

**Decided by the owner at M9's kickoff (2026-11-19):** BUILD-1.8 is written by the agent (ADR-0012's log); BUILD-1.9 uses full graphs (nodes and any edges), not a residual wrapper; a tabular network takes its categorical columns through an input block, one-hot by default with an `Embedding` per column as an option (M10's points 8 and 10); torchinfo is added as a test-only dependency in `dev` (BUILD-1.5).

**Scope**

- Layer specs as Pydantic models with validated ranges and defaults (BUILD-1.1, BUILD-1.2): Linear, Conv2d, MaxPool, BatchNorm, Dropout, Flatten, Embedding, RNN, LSTM, GRU, the attention block and activations. Their JSON schemas generate the forms, so a new parameter needs no UI code (UI-2.3).
- Shape inference layer by layer, blocking an invalid stack before training (BUILD-1.4), with the input and output locked from the dataset type (BUILD-1.3).
- Cross-field rules, each with its own test (BUILD-1.6). Live parameter count and memory estimate (weights, gradients, optimizer state), checked against `sum(p.numel())` and torchinfo (BUILD-1.5).
- Compilation of a spec to a PyTorch module for M8's runtime, so built models train exactly like the reference ones.
- Templates (BUILD-1.7). Graph specs with skip connections (BUILD-1.9, P2, if time).
- 👤 The from-scratch attention block, positional encoding and LSTM cell (BUILD-1.8).
- Dataset types (DATA-5.2): labelled images (from M8), tabular and labelled text schemas. Each type declares its compatible model families and default metrics (DATA-5.5), and the UI offers only compatible combinations.
- Screens: SCR-08 (canvas) and SCR-09 (training run setup; its HPO part comes in M10).

**Done when**

- [x] ADR-0017 approved (2026-11-19, "Approved": `docs/decisions/ADR-0017-model-spec.md`)
- [x] `test_BUILD_1_1_*`: every layer type can be added and configured (2026-11-19, `test_BUILD_1_spec.py`: all 23 types in two valid graphs; the schema lists each with its defaults; a graph compiles through the train factory)
- [x] `test_BUILD_1_2_*`: out-of-range values are rejected with a message (2026-11-19: field errors naming the field, unknown types and fields refused; through the API a 422; SCR-09 sends the form's values)
- [x] `test_BUILD_1_3_*`: changing the dataset updates the input and output (2026-11-19: 32- and 64-px splits through the API; on SCR-08 the locked ends change with the split)
- [x] `test_BUILD_1_4_*`: a mismatched linear input is caught at build time (2026-11-19: `shape_mismatch` on its node, in plain Python, through the API, at `POST /jobs` as a 422, and on SCR-08)
- [x] `test_BUILD_1_5_*`: parameter count and memory estimate match `sum(p.numel())` and the formula (2026-11-19, `test_BUILD_1_parity.py`: 300 random specs match PyTorch's shapes, `sum(p.numel())` and torchinfo; the formula per optimizer; SCR-09's VRAM check)
- [x] `test_BUILD_1_6_*`: one test per cross-field rule (`d_model % num_heads == 0`, a conv stack never below 1×1, …) (2026-11-19: 15 rules, one test each, and no cascade)
- [x] `test_BUILD_1_7_*`: a saved template reloads identically (2026-11-19: canonical form and structure hash through the API, however the spec was listed; built-ins locked; SCR-08's start screen)
- [x] 👤 `test_BUILD_1_8_*`: attention, positional encoding and the LSTM cell match PyTorch's outputs within tolerance (2026-11-19, written by the agent at the owner's request: attention within 1e-5 of `nn.MultiheadAttention` with and without a causal mask, the LSTM cell within 1e-6 of `nn.LSTMCell` step by step, positional encoding against the formula; no ready-made layer in a forward)
- [x] `test_BUILD_1_9_*` (P2, if time): a residual block builds and trains (2026-11-19: full graphs, as the owner chose; a residual block's loss halves in 60 steps; a residual graph trains, registers and reloads through the stage)
- [x] `test_UI_2_3_*`: a field added to a config schema appears in its form with no UI change (2026-11-19, `Builder.test.tsx`: a new Conv2d field appears in SCR-08's inspector)
- [x] `test_DATA_5_2_*`: each type validates against its schema (2026-11-19: tabular and labelled-text row validators, the tabular input block; labelled images since M8)
- [x] `test_DATA_5_5_*`: the UI offers only compatible type and model combinations (2026-11-19: `incompatible_family` from the API; SCR-08's palette greys the rest with the reason; templates listed per type)
- [x] G3 for SCR-08 and SCR-09 (approved 2026-11-19, "Approved": `docs/design/g3/SCR-08.md`, `SCR-09.md`)
- [x] Demo: build a CNN on the canvas, train it from SCR-09, follow it on SCR-04, find it in SCR-11 (2026-11-19: `my_model`, eight layers added from the palette, 10,602 parameters; `job_0053` chose the GPU by benchmark, 10 epochs in 65 s, val acc 53.6 %, peak 302 MB; `mv_0cfa1ce88a16` in `my_model · cifar10` on SCR-11. README "Model builder demo")
- [x] Docs updated (learning notes) (2026-11-19: API.md §3.11 and the M9 interfaces, DATA_MODEL §4.14, ARCHITECTURE's code layout, ADR-0017; `docs/learning/` §26 and §5k)
- [x] Owner's OK to merge ("Merge M9", 2026-11-19)

## M10 — Classical ML, HPO, task metrics

**Size** L · **Branch** `m10-ml-hpo-metrics` · **Serves** ML-1.1–1.5, HPO-1.1–1.5, EVAL-1.2, DATA-1.4, DATA-1.5, DATA-2.4

**Decided by the owner at M10's kickoff (2026-11-19):**

| # | Decision |
|---|---|
| K1 | EVAL-1.2 is written by the agent, all of it ("You write em"; ADR-0012's log) |
| K2 | EVAL-1.2 uses libraries in production: sklearn.metrics, sacrebleu for BLEU and chrF; CIDEr-D stays in house (CL-13). Which of torchmetrics' metrics are still needed is settled in ADR-0019 |
| K3 | Text is tokenized into words with a vocabulary from the train split; no BPE owner unit and no tokenizer library (open point 14) |
| K4 | Downloads approved as listed: scikit-learn 1.9.1, scipy 1.18.1, joblib, narwhals, threadpoolctl, skops 0.16.0, prettytable, Optuna 5.1.0 and colorlog in `worker-cpu` (`ml-cpu`); Optuna and colorlog in `worker-gpu` (`gpu`); about 47 MB from PyPI. `api` and `monitor` stay without them; their tests get a marker and run in `worker-cpu`. sacrebleu 2.6.0 (with lxml, about 6 MB) follows from K2 |
| K5 | One new ADR-0019 settles open points 1–7, 9 and 14–17; the CSV labels (11–13) become a proposed requirement, DATA-1.5, in SPEC |

**Before starting:** ADR-0018 approved; G2 for SCR-10 and SCR-09's HPO part approved; the tabular and labelled-text datasets settled (decision 1); and these open points decided, in an ADR of their own or an addendum to ADR-0016 (raised by the owner on 2026-11-18; the owner chose ADR-0019 at the kickoff, K5):

- **Serving tabular models** (REG-1.4, ML-1.5):
  1. Which process serves skops models. `inference` is built from the `worker-gpu` image, which has neither scikit-learn nor skops (ADR-0014 rule 11 puts them in `ml-cpu`). They run on the CPU, so they never need the GPU lease.
  2. The `/predict` request and response for a table. In: one record of named fields, checked against the dataset's column schema. Out, by task: a class with probabilities, a value, a cluster ID or a PCA projection.
  3. The registry storing skops files beside safetensors (ADR-0015): storage, disk use per lineage (REG-2.11) and retention.
  4. Whether batch prediction (a CSV in, predictions out) and serving cluster assignments are in scope.
- **Neural networks on tabular data** (BUILD-1.3, ML-1.3, RUN-1.1):
  5. `train` requests accepting a tabular split, with a loader that turns rows into a feature tensor and a target. Today only `labelled_images` splits are accepted.
  6. How the target column is named: in the request or in the dataset's metadata.
  7. Preprocessing for networks (scaling, encoding, imputation) fitted on the train split only, as ML-1.3 requires of pipelines. It is stored with the weights (for example as JSON beside the safetensors) and applied again by `/predict`.
  8. The input width taken after encoding, since one-hot encoding widens it, so the builder can lock it (BUILD-1.3).
  9. Regression in the training runtime: MSE loss and regression metrics. Today it trains classifiers only.
  10. Categorical columns through `Embedding`: a tabular input block, or graph specs (BUILD-1.9, P2).

  Points 8 and 10 shape the model spec, so they belong in ADR-0017, before M9.

- **Labels for images from a CSV** (approved as DATA-1.5 on 2026-11-19; proposed requirement, added to this plan at the owner's request on 2026-11-19; written into SPEC with an ID and acceptance criteria at M10's kickoff, for the owner's approval). Today ingest takes an image's class only from its first folder (`label_from: folder`). Many ready-made and hand-made datasets instead ship one folder of images and a CSV mapping each file to its label (`path, label`). Proposed: a second source of labels for labelled images, e.g. `label_from: {csv: labels.csv, path_column, label_column}`, alongside DATA-1.4's CSV ingestion. To settle:
  11. Paths in the CSV are relative to the source folder; an image with no row is rejected with a reason code (as `no_label` is now); a row whose file is missing is reported, not silently dropped.
  12. The CSV's content is part of the version's identity (DATA-3.2), so editing a label makes a new version.
  13. Scope: single-label classification only. Several labels per image (multi-label) and a number per image (image regression) need training-runtime changes and are not part of this.
- **Tokenizing text** (open point, added to this plan at the owner's request on 2026-11-19). The builder takes text as integer tokens with a vocabulary size, both locked from the dataset (ADR-0017 rule 5), but nothing on the roadmap turns text into tokens or stores the vocabulary. Training a labelled-text model needs it, and M12's corpora will too. To settle, in an ADR or an addendum to ADR-0017:
  14. The kind of tokenizer: characters, words with a vocabulary from the train split, or subwords (BPE). A library such as `tokenizers` is a new dependency (ask first); writing BPE from scratch could be an owner unit.
  15. Fitted on the train split only (as ML-1.3 requires of preprocessing), with a fixed vocabulary size, reserved IDs (0 for padding, as the built-in text templates assume with `padding_idx: 0`, and one for unknown tokens), and deterministic IDs, so the same data and settings always give the same tokens.
  16. Where it lives and what it is part of: a stage that writes a versioned derivation (so the tokens and vocabulary are part of a version's identity, DATA-3.2), or a step inside training stored with the weights; either way `/predict` must tokenize the same way.
  17. The maximum length L (the builder's locked input), with truncation and padding, and the length distribution shown so L can be chosen (SPEC's "Tokenizing corpus, vocab 12,480" activity).

**Scope**

- Tabular (CSV, Parquet) and text (TXT, JSONL) ingestion into manifests (DATA-1.4). Text cleaning: whitespace and Unicode normalised, empty and over-length rows dropped and logged (DATA-2.4).
- Classical models (ML-1.1) and k-means, DBSCAN/HDBSCAN and PCA (ML-1.2) as scikit-learn pipelines. Preprocessing is fitted on the train split only (ML-1.3); invalid parameter combinations are refused (ML-1.4); models are saved with skops (ML-1.5, NFR-8). They run on the CPU queue and register like any model.
- HPO (HPO-1.1 to HPO-1.5): tunable markers on any schema field; Optuna TPE with a trial count and a time budget; median pruning with the stopping step logged; tuning on validation, or cross-validation for classical ML; the test split used once, on the best config; trial table, best config and parameter importance.
- 👤 Task metrics by type (EVAL-1.2): classification, regression, clustering, LM perplexity, translation BLEU and chrF, captioning CLIP score and CIDEr-D (CL-13). Shown on SCR-11's version page.
- Spike S-09: Optuna on PostgreSQL, the overhead per trial, grouped against one job per trial.
- Screens: SCR-09's HPO part and SCR-10.

**Done when**

- [x] ADR-0018 approved; S-09 report delivered (ADR-0018 approved 2026-11-19, "Approve all three"; `docs/spikes/S-09-hpo.md` 2026-11-19: Optuna stays in its schema, decision 7 confirmed, importance uses fANOVA set explicitly)
- [x] ADR-0019 approved (open points 1–7, 9, 14–17); DATA-1.5 approved or declined (points 11–13) (both approved 2026-11-19, "Approve all three")
- [x] `test_DATA_1_5_*`: a flat image folder with a labels CSV ingests with each image's label; unlisted images, missing files and repeated paths are reported; one changed label gives a new version ID (2026-11-19: `test_DATA_1_4_records.py`, through the API in `test_M10_records_pipeline.py`; conflicting labels rejected, problems with their line numbers in `counts.labels_csv`)
- [x] `test_DATA_1_4_*`: a sample CSV and a sample JSONL ingest without errors (2026-11-19: CSV, Parquet, JSONL and TXT in `test_DATA_1_4_records.py`; whole pipelines in `test_M10_records_pipeline.py`; live, breast cancer, diabetes and wine (`job_0059`–`job_0061`) and the COCO captions (`job_0062`))
- [x] `test_DATA_2_4_*`: planted bad rows are removed and logged (2026-11-19, `test_DATA_2_4_text_clean.py`: empty and over-length texts dropped with their reasons and a WARN naming them; through the API in `test_M10_records_pipeline.py`)
- [x] `test_ML_1_1_*`: each listed model trains on a tabular dataset (2026-11-19, `test_ML_1_classical.py`: every estimator on its tasks, 16 cases; through the API and the runtime, `test_M10_classical.py`, `test_M10_classical_run.py`; live, a random forest on breast cancer, `job_0063`: val accuracy 0.982, test 0.965)
- [x] `test_ML_1_2_*`: k-means, DBSCAN/HDBSCAN and PCA each run and report their metrics (2026-11-19, `test_ML_1_classical.py`: clusters, noise, silhouette and Davies–Bouldin; PCA's explained variance)
- [x] `test_ML_1_3_*`: the scaler's statistics come from the train split (2026-11-19, `test_ML_1_classical.py`: the scaler's mean, the imputer's median and the encoder's categories match train with val and test shifted away)
- [x] `test_ML_1_4_*`: invalid parameter combinations are rejected (2026-11-19, `test_ML_1_4_params.py`: one test per rule, the task and data checks; through the API as 422s naming the field, `test_M10_classical.py`)
- [x] `test_ML_1_5_*`: a skops save and load round-trips; nothing is unpickled (2026-11-19, `test_ML_1_classical.py` and `test_M10_classical_run.py`, under the unpickling tripwire; a file holding a type outside the allow-list is refused as `weights_unreadable`)
- [x] `test_HPO_1_1_*`: the search space builds from the UI's selections (2026-11-20: `test_HPO_1_1_space.py`, markers checked against each field's own range and the fixed fields; through the API, `test_M10_studies.py` and `test_M10_deep_studies.py`; SCR-09's Tune toggles to markers and refusals on their rows, `Builder.test.tsx`)
- [x] `test_HPO_1_2_*`: a study stops at whichever limit comes first (2026-11-20: trial limit and time budget for classical studies, `test_M10_studies_run.py`, and for networks, one job per trial, `test_M10_deep_studies_run.py`; pause, cancel and the watchdog on a waiting study, `test_M10_deep_studies.py`; two studies starting at once)
- [x] `test_HPO_1_3_*`: pruned trials are logged with the step they stopped at (2026-11-20: by fold for classical studies, by epoch for networks, never before 5 trials have finished; SCR-10 says the step and reason, `Study.test.tsx`)
- [x] `test_HPO_1_4_*`: test metrics are computed exactly once per study (2026-11-20: a conditional update refuses a second write, classical and network studies; trials never see the test split; SCR-10's card has no button)
- [x] `test_HPO_1_5_*`: the trial table, best config and parameter importance render (2026-11-20: the study endpoints, `test_M10_studies_run.py`; SCR-10, `Study.test.tsx`; *Start a run from this configuration* prefills SCR-09)
- [x] 👤 `test_EVAL_1_2_*`: the right metric set appears for each task (written by the agent, K1. 2026-11-19, `test_EVAL_1_2_task_metrics.py`: every task's set from `sklearn.metrics`, sacrebleu and CIDEr-D, and every network run scored on validation and test; 2026-11-20, shown on SCR-11's version drawer, `TaskMetrics.test.tsx`, after its own G2 and G3 (approved 2026-11-20); checked live on classification, regression and a 78-class text model)
- [x] G3 for SCR-09 (HPO part) and SCR-10 (approved 2026-11-20, "Approve all four", with the SCR-07 and SCR-04 study addenda; `docs/design/g3/SCR-10.md`)
- [x] Demo: tune a random forest on the tabular dataset and the CNN's learning rate; read both studies; one test evaluation each (2026-11-20, on the live stack, read on SCR-10: a random forest on breast cancer, `st_e06085ead155` (`job_0077`), 40 trials, 13 pruned by fold, best cv_accuracy 0.963, tested once: accuracy 0.965, macro F1 0.961; the Small CNN's learning rate on CIFAR-10 on the GPU, `st_8293da6ebe0e` (`job_0095`), 8 trials of 4 epochs, one pruned at epoch 2, best lr 0.0012 at val accuracy 0.804, registered as `mv_a4a0fb846812` and tested once: accuracy 0.810, macro F1 0.809. Also a two-layer MLP on wine, `st_5869c7673960`)
- [x] Docs updated (learning notes) (2026-11-20: API.md §3.9, §3.3 and §3.12; ADR-0018 "As built" parts A and B; DATA_MODEL §4.15; ARCHITECTURE; DECISIONS; the Gate 3 notes; `docs/learning/Decisions.md` §27 and `sys-design.md` §5l, not committed)
- [x] Owner's OK to merge ("Yes, merge and push", 2026-11-20)

## M11 — Dashboards, monitoring completion, phase-2 acceptance

**Size** L · **Branch** `m11-phase2-acceptance` · **Serves** MON-2.6, MON-2.7, MON-3.2, MON-3.3, MON-4.4, MON-4.5, UI-2.1, UI-2.2, EVAL-1.3, DATA-3.5, RUN-1.10; DATA-2.3 and DATA-4.8 (phase 1, P2, moved from M7); the phase-2 done-definition

**Decided by the owner at M11's kickoff (2026-11-20, "Accept all twelve"):**

| # | Decision |
|---|---|
| K1 | DATA-2.3 and DATA-4.8 are written by the agent (ADR-0012's log). The threshold is proposed from a measurement on coco10k in `worker-gpu`: planted crops of one image against unrelated pairs and against pairs of one category; for each candidate threshold the clusters, the rows in them and the largest cluster (union-find chains pairs, so a low threshold can merge a large share of the rows and upset the split's proportions). If that happens, an ADR-0013 amendment is proposed rather than a workaround |
| K2 | DATA-4.8.AC1's "one scene from different angles" is a synthetic pair: two overlapping crops of one COCO photo, one warped in perspective, checked far apart by pHash and close by CLIP. No download. The owner may add two of their own photos of one scene under `sources/` for a live check |
| K3 | A new ADR-0020, alerts and diagnostics (MON-2.6, MON-2.7, MON-3.2, MON-3.3, MON-4.4); RUN-1.10 as an addendum to ADR-0014 and ADR-0015. Each is approved before what it covers is built |
| K4 | Alerts are evaluated in `monitor` (NFR-13: if it crashes, alerts stop and jobs go on). Temperature pauses (RUN-1.6), no progress marks the job stalled (RUN-1.7), VRAM > 90 % and RAM > 85 % warn only; an out-of-memory failure after a VRAM warning is linked to it (the smaller-batch action, RUN-1.5). An alert fires after 5 s over its threshold, once per crossing, and re-arms 5 points below it. With no job running it is stored without one and shown on SCR-13. An action records the alert that caused it (a schema change, DATA_MODEL.md) |
| K5 | `process_samples` gains the job process's CPU in cores (a migration). `monitor` compares each running stage's expected resource (the MON-3 table) with what it observes over 30 s; three first rules for a GPU stage with the GPU under 30 %: the job's CPU saturated → data loading is the bottleneck, increase DataLoader workers; high disk reads → disk is the bottleneck; everything low → small batches or waiting on synchronisation. A diagnostic is a WARN event with its reason and action (in SCR-04's log), and SCR-13 has a panel for them |
| K6 | MON-3.3 shows PyTorch's allocated memory (the process's own) and, beside it, the card's NVML figure |
| K7 | MON-4.4 aligns two runs by time since start with pauses removed; two training runs can also be aligned by epoch |
| K8 | EVAL-1.3 compares only versions tested on the same split version, across lineages, classical and network alike; others are greyed with the reason. No new evaluation jobs in M11, with one exception approved with SCR-11 v2's low-fi on 2026-11-20: *Score on test* runs the `test_eval` stage once for a version with weights and no test metrics (trained before M10); a version with test metrics is never scored again, so HPO-1.4's "computed once" holds. Accuracy with a Wilson 95 % interval, per-class F1 side by side. No paired test (it needs per-item predictions, which are not stored) |
| K9 | RUN-1.10: the new version joins the lineage its key gives (same spec, dataset, shape and classes: the same lineage; otherwise a new one whose parent is in another). Retention protects any version that is the parent of a version with weights. Layers are frozen by spec node ID, and a frozen layer is in eval mode, so its BatchNorm statistics stay too. The optimizer starts fresh. One validation pass before the first step, logged as epoch 0 (AC1). Tables reuse the parent's fitted preprocessing; texts are refused unless the vocabulary is identical, naming the mismatch; classical models are refused; in a study `init_from` is a fixed field, not tunable |
| K10 | UI-2.2's distributions and DATA-3.5's diff are computed by the API from the manifests on request, cached by version ID. The diff compares two versions of one dataset by `row_key`; "changed" names the fields that differ. DATA-3.5 and MON-4.5 (P2) stay "if time" |
| K11 | G2 order: SCR-09 v2 (fine-tuning form), SCR-11 v2 (comparison, the parent, *Try it* for table records and texts, M10's open point 2), SCR-03 v2 (distributions, diff, semantic clusters, models trained from the version: UI-2.1's training part), SCR-13. Low-fi, then hi-fi, one screen at a time. SCR-14's monitoring section and SCR-04's alert and diagnostic lines are addenda checked at G3 without a mockup |
| K12 | `inference` 1.0 → 1.25 GB and `worker-gpu` 3.5 → 3.25 GB (the sum stays 9,024 MiB; both peaks checked in the acceptance run). Phase-2 acceptance: the Small CNN template on the CIFAR-10 split, 10 epochs, through the API with the spec SCR-08 produces (SCR-08 itself checked at the demo); NFR-1 and NFR-2 during training; NFR-4 by two runs with one seed, test accuracy within 1 percentage point; NFR-5 by killing the worker mid-run, at most 10 minutes lost; a README section. NFR-11 rerun with `-Bench`, after asking for a quiet machine. M10's open point 3 (a study's stage duration on SCR-04) fixed as BUG8 with `test_BUG8_*`; open point 4 (the pruning test that failed once) watched in every `check.ps1 -Gpu`. No new dependency is expected; any that arises is asked for first |

**Before starting:** G2 for SCR-09 v2 (RUN-1.10), SCR-13, SCR-03 v2 and SCR-11 v2 approved. The alerts and diagnostics add work to `monitor`, so NFR-11 is measured again here.

**Scope**

- Alerts (MON-2.6) at the decision-4 thresholds, each shown with the action taken (pause, fail, smaller batch) in the event log (MON-2.7).
- Bottleneck diagnostics (MON-3.2): the expected and observed resource per stage (the MON-3 table), for example GPU under 30 % with CPU at 100 % gives "data loading is the bottleneck: increase DataLoader workers".
- Load and unload events with VRAM before and after (MON-3.3), from labelling, training and the inference service.
- Two runs' resource curves overlaid (MON-4.4) and trends across past jobs (MON-4.5, P2, if time) on SCR-13.
- Raw against cleaned distributions and rejection reasons per stage (UI-2.2), and the diff of two versions (DATA-3.5, P2, if time), on SCR-03.
- Semantic duplicates (DATA-2.3) and each cluster kept in one split group (DATA-4.8), as [ADR-0013](decisions/ADR-0013-semantic-duplicates.md) sets out. Written by the agent at the owner's request (2026-11-17); the similarity threshold is proposed from a measurement on coco10k and chosen by the owner (as OC-5). Clusters shown on SCR-03.
- Three or more models on one test split, side by side (EVAL-1.3), on SCR-11.
- Fine-tuning a built model (RUN-1.10, added at the owner's request on 2026-11-19): `init_from` a registered version, optional frozen layers, `reset_head` for a different class count; the parent recorded and protected by retention. Its form joins SCR-09 (a G2 revision of SCR-09 before M11's screens) and the parent shows on SCR-11.
- **Choosing the model kind after the split** (UI change for ML-1.1, BUILD-1.3, UI-2.1; requested by the owner on 2026-11-20, "it should be decided after selection of the split or dataset"; draft, the details below await the owner's approval at G1). No requirement changes.
  - *Today.* The only way into SCR-09 is SCR-11's *Build a model…*, then SCR-08 (networks only: a table gets just the Tabular MLP template), then *Continue to training*; SCR-09's *Network | Classical* switch appears only there. A classical model therefore needs a network built first and thrown away, and a direct `/runs/new` without a version shows no switch at all. This happened because classical models joined SCR-09 in M10 (approved with its study part's low-fi, 2026-11-19) while M9's entry path, written for networks, stayed as it was.
  - *Proposed.* One entry, *Train a model…*, on SCR-11 (replacing *Build a model…*) and on SCR-03 for a split version. Step 1: the dataset and its split version, with its type and task. Step 2: the kinds that split allows, each in a line: *Network* (build or start from a template → SCR-08) for every trainable type; *Classical* (estimator → SCR-09 in classical mode, no builder) for tables only, shown greyed with "Classical models train on tables" otherwise, so the reason is visible.
  - SCR-09 receives the kind already chosen: the switch becomes the chosen kind with *Change…*, which goes back to step 2 and says when a network spec would be left behind. `/runs/new?version=` without a kind opens step 2. SCR-08's dataset selects are filled from step 1.
  - Steps 1 and 2 as a drawer shared by SCR-11 and SCR-03, like the *Start pipeline* drawer, not a new screen (the owner may choose a screen at G1). *Train again…* on a lineage and *Start a run from this configuration* on SCR-10 keep going straight to SCR-09.
  - Gates: a G1 revision (SCREENS.md: SCR-03, SCR-08, SCR-09 and SCR-11's actions; Flow 4's steps 1–3), then its G2 folded into SCR-09 v2, the first in K11's order, and its G3 with SCR-09 v2.
- **Every estimator in SCR-09's Classical list** (UI change for ML-1.1 and DATA-5.5; asked for by the owner on 2026-11-22, "There is no logistic regression option in classical model creation", then "propose this small fix in the current milestone"; its G2 addendum and its Gate 3 approved by the owner the same day). No requirement changes.
  - *Today.* The list shows only the estimators that fit the split's task, as approved with SCR-09's study part (`design/screens/SCR-09hpo_v1.html`, frame B). On diabetes, a regression split, `logistic_regression` and `naive_bayes` are missing with no reason given, which reads as a missing feature; on breast-cancer and wine they are offered. Checking this found a bug: turning a study on with `kmeans`, `dbscan`, `hdbscan` or `pca` selected removes it from the list, and the select then shows `logistic_regression` while the sentence beside it and the form are still k-means's.
  - *Proposed* (`design/screens/SCR-09v2-estimators_v1.html`). Every estimator stays listed, in groups: the split's task, *Any table · ignores the target*, and *Not for this split*, whose options are disabled with "classification only" or "regression only". Each option reads name · title. One line under the select names what is ruled out and why. With a study on, the four that ignore the target are disabled ("not in a study"), and *Turn on* is disabled, with its reason, while one of them is selected. Still the native select; no API change.
  - Gates: a G2 addendum to SCR-09 v2 (one hi-fi mockup; the layout does not change, so no low-fi), then its G3. The bug is logged as E-017 when fixed.
- UI-2.1 completed: models and training runs join datasets and pipeline jobs in the dashboard.
- The phase-2 acceptance run, measured, with a README section; phase 3 (M12, M13) detailed for approval.

**Done when**

- [x] ADR-0020 (alerts and diagnostics) approved (K3) (2026-11-22, "Approve as proposed", with both recommendations: `gpu_hot` re-arms at the resume limit; the thermal pause waits for the 5 s hold)
- [x] The RUN-1.10 addendum to ADR-0014 and ADR-0015 approved (K3) (both Addendum A, 2026-11-20, "Approve both")
- [x] G1 revision for choosing the model kind after the split approved (SCREENS.md, Flow 4); its G2 approved with SCR-09 v2 (G1 v3 and G2 approved 2026-11-20)
- [x] G2 for SCR-09 v2, SCR-11 v2, SCR-03 v2 and SCR-13 approved, in that order (K11) (SCR-09 v2 and SCR-11 v2 passed 2026-11-20, SCR-03 v2 2026-11-21, SCR-13 2026-11-22)
- [x] Semantic-duplicate threshold chosen by the owner from the coco10k measurement (K1) (2026-11-21: **0.90**, the recommendation of spike S-10, `docs/spikes/S-10-semantic-threshold.md`; DATA-4.8.AC1's pair: two 90 % opposite-corner crops, one warped 6 %)
- [x] `test_MON_2_6_*`: each alert fires in a simulated test (2026-11-22: `test_MON_2_6_alert_rules.py`, 7 unit tests of the state machine; `test_M11_monitoring.py`, each alert stored once with its job or without one, and the thresholds as a settings section)
- [x] `test_MON_2_7_*`: an alert and its action are shown together in the event log (2026-11-22: `test_M11_monitoring.py`, heat pause and resume recording the alert, an out-of-memory failure linked to a VRAM alert, no progress and `stalled`; Vitest `System.test.tsx`; SCR-04's log names the alert)
- [x] `test_MON_3_2_*`: the diagnostic fires in a simulated slow-loader test (2026-11-22: `test_MON_3_2_diagnose.py`, 6 unit tests; `test_M11_monitoring.py`, planted slow-loader samples give `diag_data_loading` once, cleared when the GPU is busy)
- [x] `test_MON_3_3_*`: an unload event shows VRAM before and after (2026-11-22: `test_MON_3_3_load_events.py`; live on SCR-13, Florence-2-base 0.44 → 0.00 GB)
- [x] `test_MON_4_4_*`: two runs' curves overlay (2026-11-22: `test_M11_monitoring.py`, by time with a pause removed and by epoch; Vitest; live on `job_0030` and `job_0051`)
- [x] `test_MON_4_5_*` (P2, if time): trends shown for the last N jobs (2026-11-24: `test_MON_4_5_history.py`, 8 unit tests of the rules; `test_M11_history.py`, 2 integration tests through the API, with a lost worker's two attempts and stages reused from the cache; Vitest, 3 in `System.test.tsx`; live on the dev database: the 8 runs of `small_cnn · cifar10 · batch 128` as in the mockup. G2 approved 2026-11-22 and 2026-11-24; Gate 3 approved 2026-11-24, `docs/design/g3/SCR-13.md`)
- [x] `test_UI_2_1_*`: datasets, lineage and jobs with live metrics render real data, training included (2026-11-22: the training part, models trained on a version, in `test_M11_profile.py` and Vitest `test_UI_2_1_models_trained_on_a_version_with_the_split_named`; live on CIFAR-10's split, 17 versions; datasets, lineage and jobs since M6 and M8)
- [x] `test_UI_2_1_*` (training entry, Vitest): a tabular split reaches SCR-09's classical mode without SCR-08; a non-tabular split shows *Classical* greyed with its reason; SCR-09 opened without a kind goes to step 2; G3 passed with SCR-09 v2 (the entry's G3 approved 2026-11-20; fine-tuning's G3 follows with RUN-1.10)
- [x] `test_UI_2_2_*`: charts for any dataset version (2026-11-22: `test_M11_profile.py`, the funnel and raw against here on a pipeline's split; Vitest `VersionV2.test.tsx`; live on coco10k's split, every figure as in the mockup)
- [x] `test_EVAL_1_3_*`: three or more models compared in one view (2026-11-21: `test_M11_compare.py`, three networks scored on one split with Wilson intervals, refusals and Score on test; Vitest `Compare.test.tsx`. Live: wine's three networks (0.944, 1.000, 1.000 on 18 rows, intervals overlapping) and CIFAR-10's three after Score on test, `job_0108`. Gate 3 for SCR-11 v2 approved 2026-11-21)
- [x] `test_RUN_1_10_*`: a run from a version starts at its weights and records it as parent; frozen layers are unchanged; a shape mismatch is refused unless the head is reset (2026-11-21: `test_M11_fine_tune.py`, 11 tests, and `test_RUN_1_10_config.py`, 8; Vitest `FineTune.test.tsx`. Live on the GPU, `job_0106` fine-tuned `mv_a014046ec3b5` with `n1`–`n12` frozen: epoch 0 val loss 0.7004 = the parent's 0.7004, the 24 frozen tensors unchanged on disk, registered `mv_7f950100ab48` with its parent. Gate 3 for SCR-09's fine-tuning approved 2026-11-21)
- [x] `test_DATA_3_5_*` (P2, if time): the diff lists the changes correctly (2026-11-22: `test_M11_profile.py`, a changed row, a wording-only row and the config change; live on coco10k's two preprocess versions: 1 changed, 59 wording only)
- [x] `test_DATA_2_3_*` (P2): cropped variants are grouped together and a report is generated (2026-11-22: `test_DATA_2_3_semantic_clusters.py`, 13 unit tests, also in the GPU worker; `test_M11_semantic.py`, a pipeline job: a scene's stripes, crop and checkerboard in one cluster, the report in the label version's counts)
- [x] 👤 `test_DATA_4_8_*` (P2): two photos of one scene from different angles land in the same split (written by the agent at the owner's request; 2026-11-22: the checkerboard view, more than 12 bits from the stripes by pHash, lands in their split and split group in `test_M11_semantic.py`; rule 2b in `test_DATA_2_3_semantic_clusters.py`)
- [x] G3 for SCR-13, SCR-03 v2 and SCR-11 v2 (SCR-11 v2 approved 2026-11-21, SCR-13 with SCR-04's and SCR-14's addenda 2026-11-22, SCR-03 v2 2026-11-22)
- [x] Phase-2 acceptance (`tests/acceptance`): a CNN built on SCR-08, trained on a dataset version, test metrics on SCR-11; NFR-1, NFR-2, NFR-4 and NFR-5 measured for training (2026-11-22: `test_M11_phase2_acceptance.py`, both tests passed; the Small CNN template on CIFAR-10, 10 epochs: test 83.97 % and 84.00 % with one seed; PyTorch peak 422 MB; RAM 4.26 GB; a killed worker lost 35 s; README, Phase-2 acceptance)
- [x] `test_NFR_11_*` rerun with alerts and diagnostics on (2026-11-22, on a quiet machine: runtime +0.35 %, the monitor at 1.54 % of the machine; M7 measured +0.02 % and 1.58 %)
- [x] `test_BUG8_*`: a study job's stage duration on SCR-04 covers all its steps, not the last (M10's open point 3) (2026-11-22: each step's claim reset the stage's start; a running job's next step keeps it. `test_BUG8_study_duration.py` fails without the fix)
- [x] `inference` at 1.25 GB and `worker-gpu` at 3.25 GB, both peaks measured in the acceptance run (K12) (limits set 2026-11-22 in `compose.yaml`; peaks in the acceptance run: `worker-gpu` 2.08 GiB, `inference` 851 MiB serving on the GPU)
- [x] Meta-test green: every phase-2 P0 (32) has a passing ID-named test (2026-11-22: `test_NFR_9_every_phase_2_p0_requirement_has_a_named_test`; the suites green in M11: dev unit 510 and integration 154, the GPU worker's PyTorch tests 98, the CPU worker's scikit-learn tests 33 and 7, Vitest 23 files)
- [x] `test_DATA_5_5_*` and `test_ML_1_1_*` (SCR-09's estimator list; its G2 addendum approved 2026-11-22): on diabetes, `logistic_regression` and `naive_bayes` are listed disabled with their reason and named under the select; on wine, `linear`, `ridge` and `lasso` likewise; with a study on, the four that ignore the target are disabled and *Turn on* waits for a supervised estimator, so turning a study on never changes the selection (E-017); its G3 approved (2026-11-22: three Vitest tests in `TrainEntry.test.tsx`, which fail against the screen before the fix; checked live on diabetes and wine; Gate 3 approved by the owner with six differences, `design/g3/SCR-09.md`)
- [x] M12–M13 detailed and approved by the owner (2026-11-22, "yes I do approve"; the decisions stay open until M12's kickoff)
- [x] Owner's OK to merge; tag `phase-2` ("Yes, merge and push", 2026-11-24)

## M11b — Tabular transforms

**Size** M · **Branch** `m11b-tabular-transforms` · **Serves** DATA-7.1–7.5 · Added at the owner's request on 2026-11-19. The letter keeps M12–M15's numbers (as proposed for M8a/M8b). It comes after M11 because it needs M10's tabular ingestion and training. The `phase-2` tag goes on M11's merge, as planned; M11b follows it (the owner's choice, 2026-11-19: M11b carries no phase-2 acceptance criterion).

**Decided by the owner at M11b's kickoff (2026-11-24, "Accept all nine"): the recommended option in each.**

| # | Decision | Recommended |
|---|---|---|
| K1 | **Where the design goes.** A new ADR would be ADR-0021 and shift the phase-3 plan's ADR-0021 to ADR-0023 | **ADR-0019 Addendum B**, so the approved phase-3 numbers stay |
| K2 | **The stage's input and output.** Operations apply to one raw tabular version; the output is a new version whose parent is the raw one (DATA-7.1). A transform of a transform is refused, so lineage stays raw → transform → clean → split | As stated; to change the operations, edit the list and run it again on the raw version (a cache hit when nothing changed, AC1) |
| K3 | **Choosing another target after ingest rejected rows with an empty target** (open point 1). Ingest keeps those rows, rejected as `missing_target`, with their features | The transform re-admits a row whose only problem was the old target being empty, and rejects rows whose *new* target is empty, as `missing_target`. Ingest does not change |
| K4 | **Changing a column's kind after ingest coerced its values** (open point 2): `007` read as numeric is stored as `7.0` | Accept it and say so: numeric → categorical gives the number's text (`"7"`). Keeping leading zeros means setting the kind at ingest (`stages.ingest.table.kinds`, which exists). Storing the raw text too would change every tabular version's identity |
| K5 | **Encodings (DATA-7.3).** A `set_encoding` operation; the table schema's column gains `encoding`: categorical `one_hot` (default), `embedding` or `ordinal` with its order; any column `ignore` | As stated. A network's input block reads it (embedding stays switchable there, as decided on 2026-11-19); classical pipelines read it with `embedding` as one-hot; `ignore` drops the column from both |
| K6 | **The expression language (DATA-7.4, P2).** Numbers, column names, `+ - * /`, comparisons, `and or not`, `is null`, `abs log sqrt round min max`; nothing else | **Python's `ast.parse` with a whitelist of node types**, walked by our own evaluator: parsed, never `eval`, no new dependency. Alternative: our own small parser, which could be an owner unit for learning |
| K7 | **Owner units.** DATA-7 carries no 👤 | None, unless you want the expression evaluator (K6) as yours |
| K8 | **Screens.** The G1 revision adds the transform editor and SCR-03's column view | **SCR-15, a screen** at `/versions/:id/transform` (the operations list, a preview of the first 50 rows, *Run*), opened from a raw tabular version on SCR-03; **a *Columns* tab on SCR-03** for any tabular version (kind, encoding, missing count, distribution). The preview runs the stage's own functions in the API on sample rows, so it equals the output (DATA-7.5.AC1) |
| K9 | **Large tables (NFR-2).** Ingest reads a table whole (ADR-0019: "tables here are small"); the household-power table you prepared has 2,075,259 rows | **Stream ingest and transform in record batches** (PyArrow), and use `power.parquet` as the large check, with its memory measured. The demo stays on wine, as planned |

**Before starting:** an ADR (or an ADR-0019 addendum) for the `transform` stage: the operation list's schema, the expression language for DATA-7.4 (parsed, never `eval`), how encodings reach the table schema (decided 2026-11-19: the schema gives each column's default, a network's input block may still switch a categorical column between `one_hot` and `embedding`, classical pipelines follow the schema with `embedding` as `one_hot`; pointers in ADR-0017 rule 6 and ADR-0019 rule 17). Two points from M10's data layout to settle in that ADR: (1) ingest rejects a record whose target is empty (`missing_target`) before a transform could choose another target, so choosing the target in `transform` (DATA-7.2) needs ingest to keep those rows, or the transform to reconsider them; (2) `record` holds values already coerced to their inferred kind (a code `007` read as numeric is `7.0`), so changing a column's kind in `transform` cannot recover the original text unless ingest keeps it, or the kind is set at ingest (`stages.ingest.table.kinds`). A transform must also recompute each row's `sha256` from its new `record`, which the clean stage's exact duplicates rely on; a G1 revision adding the transform editor as a new screen (SCR-15 proposed) and SCR-03's column view; G2 for both.

**Scope**

- The `transform` stage between `ingest` and `clean` for tabular versions; row-local operations only (DATA-7.1, DATA-7.2, DATA-7.4).
- Per-column encodings in the table schema, used by the input block and the classical pipelines (DATA-7.3).
- SCR-03's column view for any tabular version, and the editor with a preview on sample rows (DATA-7.5).
- **The *Start pipeline* drawer, type first** (added at the owner's request on 2026-11-24; a bug the owner reported on 2026-11-22). Today the drawer sends no `dataset_type`, so the API takes image–caption pairs: a CSV is saved as image–caption pairs and runs the image stages (`label` and `filter` fail on it). And it sends `until_stage` ("run up to here"), so unticking one stage unticks every stage after it. Proposed: the drawer asks for the dataset's type first (image–caption pairs, labelled images, tabular, labelled text), then shows only that type's stages in their order (a table: `ingest → transform → clean_table → split`), each optional stage ticked on its own, as far as the API allows; whether the API takes a list of stages instead of `until_stage` is settled at the G1 revision. Serves DATA-1.4, DATA-5.2 and DATA-7.1 (the transform stage must be reachable from the drawer). Its G1 and G2 go with SCR-15's.

**Done when**

- [x] ADR approved (ADR-0019 Addendum B, rules 25–33, accepted 2026-11-24); G1 revision and G2 for SCR-15, SCR-03's column view and the *Start pipeline* drawer approved (SCREENS.md v4 and its drawer amendment, 2026-11-24; low-fi and hi-fi for each, the same day: `design/screens/SCR-15_v1.html`, `SCR-03columns_v1.html`, `SCR-02drawer_v1.html`)
- [x] `test_DATA_7_1_*`: raw unchanged, same operations give the same ID, fitted operations refused (`tests/unit/test_DATA_7_transform.py`, `tests/integration/test_M11b_transform.py`, 2026-11-25)
- [x] `test_DATA_7_2_*`: one test per operation; invalid ones refused naming the column; `cast_failed` rows kept and counted
- [x] `test_DATA_7_3_*`: `ignore`, `embedding` and `ordinal` reach the model's input as chosen (classical in `worker-cpu`, the network's input layer in `worker-gpu`, a trained run in `test_M11b_encodings.py`)
- [x] `test_DATA_7_4_*` (P2): derived columns and filters correct; anything outside the expression language refused
- [x] `test_DATA_7_5_*`: the column summary matches the manifest; the preview equals the stage's output
- [x] `test_DATA_5_2_*` (the drawer): a table source picked as *tabular* is saved as a table and offered only its own stages; unticking one stage leaves the later ones as they were; an image source still runs the image pipeline (as approved in open point 7a: moving the one stop changes no other stage)
- [x] G3 for SCR-15, SCR-03's column view and the *Start pipeline* drawer (reports in `design/g3/SCR-15.md`, `SCR-03.md` and `SCR-02.md`; approved by the owner 2026-11-25)
- [x] Full `.\scripts\check.ps1 -Gpu` passed (2026-11-26, 1 h 35 min; it was skipped on 2026-11-25 at the owner's request and run before the merge): format, lint and pyright clean; unit 588 passed (23 skipped, they need sklearn or torch); `ml` 36; frontend typecheck, lint, raw-hex rule, Vitest 147 and build; integration 174 passed (22 skipped, run in the workers); integration (ml) 7; `torch` 102; `gpu` 12. Nothing needed fixing.
- [x] Demo: drop a column of the wine table, change one column's kind, set an encoding, train on the result, and trace it back to raw on SCR-03 (2026-11-25, live: SCR-15 built the four operations; `job_0125` made `ds_ec52a5ed363e` → `ds_26aa75e5a924` → `ds_b0138df9a9f2`; `job_0126` trained the Tabular MLP through `magnesium`'s embedding, input 35, test accuracy 1.00, `mv_1b9c4e8ad2ab`; `/predict` without `ash` gave `class_0`; the lineage reads raw → transform → clean_table → split)
- [x] Owner's OK to merge ("Yes, merge and push", 2026-11-26)

**Added after the merge** (the owner's request, 2026-11-26: "let it be automatic"; `household_power_consumption.txt` had to be converted by hand for the memory measurement)

- **Delimited-text tables** (DATA-1.4.AC2): a tabular source with no `.csv` or `.parquet` may hold its table as `.txt`, `.tsv`, `.dat` or `.data`. Ingest detects the separator (`;` tab `,` `|`) and the header row, converts the file once to Parquet under `converted/` in the data volume (the sources mount is read-only), and ingests that; `?` is a missing value. No UI change: `GET /sources` lists such a folder's columns, so the drawer's target select works as approved.

- [x] `test_DATA_1_4_AC2_*`: detection (separators, header or none, quotes, prose and ragged lines refused), the same rows and values as the same table saved as CSV, converted once, the source unchanged, `.txt` in a text source still text (`tests/unit/test_DATA_1_4_delimited.py`); through the API, the sources listing and a full tabular pipeline (`tests/integration/test_DATA_1_4_delimited_ingest.py`)
- [x] The real file (2026-11-26, in `worker-cpu` with a temporary data folder, not in the owner's database): `household_power_consumption.txt` detected as `;`-separated with a header row, 9 columns; 2,075,259 records ingested in 78 s, peak 594 MiB of the 2,500 MiB limit; 25,979 rejected as `missing_target` (the `?` rows); the six columns `power.parquet` kept are equal on every row; the converted file is 10.4 MiB
- [x] Checks: `.\scripts\check.ps1 -Gpu` passed (2026-11-26, after the images were rebuilt): format, lint and pyright clean; unit 607 passed (23 skipped, run in the workers); `ml` 36; frontend typecheck, lint (the one existing TanStack Virtual warning), raw-hex rule, Vitest 147 and build; integration 176; integration (ml) 7; `torch` 102; `gpu` 12. Live, `GET /sources` lists the UCI text folder with its 9 columns
- [x] Owner's OK to merge the addition ("Yes, merge and push", 2026-11-26)

---

## Phase 3 in detail (M12–M13)

| | |
|---|---|
| Status | **Approved by the owner on 2026-11-22** ("yes I do approve"). **Decisions 2 to 12 taken at M12's kickoff on 2026-11-27** ("Accept all"): the recommended option in each. **Decision 1 taken the same day from S-11's report: Qwen3-1.7B** (`docs/spikes/S-11-llm.md`). M13's open points are still open until M13's kickoff |
| Done when (SPEC §2) | Chat answers grounded in the corpus, with citations; the router picks the correct model |
| Requirements | All 12 phase-3 requirements: 4 P0 (LLM-1.1, LLM-2.1, LLM-2.2, LLM-3.1), 5 P1 (DATA-5.3, LLM-2.3, LLM-2.4, LLM-3.2, LABEL-1.6) and 3 P2 (LLM-4.1, LLM-5.1, LABEL-1.7), plus NFR-6. NFR-1, NFR-2, NFR-7 and NFR-8 are checked again for the new services. Each requirement stays in the milestone the outline gave it; nothing is added or dropped |

### Decisions needed before M12 starts

Each has a recommendation; none is taken until the owner decides. Decision 1 is taken from spike S-11's report.

> **Decided 2026-11-27** (M12's kickoff, "Accept all"): decisions 2 to 12 as recommended below. Facts checked at the kickoff:
> - **Memory:** the running set's limits already sum to 9,024 MiB, so `ollama` has no room until ADR-0021 rebalances them from S-11's figures (decision 10).
> - **Files for S-11:** `Qwen3-1.7B-Q4_K_M.gguf` (1,056 MiB) from `unsloth/Qwen3-1.7B-GGUF`, since Qwen publishes only an 8-bit GGUF; `SmolLM3-Q4_K_M.gguf` (1,827 MiB) from `ggml-org/SmolLM3-3B-GGUF`. Both Apache 2.0 and not gated.
> - **Ollama:** the image pinned at `0.40.16` (2026-11-09); the newer releases were under two weeks old.
> - **Embedding model:** `BAAI/bge-small-en-v1.5`, 127 MiB of weights, MIT.
> - **Corpus (decision 5):** about 0.7 MB and 111,000 words.
> - **Numbering:** M11b used SCREENS.md v4, so the phase-3 G1 revision is **v5**.
> - **Downloads:** approved by the owner ("Yes, download") and fetched 2026-11-27.
>
> **Decision 1, 2026-11-27** (the owner, from S-11's report): **Qwen3-1.7B (Q4_K_M)**. SmolLM3-3B's file was deleted and its allow-list entry removed. S-11's findings for ADR-0021: keep CUDA's kernel cache on a volume (the first GPU load in a new container takes about 60 s, then 3–5 s); Ollama needs about 1 GiB of process memory (page cache aside); `inference` grows by about 75 MiB; set `OLLAMA_NO_CLOUD=1`. Open for M12's build: citations (5 of 10 answers), Qwen3's late first token in RAG, and occasional slow prompt reads.

1. **The LLM (LLM-1.1).** One to three billion parameters, 4-bit, under a licence that needs no acceptance (R-20).
   - (a) **Qwen3-1.7B**, Apache 2.0, about 1.1 GB as a 4-bit GGUF file. Trained for tool calls and JSON output; its "thinking" mode is switched off for chat, where it would spend NFR-6's first-token budget.
   - (b) **SmolLM3-3B**, Apache 2.0, about 1.9 GB. Stronger answers at 3 B, but more VRAM and, for M13's QLoRA, more host memory.
   - *Recommended:* measure both in S-11 and choose from its report, as S-06 did for the captioner. Not proposed: Llama 3.2 3B (its licence must be accepted) and anything over 3 B.
2. **Where Ollama's model comes from (NFR-7, NFR-8).** By default Ollama downloads from its own registry. *Recommended:* the GGUF file joins the allow-list (`stratal.pretrained`, a new role `llm`, pinned by SHA-256 at a Hugging Face commit) and is fetched by `models pull`, like Florence-2. Ollama builds its model from that local file, and its container sits on a Compose network with no route out, so it cannot reach a registry at all. The alternative, pulling by tag from Ollama's registry and recording the digest, is simpler but adds a second download path to configure and check.
3. **The GPU between Ollama, inference and jobs (ADR-0006, R-18).** Ollama keeps its model in VRAM outside PyTorch and knows nothing of the lease. *Recommended:* the `inference` service acts as Ollama's adapter.
   - It takes the lease before Ollama loads, and counts the LLM as its one GPU model (ADR-0016 rule 2).
   - It gives the GPU back as it does today, after 60 s idle or at once when a job is waiting (ADR-0016 rule 5): it tells Ollama to unload (`keep_alive: 0`) and checks on the card (NVML) that the memory came back before releasing the lease.
   - While a job holds the lease, chat is refused with `gpu_busy`, naming the job, as `/predict` does for models over 50 M parameters. On the CPU a 1–3 B model would miss NFR-6 several times over and need 2–3 GB of RAM.
   - Alternatives: Ollama falling back to the CPU (slow, and memory the budget does not have); a fixed VRAM share for Ollama beside jobs (it breaks RUN-1.4's one large model and NFR-1's margin).
4. **Embeddings (LLM-2.1, LLM-2.4).** *Recommended:* `BAAI/bge-small-en-v1.5` (MIT, 33 M parameters, 384 dimensions, about 130 MB) through sentence-transformers, which SPEC §7.2 names. Questions are embedded on the CPU in `inference`, beside CLIP's text tower for image search (already pulled), so a question never waits for the GPU or unloads the LLM. Chunks are embedded on the CPU worker by the `index` stage. Alternative: `all-MiniLM-L6-v2` (Apache 2.0, about 90 MB), a little weaker at retrieval.
5. **The corpus (LLM-2.1).**
   - (a) *Recommended:* **Stratal's own documentation** (SPEC, the design documents, DECISIONS, ERRORS, RISKS, the ADRs and the spike reports): about 0.8 MB of Markdown, 117,000 words. A script copies a snapshot into `sources/stratal-docs`; `docs/learning/` is left out. No download. You know the content, so questions are quick to write and answers quick to check, and M13's assistant can answer questions about the project.
   - (b) A public corpus, such as part of Simple English Wikipedia: a download, and answers nobody here can check quickly.
6. **The question set (LLM-2.2, LLM-2.3).** About 50 questions the corpus answers, each labelled with the document and section that answers it, and 15 it cannot answer, for the abstention.
   - Labels name sections, not chunks, so index versions with different chunk sizes are compared on the same set: a retrieved chunk is a hit when it overlaps the labelled section.
   - (a) You write it. (b) *Recommended:* I draft it from the corpus and you check every question and label before the first measurement. Either way it is then frozen as a versioned file, and each hit@k report names its version.
   - The abstention threshold is yours, chosen from the measured relevance of both groups (as OC-5).
7. **What an index is (LLM-2.2, DATA-3).** *Recommended:* a corpus is a dataset like any other, run as `ingest → clean → chunk → index`.
   - Each index is therefore a version, with DATA-3.2's identity from its content and config (chunk size and overlap, the embedding model and its revision), and "hit@5 per index version" is per version ID.
   - `chunk` writes one row per chunk: its text, document, section path and offsets. `index` keeps each vector as a derivation and the FAISS index as a blob named in the manifest's metadata, as `tokenize` names its vocabulary. FAISS's file holds no code, so NFR-8 holds.
   - Lineage traces a citation back to its source file, and corpora and indexes appear on SCR-02 and SCR-03 without a new screen. This replaces DATA_MODEL §9's outline tables `corpora` and `rag_indexes`.
   - Alternative: those tables, and a screen of their own (SCR-16; SCR-15 is proposed for M11b).
8. **Reports on screen (LLM-2.2, LABEL-1.7).** *Recommended:* hit@k is a report kind on SCR-06, per index version (hit@1, hit@5 and the questions missed), and M13's raw-against-refined caption comparison is another. That places what SCREENS.md §4 lists as "not yet placed".
9. **Chat on screen before phase 5.** UI-1.1 (the chat UI) is phase 5, but phase 3 is done when chat answers are grounded and cited. *Recommended:* a phase-3 slice of SCR-12, as CL-04 gave phase 1 a slice of phase 2. M12 builds manual mode with *LLM* and *RAG*: citations, abstentions, image-search results, and each answer's route, latency and speed. M13 adds *Auto* (the router) and its fallback messages. UI-1.1's test stays owed in phase 5, when every model type exists; SPEC §2 gains the slice in a change-log entry (CL-20, entered late on 2026-12-01). Alternative: no chat screen before phase 5, with phase 3 shown through the API.
10. **Memory (NFR-2, ADR-0007).** The running set's limits sum to 9,024 MiB, NFR-2's 9 GB. `ollama` needs a limit, and `inference` grows by the embedding model and CLIP's text tower. The measured peaks are well inside today's limits (`worker-gpu` at 2.08 GiB against its 3.25 GB limit in phase 2's acceptance; the VM's whole use 4.26 GB). *Recommended:* S-11 measures `ollama` and `inference` under load, and ADR-0021 rebalances the limits from those figures, keeping the 9 GB sum. If they do not fit, changing NFR-2 comes back to you as a requirement change.
11. **Readings to confirm (proposed OC-13 to OC-15).**
    - **NFR-6:** with the GPU free and the model loaded, 19 of 20 queries meet each target: the first token in under 2 s for 10 chat queries, the whole answer in under 8 s for 10 RAG queries. The first query after a load (a cold start of a few seconds) is reported separately. While a job holds the GPU, chat is refused (decision 3), so NFR-6 does not apply.
    - **LLM-2.1's "correct source chunks":** on the question set, at least 90 % of the answers whose retrieval found the labelled section cite a chunk of it, and no answer cites a chunk it was not given.
    - **LLM-2.4's "relevant images":** your judgement of the top 10 for "dogs at night" on coco10k, beside an automated test on planted images.
12. **Owner units (👤).** No phase-3 requirement is marked 👤 in SPEC. Under §9.1's "scoring, evaluation", two could be yours: hit@k with the section-overlap rule (LLM-2.2, M12) and the statistics of the caption comparison (LABEL-1.7, M13). The abstention threshold is yours in any case (decision 6). Say which you will write; anything you hand to me gets its stub and strict expected-failure tests first, as before (ADR-0012).

### Open points for M13's kickoff

Recommendations are given now so the plan is complete; they are decided at M13's kickoff.

- **The router (LLM-3.1).** *Recommended:* one rule first (a request with an image goes to the captioner), then the LLM classifies the rest into LLM, RAG, image generation or translation, with its answer constrained to a JSON schema; no training data is needed. Alternative: an embedding classifier trained on a second labelled set (milliseconds per request, but another set to write). Image generation (phase 4) and translation (phase 5) are classified now and answered with a clear `route_unavailable` (LLM-3.2), so routing is measured on all five routes.
- **The router's 50 labelled requests:** 10 per route, written like the question set (decision 6).
- **Fallbacks (LLM-3.2):** RAG that cannot retrieve answers from the LLM alone and says so; an LLM that is down or times out gives a clear error with its reason; a failed caption gives its error. Every fallback is named in the answer.
- **The assistant's tools (LLM-4.1, P2):** read-only (runs, configs, metrics, versions, studies). No tool starts, cancels or deletes anything.
- **Caption refinement (LABEL-1.6):** an optional `refine` stage after `filter`, calling Ollama under the GPU lease as `label` uses Florence-2. The output is constrained to the schema and checked by its Pydantic model; the raw caption is kept; a row whose output fails twice is kept with a reason. Results are cached per caption, so a resume redoes nothing (as LABEL-1.2). Pipelines that do not ask for it are unchanged.
- **QLoRA (LLM-5.1, P2).**
  - Data: (a) databricks-dolly-15k (CC BY-SA 3.0, about 13 MB, a download), general instructions; or (b) pairs made from LABEL-1.6's output, with no download, though the adapter then mostly learns the format of its own refinements.
  - Libraries: *recommended*, PEFT and bitsandbytes inside Stratal's training runtime, so the run checkpoints, pauses and reports like any other. TRL's `SFTTrainer` and accelerate (SPEC §7.2) bring the `datasets` library and a training loop of their own.
  - QLoRA trains from the model's safetensors checkpoint (about 3.5 GB for Qwen3-1.7B, 6 GB for SmolLM3-3B), not from the GGUF file.
  - Spike S-12 first: bitsandbytes on the image's CUDA version, the 4-bit load within `worker-gpu`'s memory limit, VRAM and step time at a sequence length of 512.
  - The adapter is registered with only its own weights, its base as parent (REG-2.8). Serving it in chat waits for phase 4's adapters (REG-1.3).

### Architecture to settle first

Each ADR is written at the start of its milestone and approved before anything it covers is built.

| ADR | Covers | Milestone |
|---|---|---|
| ADR-0021 LLM serving | Ollama from pinned GGUF files with no route out (decision 2); `inference` as its adapter: the lease, unloads checked on the card, `gpu_busy`, a waiting job (decision 3); the CPU models beside the GPU model (decision 4); chat streamed over SSE from `api`; each request and its latency stored (DATA_MODEL §9's `chat_sessions` and `inference_requests`); the memory limits from S-11 (ADR-0007 revised, decision 10) | M12 |
| ADR-0022 Corpora and retrieval | DATA-5.3's two types; `chunk` and `index` (decision 7); exact search with FAISS's `IndexFlatIP` (a corpus of a few thousand chunks needs no approximate index); the prompt and its citations; hit@k with section labels; the abstention rule; image search over the `clip_image_embedding` vectors (LLM-2.4) | M12 |
| ADR-0025 Router, fallbacks and tools (planned as ADR-0023, a number streaming training took) | The LangGraph graph in `inference` (K1, 2026-12-01; first planned in `api`): a classify node, a node per route, fallback edges; `route_unavailable`; the read-only tools; the `refine` stage | M13 |
| ADR-0014 Addendum B | QLoRA as a kind of training run: a 4-bit base, LoRA adapters, the instruction pairs' adapter (DATA-5.3), checkpoints of the adapter only, held-out loss | M13 |

### Spikes

- **S-11 — Which LLM, and what serving it costs (M12, first).** Both candidate files in Ollama on the RTX 4050: load time; time to first token and tokens/s for a short chat and for a RAG-sized prompt of about 2,000 tokens; VRAM on the card; the container's `memory.peak`; the card back at baseline after an unload. The CPU figures for the record. JSON validity on 50 COCO captions with LABEL-1.6's schema, and a dozen routing requests. `inference`'s memory with the embedding model and CLIP's text tower loaded. Decides: the model (decision 1), the memory limits (decision 10), and whether NFR-6 is reachable as read in decision 11.
- **S-12 — Does QLoRA fit (M13, before LLM-5.1).** As in the QLoRA open point. Decides whether LLM-5.1 runs locally, and its batch and sequence length.

### New dependencies

Each is named in SPEC §7.2 and added only when its milestone needs it. Every download is asked for first, with its source and size.

| Package or file | For | Milestone | Where |
|---|---|---|---|
| Ollama's image, at a pinned version (several GB with its CUDA runtimes) | LLM-1.1 | M12 | the new `ollama` service (SPEC CL-07) |
| Two 4-bit GGUF files for S-11 (about 1.1 and 1.9 GB); the one not chosen is deleted | LLM-1.1 | M12 | data volume, through `models pull` |
| sentence-transformers; bge-small-en-v1.5 (about 130 MB) | LLM-2.1 | M12 | `gpu` and `ml-cpu` extras |
| faiss-cpu (about 30 MB) | LLM-2.1, LLM-2.4 | M12 | `gpu` and `ml-cpu` extras |
| LangGraph, with langchain-core | LLM-3.1 | M13 | `api` |
| PEFT, bitsandbytes (about 100 MB) | LLM-5.1 | M13b | `gpu` extra (PEFT also requires accelerate, found 2026-12-01) |
| The chosen LLM's safetensors checkpoint (3.5 to 6 GB) | LLM-5.1 | M13b | data volume |
| databricks-dolly-15k (about 13 MB), if chosen | LLM-5.1 | M13b | `sources/` |

Not planned: LangChain itself and langchain-community (the RAG chain is four steps of our own: embed, search, prompt, cite); TRL and accelerate (the QLoRA open point); vLLM (SPEC §7.6); PyMuPDF (the corpus is Markdown); an HTTP client library (the standard library's, which `api` already uses to call `inference`). No npm package is expected.

### Design gates for phase 3

| Gate | Deliverable | Starts | Unblocks |
|---|---|---|---|
| G1 revision | SCREENS.md v5 (v4 went to M11b): SCR-12's phase-3 slice (decision 9); corpora, chunks and indexes on SCR-02 and SCR-03; the two reports on SCR-06 (decision 8); Flow 5 step by step | M12 kickoff | phase-3 G2 |
| G2 | SCR-12 in manual mode (chat, RAG with citations and abstention, image search); SCR-03 for a corpus's chunks; SCR-06's retrieval report | alongside M12 | M12's screens |
| G2 | SCR-12's Auto mode, fallbacks and the assistant's answers; refined captions on SCR-03; the caption comparison on SCR-06 | alongside M12 | M13's screens |
| G3 | Each screen compared with its mockup, contrast and keyboard checked | in the milestone that builds it | – |

## M12 — LLM serving and RAG

**Size** L · **Branch** `m12-llm-rag` · **Serves** LLM-1.1, LLM-2.1, LLM-2.2, LLM-2.3, LLM-2.4, DATA-5.3, NFR-6; NFR-1, NFR-7 and NFR-8 for the new service; MON-3.3 for the LLM's loads and unloads

**Before starting:** M11b merged; S-11's downloads approved and its report delivered; decisions 1 to 12; ADR-0021 and ADR-0022 approved; the G1 revision approved.

**Scope**

- Spike S-11, then the owner's choice of model.
- The `ollama` service (a pinned image, the GPU, no route out), with its model built from the pulled file; `inference` as its adapter (decision 3); load and unload events with the card's figures (MON-3.3; Ollama has no PyTorch figure, and the event says so).
- Chat: `POST /chat` in `api`, streamed over SSE through `inference` from Ollama. Each request is stored with its route, model, device, time to first token, total time and tokens/s, and emits MON-3's Inference messages ("Loading LLM (cold start 3.2 s)", "Generating 128 tokens").
- DATA-5.3: the text-corpus type (TXT and Markdown, one row per document) and the instruction-pairs type (JSONL: instruction, optional input, output), each with its schema and reasons for bad rows; the pairs' adapter to the model's chat format, tested on a sample (M13's QLoRA uses it).
- The corpus pipeline `ingest → clean → chunk → index` (decision 7): chunks cut at headings, then by size with overlap; vectors computed on the CPU worker; one FAISS index per version.
- RAG (LLM-2.1): the question's top k chunks in a prompt with numbered sources; the answer's citations mapped back to chunk, document and section; a citation of a chunk the model was not given is removed and logged.
- hit@k (LLM-2.2): the question set (decision 6) and a retrieval report per index version (decision 8).
- Abstention (LLM-2.3): below the owner's threshold the answer is "I don't know", with the nearest source and its relevance.
- Image search (LLM-2.4): a text's CLIP vector against a labelled version's `clip_image_embedding` vectors; the nearest images shown in chat.
- Screens: SCR-12 in manual mode; SCR-03 for corpora and chunks; SCR-06's retrieval report.

**Done when**

- [x] S-11 report delivered and the model chosen; decisions 1 to 12 recorded (2 to 12 on 2026-11-27, "Accept all"; 1 the same day, Qwen3-1.7B, `docs/spikes/S-11-llm.md`); ADR-0021 and ADR-0022 approved (both accepted 2026-11-27, "Approve both"). Decision 12 settled 2026-11-27: the owner asked the agent to write hit@k's scoring ("Agent writes it"); no phase-3 unit is the owner's
- [x] `test_LLM_1_1_*`: an answer streams from the local 4-bit model built from the pinned file; nothing reaches a registry (2026-11-27: `test_LLM_1_1_model_is_built_from_the_pinned_blob`, `…_an_answer_streams_meta_tokens_and_timings`, `…_chat_streams_and_stores_the_answer`, Stop's `test_LLM_1_1_stop_*`; live with Qwen3-1.7B on the card)
- [x] `test_LLM_2_1_*`: answers cite only chunks they were given; on the question set, citations meet decision 11's reading (2026-11-27: `test_LLM_2_1_answer_cites_only_given_sources` and the citation filter's tests; live, `tests/acceptance/test_M12_llm_acceptance.py` on question set v2: 39 of 42, 93 %, in three runs; on v1 it was 76 %, then 78–81 % after the prompt's example was fixed; the owner chose v2 on 2026-11-27)
- [x] `test_LLM_2_2_*`: hit@5 is reported per index version, checked against hand-computed values on a planted index (2026-11-27: `test_LLM_2_2_hit_at_k_matches_hand_computed_values`, `…_report_on_an_index_version`; on v2, 128-token chunks hit@5 0.92, 256-token 0.88)
  - The question set (`src/stratal/eval/rag/stratal-docs-questions-v1.jsonl`: 50 answerable, 15 unanswerable; drafted by the agent, table in `docs/drafts/rag-question-set-v1.md`) approved by the owner on 2026-11-27 ("Approved as is") and frozen. Decision 12: the agent wrote hit@k's scoring at the owner's request.
  - Question set v2 (`…-v2.jsonl`, v1 plus 56 labels where another chunk states the same fact; `docs/drafts/rag-question-set-v2.md`), chosen by the owner after decision 11's first measurement and approved the same day ("Approved as is"); frozen and the default. Both hashes are pinned in `test_LLM_2_2_the_question_set_is_well_formed`.
- [x] `test_LLM_2_3_*`: out-of-corpus questions get an abstention (2026-11-27: `test_LLM_2_3_below_the_threshold_abstains_without_the_model`; on the real corpus a threshold of 0.65 abstains on 15 of 15 unanswerable and answers 50 of 50 answerable questions. The threshold itself is the owner's and is not set)
- [ ] `test_LLM_2_4_*`: planted images are found from their text; live, "dogs at night" on coco10k, judged by the owner
- [x] `test_DATA_5_3_*`: samples of both types validate, bad rows are rejected with reasons, and the pairs' adapter gives the chat format (2026-11-27: `test_DATA_5_3_corpus_ingest_one_row_per_document`, `…_pairs_ingest_rejects_bad_rows_with_reasons`, `…_instruction_pairs_are_ingested_cleaned_and_split`, `…_pairs_adapter_gives_the_chat_format`)
- [x] `test_NFR_6_*`: 20 queries measured, as read in decision 11 (2026-11-27: `test_NFR_6_twenty_queries_meet_their_targets`, 20 of 20 in each of four runs; chat first token median 22–24 ms, RAG answer median 0.5–0.6 s)
- [x] `test_NFR_7_*` and `test_NFR_8_*` extended: chat and RAG with every outbound connection refused; the model file pinned by hash (2026-11-27: `test_NFR_7_ollama_is_only_on_the_internal_llm_network`, `test_NFR_7_rag_runs_with_outbound_connections_refused`, live probes from `ollama` reaching nothing; the GGUF pinned in `test_NFR_8_the_catalog_pins_safetensors_weights_and_every_file` and built only from its blob)
- [x] `test_BUG6_*` extended: after the adapter's unload the card is back at its baseline, and a queued training job gets the GPU (2026-11-27: `test_BUG6_idle_release_unloads_the_llm_and_frees_the_lease`, `…_the_answer_in_progress_finishes_before_the_release`, `…_vram_not_given_back_keeps_the_lease`; live, the idle unload brought the card from 1.8 to 0.2 GB)
- [x] G1 revision approved (SCREENS.md v5, 2026-11-27, with open point 8's recommended options)
- [x] G2 for SCR-12, SCR-03 for corpora and SCR-06's retrieval report, in that order (all approved 2026-11-27; `docs/design/APPROVALS.md`)
- [x] G3 for M12's screens (approved by the owner on 2026-11-27; `docs/design/g3/SCR-12.md`, `SCR-03corpora.md`, `SCR-06retrieval.md`)
- [ ] Demo: ingest the documentation, build two index versions with different chunk sizes and read their hit@5 on SCR-06; ask SCR-12 questions with citations, and one it must decline; search "dogs at night"; start a training run and watch chat give the GPU back
  - Run by the agent on 2026-11-27: the docs ingested (`job_0129`, `job_0131`); two index versions, 256 and 128 tokens, hit@5 0.88 and 0.92 on SCR-06 (question set v2); RAG answers with citations on SCR-12; image search ("a red bus on a city street", ten red buses); a training run (`job_0137`) took the GPU about 4 s after asking for it, chat meanwhile refused with `gpu_busy` naming it, and the LLM reloaded in 4.8 s after. Waiting for the owner: the threshold, so a question can be declined, and the verdict on "dogs at night"
- [x] Docs updated (ARCHITECTURE, DATA_MODEL, API, ERRORS; learning notes) (2026-11-27; also DECISIONS, ADR-0021 and ADR-0022 As built; learning notes §30 and §5o, not committed)
- [x] Owner's OK to merge ("Yes, merge and push", 2026-11-27; merged as `448852a`)

**Fixed after the merge** (2026-11-27 and 28, each merged with the owner's OK): opening, building on, comparing and starting a run on the 2,075,259-row household power split killed `api` at its 400 MiB limit. The rows, distributions, diff, spec-check and run-check endpoints now stream, and every streaming Parquet read turns off PyArrow's pre-buffering (E-024 `0800b74`, E-025 `55d5768`, E-026 `e2cad5f`; guards `test_NFR_2_*`).

## M12b — Streaming training

**Size** M · **Branch** `m12b-streaming-training` · **Serves** NFR-2.AC2, NFR-2.AC3, NFR-2.AC4 (CL-18) · Added at the owner's request on 2026-11-28 ("Truly streaming training. draft it", ADR-0023 "Approve as proposed", then "Own milestone first"). It comes before M13, as M11b came after M11; the letter keeps M13's number.

**Before starting:** ADR-0023 accepted (2026-11-28; open questions 1 to 3 as proposed). Still open: question 4 (classical batch learning, later, now or never), which M12b does not need.

**Scope**

- 👤 The streamed fit, equal to `fit` (rule 3): `stratal.train.table_stream.fit_streamed`.
- 👤 Compact files for tables and texts (rules 4 and 7): `encode_compact`, `encode_tokens_compact`.
- 👤 Reading them by row and expanding one-hot columns per batch (rules 5 and 6): `stratal.train.compact_rows.CompactRows`, `expand_batch`.
- The agent's part: the stubs and strict expected-failure tests (delivered first), a fake for the wiring, the train stage wired to the streamed path for tables and texts with the files in the run's folder (kept across a pause, deleted at the end, rebuilt if missing), the substages "Fitting the preprocessing" and "Encoding rows", and the docs (ARCHITECTURE, DATA_MODEL for the run folder, ADR-0023's As built).
- No screen changes.

**Done when**

- [x] Stubs with contracts and strict expected-failure tests (2026-11-28): `table_stream.py` and `compact_rows.py`; `tests/unit/test_NFR_2_AC4_streaming.py` (dev: the fit equal to `fit` with whole reads forbidden, the table and token files byte for byte) and `tests/unit/test_NFR_2_AC2_AC4_compact_rows.py` (torch: every batch equal in two epochs and after a resume, for tables and texts; memory on 100,000 against 2,000,000 rows); synthetic splits in `stratal.testing.synthetic_tables`
- [x] 👤 `test_NFR_2_AC4_*`: the owner's units pass, and their expected-failure markers are removed (2026-11-28; written by the agent at the owner's request, "You write them"; `TablePrep.encode` now expands `TablePrep.compact`, so the in-memory and streamed paths share one encoder)
- [x] `test_NFR_2_AC2_*`: memory does not grow with the rows, within the allowance (2026-11-28: the data path's peak 622 MiB at 100,000 rows, 688 MiB at 2,000,000; growth 66 MiB against 93 MiB allowed)
- [x] The train stage wired to the streamed path; the existing training, fine-tune and resume tests (`test_RUN_1_*`, `test_M10_networks.py`, `test_M11_fine_tune.py`, `test_M11b_encodings.py`) pass unchanged (2026-11-28; files in `jobs/<job>/rows/`, kept across a pause and reused, deleted at the end: `test_NFR_2_AC4_a_table_trains_from_compact_files_kept_across_a_pause`)
- [x] `test_NFR_2_AC3_*` on the live stack: the household power split with `Date` and `Time` one-hot trains one epoch inside `worker-gpu`'s limit, its peak RSS in the run's events (2026-11-28, `job_0140`: 2,049,280 rows, input 2,881, one epoch in 100 s; peak RSS 1,699 MiB of 2,750, about 740 MiB while the rows streamed, the rest CUDA's; `tests/acceptance/test_M12b_streaming_acceptance.py`)
- [x] Full `.\scripts\check.ps1 -Gpu` (2026-11-28, about 1 h 40 min): format, lint and pyright clean; unit 655 passed (29 skipped, run in the workers); `ml` 36; frontend typecheck, lint (the one existing TanStack Virtual warning), raw-hex rule, Vitest 166 and build; integration 183; integration (ml) 15; `torch` 112; `gpu` 12. The first attempt stopped at lint on a long docstring line in the new acceptance test, fixed before the rerun
- [x] Docs updated (ARCHITECTURE, DATA_MODEL, ADR-0023 As built, DECISIONS; learning notes §5p and Decisions §31, not committed) (2026-11-28)
- [x] Owner's OK to merge ("Yes, merge and push", 2026-11-28; merged as `607bc50`)

**Fixed after the merge** (branch `fix-large-tables`, 2026-11-29)

- [x] The scale test (`tests/acceptance/test_NFR_2_scale.py`): a synthetic 2,000,000-row table through every endpoint and job kind that reads a table; a job above 90 % of its container's limit fails it. First live results: every endpoint answers (diff 25 s), the network trains at 1,695 of 2,750 MiB
- [x] Classical models on large tables (E-028, ADR-0019 Addendum C, accepted 2026-11-29; random forests may differ slightly sparse or dense, the owner's choice): Lasso on the 2,000,000-row table trains in 27 s at 1,233 of 1,900 MiB
- [x] Naive Bayes and gradient boosting on wide tables (2026-11-29, branch `fix-wide-classical`, at the owner's request; ADR-0019 rules 36 and 37): naive Bayes fitted in chunks, the same model; boosting on native categories only when one-hot would exceed 256 MiB (the owner's choice). Checked by targeted tests at the owner's request, not the full gate: classical unit 90, classical integration 15, and live boosting on the 2,000,000-row table at 1,412 of 1,900 MiB
- [ ] E-027, the split stage at 1,879 of 1,900 MiB on that table: the owner's unit (DATA-4), not decided; a strict expected failure in the scale test
- [x] Full `.\scripts\check.ps1 -Gpu` (2026-11-29): format, lint and pyright clean; unit 659; `ml` 71; frontend 166 (the one existing warning); integration 183; integration (ml) 15; `torch` 112; `gpu` 12
- [x] The owner's OK to merge ("Yes, merge and push", 2026-11-29; merged as `993b03a`)

## M12c — Housekeeping and model choice

**Size** M · **Branch** `m12c-housekeeping` · **Serves** DATA-3.6, DATA-3.7, RUN-1.11, REG-1.5, REG-3.1, LLM-1.2, UI-1.1's manual LLM choice (CL-19) · Added at the owner's request on 2026-11-29, before M13 ("Before starting M13 I want to add some useful features…"); plan approved the same day with four choices: refuse a dataset version that models or studies depend on, listing them; show the downloaded models and let their files be removed; an LLM picker without a download; one controls sheet and the models screen straight to hi-fi.

**Before starting:** ADR-0024 accepted (2026-11-29, with the plan); SPEC CL-19 added; INV-13 and INV-15 amended.

**Scope**

- Purge (ADR-0024): a plan (dry run) and a `purge` job for datasets, versions, jobs (by ID or period), lineages, model versions and downloaded models; refusals with reasons; rows, then files, then a mark-and-sweep of unused blobs.
- Chats: delete by selection or by period; grouped by period on SCR-12.
- The chat's LLM picker (UI-1.1 slice) and `GET /pretrained-models`.
- Screens: buttons, checkboxes, group headers and their states on SCR-02 (datasets; versions grouped by run), SCR-07 (jobs by period), SCR-11's lineage page and SCR-12; SCR-11's `/models` list redesigned with a *Downloaded* section. No other redesign.

**Done when**

- [x] ADR-0024 accepted; SPEC CL-19; INV-13 and INV-15 amended (2026-11-29)
- [x] G1 (SCREENS.md v6), G2a (the controls sheet) and G2b (SCR-11 `/models` hi-fi) approved (2026-11-29)
- [x] `test_DATA_3_6_*`: closure, refusals (and their climb to ancestors), INV-02/03/04 after a purge, shared blobs kept, the sweep's race guard
- [x] `test_RUN_1_11_*`: jobs by ID and by period, references nulled, folders gone, active jobs refused
- [x] `test_REG_3_1_*` and `test_REG_1_5_*`: lineage and version deletes with their guards; the downloaded-model list and its removal
- [x] `test_LLM_1_2_*` and `test_UI_1_1_*`: chats by period; the answer comes from the LLM picked
- [x] `test_DATA_3_7_*`: versions grouped by run
- [x] G3 (reopened and approved 2026-12-01, see `design/g3/M12c.md` for what was not seen live): screenshots of every changed screen in each state, compared with G2; contrast and keyboard path
- [x] Live: `scale-2m` and its three models deleted through the UI (2026-12-01, `job_0166`, `job_0167`), the sweep's memory measured (913 MiB kernel peak), the scale test recreating it: the first run's setup failed on the split's 1,934 MiB (E-027), the rerun on the split it made passed 4, with E-027's expected failure
- [x] Checks, docs (ARCHITECTURE, DATA_MODEL, API, DECISIONS; learning notes) and the owner's OK to merge (2026-12-01, "Yes, merge and push")

## M13 — Router, tools, caption refinement

**Size** L · **Branch** `m13-router-tools` · **Serves** LLM-3.1, LLM-3.2, LLM-4.1 (P2), LABEL-1.6, LABEL-1.7 (P2); MON-3.1's Inference row for routed requests; the phase-3 done-definition

**Before starting:** M13's open points decided at its kickoff (K1 to K10, 2026-12-01); ADR-0025 approved; G2 for M13's screens approved.

**Decided 2026-12-01** (the owner, "Approve all" to the kickoff plan):

| # | Decision |
|---|---|
| K1 | The router runs in `inference`, not `api` (at its memory limit) |
| K2 | The classifier is chosen by spike S-13, embeddings on a tie (`docs/spikes/S-13-router.md`) |
| K3 | Routes: SPEC's five, plus image search and the assistant, reported apart; an attached image goes to the captioner |
| K4, K5 | Captioning in `inference` on the GPU; only a thumbnail of an attached image is kept |
| K6 | `worker-gpu` joins Ollama's internal network for `refine` |
| K7 to K9 | Fallbacks, read-only tools and the `refine` stage as in ADR-0025 |
| K10 | QLoRA split off as M13b, behind spike S-12 with a stop rule |
| Owner units 👤 | `refine_items` (LABEL-1.6), `routing_report` (LLM-3.1), `compare_captions` (LABEL-1.7), all three written by the agent at the owner's request on 2026-12-02; in M13b the held-out loss and VRAM handling. The owner writes the 50 test requests; the agent writes the dev set |
| Screens | Straight to hi-fi, no low-fi |

**Scope**

- The router (LLM-3.1) in `inference` with LangGraph; image generation and translation answer `route_unavailable` until phases 4 and 5; the 50 labelled requests.
- Fallbacks (LLM-3.2), each simulated in a test.
- The suite assistant (LLM-4.1, P2), with read-only tools.
- Caption refinement (LABEL-1.6), the `refine` stage; raw and refined captions compared by CLIP score (LABEL-1.7, P2), a report on SCR-06.
- Captioning an attached image in chat (LLM-3.1's captioner route).
- Screens: SCR-12's Auto mode and fallbacks; refined captions on SCR-03; the comparison report.
- The phase-3 acceptance run, measured, with a README section; phase 4 (M14) detailed for approval.

**Done when**

- [x] M13's open points decided (K1 to K10, "Approve all", 2026-12-01); ADR-0025 and SCREENS.md v7 approved ("Approved, all three", 2026-12-01)
- Built so far (branch, 2026-12-01): the owner stubs, tests and fakes; the router, its fallbacks and Auto in the API; the captioner in chat; SCR-12 Auto (G3 approved 2026-12-01, `design/g3/SCR-12auto.md`); the `refine` stage around `refine_items`; the assistant; the comparison report around `compare_captions`; the SCR-02 switch, SCR-03, SCR-06 and the assistant on SCR-12 (G3 approved 2026-12-02, `design/g3/M13-refined.md`); the router tuned on the dev set and frozen (three centroids per route, `requests-dev-v2.jsonl`, 2026-12-02), its test set run once: 47 of 50; the datasets deleted on 2026-12-01 rebuilt from `sources/` (coco1k with refine, coco10k, stratal-docs with its 256- and 128-token indexes, the latter back as `ds_710b60b40962`)
- [x] `test_LLM_3_1_*`: at least 45 of the 50 labelled requests routed correctly (47 of 50, 2026-12-02, `test_LLM_3_1_AC1_*` in worker-cpu; the set written by the agent at the owner's request, see ADR-0025 *As built*)
- [x] `test_LLM_3_2_*`: each simulated model failure gives its fallback or a clear error (2026-12-02: K7's table in `test_LLM_3_1_router.py` and `test_M13_auto_chat.py`, all passing)
- [x] `test_LLM_4_1_*` (P2): "best F1 on dataset v3?" answered from metadata, matching the registry (`test_LLM_4_1_AC1_the_best_f1_on_v3_matches_the_registry`; live 2026-12-01 and 2026-12-02)
- [x] `test_LABEL_1_6_*`: every refined caption validates against the schema, and the raw caption is kept (2026-12-02: `refine_items` written by the agent at the owner's request; live on coco1k, `job_0190`, 985 of 985 rows refined, none invalid)
- [x] `test_LABEL_1_7_*` (P2): the comparison report is generated (2026-12-02: `compare_captions` written by the agent at the owner's request; live on coco1k, `job_0191`: refined 0.302 against raw 0.314, paired difference −0.012, 95 % −0.014 to −0.010)
- [x] `test_MON_3_1_*` extended: a routed request emits MON-3's Inference messages ("Request r_918 → router → captioner") (`test_MON_3_1_a_routed_request_says_where_it_went`)
- [x] Phase-3 acceptance (`tests/acceptance`): on the live stack, the question set answered with citations (decision 11) and the 50 requests routed (LLM-3.1); NFR-1, NFR-2 and NFR-6 measured during chat and refinement; README section (2026-12-02: 5 of 5 passed; 47 of 50 routed, 39 of 42 cited, NFR-6 20 of 20, VRAM peak 2.0 GB, RAM peak 4.2 GB; README *Phase-3 acceptance*)
- [x] Meta-test green: every phase-3 P0 (4) has a passing ID-named test (2026-12-02: `test_NFR_9_every_phase_3_p0_requirement_has_a_named_test`, LLM-1.1, LLM-2.1, LLM-2.2, LLM-3.1)
- [x] G3 for M13's screens (SCR-12 Auto 2026-12-01; SCR-02, SCR-03, SCR-06 and the assistant on SCR-12 2026-12-02; what was not seen live is listed in each report)
- [x] Demo: in Auto mode, a corpus question, a general one, an image to caption and a translation (`route_unavailable`); Ollama stopped, and its fallback; refine coco1k's captions and read the comparison; ask the assistant for the best F1 on a dataset (2026-12-02, through the API with the real models: the corpus question to RAG with a citation, the general one to the LLM in 0.4 s, a coco1k photo captioned by Florence-2 by rule, the translation `route_unavailable`, "dogs at night" over coco10k's 9,838 images, the assistant's 0.3106 with nothing unverified; Ollama stopped: RAG gave its passages with no answer, the LLM `llm_unavailable`, after E-032 was found and fixed; coco1k refined and compared, `job_0190`, `job_0191`)
- [x] Docs updated (learning notes) (2026-12-02: `Decisions.md` §33, `sys-design.md` §5r; not in git). The full gate in one run passed the same day after E-032 and E-033: format, lint, types, unit 790, ml 92, frontend 253, integration 283, integration (ml) 15, PyTorch 126
- [x] M14 detailed and approved by the owner (the kickoff plan, K1 to K16, approved 2026-12-02, "approved and M13b first. then M14"; written below as *Phase 4 in detail*)
- [x] Owner's OK to merge; tag `phase-3` (2026-12-02, "Yes, merge and push"; OC-18: the tag comes before LLM-5.1)

---

## M13b — QLoRA

**Size** M · **Branch** `m13b-qlora` · **Serves** LLM-5.1 (P2) · Split from M13 on 2026-12-01 (the owner, "Approve all"). It comes after M13 and before M14: the owner kept that order on 2026-12-02 ("M13b first. then M14"), against the agent's proposal to move it after M14.

**Before starting:** the downloads approved; spike S-12; ADR-0014 Addendum B approved.

**Decided 2026-12-02** (the owner, "yes, download it"):

- **Data:** databricks-dolly-15k (CC BY-SA 3.0, 12.5 MiB, `databricks/databricks-dolly-15k` at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`), ingested as an `instruction_pairs` dataset and split as any version (DATA-5.3); the held-out loss is on its test split. An adapter trained on it is treated as CC BY-SA too. Not chosen: pairs made from LABEL-1.6's refinements.
- **Base:** `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Apache-2.0, not gated), its bf16 safetensors (3,890 MiB with the tokenizer), the model Ollama's GGUF was made from, through the allow-list and `models pull`.
- **Libraries:** peft 0.21.3 (0.22.0 was under two weeks old), accelerate 1.16.0 (PEFT requires it) and bitsandbytes 0.50.2 in the `gpu` extra; Stratal's own training loop, not TRL. M14 reuses all three.
- **Owner units 👤:** the held-out loss and the VRAM handling, as above; handed to the agent on 2026-12-03 ("You write them") with the batching and the out-of-memory error.

**Scope**

- Spike S-12: bitsandbytes on the image's CUDA 13.2, the 4-bit load inside `worker-gpu`'s memory limit, VRAM and step time at a sequence length of 512. **Stop rule:** one day and three configurations (512 with r8, 256 with r8, 256 with r4); if none fits, stop and propose moving LLM-5.1 to M14's remote offload.
- A training run with a 4-bit base and LoRA adapters; held-out loss against the base. The held-out loss and the VRAM handling are the owner's (👤).

**Done when**

- [x] S-12 reported; ADR-0014 Addendum B approved (Addendum B accepted 2026-12-03, "Approve as proposed"; S-12 reported 2026-12-02, `docs/spikes/S-12-qlora.md`: the stop rule is not triggered; 512 tokens, rank 8, bf16 embeddings: NFR-1 peak 4,610 MiB, 0.39 s a step, 1.6 GB of host memory; the Addendum is next)
- [x] Owner stubs, contracts, strict expected-failure tests and fakes (2026-12-03): `stratal.train.qlora_state` (`QloraState` open and close, `token_batches`, `qlora_oom_error`), `stratal.train.qlora_eval` (`held_out_loss`), `QloraConfig`; tests `test_LLM_5_1_token_batches.py`, `…_qlora_oom.py` (dev), `…_held_out_loss.py` (torch), `tests/gpu/test_LLM_5_1_qlora_state.py` (a tiny Qwen3 built from a config); fakes in `stratal.testing.fake_qlora`, checked by `test_LLM_5_1_fakes.py`
- [x] 👤 The owner's units written and their markers removed (handed to the agent on 2026-12-03, "You write them"; ADR-0012): `token_batches` and `qlora_oom_error` 12 passed (dev), `held_out_loss` 4 (torch), `QloraState` open and close 3 on the card, RUN-1.4's unload test unchanged
- [x] `test_LLM_5_1_*` (P2): held-out loss after QLoRA is below the base's (2026-12-03: `tests/integration/test_LLM_5_1_qlora.py` on a tiny Qwen3, 3 passed: an adapter registered on the pulled base, a kill and a pause resumed, `/predict` and the base's removal refused, a lineage purge leaving `models/`; live on dolly15k, `job_0204`: 11,245 train pairs, 1 epoch, 732 updates in 52.6 min, **held-out loss 3.587 → 1.945** on 1,411 test pairs (96,753 answer tokens), adapter `mv_a7d8c997ffb6` 34.9 MB, NFR-1 peak 2.66 GB)
- [x] Docs updated (2026-12-03: API, DATA_MODEL, ARCHITECTURE, DECISIONS, ERRORS E-034, ADR-0014 Addendum B's As built, learning notes; a version's detail now carries `weights_kind` and `base_model`, as API.md said, 5b0ab12). The full gate passed on 2026-12-03 before main's table-loader fix (7cd2c31), the version fields and the training view's score tile (0296e63) came in; after them: dev 805 passed, the two changed integration files 9 passed on the GPU image, the frontend's typecheck, lint, 257 tests and build
- [x] Owner's OK to merge (2026-12-03, "Yes, merge and push")

---

## Phase 4 in detail (M14)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-02** ("approved and M13b first. then M14"): K1 to K16 as recommended below, the downloads, the safety checker left out. M14 starts after M13b's merge, on a new `m14-img-lora` branch from `main` |
| Done when (SPEC §2) | LoRA trained on the phase-1 dataset; before/after samples + CLIP score |
| Requirements | IMG-1.1, IMG-1.2 (P0); IMG-1.3, IMG-1.4, REG-1.3 (P1). MON-3.1's Fine-tuning row; `image_gen` in *Auto*; NFR-1, NFR-2 and NFR-4 measured in the acceptance run |
| Owner units 👤 | `train_lora_steps` (IMG-1.2), `LoraTrainingState` open and close (IMG-1.2, RUN-1.4, RUN-1.5), `generate_batches` (IMG-1.1), `compare_generations` (IMG-1.3). Not answered at the kickoff; asked again at M14's start and handed to the agent on 2026-12-04 ("You write them"). Stubs, contracts, strict expected-failure tests and fakes still come first (ADR-0012) |

### Decisions (approved 2026-12-02)

| # | Decision |
|---|---|
| K1 | `stable-diffusion-v1-5/stable-diffusion-v1-5` at `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`, fp16 files only (unet 1,639.5 MiB, text encoder 234.7, VAE 159.6, tokenizer and configs about 1.5; about 2,036 MiB). CreativeML OpenRAIL-M, not gated; its use restrictions carry to adapters and images. No safety checker. Fallback if S-14 fails: `nota-ai/bk-sdm-small` (a download, asked first) |
| K2 | diffusers 0.43.0; PEFT, accelerate and bitsandbytes as M13b locks them; Stratal's own training loop in its runtime. Not used: diffusers' example scripts, TRL, xformers (PyTorch's SDPA), kohya. torchao 0.18.0's `AdamW8bit` if bitsandbytes fails |
| K3 | Generation is a short GPU job, kind `generate`, in `worker-gpu`; process exit frees VRAM; `inference` keeps 1,550 MiB. While a job holds the GPU, a chat generation gets `gpu_busy` naming it. S-14 also measures the alternative (SD held in `inference`) |
| K4 | Weights load straight to the GPU; latents and text embeddings are cached by an `encode` stage so training holds only the UNet and the LoRA. A peak within 10 % of a container's limit comes back to the owner as an ADR-0007 table; a sum above 9 GB is an NFR-2 change |
| K5 | Job kind `lora`, stages `encode` (cached by dataset version, base revision and resolution) and `train`, both on the GPU queue. Rank 8, alpha 8 on the UNet's attention projections, no text-encoder LoRA; fp16 autocast with a GradScaler, LoRA weights in fp32. Checkpoints in safetensors and JSON every N steps and at least every 5 minutes; resume replays batches and noise from (seed, epoch) and (seed, step). Pause, stall, heat and out-of-memory as RUN-1.2 to RUN-1.7; samples of 4 fixed prompts every N steps |
| K6 | coco10k's split version, train split, raw Florence-2 captions; coco1k for spikes and tests. Not refined captions (LABEL-1.7), not COCO's human captions (not in the manifest) |
| K7 | IMG-1.3: 100 test-split captions × 2 seeds, base and LoRA with the same prompt, seed, scheduler (DPM-Solver++, 25 steps, guidance 7.5) and 512 px. CLIP ViT-B/32 (pulled) cosine against the prompt; second measure, CLIP image against the real photo of that caption. Means, paired difference with a 95 % interval, better/same/worse counts, a sample grid. An `img_compare` job after each LoRA run and on demand; shown on SCR-11's version page |
| K8 | IMG-1.4's bundle: `manifest.json`, 512 px JPEG crops, `captions.jsonl`, `ATTRIBUTION.txt`, pinned `requirements.txt`, `run.py` with the same training module, a README. The remote pulls SD 1.5 at the pinned revision and checks hashes. Excluded and tested by an allow-list: weights, `.env`, keys, `docker/certs`, database contents, other rows, originals, absolute paths. Import refuses unsafe zips, non-safetensors, unknown bundles, mismatched rank, targets, base, names or shapes, NaN or Inf, oversize; then a smoke generation and registration with `trained_remotely`. A `remote_runs` table; no new job state |
| K9 | IMG-1.4.AC1 is tested by `run.py` in an isolated process (bundle folder only, no database, outbound refused, a tiny random UNet), plus one real Kaggle or Colab run by the owner (S-16). The account is the owner's |
| K10 | REG-1.3: `model_versions` gains `weights_kind` (`full`, `adapter`) and `base_model`; a LoRA lineage's base is a reference to the pulled model; versions store only the adapter. REG-2.8 extended to pulled models: REG-1.5's removal and the purge refuse SD 1.5 while an adapter depends on it (ADR-0015 addendum) |
| K11 | The router's `image_gen` node hands off; `api` creates the `generate` job and streams its progress and image into the chat. The classifier is unchanged, so LLM-3.1's 47 of 50 stands. When *Images* and *Generate* are each other's runner-up, the answer offers *Generate instead* or *Search instead*. `translator` keeps `route_unavailable` |
| K12 | Generated images in `generated/<session>/<request>/` with a `generations` row (prompt, negative prompt, seed, steps, guidance, scheduler, model and revision, adapter, time, VRAM peak); deleted with their chat and by the purge, not swept as blobs |
| K13 | SCREENS.md v8, then hi-fi G2: SCR-12 *Generate* mode and Auto's `image_gen` (*Images* renamed *Search images*); an "Image LoRA (SD 1.5)" kind in the *Train a model* drawer and SCR-09 with *This laptop* or *Kaggle/Colab bundle*; SCR-04's Fine-tuning view and the export job's page; SCR-11's adapter versions, before/after report, *Import LoRA…* and dependants on `/models`. No new screen for bundles |
| K14 | Proposed SPEC rows: OC-19 (IMG-1.3 as K7), OC-20 (IMG-1.4.AC1 as K9), OC-21 (NFR-7 covers phase-4 local features), OC-22 (NFR-4: same seed and model give the same image here; two LoRA runs' last-100-step losses within 2 % and CLIP means within 0.005; `encode` and bundle IDs stable) |
| K15 | Defaults: DPM-Solver++, 25 steps, guidance 7.5, 512×512, one image (up to 4), one generator per image, the seed stored and shown |
| K16 | Size L, in four parts: generation and REG-1.3; LoRA training; IMG-1.3; bundles. Bundles may become M14b if the account question holds them up; `phase-4` is tagged after them |

### Spikes

- **S-14 — Generation (half a day, first).** *Reported 2026-12-04, [`docs/spikes/S-14-generation.md`](spikes/S-14-generation.md): the stop rule is not triggered; batch 1 at 3,326 MiB and 3.05 s an image at 25 steps, batch 4 at 4,252 MiB; 1,370 MiB of host memory, so K3 stands (a `generate` job in `worker-gpu`).* In `worker-gpu`, and in a copy limited like `inference`: VRAM peak at 512 px with batches of 1 and 4; seconds per image at 20, 25 and 30 steps; cold start; `memory.peak` loading and generating; the card back at baseline; a sheet of 20 coco1k test prompts. **Stop rule:** 512 px with batch 1 not under 5.5 GB within `worker-gpu`'s limit → ask about bk-sdm-small or 384 px.
- **S-15 — LoRA training (one day).** *Reported 2026-12-04, [`docs/spikes/S-15-lora.md`](spikes/S-15-lora.md): the stop rule is not triggered; 512 px, rank 8, batch 1 at 2,142 MiB and 0.30 s a step; a resume matches to 1e-5; 300 steps and the before/after sheet made.* bitsandbytes on CUDA 13.2 (reused from S-12), else torchao. 512/r8/b1, 512/r4/b1, 384/r8/b2, 384/r4/b1: VRAM, step time, RAM, checkpoint size and save time, a resume giving the same loss; 300 steps on coco1k with a 10-prompt before/after sheet. **Stop rule:** none under 5.5 GB at ≤ 3 s a step → local LoRA is a smoke run and the real run goes through IMG-1.4; both 8-bit optimizers failing → ask the owner.
- **S-16 — Remote round trip (the owner, once bundles exist).** One bundle on Kaggle or Colab. **Stop rule:** not working there in an afternoon → the bundle is fixed; nothing local changes.

### Architecture to settle first

| ADR | Covers |
|---|---|
| ADR-0026 Image generation and LoRA | K3 to K7, K11, K12, K15; ADR-0007 revised if the spikes need it. *Accepted 2026-12-04 ("Approve as proposed", [ADR-0026](decisions/ADR-0026-image-generation-and-lora.md)), with departures D1–D3 (LoRA as a `train` job with stages `encode` and `lora`; OC-22 on the validation loss; up to 100 test captions) and OC-19, OC-21, OC-22 entered in SPEC; ADR-0007 unchanged* |
| ADR-0027 Remote offload bundles | K8, K9. *Accepted 2026-12-04 ("Approve as proposed", [ADR-0027](decisions/ADR-0027-remote-offload-bundles.md)); OC-20 entered* |
| ADR-0015 Addendum B | K10: adapters as deltas, pulled models as parents. *Accepted 2026-12-04 ("Approve as proposed"): M13b built most of it; the addendum makes it general and adds adapters in use by generation* |

ADR-0014 Addendum B stays M13b's (QLoRA).

## M14 — Text→image and LoRA

**Size** L · **Branch** `m14-img-lora` · **Serves** IMG-1.1, IMG-1.2, IMG-1.3, IMG-1.4, REG-1.3; MON-3.1's Fine-tuning row; the phase-4 done-definition

**Before starting:** M13b merged; S-14 and S-15 reported; ADR-0026, ADR-0027 and ADR-0015 Addendum B approved; OC-19 to OC-22 entered; SCREENS.md v8 approved.

**Started 2026-12-03** on `m14-img-lora` from `main` (dc670d7), the owner's "Yes, start M14". Pulled and verified: `sd-1.5` (K1; role `image_gen`, 14 files, 2,134 MB, no safety checker, no pickle files). Locked: diffusers 0.43.0 with importlib-metadata 10.1.0 and zipp 4.1.2 (K2); importlib-metadata is held below 10.2, whose new dependency `lazy-importer` names no author or source on PyPI. K10 is mostly built already: M13b added `weights_kind` (`full`, `adapter`, `pulled`), `base_model` and the purge's refusal for pulled bases; ADR-0015 Addendum B only has to extend them to SD 1.5.

**Done when**

- [x] Spikes reported; ADRs approved; OC-19 to OC-22 entered; SCREENS.md v8 approved (2026-12-04: S-14 and S-15 reported, S-16 waits for bundles; ADR-0026, ADR-0027, ADR-0015 Addendum B accepted; OC-19 to OC-22 in SPEC; SCREENS.md v8 "Approved")
- [x] Owner stubs, strict expected-failure tests and fakes delivered; the units written and their markers removed (*units written by the agent at the owner's request, 2026-12-04, "You write them"; 22 dev, 10 torch and 8 GPU tests pass. Stubs delivered the same day*: `stratal.image.generate` (`generate_batches`), `stratal.image.lora_state` (`LoraTrainingState` open and close), `stratal.image.lora_train` (`step_rows`, `train_lora_steps`, `validation_loss`), `stratal.eval.img_compare` (`compare_generations`); tests `test_IMG_1_3_compare_generations.py`, `test_IMG_1_2_step_rows.py` (dev), `test_IMG_1_1_generate_batches.py` (torch), `tests/gpu/test_IMG_1_2_lora_state.py` (a tiny UNet); fakes in `stratal.testing.fake_image`, checked by `test_IMG_fakes.py`: 30 strict expected failures, the fakes passing)
- [x] `test_IMG_1_1_*`: a 512 px image within the VRAM limit, the peak logged; same seed, same image; offline (*Ticked 2026-12-09 at the owner's word: the `test_IMG_1_1_*` tests pass in the full gate; the phase-4 acceptance's `test_IMG_1_1_the_same_request_gives_the_same_image` passed on the real SD 1.5 (same sha `7e77b7424400`, VRAM peak 4,170 MB under the 5.5 GB of NFR-1); the demo generated in chat, `job_0273`, VRAM peak 3.2 GB. 2026-12-04: the `generate` job, `POST/GET /generations` and the `generations` table built; 24 tests pass, the end-to-end ones on a tiny pipeline. Live with the real SD 1.5, `gen_0ccbe3b0f79a` (`job_0219`): 2 images at 512 px, 37 s in all, VRAM peak 3,560 MiB reserved (about 3,650 MiB NFR-1), the load 26.8 s right after the containers were recreated (S-14 measured 10 s with the weights in the page cache). Chat's *Generate* mode, *Auto*'s hand-off, the *Search/Generate instead* offer and deleting a conversation's images built the same day; the purge's line for generations added 2026-12-05 (`test_IMG_1_1_generated_images_go_all_or_before_a_date_and_a_running_one_stays`); still to come*)
- [x] `test_IMG_1_2_*`: a short coco1k run completes locally; pause and resume match; out of memory fails cleanly; fp16, gradient checkpointing and 8-bit Adam in the config and events; a kill test (NFR-5) (*2026-12-09: the last two added and passing on the card with the tiny SD; the file's 6 tests pass. `test_IMG_1_2_a_paused_run_resumes_and_matches_one_never_paused`: paused at step 55 of 110 by `POST /pause`, resumed from its checkpoint; validation losses at 0, 50, 100 and 110 match the unpaused run's within 1e-4. Three identical unpaused runs drift by up to 0.0021 by step 200, so the test stays at 110 steps. `test_IMG_1_2_out_of_memory_fails_cleanly_and_a_retry_completes`: a real CUDA out-of-memory error at the first step (`stratal.testing.lora_oom` lowers PyTorch's cap in the stage's process), `gpu_oom` with "Train with rank 4", nothing trained, the retry takes the lease at once and completes. Not tried: a pause on the real SD 1.5 (the demo does that). 2026-12-04: the `encode` and `lora` stages built; the kill test, the resume, registration and the encode cache pass on the card with a tiny SD. Live on coco1k, `job_0235`: 788 steps, encode 109 s (723 of 788 images enlarged), training 430 s, adapter `mv_0f9312383fca` 6.4 MB, VRAM peak 3.2 GB, 1.5 GB anonymous memory; validation loss 0.14547 → 0.14545, flat within noise after one epoch at 1e-4. Not yet: a pause and resume live, out of memory live*)
- [x] `test_IMG_1_3_*`: statistics on planted scores match hand-computed values; the report is generated (*Ticked 2026-12-09 at the owner's word: the `test_IMG_1_3_*` tests pass in the full gate and on the card; SCR-11's report view passed Gate 3 on 2026-12-05 and was read live in the demo (report 34 on `mv_ab1899d2cf3d`); the acceptance's coco10k report 31 passed. 2026-12-04: `compare_generations` on planted scores (dev); the `img_compare` report built, queued after every LoRA run and on demand, tested on the card. Live on `mv_0f9312383fca` (coco1k, one epoch), report 28, `job_0237`: 98 test captions × 2 seeds, 21 min, VRAM peak 3.8 GB. CLIP to the prompt: LoRA minus base −0.0028 (95 % −0.0059 to +0.0003), better 64, same 49, worse 83: no reliable change. CLIP to the real photo: +0.0165 (95 % +0.0091 to +0.0240), better 119, worse 55: the pictures moved toward COCO's own look. The validation loss had stayed flat (0.14547 → 0.14545). Not ticked: SCR-11's report view (G2/G3) is still to come*)
- [x] `test_IMG_1_4_*`: the bundle's allow-list; each import refusal; the isolated round trip; one real Kaggle or Colab run (S-16) (*2026-12-09: S-16 done by the owner on Colab ([report](spikes/S-16-remote.md)): bundle `rr_f6a2f96a0761` on a Tesla T4 under Python 3.13, 788 steps, validation loss 0.1457; imported with all eight checks passed, `job_0281`, `mv_f2cb44e0d9f2`, 0.1455 measured here. Its first attempt hit Colab's old torchao (E-038), now named by `run.py` before anything downloads (`test_IMG_1_4_run_checks.py`, 8 cases); the export (3) and the round trip on the card (2) pass again. The purge line for bundles went in on 2026-12-05 (`596d6be`). Earlier: *2026-12-05: the backend built, `74b0cf4` and the import commit; the allow-list, all eight refusals and the isolated round trip with import pass. A coco1k bundle, `rr_e8173bfc2db4` (72.6 MB), is ready for S-16. The bundle screens: G3 approved 2026-12-05 (`g3/M14-bundles-ui.md`); a real coco1k result imported locally (`mv_ebf1136ebd50`). Still to do: S-16, the purge line for bundles*)
- [x] `test_REG_1_3_*`: an adapter version under 100 MB, no full copy; removal and purge refused while adapters depend on SD 1.5 (*2026-12-05: `test_REG_1_3_sd_1_5_is_not_removed_while_an_adapter_holds_weights` (the purge, refused naming the adapter, allowed once it is gone); the adapter's folder holds only `adapter_model.safetensors`, `adapter_config.json` and `run.json` (`test_IMG_1_2_lora`, 6.4 MB live)*)
- [x] `test_MON_3_1_*` (Fine-tuning messages, samples), `test_LLM_3_2_*` (only `translator` unavailable), `test_NFR_9_*` (IMG-1.1, IMG-1.2) updated (*2026-12-05: `test_MON_3_1_a_lora_run_reports_its_fine_tuning_messages_and_samples` on the card (the base's samples at step 0 included); `test_LLM_3_2_a_route_not_built_names_its_phase` since M14; `test_NFR_9_every_phase_4_p0_requirement_has_a_named_test`*)
- [x] Phase-4 acceptance (`tests/acceptance/test_M14_img_acceptance.py`): a LoRA on coco10k, the IMG-1.3 report and grid, NFR-1, NFR-2 and NFR-4 (as OC-22) measured; README *Phase-4 acceptance* (*2026-12-09: 3 of 3 passed in 2 h 18 min. coco10k LoRA 7,870 steps in 56 min, `mv_801689365f40`, validation loss 0.14409 → 0.14395; report 31: CLIP to the prompt −0.0080 (95 % −0.0122 to −0.0038), to the photo +0.0333; NFR-4 validation losses identical, CLIP means 0.00089 apart; VRAM peak 4.2 GB, the VM 4.4 GB. The first attempt, 2026-12-08, hung on an NVIDIA driver error, ERRORS E-036*)
- [x] G2 and G3 for every changed screen (*All passed by 2026-12-05. SCR-12 Generate: G2 and G3 approved 2026-12-04 (`SCR-12generate_v1.html`, `g3/SCR-12generate.md`). SCR-04 fine-tuning: G2 approved 2026-12-04 (`SCR-04finetune_v1.html`). M14 sheet (drawer, SCR-09, SCR-11): G2 approved 2026-12-04 (`M14-sheets_v1.html`). The LoRA screens: G3 approved 2026-12-05 (`g3/M14-lora-ui.md`); the bundle screens: G3 approved 2026-12-05 (`g3/M14-bundles-ui.md`)*)
- [x] Demo: generate in chat, train a LoRA and watch its samples, read the before/after, export, import (*2026-12-09, live through the UI on images rebuilt from `adca1d8`, the real SD 1.5. Chat *Generate*: "a red double-decker bus on a rainy city street at dusk", `job_0273`, seed 1791238436, 51.3 s with a 30.2 s cold load, VRAM peak 3.2 GB. A coco1k LoRA from the *Train a model* drawer and SCR-09, `job_0274`: estimate 3.3 GB under the 5.1 GB cap, 788 steps at 0.33 s, samples and validation every 200 steps watched on SCR-04; paused from SCR-04 at step 259 (VRAM back to 0.2 GB, checkpoint kept) and resumed at 259; registered `mv_ab1899d2cf3d` (6.1 MB), validation loss 0.1453 against the base's 0.1454. Its report 34 (`job_0276`, 196 pairs, 22 min) on SCR-11: CLIP to the prompt −0.0040 (95 % −0.0077 to −0.0004), to the real photo +0.0193 (+0.0111 to +0.0275), better 123, same 15, worse 58. Export from SCR-09's *Kaggle/Colab bundle*, `job_0277`: `rr_a46b6ea27950.zip`, 69.2 MB in 17 s while the report held the GPU. The bundle trained offline by its own `run.py` on this laptop (no download, SD 1.5 copied from the pull): 788 steps in 434 s, `output.zip` 6.0 MB; imported through `POST /bundles/{id}/import` (the browser pane cannot pick a file), `job_0278`: all eight checks passed, smoke image in 9.3 s, `mv_9491d29f0116` "trained remotely", validation loss 0.1460 reported, 0.1457 measured here. Two UI fixes the owner asked for during the demo: SCR-04 scrolls to its resource tiles (`f2b0940`), the row drawer shows no image for non-image versions (`b19b186`). The real Kaggle or Colab run is S-16, still the owner's*)
- [x] Docs (ARCHITECTURE, DATA_MODEL, API, ERRORS, DECISIONS, the ADRs' As built; learning notes) (*2026-12-09: ARCHITECTURE and ERRORS (E-035, E-036) last; the learning notes' §36 and §5u written*)
- [x] The full gate in one run (*2026-12-09, `check.ps1 -Gpu` on `b435c67`: format, lint, types, unit 872, ml 92, frontend 285, integration 309, integration (ml) 15, PyTorch 161, GPU 29; all passed. Windows slept 2 h 17 min in the PyTorch step because the host script saw no API jobs; fixed in `c63ee2e` (ADR-0008 rule 9)*)
- [x] Owner's OK to merge; tag `phase-4` (*2026-12-09, the owner: "Yes, merge and tag"; merged into `main` with `--no-ff` and tagged `phase-4`*)

## M14b — Colab notebook and drop folder

**Size** S · **Branch** `m14b-colab-notebook` (from `main` 1b5b4c6) · **Serves** `IMG-1.4.AC2` (P2, SPEC CL-21, OC-23)

**Started 2026-12-09.** The owner asked for the Colab round trip to be automated, chose option B (a notebook and a drop folder; no credential in Stratal), and approved [ADR-0027](decisions/ADR-0027-remote-offload-bundles.md) Addendum A v2 after S-16 ("Approved"). No owner units: everything is plumbing (ADR-0027 rule 17). No new dependency.

**Scope** (Addendum A)

- A1: `GET /bundles/{id}/colab.ipynb`, a notebook made on request: T4 metadata, the GPU check, the zip from anywhere in *My Drive* or a file picker with its SHA-256 checked, unzip, Colab's old torchao removed in a visible cell, install, `run.py` (or `--resume`), `<id>-output.zip` downloaded; rule 7's scan on it.
- A2: the bundle unchanged; README gains one line naming the notebook.
- A3: the drop folder `${STRATAL_IMPORTS_DIR:-./imports}` (ignored by git) on `beat` as `/imports`; a pickup every 30 s of a stable `rr_…` zip into rule 11's import job; the file moved to `done/` or `refused/` with the reason; `source: "drop_folder"` on the job.
- A4: SCR-04's export view (*Colab notebook*, four Colab steps), SCR-11's *Import LoRA…* (the drop folder named), SCR-09's waiting list (a pickup in progress). G2, then G3.

**Done when**

- [x] ADR-0027 Addendum A accepted; CL-21 and OC-23 in SPEC (2026-12-09)
- [x] G2: one mockup sheet for A4's three changes approved (*2026-12-09, `screens/M14b-sheet_v1.html`, "Approved"; APPROVALS.md*)
- [x] `test_IMG_1_4_*` for A5 (*2026-12-09: `test_IMG_1_4_notebook.py` 5, `test_IMG_1_4_drop_folder.py` 3 on the real database, `test_IMG_1_4_AC2_the_round_trip_through_the_drop_folder` on the card, 4 Vitest tests; all pass*): the notebook (valid nbformat 4, GPU metadata, ID and hash in its cells, scan clean, cells call `run.py`); the watcher (a growing file left alone, an unknown name ignored, an import moved to `done/`, a refusal to `refused/` with its reason, a second copy refused); the round trip through the drop folder
- [x] G3: the screens built and compared with the mockup (*2026-12-09, `g3/M14b-colab-notebook.md`, "Approved" with its four differences*)
- [x] Docs: ARCHITECTURE (the mount, `beat`'s pickup), API.md (the endpoint, `source`), README (the Colab steps), CLAUDE.md's table (`.\imports`) (*2026-12-09, `941062d`; ADR-0027 Addendum A's as-built*)
- [x] S-16b: one owner run of the notebook on Colab, its result picked up from the drop folder (*2026-12-11: bundle `rr_ac4812cb8c21` on a T4, 788 steps in 586.5 s; picked up by `beat` as `job_0295`, imported as `mv_3fef6e76d53e`, the file in `done\`; `docs/spikes/S-16-remote.md` § S-16b*)
- [x] The full gate in one run (*2026-12-10, `check.ps1 -Gpu` on `fcbad8a`: format, lint, types, unit 885, ml 92, frontend 293, integration 312, integration (ml) 15, PyTorch 165, GPU 29; all passed in 2 h 15 min, no sleep*)
- [x] Owner's OK to merge (*2026-12-11, the owner: "Yes, merge"; merged into `main` with `--no-ff`; not pushed*)

---

## Phase 5 in detail (M15)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-11** ("Approved as recommended"): K1 to K14 as below, the four downloads (each asked again right before it happens). The draft was `docs/drafts/M15-kickoff-plan-v1.md` (not in git). M15 runs on `m15-translation-chat`, from `main` b55fb5a |
| Done when (SPEC §2) | All 4 model types reachable from chat (manual + auto mode) |
| Requirements | TRANS-1.1, UI-1.1 (P0; UI-1.1's test owed since phase 3, CL-20); TRANS-1.2, DATA-5.4, EVAL-1.4 (P1); REG-1.3 for the MarianMT adapter. NFR-1, NFR-2 and NFR-4 measured in the acceptance run |
| Owner units 👤 | `translate_batches` (TRANS-1.1), `train_seq2seq_lora_steps` (TRANS-1.2), `CrossAttention` and `TinySeq2Seq.forward` (EVAL-1.4), `compare_translations` (TRANS-1.2, EVAL-1.4). Not answered at the kickoff; handed to the agent on 2026-12-11 ("You write them"), as in M14. Stubs, contracts, strict expected-failure tests and fakes still come first (ADR-0012) |

### Decisions (approved 2026-12-11)

Facts checked 2026-12-11 from hub and PyPI metadata only.

| # | Decision |
|---|---|
| K1 | M15 keeps SPEC's phase-5 scope; `phase-5` is tagged at its merge. The side chat's proposal (`docs/drafts/M15-finetuning-proposal-v1.md`: adapters for every model type, external models, remote compute) becomes **M16 and M17**, each with its own kickoff and requirement changes. M15 builds the MarianMT LoRA as a generic seq2seq adapter stage so M16 can extend it |
| K2 | Language pairs (SPEC §6's open question): **EN↔HI and EN↔KN.** EN↔HI is the main pair (TRANS-1.2 and EVAL-1.4 run on it); EN↔KN is served, not fine-tuned, through a multi-language model, so its quality is visibly lower. NLLB-200-distilled-600M not used (2.35 GB fp32, CC BY-NC 4.0). *Amended 2026-12-11 at the owner's request: NLLB was tested in S-17b ([docs/spikes/S-17b-nllb.md](spikes/S-17b-nllb.md): en→hi BLEU 23.55 against MarianMT's 10.84; 1.9 GB host memory, so not in `inference`; LoRA and QLoRA fit but did not improve it) and added as the* Better *engine, a short GPU job, all six directions among en, hi and kn (ADR-0028 Addendum A, "Approved as proposed")* |
| K3 | Helsinki-NLP `opus-mt-en-hi`, `opus-mt-hi-en`, `opus-mt-en-dra` (`>>kan<<`), `opus-mt-dra-en`: Apache-2.0, not gated, about 290 MB each, about 1.17 GB in all. Their main branches hold only pickle; each is pinned at Hugging Face's conversion bot's (`SFconvertbot`) safetensors pull-request commit, its PR number recorded and every file hash checked. NFR-8 unchanged; an ADR-0009 note allows a conversion bot's PR commit. The pickle is never loaded |
| K4 | New dependency `sentencepiece` 0.2.3 (1.6 MB, released 2026-11-05) for MarianMT's tokenizer (TRANS-1.1) |
| K5 | Translation is served by `inference`, one MarianMT at a time, fp16 on the GPU, loaded straight to the card, unloaded after idle. S-17 measures it first; if it does not fit `inference`'s 1,550 MiB, a short GPU job or a memory move between containers comes back to the owner (ADR-0007). *S-17 estimated about 1,390 MiB (90 %), inside the 10 % margin; the owner chose on 2026-12-11 "Build, measure, then decide": serve from `inference` as planned, measure the real service with MarianMT in part 1, and bring an ADR-0007 table before going further if its peak passes 1,450 MiB* |
| K6 | DATA-5.4: dataset type `parallel_text` from TSV, CSV, JSONL or Parquet with `src` and `tgt`; language codes set at ingest. Rejected: an empty side (AC1), a length ratio over 3×, a script not matching the language (Devanagari, Kannada, Latin); duplicates by the existing dedupe; HTML and control characters stripped. The existing split stage; SCR-03 shows pairs side by side |
| K7 | Data: IIT Bombay English–Hindi (`cfilt/iitb-english-hindi`, not gated, CC BY-NC 4.0 per IIT Bombay): 1.66 M train pairs (181 MB Parquet), dev 520, test 2,507; ingested as `iitb-en-hi`, with a 50 k-pair sample `iitb50k` for fine-tuning and its official test set as the test split. OPUS-100 `en-kn` test (918 pairs) checks EN↔KN for TRANS-1.1.AC1. FLORES+ and IN22 not used (gated) |
| K8 | TRANS-1.2: LoRA r16 on the attention projections in fp32, only the adapter stored (REG-1.3); checkpoints, pause, resume and OOM as M14's LoRA. Pass bar: test BLEU above the base's on the IITB test set, chrF reported, a paired bootstrap interval. If S-17 shows LoRA not beating the base, a full fine-tune comes back to the owner (it changes REG-1.3's note) |
| K9 | EVAL-1.4: a fixed Transformer encoder–decoder trained from scratch (about 4+4 layers, width 256, about 15 M parameters) on `iitb50k` with MarianMT's tokenizer; a kind *Seq2seq from scratch*, settings only; Stratal's from-scratch attention plus a new cross-attention. The report shows BLEU and chrF for scratch, base and fine-tuned MarianMT on one split, with examples. A decoder on the builder canvas is left to M16 |
| K10 | UI-1.1: SCR-12 gains **Translate** (pair picker, source script detected and overridable, model in the footer, a fine-tuned adapter selectable) and **Caption** (an attached image, the captioner's caption). *Auto* hands `translator` requests to translation; the target from the request, else English for non-English text, else asked back. The router's classifier unchanged (LLM-3.1's 47 of 50 stands) |
| K11 | Phase-5 acceptance on the live stack: (a) each of the 4 model types answers in manual mode and through *Auto* (UI-1.1.AC1); (b) one TRANS-1.2 run on `iitb50k` beats the base's BLEU; (c) the EVAL-1.4 report exists; (d) NFR-1, NFR-2 and NFR-4 (the same input gives the same translation) measured. `phase-5` tagged after it passes and the owner approves |
| K12 | Polish (SPEC §2's "dashboard polish"): (1) the chart library loaded as about 1,000 files, pre-bundled within the dev container's memory or loaded lazily (UI-2.1; the 2026-12-11 white page); (2) wide tables at 1,280 px on SCR-02 and SCR-07 (UI-2.1); (3) contrast measured on the screens not yet checked (Gate 3's accessibility check); (4) the two load-flaky Vitest tests, FineTune and VersionScreen (NFR-9) |
| K13 | SCREENS.md v9 (G1), then hi-fi G2 sheets, then G3: SCR-12 *Translate*, *Caption* and Auto's translation answer; SCR-02 and SCR-03 the parallel-text type (pairs, language badges, rejection reasons); SCR-09 and the *Train a model* drawer, *Translation fine-tune (MarianMT LoRA)* and *Seq2seq from scratch*; SCR-11 translation versions and the EVAL-1.4 comparison. No new screen |
| K14 | Size L, in four parts: (1) parallel text and serving; (2) MarianMT LoRA and its report; (3) scratch seq2seq and EVAL-1.4; (4) *Caption*, Auto's translator, polish and the phase-5 acceptance |

### Spike

- **S-17 — Translation (one day, first).** In `worker-gpu` and in a copy limited like `inference`. Serving: `opus-mt-en-hi` from its PR safetensors in fp16 on the GPU and on the CPU (VRAM, host memory, cold load, sentences a second at batch 1 and 16, BLEU on 500 IITB test pairs). Fine-tuning: LoRA r16 against a full fine-tune for one epoch of `iitb50k` (VRAM, step time, BLEU change). Scratch: step time and VRAM. **Stop rules:** MarianMT not inside `inference`'s limit → K5's fallback, asked first; LoRA not beating the base on 500 pairs after one epoch → K8's fallback, asked first.

### Architecture to settle first

| ADR | Covers |
|---|---|
| ADR-0028 Translation and seq2seq | K5 to K10. *Accepted 2026-12-11 ("Approve as proposed", [ADR-0028](decisions/ADR-0028-translation-and-seq2seq.md)), with OC-24 to OC-27 entered in SPEC* |
| ADR-0009 note | K3: a conversion bot's safetensors PR commit may be pinned. *Accepted 2026-12-11 as ADR-0009 Addendum A* |
| ADR-0025 note | K10: the `translator` route goes live; target-language rules. *Accepted 2026-12-11 as ADR-0025 Addendum A* |

---

## M15 — Translation, chat UI, polish

**Size** L · **Branch** `m15-translation-chat` (from `main` b55fb5a) · **Serves** TRANS-1.1, TRANS-1.2, DATA-5.4, EVAL-1.4, UI-1.1, REG-1.3

**Done when**

- [x] S-17 reported, stop rules checked (*2026-12-11, [`docs/spikes/S-17-translation.md`](spikes/S-17-translation.md), `d33b0a8`: LoRA r16 BLEU 10.85 → 11.95 in 5.4 min and 2.5 GB, so K8 stands; scratch 1.12; serving borderline (about 90 % of `inference`), K5 decided by the owner: build, measure, then decide*)
- [x] K5's measurement: the real `inference` with MarianMT in it, its peak under 1,450 MiB, else an ADR-0007 table to the owner (*measured 2026-12-11 on the live service after a restart: a Florence-2 caption, an image search, a RAG question (its answer timed out after the LLM's 51.5 s cold start) and all four directions. `memory.peak` reached the 1,550 MiB limit, 16,141 limit hits, no kill; anonymous memory ended at 1,337 MiB, page cache 115 MiB. Over 1,450: stopped, the ADR-0007 table went to the owner, who chose "Move 250 from worker-gpu" (`inference` 1,800, `worker-gpu` 2,400). The rerun showed translation adds 35 MiB and the Florence-2 caption step 927 MiB, with 343 MiB swapped: kept at 1,800 while the caption step is investigated ("Keep, investigate first"). S-17c: the first caption adds 860 MiB no setting reduces; the owner chose "Keep 1,800, accept swap"*)
- [x] ADR-0028, the ADR-0009 note and the ADR-0025 note accepted; SPEC's language-pair question closed (*2026-12-11: the language pairs with the plan (K2); the ADR and both addenda "Approve as proposed", OC-24 to OC-27 entered*)
- [x] Downloads, each asked first: the four MarianMT models, `sentencepiece`, IITB English–Hindi, OPUS-100 `en-kn` test (*2026-12-11: the models (`644abf1`), NLLB-600M (`3c36c32`) and both corpora done; `sentencepiece` in the images after the owner's "Yes, rebuild" (`73767e5`)*)
- [x] Owner units: stubs, contracts, strict expected-failure tests and fakes; then written (handed to the agent on 2026-12-11, "You write them") and explained on request (*stubs and 18 strict expected-failure tests `ace4c0d`; the units `54e37f6`, 26 tests passing in dev, worker-gpu and worker-cpu; the explanation goes in the learning notes at the end*) (*2026-12-23: explained in the learning notes, sys-design.md §5v*)
- [x] G1 (SCREENS.md v9), G2 (hi-fi sheets) and G3 approved (*G1 approved 2026-12-11, `760daa6` and the record, "Approved", the recommended option in each of open point 12's choices; G2 approved 2026-12-11: `SCR-12translate_v1.html` and `M15-sheets_v1.html`; G3 for SCR-12's *Translate* and *Caption* approved 2026-12-11 ("Approved"); G3 for the M15 sheet's parallel-text screens (frames A and B) approved 2026-12-12 ("approved"); frames C–G (TRANS-1.2) approved 2026-12-12 ("Approved"); the scratch model's parts come with EVAL-1.4*) (*2026-12-23: every M15 screen has its G3, the last K12's polish; `docs/design/APPROVALS.md`*)
- [x] `test_DATA_5_4_*`: empty and mismatched pairs rejected (AC1), ratio and script checks (*2026-12-23: AC1, the length ratio and the script checks in `tests/unit/test_DATA_5_4_parallel_text.py`, the pipeline in `tests/integration/test_DATA_5_4_parallel_pipeline.py`*)
- [x] `test_TRANS_1_1_*`: every supported pair translates (AC1), served within NFR-1 (*2026-12-23, the acceptance run: *Fast* 10 of 10 directions, *Better* 6 of 6; the card at 2.2 GB at most while translating*)
- [x] `test_TRANS_1_2_*`: a LoRA run stores only the adapter; pause, resume and OOM; BLEU on test beats the base's (AC1, in the acceptance run) (*2026-12-12: built `4f6d785`, `cf7269d`; `test_TRANS_1_2_*` pass: 3 settings, 4 API, 3 on the card (resume, register, report and serve; a pause matching a run never paused; out of memory), 5 Vitest and 3 chat; the first real iitb50k run `job_0322` gives BLEU 9.87 → 11.29, 95 % +1.09 to +1.79 (report 38). G3 approved 2026-12-12; the acceptance run still to do*) (*2026-12-23, the acceptance run: `job_0348`, report 40, BLEU 9.87 → 11.27, +1.40, 95 % +1.08 to +1.76*)
- [x] `test_EVAL_1_4_*`: scratch and MarianMT scored on the same split, both BLEU shown (AC1) (*2026-12-23: built `add5fba`, `c7ccfa3`, `494d1c6`; `test_EVAL_1_4_scratch_run` on the card; the real run `job_0325` (5 epochs, val loss 5.485) and report 39 (2,506 pairs): BLEU base 9.87, scratch 1.17, worse; G3 approved the same day. E-039 found and fixed on the way, `561cb95`, `a7e7593`*)
- [x] Part 2b (and ADR-0028 Addendum D, approved 2026-12-23: NLLB LoRA, the from-scratch model continued, a *Trained here* group), *Fine-tune (LoRA, QLoRA)* (SCREENS v11, approved 2026-12-23): ADR-0014, ADR-0026 and ADR-0028 addenda for the new fields first; then the drawer's one kind, SCR-09's model, lineage, dataset and every setting; continuing an adapter (RUN-1.10.AC4). The seq2seq structure frames go to M16's encoder–decoder template (*2026-12-23: addenda accepted (ADR-0014 C, ADR-0026 A, ADR-0027 B, ADR-0028 C and D); built `5f0378d`, `be960d5`, `78f5e2d`; NLLB's C9 run `job_0336` measured 4,490 MiB (E-040 found and fixed on the way); G3 approved the same day ("approved"), after the method moved to step 1 at the owner's request*)
- [x] `test_UI_1_1_*`: each model type answers in manual and *Auto* mode (AC1) (*2026-12-23: `tests/integration/test_UI_1_1_every_model_type.py`, 8 cells, the two text-to-image ones on the card; with the real models in the acceptance run*)
- [x] NLLB's `translate` job (Addendum A): six directions, Hindi↔Kannada through *Better* and through *Auto*, `gpu_busy` while a job holds the card (*2026-12-11: the job and chat's *Translate* (Fast and Better) built; Hindi→Kannada through *Better* passes on the card; *Auto*'s hand-off, manual *Caption* and SCR-12's screens built (`b1a8e2a` and after) and approved at G3; *Auto*'s Hindi→Kannada cell checked in the acceptance run*) (*2026-12-23, the acceptance run: six directions, Hindi→Kannada through *Auto*, `gpu_busy` naming the job*)
- [x] Part 1b, more languages (ADR-0028 Addendum B, OC-28; asked by the owner 2026-12-12): *Fast* adds Malayalam, Tamil and Telugu with English; *Better* offers NLLB's 202 codes in a searchable menu; detection by script with defaults for shared scripts; SCREENS.md v10 (G1), `SCR-12translate_v2.html` (G2), G3; `test_TRANS_1_1_*` for the new directions and refusals (*Addendum B and OC-28 accepted 2026-12-12, "Approved as proposed"; G1 SCREENS.md v10 and G2 `SCR-12translate_v2.html` approved the same day; built `a495124` and the frontend commit, checked live (Tamil, Telugu, Marathi, Arabic); G3 approved 2026-12-12 ("Approved")*)
- [x] K12's polish items done (*2026-12-23: `7d62b82`, G3 approved the same day; charts load lazily, since pre-bundling does not fit in 400 MB; contrast not scanned on the bundle job screens, M12c's toasts and error banners*)
- [x] Phase-5 acceptance (K11) passed on the live stack (*2026-12-23, README's *Phase-5 acceptance*; every check passed, three of them on a second run after the test itself was corrected*)
- [x] Docs: ARCHITECTURE, DATA_MODEL, API.md, README, CLAUDE.md's table; learning notes (not in git) (*2026-12-23, `e5c24bd` and the acceptance record*)
- [x] The full gate in one run (*2026-12-24, the same steps as `check.ps1 -Gpu` on `cc1cbc1`, the steps without a database side by side: format, lint, types, unit 977, ml 97, frontend 339, integration 352, integration (ml) 15, PyTorch 201, GPU 29; all passed in 2 h 39 min, no sleep; the tests skipped for a missing library in one image run in another*)
- [x] Owner's OK to merge; tag `phase-5` (*2026-12-24, the owner: "Yes, merge and push"; merged into `main` with `--no-ff`, tagged and pushed*)

---

## Phase 6 in detail (M16)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-26** ("I approve the plan(K1-K10) and also about the owner units,you write them fully."): K1 to K10 as below, zero new dependencies, zero downloads. The draft was `docs/drafts/M16-kickoff-plan-v1.md` (not in git). M16 runs on `m16-model-builder`, from `main` 8db4297 |
| Done when | Free-form acyclic multi-input/multi-output builder with 112-entry layer library, reusable blocks, routes with one-click fixes, weighted multi-loss training and read-only PyTorch code view; all ten architecture templates built on the same engine with exact parameter counts matching twelve known models; model inspector reading headers/metadata only for pulled models and `.\inspect\` with *Open in the builder* |
| Requirements | BUILD-2.1 to BUILD-2.9 (P1), BUILD-2.10 (P2), REG-1.9 (P1), REG-1.10 (P2) — all approved 2026-12-23 in SPEC |
| Owner units 👤 | Core 6: `RMSNorm`, `RoPE`, `GroupedQueryAttention`, `SwiGLU`, `AdaLNZero`, `TopKRouter` + `MoEFFN` (with load-balancing loss). Extra 3 from frame C: `WindowAttention`, `LinearAttention`, `ALiBi`. All handed to the agent on 2026-12-26 (recorded in ADR-0012). Stubs, contracts, strict expected-failure tests and fakes still come first |

### Decisions (approved 2026-12-26)

| # | Decision |
|---|---|
| K1 | Add `spec_version: 2` beside v1; leave v1 untouched so existing lineages, saved templates and `structure_hash()` never change (ADR-0017 rule 2). Version 2 adds named inputs and outputs (loss, target, weight, metric), named ports on edges, reusable/inline blocks with repeats and weight sharing, node advanced fields (`init`, `freeze`, `share_weights_with`, `precision`), and optional template metadata. Limits: 500 nodes, 1,000 edges, repeat ≤ 96, block nesting depth ≤ 4 |
| K2 | Wire generic multi-input / multi-output weighted-loss training in `GraphModule` v2 and `train/stage.py` (`cross_entropy`, `mse`, `next_token`, `contrastive`), logging every loss + total to SCR-04 (`BUILD-2.9.AC1`), and expose `image` + `caption` ends on `image_caption` splits (using already-pulled CLIP B/32 tokenizer or train word vocab) so frame A (`image_text_moe`) trains on `coco10k` (`BUILD-2.5.AC1`). Full family loops, custom tokenizers and evaluations stay in M17–M19 |
| K3 | Build all 112 non-`later` library entries in 13 groups (excluding `Conv3d`, `Relative bias`, `S4/Mamba`, `Custom formula`, `Vector quantiser`); include `Window attention`, `Linear attention` and `ALiBi` in M16; keep `Noise schedule` schema/shape-only until M18 (`RUN-1.18`) |
| K4 | Frozen pretrained parts (`sd15_vae`, `clip_b32_text`, `clip_b32_image`) backed by already-allow-listed `sd-1.5` and `clip-vit-b-32-laion2b`, counted apart in `frozen_parameters` (outside the 100 M trainable cap), refused at train time if not pulled locally, never copied into trained checkpoints |
| K5 | New table `model_blocks` for reusable blocks (`BUILD-2.7`); drafts/templates may reference by `block_id` (with *Detach* to inline), and `POST /jobs` and export always snapshot referenced blocks into `spec.blocks` so trained lineages and exported specs stay immutable (`INV-01`) |
| K6 | One-click problem fixes (`BUILD-2.8`) computed statelessly in `POST /model-specs/validate` as typed actions matching mockup frame E, tested to clear each problem (`BUILD-2.8.AC1`) |
| K7 | Port template definitions and formulas from `SCR-08templates_v1.html` into pure Python (`src/stratal/build/arch_templates.py`), returning both v2 `GraphSpec` and structured diagram from one function per template. Wire SCR-09 seq2seq *Edit the structure* (T-H) to the encoder–decoder template, and add `"transformer"` to `labelled_images` families so ViT trains |
| K8 | Model inspector (`REG-1.9`, `REG-1.10`) in pure Python inside `api` with zero new dependencies: safetensors (100 MB header cap), JSON configs (10 MB cap), GGUF v2/v3 with strict caps and large-array skipping, multi-component diffusers support (`sd-1.5`), pickle/symlink/oversize refusal, and read-only `${STRATAL_INSPECT_DIR:-./inspect}:/inspect:ro` Compose mount |
| K9 | Verify live training on existing splits (`coco10k`, `iitb50k`, text splits) and synthetic fixtures in tests; ask before downloading any new dataset if a live labelled-image demo split is wanted |
| K10 | Size XL, five parts on branch `m16-model-builder`: (1) graph engine v2; (2) layer library & owner units; (3) blocks, multi-loss training, code view & free-form UI; (4) architecture templates & UI; (5) model inspector & UI. Each UI part has its own Gate 3 review |

### Spike

- **S-19 — Template sizing, VRAM and host memory (one day, quiet machine, before Part 4).** In `worker-gpu` (with 0.85 VRAM cap). Verify compiled `sum(p.numel())` for all 10 templates and all 12 presets (using `torch.device("meta")` for >100 M presets), and measure VRAM, step time and `peak_anon_mb` at Stratal's defaults (plus frame A's `image_text_moe`). **Stop rule:** any template exceeding 5.1 GB VRAM or `worker-gpu`'s 2,400 MiB RAM cap gets smaller defaults or is marked design-only. Report in `docs/spikes/S-19-template-sizing.md`.

### Architecture to settle first

| ADR | Covers |
|---|---|
| ADR-0029 Free-form builder and template engine | K1 to K7: spec v2 beside v1, `model_blocks`, 112-entry layer library, port inference & fixes, multi-output `GraphModule` & multi-loss training, BUILD-2.4 caps, frozen allow-list parts, template engine, code view. *Accepted 2026-12-26 ("APPROVED !", [ADR-0029](decisions/ADR-0029-free-form-builder-and-templates.md))* |
| ADR-0030 Model inspector | K8: pure-Python safetensors / JSON / GGUF header readers, NFR-8 caps & pickle refusal, multi-component repos, architecture mapping, module-tree fallback, `.\inspect\` mount, *Open in the builder*. *Accepted 2026-12-26 ("APPROVED !", [ADR-0030](decisions/ADR-0030-model-inspector.md))* |

---

## M16 — Free-form model builder, architecture templates, model inspector

**Size** XL · **Branch** `m16-model-builder` (from `main` 8db4297) · **Serves** BUILD-2.1–2.10, REG-1.9, REG-1.10

**Done when**

- [x] ADR-0029 and ADR-0030 accepted by the owner before code that depends on them (*2026-12-26: "APPROVED !"*)
- [x] S-19 reported (`docs/spikes/S-19-template-sizing.md`), stop rules checked (*2026-12-26: all 12 known-model presets match compiled `sum(p.numel())` exactly on meta device; all 10 defaults + frame A train under 1.9 GB VRAM and 1.5 GB anon RAM on RTX 4050*)
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first; then all 9 units implemented (handed to the agent on 2026-12-26) and explained in `docs/learning/` (*2026-12-26: stubs `1b9f9ee`, all 9 units in `src/stratal/build/scratch_v2.py` `c67c160`, explained in `docs/learning/sys-design.md` §5w*)
- [x] `test_BUILD_2_5_*`: v2 multi-input/multi-output DAG with named ports; frame A (`image_text_moe`) compiles, matches `sum(p.numel())` and trains on `coco10k` (AC1); cycles refused naming the closing edge (AC2); v1 specs & `structure_hash()` unchanged (*2026-12-26: `e62ff01` + Part 3, `test_BUILD_2_5_spec_v2.py`, `test_BUILD_2_5_parity.py`, `test_BUILD_2_5_AC1_image_text_moe.py`, `test_BUILD_2_9_multi_loss_training.py` — full frame-A `sum(p.numel())` parity on meta device and end-to-end multi-input/multi-loss training on synthetic `image_caption` splits pass; live `coco10k` GPU measurement runs in S-19*)
- [x] `test_BUILD_2_8_*`: routes and merges with per-port shape checks and one-click fixes; each fix removes the problem at that place (AC1) (*2026-12-26: `e62ff01`, `test_BUILD_2_8_routes_and_fixes.py` and `test_BUILD_2_5_parity.py`*)
- [x] `test_BUILD_2_4_*`: designs > 100 M trainable or exceeding card cap build/save/inspect but are refused before training naming the field (AC1); frozen allow-list parts counted apart (*2026-12-26: `e62ff01` + Part 2, `test_BUILD_2_4_limits.py` and `test_BUILD_2_6_library.py`*)
- [x] `test_BUILD_2_6_*`: all 112 M16 library entries across 13 groups have schema, shape inference, parameter formula and parity tests against PyTorch where one exists (AC1) (*2026-12-26: stubs `1b9f9ee`, 9 owner units `c67c160`, all 112 entries compiled & parity-tested in `worker-gpu` — 129 passed*)
- [x] `test_BUILD_2_7_*`: reusable blocks (`model_blocks` table + migration + API), ×N repeats with own or shared weights, nesting, detach, snapshot-on-train/export; round-trip identity (AC1) and single weight set on shared repeats (AC2) (*2026-12-26: Part 3, migration `5def2ea0eeac`, `blocks_store.py`, `/model-blocks` CRUD, `test_BUILD_2_7_blocks.py`, `test_BUILD_2_7_blocks_parity.py`, `test_BUILD_2_7_blocks_api.py`*)
- [x] `test_BUILD_2_9_*`: per-output loss, target, weight and metric; multi-loss training optimises weighted sum and reports every loss + total on SCR-04 (AC1) (*2026-12-26: Part 3, `train/multi_loss.py`, `train/stage.py`, SCR-04 `Training.tsx`, `test_BUILD_2_9_multi_loss.py`, `test_BUILD_2_9_multi_loss_training.py`, `Training.test.tsx`*)
- [x] `test_BUILD_2_10_*`: read-only generated PyTorch code view and validated JSON spec export/import (never executed, NFR-8); re-imported spec preserves `structure_hash()` (AC1) (*2026-12-26: Part 3, `build/codegen.py`, `POST /model-specs/code` & `/import`, `CodeView.tsx`, `test_BUILD_2_10_codegen_import.py`, `test_BUILD_2_10_code_api.py`*)
- [x] `test_BUILD_2_1_*`: all 10 architecture templates built on v2 graph engine; defaults and all 12 presets match compiled `sum(p.numel())` and published/header counts (AC1) (*2026-12-26: Part 4, `arch_templates.py`, `arch_templates_builders.py`, `test_BUILD_2_1_templates.py`, `test_BUILD_2_1_templates_parity.py` (34 passed in `worker-gpu`), `test_BUILD_2_1_templates_api.py`, `TemplateBuilder.test.tsx`*)
- [x] `test_BUILD_2_2_*`: every template field/toggle editable; cross-field checks tested naming the field (AC1); each toggle changes the compiled model as documented (AC2) (*2026-12-26: Part 4, 15 cross-field cases + toggle suite in `test_BUILD_2_1_templates.py` & `TemplateBuilder.test.tsx`*)
- [x] `test_BUILD_2_3_*`: generated diagram draws repeats ×N, cross-column links, shapes and counts; per-block counts sum to total (AC1) (*2026-12-26: Part 4, `TemplateDiagramView.tsx`, `test_BUILD_2_3_AC1_diagram_block_counts_sum_to_total` across all 10 templates + presets*)
- [x] `test_REG_1_9_*`: pure-Python header-only inspector for pulled models and `.\inspect\`; pickle, symlink escape, oversize and malformed headers refused without reading further (AC1); every pulled model's count matches its headers with tied tensors counted once (AC2) (*2026-12-26: Part 5, `pretrained/inspect.py`, `/pretrained-models/{name}/inspect`, `/inspect-files`, `test_REG_1_9_inspector.py`, `test_REG_1_9_inspect_api.py`, `InspectScreen.test.tsx`*)
- [x] `test_REG_1_10_*`: inspected models mapping to a template open in SCR-08 as from-scratch designs with equal parameter counts (AC1) (*2026-12-26: Part 5, `test_REG_1_10_AC1_qwen3_safetensors_maps_to_decoder_and_matches_builder_count`, `InspectScreen.test.tsx`*)
- [x] `test_REG_1_11_*`: universal tensor-to-diagram generation for any model (including unique/complex multi-branch and heterogeneous architectures) without hardcoded pattern matching, preserving exact parameter totals (AC1) (*2026-12-26: `synthesize_diagram_from_tensors` in `pretrained/inspect.py`, `test_REG_1_11_*` in `test_REG_1_9_inspector.py` & `InspectScreen.test.tsx`*)
- [x] G3 approved for all three UI areas: SCR-08 free-form builder (`SCR-08freeform_v1.html`), SCR-08 templates gallery & builder (`SCR-08templates_v1.html` frames A–D + SCR-09 seq2seq link), and SCR-11 *Inspect* (`SCR-08templates_v1.html` frames E, E2, E3) (*2026-12-26: all three approved by the owner and logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated: `ARCHITECTURE.md`, `DATA_MODEL.md`, `API.md`, `README.md`, `docs/learning/` notes; `tests/meta` updated with phase-6 check (*2026-12-26*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2026-12-26 on `e70a25b`: format, lint, pyright 0 errors, unit + meta 1,054, ml 97, frontend 351, integration 357 (after K7 update to `test_M9_builder.py`), integration (ml) 15, torch 366 (`test_IMG_1_3_img_compare.py` passed on isolated rerun), gpu 29*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag (*2026-12-26, "yes , merge into main"; merged into `main` with `--no-ff`, tagged `phase-6` and pushed*)

---

## Phase 7 in detail (M17)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-26** ("Approved , as for owner units you write it fully"): K1 to K10 as below, zero new dependencies. Draft: `docs/drafts/M17-kickoff-plan-v1.md` (not in git). Runs on `m17-language-lm`, from `main` `1fdf8cf` |
| Done when | Document-grouped `text_corpus` split + train-only subword tokenizer (`DATA-4.9`); Decoder-only LM and MoE training from SCR-08 with mixed precision, cosine warmup, grad accumulation, live perplexity, MoE router-health telemetry and sample completions (`RUN-1.16`, `RUN-1.21`); autoregressive text generation served under the GPU lease in SCR-11 and SCR-12 (`LLM-6.1`); held-out test BPB/PPL evaluation report with side-by-side LM comparison (`EVAL-1.7`) |
| Requirements | DATA-4.9, DATA-4.10, RUN-1.16, RUN-1.21, LLM-6.1, EVAL-1.7 (all P1, phase 7) — approved 2026-12-26 / 2026-12-27 in SPEC |
| Owner units 👤 | `tokenizer_diagnostics` (`DATA-4.9`), `lm_metrics_and_router_health` (`RUN-1.16`, `RUN-1.21`, `EVAL-1.7`), `sample_next_token` & `generate_tokens` (`LLM-6.1`). All three handed to the agent on 2026-12-26 (recorded in ADR-0012). Stubs, contracts, strict expected-failure tests and fakes still come first |

### Decisions (approved 2026-12-26)

| # | Decision |
|---|---|
| K1 | Add all 5 phase-7 requirements (`DATA-4.9`, `RUN-1.16`, `RUN-1.21`, `LLM-6.1`, `EVAL-1.7`) to `SPEC.md` (146 → 151) |
| K2 | Use HuggingFace Rust `tokenizers` (already locked in `uv.lock`, zero new deps) for Byte-level BPE (default) and Unigram, fitted on `train` split only; store `tokenizer.json` as an immutable blob referenced in `stratal.tokenizer` manifest metadata, plus packed sequence blocks |
| K3 | Keep `text_corpus` RAG pipeline (`ingest → clean_text → chunk → index`) untouched; add LM branch from `clean_text`: `clean_text → split (document-grouped) → train_tokenizer` |
| K4 | Wire `train_tokenizer` versions into `build/io.py`, SCR-08's Architecture eligibility gate (recommending Decoder-only LM, with MoE and Free-form eligible), and `train/stage.py` with `bf16` amp, cosine warmup, grad accumulation, grad clip, exact resume, and periodic sample generations on SCR-04 |
| K5 | Expose `aux_loss_weight` (default 0.01) for MoE specs and emit per-step router-health telemetry (`aux_loss`, `expert_entropy`, `max_expert_load`, `dead_experts`, per-expert load histogram) to SCR-04 |
| K6 | Serve autoregressive generation (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_new_tokens`, `seed`, KV-cache) via `POST /models/{id}/generate` in `inference` (GPU lease + CPU fallback ≤ 50 M params), interactive SCR-11 *Try it*, and optional *Trained here* entry in SCR-12 Chat manual mode |
| K7 | Auto-queue one-stage `lm_eval` report job after LM/MoE training completes: test NLL, perplexity, tokenizer-independent bits-per-byte (BPB), tokens/s, peak VRAM, 5 held-out prefix continuations, and side-by-side LM comparison on SCR-11 |
| K8 | Download a small curated prose corpus (WikiText-2 ~4 MB or TinyStories ~25 MB subset — exact URL & size confirmed before download) for Spike S-20 and live verification |
| K9 | Full UI/UX gate before frontend code: G1 (`SCREENS.md` v14) → G2 (hi-fi `M17-language_v1.html`) → G3 per screen |
| K10 | Size L, four parts on `m17-language-lm`: (1) `text_corpus` split + `train_tokenizer` + SCR-03; (2) Spike S-20 + Decoder/MoE training + SCR-04; (3) autoregressive generation + `inference` + SCR-11/SCR-12; (4) `lm_eval` BPB/PPL report + full gate & acceptance |

### Spike

- **S-20 — From-scratch Decoder & MoE sizing on RTX 4050 (before Part 2).** Measure VRAM, `RssAnon`, tokens/s, validation perplexity & BPB for ~16 M Decoder (`bf16` vs `fp32`), ~24 M MoE (4 experts top-2, `aux_loss_weight=0.01` vs `0.0`), and generation memory inside `inference`'s 1,800 MiB cap. Report in `docs/spikes/S-20-language-lm.md`.

### Architecture to settle first

| ADR | Covers |
|---|---|
| ADR-0031 Language modeling from scratch | K2–K7: `text_corpus` LM branch, `train_tokenizer` stage & artifact layout, `bf16` + cosine warmup + grad accum + exact resume, MoE router telemetry, KV-cached generator in `inference` + `POST /models/{id}/generate`, `lm_eval` report & DB migration |

---

## M17 — Language (from scratch)

**Size** L · **Branch** `m17-language-lm` (from `main` `1fdf8cf`) · **Serves** DATA-4.9, RUN-1.16, RUN-1.21, LLM-6.1, EVAL-1.7

**Done when**

- [x] ADR-0031 accepted by the owner before code that depends on it (*2026-12-26, commit `4fc42d1`*)
- [x] G1 (`SCREENS.md` v14) and G2 (`docs/design/screens/M17-language_v1.html`) approved before frontend code (*2026-12-26, logged in `docs/design/APPROVALS.md`*)
- [ ] S-20 reported (`docs/spikes/S-20-language-lm.md`), stop rules checked
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first (`cbf612d`); then all 3 units implemented (`c136585`: `tokenizer_stats.py`, `lm_metrics.py`, `generate.py`)
- [x] `test_DATA_4_9_*`: document-grouped `text_corpus` split with zero leakage; train-only BPE/Unigram tokenizer deterministic (AC1); immutable blob + packed streams; SCR-03 tokenizer view & sample tester (`844d62a`, `a8e901c`)
- [x] `test_DATA_4_10_*`: `text_corpus` ingest auto-detects `.parquet` and `.jsonl` alongside `.md`/`.txt`, inspects schema for a text column, streams rows directly without loading the file in memory, and rejects files with no text column (`missing_text_column`) (*2026-12-27*)
- [x] `test_RUN_1_16_*`: Decoder-only LM training from SCR-08 with `bf16`, cosine warmup, grad accum, exact pause/resume, OOM suggestion, live perplexity & sample completions on SCR-04 (AC1) (`14de52c`, `c125913`)
- [x] `test_RUN_1_21_*`: MoE training with `aux_loss_weight` and live router-health telemetry (`expert_entropy`, `max_expert_load`, `dead_experts`, histogram) keeping all experts active (AC1) (`14de52c`, `c125913`)
- [x] `test_LLM_6_1_*`: autoregressive generation (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, KV-cache) deterministic (AC1), served under GPU lease via `POST /models/{id}/generate`, SCR-11 *Try it* (`f95e83b`)
- [x] `test_EVAL_1_7_*`: held-out `lm_eval` test report with NLL, perplexity, BPB verified against independent formula (AC1), fixed-prefix continuations, and side-by-side LM comparison on SCR-11 (`f95e83b`)
- [x] G3 approved for M17 UI screens (SCR-03 tokenizer, SCR-04 LM/MoE, SCR-11 Try it & LM report, *Start pipeline* LM branch) (*2026-12-27, logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated: `ARCHITECTURE.md`, `DATA_MODEL.md`, `API.md`, `README.md`, `docs/learning/` notes; `tests/meta` updated with phase-7 check (*2026-12-27*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2026-12-27 on `bbfc8ef`: format, lint, pyright 0 errors, unit + meta, ml, frontend 351, integration 357, integration (ml) 15, torch unit (4 parallel shards on container disk, 1m 26s), torch integration 142 (`test_IMG_1_3_img_compare.py` passed on isolated rerun in 92.8s), gpu 29 in 89.9s*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag `phase-7` (*2026-12-27, "merge m17-language-lm into main"; merged into `main` with `--no-ff`, tagged `phase-7` and pushed*)

---

## Phase 8 in detail (M18)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-27** ("Approved, you write the owner units fully"): K1 to K10 as below, zero new dependencies. Draft: `docs/drafts/M18-kickoff-plan-v1.md` (not in git). Runs on `m18-generative`, from `main` `c89ae1c` |
| Done when | GAN, DiT, and UNet generative models built in SCR-08 train from scratch on the RTX 4050 (pixel or pre-encoded frozen SD 1.5 VAE latent space) with live loss/diagnostic charts and fixed-seed sample grids on SCR-04 (`RUN-1.17`, `RUN-1.18`); trained versions sample deterministically via short GPU jobs (`IMG-1.5`, GAN / DDPM / DDIM / Flow Euler & Heun ODE) from SCR-11 and SCR-12; held-out `gen_eval` reports compute CLIP-FID (+ optional Inception-v3 FID), diversity, memorization, and side-by-side comparison (`EVAL-1.8`) |
| Requirements | RUN-1.17, RUN-1.18, IMG-1.5, EVAL-1.8 (all P1, phase 8) — approved 2026-12-27 in SPEC |
| Owner units 👤 | `gan_losses` (`RUN-1.17`), `diffusion_schedule_and_samplers` (`RUN-1.18`, `IMG-1.5`), `frechet_distance_and_gen_metrics` (`EVAL-1.8`). All three handed to the agent on 2026-12-27 (recorded in ADR-0012). Stubs, contracts, strict expected-failure tests and fakes still come first |

### Decisions (approved 2026-12-27)

| # | Decision |
|---|---|
| K1 | Add all 4 phase-8 requirements (`RUN-1.17`, `RUN-1.18`, `IMG-1.5`, `EVAL-1.8`) to `SPEC.md` (152 → 156) |
| K2 | Split compiled `gan` v2 graph into `G` and `D` at `g_tanh`; separate Adam optimizers, real `spectral_norm`, `non-saturating` / `hinge` / `wgan-gp` (refusing `wgan-gp` + `dnorm="batch"`), `dsteps`, optional `G` EMA |
| K3 | Train on existing `image_caption` (`coco10k`, `coco1k`) and `labelled_images` splits; add memoized `gen_encode` stage using pulled frozen `sd-1.5` VAE and `clip-vit-b-32-laion2b` so encoders never co-reside with DiT/UNet during training |
| K4 | Support `epsilon`, `v`, and `flow` (Rectified Flow / Flow Matching) on both DiT and UNet (keeping M16 defaults intact), with `bf16` autocast, `cfg_drop_prob=0.1`, optional gradient checkpointing, and EMA weights (`ema.safetensors`) |
| K5 | Serve `IMG-1.5` via short GPU job (`sample_gen`) through `POST /models/{id}/sample`, reusing `generations` table (nullable `model_version_id`, `sampler`, `class_label`) so process exit frees VRAM and `inference` stays at `1,800 MiB` |
| K6 | Reuse M14's `jobs/<id>/samples/step-<step:07d>/` & `GET /jobs/{id}/samples` for live fixed-seed sample grids + step slider on SCR-04, alongside GAN (`loss_g`, `loss_d`, `d_real`, `d_fake`, `gp`) and Diffusion/Flow (`loss`, `val_loss`, timestep-quartile MSE) charts |
| K7 | Add SCR-11 *Try it (Sample)* panel and SCR-12 *Generate* → *Trained here (scratch)* selector group alongside SD 1.5 + LoRAs |
| K8 | Auto-queued / on-demand `gen_eval` report (`eval_reports.kind = 'gen_eval'`): CLIP-FID (zero download), diversity, memorization, CLIP prompt score, real-vs-generated grid + comparison; optional safetensors Inception-v3 FID (~95 MB, exact hash confirmed before download) |
| K9 | Zero new Python or npm dependencies; container memory limits (`NFR-2`) unchanged |
| K10 | Full UI/UX gate (G1 `SCREENS.md` v16 → G2 `M18-generative_v1.html` → G3) and 4-part delivery on `m18-generative` |

### Spike

- **S-21 — Generative VRAM, throughput, and convergence on RTX 4050 (before Part 2).** Measure VRAM, `RssAnon`, ms/step, and convergence on `coco1k` for GAN (`non-saturating`, `hinge`+spectral, `wgan-gp`), `gen_encode` cache, DiT (`bf16`, `epsilon` vs `flow`), UNet (`bf16`, text-conditioned, with/without grad checkpointing), and pixel-space sanity check. Report in `docs/spikes/S-21-generative.md`.

### Architecture to settle first

| ADR | Covers |
|---|---|
| ADR-0032 Generative training, diffusion/flow-matching sampling, and generative evaluation | K2–K8: GAN `G`/`D` split & losses; `gen_encode` cache; DiT/UNet `epsilon`/`v`/`flow` training, CFG & EMA; `sample_gen` short GPU job & `generations` migration; `gen_eval` report & optional Inception-v3 catalog entry |

---

## M18 — Generative (GAN, DiT, UNet)

**Size** L · **Branch** `m18-generative` (from `main` `c89ae1c`) · **Serves** RUN-1.17, RUN-1.18, IMG-1.5, EVAL-1.8

**Done when**

- [x] ADR-0032 accepted by the owner before code that depends on it (*2026-12-27*)
- [x] G1 (`SCREENS.md` v16) and G2 (`docs/design/screens/M18-generative_v1.html`) approved before frontend code (*2026-12-27, logged in `docs/design/APPROVALS.md`*)
- [x] S-21 reported (`docs/spikes/S-21-generative.md`), stop rules checked (*2026-12-27: all 5 benchmarks passed well below 4.6 GB VRAM and 2,400 MiB RAM — GAN 322 MiB @ bs=64, gen_encode VAE 1,252 MiB @ 16.1 img/s, DiT bf16 1,910 MiB @ bs=16, UNet bf16 1,726 MiB @ bs=16, pixel DiT 316 MiB @ bs=32*)
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first (`87007c8`); then all 3 units implemented (`1f73000`: `gan_losses.py`, `diffusion.py`, `gen_metrics.py`) and explained in `docs/learning/`
- [x] `test_RUN_1_17_*`: GAN training (`non-saturating`, `hinge`, `wgan-gp`), spectral norm, EMA, fixed-noise sample grids on SCR-04, exact pause/resume (AC1) (`46504ed`, `902514a`)
- [x] `test_RUN_1_18_*`: DiT & UNet training (`epsilon`, `v`, `flow`), `gen_encode` latent/text cache & pixel mode, CFG dropout, EMA, decoded sample grids on SCR-04, exact pause/resume (AC1) (`586f385`, `46504ed`, `902514a`)
- [x] `test_IMG_1_5_*`: deterministic GAN/DDPM/DDIM/Euler/Heun sampling via `sample_gen` & `POST /models/{id}/sample` (AC1), VRAM returns to baseline, `409 weights_deleted`, SCR-11 *Try it* (`17ac7bf`, `902514a`)
- [x] `test_EVAL_1_8_*`: Fréchet Distance parity on synthetic Gaussians (AC1), `gen_eval` report (CLIP-FID + optional Inception-v3 FID, diversity, memorization, real-vs-generated grid) and side-by-side comparison on SCR-11 (`17ac7bf`, `902514a`)
- [x] G3 approved for M18 UI screens (SCR-04 generative view, SCR-11 *Try it* & `gen_eval`) (*2026-12-27, logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated: `SPEC.md`, `MILESTONES.md`, `ADR-0012`, `ADR-0032`, `SCREENS.md`, `APPROVALS.md`, `S-21-generative.md`, `docs/learning/` notes; `tests/meta` updated with phase-8 check (*2026-12-27*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2026-12-27 on `8a765e1`: format 719, lint 0, pyright 0, unit+meta 1,068 passed, ml 97 passed, frontend 353 passed + build, integration 357 passed, integration-ml 15 passed, torch-unit 238 passed in 1m 33s, torch-integration 141 passed + `test_IMG_1_3_a_lora_run_reports_before_and_after` passed on isolated re-run after pre-existing `ds_57bc43a67fc3` `data_dir` collision, gpu 29 passed*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag `phase-8` (*2026-12-27; live smoke-test fixes `747da66..0e03ade` verified on RTX 4050 and images rebuilt*)

---

## Phase 9 in detail (M19)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-28** ("Approved ,go ahead"): K1 to K10, Option A COCO 2017 annotations download (~241 MB), zero new dependencies. Draft: `docs/drafts/M19-kickoff-plan-v1.md` (not in git). Runs on `m19-dense-multimodal`, from `main` `b5c206f` |
| Done when | `boxes_masks` datasets ingest, clean, preprocess (nearest-neighbor masks), and leakage-safely split with SCR-03 box/mask overlays (`DATA-5.7`); FCOS (P3–P5 shared head), CenterNet (P3), and semantic segmentation models built in SCR-08 train on RTX 4050 with live box/mask overlay grids on SCR-04 (`RUN-1.19`); CLIP-style dual encoders (EOS pooling, clamped temperature, full val-split Recall@k) and cross-attention captioners (persisted tokenizer, autoregressive previews) train on `image_caption` splits (`RUN-1.20`); held-out `dense_eval` (`mAP`/`mIoU`) and `multimodal_eval` (`Recall@k`/`BLEU`/`CIDEr-D`/`CLIP`) reports + interactive SCR-11 *Try it* serve all four tasks (`EVAL-1.9`) |
| Requirements | DATA-5.7, RUN-1.19, RUN-1.20, EVAL-1.9 (all P1, phase 9) — approved 2026-12-28 in SPEC |
| Owner units 👤 | `dense_losses_and_decode` (`RUN-1.19`), `dense_metrics` (`EVAL-1.9`), `multimodal_losses_and_metrics` (`RUN-1.20`, `EVAL-1.9`). All three handed to the agent on 2026-12-28 ("as for owner units you write em fully", recorded in ADR-0012). Stubs, contracts, strict expected-failure tests and fakes still come first |

### Decisions (approved 2026-12-28)

| # | Decision |
|---|---|
| K1 | Add all 4 phase-9 requirements (`DATA-5.7`, `RUN-1.19`, `RUN-1.20`, `EVAL-1.9`) to `SPEC.md` (156 → 160) |
| K2 | Append 4 nullable columns to `manifest.py` (`annotations`, `num_boxes`, `mask_sha256`, `derived_mask_sha256`), keeping existing version IDs untouched; support COCO JSON and YOLO `.txt` + optional PNG/polygon masks; `ingest → clean → preprocess → split`; wire both mask blob columns into `purge` GC scanning (`INV-02`) |
| K3 | Preserve M16 `detect` `GraphSpecV2` & exact parameter counts; share FCOS towers/heads across `(P3, P4, P5)` (Sigmoid Focal + GIoU + BCE centerness + pure-PyTorch NMS); CenterNet on `P3` (penalty-reduced Gaussian Focal + masked L1 + peak decode); unlock `detect` for `boxes_masks` in `template_fits_dataset` & `build/io.py` |
| K4 | Semantic segmentation (`detect` `task="segment"`, `classes + 1` channels with `0 = background`) trained with `ce_weight * CE + dice_weight * SoftDice`; requires `stratal.has_masks == "true"` |
| K5 | Train CLIP dual & captioner on existing `image_caption` splits (`coco10k`, `coco1k`): EOS-indexed text pooling, clamped `logit_scale <= ln(100)`, full val-split `Recall@k`, autoregressive caption decoding, and persisted `vocab.json` / tokenizer metadata in checkpoints & registry (`NFR-7`) |
| K6 | Reuse M14/M18 `GET /jobs/{id}/samples` strip for fixed-val SCR-04 previews (box overlays, mask triptychs, top-3 retrieval cards, caption pairs) alongside dense & multimodal live metric charts |
| K7 | Serve all 4 tasks via `inference` (GPU lease + CPU fallback ≤ 50 M params) for interactive SCR-11 *Try it* (detection conf/NMS sliders, segmentation mask opacity, CLIP text→image search & zero-shot labels, captioner decoding) |
| K8 | Alembic migration widening `eval_reports.kind` (`'dense_eval'`, `'multimodal_eval'`); pure-NumPy COCO `mAP`, `mIoU`, full test `Recall@k`, `BLEU`, in-house `CIDEr-D`, `CLIP` score, visual galleries, and side-by-side comparison on SCR-11 |
| K9 | Zero new Python or npm dependencies; container memory limits (`NFR-2`) unchanged; Option A COCO 2017 annotations (~241 MB) joined locally to existing `sources/coco1k` & `sources/coco10k` |
| K10 | Full UI/UX gate (G1 `SCREENS.md` v17 → G2 `M19-dense-multimodal_v1.html` → G3) and 4-part delivery on `m19-dense-multimodal` |

### Spike

- **S-22 — Dense prediction & multimodal VRAM, step time, and convergence on RTX 4050 (before Part 2).** Measure VRAM, `RssAnon`, ms/step, and convergence on `coco1k-boxes` and `coco1k` for FCOS (`256`/`512`), CenterNet (`256`/`512`), Segmentation (`256`/`512`), CLIP dual (`64`/`128`, bs `64`/`128`), and Captioner (`64`/`128`, bs `32`/`64`). Report in `docs/spikes/S-22-dense-multimodal.md`.

### Architecture to settle first

| ADR | Covers |
|---|---|
| ADR-0033 Dense prediction and multimodal training, serving, and evaluation | K2–K8: `boxes_masks` schema/pipeline/purge; FCOS/CenterNet/Segmentation runtime & losses; CLIP EOS pooling + temperature clamp + persisted tokenizer + captioner decoding; `inference` serving; `dense_eval` & `multimodal_eval` reports & DB migration |

---

## M19 — Dense prediction & multimodal

**Size** L · **Branch** `m19-dense-multimodal` (from `main` `b5c206f`) · **Serves** DATA-5.7, RUN-1.19, RUN-1.20, EVAL-1.9

**Done when**

- [x] ADR-0033 accepted by the owner before code that depends on it (*2026-12-28*)
- [x] G1 (`SCREENS.md` v17) and G2 (`docs/design/screens/M19-dense-multimodal_v1.html`) approved before frontend code (*2026-12-28, logged in `docs/design/APPROVALS.md`*)
- [x] S-22 reported (`docs/spikes/S-22-dense-multimodal.md`), stop rules checked (*2026-12-29: all 12 bf16 configs passed well below 4.6 GB VRAM and 2,100 MiB RAM — FCOS 512 bs=8 1,140 MiB, CenterNet 512 bs=4 548 MiB, Segment 512 bs=4 3,014 MiB, CLIP dual 128 bs=64 730 MiB, Captioner 128 bs=32 872 MiB; pre-NMS top-K cap added to `decode_fcos`*)
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first (`fe651b5`); then all 3 units implemented (`d4f9121`: `dense_losses.py`, `dense_metrics.py`, `multimodal_metrics.py`) and explained in `docs/learning/`
- [x] `test_DATA_5_7_*`: COCO JSON & YOLO `.txt` + polygon/PNG mask ingest, validation rejections (`invalid_box`, `unknown_class`, `missing_mask`, `mask_size_mismatch`), nearest-neighbor mask `preprocess`, leakage-safe class-stratified `split`, purge GC guard, and SCR-03 overlays (AC1) (`fe651b5`, `4cc5746`, frontend Vitest)
- [x] `test_RUN_1_19_*`: FCOS (P3–P5 shared head), CenterNet (P3), and semantic segmentation (`CE + Dice`) training within NFR-1/NFR-2, live SCR-04 overlay grids, exact pause/resume (AC1) (`d4f9121`, `7b57a12`, frontend Vitest)
- [x] `test_RUN_1_20_*`: CLIP dual encoder (EOS pooling, clamped temperature, full val-split Recall@k) and image captioner (persisted tokenizer, autoregressive previews) training within NFR-1/NFR-2, live SCR-04 previews, exact pause/resume (AC1) (`d4f9121`, `7b57a12`, frontend Vitest)
- [x] `test_EVAL_1_9_*`: reference parity for `mAP`, `mIoU`, and `Recall@k` (AC1); `dense_eval` & `multimodal_eval` reports (`BLEU`, `CIDEr-D`, `CLIP`), interactive SCR-11 *Try it* & comparison (`d4f9121`, `4cc5746`, frontend Vitest)
- [x] G3 approved for M19 UI screens (SCR-02/SCR-03 overlays, SCR-04 dense & multimodal views, SCR-11 *Try it* & reports) (*2026-12-29, `docs/design/g3/M19.md`, logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated: `SPEC.md`, `MILESTONES.md`, `ARCHITECTURE.md`, `DATA_MODEL.md`, `API.md`, `ADR-0012`, `ADR-0033`, `SCREENS.md`, `APPROVALS.md`, `docs/learning/` notes; `tests/meta` updated with phase-9 check (*2026-12-29*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2026-12-29 on `5a7a685`: format 745, lint 0, pyright 0, unit+meta 1,072 passed, ml 97 passed, frontend 360 passed + no-raw-hex + build, integration 357 passed, integration-ml 15 passed, torch-unit 260 passed across 4 shards, torch-integration 141 passed + `test_IMG_1_3_a_lora_run_reports_before_and_after` passed in 94 s on isolated re-run after pre-existing `ds_57bc43a67fc3` `data_dir` collision, gpu 29 passed in 90 s*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag `phase-9` (*2026-12-29*)

---

## M19b — Hybrid text/knowledge + image–caption VLM (Phase 9 extension)

**Size** S–M · **Branch** `m19b-hybrid-multimodal` (from `main` `e9752fd`) · **Serves** RUN-1.22, EVAL-1.10  
**Kickoff plan** `docs/drafts/M19b-hybrid-multimodal-plan-v1.md` (approved 2026-12-29; owner units `hybrid_vlm_core` and `hybrid_eval_metrics` handed to the agent, recorded in ADR-0012).

**Done when**

- [x] ADR-0033 Addendum A accepted by the owner before code that depends on it (*2026-12-29*)
- [x] G1 (`SCREENS.md` v18) and G2 (`docs/design/screens/M19b-hybrid-vlm_v1.html`) approved before frontend code (*2026-12-29, logged in `docs/design/APPROVALS.md`; `"Hybrid VLM (Text + Image)"` template preset added at owner request*)
- [x] S-23 reported (`docs/spikes/S-23-hybrid-vlm.md`), stop rules checked (*2026-12-29: all 3 configs passed well below 4.8 GB VRAM and 2,100 MiB RAM — Mode A scratch 912 MiB VRAM / 1,068 MiB RAM @ 45 ms/step; Mode B2 cached CLIP + 4-bit Qwen3 LoRA 2,390 MiB VRAM / 1,091 MiB RAM @ 237 ms/step; Mode B1 live CLIP + 4-bit Qwen3 LoRA 2,508 MiB VRAM / 1,326 MiB RAM @ 288 ms/step*)
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first (`3c761dd`); then both units (`hybrid_vlm_core.py`, `hybrid_metrics.py`) implemented (`2750677`) and explained in `docs/learning/`
- [x] `test_RUN_1_22_*`: hybrid VLM training on primary `image_caption` + secondary `text_corpus`/`instruction_pairs` (`text_mix_ratio`), dual `val_text_bpb` + `val_vision_loss` forgetting guard, exact pause/resume (AC1), persisted tokenizer (`NFR-7`) (`2750677`, `6c868c2`, frontend Vitest `6f9b270`)
- [x] `test_EVAL_1_10_*`: held-out `hybrid_eval` report (text BPB retention + forgetting status + vision BLEU/CIDEr-D/CLIP + gallery) and unified SCR-11 *Try it* (text-only, image-only, image+text, deterministic `NFR-4`, `409 weights_deleted`) (`2750677`, `6c868c2`, frontend Vitest `6f9b270`)
- [x] G3 approved for M19b UI screens (SCR-09 dual-split setup, SCR-04 dual-modality telemetry, SCR-11 unified *Try it* & `hybrid_eval`) (*2026-12-29, `docs/design/g3/M19b.md`, logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated (`SPEC.md`, `MILESTONES.md`, `ARCHITECTURE.md`, `DATA_MODEL.md`, `API.md`, `ADR-0033` Addendum A *As built*, `docs/learning/`); `tests/meta` updated for 162 requirements & Phase 9b (*2026-12-29*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2026-12-30 on `m19b-gate-speedup`, **59 m 21 s** after gate sharding, down from 2 h 26 m: format 762, lint 0, pyright 0, unit+meta 1,074 passed in 65 s, ml 97 passed in 42 s, frontend 362 passed + no-raw-hex + build in 197 s, integration 358 passed across 4 shards in 9.0 min including E-045 guard, integration-ml 15 passed across 2 shards + torch-unit 265 passed across 4 shards in 3.2 min combined, torch-integration 142 passed across 3 containers — 54 GPU + 44 CPU + 44 CPU — in 42.1 min with 0 OOMs and 0 failures, gpu 29 passed in 1.7 min; total 2,342 passed*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag `phase-9b` (*2026-12-30*)

---

## Phase 10 in detail (M20)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-30** ("Approved, you write owner units"): K1 to K10 as below, `distilbert/distilbert-base-uncased` (~268 MB) + `google/vit-base-patch16-224` (~346 MB) approved for download after `models propose`, zero new Python or npm dependencies. Draft: `docs/drafts/M20-kickoff-plan-v1.md` (untracked). Runs on `m20-adapters-and-external-models`, from `main` `00f28be` |
| Done when | External Hugging Face models can be proposed via Hub-metadata-only review (`REG-1.6`); allow-listed pretrained transformers across `llm_base`, `translator`/`seq2seq_base`, `encoder_base`, and `vision_base` fine-tune with LoRA/QLoRA within NFR-1 (`RUN-1.12`); builder models `> 1 M` parameters offer opt-in LoRA (`RUN-1.13`); compatible classical ML models continue via `warm_start`/`partial_fit` while unsupported ones re-fit with an explicit note (`ML-1.6`); encoder, vision, seq2seq, and builder adapters serve via `/predict` (`REG-1.7`); and every adapter run produces a base-vs-adapter `adapter_eval` report on the same held-out test split rendered on SCR-11 (`EVAL-1.5`) |
| Requirements | RUN-1.12 (P1), RUN-1.13 (P2), ML-1.6 (P2), REG-1.6 (P1), REG-1.7 (P1), EVAL-1.5 (P1), plus REG-1.3 (amended) — phase 10, approved 2026-12-30 in SPEC (`162 → 168`) |
| Owner units 👤 | `adapter_memory_estimate` (`RUN-1.12.AC2`, `REG-1.6`), `adapter_train_and_head` (`RUN-1.12`, `RUN-1.13`), `adapter_compare_metrics` (`EVAL-1.5`). All three handed to the agent on 2026-12-30 (recorded in ADR-0012). Stubs, contracts, strict expected-failure tests and fakes still come first |

### Decisions (approved 2026-12-30)

| # | Decision |
|---|---|
| K1 | Add `RUN-1.12`, `RUN-1.13`, `ML-1.6`, `REG-1.6`, `REG-1.7`, `EVAL-1.5` as Phase 10 and amend `REG-1.3` in `SPEC.md` (`162 → 168`); widen `test_NFR_9_traceability.py` regex to `(?P<phase>\d+)` and add phase-10 check |
| K2 | Add `encoder_base`, `vision_base`, and `seq2seq_base` to `catalog.Role` and `status.py` (`USES`, `STOPS`, `ROLE_STAGES` — E-034 guard); pure-Python family table `pretrained/families.py` covering Decoder LLMs, Seq2Seq, Text Encoders, and Vision Encoders |
| K3 | Dual external-model onboarding (`REG-1.6`): **(a) Hub metadata-only `models propose`** (never downloads weights pre-approval) AND **(b) Local PC import** via both a host drop folder (`.\local-models\` → `/local-models:ro`, plus `.\inspect\`) and a browser folder/file picker (preflight check + streamed 1 MiB chunk upload). Pure-Python `inspect.py` safetensors/GGUF + pickle-magic validation, `auto_map`/remote-code refusal, auto-detection of family/role/licence/targets/VRAM, stored in `/data/models/` + PostgreSQL `external_models` table (mirrored to `/data/models/external-registry.json`) so approved models are immediately ready for fine-tuning, inferencing, and serving with zero image rebuilds (`NFR-7`, `NFR-8`) |
| K4 | Widen `qlora` (`QloraConfig.base` + dynamic `config.json` VRAM estimator) and `seq2seq` (`t5`/`bart`); add unified `adapter` stage (`adapter_stage.py`, `AdapterConfig`, `TrainRequest.adapter`) for `encoder_base` (`labelled_text` / tabular text column) and `vision_base` (`labelled_images`) with PEFT `modules_to_save` heads, exact pause/resume, thermal safety (E-039), `init_from` continuation, and pre-run NFR-1 refusal |
| K5 | Opt-in builder LoRA (`TrainConfig.lora`) for `GraphSpec` v1/v2 `init_from` parents `> 1 M` params, storing `weights_kind="adapter"` + `base_model="version:<mv_id>"` (zero breaking table migration, `REG-2.8b` parent guard active) and checking frozen base tensor invariance (`AC2`) |
| K6 | Classical continuation (`ClassicalConfig.init_from`) reusing parent's fitted `ColumnTransformer`: `warm_start` on `random_forest`, `gradient_boosting` (`HistGradientBoosting`), and compatible `logistic_regression`; `partial_fit` on `naive_bayes` (`ChunkedGaussianNB`); explicit re-fit fallback with event & metadata for unsupported estimators |
| K7 | Family-aware `/predict` routing (`REG-1.7`): `encoder_base`, `vision_base`, builder LoRA, and small seq2seq served in `inference` under GPU lease + CPU fallback + verified unload; heavy seq2seq (`nllb-200-distilled-600m`) runs as a short GPU job; `llm_base` stays `422 adapter_not_servable` |
| K8 | Alembic migration widening `eval_reports.kind` with `'adapter_eval'`; base-vs-adapter evaluation on identical test split rows with paired delta, 95 % bootstrap CI, and better/same/worse counts rendered on SCR-11 (`EVAL-1.5`) |
| K9 | Zero new Python or npm dependencies; container memory limits (`NFR-2`) unchanged; approved test downloads `distilbert/distilbert-base-uncased` (~268 MB) + `google/vit-base-patch16-224` (~346 MB) |
| K10 | Full UI/UX gate (G1 `SCREENS.md` v19 → G2 `M20-adapters-external_v1.html` → G3) and 4-part delivery on `m20-adapters-and-external-models` |

### Spike

- **S-24 — Encoder, vision, and builder LoRA sizing & convergence on RTX 4050 (before Part 2).** Measure VRAM (`< 5.0 GB`), `RssAnon` (`< 2,100 MiB`), ms/step, adapter MB, convergence, and `inference` (`< 1,800 MiB`) load/unload for `distilbert-base-uncased`, `vit-base-patch16-224`, builder LoRA (`> 1 M`), and generalized QLoRA estimator calibration. Report in `docs/spikes/S-24-adapters.md`.

### Architecture to settle first

| ADR / Addendum | Covers |
|---|---|
| ADR-0034 Adapters across pretrained model families, external model proposals, builder LoRA, and classical continuation | K2–K8: family registry & roles; `models propose` Hub metadata & security checks; unified `adapter` stage & `modules_to_save`; builder LoRA; classical continuation; `adapter_eval` report & DB migration |
| ADR-0014 Addendum D | Widening `QloraConfig.base` + dynamic `config.json` VRAM estimator; `TrainConfig.lora` |
| ADR-0015 Addendum C | Builder-model adapters (`base_model="version:<mv_id>"`) & `REG-2.8b` parent guard; `adapter_eval` in-use guard |
| ADR-0016 Addendum A | Serving encoder, vision, seq2seq, and builder adapters via `/predict` in `inference` + short-GPU-job fallback |

---

## M20 — Adapters for every pretrained model type & external models

**Size** L · **Branch** `m20-adapters-and-external-models` (from `main` `00f28be`) · **Serves** RUN-1.12, RUN-1.13, ML-1.6, REG-1.6, REG-1.7, EVAL-1.5, REG-1.3 (amended)

**Done when**

- [x] ADR-0034 (+ ADR-0014 D, ADR-0015 C, ADR-0016 A) accepted by the owner before code that depends on them (*2026-12-30*)
- [x] G1 (`SCREENS.md` v19) and G2 (`docs/design/screens/M20-adapters-external_v1.html`) approved before frontend code (*2026-12-30, logged in `docs/design/APPROVALS.md`*)
- [x] S-24 reported (`docs/spikes/S-24-adapters.md`), stop rules checked (*2026-12-30: all 5 configs passed well below 4.6 GB VRAM and 2,100 MiB RAM — distilbert r=8 bs=16 624 MiB / 1,195 MiB RAM, r=16 bs=32 1,012 MiB; vit-base r=8 bs=16 1,426 MiB / 1,493 MiB RAM, r=16 bs=32 2,552 MiB; builder-lora 4.21M 134 MiB; all returned to 0.0 MiB post-unload with base_unchanged=True; caught transformers 5.x ViT q_proj/k_proj/v_proj/o_proj target names and calibrated memory_estimate.py*)
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first (`95b6528`); then all 3 units implemented (`576f6df`: `memory_estimate.py`, `adapter_core.py`, `adapter_eval.py`) and explained in `docs/learning/`
- [x] `test_REG_1_6_*`: external model onboarding (Hub `models propose` + local PC drop-folder & browser-upload import) validates safetensors/GGUF headers & rejects pickle/renamed-pickle, `auto_map`/remote code, symlink escapes, unsupported `model_type`, gated repos, and > NFR-1 estimates (AC1); approved local & Hub models register in `external_models` + `/data/models/` and are immediately ready for fine-tuning and serving without rebuild; `USES`/`STOPS`/`ROLE_STAGES` E-034 guards pass (*`19623d1`, `bbe6094`: `test_REG_1_6_external_models.py`, `test_REG_1_6_external_api.py`, `M20.test.tsx`*)
- [x] `test_RUN_1_12_*`: pretrained adapter training across `encoder_base`, `vision_base`, widened `llm_base`, and `seq2seq_base` within NFR-1/NFR-2; `modules_to_save` heads; held-out metric beats base (AC1); > 5.1 GB VRAM refused pre-run with smaller-setting suggestions (AC2); exact pause/resume and `init_from` continuation (*`bc86401`, `bbe6094`: `test_RUN_1_12_adapter_config.py`, `test_RUN_1_12_adapter_stage.py`, `M20.test.tsx`*)
- [x] `test_RUN_1_13_*`: opt-in builder LoRA (`> 1 M` params, refused `≤ 1 M`), stores adapter delta only (`weights_kind='adapter'`, AC1), frozen base weights unchanged (AC2), `REG-2.8b` parent protection active (*`8918ac0`, `bbe6094`: `test_RUN_1_13_builder_lora.py`, `M20.test.tsx`*)
- [x] `test_ML_1_6_*`: classical continuation (`warm_start` on `random_forest`/`gradient_boosting`/`logistic_regression`, `partial_fit` on `naive_bayes`) preserves prior state and fitted preprocessor; unsupported estimators re-fit with explicit `continuation_mode='refit'` event and metadata (AC1) (*`8918ac0`, `bbe6094`: `test_ML_1_6_classical_continuation.py`, `test_ML_1_6_continuation_stage.py`, `M20.test.tsx`*)
- [x] `test_REG_1_7_*`: `/predict` serves encoder, vision, seq2seq (in `inference` or short GPU job), and builder-LoRA adapters; verified GPU unload to baseline (`RUN-1.4`); `409 weights_deleted`; `llm_base` stays `422 adapter_not_servable` (AC1) (*`5172252`, `bbe6094`: `test_REG_1_7_adapter_serving.py`, `M20.test.tsx`*)
- [x] `test_EVAL_1_5_*`: `adapter_eval` migration & report persists base vs adapter metrics, paired delta, 95 % bootstrap CI verified against reference implementation (AC1), better/same/worse counts, rendered on SCR-11 (*`576f6df`, `bc86401`, `8918ac0`, `bbe6094`: `test_M20_owner_units.py`, `test_RUN_1_12_adapter_stage.py`, `test_RUN_1_13_builder_lora.py`, `M20.test.tsx`*)
- [x] G3 approved for M20 UI screens (SCR-11 *Add external model…*, remote HF inspector, `adapter_eval` card & adapter *Try it*; SCR-09 adapter/builder-LoRA/warm-start setup; SCR-04 adapter telemetry) (*2026-12-30, `docs/design/g3/M20.md`, logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated (`SPEC.md`, `MILESTONES.md`, `ARCHITECTURE.md`, `DATA_MODEL.md`, `API.md`, `ADR-0012`, `ADR-0034` + addenda, `SCREENS.md`, `APPROVALS.md`, `docs/learning/`); `tests/meta` updated for 168 requirements & Phase 10 (*2026-12-30*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2026-12-30: format 789, lint 0, pyright 0, unit+meta 1,097 passed, ml 97 passed, frontend 368 passed + no-raw-hex + build, integration 360 passed across 4 shards, integration-ml 16 passed across 2 shards, torch-unit 267 passed across 4 shards, torch-integration 145 passed across 3 containers — 54 GPU + 45 CPU + 45 CPU + `test_M12_llm_holder.py` 8/8 after fixing cross-DB `pg_locks` filter `a.datname = current_database()` in `gpu_lease.py` — and gpu 29 passed in 88 s; total 2,379 passed*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag `phase-10` (*2026-12-30, "yes"*)

---

## Phase 11 in detail (M21)

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-31** ("Approved,you write owner units"): K1 to K10 as below, 0 MB downloads, zero new Python or npm dependencies. Draft: `docs/drafts/M21-kickoff-plan-v1.md` (untracked). Runs on `m21-remote-compute`, from `main` `13b6c61` |
| Done when | Reusable SHA-256-verified Data Packs & Weights Packs export cleanly (`DATA-1.6`); any supported PyTorch training/fine-tuning job (builder full/LoRA, `encoder_base`, `vision_base`, `seq2seq_base`/`translator`, `llm_base` QLoRA, and existing `image_lora`) exports as a self-contained Kaggle/Colab bundle with byte-identical local stage code, `--resume` checkpointing, generated Colab notebook, and pre-export remote-GPU VRAM cap check (`RUN-1.14`); remote test-split evaluation recomputes metrics locally, spot-checks a seeded sample locally where the model fits, and persists reports marked `"computed_remotely": true` (`EVAL-1.6`); remote batch inference imports predictions back as a linked immutable dataset version (`RUN-1.15`); and small or multi-GB results import safely via streamed HTTP upload (`<= 200 MB`), cap-free `.\imports\` drop folder, or unlimited in-place folder import under `.\remote\<id>\` with per-family 8-step `NFR-8` checks (`REG-1.8`) |
| Requirements | RUN-1.14 (P1), RUN-1.15 (P2), EVAL-1.6 (P1), REG-1.8 (P1), DATA-1.6 (P2), plus amendments to IMG-1.4, §5 Out of Scope, and NFR-7 — phase 11, approved 2026-12-31 in SPEC (`168 → 173`) |
| Owner units 👤 | `pack_manifest_and_verify` (`DATA-1.6`), `remote_vram_profiles` (`RUN-1.14.AC2`), `remote_spot_check` (`EVAL-1.6`, `RUN-1.15`). All three handed to the agent on 2026-12-31 (recorded in ADR-0012). Stubs, contracts, strict expected-failure tests and fakes still come first |

### Decisions (approved 2026-12-31)

| # | Decision |
|---|---|
| K1 | Add `RUN-1.14`, `RUN-1.15`, `EVAL-1.6`, `REG-1.8`, `DATA-1.6` as Phase 11 and amend `IMG-1.4`, §5 Out of Scope, and `NFR-7` in `SPEC.md` (`168 → 173`); update `test_NFR_9_traceability.py` |
| K2 | Keep `format: 1` for M14 `image_lora`; introduce `format: 2` (`kind ∈ {train, eval, infer}`, 6 families: `image_lora`, `builder`, `encoder_adapter`, `vision_adapter`, `seq2seq_adapter`, `qlora`); one Alembic migration widening `remote_runs` and adding `data_packs`; classical ML stays local on CPU |
| K3 | Inline small data (`<= 250 MB`) and starting weights (`<= 500 MB`) by default; export reusable SHA-256-verified Data Packs & Weights Packs (`DATA-1.6`) for larger datasets, full weights, and M20 local-only `external_models`; Hub bases stay unbundled and download directly at pinned revisions on the remote GPU |
| K4 | Pure-Python remote GPU target profiles (`t4_16gb` default `13,056 MiB` safe cap, `p100_16gb`, `l4_24gb`, `a100_40gb`), handling T4 SM 7.5 `fp16` + `GradScaler` vs RTX 4050 `bf16`, refusing `bitsandbytes` 4/8-bit on P100, and refusing over-budget exports with concrete smaller settings (`RUN-1.14.AC2`) |
| K5 | Byte-identical zero-Stratal-import core modules copied verbatim into `stratal_remote/`, tested with `python -I --network none` (`RUN-1.14.AC1`), plus epoch + 10-minute safetensors checkpoints for `--resume` |
| K6 | Per-family 8-step import checks (`REG-1.8`), including 0-VRAM `torch.device("meta")` exact tensor name & shape verification even for oversized remote-only models (recording `smoke_skipped: "exceeds_local_vram"` explicitly when local GPU smoke cannot run) |
| K7 | Local metric recomputation from `per_row.parquet` (`EVAL-1.6.AC2`) + seeded 16-row local spot-check with S-25-calibrated cross-precision (`fp16` vs `bf16`) tolerances (`EVAL-1.6.AC1`, `RUN-1.15.AC1`) + `"computed_remotely"` provenance on `eval_reports` |
| K8 | Three ingress paths (`REG-1.8`): streamed HTTP upload (`<= 200 MB` default), cap-free `.\imports\` drop-folder pickup, and unlimited in-place folder import via read-only `${STRATAL_REMOTE_DIR:-./remote}:/remote:ro` on `api`, `worker-cpu`, `worker-gpu`, and `dev` |
| K9 | Zero new Python or npm dependencies, 0 MB downloads, unchanged `9,024 MiB` container RAM budget (`NFR-2`), zero outbound API calls or stored credentials (`NFR-7`) |
| K10 | Full UI/UX gate (G1 `SCREENS.md` v20 → G2 `M21-remote-compute_v1.html` → G3) and 4-part delivery on `m21-remote-compute` |

### Spike

- **S-25 — Multi-family bundle packaging, `--resume` checkpointing, T4 16 GB VRAM sizing, and round-trip import/spot-check calibration (before heavy Part 2/3 implementation).** Report in `docs/spikes/S-25-remote-compute.md`.

### Architecture to settle first

| ADR / Addendum | Covers |
|---|---|
| ADR-0035 General remote compute: multi-family bundles, verified data & weights packs, remote evaluation & batch inference, and folder import | K2–K9: `format: 2` bundle layout & allow-list; `train`/`eval`/`infer` contracts; `data_packs` & widened `remote_runs` migration; GPU profiles & SM 7.5 `fp16` policy; standalone module boundary & `--resume`; per-family 8-step checks; spot-check & provenance; `remote_infer` version commit; folder import & Colab notebook v2 |
| ADR-0027 Addendum C | Connects `image_lora` (`format: 1`) into ADR-0035; preserves backward compat; lifts 200 MB cap on `.\imports\` local pickup |
| ADR-0015 Addendum D | Registry, retention, and purge rules for remote full-weight models, `data_packs` purge cleanup, and remote evaluation provenance |

---

## M21 — Remote compute (training, evaluation & batch inference on Kaggle/Colab)

**Size** L · **Branch** `m21-remote-compute` (from `main` `13b6c61`) · **Serves** RUN-1.14, RUN-1.15, EVAL-1.6, REG-1.8, DATA-1.6, IMG-1.4 (amended)

**Done when**

- [x] ADR-0035 (+ ADR-0027 Addendum C, ADR-0015 Addendum D) accepted by the owner before code that depends on it (*2026-12-31*)
- [x] G1 (`SCREENS.md` v20) and G2 (`docs/design/screens/M21-remote-compute_v2.html`) approved before frontend code (*2026-12-31, logged in `docs/design/APPROVALS.md`*)
- [x] S-25 reported (`docs/spikes/S-25-remote-compute.md`), stop rules checked (*2027-01-02: pack build 66.1 ms / verify 13.5 ms; all 5 new families passed isolated `python -I --tiny` + `--resume` round trips; RTX 4050 `fp16` vs `bf16` spot-check drift 0.0002 on DistilBERT & 0.0016 on ViT with 16/16 exact label match; 4B Qwen2 meta-device 504-tensor shape check in 624.6 ms at 0.0 MiB VRAM delta; 260 MB folder safetensors checked in 190.7 ms at 1,263 MiB `RssAnon`*)
- [x] Owner units 👤: stubs, contracts, strict expected-failure tests and fakes delivered first (`60e5a09`); then all 3 units implemented (`cc7b864`: `packs.py`, `profiles.py`, `remote_spot_check.py`)
- [x] `test_DATA_1_6_*`: deterministic Data Pack & Weights Pack export, rule-7 leak scan, pack reuse across bundles, purge support, and `run.py` / `verify_pack` SHA-256 tamper refusal (AC1) (`test_M21_owner_units.py`, `test_DATA_1_6_packs.py`)
- [x] `test_RUN_1_14_*`: byte-identical standalone training modules across all 6 families verified in isolated `python -I --network none` (AC1); pre-export remote-GPU VRAM cap refusal with smaller-setting suggestions (AC2); isolated `--tiny` + `--resume` round trip for every family + Colab notebook v2 + real owner Colab T4 round trip (`rr_90d16cdd7bcb`, `opus-mt-en-hi` rank 16 on `iitb50k` trained on Colab T4 and imported as `mv_f39c007ae322`, AC3) (`test_M21_owner_units.py`, `test_RUN_1_14_bundles_v2.py`, `test_RUN_1_14_and_REG_1_8.py`, `test_RUN_1_14_round_trip_torch.py`, `Builder.test.tsx`, `M21.test.tsx`)
- [x] `test_REG_1_8_*`: streamed upload (`<= 200 MB`), cap-free `.\imports\` drop folder, and unlimited in-place `.\remote\<id>\` folder import all enforce per-family 8-step checks (symlink/path safety, allow-list, safetensors-only/no-pickle, bundle/config/meta-shape/finite checks, smoke/spot-check) (AC1) (`test_RUN_1_14_bundles_v2.py`, `test_RUN_1_14_and_REG_1_8.py`, `test_RUN_1_14_round_trip_torch.py`, `M21.test.tsx`)
- [x] `test_EVAL_1_6_*`: remote test-split evaluation recomputes aggregate metrics locally from `per_row.parquet` (`row_key` coverage checked, AC2), runs seeded local spot-check where model fits and refuses on `spot_check_mismatch` (AC1), and persists `eval_reports` marked `"computed_remotely": true` with provenance (`test_M21_owner_units.py`, `test_EVAL_1_6_and_RUN_1_15.py`, `M21.test.tsx`)
- [x] `test_RUN_1_15_*`: remote batch inference spot-checks where model fits and commits an immutable dataset version (`stage="remote_infer"`, `INV-01`–`INV-04`) linked to source version, model version, and `remote_run_id` (AC1) (`test_EVAL_1_6_and_RUN_1_15.py`, `M21.test.tsx`)
- [x] G3 approved for M21 UI screens (SCR-09 *Where to train* + profiles + packs on both fine-tune and builder runs, SCR-03 *Export data pack…* / *Predict remotely…*, SCR-06/SCR-11 *Score remotely…* + `Computed remotely` badges + *Import remote result…* folder pickup, SCR-04 `BundleView`) (*2027-01-02, `docs/design/g3/M21.md`, logged in `docs/design/APPROVALS.md`*)
- [x] Docs updated (`SPEC.md`, `MILESTONES.md`, `ARCHITECTURE.md`, `DATA_MODEL.md`, `API.md`, `ERRORS.md` E-046/E-047, `ADR-0012`, `ADR-0035` + addenda, `SCREENS.md`, `APPROVALS.md`, `AGENTS.md`, `CLAUDE.md`, `docs/learning/`); `tests/meta` updated for 173 requirements & Phase 11 (*2027-01-02*)
- [x] Images rebuilt (after owner OK) and full gate (`.\scripts\check.ps1 -Gpu`) passed (*2027-01-02: full gate passed in 62.9 min — 813 files formatted, 0 lint, 0 pyright, unit+meta 1,107 passed, ml 97 passed, frontend 375 passed + no-raw-hex + build, integration 367 passed across 4 shards, integration-ml 16 passed across 2 shards, torch-unit 4 shards passed, torch-integration 148 passed across 3 containers, gpu 29 passed; post-E-047 fast gate + M21 integration suites verified clean*)
- [x] Owner's OK to merge into `main` (`--no-ff`) and tag `phase-11` (*2027-01-02, "Approved"*)

---

## Later phases (outline)

Every numbered requirement is assigned to exactly one milestone. Scope and checklists are written at each phase kickoff. M8–M17 are detailed above, replacing their outline rows.

| | Scope | Requirements |
|---|---|---|
| M12 | Local LLM serving, RAG with citations, hit@k evaluation, abstention, image search | LLM-1.1, 2.1–2.4; DATA-5.3; NFR-6 |
| M13 | Router and fallback, tool-calling assistant, caption refinement and comparison | LLM-3.1, 3.2, 4.1; LABEL-1.6, 1.7 |
| M13b | QLoRA | LLM-5.1 |
| M14 | Image generation, LoRA fine-tuning, before/after evaluation, remote offload round trip, adapters as deltas | IMG-1.1–1.4; REG-1.3 |
| M14b | A Colab notebook per bundle and a drop-folder import | IMG-1.4.AC2 |
| M15 | Translation serving and fine-tuning, parallel-text type, scratch vs pretrained, chat UI in manual and auto mode | TRANS-1.1, 1.2; DATA-5.4; EVAL-1.4; UI-1.1 |
| M16 | *Detailed above (merged 2026-12-26, tag `phase-6`):* free-form model builder, ten architecture templates and model inspector | BUILD-2.1–2.10; REG-1.9–1.11 |
| M17 | *Detailed above (approved 2026-12-26):* language: trained tokenizer, decoder-only and MoE training, generation and BPB evaluation | DATA-4.9; RUN-1.16, 1.21; LLM-6.1; EVAL-1.7 |
| M18 | *Detailed above (approved 2026-12-27):* generative: GAN, DiT and UNet training (diffusion + flow matching), sampling and generative evaluation (CLIP-FID + optional Inception-v3 FID) | RUN-1.17, 1.18; IMG-1.5; EVAL-1.8 |
| M19 | *Detailed above (merged 2026-12-29, tag `phase-9`):* dense prediction and multimodal: `boxes_masks` dataset type, FCOS/CenterNet detection & semantic segmentation, CLIP-style dual encoder & captioner, `mAP`/`mIoU`/`Recall@k`/`CIDEr-D` evaluation | DATA-5.7; RUN-1.19, 1.20; EVAL-1.9 |
| M19b | *Detailed above (merged 2026-12-30, tag `phase-9b`):* hybrid text/knowledge + image–caption VLM training (Mode A scratch + optional Mode B CLIP+Qwen3), forgetting guard, `hybrid_eval` & unified *Try it* | RUN-1.22; EVAL-1.10 |
| M20 | *Detailed above (approved 2026-12-30):* adapters for every pretrained model type (`encoder_base`, `vision_base`, widened `llm_base`/`seq2seq_base`), builder LoRA (`> 1 M`), classical `warm_start`/`partial_fit`, metadata-only `models propose`, `/predict` adapter serving, and base-vs-adapter `adapter_eval` | RUN-1.12, 1.13; ML-1.6; REG-1.6, 1.7, 1.3 (amended); EVAL-1.5 |
| M21 | *Detailed above (merged 2027-01-02, tag `phase-11`):* remote compute for training, evaluation and batch inference on Kaggle/Colab (`train`/`eval`/`infer` bundles, Data & Weights Packs, remote GPU target profiles, local spot-check & provenance, unlimited folder import) | RUN-1.14, 1.15; EVAL-1.6; REG-1.8; DATA-1.6; IMG-1.4 (amended) |
