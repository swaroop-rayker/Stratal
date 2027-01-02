# Stratal — Errors and Bugs

A running log of errors and bugs: what was seen, what caused it, how it was fixed and what proves it stays fixed.

## How to add an entry

Add entries to [Log](#log), newest first, numbered `E-nnn`.

```markdown
### E-nnn — Short title
- **Date:**
- **Seen:** what happened, with the exact error text
- **Where:** milestone, component, requirement ID
- **Cause:**
- **Fix:** what changed, with the commit
- **Guard:** the test that now fails if it comes back
- **Status:** open | fixed | verified
```

An entry is `fixed` when the change is in, and `verified` only when its guard test passes.

## Inherited bugs

These seven come from the owner's input (SPEC §8.2). They describe failures the design must prevent. Each was **prevention designed, not yet verified** until its guard test passed; the last column says in which milestone that happened. All seven are now verified, BUG2 and BUG5 for training too since M8 (`test_RUN_1_5_an_oversized_batch_fails_cleanly_and_the_suggested_batch_fits`, `test_RUN_1_4_memory_allocated_returns_to_baseline_after_training`, both on the card).

| Bug | As written in the input | Design answer | Guard test | Verified in |
|---|---|---|---|---|
| BUG1 | Data after preprocessing and cleaning not being stored, handled and retrieved properly | Immutable manifests, atomic writes, one read path ([ADR-0004](decisions/ADR-0004-immutable-content-addressed-storage.md)) | `test_BUG1_*` | M3 |
| BUG2 | OOM error due to which program crashes | Own process per job, VRAM cap, supervisor reports kernel kills ([ADR-0003](decisions/ADR-0003-job-execution-model.md), [ADR-0006](decisions/ADR-0006-gpu-ownership-and-vram-policy.md)) | `test_BUG2_*` | M2, M4 |
| BUG3 | RAM contention during data loading, data processing phases | Streaming, bounded queues, per-container limits ([ADR-0007](decisions/ADR-0007-memory-budget.md)) | `test_NFR_2_*` | M7 |
| BUG4 | Training interrupted when laptop goes into sleep mode and improper handling of this situation | Keep-awake, sleep events, per-batch commits, resume in a fresh process ([ADR-0008](decisions/ADR-0008-sleep-and-suspend-handling.md)) | `test_BUG4_*` | M2 |
| BUG5 | Stale weights persist in the VRAM after training completion, tests, evals, model transfers or changes during inferencing | Process exit is the unload; verified unload for long-lived processes ([ADR-0006](decisions/ADR-0006-gpu-ownership-and-vram-policy.md)) | `test_BUG5_*` | M4 |
| BUG6 | Improper handling of VRAM occupancy, bloated by stale weights | One GPU lease; free-VRAM check before every load ([ADR-0006](decisions/ADR-0006-gpu-ownership-and-vram-policy.md)) | `test_BUG6_*` | M4 |
| BUG7 | Data bloat during model training runs, pauses or checkpoints and poor versioning issues | Retention as a job after every run (REG-2), one rolling in-run checkpoint removed on success or cancel, atomic deletes with crash recovery and an orphan sweep, a dry run, and a disk report checked against the bytes on disk ([ADR-0015](decisions/ADR-0015-model-registry-and-retention.md)) | `test_NFR_14_*`, `test_BUG7_*`, `test_NFR_15_*` | M8 (2026-11-18: 10 runs with default retention leave base + latest + one in-progress checkpoint, also after a cancelled pause and a crash with retry; on the live stack the M8 demo's retention freed exactly what its dry run listed) |

## Log

### E-047 — Remote adapter import refused `model.json` and group-name `target_modules`

- **Date:** 2027-01-02
- **Seen:** Importing a real Colab T4 `seq2seq_adapter` result (`rr_90d16cdd7bcb`, `opus-mt-en-hi` rank 16 on `iitb50k`) failed at Step 2 with `unexpected_file: model.json is not on the allow-list for remote train (adapter_config.json, adapter_model.safetensors, result.json)`. Inspection also showed Step 5 (`config_mismatch`) compared semantic group names (`['self_attn', 'cross_attn']`) against PEFT's resolved leaf layer names (`['k_proj', 'out_proj', 'q_proj', 'v_proj']`).
- **Where:** M21, `src/stratal/bundles/checks_v2.py` (`REG-1.8`)
- **Cause:** `remote_runner.py` writes `model.json` for all `train` outputs, but `allowed_files_for("train", is_adapter=True)` omitted `"model.json"` from its optional set; and `check_config_v2` required exact string equality even when Stratal's fine-tune config stored target group aliases instead of leaf `nn.Linear` names.
- **Fix:** Added `"model.json"` to `allowed_files_for("train", is_adapter=True)` optional files and updated `check_config_v2` to allow resolved non-empty leaf `target_modules` when `expected.target_modules` uses semantic group aliases (while Step 6 still verifies every tensor shape at 0-VRAM `meta`).
- **Guard:** `test_E047_adapter_import_allows_model_json_and_resolved_group_targets` (`tests/unit/test_RUN_1_14_bundles_v2.py`).
- **Status:** verified

### E-046 — Format-2 builder bundles failed on Colab with `No module named 'stratal.data'` and missed tokenized / v2 graphs

- **Date:** 2027-01-02
- **Seen:** Running an exported `train/builder` v1 `lstm_text` bundle (`rr_41631f225785`) on Google Colab failed at Cell 6 with `File "/content/bundle/stratal/build/layers.py", line 25, in <module>: from stratal.data.dataset_types import Family — ModuleNotFoundError: No module named 'stratal.data'`. Inspection also found that `remote_runner.py` checked `graph_data.get("version") == 2` instead of `spec_version == 2`, did not pass `dict` inputs to `GraphModuleV2`, and treated 1D tokenized builder inputs (`labelled_text`) as `float32` vectors instead of `torch.long` token IDs with `vocab`.
- **Where:** M21, `src/stratal/bundles/export_v2_stage.py`, `src/stratal/train/remote_runner.py`, `src/stratal/bundles/import_v2_stage.py` (`RUN-1.14`, `REG-1.8`)
- **Cause:** `BUILDER_STANDALONE_MODULES` omitted three transitive pure modules (`storage/manifest.py`, `data/dataset_types.py`, `build/fixes.py`), and `test_RUN_1_14_round_trip_torch.py` had only tested a reference `mlp` (which never imported `stratal.build.compile`), so the missing bundle modules were hidden by the local test container.
- **Fix:** Added `storage/manifest.py`, `data/dataset_types.py`, `build/fixes.py` (and `stratal/storage/__init__.py`, `stratal/data/__init__.py`) to `BUILDER_STANDALONE_MODULES`; recorded `input_kind` (`tokens`/`image`/`vector`) and `vocab` in exported `model_meta`; updated `remote_runner.py` and `import_v2_stage.py` to support `spec_version == 2` (`_builder_forward`), tokenized `torch.long` inputs (`_parse_token_ids`), and token-input local smoke tests.
- **Guard:** `test_E046_builder_standalone_bundle_imports_without_installed_stratal` (`tests/unit/test_RUN_1_14_bundles_v2.py`) and `test_E046_builder_token_v1_and_v2_graphs_compile_inside_isolated_bundle` (`tests/integration/test_RUN_1_14_round_trip_torch.py`).
- **Status:** verified

### E-045 — Stale manifests in shared `STRATAL_DATA_DIR` broke `test_IMG_1_3_a_lora_run_reports_before_and_after`

- **Date:** 2026-12-30
- **Seen:** In the full `torch (integration)` gate run, `test_IMG_1_3_a_lora_run_reports_before_and_after` failed in `preprocess` with `The manifest of ds_57bc43a67fc3 does not match its registration: {'stratal.parent_version_id': 'ds_db9ea9639a5f'}.`, while passing in isolation.
- **Where:** `tests/integration/conftest.py` (`bus` fixture)
- **Cause:** `conftest.py` created one `STRATAL_DATA_DIR` per pytest session, while `bus` truncated PostgreSQL and flushed Redis between tests without clearing stale per-test files (`manifests/`, `blobs/`, `jobs/`, `registry/`, etc.). An earlier test wrote `manifests/ds_57bc43a67fc3.parquet` with a different `stratal.parent_version_id`; `commit_version` skipped overwriting the existing file on disk, and `manifest_for` then rejected the mismatch against the freshly registered row.
- **Fix:** `bus` now wipes per-test data subdirectories (`manifests`, `blobs`, `jobs`, `registry`, `reports`, `bundles`, `converted`, `generated`, `tmp`) on setup and teardown while preserving `models/` for pretrained model fixtures (`tiny_sd`, etc.). Also added `atexit` cleanup of the session temp folder.
- **Guard:** `tests/integration/test_E045_data_dir_isolation.py::test_E045_bus_clears_stale_manifests_and_preserves_models` and the full `torch (integration)` gate run.
- **Status:** verified (2026-12-30: full `-Gpu` gate passed 142/142 `torch (integration)` tests including `test_IMG_1_3_a_lora_run_reports_before_and_after` and `test_E045_bus_clears_stale_manifests_and_preserves_models`)

### E-044 — `train_tokenizer` OOM-killed (`host_oom_killed`, 1,921 MB > 1,900 MB) on a large corpus

- **Date:** 2026-12-27
- **Seen:** Running `train_tokenizer` on a large `text_corpus` split failed with `host_oom_killed` (`signal SIGKILL · limit mb 1900 · peak rss mb 1921.31`).
- **Where:** M17, `src/stratal/data/tokenizer_stage.py` (`run_train_tokenizer`); `DATA-4.9`, `NFR-2`.
- **Cause:** `run_train_tokenizer` materialized every document of `train`, `val`, and `test` into Python lists in memory (`by_split`), then encoded every document into two full Python `list[int]` copies (`packed` and `stats_pairs`, ~56 bytes/token) and held the full packed `bytes` blob in RAM before calling `blobs.put_bytes(...)`.
- **Fix:** Stream `train` texts directly from `iter_rows(parent_manifest)` into Rust `tokenizers.train_from_iterator(...)` in bounded batches (512 docs), then encode `train`/`val`/`test` in 512-doc batches via `encode_batch`, writing little-endian `uint32` token arrays directly to temp files stored via streaming `BlobStore.put_file(...)`, while accumulating diagnostics in `StreamingTokenizerDiagnostics` (4 bytes/doc + 1 byte/vocab-entry).
- **Guard:** `test_E044_streaming_diagnostics_matches_batch_and_writes_via_put_file` in `tests/unit/test_DATA_4_9_tokenizer.py`.
- **Status:** verified

### E-043 — Inspecting pulled models failed with `model_not_pulled`

- **Date:** 2026-12-26
- **Seen:** Opening `Models → Downloaded → opus-mt-hi-en → Inspect` returned `409 model_not_pulled` ("Model 'opus-mt-hi-en' has not been pulled yet") even though the model was pulled and verified.
- **Where:** M16, `src/stratal/pretrained/inspect.py` (`inspect_pretrained_model`); REG-1.9.
- **Cause:** `inspect_pretrained_model` looked under `data_dir / "pretrained" / name` instead of `local_path(models_dir(data_dir), name)` (`data_dir / "models" / name / revision`). The unit test (`test_REG_1_9_AC2_pulled_models_on_disk_match_headers`) checked the same wrong path and silently returned when `/data/pretrained` did not exist.
- **Fix:** Use `local_path(models_dir(data_dir), name)` in `inspect_pretrained_model` and iterate `states(data_dir)` in `test_REG_1_9_AC2_pulled_models_on_disk_match_headers`.
- **Guard:** `test_E043_inspect_pretrained_uses_models_dir_and_revision` and `test_REG_1_9_AC2_pulled_models_on_disk_match_headers` in `tests/unit/test_REG_1_9_inspector.py`.
- **Status:** verified (guard tests pass against every real pulled model in `/data/models/`, and verified live on `GET /api/v1/pretrained-models/opus-mt-hi-en/inspect`)

### E-042 — Two watchdog tests failed now and then on CI

- **Date:** 2026-12-25
- **Seen:** on GitHub, `test_MON_2_7_no_progress_is_an_alert_and_stalled_records_it` ("timed out after 20s waiting for no progress, then progress") and `test_RUN_1_7_a_silent_stage_becomes_stalled_and_running_again_when_it_speaks`. The run on `dcbfd21` failed, while the one before it, with the same code, passed. One or both had also failed on 2026-11-24, 2026-12-02 and 2026-12-09, beside E-041.
- **Where:** `src/stratal/testing/harness.py`, `Runner.collect`; tests only (MON-2.7, RUN-1.7)
- **Cause:** `collect` read the event stream until 200 ms passed with nothing new, but in tests a running job sends a memory sample every 200 ms. The call then lasted as long as the job (7.8 s measured on the laptop), and the test's watchdog, called after it, first ran when the job was ending. Whether the test passed depended on that last moment. The watchdog itself was right.
- **Fix:** after 0.5 s `collect` stops at the first batch that is not full, which means the backlog is stored. The longest call fell to 0.6 s.
- **Guard:** `test_E042_collect_returns_while_samples_keep_arriving` (fails on the old code) and `test_E042_collect_stores_a_whole_backlog_however_long_it_takes`.
- **Status:** verified locally; the PyTorch suite, which uses the same helper, has not been run since

### E-041 — CI failed on every push to `main` since M7

- **Date:** 2026-12-24
- **Seen:** every `ci` run on `main` from 2026-11-17 on ended in failure, unnoticed until now. The logs of the last two (M14b, M15) show one failing test each: `test_NFR_11_monitoring_costs_under_2_percent_cpu_and_1_percent_runtime`, "monitoring used 3.14% of the CPU" (4.20 % for M14b). The older logs were not read.
- **Where:** `.github/workflows/ci.yml`; NFR-11, NFR-9
- **Cause:** the workflow ran `pytest -m integration`, which includes the tests also marked `benchmark`. That one measures time and needs a quiet machine; GitHub's shared runners are not. `check.ps1` leaves benchmarks out.
- **Fix:** the workflow selects `integration and not benchmark`, as `check.ps1` does. The benchmark still runs with `check.ps1 -Bench`.
- **Guard:** the `ci` run itself; look at it after each push.
- **Status:** verified: the run on `d9b59b0` passed, 352 integration tests

### E-040 — An NLLB LoRA ran out of memory on its first validation

- **Date:** 2026-12-23
- **Seen:** `job_0335`, the first real NLLB LoRA (ADR-0028 Addendum D, C9's measurement) on `iitb50k`'s split. It failed `gpu_oom` measuring the base's validation loss, before step 1: 4,744 MiB reserved with 300 MiB free on the card.
- **Where:** M15, `translate/seq2seq_stage.py` (TRANS-1.2; written by the agent for Addendum D, not yet committed)
- **Cause:** validation ran 16 pairs a batch, a size set for MarianMT. NLLB's output layer has 256,206 tokens, so 16 pairs at 128 tokens give about 1 GB of bf16 logits, and twice that once the loss upcasts them to fp32, on top of the 1.2 GB base. The integration test did not see it: its split has 8 validation pairs at 32 tokens.
- **Fix:** `eval_batch()` validates at most at the family's largest training batch (NLLB 4; MarianMT and the scratch model still 16). `job_0336` then trained (1,049 steps, the base's validation loss 1.7150 → 1.5483 at step 500) and measured the peak: 4,401 MiB reserved, which with the CUDA context became NLLB's estimate (4,490, 23 % above the 3,640 from S-17b). Cancelled after the measurement, as C9's runs were.
- **Guard:** `test_E040_nllb_validates_at_its_training_batch` (`tests/unit/test_E040_nllb_validation_batch.py`); the real run above.
- **Status:** verified

### E-039 — A translation report paused for heat ended cancelled

- **Date:** 2026-12-23
- **Seen:** `job_0327`, the report queued by the real EVAL-1.4 run `job_0325`. Translating the third system, the GPU reached 81 °C; the heat guard paused the job (RUN-1.6), and the stage then reported "stopped at a safe point on request" and the job ended `cancelled`, with no error and no report.
- **Where:** M15, `translate/compare_stage.py` (TRANS-1.2, EVAL-1.4; written by the agent in part 2); RUN-1.2, RUN-1.6
- **Cause:** both translation loops raised `JobCancelled` whenever `should_stop()` was true, and a pause request makes it true as well. The image report and the training stages call `raise_if_cancelled()`, which raises `JobPaused` for a pause.
- **Fix, part 1:** both loops call `_stop()`, which raises `JobPaused` for a pause and `JobCancelled` otherwise.
- **Fix, part 2:** a report that restarts from the beginning reheats the card at the same point, so it could pause forever (seen on `job_0328`: three heat pauses, each at the third system). The translators now return what they finished when stopped. The stage saves each system's texts under `data/jobs/<job>/report/` before it pauses, continues from the first missing sentence on resume, and deletes the folder once the report is stored. `job_0328` then completed (report 39).
- **Guard:** `test_E039_a_report_asked_to_pause_pauses_and_resumed_completes` (now pausing before the second system and checking that the first is reused and the folder removed) (`tests/integration/test_E039_report_pause.py`, the hook `stratal.testing.compare_pause_at`). It failed before the fix (the report ended `cancelled`) and passes after it, on the card, with the TRANS-1.2 and EVAL-1.4 run tests.
- **Status:** verified

### E-038 — A bundle stopped on Colab: its preinstalled torchao is too old for PEFT

- **Date:** 2026-12-09
- **Seen:** in S-16, the owner's Colab run of bundle `rr_f6a2f96a0761` (T4, Python 3.13). `run.py` checked the bundle and the GPU, downloaded and checked SD 1.5, encoded 852 images, then stopped when the LoRA was added: `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported`, from `peft/import_utils.py`.
- **Where:** M14, the bundle's `run.py` and its pinned PEFT 0.21.3; IMG-1.4, ADR-0027 rules 5 and 6
- **Cause:** Colab ships torchao 0.10.0. PEFT 0.21.3 asks whether torchao is available each time it makes a LoRA layer, and raises instead of answering "no" when an installed torchao is older than 0.16. The LoRA never uses torchao. Stratal's own images have no torchao, so local runs and the automated round trip never met it.
- **Fix:** `run.py` checks installed packages before anything is downloaded (`check_packages`): an installed torchao older than 0.16 stops it with one line naming the fix, `pip uninstall -y torchao`. It does not uninstall anything itself (the runtime is the owner's). README's Colab steps say the same. In S-16 the owner ran the uninstall by hand and the run completed.
- **Guard:** `test_IMG_1_4_run_py_stops_on_an_old_torchao_with_the_fix` and `test_IMG_1_4_run_py_accepts_no_torchao_or_a_new_one` (`tests/unit/test_IMG_1_4_run_checks.py`); the round trip on the card still passes.
- **Status:** verified (the guard passes; the real clash was seen and worked around on Colab)

### E-037 — A LoRA run paused on a validation step never took that validation

- **Date:** 2026-12-09
- **Seen:** found while writing IMG-1.2's pause test, by reading the `lora` stage. Reproduced on the card with the tiny SD: paused exactly at step 50 of 110, with validation and samples due every 50 steps; after the resume the history held steps `[0, 100, 110]` and the samples had no step 50.
- **Where:** M14, `image/lora_stage.py`, `_train`; IMG-1.2, RUN-1.2
- **Cause:** after each chunk of steps the stage checks for a pause first, then does the work due at that step (validation, samples, checkpoint). A pause landing exactly on a due step checkpointed and stopped before that work; the resumed run continued from the step and trained on to the next boundary, so the work was skipped for good. One point missing from the loss curve and the sample slider; the weights were not affected.
- **Fix:** on resume, the stage first does the validation and samples due at the resume step if the history and the samples folder do not have them. Pausing stays as quick as before, which matters for the heat pause (RUN-1.6). A bundle's `run.py` never pauses, so it is unaffected.
- **Guard:** `test_E037_a_pause_on_a_validation_step_keeps_that_validation_and_samples` (the pause is aimed at step 50 by `stratal.testing.lora_pause_at`). It failed before the fix with `[0, 100, 110]` and passes after it, on the card with the tiny SD, alongside the rest of IMG-1.2, IMG-1.3's report and IMG-1.4's round trip (10 passed).
- **Status:** verified

### E-036 — A LoRA run hung for good after an NVIDIA driver error

- **Date:** 2026-12-08
- **Seen:** the phase-4 acceptance run's coco10k LoRA (`job_0260`, 7,870 steps) stopped at step 3,866 at 22:49:17 IST. The watchdog marked it `stalled` after 300 s. Fifty minutes later its child process was still alive: one thread at 100 % of a core in user code, the GPU at 0 % with 2,738 MiB held, no new events. Cancelling it freed the card.
- **Where:** M14, `worker-gpu`, the `lora` stage; RUN-1.7, NFR-3
- **Cause:** at 22:49:18 Windows logged `nvlddmkm` event 153, "Error occurred on GPUID: 100": the NVIDIA driver hit an error, and the CUDA call in progress never returned (PyTorch waits for the GPU by spinning on the CPU). It was not memory: the stage's own memory (`rss_anon_mb` in its events) stayed at about 1.5 GB, then drifted down as some went to swap. It was not sleep: the three standby entries that evening were the screen turning off (`Reason=12`, `SleepEntered=false`, on AC, lid open), and training kept its pace through them. The same event was logged once before, on 2026-11-24, with nothing running that noticed.
- **Fix:** none in code. Stratal did what RUN-1.7 asks: it marked the job stalled and left it to a person, who cancels it (or, for a run with a checkpoint, cancels and starts again). Automatic recovery (killing a stalled GPU child and retrying from its checkpoint) would change RUN-1.7 and is the owner's to decide.
- **Guard:** `test_RUN_1_7_*` (a silent stage is marked stalled). Nothing can bring back a driver error on demand.
- **Status:** open (the driver's cause is unknown; watch for event 153 again)

### E-035 — Purging a split that had an exported bundle would have failed

- **Date:** 2026-12-08
- **Seen:** while adding bundles to the purge (M14, ADR-0024 with ADR-0027), before any owner purge: `remote_runs.dataset_version_id` was a plain foreign key, so deleting a split that a bundle had been exported from would have failed the whole purge with a foreign-key violation.
- **Where:** M14, `purge/run.py` and the `remote_runs` table; IMG-1.4, REG-2
- **Cause:** the table was made (migration `46ab381ace98`) with the run's split required, as if a bundle could not outlive its data. A remote run's row is its record, though: what was sent, when and what came back, and the imported adapter's lineage points at it.
- **Fix:** migration `9c1d2e4f6a7b`: the column is nullable with `ON DELETE SET NULL`. A purged split takes its encode caches and its bundle files (`bundles/<run>.zip` and the uploaded result), and the row stays with no split; importing into a run whose split is gone is refused (409). In `596d6be`.
- **Guard:** `test_IMG_1_4_a_purged_split_takes_its_bundles_and_caches_and_the_run_row_stays`.
- **Status:** verified (integration tests, 2026-12-08)

### E-034 — The downloaded-models list failed after a new model role

- **Seen:** 2026-12-03, by the owner on SCR-11 `/models`: "Downloaded models could not be loaded", `internal_error` (`req_a108eb1a1a22`); `GET /pretrained-models` returned 500 on every call.
- **Cause:** M13b added the role `llm_base` (Qwen3-1.7B's safetensors, the QLoRA base) to the allow-list, `STOPS` and `ROLE_STAGES`, but not to `USES`, which the list reads for each model's "used for" line: `KeyError: 'llm_base'`. pyright cannot catch a missing key in a `dict[Role, str]`, and no test listed every model.
- **Fix:** `USES` has the role (`0824eda`). `test_REG_1_5_every_role_has_its_uses_stops_and_stages` checks that every role on the allow-list is in all three tables, and `test_REG_1_5_every_allowed_model_has_a_view` builds every model's view.

### E-033 — The assistant's check took a date's parts for numbers

- **Seen:** 2026-12-02, `test_LLM_4_1_the_answer_shows_its_look_ups_and_is_checked` failed, having passed the day before: the answer's invented "2 points" was no longer marked unverified.
- **Cause:** the look-up's rows carry the training date, that day `2026-12-02`. The check read numbers anywhere in the results, so the `02` of the date verified any 2 in the answer, and the `12` any 12. The test failed only on dates whose parts held its number.
- **Fix:** a date (`YYYY-MM-DD`) is one fact: taken out of the results before numbers are read, and checked whole when the answer names one. Cases in `test_LLM_4_1_a_number_in_no_result_is_unverified`, with a fixed date.

### E-032 — With Ollama stopped, a RAG question in Auto got an error instead of its passages

- **Seen:** 2026-12-02, the M13 demo: Ollama stopped, "How does Stratal keep a dataset version ID stable?" in *Auto* went to RAG and ended with `llm_unavailable`. K7 (ADR-0025 rule 7) gives the passages found with no written answer.
- **Cause:** `LlmAdapter.start` promises to refuse before anything streams, but once the model was loaded it did not ask Ollama again. The failure came from the first chat call, after the answer had begun, where the router keeps what came and does not fall back.
- **Fix:** `start` asks Ollama which models it holds before each answer (`GET /api/ps`, local): no answer is `llm_unavailable` before anything streams, and a model Ollama no longer holds is loaded again. `test_LLM_3_2_a_stopped_service_is_refused_before_anything_streams`, `test_LLM_1_1_a_restarted_service_gets_its_model_loaded_again`.

### E-031 — A job waiting between stages for the GPU was failed as lost

- **Seen:** 2026-12-02, `job_0188` (coco10k): its CPU stages finished at 10:20:15 while `job_0187` held the GPU; at 10:20:43 it failed with `worker_lost`, "No heartbeat from worker … for more than 30 s".
- **Cause:** when a stage ends, the supervisor queues the next one and the job stays `running`, with no process to heartbeat it until a worker of that queue claims the stage. The watchdog took any running job with a stale heartbeat and no running stage for a lost one, and failed it. In since M2; it needs a job's next stage to wait more than 30 s, so it first showed with two image pipelines queued together.
- **Fix:** the watchdog leaves alone a running job with a stage queued, as it leaves a queued job: it is waiting, not lost. `test_BUG4_a_job_waiting_between_stages_is_not_lost`.
- **Left:** a queue message lost while a job waits between stages is not sent again; the same was already true of a queued job.

### E-030 — Deleting more than 14 models at once failed on the connection pool

- **Date:** 2026-12-01
- **Seen:** The owner deleted 18 model lineages on SCR-11 (`job_0177`): "job_0177 failed in purge · stage_failed · TimeoutError: QueuePool limit of size 5 overflow 10 reached, connection timed out, timeout 30.00".
- **Where:** M12c, `stratal.purge.run`, REG-3.1, INV-16
- **Cause:** The purge takes every touched lineage's lock before it deletes anything, and `holding_lineage` takes one database connection per lock. The pool has 15, and the deleting transaction needs one too, so from 15 lineages on the purge waited for itself. Retention takes one lineage at a time and is not affected. No test deleted more than two lineages.
- **Damage:** none. The locks come before the rows, so nothing was deleted: 19 lineages and 60 versions were there afterwards.
- **Fix:** `store.holding_lineages` holds all the locks on one connection, in sorted order, and releases them with `pg_advisory_unlock_all`, also when taking one fails half-way. `holding_lineage` uses it.
- **Guard:** `test_REG_3_1_more_lineages_than_the_connection_pool_go_at_once` (20 lineages, a pool of 2; on the old code it fails with the same error) and `test_REG_3_1_every_lineage_is_locked_and_released_whatever_happens` (fails without the release)
- **Status:** verified. `job_0177` retried on 2026-12-01 with the owner's OK, after a backup: 18 lineages, 58 versions, 39.0 MB in 0.2 s; `lstm_text · coco10k-captions` kept, no orphaned parent, no lock left

### E-029 — The first live purge dropped every cached CLIP score
- **Date:** 2026-11-29
- **Seen:** The M12c G3 check deleted a temporary 20-image dataset (`m12c-temp`, `job_0165`). The sweep reported `derivations_dropped: 21351`; afterwards `derivations` held no `clip_score` row at all, though no image it scored was gone.
- **Where:** M12c, the purge's blob sweep (`stratal.purge.sweep`), DATA-3.6, ADR-0024 rule 8
- **Cause:** The sweep drops a cached derivation of an image kind when no remaining manifest names its input hash. `clip_score` was in that list, but it is keyed by `pair_key(image, caption)`, a hash of the image–caption pair, which no manifest names, so every score looked orphaned. The integration test planted only `phash` rows, keyed by a file's hash.
- **Fix:** `IMAGE_KINDS` holds only the kinds keyed by a file's hash (`phash`, `preprocess`, `caption`, `clip_image_embedding`); `clip_score` is kept. No version lost data: each label manifest holds its own captions and scores. What was lost is the cache: the next label run over those images computes their CLIP scores again on the GPU. They can be rebuilt from the label manifests (`derived_sha256`, `caption`, `clip_score`), if the owner wants.
- **Guard:** `test_DATA_3_6_cached_facts_about_gone_images_are_dropped` plants a pair-keyed `clip_score` and requires it kept; run against the old rule on 2026-12-01, it fails.
- **Status:** verified. The cache was rebuilt on 2026-12-01 from the nine label manifests, with the owner's OK: 21,351 pairs, one per cached caption, no disagreement between versions, under the parameter hash the label stage computes (its sibling hashes reproduce the surviving rows'). Their values are the manifests' 32-bit ones

### E-028 — A classical model on the 2-million-row table was killed for memory

- **Date:** 2026-11-28
- **Seen:** SCR-09's Lasso run on the household power split (`job_0142`) failed after 30 s: "train_classical failed: The kernel killed the stage for exceeding the container's memory limit of 1900 MB. Its memory peaked at 1962 MB · host_oom_killed", with the advice "Use fewer loader workers or a smaller batch", which a classical run does not have.
- **Where:** `worker-cpu`, `stratal.ml.data.load_tabular` and `stratal.ml.pipeline` (ML-1.1 to ML-1.3); NFR-2.
- **Cause:** Two layers on top of scikit-learn needing the whole training matrix in memory:
  - the table was loaded as Python lists, one object per value: 1.2 to 1.5 GB;
  - the one-hot encoder's output was dense: 1,639,424 rows × about 2,888 columns × 8 bytes ≈ 38 GB, 99.7 % zeros.
- **Fix:** ADR-0019 Addendum C, accepted 2026-11-29: the table loads as Arrow columns (rule 34, `ca38b31`), and one-hot output is sparse for every estimator that accepts it (rule 35). On the way, two faults were found and fixed: an integer beyond 2⁵³ in a numeric column crashed any classical run (Arrow refused it), and the clustering metrics could not read a sparse row. Live, the same Lasso on the scale test's 2,000,000-row table (`job_0155`) trains in 27 s, peaking at 1,233 MiB.
- **Guard:** `test_NFR_2_the_columnar_load_equals_the_lists`, `test_ML_1_3_each_estimator_gets_the_input_it_accepts`, `test_ML_1_3_sparse_and_dense_give_the_same_model`, and the scale test's `test_NFR_2_a_classical_model_trains_on_a_2m_row_table`, no longer an expected failure.
- **Still open:** the wrong advice in a classical run's out-of-memory error, and a memory pre-check at submission (offered 2026-11-28, not decided). Naive Bayes was fixed on 2026-11-29 (ADR-0019 rule 36: fitted a chunk at a time, the same model), and gradient boosting the same day (rule 37: one-hot while the dense matrix fits in 256 MiB, else its native categorical splits, the owner's choice).
- **Status:** verified

### E-027 — The split stage nearly fills worker-cpu on a 2-million-row table

- **Date:** 2026-11-29
- **Seen:** The new scale test (`tests/acceptance/test_NFR_2_scale.py`) ingested, cleaned and split a synthetic 2,000,000-row table shaped like the household power data. The pipeline (`job_0145`) completed, but its process peaked at 1,879 MiB of `worker-cpu`'s 1,900 (1,884 MiB on the first run, `job_0143`). Ingest stayed near 870 MiB; the split stage held 1.6 to 1.88 GB for about five minutes while it logged "Grouping 1,976,058 accepted records into 1,976,058 groups · stratified by target quintile".
- **Seen again, 2026-12-01:** a fresh run of the same build (`job_0168`, after M12c deleted scale-2m) peaked at 1,934 MiB in the split (ingest 726, clean 995), above the 1,900 the scale test allows any job, so its setup failed; the kernel recorded 34,011 hits of the memory ceiling and no OOM kill. M12c changes no split code, image or dependency; `main` was not run for comparison. Process figures count shared pages, so they can pass the container's limit. A rerun reuses the split and passes, which does not measure it.
- **Where:** M10's split for records (DATA-4.1 to DATA-4.4, 👤 the owner's), on a tabular version; NFR-2.
- **Cause:** Not yet investigated in detail. The split holds every accepted row's group, stratum and assignment in memory at once, as Python objects; 1.98 million single-row groups make that about a gigabyte.
- **Fix:** Not decided. It is the owner's unit. A slightly larger table would be killed.
- **Guard:** `test_NFR_2_the_pipeline_keeps_headroom_on_a_2m_row_table` requires the job that made the split to stay under 90 % of the limit. It is a strict expected failure until this is fixed.
- **Status:** open

### E-026 — Starting a classical run on the 2-million-row table killed the api

- **Date:** 2026-11-28
- **Seen:** SCR-09 at `/runs/new?version=ds_1c0761f1fe23&kind=classical` showed "The run could not be started · dependency_unavailable · The Stratal API did not answer". `api` restarted at 13:53:53 with no `POST /jobs` response logged.
- **Where:** `POST /jobs` → `stratal.runtime.jobs._tabular_data`, which checks a classical run, a study and a network's task (ML-1.4, HPO-1.4); and the fine-tune check (`stratal.train.finetune._table_prep`, RUN-1.6). NFR-2.
- **Cause:** To check a request, the api loaded the whole table with `load_tabular` (every split's rows as Python lists), though the checks need only the task, the train split's row count and its encoded width. The fine-tune check ran the full `fit` to compare column names. E-025 fixed the same pattern in the builder only.
- **Fix:** `ml.data.summarise_tabular` gives the schema, task, train row count, each categorical column's distinct train values and the classes, in one streamed pass. `facts()` on it equals `load_tabular(…).facts()`. `_tabular_data` returns it, the fine-tune check uses `build.io.table_shape`, and `table_shape` now builds on the summary. Live, on a freshly started api: a classifier requested on this regression table was refused with its field error in 8.8 s, the api peaking at 203 MiB; no restart.
- **Guard:** `test_NFR_2_the_summary_gives_the_full_loads_facts` (classification and regression), with `test_NFR_2_table_shape_equals_fit`.
- **Not covered:** a real classical run on this table trains in `worker-cpu` (1.9 GB limit) on every train row, and `Date` and `Time` are one-hot encoded, about 2,900 categories between them. That run may be killed or crawl. Setting those columns to `ignore` or `embedding` on SCR-15 is the owner's choice.
- **Status:** verified

### E-025 — Checking a model spec on the 2-million-row table killed the api

- **Date:** 2026-11-27
- **Seen:** SCR-08 at `/models/build?version=ds_1c0761f1fe23` showed "The spec could not be checked · dependency_unavailable · The Stratal API did not answer". `api` restarted at 18:05:37, 4 s after `GET /model-specs/schema`; its restart count went to 2.
- **Where:** SCR-08's spec check, `POST /model-specs/validate` → `stratal.build.io.version_io`, on a tabular version; NFR-2, BUILD-1.3. The version diff (`GET /versions/{id}/diff`, DATA-3.5), left open by E-024, had the same flaw.
- **Cause:** Two things.
  - To learn the table's input width and classes, the check called `fit(load_tabular(manifest))`: the training preprocessing, which loads every train row's values into Python lists (about 1.4 million rows here). The diff likewise read both manifests whole into dicts keyed by row.
  - Underneath both, PyArrow 26 opens Parquet files with `pre_buffer=True` by default. A streamed scan then reads ahead every row group it will touch, so even batch-by-batch reading held most of the file in memory: a full scan of the 348 MB manifest took 331 MB of Arrow's pool, against 3 MB with `pre_buffer=False`. This is also why E-024's fix still peaked at 265 MiB.
- **Fix:**
  - `build.io.table_shape` gives the builder its ends in one streamed pass that keeps only the train split's distinct categories and classes. The numeric statistics are not needed for a shape, and training still runs the real `fit`.
  - The diff walks both manifests side by side in `row_key` order (manifests are written sorted). Arrow's null counts, a batch at a time, find which columns each side fills.
  - Every streaming read of a manifest or a source table opens it with `pre_buffer=False`.
  - Live, each on a freshly started api: the build screen loads "input vector 2881 → 1 classes" with the api's anonymous memory peaking at 208 MiB; split against its parent compares 2,075,259 rows in 34 s, peaking at 210 MiB (381 MiB before `pre_buffer=False`). No restarts.
- **Guard:** `tests/unit/test_NFR_2_table_shape.py` holds `table_shape` equal to `fit` (classification and regression, with ignored, ordinal, one-hot and embedding columns). `test_NFR_2_the_diff_walks_both_versions_side_by_side` forbids whole-file reads and uses batches of 7 rows.
- **Status:** verified

### E-024 — Opening a 2-million-row table's version killed the api

- **Date:** 2026-11-27
- **Seen:** SCR-03 for `ds_1c0761f1fe23` (the split of the household power table, 2,075,259 rows) showed "Version ds_1c0761f1fe23 could not be loaded · dependency_unavailable · The Stratal API did not answer". Docker logged `oom` and `die 137` for `api`, at its 400 MiB limit, about 20 s after the page's first requests; it restarted on its own.
- **Where:** M11b's tabular data meeting M3/M11's version screen: `GET /versions/{id}/rows` (`stratal.storage.manifest.select_rows`) and `GET /versions/{id}/distributions` (`stratal.data.profile`); NFR-2, UI-2.1, UI-2.2.
- **Cause:** Both read the whole manifest: `select_rows` with `pq.read_table` even for a page of 50 rows, and distributions as a list of one Python dict per row. That was cheap for image datasets (1 to 2 MB per 10,000 rows), but this manifest is 348 MB on disk, and 2 million dicts take several GB. M11b made ingest and the Columns tab stream; these two endpoints were missed.
- **Fix:** `select_rows` counts matches over the filter columns alone, in batches, then reads whole rows in `row_key` order, 2,000 at a time, until the page is full. `distributions` makes one pass over a stream of the 17 columns it uses, keeping counters and each numeric column as 8-byte floats. Batches are decoded on one thread. Live, on a restarted api: the first page in 0.4 s, a filtered page in 0.6 s, distributions in 7 s (then cached); the api's anonymous memory peaked at 265 MiB while the page loaded everything at once, and no restart followed.
- **Guard:** `tests/unit/test_NFR_2_large_manifest_reads.py`: pages and distributions with whole-file reads forbidden and batches of 7 rows, compared with a whole read.
- **Later:** the version diff still read both manifests whole; fixed with E-025, which also found why streaming here still used 265 MiB (Parquet's pre-buffering).
- **Status:** verified

### E-023 — Ollama's runner was killed after about fifteen RAG questions

- **Date:** 2026-11-27
- **Seen:** M12's acceptance test asked the question set's RAG questions in a row; after about fifteen, an answer failed with `llm_unavailable … Ollama refused POST /api/chat: 500 … model runner has unexpectedly stopped, this may be due to resource limitations`. Ollama logged `llama-server process no longer running … signal: killed`; the `ollama` cgroup showed `oom_kill 3` and its peak at the 1,000 MiB limit. With the limit raised to 2,000 MiB for a measurement the runner's anonymous memory reached 1.7 GB and it was killed again.
- **Where:** M12, the `ollama` service (`compose.yaml`); ADR-0021 rule 11, NFR-2.
- **Cause:** The llama-server that Ollama 0.40.16 starts keeps each finished prompt's state in RAM, up to 8,192 MiB by default (`--cache-ram`), and Ollama does not set it. Its log read `cache state: 14 prompts, 1232.685 MiB (limits: 8192.000 MiB …)`: about 80 MB per RAG prompt of 700–800 tokens. S-11's peak of 717 MiB was measured on fewer, shorter prompts. RAG prompts share only their first 63 tokens, so the cache saved nothing.
- **Fix:** `LLAMA_ARG_CACHE_RAM: "0"` on the `ollama` service, which llama-server reads as `--cache-ram 0`. The 1,000 MiB limit is unchanged. Re-run: the runner's anonymous memory peaked at 563 MiB over the whole test, no OOM kill; NFR-6 met 20 of 20.
- **Guard:** `tests/acceptance/test_M12_llm_acceptance.py` (over 60 RAG questions in a row on the live stack).
- **Status:** verified

### E-022 — The dataset list failed once a corpus existed

- **Date:** 2026-11-27
- **Seen:** SCR-02 showed "Datasets could not be loaded · internal_error". The API logged `ResponseValidationError: … 'modality' … Input should be 'image', 'tabular' or 'text' … input: 'text corpus'`.
- **Where:** M12, `GET /datasets` (`stratal.api.schemas.Dataset`); DATA-5.3. Found at SCR-03 for corpora's Gate 3.
- **Cause:** The corpus types store their modality as *text corpus* and *instruction pairs* (SCREENS.md v5 shows them so), but the response schema and DATA_MODEL.md still listed only `image`, `tabular` and `text`.
- **Fix:** The schema and DATA_MODEL.md list both (commit `2658790`).
- **Guard:** `test_DATA_5_3_instruction_pairs_are_ingested_cleaned_and_split` lists the datasets through the API.
- **Status:** verified

### E-021 — A stopped answer vanished from the conversation until a reload

- **Date:** 2026-11-27
- **Seen:** On SCR-12, *Stop* removed the whole turn, question and partial answer, from the conversation; after a reload it was there, with "stopped at –".
- **Where:** M12, SCR-12 (`ChatScreen.tsx`) and `api`'s chat relay (`stratal.api.chat`); LLM-1.1.
- **Cause:** The screen dropped its live copy and refetched the conversation at once, but `api` stores a stopped answer only when it notices the closed stream, which can be later. A stopped answer also never gets `inference`'s `done`, so it had no total time.
- **Fix:** The live copy stays until the stored one is there, the screen polling every second for up to 30 s; `api` times a stopped answer with its own clock (commit `8042f14`).
- **Guard:** `test_LLM_1_1_stop_keeps_the_partial_answer` (Vitest), `test_LLM_1_1_a_stopped_answer_is_stored_with_its_text_and_time`.
- **Status:** verified (checked live with the real model)

### E-020 — A restarted `inference` left the LLM on the card without the lease

- **Date:** 2026-11-27
- **Seen:** After `inference` was rebuilt and restarted with `ollama` still running, the first answer showed "cold start 0.01 s" and the load event read "card 1.8 → 1.8 GB".
- **Where:** M12, `stratal.inference.llm.LlmAdapter`; ADR-0021 rules 4 and 5, BUG6.
- **Cause:** Ollama kept the model loaded across `inference`'s restart (`OLLAMA_KEEP_ALIVE=-1`). The new adapter believed nothing was loaded, so the model sat in VRAM with no lease held, and the next load measured the card with the model on it as its baseline, which the idle unload would then have "returned" to.
- **Fix:** Before its first load, the adapter unloads whatever Ollama holds and waits for it to go (commit `a9a4578`). Live: "card 1.8 → 0.2 GB" at start.
- **Guard:** `test_LLM_1_1_a_restarted_service_unloads_what_ollama_still_holds`.
- **Status:** verified

### E-019 — Stop did not stop the model, and the next question hung for 132 s

- **Date:** 2026-11-27
- **Seen:** After *Stop* on SCR-12, Ollama's log showed the chat call running to its full 512 tokens; no idle unload followed; the next question waited and failed after 132 s with `dependency_unavailable … did not answer (timed out)`.
- **Where:** M12, `inference`'s `/chat` (`stratal.inference.app`); LLM-1.1, ADR-0021 rule 5.
- **Cause:** Starlette runs a plain generator's stream in a worker thread and, when the client disconnects, cancels the task without closing the generator. The generation's `finally`, which closes Ollama's stream and frees the LLM's slot, never ran, so the slot stayed taken.
- **Fix:** `closing_stream` wraps the NDJSON in an async generator that closes the chain on cancellation, and `ndjson` closes its events (commit `a9a4578`). Live: the stopped answer ended at once, and the next answer came in 0.82 s.
- **Guard:** `test_LLM_1_1_stop_closes_the_generation_on_disconnect`, `…_on_cancel`, `test_LLM_1_1_ndjson_closes_its_events`.
- **Status:** verified

### E-018 — Cleaning a corpus removed its headings

- **Date:** 2026-11-27
- **Seen:** The first live index of Stratal's docs had almost every chunk's section equal to the document's title: `chunk` found no `##` headings to cut at.
- **Where:** M12, `clean_text` (`stratal.data.record_clean`) on a `text_corpus`; DATA-5.3, LLM-2.1, ADR-0022 rule 1.
- **Cause:** `clean_text` normalised whitespace by collapsing every run, line breaks included, so a document became one line and its Markdown headings stopped being headings.
- **Fix:** A `keep_line_breaks` setting, on for `text_corpus` only and left out of the config when off, so earlier versions keep their IDs (commit `e9e7535`; ADR-0022's As built).
- **Guard:** `test_LLM_2_1_corpus_clean_keeps_lines_and_old_configs_keep_their_ids`; `test_LLM_2_1_corpus_is_chunked_and_indexed` checks a document's headings after cleaning.
- **Status:** verified

### E-017 — Turning a study on changed SCR-09's estimator under its form

- **Date:** 2026-11-22
- **Seen:** On SCR-09 in Classical mode, on wine's split with `kmeans` selected, *Turn on* (or a Tune toggle on one of k-means's fields) started a study, and `kmeans` left the estimator list. The select then showed `logistic_regression`, while the sentence beside it and the parameter form were still k-means's. Found while checking the owner's report that logistic regression was missing; it is offered only on classification splits, by design.
- **Where:** M11, SCR-09 (`frontend/src/screens/build/RunScreen.tsx`); ML-1.1, DATA-5.5, HPO-1.1.
- **Cause:** The list was filtered, and the estimators that ignore the target were dropped while a study was on. Dropping the selected one left the native select showing the first remaining option, while the page's state still held `kmeans`.
- **Fix:** Every estimator stays listed, disabled with its reason when the split or a study rules it out. While an estimator that ignores the target is selected, *Turn on* is disabled with its reason and its fields have no Tune toggles (SCR-09's estimator-list addendum, approved 2026-11-22).
- **Guard:** `test_DATA_5_5_turning_a_study_on_never_changes_the_selected_estimator` (Vitest, `frontend/src/screens/build/TrainEntry.test.tsx`).
- **Status:** verified (the guard passes; checked live on wine's split, 2026-11-22)

### E-016 — The raw-hex lint read a record's row key as a colour

- **Date:** 2026-11-22
- **Seen:** The full `check.ps1 -Gpu` before M11's merge stopped at its frontend step: `src/screens/models/Compare.test.tsx:121: raw colour #0000021`. The line holds the row key `wine.csv#0000021`, not a colour.
- **Where:** M11, `frontend/scripts/no-raw-hex.mjs` (SPEC §9.6's rule against one-off colours), on SCR-11 v2's Try it test (REG-1.4). The test came in with SCR-11 v2 and had passed in Vitest, but no full check had run since.
- **Cause:** The rule matched any `#` followed by 3 to 8 hex digits. A record's row key is `file#line` with the line zero-padded (M10, `stratal.data.tables`, `texts`), so any such key in the frontend's source or tests looked like a colour.
- **Fix:** A CSS hex colour has 3, 4, 6 or 8 digits and never follows a word character, and the rule now requires both (commit `bc67edc`). Colours in quotes, after a colon, in brackets and in parentheses are still caught.
- **Guard:** `check.ps1`'s frontend step: `npm run lint` scans the test that holds the row key.
- **Status:** verified (`check.ps1`'s frontend step, 2026-11-22)

### E-015 — The pause toast named a step before the one the run paused at

- **Date:** 2026-11-19
- **Seen:** In the M8 demo, SCR-07's toast said `job_0051 paused at epoch 9, step 193`, but the pause's checkpoint was at step 260 of epoch 9 (global step 3,244), and the resume started there.
- **Where:** M8, the train stage's pause (RUN-1.2) and SCR-07's toast, which reads the stage's `step`.
- **Cause:** Progress is reported at most once a second, and the stage's `step` is the last report. The pause checkpointed up to a second of steps later and reported nothing more.
- **Fix:** At a pause, after the checkpoint, the stage sends one last progress report (substage `pause`) with the checkpoint's step and epoch.
- **Guard:** `test_RUN_1_2_a_paused_run_checkpoints_and_resumes_where_it_stopped` checks that the paused stage's `step` and `epoch` are the checkpoint's.
- **Status:** verified (the full `check.ps1 -Gpu`, 2026-11-19)

### E-014 — An unreadable weights file came back as a 500

- **Date:** 2026-11-19
- **Seen:** While writing M8's NFR-8 tests, a pickle saved as a version's `model.safetensors` made `/predict` return `500 internal_error` with safetensors' own message (`Error while deserializing header: header too large`). A run resuming from such a checkpoint failed as `stage_failed`.
- **Where:** M8, every safetensors read: `train/weights.py`, `train/checkpoint.py`, `inference/holder.py`, `train/backfill.py`; NFR-8, ADR-0011.
- **Cause:** `safetensors.torch.load_file` raises `SafetensorError`, which is not a typed error. Nothing ran (safetensors parses no code), but clients got no stable code and no suggested action.
- **Fix:** `weights.read_tensors` turns it into `weights_unreadable` (409) with "Re-train the version" or "Cancel the run and start it again"; every read uses it.
- **Guard:** `test_NFR_8_a_pickle_planted_as_weights_or_a_checkpoint_is_refused_and_never_runs`, `test_NFR_8_a_run_resuming_from_a_planted_checkpoint_fails_typed_and_runs_nothing` (`test_M8_nfr.py`), `test_NFR_8_a_pickle_planted_as_a_versions_weights_is_refused_and_never_runs` (`test_M8_inference.py`).
- **Status:** verified (the full `check.ps1 -Gpu`, 2026-11-19)

### E-013 — A job killed by a signal could not be read through the API

- **Date:** 2026-11-18
- **Seen:** While writing M8's registry tests, `GET /jobs/{id}` for a training job killed by the test crash point returned 500: `ResponseValidationError ... ('response', 'error', 'detail'): Input should be a valid string, input: {'signal': 'SIGKILL'}`.
- **Where:** `describe_exit` in the supervisor (M2) writes `detail` as facts (`{"signal": ...}`, `{"exit_code": ...}`); the response model `JobError.detail` (M6) allowed only text. The job screens render `detail` as text too, so a killed job would also have broken SCR-04 and SCR-07 once the API returned it.
- **Cause:** Two ends of one field written at different times. Earlier kill tests read jobs through the harness, not the API, so none caught it.
- **Fix:** `JobError.detail` is text or an object; the frontend shows an object as words through `errorDetail` (`signal SIGKILL · peak rss mb 2410`).
- **Guard:** `test_REG_1_1_a_retry_after_the_weights_were_registered_trains_nothing` reads a killed job through the API; `errorDetail (E-013)` in `format.test.ts`.
- **Status:** verified (the full `check.ps1`, 2026-11-19)

### E-012 — After Modern Standby, WSL lost the GPU

- **Date:** 2026-11-18
- **Seen:** Starting a GPU container for the M8 training tests failed: `nvidia-container-cli: initialization error: WSL environment detected but no adapters were found`. The GPU worker that had been running for two hours reported `Failed to initialize NVML: Generic operating system error`. Windows itself still saw the RTX 4050 (driver 621.24, 37 °C, P8, 0 MiB used), and Device Manager showed both adapters as OK.
- **Where:** Docker Desktop on WSL2, host side; any GPU work (M8 training, ADR-0006); BUG4
- **Cause:** The laptop was in Modern Standby from 11:09 to 13:17 (System log, events 506 and 507). After it woke, WSL's virtual GPU device no longer had the adapter. Spike S-03 (M0) found no such loss after a short standby, so this depends on how long or deep the standby is, or on the dGPU being powered down meanwhile.
- **Fix:** Restart WSL (`wsl --shutdown`, then start Docker Desktop again). Prevention is ADR-0008's: keep the laptop awake while jobs run (`host/stratal-host.ps1`).
- **Again on 2026-11-19:** after Modern Standby periods from 16:02 to 16:32 (events 506 and 507), recreating the containers for M9's demo failed the same way. A GPU container that was already running (the torch test suite) kept its GPU to the end; only new containers lost it. Fixed with the owner's OK by the same restart; the demo run then trained on the GPU.
- **Again on 2026-12-05:** between the LoRA screens and the bundles work (M14), `docker compose --profile gpu up -d` failed the same way. Fixed with the owner's OK by the same restart; the stack came back with the card's 6,141 MiB.
- **Again on 2026-12-23:** the monitor logged a 5.3-hour suspend (12:03). The status bar then showed the GPU as unavailable, and the running `worker-gpu` reported `Failed to initialize NVML`. The agent restarted the monitor to bring its sampling back, which failed with the same error, so the monitor stays stopped until WSL is restarted. Jobs do not depend on it (NFR-13). The restart was a mistake: a monitor that was running without the GPU became one that cannot start. Fixed with the owner's OK by the same restart. Afterwards the forwarded ports (8000, 5173) gave empty replies for two minutes, though the containers were healthy inside; recreating `api` and `frontend` fixed it. The stack came back with the card's 6,141 MiB and the monitor sampling the GPU.
- **Guard:** none automatic yet. A GPU job started in this state fails at once with `cuda_unavailable` and says what to do; the supervisor's sleep detection puts the suspend on the timeline (BUG4).
- **Status:** open

### E-011 — Two jobs making the same version at once: the second failed

- **Date:** 2026-11-17
- **Seen:** While checking SCR-07 in M6, two identical demo runs (ingest to preprocess, same source and config) were started together and ran side by side on the CPU workers. Both computed `ds_1fb7a64c25ce`; `job_0022` failed in ingest with `UniqueViolation` on `dataset_versions_pkey`. A retry succeeded, because the version then existed.
- **Where:** `register_version` (M1, DATA-3.3), reached by every stage's commit; BUG1
- **Cause:** Registration read the row, found none, and inserted. Two transactions could both read before either committed. Content addressing makes identical work produce identical IDs, so the second insert was the same version, not a conflict in meaning; only the check-then-insert was unsafe.
- **Fix:** The insert is `ON CONFLICT (version_id) DO NOTHING`. A second transaction waits for the first, inserts nothing, and reads the row back. If the existing row's content or config hash differs, that is a real collision and raises `conflict`. Written by the agent at the owner's request (2026-11-17, M7).
- **Guard:** `test_BUG1_two_jobs_registering_the_same_version_at_once_both_succeed` (two connections; fails on the old code with this exact error), `test_BUG1_a_different_version_under_the_same_id_is_refused`
- **Status:** verified

### E-010 — A version ID depended on where the data folder was

- **Date:** 2026-11-16
- **Seen:** The new NFR-4 test ran the phase-1 chain twice on one source folder, each run in its own data folder. The ingest versions differed (`ds_f68a49483e3b` and `ds_21d99864d836`). The only differing cell was the `reason_detail` of a corrupt file: `cannot identify image file '/tmp/…/d1/blobs/sha256/bc/7f/bc7f15ce…'` against the same text with `d2`.
- **Where:** M1 ingest, and the same pattern in M3 clean and preprocess; NFR-4, DATA-3.2 rule 1 ("on any machine and any run")
- **Cause:** Pillow's and the OS's error messages name the file by its absolute path. The stages copied them into `reason_detail`, which is part of the manifest and so of the content hash. The data folder is always `/data` in the containers, so this did not show on this laptop. It would show on any other layout, and when the source mount moves (`unreadable`).
- **Fix:** Before a message is stored, the path in it is replaced: by the row key at ingest and clean, by `blob <first 12 hex>` at preprocess. Committed with the M5 NFR-4 tests. Existing versions keep their IDs. Re-ingesting a folder with corrupt files gives a new ID once, because the detail text changed.
- **Guard:** `test_NFR_4_rejection_details_name_no_local_path`, `test_NFR_4_two_runs_give_the_same_version_ids_and_splits`
- **Status:** verified

### E-009 — The collector and the supervisor could deadlock on a failing stage

- **Date:** 2026-11-15
- **Seen:** The first CI run on GitHub failed `test_NFR_13_kill_the_job_and_the_monitor_continues` with `psycopg.errors.DeadlockDetected: deadlock detected … while updating tuple (0,2) in relation "job_stages"`. The test passes on the laptop; only the timing differed.
- **Where:** M2 job and event spine; `mon/collector.py`, `runtime/supervisor.py` `finalize`; NFR-13, MON-1.4
- **Cause:** Opposite lock order. `finalize` locks the `jobs` row and then updates the `job_stages` row. The collector, storing a `stage_failed` event, updated the `job_stages` row first (its metrics) and then the job's summary in the `jobs` row. When both ran at the moment a stage ended, each waited for the other, and PostgreSQL killed one: the job's outcome or a batch of events would be rolled back.
- **Fix:** `write_batch` in the collector locks the rows of every job in the batch, in ID order, with `FOR NO KEY UPDATE`, before touching a stage row. Every writer of stage rows now takes the job row first, as the supervisor, the watchdog and the job service already did. The child's `_record` holds only one stage row and cannot close a cycle.
- **Guard:** `test_NFR_13_collector_and_supervisor_lock_job_rows_in_one_order` forces the interleaving: it holds the job lock as `finalize` does, waits until the collector is blocked, then updates the stage. It failed with `DeadlockDetected` before the fix and passed five runs in a row after.
- **Status:** fixed; verified locally, and on GitHub when this reaches `main`

### E-008 — The MON-2.4 GPU test was flaky: NVML counts new VRAM late on WSL

- **Date:** 2026-11-15
- **Seen:** `test_MON_2_4_nvml_and_pytorch_figures_are_recorded_side_by_side` failed 3 times in 4 runs with `assert (565.8046875 - 228.6171875) >= (512 * 0.9)`; it had passed in the M2 check.
- **Where:** `tests/gpu/test_MON_2_gpu.py`; MON-2.4
- **Cause:** On WSL, NVML reports memory from an allocation that has never been written about 100 ms late. Measured straight after `torch.empty` of 512 MB: +337 MB, then the full amount 0.1 s later. `torch.cuda.synchronize()` alone does not change this. Writing the memory does, but only once the write has run: `torch.zeros` without a sync still failed 3 times in 10, because the fill kernel is asynchronous. The test read NVML in the same instant it allocated. The sampler itself is not affected in any way that matters: it reads once a second, so it is at most one sample behind.
- **Fix:** The test allocates with `torch.zeros` and then calls `torch.cuda.synchronize()`.
- **Guard:** The test itself: 20 passes in 20 runs after the fix, and the full `check.ps1 -Gpu`.
- **Status:** verified

### E-007 — A unit test leaked a bound version ID into another test

- **Date:** 2026-11-14
- **Seen:** `test_NFR_10_every_line_is_json_with_job_and_version_id` failed in the full run with `assert 'ds_7f3a9c21b04e' is None`, though it passed alone.
- **Where:** `tests/unit/test_MON_1_events.py`; `JobContext.set_version`
- **Cause:** `set_version` binds the version ID to the logging context for the rest of the process, which is right for a job's child (one job per process) and wrong in a test process that runs many tests. A new M2 test called it and did not unbind.
- **Fix:** The test clears the logging context in a `finally`.
- **Guard:** The NFR-10 test itself: it asserts the IDs are null before any job binds them.
- **Status:** verified

### E-006 — The CPU worker would not start: `No module named 'packaging'`

- **Date:** 2026-11-14
- **Seen:** `worker-cpu` restarted in a loop on its first start; the traceback ended in `kombu/transport/redis.py: from packaging.version import Version`.
- **Where:** `pyproject.toml`; the `api` image, which `worker-cpu` and `monitor` share
- **Cause:** Celery was declared as plain `celery`. Its Redis transport needs extra packages that only the `celery[redis]` extra declares. The dev image happened to contain `packaging` through a test tool, so every test passed and only the production image failed.
- **Fix:** Depend on `celery[redis]`.
- **Guard:** The integration tests run in the dev image, not the image the workers use; the M2 demo on the real stack is what caught it. Since M7, `tests/acceptance` runs a whole pipeline through the running stack, and so through the images `api`, the workers, `monitor` and `beat` use. It runs on request (`-m acceptance`), not in `check.ps1`.
- **Status:** verified on the running stack
### E-005 — Exceeding VRAM does not fail; it silently spills and crawls

- **Date:** 2026-11-13
- **Seen:** In spike S-02, a process allocated 8,192 MB on the 6,140 MB card with no error. Each 256 MB step went from 0.01 s to as much as 1.15 s. NVML reported 5,792 MB used throughout.
- **Where:** M0, spike S-02; relates to BUG2, BUG3 and BUG6
- **Cause:** Under WSL2 the Windows driver satisfies requests beyond dedicated VRAM from shared system memory instead of refusing them. NVML reports only dedicated memory, so the overflow is invisible there. This is a likely contributor to the owner's original symptoms: "VRAM bloat" that monitoring did not explain, RAM contention, and jobs that degrade instead of failing.
- **Fix:** Every GPU process caps PyTorch's allocator at 0.85 of the card, which makes PyTorch raise a catchable `OutOfMemoryError` at 5.1 GB (ADR-0006, items 8 to 10). Verified in the same spike.
- **Guard:** `test_BUG2_an_oom_becomes_cuda_out_of_memory_and_frees_what_it_took` and `test_NFR_1_peak_vram_of_the_label_stage_stays_under_5_5_gb` (M4, on the card). Training sets the same cap (`train/stage.py`, `VRAM_FRACTION`) and `test_NFR_1_peak_vram_of_a_training_run_stays_under_5_5_gb_and_is_logged` measures it (M8); a training OOM fails with a suggested batch that then fits (RUN-1.5, on the card).
- **Status:** verified (label stage, M4; training's cap, M8)

### E-004 — Type checker could not resolve the test client

- **Date:** 2026-11-13
- **Seen:** `pyright` reported 48 errors of the form `Type of "response" is unknown` in the API tests, and pytest warned: `Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
- **Where:** M0, test dependencies
- **Cause:** The installed Starlette builds its test client on `httpx2`. With only `httpx` present it falls back at run time, but the type checker follows the `httpx2` import and finds nothing.
- **Fix:** Replaced the dev dependency `httpx` with `httpx2` (commit `fa80872`).
- **Guard:** `pyright` in strict mode is part of `scripts/check.ps1`.
- **Status:** verified

### E-003 — Docker kept using C: after the disk location was changed

- **Date:** 2026-11-13
- **Seen:** After setting `DataFolder` in Docker Desktop's `settings-store.json`, Docker started normally but still wrote to `C:\Users\…\AppData\Local\Docker\wsl\disk\docker_data.vhdx`.
- **Where:** M0, environment setup, ADR-0001
- **Cause:** `DataFolder` is the location for the Hyper-V backend's disk. For the WSL2 backend the key is `CustomWslDistroDir`. Docker's own log showed the two as `vm.resources.dataFolder` and `vm.resources.wslDataFolder`.
- **Fix:** Removed `DataFolder`, set `CustomWslDistroDir` to `D:\Docker\wsl`. The disk image had been copied there first with Docker stopped, so nothing was lost while the wrong key was in place.
- **Guard:** None automated. Verified by file timestamps (only the D: image changes) and by comparing the image and volume lists before and after: identical, 93 images and 13 volumes.
- **Status:** verified

### E-002 — Containers reject every HTTPS certificate

- **Date:** 2026-11-13
- **Seen:** `uv lock` in a container failed with `invalid peer certificate: UnknownIssuer` for `https://pypi.org/simple/alembic/`. Docker image pulls worked.
- **Where:** M0, dependency installation
- **Cause:** Norton Antivirus inspects HTTPS on the laptop. It re-signs each connection with its own root ("Norton Web/Mail Shield Root"), which Windows trusts and a Linux container does not. Image pulls go through Docker Desktop on the Windows side, which is why they were unaffected.
- **Fix:** The Dockerfile adds any certificate found in `docker/certs/` to the image's trust store and points uv, Python and Node at it. The Norton root, a public certificate exported from the Windows store, is placed there on this machine and ignored by git. Verification is never disabled.
- **Guard:** None automated; the build fails loudly if the certificate is missing on this machine. Model downloads in M4 will go through the same trust store.
- **Status:** verified. The alternative, excluding these sites from Norton's HTTPS scanning, is the owner's decision.

### E-001 — The specified GPU worker settings would never release VRAM

- **Date:** 2026-11-13
- **Seen:** Found in review, before any code. The input configured the GPU queue as `--pool=solo, concurrency=1, worker_max_tasks_per_child=1` and expected a fresh process per job.
- **Where:** kickoff review; SPEC §7.2 RUN; relates to BUG5 and BUG6
- **Cause:** The solo pool runs tasks inside the worker's own process. `max_tasks_per_child` only recycles prefork pool children, and Celery ignores it in other pools without warning. Every job would have shared one process, so weights from one could stay in VRAM for the next.
- **Fix:** The task became a supervisor that starts one child process per job (SPEC CL-01, [ADR-0003](decisions/ADR-0003-job-execution-model.md)).
- **Guard:** `test_BUG5_*` in M4
- **Status:** fixed in design; not verified until the guard test exists and passes
