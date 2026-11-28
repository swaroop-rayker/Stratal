# ADR-0023 — Streaming training on tables and texts

**Status:** Accepted by the owner on 2026-11-28 ("Approve as proposed"). Open questions 1 to 3 are settled as proposed: tables and texts together, encoded files per run, one-hot expanded in the loader. Questions 4 (classical batch learning) and 5 (which milestone) had no proposal and are still open. Revises [ADR-0019](ADR-0019-tabular-and-text-models.md) rules 12 and 13 where they assume a table fits in memory.

## Context

- **What is required:**
  - NFR-2 already says: "datasets are streamed, never fully loaded."
  - Ingest, the version screens and the run checks now stream (M11b; E-024 to E-026).
  - The train stage does not. For a table or a text it loads every row first.
- **How a network trains on a table today** (`stratal.train.stage._prepare_table`):
  1. **Load.** `load_tabular` reads every split's rows into Python lists, one list per column.
  2. **Fit.** `table_prep.fit` computes the train split's statistics and categories from those lists.
  3. **Encode.** `prep.encode` turns every row into its full input vector, with each one-hot column expanded, as Python lists. `torch.tensor` then copies them into one dense tensor per split.
  4. **Batch.** `TensorRows` serves rows from that tensor. `EpochOrder` gives each epoch a seeded permutation, so a resumed run replays the same order (ADR-0014 rule 5).

  Texts do the same with their token IDs. Images already stream: each image is read from disk when its batch needs it (`LabelledImages`).
- **Measured on the household power table** (2,075,259 rows; split `ds_1c0761f1fe23`; train split 1,639,424 rows):
  - `load_tabular` alone took 13 s and peaked at 1,203 MiB.
  - `Date` and `Time` are one-hot, so the dense input is 2,881 numbers per row: 1,639,424 × 2,881 × 4 bytes ≈ 18.9 GB for the train split alone.
  - `worker-gpu`'s limit is 2,750 MiB. With one-hot dates the run cannot start. With `Date` and `Time` as embeddings, the dense input is 8 numbers per row, but the load and the Python lists still come to roughly 2 GB. That is not measured, and it sits close to the limit.
- **What batching does not fix by itself:** training already uses mini-batches (`batch_size`). The problem is everything before the first batch: the whole table is loaded and encoded in memory.
- **Owner's units:** CLAUDE.md lists batching and memory handling as core logic the owner writes. This ADR marks those parts 👤.

## Decision

### The requirement (proposed SPEC change, CL-18)

1. **NFR-2 gains three acceptance criteria.** The requirement text itself is unchanged.
   - `NFR-2.AC2` A network trains on a table and on a text with the train stage's memory bounded by the batch and by per-column statistics, not by the rows. On synthetic tables of 100,000 and 2,000,000 rows with the same columns, the stage's peak RSS differs by at most (rows × numeric columns × 8 bytes) + 64 MiB.
   - `NFR-2.AC3` On the household power split, with `Date` and `Time` one-hot (2,881 inputs), a network trains for one epoch inside `worker-gpu`'s limit, and its peak RSS is recorded in the run's events.
   - `NFR-2.AC4` Streaming changes no result. On the same table, seed and config, the fitted preprocessing is equal to today's `fit`, and every batch's tensors are equal to today's. A run therefore gives the same metrics and weights as before. A paused run resumes into the same batches (RUN-1.2).
2. **Change-log row:** `CL-18 | NFR-2 | (no acceptance criterion for training) | NFR-2.AC2 to AC4: the train stage streams tables and texts | E-024 to E-026 showed the same flaw elsewhere; a 2-million-row table cannot be trained (ADR-0023)`.

### How the train stage streams

3. **Fit in one streamed pass** 👤.
   - Read the split with `iter_rows` in batches (`pre_buffer=False`, E-025). Keep only:
     - per numeric column, its train values as a float64 array;
     - per ordinal column, its train positions;
     - per categorical column, its distinct train values;
     - the classes, or the target values for regression.
   - The arrays are kept because `fit`'s median needs every value. For the power table that is 1,639,424 × 6 × 8 bytes ≈ 79 MB.
   - Compute with `table_prep`'s own `_median` and `_spread` over those arrays, so the result is **equal** to `fit(load_tabular(...))`, not just close. `test_NFR_2_AC4_streamed_fit_equals_fit` holds that.
   - `summarise_tabular` (E-026) already does the categorical part of this pass. The new function extends the same pattern.
4. **Encode once, compactly, to disk** 👤.
   - A second streamed pass encodes each row into a **compact** vector: the numeric and ordinal values scaled as `encode` scales them, then **one category index per one-hot or embedding column**, with "unknown" as the last index.
   - For the power table that is 8 numbers per row instead of 2,881.
   - The vectors go to a flat float32 file per split, with the targets in a second file. Both are opened with NumPy's `memmap`. The power table's train split then takes about 52 MB on disk.
5. **Read a row by index** 👤.
   - A `CompactRows` dataset replaces `TensorRows`. Row *i* is a slice of the memory-mapped file.
   - `EpochOrder` is unchanged, so the permutation, the resume position and every batch's rows stay exactly as today.
   - The operating system's page cache holds the file. That memory is reclaimable, and it is not counted against the process before the kernel needs it back.
6. **Expand one-hot columns per batch** 👤.
   - The loader's collate step turns each one-hot index into its slots, so a batch reaches the model exactly as `prep.encode` would have built it.
   - The model, the saved weights, the stored `TablePrep` and `/predict` are unchanged. Embedding columns stay indices, as today.
7. **Texts** use the same file and dataset.
   - The token IDs (length L) are the compact vector. They are stored as int32 and need no expansion.
   - The vocabulary pass of the `tokenize` stage is not touched.
8. **Where the files live** (agent's part).
   - In the run's own folder under the data volume, beside its checkpoints. A paused run keeps them, so a resume does not re-encode.
   - They are deleted when the run completes, fails or is cancelled. If they are missing at a resume, they are rebuilt; encoding is deterministic, so the rebuilt files are identical.
   - They are not dataset versions and get no ID.
9. **Progress** (agent's part): the stage reports "Fitting the preprocessing" and "Encoding rows" as substages with a row count, so a long first pass is visible on SCR-07.
10. **Val and test** go through the same path. Evaluation (EVAL-1.x) then reads them in batches of 512, as today.

### What stays as it is

11. **Fine-tuning** (RUN-1.10): a run from a parent encodes with the parent's `TablePrep`, as today (ADR-0014 Addendum A rule 5). Only the source of the rows changes.
12. **Classical models** are out of scope. scikit-learn's estimators fit on the whole matrix at once. Learning a batch at a time needs other estimators (`SGDClassifier`, `SGDRegressor`, `MiniBatchKMeans`, `IncrementalPCA` with `partial_fit`), which would be a new ML requirement. That is open question 4.
13. **Images** already stream and are not touched.

### Who writes what (ADR-0012)

| Part | Who |
|---|---|
| Rule 3: the streamed fit | 👤 owner |
| Rules 4 to 6: compact encoding, `CompactRows`, the per-batch one-hot expansion | 👤 owner |
| Typed stubs that raise `NotImplementedError`, with their contracts | agent, before the owner starts |
| Failing tests `test_NFR_2_AC2_*` to `AC4_*`, marked strict expected-failures | agent, before the owner starts |
| A fake `CompactRows` over in-memory tensors, so the stage wiring can be tested first | agent |
| Rules 7 to 10: wiring into `_prepare_table` and the text loader, the run folder's files and their cleanup, the substages | agent |
| SPEC.md (CL-18), ARCHITECTURE.md, DATA_MODEL.md (the run folder), DECISIONS.md | agent, once accepted |
| Review of the owner's code | agent |

## Consequences

- **Gained:**
  - A table of any number of rows trains within a fixed memory budget.
  - One-hot columns with thousands of categories no longer multiply memory; only one batch is ever expanded.
  - Results do not change, by AC4.
- **Cost:**
  - Two passes over the split before the first epoch (fit, then encode). For the power table, each pass reads about 1.6 million rows and parses their JSON records. ingest-scale timings suggest a minute or two each; this is not measured.
  - Disk: about 4 bytes × compact width × rows per run while it lives (about 66 MB for the power table's three splits).
  - Random access to a memory-mapped file is slower than to an in-memory tensor if the file is not in the page cache. With 52 MB it will be.
- **Risk:** the equality in AC4 depends on summing and sorting in exactly `fit`'s order. NumPy's `sum` uses pairwise summation and gives different last bits. Rule 3 therefore keeps `table_prep`'s Python `_spread` and `_median`. They accept any sequence of floats, including an `array('d')`.

## Open questions for the owner

1. **Scope:** tables and texts together (as proposed), or tables first?
2. **The encoded files:** per run, deleted at the end (as proposed), or kept and reused by later runs on the same dataset version and preprocessing? Reuse saves the two passes but adds a cache to retention.
3. **One-hot expansion** in the loader, so the model and `/predict` are unchanged (as proposed), or a one-hot input layer inside the model?
4. **Classical batch learning** (rule 12): a separate requirement later, now, or not at all?
5. **When:** a small milestone of its own before M13, or part of M13?

## Alternatives considered

- **An iterable dataset that streams Parquet row groups through a shuffle buffer.** It uses the least memory, but the order is no longer an exact seeded permutation, so a resumed run would not replay the same batches. That would break ADR-0014 rule 5 and RUN-1.2.
- **Raise `worker-gpu`'s memory limit.** That only moves the ceiling. With one-hot dates the run needs about 19 GB, which is more than the laptop has.
- **A random sample of the rows.** It changes what the model learns. It is a modelling choice, not a fix for NFR-2.

## As built (2026-11-28, M12b)

- **Who wrote it.** The owner's units (rules 3 to 6) were written by the agent at the owner's request ("You write them", recorded in ADR-0012), after the stubs and strict expected-failure tests (`fbdd076`); the units in `06a4b7d`, the wiring after.
- **One encoder.** `TablePrep.encode` was split into `TablePrep.compact` (rule 4's layout) and the expansion, so the in-memory path, `/predict` and the compact files share one encoder; `expand_batch` restores exactly `encode`'s vector per batch.
- **The fit** reuses `table_prep`'s `_median` and `_spread` (widened from `list` to `Sequence` so they take `array('d')`); an ordinal column keeps each row's position with NaN for "missing or unknown" until the median is known. `test_NFR_2_AC4_streamed_fit_equals_fit` holds it equal to `fit` with `load_tabular` and `read_table` forbidden.
- **Files** are written 4,096 rows at a time under `.part` names and renamed; `rows/rows.json` records the key (the dataset version and `TablePrep.to_json()`, or the token length and classes) and each file's rows, width and number types. A run reuses the files only when the key matches.
- **Texts** take their classes from every accepted row with a split in one streamed pass, as before, and no longer load their rows.
- **Cleanup.** `run_train` deletes `rows/` when the run completes, fails or is cancelled, and keeps it on `JobPaused`, `StageHandoff` and `StageWaiting`; scoring on test (`run_test_eval`, M11's *Score on test*) deletes it in a `finally`. A process killed outright leaves it, as it leaves checkpoints.
- **Reporting.** A `prepare` substage ("Fitting the preprocessing", "Encoding rows: train … · val … · test … (MB, s)", or "Reusing the encoded rows from before the pause") and `peak_rss_mb` in the stage's metrics, from the job's own process.
- **Loader workers** stay 0 by default for tables and texts: a row is a slice of a mapped file, with nothing to decode.
- **Measured.**
  - AC2: the data path's peak was 622 MiB at 100,000 synthetic rows and 688 MiB at 2,000,000 (66 MiB growth, 93 MiB allowed).
  - AC3, live (`job_0140`, 2026-11-28): the household power split with `Date` and `Time` one-hot (input 2,881), Tabular MLP, one epoch on the GPU, batch 256. The fit took 11 s; encoding 2,049,280 rows into 70.4 MB of files took 22 s; the epoch and scoring finished in 100 s in all. Peak RSS 1,699 MiB of `worker-gpu`'s 2,750 (the monitor's samples: 1,698). The RSS stayed at about 740 MiB while the rows streamed and rose to 1,660 MiB when CUDA initialised, so the peak is CUDA's, not the rows'. Val R² 0.81 on `Voltage`; `rows/` was gone afterwards.
  - Before M12b the same run could not start: `load_tabular` alone peaked at 1,203 MiB, and the dense one-hot train split would have been about 18.9 GB.
