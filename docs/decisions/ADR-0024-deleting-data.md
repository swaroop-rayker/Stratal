# ADR-0024 — Deleting data permanently

**Status:** Accepted by the owner on 2026-11-29, with the M12c plan that states these rules (the plan approved; then four choices: refuse a dataset version that models or studies depend on, listing them; show the downloaded models and let their files be removed; an LLM picker without a download; one controls sheet and the models screen straight to hi-fi). Amends INV-13 and INV-15 ([DATA_MODEL.md §8](../DATA_MODEL.md)).

## Context

- **Nothing could be removed.** M1–M12 and the scale tests filled the data volume with datasets, versions, jobs, models and chats. Retention (REG-2, ADR-0015) deletes only *weights*, and by design keeps every row: INV-15 says model-version rows are never deleted.
- **What the owner asked for** (2026-11-29): select and delete, permanently, datasets and their versions at any stage; job history, grouped by time period, with "delete all" per group; model lineages or chosen versions, after a warning; chats, grouped by period; and to see, and remove, the pretrained models `models pull` downloaded.
- **The schema has no cascades.** A dataset version is referenced by child versions, `jobs`, `job_stages`, `review_sessions`, `eval_reports`, `model_versions.dataset_version_id` and `studies`. A job is referenced by `dataset_versions.created_by_job_id`, `model_versions.job_id` and `weights_deleted_by_job_id`, `studies.job_id`, `study_trials.job_id`, `checkpoints`, `eval_reports`, `job_stages` and `job_transitions`; events and samples hold its ID as text.
- **Blobs have no table.** A blob is referenced by manifest rows (`sha256`, `derived_sha256`), by manifest metadata (the vocabulary of a tokenize version, the FAISS index of an index version) and by derivations (`preprocess` names its output blob). A table's rows carry record hashes that are not files.
- **Invariants that bind:** INV-02 (a version row only with its manifest), INV-03 (every parent chain reaches an ingest version), INV-04 (accepted rows' blobs exist), INV-13 (a lineage has one base), INV-15, INV-16 (the lineage lock while registry files are written or deleted), and NFR-15's crash safety.

## Decision

### One mechanism: purge

1. **Plan, then run.** `POST /purge/plan` is a dry run that changes nothing: everything that would go, everything refused with its reason and what blocks it, and the bytes that would be freed. `POST /purge/run` queues a one-stage `purge` job on the CPU queue with the same request and the plan's **token**, a hash of exactly what the plan deletes. The job recomputes the plan and fails with `plan_changed` if the token differs, so what is deleted is what was shown (as retention's confirmation, ADR-0015 rule 7). Targets, any mix: datasets, dataset versions, jobs (by ID, or every job created in a time range), model lineages, model versions, and pulled pretrained models (files only).
2. **Closure.** A dataset version brings its later versions with it, recursively (INV-03). A dataset brings all its versions and its row. A model lineage brings its versions, pins, retention override and registry folder. A job range means every job created in `[from, to)`.
3. **Refusals**, each with its reason and the IDs that cause it:
   - anything an active job (queued, running, paused, stalled) uses or makes: its input or output versions, the lineage it trains into, the version it starts from;
   - a dataset version that any model version or study was trained or tuned on, listing them (the owner's choice: refuse, and never delete what was not selected). A refusal climbs to every selected ancestor, since deleting an ancestor would orphan the refused version; what remains to delete is always a set of whole subtrees. A version's own review sessions and reports belong to it and go with it;
   - a dataset whose versions are refused, or that model lineages were trained on: a dataset goes whole or not at all;
   - a model version loaded for inference or that an active run starts from (REG-2.8, retention's `in_use`); a version that a fine-tune in another lineage started from; a lineage's base on its own (it goes only with the whole lineage);
   - a job that is not finished (completed, failed or cancelled);
   - a pretrained model a running job uses, or that inference is answering with at that moment.
4. **What is kept, and how references change.** A job's results stay: `created_by_job_id`, `model_versions.job_id`, `weights_deleted_by_job_id`, `eval_reports.job_id` and a deep trial's `study_trials.job_id` become null, and the UI says "deleted job". Host telemetry rows (`resource_samples`, their one-minute averages) stay, with the job's ID cleared; the job's own process samples go. A study goes with its own job, with its trials; a model version that was its best keeps its row with `study_id` null. Deleting a model version re-links the versions after it to its parent, so every chain still reaches the base; a study naming it as best gets null.

### Order and crash safety

5. **Rows first, then files, then the blob sweep.** The rows go in one transaction, in foreign-key order, so a crash leaves either all of them or none. Then the files: manifests, job folders (logs, spools, checkpoints, compact rows), registry folders (under each lineage's lock, INV-16), pretrained folders. Then the sweep. A crash after the commit leaves only files nothing refers to, which the next purge's sweep removes; INV-02 and INV-04 hold throughout. This is NFR-15's intent in the other order: retention updates a row after its files go because the row *stays* and must say what is on disk; here the row goes, and a row without its files would break INV-02.
6. **Inference forgets what it held.** Before a pretrained model's files go, the job asks `inference` to release it: the LLM is unloaded and its Ollama copy deleted, a cached embedder or CLIP text tower dropped. If inference is answering with it, the purge refuses it ("busy") rather than wait.

### The blob sweep

7. **Mark and sweep, bounded by the files on disk.** List the blob files under `blobs/sha256/` (with their sizes and modification times). Mark those named by any remaining manifest's `sha256` or `derived_sha256` column (streamed a few columns at a time, `pre_buffer=False`), by any 64-hex value in its metadata (vocabulary, RAG index), and by the `preprocess` derivations whose input blob is marked. Memory is bounded by the number of files, not the number of rows: a 2-million-row table's record hashes are looked up, never stored.
8. **Derivations of gone content go too.** Rows of the image-keyed kinds (`phash`, `preprocess`, `caption`, `clip_score`, `clip_image_embedding`) whose input blob no remaining manifest holds are deleted first, so their outputs are not kept alive by a cache for content that no longer exists. `text_embedding` is keyed by a text hash, not a file, and stays.
9. **Never a blob a job is about to use.** A job writes blobs before its manifest exists, and an ingest may reuse an old blob. So the sweep deletes only unmarked files older than its own start and older than the start of every active job, and `BlobStore` refreshes a blob's modification time when it reuses one, so a job starting during the sweep protects what it reuses. Each file's time is read again just before it is deleted.

### Chats, the model picker, the downloaded models

10. **Chats** need no job (no files): `POST /chat/sessions/delete` deletes the sessions given by ID, or every session last updated in a time range. Messages go with them (the existing cascade); `inference_requests` stay, with the session set to null, as the NFR-6 record.
11. **The chat model picker** (UI-1.1's slice): `POST /chat` takes an optional `model`, a catalog name of role `llm` that is pulled; `GET /chat/sources` lists them. The inference adapter switches models only between answers, inside its one-answer slot: it unloads the current one back to the card's baseline, then builds and loads the chosen one. ADR-0021's lease, VRAM check and unload rules apply per model. No new model is downloaded in M12c.
12. **Downloaded models are listed** by `GET /pretrained-models`: each catalog entry with its role, what uses it, revision, licence, catalog size, the bytes on disk, and whether it is pulled and verified (the stamp file). Removing one is a purge target (rule 1), which names what stops working until it is pulled again.

### Invariants

13. INV-15 becomes: *model-version rows are never deleted by retention; only a purge the owner confirmed removes them* (REG-3.1). INV-13 gains: *the base goes only with its whole lineage*.

## Consequences

- **Gained:** any dataset, version, job, model or chat can be removed, with the space it held, and the warning shows exactly what goes and what does not before anything happens.
- **Lost by design:** a deleted job's logs and events, a deleted version's rows; a model whose dataset version is deleted could not be re-trained, which is why that is refused rather than allowed.
- **A sweep reads every remaining manifest's hash columns.** On the current data that is seconds; it runs only when versions were deleted.
- **Not undoable.** There is no trash: the confirmation is the safety, with a typed name for whole datasets and lineages, as SCR-11's retention dialog already asks.

## Alternatives considered

- **A trash, with a delayed real delete.** Safer against mistakes, but doubles every list and query (deleted or not), and the owner's goal is to free space now. The typed confirmation and the dry run cover the risk.
- **Database cascades (`ON DELETE CASCADE`).** Simpler code, but a careless delete of one version would silently take models, reports and jobs with it; refusing with reasons keeps every deletion visible in the plan.
- **A blob table with reference counts.** Exact and cheap to sweep, but every stage that writes a manifest would have to keep the counts right, a migration of every existing manifest, and a new invariant to break. Mark and sweep needs no change to any writer except the reuse timestamp.
