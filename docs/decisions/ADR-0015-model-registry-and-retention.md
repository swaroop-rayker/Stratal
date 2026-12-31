# ADR-0015 — Model registry and weight retention

**Status:** Accepted by the owner on 2026-11-17, as proposed (M8). Addendum A (parents of fine-tuned versions) accepted by the owner on 2026-11-20 ("Approve both"). Addendum B (adapters on a pulled base, for every base) accepted by the owner on 2026-12-04 ("Approve as proposed").

## Context

- REG-1.1, REG-1.2, REG-2.1 to REG-2.11, NFR-8, NFR-14, NFR-15; BUG7 (data bloat from training). The owner's decision 6: retention settings live in the database and are edited on SCR-14 (OC-9).
- DATA_MODEL §9 planned the tables: `model_lineages`, `model_versions`, `checkpoints`, `pins`, `retention_settings`.
- In-run checkpoints are defined by ADR-0014: one per running or paused job, in `jobs/<job_id>/checkpoints/`.
- Dataset versions are immutable and content-addressed (ADR-0004). Weights are neither: a run's result depends on hardware nondeterminism, and retention must be able to delete them.

## Decision

1. **A lineage is one model on one task.** It is created by the first run of a model spec on a dataset type, and holds:
   - **the base version:** the initial weights, saved before the first step (REG-2.1: "the initial weights of a from-scratch model"); never deleted by retention;
   - **one version per run:** `partial` while its run is paused, `trained` when it completes (REG-1.2). A run starts from the base or from a chosen version, recorded as the new version's parent.
2. **Every version records what made it** (REG-1.1): the resolved config and its hash, the dataset version, the job, metrics, the parent, and the weights' path, size and status (`present`, `deleting`, `weights_deleted`). IDs look like `mv_` and 12 hex characters.
3. **Weights are safetensors** with the model spec in JSON beside them, under `registry/<lineage>/<version>/`. Nothing in the registry is pickled (NFR-8).
4. **Retention is a job of kind `retention`** on the CPU queue. It runs after every completed run and on demand, with a dry run that changes nothing (REG-2.9). Per lineage it keeps:
   - the base;
   - the latest trained version;
   - the `keep_intermediate` most recent versions before it (global, overridable per lineage: REG-2.3, REG-2.4; `all` keeps everything);
   - pinned versions (REG-2.5);
   - any version in use: by a queued, running or paused job, loaded in the inference service, or the parent of another version's adapter (REG-2.8; adapters come in phase 4). Trying to delete one is refused and logged.
5. **A delete is atomic per version** (NFR-15). The job marks the version `deleting` and commits; removes its files; then sets `weights_deleted` with the bytes freed and commits again. A crash between the two leaves a `deleting` row, which the next retention run finishes. Metadata is never removed (REG-2.7), so a version whose weights are gone still shows its metrics and offers "re-train", which starts a run with its exact config and dataset version.
6. **Every deletion is an event** with the version and bytes freed (REG-2.9), so it appears in the job's activity log and in the history.
7. **Lowering `keep_intermediate` asks first** (REG-2.10). Saving a smaller N returns the plan: the versions that would go and their sizes. It is applied only when the owner confirms that plan; if anything changed in between, the confirmation is refused and a new plan shown.
8. **Disk use per lineage is measured on disk** (REG-2.11), split into base, latest, intermediate, pinned and checkpoints, and compared with the registry's own figures. NFR-14's bound (base + latest + one in-progress checkpoint, with N = 0) is the M8 disk-audit test, which is also BUG7's guard.

## Alternatives

| Option | Why not |
|---|---|
| Content-addressed weights, like dataset blobs | Two runs never produce identical weights, so nothing would be shared; deletion would need reference counting |
| Delete the metadata first | A crash would leave files no row points to: orphans NFR-15 forbids |
| Delete files without a `deleting` mark | A crash would leave a row pointing at missing files that still says `present` |
| Settings in `configs/retention.yaml` | The owner chose the database and SCR-14 (OC-9) |

## Consequences

- With default settings a lineage holds at most two weight files plus one checkpoint per active run.
- "Re-train" reproduces a deleted version's inputs exactly; its metrics match within NFR-4's tolerance, not exactly.
- Retention needs the inference service to report what it has loaded (ADR-0016).

## Addendum A — Parents of fine-tuned versions (RUN-1.10, REG-2.8), proposed 2026-11-20

**Status:** Accepted by the owner on 2026-11-20 ("Approve both"), as proposed, with ADR-0014's Addendum A (M11, kickoff K3 and K9).

### Context

- From M11 a run can start from a trained version (`init_from`, ADR-0014 Addendum A). Its version's parent can then be a trained version, possibly in another lineage, rather than its lineage's base.
- REG-2.8 says retention never deletes weights "in use by a running/queued job" or "the parent of an existing adapter/fine-tune". The owner's K9 reads the second as: a version is protected while it is the parent of a version that has weights.
- As built, two gaps and one difference:
  - **In use** is read from version rows whose job is active (`retention.in_use`). A fine-tune job that is queued, or a deep study between trials, has no version row yet, so its `init_from` is not protected.
  - **The parent rule** blocks a version with *any* child row (`policy.plan_lineage`, `children`). Metadata is never deleted (REG-2.7), so a version fine-tuned from even once would be kept forever. That is stricter than K9.
  - The children are already found across lineages, which a cross-lineage parent needs.

### Decision

1. **A version's parent** is its run's `init_from` when given, otherwise its lineage's base (rule 1 as before). The parent may be in another lineage.
2. **In use, widened (REG-2.8a).** On top of today's reasons, a version is in use when it is:
   - the `init_from` of a train job that is queued, running, paused or stalled, read from the job's stage config, so it holds before the job has a version row;
   - the `init_from` of a deep study that is running, read from the study's base, so it holds between trials.
3. **Parent rule, as K9 (REG-2.8b).** A version is blocked as a parent while at least one child has weights: `present`, `deleting`, or a `partial` child, whose weights are its run's checkpoint. A child whose weights are deleted no longer holds its parent. The refusal names the children that hold it, as now.
4. **Re-training a fine-tuned version (REG-2.7).** *Re-train* repeats the version's exact config, `init_from` included. If the parent's weights are gone too, the re-train is refused with `weights_deleted`, naming the parent, and the action says to re-train the parent first. A version re-trained that way matches within NFR-4's tolerance, not exactly, as every re-train does (Consequences, above).
5. **A lineage founded by a fine-tune** has the run's starting weights as its base (ADR-0014 Addendum A rule 6). A base is never deleted (rule 4), so that lineage's own runs never need the parent again. Its first version still names the parent, which rule 3 then protects only while that version keeps its weights.

### Alternatives

| Option | Why not |
|---|---|
| Keep today's rule (any child protects its parent) | Every fine-tuned-from version would be kept forever, since metadata is never deleted; disk use would grow with no way to free it |
| Delete a parent freely once its job ends | A child's *Re-train* and a queued fine-tune would find no weights; REG-2.8 forbids it |
| Pin the parent automatically | Pins are the owner's own choice (REG-2.5); an automatic pin would outlive its reason |

### Consequences

- `retention.in_use` and the facts given to `policy.plan_lineage` change; no schema change. The dry run (REG-2.9) shows the new reasons, e.g. "in use: job_0103 starts from it" and "parent of mv_… (weights present)".
- `test_REG_2_8_*` gains: a queued fine-tune's parent is blocked before the job starts; a parent whose only child's weights were deleted is deleted; a cross-lineage parent is blocked. `test_RUN_1_10_*` covers rule 4's refusal.
- With the default `keep_intermediate = 0`, fine-tuning the latest version and training again leaves the parent deletable once the child that holds it is gone.

## Addendum B — Adapters on a pulled base, for every base (REG-1.3, REG-2.8; M14 K10), proposed 2026-12-04

**Status:** Accepted by the owner on 2026-12-04, as proposed ("Approve as proposed"). It applies M14's K10 (approved 2026-12-02). Most of K10 was built early, for QLoRA, by [ADR-0014](ADR-0014-training-jobs.md) Addendum B rules 12 and 13 (M13b). This addendum makes those rules the registry's, for any pulled base, and adds what SD 1.5's LoRA brings: adapters used by generation. Imported adapters (IMG-1.4) are ADR-0027's (not yet written).

### Context

- **Built in M13b** (migration `af86e8281ea3`): `model_versions.weights_kind` (`full`, `adapter`, `pulled`) and `base_model` (`<catalog name>@<revision>`), with their checks; a `pulled` base row whose `weights_path` points into `models/` and counts for nothing on the lineage's disk; `adapter` versions holding only PEFT's files; the purge's refusal to remove a pulled model while adapters on it hold weights; `/predict` refusing adapters (`adapter_not_servable`).
- **Already general:** the purge's refusal and the disk report match the base by name and revision, not by model.
- **Still written for the LLM:** `/predict`'s message says "an adapter of the LLM"; ADR-0014 Addendum B states the rules for QLoRA only.
- **New with M14** ([ADR-0026](ADR-0026-image-generation-and-lora.md)): SD 1.5 LoRA lineages; a `generate` job or an `img_compare` report may use an adapter while it runs; `sd-1.5` is the second pulled base.

### Decision

1. **Every pulled base works the same way.** A lineage trained on a pulled model (role `llm_base` or `image_gen`) has a `pulled` base row: `weights_kind = pulled`, `base_model` its name and revision, `weights_path` its folder under `models/`. Each run's version is an `adapter` holding only the adapter's files (REG-1.3.AC1: MBs). ADR-0014 Addendum B rules 12 and 13 are this rule for QLoRA.
2. **Lineages** are keyed by base model and revision, the stage (`qlora`, `lora`) and the dataset's slug, and named "<base display> · <method> · <dataset>": "Qwen3-1.7B · QLoRA · dolly15k", "SD 1.5 · LoRA · coco10k".
3. **In use, widened again (REG-2.8a).** On top of Addendum A rule 2, an adapter version is in use while:
   - a `generate` job that names it (`adapter_version_id`) is queued or running;
   - an `img_compare` report job on it is queued, running or paused.

   Retention and the purge refuse to delete its weights then, naming the job.
4. **The pulled base is the adapters' parent (REG-2.8b).** Removing a pulled model (REG-1.5) or purging it is refused while any `adapter` on it has weights `present`, `deleting`, or is a `partial` run. The refusal names the adapters. A lineage's purge removes its rows and adapter folders, never `models/`. (As built for QLoRA; now stated for every base.)
5. **An adapter is used only on its exact base.** Generation, `img_compare` and *Re-train* check the adapter's `base_model` against the catalog's current entry for that name. If the catalog's revision has changed (a new pin, pulled again), the adapter is refused with `validation_error` at `loc: ["adapter_version_id"]`, naming both revisions; the adapter itself is kept.
6. **`/predict` refuses any adapter or pulled base** with `adapter_not_servable`, and its message names what the base is used through: chat for an `image_gen` base ("use Generate with this adapter"), nothing yet for `llm_base` (ADR-0014 Addendum B rule 17).
7. **Disk use (REG-2.11):** a lineage counts its adapters and checkpoints; its pulled base shows as "pulled, <size>, shared" and is not added. The `encode` cache (ADR-0026 rule 11) is counted under the split version it was made from, not the lineage, since several lineages may share it.
8. **Retention (REG-2.1, REG-2.2)** treats adapter versions like any other version: the latest is kept, intermediate ones follow `keep_intermediate`, pins hold. A `pulled` base is never deleted by retention, and its files are not the registry's anyway.
9. **Generated images do not hold an adapter.** Deleting an adapter's weights leaves the generations made with it; their row keeps the adapter's name (ADR-0026 rule 27).

### Alternatives

| Option | Why not |
|---|---|
| Copy the base into each lineage | 2 to 4 GB per lineage; REG-1.3 forbids it |
| Merge the LoRA into the base for each version | A full copy again, and the adapter's few MB lost |
| Protect a pulled model by pinning it | Pins are the owner's own choice (REG-2.5) and name versions, not files under `models/` |
| Let a generation keep the adapter alive after it ends | A finished image does not need the weights; only a running job does |

### Consequences

- No schema change: M13b's migration already has the columns and checks. `retention.in_use` reads two more job kinds; `/predict`'s message and the lineage naming become general.
- `test_REG_1_3_*`: an SD 1.5 adapter version is MBs with no copy of the base; `test_REG_2_8_*` gains: a queued generation's adapter is blocked; SD 1.5's removal and purge are refused while an adapter on it has weights; an adapter of another revision is refused by generation.
- SCR-11 shows an adapter as "delta on SD 1.5 @451f4fe · 6.4 MB" (M14's K13, with its G1 and G2).

## Addendum C — Builder-model adapters and `adapter_eval` guards (RUN-1.13, EVAL-1.5; M20), proposed 2026-12-30

**Status:** Accepted by the owner on 2026-12-30 ("approved") alongside [ADR-0034](ADR-0034-adapters-and-external-models.md).

### Decision

1. **Builder-model adapters (`RUN-1.13`).** A LoRA fine-tune on a trained builder model (`GraphSpec` v1/v2 `> 1 M` params) registers as `weights_kind = "adapter"`, `parent_version_id = parent.id`, and `base_model = f"version:{parent.id}"`. This satisfies `ck_model_versions_base_model_named` without changing `model_versions`, stores only adapter weights (+ reset head if `reset_head=true`) under `registry/<lineage>/<version>/` (`REG-1.3`), and engages `REG-2.8b` so retention and purge refuse deleting the parent's weights while any adapter child has weights `present`, `deleting`, or `partial`.
2. **In-use guard for `adapter_eval` (`REG-2.8a`).** `retention.in_use` treats an adapter version (and its parent version for builder LoRA) as in use while an `adapter_eval` or `adapter_predict` job naming it is queued, running, paused, or stalled.
3. **Pulled-model removal guard (`REG-1.5`).** Existing `base_model == f"{model.name}@{model.revision}"` checks automatically cover `encoder_base`, `vision_base`, and `seq2seq_base` adapters; builder adapters (`version:<mv_id>`) never block pulled-model removal.

## Addendum D — Remote full-weight models, data/weights packs purge, and remote evaluation provenance (RUN-1.14, EVAL-1.6, DATA-1.6, REG-1.8; M21), accepted 2026-12-31

**Status:** Accepted by the owner on 2026-12-31 ("Approved") alongside [ADR-0035](ADR-0035-remote-compute.md).

### Decision

1. **Remotely trained full-weight models (`RUN-1.14`, `REG-1.8`).** A builder network (`GraphSpec` v1/v2) trained or fully fine-tuned remotely registers in the same `model_lineages` entry a local run would create, with `weights_kind = "full"`, `remote_run_id = row.id`, and its verified safetensors weights stored under `registry/<lineage>/<version>/`. Retention (`REG-2.1`–`REG-2.8`), pinning, and deletion (`REG-3.1`) treat it identically to a locally trained full-weight version.
2. **Oversized remote-only models.** A remotely trained model whose estimated VRAM exceeds local `5,100 MiB` (`NFR-1`) still registers after passing import checks 1–7 (`REG-1.8`, including 0-VRAM `torch.device("meta")` tensor name & shape verification) and records `smoke_skipped: "exceeds_local_vram"` in its version `metrics`. Local `/predict` or local fine-tuning refuses it cleanly with the existing VRAM-budget error, while SCR-11 offers *Score remotely…* (`EVAL-1.6`) and *Export weights pack…* (`DATA-1.6`).
3. **Pack lifecycle and purge (`DATA-1.6`, `DATA-3.6`, `REG-3.1`).** `data_packs` rows reference `dataset_version_id` (data packs) or `model_version_id` / `external_model_name` (weights packs) with `ON DELETE SET NULL`. Purging a dataset version, model version, or explicitly purging `packs: "all"` deletes the pack zip under `/data/packs/` while retaining the `data_packs` metadata row with `pack_path = NULL` (mirroring `remote_runs`, ADR-0027 rule 10). Active pack export jobs guard the underlying dataset/model version via `in_use`.
4. **Remote evaluation provenance (`EVAL-1.6`).** Remote evaluation reports persist in `eval_reports` (linked to `version_id` and `model_version_id`) with `report["provenance"] = {"computed_remotely": True, "remote_run_id": ..., "gpu": ..., "versions": ..., "spot_check": {...}}`. No separate evaluation table is introduced; SCR-06 and SCR-11 read `report.provenance.computed_remotely` to render provenance and spot-check badges.
