# ADR-0014 — Training jobs: checkpoints, pause and resume, device choice

**Status:** Accepted by the owner on 2026-11-17, as proposed (M8). Addendum C (QLoRA set up by the user) accepted 2026-12-23. Addendum A (fine-tuning, RUN-1.10) accepted by the owner on 2026-11-20 ("Approve both"). Addendum B (QLoRA, LLM-5.1, M13b) accepted by the owner on 2026-12-03 ("Approve as proposed").

## Context

- RUN-1.1 to RUN-1.9 (phase 2), NFR-4, NFR-5 (N = 10 minutes), NFR-8. The owner's M8 kickoff decisions: CIFAR-10 for the CNN; checkpoints every epoch and at least every 5 minutes; pause at 83 °C, resume below 75 °C; stall after 300 s; pause for pipeline jobs too (OC-8); CPU training in a `worker-cpu` image with an `ml-cpu` extra.
- Phase 1 already has: jobs with validated state transitions (`running → paused`, `paused → queued` and `stalled` exist but are unused), one child process per stage under a supervisor (ADR-0003), a Redis control flag that the child checks (used for cancel), heartbeats and a watchdog, the GPU lease and the 0.85 cap (ADR-0006), per-stage events, telemetry and backfill (ADR-0005).
- `api`, `worker-cpu`, `monitor` and `beat` share one image without PyTorch. Only `worker-gpu` has it.
- A training run is long, stateful and not content-addressed like a pipeline stage: resuming it needs more than a cache.

## Decision

1. **Training is a job kind, `train`, with one stage, `train`.** It reuses everything phase 1 built: claim, child process, heartbeats, events, telemetry, cancel, retry, backfill. The request names a labelled dataset version (a split one), a model, a training config (epochs, batch size, optimizer, learning rate and schedule, seed) and a device (`auto`, `cpu` or `gpu`).
2. **Models come from a factory.** `build_model(spec, input_shape, num_classes) -> torch.nn.Module`. In M8 the specs name reference models in code (`mlp`, `small_cnn`); from M9 the builder's specs compile through the same function.
3. **Labelled images come from class folders.** Ingest gains `label_from: folder`, which records the first path component as the row's `label` (CIFAR-10's `airplane/…`). Pipelines become type-specific: a labelled-images dataset runs `ingest → clean → preprocess → split`, with no caption or CLIP stages, and the split stratifies by the existing `source_folder` key, which is the class. CIFAR-10's own train/test split, kept in each file name, is recorded but not used: Stratal's split, with its leakage check, is the one every phase uses. (This is the labelled-images part of DATA-5.2, delivered early.)
4. **The input pipeline streams.** A PyTorch `DataLoader` reads the split's rows from the manifest and the preprocessed images from the blob store, decoding in worker processes whose number is derived from the container's memory limit (ADR-0007 rule 4). No tensor cache is built unless spike S-08 shows decoding is the bottleneck.
5. **Checkpoints are complete and safe.**
   - **Contents:** model, optimizer and scheduler state; epoch and position within it; the random states (Python, PyTorch CPU and CUDA); metrics so far. Tensors go in a `safetensors` file, everything else in a JSON file beside it; nothing is pickled (NFR-8).
   - **Cadence:** at the end of every epoch, and between steps whenever 5 minutes have passed since the last one (NFR-5's 10 minutes, with margin).
   - **Writing:** to a temporary name, then renamed, so a crash leaves the previous checkpoint intact. Only the latest is kept, in `jobs/<job_id>/checkpoints/` (REG-2.6).
   - **Exact resume:** each epoch's data order is a permutation seeded by (seed, epoch), so a resume replays the remaining batches in the same order. cuDNN's fastest algorithms are not deterministic, so a resumed run matches an uninterrupted one within NFR-4's tolerance, not bit for bit; deterministic mode is a config option, off by default.
6. **Pause is cooperative, for every job.** `POST /jobs/{id}/pause` sets the control flag to `pause`. A training child checks it between steps, writes a checkpoint and exits with a new exit code; the supervisor moves the job to `paused`. A pipeline stage checks it at its existing safe points (between batches) and exits the same way; its caches hold the work done (OC-8). `POST /jobs/{id}/resume` moves the job `paused → queued` and requeues the stage, which starts from the checkpoint or the caches.
7. **The watchdog takes two new actions.**
   - **Heat (RUN-1.6):** when the GPU temperature reaches 83 °C during a GPU job, it requests a pause with the reason `thermal`; when it falls below 75 °C, it resumes jobs paused for that reason, and only those.
   - **Stall (RUN-1.7):** a running stage whose last progress is older than 300 s, while its heartbeat is fresh, becomes `stalled`; progress returning moves it back to `running`. Long silent phases (model loading, hashing a version) emit progress or activity at least every minute so they are not mistaken for a hang.
8. **Device choice (RUN-1.9).** `cpu` and `gpu` are used as given. `auto` uses the GPU unless the model is small (under 1 M parameters by default): then the stage, which starts on the GPU worker, times 20 steps on each device, records both timings on the run, and continues on the faster one. If that is the CPU, the job hands itself to the CPU queue through a checkpoint. The result is cached by (model spec, input shape, batch size), so the next identical run skips the benchmark.
9. **Live metrics (RUN-1.8)** are progress events at most once a second: loss, accuracy, learning rate, gradient norm, step time, samples per second; and one event per epoch with validation loss and accuracy. VRAM and RAM come from the existing telemetry. EVAL-1.2's full metric sets replace accuracy when the owner writes them.
10. **Owner units.** VRAM manager v2 (RUN-1.4): load a model and its optimizer under the cap, unload back to baseline. Training out-of-memory (RUN-1.5): fail cleanly with a suggested batch size; training never halves its own batch, because that would change the run's results (ADR-0006 rule 5). Stubs, strict expected-failure tests and fakes come first.
11. **Images and queues (decision 3).** A new `worker-cpu` build target installs the `ml-cpu` extra: PyTorch's CPU build in M8; scikit-learn, skops and Optuna join it in M10. `api`, `monitor` and `beat` keep the image without ML libraries. The lockfile resolves the CPU and CUDA builds of PyTorch as conflicting extras, each from its own index.

## Alternatives

| Option | Why not |
|---|---|
| Pickled `torch.save` checkpoints | Unsafe to load (NFR-8); safetensors plus JSON loads no code |
| Keep the last N checkpoints | REG-2.6 keeps only the latest; NFR-14 bounds disk use to one in-progress checkpoint |
| Halve the batch on out-of-memory, as captioning does | Changes the optimisation and so the result; the owner should choose the new size |
| Decide `auto` in the API | The API has no PyTorch; a benchmark needs both devices |
| Use CIFAR-10's own train/test split | Bypasses Stratal's split, its stratification and its leakage check; comparisons with published accuracy are approximate either way |

## Consequences

- One runtime for pipelines and training: what phase 1 proved (kill tests, backfill, sleep handling) applies to training unchanged.
- A crash loses at most 5 minutes of training plus a restart.
- `worker-cpu`'s image grows by about 700 MB installed (the CPU wheel is about 200 MB).
- The `stalled` state is used for the first time; the M6 screens already have its colour and icon.
- Spike S-08 checks the numbers this ADR assumes: step time on each device, peak VRAM and RAM, checkpoint size and save time.

## As built (2026-11-18)

- Rule 8: the move to the CPU queue happens before any training step, so it needs no checkpoint: the stage asks for a handoff (exit code 5) and the supervisor requeues it on the CPU queue. The benchmark result is cached in `cache/device_choice/` on the data volume.
- Rule 11: the `worker-cpu` image is 1.97 GB, not about 700 MB more than `api`'s 650 MB: PyTorch's CPU build also brings sympy and networkx. The download itself was 200 MB.

## Addendum A — Fine-tuning a trained version (RUN-1.10), proposed 2026-11-20

**Status:** Accepted by the owner on 2026-11-20 ("Approve both"), as proposed, with ADR-0015's Addendum A, its retention half (M11, kickoff K3 and K9).

### Context

- RUN-1.10: a run may start from a registered trained version (`init_from`), on the same or another split of the same dataset type, optionally with chosen layers frozen. AC1: it starts at that version's exact weights (its first validation loss equals the parent's on the same data) and registers with it as parent. AC2: frozen layers are unchanged, the others change. AC3: an output or input mismatch is refused before the run, naming it, unless `reset_head: true` re-initialises only the locked head.
- The owner's K9 (M11 kickoff): the lineage follows its key; a frozen layer stays in eval mode; the optimizer starts fresh; one validation pass before step 1 (epoch 0); tables reuse the parent's fitted preprocessing; texts need the identical vocabulary; classical models are refused; in a study `init_from` is fixed. SCR-09 v2 passed Gate 2 with this design (APPROVALS, 2026-11-20); its mockup calls `POST /jobs/validate`.
- As built so far: every run loads its lineage's base right after building the model (`_attach_lineage`); a lineage is keyed by spec identity, dataset slug, input and classes (ADR-0015 rule 1); compiled graphs name parameters `nodes.<id>.…` and `head.…` (ADR-0017 rule 8); M8's reference models are `nn.Sequential`s whose last `Linear` is the head; a table's fitted preprocessing is saved beside the weights (ADR-0019); registered weights are the last epoch's, and `metrics.val_loss` is that epoch's.

### Decision

1. **Three new fields in `TrainConfig`**, so they are part of the config and its hash (NFR-4):
   - `init_from: str | None = None`, a model version ID;
   - `reset_head: bool = False`;
   - `freeze: list[str] = []`, node IDs, stored sorted and without repeats.

   `reset_head` and `freeze` need `init_from` (freezing random weights has no use). None of the three can be tuned: a study refuses a marker on them (HPO-1.1), and a deep study with `init_from` applies the same three fields to every trial. `ClassicalConfig` gets none of them: a classical request naming `init_from` is refused with "classical models always start fresh".
2. **What can be a parent:** a `trained` version whose weights are `present`. A base, a partial version or a version whose weights are deleting or deleted is refused. Deleted weights get the existing `weights_deleted` code, with *Re-train* as the action (REG-2.7).
3. **The architecture is the parent's.** `config.model` must equal the parent's spec identity (label ignored, ADR-0017 rule 1). SCR-09 copies it; any other spec is refused.
4. **Compatibility with the chosen split** is checked by the API before a job exists (in `POST /jobs` and `POST /jobs/validate`) and again by the stage before step 1. Each rule refuses with `422 validation_error`, one entry in `errors[]` at `loc: ["config", "init_from"]` with its own `code` and a message naming both values:

   | Rule | Parent against split | `code` |
   |---|---|---|
   | Dataset type | `labelled_images`, `tabular` or `labelled_text`, equal | `init_from_type` |
   | Task | classification or regression, equal; not fixed by a reset | `init_from_task` |
   | Input | images: C×H×W equal; tables: the same columns by name, kind and role; texts: the same vocabulary (`stratal.vocab` sha256) and maximum length | `init_from_input` |
   | Output | classes equal by name and order, unless `reset_head` | `init_from_output` |
   | Spec | rule 3 | `init_from_spec` |

   A different input cannot be fixed by `reset_head`, so its message says a new model is needed.
5. **Loading.** The model is built from the spec and the seed as now; then the parent's weights are loaded with every key and shape checked. With `reset_head`, every key except the head's is loaded and the head keeps its seeded initialisation. For a graph the head is `head.*`; for a reference model, the last `Linear`. For a table, the parent's fitted preprocessing is loaded instead of fitted on this split's train rows (K9, a deliberate exception to ML-1.3's "fitted on the train split", recorded on the version). Categories this split has and the parent never saw go to the encoder's existing unknown slot.
6. **Lineage.** The key is computed as now.
   - **Same key** (same spec, dataset, input and classes): the version joins the parent's lineage and its base is untouched.
   - **Another key** (another dataset, or other classes with `reset_head`): a new lineage. Its base is the run's starting weights (the parent's, head reset if asked), saved before step 1 as any base is. Its note names the parent; its own `parent_version_id` stays null, as for every base.

   Either way the run's version records `init_from` as its parent, which may be in another lineage (REG-1.1). Without `init_from`, nothing changes: the parent is the lineage's base.
7. **Freezing.**
   - **Graph models only.** `freeze` names nodes that have parameters, plus `head`. An unknown ID, a node without parameters, `head` together with `reset_head` ("a reset head must train") or every parameterised node and the head ("nothing would train") is refused with `code: freeze_invalid` at `loc: ["config", "freeze", i]`.
   - **Reference models are not frozen.** They have no node IDs, only numbered layers, so their `freeze` must be empty (`freeze_unsupported`). They can still be fine-tuned and have their head reset. SCR-09 shows no freeze list for them. (The low-fi left this "to confirm"; this is the proposal.)
   - **What frozen means.** A frozen node's parameters have `requires_grad = False` and are left out of the optimizer, and the module is held in eval mode even while the rest trains. Its BatchNorm statistics and its dropout are therefore fixed too (AC2 checks its parameters and its buffers).
8. **The optimizer and schedule start fresh.** The registry keeps no optimizer state, and none is wanted (K9). The optimizer is built over trainable parameters only, so weight decay and Adam's moments touch only those. The schedule runs over this run's epochs.
9. **Epoch 0 (AC1).** With `init_from`, the stage evaluates the validation split once before step 1. It records the result in the history as epoch 0 and emits "Epoch 0, before training: val loss 0.7004 (the parent's on its own split: 0.7004)". With `reset_head` or another split there is nothing to compare, and the message says so. `test_RUN_1_10_*` checks AC1 on the parent's own split with no reset and no freeze: equal within 1e-4, since evaluation runs in eval mode and the parent's figure is rounded to 5 decimals.
10. **Resume.** A paused or recovered run resumes from its checkpoint, not from the parent. The parent is read only before step 1; ADR-0015's Addendum A keeps it on disk until then.
11. **Memory (ADR-0017 rule 7).** `POST /model-specs/validate` and `POST /jobs/validate` take the freeze list. Weights count for every parameter; gradients and optimizer state count only for trainable ones. Activations are counted as before. That over-counts a frozen prefix, whose activations autograd does not keep, so the estimate stays on the safe side.
12. **`POST /jobs/validate`** takes the body of `POST /jobs` and creates nothing. It returns:
    - `checks`: one entry per rule 4 row, `{rule, ok, parent, here, message}`;
    - `lineage`: `{id, name, joins}`, where `joins` is false when the run founds a lineage;
    - `memory`;
    - `trainable_parameters` and `frozen_parameters`.

    Problems come back in `checks`, not as a 422, so SCR-09 can show every line at once. `POST /jobs` still refuses with the 422 of rule 4.
13. **Studies (ADR-0018).** A deep study's base run may carry `init_from`, `reset_head` and `freeze`. Each trial loads the parent instead of its lineage's base (`_attach_trial`), and the study's best trial registers by rule 6 with the parent recorded. A classical study cannot carry them (rule 1).

### Alternatives

| Option | Why not |
|---|---|
| `init_from` on the request, outside `TrainConfig` | It changes the result, so it belongs in the config and its hash (NFR-4), like the seed |
| Take the spec from the parent and omit `model` | `POST /jobs` would accept two shapes of request; copying it keeps one shape and still lets the API refuse a changed spec |
| Refit a table's preprocessing on the new split | The weights were learnt for the parent's scaling and encoding; refitting would shift every input under them (K9) |
| Load the parent's optimizer state | Not stored (ADR-0015 keeps weights only); fresh state is the usual fine-tuning practice |
| Freeze reference models by layer index | Indices are not stable names and appear nowhere in the UI; reference models are M8's fixtures, and graph models cover the use |
| Allow a task change with `reset_head` | Regression and classification differ in loss, metrics and head width; a new model is clearer |

### Consequences

- No migration: the three fields live in the configs already stored as JSON (`job_stages.config`, `model_versions.config`). DATA_MODEL.md's note on `model_versions.parent_version_id` changes, and the base's note gains the fine-tune case.
- API.md gains the three fields, `POST /jobs/validate`, the codes `init_from_type`, `init_from_task`, `init_from_input`, `init_from_output`, `init_from_spec`, `freeze_invalid` and `freeze_unsupported`, and the epoch-0 history entry.
- `test_RUN_1_10_*`: AC1 (epoch 0 equals the parent's val loss; the parent recorded); AC2 (frozen parameters and BatchNorm buffers unchanged, the others changed); AC3 (each mismatch refused naming both values; `reset_head` re-initialises only the head); plus rule 4's table and text cases, a study with `init_from`, and a resume that does not reload the parent.
- SCR-09 v2's fine-tuning part is built and checked at Gate 3; SCR-11 v2 shows the parent and *Fine-tune…*.

## Addendum B — QLoRA of the LLM (LLM-5.1, M13b), proposed 2026-12-03

**Status:** Accepted by the owner on 2026-12-03, as proposed ("Approve as proposed"). Written from spike [S-12](../spikes/S-12-qlora.md) (2026-12-02). Amends [ADR-0015](ADR-0015-model-registry-and-retention.md) for adapters and pulled bases (rules 9 to 13), which M14's ADR-0015 Addendum B then extends to SD 1.5; and [ADR-0022](ADR-0022-corpora-and-retrieval.md) rule 2 (the pairs' adapter, rule 3).

### Context

- **LLM-5.1 (P2):** QLoRA fine-tuning of the LLM on instruction pairs. AC1: the held-out loss improves over the base's.
- **Decided on 2026-12-02:**
  - the data is databricks-dolly-15k;
  - the base is `qwen3-1.7b`'s bf16 safetensors (role `llm_base`), pulled and verified;
  - peft 0.21.3, accelerate 1.16.0 and bitsandbytes 0.50.2;
  - Stratal's own training loop, not TRL;
  - the held-out loss and the VRAM handling are the owner's units.
- **What S-12 measured** (RTX 4050, `worker-gpu` at 2,650 MiB):
  - the 4-bit load takes 1,266 MiB on the card and 650 MiB of host memory;
  - 512 tokens per step at rank 8 peaks at 4,610 MiB (NFR-1 counting) with the embeddings kept in bf16, against 5,270 MiB with PEFT's fp32 preparation;
  - a step takes 0.39 s;
  - host memory peaks at 1.6 GB;
  - more than 512 tokens per step runs out of memory: the 151,936-word vocabulary's logits are the cost;
  - adapter and 8-bit optimizer checkpoints reload exactly, and a resume matches within tolerance;
  - dolly's pairs have a median of 116 tokens, and 93.7 % fit in 512.
- **The pairs' adapter** (`qwen_chat_format`) lacks the empty `<think>\n\n</think>\n\n` that Qwen3's template writes before an answer when thinking is off, which is how Ollama serves it (S-12).
- **What exists:** the `train` job kind and stage (rules 1 to 10), the registry and retention (ADR-0015), REG-1.5's removal of pulled models with its guards (ADR-0024), and dolly in `sources/dolly15k`, not yet ingested.

### Decision

#### The data

1. **dolly is a dataset like any other.**
   - It runs `ingest → clean_text → split` as `instruction_pairs` (DATA-5.3), with `input_field: context` and `output_field: response`.
   - The split is the default 80/10/10, by row key and seed. Its test split is the held-out set.
   - Nothing in the dataset depends on a tokenizer. Version IDs follow DATA-3.2 as usual.
2. **Token lengths are the training stage's business.**
   - Each pair is rendered and tokenized at the start of a run.
   - A pair longer than `max_tokens` (default 512) is left out, never cut, so no answer is truncated.
   - How many were left out, per split, is in the run's events and metrics ("Left out 813 of 12,008 train pairs over 512 tokens").
   - The test split uses the same rule, and the base's loss is computed on the same pairs.
3. **Rendering is the model's own template**, with `enable_thinking=False`, from the pulled tokenizer.
   - `qwen_chat_format` (ADR-0022 rule 2) is corrected to write the empty think block, so SCR-03's displayed `chat_format` is what the model is trained on and served with.
   - A test checks it against the tokenizer's template.
   - `chat_format` is made when rows are read, not stored, so no version ID changes.
4. **Training is on the answer only.**
   - Labels mask the user's turn and the template's tokens up to the answer. Loss is counted on the answer's tokens and the closing `<|im_end|>`.
   - The held-out loss counts the same tokens (rule 14).

#### The run

5. **QLoRA is a `train` job with its own stage, `qlora`.** `TrainRequest` gains a third choice, `qlora: QloraConfig`, beside `config` (a network) and `classical`. It runs on the GPU queue, under the lease and the 0.85 cap, in one child process (rule 1, ADR-0006). `ROLE_STAGES["llm_base"]` becomes `("qlora",)`, so REG-1.5 refuses to remove the base while a run uses it.
6. **`QloraConfig`**, every field recorded with the run (NFR-4):

   | Field | Default | Range | Note |
   |---|---|---|---|
   | `base` | `qwen3-1.7b` | an `llm_base` model on the allow-list | read-only in M13b, since there is one |
   | `rank` | 8 | 1–64 | LoRA on every linear layer of every block (`q`, `k`, `v`, `o`, `gate`, `up`, `down`) |
   | `alpha` | 16 | 1–256 | |
   | `dropout` | 0.05 | 0–0.5 | |
   | `max_tokens` | 512 | 64–1,024 | rule 2 |
   | `token_budget` | 512 | 64–1,024 | tokens per step (rule 8) |
   | `accumulate` | 8 | 1–64 | steps per optimizer update |
   | `epochs` | 1 | 1–10 | |
   | `learning_rate` | 2e-4 | (0, 1e-2] | |
   | `schedule` | `cosine` | `constant`, `cosine` | with `warmup_steps` (default 20) |
   | `seed` | 0 | ≥ 0 | data order, dropout, LoRA's initial weights |
   | `checkpoint_every_s` | 300 | 1–3,600 | as rule 5 |

7. **The model on the card** (the owner's VRAM unit, rule 15):
   - The base loads in NF4 with double quantization and bf16 compute, straight to the GPU.
   - Its embeddings and norms stay bf16 and frozen. PEFT's `prepare_model_for_kbit_training` is not used, because it casts them to fp32 (S-12: +660 MiB, 27 % slower).
   - Gradient checkpointing is on, with `enable_input_require_grads`.
   - Only the LoRA weights train, in fp32, with bnb's `AdamW8bit`.
   - The KV cache is off.
8. **Batches by token budget, not by count** (the owner's batching, rule 15):
   - Each epoch's order is a permutation seeded by (seed, epoch), as rule 5.
   - Pairs are then grouped in that order into batches whose padded size (longest × count) stays within `token_budget`.
   - A batch is never re-sorted, so a resume can rebuild it.
   - With the default, a step holds about four median pairs. S-12's worst case, one full 512-token pair, fits.
9. **Out of memory is a clean failure** (RUN-1.5, rule 10).
   - The run fails with the suggestion to lower `token_budget` (and `max_tokens` if it is above the budget).
   - The stage never lowers it itself, because that would change the result.

#### Checkpoints and resume

10. **A checkpoint holds:**
    - the LoRA weights;
    - the 8-bit optimizer's state, flattened to safetensors keys such as `12/__bnb_optimizer_quant_state__/state1`, with its scalars in JSON (S-12);
    - the schedule;
    - the random states;
    - the epoch, the batch index and the position inside the accumulation.

    It is written every `checkpoint_every_s` and at each epoch's end, through a temporary name, and only the latest is kept (rule 5, REG-2.6). It is about 51 MB at rank 8. Nothing is pickled (NFR-8). A resume rebuilds the epoch's batches from (seed, epoch) and continues at the saved index. It matches within NFR-4's tolerance, not bit for bit: the 4-bit kernels' backward pass is not deterministic (S-12), and `deterministic: true` does not change that, so `QloraConfig` has no such field.
11. **Pause, stall, heat and sleep** work as for any run (rules 6 and 7). The model is loaded again on resume: about 5 s warm, 23 s cold.

#### The registry (amends ADR-0015)

12. **A pulled model can be a lineage's base.**
    - `model_versions` gains `weights_kind`: `full` (every version so far, the default in the migration), `adapter` or `pulled`.
    - It also gains `base_model`, the catalog name and revision (`qwen3-1.7b@70d244cc…`), required for the other two kinds.
    - A QLoRA lineage is keyed by base model and revision, the stage, and the dataset's slug. It is named like "Qwen3-1.7B · QLoRA · dolly15k".
    - Its base row is `pulled`: `weights_path` points at `models/qwen3-1.7b/<revision>`, and no weights are copied (REG-1.3).
    - Each run's version is an `adapter`. Its folder holds only `adapter_model.safetensors`, `adapter_config.json` (PEFT's layout) and the run's config, about 33 MB at rank 8 (REG-1.3.AC1).
13. **What may delete what.**
    - Retention never deletes a base (REG-2.1), and a `pulled` base's files are not the registry's anyway.
    - A lineage's purge (REG-3.1) removes its rows and adapter folders, never `models/`.
    - REG-1.5's removal of a pulled model is refused while any `adapter` version that depends on it has weights `present`, `deleting` or a partial run. This is REG-2.8b, as ADR-0015 Addendum A rule 3 reads it, with the pulled model as the parent. The refusal names the adapters.
    - Disk use per lineage (REG-2.11) counts the adapters and checkpoints. The base shows as "pulled, 3.9 GB, shared" and is not added to the lineage's total.

#### Evaluation

14. **The held-out loss** (the owner's unit; LLM-5.1.AC1).
    - It is the mean cross-entropy per answer token over every test-split pair within `max_tokens`. Tokens are summed over all pairs and divided once, not averaged per pair.
    - It is computed for the base (the adapter disabled) before step 1, and for the adapter after the last step, on the same pairs.
    - Both are stored on the version as `metrics.held_out_loss` and `metrics.base_held_out_loss`, with the token count.
    - The epoch-0 entry in the history shows the base's (as Addendum A rule 9 does).
    - AC1 holds when the adapter's is below the base's.

#### Who writes what (ADR-0012)

15. **Owner units 👤**, with stubs, strict expected-failure tests and fakes first:

    | Unit | Contract |
    |---|---|
    | `held_out_loss(model, batches) -> HeldOutLoss` (`stratal.train.qlora_eval`) | Rule 14: sums answer-token cross-entropy and counts tokens over every batch; returns the mean, the tokens and the pairs. Eval mode, no gradients; the model's train mode is restored. Tested on planted logits against hand-computed values |
    | `QloraState` open and close (`stratal.train.qlora_state`), VRAM handling | Rule 7: open loads the base under the cap, attaches LoRA, builds the optimizer, and returns the trainable count; close leaves PyTorch's allocated memory at the baseline measured before open (RUN-1.4.AC1). Out of memory becomes `training_oom_error` with rule 9's suggestion |
    | `token_batches(lengths, budget, seed, epoch) -> list[list[int]]` (same module), batching | Rule 8: every index once per epoch; no batch's longest × count over the budget; the same batches for the same arguments; a pair alone over the budget is the caller's error |

    Everything else is the agent's: the config and request, the stage around the units, rendering and masking, checkpoints, the registry columns and guards, events, the migration, and the docs.

#### Monitoring, serving, screens

16. **MON-3.1's Fine-tuning row:**
    - "Loading Qwen3-1.7B in 4-bit + LoRA rank 8 (1.27 GB)";
    - "Gradient checkpointing on";
    - "Left out 813 pairs over 512 tokens";
    - "Held-out loss of the base: 2.41 (1,032 pairs, 98,410 tokens)";
    - "Step 400/3,100 · saving adapter".

    Its metrics are loss, learning rate, VRAM headroom, step time, tokens/s and adapter size. VRAM and RAM come from telemetry as usual.
17. **Serving the adapter waits.**
    - LLM-5.1 asks for the held-out loss, not for chat.
    - `/predict` on an adapter version is refused with `adapter_not_servable` (422). It names the reason: the LLM is served by Ollama from a GGUF file, and an adapter would first need converting.
    - REG-1.4's "an endpoint for each registered model" is met by that clear refusal, not by an answer. If the owner wants answers now, the alternative is in the table below.
18. **No screen changes in M13b.**
    - A run starts through `POST /jobs` (or the CLI).
    - SCR-04's training view, SCR-07 and SCR-11 show it with the generic fields they already have: loss, step time, versions, weights size.
    - SCR-11's adapter display ("delta on Qwen3-1.7B @70d244cc", size in MB) is M14's K13 and comes with its G1 and G2.

#### Memory

19. **No limits change.** S-12's anonymous peak is 1.6 GB of `worker-gpu`'s 2,650 MiB.
    - The cgroup's own peak also counts the page cache from reading the 3.3 GB weights file, which the kernel reclaims at the limit (S-12: no limit hit, no kill).
    - The M13 scale test's "above 90 % of the limit fails" reads the cgroup peak. A QLoRA run therefore reads anonymous memory instead, and says so in its events.

### Alternatives

| Option | Why not |
|---|---|
| TRL's `SFTTrainer` with accelerate's loop | Its own checkpoints, logging and loop; pause, resume and events would have to be rebuilt around it (decided 2026-12-02) |
| PEFT's `prepare_model_for_kbit_training` | +660 MiB and 27 % slower for the same loss (S-12); its fp32 embeddings buy nothing when they are frozen |
| Cut pairs over `max_tokens` | A cut answer teaches the model to stop mid-sentence, and its held-out loss is not comparable |
| Batches by count (e.g. 4 pairs) | Four long pairs overflow the card while four short ones waste it; the budget is what the card measures |
| Loss on every token | Most of a pair is the question and the template; the adapter would be rewarded for predicting the user's words |
| Copy the base into the registry as a `full` base | 3.9 GB duplicated per lineage; REG-1.3 asks for deltas only |
| Serve the adapter in `inference` with the 4-bit base and PEFT | An answer path beside Ollama, about 1.3 GB on the card and more of `inference`'s memory; LLM-5.1 does not ask for it. Possible later, or through Ollama's adapter support once converted |
| A `qlora` job kind | A third kind for one stage; `train` with a third request shape keeps SCR-07's filters and the registry's run lookup as they are |

### Consequences

- **One migration:** `model_versions.weights_kind` (default `full`, checked against the three) and `base_model` (required for `adapter` and `pulled`). Existing rows are unchanged. DATA_MODEL §4.12 and §9's phase-4 row change.
- **API.md:**
  - `TrainRequest.qlora` and `QloraConfig`;
  - `adapter_not_servable`;
  - the pulled-model refusal now names the adapters;
  - the version row's `weights_kind` and `base_model`.
- **`qwen_chat_format`** gains the empty think block, with a test against the tokenizer's template in the GPU image.
- **Tests:**
  - `test_LLM_5_1_*`: on a tiny Qwen3 built from a config with random weights (no download), a run trains, checkpoints, pauses, resumes and registers an adapter of MBs, and the held-out loss of base and adapter is stored. Live on dolly, the adapter's loss is below the base's (AC1).
  - `test_REG_1_5_*`: the pulled base is refused while an adapter has weights.
  - `test_REG_3_1_*`: a lineage's purge leaves `models/` alone.
  - The owner's units are tested to their contracts (rule 15).
- **Time:** one epoch of dolly's train split (about 11,000 pairs within 512 tokens) is roughly 1.7 million tokens before padding, so about 25–30 minutes of GPU time at S-12's rate (an estimate). Chat is refused with `gpu_busy` meanwhile.
- **M14** reuses rule 12's columns and rule 13's guards for SD 1.5 and its LoRA (K10), and this checkpoint format for its 8-bit AdamW.

### As built (M13b, 2026-12-03)

- **Built as decided.** The owner's units were written by the agent at the owner's request (ADR-0012). Commits `79390b9` (units), `3c3fef8` (stage, registry, guards), `dc491bb` (rule 19's measure).
- **Rule 7:** transformers 5.23 deprecates `gradient_checkpointing_enable`, so `open()` calls `activation_checkpointing_enable` with the same arguments. PEFT still calls the old name internally and warns.
- **Rule 12:** the migration is `af86e8281ea3`. The base row's `weights_bytes` is the pulled model's 4,063,515,592 bytes, for the record. Lineage totals and REG-2.11's disk report count it as 0.
- **Rule 16:** the load and unload go through the VRAM manager, so they are MON-3.3 events ("Loaded Qwen3-1.7B in 4-bit + LoRA rank 8 to GPU (1.3 GB, 21.5 s)").
- **Rule 19:** `job_0204`'s process RSS peaked at 2.86 GB, and `worker-gpu`'s cgroup sat at its 2,650 MiB limit (`memory.events` `max` 22,706, no OOM and no kill). Both count the weights file's mapped pages and page cache. The stage now samples `RssAnon` at each progress report and records `peak_anon_mb`, and the finish message says what the container's peak includes.
- **Live, on dolly15k** (`ds_5f7730b1d682`, `job_0204`, defaults):
  - 11,245 train and 1,411 test pairs within 512 tokens; 749 and 88 left out.
  - 732 updates (one epoch) in 52.6 min, about 3.9 s an update, 560 tokens/s. That is twice the estimate, because real batches carry padding and lengths vary, where S-12's were packed full.
  - NFR-1 peak 2,572 MiB reserved + 90 MiB context; the GPU at 69–73 °C.
  - **Held-out loss 3.587 → 1.945** over 96,753 answer tokens (LLM-5.1.AC1).
  - The adapter `mv_a7d8c997ffb6` is 34.9 MB, its base `mv_417c84e28f49` the pulled model.
  - Much of the fall is the model learning dolly's short, direct answers; it says little about new knowledge.

### As built (Addendum C, 2026-12-23)

- `QloraConfig` gains Q1's fields; `QloraState.open` reads them, and builds a `GradScaler` with fp16 compute, which the loop uses and the checkpoint keeps (Q3). The continuation checks are ADR-0028 Addendum C's, in `train/adapter_parent.py`.
- `POST /jobs/validate` now validates QLoRA too: the same refusals as `POST /jobs` (`check_qlora`), and `qlora`: trainable parameters, VRAM, rough steps and time.
- **The estimate is S-12's worst case:** sequences packed to the budget. It gives 4,614 MiB at the defaults against S-12's 4,610. `job_0204`'s real batches peaked at 2,662 MiB (with the context), since dolly's pairs are shorter. The time assumes a mean of 140 tokens a pair and S-12's 0.39 s a step; `job_0204` took about 0.49 s a step. Both are refined after C9's measurements.
- **C9 on the real base (2026-12-23), dolly15k, 15 updates each, then cancelled.** `job_0331` with `fp4` and `job_0332` with fp16 compute both loaded and trained with finite losses (2.22 and 1.77). Each peaked at about 2,570 MiB reserved, as `job_0204`'s defaults did. The estimate stays S-12's worst case (4,614 MiB): it is above the peak, not below it.
- **Seen in C9, not fixed:** a cancelled QLoRA run logs that about 1.3 GB stays allocated after the unload. The cancel is raised inside the training loop, whose locals still hold the model while it propagates. The child process exits right after, which frees the card (ADR-0006), so later jobs are unaffected. It is probably older than Addendum C (a completed run unloads cleanly), but that is not proven.
- Tested with the fakes on a tiny Qwen3 (`test_RUN_1_10_AC4_a_qlora_adapter_continues_and_settings_run`): continuing keeps the quantisation (a request for `fp4` is `422` at `quant_type`), the continued run starts at its parent's held-out loss, and two targets train the parameters their shapes give. `fp4`, `fp16` compute and the real 4-bit load are measured on the real base in C9, since the fakes load the base unquantised.

## Addendum C — QLoRA set up by the user (LLM-5.1, RUN-1.10.AC4), proposed 2026-12-23

**Status:** Accepted by the owner on 2026-12-23 ("Approved, you write"): the agent writes every change, the QLoRA loading and its VRAM estimate (owner units, ADR-0014 rule 15) included. It applies the shared rules C1–C9 of [ADR-0028 Addendum C](ADR-0028-translation-and-seq2seq.md) to QLoRA of the LLM. QLoRA is reached from *Fine-tune (LoRA, QLoRA)* on SCR-09, by choosing Qwen3-1.7B or one of its adapters.

### Decision

Q1. **New fields in `QloraConfig`.** Defaults are today's fixed behaviour (rule 7), so a run with defaults is unchanged:

   | Field | Default | Allowed | Today |
   |---|---|---|---|
   | `quant_type` | `nf4` | `nf4`, `fp4` | NF4, fixed |
   | `double_quant` | true | true, false | on, fixed |
   | `compute_dtype` | `bf16` | `bf16`, `fp16` | bf16, fixed |
   | `target_modules` | all seven | any non-empty subset of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | all seven, fixed |
   | `weight_decay` | 0 | 0–0.1 | 0, fixed |
   | `init_from` | none | a QLoRA adapter of the same base (ADR-0028 C3) | |

   - `rank`, `alpha`, `dropout`, `max_tokens`, `token_budget`, `accumulate`, `epochs`, `learning_rate`, `schedule`, `warmup_steps` and `seed` keep their ranges. `schedule` gains `linear`.
   - `base` stays read-only while there is one `llm_base` model.

Q2. **Rule 7's invariants stay fixed:** the embeddings and norms in bf16 and frozen, no `prepare_model_for_kbit_training`, gradient checkpointing on, `AdamW8bit`. They were measured (S-12), not chosen for taste.

Q3. **`fp16` compute** needs a gradient scaler, as the image LoRA has (ADR-0026 rule 12). With `fp16`, the run adds one, and its state goes into the checkpoint.

Q4. **Continuing a QLoRA adapter** (C3) loads the adapter onto the base quantised as the adapter was trained: its `quant_type`, `double_quant` and `compute_dtype` are locked to the parent's, so the weights it learnt against are the ones it sees.

Q5. **LoRA on Qwen** (unquantised) is refused by the estimate (C4): the bf16 weights alone are 3.8 GB, about 7.0 GB at the defaults. Shown greyed on SCR-09 with that figure.

Q6. **The estimate** (the owner's VRAM unit, rule 15) gains the quantisation (`fp4` and `nf4` the same size; no double quantisation adds about 0.08 GB on 1.7 B parameters) and the target modules. Measured in the build (C9) for `fp4` and for `fp16` compute.

### Consequences

- `QloraConfig` and the QLoRA state change; both are owner units by rule 15 (who writes them: ADR-0028 Addendum C, *Consequences*).
- Existing runs and adapter `mv_a7d8c997ffb6` are unchanged; continuing it is the first test of C3 here.

## Addendum D — Generalized `llm_base` QLoRA and opt-in builder LoRA (RUN-1.12, RUN-1.13; M20), proposed 2026-12-30

**Status:** Accepted by the owner on 2026-12-30 ("approved") alongside [ADR-0034](ADR-0034-adapters-and-external-models.md).

### Decision

1. **Any allow-listed `llm_base` in `QloraConfig`.** `QloraConfig.base` widens from `Literal["qwen3-1.7b"]` to `str = "qwen3-1.7b"`, validated against `CATALOG` entries with `role == "llm_base"` and `families.py`. `qlora_estimate_mb()` delegates to `adapter_memory_estimate` (`config.json` dimensions), preserving `qwen3-1.7b`'s measured S-12 formula exactly.
2. **Opt-in builder LoRA (`TrainConfig.lora`).** `TrainConfig` gains optional `lora: BuilderLoraConfig | None = None` (omitted when `None` so existing config hashes are unchanged). Allowed only with `init_from` on a `GraphSpec` v1/v2 parent with `parameters > 1_000_000` (refused `≤ 1 M` pointing to `RUN-1.10` full continuation). Mutually exclusive with `freeze` (all non-LoRA base tensors are frozen and verified unchanged before/after training, `RUN-1.13.AC2`).
3. **New `adapter` stage in `TrainRequest`.** `TrainRequest` gains `adapter: AdapterConfig | None = None` for `encoder_base` and `vision_base` pretrained adapters (`RUN-1.12`, ADR-0034 §3).
