# ADR-0016 — Inference service and the GPU it shares with training

**Status:** Accepted by the owner on 2026-11-17, as proposed (M8).

## Context

- REG-1.4: a FastAPI inference endpoint for every registered model. SPEC CL-07 added an `inference` service for it, because a per-job GPU worker cannot serve requests.
- ADR-0006 left one consequence open: while a training job holds the GPU lease, GPU inference is unavailable. The owner's decision 2: fall back to the CPU for models small enough, and fail fast for the rest.
- ADR-0006 rule 6: a long-lived process verifies every unload and restarts itself if memory did not return to baseline (BUG5).
- ADR-0007: the containers' limits sum to 9 GB. The running set already uses about 9,024 MiB of limits, so `inference` needs memory taken from another service.
- The `api` image has no ML libraries and must keep none.

## Decision

1. **A separate `inference` container** built from the `worker-gpu` image (which has PyTorch with CUDA, also usable on the CPU), running a small FastAPI app on the Compose network only. The `api` service forwards `POST /api/v1/models/{version_id}/predict` to it, so clients see one API and `api` loads nothing.
2. **One model at a time.** A request for a different version unloads the current one (verified, rule 3) before loading the next from the registry's safetensors and spec (ADR-0015).
3. **Every unload is verified.** After unloading, PyTorch's allocated memory must be back at the baseline measured at start; if not, the service logs what is left and exits, and Compose restarts it.
4. **GPU or CPU per request (decision 2).**
   - If the model is on the GPU, it is used.
   - Otherwise the service tries the GPU lease without waiting. If it gets it, the model loads on the GPU under the 0.85 cap.
   - If a job holds the lease, models under a size threshold (by default 50 M parameters, about 200 MB of fp32 weights) run on the CPU; larger ones are refused with `gpu_busy`, naming the job.
   - Each response says which device served it.
5. **The service gives the GPU back.** It releases the lease after 60 s without a GPU request, and at once when a GPU job is waiting: supervisors refused by the lease set a short-lived Redis flag that the service checks. A training job therefore waits at most one request's duration, never hours.
6. **It reports what it holds** (the loaded version and device), so retention never deletes weights in use (ADR-0015, REG-2.8), and so its load and unload events show VRAM before and after (MON-3.3).
7. **Memory comes from `worker-gpu`.** The proposal is 1 GB for `inference`, taken from `worker-gpu`'s 4.5 GB (it peaked at 2.2 GB while labelling). Spike S-08 measures training's peak first; ADR-0007's table is revised from that measurement, keeping the 9 GB sum.

## Built and measured (M8, 2026-11-18)

- **Memory (rule 7).** Measured from cgroup `memory.peak`: `worker-gpu` 1,631 MiB training CIFAR-10 with 4 loader workers (job_0033), 2.2 GB while labelling (S-07); `inference` 397 MiB serving `small_cnn` on the CPU. `worker-gpu` goes from 4.5 to 3.5 GB and `inference` gets 1.0 GB; the sum stays 9.0 GB ([ARCHITECTURE.md §2](../ARCHITECTURE.md#2-components)).
- **Until the owner's `TrainingState.close` (RUN-1.4) exists, the GPU is not used for inference** (the owner's choice, 2026-11-18; `close()` written 2026-11-19, so the GPU is used since, and the guard stays for a `close()` that fails its probe). A GPU unload could not be proven (rule 3), and the CPU path never touches VRAM, so small models are served on the CPU and larger ones refused, with the reason given. `close()`'s contract gained a rule: the optimizer may be `None`.
- **What it holds (rule 6)** is the Redis key `stratal:inference:loaded`, set before the weights are read; weights are read under the lineage's retention lock.
- **A waiting job (rule 5)** names itself in `stratal:gpu:wanted` while `gpu_lease` polls; the service checks every second and gives the lease back.

## Memory moved in M11 (2026-11-22, K12)

- **`inference` 1.0 → 1.25 GB and `worker-gpu` 3.5 → 3.25 GB**, as the owner decided at M11's kickoff (K12): the service now serves classical tables and texts as well as images (REG-1.4, ADR-0019), and `worker-gpu`'s measured peaks (1.6 GB training, 2.2 GB labelling) leave room. The sum of the limits is unchanged. Both peaks are measured again in the phase-2 acceptance run.

## Alternatives

| Option | Why not |
|---|---|
| Serve `/predict` from `api` | Puts PyTorch in the API image and lets a request load a model in the process that serves everything else |
| A Celery task per request | A process start and model load per request; latency of seconds for a tiny model |
| Requests wait for the GPU | A training run can hold it for hours (rejected by the owner, decision 2) |
| Keep the lease while any model is loaded | A queued training job could wait indefinitely behind an idle service |

## Consequences

- `/predict` keeps working during training for small models, more slowly on the CPU, and says so.
- One more long-lived GPU process. Unloads are verified, and the lease is released whenever a job needs the card.
- In phase 3 Ollama takes the lease through the same rules; in phase 4 adapters load on top of a base held by this service.

## Addendum A — Serving encoder, vision, seq2seq, and builder adapters via `/predict` (REG-1.7; M20), proposed 2026-12-30

**Status:** Accepted by the owner on 2026-12-30 ("approved") alongside [ADR-0034](ADR-0034-adapters-and-external-models.md).

### Decision

1. **Family-aware `/predict` routing in `api/models.py`.** `POST /api/v1/models/{version_id}/predict` no longer refuses all `weights_kind != "full"` versions uniformly:
   - **`encoder_base` and `vision_base` adapters:** forwarded to `inference` (`ModelHolder`), which loads the pulled base (`local_files_only=True`) + PEFT `adapter_model.safetensors` (+ `modules_to_save` head) under `gpu_lease` (or CPU fallback when `parameters <= inference_cpu_max_parameters`), verifies GPU unload back to baseline (`RUN-1.4`, `BUG5`), and returns standard `Prediction` JSON (`top` classes or regression `value`, `device`, `load_ms`, `total_ms`).
   - **Builder LoRA adapters (`base_model = "version:<mv_id>"`):** forwarded to `inference`, which rebuilds the parent `GraphModule` from the parent's weights + applies the PEFT adapter on top under the same GPU/CPU and unload rules.
   - **`translator` and `seq2seq_base` adapters:** bases whose weights fit `inference`'s `1,800 MiB` cap (`weights_bytes <= 500 MB`, e.g. MarianMT, T5-small) load base + adapter directly in `inference` and return `{text, device, load_ms, total_ms}`. Larger bases (e.g. `nllb-200-distilled-600m`, 2.46 GB) dispatch a short GPU job (`adapter_predict`) so process exit frees VRAM without raising `inference`'s memory limit (`NFR-2`).
   - **`llm_base` adapters:** remain `422 adapter_not_servable` explaining Ollama serves GGUF and GGUF LoRA conversion is not built.
   - **`image_gen` adapters:** remain `422 adapter_not_servable` pointing to Chat *Generate*.
2. **Retention lock & deleted weights.** Loading an adapter acquires the lineage lock (and for builder LoRA, checks the parent's weights too), returning `409 weights_deleted` if either is purged.
