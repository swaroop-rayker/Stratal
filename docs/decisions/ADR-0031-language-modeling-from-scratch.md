# ADR-0031 — From-scratch language modeling: subword tokenizers, Decoder & MoE training, generation, and BPB evaluation

| | |
|---|---|
| Status | **Proposed — awaiting owner approval** (2026-12-26) |
| Milestone | M17 (Phase 7: `DATA-4.9`, `RUN-1.16`, `RUN-1.21`, `LLM-6.1`, `EVAL-1.7`) |
| Supersedes / Extends | Extends [ADR-0022](ADR-0022-corpora-and-retrieval.md) (`text_corpus` pipeline), [ADR-0029](ADR-0029-free-form-builder-and-templates.md) (`GraphModuleV2` training), [ADR-0016](ADR-0016-inference-service.md) (`inference` serving), and [ADR-0015](ADR-0015-model-registry-and-retention.md) (`eval_reports`) |

## Context

M16 delivered the `decoder` and `moe` architecture templates, all nine modern transformer primitives (`RMSNorm`, `RoPE`, `GroupedQueryAttention`, `SwiGLU`, `TopKRouter`, `MoEFFN`, etc.), and the v2 graph compiler (`GraphModuleV2`). However, `text_corpus` datasets currently only run the RAG pipeline (`ingest → clean_text → chunk → index`), with no document-grouped split, no trained subword tokenizer, no language-modeling training loop with mixed precision / cosine schedule / MoE router-health telemetry, no autoregressive text generator in `inference`, and no tokenizer-independent held-out language evaluation.

This ADR settles the exact storage formats, stage contracts, training loop rules, serving path, and evaluation schema for M17 with **zero new Python or npm dependencies**.

## Decisions

### 1. `text_corpus` LM pipeline branch (`DATA-4.9`, K2, K3)

1. **Preserve the RAG branch unchanged:** `ingest → clean_text → chunk → index` keeps its exact configs, manifests, and version IDs.
2. **Add an LM pipeline target on `text_corpus`:** Starting from `clean_text` (or from `ingest` with `lm: true` / `stages.train_tokenizer`), the LM branch runs:
   `ingest → clean_text → split → train_tokenizer`
   - **`split` on `text_corpus`:** Groups rows strictly by document (`row_key` / `sha256` exact-dup anchor) using deterministic proportions (default `0.90 / 0.05 / 0.05` for corpora, or configurable `train`/`val`/`test`), guaranteeing **zero document leakage** across splits (`DATA-4.9.AC1`).
   - **`train_tokenizer` stage (queue `cpu`, runs in `worker-cpu`):**
     - Config (`TrainTokenizerConfig`):
       - `kind: Literal["bpe", "unigram"] = "bpe"` (Byte-level BPE default so UTF-8 text and code round-trip losslessly with zero `<unk>`).
       - `vocab_size: int = 8_192` (range `256..65_536`).
       - `min_frequency: int = 2` (range `1..100`).
       - `max_length: int = 256` (range `32..2_048`, packed block length `ctx`).
       - `special_tokens: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")` (IDs `0, 1, 2, 3`).
       - `seed: int = 0` and `algorithm_version: int = 1`.
     - **Train-only fitting:** Feeds *only* `split == "train"` accepted documents (in sorted `row_key` order for `NFR-4` determinism) into Rust `tokenizers` (`tokenizers.Tokenizer` with `BPE` / `ByteLevel` pre-tokenizer or `Unigram`). Never touches `val` or `test` during training.
     - **Immutable blob artifacts (`INV-01`):**
       - Serializes `tokenizer.json` canonically and stores it in `BlobStore` (`sha256`).
       - Encodes `train`, `val`, and `test` documents separately (appending `<eos>` between documents) into packed little-endian `uint32` token streams stored as three content-addressed blobs (`train_tokens_sha256`, `val_tokens_sha256`, `test_tokens_sha256`), plus exact UTF-8 byte counts per split (`train_bytes`, `val_bytes`, `test_bytes`) for BPB evaluation (`EVAL-1.7`).
       - Writes `stratal.tokenizer` file-level metadata on the output manifest:
         `{sha256, kind, vocab_size, actual_vocab_size, max_length, pad_id, bos_id, eos_id, unk_id, train_tokens_sha256, val_tokens_sha256, test_tokens_sha256, train_tokens, val_tokens, test_tokens, train_bytes, val_bytes, test_bytes}`
       - Stores owner-unit `tokenizer_diagnostics` summary in `counts.tokenizer`: `{bytes_per_token, tokens_per_word, unk_rate, vocab_utilization, doc_length_quantiles}` per split.
     - **Purge safety (ADR-0024):** The blob garbage collector reads `stratal.tokenizer` metadata (just like `stratal.vocab` and `stratal.rag_index`) and protects all four referenced blob hashes while the version exists.
3. **Interactive sample tokenization endpoint (pure Python / lightweight):**
   - `POST /versions/{version_id}/tokenize-sample` with `{text}` (capped at 4,096 chars). Because `api` does not import `tokenizers`, either run a tiny pure-Python BPE/Unigram reader on `tokenizer.json` inside `api` (straightforward: `tokenizer.json` has `model.vocab` + `model.merges` for BPE and `model.vocab` Viterbi scores for Unigram — ~60 lines of pure Python!) so SCR-03's *Tokenize a sample* box answers in milliseconds with zero ML imports in `api`!

### 2. Builder integration & Decoder / MoE training (`RUN-1.16`, `RUN-1.21`, K4, K5)

4. **Dataset ends (`src/stratal/build/io.py`):**
   - `TRAINS_ON["text_corpus"] = "train_tokenizer"`.
   - `version_io` on a `train_tokenizer` version returns `input_shape = Shape("tokens", (max_length,), vocab=actual_vocab_size)` and `output_size = actual_vocab_size` (task `"language_modeling"`).
   - `POST /model-specs/templates/{id}/build` on a `train_tokenizer` version auto-fills `vocab` and `ctx` on `decoder` and `moe` templates so the user's model matches the corpus tokenizer out of the box.
   - `GET /model-specs/templates?dataset_version=` recommends `decoder` (with `moe` and `freeform` eligible) on `train_tokenizer` versions.
5. **Packed stream dataset (`src/stratal/train/lm_data.py`):**
   - Memory-maps the split's `uint32` token blob (`np.memmap(..., dtype=np.uint32, mode="r")`) and slices non-overlapping windows of length `ctx + 1` (`inputs = {"tokens": w[:-1]}`, `targets = {"tokens": w[1:]}`), keeping host RAM flat (`NFR-2`).
   - Deterministic epoch shuffle via `EpochOrder(num_windows, seed=seed, epoch=epoch)` so pause/resume replays the exact window order (`NFR-4`).
6. **Training config extensions (`src/stratal/train/config.py`):**
   - Add optional fields (with defaults leaving all M8–M16 config hashes untouched when unset/defaulted for non-LM runs):
     - `precision: Literal["fp32", "bf16", "fp16"] = "bf16"` (falls back to `"fp32"` on CPU or GPUs without bf16).
     - `grad_accum_steps: int = 1` (`1..64`).
     - `warmup_steps: int = 0` (`0..10_000`, linear warmup → cosine decay when `scheduler == "cosine"`).
     - `grad_clip_norm: float = 1.0` (`0.0..10.0`).
     - `aux_loss_weight: float = 0.01` (`0.0..1.0`, scales `MoEFFN` / `TopKRouter` `last_aux_loss`).
     - `sample_every_steps: int = 200` (`0..10_000`, `0` disables periodic sample generations).
     - `sample_prompt: str = ""` (if empty, uses the first 32 bytes of the first validation document).
7. **MoE router-health hook (`RUN-1.21`):**
   - `TopKRouter` records `last_expert_counts: Tensor` (shape `(num_experts,)`, detached int/float count of tokens routed to each expert in the last forward pass) alongside `last_aux_loss`.
   - At each step / log interval, `lm_metrics_and_router_health` aggregates across all router layers in the model to compute:
     - `aux_loss` (unweighted & weighted),
     - `expert_entropy` (normalized Shannon entropy $H / \ln E \in [0, 1]$, where 1.0 = perfectly uniform routing),
     - `max_expert_load` (max fraction of tokens routed to a single expert),
     - `dead_experts` (count of experts receiving `< 0.01 / E` tokens over the logging window),
     - `expert_loads` (per-expert fraction list for SCR-04's bar chart).
   - Emitted in `stage_progress` event `metrics` alongside `loss`, `perplexity`, `bpb`, `tokens_per_s`, `lr`, and `grad_norm`.
8. **Checkpoint & weight layout (`INV-01`, `NFR-8`):**
   - Registered LM/MoE versions store `model.safetensors` + `model.json` (which records `tokenizer_sha256` and `spec`), so `inference` and `lm_eval` reload the exact architecture + tokenizer without ever unpickling.
   - Checkpoints pause only on gradient-accumulation boundaries and store `model`, `optimizer`, `scaler` (if `fp16`), `scheduler`, `rng` states, and `(epoch, batches_done, global_step)` so resumed runs match uninterrupted runs.

### 3. Autoregressive generation & serving (`LLM-6.1`, K6)

9. **Decoding unit (`src/stratal/train/generate.py`, owner unit handed to agent):**
   - Pure-PyTorch `sample_next_token(logits, *, temperature, top_k, top_p, repetition_penalty, past_tokens, generator)` and `generate_tokens(model, prompt_ids, *, max_new_tokens, eos_id, ctx_len, ...)`:
     - Applies repetition penalty to previously seen token IDs.
     - `temperature == 0` → deterministic `argmax` (greedy).
     - Otherwise scales logits by `1 / temperature`, masks outside `top_k`, applies nucleus `top_p` cutoff keeping at least 1 token, and samples with a local `torch.Generator(device=...).manual_seed(seed)` when `seed` is provided (`LLM-6.1.AC1`, `NFR-4`).
     - Supports incremental KV-cache for `GroupedQueryAttention` layers (falling back transparently to sliding-window causal forward for arbitrary custom free-form v2 graphs that don't expose a KV-cache).
10. **Serving in `inference` (`POST /models/{version_id}/generate`):**
    - `inference/holder.py` loads `GraphModuleV2` + its `tokenizer.json` blob into the single `ModelHolder` slot under the GPU lease (falling back to CPU when another job holds the GPU and `parameters <= inference_cpu_max_parameters`, default 50 M; refusing `409 gpu_busy` otherwise, and `409 weights_deleted` if retention deleted weights).
    - `POST /api/v1/models/{version_id}/generate` accepts `{prompt, max_new_tokens (1–512, default 128), temperature (0–2, default 0.8), top_k (0–200, default 40), top_p (0.05–1.0, default 0.95), repetition_penalty (1.0–2.0, default 1.1), seed?, stream?}`.
    - Returns `{version_id, device, fallback_reason, prompt_tokens, generated_tokens, text, tokens_per_s, load_ms, total_ms, stopped_by}` (or SSE `token` + `done` events when `stream=true`).
    - SCR-12 Chat manual mode lists trained LM/MoE versions with present weights under a *Trained here (completion)* group, clearly badged as base completion models.

### 4. Held-out LM evaluation (`EVAL-1.7`, K7)

11. **`lm_eval` report job (`src/stratal/eval/lm_eval.py`):**
    - Migration widens `eval_reports.kind` check constraint to add `'lm_eval'`.
    - Auto-queued after a Decoder/MoE training run completes (or via `POST /model-versions/{id}/reports` with optional `{"others": [version_ids]}` from the same `text_corpus` split).
    - Runs on `gpu` (or `cpu` if `device == "cpu"`): evaluates every packed window of the held-out `test` split once (`torch.no_grad()`):
      - `test_loss` (mean NLL per predicted token, ignoring `<pad>`),
      - `perplexity = exp(min(test_loss, 20.0))`,
      - `bpb = total_nll / (test_utf8_bytes * ln(2))` — exact tokenizer-independent bits-per-byte (`EVAL-1.7.AC1`),
      - `tokens_per_s`, `peak_vram_reserved_mb`, `test_tokens`, `test_bytes`, `vocab_size`,
      - `router_health` (for MoE models on test: `expert_entropy`, `max_expert_load`, `dead_experts`, `expert_loads`),
      - `samples`: 5 fixed held-out test prefixes (deterministic from first 5 test documents) with `{index, prompt, reference, outputs: {version_id: generated_text}}`.
    - Comparing two models trained on the same underlying `text_corpus` split (even with different `train_tokenizer` vocab sizes!) ranks them by `bpb` (lower is better).

## Consequences

- **Zero new dependencies**; `api` remains free of ML libraries (`400 MiB` cap unchanged).
- **One small Alembic migration** widening `eval_reports.kind` to allow `'lm_eval'`.
- **Blob GC (`purge/plan.py`)** updated to mark all four `stratal.tokenizer` blob hashes as referenced.
- **No breaking changes** to existing RAG `text_corpus` versions, M8–M16 lineages, or container memory limits (`NFR-2`).

## Alternatives

| Option | Why not |
|---|---|
| Train a custom pure-Python BPE trainer | 50–100× slower than Rust `tokenizers` (already installed in `uv.lock`) on multi-MB corpora |
| Create a separate `lm_corpus` dataset type | Duplicates document ingest and `clean_text`; branching `text_corpus` after `clean_text` reuses existing ingested corpora |
| Evaluate with perplexity only | Perplexity depends directly on vocabulary size; bits-per-byte (BPB) allows fair comparison across tokenizers and models |
| Add a separate serving container for scratch LMs | Violates NFR-2's 9,024 MiB fixed container budget; reusing `inference`'s `ModelHolder` slot costs 0 extra RAM |
