# ADR-0028: translation serving, parallel text, seq2seq training and the full chat

**Status:** Accepted by the owner on 2026-12-11, as proposed, with OC-24 to OC-27 ("Approve as proposed"). Proposed the same day. It applies the M15 kickoff decisions K2 and K4 to K10, and K12's chart item (approved 2026-12-11, "Approved as recommended"), with the numbers from spike [S-17](../spikes/S-17-translation.md). It also applies K5 as the owner decided it after S-17 ("Build, measure, then decide").

It builds on:
- [ADR-0006](ADR-0006-gpu-ownership-and-vram-policy.md) and [ADR-0007](ADR-0007-memory-budget.md);
- [ADR-0014](ADR-0014-training-jobs.md), whose Addendum B on QLoRA is the pattern followed here;
- [ADR-0015](ADR-0015-model-registry-and-retention.md) Addendum B (adapters on a pulled base);
- [ADR-0016](ADR-0016-inference-service.md), [ADR-0019](ADR-0019-tabular-and-text-models.md), [ADR-0022](ADR-0022-corpora-and-retrieval.md), [ADR-0025](ADR-0025-router-and-refinement.md) and [ADR-0026](ADR-0026-image-generation-and-lora.md).

The model pins are [ADR-0009 Addendum A](ADR-0009-florence-2-native-transformers.md#addendum-a-a-conversion-bots-safetensors-commit-2026-12-11-accepted)'s. The router's `translator` route is [ADR-0025 Addendum A](ADR-0025-router-and-refinement.md#addendum-a-the-translator-route-and-manual-caption-2026-12-11-accepted)'s.

## Context

**What is required:**
- **TRANS-1.1 (P0):** serve a pretrained translation model; AC1, the supported pairs translate.
- **TRANS-1.2 (P1):** fine-tune MarianMT on a parallel-text dataset version; AC1, test BLEU above the base's.
- **DATA-5.4 (P1):** a parallel-text type; AC1, empty or mismatched pairs rejected.
- **EVAL-1.4 (P1):** scratch against pretrained on the same split; AC1, a tiny seq2seq against MarianMT, both BLEU shown.
- **UI-1.1 (P0):** the chat, manual and auto, for all model types; its test has been owed since phase 3 (CL-20).
- **REG-1.3:** MarianMT's fine-tunes are adapters (SPEC's note under RUN-1.10).
- **The phase-5 done-definition:** all 4 model types reachable from chat in manual and auto mode.

**What exists:**
- **Models:** four MarianMT models pulled and verified, with role `translator` (`644abf1`): `opus-mt-en-hi`, `opus-mt-hi-en`, `opus-mt-en-dra`, `opus-mt-dra-en`.
- **Data:**
  - the instruction-pairs type (ingest `pairs`, then `clean_text`, then `split`), which the new type copies;
  - `sacrebleu` and `task_metrics.translation` (EVAL-1.2).
- **Training and registry:**
  - M13b's and M14's adapter stages, checkpoints and registration on a pulled base;
  - `build/scratch.py`'s from-scratch attention.
- **Serving:** `inference`'s holder, which keeps one GPU model and gives the card back after idle (ADR-0025 rule 8).
- **Chat:** the router's `translator` route, which still answers `route_unavailable`.

**What S-17 measured** (RTX 4050, 6 GB; 500 IITB English→Hindi test pairs):

| | VRAM | Time | BLEU / chrF |
|---|---|---|---|
| MarianMT en→hi, fp16, beam 4 | 352 MiB allocated | 0.17 s a sentence alone, 48 a second at batch 16 | 10.84 / 32.9 |
| The same on the CPU, fp32 | — | 0.8 s a sentence | 9.16 / 31.1 (200 pairs) |
| LoRA r16, one epoch of 50 k pairs, batch 16 | 2,486 MiB allocated | 0.094 s a step, 5.4 min | 11.95 / 35.9 |
| Full fine-tune, same | 3,288 MiB allocated | 0.149 s a step, 8.4 min | 11.82 / 35.5 |
| Scratch, 4 + 4 layers, width 256, 5 epochs | 2,590 MiB allocated | 0.066 s a step, 18.5 min | 1.12 / 14.3 |

- **Batch 32 at 128 tokens went past the card**, spilling silently into shared memory. The output layer over 61,950 tokens is the cost.
- **MarianMT adds about 135 MiB** of host memory to a process that already uses the GPU. That puts the estimate for `inference` at about 1,390 of 1,550 MiB.

## Decision

### Serving (TRANS-1.1, K2, K5)

1. **The supported directions:**

   | Direction | Model | Note |
   |---|---|---|
   | en→hi | `opus-mt-en-hi` | |
   | hi→en | `opus-mt-hi-en` | |
   | en→kn | `opus-mt-en-dra` | the source is prefixed with `>>kan<< ` |
   | kn→en | `opus-mt-dra-en` | |

   - **Hindi↔Kannada is refused** with `pair_unsupported` (422), suggesting two steps through English. Stratal does not chain the models silently, because a pivot doubles the errors and hides them.
   - The table is code (`stratal/translate/pairs.py`), keyed by `(source, target)`, so adding a direction is one row and a catalog entry.
2. **`inference` serves translation** (the owner's K5 decision, "Build, measure, then decide").
   - **Where:** fp16 on the GPU, one MarianMT at a time.
   - **The holder's rules, as the captioner's (ADR-0025 rule 8):**
     - it is the service's one GPU model while loaded;
     - the LLM or a `/predict` model is unloaded first, with the unload verified;
     - it is released after 60 s idle, or when a job waits for the lease;
     - `gpu_busy` while a job holds the lease.
   - **Weights** load straight to the card (`device_map="cuda"`), so host memory stays low.
   - **Switching direction** unloads one model and loads the other: about 1.2 s, the cold start shown in the answer.
3. **Decoding is deterministic** (NFR-4): beam search with the model's own 4 beams, no sampling, and `max_new_tokens` = 2 × the source's tokens + 16, capped at 256. The same text, direction, model and adapter give the same translation.
4. **Long input:**
   - The text is split into sentences at `.`, `?`, `!`, `।` and line breaks, keeping each break.
   - The sentences are translated as one batch, sorted by length, and rejoined with the original breaks.
   - A request is at most 2,000 characters; longer is refused with `text_too_long`.
   - Batching and the decoding loop are the owner's unit `translate_batches` (rule 41).
5. **The source language is found by script:**
   - the letters of the text count as Devanagari (hi), Kannada script (kn) or Latin (en), and the largest share wins;
   - the request may override it;
   - a text with no letters is refused with `no_text`.
6. **A fine-tuned adapter can be served** (rule 21's versions):
   - The base is loaded, and the adapter is applied with PEFT from its safetensors and `adapter_config.json`, checked against the base's name and revision.
   - The adapter is merged in place for speed and unloaded with the base.
   - A full-weight scratch model (rule 25) is not offered in chat; it exists for EVAL-1.4.
7. **`inference` gains `POST /translate`:**
   - Request: `{text, source?, target, adapter_version_id?}`.
   - Answer: `{text, source, target, model, revision, adapter_version_id, sentences, load_ms, total_ms}`.
   - `api` reaches it only through the chat (rule 33). There is no public translation endpoint, because chat is the end user's surface (SPEC §1).
8. **K5's measurement comes first in part 1:**
   - Once `/translate` exists, the real `inference` is measured: Florence-2, image search and RAG used, then each of the four directions, then an adapter.
   - Its `memory.peak` and anonymous peak are recorded.
   - If the peak passes **1,450 MiB**, work stops and an ADR-0007 table goes to the owner (a memory move or a short GPU job) before anything else is built on it.

### Parallel text (DATA-5.4, K6)

9. **A new dataset type, `parallel_text`.**
   - **Declared like the others** (`dataset_types.py`): kind "Parallel text", family `seq2seq`, metrics `bleu` and `chrf`, trainable.
   - **Ingest field `pairs_text`:**
     - `source_column` and `target_column`, default `src` and `tgt`;
     - `source_lang` and `target_lang`, each one of `en`, `hi` or `kn`, set at ingest and stored on the version.
   - **Source files:** a TSV, CSV, JSONL or Parquet file. JSONL may hold either flat `{src, tgt}` objects, or Hugging Face's nested `{"translation": {"en": …, "hi": …}}` (named by the language codes).
   - **Stages:** `ingest`, `clean_text`, `split`, as instruction pairs.
10. **`clean_text` gains rules for pairs.** These are DATA-5.4.AC1, each with its rejection reason:

    | Reason | Rejected when |
    |---|---|
    | `empty_side` | either side is empty after normalisation (NFKC, whitespace collapsed, HTML tags and control characters stripped) |
    | `length_ratio` | the longer side is more than 3 × the shorter, counted in characters (configurable) |
    | `script_mismatch` | fewer than half of a side's letters are in its language's script |
    | `too_long` | either side is over 1,000 characters (configurable) |
    | `duplicate` | it repeats an earlier pair, by the existing exact dedupe on the normalised pair |

    Near-duplicates are not checked: MinHash on short sentences flags too many true pairs.
11. **The row:** `source`, `target`, `source_lang`, `target_lang`, and the source file's row number, stored in the manifest as instruction pairs' texts are. The version's `dtype` is `parallel_text`, and its language pair is in its `details`.
12. **The split is the existing split stage** (random, by seed).
    - An ingest may also take a source's **own** split, for the official IITB test set.
    - The `split_from_column` setting reads `split` values `train`, `validation` or `test` from the file.
    - This is needed because TRANS-1.2.AC1 is measured on the official test set.
13. **The data for M15 (K7):**
    - `iitb-en-hi`: the 1.66 M training pairs plus the official dev and test sets, ingested once with `split_from_column`.
    - `iitb50k`: a derived version of 50,000 checked training pairs drawn with seed 17, plus the same dev and test sets. It is made by a `sample` setting of `split`, a number of training rows by seed, recorded in the version.
    - `opus100-en-kn-test`: 918 pairs, test only, for TRANS-1.1.AC1's Kannada check.
14. **SCR-02 and SCR-03:**
    - pairs are shown side by side, with language badges;
    - rejection reasons are listed by count, as other types';
    - the *Start pipeline* drawer gains the type, with its column and language fields.

### Fine-tuning (TRANS-1.2, REG-1.3, K8)

15. **A seq2seq run is a `train` job with one stage, `seq2seq`.**
    - `TrainRequest` gains a fifth choice, `seq2seq: Seq2SeqConfig`, beside `config`, `classical`, `qlora` and `lora`.
    - Its `method` is `lora` (here) or `scratch` (rule 25).
    - It runs on the GPU queue, under the lease and the 0.85 cap, in one child process (ADR-0006).
16. **The input is a split version of a `parallel_text` dataset.**
    - Its language pair must match the base's direction (rule 1).
    - Otherwise `POST /jobs` and `/jobs/validate` refuse it with `422 validation_error`, `loc: ["seq2seq", "dataset_version"]`.
17. **The adapter stage is generic over a family table** (K1, so M16 extends it):

    | Family | Bases | Target modules | Tokenizer |
    |---|---|---|---|
    | `marian` | role `translator` | `q_proj`, `k_proj`, `v_proj`, `out_proj` in every attention (self and cross) | the base's |

    - Adding a family is one row: its target modules and how its tokenizer is loaded.
    - The family table, and the stage taking a family rather than "MarianMT", are the generic part.
18. **The settings** (`Seq2SeqConfig`), every field stored with the run:

    | Setting | Default |
    |---|---|
    | `rank` | 16 |
    | `alpha` | 16 |
    | `dropout` | 0 |
    | learning rate | 5e-4, AdamW, weight decay 0, gradient clipping at 1.0, constant after 100 warm-up steps |
    | `batch_size` | 16, at most 16 |
    | `max_tokens` | 128 per side, truncating longer pairs; the truncated count is reported |
    | `epochs` | 1 |
    | `validate_every_steps` | 500 |
    | `checkpoint_every_steps` | 1,000, and at least every 5 minutes |
    | `seed` | |

    - Weights are fp32 (the model is small, and S-17 needed nothing less).
    - **Batch is capped at 16** because of S-17's spill: logits over 61,950 tokens grow with batch × length, and 32 × 128 went past 6 GB.
19. **Everything random comes from the seed** (as ADR-0026 rule 13): the order of pairs each epoch from (seed, epoch), and dropout from a generator per step. So a resume replays the missed steps.
20. **Validation and the run's lifecycle:**
    - **Validation loss** is measured on up to 500 validation pairs, before step 1, every `validate_every_steps` and after the last step; it is the run's history and SCR-04's chart.
    - **Pause, cancel and heat** are checked between steps. A pause writes a checkpoint and exits.
    - **Checkpoints:** the adapter and AdamW's state in safetensors, the position and history in JSON, nothing pickled, the last two kept.
    - **Out of memory** fails with `gpu_oom` and a suggestion (batch 8, or 96 tokens). The run never changes its own settings (ADR-0014 rule 10).
21. **Registration** (ADR-0015 Addendum B):
    - **Version:** an adapter version (`weights_kind` `adapter`), with `base_model` `opus-mt-en-hi@<revision>`, about 4.5 MB.
    - **Metric:** the last validation loss.
    - **Lineage:** named "MarianMT en→hi · LoRA · <dataset>".
    - **The base:** removing it, or purging it, is refused while the adapter depends on it (REG-2.8, as for SD 1.5).
22. **The lease estimate is 2.7 GB** (S-17's 2,486 MiB allocated, plus the context). The measured peak is logged per stage (NFR-1.AC1).
23. **Progress on SCR-04** (MON-3.1), with step, loss, validation loss, VRAM, step time and the adapter size in the events:
    - "Loading MarianMT en→hi (fp32) + LoRA rank 16"
    - "Step 1,200/3,125"
    - "Validation loss 2.91 at step 1,000"
    - "Saving adapter"
24. **After a completed run, a report job is queued:** rule 30's comparison of the base against the adapter on the test split.

### Scratch against pretrained (EVAL-1.4, K9)

25. **`method: scratch`** trains a small Transformer encoder–decoder from random weights on the same kind of split version.
    - Defaults: 4 + 4 layers, width 256, 4 heads, feed-forward 1,024, dropout 0.1, pre-norm, learned positions (as S-17).
    - **The tokenizer is the chosen MarianMT base's**, so both systems see the same tokens and are compared fairly. That gives 23.4 M parameters, 15.9 M of them the embedding, with input and output embeddings tied. The kickoff's "about 15 M" assumed a smaller vocabulary.
    - The registered version is full weights in safetensors, with the architecture and the tokenizer's model and revision in its config. It is a new lineage, "Seq2seq from scratch · <dataset>".
26. **Two rules from S-17's failures, both in the owner's tests (rule 41):**
    - Tied embeddings start at N(0, 1/width), not N(0, 1). The first try's logits were about 16 × too large, and it never learned.
    - The decoder's first position, MarianMT's start token, which is the pad token, is never masked as padding. The second try masked it and output nothing.
27. **The layers.**
    - **Encoder:** self-attention only.
    - **Decoder:** causal self-attention, then **cross-attention** on the encoder's output, then feed-forward.
    - **Cross-attention is new:** queries from the decoder, keys and values from the encoder, the source's padding masked. It is written beside `build/scratch.py`'s attention, in the same from-scratch style, with the same weight layout as `torch.nn.MultiheadAttention` so a test can compare them.
28. **Decoding for evaluation** is greedy, up to 2 × the source's tokens + 16. Beam search for the scratch model is not needed to show the gap.
29. **Training settings:**
    - learning rate 7e-4, AdamW (0.9, 0.98), 400 warm-up steps then cosine;
    - label smoothing 0.1;
    - batch 16;
    - 5 epochs by default.
    - The lifecycle, checkpoints and lease are as rules 19–22. The lease estimate is 2.8 GB.

### Reports (TRANS-1.2.AC1, EVAL-1.4.AC1)

30. **A `translate_compare` report** is a new report kind, a GPU job with one stage.
    - **Systems:** up to four, on one split version's test pairs: the base, adapters on it, and scratch models trained on the same dataset.
    - **When:** after every completed seq2seq run (base against the new version) and on demand from a version's page.
    - **Pairs:** every test pair, up to 3,000.
31. **What the report shows** (`compare_translations`, the owner's unit):
    - **Scores per system:** BLEU and chrF (sacreBLEU, its default tokeniser, its signature stored).
    - **The difference from the base:** a paired bootstrap (1,000 resamples, seed fixed), giving a 95 % interval for BLEU and for chrF.
    - **Sentence counts:** better, same and worse against the base, by sentence chrF with a 1-point margin.
    - **20 examples:** source, each system and the reference.
    - **TRANS-1.2.AC1** passes when the adapter's BLEU is above the base's and its interval excludes 0. A gain inside the noise is reported as such, not as a pass.
    - **EVAL-1.4.AC1** is the same report with a scratch model in it.
32. **Storage:** an `eval_reports` row of kind `translate_compare` on the newest system's version, with the report as JSON. It is shown on SCR-11's version page, with a table, the interval and the examples.

### Chat (UI-1.1, K10)

33. **SCR-12 gains *Translate*** (`chat_messages.mode` `translate`; `inference_requests.kind` `translate`).
    - **Controls:**
      - a direction picker (four directions);
      - the detected source shown, and overridable;
      - an adapter picker listing completed adapters for that direction, as *Generate*'s LoRA picker.
    - **The answer** names the model, the revision and any adapter in its footer.
    - Its NFR-6 record holds the model, `load_ms`, `total_ms` and the sentence count.
34. **SCR-12 gains *Caption*** (`mode` `caption`).
    - **What it sends:** an attached image (JPEG, PNG or WebP, at most 8 MB, as ADR-0025 rule 9).
    - **What it answers:** Florence-2's caption as it comes, with the model named. There is no LLM rewrite, so it shows the captioner itself.
    - The same `gpu_busy` and `image_required` answers as *Auto*'s captioner.
35. **In *Auto*, `translator` hands off to translation** (ADR-0025 Addendum A). The classifier is unchanged, so LLM-3.1's frozen 47 of 50 stands.
36. **UI-1.1.AC1's matrix** is the acceptance test:

    | Model type | Manual mode | *Auto* |
    |---|---|---|
    | LLM | *LLM*, *RAG* | the `llm` and `rag` routes |
    | Image to text | *Caption* | the `captioner` route |
    | Text to image | *Generate* | the `image_gen` route |
    | Translation | *Translate* | the `translator` route |

    Each cell answers on the live stack.

### Charts (K12, item 1)

37. **The dev server pre-bundles ECharts once**, as one file per entry point.
    - Its `optimizeDeps.exclude` is removed for ECharts and zrender, and `optimizeDeps.include` lists the four ECharts entry points used.
    - This ends the roughly 1,000 module requests per page load that broke Chrome's cache on 2026-12-11.
    - Pre-bundling went past the dev container's 0.4 GB before. So it is measured first in the `frontend` container (`memory.peak` during the optimise step). If it passes 90 % of the limit, the charts load lazily instead: `React.lazy` around `LiveChart` and the lane chart, so the first page needs none of them.
    - The production build is unchanged: it already bundles.

### Memory (NFR-2)

38. **No limit changes now.**
    - **`worker-gpu`:** S-17's training peaks were 2,169 MiB (LoRA) and 2,150 MiB (scratch) of host memory, 82 % of 2,650. They come mostly from reading the corpus, which the stage avoids by reading the version's manifest (rule 39).
    - **`inference`:** rule 8's measurement decides.
39. **The training stage reads the version's rows**, not the 1.66 M-row source file. The rows are tokenized per batch on the fly, so host memory does not scale with the source.

### Dependencies

40. **`sentencepiece` 0.2.3** (TRANS-1.1, K4) is added to the `gpu` extra. MarianMT's tokenizer needs it. It is not needed in `api` or `worker-cpu`, since translation and seq2seq training run on the GPU. Adding it changes `uv.lock`, which makes the `worker-gpu` image re-download about 3 GB of packages (S-17), so the rebuild is asked for first.

### Who writes what (ADR-0012)

41. **The owner's units, with stubs, contracts, strict expected-failure tests and fakes first:**

    | Unit | For | What it does |
    |---|---|---|
    | `translate_batches` | TRANS-1.1 | sentence batching by length, the decoding call and its token limits, VRAM handling |
    | `train_seq2seq_lora_steps` | TRANS-1.2 | the training loop: batches, loss, clipping, the pause and heat checks between steps |
    | `CrossAttention` and `TinySeq2Seq.forward` | EVAL-1.4 | the from-scratch decoder layer and the model, including rule 26's initialisation and mask |
    | `compare_translations` | TRANS-1.2, EVAL-1.4 | the scores, the bootstrap, the counts and the examples |

    Who writes them was not answered at the kickoff, so they stay the owner's until the owner says otherwise.
42. **The agent writes the plumbing:**
    - the pairs table, the type, ingest and clean rules;
    - the config, stage, checkpoints and registration;
    - `/translate` and the holder's loading;
    - the report job;
    - the chat modes and the router's hand-off;
    - the chart change;
    - the screens.

## SPEC changes (entered 2026-12-11)

| ID | Where | Change |
|---|---|---|
| OC-24 | TRANS-1.1.AC1 | "The supported language pairs" are en↔hi and en↔kn (K2). Each direction translates its test pairs: IITB's test set for Hindi, OPUS-100's `en-kn` test for Kannada. Hindi↔Kannada is refused with a suggestion. Kannada's BLEU on OPUS-100 is not a quality measure (S-17: its test strings very likely overlap MarianMT's training data) |
| OC-25 | TRANS-1.2.AC1 | "BLEU on test improves over base": on IITB's official test set, sacreBLEU's corpus BLEU with its signature, and the paired bootstrap's 95 % interval for the difference excludes 0 (rule 31) |
| OC-26 | EVAL-1.4.AC1 | "Tiny seq2seq": rule 25's model (4 + 4 layers, width 256, MarianMT's tokenizer, about 23 M parameters), trained from random weights on the same split version as the MarianMT it is compared with; both BLEU and chrF in one report |
| OC-27 | NFR-4 for phase 5 | The same text, direction, model and adapter give the same translation on this machine. Two seq2seq runs with the same data, config and seed give final validation losses within 2 % |

## Alternatives

| Option | Why not |
|---|---|
| A short GPU job per translation (as `generate`) | No memory change, but about 10–15 s of start-up for every chat translation. It is kept as the fallback if rule 8's measurement passes 1,450 MiB |
| Translation on the CPU in `inference` | 0.8 s a sentence, and about 740 MiB of host memory with fp32 beam search (S-17), more than on the card |
| NLLB-200-distilled-600M | One model for both pairs, with better Kannada, but 2.35 GB in fp32 and CC BY-NC 4.0 (K2) |
| A full fine-tune instead of LoRA | S-17: no better (11.82 against 11.95), 64 × the size, and REG-1.3 says adapters |
| Batch 32 | S-17: it spills past 6 GB at 128 tokens |
| A seq2seq decoder on the builder canvas | More general, and more work: new layers, two inputs, decoding. Left to M16 (K9) |
| An own small vocabulary for the scratch model | A smaller, fairer scratch model, but the two systems would no longer see the same tokens |
| Silent Hindi↔Kannada through English | A pivot hides its doubled errors; the refusal says what to do instead |
| Near-duplicate removal on pairs | MinHash on one-line sentences flags many true pairs |

## Consequences

- **Each model type is served one way:** LLM through Ollama, captioner and translation in `inference`, generation as a job.
- **`inference` gains a second kind of GPU model.** Its holder must keep "one GPU model at a time" across captioner, translator and `/predict` models. Its memory is K5's open measurement.
- **Seq2seq runs are the fifth kind of training run.** The family table is where M16 adds encoders and other seq2seq models.
- **EVAL-1.4's lesson is in the numbers:** about 1 BLEU from scratch against 11 to 12 pretrained, on the same pairs.
- **The parallel-text type** can be extended to other languages by script ranges and catalog entries, not code paths.
- **`uv.lock` changes**, and the `worker-gpu` image's rebuild downloads about 3 GB.
