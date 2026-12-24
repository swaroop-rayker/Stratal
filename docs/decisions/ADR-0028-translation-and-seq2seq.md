# ADR-0028: translation serving, parallel text, seq2seq training and the full chat

**Status:** Accepted by the owner on 2026-12-11, as proposed, with OC-24 to OC-27 ("Approve as proposed"). Addendum C (fine-tuning set up by the user) accepted 2026-12-23. Addendum D (NLLB, and models trained here, in the fine-tune list) accepted 2026-12-23. Proposed the same day. It applies the M15 kickoff decisions K2 and K4 to K10, and K12's chart item (approved 2026-12-11, "Approved as recommended"), with the numbers from spike [S-17](../spikes/S-17-translation.md). It also applies K5 as the owner decided it after S-17 ("Build, measure, then decide"). **Addendum B** (every language the pulled translators know) was accepted on 2026-12-12, with OC-28.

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

## As built

Decided by the owner on 2026-12-11 ("Yes, as proposed"), before part 1 was written:

- **Rule 13, sampling at ingest, not in the split.**
  - Why: the approved mockup (`M15-sheets_v1.html`, frame A) put *Sample* in the ingest form's *Advanced*. And sending all 1.66 M IITB pairs through `clean_text` and the split risks memory: the split already peaks at 1,879 of `worker-cpu`'s 1,900 MiB on 2 M rows (E-027).
  - How: `pairs_text.sample_train` and `sample_seed` draw the training pairs at ingest, from those that pass rule 10's checks, so the sample is of usable pairs. Validation and test pairs are all kept. The file is streamed twice.
  - What is not made: no full `iitb-en-hi` version. A bigger sample is another ingest.
- **Rule 12, a source's own split.**
  - How: with `pairs_text.own_split`, each pair carries the split its file's name gives (`train…`, `validation…` or `dev…`, `test…`) in its record (`own_split`). The split stage then keeps those splits: `_own_splits` in `split_stage.py`, a branch before `assign_splits`, which is not called. Carry-over does not apply.
  - Error cases: a version where only some pairs carry a split, or a group whose pairs come from two splits, is refused.
  - Your DATA-4 units are unchanged.
- **Where the languages live.** The language pair is manifest metadata, `stratal.languages` = `en>hi`, set at ingest and inherited by every later stage. `clean_text` reads it to check the scripts. Earlier versions have no such key, so their IDs are unchanged.
- **The pair checks.** `clean_text` gains a `pairs` setting (`PairChecks`: ratio 3, script share 0.5, 1,000 characters a side), which the parallel-text type turns on. It is written into the config only when set, so earlier versions keep their IDs. The reasons are `empty_side`, `too_long`, `length_ratio` and `script_mismatch`; duplicates are the usual `exact_duplicate`.
- **Rule 8, K5's measurement (2026-12-11).** On the live `inference` after a restart (a Florence-2 caption, an image search, a RAG question, then the four directions), `memory.peak` reached the 1,550 MiB limit (16,141 limit hits, no kill; anonymous memory ended at 1,337 MiB). That is past the 1,450 MiB bar, so it went to the owner as an ADR-0007 table. The owner chose "Move 250 from worker-gpu": `inference` 1,800 MiB, `worker-gpu` 2,400 MiB, the sum unchanged (ARCHITECTURE.md §2). A rerun at 1,800 MiB, step by step, showed MarianMT adds only 35 MiB. The Florence-2 caption step adds 927 MiB, and `inference` swaps (343 MiB), so the pressure predates M15. The owner chose "Keep, investigate first". Spike S-17c found the first caption adds 860 MiB that no setting reduced; the owner then chose "Keep 1,800, accept swap" (no requirement change). A MarianMT model loads in 2.0–2.7 s and holds 146 MiB of VRAM.
- **What a pair row holds.** `record` holds `{"source", "target", "own_split"?}`. `text` is the two sides on two lines, which search and dedupe read.
- **Rules 7 and 33, *Fast* in chat.** `api` reaches MarianMT through `inference`'s `/chat` in a new mode `translate`, not by calling `/translate`, so the answer uses the chat's one path to `inference` (its stream, its refusals as problem documents, *Stop*), and *Auto*'s `translator` route can answer the same way. `/translate` stays for direct use and tests. A detected source is sent as null, so `inference` finds it again and its answer says it was detected.
- **The `answer` event.** A translation streams as one `answer` event, not tokens: MarianMT and NLLB decode with beam search, which gives the whole sentence at the end. It carries `pairs` (each source sentence with its translation), which the answer's hover needs (SCREENS.md v9 §3f). The text is stored as the message's `content`, the rest as `details.translation`.
- **Addendum A5, how the NLLB job hands its result to `api`.** The `translate` stage writes `translated/<job_id>.json` on the data volume, and `api` removes it once the answer is stored: the chat message is the record. The stage's metrics (shown on the job page and in the event log) hold only counts and timings, never text. A stopped job writes the sentences it finished; since the batches run longest first, they are not a prefix, so each keeps its place and the rest are left out.
- **ADR-0025 Addendum A rule 2, what *Auto* translates.** Besides quoted text and text after a colon, the request's own pattern marks the text out: "translate X into Hindi" and "how do you say X in Kannada" (a stand-in such as "this" or "it" is asked back). A language named after the colon ("Translate: … into Kannada") is not part of the text. For a request not in English, the instruction words are taken out before the script is counted, so "आप कैसे हैं? in Kannada" is Hindi. The parsing is `stratal/translate/request.py`.
- **SCR-12, as built (G3 to come).** *Translate* and *Caption* are `translate.tsx` beside `generate.tsx`. Measured live on 2026-12-11: *Fast* answers in 0.4–0.8 s warm, 4–8 s with MarianMT's load; *Better* takes 20–36 s from send to answer (about 10 s before the job's stage starts, as a child process imports PyTorch; 7.7–12 s to load NLLB; 2.5 s to translate two sentences), against the mockup's "~10 s". A short text is one batch, so *Better*'s sentences arrive together, not one by one. While NLLB loads, `worker-gpu` reaches its 2,400 MiB limit (about 10,000 limit hits, a few MB swapped, no kill).
- **Addendum A3, the refusals' status.** `pair_unsupported` and `gpu_busy` are stored as refusals. `model_not_pulled` is stored as failed, as *Generate*'s is.
- **The parallel-text screens (G3 approved 2026-12-12).** Three read-only endpoints feed them (API.md §3.2): `POST /pipelines/preview` (the drawer's files, columns, defaults, first 5 pairs and scripts), `GET /versions/{id}/pairs` (SCR-03's tiles) and `GET /versions/{id}/pairs/sample` (a random or named pair). A version's `languages` is read from its manifest's `stratal.languages`. *Translate a sample* sends `translate.sample`; `api` reads the pair's target itself and stores it as `details.sample`, so the reference survives a reload.
- **The ingest refuses a column in the wrong script** (SCREENS.md v9 §3f's state). Before writing, it reads the first 200 pairs of each file; a side with under half its letters in its language's script stops the ingest: "The target column is 3 % Devanagari: is it Hindi?". The drawer's preview runs the same check, so the person sees it before *Start*.
- **Part 2, the fine-tune (rules 15–24, 30–32), as built 2026-12-12.**
  - The `seq2seq` stage reuses the image LoRA's checkpoint format (the adapter and AdamW's state in safetensors, the position and history in JSON, the last two kept), through an object of the same shape; there is no loss scaler in fp32.
  - **Found by the pause test and fixed:** LoRA's initial weights came from PyTorch's unseeded generator, so two runs with the same seed started differently (0.391 against 0.409 at step 50). The stage now seeds PyTorch with the run's seed before the adapter is made (OC-27).
  - Any of *Fast*'s ten directions can be fine-tuned; a multi-target base (en-dra) trains with its target tag, and an adapter is served only on its own base and direction.
  - SCR-09's form reads `GET /config/schemas/seq2seq` (the planned `GET /schemas/seq2seq`), and its estimate `POST /jobs/validate` (S-17's 0.094 s a step at batch 16 and 128 tokens).
  - The report job translates with the same MarianMT path as *Fast* (fp16, beam 4, `translate_batches`), one system at a time.
  - **The first real run, 2026-12-12** (`job_0322`, started from SCR-09, seed 17): iitb50k's 49,170 training pairs, one epoch of 3,073 steps in 7 min (0.13 s a step, against S-17's 0.094 s, which SCR-09's estimate still uses); validation loss 4.43 (base) → 3.99; 233 pairs cut at 128 tokens; VRAM peak 3.2 GB reserved; adapter `mv_35a72544e8d0`, 4.7 MB. Its report (report 38, 148 s): on the 2,506 test pairs, BLEU 9.87 → 11.29, +1.42 (95 % +1.09 to +1.79), chrF 32.3 → 34.7; 1,324 sentences better, 386 the same, 796 worse. TRANS-1.2.AC1 passes as OC-25 words it; the acceptance run confirms it.
  - NLLB's *Used for* on `/models` was the translator role's ("the base translation fine-tunes start from"), which Addendum A7 contradicts; it now reads "Better in chat, a GPU job; not fine-tuned".
- **Part 1b, every language (Addendum B), as built 2026-12-12.**
  - `translate/languages.py` holds the 202 codes. They were checked against NLLB-200's tokenizer: none missing, none extra.
  - `GET /translate/languages` feeds SCR-12's menus; *Fast*'s six are also built into the page, so *Fast* works if the list fails.
  - **A bug found by the new tests and fixed:** `inference` kept the target tag of the request that loaded opus-mt-en-dra. A Telugu request right after a Tamil one came back in Tamil. The tag is now set on every request. Live, the Telugu answer took 0.29 s with the model already loaded.
  - The text box sets `dir="auto"`, so Arabic and Hebrew are typed right to left.
  - Measured live: Tamil and Telugu with *Fast*; English → Marathi with *Better* in 18.8 s (5.6 s cold start); Arabic → English with *Better* in 14.7 s.

- **Addendum C, MarianMT's part (2026-12-23).**
  - `Seq2SeqConfig` gains C10's fields. The scratch run's earlier fixed behaviour became its defaults: label smoothing 0.1, a cosine schedule, and weight decay 0.01, PyTorch's AdamW default, which rule 29 did not name.
  - Target groups map to PEFT names (`self_attn.*`, `encoder_attn.*`, `fc1`, `fc2`); the default groups wrap exactly the modules wrapped before, tested against Marian's module names.
  - Accumulation is in the step loop (contract rule 4a); with 1 it is the old loop, by test.
  - The continuation rules (C3) live in `train/adapter_parent.py`, shared by the three families.
  - A report after a continued run includes the parent only when it was trained on the same split, by rule 30 as narrowed in part 3; otherwise it is the base against the new adapter.
  - **C9, measured on iitb50k (2026-12-23), 500 steps each, then cancelled.** `job_0329`, the defaults: 3,169 MiB reserved, 2,486 allocated. `job_0330`, rank 64 with feed-forward targets: 3,503 reserved. The old fixed estimate of 2,700 MiB counted the allocated peak and was 17 % below the reserved one. It is now 3,260 MiB at the defaults (reserved plus 90 MiB of context), plus 47 bytes for each trainable parameter beyond the default's (`lora_vram_mb`).
  - **The screens (SCREENS v11, mockup `M15-finetune_v1` frames A–E), 2026-12-23:** the drawer's *Fine-tune (LoRA, QLoRA)* kind (`TrainDrawer`) and SCR-09's three steps (`FineTuneRun`, `/runs/new?kind=finetune`, `?model=`, `?from=`, `?version=`). The settings form is generated from each shape's schema in sections; `kind=seq2seq` and `kind=lora` still open their earlier pages, for old links and *Run again*. The target-module defaults became plain values rather than factories, so the schema shows them.
  - `GET /fine-tune/bases` (C2) is `api/fine_tune.py`; its refusals are C4's, with Qwen's unquantised LoRA estimated at 7.0 GB from the weights file and S-12's activations.
  - On the card: a continued run's first validation loss equals its parent's last within 1e-4, and feed-forward targets train 2,162,688 parameters at rank 16, as estimated (`test_RUN_1_10_AC4_*`, `test_TRANS_1_2_C10_*`).
- **EVAL-1.4, the model from scratch (2026-12-23).**
  - `method: scratch` runs in the same `seq2seq` stage and loop as the LoRA. Its random weights come from the seed; its checkpoint holds the whole model (`lora_checkpoint`'s `weights_of` and `load_weights`). The loss is label-smoothed for training and plain for validation, so runs compare.
  - No base loss is measured, and the version has no parent: there is nothing it was adapted from.
  - AdamW keeps PyTorch's default weight decay (0.01), as spike S-17 did; rule 29 does not name it.
  - **Rule 30 narrowed: a report takes systems from the same split only,** not the same dataset. A model trained on another split of a dataset may have seen this split's test pairs. `GET /model-versions/{id}/report-systems` lists those allowed.
  - A scratch run's own report includes the split's newest adapter, so one report shows all three.
  - `/models` shows a scratch model's validation loss as its main metric, as an adapter's.
- **Rule 37, charts (2026-12-23).** The rule's fallback applies: charts load lazily, and ECharts stays out of pre-bundling.
  - Measured in the dev server's image at 400 MB: the pre-bundling step alone was killed for memory 2 times out of 2. The setup without it survived the same load.
  - How: `React.lazy` around the live chart and the lane chart, in `ChartSlot.tsx`. `/datasets` now loads no chart file; before, a page load could ask for about 590.
- **Rule 36, the acceptance run (2026-12-23).** Every cell answered on the live stack. The fine-tune run again with the first one's config and seed reached the same validation loss (3.991115) and BLEU 11.27 against 11.29 (OC-25 and OC-27 met). The figures are in README's *Phase-5 acceptance*.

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

## Addendum A: NLLB-200 as a second translator, run as a short GPU job (2026-12-11, accepted)

**Accepted by the owner on 2026-12-11, as proposed ("Approved as proposed"), with OC-24 amended.** **For** TRANS-1.1, UI-1.1, and the owner's choice after [S-17b](../spikes/S-17b-nllb.md) ("Add as GPU job", 2026-12-11). It amends K2 and rule 1. MarianMT stays as approved: the default, the fast path in `inference`, and TRANS-1.2's base.

**Context.**
- **Quality:** NLLB-200-distilled-600M translates about twice as well as MarianMT on the same 500 IITB pairs (en→hi BLEU 23.55 against 10.84), and it translates directly between Hindi and Kannada.
- **Size:** it needs 2.06 GB of VRAM and 1.93 GB of host memory, and loads in 9.4 s. That is more than `inference`'s whole 1,550 MiB, but 73 % of `worker-gpu`'s 2,650 MiB.
- **Fine-tuning:** LoRA and QLoRA on IITB made it slightly worse.

**Decision.**

A1. **Two engines in *Translate*:**

| Engine | Directions | Where it runs | Speed |
|---|---|---|---|
| *Fast*, the default | MarianMT's four, rule 1 | `inference` | about 0.2 s a sentence |
| *Better* | NLLB, all six directions among English, Hindi and Kannada, Hindi↔Kannada included | a short GPU job | about 10 s to load, then about 0.4 s a sentence |

- Hindi↔Kannada is offered with *Better* only. With *Fast*, the answer offers *Translate with NLLB* instead of refusing.
- The engine is stored with the message, and the footer names the model and its licence (CC BY-NC 4.0).

A2. **An NLLB translation is a short GPU job** (as ADR-0026 rule 1):
- kind `translate`, one stage `translate`, on the GPU queue;
- under the lease and the 0.85 cap, in one child process that exits when done;
- weights loaded from the fp32 file as fp16, straight to the card.

The lease estimate is 2.4 GB (S-17b: 2,059 MiB allocated). The job records its VRAM and host-memory peaks (NFR-1, NFR-2).

A3. **Busy:** while another job holds the lease, or waits for the GPU, an NLLB request is refused at once with `gpu_busy` naming that job. It does not queue behind a training run (as ADR-0026 rule 8). *Fast* is offered instead when the direction allows it.

A4. **The language codes** are NLLB's own: `eng_Latn`, `hin_Deva`, `kan_Knda`. The target is forced as the first token (`forced_bos_token_id`). Decoding is deterministic, beam 4 with no sampling (OC-27). Sentence splitting and the 2,000-character limit are rule 4's.

A5. **The chat path** is *Generate*'s (ADR-0026 rule 28):
- `api` creates the job and streams its progress ("Loading NLLB-200 (fp16)…", the cold start, "Sentence 3 of 5") over the conversation's SSE stream, then the translation;
- `inference_requests` holds `kind` `translate`, `model` `nllb-200-distilled-600m`, its revision, `cold_start` true, `load_ms` and `total_ms` (NFR-6).

A6. **In *Auto*:**
- the `translator` route keeps *Fast* for MarianMT's four directions;
- a Hindi↔Kannada request hands off to the NLLB job, as `image_gen` hands off to *Generate*;
- the answer names the engine and offers the other where both apply.

A7. **NLLB is not fine-tuned in M15** (S-17b: no gain on IITB). Seq2seq runs (rules 15–24) take MarianMT bases only. NLLB adapters are left to M16's adapters for every model type.

A8. **What is not done:**
- no fp16 copy of the weights on disk (it would halve the 2.46 GB file and the load; S-17b did not measure it);
- NLLB is never served in `inference`;
- no languages beyond English, Hindi and Kannada.

A9. **The acceptance run (K11)** adds one cell: a Hindi→Kannada translation through *Better* in manual mode, and through *Auto*.

**SPEC change, OC-24 amended:**
- "the supported language pairs" are en↔hi and en↔kn with MarianMT;
- and all six directions among en, hi and kn with NLLB-600M, Hindi↔Kannada included;
- TRANS-1.1's own text already names "MarianMT / NLLB-600M distilled".

**Alternatives.**

| Option | Why not |
|---|---|
| NLLB in `inference` | About 1 GB more for `inference`, taken from other containers (an ADR-0007 change), for a model used now and then |
| NLLB replacing MarianMT | TRANS-1.2 fine-tunes MarianMT, and NLLB's LoRA did not improve on IITB; a 10 s cold start on every chat translation |
| Hindi↔Kannada through English with MarianMT | S-17b: NLLB's direct route does better, and a pivot hides its doubled errors |

**Consequences.**
- *Translate* has a fast default and a slower, better option.
- Hindi↔Kannada is possible.
- A `translate` job joins `generate` as a chat-started GPU job; while training holds the card, only *Fast* answers.
- The non-commercial licence is shown where NLLB answers.

## Addendum B: every language the pulled translators know (2026-12-12, accepted)

**Accepted by the owner on 2026-12-12, as proposed ("Approved as proposed"), with OC-28 entered.** Proposed the same day at the owner's request ("When I select Better, it should give me more language options, whatever languages it supports … and for Fast, whatever languages that smaller model supports"). The owner chose the recommended option in each of the proposal's four choices (`docs/drafts/M15-more-languages-proposal-v1.md`): all 202 NLLB entries with search; Malayalam, Tamil and Telugu added to *Fast*; *Auto* unchanged; built now as part 1b. **For** TRANS-1.1 and UI-1.1. It amends K2, rule 1, rule 5 and Addendum A1 and A4. No model is downloaded: the pulled ones already hold these languages.

**Context.**
- **opus-mt-en-dra and opus-mt-dra-en**, pulled for Kannada, also translate Malayalam, Tamil and Telugu with English (target tags `>>mal<<`, `>>tam<<`, `>>tel<<`). Their model cards give Tatoeba BLEU of 13.1, 9.0 and 7.1 into them, and 42.0, 30.2 and 15.9 out of them (Kannada: 4.7 and 9.1).
- **NLLB-200-distilled-600M's tokenizer** holds 202 language codes in 28 scripts. 126 of them are in Latin script, 21 in Arabic, 12 in Cyrillic and 10 in Devanagari.

**Decision.**

B1. **The languages each engine offers:**

| Engine | Languages | Directions |
|---|---|---|
| *Fast* | English, Hindi, Kannada, Malayalam, Tamil, Telugu | each with English, both ways (10) |
| *Better* | NLLB-200's 202 codes, named by FLORES-200's list | any to any |

- A language is named by its own code: the ISO 639-1 code where it has one (`en`, `hi`, `kn`, `ml`, `ta`, `te`, `fr`, …). Otherwise it uses NLLB's code (`ace_Arab`, `kas_Deva`, …). A table in `translate/languages.py` maps each code to its NLLB code, its English name and its script.
- The type `Language` becomes a string checked against the chosen engine's table. A language or direction the engine lacks is refused with `pair_unsupported`. With *Fast*, the refusal offers *Better* (A1's rule, widened from Hindi↔Kannada to every direction *Fast* lacks).

B2. **Measured or offered.**
- OC-24's measured directions are unchanged: en↔hi and en↔kn, each with its test set.
- Every other language is *offered, not measured*. The menus group the languages that way, and the answer's footer names the model as before.

B3. **Detection by script (amends rule 5):**
- A script that one offered language alone uses gives that language, as now. Examples: Kannada, Tamil, Telugu, Malayalam, Gujarati, Thai, Greek and Korean scripts.
- A shared script gives a default: Latin → English, Devanagari → Hindi, Arabic → Modern Standard Arabic, Cyrillic → Russian, Han → Chinese (Simplified), Bengali → Bengali, Ethiopic → Amharic, Hebrew → Hebrew. The footer's "found from the script" then adds "choose *From* if it is another language".
- *Fast* detects only among its six languages.

B4. **Sentence splitting (amends rule 4):**
- Sentences also end after `。 ？ ！ ؟ ۔ ። ॥`.
- Text with no sentence marks, as in Thai, is cut at the 2,000-character limit's rules only.

B5. **SCR-12** (SCREENS.md v10 §3f, then a G2 mockup):
- *From* and *To* become searchable menus.
- *Better*'s menu lists "Measured here" (English, Hindi, Kannada) first, then "All NLLB languages", A to Z.
- *Fast*'s menu shows its six languages, with the model card's BLEU in each one's tooltip.
- `--font-script` gains system and Noto fallbacks for the other scripts; nothing is downloaded.

B6. **Not changed:**
- *Auto*'s translator route still names English, Hindi and Kannada only (ADR-0025 Addendum A).
- Parallel-text datasets stay en, hi and kn (DATA-5.4).
- TRANS-1.2 fine-tunes MarianMT en→hi only.

**Consequences.**
- *Translate* reaches about 200 languages through *Better*, many of them poorly translated by a 600M model. The menu says which are measured here.
- Detection is a guess for languages that share a script, and the answer says so.
- The NLLB job, `inference`'s `/translate` and `/chat`'s `translate` settings take the wider codes. The API's language fields change from an enumeration to a string (API.md).

## Addendum C: fine-tuning set up by the user, one kind for every pulled base (proposed 2026-12-23)

**Status:** Accepted by the owner on 2026-12-23 ("Approved, you write"): the agent writes every change, the QLoRA loading and its VRAM estimate (owner units, ADR-0014 rule 15) included. It applies SCREENS v11 and `design/screens/M15-finetune_v1.html`, approved by the owner on 2026-12-23 with the recommended option in each of open point 14's choices (a)–(e), and RUN-1.10.AC4. Rules C1–C9 are shared by every fine-tune; ADR-0014 Addendum C (QLoRA of the LLM) and ADR-0026 Addendum A (the image LoRA) add what is specific to each. Rules C10–C13 are this ADR's own: MarianMT's LoRA.

### Context

M15 part 2 built three fine-tunes, each reached as a separate kind with most of its choices fixed:
- *Translation fine-tune* (MarianMT LoRA, rules 15–24);
- *Image LoRA* (SD 1.5, ADR-0026 rules 9–21);
- QLoRA of Qwen3-1.7B (ADR-0014 Addendum B), which only the API reaches.

They all start from the downloaded base. The owner asked for one *Fine-tune* option: choose the model and its lineage, then the dataset, then LoRA or QLoRA with every setting open. Some of the fixed choices become settings, which changes all three ADRs; hence this addendum, before any code.

### Decision

#### Shared rules (every fine-tune)

C1. **One kind on screen, three request shapes underneath.**
   - The *Train a model* drawer has one kind, *Fine-tune (LoRA, QLoRA)*, in place of *Translation fine-tune* and *Image LoRA*.
   - It leads to SCR-09's three steps: model and lineage, dataset, method and settings.
   - The API keeps its three request shapes: `seq2seq` (MarianMT), `lora` (SD 1.5) and `qlora` (Qwen). The page picks the shape from the chosen base's family.
   - No new job kind or stage. Existing runs, versions and reports are untouched.

C2. **A new read-only endpoint, `GET /fine-tune/bases`,** so the rules stay on the server. For each pulled base that can be fine-tuned, it returns:
   - its family (`marian`, `sd`, `qwen`), its role and size;
   - the dataset type and direction it learns from;
   - each method, `lora` or `qlora`, either allowed or refused with its reason in words (C4);
   - its adapter lineages and their versions, newest first, with each version's rank, epochs, date and main metric.

   A base that is not pulled is listed, greyed, with its pull command. NLLB is listed as refused: "not fine-tuned here: no gain on IITB" (Addendum A7).

C3. **Starting from an adapter (RUN-1.10.AC4).**
   - Every config gains `init_from: str | None`, the ID of an adapter version trained here; `None` starts from the downloaded base, as today.
   - The adapter must share its base, at the same revision, its family and its method: a LoRA continues as a LoRA, a QLoRA as a QLoRA. Anything else is refused with `422 validation_error` at `loc: [<shape>, "init_from"]`, naming the mismatch.
   - The run loads the adapter's weights and trains them further. **Locked to the adapter's values,** shown read-only on SCR-09: rank, alpha, target modules and, for QLoRA, the quantisation.
   - **Chosen freely:** everything else, including a different dataset version of the same type and direction.
   - The optimizer state starts fresh; the adapter's own run is not resumed, so its learning-rate schedule is not either.
   - **Registration:** the new version joins the adapter's lineage with it as parent (REG-1.1). Retention never deletes a parent in use (REG-2.8, already true for adapters).
   - **Report:** the base, the parent adapter and the new one, on the new run's test split (rule 30).

C4. **Methods that cannot work are refused before the run, with their reason** (open point 14 (c)):
   - **QLoRA on MarianMT:** refused. The base is 0.3 GB in fp32, so 4-bit saves almost nothing, and bitsandbytes' 4-bit layers are untested on Marian here.
   - **LoRA on Qwen3-1.7B:** refused when its estimate exceeds the cap: about 7.0 GB at the defaults, against 5.1 GB.
   - **QLoRA on SD 1.5:** not offered. The UNet is fp16 and already fits (ADR-0026 rule 21).

   A refusal comes from the same estimate as the run's (C8), so changing a setting can make a method allowed.

C5. **Fixed choices that become settings.** Each family's addendum lists its own. Every new field's default is today's fixed behaviour, so a run with defaults trains exactly as before, and no `algorithm_version` changes.

C6. **Every field is stored with the run (NFR-4).** The run's events name every value that differs from its default ("rank 32 (default 16)").

C7. **Changed settings are visible.** On SCR-09:
   - a field whose value is not its default shows *reset to …*;
   - *Reset to defaults* resets the whole step;
   - the defaults come from the schema (UI-2.3), not from the page.

C8. **The estimate covers the new settings.** `POST /jobs/validate` recomputes it on every change: rank and target modules (trainable parameters and AdamW), quantisation (the base's size), batch and tokens (activations). A setting over the cap is refused there and at `POST /jobs`, with the field to change (NFR-1.AC1). Each family's estimate is checked against a measured peak (C9).

C9. **Measurements before the defaults are trusted.** During the build, one short run per new setting that changes memory, recorded in each ADR's *As built*:
   - MarianMT at rank 64 with feed-forward targets;
   - Qwen with `fp4` and with `fp16` compute;
   - SD 1.5 with feed-forward targets.

   Only an estimate more than 10 % below its measured peak changes, never the cap.

#### MarianMT's LoRA (rules 15–24)

C10. **New fields in `Seq2SeqConfig` (method `lora`).** Defaults are today's behaviour:

   | Field | Default | Allowed | Today |
   |---|---|---|---|
   | `rank` | 16 | 1–64 (was 4, 8, 16, 32) | |
   | `alpha` | 16 | 1–256 (was 1–64) | |
   | `target_modules` | `["self_attn", "cross_attn"]` | any non-empty subset of `self_attn` (encoder and decoder), `cross_attn`, `feed_forward` (`fc1`, `fc2`) | every attention, fixed |
   | `schedule` | `constant` | `constant`, `linear`, `cosine` | constant, fixed |
   | `weight_decay` | 0 | 0–0.1 | 0, fixed |
   | `accumulate` | 1 | 1–64 | 1, fixed |
   | `label_smoothing` | 0 | 0–0.3 | the scratch model only |
   | `grad_clip` | 1.0 | 0 (off) to 10 | 1.0, fixed |
   | `init_from` | none | an adapter version (C3) | |

   - `epochs` stays at most 10 for the LoRA (rule 29's split), and batch at most 16 (rule 18).
   - With `accumulate` above 1, pause, cancel and heat are checked between optimizer updates, never inside an accumulation, as ADR-0026 rule 17.

C11. **`feed_forward` targets** add `fc1` and `fc2` in every encoder and decoder layer: 983,040 more trainable parameters at rank 16 (12 layers × 2 × 16 × (512 + 2,048)), against 1,179,648 for every attention. The family table (rule 17) gains a column of target groups, so a later family adds its own.

C12. **The from-scratch model is not a fine-tune.** It moves to M16's encoder–decoder template (SCREENS v12, T-H). Until then, *Seq2seq from scratch* stays a separate kind in the drawer, with its settings as built in part 3.

C13. **SCR-11 and the report** name the starting point: "from the base" or "continues `mv_…`".

### Alternatives

- **One generic `finetune` request shape for every family.** Rejected: it would rewrite three working stages and their tests for no gain in what a run does. The page already hides the shapes.
- **Every PEFT option as a field** (`use_rslora`, DoRA, LoftQ, per-module ranks). Rejected for now: each needs its own test on this card. They can be added as fields later under the same rules.
- **Letting a continued adapter change its rank or targets.** Rejected: the weights would not match. The way to do that is a new run from the base.
- **Carrying the parent's optimizer state.** Rejected: its schedule belongs to a finished run. A fresh AdamW is what RUN-1.10 does for networks.

### Consequences

- Three configs gain fields; their schemas, SCR-09's form and the estimates change. Old runs keep their stored configs; reading them fills the new fields with today's fixed values.
- One new endpoint (C2) and three `init_from` checks; the lineage view shows continued adapters as children.
- The image LoRA's Kaggle bundle (ADR-0027) carries the new fields. `run.py` uses the same stage code, so the byte-identity test covers it.
- **Who writes what (ADR-0012):**
  - the QLoRA loading and its VRAM estimate were owner units (ADR-0014 rule 15), and so are the training loops;
  - the new options touch both, so the owner decides at approval who writes those changes;
  - the endpoint, schemas, forms and checks are plumbing.
- **Tests,** each named with its requirement ID:
  - each new field changes the model or the run as its help says;
  - `init_from` is refused for a different base, revision, family or method;
  - a continued run's first validation loss equals its parent's last on the same data (RUN-1.10.AC4);
  - the defaults reproduce today's run exactly, with the same seed and the same losses;
  - each estimate stays within 10 % of its measured peak (C9).

## Addendum D: NLLB, and every model trained here, in the fine-tune list (proposed 2026-12-23)

**Status:** Accepted by the owner on 2026-12-23 ("Approved"). Asked by the owner on 2026-12-23: "NLLB-200 is listed in model section in fine-tune but not selectable, make it selectable even though LoRa accuracy did not improve. and also let it list every and any model that is fine-tunable from the model registry." It reverses Addendum A7 and widens C2's list. It also changes the approved mockup `M15-finetune_v1` frame B, where NLLB is greyed.

### Context

- **NLLB.** A7 kept NLLB out of fine-tuning because spike S-17b's LoRA lowered its BLEU on IITB (23.46 → 22.55). S-17b also showed that it runs on this card: the base in bf16, LoRA on every attention at rank 16, batch 4 at 128 tokens, 3,032 MiB allocated at the peak, 0.105 s a step, 18 MB adapters. The owner wants to try it on other data anyway.
- **The registry.** C2 lists the downloaded bases and the adapters trained on them. Models trained here from their own weights are not listed: the builder's networks (`tabular_mlp`, `lstm_text`), which RUN-1.10 can already continue, and the from-scratch seq2seq model, which nothing can continue yet.

### Decision

D1. **NLLB is fine-tunable with LoRA.** The family table (rule 17) gains a row `nllb`:
   - **the base:** `nllb-200-distilled-600m`;
   - **target groups:** the same names as MarianMT's, since NLLB (M2M-100) names its layers the same way: `self_attn.*`, `encoder_attn.*`, `fc1`, `fc2`;
   - **frozen and trained:** the base in bf16, the LoRA in fp32, as S-17b ran it.

D2. **Its directions:** any split whose two languages are both among NLLB's 202 codes (Addendum B's table). The tokenizer is given the source and target codes (`eng_Latn`, `hin_Deva`, …). Each target begins with its language token, and the report forces that token when it decodes, as the *Better* engine does.

D3. **Its settings** are C10's, with NLLB's own limits and defaults:
   - **batch:** at most 4, default 4 (S-17b: batch 8 ran out of memory, since the 256,206-token output layer's gradient is about 1 GB);
   - **memory estimate:** S-17b's 3,032 MiB allocated plus a 20 % margin for the reserved peak, until the first real run measures it (C9's rule). As C9 found for MarianMT, the reserved peak is above the allocated one.

D4. **QLoRA on NLLB stays refused**, with S-17b's reason in words: it saves 0.5 GB on the base but not at the peak (the output layer), and is 2.5 times slower.

D5. **NLLB's report** is rule 30's, with NLLB as the base: beam 4 and the forced target token, on the split's test pairs. A note says what S-17b found on IITB. **An NLLB adapter is not offered in chat:** *Better* stays the base model, run as a job, as Addendum A has it.

D6. **The page says it plainly.** Choosing NLLB shows a note in step 1: "On IITB, LoRA lowered NLLB's BLEU from 23.46 to 22.55 (S-17b). It may still help on other data; the report after the run will show."

D7. **The list also shows "Trained here":** every model in the registry that a stage can continue. Each is grouped by task, with its newest versions as the starting points.
   - **Builder networks** (classification, regression): method *Full fine-tune* (RUN-1.10: all weights, optional frozen layers and head reset). It continues on SCR-09's network page (`/runs/new?init_from=…`, SCREENS v3), which already does this.
   - **The from-scratch seq2seq model:** method *Continue training*. It is new: `method: scratch` with `init_from` loads the model's own weights and keeps its layers, width and heads, as C3 keeps an adapter's rank. Its first validation loss equals its parent's last (RUN-1.10.AC4).
   - **Not listed:** classical models, which only re-fit (ML-1.6 is still a proposal); downloaded models that no stage trains (the captioners, CLIP, the embedder, the GGUF chat model). Adapters stay under their base, as now.

### Consequences

- `GET /fine-tune/bases` gains NLLB's LoRA and a list of trained models. The seq2seq stage gains the `nllb` family and scratch continuation.
- **Requirements:**
  - TRANS-1.2 covers NLLB adapters as well as MarianMT's;
  - RUN-1.10.AC4 is widened to a from-scratch seq2seq model.
- **Tests:** an NLLB LoRA on a tiny split, on the card, with its estimate checked against the run's peak (C9); scratch continuation starting at its parent's validation loss; the list's groups and refusals.
- About 2.5 GB more on the card while an NLLB run trains, against MarianMT's 0.3 GB base. One epoch of 50,000 pairs at batch 4 is about 22 minutes (S-17b's 0.105 s a step).

### As built (2026-12-23)

- **Family table:** `Family` gains `base`, `weights`, `max_batch`, `default_batch`, `vram_mb`, `default_trainable` and `step_seconds`; MarianMT's row keeps C9's figures. `family_of(role)` still picks MarianMT for a direction, and NLLB is chosen by the request's new field `family` (`marian` | `nllb`). The schema carries `nllb_defaults` (`batch_size` 4) beside `scratch_defaults`. A scratch model with `family: nllb` is refused, since it uses MarianMT's tokenizer.
- **The stage:** NLLB loads with `AutoModelForSeq2SeqLM` in bf16, its tokenizer given `src_lang` and `tgt_lang`; forward passes run under bf16 autocast (`amp()`), as S-17b ran them, and the LoRA stays fp32. MarianMT's path is unchanged.
- **E-040:** the first real run (`job_0335`) ran out of memory measuring the base's validation loss, at 16 pairs a batch with a 256,206-token output. Validation now runs at most at the family's largest training batch (`eval_batch()`: NLLB 4).
- **C9 measurement, `job_0336`** (iitb50k, the defaults: rank 16 on every attention, batch 4, 128 tokens): 4,401 MiB reserved at the peak, steady from the first hundred steps, so **4,490 MiB** with the CUDA context. That is 23 % above D3's 3,640, so the estimate is the measurement. Steps took 0.163 s on average (S-17b: 0.105), so a full epoch of 49,170 pairs is about 33 minutes. The base's validation loss 1.7150 fell to 1.5483 by step 500. The run was cancelled at step 1,049 once the peak was known; BLEU on IITB was not measured again.
- **Report (D5):** `NllbTranslator` takes an `adapter_dir` and merges it, as MarianMT's translator does; the report picks NLLB's translator when its base is NLLB. Chat's adapter menu needed no change: it asks for the direction's MarianMT base, so an NLLB adapter never matches.
- **Scratch continuation (D7):** `adapter_parent` gains the shape `scratch` (lineage `seq2seq-scratch`, a `full` version, the same tokenizer and revision, the same direction; `layers`, `width` and `heads` locked). The stage loads the parent's `model.safetensors` strictly into the rebuilt model and records `start_val_loss`.
- **The list (D7):** `GET /fine-tune/bases` appends a `trained` group, one item per lineage with trained versions that still have weights: builder networks (spec name `graph`, `mlp` or `small_cnn`; method `full`, shape `network`) and from-scratch models (method `continue`, shape `scratch`). The page sends a network to `/runs/new?init_from=<version>`.
- **Tests:** `tests/unit/test_TRANS_1_2_D_nllb_settings.py`, `tests/unit/test_E040_nllb_validation_batch.py`, `tests/integration/test_TRANS_1_2_D_nllb_and_scratch.py` (an NLLB LoRA with its report and the chat menu; a scratch model continued), `test_RUN_1_10_AC4_D7_a_trained_network_is_listed_to_fine_tune` in `test_M11_fine_tune.py`, and three page tests in `FineTuneRun.test.tsx`.
