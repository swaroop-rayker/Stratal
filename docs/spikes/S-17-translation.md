# S-17: translation serving, fine-tuning and a scratch seq2seq

| | |
|---|---|
| For | M15; TRANS-1.1, TRANS-1.2, EVAL-1.4; K5 (where translation runs), K8 (how TRANS-1.2 fine-tunes), K9 (the scratch model); ADR-0028 (to be written); the stop rules in [MILESTONES.md](../MILESTONES.md#spike) |
| Run | 2026-12-11, RTX 4050 Laptop (6,141 MiB); torch 2.15.0+cu132, transformers 5.23.0, peft 0.21.3, sacreBLEU 2.6.0, sentencepiece 0.2.3 (installed into each throwaway container; the images are not rebuilt) |
| Models | `opus-mt-en-hi` @ `43211ff5`, `opus-mt-en-dra` @ `fc575dca` (Hugging Face's conversion bot's safetensors pull-request commits, K3), offline |
| Data | IIT Bombay English–Hindi (`sources/iitb-en-hi-raw`). Fine-tuning uses `iitb50k`, 50,000 pairs drawn with seed 17 from the 1.66 M training pairs that pass K6's checks (both sides non-empty, length ratio ≤ 3, Latin source, Devanagari target). Every test is on the first 500 checked pairs of IITB's official test set. English→Kannada is tested on OPUS-100's `en-kn` test pairs |
| Script | `scripts/spikes/s17_translation.py`; every row is in `S-17-results.jsonl` |
| Status | **Reported 2026-12-11.** The LoRA stop rule is not triggered: LoRA beats the base, BLEU 10.85 → 11.95. The serving stop rule is **borderline**: MarianMT fits in `inference` only by an estimate, at about 90 % of its 1,550 MiB, so K5 comes back to the owner (below) |

## How it was run

- Each mode ran in a fresh `worker-gpu` container (2,650 MiB limit), holding the GPU lease.
  - BLEU and chrF are sacreBLEU's corpus scores with its default tokeniser.
  - Beam search uses the model's own setting (4 beams); greedy decoding is also shown.
- **The first two fine-tuning runs (batch 32) went past the card's 6 GB:**
  - VRAM: 7.8 GB reserved for LoRA and 8.7 GB for the full fine-tune. Windows spilled the excess silently into shared memory, as noted in ARCHITECTURE's machine facts.
  - Host memory: both also hit `worker-gpu`'s limit, 1,478 and 4,472 times, without a kill.
  - **What still stands from them:** their BLEU (LoRA 12.39, full 12.08). Their time and memory figures are not used.
  - **The reruns** used the cap S-15 used (PyTorch at 0.85 of the card, ADR-0006 rule 8, so going over raises out-of-memory instead of spilling), batch 16, and the corpus table freed after sampling.

## Results

### Serving (K5, TRANS-1.1)

| Run | Load | VRAM (NFR-1) | Sentences a second (batch 1 / 16) | BLEU beam (greedy) | chrF |
|---|---|---|---|---|---|
| en→hi, GPU fp16, 500 pairs | 1.2 s | 352 MiB allocated, 562 MiB with the context | 5.7 / 48.5 | 10.84 (10.09) | 32.9 |
| en→hi, CPU fp32, 200 pairs | 1.5 s | — | 1.3 / 4.0 | 9.16 (8.88) | 31.1 |
| en→kn (`>>kan<<`), GPU fp16, 500 pairs | 1.4 s | 375 MiB allocated | 14.7 / 100.9 | 82.93 (81.45) | 90.0 |

- **English→Hindi:** one sentence in about 0.17 s on the card. Examples:

  | Source | MarianMT | Reference |
  |---|---|---|
  | "A black box in your car?" | "अपनी कार में एक ब्लैक बॉक्स?" | "आपकी कार में ब्लैक बॉक्स?" |
  | "It was not something people wanted." | "ऐसा कुछ नहीं था जो लोग चाहते थे ।" | "यह ऐसी चीज नहीं है, जिसे लोग चाहते थे।" |

  IITB's references are free translations of news text, so absolute BLEU is low; the comparison between systems is what counts.
- **English→Kannada's 82.9 is not a quality measure.**
  - OPUS-100's `en-kn` test is mostly short software-interface strings ("Percentage:", "Thailand"), with artefacts such as "ಥೈಲ್ಯಾಂಡ್Name".
  - Helsinki-NLP's models were trained on the OPUS collections those strings come from, so the test very likely overlaps the training data.
  - It shows that the pair works (TRANS-1.1.AC1), not how well.
- **CPU:** about 0.8 s for one sentence, and four times slower than the GPU at batch 16. Its host memory peaked at 1,096 MiB anonymous (fp32 weights and beam search).

### Host memory: does MarianMT fit in `inference`? (K5)

| Measure | Anonymous memory (MiB) |
|---|---|
| A fresh process, imports and test pairs | 365 |
| + CUDA context | 397 |
| + MarianMT fp16 loaded to the card | 626 (+230) |
| + the first translation (CUDA's kernel libraries load on first use) | 1,342 (+716) |
| Same, with cuBLAS, cuDNN and attention loaded first | 804 → 1,030 after loading (+226) → 1,376 after translating (+346) |
| **One process doing what `inference` does:** its imports, the RAG embedder, a Florence-2 caption on the card, released, then MarianMT and 500 translations | 549 → 654 (embedder) → 1,601 (caption) → 1,593 (released) → **1,673 (MarianMT loaded) → 1,700 (translated)**; peak 1,730 |

- **MarianMT itself adds about 80 MiB loaded, plus about 30 MiB translating,** in a process that has already captioned on the card. Almost everything else is CUDA's libraries, which `inference` loads anyway the first time it uses the GPU.
- That last process was **killed at 1,550 MiB during the Florence-2 caption, before MarianMT loaded.** It used a large report image and a long caption, so it is heavier than `inference` as measured in M13: 1,257 MiB with Florence-2, image search and RAG used.
- **Estimate for the real service:** 1,257 + about 135 ≈ **1,390 MiB, 90 % of 1,550.** It fits, but within the 10 % margin, so the decision comes back to the owner as an ADR-0007 change (as M14's K4 set). The estimate rests on M13's figure, not on a measurement of `inference` with MarianMT in it, which needs M15's code.

### Fine-tuning (K8, TRANS-1.2): one epoch of `iitb50k`, batch 16, under the cap

| Method | Trained | Step | Time | VRAM allocated / reserved | Host (anonymous / cgroup peak) | Saved | BLEU base → tuned | chrF |
|---|---|---|---|---|---|---|---|---|
| LoRA r16, α 16, q/k/v/out on all attention (self and cross), lr 5e-4, fp32 | 1.18 M of 76.4 M (1.5 %) | 0.094 s | 5.4 min | 2,486 / 4,824 MiB | 1,661 / 2,169 MiB | 4.5 MB | **10.85 → 11.95** | 32.9 → 35.9 |
| Full, lr 5e-5, fp32 | 76.4 M | 0.149 s | 8.4 min | 3,288 / 5,128 MiB | 1,870 / 2,434 MiB | 290 MB | 10.85 → 11.82 | 32.9 → 35.5 |

- **The LoRA stop rule is not triggered.** LoRA beats the base on BLEU (+1.1) and chrF (+3.0), and matches or beats a full fine-tune at 1.5 % of the trained weights and 1/64 of the size. K8 stands as planned.
- **"Reserved" is the allocator keeping freed blocks up to the cap.** What the run needs is the allocated figure, 2.5 GB. NFR-1's 5.5 GB is respected either way.
- **The largest single cost is the output layer.** Logits over MarianMT's 61,950-token vocabulary, at 16 × 128 positions, take 0.5 GB in fp32, and the loss needs a copy and a gradient of them. That is why batch 32 went past the card.
- **Host memory.** The IITB table took the process to about 815 MiB before the model loaded. A training stage should read the dataset version's rows, not a 1.66 M-row source.
- **Examples after LoRA:** "A black box in your car?" became "आपकी कार में एक ब्लैक बॉक्स?" (the reference's "आपकी"); "थे ।" became "थे।", IITB's spacing.

### Scratch seq2seq (K9, EVAL-1.4)

| Run | Parameters | Step | Time | VRAM allocated | BLEU (greedy) |
|---|---|---|---|---|---|
| 4 + 4 layers, width 256, 4 heads, embeddings tied, MarianMT's tokenizer, 5 epochs of `iitb50k`, batch 16 (first try) | 23.4 M, of which 15.9 M is the embedding | 0.066 s | 18.3 min | 2,590 MiB | 0.0: did not learn |
| Same, embeddings initialised at N(0, 1/width) (second try) | 23.4 M | 0.065 s | 18.2 min | 2,590 MiB | 0.0: learned (loss 9.1 → 5.4), but every output empty |
| Same, the decoder's first position no longer masked (third try) | 23.4 M | 0.066 s | 18.5 min | 2,590 MiB (host 1,468 anonymous, 2,150 cgroup) | **1.12, chrF 14.3** |

The three tries:

1. **The first did not learn.** The embedding table, shared with the output layer, kept PyTorch's N(0, 1) initialisation, so the first logits were about 16 times too large. It started at a loss of 133 and ended at 6.6.
2. **The second learned but output nothing.** MarianMT's decoder starts with the pad token. The spike masked every pad position, including that first one, so the first decoding step had nothing to attend to.
3. **The third** keeps position 0 unmasked.

Both faults were in the spike's code, not in the idea, and both are the kind the owner's `TinySeq2Seq.forward` and `CrossAttention` tests should catch (K9).

- **What 5 epochs from scratch gives:**

  | Source | Scratch model | Reference |
  |---|---|---|
  | "A black box in your car?" | "अपने हाथ में?" ("in your hand?") | "आपकी कार में ब्लैक बॉक्स?" |
  | "It was not something people wanted." | "किसी भी व्यक्ति को न था।" | "यह ऐसी चीज नहीं है, जिसे लोग चाहते थे।" |

  The output is grammatical-looking Hindi with the wrong meaning. Against MarianMT's 10.84 BLEU and 32.9 chrF on the same 500 pairs, that is the gap EVAL-1.4 is meant to show: 50 k pairs and 18 minutes cannot replace pretraining on hundreds of millions.
- **The parameter count.** K9 said "about 15 M"; with MarianMT's tokenizer it is 23.4 M, and two thirds of that is the embedding. A smaller vocabulary would be a fairer scratch model, but it would no longer share MarianMT's tokenizer. That is a question for ADR-0028, not a stop.

## What this settles

- **K8 stands:** LoRA r16 in fp32, batch 16, under the 0.85 cap; about 5 minutes an epoch of 50 k pairs.
- **K9 stands:** the scratch model trains at about 3.6 minutes an epoch in 2.6 GB of VRAM, and scores BLEU 1.1 against MarianMT's 10.8 on one split (EVAL-1.4.AC1). The decoder's first position must not be masked, and tied embeddings need a small initialisation.
- **K5 needs the owner (the stop rule's fallback, asked first):** MarianMT in `inference` fits by an estimate, at about 90 % of its limit.
- **TRANS-1.1.AC1** works for both pairs. English→Kannada's quality cannot be judged on OPUS-100's test.
- **Batch sizes and caps** for ADR-0028: translation training at batch 16 with the cap; never batch 32 at 128 tokens on this card.

## Not measured

- The real `inference` service with MarianMT in it (needs M15's code).
- The `hi-en` and `dra-en` directions: they are the same architecture and size.
- More than one epoch, or the full 2,507 test pairs: those are for the acceptance run.
