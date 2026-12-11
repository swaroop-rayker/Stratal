# S-17b: NLLB-200-distilled-600M on this laptop

| | |
|---|---|
| For | The owner's request of 2026-12-11: "download NLLB-200-distilled-600M, test it, inference and its perf and its compatibility with LoRA and QLoRA (if it cannot be run comfortably on this device, then we can try Colab)". TRANS-1.1, TRANS-1.2; set against [S-17](S-17-translation.md)'s MarianMT on the same pairs |
| Run | 2026-12-11, RTX 4050 Laptop (6,141 MiB); torch 2.15.0+cu132, transformers 5.23.0, peft 0.21.3, bitsandbytes 0.50.2, sacreBLEU 2.6.0 |
| Model | `nllb-200-distilled-600m` @ `a3e77be7` (`facebook/nllb-200-distilled-600M`, the conversion bot's safetensors `refs/pr/45`, ADR-0009 Addendum A). The weights file is 2.46 GB in fp32. Licence CC BY-NC 4.0. On the allow-list (`3c36c32`), not served |
| Data | S-17's: the first 500 checked pairs of IITB's official test set; OPUS-100's `en-kn` test; IITB training pairs by seed 17 |
| Script | `scripts/spikes/s17b_nllb.py`, with S-17's helpers; every row is in `S-17b-results.jsonl` |
| Status | **Reported 2026-12-11.** NLLB runs on this card for serving, LoRA and QLoRA, so Colab is not needed. It translates about twice as well as MarianMT. It does not fit `inference`'s memory, and LoRA on IITB did not improve it |

## Serving (fp16 on the card, beam 4)

| | MarianMT (S-17) | NLLB-600M |
|---|---|---|
| en→hi, BLEU / chrF | 10.84 / 32.9 | **23.55 / 51.6** |
| hi→en | not measured | 33.06 / 61.2 |
| en→kn, OPUS-100 | 82.93 / 90.0 (inflated: very likely in its training data) | 10.25 / 37.7 |
| kn→en, OPUS-100 | not measured | 16.03 / 46.6 |
| VRAM allocated | 352 MiB | 2,059 MiB |
| Host memory, anonymous | +230 MiB load, about +135 in a process already on the card | 516 → 1,228 after loading (+713) → 1,928 peak |
| Load | 1.2 s | 9.4 s (2.46 GB fp32 file, cast to fp16 while loading) |
| Sentences a second, alone / batch 16 | 5.7 / 48.5 | 2.5 / 17.0 |
| CPU | 0.8 s a sentence, fp32 | 2.1 s a sentence in bf16, 2.4 GB anonymous: not usable |

- **The output is clearly better.** NLLB writes "आगे बढ़ना है या नहीं" where MarianMT had "आगे बढ़ने पर सहमत नहीं हो सकता है"; its Hindi→English reads as natural English ("While Congress could not agree on whether to take further action, many states were not waiting.").
- **Direct Hindi→Kannada works.** There is no Hindi–Kannada reference, so both routes were translated back to English and scored against IITB's English. This is a proxy, not a quality score:

  | Route | BLEU | chrF |
  |---|---|---|
  | Direct | 22.43 | 51.65 |
  | Through English | 21.61 | 50.56 |

  The direct route is a little better and keeps more of the sentence: "ಇದು ಜನರು ಬಯಸಿದ ವಿಷಯವಲ್ಲ" ("this is not what people wanted"), against "ಜನರಿಗೆ ಇಷ್ಟವಿರಲಿಲ್ಲ" ("people did not like it") through English.
- **Host memory.**
  - The cgroup reached `worker-gpu`'s 2,650 MiB limit 3,178 times while loading. That was the 2.46 GB weights file in the page cache, which the kernel reclaimed, and nothing was killed.
  - The anonymous peak, 1.93 GB, is already above `inference`'s whole 1,550 MiB limit. **So NLLB cannot be served from `inference`** as it stands. It would fit as a short GPU job in `worker-gpu` (as image generation is), with about 10 s of loading per request, or with about 1 GB moved to `inference` (an ADR-0007 change).
  - Saving it once as fp16 safetensors (1.23 GB; safetensors to safetensors, so no pickle is involved) would halve both the file and the load. That was not measured.

## Fine-tuning (en→hi, 20,000 IITB pairs, one epoch, batch 4, under the 0.85 cap)

| | MarianMT LoRA (S-17, 50 k pairs, batch 16) | NLLB LoRA | NLLB QLoRA |
|---|---|---|---|
| Base weights | fp32, 76 M | bf16, 615 M | 4-bit NF4 with double quantisation, bf16 compute |
| Trainable (r16 on q, k, v, out in every attention) | 1.18 M | 4.72 M | 4.72 M |
| Base loaded on the card | — | 1,678 MiB | 1,179 MiB |
| VRAM allocated, peak | 2,486 MiB | 3,032 MiB | 3,044 MiB |
| Step | 0.094 s | 0.105 s | 0.261 s (gradient checkpointing) |
| Time | 5.4 min | 9.1 min | 23.0 min |
| Host memory, anonymous peak | 1,661 MiB | 2,440 MiB | 2,304 MiB |
| Adapter | 4.5 MB | 18 MB | 18 MB |
| Loss, first → last 500 steps | 3.27 → 3.16 | 2.05 → 1.89 | 2.08 → 1.91 |
| **BLEU / chrF, base → tuned** | 10.85 → **11.95** / 32.9 → 35.9 | 23.46 → **22.55** / 51.5 → 51.1 | 23.43 → **22.69** / 51.2 → 51.0 |

- **Both run comfortably on the card**, at about 3 GB of VRAM. Colab is not needed for a 600 M model.
- **The first try, at batch 8, ran out of memory** under the cap before step 500, needing 1,002 MiB more. NLLB's vocabulary is 256,206 tokens (MarianMT's is 61,950), so at batch 8 × 128 tokens the output layer's gradient alone is about 1 GB in fp32. Batch 4 fits, with PyTorch's `expandable_segments` setting.
- **QLoRA saves 0.5 GB on the base, but not at the peak.** The peak is the output layer's, which 4-bit weights do not shrink. It is 2.5 × slower, and gains nothing at this size: QLoRA is for models whose bf16 weights do not fit (M13b's 1.7 B), not a 600 M one.
- **4-bit NLLB translates almost as well as bf16** (BLEU 23.43 against 23.46).
- **Neither fine-tune improved NLLB on IITB's test set.**
  - The training loss fell, but test BLEU dropped by about 0.8, while MarianMT gained 1.1 from the same kind of data.
  - The likely reason: NLLB already translates IITB's English better than IITB's own loose references do, so tuning toward those references teaches their style, not better meaning.
  - The examples change only in small words ("बॉक्स" became "बक्सा").
  - **This is an interpretation, not tested.** A lower learning rate, fewer steps or cleaner data might change it.
  - **For TRANS-1.2.AC1** ("BLEU on test improves over base"), MarianMT is the base that passes on this data.
- **Host memory is the tight part in `worker-gpu`:** 2.44 GB anonymous of its 2,650 MiB, 92 %, plus the weights file in the page cache. Nothing was killed. A stage would want the fp16 copy above and the dataset's rows read from the version (ADR-0028 rule 39).

## What this settles

- **NLLB runs on this laptop** for serving, LoRA and QLoRA. Colab is not needed for it.
- **It is the better translator, by a wide margin,** and the only one here that translates directly between two non-English languages.
- **It does not fit `inference`'s 1,550 MiB.** Serving it means a short GPU job (about 10 s cold) or an ADR-0007 memory change.
- **Fine-tuning it on IITB did not help**, so it does not replace MarianMT as TRANS-1.2's base on this data.
- Using it in M15 would change K2 and ADR-0028 rule 1. That is the owner's decision.

## Not measured

- The fp16 safetensors copy's load time and memory.
- NLLB on Malayalam, Tamil or Telugu, or on any other of its 200 languages.
- A fine-tune with a lower learning rate, fewer steps or other data.
- NLLB as a short GPU job end to end (its cold start in a fresh process including imports).
