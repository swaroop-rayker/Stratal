# S-12 — Does QLoRA of Qwen3-1.7B fit this laptop?

| | |
|---|---|
| For | M13b; LLM-5.1; ADR-0014 Addendum B (to be written); the stop rule in [MILESTONES.md](../MILESTONES.md#m13b--qlora) |
| Run | 2026-12-02, RTX 4050 Laptop (6,141 MiB), driver 621.40; torch 2.15.0+cu132, transformers 5.23.0, peft 0.21.3, accelerate 1.16.0, bitsandbytes 0.50.2 |
| Model | `qwen3-1.7b` (Qwen/Qwen3-1.7B @ `70d244cc`), loaded in 4-bit NF4 with double quantisation, bf16 compute |
| Data | databricks-dolly-15k (`sources/dolly15k`), through the pairs' adapter; held-out = 50 pairs never trained on |
| Script | `scripts/spikes/s12_qlora.py`; every row in `S-12-results.jsonl`, in the order run (the first rows are the runs that found the problems described below) |
| Status | **Reported 2026-12-02. The stop rule is not triggered: QLoRA runs locally.** Choices below wait for ADR-0014 Addendum B |

## How it was run

- Each measurement runs in a fresh `worker-gpu` container, under its 2,650 MiB memory limit, holding the GPU lease, with PyTorch capped at 0.85 of the card (ADR-0006).
- A LoRA on every linear layer of the 28 blocks (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), alpha = 2 × rank, no dropout; gradient checkpointing; bnb's `AdamW8bit`, learning rate 2e-4.
- **Sequences packed to exactly the sequence length**, the worst case for memory. Real pairs are mostly shorter (below).
- 30 steps; the first 2 are not timed.
- **VRAM, as NFR-1 is checked:** PyTorch's reserved peak plus 90 MiB of CUDA context. The limit in the tests is 5.5 × 1,024 = 5,632 MiB.
- **Host memory:** the process's anonymous memory, sampled every 50 ms. The cgroup's peak is also reported, but it includes page cache, which the kernel reclaims at the limit. Also recorded: how often the limit was hit, and OOM kills.

## Results

### Loading

| | |
|---|---|
| Load time | 23 s with a cold page cache, 5 s warm |
| On the card | 1,266 MiB of weights; NFR-1 peak 2,302 MiB, while each layer is quantised |
| Host memory | anonymous 650 MiB at most; no limit hit, no OOM kill |
| Page cache | the cgroup's peak reached 2,457 MiB, and 2,650 (the limit) on the very first load, both from reading the 3.3 GB weights file. The kernel reclaimed it, and nothing was killed |

### Training, batch 1 unless stated

| Sequence | Rank | Batch | Embeddings | Fits | NFR-1 peak | Step | Tokens/s | Held-out loss, base → after 30 steps | Anonymous memory |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 8 | 4, 2 | fp32 (PEFT's default) | no (out of memory) | – | – | – | – | – |
| 512 | 8 | 1 | fp32 | yes | 5,270 MiB | 0.534 s | 958 | 3.276 → 2.224 | 1,571 MiB |
| 256 | 8 | 4 | fp32 | no | – | – | – | – | – |
| 256 | 8 | 2 | fp32 | yes | 5,272 MiB | 0.508 s | 1,008 | 3.440 → 2.251 | 1,576 MiB |
| 256 | 4 | 2 | fp32 | yes | 5,272 MiB | 0.511 s | 1,002 | 3.440 → 2.296 | 1,446 MiB |
| **512** | **8** | **1** | **bf16** | **yes** | **4,610 MiB** | **0.390 s** | **1,313** | **3.278 → 2.225** | **1,605 MiB** |
| 512 | 8 | 2 | bf16 | no | – | – | – | – | – |

- **No run hit `worker-gpu`'s memory limit, and nothing was killed.** Anonymous memory peaks at about 1.6 GB of 2,650 MiB.
- **PEFT's `prepare_model_for_kbit_training` costs 660 MiB and 27 % of the speed.** It converts every parameter that is not 4-bit to fp32, including the tied 151,936 × 2,048 embedding table.
  - Freezing the base and turning on checkpointing directly (`enable_input_require_grads`) keeps the embeddings in bf16.
  - That leaves about 1 GB below the 0.85 cap, and the held-out loss is the same.
- **What fills the card is tokens per step, not rank or sequence length.** 512 × 1 and 256 × 2 peak identically. Rank 4 saves only 27 MiB.
  - The large term is the vocabulary: for each token, 151,936 logits in fp32, their softmax and their gradient.
  - The working limit is therefore about 512 tokens per step.
- **The held-out loss falls quickly.** After only 30 steps (15,000 tokens) it went from 3.28 to 2.22 on 50 unseen pairs. Most of that drop is probably the model learning dolly's short answers and its own chat format, not new knowledge. LLM-5.1.AC1's comparison needs the real run and the owner's held-out-loss unit.

### Checkpoints and resume (RUN-1.3, NFR-8)

| | Rank 8 | Rank 4 |
|---|---|---|
| Adapter, `safetensors` | 33.3 MB | 16.7 MB |
| 8-bit optimizer state, `safetensors` + JSON | 17.9 MB + 10 KB | 9.4 MB + 10 KB |
| Save time | 0.41 s | – |

- **bnb's state holds a nested dict** (`__bnb_optimizer_quant_state__`) beside `step`. It flattens to safetensors keys such as `12/__bnb_optimizer_quant_state__/state1`, and loads back exactly: every tensor equal, no stray keys. Nothing is pickled.
- **The adapter is MBs (REG-1.3's spirit).** This is LLM-5.1's adapter, stored alone with its base as parent.
- **Resume matches within tolerance, not bit for bit.**
  - From the reloaded checkpoint, the first step's loss is identical (1.90407 both times).
  - The second differs in the third decimal.
  - Two resumes from the same checkpoint differ from each other as much as either differs from the uninterrupted run: mean weight difference 7e-7, and 0.002 % of weights differ by more than 1e-3.
  - That is non-determinism in the 4-bit and attention kernels' backward pass, not the checkpoint. It is ADR-0014 rule 5's situation ("within NFR-4's tolerance, not bit for bit").

### The data

Dolly's 15,011 pairs in Qwen3's chat format, in tokens:

| Median | 90th percentile | 99th | Longest | ≤ 256 | ≤ 512 | ≤ 1,024 |
|---|---|---|---|---|---|---|
| 116 | 399 | 1,187 | 8,609 | 79.0 % | 93.7 % | 98.6 % |

### The chat format

**The pairs' adapter does not match Qwen3's template with thinking off.** `qwen_chat_format` renders the assistant's turn as `…assistant\nRed.<|im_end|>`. The model's own template, with `enable_thinking=False` (how Ollama serves it, `think: false`), renders `…assistant\n<think>\n\n</think>\n\nRed.<|im_end|>`.

- Training on our rendering would teach a format the served model never sees.
- So training should render with the tokenizer's template, and SCR-03's displayed `chat_format` should be corrected to match. This is a DATA-5.3 fix, to be raised with Addendum B.

## What this decides, for the owner

1. **The stop rule is not triggered.** All three of the planned setups ran within NFR-1 and the memory limit. LLM-5.1 runs locally; nothing moves to M14's remote offload.
2. **Proposed for ADR-0014 Addendum B:**
   - sequence length 512, with pairs over 512 tokens left out (6.3 %) rather than cut, so no answer is truncated;
   - rank 8 on every linear layer;
   - embeddings kept in bf16, without PEFT's fp32 preparation;
   - batches built to a budget of 512 tokens (several short pairs per step; median 116), with gradient accumulation for the effective batch;
   - checkpoints as above;
   - rendering with the model's own template.
3. **Step time.** About 0.4 s per 512 tokens. One pass over dolly's 14,000 pairs under 512 tokens is about 2 million tokens, so roughly 25–30 minutes of GPU time per epoch (an estimate from 28 timed steps; heat on a long run is not measured).
4. **What the owner's units must handle** (the held-out loss and the VRAM handling):
   - the held-out loss counts only the answer's tokens, or all tokens, and says which;
   - the batch is built by a token budget, not a count;
   - out of memory at 512 tokens means the budget comes down, with a suggestion: training never changes its own batch (ADR-0014 rule 10).

Not measured: a full epoch, heat over a long run, the 4-bit base's answers in chat, and serving the adapter through Ollama.
