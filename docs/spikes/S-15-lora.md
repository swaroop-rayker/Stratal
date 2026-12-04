# S-15 — Does a LoRA of SD 1.5 train on this laptop?

| | |
|---|---|
| For | M14; IMG-1.2; K4 (the `encode` cache), K5 (the training setup); ADR-0026 (to be written); the stop rule in [MILESTONES.md](../MILESTONES.md#spikes) |
| Run | 2026-12-04, RTX 4050 Laptop (6,141 MiB); torch 2.15.0+cu132, diffusers 0.43.0, peft 0.21.3, bitsandbytes 0.50.2 |
| Model | `sd-1.5` (stable-diffusion-v1-5 @ `451f4fe1`), fp16, offline |
| Data | coco1k's split version `ds_5eb29915668d`: its 788 accepted train rows, preprocessed images and raw Florence-2 captions (K6). The before/after prompts are the first 10 of S-14's test-split prompts |
| Script | `scripts/spikes/s15_lora.py`; every row in `S-15-results.jsonl` |
| Status | **Reported 2026-12-04. The stop rule is not triggered: LoRA trains locally at 512 px, rank 8, in about 0.3 s a step and 2.1 GB of VRAM** |

## How it was run

- **K4's cache first (`encode`).**
  - The VAE encodes each train image to the mean and standard deviation of its latent distribution; CLIP's text encoder turns each caption into its 77 × 768 hidden states. All fp16, in one safetensors file.
  - Each image is cut to its centre square and resized to the training size.
  - Training then loads only the UNet and the LoRA: no VAE, no text encoder, no image decoding.
- **K5's training (`train`).**
  - LoRA with alpha = rank on the UNet's attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`), Gaussian initialisation, nothing on the text encoder.
  - The UNet frozen in fp16 with gradient checkpointing; LoRA weights in fp32; fp16 autocast with a GradScaler.
  - bitsandbytes' 8-bit AdamW, learning rate 1e-4, weight decay 0.01.
  - Each step samples a latent from the cached distribution (× 0.18215), noise and a timestep (0–999), and learns to predict the noise (SD 1.5's ε-prediction), with a mean-squared error.
  - **Everything random comes from (seed, step):** the order of rows each epoch from (seed, epoch), the latent sample, the noise and the timestep from a generator seeded per step. So a resume replays exactly the steps it missed.
- Each run in a fresh `worker-gpu` container under its 2,650 MiB limit, holding the GPU lease, PyTorch capped at 0.85 of the card.
- **The resume check:** a checkpoint at the halfway step (LoRA weights and the 8-bit optimizer in safetensors, the scaler and position in JSON); then a fresh UNet, LoRA, optimizer and scaler loaded from it, replaying 10 steps; their losses are compared with the uninterrupted run's.

## Results

### The cache (`encode`)

| Size | Rows | Time | File | NFR-1 peak | Anonymous memory | Upscaled |
|---|---|---|---|---|---|---|
| 512 | 788 | 84 s | 145 MB | 4,770 MiB (batches of 8) | 1,545 MiB | 723 rows |
| 384 | 788 | 50 s | 122 MB | 2,906 MiB | 1,487 MiB | 122 rows |

- **Most COCO images are smaller than 512 px on their short side** (640 × 480 is typical), so 723 of 788 centre squares were upscaled to 512. That softens the training images a little; it is inherent to COCO at 512 px.
- The VAE at batches of 8 is the heaviest moment of the whole pipeline (4.8 GB). A batch of 4 would halve it; ADR-0026 should fix the encode batch.
- The text states take most of the file (788 × 77 × 768 × 2 bytes = 93 MB); the latents are 4 × 64 × 64 per image.

### Training, 40 steps each

| Size | Rank | Batch | Fits | NFR-1 peak | Step | Images/s | Anonymous memory | Adapter | Optimizer state | Save |
|---|---|---|---|---|---|---|---|---|---|---|
| **512** | **8** | **1** | **yes** | **2,142 MiB** | **0.30 s** | **3.3** | **1,382 MiB** | **6.4 MB** | **4.8 MB** | **0.6 s** |
| 512 | 4 | 1 | yes | 2,134 MiB | 0.31 s | 3.2 | 1,374 MiB | 3.2 MB | 4.1 MB | 0.1 s |
| 384 | 8 | 2 | yes | 2,164 MiB | 0.31 s | 6.5 | 1,351 MiB | 6.4 MB | 4.8 MB | 0.4 s |
| 384 | 4 | 1 | yes | 2,038 MiB | 0.31 s | 3.2 | 1,370 MiB | 3.2 MB | 4.1 MB | 0.1 s |

- **Every configuration fits with more than 3 GB to spare.** Weights are 1.64 GB of the 2.1 GB; with gradient checkpointing, activations are small.
- **Rank barely matters:** rank 8 trains 1,594,368 parameters, rank 4 half that, and the step time is the same. The UNet's forward and backward passes, not the LoRA, are the cost.
- **No run reached the memory limit** (`memory.events` max 0), and nothing was killed. The process's own memory is about 1.38 GB, the same as generation's (S-14): the CUDA libraries, not the data.
- The first step takes about 2 s (kernels and autotuning); the rest about 0.3 s.

### Resume

| Run | From step | Largest difference in 10 replayed losses |
|---|---|---|
| 512, r8, b1, 40 steps | 20 | 0.000009 |
| 512, r4, b1 | 20 | 0.000003 |
| 384, r8, b2 | 20 | 0.000012 |
| 384, r4, b1 | 20 | 0.000006 |
| 512, r8, b1, 300 steps | 150 | 0.000004 |

**A resume matches the uninterrupted run to the fifth decimal**, not bit for bit: the same situation as S-12 (non-deterministic GPU kernels in the backward pass), well inside ADR-0014 rule 5's "within tolerance". The checkpoint itself (LoRA, 8-bit optimizer, scaler, position) reloads completely, with nothing pickled.

### 300 steps and the before/after sheet

- 300 steps at 512, rank 8, batch 1: **0.302 s a step, 91 s in all**, NFR-1 2,142 MiB.
- [`S-15-sheet-512-r8-b1-300.jpg`](S-15-sheet-512-r8-b1-300.jpg): the 10 prompts with the LoRA off (top) and on (bottom), same seed per column. The layouts stay; details and colours change (the skiers, the tennis player, the train). After 300 steps on 788 images, the LoRA has nudged the model and not replaced it, as expected.
- Generating the 20 images with the trained UNet: 71 s, NFR-1 3,288 MiB.
- **The training loss is not a measure of progress here.** Its mean over the first 10 steps was 0.131 and over the last 50 was 0.149. Each step's loss depends mostly on the timestep drawn (near 0.003 for small noise, above 0.4 for large), so a few hundred steps of it are noise. Whether the LoRA helps is IMG-1.3's question (CLIP scores, K7).

## What this decides, for the owner

1. **The stop rule is not triggered.** Every configuration is far under 5.5 GB and 3 s a step. Local LoRA training is a real run, not a smoke test, so IMG-1.4's bundle stays what IMG-1.4 says: an optional remote offload.
2. **Cost on coco10k:** about 7,900 train images at 0.3 s each is about 40 minutes an epoch at 512 px, batch 1, plus about 15 minutes of encoding.
3. **Proposed for ADR-0026:**
   - K5 as planned, at **512 px, rank 8, batch 1**, with gradient accumulation if a larger effective batch is wanted. Rank 4 and 384 px save almost nothing here.
   - `encode` with the VAE at batches of 4, caching mean and standard deviation (sampled per step from the seed) and the text states, keyed by dataset version, base revision and size (K4).
   - **A fixed validation loss** for the run's history and for OC-22: the mean noise-prediction error on a fixed set of test-split latents, timesteps and noise, all from the seed. It is comparable from run to run, which the training loss is not.
   - The training job's VRAM estimate: about 2.2 GB; the samples every N steps need the VAE and text encoder too (S-14: about 3.3 GB), so the sample step, not the training, sets the job's peak.
   - Resume compared "within tolerance": losses to 1e-4.

Not measured: a full epoch, heat over a long run, the quality gain (IMG-1.3), samples during training, and the bundle's run on Kaggle or Colab (S-16).
