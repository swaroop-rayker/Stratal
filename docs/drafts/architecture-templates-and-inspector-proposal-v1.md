# Proposal v1: architecture templates in the builder, and the model inspector

| | |
|---|---|
| Status | **Approved by the owner on 2026-12-23**, with the recommended option in T-A to T-I: BUILD-2.1–2.10 and REG-1.9, 1.10 are in SPEC. The family objectives (RUN-1.17–1.21, IMG-1.5, EVAL-1.8, DATA-5.7) are specified at each family's kickoff. It proposes requirement changes, which SPEC's rules say need the owner's approval first |
| Asked by | The owner, 2026-12-23, later the same day: "a custom model architecture builder as well, free form, all kinds of layers, routes, encoders, transformations … with full design freedom and param customizability" (§2a). Earlier: templates "from scratch [for] GAN, vision transformer (ViT), LLMs (encoder only, decoder only, both), DiT, diffusion models (latent generation), dense/detection heads, multimodal, MoEs", with a UI "to configure and change their architecture … toggle different params, full customizability, and while showing diagrams", in the builder. And, for the coming milestones, "inspect an externally downloaded model, its metadata and model structure and params and a diagram generated from its metadata" |
| Mockups | [`design/screens/SCR-08templates_v1.html`](../design/screens/SCR-08templates_v1.html) (templates and the inspector; frame B is interactive) and [`design/screens/SCR-08freeform_v1.html`](../design/screens/SCR-08freeform_v1.html) (the free-form builder, §2a), Gate 2, v1 |
| Touches | SPEC §3 (BUILD, RUN, IMG, EVAL, DATA, REG), §5 (unchanged); MILESTONES; SCREENS (v12, proposed); the M16 drafts, which overlap |

## 1. Where things stand

- **The builder** (BUILD-1.1–1.9) stacks single layers into a graph: linear, convolution, pooling, norms, embedding, RNN/LSTM/GRU, one self-attention block, positional encoding, add and concat. It has three templates: an MLP, a small CNN and a residual CNN. It trains classifiers and regressors only.
- **The EVAL-1.4 model** (M15 part 3) is a fixed encoder–decoder with settings, outside the builder.
- **The M16 drafts** already propose a tokenizer, cross-attention and decoder shapes on the canvas, language-model training and generation (M16b), plus adapters for every pretrained model (M16a).
- **Nothing in Stratal trains a generative image model from scratch.** No dataset type holds boxes or masks.
- **Downloaded models are listed, not opened.** `/models` shows each one's files, size and role, but not its structure.

## 2. What a template is

**A template is a set of repeated blocks with fields,** not a fixed picture. The blocks are a Transformer layer, a ResNet block, a DiT block, an MoE layer, an up or down block, and so on.

**One function per template returns both the diagram and the parameter count.** The two cannot disagree. The mockup's version of these functions was checked against twelve known models, and every count matches exactly:

| Model | Template | Count | Against |
|---|---|---:|---|
| GPT-2 small | decoder-only | 124,439,808 | published |
| Qwen3-1.7B | decoder-only | 1,720,574,976 | this laptop's file headers (`lm_head` stored again but tied) |
| BERT-base | encoder-only | 109,482,240 | published |
| EVAL-1.4's model | encoder–decoder | 23,364,096 | Stratal's own |
| ViT-B/16 | ViT | 86,567,656 | published |
| Mixtral 8×7B | MoE | 46,702,792,704 (12.88 B active a token) | published |
| CLIP ViT-B/32 | multimodal | 151,277,313 | this laptop's file headers |
| DCGAN | GAN | 3,576,704 + 2,765,568 | published |
| DiT-XL/2 | DiT | 675,129,632 | published |
| SD 1.5 UNet | latent diffusion | 859,520,964 | this laptop's file headers |
| ResNet-18 / ResNet-34 | backbone | 11,689,512 / 21,797,672 | published |

**What the user can change:**
- every field of every block, each with its range and its reason when invalid;
- toggles that change the structure: LayerNorm or RMSNorm; learned, RoPE or sinusoidal positions; MHA, GQA or MQA (key/value heads); GELU, ReLU or SwiGLU; biases; tied embeddings; qk-norm; MoE every *n*-th layer, top-k and a shared expert; attention per U-Net level; class or text conditioning; a latent or pixel space; FCOS or CenterNet heads;
- **Start from** loads a known model's shape (GPT-2 small, BERT-base, ViT-B/16, Mixtral, DiT-XL/2, CLIP B/32, SD 1.5's UNet, ResNet-18/34). Those are far over §5's limit, so they show problems and cannot be trained as they are.

**Full design freedom** is the free-form builder (§2a). A template can be opened there as an ordinary graph, and changed in any way.

## 2a. The free-form builder

SCR-08's canvas, grown from a stack of single layers into any design. The example in the mockup is a real design for `coco10k`, 11,862,274 parameters:
- two inputs (image and caption);
- a block of your own, repeated ×4;
- cross-attention fusion through a learned gate;
- a mixture of experts;
- two weighted losses.

**What it adds to today's builder:**
- **Any directed graph without cycles.** Several inputs and outputs; routes over any distance; named ports where a layer takes more than one input (cross-attention's `q` and `kv`, a merge's `a` and `b`). Repeats come from blocks, not loops.
- **A library of 117 entries in 13 groups:**
  - inputs and losses; dense and embedding layers; convolution and pooling (1-D, 2-D, transposed, depthwise, separable, upsampling, patchify);
  - normalisations (RMSNorm, GroupNorm, adaLN); activations, gated ones included; attention and positions (grouped-query, window, linear attention, RoPE, ALiBi); recurrent layers;
  - transformations (reshape, permute, split, slice, gather, pad, token pooling, stop-gradient); routes and merges (branch, add, concat, multiply, gate, top-k router, switch, weighted sum); regularisation;
  - generative parts (timestep and class embeddings, noise schedule, reparameterisation); template blocks; frozen pretrained parts from the allow-list.
  - The mockup marks what exists today, what is new plumbing on PyTorch, what would be written from scratch (owner units), and what comes later: state-space layers, vector quantisers, 3-D convolutions, relative position bias, custom formulas.
- **Your own blocks.** Group nodes into a block, expose its fields (`{heads}` inside takes the block's value), repeat it ×N with its own or shared weights, nest it, and reuse it in any model. A change applies wherever the block is used; *Detach* makes a copy.
- **Every field of every node**, with an *Advanced* part: initialisation, freezing, weight sharing with another node of the same shape, and precision.
- **Shapes on every edge,** inferred as you connect. Each problem names its node and edge and offers fixes in one click, such as inserting a projection, changing the axis, removing the edge that makes a cycle, or removing an unused output.
- **Outputs carry losses:** each output names its loss, its target in the dataset, a weight and a metric. A run reports each loss and the weighted total.
- **A code view.** The generated PyTorch, read only, and the JSON spec that is saved and versioned. Specs can be exported and imported. An imported spec is validated like any other and never executed.

**Not proposed: running your own Python code** (*Custom formula*). It would bring code execution into the worker. That needs its own security decision under NFR-8, so it is marked later.

## 3. The ten templates

Sizes are trainable parameters at Stratal's proposed defaults. "Fits the card" is an estimate until spike S-19 measures it.

| Template | Default | Trains on, here | Objective | Data on this laptop? | Fits the card? |
|---|---:|---|---|---|---|
| ViT | 2.7 M | labelled images | classification | no labelled-image split now (CIFAR-10 was removed); one pipeline run | yes |
| Detection and dense heads | 12.4 M | images with boxes or masks | FCOS / CenterNet / per-pixel classes | **no: a new dataset type** (DATA-5.7) and COCO's annotation file (about 241 MB, ask first) | probably, at 512 px |
| Encoder-only LM | 7.3 M | labelled text, or a corpus | classification, or masked tokens | yes (`coco10k-captions`) | yes |
| Decoder-only LM | 15.6 M | a text corpus | next token | `stratal-docs` is 3.4 MB, too small; a larger corpus is a download decision | yes |
| Encoder–decoder | 23.4 M | parallel text | next token of the target | yes (`iitb50k`); EVAL-1.4's model | yes, measured |
| Mixture of experts | 26.2 M (16.7 M active) | a text corpus | next token plus load balancing | as the decoder | yes |
| GAN | 6.6 M | images | adversarial | yes (`coco10k`) | yes |
| Latent diffusion (UNet) | 41.6 M, plus SD 1.5's VAE and CLIP's text tower, frozen | images or image–caption pairs | denoising | yes (`coco10k`, its captions) | to measure: attention at 32×32 |
| DiT | 32.5 M, plus SD 1.5's VAE, frozen | images | denoising | yes | to measure |
| Multimodal | 12.2 M | image–caption pairs | contrastive (CLIP), or captioning | yes (`coco10k`) | yes |

**What to expect.** A diffusion model or GAN trained from scratch on 7,870 COCO images, on a laptop, produces blurry, recognisably image-like samples, not SD 1.5's quality. The point is to learn how they work, with numbers that can be checked (§7, EVAL-1.8).

## 4. The model inspector

**Where it reads from:**
1. every model pulled through the allow-list (`/models` → *Downloaded* → *Inspect*);
2. files the owner put in `.\inspect\` (mounted read-only, like `.\sources`);
3. later, with REG-1.6's *propose* flow (M16a): a hub repository's `config.json` and safetensors headers, a few kilobytes, before anything is downloaded.

**What it reads, and nothing more (NFR-8):**
- the safetensors JSON header: the first 8 bytes give its length. Refused over 100 MB, as the safetensors format itself does;
- `config.json` and `model_index.json`, as JSON;
- the GGUF header and metadata keys, with caps on key count, string length and array length;
- **never a pickle** (`.bin`, `.pt`, `.ckpt`): refused with the reason;
- never Python code from the repository, and never `trust_remote_code`;
- **never the weights.** Measured: all 15 weight files on this laptop, 6.7 GB, have their headers read in 0.06 s.

**What it shows:**
- metadata: repository, revision, licence, files, sizes, dtypes;
- config keys, each next to the template field it fills;
- tensors grouped by repeated name (`model.layers.N.self_attn.q_proj.weight × 28`), with shapes and counts;
- **a check:** the template's count against the headers' count, with differences explained, such as a tied `lm_head` stored twice;
- the diagram: the matching template, read-only. When no template matches, a module tree drawn from tensor names. Florence-2 is the example on this laptop.

**Mapping `architectures` to templates:**

| Architecture | Template |
|---|---|
| Llama, Mistral, Qwen2/3, Gemma, Phi, GPT-2 | decoder-only |
| Mixtral, Qwen-MoE, DeepSeek-MoE | MoE |
| BERT, RoBERTa, DeBERTa, ModernBERT | encoder-only |
| Marian, BART, T5, M2M/NLLB | encoder–decoder |
| ViT, DeiT | ViT |
| CLIP, SigLIP | multimodal |
| `UNet2DConditionModel` | latent diffusion |
| DiT | DiT |
| ResNet | backbone |

Anything else gets the tree. The mapping and its count check are tested on every model pulled here.

**Open in the builder** copies the shape, with random weights, as a from-scratch design. BUILD-2.4's limits then apply.

## 5. Proposed requirement rows

New IDs continue after the M16 drafts' (RUN-1.12–1.16, EVAL-1.5–1.7, BUILD-1.10–1.11, REG-1.6–1.8, DATA-1.6, DATA-4.9, DATA-5.6, LLM-6.1, ML-1.6, TRANS-1.3). The wording is a draft for the owner to change.

- **BUILD-2.1** `[P1][6]` The builder shall offer architecture templates: ViT; detection and dense heads; encoder-only, decoder-only and encoder–decoder LMs; mixture of experts; GAN; latent diffusion (UNet); DiT; multimodal (dual encoder or captioner). Each is a graph of repeated blocks with typed fields.
  - `AC1`: for every template, at its defaults and at each preset, the shown parameter count equals `sum(p.numel())` of the compiled PyTorch model, and the presets equal their published or file-header counts.
- **BUILD-2.2** `[P1][6]` Every field and toggle of a template shall be editable, with ranges and cross-field checks: heads divide width, key/value heads divide heads, the patch divides the image, top-k ≤ experts, GroupNorm channels, U-Net levels fit the grid.
  - `AC1`: each check has a test that names the field.
  - `AC2`: each toggle changes the compiled model as its help says.
- **BUILD-2.3** `[P1][6]` The structure shall be drawn as a diagram generated from the spec: a repeat drawn once with ×N; cross-attention, skips and conditioning drawn between columns; each block's output shape and parameters shown. The *List* view carries the same content and actions.
  - `AC1`: the diagram's per-block counts sum to the total.
- **BUILD-2.4** `[P1][6]` A design over §5's 100 M trainable parameters, or whose weights, gradients and AdamW alone exceed the card's cap, can be built, saved and inspected, but not trained. Frozen pretrained parts are counted apart and must be on the allow-list.
  - `AC1`: the run is refused before it starts, with the field to change.
- **BUILD-2.5** `[P1][6]` The free-form builder: any directed graph without cycles of library layers and blocks, with several inputs and outputs and named ports. A template opens in it as an editable graph.
  - `AC1`: the example's two-input, two-loss design (mockup frame A) compiles, its count equals `sum(p.numel())`, and it trains on `coco10k`.
  - `AC2`: a cycle is refused, naming the edge that closes it.
- **BUILD-2.6** `[P1][6]` The layer library of §2a, each entry with a schema, shape inference and a parameter formula.
  - `AC1`: each entry has a test against its PyTorch equivalent where one exists, and a test of its inferred shape.
- **BUILD-2.7** `[P1][6]` Blocks: a group of nodes saved with exposed fields; repeated ×N with own or shared weights; nested; reused across models.
  - `AC1`: a block saved and reloaded rebuilds identically (as BUILD-1.7.AC1).
  - `AC2`: shared repeats hold one set of weights.
- **BUILD-2.8** `[P1][6]` Routes and merges, with shape checks per port. Each problem offers the fixes listed in the mockup's frame E.
  - `AC1`: each fix leaves a graph with no problem at that place.
- **BUILD-2.9** `[P1][6]` Each output carries a loss, a target, a weight and a metric. A run optimises the weighted sum and records each loss.
  - `AC1`: a model with two outputs reports both losses and their total on SCR-04.
- **BUILD-2.10** `[P2][6]` A code view: the generated PyTorch (read only) and the spec. Export and import of specs; an import is validated, never executed.
  - `AC1`: an exported spec imported elsewhere gives the same structure hash.
- **RUN-1.17** `[P1][6]` A GAN shall train with alternating generator and discriminator steps: non-saturating, hinge or WGAN-GP loss, with a fixed-noise sample grid each epoch.
  - `AC1`: pause and resume match a run never paused.
- **RUN-1.18** `[P1][6]` A diffusion model, UNet or DiT, shall train to predict noise (or v) under a linear or cosine schedule, in latent space through the frozen SD 1.5 VAE or in pixel space.
  - `AC1`: validation loss falls below the first epoch's.
- **RUN-1.19** `[P1][6]` A multimodal model shall train with a symmetric contrastive loss (dual encoder) or caption cross-entropy (captioner).
- **RUN-1.20** `[P2][6]` A detection or segmentation model shall train with its head's targets and losses on a boxes or masks split.
- **RUN-1.21** `[P1][6]` An MoE model adds a load-balancing loss; each expert's share of tokens is recorded and shown on SCR-04.
- **IMG-1.5** `[P1][6]` Sampling from a GAN or diffusion model trained here: DDPM or DDIM steps, a class or prompt, and a seed (NFR-4).
- **EVAL-1.8** `[P2][6]` Scores per family:
  - generative: FID on the test images, which needs the Inception weights, an allow-list entry and a download decision;
  - multimodal: retrieval recall@k on the test captions;
  - detection: mAP;
  - LMs: perplexity (EVAL-1.7).
- **DATA-5.7** `[P2][6]` A dataset type of images with boxes, and optionally masks, ingested from COCO-format annotations.
- **REG-1.9** `[P1][6]` A downloaded model, or one placed in `.\inspect\`, shall be inspected without loading its weights: metadata, config, tensors grouped by name, the parameter check, and a diagram from its template or its tensor names.
  - `AC1`: only headers and metadata are read; pickle is refused; an oversize or malformed header is refused without reading further.
  - `AC2`: every pulled model's inspected count matches its headers, with tied tensors counted once.
- **REG-1.10** `[P2][6]` An inspected model whose architecture maps to a template shall open in the builder as a from-scratch design.
  - `AC1`: the builder's count equals the inspector's.
- **§5 Out of scope, unchanged:** training over 100 M parameters from scratch. Frozen pretrained parts (SD 1.5's VAE, CLIP's text tower) stay allowed: they are not trained.

## 6. How it fits the plan

**This overlaps M16b** (tokenizer, decoder shapes, language-model training, generation), and its families need M16b's tokenizer. Recommended: **merge M16b into this proposal** and number it as follows. Owner units (👤) are proposed in §8.

| Milestone | Scope | Builds |
|---|---|---|
| **M16** (was M16b, widened) | The free-form builder (blocks, routes, the library's existing and plumbing layers, losses, the code view), the template engine on it with all ten templates, and **the inspector** (REG-1.9, 1.10). Training only where Stratal already has the objective: classification, regression, ViT and encoder-only classification, and the encoder–decoder (EVAL-1.4's loop) | BUILD-2.1–2.10, REG-1.9, 1.10 |
| **M17** | Language: tokenizer (DATA-4.9), decoder-only and MoE training, generation | DATA-4.9, RUN-1.16, RUN-1.21, LLM-6.1, EVAL-1.7 |
| **M18** | Generative: GAN, DiT and UNet training and sampling; FID if approved | RUN-1.17, 1.18, IMG-1.5, EVAL-1.8 |
| **M19** | Dense prediction and multimodal: the boxes type, detection and segmentation, CLIP and the captioner | DATA-5.7, RUN-1.19, 1.20, EVAL-1.8 |
| **M20, M21** | The drafts' adapters for every model type (M16a), then remote compute (old M17) | as drafted |
| later | Custom formulas (user code), state-space layers, vector quantisers | to be proposed |

**M15 first.** Part 3's G3 and part 4 finish phase 5 before any of this.

**The v1 fine-tune mockup** (`M15-finetune_v1.html`): its frames F–H, the seq2seq structure, become the encoder–decoder template here. Recommended: approve its fine-tune frames for M15, and build F–H once, on this engine.

## 7. Spikes, downloads and ADRs

- **S-19 (one day):** VRAM, step time and host memory per family at its defaults on the RTX 4050. **Stop rule:** a template that does not fit at its smallest sensible setting gets smaller defaults, or is offered for design only.
- **S-20 (half a day):** data. A corpus for the decoder and MoE, and whether `coco10k`'s 7,870 images train a visible GAN or diffusion model in under an hour.
- **Downloads, each asked separately:**
  - COCO 2017 annotations (about 241 MB), for boxes and masks;
  - Inception weights for FID (about 100 MB, an allow-list entry);
  - a larger text corpus (size to choose).
- **ADR-0029, the template engine:**
  - composite blocks in the graph spec;
  - repeats and per-layer overrides;
  - how a template compiles;
  - how template specs are versioned and hashed (ADR-0017 rule 2).
- **ADR-0030, the inspector:** sources, NFR-8 limits, the architecture mapping, the `.\inspect\` mount.
- **An ADR per objective,** at its milestone's kickoff.

## 8. Who writes what (ADR-0012)

Proposed owner units (👤), to confirm at each kickoff:
- **new from-scratch layers:** RoPE, grouped-query attention, RMSNorm, SwiGLU, adaLN-Zero, the MoE router and its load-balancing loss;
- **objectives and samplers:** the GAN training step, the diffusion noise schedule and sampler, the contrastive loss, detection target assignment and its loss.

The engine, diagrams, forms, inspector and routes are plumbing, written by the agent.

## 9. Decisions for the owner

| # | Question | Recommended |
|---|---|---|
| T-A | The ten templates as listed? | Yes |
| T-B | The free-form builder (§2a) | Yes, with blocks, routes, losses and the code view; no custom Python code |
| T-I | Where the free-form builder goes | With the template engine in the widened M16: the templates are built on it |
| T-C | Designs over §5's 100 M or the card | Buildable, savable, inspectable; not trainable |
| T-D | Frozen pretrained parts in "from scratch" models (SD 1.5's VAE, CLIP's text tower) | Allowed, counted apart |
| T-E | Where this goes | M16 widened (engine, inspector), then M17–M19 by family; M15 first |
| T-F | Inspector sources | Pulled models and `.\inspect\` now; hub metadata with REG-1.6 |
| T-G | Who writes the owner units | Asked at each kickoff |
| T-H | v1 fine-tune mockup | Fine-tune frames for M15; seq2seq frames F–H fold into the encoder–decoder template |

## 10. Risks

- **Scope.** Ten families, each with its own objective, sampler and score: four milestones at least. Part 4 of each is the first to drop.
- **Quality.** Models trained from scratch here are small. Reports must say what they are compared with, as EVAL-1.4's does.
- **Memory.** Every family is a new chance to exceed NFR-1. S-19 and BUILD-2.4's refusal before a run contain it.
- **Security.** The inspector reads untrusted files by design. Its parser must stay header-only, with caps, and its tests include malformed and oversize headers.
- **Data.** Detection needs a new type and a download; the language models need a larger corpus.
