# ADR-0029 — Free-form model builder, reusable blocks, layer library and template engine

**Status:** Accepted by the owner on 2026-12-26 ("APPROVED !", M16). Implements M16 kickoff decisions K1 to K7 (approved 2026-12-26) and the approved proposal (`docs/drafts/architecture-templates-and-inspector-proposal-v1.md`, T-A to T-I, 2026-12-23).

Builds on:
- [ADR-0012](ADR-0012-working-model-and-git-workflow.md) (owner-unit handover for M16 recorded 2026-12-26);
- [ADR-0014](ADR-0014-training-jobs.md) (`build_model` factory and training loop);
- [ADR-0015](ADR-0015-model-registry-and-retention.md) (lineage keys and immutable versions, INV-01);
- [ADR-0017](ADR-0017-model-spec.md) (model spec v1, pure-Python validation in `api`, PyTorch compilation in workers);
- [ADR-0028](ADR-0028-translation-and-seq2seq.md) (EVAL-1.4 scratch encoder–decoder training loop).

## Context

- **Requirements:** `BUILD-2.1` to `BUILD-2.10` (approved 2026-12-23).
- **What exists (ADR-0017):** `GraphSpec` (`spec_version: 1`) has one fixed `input`, one fixed `output` (locked linear head), plain `(src, dst)` edges with no port names, alphabetical merge input ordering, 23 layer types, and six static built-in templates in `model_templates`.
- **What M16 adds:**
  1. Any acyclic directed graph with multiple named inputs and outputs, named ports (`q`/`kv`, `a`/`b`, `x`/`cond`), routes/merges with one-click fixes, and per-output weighted losses (`BUILD-2.5`, `BUILD-2.8`, `BUILD-2.9`).
  2. A 112-entry layer library in 13 groups, including 9 from-scratch units and 3 frozen pretrained allow-list parts (`BUILD-2.4`, `BUILD-2.6`).
  3. Reusable, nested, parameterised blocks repeated ×N with own or shared weights (`BUILD-2.7`).
  4. Read-only generated PyTorch code view and safe JSON spec export/import (`BUILD-2.10`).
  5. Ten configurable architecture templates (ViT, detection/dense, encoder-only, decoder-only, encoder–decoder, MoE, GAN, latent diffusion UNet, DiT, multimodal) built on the same v2 graph engine, with one function per template returning both the diagram and exact parameter counts (`BUILD-2.1`–`2.3`).
- **Constraints:** `api` must remain completely free of PyTorch and ML libraries; existing v1 specs, saved templates, lineage keys and `structure_hash()` must not change (ADR-0017 rule 2); no user-written Python code may execute (NFR-8).

## Decision

### 1. Spec v2 beside v1 (`spec_version: 1 | 2`, K1)

1. **`GraphSpec` (`spec_version: Literal[1]`) is unchanged.** Its Pydantic schema, `canonical()`, `structure_hash()`, `identity()`, `validate_graph()` and `GraphModule` stay on their existing code path so every M9–M15 lineage, saved template and re-train (REG-2.7) keeps the exact same JSON form and hash.
2. **`GraphSpecV2` (`spec_version: Literal[2]`)** is added to `ModelSpec` (union on `spec_version` inside `ModelSpec.graph`, keeping `{"name": "graph", "graph": ...}`):
   ```json
   {
     "spec_version": 2,
     "label": "image_text_moe",
     "inputs": {
       "image": {"kind": "image", "source": "image"},
       "caption": {"kind": "tokens", "source": "caption"}
     },
     "blocks": {
       "ImgBlock": {
         "params": [{"name": "heads", "type": "int", "default": 4, "min": 1, "max": 64}],
         "inputs": ["x"],
         "outputs": ["y"],
         "nodes": [ "..." ],
         "edges": [ "..." ]
       }
     },
     "nodes": [
       {"id": "img_enc", "block": {"name": "ImgBlock", "block_id": "mb_...", "repeat": 4, "share_across_repeats": false, "args": {"heads": 4}}},
       {"id": "fuse", "layer": {"type": "cross_attention", "heads": 4}, "advanced": {"init": "xavier_uniform", "freeze": false, "share_weights_with": null, "precision": "inherit"}},
       {"id": "lm_head", "layer": {"type": "linear"}, "advanced": {"share_weights_with": "embed"}}
     ],
     "edges": [
       {"src": "img_enc", "src_port": "out", "dst": "fuse", "dst_port": "kv"},
       {"src": "txt_enc", "src_port": "out", "dst": "fuse", "dst_port": "q"}
     ],
     "outputs": {
       "lm_head": {"source": "lm_head", "loss": "next_token", "target": "caption", "weight": 0.5, "metric": "perplexity"},
       "match": {"source": "match", "loss": "contrastive", "target": "pair", "weight": 1.0, "metric": "recall_at_5"}
     },
     "template": {"id": "multimodal", "params": {"variant": "dual"}, "preset": null}
   }
   ```
3. **Edge shorthand:** `EdgeV2` accepts both the structured object and the compact string pair `["img_enc", "fuse.kv"]` (matching mockup frame F), normalizing to structured `(src, src_port, dst, dst_port)` on parse where omitted ports default to `"out"` (source) and `"in"` (destination).
4. **Limits:** at most **500 nodes**, **1,000 edges**, `repeat` in `1..96`, block nesting depth at most **4**, and at most **64** inputs or outputs. Over any limit is refused with a `limit_exceeded` problem.
5. **Canonical form and `structure_hash()` (v2):**
   - Nodes are sorted topologically (ties broken by node ID); edges sorted by `(src_rank, src_port, dst_rank, dst_port)`; `inputs`, `outputs` and `blocks` keys sorted alphabetically.
   - `structure_hash()` hashes the canonical resolved structure (`spec_version`, `inputs`, `blocks`, `nodes`, `edges`, `outputs`) **excluding `label`, `template`, and `block_id`**. Consequently:
     - renaming a model does not create a new lineage;
     - opening a template in free-form without editing keeps the same `structure_hash()`;
     - exporting and re-importing a spec gives the exact same `structure_hash()` (`BUILD-2.10.AC1`).

### 2. General shapes, named ports, cycles and one-click fixes (`BUILD-2.5`, `BUILD-2.8`, K6)

6. **Shapes (`src/stratal/build/shapes.py`):**
   - Keep `image (C, H, W)`, `vector (F,)`, `sequence (L, D)` and `tokens (L,)` unchanged for v1 parity.
   - Add `tensor` (arbitrary rank `dims: tuple[int, ...]`, dtype `"float"` or `"int"`) for layers such as `Conv1d` `(C, L)`, `Unflatten`, `Stack`, `Split`/`Chunk`, `Reshape`, `Permute`, and latent grids `(4, H, W)` (represented as `image` when 3-D `(C, H, W)` so all 2-D spatial layers work seamlessly on latents).
7. **Named ports:**
   - Every layer declares `input_ports() -> tuple[PortSpec, ...]` and `output_ports() -> tuple[PortSpec, ...]`, where a port is `required` or `optional`, and may be `variadic` (for `add`, `concat`, `multiply`, `stack`, `weighted_sum` taking `a`, `b`, ... or multiple edges).
   - `cross_attention` declares `q` and `kv`; `adaln` declares `x` and `cond`; `contrastive_loss` declares `image` and `text` (or `a` and `b`); `split`/`chunk` declare `out_0`, ..., `out_{k-1}`; `switch` declares `branch_0`, ..., `branch_{k-1}`.
8. **Cycle reporting (`BUILD-2.5.AC2`):**
   - When Kahn's algorithm leaves nodes in `stuck`, run a deterministic DFS (sorted by node ID) over `stuck` to find every cycle and name the exact closing edge `(u, v)` and path (`a → b → c → a`) in `Problem(node_id=u, edge=(u, v), code="cycle", ...)`, with a one-click fix `{"kind": "remove_edge", "src": u, "dst": v, ...}`.
9. **One-click fixes (`BUILD-2.8`, K6):**
   - `Problem` gains optional `port: str | None`, `edge: tuple[str, str] | None`, and `fixes: list[GraphFix]`.
   - Supported typed fixes (matching `SCR-08freeform_v1.html` frame E):
     - `insert_linear`: insert a `Linear(out_features=expected)` node on the mismatched edge (e.g. `192 → 256` on `fuse.kv`);
     - `set_field`: update a node field to match the incoming shape (e.g. `kv_width = 192`, `axis = 0`);
     - `insert_pool`: insert `PoolTokens(mode="mean")` on mismatched sequence inputs before `Concat`;
     - `remove_edge`: delete the edge closing a cycle;
     - `remove_node`: delete a node with `unused_output`;
     - `keep_unused`: set `allow_unused: true` on the node so the warning clears intentionally.
   - `apply_fix(spec, fix) -> GraphSpecV2` lives in pure Python (`src/stratal/build/fixes.py`) and is mirrored by the frontend; unit tests assert every fix resolves its problem (`BUILD-2.8.AC1`).

### 3. Layer library (112 M16 entries in 13 groups) and owner units (`BUILD-2.6`, K3, K4)

10. **Library structure:**
    - Organized under `src/stratal/build/library/` (pure Python, torch-free) with one module per category and a central registry `LIBRARY_REGISTRY` mapping `type -> LayerMeta(cls, group, title, ports, origin)` where `origin` is `"existing" | "torch" | "scratch" | "frozen"`.
    - `GET /model-specs/schema` returns the v1 schema (unchanged keys for backward compatibility) plus `v2_layers`, `v2_groups`, and `v2_graph` so SCR-08 generates all 112 forms without hardcoding fields in TypeScript (UI-2.3).
    - The **13 groups** (112 active entries; the 5 `later` entries — `conv3d`, `relative_bias`, `state_space`, `custom_formula`, `vector_quantiser` — are excluded from the executable schema and shown as disabled "Later" catalogue metadata only):
      1. *Inputs and outputs* (9): `dataset_input`, `noise_input`, `constant_tensor`, `classify_head`, `regress_head`, `next_token_head`, `contrastive_head`, `reconstruction_head`, `denoising_head`.
      2. *Dense and embedding* (5): `linear`, `bilinear`, `embedding`, `tied_linear`, `low_rank_linear`.
      3. *Convolution and pooling* (15 active): `conv1d`, `conv2d`, `conv_transpose1d`, `conv_transpose2d`, `depthwise_conv2d`, `separable_conv2d`, `dilated_conv2d`, `pointwise_conv2d`, `max_pool2d`, `avg_pool2d`, `adaptive_pool2d`, `global_avg_pool`, `upsample`, `pixel_shuffle`, `patchify`, `unpatchify` (note: `conv_transpose1d`/`2d` share one entry with `dim: 1 | 2` or two entries matching frame C's 15 non-`later` items).
      4. *Normalisation* (8): `batch_norm`, `layer_norm`, `rms_norm` 👤, `group_norm`, `instance_norm`, `adaln` 👤, `spectral_norm`, `weight_norm`.
      5. *Activations* (13): `relu`, `leaky_relu`, `gelu`, `silu`, `mish`, `elu`, `softplus`, `tanh`, `sigmoid`, `softmax`, `glu`, `swiglu` 👤, `geglu`.
      6. *Attention and positions* (11 active): `attention`, `causal_attention`, `cross_attention`, `gqa` 👤, `window_attention` 👤, `linear_attention` 👤, `learned_positions`, `positional_encoding`, `rope` 👤, `alibi` 👤, `positions_2d`.
      7. *Recurrent and state* (4 active): `rnn`, `lstm`, `gru`, `bidirectional`.
      8. *Transformations* (17 active): `reshape`, `flatten`, `unflatten`, `permute`, `transpose`, `split`, `chunk`, `slice`, `gather_tokens`, `pad`, `crop`, `squeeze_unsqueeze`, `repeat_expand`, `pool_tokens`, `scale`, `cast_precision`, `stop_gradient`.
      9. *Routes and merges* (11): `branch`, `add`, `concat`, `multiply`, `stack`, `gate`, `topk_router` 👤, `switch`, `weighted_sum`, `moe_ffn` 👤, `skip`.
      10. *Regularisation* (4): `dropout`, `drop_path`, `gaussian_noise`, `token_dropout`.
      11. *Generative parts* (5 active): `timestep_embedding`, `class_embedding`, `noise_schedule` (schema/shape-only in M16; full diffusion step in M18), `reparameterise`, `discriminator_head`.
      12. *Template blocks* (7): pre-built composite block definitions (`transformer_layer`, `resnet_block`, `dit_block`, `moe_layer`, `unet_level`, `fpn`, `encdec_pair`) usable directly in free-form graphs.
      13. *Pretrained, frozen* (3, K4): `sd15_vae` (`sd-1.5`, 83,653,863 frozen params; `mode: encode | decode`), `clip_b32_text` (`clip-vit-b-32-laion2b`, 63,165,952 frozen params), `clip_b32_image` (`clip-vit-b-32-laion2b`, 87,849,216 frozen params).
11. **Per-node `advanced` controls:**
    - `init`: `"default" | "xavier_uniform" | "xavier_normal" | "kaiming_normal" | "normal_002" | "zeros"`.
    - `freeze`: `bool` (sets `requires_grad=False`; moves node's parameters from `trainable_parameters` to `frozen_parameters`).
    - `share_weights_with`: `str | None` (target node ID of identical layer type and parameter shapes; shares the underlying `nn.Parameter` tensors and counts parameters once, e.g., tied `lm_head` ↔ `embed`).
    - `precision`: `"inherit" | "fp32" | "fp16" | "bf16"`.
12. **Owner units 👤 (`src/stratal/build/scratch_v2.py`, ADR-0012 handover 2026-12-26):**
    - Nine textbook from-scratch modules, delivered first as typed `NotImplementedError` stubs + strict xfail parity tests (`tests/unit/test_BUILD_2_6_scratch_v2.py`), then implemented without delegating to fused PyTorch equivalents:
      1. `RMSNorm` (checked against `torch.nn.RMSNorm`, tol `1e-5`);
      2. `RotaryPositionEmbedding` (`RoPE`, checked against analytical complex-plane rotation and relative-position dot-product invariance);
      3. `GroupedQueryAttention` (MHA/GQA/MQA, optional `qk_norm`, optional RoPE, causal + padding masks; checked against KV-expanded `torch.nn.MultiheadAttention`, tol `1e-5`);
      4. `SwiGLU` (3 matrices: `w_gate`, `w_up`, `w_down`; exact parameter count & formula parity);
      5. `AdaLNZero` (6-way shift/scale/gate modulation, zero-init final projection so initial output is identity);
      6. `TopKRouter` and `MoEFFN` (per-token top-k softmax routing, expert dispatch, optional shared expert, Switch/Mixtral load-balancing `aux_loss`, expert utilization stats);
      7. `WindowAttention` (non-overlapping 2-D local window attention with partition/unpartition parity);
      8. `LinearAttention` (ELU+1 positive feature map $\phi(Q)(\phi(K)^T V)$ with numerical stability eps);
      9. `ALiBi` (geometric per-head slope biases $m_h \cdot (j - i)$).

### 4. Reusable blocks (`model_blocks` table, `BUILD-2.7`, K5)

13. **Schema (new Alembic migration):**
    - Table `model_blocks`:
      - `id`: `str` PK (`mb_` + 12 hex)
      - `name`: `str` unique, 1..64 chars (`[A-Za-z][A-Za-z0-9_]{0,63}`)
      - `description`: `str`
      - `spec`: `JSONB` (canonical `BlockDef`: `params`, `inputs`, `outputs`, `nodes`, `edges`)
      - `structure_hash`: `str` (SHA-256 of canonical `BlockDef`)
      - `created_at`, `updated_at`: `timestamptz`
    - Endpoints: `GET /model-blocks`, `POST /model-blocks`, `GET /model-blocks/{id}`, `PUT /model-blocks/{id}`, `DELETE /model-blocks/{id}` (delete refuses if still referenced by a saved template unless `?detach=true`, or returns usage list matching frame B's *Where it is used*).
14. **Parameter binding, repeats and nesting:**
    - Inside a block, any layer field may be a binding `{"$param": "<name>"}` (rendered as `{name}` in the UI) referencing one of `BlockDef.params`.
    - When a node calls a block with `repeat = N`:
      - `share_across_repeats = False` (default): compiles an `nn.ModuleList` of `N` distinct copies; parameter count is `N × single_copy`.
      - `share_across_repeats = True`: compiles one `nn.Module` called `N` times in `forward`; parameter count is `1 × single_copy` (`BUILD-2.7.AC2`).
    - Blocks may nest up to depth 4; recursive/cyclic block references are refused with `block_cycle`.
15. **Live edits vs immutability (INV-01):**
    - Editable drafts and user templates store `block_id` beside an optional cached snapshot; validating resolves the latest `model_blocks` row so editing a block updates every draft referencing it (*Detach* clears `block_id` and copies the definition into `spec.blocks`).
    - When `POST /jobs` starts a training run or a spec is exported (`BUILD-2.10`), Stratal resolves all `block_id` references into `spec.blocks` and clears `block_id` from the hashed/stored run config, guaranteeing immutable lineages and self-contained exports (`INV-01`, `REG-1.1`).

### 5. Training caps, frozen parts and multi-output training (`BUILD-2.4`, `BUILD-2.9`, K2, K4)

16. **Parameter & memory breakdown (`SpecReport` v2):**
    - Reports `trainable_parameters`, `active_parameters` (subtracting inactive MoE expert parameters per token), `frozen_parameters`, and `fixed_parameters` (non-trainable buffers such as fixed 2-D sin-cos positions).
    - `memory` is computed on `trainable_parameters` (weights 4B, grads 4B, AdamW 8B) plus frozen weights (4B, or 2B in fp16) with zero gradient/optimizer state.
    - **BUILD-2.4 enforcement:**
      - `TRAINABLE_PARAM_LIMIT = 100_000_000` (SPEC §5).
      - Card memory cap = `CARD_MB * 0.85` (5.1 GB on the RTX 4050, or latest `ResourceSample.vram_total_mb * 0.85`).
      - If `trainable_parameters > 100_000_000` (`over_param_limit`) or static training memory exceeds the card cap (`over_vram_cap`), or a frozen pretrained part is not pulled locally (`pretrained_not_pulled`), or the template's objective is not yet implemented (`objective_not_ready`, for M17–M19 families), `report.buildable = True` (can be built, saved and inspected) while `report.trainable = False` and `report.train_problems` names the exact field(s) to reduce (`d`, `layers`, `ff`, etc.).
      - `POST /jobs` refuses any spec with `not report.trainable` with `422 validation_error` before queueing (`BUILD-2.4.AC1`).
17. **Multi-output `GraphModuleV2` and training loop (`BUILD-2.5.AC1`, `BUILD-2.9.AC1`, K2):**
    - `compile_graph_v2(spec, input_shapes)` produces `GraphModuleV2(nn.Module)` whose `forward(inputs: dict[str, Tensor]) -> dict[str, Tensor]` runs nodes in topological order, freeing dead intermediate tensors immediately (as v1 does), and collects any `aux_loss` from MoE layers.
    - Checkpoints store `state_dict` keys for trainable modules only; frozen pretrained sub-modules are omitted from the saved safetensors and reloaded from `{data_dir}/pretrained/{catalog_name}` by recorded revision (NFR-7, REG-1.3 spirit).
    - `train/stage.py` dispatches v2 specs through a multi-output step:
      - evaluates each output's configured loss (`cross_entropy`, `mse`, `next_token` shifted cross-entropy, `contrastive` symmetric InfoNCE, `bce`, `l1`, `huber`),
      - computes `total_loss = sum(out.weight * L_out) + aux_loss`,
      - records `loss` (total), `val_loss` (total), and per-output `loss_<name>` / `val_loss_<name>` plus configured metrics in history events, rendered on `SCR-04` (`BUILD-2.9.AC1`).
    - **Dataset ends (`src/stratal/build/io.py`, `data/dataset_types.py`):**
      - `labelled_images`: add `"transformer"` to `families` (enabling ViT).
      - `image_caption`: expose multi-input ends `image` (resized on the fly in the training loader to the spec's square size, default 64×64) and `caption` (tokenized with already-pulled CLIP B/32 tokenizer or train-split word vocab; no new download), plus targets `caption` (next-token) and `pair` (contrastive), so frame A's `image_text_moe` compiles and trains on `coco10k` (`BUILD-2.5.AC1`).
      - `parallel_text`: expose `source` and `target` token ends (MarianMT vocab, as EVAL-1.4) for the encoder–decoder template, routing its training job to EVAL-1.4's seq2seq trainer with the graph's compiled module (T-H).

### 6. Template engine (`BUILD-2.1`–`2.3`, K7)

18. **Single-source template builder (`src/stratal/build/arch_templates.py`):**
    - Implements all ten templates in pure Python, ported directly from the verified formulas in `SCR-08templates_v1.html`:
      `vit`, `detect`, `encoder`, `decoder`, `encdec`, `moe`, `gan`, `unet`, `dit`, `multimodal`.
    - Each template exposes:
      - typed Pydantic config model (fields, ranges, sections, help text, defaults, presets — 12 known models);
      - `check(config) -> list[Problem]` (all cross-field checks naming the exact field: `d % heads`, `heads % kv`, `image % patch`, `topk <= experts`, `base % 32`, `side % 2**(levels-1)`, `C % heads`, `image % 32`, `BUILD-2.2.AC1`);
      - `build(config) -> TemplateBuild(spec: GraphSpecV2, diagram: TemplateDiagram, counts: ParamBreakdown)`: constructs the canonical v2 `GraphSpec` (with repeated blocks) **and** the structured diagram (columns, ×N groups, cross-column links, per-block output shapes and parameter counts) from the same block objects, so `sum(block.parameters)` always equals `spec`'s total and compiled `sum(p.numel())` (`BUILD-2.1.AC1`, `BUILD-2.3.AC1`).
    - Presets over 100 M parameters are parity-tested in `worker-gpu` inside `with torch.device("meta"):` so all 12 counts (up to Mixtral 8×7B's 46,702,792,704) are checked against real PyTorch `nn.Module` parameter shapes without allocating RAM.
19. **API endpoints (added to `src/stratal/api/builder.py`):**
    - `GET /model-specs/templates?dataset_version=` — gallery metadata for all 10 templates (group, blurb, defaults, presets, field schema, compatibility with the chosen split and greyed reason).
    - `POST /model-specs/templates/{template_id}/build` — given config + optional `dataset_version` + `optimizer`, returns `{spec, diagram, report}` (validation, counts, memory, problems, fixes).
    - `POST /model-specs/validate` — accepts either `GraphSpec` (v1) or `GraphSpecV2` (v2) and returns the report (with `diagram` when `template` metadata is present, and `fixes` on problems).
    - `POST /model-specs/code` — given a valid v1 or v2 spec, returns `{python: str, spec_json: str, structure_hash: str}` (`BUILD-2.10`).
    - `POST /model-specs/import` — validates uploaded/pasted JSON strictly via Pydantic + `validate_graph` (never executes code, NFR-8) and returns `{spec, report, structure_hash}` (`BUILD-2.10.AC1`).

### 7. Read-only PyTorch code view (`BUILD-2.10`)

20. **Pure-Python code generator (`src/stratal/build/codegen.py`):**
    - Walks the canonical v1 or v2 spec and emits a clean, readable `nn.Module` subclass matching `compile_graph` / `compile_graph_v2` (with per-node parameter count comments, `Repeat(...)` for blocks, tied weights, named ports in `forward()`, and dict return for multi-output specs, matching `SCR-08freeform_v1.html` frame F).
    - Generated code is **strictly read-only** and never executed by Stratal (NFR-8).

## Consequences

- **New table & migration:** `model_blocks`. `model_templates.spec` (JSONB) stores either v1 or v2 specs transparently.
- **New backend modules:** `src/stratal/build/spec_v2.py`, `fixes.py`, `codegen.py`, `blocks_store.py`, `arch_templates.py`, `library/` (all pure Python, imported by `api`), plus `compile_v2.py` and `scratch_v2.py` (PyTorch, workers only).
- **Zero new Python or npm dependencies**, and **zero new downloads**.
- **Frontend:** SCR-08 grows into template gallery + interactive template builder + free-form canvas/list/code views + block editor; SCR-04 shows per-output losses; SCR-09 seq2seq links *Edit the structure* to SCR-08's encoder–decoder template.
- **Memory budget (NFR-2):** unchanged; `api` remains at 400 MiB without ML libraries.

## Alternatives

| Option | Why not |
|---|---|
| Migrate `GraphSpec` v1 in place to v2 | Changes canonical JSON and `structure_hash()` for every existing M9–M15 lineage and saved template, breaking REG-2.7 re-trains |
| Separate template engine unrelated to `GraphSpec` | Violates T-I ("templates are built on the free-form builder") and would require two compilers that could drift apart |
| Compute template parameter counts in frontend JS only | Duplicates logic outside Python and cannot be verified against compiled PyTorch `sum(p.numel())` in `api` / `worker-gpu` |
| Keep live `block_id` links inside trained job configs | Editing a block later would silently change past trained models' structure, violating INV-01 and REG-1.1 |
| Execute imported PyTorch code for `BUILD-2.10` | Arbitrary code execution in `api` or workers, violating NFR-8 |

---

## Addendum A — Architecture eligibility gate & `parallel_text` training in the v2 builder (accepted 2026-12-26, Gate 1 decision 15c)

1. **`GET /model-specs/templates?dataset_version=` eligibility & recommendations:**
   - Each `TemplateSummary` gains `recommended: bool = False` and `recommended_reason: str | None = None`.
   - `template_fits_dataset(...)` accepts optional `dataset_name` and `languages` so `incompatible_reason` names the actual split and datatype (e.g. *"Needs labelled images; iitb50k is parallel text (en → hi)."*).
   - For `labelled_images`, `detect` is eligible in `classify` mode (`task="classify"`) and auto-defaults `task="classify"` when built for a `labelled_images` split.
   - For `parallel_text`, `encdec` is marked `recommended=True` and pre-fills `vocab` from the split's pulled MarianMT tokenizer when available (61,950 for `opus-mt-en-hi`), or falls back cleanly to a train-split word vocabulary.
2. **`parallel_text` in `build/io.py` and `train/stage.py`:**
   - `v2_input_shapes_for_version(...)` derives named token input shapes (`src` / `source` and `tgt` / `target`) for `parallel_text` splits so any customised `encdec` template or free-form v2 graph validates and trains end-to-end.
   - `train/multi_loss.py` adds `ParallelTextDataset`, tokenizing `(source, target)` pairs from the manifest's `record` JSON with the split's pulled MarianMT tokenizer (if present locally; never downloads) or `CaptionVocab` fitted on the train split.
   - `train/stage.py` handles `self.dtype == "parallel_text"` for `GraphSpecV2` specs through the same multi-output `next_token` training loop (`GraphModuleV2`), registering the trained weights in the model registry and emitting per-output & total losses to SCR-04.
