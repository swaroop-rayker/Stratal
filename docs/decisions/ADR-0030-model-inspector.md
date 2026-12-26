# ADR-0030 — Model inspector (header-only inspection of pulled and dropped models)

**Status:** Accepted by the owner on 2026-12-26 ("APPROVED !", M16). Implements M16 kickoff decision K8 (approved 2026-12-26) and the approved proposal (`docs/drafts/architecture-templates-and-inspector-proposal-v1.md` §4, T-F, 2026-12-23).

Builds on:
- [ADR-0007](ADR-0007-memory-budget.md) (`api` 400 MiB memory cap, no ML libraries);
- [ADR-0009](ADR-0009-florence-2-native-transformers.md) (allow-list catalog and safetensors-only policy, NFR-8);
- [ADR-0029](ADR-0029-free-form-builder-and-templates.md) (architecture templates and parameter formulas).

## Context

- **Requirements:**
  - **REG-1.9** `[P1][6]`: inspect any downloaded allow-list model, or any file/folder placed in `.\inspect\`, without loading its weights: metadata, config mapped to template fields, tensors grouped by repeated name, parameter count check (template vs headers, tied tensors counted once), and a read-only diagram from its template or module tree from tensor names.
    - `AC1`: only headers and metadata are read (safetensors JSON header capped at 100 MB; `config.json`; GGUF metadata with caps); pickle is refused; an oversize or malformed header is refused without reading further.
    - `AC2`: every pulled model's inspected count matches its headers, with tied tensors counted once.
  - **REG-1.10** `[P2][6]`: an inspected model whose architecture maps to a template opens in SCR-08 as a from-scratch design (BUILD-2.4 limits apply), with equal parameter count (`AC1`).
- **What exists:** `src/stratal/pretrained/catalog.py` and `status.py` track the allow-list models pulled under `{data_dir}/pretrained/{name}/`, including single-model Hugging Face repos (`qwen3-1.7b`, `clip-vit-b-32-laion2b`, `florence-2-base`, `bge-small-en-v1.5`, `opus-mt-*`, `nllb-200-distilled-600m`), GGUF files (`qwen3-1.7b-q4km`), and multi-component diffusers repos (`sd-1.5` with `model_index.json`).
- **Security context (NFR-8):** `.\inspect\` holds arbitrary files dropped by the owner from external sources. The inspector runs inside `api` and must treat every byte as untrusted.

## Decision

### 1. Pure-Python header readers in `api` (K8, zero new dependencies)

1. **Location:** `src/stratal/pretrained/inspect.py` (pure Python using only stdlib `struct`, `json`, `pathlib`, `re`). `api` keeps zero ML imports and needs no new dependency.
2. **File-format policy and NFR-8 caps:**

   | Format / Extension | Action | Caps & Safety Checks |
   |---|---|---|
   | `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle` | **Refuse immediately** (`pickle_refused`) | Never opened beyond extension/magic check; tells user to use safetensors |
   | `.py`, `.so`, `.dll` | **Ignored / never executed** | Repository Python code is never read or imported (`trust_remote_code` never used) |
   | `.safetensors` | Read header only | Read 8 bytes (little-endian `uint64` header length `N`). Refuse before reading body if `N == 0`, `N > 100 MiB` (`header_too_large`), or `8 + N > file_size` (`malformed_header`). Parse `N` bytes as strict UTF-8 JSON object; validate every tensor entry has `dtype`, `shape` (non-negative ints), and valid `data_offsets` within the file body. **Never seek into or read weight bytes** |
   | `config.json`, `model_index.json`, `*.safetensors.index.json` | Read JSON only | Cap file size at **10 MiB** (`config_too_large`). Parse with `json.loads` (rejecting non-object roots or NaN/Infinity) |
   | `.gguf` | Read GGUF v2/v3 header only | Verify magic `b"GGUF"` and version in `{2, 3}` (`malformed_header` otherwise). Caps: `tensor_count <= 100_000`, `kv_count <= 4_096`, string length `<= 65_536`, total header bytes read `<= 100 MiB` (`header_too_large`). For metadata arrays with `length > 4_096` (such as tokenizer vocabularies of 151,936 tokens), skip elements without storing them in memory and record `"<skipped: N items>"`. Read tensor info table (name, dims, ggml_type) and stop before tensor data |

3. **Path containment:**
   - Every path under `/inspect` or `{data_dir}/pretrained/{name}` is resolved with `Path.resolve()` and verified with `resolved.is_relative_to(root.resolve())`. Any symlink or `..` escaping the root is refused with `path_outside_root`.
   - Magic-byte cross-check: if a file named `.safetensors` starts with ZIP/pickle magic (`PK\x03\x04` or `\x80\x02`–`\x80\x05`), refuse with `pickle_refused` rather than trying to parse it as a huge header length.

### 2. Sources and the `.\inspect\` Compose mount (T-F, K8)

4. **Compose mount (`compose.yaml`):**
   - Add read-only mount anchor:
     `x-inspect: &inspect "${STRATAL_INSPECT_DIR:-./inspect}:/inspect:ro"`
   - Mount `*inspect` on `api` (and `dev` for tests) and expose `STRATAL_INSPECT_DIR: /inspect` and `STRATAL_INSPECT_DIR_SHOWN: ${STRATAL_INSPECT_DIR:-.\inspect}` in `Settings` (`src/stratal/core/settings.py`), following the exact pattern of `STRATAL_SOURCES_DIR` and `STRATAL_IMPORTS_DIR`.
   - If `./inspect` does not exist or is empty, `GET /inspect-files` returns an empty list with the folder path (never fails startup).
   - Files in `.\inspect\` are **read-only for inspection**: never added to `catalog.py`, never served in chat, never trained.

### 3. Multi-component repos and sharded safetensors

5. **Sharded checkpoints:**
   - When a directory contains multiple `*.safetensors` files (with or without `model.safetensors.index.json`), read every shard's JSON header once, deduplicate by tensor name (refusing conflicting shapes), and report shard count, total on-disk bytes, and combined tensor list.
6. **Multi-component diffusers repos (`model_index.json`):**
   - For repos like `sd-1.5` (containing `model_index.json` with sub-folders `unet/`, `vae/`, `text_encoder/`, etc.), the inspector lists all weight-bearing components (`components: list[ComponentSummary]`) and inspects the primary component by default (`unet` if present, else first weight-bearing component) or whichever component is requested via `?component=<name>`. Each component's own `config.json` and safetensors headers are read with the same rules.

### 4. Tensor grouping, tied-weight reconciliation and parameter check (`REG-1.9.AC2`)

7. **Grouping repeated tensor names:**
   - Collapse numeric block/layer indices (`\.(\d+)\.`) into `.N.` (recording the index range, e.g., `N = 0–27`), grouping matching tensors into one row: `(pattern, count, shape, dtype, total_parameters, block_label)`.
   - Keep ungrouped singletons (`model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`) as `count = 1`.
8. **Parameter count reconciliation (`headers_total` vs `unique_parameters` vs `template_parameters`):**
   - Sum `math.prod(shape)` across all tensors in the headers → `headers_total`.
   - Detect duplicated tied tensors from config + tensor names (for example: `lm_head.weight` when `tie_word_embeddings` is true and `embed_tokens.weight` has the same shape; `decoder.embed_tokens.weight` / `encoder.embed_tokens.weight` / `lm_head.weight` in MarianMT and NLLB when `shared.weight` is present; `final_logits_bias` buffers).
   - List each excluded/tied tensor in `adjustments: list[ParamAdjustment]` (`name`, `delta`, `reason`), giving `unique_parameters = headers_total + sum(adjustments)`.
   - When a template matches, compute `template_parameters` from ADR-0029's `arch_templates.py` and report `match: bool` (`unique_parameters == template_parameters`) plus any unexplained delta.
   - Tested against every pulled allow-list model (`test_REG_1_9_all_pulled_models_match_headers`).

### 5. Architecture mapping, module tree and *Open in the builder* (`REG-1.9`, `REG-1.10`)

9. **Architecture → template mapping (`config.json` `architectures` and GGUF `general.architecture`):**

   | Architecture family | Template ID | Key config mappings |
   |---|---|---|
   | Llama, Mistral, Qwen2, Qwen3, Gemma, Phi, GPT-2 | `decoder` | `vocab_size→vocab`, `hidden_size→d`, `num_hidden_layers→layers`, `num_attention_heads→heads`, `num_key_value_heads→kv`, `head_dim→hd`, `intermediate_size→ff`, `hidden_act→mlp`, `rms_norm_eps→norm`, `rope_theta→pos`, `tie_word_embeddings→tie`, `max_position_embeddings→ctx`, `q_norm`/`k_norm` header check→`qk` |
   | Mixtral, Qwen2Moe, Qwen3Moe, DeepseekV2/V3 | `moe` | decoder keys + `num_local_experts→experts`, `num_experts_per_tok→topk`, `moe_intermediate_size→eff`, `shared_expert_intermediate_size→sff` |
   | BERT, RoBERTa, DeBERTa, ModernBERT | `encoder` | `vocab_size`, `max_position_embeddings`, `hidden_size`, `type_vocab_size→types`, `num_hidden_layers`, `num_attention_heads`, `intermediate_size` |
   | MarianMT, BART, T5, M2M100 / NLLB | `encdec` | `vocab_size`, `max_position_embeddings`, `d_model→d`, `encoder_layers→enc`, `decoder_layers→dec`, `encoder_attention_heads→heads`, `encoder_ffn_dim→ff`, `activation_function→mlp` |
   | ViT, DeiT | `vit` | `image_size→image`, `patch_size→patch`, `hidden_size→d`, `num_hidden_layers→layers`, `num_attention_heads→heads`, `intermediate_size→ff` |
   | CLIP, SigLIP | `multimodal` (`dual`) | `projection_dim→proj`, `vision_config.*`, `text_config.*` |
   | `UNet2DConditionModel` | `unet` | `sample_size * 8→image`, `block_out_channels→base,mults`, `layers_per_block→lpb`, `down_block_types→attn`, `attention_head_dim`/`num_attention_heads→heads`, `cross_attention_dim→xdim` |
   | DiT | `dit` | `input_size`, `patch_size`, `hidden_size`, `depth`, `num_heads`, `learn_sigma` |
   | ResNet | `detect` (`classify`) | `depths` → `resnet18` / `resnet34` |

   - Every mapped config key is returned in `config_mapping: list[ConfigMappingRow]` (`key`, `value`, `template_field`), rendered directly in SCR-11's *Config, mapped to the template* table (mockup frame E).
   - For quantized GGUF files (e.g., `Qwen3-1.7B-Q4_K_M.gguf`), parameter counts come from logical tensor `dims` (not quantized byte size), and quantization types (`Q4_K`, `Q6_K`, etc.) are shown in the dtype column.
10. **Module-tree fallback (unmapped architectures):**
    - When `architectures` does not map to any template (e.g. `Florence2ForConditionalGeneration`, `BlipForConditionalGeneration`), build a hierarchical tree from dotted tensor names (`model → vision_tower → convs / blocks`, `multi_modal_projector`, `language_model → shared / encoder / decoder`) with parameter counts and percentage of total, plus a module-level box diagram with no inferred tensor shapes (matching mockup frame E2).
    - `builder_template` is `None`, so *Open in the builder…* is disabled with the explanation.
11. **Open in the builder (`REG-1.10`):**
    - When mapped to a template, the response includes `builder_template: {template_id, params, structure_hash, total_parameters}`.
    - SCR-11's *Open in the builder…* navigates to `/models/build?template=<id>&from_inspect=<source>` (or passes `params` via location state), loading the template with random weights as a from-scratch design. BUILD-2.4 limits apply immediately (e.g., Qwen3-1.7B opens, shows 1,720,574,976 parameters matching the inspector, and flags the 100 M limit until scaled down).

### 6. API endpoints (added to `src/stratal/api/models.py`)

12. **Endpoints:**
    - `GET /pretrained-models/{name}/inspect?component=` — inspects a pulled allow-list model (`404` if unknown, `409` if not pulled).
    - `GET /inspect-files` — lists files and model folders found in `/inspect` (format, size, status: `ready | refused`, refusal code & reason for pickle / oversize headers, matching mockup frame E3).
    - `GET /inspect-files/{path:path}/inspect?component=` — inspects a file or directory under `/inspect` (`422` with RFC 9457 problem details for `pickle_refused`, `header_too_large`, `malformed_header`, `path_outside_root`).

## Consequences

- **Zero new dependencies** and **zero ML imports** in `api`; container memory limits (NFR-2) are unchanged.
- **`compose.yaml`** adds one read-only volume mount (`./inspect:/inspect:ro`) on `api` and `dev`.
- **Frontend:** SCR-11's *Downloaded* tab gains an *Inspect* button per pulled model and a *Files in `.\inspect\`* section, opening the *Inspect* page (`/models/inspect/...`, matching `SCR-08templates_v1.html` frames E, E2, E3).
- **Future M20 (`REG-1.6` hub propose):** the same pure-Python header parser can later inspect HTTP Range-fetched safetensors headers + `config.json` from Hugging Face without changing the parser or UI.

## Alternatives

| Option | Why not |
|---|---|
| Use the `safetensors` Python library or `gguf` PyPI package inside `api` | Adds dependencies to `api` (where `safetensors` isn't installed) and provides less control over byte caps and skipping giant GGUF arrays before allocation |
| Run inspection in `worker-gpu` as a background job | Unnecessary queue latency for an operation that takes 0.06 s for 6.7 GB of files; pure-Python header reading is instant in `api` |
| Load models with `transformers.AutoConfig` | Pulls `transformers` into `api` (banned) and risks `trust_remote_code` / unsupported custom model classes |
| Auto-register files in `.\inspect\` on the allow-list | Breaks NFR-7/NFR-8's pinned allow-list invariant; inspection must stay strictly read-only |

---

## Addendum A — Universal tensor-to-diagram synthesis (`REG-1.11`, accepted 2026-12-26)

13. **Always synthesize the architecture diagram directly from tensor headers and shapes:**
    - Replaces §5 rule 10's "template diagram when matched, flat module-tree fallback otherwise" behavior: `synthesize_diagram_from_tensors(tensors, tied_names)` generates a `TemplateDiagram` directly from the model's real tensor hierarchy and shapes for **every** inspected model — never by matching hardcoded architecture templates.
    - Multi-branch hierarchies (e.g. `encoder` + `decoder`, `vision_tower` + `language_model`, `down_blocks` + `mid_block` + `up_blocks`, or arbitrary custom branches) become separate `DiagramColumn`s with inferred `DiagramLink`s; single-stack models form one vertical column.
    - Integer-indexed block sequences are run-length grouped by **structural signature** (sub-module names + shapes + unique parameter counts): consecutive identical blocks fold into `DiagramGroup` (`×N`), while heterogeneous stages (e.g. ResNet / DaViT / UNet levels with different channel widths or hybrid layer types) stay distinct.
    - Every unique (non-tied) tensor is accounted for in exactly one `DiagramNode` or `DiagramGroup`, guaranteeing `diagram.totals()[0] == unique_parameters` for every model (`REG-1.11.AC1`).
    - `builder_template` (`REG-1.10`) remains independent so models that match one of the 10 templates can still open in SCR-08 with equal parameter counts.
