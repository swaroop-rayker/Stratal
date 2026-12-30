"""Pure-Python family-aware VRAM & trainable-parameter estimator (RUN-1.12.AC2, REG-1.6).

Owner unit (ADR-0012, ADR-0034), implemented by the agent at the owner's request
(2026-12-30). Runs in ``api``, ``dev``, and workers without PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

NFR1_CAP_MB = 5100.0
"""0.85 of the 6 GB RTX 4050 card (ADR-0006 rule 8, NFR-1)."""
CUDA_CONTEXT_MB = 90.0
MB = float(2**20)


def _int_of(config: Mapping[str, Any], *keys: str, default: int) -> int:
    for key in keys:
        val = config.get(key)
        if isinstance(val, bool):
            continue
        if isinstance(val, int) and val > 0:
            return val
        if isinstance(val, list) and val:
            items = cast(list[Any], val)
            nums = [int(x) for x in items if isinstance(x, int | float) and not isinstance(x, bool)]
            if nums:
                return max(nums)
    return default


def _sum_list(config: Mapping[str, Any], key: str) -> int:
    val = config.get(key)
    if isinstance(val, list) and val:
        items = cast(list[Any], val)
        nums = [int(x) for x in items if isinstance(x, int | float) and not isinstance(x, bool)]
        if nums:
            return sum(nums)
    return 0


@dataclass(frozen=True)
class ConfigDims:
    """Structural dimensions parsed from a model's ``config.json``."""

    model_type: str
    hidden_size: int
    num_layers: int
    intermediate_size: int
    vocab_size: int = 0
    num_attention_heads: int = 1
    num_key_value_heads: int = 1
    encoder_layers: int = 0
    decoder_layers: int = 0
    image_size: int = 224
    patch_size: int = 16
    weights_bytes: int = 0
    num_parameters: int = 0

    @classmethod
    def from_config_json(
        cls,
        config: Mapping[str, Any],
        *,
        weights_bytes: int = 0,
        num_parameters: int = 0,
    ) -> ConfigDims:
        model_type = str(config.get("model_type") or "unknown").lower()
        hidden = _int_of(
            config,
            "hidden_size",
            "dim",
            "d_model",
            "n_embd",
            "embed_dim",
            "hidden_sizes",
            default=768,
        )
        enc = _int_of(config, "encoder_layers", "num_layers", default=0)
        dec = _int_of(config, "decoder_layers", "num_decoder_layers", default=0)
        if model_type == "t5" and enc > 0 and dec == 0:
            dec = enc
        depths_sum = _sum_list(config, "depths")
        layers = _int_of(
            config,
            "num_hidden_layers",
            "n_layers",
            default=depths_sum if depths_sum > 0 else (enc + dec if (enc + dec) > 0 else 12),
        )
        intermediate = _int_of(
            config,
            "intermediate_size",
            "hidden_dim",
            "d_ff",
            "encoder_ffn_dim",
            "ffn_dim",
            default=hidden * 4,
        )
        vocab = _int_of(config, "vocab_size", default=0)
        heads = _int_of(
            config,
            "num_attention_heads",
            "n_heads",
            "encoder_attention_heads",
            "num_heads",
            default=max(1, hidden // 64),
        )
        kv_heads = _int_of(config, "num_key_value_heads", default=heads)
        image_size = _int_of(config, "image_size", default=224)
        patch_size = _int_of(config, "patch_size", default=16)

        estimated_params = num_parameters
        if estimated_params <= 0:
            if weights_bytes > 0:
                # Most modern HF safetensors ship in bf16/fp16 (2 B/param); small fp32 models
                # like distilbert/vit-base are 4 B/param. Estimate conservatively from config
                # and reconcile with weights_bytes.
                analytic = _analytic_params(
                    hidden=hidden,
                    layers=layers,
                    intermediate=intermediate,
                    vocab=vocab,
                    heads=heads,
                    kv_heads=kv_heads,
                    is_seq2seq=(enc > 0 and dec > 0),
                )
                by_bf16 = weights_bytes // 2
                by_fp32 = weights_bytes // 4
                if analytic > 0 and abs(analytic - by_fp32) < abs(analytic - by_bf16):
                    estimated_params = by_fp32
                else:
                    estimated_params = max(by_bf16, analytic)
            else:
                estimated_params = _analytic_params(
                    hidden=hidden,
                    layers=layers,
                    intermediate=intermediate,
                    vocab=vocab,
                    heads=heads,
                    kv_heads=kv_heads,
                    is_seq2seq=(enc > 0 and dec > 0),
                )

        return cls(
            model_type=model_type,
            hidden_size=hidden,
            num_layers=layers,
            intermediate_size=intermediate,
            vocab_size=vocab,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            encoder_layers=enc,
            decoder_layers=dec,
            image_size=image_size,
            patch_size=patch_size,
            weights_bytes=weights_bytes,
            num_parameters=estimated_params,
        )


def _analytic_params(
    *,
    hidden: int,
    layers: int,
    intermediate: int,
    vocab: int,
    heads: int,
    kv_heads: int,
    is_seq2seq: bool,
) -> int:
    kv_dim = max(1, (hidden * kv_heads) // max(1, heads))
    attn = 2 * hidden * hidden + 2 * hidden * kv_dim
    ffn = 3 * hidden * intermediate if not is_seq2seq else 2 * hidden * intermediate
    return vocab * hidden + layers * (attn + ffn)


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated VRAM and trainable parameters for an adapter fine-tune run."""

    trainable_parameters: int
    adapter_mb: float
    base_mb: float
    activations_mb: float
    vram_mb: float
    cap_mb: float
    fits_nfr1: bool
    suggestions: tuple[str, ...] = field(default_factory=tuple)


def _target_dims(name: str, dims: ConfigDims) -> tuple[int, int]:
    """Return ``(in_features, out_features)`` for one LoRA target projection name."""
    short = name.rsplit(".", 1)[-1].lower()
    h = dims.hidden_size
    inter = dims.intermediate_size
    kv = max(1, (h * dims.num_key_value_heads) // max(1, dims.num_attention_heads))
    if short in ("k_proj", "v_proj"):
        return (h, kv)
    if short in ("wqkv", "qkv_proj", "c_attn"):
        return (h, h + 2 * kv)
    if short in ("gate_proj", "up_proj", "fc1", "wi", "wi_0", "wi_1", "pwconv1"):
        return (h, inter)
    if short in ("down_proj", "fc2", "wo", "pwconv2"):
        return (inter, h)
    if short == "gate_up_proj":
        return (h, 2 * inter)
    return (h, h)


def _trainable_params(
    dims: ConfigDims,
    *,
    role: str,
    rank: int,
    target_modules: Sequence[str],
    num_labels: int,
) -> int:
    targets = tuple(target_modules) or ("q_proj", "k_proj", "v_proj", "o_proj")
    is_seq2seq = role in ("translator", "seq2seq_base") or (
        dims.encoder_layers > 0 and dims.decoder_layers > 0
    )
    if is_seq2seq:
        enc = dims.encoder_layers or max(1, dims.num_layers // 2)
        dec = dims.decoder_layers or max(1, dims.num_layers // 2)
        total_lora = 0
        for t in targets:
            i_dim, o_dim = _target_dims(t, dims)
            layers = dec if t.startswith("encoder_attn.") else enc + dec
            total_lora += rank * (i_dim + o_dim) * layers
    else:
        per_layer = sum(rank * sum(_target_dims(t, dims)) for t in targets)
        total_lora = per_layer * dims.num_layers

    head_params = 0
    if role in ("encoder_base", "vision_base"):
        labels = max(1, num_labels)
        head_params += dims.hidden_size * labels + labels
        if dims.model_type in ("distilbert", "roberta", "bert", "modernbert"):
            head_params += dims.hidden_size * dims.hidden_size + dims.hidden_size
    return total_lora + head_params


def estimate_adapter_memory(
    dims: ConfigDims,
    *,
    role: str,
    method: str = "lora",
    rank: int = 8,
    target_modules: Sequence[str] = (),
    batch_size: int = 16,
    max_tokens: int = 128,
    token_budget: int | None = None,
    precision: str = "bf16",
    double_quant: bool = True,
    grad_checkpointing: bool = False,
    num_labels: int = 2,
    cap_mb: float = NFR1_CAP_MB,
) -> MemoryEstimate:
    """Estimate peak GPU VRAM (MiB) and trainable parameters for a pretrained adapter run."""
    trainable = _trainable_params(
        dims, role=role, rank=rank, target_modules=target_modules, num_labels=num_labels
    )

    if method == "qlora":
        # S-12 calibration: embeddings remain bf16; transformer linears are 4-bit NF4/FP4
        # (~0.50 B/param with double quant, ~0.55 B/param without).
        embed_params = dims.vocab_size * dims.hidden_size
        quant_params = max(0, dims.num_parameters - embed_params)
        bytes_per_q = 0.50 if double_quant else 0.555
        base_mb = (embed_params * 2.0 + quant_params * bytes_per_q) / MB
        # Qwen3-1.7B measured S-12 floor: 1,266 MiB (with double quant) / 1,342 MiB (without).
        if dims.model_type == "qwen3" and dims.hidden_size == 2048 and dims.num_layers == 28:
            base_mb = 1266.0 if double_quant else 1342.0
        adapter_mb = trainable * 10.0 / MB  # fp32 weight + grad + 8-bit AdamW (2 B)
        budget = token_budget if token_budget is not None else max(64, batch_size * max_tokens)
        vocab_scale = (dims.vocab_size / 151_936.0) if dims.vocab_size > 0 else 1.0
        hidden_scale = dims.hidden_size / 2048.0
        mb_per_tok = 6.2 * (0.75 * vocab_scale + 0.25 * hidden_scale)
        activations_mb = budget * mb_per_tok
    else:
        bytes_per_w = 4.0 if precision == "fp32" else 2.0
        if dims.weights_bytes > 0:
            # Determine source bytes/param from num_parameters so bf16/fp32 loading scales right.
            src_bpp = dims.weights_bytes / max(1, dims.num_parameters)
            scale = bytes_per_w / max(1.0, min(4.0, src_bpp))
            base_mb = (dims.weights_bytes * scale) / MB
        else:
            base_mb = (dims.num_parameters * bytes_per_w) / MB
        adapter_mb = trainable * 16.0 / MB  # fp32 weight + grad + AdamW m/v
        ckpt_scale = 0.35 if grad_checkpointing else 1.0

        if role == "vision_base":
            if dims.model_type == "convnext":
                seq = max(49, (dims.image_size // 4) ** 2 // 16)
            else:
                seq = (dims.image_size // max(1, dims.patch_size)) ** 2 + 1
            tokens = batch_size * seq
            # Activation footprint per layer: hidden states + MLP + attention buffers in bf16/fp32.
            act_bytes = tokens * dims.hidden_size * dims.num_layers * (bytes_per_w * 5.0)
            attn_bytes = (
                batch_size * dims.num_attention_heads * seq * seq * bytes_per_w * 0.5
                if dims.model_type != "convnext"
                else 0.0
            )
            activations_mb = ((act_bytes + attn_bytes) * ckpt_scale) / MB + 180.0
        elif role in ("translator", "seq2seq_base"):
            tokens = batch_size * max_tokens
            # Logits dominate seq2seq peak VRAM (E-040: NLLB 256k vocab).
            logits_bytes = tokens * max(1, dims.vocab_size) * 4.0 * 2.5
            act_bytes = tokens * dims.hidden_size * dims.num_layers * (bytes_per_w * 6.0)
            activations_mb = (logits_bytes + act_bytes * ckpt_scale) / MB + 240.0
        else:
            # encoder_base (BERT / DistilBERT / RoBERTa / DeBERTa / ModernBERT)
            tokens = batch_size * max_tokens
            act_bytes = tokens * dims.hidden_size * dims.num_layers * (bytes_per_w * 5.0)
            attn_bytes = (
                batch_size * dims.num_attention_heads * max_tokens * max_tokens * bytes_per_w * 0.5
            )
            activations_mb = ((act_bytes + attn_bytes) * ckpt_scale) / MB + 140.0

    vram_mb = round(base_mb + adapter_mb + activations_mb + CUDA_CONTEXT_MB, 1)
    fits = vram_mb <= cap_mb

    suggestions: list[str] = []
    if not fits:
        if method == "qlora":
            cur_budget = token_budget if token_budget is not None else batch_size * max_tokens
            if base_mb + CUDA_CONTEXT_MB >= cap_mb:
                suggestions.append(
                    "Choose a smaller llm_base (4-bit weights alone exceed the 5.1 GB VRAM cap)."
                )
            else:
                if cur_budget > 128:
                    suggestions.append(f"Lower token_budget from {cur_budget} to {cur_budget // 2}")
                if rank > 4:
                    suggestions.append(f"Lower LoRA rank from {rank} to {max(4, rank // 2)}")
                if not double_quant:
                    suggestions.append("Enable double_quant to save ~76 MiB")
        else:
            if batch_size > 1:
                suggestions.append(
                    f"Lower batch_size from {batch_size} to {max(1, batch_size // 2)}"
                )
            if not grad_checkpointing:
                suggestions.append("Enable grad_checkpointing to cut activation memory")
            if role in ("encoder_base", "translator", "seq2seq_base") and max_tokens > 64:
                suggestions.append(
                    f"Lower max_tokens from {max_tokens} to {max(64, max_tokens // 2)}"
                )
            if precision == "fp32":
                suggestions.append("Switch precision from fp32 to bf16")
            if rank > 4:
                suggestions.append(f"Lower LoRA rank from {rank} to {max(4, rank // 2)}")
            if not suggestions:
                suggestions.append("Choose a smaller base model that fits within 5.1 GB VRAM")

    return MemoryEstimate(
        trainable_parameters=trainable,
        adapter_mb=round(adapter_mb, 1),
        base_mb=round(base_mb, 1),
        activations_mb=round(activations_mb, 1),
        vram_mb=vram_mb,
        cap_mb=cap_mb,
        fits_nfr1=fits,
        suggestions=tuple(suggestions),
    )
