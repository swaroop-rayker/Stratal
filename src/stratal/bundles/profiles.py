"""Pure-Python remote GPU target profiles and pre-export VRAM estimation (RUN-1.14.AC2).

Owner unit (ADR-0012, ADR-0035 §3), implemented by the agent at the owner's request
(2026-12-31). Runs in ``api``, ``dev``, and workers without PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from stratal.pretrained.memory_estimate import (
    CUDA_CONTEXT_MB,
    MB,
    NFR1_CAP_MB,
    ConfigDims,
    estimate_adapter_memory,
)

DEFAULT_PROFILE_ID = "t4_16gb"

REMOTE_FAMILIES: tuple[str, ...] = (
    "image_lora",
    "builder",
    "encoder_adapter",
    "vision_adapter",
    "seq2seq_adapter",
    "qlora",
)

BUNDLE_KINDS: tuple[str, ...] = ("train", "eval", "infer")


@dataclass(frozen=True)
class RemoteGpuProfile:
    """Capabilities and safe VRAM budget of a remote GPU target (ADR-0035 §3)."""

    id: str
    display: str
    total_vram_mb: float
    safe_cap_mb: float
    sm_major: int
    sm_minor: int
    native_bf16: bool
    supports_bitsandbytes_quant: bool

    @property
    def recommended_precision(self) -> str:
        return "bf16" if self.native_bf16 else "fp16"


PROFILES: dict[str, RemoteGpuProfile] = {
    "t4_16gb": RemoteGpuProfile(
        id="t4_16gb",
        display="Kaggle / Colab T4 (16 GB)",
        total_vram_mb=15360.0,
        safe_cap_mb=13056.0,
        sm_major=7,
        sm_minor=5,
        native_bf16=False,
        supports_bitsandbytes_quant=True,
    ),
    "p100_16gb": RemoteGpuProfile(
        id="p100_16gb",
        display="Kaggle P100 (16 GB)",
        total_vram_mb=16384.0,
        safe_cap_mb=13926.0,
        sm_major=6,
        sm_minor=0,
        native_bf16=False,
        supports_bitsandbytes_quant=False,
    ),
    "l4_24gb": RemoteGpuProfile(
        id="l4_24gb",
        display="Colab L4 (24 GB)",
        total_vram_mb=24000.0,
        safe_cap_mb=20400.0,
        sm_major=8,
        sm_minor=9,
        native_bf16=True,
        supports_bitsandbytes_quant=True,
    ),
    "a100_40gb": RemoteGpuProfile(
        id="a100_40gb",
        display="Colab A100 (40 GB)",
        total_vram_mb=40960.0,
        safe_cap_mb=34816.0,
        sm_major=8,
        sm_minor=0,
        native_bf16=True,
        supports_bitsandbytes_quant=True,
    ),
}


@dataclass(frozen=True)
class RemoteVramEstimate:
    """Result of sizing a ``train``, ``eval``, or ``infer`` bundle against a remote GPU."""

    profile_id: str
    vram_mb: float
    safe_cap_mb: float
    fits_remote: bool
    fits_local_nfr1: bool
    runtime_precision: str
    precision_note: str | None = None
    compatible: bool = True
    incompatibility_reason: str | None = None
    suggestions: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        profile = PROFILES.get(self.profile_id)
        return {
            "profile_id": self.profile_id,
            "profile_display": profile.display if profile else self.profile_id,
            "vram_mb": self.vram_mb,
            "safe_cap_mb": self.safe_cap_mb,
            "headroom_mb": round(self.safe_cap_mb - self.vram_mb, 1),
            "fits_remote": self.fits_remote,
            "fits_local_nfr1": self.fits_local_nfr1,
            "runtime_precision": self.runtime_precision,
            "precision_note": self.precision_note,
            "compatible": self.compatible,
            "incompatibility_reason": self.incompatibility_reason,
            "suggestions": list(self.suggestions),
        }


def get_remote_profile(profile_id: str) -> RemoteGpuProfile:
    """Return the named ``RemoteGpuProfile`` or raise ``ValueError``."""
    profile = PROFILES.get(profile_id)
    if profile is None:
        known = ", ".join(PROFILES)
        raise ValueError(f"Unknown remote GPU profile {profile_id!r}; expected one of: {known}.")
    return profile


def _larger_profiles(current: RemoteGpuProfile, needed_mb: float) -> list[str]:
    out: list[str] = []
    for candidate in PROFILES.values():
        if candidate.safe_cap_mb > current.safe_cap_mb and candidate.safe_cap_mb >= needed_mb:
            out.append(
                f"Switch remote GPU profile to {candidate.display} "
                f"({candidate.safe_cap_mb / 1024:.1f} GB safe cap)"
            )
            break
    return out


def _estimate_image_lora(
    *,
    kind: str,
    batch_size: int,
    rank: int,
    grad_checkpointing: bool,
) -> float:
    # S-15 / S-16 measured SD 1.5 LoRA at 512 px, r=8, bs=1, grad_ckpt=True: ~2,150 MiB.
    base_unet_mb = 1820.0
    lora_mb = max(8.0, rank * 3.5) if kind == "train" else max(4.0, rank * 1.0)
    ckpt_scale = 0.40 if grad_checkpointing else 1.0
    act_mb = batch_size * 680.0 * ckpt_scale if kind == "train" else max(1, batch_size) * 320.0
    return round(base_unet_mb + lora_mb + act_mb + CUDA_CONTEXT_MB, 1)


def _estimate_builder(
    *,
    kind: str,
    parameters: int,
    trainable_parameters: int | None,
    input_elements: int,
    batch_size: int,
    runtime_precision: str,
    grad_checkpointing: bool,
) -> float:
    total_params = max(1_000, parameters)
    train_params = (
        max(0, min(total_params, trainable_parameters))
        if trainable_parameters is not None
        else total_params
    )
    weight_bpp = 4.0 if runtime_precision == "fp32" else 2.0
    weights_mb = (total_params * weight_bpp) / MB
    if kind == "train":
        # Trainable params hold fp32 master/grad + AdamW (m, v) ~16 B/param.
        optim_mb = (train_params * 16.0) / MB
        ckpt_scale = 0.35 if grad_checkpointing else 1.0
        # Multi-layer feature maps scale with both input tensor footprint and layer capacity.
        per_sample_bytes = (
            max(4096, input_elements) * weight_bpp * 42.0 + train_params * weight_bpp * 1.2
        )
        act_mb = (batch_size * per_sample_bytes * ckpt_scale) / MB + 160.0
    else:
        optim_mb = 0.0
        per_sample_bytes = max(4096, input_elements) * weight_bpp * 8.0 + total_params * 0.15
        act_mb = (batch_size * per_sample_bytes) / MB + 110.0
    return round(weights_mb + optim_mb + act_mb + CUDA_CONTEXT_MB, 1)


def estimate_remote_vram(
    *,
    family: str,
    kind: str = "train",
    profile_id: str = DEFAULT_PROFILE_ID,
    dims: ConfigDims | None = None,
    role: str = "encoder_base",
    parameters: int = 0,
    trainable_parameters: int | None = None,
    input_elements: int = 3 * 224 * 224,
    batch_size: int = 16,
    max_tokens: int = 128,
    token_budget: int | None = None,
    rank: int = 8,
    target_modules: Sequence[str] = (),
    precision: str = "bf16",
    double_quant: bool = True,
    grad_checkpointing: bool = False,
    num_labels: int = 2,
    local_cap_mb: float = NFR1_CAP_MB,
) -> RemoteVramEstimate:
    """Estimate peak remote VRAM, check SM compatibility, and suggest smaller settings."""
    if family not in REMOTE_FAMILIES:
        raise ValueError(
            f"Unsupported remote family {family!r}; expected one of {REMOTE_FAMILIES}."
        )
    if kind not in BUNDLE_KINDS:
        raise ValueError(f"Unsupported bundle kind {kind!r}; expected one of {BUNDLE_KINDS}.")
    if batch_size < 1 or max_tokens < 1 or rank < 1:
        raise ValueError("batch_size, max_tokens, and rank must be >= 1.")

    profile = get_remote_profile(profile_id)

    req_prec = precision.lower()
    if req_prec not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"Unsupported precision {precision!r}.")

    precision_note: str | None = None
    runtime_precision = req_prec
    if req_prec == "bf16" and not profile.native_bf16:
        runtime_precision = "fp16"
        precision_note = (
            f"{profile.display} (SM {profile.sm_major}.{profile.sm_minor}) lacks native bf16 "
            "Tensor Cores; run.py will automatically execute mixed precision in fp16 + GradScaler."
        )

    compatible = True
    incompatibility_reason: str | None = None
    if family in ("qlora", "image_lora") and not profile.supports_bitsandbytes_quant:
        compatible = False
        incompatibility_reason = (
            f"{profile.display} (SM {profile.sm_major}.{profile.sm_minor}) does not support "
            f"4-bit/8-bit bitsandbytes required by {family}. Choose t4_16gb, l4_24gb, or a100_40gb."
        )

    suggestions: list[str] = []
    if not compatible:
        suggestions.append("Switch remote GPU profile from p100_16gb to t4_16gb (free T4 16 GB)")

    if family == "image_lora":
        vram_mb = _estimate_image_lora(
            kind=kind,
            batch_size=batch_size,
            rank=rank,
            grad_checkpointing=grad_checkpointing,
        )
        if vram_mb > profile.safe_cap_mb:
            if batch_size > 1:
                suggestions.append(
                    f"Lower batch_size from {batch_size} to {max(1, batch_size // 2)}"
                )
            if not grad_checkpointing and kind == "train":
                suggestions.append("Enable grad_checkpointing")
            if rank > 4 and kind == "train":
                suggestions.append(f"Lower LoRA rank from {rank} to {max(4, rank // 2)}")
    elif family == "builder":
        vram_mb = _estimate_builder(
            kind=kind,
            parameters=parameters,
            trainable_parameters=trainable_parameters,
            input_elements=input_elements,
            batch_size=batch_size,
            runtime_precision=runtime_precision,
            grad_checkpointing=grad_checkpointing,
        )
        if vram_mb > profile.safe_cap_mb:
            is_full = trainable_parameters is None or trainable_parameters >= max(
                1, parameters // 2
            )
            if kind == "train" and is_full and parameters > 1_000_000:
                suggestions.append("Switch from full continuation to Builder LoRA (RUN-1.13)")
            if batch_size > 1:
                suggestions.append(
                    f"Lower batch_size from {batch_size} to {max(1, batch_size // 2)}"
                )
            if not grad_checkpointing and kind == "train":
                suggestions.append("Enable grad_checkpointing to cut activation memory")
            if runtime_precision == "fp32":
                suggestions.append(f"Switch precision from fp32 to {profile.recommended_precision}")
    else:
        role_map = {
            "qlora": "llm_base",
            "encoder_adapter": "encoder_base",
            "vision_adapter": "vision_base",
            "seq2seq_adapter": "seq2seq_base",
        }
        effective_role = (
            role if family == "seq2seq_adapter" and role == "translator" else role_map[family]
        )
        effective_dims = dims or ConfigDims.from_config_json(
            {"model_type": "qwen3" if family == "qlora" else "bert"},
            num_parameters=max(parameters, 66_000_000),
        )
        method = "qlora" if family == "qlora" else "lora"
        est = estimate_adapter_memory(
            effective_dims,
            role=effective_role,
            method=method,
            rank=rank,
            target_modules=target_modules,
            batch_size=batch_size,
            max_tokens=max_tokens,
            token_budget=token_budget,
            precision=runtime_precision,
            double_quant=double_quant,
            grad_checkpointing=grad_checkpointing,
            num_labels=num_labels,
            cap_mb=profile.safe_cap_mb,
        )
        if kind == "train":
            vram_mb = est.vram_mb
            for item in est.suggestions:
                # Reword local 5.1 GB phrasing to the chosen remote GPU profile.
                suggestions.append(
                    item.replace(
                        "5.1 GB VRAM cap",
                        f"{profile.safe_cap_mb / 1024:.1f} GB {profile.display} cap",
                    ).replace(
                        "5.1 GB VRAM",
                        f"{profile.safe_cap_mb / 1024:.1f} GB {profile.display} cap",
                    )
                )
        else:
            # Evaluation & batch inference hold no optimizer state or backward activation graph.
            vram_mb = round(
                est.base_mb
                + max(4.0, est.adapter_mb * 0.25)
                + est.activations_mb * 0.35
                + CUDA_CONTEXT_MB,
                1,
            )
            if vram_mb > profile.safe_cap_mb:
                if batch_size > 1:
                    suggestions.append(
                        f"Lower batch_size from {batch_size} to {max(1, batch_size // 2)}"
                    )
                if max_tokens > 64:
                    suggestions.append(
                        f"Lower max_tokens from {max_tokens} to {max(64, max_tokens // 2)}"
                    )

    if vram_mb > profile.safe_cap_mb:
        suggestions.extend(_larger_profiles(profile, vram_mb))

    fits_remote = compatible and (vram_mb <= profile.safe_cap_mb)
    fits_local = vram_mb <= local_cap_mb
    return RemoteVramEstimate(
        profile_id=profile.id,
        vram_mb=vram_mb,
        safe_cap_mb=profile.safe_cap_mb,
        fits_remote=fits_remote,
        fits_local_nfr1=fits_local,
        runtime_precision=runtime_precision,
        precision_note=precision_note,
        compatible=compatible,
        incompatibility_reason=incompatibility_reason,
        suggestions=tuple(dict.fromkeys(suggestions)),
    )


def estimate_remote_vram_from_config(
    *,
    family: str,
    kind: str,
    config: Mapping[str, Any],
    model_meta: Mapping[str, Any] | None = None,
    profile_id: str = DEFAULT_PROFILE_ID,
) -> RemoteVramEstimate:
    """Convenience adapter mapping bundle request/meta dicts into :func:`estimate_remote_vram`."""
    meta = dict(model_meta or {})
    raw_params = meta.get("parameters") or meta.get("params") or config.get("parameters") or 0
    parameters = (
        int(raw_params) if isinstance(raw_params, (int, float)) and raw_params > 0 else 66_000_000
    )
    trainable_params: int | None = None
    if family == "builder" and isinstance(config.get("lora"), Mapping):
        lora_r = int(config["lora"].get("rank", 8))
        trainable_params = max(16_000, int(parameters * min(0.05, lora_r / 256.0)))
    shape = list(meta.get("input_shape") or [3, 32, 32])
    input_elements = 1
    for d in shape:
        input_elements *= max(1, int(d))
    rank = int(
        config.get("rank")
        or (config["lora"].get("rank") if isinstance(config.get("lora"), Mapping) else None)
        or 8
    )
    batch_size = max(1, int(config.get("batch_size") or 8))
    max_tokens = max(1, int(config.get("max_tokens") or 512))
    token_budget = max(1, int(config.get("token_budget") or 1024))
    precision = str(config.get("precision") or ("fp32" if family == "builder" else "bf16"))
    grad_ckpt = bool(config.get("grad_checkpointing", family in ("qlora", "image_lora")))
    dims: ConfigDims | None = None
    if meta.get("hidden_size") or meta.get("model_type"):
        dims = ConfigDims.from_config_json(dict(meta), num_parameters=parameters)
    targets = tuple(str(t) for t in (config.get("target_modules") or ()))
    classes = list(meta.get("classes") or [])
    return estimate_remote_vram(
        family=family,
        kind=kind,
        profile_id=profile_id,
        dims=dims,
        parameters=parameters,
        trainable_parameters=trainable_params,
        input_elements=input_elements,
        batch_size=batch_size,
        rank=rank,
        max_tokens=max_tokens,
        token_budget=token_budget,
        precision=precision,
        grad_checkpointing=grad_ckpt,
        target_modules=targets,
        num_labels=max(2, len(classes)),
    )
