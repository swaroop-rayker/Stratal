"""Pure-Python remote GPU target profiles and pre-export VRAM estimation (RUN-1.14.AC2).

Owner unit (ADR-0012, ADR-0035 §3). Runs in ``api``, ``dev``, and workers without PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from stratal.pretrained.memory_estimate import NFR1_CAP_MB, ConfigDims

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


def get_remote_profile(profile_id: str) -> RemoteGpuProfile:
    """Return the named ``RemoteGpuProfile`` or raise ``ValueError``."""
    raise NotImplementedError("Owner unit RUN-1.14.AC2: get_remote_profile")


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
    """Estimate peak remote VRAM, check SM compatibility, and suggest smaller settings.

    Contract (RUN-1.14.AC2):
    - Validates ``family in REMOTE_FAMILIES``, ``kind in BUNDLE_KINDS``, and ``profile_id``.
    - Marks ``compatible = False`` with a clear ``incompatibility_reason`` when a family
      requires 4-bit/8-bit ``bitsandbytes`` (``qlora``, ``image_lora``) on ``p100_16gb``.
    - Auto-maps ``bf16`` to ``fp16`` on GPUs without ``native_bf16`` (T4 SM 7.5, P100 SM 6.0)
      and populates ``precision_note``.
    - Sizes ``train``, ``eval``, and ``infer`` memory across pretrained adapters, SD 1.5
      ``image_lora``, and ``builder`` networks (full or LoRA).
    - When ``vram_mb > profile.safe_cap_mb`` or ``not compatible``, sets ``fits_remote = False``
      and returns concrete smaller-setting suggestions.
    """
    raise NotImplementedError("Owner unit RUN-1.14.AC2: estimate_remote_vram")
