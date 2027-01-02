"""Export job requests and stage configs for format-1 (IMG-1.4) and format-2 (ADR-0035)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratal.train.config import LoraConfig

BUNDLE_FORMAT = 1
BUNDLE_FORMAT_V2 = 2
STAGE = "bundle"
STAGE_V2 = "bundle_v2"

BundleKind = Literal["train", "eval", "infer"]
BundleFamily = Literal[
    "image_lora",
    "builder",
    "encoder_adapter",
    "vision_adapter",
    "seq2seq_adapter",
    "qlora",
]

REQUIREMENTS = {
    "diffusers": "0.43.0",
    "peft": "0.21.3",
    "bitsandbytes": "0.50.2",
    "accelerate": "1.16.0",
    "transformers": "5.23.0",
    "safetensors": "0.8.0",
    "huggingface-hub": "2.4.0",
}
"""Pinned to Stratal's lock (ADR-0027 rule 2); PyTorch is the platform's own (rule 6)."""

REQUIREMENTS_V2: dict[str, dict[str, str]] = {
    "builder": {
        "peft": "0.21.3",
        "safetensors": "0.8.0",
        "pyarrow": "18.1.0",
        "pillow": "11.1.0",
        "pydantic": "2.10.6",
    },
    "encoder_adapter": {
        "transformers": "5.23.0",
        "peft": "0.21.3",
        "accelerate": "1.16.0",
        "safetensors": "0.8.0",
        "huggingface-hub": "2.4.0",
        "pyarrow": "18.1.0",
    },
    "vision_adapter": {
        "transformers": "5.23.0",
        "peft": "0.21.3",
        "accelerate": "1.16.0",
        "safetensors": "0.8.0",
        "huggingface-hub": "2.4.0",
        "pyarrow": "18.1.0",
        "pillow": "11.1.0",
    },
    "seq2seq_adapter": {
        "transformers": "5.23.0",
        "peft": "0.21.3",
        "accelerate": "1.16.0",
        "safetensors": "0.8.0",
        "huggingface-hub": "2.4.0",
        "sentencepiece": "0.2.3",
        "pyarrow": "18.1.0",
    },
    "qlora": {
        "transformers": "5.23.0",
        "peft": "0.21.3",
        "bitsandbytes": "0.50.2",
        "accelerate": "1.16.0",
        "safetensors": "0.8.0",
        "huggingface-hub": "2.4.0",
        "pyarrow": "18.1.0",
    },
    "image_lora": {
        **REQUIREMENTS,
        "pyarrow": "18.1.0",
        "pillow": "11.1.0",
    },
}

MODULES = ("encode", "lora_state", "lora_train", "lora_checkpoint", "lora_plan")
"""``stratal.image``'s self-contained modules, copied unchanged into ``stratal_lora/`` (rule 4)."""
VALIDATION_ROWS = 64
SIZE = 512
JPEG_QUALITY = 92


class BundleRequest(BaseModel):
    """``POST /bundles``: supports both M14 format-1 image LoRA requests and M21 format-2
    multi-family ``train``/``eval``/``infer`` bundles (ADR-0027, ADR-0035)."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(
        description="A dataset version (usually a split), e.g. ds_7d02e9b14c3a."
    )
    kind: BundleKind = Field(
        default="train", description="What the remote run does: train, eval, or infer."
    )
    family: BundleFamily | None = Field(
        default=None,
        description="Model family. Omit for legacy M14 image_lora train requests.",
    )
    target_profile: str = Field(
        default="t4_16gb",
        description="Target remote GPU profile ID (t4_16gb, p100_16gb, l4_24gb, a100_40gb).",
    )
    lora: LoraConfig = Field(default_factory=LoraConfig)
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Family-specific settings for format-2 train, eval, or infer.",
    )
    model_version_id: str | None = Field(
        default=None,
        description="Target model version for eval/infer, or parent model to continue for train.",
    )
    data_pack_id: str | None = Field(
        default=None,
        description="Optional pre-exported Data Pack ID (DATA-1.6) to reuse instead of inlining.",
    )
    weights_pack_id: str | None = Field(
        default=None,
        description="Optional pre-exported Weights Pack ID (DATA-1.6) for >500 MB / local bases.",
    )
    base: str | None = Field(
        default=None,
        description="Optional pretrained base name (also accepted in config['base']).",
    )


class RemoteEstimateRequest(BaseModel):
    """``POST /bundles/estimate``: pre-export remote GPU VRAM check (RUN-1.14.AC2)."""

    model_config = ConfigDict(extra="forbid")

    family: BundleFamily
    kind: BundleKind = "train"
    target_profile: str = "t4_16gb"
    config: dict[str, Any] = Field(default_factory=dict)
    model_version_id: str | None = None
    base: str | None = None
    dataset_version: str | None = None


class BundleStageConfig(BaseModel):
    """What the format-1 ``bundle`` stage runs (M14 image LoRA)."""

    model_config = ConfigDict(extra="forbid")

    remote_run_id: str
    split_version_id: str
    lora: dict[str, object]
    """``LoraConfig`` dumped, ``seed`` set."""


class BundleV2StageConfig(BaseModel):
    """What the format-2 ``bundle_v2`` stage runs (ADR-0035)."""

    model_config = ConfigDict(extra="forbid")

    remote_run_id: str
    kind: BundleKind
    family: BundleFamily
    target_profile: str = "t4_16gb"
    split_version_id: str
    config: dict[str, Any]
    seed: int
    model_version_id: str | None = None
    data_pack_id: str | None = None
    weights_pack_id: str | None = None
    base_name: str | None = None
