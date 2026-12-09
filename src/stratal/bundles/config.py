"""The export job's request and stage config (IMG-1.4, ADR-0027 rules 1–3)."""

from pydantic import BaseModel, ConfigDict, Field

from stratal.train.config import LoraConfig

BUNDLE_FORMAT = 1
STAGE = "bundle"
REQUIREMENTS = {
    "diffusers": "0.43.0",
    "peft": "0.21.3",
    "bitsandbytes": "0.50.2",
    "accelerate": "1.16.0",
    "transformers": "5.23.0",
    "safetensors": "0.8.0",
    "huggingface-hub": "2.4.0",
}
"""Pinned to Stratal's lock (rule 2); PyTorch is the platform's own (rule 6)."""
MODULES = ("encode", "lora_state", "lora_train", "lora_checkpoint", "lora_plan")
"""``stratal.image``'s self-contained modules, copied unchanged into ``stratal_lora/`` (rule 4)."""
VALIDATION_ROWS = 64
SIZE = 512
JPEG_QUALITY = 92


class BundleRequest(BaseModel):
    """``POST /bundles``: a split of image-caption pairs and a LoRA's settings."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(
        description="A split of image-caption pairs, e.g. ds_7d02e9b14c3a."
    )
    lora: LoraConfig = Field(default_factory=LoraConfig)


class BundleStageConfig(BaseModel):
    """What the ``bundle`` stage runs: the remote run's ID, the split, and the LoRA's settings
    with the seed drawn."""

    model_config = ConfigDict(extra="forbid")

    remote_run_id: str
    split_version_id: str
    lora: dict[str, object]
    """``LoraConfig`` dumped, ``seed`` set."""
