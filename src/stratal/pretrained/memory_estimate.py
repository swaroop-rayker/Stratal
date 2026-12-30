"""Pure-Python family-aware VRAM & trainable-parameter estimator (RUN-1.12.AC2, REG-1.6).

Owner unit (ADR-0012, ADR-0034). Runs in ``api``, ``dev``, and workers without PyTorch.

Contract:
- ``ConfigDims.from_config_json(config, weights_bytes=...)`` extracts structural dimensions
  from any Hugging Face ``config.json`` across supported families (decoder LLMs, seq2seq,
  text encoders, vision encoders).
- ``estimate_adapter_memory(...)`` returns a :class:`MemoryEstimate` containing:
  - ``trainable_parameters``: exact or close estimate of LoRA + ``modules_to_save`` head params;
  - ``base_mb``: frozen base footprint on the GPU in MiB (4-bit for QLoRA, bf16/fp16/fp32 for LoRA);
  - ``activations_mb``: batch/sequence activation + logits peak estimate in MiB;
  - ``vram_mb``: total peak estimate in MiB (NFR-1 counting, including CUDA context);
  - ``fits_nfr1``: ``vram_mb <= cap_mb`` (default ``5100.0`` MiB, 0.85 of 6 GB card);
  - ``suggestions``: concrete smaller-setting recommendations (``batch_size``, ``max_tokens`` /
    ``token_budget``, ``rank``, ``grad_checkpointing``) whenever ``not fits_nfr1``.
- For ``qwen3-1.7b`` QLoRA at default settings, matches S-12's measured formula within ±50 MiB.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

NFR1_CAP_MB = 5100.0
CUDA_CONTEXT_MB = 90.0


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
        raise NotImplementedError("owner unit: ConfigDims.from_config_json")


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
    """Estimate peak GPU VRAM (MiB) and trainable parameters for a pretrained adapter run.

    When ``vram_mb > cap_mb``, ``fits_nfr1`` is ``False`` and ``suggestions`` must be non-empty,
    naming concrete smaller settings (e.g. lower ``batch_size``, lower ``max_tokens`` /
    ``token_budget``, lower ``rank``, or enable ``grad_checkpointing``).
    """
    raise NotImplementedError("owner unit: estimate_adapter_memory")
