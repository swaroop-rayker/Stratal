"""Supported pretrained transformer families for adapter fine-tuning and external onboarding.

Pure Python (no PyTorch import), so ``api``, ``dev``, and workers share one family table
(RUN-1.12, REG-1.6, ADR-0034 §1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FamilyGroup = Literal["decoder_llm", "seq2seq", "text_encoder", "vision_encoder", "gguf_llm"]
CatalogRole = Literal[
    "llm_base", "llm", "translator", "seq2seq_base", "encoder_base", "vision_base"
]


@dataclass(frozen=True)
class ModelFamily:
    """Metadata describing how Stratal adapts and serves a Hugging Face ``model_type``."""

    model_type: str
    display: str
    group: FamilyGroup
    role: CatalogRole
    default_method: Literal["lora", "qlora", "ollama"]
    default_targets: tuple[str, ...]
    modules_to_save: tuple[str, ...]
    tasks: tuple[str, ...]
    default_precision: Literal["bf16", "fp32", "4bit"]
    quantizable: bool = False
    default_batch_size: int = 16
    default_max_tokens: int = 128


_DECODER_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_PHI3_TARGETS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
_SEQ2SEQ_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")
_T5_TARGETS = ("q", "k", "v", "o")
_BERT_TARGETS = ("query", "key", "value")
_DISTILBERT_TARGETS = ("q_lin", "k_lin", "v_lin", "out_lin")
_DEBERTA_TARGETS = ("query_proj", "key_proj", "value_proj")
_MODERNBERT_TARGETS = ("Wqkv", "Wo")
_VIT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
_CONVNEXT_TARGETS = ("pwconv1", "pwconv2")

FAMILIES_BY_MODEL_TYPE: dict[str, ModelFamily] = {
    f.model_type: f
    for f in (
        # Decoder LLMs (QLoRA 4-bit)
        ModelFamily(
            "qwen2",
            "Qwen2",
            "decoder_llm",
            "llm_base",
            "qlora",
            _DECODER_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        ModelFamily(
            "qwen3",
            "Qwen3",
            "decoder_llm",
            "llm_base",
            "qlora",
            _DECODER_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        ModelFamily(
            "llama",
            "Llama",
            "decoder_llm",
            "llm_base",
            "qlora",
            _DECODER_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        ModelFamily(
            "mistral",
            "Mistral",
            "decoder_llm",
            "llm_base",
            "qlora",
            _DECODER_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        ModelFamily(
            "gemma",
            "Gemma",
            "decoder_llm",
            "llm_base",
            "qlora",
            _DECODER_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        ModelFamily(
            "gemma2",
            "Gemma 2",
            "decoder_llm",
            "llm_base",
            "qlora",
            _DECODER_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        ModelFamily(
            "phi3",
            "Phi-3",
            "decoder_llm",
            "llm_base",
            "qlora",
            _PHI3_TARGETS,
            (),
            ("instruction_pairs",),
            "4bit",
            quantizable=True,
            default_batch_size=1,
            default_max_tokens=512,
        ),
        # Seq2Seq (LoRA)
        ModelFamily(
            "marian",
            "MarianMT",
            "seq2seq",
            "translator",
            "lora",
            _SEQ2SEQ_TARGETS,
            (),
            ("parallel_text",),
            "fp32",
            default_batch_size=16,
            default_max_tokens=128,
        ),
        ModelFamily(
            "m2m_100",
            "NLLB-200 / M2M-100",
            "seq2seq",
            "translator",
            "lora",
            _SEQ2SEQ_TARGETS,
            (),
            ("parallel_text",),
            "bf16",
            default_batch_size=4,
            default_max_tokens=128,
        ),
        ModelFamily(
            "t5",
            "T5 / Flan-T5",
            "seq2seq",
            "seq2seq_base",
            "lora",
            _T5_TARGETS,
            (),
            ("parallel_text", "instruction_pairs"),
            "bf16",
            default_batch_size=8,
            default_max_tokens=128,
        ),
        ModelFamily(
            "bart",
            "BART",
            "seq2seq",
            "seq2seq_base",
            "lora",
            _SEQ2SEQ_TARGETS,
            (),
            ("parallel_text", "instruction_pairs"),
            "bf16",
            default_batch_size=8,
            default_max_tokens=128,
        ),
        # Text Encoders (LoRA + modules_to_save classification/regression head)
        ModelFamily(
            "bert",
            "BERT",
            "text_encoder",
            "encoder_base",
            "lora",
            _BERT_TARGETS,
            ("classifier",),
            ("labelled_text", "tabular"),
            "bf16",
            default_batch_size=16,
            default_max_tokens=128,
        ),
        ModelFamily(
            "roberta",
            "RoBERTa",
            "text_encoder",
            "encoder_base",
            "lora",
            _BERT_TARGETS,
            ("classifier",),
            ("labelled_text", "tabular"),
            "bf16",
            default_batch_size=16,
            default_max_tokens=128,
        ),
        ModelFamily(
            "distilbert",
            "DistilBERT",
            "text_encoder",
            "encoder_base",
            "lora",
            _DISTILBERT_TARGETS,
            ("pre_classifier", "classifier"),
            ("labelled_text", "tabular"),
            "bf16",
            default_batch_size=16,
            default_max_tokens=128,
        ),
        ModelFamily(
            "deberta-v2",
            "DeBERTa-v3",
            "text_encoder",
            "encoder_base",
            "lora",
            _DEBERTA_TARGETS,
            ("pooler", "classifier"),
            ("labelled_text", "tabular"),
            "bf16",
            default_batch_size=8,
            default_max_tokens=128,
        ),
        ModelFamily(
            "modernbert",
            "ModernBERT",
            "text_encoder",
            "encoder_base",
            "lora",
            _MODERNBERT_TARGETS,
            ("head", "classifier"),
            ("labelled_text", "tabular"),
            "bf16",
            default_batch_size=8,
            default_max_tokens=256,
        ),
        ModelFamily(
            "electra",
            "ELECTRA",
            "text_encoder",
            "encoder_base",
            "lora",
            _BERT_TARGETS,
            ("classifier",),
            ("labelled_text", "tabular"),
            "bf16",
            default_batch_size=16,
            default_max_tokens=128,
        ),
        # Vision Encoders (LoRA + modules_to_save classification/regression head)
        ModelFamily(
            "vit",
            "ViT",
            "vision_encoder",
            "vision_base",
            "lora",
            _VIT_TARGETS,
            ("classifier",),
            ("labelled_images",),
            "bf16",
            default_batch_size=16,
            default_max_tokens=197,
        ),
        ModelFamily(
            "deit",
            "DeiT",
            "vision_encoder",
            "vision_base",
            "lora",
            _VIT_TARGETS,
            ("classifier",),
            ("labelled_images",),
            "bf16",
            default_batch_size=16,
            default_max_tokens=198,
        ),
        ModelFamily(
            "swin",
            "Swin Transformer",
            "vision_encoder",
            "vision_base",
            "lora",
            _VIT_TARGETS,
            ("classifier",),
            ("labelled_images",),
            "bf16",
            default_batch_size=16,
            default_max_tokens=196,
        ),
        ModelFamily(
            "convnext",
            "ConvNeXt",
            "vision_encoder",
            "vision_base",
            "lora",
            _CONVNEXT_TARGETS,
            ("classifier",),
            ("labelled_images",),
            "bf16",
            default_batch_size=16,
            default_max_tokens=196,
        ),
        # Quantized GGUF LLM served via Ollama (local import)
        ModelFamily(
            "gguf",
            "GGUF LLM (Ollama)",
            "gguf_llm",
            "llm",
            "ollama",
            (),
            (),
            ("chat",),
            "4bit",
            quantizable=False,
            default_batch_size=1,
            default_max_tokens=4096,
        ),
    )
}


def family_for_model_type(model_type: str | None) -> ModelFamily | None:
    """Resolve a Hugging Face ``config.json`` ``model_type`` to its Stratal family."""
    if not model_type:
        return None
    key = model_type.strip().lower()
    if key == "deberta":
        key = "deberta-v2"
    return FAMILIES_BY_MODEL_TYPE.get(key)


def supported_model_types() -> tuple[str, ...]:
    """Every ``model_type`` supported for adapter fine-tuning or GGUF serving."""
    return tuple(sorted(FAMILIES_BY_MODEL_TYPE))


def families_for_role(role: str) -> tuple[ModelFamily, ...]:
    return tuple(f for f in FAMILIES_BY_MODEL_TYPE.values() if f.role == role)
