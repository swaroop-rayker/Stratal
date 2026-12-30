"""Unit tests for RUN-1.12 AdapterConfig, widened QloraConfig, and Seq2SeqConfig."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from stratal.train.config import AdapterConfig, QloraConfig, TrainRequest
from stratal.translate.seq2seq_config import FAMILIES, Seq2SeqConfig


def test_RUN_1_12_adapter_config_defaults_and_validation() -> None:
    cfg = AdapterConfig(base="distilbert-base-uncased")
    assert cfg.rank == 8
    assert cfg.alpha == 16
    assert cfg.precision == "bf16"
    assert cfg.target_modules is None
    assert cfg.text_column is None

    req = TrainRequest(kind="train", dataset_version="ds_000000000001", adapter=cfg)
    assert req.adapter is not None and req.adapter.base == "distilbert-base-uncased"

    with pytest.raises(ValidationError):
        AdapterConfig(base="distilbert-base-uncased", target_modules=["q_lin", "q_lin"])

    with pytest.raises(ValidationError):
        TrainRequest(
            kind="train",
            dataset_version="ds_000000000001",
            adapter=cfg,
            qlora=QloraConfig(),
        )


def test_RUN_1_12_qlora_widened_for_external_llm_base() -> None:
    ext = QloraConfig(
        base="phi-3-mini-local",
        target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    )
    assert ext.base == "phi-3-mini-local"
    assert "qkv_proj" in ext.target_modules

    with pytest.raises(ValidationError):
        QloraConfig(target_modules=["lm_head"])  # type: ignore[list-item]


def test_RUN_1_12_seq2seq_supports_t5_and_bart_families() -> None:
    assert "t5" in FAMILIES and FAMILIES["t5"].role == "seq2seq_base"
    assert "bart" in FAMILIES and FAMILIES["bart"].role == "seq2seq_base"
    cfg = Seq2SeqConfig(family="t5", base="flan-t5-small", batch_size=8)
    assert cfg.family == "t5" and cfg.base == "flan-t5-small"
    with pytest.raises(ValidationError):
        Seq2SeqConfig(family="t5", batch_size=16)
