"""TRANS-1.2: a seq2seq run's settings and arithmetic (ADR-0028 rules 17 to 19)."""

import pytest
from pydantic import ValidationError

from stratal.translate.seq2seq_config import (
    FAMILIES,
    Seq2SeqConfig,
    family_of,
    lr_at,
    steps_for,
)


def test_TRANS_1_2_the_settings_and_their_bounds() -> None:
    config = Seq2SeqConfig()
    assert (config.method, config.rank, config.alpha, config.dropout) == ("lora", 16, 16, 0.0)
    assert (config.learning_rate, config.warmup_steps, config.batch_size) == (5e-4, 100, 16)
    assert (config.max_tokens, config.epochs, config.validate_every_steps) == (128, 1, 500)
    assert config.checkpoint_every_steps == 1000 and config.seed is None
    with pytest.raises(ValidationError):
        Seq2SeqConfig(batch_size=32)  # S-17: 32 at 128 tokens spills past 6 GB
    with pytest.raises(ValidationError):
        Seq2SeqConfig(epochs=11)  # a LoRA's most; from scratch may have 50 (EVAL-1.4)
    schema = Seq2SeqConfig.model_json_schema()
    assert schema["properties"]["batch_size"]["maximum"] == 16


def test_TRANS_1_2_steps_and_the_warm_up() -> None:
    assert steps_for(49_170, 16, 1) == 3_073 and steps_for(49_170, 16, 2) == 6_146
    assert lr_at(0, learning_rate=5e-4, warmup_steps=100) == pytest.approx(5e-6)
    assert lr_at(99, learning_rate=5e-4, warmup_steps=100) == pytest.approx(5e-4)
    assert lr_at(5_000, learning_rate=5e-4, warmup_steps=100) == pytest.approx(5e-4)
    assert lr_at(0, learning_rate=1e-3, warmup_steps=0) == 1e-3


def test_TRANS_1_2_the_family_table() -> None:
    marian = FAMILIES["marian"]
    assert marian.target_modules == ("q_proj", "k_proj", "v_proj", "out_proj")
    assert family_of("translator") is marian and family_of("image_gen") is None
