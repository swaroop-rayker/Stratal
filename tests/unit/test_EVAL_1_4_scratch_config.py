"""EVAL-1.4: a scratch run's settings and arithmetic (ADR-0028 rules 25 and 29)."""

import pytest
from pydantic import ValidationError

from stratal.translate.seq2seq_config import Seq2SeqConfig, lineage_spec, lr_at, scratch_size


def test_EVAL_1_4_scratch_has_its_own_defaults() -> None:
    config = Seq2SeqConfig(method="scratch")
    assert (config.layers, config.width, config.heads) == (4, 256, 4)
    assert (config.learning_rate, config.warmup_steps, config.epochs) == (7e-4, 400, 5)
    assert (config.dropout, config.label_smoothing, config.batch_size) == (0.1, 0.1, 16)
    chosen = Seq2SeqConfig(method="scratch", epochs=20, dropout=0.0)
    assert (chosen.epochs, chosen.dropout, chosen.learning_rate) == (20, 0.0, 7e-4)
    again = Seq2SeqConfig.model_validate(chosen.model_dump())
    assert again == chosen, "a stored run's settings load back unchanged (NFR-4)"


def test_EVAL_1_4_heads_must_divide_the_width() -> None:
    with pytest.raises(ValidationError) as caught:
        Seq2SeqConfig(method="scratch", heads=3)
    assert caught.value.errors()[0]["loc"] == ("heads",)


def test_EVAL_1_4_the_parameter_count() -> None:
    size = scratch_size(61_950, 4, 256)  # opus-mt-en-hi's vocabulary
    assert size.parameters == 23_364_096 and size.embedding == 15_859_200


def test_EVAL_1_4_warm_up_then_a_cosine_to_zero() -> None:
    def rate(step: int) -> float:
        return lr_at(step, learning_rate=7e-4, warmup_steps=400, cosine_total=15_365)

    assert rate(0) == pytest.approx(7e-4 / 400) and rate(400) == pytest.approx(7e-4)
    assert rate((400 + 15_365) // 2) == pytest.approx(3.5e-4, rel=1e-3)
    assert rate(15_365) == pytest.approx(0.0, abs=1e-12)


def test_EVAL_1_4_scratch_is_a_lineage_of_its_own() -> None:
    scratch, lora = (
        lineage_spec(m, "marian", "opus-mt-en-hi", "43211ff", "en", "hi")
        for m in ("scratch", "lora")
    )
    assert scratch["tokenizer"] == "opus-mt-en-hi" and "base" not in scratch
    assert scratch != lora
