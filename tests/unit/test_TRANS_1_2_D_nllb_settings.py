"""TRANS-1.2, ADR-0028 Addendum D: NLLB-200 as a LoRA base (D1-D3), and the seq2seq model
from scratch continued from its own weights (D7, RUN-1.10.AC4), as far as needs no card."""

import pytest
from pydantic import ValidationError

from stratal.train.adapter_parent import LOCKED, SHAPES, Parent, ParentRefused, lock
from stratal.translate.seq2seq_config import (
    FAMILIES,
    Seq2SeqConfig,
    family_of,
    lora_parameters,
    lora_vram_mb,
)

NLLB_SIZE = {"width": 1024, "feed_forward": 4096, "encoder_layers": 12, "decoder_layers": 12}


def test_TRANS_1_2_D1_nllb_is_a_family_chosen_by_name() -> None:
    nllb = FAMILIES["nllb"]
    assert (nllb.base, nllb.weights, nllb.max_batch) == ("nllb-200-distilled-600m", "bf16", 4)
    assert nllb.groups == FAMILIES["marian"].groups  # the same layer names (M2M-100)
    assert family_of("translator") is FAMILIES["marian"]  # a direction still picks MarianMT


def test_TRANS_1_2_D3_nllb_defaults_and_its_batch_limit() -> None:
    c = Seq2SeqConfig(family="nllb")
    assert (c.batch_size, c.rank, c.target_modules) == (4, 16, ["self_attn", "cross_attn"])
    assert Seq2SeqConfig(family="nllb", batch_size=2).batch_size == 2
    with pytest.raises(ValidationError, match="at most 4"):
        Seq2SeqConfig(family="nllb", batch_size=8)
    assert Seq2SeqConfig().batch_size == 16  # MarianMT's default is unchanged
    with pytest.raises(ValidationError, match="tokenizer"):
        Seq2SeqConfig(method="scratch", family="nllb")


def test_TRANS_1_2_D3_nllb_estimate() -> None:
    trainable = lora_parameters(["self_attn", "cross_attn"], rank=16, **NLLB_SIZE)
    assert trainable == FAMILIES["nllb"].default_trainable == 4_718_592
    assert lora_vram_mb(trainable, "nllb") == 4490.0  # job_0336: 4,401 reserved + 90 context
    more = lora_parameters(["self_attn", "cross_attn", "feed_forward"], rank=64, **NLLB_SIZE)
    assert lora_vram_mb(more, "nllb") > lora_vram_mb(trainable, "nllb")
    assert lora_vram_mb(1_179_648) == 3260.0  # MarianMT's C9 figure stands


def test_RUN_1_10_AC4_D7_scratch_continues_with_its_structure_locked() -> None:
    assert SHAPES["seq2seq-scratch"] == "scratch"
    assert set(LOCKED["scratch"]) == {"layers", "width", "heads"}
    defaults = Seq2SeqConfig(method="scratch").model_dump(mode="json")
    parent = Parent(
        "mv_bbbbbbbbbbbb",
        "ml_s",
        "opus-mt-en-hi@43211ff",
        {"layers": 3, "width": 256, "heads": 4},
        "x",
        None,
        4.5,
    )
    got = lock("scratch", {**defaults, "epochs": 2}, {"epochs", "method"}, parent, defaults)
    assert (got["layers"], got["width"], got["heads"], got["epochs"]) == (3, 256, 4, 2)
    with pytest.raises(ParentRefused) as refused:
        lock("scratch", {**defaults, "layers": 6}, {"layers"}, parent, defaults)
    assert refused.value.problem.field == "layers"
    assert Seq2SeqConfig(method="scratch", init_from="mv_bbbbbbbbbbbb").init_from
