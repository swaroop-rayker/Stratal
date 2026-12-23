"""TRANS-1.2, ADR-0028 Addendum C10 and C11: MarianMT's fine-tune settings, and the rules
for continuing an adapter (C3, RUN-1.10.AC4) that need no database."""

import pytest
from pydantic import ValidationError

from stratal.train.adapter_parent import Parent, ParentRefused, lock
from stratal.translate.seq2seq_config import (
    FAMILIES,
    SCRATCH_DEFAULTS,
    Seq2SeqConfig,
    lora_parameters,
    lr_at,
    modules_for,
)

PROJ = ("q_proj", "k_proj", "v_proj", "out_proj")
MARIAN_LINEAR = [
    *(f"model.encoder.layers.{i}.self_attn.{m}" for i in range(6) for m in PROJ),
    *(f"model.encoder.layers.{i}.{m}" for i in range(6) for m in ("fc1", "fc2")),
    *(
        f"model.decoder.layers.{i}.{a}.{m}"
        for i in range(6)
        for a in ("self_attn", "encoder_attn")
        for m in PROJ
    ),
    *(f"model.decoder.layers.{i}.{m}" for i in range(6) for m in ("fc1", "fc2")),
    "lm_head",
]


def _matched(targets: list[str]) -> set[str]:
    """PEFT's rule: a module is wrapped when its name is a target or ends with "." + one."""
    return {n for n in MARIAN_LINEAR if any(n == t or n.endswith("." + t) for t in targets)}


def test_TRANS_1_2_C10_defaults_are_the_run_before_addendum_c() -> None:
    c = Seq2SeqConfig()
    assert (c.target_modules, c.schedule, c.weight_decay, c.accumulate, c.grad_clip) == (
        ["self_attn", "cross_attn"], "constant", 0.0, 1, 1.0,
    )  # fmt: skip
    assert (c.label_smoothing, c.init_from, c.rank, c.alpha) == (0.0, None, 16, 16)
    scratch = Seq2SeqConfig(method="scratch")
    assert (scratch.label_smoothing, scratch.schedule, scratch.weight_decay) == (
        0.1,
        "cosine",
        0.01,
    )
    assert {"label_smoothing", "schedule", "weight_decay"} <= set(SCRATCH_DEFAULTS)


def test_TRANS_1_2_C11_default_groups_wrap_the_modules_wrapped_before() -> None:
    marian = FAMILIES["marian"]
    before = _matched(list(marian.target_modules))
    assert _matched(modules_for(marian, ["self_attn", "cross_attn"])) == before
    with_ff = _matched(modules_for(marian, ["self_attn", "cross_attn", "feed_forward"]))
    assert with_ff - before == {n for n in MARIAN_LINEAR if n.endswith(("fc1", "fc2"))}
    assert "lm_head" not in with_ff


def test_TRANS_1_2_C11_trainable_parameters_by_group() -> None:
    size = {"width": 512, "feed_forward": 2048, "encoder_layers": 6, "decoder_layers": 6}
    assert lora_parameters(["self_attn", "cross_attn"], rank=16, **size) == 1_179_648
    assert lora_parameters(["feed_forward"], rank=16, **size) == 983_040
    assert lora_parameters(["self_attn"], rank=64, **size) == 64 * 8 * 512 * 12


def test_TRANS_1_2_C10_settings_refused() -> None:
    cases: list[dict[str, object]] = [
        {"target_modules": []},
        {"target_modules": ["self_attn", "self_attn"]},
        {"target_modules": ["embeddings"]},
        {"rank": 65},
        {"accumulate": 0},
        {"weight_decay": 0.2},
        {"grad_clip": -1},
        {"method": "scratch", "init_from": "mv_0123456789ab"},
    ]
    for bad in cases:
        with pytest.raises(ValidationError):
            Seq2SeqConfig.model_validate(bad)


def test_TRANS_1_2_C10_schedules() -> None:
    def at(step: int, schedule: str) -> float:
        return lr_at(step, learning_rate=1e-3, warmup_steps=10, schedule=schedule, total=110)

    assert at(60, "constant") == pytest.approx(1e-3)
    assert at(60, "linear") == pytest.approx(5e-4)
    assert at(60, "cosine") == pytest.approx(5e-4)
    assert at(110, "linear") == pytest.approx(0.0)
    assert at(5, "linear") == pytest.approx(6e-4)


def _parent(config: dict[str, object]) -> Parent:
    return Parent("mv_aaaaaaaaaaaa", "ml_x", "opus-mt-en-hi@43211ff", config, "x", None, 3.99)


def test_RUN_1_10_AC4_locked_settings_come_from_the_adapter() -> None:
    defaults = Seq2SeqConfig().model_dump(mode="json")
    request = {**defaults, "rank": 16, "epochs": 2}
    got = lock("seq2seq", request, {"epochs"}, _parent({"rank": 32, "alpha": 32}), defaults)
    assert (got["rank"], got["alpha"], got["target_modules"], got["epochs"]) == (
        32, 32, ["self_attn", "cross_attn"], 2,
    )  # fmt: skip
    same = lock("seq2seq", {**request, "rank": 32}, {"rank"}, _parent({"rank": 32}), defaults)
    assert same["rank"] == 32
    with pytest.raises(ParentRefused) as refused:
        lock("seq2seq", {**request, "rank": 8}, {"rank"}, _parent({"rank": 32}), defaults)
    assert refused.value.problem.field == "rank" and "mv_aaaaaaaaaaaa" in str(refused.value)


def test_TRANS_1_2_C9_the_estimate_is_the_measured_peak() -> None:
    from stratal.translate.seq2seq_config import lora_vram_mb

    assert lora_vram_mb(1_179_648) == 3260.0  # job_0329: 3,169 reserved + 90 context
    assert lora_vram_mb(8_650_752) == pytest.approx(3169 + 90 + 334, abs=5)  # job_0330
    assert lora_vram_mb(500_000) == 3260.0


def test_TRANS_1_2_C7_every_target_default_is_in_the_schema() -> None:
    """SCR-09 reads the defaults from the schema (C7); a factory default would be missing."""
    from stratal.train.config import LoraConfig, QloraConfig

    for model, want in (
        (Seq2SeqConfig, ["self_attn", "cross_attn"]),
        (LoraConfig, ["attention"]),
        (
            QloraConfig,
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    ):
        assert model.model_json_schema()["properties"]["target_modules"]["default"] == want
        first, second = model(), model()
        assert first.target_modules is not second.target_modules
