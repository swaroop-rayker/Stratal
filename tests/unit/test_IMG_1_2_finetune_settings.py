"""IMG-1.2, ADR-0026 Addendum A1 and A5: the image LoRA's settings set by the user, each
defaulting to the run before the addendum, and the trainable count the estimate shows."""

import pytest
from pydantic import ValidationError

from stratal.image.lora_estimate import PARAMS_PER_RANK_BY_GROUP
from stratal.image.lora_plan import lr_factor
from stratal.image.lora_state import TARGETS, modules_for
from stratal.train.config import LoraConfig


def test_IMG_1_2_A1_defaults_are_the_run_before_addendum_a() -> None:
    c = LoraConfig()
    assert (c.rank, c.alpha, c.target_modules, c.schedule, c.init_from) == (
        8, 8, ["attention"], "constant", None,
    )  # fmt: skip
    assert modules_for(c.target_modules) == TARGETS


def test_IMG_1_2_A1_groups_and_their_modules() -> None:
    assert modules_for(["attention", "feed_forward", "resnet_convs"]) == (
        *TARGETS, "ff.net.0.proj", "ff.net.2", "conv1", "conv2",
    )  # fmt: skip


def test_IMG_1_2_A1_settings_refused() -> None:
    cases: list[dict[str, object]] = [
        {"rank": 0},
        {"rank": 65},
        {"alpha": 257},
        {"target_modules": []},
        {"target_modules": ["attention", "attention"]},
        {"target_modules": ["text_encoder"]},
        {"schedule": "step"},
    ]
    for bad in cases:
        with pytest.raises(ValidationError):
            LoraConfig.model_validate(bad)


def test_IMG_1_2_A5_trainable_counts_per_group() -> None:
    """Counted by PEFT on SD 1.5's UNet config; attention also measured on job_0235."""
    assert PARAMS_PER_RANK_BY_GROUP["attention"] * 8 == 1_594_368
    assert PARAMS_PER_RANK_BY_GROUP["feed_forward"] == 174_720
    assert PARAMS_PER_RANK_BY_GROUP["resnet_convs"] == 489_600


def test_IMG_1_2_A1_linear_schedule() -> None:
    assert lr_factor(0, total=100, warmup=10, schedule="linear") == pytest.approx(0.1)
    assert lr_factor(55, total=100, warmup=10, schedule="linear") == pytest.approx(0.5)
    assert lr_factor(100, total=100, warmup=10, schedule="linear") == pytest.approx(0.0)
    assert lr_factor(55, total=100, warmup=10, schedule="constant") == 1.0
