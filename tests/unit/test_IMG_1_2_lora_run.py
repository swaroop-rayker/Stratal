"""IMG-1.2 (ADR-0026 rules 9 to 13): the request for an image LoRA, and the arithmetic of a
run: where its chunks end, its learning rate, and its cache key."""

import math

import pytest
from pydantic import ValidationError

from stratal.image.encode_stage import cache_key
from stratal.image.lora_plan import lr_factor, next_boundary
from stratal.train.config import LoraConfig, LoraStageConfig, TrainRequest


def test_IMG_1_2_defaults_are_k5s() -> None:
    config = LoraConfig()
    assert (config.base, config.rank, config.alpha, config.size, config.batch_size) == (
        "sd-1.5", 8, 8, 512, 1,
    )  # fmt: skip
    assert (config.learning_rate, config.schedule, config.seed) == (1e-4, "constant", None)


@pytest.mark.parametrize(
    "fields",
    [{"rank": 32}, {"size": 384}, {"batch_size": 8}, {"validate_every_steps": 10}, {"base": "x"}],
    ids=["rank", "size", "batch", "validate", "base"],
)
def test_IMG_1_2_settings_outside_the_limits_are_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        LoraConfig.model_validate(fields)


def test_IMG_1_2_a_train_request_takes_exactly_one_kind() -> None:
    request = TrainRequest.model_validate(
        {"kind": "train", "dataset_version": "ds_000000000000", "lora": {}}
    )
    assert request.lora is not None
    with pytest.raises(ValidationError):
        TrainRequest.model_validate(
            {"kind": "train", "dataset_version": "ds_000000000000", "lora": {}, "qlora": {}}
        )


def test_IMG_1_2_the_stage_config_needs_a_seed_and_the_split() -> None:
    with pytest.raises(ValidationError):
        LoraStageConfig.model_validate({"split_version_id": "ds_000000000000"})
    stage = LoraStageConfig.model_validate({"seed": 3, "split_version_id": "ds_000000000000"})
    assert stage.seed == 3


@pytest.mark.parametrize(
    ("step", "total", "accumulate", "every", "end"),
    [
        (0, 1000, 1, [250, 500, 500], 250),
        (250, 1000, 1, [250, 500, 500], 500),
        (900, 1000, 1, [250, 500, 500], 1000),
        (0, 1000, 4, [250, 0, 500], 252),  # moved up to an update boundary
        (0, 6, 2, [250, 0, 4], 4),
        (4, 6, 2, [250, 0, 4], 6),
    ],
)
def test_IMG_1_2_chunks_end_at_the_next_boundary(
    step: int, total: int, accumulate: int, every: list[int], end: int
) -> None:
    assert next_boundary(step, total, accumulate, every) == end


def test_IMG_1_2_the_learning_rate_warms_up_then_holds_or_anneals() -> None:
    assert [lr_factor(u, total=10, warmup=4, schedule="constant") for u in range(6)] == [
        0.25, 0.5, 0.75, 1.0, 1.0, 1.0,
    ]  # fmt: skip
    assert lr_factor(0, total=10, warmup=0, schedule="cosine") == pytest.approx(1.0)
    assert lr_factor(5, total=10, warmup=0, schedule="cosine") == pytest.approx(
        0.5 * (1 + math.cos(math.pi / 2))
    )
    assert lr_factor(10, total=10, warmup=0, schedule="cosine") == pytest.approx(0.0)


def test_IMG_1_2_the_cache_key_follows_split_base_and_size() -> None:
    key = cache_key("ds_0000000000aa", "sd-1.5", "451f", 512)
    assert key == cache_key("ds_0000000000aa", "sd-1.5", "451f", 512) and len(key) == 24
    assert key != cache_key("ds_0000000000bb", "sd-1.5", "451f", 512)
    assert key != cache_key("ds_0000000000aa", "sd-1.5", "beef", 512)
