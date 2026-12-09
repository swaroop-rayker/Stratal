"""IMG-1.1 (ADR-0026 rule 2): what a generation request may ask for, and its defaults."""

import pytest
from pydantic import ValidationError

from stratal.image.config import (
    GenerateRequest,
    GenerateStageConfig,
    draw_seed,
    new_generation_id,
    vram_estimate_mb,
)


def test_IMG_1_1_defaults_are_k15s() -> None:
    request = GenerateRequest(prompt="a lighthouse at dusk")
    assert (request.images, request.steps, request.guidance, request.size) == (1, 25, 7.5, 512)
    assert request.seed is None and request.negative_prompt == ""


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": ""},
        {"prompt": "x" * 1001},
        {"prompt": "a", "images": 0},
        {"prompt": "a", "images": 5},
        {"prompt": "a", "steps": 9},
        {"prompt": "a", "steps": 51},
        {"prompt": "a", "guidance": 0.5},
        {"prompt": "a", "size": 768},
        {"prompt": "a", "seed": -1},
        {"prompt": "a", "seed": 2**31},
        {"prompt": "a", "scheduler": "ddim"},
    ],
    ids=[
        "empty", "long", "no-images", "five", "few-steps", "many-steps", "guidance", "size",
        "seed-low", "seed-high", "scheduler-not-a-field",
    ],
)  # fmt: skip
def test_IMG_1_1_requests_outside_the_limits_are_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest.model_validate(fields)


def test_IMG_1_1_the_stage_config_records_the_scheduler_and_base() -> None:
    config = GenerateStageConfig(
        generation_id="gen_0123456789ab",
        prompt="a",
        negative_prompt="",
        seed=7,
        images=1,
        steps=25,
        guidance=7.5,
        size=512,
    )
    assert (config.scheduler, config.base) == ("dpm_solver_pp", "sd-1.5")


def test_IMG_1_1_ids_seeds_and_the_vram_estimate() -> None:
    gen = new_generation_id()
    assert gen.startswith("gen_") and len(gen) == 16 and int(gen[4:], 16) >= 0
    assert all(0 <= draw_seed() < 2**31 for _ in range(100))
    assert vram_estimate_mb(1) == 3400 and vram_estimate_mb(4) == 4300  # S-14: 3,326 and 4,252
