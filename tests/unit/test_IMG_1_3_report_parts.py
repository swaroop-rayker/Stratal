"""IMG-1.3 (ADR-0026 rules 23 and 24): the report's settings and its cosine score."""

import pytest
from pydantic import ValidationError

from stratal.eval.img_compare_config import ImgCompareConfig
from stratal.eval.img_compare_stage import cosine


def test_IMG_1_3_the_defaults_are_k7s() -> None:
    config = ImgCompareConfig(adapter_version_id="mv_000000000000")
    assert (config.prompts, config.seeds, config.steps, config.guidance, config.size) == (
        100,
        2,
        25,
        7.5,
        512,
    )


@pytest.mark.parametrize("fields", [{"prompts": 101}, {"prompts": 0}, {"seeds": 5}, {"size": 768}])
def test_IMG_1_3_settings_outside_the_limits_are_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ImgCompareConfig.model_validate({"adapter_version_id": "mv_000000000000", **fields})


def test_IMG_1_3_cosine_is_the_normalised_dot_product() -> None:
    assert cosine([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 3.0]) == pytest.approx(0.0)
    assert cosine([1.0, 1.0], [1.0, 0.0]) == pytest.approx(2**-0.5)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
