"""LLM-5.1, ADR-0014 Addendum C (Q1–Q6): QLoRA's settings set by the user, each defaulting to
the run before the addendum, and the estimate that /jobs/validate shows."""

import pytest
from pydantic import ValidationError

from stratal.train.config import QLORA_TARGETS, QloraConfig, qlora_estimate_mb


def test_LLM_5_1_Q1_defaults_are_the_run_before_addendum_c() -> None:
    c = QloraConfig()
    assert (c.quant_type, c.double_quant, c.compute_dtype) == ("nf4", True, "bf16")
    assert c.target_modules == list(QLORA_TARGETS) and c.weight_decay == 0.0
    assert (c.schedule, c.init_from) == ("cosine", None)
    assert QloraConfig(schedule="linear").schedule == "linear"


def test_LLM_5_1_Q1_settings_refused() -> None:
    cases: list[dict[str, object]] = [
        {"quant_type": "int8"},
        {"compute_dtype": "fp32"},
        {"target_modules": []},
        {"target_modules": ["q_proj", "q_proj"]},
        {"target_modules": ["lm_head"]},
        {"weight_decay": 0.5},
    ]
    for bad in cases:
        with pytest.raises(ValidationError):
            QloraConfig.model_validate(bad)


def test_LLM_5_1_Q6_estimate_meets_s12_and_moves_with_the_settings() -> None:
    measured = 4610  # S-12: rank 8, every target, 512 tokens a step, NFR-1 counting
    default = qlora_estimate_mb(QloraConfig())
    assert measured <= default <= measured * 1.1
    assert qlora_estimate_mb(QloraConfig(token_budget=256, max_tokens=256)) < default
    assert qlora_estimate_mb(QloraConfig(double_quant=False)) > default
    assert qlora_estimate_mb(QloraConfig(rank=64)) > default
    fewer = qlora_estimate_mb(QloraConfig(target_modules=["q_proj", "v_proj"]))
    assert fewer < default
