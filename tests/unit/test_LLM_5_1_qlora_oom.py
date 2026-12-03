"""LLM-5.1 and RUN-1.5 (ADR-0014 Addendum B rule 9): out of memory in QLoRA fails cleanly
and suggests a smaller token budget; the run never lowers it itself.

👤 ``qlora_oom_error`` is the owner's; strict expected failures until it is written.
"""

import pytest

from stratal.core.errors import GpuOom
from stratal.train.qlora_state import qlora_oom_error

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0014 B")


@OWNER
def test_LLM_5_1_oom_suggests_half_the_budget() -> None:
    error = qlora_oom_error(token_budget=512, max_tokens=512, peak_mb=5100, cap_mb=5220)
    assert isinstance(error, GpuOom)
    assert "reduce token_budget from 512 → 256" in error.detail
    assert error.suggested_action is not None
    assert "token_budget" in error.suggested_action and "256" in error.suggested_action
    assert "max_tokens" in error.suggested_action


@OWNER
def test_LLM_5_1_oom_leaves_max_tokens_alone_when_it_fits() -> None:
    error = qlora_oom_error(token_budget=1024, max_tokens=256, peak_mb=5100, cap_mb=5220)
    assert "reduce token_budget from 1024 → 512" in error.detail
    assert error.suggested_action is not None
    assert "max_tokens" not in error.suggested_action


@OWNER
def test_LLM_5_1_oom_without_a_smaller_budget() -> None:
    error = qlora_oom_error(token_budget=100, max_tokens=100, peak_mb=5100, cap_mb=5220)
    assert "→" not in error.detail
    assert error.suggested_action is not None


@OWNER
def test_LLM_5_1_oom_names_peak_and_cap_in_gb() -> None:
    error = qlora_oom_error(token_budget=512, max_tokens=512, peak_mb=5100, cap_mb=5220)
    assert "5.0 GB" in error.detail and "5.1 GB" in error.detail
