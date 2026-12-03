"""REG-1.5: every allowed model can be listed. Each role on the allow-list has its entry in
every table the registry screen and the purge read by role (``USES``, ``STOPS``,
``ROLE_STAGES``), so a new role cannot break ``GET /pretrained-models`` with a missing key,
as ``llm_base`` did on 2026-12-03 (M13b)."""

from pathlib import Path
from typing import get_args

from stratal.pretrained.catalog import CATALOG, Role
from stratal.pretrained.status import ROLE_STAGES, STOPS, USES, state_of


def test_REG_1_5_every_role_has_its_uses_stops_and_stages() -> None:
    roles = set(get_args(Role))
    assert {model.role for model in CATALOG.values()} <= roles
    for table in (USES, STOPS, ROLE_STAGES):
        assert set(table) == roles


def test_REG_1_5_every_allowed_model_has_a_view(tmp_path: Path) -> None:
    views = [state_of(tmp_path, model).view(tmp_path) for model in CATALOG.values()]
    assert {v["name"] for v in views} == set(CATALOG)
    assert all(v["uses"] for v in views)
