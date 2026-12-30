"""Guard test for E-045: ``bus`` clears stale manifests between tests while keeping ``models/``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from stratal.core.bus import Bus
from stratal.core.settings import get_settings

pytestmark = [pytest.mark.integration]


def _conftest_module() -> Any:
    target = str(Path(__file__).with_name("conftest.py").resolve())
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if mod_file and str(Path(mod_file).resolve()) == target:
            return mod
    raise AssertionError(f"integration conftest module not loaded from {target}")


def test_E045_bus_clears_stale_manifests_and_preserves_models(bus: Bus) -> None:
    del bus
    data_dir = get_settings().data_dir
    stale_manifest = data_dir / "manifests" / "ds_stale_e045.parquet"
    stale_manifest.parent.mkdir(parents=True, exist_ok=True)
    stale_manifest.write_bytes(b"stale")
    stale_manifest.chmod(0o444)

    pretrained = data_dir / "models" / "sentinel" / "stamp.json"
    pretrained.parent.mkdir(parents=True, exist_ok=True)
    pretrained.write_text("{}", encoding="utf-8")

    conftest = _conftest_module()
    conftest._clean_per_test_data_dir()
    assert not stale_manifest.exists()
    assert pretrained.is_file()
    pretrained.unlink()
