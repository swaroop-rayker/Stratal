"""IMG-1.4, S-16 (2026-12-09): a bundle's ``run.py`` names a platform package that breaks the
pinned ones before anything is downloaded, instead of a traceback from inside PEFT.

Colab ships torchao 0.10.0; PEFT 0.21.3 raises on an installed torchao older than 0.16 as
soon as a LoRA layer is made. ``run.py`` imports only the standard library at its top, so it
is loaded here from its file, as a remote session runs it.
"""

import importlib.util
from importlib import metadata
from pathlib import Path
from types import ModuleType

import pytest

import stratal.bundles

RUN_PY = Path(stratal.bundles.__file__).parent / "files" / "run.py"


def _run_py() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bundle_run", RUN_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _installed(version: str | None):
    def lookup(name: str) -> str:
        assert name == "torchao"
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    return lookup


@pytest.mark.parametrize("version", [None, "0.16.0", "0.17.0+cu128", "1.0.0"])
def test_IMG_1_4_run_py_accepts_no_torchao_or_a_new_one(version: str | None) -> None:
    _run_py().check_packages(_installed(version))


@pytest.mark.parametrize("version", ["0.10.0", "0.15.2", "0.9.0+cu126"])
def test_IMG_1_4_run_py_stops_on_an_old_torchao_with_the_fix(
    version: str, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run_py()
    with pytest.raises(SystemExit) as stopped:
        run.check_packages(_installed(version))
    assert stopped.value.code == 2
    said = capsys.readouterr().out
    assert said.startswith("STOPPED:") and f"torchao {version}" in said
    assert "pip uninstall -y torchao" in said


def test_IMG_1_4_run_py_reads_leading_version_numbers() -> None:
    read = _run_py()._leading_version
    assert read("0.10.0") == (0, 10, 0)
    assert read("0.17.0+cu128") == (0, 17, 0)
    assert read("0.16.0.dev1") == (0, 16, 0)
    assert read("") == ()
