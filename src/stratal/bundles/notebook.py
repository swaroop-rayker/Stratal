"""A Colab notebook for one bundle (IMG-1.4.AC2, ADR-0027 Addendum A1).

Made on request, never stored: nbformat 4 written as plain JSON (no new dependency). Its
metadata asks Colab for a T4; its cells check the GPU, find the bundle's zip in *My Drive*
or ask for it, check the zip's SHA-256, unpack it, set aside Colab's old torchao (E-038) in
a cell of its own, install the pinned packages, run ``run.py`` (``--resume`` when a
checkpoint is there) and download ``<id>-output.zip``. The training is the bundle's own
``run.py``: nothing here trains.

The notebook holds the bundle's ID and hash only: no host path, setting, token or URL of
this laptop. :func:`notebook_problems` checks that with the bundle's own scan (rule 7).
"""

import json
from typing import Any

from stratal.bundles.allow import Problem, scan_text

MIN_TORCHAO = (0, 16)


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def _text(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def make_notebook(
    *, bundle_id: str, sha256: str, dataset: str | None, rank: int, drop_folder: str
) -> dict[str, Any]:
    """The notebook for one bundle, as nbformat 4 JSON."""
    about = f"{dataset}, " if dataset else ""
    cells = [
        _text(f"""
# Stratal image LoRA bundle `{bundle_id}`

{about}rank {rank}. **Runtime → Run all**: it checks the GPU, finds the bundle, trains for
about 10 minutes on a T4 and downloads `{bundle_id}-output.zip`. Save that file into
Stratal's drop folder (`{drop_folder}`); Stratal imports it within a minute.

Each step is its own cell: if one stops, fix what it says and run it and the ones after it.
Stable Diffusion 1.5 is under the CreativeML OpenRAIL-M licence; see `ATTRIBUTION.txt` in
the bundle.
"""),
        _code(f"""
# 1 · The GPU
import subprocess

BUNDLE = "{bundle_id}"
SHA256 = "{sha256}"
try:
    GPU = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
except (OSError, subprocess.CalledProcessError):
    raise SystemExit("No GPU. Runtime → Change runtime type → T4 GPU, then Run all.")
print("GPU:", GPU)
"""),
        _code("""
# 2 · The bundle: in My Drive (any folder), or picked from this computer
import hashlib
import pathlib


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


ZIP = None
MY_DRIVE = pathlib.Path("/content/drive/MyDrive")
if not MY_DRIVE.is_dir():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as error:
        print("Drive is not mounted:", error)
if MY_DRIVE.is_dir():
    for candidate in sorted(MY_DRIVE.rglob(BUNDLE + "*.zip")):
        if "-output" not in candidate.name and sha256(candidate) == SHA256:
            ZIP = candidate
            break
if ZIP is None:
    from google.colab import files
    print("Not found in My Drive: choose " + BUNDLE + ".zip from this computer.")
    picked = files.upload()
    if not picked:
        raise SystemExit("No file was chosen. Run this cell again.")
    ZIP = pathlib.Path("/content") / next(iter(picked))
    if sha256(ZIP) != SHA256:
        raise SystemExit("This is not bundle " + BUNDLE + ": its SHA-256 differs.")
print("Bundle:", ZIP)
"""),
        _code("""
# 3 · Unpack (kept on a re-run, so its checkpoints survive)
import zipfile

WORK = pathlib.Path("/content/bundle")
if not (WORK / "run.py").is_file():
    WORK.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(ZIP).extractall(WORK)
print("Unpacked in", WORK)
"""),
        _code(f"""
# 4 · Colab ships an old torchao, which the pinned PEFT refuses (this run does not use it)
from importlib import metadata

try:
    TORCHAO = metadata.version("torchao")
except metadata.PackageNotFoundError:
    TORCHAO = None


def leading(version):
    parts = []
    for piece in version.split("+")[0].split("."):
        digits = "".join(c for c in piece if c.isdigit()) if piece[:1].isdigit() else ""
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


if TORCHAO and leading(TORCHAO) < {MIN_TORCHAO!r}:
    print("Removing torchao", TORCHAO)
    get_ipython().system("pip uninstall -y -q torchao")
else:
    print("torchao:", TORCHAO or "not installed", "(nothing to do)")
"""),
        _code("""
# 5 · The pinned packages (PyTorch is Colab's own)
!pip install -q -r /content/bundle/requirements.txt
"""),
        _code("""
# 6 · Train (about 10 minutes on a T4; continues from a checkpoint when there is one)
RESUME = "--resume" if any((WORK / "work" / "checkpoints").glob("*")) else ""
!cd /content/bundle && python run.py {RESUME}
"""),
        _code(f"""
# 7 · The result
import shutil

DROP_FOLDER = {drop_folder!r}
OUTPUT = WORK / "output.zip"
if not OUTPUT.is_file():
    raise SystemExit("run.py did not finish: read its last lines above, then run cell 6 again.")
NAMED = pathlib.Path("/content") / (BUNDLE + "-output.zip")
shutil.copy(OUTPUT, NAMED)
from google.colab import files
files.download(str(NAMED))
print("Save", NAMED.name, "into Stratal's drop folder:", DROP_FOLDER)
"""),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": f"{bundle_id}-colab.ipynb", "gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def render(notebook: dict[str, Any]) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def notebook_problems(text: str, extra: list[str]) -> list[Problem]:
    """Rule 7's scan on the notebook: no host path, setting, certificate or connection."""
    return scan_text("colab.ipynb", text, extra)
