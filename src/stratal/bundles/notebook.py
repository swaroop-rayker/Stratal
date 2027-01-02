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


def make_notebook_v2(
    *,
    bundle_id: str,
    sha256: str,
    kind: str,
    family: str,
    target_profile: str,
    dataset: str | None,
    packs: list[dict[str, str]],
    drop_folder: str,
    remote_folder: str,
    base_display: str | None = None,
    base_licence: str | None = None,
) -> dict[str, Any]:
    """Colab notebook v2 for format-2 bundles (train, eval, infer; ADR-0035 §7)."""
    gpu_type = {"t4_16gb": "T4", "l4_24gb": "L4", "a100_40gb": "A100", "p100_16gb": "T4"}.get(
        target_profile, "T4"
    )
    about = f"{dataset} · " if dataset else ""
    licence_note = (
        f"\nBase model: `{base_display}` ({base_licence}). See `ATTRIBUTION.txt` in the bundle."
        if base_display and base_licence
        else "\nSee `ATTRIBUTION.txt` in the bundle for dataset and model licence terms."
    )
    packs_json = json.dumps(packs)
    run_cmd_line = (
        'RESUME = "--resume" if any((WORK / "work" / "checkpoints").glob("*")) else ""\n'
        'CMD = f"python run.py {PACK_ARGS} {RESUME}".strip()'
        if kind == "train"
        else 'CMD = f"python run.py {PACK_ARGS}".strip()'
    )
    cells = [
        _text(f"""
# Stratal remote `{kind}` bundle `{bundle_id}` ({family})

{about}target profile `{target_profile}`. **Runtime → Run all**: verifies the GPU, locates and
SHA-256-verifies `{bundle_id}.zip` (and any referenced Data / Weights Packs) from Google Drive
or file upload, installs the pinned packages, runs Stratal's standalone `run.py`, and prepares
the result for import.

- **Small results (`<= 200 MB`):** downloaded automatically as `{bundle_id}-output.zip` — save
  into Stratal's drop folder (`{drop_folder}`) or upload on Models.
- **Large results (`> 200 MB`):** saved to Google Drive under `MyDrive/StratalRemote/{bundle_id}/`
  — copy that folder into `{remote_folder}\\{bundle_id}\\` and click **Import from folder** in
  Stratal (no browser upload cap).{licence_note}
"""),
        _code(f"""
# 1 · Check GPU
import subprocess

BUNDLE = "{bundle_id}"
SHA256 = "{sha256}"
PACKS = {packs_json}
try:
    GPU = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
except (OSError, subprocess.CalledProcessError):
    raise SystemExit(
        "No GPU detected. Runtime → Change runtime type → {gpu_type} GPU, then Run all."
    )
print("GPU:", GPU)
"""),
        _code("""
# 2 · Locate & SHA-256-verify the bundle and any Data / Weights Packs
import hashlib
import pathlib


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


MY_DRIVE = pathlib.Path("/content/drive/MyDrive")
if not MY_DRIVE.is_dir():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as error:
        print("Drive not mounted:", error)


def find_verified(prefix, expected_sha, label):
    if MY_DRIVE.is_dir():
        for candidate in sorted(MY_DRIVE.rglob(prefix + "*.zip")):
            if "-output" not in candidate.name and sha256(candidate) == expected_sha:
                return candidate
    from google.colab import files
    print(f"{label} ({prefix}.zip) not found in My Drive — choose it from this computer:")
    picked = files.upload()
    if not picked:
        raise SystemExit(f"No file chosen for {label}.")
    path = pathlib.Path("/content") / next(iter(picked))
    if sha256(path) != expected_sha:
        raise SystemExit(f"SHA-256 mismatch for {label} ({prefix}.zip).")
    return path


ZIP = find_verified(BUNDLE, SHA256, "bundle")
print("Bundle:", ZIP)
PACK_FLAGS = []
for p in PACKS:
    found_pack = find_verified(p["pack_id"], p["sha256"], f"{p['kind']} pack")
    flag = "--data-pack" if p["kind"] == "data" else "--weights-pack"
    PACK_FLAGS.extend([flag, str(found_pack)])
    print(f"{p['kind'].title()} pack:", found_pack)
PACK_ARGS = " ".join(PACK_FLAGS)
"""),
        _code("""
# 3 · Unpack bundle (kept across reconnects so work/checkpoints survives)
import zipfile

WORK = pathlib.Path("/content/bundle")
if not (WORK / "run.py").is_file():
    WORK.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(ZIP).extractall(WORK)
print("Unpacked in", WORK)
"""),
        _code(f"""
# 4 · Guard against Colab's older preinstalled torchao (E-038)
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
    print("Removing incompatible torchao", TORCHAO)
    get_ipython().system("pip uninstall -y -q torchao")
else:
    print("torchao:", TORCHAO or "not installed", "(ok)")
"""),
        _code("""
# 5 · Install pinned packages (PyTorch stays Colab's own >= 2.5)
!pip install -q -r /content/bundle/requirements.txt
"""),
        _code(f"""
# 6 · Run Stratal's standalone {kind} script
{run_cmd_line}
print("Running:", CMD)
!cd /content/bundle && {{CMD}}
"""),
        _code(f"""
# 7 · Collect result (small zip -> browser download; large folder -> Google Drive)
import shutil

DROP_FOLDER = {drop_folder!r}
REMOTE_FOLDER = {remote_folder!r}
OUTPUT_ZIP = WORK / "output.zip"
OUTPUT_DIR = WORK / "output"
if not (OUTPUT_DIR / "result.json").is_file():
    raise SystemExit("run.py did not finish: check the output above and re-run cell 6.")
if OUTPUT_ZIP.is_file():
    NAMED = pathlib.Path("/content") / (BUNDLE + "-output.zip")
    shutil.copy(OUTPUT_ZIP, NAMED)
    from google.colab import files
    files.download(str(NAMED))
    print("Saved", NAMED.name, "— move into Stratal drop folder:", DROP_FOLDER)
else:
    if MY_DRIVE.is_dir():
        DEST = MY_DRIVE / "StratalRemote" / BUNDLE
        if DEST.exists():
            shutil.rmtree(DEST)
        shutil.copytree(OUTPUT_DIR, DEST)
        print("Large result copied to Google Drive:", DEST)
    print("Copy that folder into Stratal's remote folder:", REMOTE_FOLDER + "/" + BUNDLE)
"""),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": f"{bundle_id}-colab.ipynb", "gpuType": gpu_type, "provenance": []},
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
