# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and bitsandbytes are installed only in the GPU image.
"""IMG-1.4.AC1 (OC-20 part a; ADR-0027 rule 15): a bundle exported here trains by itself. The
bundle is unzipped into an empty folder and its ``run.py --tiny`` runs there as a separate
process with no Stratal settings, no database, Python's isolated mode (``-I``) and every
outbound connection refused, on the card; then a ``--resume`` from its checkpoint gives the
same validation losses. The import half is added with the import job.

Markers ``integration`` and ``torch``: run in the GPU image with the stack up.
"""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("torch")

from stratal.core.settings import get_settings
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi
from stratal.testing.synthetic import make_image_folder

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]


def _bundle(runner: Runner, tmp_path: Path) -> Path:
    api = PipelineApi(runner)
    source = str(make_image_folder(tmp_path / "src", valid=24, corrupt=0).root)
    job = api.run(
        {
            "dataset": "bundle-round-trip",
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    split = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
    lora = {"rank": 4, "epochs": 2, "seed": 3, "validate_every_steps": 50,
            "checkpoint_every_steps": 8}  # fmt: skip
    response = api.client.post("/api/v1/bundles", json={"dataset_version": split, "lora": lora})
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    export = runner.job(response.json()["id"])
    assert export["state"] == "completed", export
    remote_run_id = export["stages"][0]["config"]["remote_run_id"]
    folder = tmp_path / "remote"
    folder.mkdir()
    with zipfile.ZipFile(get_settings().data_dir / "bundles" / f"{remote_run_id}.zip") as z:
        z.extractall(folder)
    return folder


def _run(folder: Path, *extra: str) -> str:
    """``run.py`` as a remote session would run it: nothing of Stratal's environment, and
    outbound connections refused (a proxy on a closed port, the hub offline)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(folder),
        "HF_HUB_OFFLINE": "1",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "",
        **{k: v for k, v in os.environ.items() if k.startswith(("CUDA", "NVIDIA", "LD_LIBRARY"))},
    }
    done = subprocess.run(
        [sys.executable, "-I", "run.py", "--tiny", *extra],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


def test_IMG_1_4_a_bundle_trains_by_itself_and_resumes(runner: Runner, tmp_path: Path) -> None:
    folder = _bundle(runner, tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text())
    out = _run(folder)
    assert f"Bundle {manifest['bundle_id']}:" in out and "files checked" in out
    assert "Validation loss of the base" in out and "Checkpoint at step 8" in out
    with zipfile.ZipFile(folder / "output.zip") as z:
        assert sorted(z.namelist()) == [
            "adapter_config.json",
            "adapter_model.safetensors",
            "result.json",
        ]
        result = json.loads(z.read("result.json"))
        config = json.loads(z.read("adapter_config.json"))
    assert result["bundle_id"] == manifest["bundle_id"]
    assert result["steps"] > 0 and result["history"][0]["base"] is True
    assert config["r"] == 4 and config["target_modules"] == manifest["adapter"]["target_modules"]

    resumed = _run(folder, "--resume")
    assert "Resuming at step" in resumed
    again = json.loads((folder / "output" / "result.json").read_text())
    assert again["history"][-1]["val_loss"] == pytest.approx(
        result["history"][-1]["val_loss"], abs=1e-5
    )
