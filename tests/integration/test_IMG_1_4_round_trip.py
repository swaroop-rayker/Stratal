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
from collections.abc import Iterator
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


PULLED = Path("/data/models/sd-1.5")


@pytest.fixture
def tiny_sd() -> Iterator[Path]:
    """The test's "pulled" SD 1.5: the same tiny architecture ``run.py --tiny`` trains on,
    with the real pulled tokenizer (skipped when ``sd-1.5`` is not pulled)."""
    import shutil

    from stratal.pretrained.catalog import STAMP, get_model, model_dir
    from stratal.pretrained.status import models_dir
    from stratal.testing.tiny_sd import save_tiny_sd

    model = get_model("sd-1.5")
    real = PULLED / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("sd-1.5 is not pulled; its tokenizer is needed")
    folder = save_tiny_sd(model_dir(models_dir(get_settings().data_dir), model), real)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _upload(runner: Runner, remote_run_id: str, data: bytes) -> dict:
    api = PipelineApi(runner)
    response = api.client.post(
        f"/api/v1/bundles/{remote_run_id}/import",
        content=data,
        headers={"content-type": "application/zip"},
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    return runner.job(response.json()["id"])


def _shrunk(output: Path, target: Path) -> bytes:
    """The same output.zip with one LoRA tensor a row short: a shape the base cannot take."""
    from safetensors.torch import load_file, save_file

    with zipfile.ZipFile(output) as z:
        z.extractall(target)
    tensors = load_file(str(target / "adapter_model.safetensors"))
    first = sorted(k for k in tensors if "lora_A" in k)[0]
    tensors[first] = tensors[first][:-1].contiguous()
    save_file(tensors, str(target / "adapter_model.safetensors"))
    bad = target / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        for name in ("adapter_model.safetensors", "adapter_config.json", "result.json"):
            z.write(target / name, name)
    return bad.read_bytes()


def test_IMG_1_4_the_round_trip_imports_the_result(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from stratal.db.engine import get_engine
    from stratal.db.models import JobStage, ModelVersion, RemoteRun

    del tiny_sd
    folder = _bundle(runner, tmp_path)
    remote_run_id = json.loads((folder / "manifest.json").read_text())["bundle_id"]
    _run(folder)

    refused = _upload(runner, remote_run_id, _shrunk(folder / "output.zip", tmp_path / "bad"))
    assert refused["state"] == "failed", refused
    assert refused["error"]["code"] == "bundle_invalid"
    assert refused["error"]["reason"].startswith("shape_mismatch:")
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and row.state == "refused"
        assert row.refusal is not None and row.refusal["reason"] == "shape_mismatch"

    job = _upload(runner, remote_run_id, (folder / "output.zip").read_bytes())
    assert job["state"] == "completed", job
    checks = [e for e in runner.events(job["id"]) if e["substage"] == "check"]
    passed = [e["metrics"]["check"] for e in checks if e["metrics"]["result"] == "passed"]
    assert passed == [
        "unsafe_zip", "unexpected_file", "not_safetensors", "unknown_bundle",
        "config_mismatch", "shape_mismatch", "bad_values", "smoke_failed",
    ]  # fmt: skip
    data = get_settings().data_dir
    assert (data / "jobs" / job["id"] / "samples" / "smoke" / "0.png").is_file()
    assert not (data / "bundles" / f"{remote_run_id}-import.zip").exists()
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and row.state == "imported" and row.refusal is None
        version = session.get(ModelVersion, row.version_id)
        assert version is not None and version.remote_run_id == remote_run_id
        assert version.weights_kind == "adapter" and version.state == "trained"
        assert {"val_loss", "remote_val_loss", "base_val_loss", "gpu"} <= set(version.metrics or {})
        folder_files = sorted(p.name for p in (data / str(version.weights_path)).iterdir())
        assert folder_files == ["adapter_config.json", "adapter_model.safetensors", "run.json"]
        report = session.scalars(
            select(JobStage).where(
                JobStage.name == "img_compare",
                JobStage.config["adapter_version_id"].as_string() == version.id,
            )
        ).first()
        assert report is not None, "the before/after report is queued, as after a local run"
    client = PipelineApi(runner).client
    smoke = client.get(f"/api/v1/jobs/{job['id']}/smoke.png")
    assert smoke.status_code == 200 and smoke.headers["content-type"] == "image/png"
    assert client.get(f"/api/v1/jobs/{refused['id']}/smoke.png").status_code == 404
    shown = client.get(f"/api/v1/model-versions/{row.version_id}").json()
    assert shown["remote_run_id"] == remote_run_id
    again = PipelineApi(runner).client.post(
        f"/api/v1/bundles/{remote_run_id}/import",
        content=(folder / "output.zip").read_bytes(),
        headers={"content-type": "application/zip"},
    )
    assert again.status_code == 409


def test_IMG_1_4_AC2_the_round_trip_through_the_drop_folder(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    """IMG-1.4.AC2 (ADR-0027 Addendum A3): the bundle's result, saved into the drop folder
    under the notebook's name, is picked up, imported by the same job with all eight checks,
    and the dropped file ends in ``done/``."""
    import shutil

    from sqlalchemy.orm import Session

    from stratal.bundles.drop_folder import DropFolder
    from stratal.db.engine import get_engine
    from stratal.db.models import RemoteRun

    del tiny_sd
    folder = _bundle(runner, tmp_path)
    remote_run_id = json.loads((folder / "manifest.json").read_text())["bundle_id"]
    _run(folder)
    imports = tmp_path / "imports"
    imports.mkdir()
    shutil.copy(folder / "output.zip", imports / f"{remote_run_id}-output.zip")
    drop = DropFolder(imports, get_settings().data_dir, get_engine(), runner.queue.append)
    assert drop.scan().waiting, "seen once first"
    picked = drop.scan().picked
    assert [name for name, _ in picked] == [f"{remote_run_id}-output.zip"]
    runner.run_queued()
    runner.collect()
    job = runner.job(picked[0][1])
    assert job["state"] == "completed", job
    events = runner.events(job["id"])
    assert any(
        e["substage"] == "pickup" and f"{remote_run_id}-output.zip" in e["message"] for e in events
    )
    passed = [
        e["metrics"]["check"]
        for e in events
        if e["substage"] == "check" and e["metrics"]["result"] == "passed"
    ]
    assert len(passed) == 8, passed
    drop.scan()
    assert (imports / "done" / f"{remote_run_id}-output.zip").is_file()
    assert not any((imports / "processing").iterdir())
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and row.state == "imported" and row.version_id


@pytest.mark.xfail(
    strict=True,
    reason="ADR-0026 Addendum A4 against ADR-0027 rule 7 (no weights in a bundle): the owner "
    "decides whether a bundle may carry the adapter it continues",
)
def test_RUN_1_10_AC4_a_bundle_continues_a_local_adapter(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    """ADR-0026 Addendum A4: a bundle may continue an adapter trained here. It carries the
    adapter, hash-checked; run.py trains it further with its targets; the import registers
    the result with that adapter as parent."""
    from sqlalchemy.orm import Session

    from stratal.db.engine import get_engine
    from stratal.db.models import ModelVersion, RemoteRun
    from stratal.image.lora_state import modules_for
    from stratal.registry import store

    del tiny_sd
    api = PipelineApi(runner)
    source = str(make_image_folder(tmp_path / "src", valid=24, corrupt=0).root)
    job = api.run(
        {
            "dataset": "bundle-continue",
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    split = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
    groups = ["attention", "feed_forward"]
    local = {"rank": 4, "epochs": 1, "seed": 3, "validate_every_steps": 50,
             "checkpoint_every_steps": 8, "sample_every_steps": 0,
             "target_modules": groups}  # fmt: skip
    started = api.client.post(
        "/api/v1/jobs", json={"kind": "train", "dataset_version": split, "lora": local}
    )
    assert started.status_code == 202, started.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    with Session(get_engine()) as session:
        parent = store.run_version(session, started.json()["id"])
        assert parent is not None and parent.state == "trained"
        parent_id = parent.id

    lora = {"epochs": 1, "seed": 3, "validate_every_steps": 50, "checkpoint_every_steps": 8,
            "init_from": parent_id}  # fmt: skip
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
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["parent"]["version_id"] == parent_id
    assert manifest["adapter"]["target_modules"] == list(modules_for(groups))
    assert any(f["path"] == "parent/adapter_model.safetensors" for f in manifest["files"])
    said = _run(folder)
    assert f"Continuing the adapter {parent_id}" in said

    imported = _upload(runner, remote_run_id, (folder / "output.zip").read_bytes())
    assert imported["state"] == "completed", imported
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and row.version_id is not None
        version = session.get(ModelVersion, row.version_id)
        assert version is not None and version.parent_version_id == parent_id
