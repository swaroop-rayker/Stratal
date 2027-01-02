"""PyTorch end-to-end round-trip tests for RUN-1.14 & REG-1.8 (runs in worker-gpu)."""
# pyright: basic, reportMissingImports=false

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import ModelVersion, RemoteRun
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
load_file = safetensors_torch.load_file
save_file = safetensors_torch.save_file

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]


def _write_tabular_csv(folder: Path, rows: int = 24) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["x0,x1,x2,label"]
    for i in range(rows):
        lbl = "a" if i % 2 == 0 else "b"
        lines.append(f"{i * 0.1:.2f},{(i % 5) * 0.2:.2f},{(i % 3) * 0.3:.2f},{lbl}")
    (folder / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _export_builder_bundle(runner: Runner, tmp_path: Path, slug: str) -> tuple[PipelineApi, str]:
    api = PipelineApi(runner)
    folder = _write_tabular_csv(tmp_path / slug, rows=24)
    job = api.run(
        {
            "dataset": slug,
            "dataset_type": "tabular",
            "source": {"path": str(folder)},
            "stages": {"ingest": {"table": {"target": "label"}}},
        }
    )
    split = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
    r_exp = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "train",
            "family": "builder",
            "target_profile": "t4_16gb",
            "config": {
                "model": {"name": "mlp"},
                "epochs": 2,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "seed": 7,
            },
        },
    )
    assert r_exp.status_code == 202, r_exp.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    export_job = runner.job(r_exp.json()["id"])
    assert export_job["state"] == "completed", export_job
    return api, str(export_job["stages"][0]["config"]["remote_run_id"])


def test_RUN_1_14_isolated_subprocess_round_trip_and_import_train(
    runner: Runner, tmp_path: Path
) -> None:
    api, rr_id = _export_builder_bundle(runner, tmp_path, "rt-builder")
    zpath = get_settings().data_dir / "bundles" / f"{rr_id}.zip"
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(unpacked)

    # Run in isolated Python (`python -I`, stripped PYTHONPATH, HF_HUB_OFFLINE=1): AC1 + --resume.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    p1 = subprocess.run(
        [sys.executable, "-I", str(unpacked / "run.py"), "--device", "cpu", "--max-steps", "1"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"run1 failed:\n{p1.stdout}\n{p1.stderr}"

    p2 = subprocess.run(
        [sys.executable, "-I", str(unpacked / "run.py"), "--device", "cpu", "--resume"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"resume failed:\n{p2.stdout}\n{p2.stderr}"
    assert "Resumed" in p2.stdout

    out_zip = unpacked / "output.zip"
    assert out_zip.is_file()

    # Stream output.zip into Stratal's remote_import stage (all 8 checks incl. meta shape + smoke).
    r_imp = api.client.post(
        f"/api/v1/bundles/{rr_id}/import",
        content=out_zip.read_bytes(),
        headers={"content-type": "application/zip"},
    )
    assert r_imp.status_code == 202, r_imp.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    imp_job = runner.job(r_imp.json()["id"])
    assert imp_job["state"] == "completed", imp_job

    with Session(get_engine()) as session:
        rr = session.get(RemoteRun, rr_id)
        assert rr is not None and rr.state == "imported" and rr.version_id is not None
        mv = session.get(ModelVersion, rr.version_id)
        assert mv is not None and mv.remote_run_id == rr_id
        assert mv.weights_status == "present" and mv.metrics is not None
        assert mv.metrics["smoke_status"] == "passed"


def test_REG_1_8_torch_import_refuses_pickle_shape_mismatch_and_nan(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, rr_id = _export_builder_bundle(runner, tmp_path, "rt-refuse")
    zpath = get_settings().data_dir / "bundles" / f"{rr_id}.zip"
    unpacked = tmp_path / "unpacked_ref"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(unpacked)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["HF_HUB_OFFLINE"] = "1"
    p = subprocess.run(
        [sys.executable, "-I", str(unpacked / "run.py"), "--device", "cpu", "--max-steps", "1"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr

    remote_root = tmp_path / "remote_ref"
    folder = remote_root / rr_id
    folder.mkdir(parents=True)
    monkeypatch.setenv("STRATAL_REMOTE_DIR", str(remote_root))
    get_settings.cache_clear()
    (folder / "result.json").write_bytes((unpacked / "output" / "result.json").read_bytes())

    # 1. Renamed pickle magic refused at step 3 (not_safetensors).
    (folder / "model.safetensors").write_bytes(b"\x80\x04\x95" + b"\x00" * 64)
    r1 = api.client.post(f"/api/v1/bundles/{rr_id}/import-folder")
    assert r1.status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(r1.json()["id"])["state"] == "failed"
    with Session(get_engine()) as session:
        rr = session.get(RemoteRun, rr_id)
        assert rr is not None and rr.refusal is not None
        assert rr.refusal["reason"] == "not_safetensors"

    # 2. Wrong tensor shape refused at step 6 (shape_mismatch via 0-VRAM meta check).
    good_tensors = load_file(str(unpacked / "output" / "model.safetensors"))
    bad_shape = dict(good_tensors)
    first_key = next(iter(bad_shape))
    bad_shape[first_key] = torch.zeros((99, 99), dtype=torch.float32)
    save_file(bad_shape, str(folder / "model.safetensors"))
    r2 = api.client.post(f"/api/v1/bundles/{rr_id}/import-folder")
    assert r2.status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(r2.json()["id"])["state"] == "failed"
    with Session(get_engine()) as session:
        rr = session.get(RemoteRun, rr_id)
        assert rr is not None and rr.refusal is not None
        assert rr.refusal["reason"] == "shape_mismatch"

    # 3. NaN weight refused at step 7 (bad_values).
    bad_nan = {k: v.clone() for k, v in good_tensors.items()}
    bad_nan[first_key].fill_(float("nan"))
    save_file(bad_nan, str(folder / "model.safetensors"))
    r3 = api.client.post(f"/api/v1/bundles/{rr_id}/import-folder")
    assert r3.status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(r3.json()["id"])["state"] == "failed"
    with Session(get_engine()) as session:
        rr = session.get(RemoteRun, rr_id)
        assert rr is not None and rr.refusal is not None
        assert rr.refusal["reason"] == "bad_values"


def test_E046_builder_token_v1_and_v2_graphs_compile_inside_isolated_bundle(
    tmp_path: Path,
) -> None:
    """Both tokenized v1 GraphSpec (embedding -> lstm) and v2 GraphSpecV2 compile and run
    forward inside an isolated bundle directory without relying on installed ``stratal``."""
    from stratal.bundles.export_v2_stage import _copy_standalone_code

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _copy_standalone_code(bundle, "builder")

    probe = """
import sys
from pathlib import Path
import torch
b = Path.cwd().resolve()
sys.path.insert(0, str(b))
from stratal_remote.remote_runner import _build_builder_model, _builder_forward

v1_manifest = {
    "config": {
        "model": {
            "name": "graph",
            "graph": {
                "spec_version": 1,
                "label": "lstm_text",
                "nodes": [
                    {
                        "id": "n1",
                        "layer": {"type": "embedding", "padding_idx": 0, "embedding_dim": 16},
                    },
                    {
                        "id": "n2",
                        "layer": {
                            "type": "lstm",
                            "output": "last",
                            "dropout": 0.0,
                            "num_layers": 1,
                            "hidden_size": 32,
                            "bidirectional": False,
                            "implementation": "torch",
                        },
                    },
                ],
                "edges": [["input", "n1"], ["n1", "n2"], ["n2", "output"]],
            },
        }
    },
    "model_meta": {
        "task": "classification",
        "classes": ["cat", "dog", "bird"],
        "input_shape": [8],
        "input_kind": "tokens",
        "vocab": 128,
    },
}
m1, meta1 = _build_builder_model(v1_manifest, None, device="cpu")
assert meta1["input_kind"] == "tokens" and meta1["vocab"] == 128
out1 = _builder_forward(m1, torch.randint(0, 128, (2, 8), dtype=torch.long))
assert tuple(out1.shape) == (2, 3)

v2_manifest = {
    "config": {
        "model": {
            "name": "graph",
            "graph": {
                "spec_version": 2,
                "label": "tiny_v2",
                "inputs": {"x": {"kind": "vector", "dims": [4]}},
                "nodes": [{"id": "h", "layer": {"type": "linear", "out_features": 3}}],
                "edges": [{"src": "x", "src_port": "out", "dst": "h", "dst_port": "in"}],
                "outputs": {"y": {"source": "h", "source_port": "out", "loss": "cross_entropy"}},
            },
        }
    },
    "model_meta": {"task": "classification", "classes": ["a", "b", "c"], "input_shape": [4]},
}
m2, _ = _build_builder_model(v2_manifest, None, device="cpu")
out2 = _builder_forward(m2, torch.randn(2, 4))
assert tuple(out2.shape) == (2, 3)
print("ISOLATED_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=bundle,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ISOLATED_OK" in proc.stdout
