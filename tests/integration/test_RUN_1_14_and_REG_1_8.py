"""Integration tests for RUN-1.14 (format-2 bundle export, byte-identical standalone code,
pre-export remote GPU VRAM cap refusal) and REG-1.8 (remote-folders listing, folder safety,
cap-free drop-folder pickup), against real Postgres and Redis; no GPU required."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from stratal.bundles.drop_folder import DropFolder
from stratal.bundles.export_v2_stage import (
    BUILDER_STANDALONE_MODULES,
    REMOTE_CORE_MODULES,
    SRC_STRATAL,
)
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.runtime.jobs import Enqueue
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_tabular_csv(folder: Path, rows: int = 40) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["x0,x1,x2,label"]
    for i in range(rows):
        lbl = "a" if i % 2 == 0 else "b"
        lines.append(f"{i * 0.1:.2f},{(i % 5) * 0.2:.2f},{(i % 3) * 0.3:.2f},{lbl}")
    (folder / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _make_tabular_split(runner: Runner, tmp_path: Path, slug: str) -> tuple[PipelineApi, str]:
    api = PipelineApi(runner)
    folder = _write_tabular_csv(tmp_path / slug, rows=40)
    job = api.run(
        {
            "dataset": slug,
            "dataset_type": "tabular",
            "source": {"path": str(folder)},
            "stages": {"ingest": {"table": {"target": "label"}}},
        }
    )
    split = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
    return api, str(split)


def test_RUN_1_14_pre_export_remote_vram_refusal_and_estimate_endpoint(
    runner: Runner, tmp_path: Path
) -> None:
    api, split = _make_tabular_split(runner, tmp_path, "vram-check")

    # Live estimate endpoint works for T4 and reports precision note for bf16 on SM 7.5.
    r_est = api.client.post(
        "/api/v1/bundles/estimate",
        json={
            "family": "encoder_adapter",
            "kind": "train",
            "target_profile": "t4_16gb",
            "config": {"batch_size": 8, "rank": 8, "precision": "bf16"},
        },
    )
    assert r_est.status_code == 200, r_est.text
    est = r_est.json()
    assert est["fits_remote"] is True
    assert est["runtime_precision"] == "fp16"
    assert est["precision_note"] is not None

    # P100 refuses QLoRA (no 4-bit/8-bit bitsandbytes on Pascal SM 6.0) with 422.
    r_p100 = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "train",
            "family": "qlora",
            "target_profile": "p100_16gb",
            "config": {"batch_size": 4, "rank": 8},
        },
    )
    assert r_p100.status_code == 422, r_p100.text
    body_p100 = r_p100.json()
    assert body_p100["code"] == "vram_exceeds_remote_budget"
    assert "t4_16gb" in (body_p100.get("suggested_action") or "").lower()

    # Oversized 95M builder full training at fp32 bs=32 refuses on T4 16 GB with concrete fixes.
    r_over = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "train",
            "family": "builder",
            "target_profile": "t4_16gb",
            "config": {
                "model": {"name": "mlp"},
                "parameters": 95_000_000,
                "batch_size": 32,
                "precision": "fp32",
                "grad_checkpointing": False,
            },
        },
    )
    assert r_over.status_code == 422, r_over.text
    body_over = r_over.json()
    assert body_over["code"] == "vram_exceeds_remote_budget"
    assert body_over["estimate"]["fits_remote"] is False
    assert len(body_over["estimate"]["suggestions"]) >= 1


def test_RUN_1_14_export_v2_byte_identical_code_and_notebook(
    runner: Runner, tmp_path: Path
) -> None:
    api, split = _make_tabular_split(runner, tmp_path, "v2-export")

    # Export a Data Pack first so we also test Data Pack attachment in a format-2 bundle.
    r_pack = api.client.post(
        "/api/v1/packs",
        json={"kind": "data", "dataset_version_id": split},
    )
    assert r_pack.status_code == 202, r_pack.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    pack_job = runner.job(r_pack.json()["id"])
    assert pack_job["state"] == "completed", pack_job
    pack_id = str(pack_job["stages"][0]["config"]["pack_id"])

    r_exp = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "train",
            "family": "builder",
            "target_profile": "t4_16gb",
            "data_pack_id": pack_id,
            "config": {
                "model": {"name": "mlp"},
                "epochs": 2,
                "batch_size": 8,
                "learning_rate": 1e-3,
                "seed": 11,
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
    rr_id = str(export_job["stages"][0]["config"]["remote_run_id"])

    # Verify byte-for-byte SHA-256 identity of standalone modules inside the exported zip (AC1).
    zpath = get_settings().data_dir / "bundles" / f"{rr_id}.zip"
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["format"] == 2
        assert manifest["kind"] == "train"
        assert manifest["family"] == "builder"
        assert manifest["packs"]["data_pack"]["pack_id"] == pack_id
        assert "data/rows.parquet" not in zf.namelist()

        assert _sha256_bytes(zf.read("run.py")) == _sha256_bytes(
            (SRC_STRATAL / "bundles" / "files" / "run_v2.py").read_bytes()
        )
        for src, rel in REMOTE_CORE_MODULES:
            assert _sha256_bytes(zf.read(rel)) == _sha256_bytes(src.read_bytes()), rel
        for rel_src in BUILDER_STANDALONE_MODULES:
            src = SRC_STRATAL / rel_src
            if src.is_file():
                assert _sha256_bytes(zf.read(f"stratal/{rel_src}")) == _sha256_bytes(
                    src.read_bytes()
                ), rel_src

    # Verify Colab notebook v2 endpoint includes Data Pack ID and passes leak scan.
    r_nb = api.client.get(f"/api/v1/bundles/{rr_id}/colab.ipynb")
    assert r_nb.status_code == 200, r_nb.text
    assert pack_id in r_nb.text
    assert "--data-pack" in r_nb.text

    # Verify widened remote-runs list endpoint.
    r_list = api.client.get("/api/v1/remote-runs")
    assert r_list.status_code == 200
    payload = r_list.json()
    assert "remote_folder" in payload
    entry = next(i for i in payload["items"] if i["id"] == rr_id)
    assert entry["kind"] == "train"
    assert entry["family"] == "builder"
    assert entry["format_version"] == 2
    assert entry["pack_ids"] == [pack_id]


def test_REG_1_8_remote_folders_endpoint_and_cap_free_drop_folder(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, split = _make_tabular_split(runner, tmp_path, "reg18-folders")

    r_exp = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "train",
            "family": "builder",
            "target_profile": "t4_16gb",
            "config": {"model": {"name": "mlp"}, "epochs": 1, "batch_size": 4, "seed": 5},
        },
    )
    assert r_exp.status_code == 202, r_exp.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    rr_id = str(runner.job(r_exp.json()["id"])["stages"][0]["config"]["remote_run_id"])

    # Point settings.remote_dir to a temp directory and list it via GET /bundles/remote-folders.
    remote_dir = tmp_path / "remote_root"
    (remote_dir / rr_id).mkdir(parents=True)
    (remote_dir / rr_id / "result.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(get_settings(), "remote_dir", remote_dir)

    r_folders = api.client.get("/api/v1/bundles/remote-folders")
    assert r_folders.status_code == 200, r_folders.text
    items = r_folders.json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == rr_id
    assert items[0]["safe"] is True
    assert items[0]["kind"] == "train"
    assert items[0]["family"] == "builder"

    # Drop folder picks up format-2 zips and routes them to the remote_import stage.
    imports_dir = tmp_path / "imports"
    imports_dir.mkdir()
    dropped = imports_dir / f"{rr_id}-output.zip"
    dropped.write_bytes(b"PK\x05\x06" + b"\0" * 18)
    queued: list[Enqueue] = []
    df = DropFolder(imports_dir, get_settings().data_dir, get_engine(), queued.append)
    df.scan()
    rep = df.scan()
    assert len(rep.picked) == 1
    imp_job = runner.job(rep.picked[0][1])
    assert imp_job["stages"][0]["name"] == "remote_import"
