"""Integration tests for EVAL-1.6 (remote evaluation with local metric recomputation,
seeded spot-check, and computed_remotely provenance) and RUN-1.15 (remote batch inference
imported back as a linked immutable dataset version), against real Postgres and Redis."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy.orm import Session

from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Dataset, DatasetVersion, EvalReport, ModelVersion, RemoteRun
from stratal.registry import store as model_store
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _write_tabular_csv(folder: Path, rows: int = 30) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["x0,x1,x2,label"]
    for i in range(rows):
        lbl = "a" if i % 2 == 0 else "b"
        lines.append(f"{i * 0.1:.2f},{(i % 5) * 0.2:.2f},{(i % 3) * 0.3:.2f},{lbl}")
    (folder / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _setup_split_and_model(
    runner: Runner, tmp_path: Path, slug: str
) -> tuple[PipelineApi, str, str, list[dict[str, Any]]]:
    api = PipelineApi(runner)
    folder = _write_tabular_csv(tmp_path / slug, rows=60)
    job = api.run(
        {
            "dataset": slug,
            "dataset_type": "tabular",
            "source": {"path": str(folder)},
            "stages": {"ingest": {"table": {"target": "label"}}},
        }
    )
    split = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")

    # Seed a trained builder ModelVersion row for eval/infer exports (no PyTorch needed).
    with Session(get_engine()) as session, session.begin():
        ver = session.get(DatasetVersion, split)
        assert ver is not None
        ds = session.get(Dataset, ver.dataset_id)
        assert ds is not None
        lin = model_store.ensure_lineage(
            session,
            model_spec={"name": "mlp"},
            dataset_id=ver.dataset_id,
            dataset_slug=ds.slug,
            input_shape=[3],
            classes=["a", "b"],
            parameters=2048,
            task="classification",
            name=f"Builder {slug}",
        )
        mv_dir = get_settings().data_dir / "registry" / lin.id / "mv_test00000001"
        mv_dir.mkdir(parents=True, exist_ok=True)
        # Minimal valid safetensors header (float32 2x2)
        import struct

        hdr = json.dumps({"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
        (mv_dir / "model.safetensors").write_bytes(
            struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16)
        )
        mv = ModelVersion(
            id=f"mv_{slug[:8]}01",
            lineage_id=lin.id,
            state="trained",
            weights_status="present",
            dataset_version_id=split,
            config={"model": {"name": "mlp"}},
            config_hash="abc123",
            weights_path=mv_dir.relative_to(get_settings().data_dir).as_posix(),
            weights_bytes=64,
            weights_kind="full",
        )
        session.add(mv)
        manifest_path = get_settings().data_dir / ver.manifest_path
        mv_id = mv.id

    rows = [dict(r) for r in iter_rows(manifest_path) if r.get("status") == STATUS_ACCEPTED]
    return api, str(split), mv_id, rows


def test_EVAL_1_6_remote_eval_recomputes_metrics_spot_checks_and_persists_provenance(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, split, mv_id, all_rows = _setup_split_and_model(runner, tmp_path, "evalrem")
    test_rows = [r for r in all_rows if r.get("split") == "test"]
    assert len(test_rows) >= 2

    # Export kind="eval" bundle.
    r_exp = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "eval",
            "family": "builder",
            "model_version_id": mv_id,
            "target_profile": "t4_16gb",
            "config": {"batch_size": 8, "seed": 42},
        },
    )
    assert r_exp.status_code == 202, r_exp.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    rr_id = str(runner.job(r_exp.json()["id"])["stages"][0]["config"]["remote_run_id"])

    # Attach deterministic local spot-check hook rows so test runs cleanly without PyTorch in dev.
    local_spot = {
        str(r["row_key"]): {
            "label": str(r["label"]),
            "probs": [0.9, 0.1] if str(r["label"]) == "a" else [0.1, 0.9],
        }
        for r in test_rows
    }
    with Session(get_engine()) as session, session.begin():
        rr = session.get(RemoteRun, rr_id)
        assert rr is not None
        rr.config = {**rr.config, "_spot_check_local_rows": local_spot}

    # Place remote output in .\remote\<rr_id>\ (testing in-place folder import REG-1.8 too!).
    remote_root = tmp_path / "remote_eval"
    out_dir = remote_root / rr_id
    out_dir.mkdir(parents=True)
    monkeypatch.setenv("STRATAL_REMOTE_DIR", str(remote_root))
    get_settings.cache_clear()

    # First test: disagreeing spot-check refuses with spot_check_mismatch (EVAL-1.6.AC1).
    bad_per_row = [
        {
            "row_key": str(r["row_key"]),
            "target": str(r["label"]),
            "prediction": "b" if str(r["label"]) == "a" else "a",
            "confidence": 0.95,
            "probabilities": [0.05, 0.95] if str(r["label"]) == "a" else [0.95, 0.05],
        }
        for r in test_rows
    ]
    pq.write_table(pa.Table.from_pylist(bad_per_row), out_dir / "per_row.parquet")
    (out_dir / "result.json").write_text(
        json.dumps(
            {
                "bundle_id": rr_id,
                "format": 2,
                "kind": "eval",
                "family": "builder",
                "task": "classification",
                "rows_scored": len(test_rows),
                "gpu": "Tesla T4",
                "precision": "fp16",
                "seconds": 4.2,
                "versions": {"torch": "2.6.0"},
            }
        ),
        encoding="utf-8",
    )
    r_bad = api.client.post(f"/api/v1/bundles/{rr_id}/import-folder")
    assert r_bad.status_code == 202, r_bad.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    bad_job = runner.job(r_bad.json()["id"])
    assert bad_job["state"] == "failed"
    with Session(get_engine()) as session:
        rr_ref = session.get(RemoteRun, rr_id)
        assert rr_ref is not None
        assert rr_ref.state == "refused"
        assert rr_ref.refusal is not None and rr_ref.refusal["reason"] == "spot_check_mismatch"

    # Second test: agreeing per_row.parquet passes spot-check & recomputes metrics locally (AC2).
    good_per_row = [
        {
            "row_key": str(r["row_key"]),
            "target": str(r["label"]),
            "prediction": str(r["label"]),
            "confidence": 0.89,
            "probabilities": [0.89, 0.11] if str(r["label"]) == "a" else [0.11, 0.89],
        }
        for r in test_rows
    ]
    pq.write_table(pa.Table.from_pylist(good_per_row), out_dir / "per_row.parquet")

    r_ok = api.client.post(f"/api/v1/bundles/{rr_id}/import-folder")
    assert r_ok.status_code == 202, r_ok.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    ok_job = runner.job(r_ok.json()["id"])
    assert ok_job["state"] == "completed", ok_job

    with Session(get_engine()) as session:
        rr_done = session.get(RemoteRun, rr_id)
        assert rr_done is not None
        assert rr_done.state == "imported"
        assert rr_done.eval_report_id is not None
        report = session.get(EvalReport, rr_done.eval_report_id)
        assert report is not None
        assert report.report["provenance"]["computed_remotely"] is True
        assert report.report["provenance"]["recomputed_locally"] is True
        assert report.report["provenance"]["gpu"] == "Tesla T4"
        assert report.report["provenance"]["spot_check"]["status"] == "passed"
        assert report.report["metrics"]["accuracy"] == pytest.approx(1.0)


def test_RUN_1_15_remote_batch_inference_commits_linked_immutable_version(
    runner: Runner, tmp_path: Path
) -> None:
    api, split, mv_id, all_rows = _setup_split_and_model(runner, tmp_path, "inferrem")

    # Export kind="infer" bundle.
    r_exp = api.client.post(
        "/api/v1/bundles",
        json={
            "dataset_version": split,
            "kind": "infer",
            "family": "builder",
            "model_version_id": mv_id,
            "target_profile": "t4_16gb",
            "config": {"batch_size": 8, "seed": 7},
        },
    )
    assert r_exp.status_code == 202, r_exp.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    rr_id = str(runner.job(r_exp.json()["id"])["stages"][0]["config"]["remote_run_id"])

    # Attach local spot-check hook rows matching predictions.
    local_spot = {
        str(r["row_key"]): {"label": str(r["label"]), "probs": [0.85, 0.15]} for r in all_rows
    }
    with Session(get_engine()) as session, session.begin():
        rr = session.get(RemoteRun, rr_id)
        assert rr is not None
        rr.config = {**rr.config, "_spot_check_local_rows": local_spot}

    # Build output.zip and stream via POST /bundles/{id}/import.
    zpath = tmp_path / f"{rr_id}-output.zip"
    pq_path = tmp_path / "per_row.parquet"
    per_row = [
        {
            "row_key": str(r["row_key"]),
            "prediction": str(r["label"]),
            "confidence": 0.85,
            "probabilities": [0.85, 0.15],
        }
        for r in all_rows
    ]
    pq.write_table(pa.Table.from_pylist(per_row), pq_path)
    res_json = json.dumps(
        {
            "bundle_id": rr_id,
            "format": 2,
            "kind": "infer",
            "family": "builder",
            "task": "classification",
            "rows_scored": len(all_rows),
            "gpu": "Tesla T4",
            "precision": "fp16",
            "seconds": 3.1,
            "versions": {"torch": "2.6.0"},
        }
    )
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(pq_path, "per_row.parquet")
        zf.writestr("result.json", res_json)

    r_imp = api.client.post(
        f"/api/v1/bundles/{rr_id}/import",
        content=zpath.read_bytes(),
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
        rr_done = session.get(RemoteRun, rr_id)
        assert rr_done is not None
        assert rr_done.state == "imported"
        assert rr_done.output_dataset_version_id is not None
        out_ver = session.get(DatasetVersion, rr_done.output_dataset_version_id)
        assert out_ver is not None
        assert out_ver.stage == "remote_infer"
        assert out_ver.parent_version_id == split
        assert out_ver.row_count == len(all_rows)
        assert out_ver.config["remote_run_id"] == rr_id
        assert out_ver.config["model_version_id"] == mv_id
        assert (get_settings().data_dir / out_ver.manifest_path).is_file()
