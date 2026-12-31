"""Integration tests for Data Packs, Weights Packs, GPU profiles, and pack purge
(DATA-1.6, RUN-1.14.AC2, ADR-0035 §2–§3, ADR-0015 Addendum D).
"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from stratal.bundles.packs import PackProblem, verify_pack
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import DataPack
from stratal.registry import store as model_store
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi
from stratal.testing.synthetic import make_image_folder

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _make_min_safetensors(path: Path) -> None:
    """Write a minimal valid 1-tensor fp32 safetensors file without importing PyTorch."""
    header = json.dumps(
        {
            "weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, 16],
            }
        }
    ).encode("utf-8")
    payload = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def _split_version(runner: Runner, root: Path, slug: str) -> tuple[str, str]:
    source = str(make_image_folder(root, valid=10, corrupt=1).root)
    job = PipelineApi(runner).run(
        {
            "dataset": slug,
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    assert job["state"] == "completed", job
    split_id = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
    return str(split_id), str(job["id"])


def _run_api_job(api: PipelineApi, runner: Runner, job: dict[str, object]) -> dict[str, object]:
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    done = runner.job(str(job["id"]))
    assert done["state"] == "completed", done
    return done


def test_DATA_1_6_data_pack_export_verify_download_and_purge(
    runner: Runner, tmp_path: Path
) -> None:
    api = PipelineApi(runner)

    # Profiles endpoint (RUN-1.14.AC2).
    prof_resp = api.client.get("/api/v1/bundles/profiles")
    assert prof_resp.status_code == 200
    prof_data = prof_resp.json()
    assert prof_data["default_profile_id"] == "t4_16gb"
    assert {p["id"] for p in prof_data["items"]} == {
        "t4_16gb",
        "p100_16gb",
        "l4_24gb",
        "a100_40gb",
    }

    split_id, _ = _split_version(runner, tmp_path / "imgs", "pack-images")
    resp = api.client.post(
        "/api/v1/packs",
        json={"kind": "data", "dataset_version_id": split_id},
    )
    assert resp.status_code == 202, resp.text
    done = _run_api_job(api, runner, resp.json())
    pack_id = str(done["stages"][0]["config"]["pack_id"])  # type: ignore[index]
    assert pack_id.startswith("pk_")

    data_dir = get_settings().data_dir
    zip_file = data_dir / "packs" / f"{pack_id}.zip"
    assert zip_file.is_file()

    # Verify manifest and confirm zero rejected rows enter the pack.
    manifest = verify_pack(zip_file, expected_pack_id=pack_id, expected_kind="data")
    assert manifest.summary["accepted_rows"] == 10
    assert manifest.summary["files_copied"] == 10

    listed = api.client.get(f"/api/v1/packs?kind=data&dataset_version_id={split_id}").json()[
        "items"
    ]
    assert len(listed) == 1 and listed[0]["id"] == pack_id and listed[0]["downloadable"] is True

    dl = api.client.get(f"/api/v1/packs/{pack_id}/download")
    assert dl.status_code == 200 and dl.content == zip_file.read_bytes()

    # Tampering with unpacked copy fails verify_pack (DATA-1.6.AC1).
    unpacked = tmp_path / "unpacked_pack"
    with zipfile.ZipFile(zip_file) as zf:
        zf.extractall(unpacked)
    first_img = next((unpacked / "files").iterdir())
    first_img.write_bytes(b"corrupted")
    with pytest.raises(PackProblem):
        verify_pack(unpacked, expected_pack_id=pack_id)

    # Purge packs: "all" deletes zip file on disk while keeping metadata row (ADR-0015 Addendum D).
    plan_resp = api.client.post("/api/v1/purge/plan", json={"packs": "all"})
    assert plan_resp.status_code == 200, plan_resp.text
    plan = plan_resp.json()
    assert plan["counts"]["packs"] == 1
    purge_resp = api.client.post(
        "/api/v1/purge/run",
        json={"request": {"packs": "all"}, "token": plan["token"]},
    )
    assert purge_resp.status_code == 202, purge_resp.text
    _run_api_job(api, runner, purge_resp.json())

    assert not zip_file.exists()
    after = api.client.get(f"/api/v1/packs/{pack_id}").json()
    assert after["downloadable"] is False
    assert api.client.get(f"/api/v1/packs/{pack_id}/download").status_code == 404


def test_DATA_1_6_weights_pack_export_and_hub_refusal(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    split_id, pipe_job_id = _split_version(runner, tmp_path / "w_imgs", "pack-weights")

    # Hub catalog bases are refused for Weights Packs (downloaded directly on remote GPU).
    hub_refused = api.client.post(
        "/api/v1/packs",
        json={"kind": "weights", "external_model_name": "sd-1.5"},
    )
    assert hub_refused.status_code == 422

    # Register a synthetic trained builder ModelVersion with valid safetensors weights.
    data_dir = get_settings().data_dir
    with Session(get_engine()) as session, session.begin():
        from stratal.db.models import DatasetVersion

        dv = session.get(DatasetVersion, split_id)
        assert dv is not None
        lineage = model_store.ensure_lineage(
            session,
            model_spec={"kind": "graph", "layers": []},
            dataset_id=dv.dataset_id,
            dataset_slug="pack-weights",
            input_shape=[3, 32, 32],
            classes=["a", "b"],
            parameters=16,
            task="classification",
        )
        base = model_store.add_base(
            session,
            lineage=lineage,
            version_id=model_store.new_version_id(),
            job_id=pipe_job_id,
            dataset_version_id=split_id,
            config={"model": {"kind": "graph"}},
            config_hash="base_h",
            weights_bytes=64,
        )
        mv_id = model_store.new_version_id()
        folder = data_dir / model_store.version_folder(lineage.id, mv_id)
        _make_min_safetensors(folder / "model.safetensors")
        (folder / "model.json").write_text('{"task":"classification"}\n', encoding="utf-8")
        model_store.record_run(
            session,
            lineage_id=lineage.id,
            job_id=pipe_job_id,
            state="trained",
            parent_version_id=base.id,
            dataset_version_id=split_id,
            config={"model": {"kind": "graph"}},
            config_hash="run_h",
            history=[],
            metrics={"val_loss": 0.5},
            version_id=mv_id,
            weights_bytes=(folder / "model.safetensors").stat().st_size,
        )

    resp = api.client.post(
        "/api/v1/packs",
        json={"kind": "weights", "model_version_id": mv_id},
    )
    assert resp.status_code == 202, resp.text
    done = _run_api_job(api, runner, resp.json())
    pack_id = str(done["stages"][0]["config"]["pack_id"])  # type: ignore[index]
    zip_file = data_dir / "packs" / f"{pack_id}.zip"
    verified = verify_pack(zip_file, expected_pack_id=pack_id, expected_kind="weights")
    assert verified.summary["safetensors_files"] == 1
    assert verified.summary["tensor_count"] == 1

    with Session(get_engine()) as session:
        row = session.get(DataPack, pack_id)
        assert row is not None and row.model_version_id == mv_id
