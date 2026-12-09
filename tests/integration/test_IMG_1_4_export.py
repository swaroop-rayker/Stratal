"""IMG-1.4 (ADR-0027 rules 1–10): ``POST /bundles`` exports a split of image-caption pairs as one
zip on the CPU queue: the allow-listed files, each in the manifest with its hash, the images as
512 px squares, the training modules copied unchanged; the remote run's row; the download and
the list. Against the real database; no GPU (the remote side is ``test_IMG_1_4_round_trip``).
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy.orm import Session

from stratal.bundles.allow import outside_allow_list, scan_zip
from stratal.bundles.config import MODULES
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import RemoteRun
from stratal.image import lora_state
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi
from stratal.testing.synthetic import make_image_folder

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _split(runner: Runner, root: Path, slug: str) -> str:
    source = str(make_image_folder(root, valid=12, corrupt=0).root)
    job = PipelineApi(runner).run(
        {
            "dataset": slug,
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    assert job["state"] == "completed", job
    return next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")


def _export(api: PipelineApi, runner: Runner, version: str, **lora: object) -> dict[str, object]:
    response = api.client.post(
        "/api/v1/bundles", json={"dataset_version": version, "lora": {"rank": 4, **lora}}
    )
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "export" and [s["name"] for s in job["stages"]] == ["bundle"]
    assert job["stages"][0]["queue"] == "cpu"
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    done = runner.job(job["id"])
    assert done["state"] == "completed", done
    return done


def test_IMG_1_4_an_export_makes_an_allow_listed_scanned_bundle(
    runner: Runner, tmp_path: Path
) -> None:
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "bundle-shapes")
    job = _export(api, runner, version, seed=5)
    remote_run_id = str(job["stages"][0]["config"]["remote_run_id"])  # type: ignore[index]
    assert remote_run_id.startswith("rr_") and len(remote_run_id) == 15
    data = get_settings().data_dir
    path = data / "bundles" / f"{remote_run_id}.zip"
    assert path.is_file()
    assert scan_zip(path) == []
    with zipfile.ZipFile(path) as bundle:
        names = bundle.namelist()
        assert outside_allow_list(names) == []
        manifest = json.loads(bundle.read("manifest.json"))
        listed = {f["path"]: f for f in manifest["files"]}
        assert set(listed) == set(names) - {"manifest.json"}
        for name, item in listed.items():
            content = bundle.read(name)
            assert len(content) == item["bytes"]
            assert hashlib.sha256(content).hexdigest() == item["sha256"]
        for module in MODULES:
            copied = bundle.read(f"stratal_lora/{module}.py")
            assert copied == (Path(lora_state.__file__).parent / f"{module}.py").read_bytes()
        train = [n for n in names if n.startswith("images/")]
        validation = [n for n in names if n.startswith("validation/")]
        assert len(train) == manifest["rows"]["train"] and len(validation) > 0
        with Image.open(io.BytesIO(bundle.read(train[0]))) as image:
            assert image.size == (512, 512) and image.format == "JPEG"
        captions = [json.loads(line) for line in bundle.read("captions.jsonl").splitlines()]
        assert {c["file"] for c in captions} == set(train) | set(validation)
        assert all(c["caption"] for c in captions)
        requirements = bundle.read("requirements.txt").decode()
        assert "diffusers==0.43.0" in requirements and "torch" not in requirements
        assert remote_run_id in bundle.read("README.md").decode()
    assert manifest["bundle_id"] == remote_run_id and manifest["seed"] == 5
    assert manifest["config"]["rank"] == 4 and manifest["split_version_id"] == version
    assert manifest["base"]["revision"] and len(manifest["base"]["files"]) == 14
    assert manifest["adapter"]["target_modules"] == list(lora_state.TARGETS)

    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and row.state == "exported"
        assert row.export_job_id == job["id"] and row.dataset_version_id == version
        assert row.bundle_bytes == path.stat().st_size and row.seed == 5
    listed_runs = api.client.get("/api/v1/remote-runs?state=exported").json()["items"]
    assert remote_run_id in [r["id"] for r in listed_runs]
    one = api.client.get(f"/api/v1/remote-runs/{remote_run_id}").json()
    assert one["downloadable"] is True and one["dataset"] == "bundle-shapes"
    download = api.client.get(f"/api/v1/bundles/{remote_run_id}/download")
    assert download.status_code == 200 and download.content == path.read_bytes()
    assert download.headers["content-type"] == "application/zip"
    path.unlink()
    assert api.client.get(f"/api/v1/bundles/{remote_run_id}/download").status_code == 404
    assert api.client.get(f"/api/v1/remote-runs/{remote_run_id}").json()["downloadable"] is False


def test_IMG_1_4_only_a_split_of_image_caption_pairs_is_exported(
    runner: Runner, tmp_path: Path
) -> None:
    api = PipelineApi(runner)
    unknown = api.client.post("/api/v1/bundles", json={"dataset_version": "ds_000000000000"})
    assert unknown.status_code == 422
    assert unknown.json()["errors"][0]["loc"] == ["dataset_version"]
    bad_lora = api.client.post(
        "/api/v1/bundles", json={"dataset_version": "ds_x", "lora": {"rank": 5}}
    )
    assert bad_lora.status_code == 422
    assert api.queued == []
    del tmp_path


def test_IMG_1_4_an_upload_is_streamed_to_disk_and_queues_an_import_job(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stratal.api import bundles as bundles_api

    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "bundle-upload")
    job = _export(api, runner, version)
    remote_run_id = str(job["stages"][0]["config"]["remote_run_id"])  # type: ignore[index]
    url = f"/api/v1/bundles/{remote_run_id}/import"
    headers = {"content-type": "application/zip"}
    assert (
        api.client.post(
            "/api/v1/bundles/rr_000000000000/import", content=b"x", headers=headers
        ).status_code
        == 404
    )
    empty = api.client.post(url, content=b"", headers=headers)
    assert empty.status_code == 422 and empty.json()["code"] == "bundle_invalid"
    monkeypatch.setattr(bundles_api, "UPLOAD_LIMIT", 10)
    big = api.client.post(url, content=b"x" * 11, headers=headers)
    assert big.status_code == 422 and big.json()["reason"] == "unsafe_zip"
    monkeypatch.setattr(bundles_api, "UPLOAD_LIMIT", 200 * 2**20)
    upload = api.client.post(url, content=b"PK not really a zip", headers=headers)
    assert upload.status_code == 202, upload.text
    created = upload.json()
    assert created["kind"] == "import" and created["stages"][0]["name"] == "lora_import"
    assert created["stages"][0]["queue"] == "gpu"
    saved = get_settings().data_dir / "bundles" / f"{remote_run_id}-import.zip"
    assert saved.read_bytes() == b"PK not really a zip"
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and row.import_job_id == created["id"]
    saved.unlink()
    api.queued.clear()
