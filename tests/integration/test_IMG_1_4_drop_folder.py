"""IMG-1.4.AC2 (ADR-0027 Addendum A1 and A3), against the real database; no GPU.

The notebook endpoint for an exported bundle; the drop folder's pickup: a file still changing
is left alone, other names are ignored, a stable result becomes the same ``import`` job an
upload makes (``source: drop_folder``) and moves to ``processing/``, then to ``done/`` or to
``refused/`` with its reason when its job ends; an unknown or already imported run is refused
at once. The import job itself needs the card: ``test_IMG_1_4_round_trip`` runs it through the
folder.
"""

import json
import os
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from stratal.bundles.drop_folder import DropFolder
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Job, RemoteRun
from stratal.runtime.jobs import Enqueue
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi
from stratal.testing.synthetic import make_image_folder

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _bundle(runner: Runner, root: Path, slug: str) -> tuple[PipelineApi, str]:
    api = PipelineApi(runner)
    source = str(make_image_folder(root, valid=12, corrupt=0).root)
    job = api.run(
        {
            "dataset": slug,
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    split = next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
    response = api.client.post(
        "/api/v1/bundles", json={"dataset_version": split, "lora": {"rank": 4, "seed": 3}}
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    export = runner.job(response.json()["id"])
    assert export["state"] == "completed", export
    return api, str(export["stages"][0]["config"]["remote_run_id"])


def _drop(folder: Path, name: str, content: bytes = b"PK\x05\x06" + b"\0" * 18) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def _folder(root: Path) -> tuple[DropFolder, list[Enqueue]]:
    queued: list[Enqueue] = []
    return DropFolder(root, get_settings().data_dir, get_engine(), queued.append), queued


def _end(job_id: str, remote_run_id: str, *, imported: bool) -> None:
    """Stand in for the import job's end (the job itself runs on the card)."""
    with Session(get_engine()) as session, session.begin():
        job = session.get(Job, job_id)
        row = session.get(RemoteRun, remote_run_id)
        assert job is not None and row is not None
        job.state = "completed" if imported else "failed"
        if imported:
            row.state, row.version_id = "imported", None
        else:
            row.state = "refused"
            row.refusal = {
                "reason": "shape_mismatch",
                "detail": "The tensors are a rank-8 LoRA; this bundle trains rank 4.",
                "suggested_action": "Train the bundle as exported.",
                "source": "drop_folder",
                "dropped": f"{remote_run_id}-output.zip",
            }


def test_IMG_1_4_the_notebook_endpoint_serves_this_bundles_notebook(
    runner: Runner, tmp_path: Path
) -> None:
    api, remote_run_id = _bundle(runner, tmp_path / "src", "drop-notebook")
    response = api.client.get(f"/api/v1/bundles/{remote_run_id}/colab.ipynb")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ipynb+json")
    assert f'filename="{remote_run_id}-colab.ipynb"' in response.headers["content-disposition"]
    notebook = response.json()
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None
        assert row.bundle_sha256 in response.text and "drop-notebook" in response.text
    missing = api.client.get("/api/v1/bundles/rr_000000000000/colab.ipynb")
    assert missing.status_code == 404
    listed = api.client.get("/api/v1/remote-runs", params={"state": "exported"}).json()
    assert listed["drop_folder"] == get_settings().imports_dir_shown
    assert any(r["id"] == remote_run_id and r["importing"] is None for r in listed["items"])


def test_IMG_1_4_a_stable_result_is_picked_up_then_moved_by_its_jobs_end(
    runner: Runner, tmp_path: Path
) -> None:
    api, remote_run_id = _bundle(runner, tmp_path / "src", "drop-pickup")
    root = tmp_path / "imports"
    folder, queued = _folder(root)
    dropped = _drop(root, f"{remote_run_id}-output.zip")
    _drop(root, "notes.zip")

    first = folder.scan()
    assert first.waiting == [dropped.name] and not first.picked, "seen once: may still change"
    dropped.write_bytes(dropped.read_bytes() + b"\0")
    os.utime(dropped, (1, 1))
    second = folder.scan()
    assert second.waiting == [dropped.name] and not second.picked, "it changed: look again"
    third = folder.scan()
    assert len(third.picked) == 1 and third.picked[0][0] == dropped.name
    job_id = third.picked[0][1]
    assert (root / "notes.zip").is_file(), "other names are left alone"
    assert (root / "processing" / dropped.name).is_file() and not dropped.exists()
    assert (get_settings().data_dir / "bundles" / f"{remote_run_id}-import.zip").is_file()
    assert [(q.job_id, q.queue) for q in queued] == [(job_id, "gpu")]
    job = runner.job(job_id)
    assert job["kind"] == "import"
    config = job["stages"][0]["config"]
    assert (config["source"], config["dropped"]) == ("drop_folder", dropped.name)
    listed = api.client.get("/api/v1/remote-runs", params={"state": "exported"}).json()
    importing = next(r["importing"] for r in listed["items"] if r["id"] == remote_run_id)
    assert importing["job_id"] == job_id and importing["source"] == "drop_folder"
    assert importing["dropped"] == dropped.name

    again = _drop(root, f"{remote_run_id}-output (1).zip")
    folder.scan()
    assert folder.scan().waiting == [again.name], "one import at a time per bundle"
    assert again.is_file()

    _end(job_id, remote_run_id, imported=True)
    folder.scan()
    assert (root / "done" / dropped.name).is_file()
    assert not (root / "processing" / dropped.name).exists()
    folder.scan()
    refused = root / "refused" / again.name
    assert refused.is_file(), "a second copy of an imported run is refused"
    assert "already imported" in refused.with_name(refused.name + ".txt").read_text()


def test_IMG_1_4_a_refused_or_unknown_result_goes_to_refused_with_its_reason(
    runner: Runner, tmp_path: Path
) -> None:
    _, remote_run_id = _bundle(runner, tmp_path / "src", "drop-refused")
    root = tmp_path / "imports"
    folder, _ = _folder(root)
    unknown = _drop(root, "rr_000000000000-output.zip")
    dropped = _drop(root, f"{remote_run_id}-output.zip")
    folder.scan()
    picked = folder.scan()
    assert [name for name, _ in picked.picked] == [dropped.name]
    note = root / "refused" / f"{unknown.name}.txt"
    assert (root / "refused" / unknown.name).is_file() and "No bundle" in note.read_text()

    _end(picked.picked[0][1], remote_run_id, imported=False)
    folder.scan()
    moved = root / "refused" / dropped.name
    assert moved.is_file()
    reason = moved.with_name(moved.name + ".txt").read_text()
    assert reason.startswith("Refused: shape_mismatch") and "rank-8" in reason
    assert "What to do: Train the bundle as exported." in reason
    with Session(get_engine()) as session:
        row = session.get(RemoteRun, remote_run_id)
        assert row is not None and json.dumps(row.refusal).count("drop_folder") == 1
