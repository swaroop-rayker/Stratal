# pyright: basic, reportMissingImports=false
"""NFR-2.AC4 and ADR-0023 rule 8 in the train stage: a table trains from compact files in
the job's ``rows/`` folder; a pause keeps them and the resume reuses them; the end of the
run deletes them. Needs PyTorch: marked ``torch``, run in the GPU worker's image.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from stratal.build import layers as L
from stratal.build.spec import GraphSpec, Node
from stratal.core.settings import get_settings
from stratal.testing.harness import Runner, wait_until
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

MLP = GraphSpec(
    label="tab_mlp",
    nodes=[Node(id="n0", layer=L.Linear(out_features=16)), Node(id="n1", layer=L.ReLU())],
    edges=[("input", "n0"), ("n0", "n1"), ("n1", "output")],
)


def _table(runner: Runner, root: Path, slug: str) -> str:
    root.mkdir(parents=True)
    lines = ["size,colour,y"]
    for i in range(400):
        size = float(i % 20)
        lines.append(f"{size},{('red', 'green', 'blue')[i % 3]},{'big' if size > 9 else 'small'}")
    (root / "t.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    job = PipelineApi(runner).run(
        {
            "dataset": slug,
            "source": {"path": str(root)},
            "dataset_type": "tabular",
            "stages": {"ingest": {"table": {"target": "y"}}},
        }
    )
    assert job["state"] == "completed", job
    return str(job["output_version_id"])


def _job_dir(job_id: str) -> Path:
    return get_settings().data_dir / "jobs" / job_id


def _spooled(job_id: str, substage: str) -> int:
    spool = _job_dir(job_id) / "events.jsonl"
    if not spool.is_file():
        return 0
    lines = spool.read_text(encoding="utf-8").splitlines()
    return sum(1 for line in lines if json.loads(line).get("substage") == substage)


def _messages(runner: Runner, job_id: str, substage: str) -> list[str]:
    return [str(e["message"]) for e in runner.events(job_id) if e["substage"] == substage]


def test_NFR_2_AC4_a_table_trains_from_compact_files_kept_across_a_pause(
    runner: Runner, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    api = PipelineApi(runner)
    version = _table(runner, tmp_path / "src", "m12bpause")
    response = api.client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": version,
            "config": {
                "model": {"name": "graph", "graph": MLP.model_dump(mode="json")},
                "epochs": 40,
                "batch_size": 16,
                "learning_rate": 0.01,
                "device": "cpu",
            },
        },
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    runner.queue.extend(api.queued)
    api.queued.clear()

    thread = runner.run_in_thread()
    wait_until(lambda: _spooled(job_id, "validate") >= 2, timeout_s=120, what="two epochs")
    assert api.client.post(f"/api/v1/jobs/{job_id}/pause").status_code == 202
    thread.join(120)
    runner.collect()
    assert runner.job(job_id)["state"] == "paused"
    rows = _job_dir(job_id) / "rows"
    kept: dict[str, Any] = json.loads((rows / "rows.json").read_text(encoding="utf-8"))
    assert set(kept["files"]) == {"train", "val", "test"}
    assert all(Path(f["inputs"]).is_file() for f in kept["files"].values()), "kept while paused"
    assert kept["files"]["train"]["width"] == 2, "size, and colour as one slot index"
    prepare = _messages(runner, job_id, "prepare")
    assert "Fitting the preprocessing" in prepare and "Encoding rows" in prepare

    assert api.client.post(f"/api/v1/jobs/{job_id}/resume").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()

    job = runner.job(job_id)
    assert job["state"] == "completed", job
    assert "Reusing the encoded rows from before the pause" in _messages(runner, job_id, "prepare")
    assert job["stages"][0]["metrics"]["val_accuracy"] >= 0.8
    assert not rows.exists(), "deleted when the run ended"
