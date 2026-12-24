# pyright: basic, reportMissingImports=false
# PyTorch, transformers and sacreBLEU are installed only in the GPU image.
"""EVAL-1.4 end to end on the card (ADR-0028 rules 25 to 32): a tiny Transformer from random
weights with opus-mt-en-hi's tokenizer, on a small split made by the pipeline.

* killed at its first checkpoint and retried, it resumes there and ends as a run never
  killed does; it registers the whole model, with no parent version;
* its report compares the base, the split's newest adapter and itself, decoded greedily;
* it is not offered in chat (rule 6), and can be added to the adapter's report.

Skipped when the base is not pulled; nothing is downloaded.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.db.models import EvalReport  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.pretrained.status import models_dir  # noqa: E402
from stratal.registry import store  # noqa: E402
from stratal.runtime.context import CRASH_AT_ENV  # noqa: E402
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.parallel import parallel_split  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402
from stratal.translate.seq2seq_config import scratch_size  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

BASE = "opus-mt-en-hi"
COMMON = {
    "batch_size": 4,
    "seed": 7,
    "max_tokens": 32,
    "validate_every_steps": 50,
    "checkpoint_every_steps": 100,
    "checkpoint_every_s": 3600,
    "warmup_steps": 10,
}
SCRATCH = {**COMMON, "method": "scratch", "layers": 1, "width": 128, "heads": 2, "epochs": 8}


@pytest.fixture
def marian() -> Iterator[None]:
    model = get_model(BASE)
    pulled = Path("/data/models") / BASE / model.revision
    if not (pulled / STAMP).is_file():
        pytest.skip(f"{BASE} is not pulled")
    folder = model_dir(models_dir(get_settings().data_dir), model)
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(pulled, target_is_directory=True)
    yield
    folder.unlink()


def _go(api: PipelineApi, runner: Runner) -> None:
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()


def _run(api: PipelineApi, runner: Runner, version: str, settings: dict[str, Any]) -> str:
    response = api.client.post(
        "/api/v1/jobs", json={"kind": "train", "dataset_version": version, "seq2seq": settings}
    )
    assert response.status_code == 202, response.text
    _go(api, runner)
    return str(response.json()["id"])


def _version(job_id: str) -> Any:
    with Session(get_engine(), expire_on_commit=False) as session:
        row = store.run_version(session, job_id)
        assert row is not None
        return row


@pytest.mark.usefixtures("marian")
def test_EVAL_1_4_a_scratch_run_resumes_registers_and_reports(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-tiny")
    lora = _run(api, runner, split, {**COMMON, "epochs": 1})
    assert runner.job(lora)["state"] == "completed"
    adapter = _version(lora).id

    straight = _run(api, runner, split, SCRATCH)
    assert runner.job(straight)["state"] == "completed", runner.job(straight)

    monkeypatch.setenv(CRASH_AT_ENV, "seq2seq:substage:checkpoint")
    killed = _run(api, runner, split, SCRATCH)
    assert runner.job(killed)["state"] == "failed", "killed after its first checkpoint"
    monkeypatch.delenv(CRASH_AT_ENV)
    assert api.client.post(f"/api/v1/jobs/{killed}/retry").status_code == 202
    _go(api, runner)
    assert runner.job(killed)["state"] == "completed"
    said = [str(e["message"]) for e in runner.events(killed)]
    assert any("Resuming at step 100 of 128" in m for m in said)
    assert any(m.startswith("Building a ") and "from random weights" in m for m in said)

    row, expected = _version(killed), _version(straight)
    assert [h["step"] for h in row.history] == [50, 100, 128], "no base to measure"
    assert [h["val_loss"] for h in row.history] == pytest.approx(
        [h["val_loss"] for h in expected.history], abs=1e-3
    )
    assert row.history[-1]["val_loss"] < row.history[0]["val_loss"]
    assert row.weights_kind == "full" and row.parent_version_id is None and not row.base_model
    folder = get_settings().data_dir / str(row.weights_path)
    assert sorted(p.name for p in folder.iterdir()) == [
        "config.json",
        "model.safetensors",
        "run.json",
    ]
    saved = json.loads((folder / "config.json").read_text())
    assert saved["parameters"] == scratch_size(saved["vocab"], 1, 128).parameters
    assert (saved["tokenizer"], saved["tokenizer_revision"]) == (BASE, get_model(BASE).revision)

    with Session(get_engine()) as session:
        report = session.scalars(
            select(EvalReport).where(EvalReport.model_version_id == row.id)
        ).one()
        body = dict(report.report)
    assert [(s["name"], s["kind"], s["decoding"]) for s in body["systems"]] == [
        ("base", "base", "beam 4"),
        (adapter, "adapter", "beam 4"),
        (row.id, "scratch", "greedy"),
    ]

    listed = api.client.get("/api/v1/translate/adapters", params={"source": "en", "target": "hi"})
    assert [a["version_id"] for a in listed.json()["items"]] == [adapter], "rule 6"
    offered = api.client.get(f"/api/v1/model-versions/{adapter}/report-systems").json()
    # Retention kept only the lineage's latest weights (REG-2.2), so only that one is offered.
    assert [(o["version_id"], o["kind"]) for o in offered] == [(row.id, "scratch")]
    added = api.client.post(f"/api/v1/model-versions/{adapter}/reports", json={"others": [row.id]})
    assert added.status_code == 202, added.text
    api.queued.clear()
    itself = api.client.post(
        f"/api/v1/model-versions/{adapter}/reports", json={"others": [adapter]}
    )
    assert itself.status_code == 422
