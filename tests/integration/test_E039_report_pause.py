# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and sacreBLEU are installed only in the GPU image.
"""E-039 guard: a translation report asked to pause (as the heat guard does, RUN-1.6) pauses,
and resumed it completes, instead of ending cancelled with nothing stored.

A tiny LoRA run of the pulled opus-mt-en-hi queues its report (TRANS-1.2 rule 24); the hook
:mod:`stratal.testing.compare_pause_at` asks that report to pause before its second
system; resumed, it reuses the first system's translations, and leaves nothing behind once
the report is stored.
Skipped when opus-mt-en-hi is not pulled. Markers ``integration`` and ``torch``.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.db.models import EvalReport, Job  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.pretrained.status import models_dir  # noqa: E402
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.parallel import parallel_split  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

BASE = "opus-mt-en-hi"
HOOK = "stratal.testing.compare_pause_at"
CONFIG = {
    "batch_size": 4,
    "epochs": 1,
    "seed": 7,
    "learning_rate": 5e-4,
    "warmup_steps": 2,
    "max_tokens": 32,
    "validate_every_steps": 50,
    "checkpoint_every_steps": 100,
    "checkpoint_every_s": 3600,
}


@pytest.fixture
def marian() -> Iterator[Path]:
    model = get_model(BASE)
    pulled = Path("/data/models") / BASE / model.revision
    if not (pulled / STAMP).is_file():
        pytest.skip(f"{BASE} is not pulled")
    folder = model_dir(models_dir(get_settings().data_dir), model)
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(pulled, target_is_directory=True)
    yield folder
    folder.unlink()


@pytest.mark.usefixtures("marian")
def test_E039_a_report_asked_to_pause_pauses_and_resumed_completes(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-e039")
    monkeypatch.setenv("STRATAL_EXTRA_STAGES", os.environ["STRATAL_EXTRA_STAGES"] + "," + HOOK)
    monkeypatch.setenv("STRATAL_TEST_COMPARE_PAUSE", str(tmp_path / "paused-once"))
    response = api.client.post(
        "/api/v1/jobs", json={"kind": "train", "dataset_version": split, "seq2seq": CONFIG}
    )
    assert response.status_code == 202, response.text
    run_id = str(response.json()["id"])
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()  # the run, then the report it queues
    runner.collect()
    assert runner.job(run_id)["state"] == "completed"
    with Session(get_engine()) as session:
        report_id = session.scalars(
            select(Job.id).where(Job.kind == "report").order_by(Job.created_at.desc())
        ).first()
    assert report_id is not None and (tmp_path / "paused-once").read_text() == report_id
    assert runner.job(report_id)["state"] == "paused", "a pause is not a cancel (E-039)"
    said = " ".join(str(e["message"]) for e in runner.events(report_id))
    assert "paused at a safe point" in said and "stopped at a safe point on request" not in said

    assert api.client.post(f"/api/v1/jobs/{report_id}/resume").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(report_id)["state"] == "completed"
    said = [str(e["message"]) for e in runner.events(report_id)]
    assert sum("Translating 8 test pairs · system 1 of 2" in m for m in said) == 1, said
    assert any(m.startswith("Reusing system 1 of 2") for m in said), said
    assert not (get_settings().data_dir / "jobs" / report_id / "report").exists()
    with Session(get_engine()) as session:
        stored = session.scalars(
            select(EvalReport).where(EvalReport.kind == "translate_compare")
        ).all()
    assert len(stored) == 1 and stored[0].report["pairs"] == 8
