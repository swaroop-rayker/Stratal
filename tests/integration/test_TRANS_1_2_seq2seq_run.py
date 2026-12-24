# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and sacreBLEU are installed only in the GPU image.
"""TRANS-1.2 end to end on the card (ADR-0028 rules 15 to 24 and 30 to 32; REG-1.3): a LoRA of
the real opus-mt-en-hi on a small parallel-text split made by the pipeline.

* killed at its first checkpoint and retried, it resumes there, registers an adapter of only
  its own files, and its translation report is queued and stored;
* the adapter is served: MarianMT with it merged translates;
* paused at a step and resumed, its validation losses match a run never paused;
* out of memory, it fails with ``gpu_oom`` and a suggestion, and a retry completes.

The base is the pulled opus-mt-en-hi, linked into the test's data folder: nothing is
downloaded. Skipped when it is not pulled. Markers ``integration`` and ``torch``: run in the
GPU image with the stack up.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.db.models import EvalReport, ModelVersion  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.pretrained.status import models_dir  # noqa: E402
from stratal.registry import store  # noqa: E402
from stratal.runtime.context import CRASH_AT_ENV  # noqa: E402
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.parallel import parallel_split  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

BASE = "opus-mt-en-hi"
OOM_MODULE = "stratal.testing.seq2seq_oom"
PAUSE_AT_MODULE = "stratal.testing.seq2seq_pause_at"
PAUSE_AT_ENV = "STRATAL_TEST_SEQ2SEQ_PAUSE_AT"
# 64 train pairs at batch 4: 16 steps an epoch.
CONFIG = {
    "batch_size": 4,
    "epochs": 8,
    "seed": 7,
    "learning_rate": 5e-4,
    "warmup_steps": 10,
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


def _start(api: PipelineApi, runner: Runner, version: str, **extra: Any) -> str:
    response = api.client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": version, "seq2seq": {**CONFIG, **extra}},
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    return str(response.json()["id"])


def _messages(runner: Runner, job_id: str, substage: str) -> list[str]:
    return [str(e["message"]) for e in runner.events(job_id) if e["substage"] == substage]


def _history(job_id: str) -> list[dict[str, Any]]:
    with Session(get_engine()) as session:
        row = store.run_version(session, job_id)
        assert row is not None
        return list(row.history or [])


@pytest.mark.usefixtures("marian")
def test_TRANS_1_2_a_run_resumes_registers_reports_and_serves(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-train")
    monkeypatch.setenv(CRASH_AT_ENV, "seq2seq:substage:checkpoint")  # killed after its first
    job_id = _start(api, runner, split)
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "failed", "killed after its first checkpoint"
    monkeypatch.delenv(CRASH_AT_ENV)
    assert api.client.post(f"/api/v1/jobs/{job_id}/retry").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()  # the run, then the report it queues (rule 24)
    runner.collect()
    assert runner.job(job_id)["state"] == "completed"
    assert any("Resuming at step 100 of 128" in m for m in _messages(runner, job_id, "resume"))
    setup = " ".join(_messages(runner, job_id, "setup"))
    assert "Loading MarianMT en→hi (fp32) + LoRA rank 16" in setup
    assert "Batch 4 · 32 tokens · 128 steps · 1.18 M trainable parameters" in setup
    validated = _messages(runner, job_id, "validate")
    assert validated[0].startswith("Validation loss of the base")

    data = get_settings().data_dir
    model = get_model(BASE)
    with Session(get_engine()) as session:
        row = store.run_version(session, job_id)
        assert row is not None and row.state == "trained" and row.weights_kind == "adapter"
        assert row.base_model == f"{BASE}@{model.revision}"
        base = session.get(ModelVersion, row.parent_version_id)
        assert base is not None and base.weights_kind == "pulled"
        metrics = row.metrics or {}
        assert float(metrics["val_loss"]) < float(metrics["base_val_loss"]), metrics
        adapter_id, folder = row.id, data / str(row.weights_path)
        report = session.scalars(
            select(EvalReport).where(
                EvalReport.kind == "translate_compare", EvalReport.model_version_id == adapter_id
            )
        ).one()
        body = dict(report.report)
    assert sorted(p.name for p in folder.iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "run.json",
    ]
    size = sum(p.stat().st_size for p in folder.iterdir())
    assert size < 10 * 2**20, f"only the adapter: {size} bytes (REG-1.3)"
    assert not list((data / "jobs" / job_id / "checkpoints").glob("ckpt-*"))
    assert body["pairs"] == 8 and [s["name"] for s in body["systems"]] == ["base", adapter_id]
    assert body["systems"][1]["bleu_vs_base"]["verdict"] in ("better", "same", "worse")
    assert body["bleu_signature"].startswith("nrefs:1") and body["examples"] is not None
    run = json.loads((folder / "run.json").read_text())
    assert (run["source_lang"], run["target_lang"], run["family"]) == ("en", "hi", "marian")

    # Served (rule 6): the base with the adapter merged, from the adapter's own files.
    listed = api.client.get("/api/v1/translate/adapters", params={"source": "en", "target": "hi"})
    assert [a["version_id"] for a in listed.json()["items"]] == [adapter_id]
    from stratal.translate.marian import MarianTranslator

    translator = MarianTranslator(BASE, models_dir(data), adapter_dir=folder)
    try:
        assert translator.translate(["Sentence number 5 is here."], 32)[0].strip()
    finally:
        translator.close()

    # On demand, the same report again (rule 30).
    again = api.client.post(f"/api/v1/model-versions/{adapter_id}/reports")
    assert again.status_code == 202, again.text
    assert [s["name"] for s in again.json()["stages"]] == ["translate_compare"]


@pytest.mark.usefixtures("marian")
def test_TRANS_1_2_a_paused_run_resumes_and_matches_one_never_paused(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-pause")
    long = {"checkpoint_every_steps": 100_000}
    straight = _start(api, runner, split, **long)
    runner.run_queued()
    runner.collect()
    assert runner.job(straight)["state"] == "completed"

    monkeypatch.setenv("STRATAL_EXTRA_STAGES", PAUSE_AT_MODULE)
    paused = _start(api, runner, split, **long)
    monkeypatch.setenv(PAUSE_AT_ENV, f"{paused}:50")  # a chunk ends at a validation step
    runner.run_queued()
    runner.collect()
    assert runner.job(paused)["state"] == "paused"
    said = " ".join(_messages(runner, paused, "pause"))
    assert re.search(r"Paused at step 50 of 128", said), said
    monkeypatch.delenv(PAUSE_AT_ENV)
    monkeypatch.delenv("STRATAL_EXTRA_STAGES")
    assert api.client.post(f"/api/v1/jobs/{paused}/resume").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(paused)["state"] == "completed"
    assert any("Resuming at step 50 of 128" in m for m in _messages(runner, paused, "resume"))
    expected, got = _history(straight), _history(paused)
    assert [h["step"] for h in got] == [h["step"] for h in expected]
    assert [h["val_loss"] for h in got] == pytest.approx(
        [h["val_loss"] for h in expected], abs=1e-4
    )


@pytest.mark.usefixtures("marian")
def test_TRANS_1_2_out_of_memory_fails_cleanly_and_a_retry_completes(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-oom")
    monkeypatch.setenv("STRATAL_EXTRA_STAGES", OOM_MODULE)
    job_id = _start(api, runner, split, epochs=1)
    runner.run_queued()
    runner.collect()
    job = runner.job(job_id)
    assert job["state"] == "failed"
    error = job["stages"][0]["error"]
    assert error["code"] == "gpu_oom" and "batch_size 8" in error["suggested_action"]
    monkeypatch.delenv("STRATAL_EXTRA_STAGES")
    assert api.client.post(f"/api/v1/jobs/{job_id}/retry").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "completed"
