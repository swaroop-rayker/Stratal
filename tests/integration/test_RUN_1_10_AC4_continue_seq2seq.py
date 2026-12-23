# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and sacreBLEU are installed only in the GPU image.
"""RUN-1.10.AC4 and ADR-0028 Addendum C on the card, with the pulled opus-mt-en-hi:

* a LoRA run continues an adapter trained here: it starts where the adapter ended (its first
  validation loss is the adapter's last), keeps the adapter's rank and targets, registers with
  it as parent, and its report compares the base, the adapter and the new one;
* a continuation that would change a locked setting, or names no adapter, is refused at its
  field;
* the new settings run: feed-forward targets (their trainable count is the estimate's), label
  smoothing, accumulation and a linear schedule.

Skipped when opus-mt-en-hi is not pulled. Markers ``integration`` and ``torch``.
"""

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
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.parallel import parallel_split  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

BASE = "opus-mt-en-hi"
CONFIG = {
    "batch_size": 4,
    "epochs": 2,
    "seed": 7,
    "learning_rate": 5e-4,
    "warmup_steps": 4,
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


def _run(api: PipelineApi, runner: Runner, split: str, **extra: Any) -> ModelVersion:
    response = api.client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": split, "seq2seq": {**CONFIG, **extra}},
    )
    assert response.status_code == 202, response.text
    job_id = str(response.json()["id"])
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()  # the run, then its report
    runner.collect()
    assert runner.job(job_id)["state"] == "completed", runner.job(job_id)
    with Session(get_engine()) as session:
        version = store.run_version(session, job_id)
        assert version is not None and version.state == "trained"
        session.expunge(version)
        return version


def _refused(api: PipelineApi, split: str, **seq2seq: Any) -> list[Any]:
    response = api.client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": split, "seq2seq": {**CONFIG, **seq2seq}},
    )
    assert response.status_code == 422, response.text
    return [e["loc"] for e in response.json()["errors"]]


@pytest.mark.usefixtures("marian")
def test_RUN_1_10_AC4_a_seq2seq_lora_continues_an_adapter(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-continue")
    first = _run(api, runner, split, rank=8, alpha=16)

    assert _refused(api, split, init_from=first.id, rank=16) == [["seq2seq", "rank"]]
    assert _refused(api, split, init_from="mv_000000000000") == [["seq2seq", "init_from"]]
    assert _refused(api, split, method="scratch", init_from=first.id)

    continued = {**CONFIG, "init_from": first.id}
    estimate = api.client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": split, "seq2seq": continued},
    )
    assert estimate.status_code == 200, estimate.text
    assert estimate.json()["parent_version_id"] == first.id

    second = _run(api, runner, split, init_from=first.id, epochs=1)
    assert second.parent_version_id == first.id and second.lineage_id == first.lineage_id
    config, metrics = second.config or {}, second.metrics or {}
    assert (config["rank"], config["alpha"], config["target_modules"]) == (
        8, 16, ["self_attn", "cross_attn"],
    )  # fmt: skip
    started = float(metrics["start_val_loss"])
    assert started == pytest.approx(float((first.metrics or {})["val_loss"]), abs=1e-4)
    assert started < float(metrics["base_val_loss"])
    with Session(get_engine()) as session:
        report = session.scalars(
            select(EvalReport).where(
                EvalReport.kind == "translate_compare", EvalReport.model_version_id == second.id
            )
        ).one()
        names = [s["name"] for s in report.report["systems"]]
    assert names == ["base", first.id, second.id]

    # ADR-0028 C2: the bases list both adapters in their lineage, newest first, as SCR-09's
    # step 1 offers them to continue.
    listed = api.client.get("/api/v1/fine-tune/bases").json()["items"]
    marian = next(b for b in listed if b["name"] == "opus-mt-en-hi")
    versions = [v["version_id"] for lin in marian["lineages"] for v in lin["versions"]]
    assert versions[:2] == [second.id, first.id]
    shown = next(
        v for lin in marian["lineages"] for v in lin["versions"] if v["version_id"] == second.id
    )
    assert (shown["rank"], shown["metric"], shown["parent_version_id"]) == (8, "val_loss", first.id)


@pytest.mark.usefixtures("marian")
def test_TRANS_1_2_C10_new_settings_run(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-settings")
    settings = {
        "target_modules": ["self_attn", "cross_attn", "feed_forward"],
        "label_smoothing": 0.1,
        "accumulate": 2,
        "schedule": "linear",
        "weight_decay": 0.01,
    }
    estimate = api.client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": split, "seq2seq": {**CONFIG, **settings}},
    )
    assert estimate.status_code == 200, estimate.text
    assert estimate.json()["trainable_parameters"] == 2_162_688
    version = _run(api, runner, split, **settings)
    metrics = version.metrics or {}
    assert metrics["trainable_parameters"] == 2_162_688
    assert float(metrics["val_loss"]) < float(metrics["base_val_loss"])
    assert (version.config or {})["accumulate"] == 2
