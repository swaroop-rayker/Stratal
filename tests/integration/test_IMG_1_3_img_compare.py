# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and bitsandbytes are installed only in the GPU image.
"""IMG-1.3 end to end (OC-19, ADR-0026 rules 22–25): a completed LoRA run queues its
before/after report by itself; the report generates each test caption with each seed, base
and LoRA, scores them (here with a colour-and-hash fake CLIP; the statistics are the real
``compare_generations``), and is stored on the adapter with its grid. Built again on
demand; refused for anything but an adapter.

The "pulled" SD 1.5 is the tiny pipeline of :mod:`stratal.testing.tiny_sd`. Skipped when
``sd-1.5`` is not pulled. Markers ``integration`` and ``torch``.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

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
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402
from stratal.testing.synthetic import make_image_folder  # noqa: E402
from stratal.testing.tiny_sd import save_tiny_sd  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

PULLED = Path("/data/models/sd-1.5")


@pytest.fixture
def tiny_sd() -> Iterator[Path]:
    model = get_model("sd-1.5")
    real = PULLED / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("sd-1.5 is not pulled; its tokenizer is needed")
    folder = save_tiny_sd(model_dir(models_dir(get_settings().data_dir), model), real)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _run(api: PipelineApi, runner: Runner) -> None:
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()


def test_IMG_1_3_a_lora_run_reports_before_and_after(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    del tiny_sd
    api = PipelineApi(runner)
    source = str(make_image_folder(tmp_path / "src", valid=20, corrupt=0).root)
    pipeline = api.run(
        {
            "dataset": "lora-report",
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    split = next(s["output_version_id"] for s in pipeline["stages"] if s["name"] == "split")
    response = api.client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "lora": {
                "epochs": 1,
                "seed": 3,
                "validate_every_steps": 50,
                "sample_every_steps": 0,
                "learning_rate": 1e-3,
            },
        },
    )
    assert response.status_code == 202, response.text
    train_job = response.json()["id"]
    _run(api, runner)  # the run, then the report it queued
    assert runner.job(train_job)["state"] == "completed"
    with Session(get_engine()) as session:
        adapter = store.run_version(session, train_job)
        assert adapter is not None
        adapter_id = adapter.id
        rows = list(
            session.scalars(select(EvalReport).where(EvalReport.model_version_id == adapter_id))
        )
    assert len(rows) == 1, "queued by itself after the run (rule 22)"
    report = rows[0].report
    assert rows[0].kind == "img_compare" and rows[0].version_id == split
    prompts = len(report["prompts"])
    assert prompts >= 1 and report["seeds"] == [0, 1]
    assert (
        report["to_prompt"]["pairs"] == 2 * prompts and report["to_photo"]["pairs"] == 2 * prompts
    )
    t = report["to_prompt"]
    assert t["better"] + t["same"] + t["worse"] == t["pairs"]
    assert t["ci_low"] <= t["mean_difference"] <= t["ci_high"]
    assert (
        report["settings"]["scheduler"] == "dpm_solver_pp" and "not independent" in report["note"]
    )
    assert (get_settings().data_dir / report["grid"]).is_file()

    listed = api.client.get(f"/api/v1/model-versions/{adapter_id}/reports").json()["items"]
    assert [r["id"] for r in listed] == [rows[0].id] and listed[0]["model_version_id"] == adapter_id
    grid = api.client.get(f"/api/v1/reports/{rows[0].id}/grid.jpg")
    assert grid.status_code == 200 and grid.headers["content-type"] == "image/jpeg"

    # On demand, with other settings.
    again = api.client.post(
        f"/api/v1/model-versions/{adapter_id}/reports", json={"prompts": 1, "seeds": 2, "seed": 5}
    )
    assert again.status_code == 202, again.text
    _run(api, runner)
    assert runner.job(again.json()["id"])["state"] == "completed"
    latest = api.client.get(f"/api/v1/model-versions/{adapter_id}/reports").json()["items"][0]
    assert latest["report"]["to_prompt"]["pairs"] == 2 and latest["report"]["seeds"] == [5, 6]

    # Anything but an adapter of SD 1.5 is refused.
    base_id = adapter.parent_version_id
    refused = api.client.post(f"/api/v1/model-versions/{base_id}/reports", json={})
    assert refused.status_code == 422, refused.text
