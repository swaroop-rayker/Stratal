# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and sacreBLEU are installed only in the GPU image.
"""ADR-0028 Addendum D on the card:

* D1-D5: a LoRA run on NLLB-200 for a split's pair: its base in bf16, its language codes,
  batch 4 by default; it registers on NLLB's base, its report compares NLLB with and
  without the adapter, and chat's adapter menu leaves it out (D5);
* D7, RUN-1.10.AC4: the seq2seq model from scratch continues from its own weights: it starts
  at the parent's validation loss, keeps its structure, and is listed under "Trained here".

Skipped when a base is not pulled. Markers ``integration`` and ``torch``.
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

COMMON = {
    "seed": 7,
    "max_tokens": 32,
    "validate_every_steps": 50,
    "checkpoint_every_steps": 100,
    "checkpoint_every_s": 3600,
    "warmup_steps": 4,
}
SCRATCH = {
    **COMMON,
    "method": "scratch",
    "batch_size": 4,
    "layers": 1,
    "width": 128,
    "heads": 2,
    "epochs": 3,
}


def _link(name: str) -> Iterator[None]:
    model = get_model(name)
    pulled = Path("/data/models") / name / model.revision
    if not (pulled / STAMP).is_file():
        pytest.skip(f"{name} is not pulled")
    folder = model_dir(models_dir(get_settings().data_dir), model)
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(pulled, target_is_directory=True)
    yield
    folder.unlink()


@pytest.fixture
def marian() -> Iterator[None]:
    yield from _link("opus-mt-en-hi")


@pytest.fixture
def nllb() -> Iterator[None]:
    yield from _link("nllb-200-distilled-600m")


def _validate(api: PipelineApi, split: str, seq2seq: dict[str, Any]) -> Any:
    return api.client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": split, "seq2seq": seq2seq},
    )


def _run(api: PipelineApi, runner: Runner, split: str, seq2seq: dict[str, Any]) -> ModelVersion:
    response = api.client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": split, "seq2seq": seq2seq},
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


@pytest.mark.usefixtures("nllb")
def test_TRANS_1_2_D1_an_nllb_lora_runs_and_reports(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-nllb", train=32)
    request = {**COMMON, "family": "nllb", "epochs": 1}

    estimate = _validate(api, split, request)
    assert estimate.status_code == 200, estimate.text
    assert estimate.json()["trainable_parameters"] == 4_718_592
    assert estimate.json()["seq2seq"]["vram_estimate_mb"] == pytest.approx(4490, abs=1)
    too_big = _validate(api, split, {**request, "batch_size": 8})
    assert too_big.status_code == 422, too_big.text

    version = _run(api, runner, split, request)
    config, metrics = version.config or {}, version.metrics or {}
    assert (config["family"], config["base"], config["batch_size"]) == (
        "nllb", "nllb-200-distilled-600m", 4,
    )  # fmt: skip
    assert (version.base_model or "").startswith("nllb-200-distilled-600m@")
    assert version.weights_kind == "adapter"
    assert metrics["trainable_parameters"] == 4_718_592
    assert float(metrics["val_loss"]) > 0 and float(metrics["base_val_loss"]) > 0
    with Session(get_engine()) as session:
        report = session.scalars(
            select(EvalReport).where(
                EvalReport.kind == "translate_compare", EvalReport.model_version_id == version.id
            )
        ).one()
        names = [s["name"] for s in report.report["systems"]]
        assert report.report["base"] == "nllb-200-distilled-600m"
    assert names == ["base", version.id]

    menu = api.client.get("/api/v1/translate/adapters", params={"source": "en", "target": "hi"})
    assert menu.status_code == 200, menu.text
    assert version.id not in str(menu.json()), "D5: chat offers MarianMT adapters only"

    listed = api.client.get("/api/v1/fine-tune/bases").json()["items"]
    base = next(b for b in listed if b["name"] == "nllb-200-distilled-600m")
    assert {m["method"]: m["allowed"] for m in base["methods"]} == {"lora": True, "qlora": False}
    assert "22.55" in base["note"] and len(base["languages"]) == 202
    shown = [v["version_id"] for lin in base["lineages"] for v in lin["versions"]]
    assert shown == [version.id]


@pytest.mark.usefixtures("marian")
def test_RUN_1_10_AC4_D7_a_model_from_scratch_continues(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    split = parallel_split(runner, tmp_path, "pairs-scratch-continue")
    first = _run(api, runner, split, SCRATCH)

    refused = _validate(api, split, {**SCRATCH, "init_from": first.id, "layers": 2})
    assert refused.status_code == 422, refused.text
    assert [e["loc"] for e in refused.json()["errors"]] == [["seq2seq", "layers"]]
    not_scratch = _validate(api, split, {**COMMON, "batch_size": 4, "init_from": first.id})
    assert not_scratch.status_code == 422
    assert [e["loc"] for e in not_scratch.json()["errors"]] == [["seq2seq", "init_from"]]

    second = _run(api, runner, split, {**SCRATCH, "init_from": first.id, "epochs": 1})
    assert second.parent_version_id == first.id and second.lineage_id == first.lineage_id
    started = float((second.metrics or {})["start_val_loss"])
    assert started == pytest.approx(float((first.metrics or {})["val_loss"]), abs=1e-3)

    listed = api.client.get("/api/v1/fine-tune/bases").json()["items"]
    trained = [b for b in listed if b["group"] == "trained"]
    mine = next(b for b in trained if b["name"] == first.lineage_id)
    assert mine["family"] == "scratch" and mine["directions"] == [["en", "hi"]]
    assert mine["methods"][0]["method"] == "continue" and mine["methods"][0]["shape"] == "scratch"
    assert [v["version_id"] for v in mine["lineages"][0]["versions"]] == [second.id, first.id]
