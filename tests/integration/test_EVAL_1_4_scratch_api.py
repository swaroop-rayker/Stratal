# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""EVAL-1.4 through the API, against the real database (ADR-0028 rules 25 and 29): what a
scratch request resolves to and its estimate. No model runs; the run itself is
``test_EVAL_1_4_scratch_run.py``, on the card."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stratal.api.app import create_app
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import JobStage
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.testing.harness import Runner
from stratal.testing.parallel import parallel_split

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


@pytest.fixture
def stamped_marian() -> Iterator[None]:
    folder = model_dir(models_dir(get_settings().data_dir), get_model("opus-mt-en-hi"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": "opus-mt-en-hi"}), encoding="utf-8")
    (folder / "config.json").write_text(
        json.dumps({"vocab_size": 61_950, "pad_token_id": 61_949}), encoding="utf-8"
    )
    yield
    shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.usefixtures("stamped_marian")
def test_EVAL_1_4_the_estimate_and_the_job(runner: Runner, tmp_path: Path) -> None:
    split = parallel_split(runner, tmp_path, "pairs-scratch")
    client = TestClient(create_app())
    body = {"kind": "train", "dataset_version": split, "seq2seq": {"method": "scratch"}}
    found = client.post("/api/v1/jobs/validate", json=body)
    assert found.status_code == 200, found.text
    estimate = found.json()["seq2seq"]
    assert estimate["method"] == "scratch" and estimate["vocab"] == 61_950
    assert estimate["trainable_parameters"] == 23_364_096
    assert estimate["embedding_parameters"] == 15_859_200
    assert estimate["steps"] == 20 and estimate["vram_estimate_mb"] == 2800.0  # 64 pairs, 5 epochs
    assert found.json()["lineage"]["name"] == "Seq2seq from scratch · pairs-scratch"

    made = client.post("/api/v1/jobs", json=body)
    assert made.status_code == 202, made.text
    with Session(get_engine()) as session:
        config = dict(session.query(JobStage).filter_by(job_id=made.json()["id"]).one().config)
    assert (config["method"], config["learning_rate"], config["epochs"]) == ("scratch", 7e-4, 5)
    assert config["base"] == "opus-mt-en-hi" and isinstance(config["seed"], int)

    wrong = client.post(
        "/api/v1/jobs/validate", json={**body, "seq2seq": {"method": "scratch", "heads": 3}}
    )
    assert wrong.status_code == 422 and wrong.json()["errors"][0]["loc"][-1] == "heads"
    assert client.get("/api/v1/model-versions/mv_000000000000/report-systems").json() == []
