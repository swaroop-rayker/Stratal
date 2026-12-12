# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""TRANS-1.2 through the API, against the real database (ADR-0028 rules 15 to 18, 22, 30):
a seq2seq request on a parallel-text split, what it resolves to, what it refuses, SCR-09's
estimate and form, and the endpoints that list adapters and build the report.

The base is marked as pulled (its stamp and ``config.json``), with no weights: nothing here
runs a model. The run itself is ``test_TRANS_1_2_seq2seq_run.py``, on the card.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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

MARIAN_CONFIG = {"d_model": 512, "encoder_layers": 6, "decoder_layers": 6}


def _base_folder(name: str = "opus-mt-en-hi") -> Path:
    return model_dir(models_dir(get_settings().data_dir), get_model(name))


@pytest.fixture
def stamped_marian() -> Iterator[Path]:
    """opus-mt-en-hi marked as pulled in the test's data folder (no weights)."""
    folder = _base_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": "opus-mt-en-hi"}), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(MARIAN_CONFIG), encoding="utf-8")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _post(client: TestClient, version: str, **seq2seq: Any) -> Any:
    return client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": version, "seq2seq": seq2seq},
    )


@pytest.mark.usefixtures("stamped_marian")
def test_TRANS_1_2_a_run_is_one_gpu_stage_with_its_base_and_direction(
    runner: Runner, tmp_path: Path
) -> None:
    split = parallel_split(runner, tmp_path, "pairs-run")
    client = TestClient(create_app())
    made = _post(client, split, batch_size=8, epochs=2)
    assert made.status_code == 202, made.text
    job = made.json()
    assert job["kind"] == "train" and [s["name"] for s in job["stages"]] == ["seq2seq"]
    assert job["stages"][0]["queue"] == "gpu"
    with Session(get_engine()) as session:
        stage = session.query(JobStage).filter_by(job_id=job["id"]).one()
        config = dict(stage.config)
    assert config["base"] == "opus-mt-en-hi" and config["family"] == "marian"
    assert (config["source_lang"], config["target_lang"], config["prefix"]) == ("en", "hi", "")
    assert config["split_version_id"] == split and isinstance(config["seed"], int)
    assert (config["batch_size"], config["epochs"], config["rank"]) == (8, 2, 16)


@pytest.mark.usefixtures("stamped_marian")
def test_TRANS_1_2_the_estimate_and_the_form(runner: Runner, tmp_path: Path) -> None:
    split = parallel_split(runner, tmp_path, "pairs-estimate")
    client = TestClient(create_app())
    found = client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": split, "seq2seq": {"batch_size": 16}},
    )
    assert found.status_code == 200, found.text
    estimate = found.json()["seq2seq"]
    assert estimate["trainable_parameters"] == 1_179_648  # rank 16 on 72 projections of 512
    assert (estimate["train_rows"], estimate["validation_rows"], estimate["test_rows"]) == (
        64,
        8,
        8,
    )
    assert estimate["steps"] == 4 and estimate["vram_estimate_mb"] == 2700.0
    assert (estimate["source_lang"], estimate["target_lang"]) == ("en", "hi")
    assert found.json()["lineage"]["name"] == "MarianMT en→hi · LoRA · pairs-estimate"
    schema = client.get("/api/v1/config/schemas/seq2seq").json()
    assert schema["properties"]["batch_size"]["maximum"] == 16
    assert schema["properties"]["rank"]["default"] == 16


def test_TRANS_1_2_refusals(runner: Runner, tmp_path: Path) -> None:
    """Rule 16: a parallel-text split only; a direction with a MarianMT base; a pulled base."""
    client = TestClient(create_app())
    english_hindi = parallel_split(runner, tmp_path, "pairs-unpulled")
    shutil.rmtree(_base_folder(), ignore_errors=True)
    unpulled = _post(client, english_hindi)
    assert unpulled.status_code == 422, unpulled.text
    assert unpulled.json()["errors"][0]["loc"][-2:] == ["seq2seq", "dataset_version"]
    assert "Download opus-mt-en-hi first" in unpulled.json()["detail"]

    hindi_kannada = parallel_split(runner, tmp_path, "pairs-hi-kn", langs=("hi", "kn"))
    refused = _post(client, hindi_kannada)
    assert refused.status_code == 422 and "no MarianMT base" in refused.json()["detail"]

    raw = client.get(f"/api/v1/versions/{english_hindi}/lineage").json()["ancestors"][-1]
    assert raw["stage"] == "ingest"
    not_split = _post(client, raw["version_id"])
    assert not_split.status_code == 422 and "split of parallel text" in not_split.json()["detail"]

    too_big = client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": english_hindi, "seq2seq": {"batch_size": 32}},
    )
    assert too_big.status_code == 422


@pytest.mark.usefixtures("stamped_marian")
def test_TRANS_1_2_no_adapters_yet_and_no_report_for_a_non_adapter(
    runner: Runner, tmp_path: Path
) -> None:
    del runner, tmp_path
    client = TestClient(create_app())
    listed = client.get("/api/v1/translate/adapters", params={"source": "en", "target": "hi"})
    assert listed.status_code == 200 and listed.json() == {"items": []}
    none = client.get("/api/v1/translate/adapters", params={"source": "hi", "target": "kn"})
    assert none.json() == {"items": []}
    refused = client.post("/api/v1/model-versions/mv_000000000000/reports")
    assert refused.status_code in (404, 422)
