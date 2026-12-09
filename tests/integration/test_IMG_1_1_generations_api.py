"""IMG-1.1 (ADR-0026 rules 1, 2, 8 and 26): ``POST /generations`` and its refusals, against
the real database. Nothing is generated here: the jobs stay queued. The GPU run is in
``test_IMG_1_1_generate.py``.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Generation, JobStage
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi

pytestmark = pytest.mark.integration


def _base_folder() -> Path:
    return model_dir(models_dir(get_settings().data_dir), get_model("sd-1.5"))


@pytest.fixture
def stamped_base() -> Iterator[Path]:
    """``sd-1.5`` marked as pulled in the test's data folder (no weights: nothing runs)."""
    folder = _base_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": "sd-1.5"}), encoding="utf-8")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def no_base() -> None:
    shutil.rmtree(_base_folder(), ignore_errors=True)


@pytest.mark.usefixtures("no_base")
def test_IMG_1_1_without_sd_1_5_a_generation_is_refused(runner: Runner) -> None:
    api = PipelineApi(runner)
    response = api.client.post("/api/v1/generations", json={"prompt": "a red bus"})
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "model_not_pulled"
    assert "models pull sd-1.5" in response.json()["suggested_action"]
    assert api.queued == []


def test_IMG_1_1_a_request_makes_a_queued_gpu_job_and_its_row(
    runner: Runner, stamped_base: Path
) -> None:
    del stamped_base
    api = PipelineApi(runner)
    response = api.client.post(
        "/api/v1/generations", json={"prompt": "a red bus", "images": 2, "seed": 11}
    )
    assert response.status_code == 202, response.text
    body = response.json()
    generation, job = body["generation"], body["job"]
    assert generation["id"].startswith("gen_") and job["kind"] == "generate"
    assert (generation["seed"], generation["images"], generation["steps"]) == (11, 2, 25)
    assert generation["scheduler"] == "dpm_solver_pp"
    assert generation["base_model"] == f"sd-1.5@{get_model('sd-1.5').revision}"
    assert generation["files"] == [] and generation["job_state"] == "queued"
    assert len(api.queued) == 1
    with Session(get_engine()) as session:
        row = session.get(Generation, generation["id"])
        assert row is not None and row.job_id == job["id"]
        stage = session.get(JobStage, (job["id"], 0))
        assert stage is not None and (stage.name, stage.queue) == ("generate", "gpu")
        assert stage.config["seed"] == 11 and stage.config["generation_id"] == row.id
    fetched = api.client.get(f"/api/v1/generations/{generation['id']}").json()
    assert fetched["id"] == generation["id"] and fetched["job_state"] == "queued"
    listed = api.client.get("/api/v1/generations").json()["items"]
    assert [g["id"] for g in listed] == [generation["id"]]
    missing = api.client.get(f"/api/v1/generations/{generation['id']}/images/0")
    assert missing.status_code == 404


def test_IMG_1_1_the_seed_is_drawn_and_stored_when_left_out(
    runner: Runner, stamped_base: Path
) -> None:
    del stamped_base
    api = PipelineApi(runner)
    generation = api.client.post("/api/v1/generations", json={"prompt": "a"}).json()["generation"]
    assert 0 <= generation["seed"] < 2**31


def test_IMG_1_1_another_gpu_job_in_the_way_is_gpu_busy(runner: Runner, stamped_base: Path) -> None:
    del stamped_base
    api = PipelineApi(runner)
    first = api.client.post("/api/v1/generations", json={"prompt": "a"}).json()["job"]["id"]
    second = api.client.post("/api/v1/generations", json={"prompt": "b"})
    assert second.status_code == 409, second.text
    assert second.json()["code"] == "gpu_busy"
    assert first in second.json()["detail"]
    assert len(api.queued) == 1, "nothing is queued behind it (rule 8)"


@pytest.mark.parametrize(
    ("fields", "loc"),
    [
        ({"adapter_version_id": "mv_000000000000"}, ["adapter_version_id"]),
        ({"images": 5}, ["body", "images"]),
        ({"size": 768}, ["body", "size"]),
    ],
    ids=["unknown-adapter", "five-images", "size"],
)
def test_IMG_1_1_bad_fields_are_refused_where_they_are(
    runner: Runner, stamped_base: Path, fields: dict[str, object], loc: list[str]
) -> None:
    del stamped_base
    api = PipelineApi(runner)
    response = api.client.post("/api/v1/generations", json={"prompt": "a", **fields})
    assert response.status_code == 422, response.text
    assert any(e["loc"][-len(loc) :] == loc for e in response.json()["errors"]), response.json()
    assert api.queued == []


def test_IMG_1_1_an_unknown_chat_session_is_not_found(runner: Runner, stamped_base: Path) -> None:
    del stamped_base
    api = PipelineApi(runner)
    response = api.client.post(
        "/api/v1/generations", json={"prompt": "a", "session_id": "cs_000000000000"}
    )
    assert response.status_code == 404
