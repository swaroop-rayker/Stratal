"""LABEL-1.7 (ADR-0025 rule 19): the caption comparison as a job, against the real PostgreSQL
and Redis, with CLIP's text tower and the owner's statistics as fakes."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from stratal.api.app import create_app
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Derivation, EvalReport
from stratal.mon.events import utc_now
from stratal.purge.sweep import sweep
from stratal.storage.derivations import KIND_CLIP_IMAGE, KIND_CLIP_TEXT
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi as Api
from stratal.testing.synthetic import make_image_folder

pytestmark = pytest.mark.integration


@pytest.fixture
def refined(runner: Runner, fake_units: None, tmp_path: Path) -> str:
    source = str(make_image_folder(tmp_path / "src", valid=8, corrupt=1).root)
    job = Api(runner).run(
        {
            "dataset": "m13compare",
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}, "refine": {}},
            "until_stage": "refine",
        }
    )
    assert job["state"] == "completed", job
    return str(job["output_version_id"])


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _compare(runner: Runner, version_id: str) -> dict[str, Any]:
    api = Api(runner)
    answer = api.client.post(
        f"/api/v1/versions/{version_id}/reports", json={"kind": "caption_compare"}
    )
    assert answer.status_code == 202, answer.text
    runner.queue.extend(api.queued)
    runner.run_queued()
    runner.collect()
    return runner.job(answer.json()["id"])


def test_LABEL_1_7_the_report_is_built_by_a_job_and_read_back(
    runner: Runner, refined: str, client: TestClient
) -> None:
    missing = client.get(f"/api/v1/versions/{refined}/reports/latest?kind=caption_compare")
    assert missing.status_code == 404 and "no caption_compare report" in missing.json()["detail"]
    job = _compare(runner, refined)
    assert job["state"] == "completed", job
    assert [s["name"] for s in job["stages"]] == ["caption_compare"]
    assert job["output_version_id"] == refined, "a report makes no version"
    body = client.get(f"/api/v1/versions/{refined}/reports/latest?kind=caption_compare").json()
    assert body["kind"] == "caption_compare" and body["job_id"] == job["id"]
    report = body["report"]
    assert report["rows"]["compared"] == 8 and report["comparison"]["rows"] == 8
    assert report["comparison"]["mean_raw"] > report["comparison"]["mean_refined"], (
        "the fakes' raw captions point the way their images do"
    )
    assert report["largest"]["worsened"] and report["texts"]["distinct"] > 0
    with Session(get_engine()) as session:
        rows = session.scalars(select(EvalReport).where(EvalReport.kind == "caption_compare")).all()
        assert [r.version_id for r in rows] == [refined]


def test_LABEL_1_7_only_a_refine_version_is_compared(refined: str, client: TestClient) -> None:
    parent = client.get(f"/api/v1/versions/{refined}").json()["parent_version_id"]
    answer = client.post(f"/api/v1/versions/{parent}/reports", json={"kind": "caption_compare"})
    assert answer.status_code == 422
    assert "needs a refine version" in answer.text


def test_LABEL_1_7_no_vectors_fails_with_its_code(runner: Runner, refined: str) -> None:
    with Session(get_engine()) as session, session.begin():
        session.execute(delete(Derivation).where(Derivation.kind == KIND_CLIP_IMAGE))
    job = _compare(runner, refined)
    assert job["state"] == "failed" and job["error"]["code"] == "no_image_embeddings", job


def test_DATA_3_6_a_sweep_keeps_the_text_vectors(runner: Runner, refined: str) -> None:
    _compare(runner, refined)
    engine = get_engine()

    def cached() -> int:
        with Session(engine) as session:
            kind = Derivation.kind == KIND_CLIP_TEXT
            return len(session.scalars(select(Derivation.input_hash).where(kind)).all())

    before = cached()
    assert before > 0

    def quiet(**fields: object) -> None: ...

    sweep(engine, get_settings().data_dir, quiet, started=utc_now())
    assert cached() == before
