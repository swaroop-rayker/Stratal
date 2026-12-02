"""LABEL-1.6 in the pipeline (ADR-0025 rules 13 to 16), against the real PostgreSQL and Redis:
the optional refine stage between filter and split, as jobs, with the LLM and the owner's loop
as fakes. The real LLM is checked live."""

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.api.app import create_app
from stratal.core.settings import get_settings
from stratal.data import registry
from stratal.db.engine import get_engine
from stratal.db.models import Derivation, Job, JobStage
from stratal.purge.plan import PurgeRequest, build_plan
from stratal.purge.sweep import sweep
from stratal.registry.retention import InUse
from stratal.storage.derivations import KIND_REFINED_CAPTION
from stratal.storage.manifest import STATUS_ACCEPTED
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi as Api
from stratal.testing.synthetic import make_image_folder

pytestmark = pytest.mark.integration
NOTHING_IN_USE = InUse(reasons={})


@pytest.fixture
def fakes(fake_units: None) -> None:
    """The owner's units, the models and the LLM as fakes."""


def _rows(version_id: str) -> dict[str, dict[str, Any]]:
    with Session(get_engine()) as session:
        return {
            r["row_key"]: r
            for r in registry.load_version(session, get_settings().data_dir, version_id)
        }


def _request(tmp_path: Path, slug: str, **stages: Any) -> dict[str, Any]:
    source = str(make_image_folder(tmp_path / "src", valid=8, corrupt=1).root)
    return {
        "dataset": slug,
        "source": {"path": source},
        "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}, **stages},
    }


def _names(job: dict[str, Any]) -> list[str]:
    return [s["name"] for s in job["stages"]]


def test_LABEL_1_6_refine_runs_only_when_asked_for(
    runner: Runner, fakes: None, tmp_path: Path
) -> None:
    job = Api(runner).run(_request(tmp_path, "m13plain"))
    assert job["state"] == "completed", job
    assert _names(job) == [
        "ingest",
        "clean",
        "preprocess",
        "label",
        "filter",
        "split",
        "evaluate",
    ]


def test_LABEL_1_6_a_pipeline_refines_then_splits_and_reports(
    runner: Runner, fakes: None, tmp_path: Path
) -> None:
    job = Api(runner).run(_request(tmp_path, "m13refine", refine={}))
    assert job["state"] == "completed", job
    assert _names(job)[4:] == ["filter", "refine", "split", "evaluate"]
    filtered, refined, split = (s["output_version_id"] for s in job["stages"][4:7])
    before, after, final = _rows(filtered), _rows(refined), _rows(split)
    assert Counter(r["status"] for r in before.values()) == Counter(
        r["status"] for r in after.values()
    )
    for key, row in after.items():
        assert row["caption"] == before[key]["caption"], "the raw caption is kept"
        if row["status"] == STATUS_ACCEPTED:
            assert row["refined_caption"] and row["refine_model"] == "qwen3-1.7b-q4km"
            assert final[key]["refined_caption"] == row["refined_caption"]
            assert final[key]["split"] in ("train", "val", "test")
    with Session(get_engine()) as session:
        version = registry.get_version(session, refined)
        assert version.dtype == "image_caption"
        assert version.counts["refine"]["rows_refined"] == 8


def test_LABEL_1_6_a_filter_version_can_be_refined_later(
    runner: Runner, fakes: None, tmp_path: Path
) -> None:
    api = Api(runner)
    first = api.run({**_request(tmp_path, "m13later"), "until_stage": "filter"})
    later = api.run(
        {
            "from_version": first["output_version_id"],
            "stages": {"refine": {}},
            "until_stage": "refine",
        }
    )
    assert _names(later) == ["refine"] and later["state"] == "completed"
    again = api.run(
        {
            "from_version": first["output_version_id"],
            "stages": {"refine": {}},
            "until_stage": "refine",
        }
    )
    assert again["stages"][0]["cache_hit"] is True
    assert again["output_version_id"] == later["output_version_id"]


def test_LABEL_1_6_rows_show_the_fields_and_chat_can_search_the_version(
    runner: Runner, fakes: None, tmp_path: Path
) -> None:
    job = Api(runner).run({**_request(tmp_path, "m13rows", refine={}), "until_stage": "refine"})
    client = TestClient(create_app())
    page = client.get(
        f"/api/v1/versions/{job['output_version_id']}/rows?status=accepted&limit=1"
    ).json()
    row = page["items"][0]
    assert isinstance(row["refined_attributes"], list) and row["refined_subject"]
    assert row["refine_reason"] is None and row["refined_setting"] == ""
    offered = client.get("/api/v1/chat/sources").json()["images"]
    assert job["output_version_id"] in [v["version_id"] for v in offered]


def test_DATA_3_6_a_sweep_keeps_the_refined_captions(
    runner: Runner, fakes: None, tmp_path: Path
) -> None:
    Api(runner).run({**_request(tmp_path, "m13sweep", refine={}), "until_stage": "refine"})
    engine = get_engine()

    def cached() -> int:
        with Session(engine) as session:
            kind = Derivation.kind == KIND_REFINED_CAPTION
            return len(session.scalars(select(Derivation.input_hash).where(kind)).all())

    before = cached()
    assert before > 0
    from stratal.mon.events import utc_now

    def quiet(**fields: object) -> None: ...

    sweep(engine, get_settings().data_dir, quiet, started=utc_now())
    assert cached() == before


def test_REG_1_5_the_llm_is_kept_while_a_refine_job_runs(runner: Runner, fakes: None) -> None:
    with Session(get_engine()) as session, session.begin():
        session.add(Job(id="job_9101", kind="pipeline", state="running", spec={}))
        session.flush()
        session.add(
            JobStage(
                job_id="job_9101",
                idx=0,
                name="refine",
                queue="gpu",
                status="running",
                config={},
                config_hash="0" * 64,
            )
        )
    entry_dir = get_settings().data_dir / "models"
    from stratal.pretrained.catalog import STAMP, get_model, model_dir

    folder = model_dir(entry_dir, get_model("qwen3-1.7b-q4km"))
    folder.mkdir(parents=True)
    (folder / STAMP).write_text("{}", encoding="utf-8")
    with Session(get_engine()) as session:
        plan = build_plan(
            session,
            PurgeRequest(pretrained=["qwen3-1.7b-q4km"]),
            data_dir=get_settings().data_dir,
            use=NOTHING_IN_USE,
        )
    assert plan.empty and plan.blocked[0].by == ["job_9101"]
