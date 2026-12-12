"""Evaluation report endpoints (docs/API.md §3.6; EVAL-1.1)."""

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, or_, select

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.core.errors import NotFound, StratalError
from stratal.data import registry
from stratal.db.models import Dataset, DatasetVersion, EvalReport
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["evaluation"])
Json = dict[str, Any]


class CreateReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["phase1_dataset", "retrieval", "caption_compare"] = "phase1_dataset"
    question_set: str | None = Field(
        default=None, description="retrieval: the frozen question set (default: the current one)."
    )
    review_id: str | None = Field(
        default=None,
        description="The review to include; the version's newest closed review when absent.",
    )


def report_view(row: EvalReport) -> Json:
    return {
        "id": row.id,
        "version_id": row.version_id,
        "kind": row.kind,
        "review_session_id": row.review_session_id,
        "job_id": row.job_id,
        "model_version_id": row.model_version_id,
        "created_at": row.created_at.isoformat().replace("+00:00", "Z"),
        "report": row.report,
    }


@router.post("/versions/{version_id}/reports", status_code=202, response_model=schemas.Job)
def create_report(
    version_id: str, body: CreateReport, session: Db, enqueue: Queue, bus: Redis
) -> Json:
    """Build a report in a one-stage job; the job's ``evaluate`` stage stores it."""
    with session.begin():
        job, first = job_service.create_report_job(
            session, version_id, body.model_dump(mode="json", exclude_none=True)
        )
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, view["id"])
    return view


@router.get("/versions/{version_id}/reports/latest", response_model=schemas.Report)
def latest_report(
    version_id: str,
    session: Db,
    kind: Literal["phase1_dataset", "retrieval", "caption_compare"] = "phase1_dataset",
) -> Json:
    registry.get_version(session, version_id)
    query = (
        select(EvalReport)
        .where(EvalReport.version_id == version_id, EvalReport.kind == kind)
        .order_by(EvalReport.created_at.desc(), EvalReport.id.desc())
    )
    row = session.scalars(query).first()
    if row is None:
        raise NotFound(
            f"Version {version_id} has no {kind} report yet.",
            suggested_action=f"Build one with POST /versions/{version_id}/reports.",
        )
    return report_view(row)


class RetrievalSummary(BaseModel):
    report_id: int
    version_id: str
    question_set: str
    question_set_sha256: str
    chunk_tokens: int | None
    overlap_tokens: int | None
    chunks: int | None
    hits: dict[str, Any]
    created_at: str


class RetrievalSummaries(BaseModel):
    items: list[RetrievalSummary]


@router.get("/datasets/{slug}/reports", response_model=RetrievalSummaries)
def dataset_reports(slug: str, session: Db, kind: Literal["retrieval"] = "retrieval") -> Json:
    """The latest retrieval report of each index version of a corpus, newest first, so
    SCR-06 can compare chunk sizes on one question set (LLM-2.2; SCREENS.md v5)."""
    dataset = session.scalars(select(Dataset).where(Dataset.slug == slug)).first()
    if dataset is None:
        raise NotFound(f"Dataset {slug!r} does not exist.")
    rows = session.scalars(
        select(EvalReport)
        .join(DatasetVersion, DatasetVersion.version_id == EvalReport.version_id)
        .where(DatasetVersion.dataset_id == dataset.id, EvalReport.kind == kind)
        .order_by(EvalReport.created_at.desc())
    ).all()
    latest: dict[str, EvalReport] = {}
    for row in rows:
        latest.setdefault(row.version_id, row)
    items: list[Json] = []
    for row in latest.values():
        body: Json = row.report
        index: Json = body.get("index") or {}
        items.append(
            {
                "report_id": row.id,
                "version_id": row.version_id,
                "question_set": body["question_set"]["name"],
                "question_set_sha256": body["question_set"]["sha256"],
                "chunk_tokens": index.get("chunk_tokens"),
                "overlap_tokens": index.get("overlap_tokens"),
                "chunks": index.get("chunks"),
                "hits": body["hits"],
                "created_at": row.created_at.isoformat().replace("+00:00", "Z"),
            }
        )
    return {"items": items}


@router.get("/reports/{report_id}", response_model=schemas.Report)
def get_report(report_id: int, session: Db) -> Json:
    row = session.get(EvalReport, report_id)
    if row is None:
        raise NotFound(f"No report {report_id}.")
    return report_view(row)


# -- the image LoRA's before/after report (M14, IMG-1.3, ADR-0026 rules 22-25) --------------


class ImgCompareRequest(BaseModel):
    """``POST /model-versions/{id}/reports``: the report's settings; the defaults are K7's."""

    model_config = ConfigDict(extra="forbid")

    prompts: int = Field(default=100, ge=1, le=100)
    seeds: int = Field(default=2, ge=1, le=4)
    seed: int = Field(default=0, ge=0, le=2**31 - 4)
    steps: int = Field(default=25, ge=10, le=50)
    guidance: float = Field(default=7.5, ge=1.0, le=15.0)


class ReportList(BaseModel):
    items: list[schemas.Report]
    building: schemas.Job | None = None
    """The newest queued, running or paused ``img_compare`` job for this version, if any
    (SCR-04 and SCR-11 show it as "building")."""


def _is_translation_adapter(session: Db, version_id: str) -> bool:
    from stratal.db.models import ModelVersion
    from stratal.pretrained.catalog import get_model

    version = session.get(ModelVersion, version_id)
    if version is None or not version.base_model:
        return False
    try:
        return get_model(version.base_model.split("@")[0]).role == "translator"
    except StratalError:  # not on the allow-list
        return False


@router.post("/model-versions/{version_id}/reports", status_code=202, response_model=schemas.Job)
def build_img_compare(
    version_id: str, session: Db, enqueue: Queue, bus: Redis, body: ImgCompareRequest | None = None
) -> Json:
    """Queue the before/after report of a trained SD 1.5 adapter (IMG-1.3): base against
    LoRA on its split's test captions, scored by CLIP. ``422`` for anything but such an
    adapter with its weights."""
    with session.begin():
        if _is_translation_adapter(session, version_id):  # TRANS-1.2, ADR-0028 rule 30
            job, first = job_service.create_translate_compare_job(session, version_id)
        else:
            settings = (body or ImgCompareRequest()).model_dump()
            job, first = job_service.create_img_compare_job(session, version_id, settings)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


@router.get("/model-versions/{version_id}/reports", response_model=ReportList)
def list_model_reports(version_id: str, session: Db) -> Json:
    """A model version's reports, newest first (``img_compare`` for an adapter), and the
    report job still building, if any."""
    from stratal.db.models import Job, JobStage
    from stratal.runtime import jobs as job_service

    rows = session.scalars(
        select(EvalReport)
        .where(EvalReport.model_version_id == version_id)
        .order_by(EvalReport.created_at.desc())
    )
    items = [report_view(r) for r in rows]
    building = session.scalars(
        select(Job)
        .join(JobStage, JobStage.job_id == Job.id)
        .where(
            or_(
                and_(
                    JobStage.name == "img_compare",
                    JobStage.config["adapter_version_id"].as_string() == version_id,
                ),
                and_(
                    JobStage.name == "translate_compare",
                    JobStage.config["systems"].contains([version_id]),
                ),
            ),
            Job.state.in_(("queued", "running", "paused", "stalled")),
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    ).first()
    view = job_service.job_view(session, building) if building is not None else None
    return {"items": items, "building": view}


@router.get("/reports/{report_id}/grid.jpg", response_class=FileResponse)
def get_report_grid(report_id: int, session: Db) -> FileResponse:
    """An ``img_compare`` report's grid: base above, LoRA below (rule 24)."""
    from stratal.core.settings import get_settings

    row = session.get(EvalReport, report_id)
    grid = (row.report or {}).get("grid") if row is not None else None
    path = get_settings().data_dir / str(grid) if grid else None
    if path is None or not path.is_file():
        raise NotFound(f"Report {report_id} has no grid.")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )
