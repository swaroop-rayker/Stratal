"""Evaluation report endpoints (docs/API.md §3.6; EVAL-1.1)."""

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, or_, select

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.core.errors import NotFound, StratalError, ValidationFailed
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


class TranslateCompareRequest(BaseModel):
    """``POST /model-versions/{id}/reports`` for a translation model: the systems compared
    besides the base and the version itself (*Add a system…*, ADR-0028 rule 30)."""

    model_config = ConfigDict(extra="forbid")

    others: list[str] = Field(
        min_length=1,
        max_length=2,
        description="Adapters on the same base, or models from scratch with its tokenizer, "
        "from GET /model-versions/{id}/report-systems.",
    )


class ReportSystem(BaseModel):
    """A model that can join a translation report (TRANS-1.2, EVAL-1.4)."""

    version_id: str
    kind: Literal["adapter", "scratch"]
    label: str


def _translation_base(session: Db, version_id: str) -> str | None:
    """``name@revision`` of the MarianMT a translation adapter adapts, or a model from
    scratch tokenizes with (EVAL-1.4); ``None`` for any other version."""
    from stratal.db.models import ModelVersion
    from stratal.pretrained.catalog import get_model
    from stratal.translate.compare_stage import system_kind

    version = session.get(ModelVersion, version_id)
    if version is None:
        return None
    config: dict[str, Any] = version.config or {}
    name = str(config.get("base") or (version.base_model or "").split("@")[0])
    try:
        base = get_model(name)
    except StratalError:  # not on the allow-list
        return None
    if base.role != "translator":
        return None
    wanted = f"{base.name}@{base.revision}"
    if version.weights_kind == "adapter" or system_kind(session, version, wanted) is not None:
        return wanted
    return None


class GenEvalRequest(BaseModel):
    """``POST /model-versions/{id}/reports`` for a generative model (EVAL-1.8)."""

    model_config = ConfigDict(extra="forbid")

    num_samples: int = Field(default=500, ge=8, le=2048)
    others: list[str] = Field(default_factory=list, max_length=6)


class DenseEvalRequest(BaseModel):
    """``POST /model-versions/{id}/reports`` for a detection/segmentation model (EVAL-1.9)."""

    model_config = ConfigDict(extra="forbid")

    conf_threshold: float = Field(default=0.05, ge=0.001, le=0.95)
    nms_iou: float = Field(default=0.50, ge=0.1, le=0.95)
    max_samples: int = Field(default=500, ge=1, le=5000)
    others: list[str] = Field(default_factory=list, max_length=6)


class MultimodalEvalRequest(BaseModel):
    """``POST /model-versions/{id}/reports`` for a CLIP/captioner model (EVAL-1.9)."""

    model_config = ConfigDict(extra="forbid")

    max_samples: int = Field(default=500, ge=1, le=5000)
    compute_clip_score: bool = Field(default=False)
    others: list[str] = Field(default_factory=list, max_length=6)


class HybridEvalRequest(BaseModel):
    """``POST /model-versions/{id}/reports`` for a Hybrid VLM model (EVAL-1.10)."""

    model_config = ConfigDict(extra="forbid")

    max_samples: int = Field(default=500, ge=1, le=5000)
    compute_clip_score: bool = Field(default=False)
    baseline_version_id: str | None = Field(default=None)
    others: list[str] = Field(default_factory=list, max_length=6)


_M19_TASKS = frozenset(
    {
        "detection",
        "segmentation",
        "multimodal_dual",
        "multimodal_caption",
        "multimodal_hybrid",
    }
)


def _m19_task(session: Db, version_id: str) -> str | None:
    from stratal.db.models import ModelLineage, ModelVersion

    ver = session.get(ModelVersion, version_id)
    if ver is None:
        return None
    task = (ver.metrics or {}).get("task")
    if task in _M19_TASKS:
        return str(task)
    lineage = session.get(ModelLineage, ver.lineage_id)
    if lineage is not None and lineage.task in _M19_TASKS:
        return str(lineage.task)
    return None


def _is_gen_version(session: Db, version_id: str) -> bool:
    from stratal.db.models import ModelLineage, ModelVersion

    ver = session.get(ModelVersion, version_id)
    if ver is None:
        return False
    if (ver.metrics or {}).get("gen_family") in ("gan", "dit", "unet"):
        return True
    lineage = session.get(ModelLineage, ver.lineage_id)
    return lineage is not None and lineage.task == "generation"


def _is_lm_version(session: Db, version_id: str) -> bool:
    from stratal.db.models import DatasetVersion, ModelVersion

    ver = session.get(ModelVersion, version_id)
    if ver is None:
        return False
    if (ver.metrics or {}).get("task") == "language_modeling":
        return True
    if ver.dataset_version_id:
        dv = session.get(DatasetVersion, ver.dataset_version_id)
        if dv is not None and dv.stage == "train_tokenizer":
            return True
    return False


@router.post("/model-versions/{version_id}/reports", status_code=202, response_model=schemas.Job)
def build_img_compare(
    version_id: str,
    session: Db,
    enqueue: Queue,
    bus: Redis,
    body: ImgCompareRequest
    | TranslateCompareRequest
    | GenEvalRequest
    | DenseEvalRequest
    | MultimodalEvalRequest
    | HybridEvalRequest
    | None = None,
) -> Json:
    """Queue an evaluation report for an SD 1.5 adapter (IMG-1.3), translation model
    (TRANS-1.2, EVAL-1.4), LM (EVAL-1.7), generative model (EVAL-1.8), dense/multimodal
    model (EVAL-1.9), or Hybrid VLM (EVAL-1.10)."""
    with session.begin():
        m19 = _m19_task(session, version_id)
        if m19 in ("detection", "segmentation"):
            conf = body.conf_threshold if isinstance(body, DenseEvalRequest) else 0.05
            nms_iou = body.nms_iou if isinstance(body, DenseEvalRequest) else 0.50
            max_s = body.max_samples if isinstance(body, DenseEvalRequest) else 500
            others = (
                body.others
                if isinstance(body, (DenseEvalRequest, TranslateCompareRequest))
                else None
            )
            job, first = job_service.create_dense_eval_job(
                session,
                version_id,
                conf_threshold=conf,
                nms_iou=nms_iou,
                max_samples=max_s,
                others=others,
            )
        elif m19 == "multimodal_hybrid":
            max_s = (
                body.max_samples
                if isinstance(body, (HybridEvalRequest, MultimodalEvalRequest))
                else 500
            )
            clip_s = (
                body.compute_clip_score
                if isinstance(body, (HybridEvalRequest, MultimodalEvalRequest))
                else False
            )
            base_v = body.baseline_version_id if isinstance(body, HybridEvalRequest) else None
            others = (
                body.others
                if isinstance(
                    body, (HybridEvalRequest, MultimodalEvalRequest, TranslateCompareRequest)
                )
                else None
            )
            job, first = job_service.create_hybrid_eval_job(
                session,
                version_id,
                max_samples=max_s,
                compute_clip_score=clip_s,
                baseline_version_id=base_v,
                others=others,
            )
        elif m19 in ("multimodal_dual", "multimodal_caption"):
            max_s = body.max_samples if isinstance(body, MultimodalEvalRequest) else 500
            clip_s = body.compute_clip_score if isinstance(body, MultimodalEvalRequest) else False
            others = (
                body.others
                if isinstance(body, (MultimodalEvalRequest, TranslateCompareRequest))
                else None
            )
            job, first = job_service.create_multimodal_eval_job(
                session,
                version_id,
                max_samples=max_s,
                compute_clip_score=clip_s,
                others=others,
            )
        elif _is_gen_version(session, version_id):
            n_samp = body.num_samples if isinstance(body, GenEvalRequest) else 500
            others = (
                body.others if isinstance(body, (GenEvalRequest, TranslateCompareRequest)) else None
            )
            job, first = job_service.create_gen_eval_job(
                session, version_id, num_samples=n_samp, others=others
            )
        elif _is_lm_version(session, version_id):
            others = body.others if isinstance(body, TranslateCompareRequest) else None
            job, first = job_service.create_lm_eval_job(session, version_id, others)
        elif _translation_base(session, version_id) is not None:  # ADR-0028 rule 30
            others = body.others if isinstance(body, TranslateCompareRequest) else None
            job, first = job_service.create_translate_compare_job(session, version_id, others)
        else:
            if isinstance(body, TranslateCompareRequest):
                raise ValidationFailed(
                    f"{version_id} is not a translation model; 'others' is for those.",
                    suggested_action="Send the image report's settings, or none.",
                    errors=[
                        {"loc": ["others"], "msg": "not a translation model", "code": "invalid"}
                    ],
                )
            settings = (body or ImgCompareRequest()).model_dump()
            job, first = job_service.create_img_compare_job(session, version_id, settings)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


@router.get("/model-versions/{version_id}/report-systems", response_model=list[ReportSystem])
def list_report_systems(version_id: str, session: Db) -> list[ReportSystem]:
    """Comparable trained models from the same split for *Add a system…* on translation,
    dense prediction, or multimodal reports."""
    from stratal.db.models import ModelLineage, ModelVersion
    from stratal.translate.compare_stage import system_kind

    own = session.get(ModelVersion, version_id)
    if own is None:
        return []
    m19 = _m19_task(session, version_id)
    if m19 is not None:
        rows = session.scalars(
            select(ModelVersion)
            .where(
                ModelVersion.id != version_id,
                ModelVersion.dataset_version_id == own.dataset_version_id,
                ModelVersion.state == "trained",
                ModelVersion.weights_status == "present",
                ModelVersion.weights_kind == "full",
            )
            .order_by(ModelVersion.created_at.desc())
        )
        found_m19: list[ReportSystem] = []
        for row in rows:
            if _m19_task(session, row.id) != m19:
                continue
            lineage = session.get(ModelLineage, row.lineage_id)
            found_m19.append(
                ReportSystem(
                    version_id=row.id,
                    kind="scratch",
                    label=lineage.name if lineage is not None else row.id,
                )
            )
        return found_m19

    wanted = _translation_base(session, version_id)
    if wanted is None:
        return []
    rows = session.scalars(
        select(ModelVersion)
        .where(
            ModelVersion.id != version_id,
            ModelVersion.dataset_version_id == own.dataset_version_id,
            ModelVersion.state == "trained",
            ModelVersion.weights_status == "present",
            ModelVersion.weights_kind.in_(("adapter", "full")),
        )
        .order_by(ModelVersion.created_at.desc())
    )
    found: list[ReportSystem] = []
    for row in rows:
        kind = system_kind(session, row, wanted)
        if kind is None:
            continue
        lineage = session.get(ModelLineage, row.lineage_id)
        found.append(
            ReportSystem(
                version_id=row.id,
                kind="scratch" if kind == "scratch" else "adapter",
                label=lineage.name if lineage is not None else row.id,
            )
        )
    return found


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
                and_(
                    JobStage.name == "lm_eval",
                    JobStage.config["model_version_id"].as_string() == version_id,
                ),
                and_(
                    JobStage.name == "gen_eval",
                    JobStage.config["model_version_id"].as_string() == version_id,
                ),
                and_(
                    JobStage.name == "dense_eval",
                    JobStage.config["model_version_id"].as_string() == version_id,
                ),
                and_(
                    JobStage.name == "multimodal_eval",
                    JobStage.config["model_version_id"].as_string() == version_id,
                ),
                and_(
                    JobStage.name == "hybrid_eval",
                    JobStage.config["model_version_id"].as_string() == version_id,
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
