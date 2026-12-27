"""Generated images (IMG-1.1, ADR-0026 rules 1 to 8, 26 and 27).

- ``POST /generations``: queue a ``generate`` job and its ``generations`` row; refused at
  once with ``gpu_busy`` when another GPU job is in the way (rule 8), ``model_not_pulled``
  without SD 1.5, ``validation_error`` for an adapter that does not fit.
- ``GET /generations/{id}``: the request, its job's state and its images once made.
- ``GET /generations/{id}/images/{n}``: one image, a PNG.
- ``GET /generations``: the latest, newest first; ``session_id`` filters by conversation.
"""

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select

from stratal.api import schemas
from stratal.api.jobs import Db, Limit, Queue, Redis
from stratal.core.errors import NotFound
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import ChatSession, Generation, Job
from stratal.image.config import GenerateRequest
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["generations"])
Json = dict[str, Any]
IMMUTABLE = "public, max-age=31536000, immutable"


class GeneratedFile(BaseModel):
    n: int
    seed: int
    bytes: int
    sha256: str
    url: str


class GenerationView(BaseModel):
    id: str
    job_id: str | None
    job_state: str | None
    session_id: str | None
    prompt: str
    negative_prompt: str
    seed: int
    images: int
    steps: int
    guidance: float
    scheduler: str
    size: int
    base_model: str
    adapter_version_id: str | None
    adapter: str | None
    """The adapter's lineage name, kept when its version is deleted (rule 27)."""
    model_version_id: str | None = None
    sampler: str | None = None
    class_label: str | None = None
    files: list[GeneratedFile]
    seconds: float | None
    load_s: float | None
    peak_vram_reserved_mb: float | None
    created_at: datetime


class GenerationAccepted(BaseModel):
    generation: GenerationView
    job: schemas.Job


class GenerationList(BaseModel):
    items: list[GenerationView]


def _view(row: Generation, job_state: str | None) -> Json:
    details = row.details or {}
    files = [
        {
            "n": int(f["n"]),
            "seed": int(f["seed"]),
            "bytes": int(f["bytes"]),
            "sha256": str(f["sha256"]),
            "url": f"/api/v1/generations/{row.id}/images/{int(f['n'])}",
        }
        for f in (row.files or [])
    ]
    return {
        "id": row.id,
        "job_id": row.job_id,
        "job_state": job_state,
        "session_id": row.session_id,
        "prompt": row.prompt,
        "negative_prompt": row.negative_prompt,
        "seed": row.seed,
        "images": row.images,
        "steps": row.steps,
        "guidance": row.guidance,
        "scheduler": row.scheduler,
        "size": row.size,
        "base_model": row.base_model,
        "adapter_version_id": row.adapter_version_id,
        "adapter": details.get("adapter"),
        "model_version_id": row.model_version_id,
        "sampler": row.sampler,
        "class_label": row.class_label,
        "files": files,
        "seconds": row.seconds,
        "load_s": details.get("load_s"),
        "peak_vram_reserved_mb": row.peak_vram_reserved_mb,
        "created_at": row.created_at,
    }


def _job_state(session: Db, job_id: str | None) -> str | None:
    job = session.get(Job, job_id) if job_id else None
    return job.state if job is not None else None


@router.post("/generations", status_code=202, response_model=GenerationAccepted)
def create_generation(body: GenerateRequest, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Queue one request's images (IMG-1.1). The seed is drawn and stored when left out."""
    with session.begin():
        if body.session_id is not None and session.get(ChatSession, body.session_id) is None:
            raise NotFound(f"No chat session {body.session_id}.")
        job, first, row = job_service.create_generate_job(session, body, engine=get_engine())
        out = {"generation": _view(row, job.state), "job": job_service.job_view(session, job)}
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return out


@router.get("/generations", response_model=GenerationList)
def list_generations(
    session: Db,
    limit: Limit = 50,
    session_id: Annotated[str | None, Query(description="One conversation's.")] = None,
    model_version_id: Annotated[str | None, Query(description="One model version's.")] = None,
    job_id: Annotated[str | None, Query(description="One job's.")] = None,
) -> Json:
    query = select(Generation).order_by(Generation.created_at.desc()).limit(limit)
    if session_id is not None:
        query = query.where(Generation.session_id == session_id)
    if model_version_id is not None:
        query = query.where(Generation.model_version_id == model_version_id)
    if job_id is not None:
        query = query.where(Generation.job_id == job_id)
    rows = list(session.scalars(query))
    states = {
        job.id: job.state
        for job in session.scalars(
            select(Job).where(Job.id.in_([r.job_id for r in rows if r.job_id]))
        )
    }
    return {"items": [_view(r, states.get(r.job_id or "")) for r in rows]}


@router.get("/generations/{generation_id}", response_model=GenerationView)
def get_generation(generation_id: str, session: Db) -> Json:
    row = session.get(Generation, generation_id)
    if row is None:
        raise NotFound(f"No generation {generation_id}.")
    return _view(row, _job_state(session, row.job_id))


@router.get("/generations/{generation_id}/images/{n}", response_class=FileResponse)
def get_generated_image(generation_id: str, n: int, session: Db) -> FileResponse:
    """One image, a PNG. Its bytes never change once written, so it is cached for good."""
    row = session.get(Generation, generation_id)
    entry = next((f for f in (row.files or []) if int(f["n"]) == n), None) if row else None
    if row is None or entry is None:
        raise NotFound(f"Generation {generation_id} has no image {n}.")
    path = get_settings().data_dir / str(entry["path"])
    if not path.is_file():
        raise NotFound(
            f"Image {n} of {generation_id} is recorded but its file is gone.",
            suggested_action="Generate it again with the same seed.",
        )
    headers = {"Cache-Control": IMMUTABLE, "ETag": f'"{entry["sha256"]}"'}
    return FileResponse(path, media_type="image/png", headers=headers)
