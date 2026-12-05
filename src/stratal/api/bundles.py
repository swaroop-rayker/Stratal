"""Remote-offload bundles (IMG-1.4, ADR-0027): export one, download it, list the remote runs.

The import (rules 11–14) is added with its job.
"""

from datetime import datetime
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.bundles.config import BundleRequest
from stratal.core.errors import NotFound
from stratal.core.settings import get_settings
from stratal.db.models import Dataset, DatasetVersion, RemoteRun
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["bundles"])
Json = dict[str, Any]


class RemoteRunView(BaseModel):
    id: str
    export_job_id: str | None
    dataset_version_id: str
    dataset: str | None
    config: Json
    seed: int
    base_model: str
    bundle_bytes: int
    bundle_sha256: str
    downloadable: bool
    """The zip is still on disk (the purge may have deleted it)."""
    state: str
    import_job_id: str | None
    version_id: str | None
    refusal: Json | None
    created_at: datetime
    imported_at: datetime | None


class RemoteRunList(BaseModel):
    items: list[RemoteRunView]


def _view(row: RemoteRun, slug: str | None) -> RemoteRunView:
    path = get_settings().data_dir / row.bundle_path if row.bundle_path else None
    return RemoteRunView(
        id=row.id,
        export_job_id=row.export_job_id,
        dataset_version_id=row.dataset_version_id,
        dataset=slug,
        config=row.config,
        seed=row.seed,
        base_model=row.base_model,
        bundle_bytes=row.bundle_bytes,
        bundle_sha256=row.bundle_sha256,
        downloadable=path is not None and path.is_file(),
        state=row.state,
        import_job_id=row.import_job_id,
        version_id=row.version_id,
        refusal=row.refusal,
        created_at=row.created_at,
        imported_at=row.imported_at,
    )


@router.post("/bundles", status_code=202, response_model=schemas.Job)
def export_bundle(body: BundleRequest, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Queue an ``export`` job for an image LoRA's bundle (rule 1). ``422`` for anything but a
    split of image-caption pairs, or an invalid ``lora``. The remote run's ID is its stage's
    ``config.remote_run_id``; its row appears when the zip is ready."""
    with session.begin():
        job, first, _ = job_service.create_export_job(session, body)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


@router.get("/remote-runs", response_model=RemoteRunList)
def list_remote_runs(session: Db, state: str | None = None) -> RemoteRunList:
    """Every exported bundle, newest first; ``state=exported`` for those waiting for their
    result (SCR-09, SCR-11's *Import LoRA…*)."""
    query = (
        select(RemoteRun, Dataset.slug)
        .join(DatasetVersion, DatasetVersion.version_id == RemoteRun.dataset_version_id)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .order_by(RemoteRun.created_at.desc())
    )
    if state is not None:
        query = query.where(RemoteRun.state == state)
    return RemoteRunList(items=[_view(row, slug) for row, slug in session.execute(query).all()])


def _get(session: Db, remote_run_id: str) -> RemoteRun:
    row = session.get(RemoteRun, remote_run_id)
    if row is None:
        raise NotFound(
            f"No remote run {remote_run_id!r}.",
            suggested_action="List them with GET /remote-runs.",
        )
    return row


@router.get("/remote-runs/{remote_run_id}", response_model=RemoteRunView)
def get_remote_run(remote_run_id: str, session: Db) -> RemoteRunView:
    row = _get(session, remote_run_id)
    version = session.get(DatasetVersion, row.dataset_version_id)
    dataset = session.get(Dataset, version.dataset_id) if version is not None else None
    return _view(row, dataset.slug if dataset is not None else None)


@router.get(
    "/bundles/{remote_run_id}/download",
    response_class=FileResponse,
    responses={200: {"content": {"application/zip": {}}}},
)
def download_bundle(remote_run_id: str, session: Db) -> FileResponse:
    """The bundle's zip, streamed (rule 2). ``404`` once the purge deleted it."""
    row = _get(session, remote_run_id)
    path = get_settings().data_dir / row.bundle_path if row.bundle_path else None
    if path is None or not path.is_file():
        raise NotFound(
            f"The bundle {remote_run_id}.zip is no longer on disk.",
            suggested_action="Export a new bundle from Train a model.",
        )
    return FileResponse(path, media_type="application/zip", filename=f"{remote_run_id}.zip")
