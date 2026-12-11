"""Remote-offload bundles (IMG-1.4, ADR-0027): export one, download it, list the remote runs,
and import a remote run's result.
"""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.bundles.config import BundleRequest
from stratal.core.errors import BundleInvalid, Conflict, NotFound, StratalError
from stratal.core.settings import get_settings
from stratal.db.models import Dataset, DatasetVersion, Job, JobStage, RemoteRun
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["bundles"])
Json = dict[str, Any]


class ImportProgress(BaseModel):
    job_id: str
    source: str
    """``upload`` or ``drop_folder`` (ADR-0027 Addendum A3)."""
    dropped: str | None
    step: int | None
    total: int | None


class RemoteRunView(BaseModel):
    id: str
    export_job_id: str | None
    dataset_version_id: str | None
    """Null once the purge deleted the split (the run's row stays, ADR-0027 rule 10)."""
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
    """The last refusal: ``reason``, ``detail``, ``suggested_action``, and since Addendum A
    ``source`` (``upload`` or ``drop_folder``) and ``dropped`` (the dropped file's name)."""
    created_at: datetime
    imported_at: datetime | None
    importing: ImportProgress | None = None
    """The import job while it is queued or running (SCR-11's dialog, SCR-09's link)."""


class RemoteRunList(BaseModel):
    items: list[RemoteRunView]
    drop_folder: str
    """Where to save a result for the drop folder, as the owner sees it (Addendum A3)."""


def _importing(session: Session, row: RemoteRun) -> ImportProgress | None:
    from stratal.runtime.states import ACTIVE

    job = session.get(Job, row.import_job_id) if row.import_job_id else None
    if job is None or job.state not in ACTIVE:
        return None
    stage = session.get(JobStage, (job.id, 0))
    return ImportProgress(
        job_id=job.id,
        source=str(job.spec.get("source") or "upload"),
        dropped=job.spec.get("dropped"),
        step=stage.step if stage is not None else None,
        total=stage.total if stage is not None else None,
    )


def _view(
    row: RemoteRun, slug: str | None, importing: ImportProgress | None = None
) -> RemoteRunView:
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
        importing=importing,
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
        .outerjoin(DatasetVersion, DatasetVersion.version_id == RemoteRun.dataset_version_id)
        .outerjoin(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .order_by(RemoteRun.created_at.desc())
    )
    if state is not None:
        query = query.where(RemoteRun.state == state)
    return RemoteRunList(
        items=[
            _view(row, slug, _importing(session, row)) for row, slug in session.execute(query).all()
        ],
        drop_folder=get_settings().imports_dir_shown,
    )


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
    version = (
        session.get(DatasetVersion, row.dataset_version_id) if row.dataset_version_id else None
    )
    dataset = session.get(Dataset, version.dataset_id) if version is not None else None
    return _view(row, dataset.slug if dataset is not None else None, _importing(session, row))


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


@router.get(
    "/bundles/{remote_run_id}/colab.ipynb",
    response_class=Response,
    responses={200: {"content": {"application/x-ipynb+json": {}}}},
)
def colab_notebook(remote_run_id: str, session: Db) -> Response:
    """A Colab notebook for this bundle, made on request (IMG-1.4.AC2, ADR-0027 Addendum A1):
    *Run all* checks the GPU, finds the zip in My Drive or asks for it, checks its hash,
    trains with the bundle's ``run.py`` and downloads ``<id>-output.zip``. ``404`` once the
    purge deleted the bundle's zip."""
    from stratal.bundles.notebook import make_notebook, notebook_problems, render

    row = _get(session, remote_run_id)
    path = get_settings().data_dir / row.bundle_path if row.bundle_path else None
    if path is None or not path.is_file():
        raise NotFound(
            f"The bundle {remote_run_id}.zip is no longer on disk, so its notebook would not run.",
            suggested_action="Export a new bundle from Train a model.",
        )
    version = (
        session.get(DatasetVersion, row.dataset_version_id) if row.dataset_version_id else None
    )
    dataset = session.get(Dataset, version.dataset_id) if version is not None else None
    text = render(
        make_notebook(
            bundle_id=row.id,
            sha256=row.bundle_sha256,
            dataset=dataset.slug if dataset is not None else None,
            rank=int(row.config.get("rank", 8)),
            drop_folder=get_settings().imports_dir_shown,
        )
    )
    problems = notebook_problems(text, [str(get_settings().data_dir)])
    if problems:  # rule 7: never offered when it would carry anything of this laptop
        raise StratalError(
            f"The notebook failed the bundle's scan: {problems[0].why}.",
            suggested_action="Report it: the notebook is made by Stratal itself.",
        )
    return Response(
        content=text,
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{row.id}-colab.ipynb"'},
    )


UPLOAD_LIMIT = 200 * 2**20
CHUNK = 1 << 20


@router.post(
    "/bundles/{remote_run_id}/import",
    status_code=202,
    response_model=schemas.Job,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def import_bundle(
    remote_run_id: str, request: Request, session: Db, enqueue: Queue, bus: Redis
) -> Json:
    """Upload a remote run's ``output.zip`` as the request body (``application/zip``, at
    most 200 MB; rule 11, amended: a raw body, not multipart). It is streamed to
    ``bundles/<id>-import.zip``, never held in memory, and an ``import`` job checks it on the
    GPU queue (rules 12–14). ``409`` when the run is already imported or being imported;
    ``422 bundle_invalid`` (``unsafe_zip``) when the body is over the limit."""
    from stratal.bundles.import_stage import upload_path

    with session.begin():
        row = _get(session, remote_run_id)
        if row.dataset_version_id is None:
            raise Conflict(
                f"{remote_run_id}'s split version was deleted, so its result cannot be checked.",
                suggested_action="Export a new bundle from a split that exists.",
            )
        if row.state == "imported":
            raise Conflict(
                f"{remote_run_id} is already imported as {row.version_id}.",
                suggested_action="Open its version on Models.",
            )
    target = upload_path(get_settings().data_dir, remote_run_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    received = 0
    try:
        with partial.open("wb") as handle:
            async for chunk in request.stream():
                received += len(chunk)
                if received > UPLOAD_LIMIT:
                    raise BundleInvalid(
                        "unsafe_zip",
                        "The upload is over 200 MB; output.zip is a few MB.",
                        "Upload the output.zip that run.py wrote.",
                    )
                handle.write(chunk)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if received == 0:
        partial.unlink(missing_ok=True)
        raise BundleInvalid(
            "unsafe_zip", "The upload is empty.", "Choose output.zip and upload it."
        )
    partial.replace(target)
    relative = target.relative_to(get_settings().data_dir).as_posix()
    with session.begin():
        job, first = job_service.create_import_job(session, remote_run_id, relative)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view
