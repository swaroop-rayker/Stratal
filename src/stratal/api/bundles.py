"""Remote-offload bundles (IMG-1.4, RUN-1.14, RUN-1.15, EVAL-1.6, REG-1.8; ADR-0027, ADR-0035):
export format-1/format-2 bundles, estimate remote GPU VRAM, download zip or Colab notebook,
list remote runs and ready `.\\remote\\` folders, and import results via upload or folder.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.bundles.config import BundleRequest, RemoteEstimateRequest
from stratal.bundles.profiles import estimate_remote_vram_from_config, get_remote_profile
from stratal.core.errors import BundleInvalid, Conflict, NotFound, StratalError, ValidationFailed
from stratal.core.settings import get_settings
from stratal.db.models import DataPack, Dataset, DatasetVersion, Job, JobStage, RemoteRun
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["bundles"])
Json = dict[str, Any]
_REMOTE_FOLDER_RE = re.compile(r"^rr_[0-9a-f]{12}$")


class ImportProgress(BaseModel):
    job_id: str
    source: str
    """``upload``, ``drop_folder``, or ``remote_folder``."""
    dropped: str | None
    step: int | None
    total: int | None


class RemoteRunView(BaseModel):
    id: str
    kind: str = "train"
    family: str = "image_lora"
    target_profile: str = "t4_16gb"
    format_version: int = 1
    export_job_id: str | None
    dataset_version_id: str | None
    """Null once the purge deleted the split (the run's row stays, ADR-0027 rule 10)."""
    dataset: str | None
    model_version_id: str | None = None
    pack_ids: list[str] = []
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
    output_dataset_version_id: str | None = None
    eval_report_id: int | None = None
    refusal: Json | None
    """The last refusal: ``reason``, ``detail``, ``suggested_action``, ``source``, ``dropped``."""
    created_at: datetime
    imported_at: datetime | None
    importing: ImportProgress | None = None
    """The import job while it is queued or running (SCR-11's dialog, SCR-09's link)."""


class RemoteRunList(BaseModel):
    items: list[RemoteRunView]
    drop_folder: str
    """Where to save a zip result for the drop folder, as the owner sees it."""
    remote_folder: str = ".\\remote"
    """Where to place unzipped large results for in-place folder import (REG-1.8)."""


class RemoteFolderEntry(BaseModel):
    id: str
    files: int
    total_bytes: int
    safe: bool
    warning: str | None = None
    remote_run_state: str | None = None
    kind: str | None = None
    family: str | None = None
    dataset: str | None = None


class RemoteFolderList(BaseModel):
    remote_folder: str
    items: list[RemoteFolderEntry]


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
        kind=row.kind,
        family=row.family,
        target_profile=row.target_profile,
        format_version=row.format_version,
        export_job_id=row.export_job_id,
        dataset_version_id=row.dataset_version_id,
        dataset=slug,
        model_version_id=row.model_version_id,
        pack_ids=list(row.pack_ids or []),
        config={k: v for k, v in (row.config or {}).items() if not k.startswith("_")},
        seed=row.seed,
        base_model=row.base_model,
        bundle_bytes=row.bundle_bytes,
        bundle_sha256=row.bundle_sha256,
        downloadable=path is not None and path.is_file(),
        state=row.state,
        import_job_id=row.import_job_id,
        version_id=row.version_id,
        output_dataset_version_id=row.output_dataset_version_id,
        eval_report_id=row.eval_report_id,
        refusal=row.refusal,
        created_at=row.created_at,
        imported_at=row.imported_at,
        importing=importing,
    )


@router.post("/bundles/estimate")
def estimate_bundle_vram(body: RemoteEstimateRequest, session: Db) -> Json:
    """Pre-export remote GPU VRAM estimate & precision/compatibility report (RUN-1.14.AC2)."""
    try:
        get_remote_profile(body.target_profile)
    except ValueError as exc:
        raise ValidationFailed(
            f"Unknown remote GPU target profile {body.target_profile!r}.",
            suggested_action="Choose one of t4_16gb, p100_16gb, l4_24gb, a100_40gb.",
        ) from exc
    base_name = body.base or (str(body.config["base"]) if body.config.get("base") else None)
    meta = job_service._remote_model_meta_for_estimate(  # pyright: ignore[reportPrivateUsage]
        session,
        family=body.family,
        base_name=base_name,
        model_version_id=body.model_version_id,
        config=body.config,
    )
    est = estimate_remote_vram_from_config(
        family=body.family,
        kind=body.kind,
        config=body.config,
        model_meta=meta,
        profile_id=body.target_profile,
    )
    return est.to_dict()


@router.get("/bundles/remote-folders", response_model=RemoteFolderList)
def list_remote_folders(session: Db) -> RemoteFolderList:
    """List ready ``rr_<12 hex>`` output folders under ``.\\remote\\`` (REG-1.8, ADR-0035 §5)."""
    settings = get_settings()
    root = settings.remote_dir
    entries: list[RemoteFolderEntry] = []
    if root.is_dir():
        root_resolved = root.resolve()
        for child in sorted(root.iterdir()):
            if not _REMOTE_FOLDER_RE.fullmatch(child.name):
                continue
            safe = True
            warning: str | None = None
            file_count = 0
            total_bytes = 0
            if child.is_symlink():
                safe = False
                warning = "Symlink folders are refused."
            elif not child.is_dir():
                continue
            else:
                try:
                    resolved = child.resolve(strict=True)
                    if not resolved.is_relative_to(root_resolved):
                        safe = False
                        warning = "Folder escapes remote root."
                    else:
                        for p in resolved.rglob("*"):
                            if p.is_symlink():
                                safe = False
                                warning = f"Contains symlink {p.name!r}."
                                break
                            if p.is_file():
                                file_count += 1
                                total_bytes += p.stat().st_size
                        if safe and file_count == 0:
                            safe = False
                            warning = "Folder is empty."
                except OSError as exc:
                    safe = False
                    warning = f"Unreadable folder: {exc}"

            rr = session.get(RemoteRun, child.name)
            slug: str | None = None
            if rr is not None and rr.dataset_version_id:
                dv = session.get(DatasetVersion, rr.dataset_version_id)
                ds = session.get(Dataset, dv.dataset_id) if dv is not None else None
                slug = ds.slug if ds is not None else None
            entries.append(
                RemoteFolderEntry(
                    id=child.name,
                    files=file_count,
                    total_bytes=total_bytes,
                    safe=safe,
                    warning=warning,
                    remote_run_state=rr.state if rr is not None else None,
                    kind=rr.kind if rr is not None else None,
                    family=rr.family if rr is not None else None,
                    dataset=slug,
                )
            )
    return RemoteFolderList(remote_folder=settings.remote_dir_shown, items=entries)


@router.post("/bundles", status_code=202, response_model=schemas.Job)
def export_bundle(body: BundleRequest, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Queue an ``export`` job for a format-1 image LoRA or format-2 multi-family bundle
    (``train``, ``eval``, or ``infer``). Checks remote-GPU VRAM cap before exporting."""
    with session.begin():
        job, first, _ = job_service.create_export_job(session, body)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


@router.get("/remote-runs", response_model=RemoteRunList)
def list_remote_runs(
    session: Db, state: str | None = None, kind: str | None = None
) -> RemoteRunList:
    """Every exported bundle, newest first; filterable by ``state`` and ``kind``."""
    query = (
        select(RemoteRun, Dataset.slug)
        .outerjoin(DatasetVersion, DatasetVersion.version_id == RemoteRun.dataset_version_id)
        .outerjoin(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .order_by(RemoteRun.created_at.desc())
    )
    if state is not None:
        query = query.where(RemoteRun.state == state)
    if kind is not None:
        query = query.where(RemoteRun.kind == kind)
    settings = get_settings()
    return RemoteRunList(
        items=[
            _view(row, slug, _importing(session, row)) for row, slug in session.execute(query).all()
        ],
        drop_folder=settings.imports_dir_shown,
        remote_folder=settings.remote_dir_shown,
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
    """The bundle's zip, streamed. ``404`` once the purge deleted it."""
    row = _get(session, remote_run_id)
    path = get_settings().data_dir / row.bundle_path if row.bundle_path else None
    if path is None or not path.is_file():
        raise NotFound(
            f"The bundle {remote_run_id}.zip is no longer on disk.",
            suggested_action="Export a new bundle.",
        )
    return FileResponse(path, media_type="application/zip", filename=f"{remote_run_id}.zip")


@router.get(
    "/bundles/{remote_run_id}/colab.ipynb",
    response_class=Response,
    responses={200: {"content": {"application/x-ipynb+json": {}}}},
)
def colab_notebook(remote_run_id: str, session: Db) -> Response:
    """A Colab notebook for this bundle, made on request (format 1 or format 2)."""
    from stratal.bundles.notebook import make_notebook, make_notebook_v2, notebook_problems, render
    from stratal.pretrained.catalog import CATALOG

    row = _get(session, remote_run_id)
    settings = get_settings()
    path = settings.data_dir / row.bundle_path if row.bundle_path else None
    if path is None or not path.is_file():
        raise NotFound(
            f"The bundle {remote_run_id}.zip is no longer on disk, so its notebook would not run.",
            suggested_action="Export a new bundle.",
        )
    version = (
        session.get(DatasetVersion, row.dataset_version_id) if row.dataset_version_id else None
    )
    dataset = session.get(Dataset, version.dataset_id) if version is not None else None
    slug = dataset.slug if dataset is not None else None

    if row.format_version == 2:
        packs_list: list[dict[str, str]] = []
        for pid in list(row.pack_ids or []):
            dp = session.get(DataPack, pid)
            if dp is not None:
                packs_list.append({"pack_id": dp.id, "kind": dp.kind, "sha256": dp.pack_sha256})
        base_display: str | None = None
        base_licence: str | None = None
        base_key = (row.base_model or "").split("@", 1)[0]
        if base_key in CATALOG:
            base_display = CATALOG[base_key].display
            base_licence = CATALOG[base_key].licence
        nb = make_notebook_v2(
            bundle_id=row.id,
            sha256=row.bundle_sha256,
            kind=row.kind,
            family=row.family,
            target_profile=row.target_profile,
            dataset=slug,
            packs=packs_list,
            drop_folder=settings.imports_dir_shown,
            remote_folder=settings.remote_dir_shown,
            base_display=base_display,
            base_licence=base_licence,
        )
    else:
        nb = make_notebook(
            bundle_id=row.id,
            sha256=row.bundle_sha256,
            dataset=slug,
            rank=int(row.config.get("rank", 8)),
            drop_folder=settings.imports_dir_shown,
        )
    text = render(nb)
    problems = notebook_problems(text, [str(settings.data_dir)])
    if problems:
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


def _effective_upload_limit() -> int:
    """Honor monkeypatched UPLOAD_LIMIT in tests; otherwise use settings.bundle_upload_max_mb."""
    if UPLOAD_LIMIT != 200 * 2**20:
        return UPLOAD_LIMIT
    return get_settings().bundle_upload_max_mb * 2**20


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
    """Stream a remote run's ``output.zip`` (``application/zip``, default max 200 MB) to disk
    and enqueue its import verification job. For results over 200 MB use the ``.\\imports\\``
    drop folder or ``POST /bundles/{id}/import-folder`` (REG-1.8)."""
    from stratal.bundles.import_stage import upload_path

    with session.begin():
        row = _get(session, remote_run_id)
        if row.dataset_version_id is None:
            raise Conflict(
                f"{remote_run_id}'s split version was deleted, so its result cannot be checked.",
                suggested_action="Export a new bundle from a split that exists.",
            )
        if row.state == "imported":
            imported_target = row.version_id or row.output_dataset_version_id or row.eval_report_id
            raise Conflict(
                f"{remote_run_id} is already imported as {imported_target}.",
                suggested_action="Open its imported result in Stratal.",
            )
    limit = _effective_upload_limit()
    target = upload_path(get_settings().data_dir, remote_run_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    received = 0
    try:
        with partial.open("wb") as handle:
            async for chunk in request.stream():
                received += len(chunk)
                if received > limit:
                    raise BundleInvalid(
                        "unsafe_zip",
                        f"The upload is over {limit // (2**20)} MB.",
                        "For large results, copy the output folder into .\\remote\\<id>\\ and "
                        "use Import from folder.",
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


@router.post("/bundles/{remote_run_id}/import-folder", status_code=202, response_model=schemas.Job)
def import_bundle_folder(remote_run_id: str, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Import an unzipped remote result directly in place from ``.\\remote\\<id>\\`` with no
    browser upload and no size cap (REG-1.8, ADR-0035 §5)."""
    from stratal.bundles.checks import Refused
    from stratal.bundles.checks_v2 import check_folder_safe

    settings = get_settings()
    with session.begin():
        row = _get(session, remote_run_id)
        if row.dataset_version_id is None:
            raise Conflict(
                f"{remote_run_id}'s split version was deleted, so its result cannot be checked.",
                suggested_action="Export a new bundle from a split that exists.",
            )
        if row.state == "imported":
            raise Conflict(
                f"{remote_run_id} is already imported.",
                suggested_action="Open its imported result in Stratal.",
            )
        if row.format_version != 2:
            raise ValidationFailed(
                f"{remote_run_id} is a format-1 SD 1.5 LoRA bundle; "
                "upload output.zip or use the drop folder.",
                suggested_action="Use POST /bundles/{id}/import or .\\imports\\.",
            )
        try:
            check_folder_safe(Path(settings.remote_dir), remote_run_id)
        except Refused as exc:
            raise BundleInvalid(exc.reason, exc.detail, exc.action) from exc
        job, first = job_service.create_import_job(
            session,
            remote_run_id,
            remote_run_id,
            source="remote_folder",
            dropped=remote_run_id,
        )
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view
