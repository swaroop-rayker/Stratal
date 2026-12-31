"""API endpoints for Data Packs, Weights Packs, and Remote GPU Profiles
(DATA-1.6, RUN-1.14.AC2; ADR-0035 §2–§3).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.bundles.pack_stage import PackExportRequest, create_pack_export_job
from stratal.bundles.packs import PackKind
from stratal.bundles.profiles import DEFAULT_PROFILE_ID, PROFILES
from stratal.core.errors import NotFound
from stratal.core.settings import get_settings
from stratal.db.models import DataPack
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["packs"])
Json = dict[str, Any]


class DataPackView(BaseModel):
    id: str
    kind: str
    dataset_version_id: str | None
    model_version_id: str | None
    external_model_name: str | None
    pack_bytes: int
    pack_sha256: str
    manifest_sha256: str | None
    downloadable: bool
    manifest_summary: Json
    export_job_id: str | None
    created_at: datetime


class DataPackList(BaseModel):
    items: list[DataPackView]


class RemoteGpuProfileView(BaseModel):
    id: str
    display: str
    total_vram_mb: float
    safe_cap_mb: float
    sm_major: int
    sm_minor: int
    native_bf16: bool
    supports_bitsandbytes_quant: bool
    recommended_precision: str


class RemoteGpuProfileList(BaseModel):
    default_profile_id: str
    items: list[RemoteGpuProfileView]


def _pack_view(row: DataPack) -> DataPackView:
    path = get_settings().data_dir / row.pack_path if row.pack_path else None
    summary = dict(row.manifest_summary or {})
    m_sha = summary.get("manifest_sha256")
    return DataPackView(
        id=row.id,
        kind=row.kind,
        dataset_version_id=row.dataset_version_id,
        model_version_id=row.model_version_id,
        external_model_name=row.external_model_name,
        pack_bytes=row.pack_bytes,
        pack_sha256=row.pack_sha256,
        manifest_sha256=str(m_sha) if isinstance(m_sha, str) else None,
        downloadable=path is not None and path.is_file(),
        manifest_summary=summary,
        export_job_id=row.export_job_id,
        created_at=row.created_at,
    )


@router.get("/bundles/profiles", response_model=RemoteGpuProfileList)
def list_remote_gpu_profiles() -> RemoteGpuProfileList:
    """List supported remote GPU target profiles and their safe VRAM budgets (RUN-1.14.AC2)."""
    return RemoteGpuProfileList(
        default_profile_id=DEFAULT_PROFILE_ID,
        items=[
            RemoteGpuProfileView(
                id=p.id,
                display=p.display,
                total_vram_mb=p.total_vram_mb,
                safe_cap_mb=p.safe_cap_mb,
                sm_major=p.sm_major,
                sm_minor=p.sm_minor,
                native_bf16=p.native_bf16,
                supports_bitsandbytes_quant=p.supports_bitsandbytes_quant,
                recommended_precision=p.recommended_precision,
            )
            for p in PROFILES.values()
        ],
    )


@router.post("/packs", status_code=202, response_model=schemas.Job)
def export_pack(
    body: PackExportRequest,
    session: Db,
    enqueue: Queue,
    bus: Redis,
) -> Json:
    """Queue a ``pack_export`` job on ``worker-cpu`` to build a verified Data or Weights Pack."""
    with session.begin():
        job, first, _ = create_pack_export_job(session, body)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


@router.get("/packs", response_model=DataPackList)
def list_packs(
    session: Db,
    kind: PackKind | None = None,
    dataset_version_id: str | None = None,
    model_version_id: str | None = None,
    external_model_name: str | None = None,
) -> DataPackList:
    query = select(DataPack).order_by(DataPack.created_at.desc())
    if kind is not None:
        query = query.where(DataPack.kind == kind)
    if dataset_version_id is not None:
        query = query.where(DataPack.dataset_version_id == dataset_version_id)
    if model_version_id is not None:
        query = query.where(DataPack.model_version_id == model_version_id)
    if external_model_name is not None:
        query = query.where(DataPack.external_model_name == external_model_name)
    rows = session.scalars(query).all()
    return DataPackList(items=[_pack_view(r) for r in rows])


@router.get("/packs/{pack_id}", response_model=DataPackView)
def get_pack(pack_id: str, session: Db) -> DataPackView:
    row = session.get(DataPack, pack_id)
    if row is None:
        raise NotFound(
            f"No pack {pack_id!r}.",
            suggested_action="List available packs with GET /packs.",
        )
    return _pack_view(row)


@router.get(
    "/packs/{pack_id}/download",
    response_class=FileResponse,
    responses={200: {"content": {"application/zip": {}}}},
)
def download_pack(pack_id: str, session: Db) -> FileResponse:
    row = session.get(DataPack, pack_id)
    if row is None:
        raise NotFound(
            f"No pack {pack_id!r}.",
            suggested_action="List available packs with GET /packs.",
        )
    path = get_settings().data_dir / row.pack_path if row.pack_path else None
    if path is None or not path.is_file():
        raise NotFound(
            f"Pack {pack_id}.zip is no longer on disk (purged).",
            suggested_action="Export a new pack from the dataset or model version page.",
        )
    return FileResponse(path, media_type="application/zip", filename=f"{pack_id}.zip")
