"""External pretrained model onboarding API — Hub & Local PC (REG-1.6, ADR-0034 §2).

Endpoints:
- ``POST /pretrained-models/propose``: Hugging Face metadata-only proposal.
- ``GET /pretrained-models/local/folders``: list local folders in local-models / inspect.
- ``POST /pretrained-models/local/scan``: header-only security scan & auto-config.
- ``POST /pretrained-models/local/import``: approve & stream-copy a local folder.
- ``POST /pretrained-models/local/preflight``: preflight browser-selected PC files.
- ``PUT /pretrained-models/local/sessions/{session_id}/files``: stream one approved file.
- ``POST /pretrained-models/local/sessions/{session_id}/commit``: commit staged upload.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from stratal.api.jobs import Db
from stratal.core.errors import ValidationFailed
from stratal.core.settings import get_settings
from stratal.pretrained.local_import import (
    PreflightFile,
    commit_upload_session,
    import_local_folder,
    list_local_folders,
    preflight_upload,
    receive_upload_file,
    scan_local_folder,
)
from stratal.pretrained.propose import propose_hf_model, register_external_model
from stratal.pretrained.remote_inspect import inspect_hf_repo

router = APIRouter(tags=["models"])
Json = dict[str, Any]
LocalRootKind = Literal["local_models", "inspect"]


def _resolve_root(kind: LocalRootKind) -> Path:
    settings = get_settings()
    return settings.local_models_dir if kind == "local_models" else settings.inspect_dir


class ProposeHubRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=3, max_length=200)
    revision: str | None = Field(default=None, max_length=128)
    role: str | None = Field(default=None, max_length=40)
    name: str | None = Field(default=None, max_length=80)
    approve: bool = Field(
        default=False,
        description="When true and proposal is approved_for_catalog, register immediately in "
        "external_models so `models pull` can fetch it without editing catalog.py.",
    )


@router.post("/pretrained-models/propose")
def propose_pretrained_model(body: ProposeHubRequest, session: Db) -> Json:
    """Inspect a Hugging Face repo's metadata only — never downloads weights (REG-1.6)."""
    proposal = propose_hf_model(
        body.repo_id, revision=body.revision, role=body.role, name=body.name
    )
    registered = False
    if body.approve:
        if not proposal.approved_for_catalog:
            first = proposal.issues[0]
            raise ValidationFailed(
                first.detail,
                suggested_action=first.suggested_action,
                errors=[
                    {"loc": ["repo_id"], "msg": i.detail, "code": i.code} for i in proposal.issues
                ],
            )
        with session.begin():
            register_external_model(session, get_settings().data_dir, proposal)
        registered = True
    return {**proposal.view(), "registered": registered}


@router.get("/pretrained-models/inspect-hf")
def inspect_remote_hf_model(
    repo_id: str = Query(min_length=2, max_length=200),
    revision: str | None = Query(default=None, max_length=128),
    component: str | None = Query(default=None, max_length=120),
) -> Json:
    """Header-only remote Hugging Face inspection via HTTP Range (0 weight bytes, REG-1.9/1.11)."""
    report = inspect_hf_repo(repo_id, revision=revision, component=component)
    return report.model_dump(mode="json")


@router.get("/pretrained-models/local/folders")
def list_local_model_folders() -> Json:
    """List candidate model folders under ``.\\local-models\\`` and ``.\\inspect\\``."""
    settings = get_settings()
    entries = list_local_folders(
        [("local_models", settings.local_models_dir), ("inspect", settings.inspect_dir)]
    )
    return {
        "local_models_dir_shown": settings.local_models_dir_shown,
        "inspect_dir_shown": settings.inspect_dir_shown,
        "items": [e.view() for e in entries],
    }


class LocalScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_root: LocalRootKind = "local_models"
    rel_path: str = Field(min_length=1, max_length=300)
    name: str | None = Field(default=None, max_length=80)
    display: str | None = Field(default=None, max_length=120)
    role: str | None = Field(default=None, max_length=40)
    licence: str | None = Field(default=None, max_length=120)


@router.post("/pretrained-models/local/scan")
def scan_local_model(body: LocalScanRequest) -> Json:
    """Header-only scan & auto-config of a local PC folder (zero weight reading, REG-1.6)."""
    root = _resolve_root(body.source_root)
    proposal = scan_local_folder(
        root,
        body.rel_path,
        name=body.name,
        display=body.display,
        role=body.role,
        licence=body.licence,
    )
    return proposal.view()


@router.post("/pretrained-models/local/import")
def import_local_model(body: LocalScanRequest, session: Db) -> Json:
    """Approve & stream-copy a local PC folder into ``/data/models/`` and register it (REG-1.6)."""
    root = _resolve_root(body.source_root)
    with session.begin():
        model, proposal = import_local_folder(
            session,
            get_settings().data_dir,
            root,
            body.rel_path,
            name=body.name,
            display=body.display,
            role=body.role,
            licence=body.licence,
        )
    return {**proposal.view(), "registered": True, "imported_name": model.name}


class PreflightFileBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=300)
    size: int = Field(ge=0)
    head_b64: str | None = Field(default=None, max_length=120_000)


class PreflightUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder_name: str = Field(min_length=1, max_length=120)
    files: list[PreflightFileBody] = Field(min_length=1, max_length=200)
    config_json: dict[str, Any] | None = None
    license_text: str | None = Field(default=None, max_length=100_000)
    readme_text: str | None = Field(default=None, max_length=200_000)
    name: str | None = Field(default=None, max_length=80)
    display: str | None = Field(default=None, max_length=120)
    role: str | None = Field(default=None, max_length=40)
    licence: str | None = Field(default=None, max_length=120)


@router.post("/pretrained-models/local/preflight")
def preflight_local_upload(body: PreflightUploadRequest) -> Json:
    """Validate browser-selected PC model files before transferring any weight bytes (REG-1.6)."""
    proposal, session_id = preflight_upload(
        get_settings().data_dir,
        folder_name=body.folder_name,
        files=[PreflightFile(f.path, f.size, f.head_b64) for f in body.files],
        config_json=body.config_json,
        license_text=body.license_text,
        readme_text=body.readme_text,
        name=body.name,
        display=body.display,
        role=body.role,
        licence=body.licence,
    )
    return {**proposal.view(), "session_id": session_id}


@router.put("/pretrained-models/local/sessions/{session_id}/files")
async def upload_local_model_file(
    session_id: str,
    request: Request,
    path: str = Query(min_length=1, max_length=300),
) -> Json:
    """Stream one approved file into a preflighted upload session (1 MiB chunks, REG-1.6)."""
    data_dir = get_settings().data_dir

    async def _collect() -> list[bytes]:
        # Stream chunks to disk directly through a temporary generator would be ideal,
        # so write directly inside async streaming loop to keep RAM O(1 MiB)!
        return []

    del _collect
    # Write directly from async request.stream() so multi-GB files never buffer in RAM.
    import hashlib
    import json
    import os

    from stratal.core.errors import NotFound, PathOutsideRoot
    from stratal.pretrained.local_import import (
        session_dir,
        validate_weight_file_on_disk,
    )

    sdir = session_dir(data_dir, session_id)
    meta_path = sdir / "session.json"
    if not meta_path.is_file():
        raise NotFound(f"Upload session {session_id} not found.")
    meta = dict(json.loads(meta_path.read_text(encoding="utf-8")))
    norm = path.replace("\\", "/").lstrip("/")
    allowed = {f["path"]: int(f["size"]) for f in meta["proposal"]["included_files"]}
    if norm not in allowed:
        raise ValidationFailed(
            f"{norm!r} was not approved in preflight.",
            suggested_action="Upload only files listed in included_files.",
        )
    files_root = sdir / "files"
    dest = (files_root / norm).resolve()
    try:
        dest.relative_to(files_root.resolve())
    except ValueError:
        raise PathOutsideRoot(f"Path {norm!r} escapes upload staging directory.") from None
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    total = 0
    try:
        with partial.open("wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                digest.update(chunk)
                out.write(chunk)
                total += len(chunk)
        if norm.lower().endswith((".safetensors", ".gguf")):
            issue, _ = validate_weight_file_on_disk(partial, norm)
            if issue is not None:
                raise ValidationFailed(issue.detail, suggested_action=issue.suggested_action)
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)

    sha = digest.hexdigest()
    received = dict(meta.get("received") or {})
    received[norm] = {"size": total, "sha256": sha}
    meta["received"] = received
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "session_id": session_id,
        "path": norm,
        "size": total,
        "sha256": sha,
        "received_count": len(received),
        "expected_count": len(allowed),
    }


@router.post("/pretrained-models/local/sessions/{session_id}/commit")
def commit_local_upload(session_id: str, session: Db) -> Json:
    """Commit all uploaded files into ``/data/models/`` and register the model (REG-1.6)."""
    with session.begin():
        model, proposal = commit_upload_session(session, get_settings().data_dir, session_id)
    return {**proposal.view(), "registered": True, "imported_name": model.name}


# Re-export receive_upload_file so pyright sees it used cleanly from local_import.
__all__ = ["receive_upload_file", "router"]
