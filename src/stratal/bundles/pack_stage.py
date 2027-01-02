"""Data Pack & Weights Pack export job and stage (DATA-1.6, ADR-0035 §2).

Runs on the ``cpu`` queue (``worker-cpu``). Streams accepted rows from Parquet manifests
with ``pre_buffer=False`` (NFR-2, E-024/E-025), strips image EXIF metadata, validates
safetensors headers without loading tensors (NFR-8), builds a deterministic leak-scanned
``pack_manifest.json`` via ``bundles.packs``, writes ``packs/<pack_id>.zip``, verifies the
built archive, and records a ``data_packs`` row.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

from __future__ import annotations

import json
import secrets
import shutil
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from stratal.runtime.stages import StageResult, StageRun

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from stratal.bundles.packs import (
    PACK_MANIFEST_NAME,
    PackKind,
    PackProblem,
    build_pack_manifest,
    verify_pack,
    write_pack_zip,
)
from stratal.core.errors import (
    FieldProblem,
    NotFound,
    StratalError,
    ValidationFailed,
    WeightsDeleted,
)
from stratal.data import registry as data_registry
from stratal.db.models import DataPack, Dataset, DatasetVersion, ExternalModel, Job, ModelVersion
from stratal.mon.events import MetricValue
from stratal.pretrained.catalog import CATALOG, local_path
from stratal.pretrained.inspect import MAX_HEADER_BYTES, PICKLE_MAGIC_PREFIXES
from stratal.pretrained.status import models_dir
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, read_metadata

STAGE = "pack_export"
MB = float(2**20)
_BATCH_ROWS = 2_000

_PACK_ROW_SCHEMA = pa.schema(
    [
        pa.field("row_key", pa.string(), nullable=False),
        pa.field("split", pa.string()),
        pa.field("label", pa.string()),
        pa.field("caption", pa.string()),
        pa.field("text", pa.string()),
        pa.field("record", pa.string()),
        pa.field("target_value", pa.float64()),
        pa.field("tokens", pa.string()),
        pa.field("token_count", pa.int32()),
        pa.field("annotations", pa.string()),
        pa.field("num_boxes", pa.int32()),
        pa.field("file_rel", pa.string()),
        pa.field("mask_rel", pa.string()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
    ]
)

_SAFE_WEIGHT_PACK_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".json", ".txt", ".model", ".spm", ".tiktoken", ".merges"}
)


def pack_path(data_dir: Path, pack_id: str) -> Path:
    return data_dir / "packs" / f"{pack_id}.zip"


class PackExportRequest(BaseModel):
    """``POST /api/v1/packs`` request body (DATA-1.6)."""

    model_config = ConfigDict(extra="forbid")

    kind: PackKind = Field(description="'data' for a dataset version, 'weights' for model weights.")
    dataset_version_id: str | None = Field(
        default=None,
        description="Dataset version ID (required when kind == 'data').",
    )
    model_version_id: str | None = Field(
        default=None,
        description="Trained model version ID (for kind == 'weights').",
    )
    external_model_name: str | None = Field(
        default=None,
        description="Local-only external model slug (for kind == 'weights').",
    )

    @model_validator(mode="after")
    def _validate_target(self) -> PackExportRequest:
        if self.kind == "data":
            if not self.dataset_version_id:
                raise ValueError("dataset_version_id is required when kind is 'data'.")
            if self.model_version_id or self.external_model_name:
                raise ValueError("model_version_id / external_model_name apply only to 'weights'.")
        else:
            if bool(self.model_version_id) == bool(self.external_model_name):
                raise ValueError(
                    "Provide exactly one of model_version_id or external_model_name for 'weights'."
                )
            if self.dataset_version_id:
                raise ValueError("dataset_version_id applies only to 'data' packs.")
        return self


class PackStageConfig(BaseModel):
    """Stage config for ``pack_export``."""

    model_config = ConfigDict(extra="forbid")

    pack_id: str
    kind: PackKind
    dataset_version_id: str | None = None
    model_version_id: str | None = None
    external_model_name: str | None = None


def create_pack_export_job(
    session: Session,
    body: PackExportRequest,
) -> tuple[Job, Any, str]:
    """Validate target and enqueue a ``pack_export`` job on ``worker-cpu``."""
    from stratal.runtime import jobs as job_service

    pack_id = f"pk_{secrets.token_hex(6)}"
    dataset_id: int | None = None
    dataset_slug: str | None = None
    input_version_id: str | None = None

    if body.kind == "data":
        assert body.dataset_version_id is not None
        try:
            version = data_registry.get_version(session, body.dataset_version_id)
        except NotFound as exc:
            raise ValidationFailed(
                f"Unknown dataset version {body.dataset_version_id!r}.",
                errors=[
                    FieldProblem(
                        loc=["dataset_version_id"], msg="unknown version", code="not_found"
                    )
                ],
            ) from exc
        accepted = int((version.counts or {}).get("accepted", 0))
        if accepted <= 0:
            raise ValidationFailed(
                f"Dataset version {version.version_id} has 0 accepted rows.",
                suggested_action="Export a Data Pack from a version with accepted rows.",
                errors=[
                    FieldProblem(loc=["dataset_version_id"], msg="no accepted rows", code="invalid")
                ],
            )
        dataset_id = version.dataset_id
        dataset = session.get(Dataset, version.dataset_id)
        dataset_slug = dataset.slug if dataset is not None else None
        input_version_id = version.version_id
    elif body.model_version_id is not None:
        mv = session.get(ModelVersion, body.model_version_id)
        if mv is None:
            raise NotFound(f"No model version {body.model_version_id!r}.")
        if mv.weights_status != "present" or not mv.weights_path:
            raise WeightsDeleted(
                f"Weights of {mv.id} are not on disk ({mv.weights_status}).",
                suggested_action="Choose a version whose weights are present.",
            )
        if mv.state != "trained":
            raise ValidationFailed(
                f"{mv.id} is {mv.state}; only trained versions can export a Weights Pack.",
                errors=[FieldProblem(loc=["model_version_id"], msg="not trained", code="invalid")],
            )
        if (mv.config or {}).get("model", {}).get("kind") == "sklearn":
            raise ValidationFailed(
                f"{mv.id} is a classical scikit-learn model; classical models run locally on CPU.",
                suggested_action="Export PyTorch builder or adapter weights only.",
                errors=[
                    FieldProblem(loc=["model_version_id"], msg="classical model", code="invalid")
                ],
            )
    else:
        assert body.external_model_name is not None
        if body.external_model_name in CATALOG:
            raise ValidationFailed(
                f"{body.external_model_name!r} is an allow-listed Hugging Face Hub base; "
                "remote bundles download it directly at its pinned revision instead of packing it.",
                suggested_action="Reference the Hub base directly in the bundle.",
                errors=[FieldProblem(loc=["external_model_name"], msg="hub model", code="invalid")],
            )
        ext = session.get(ExternalModel, body.external_model_name)
        if ext is None:
            raise NotFound(f"No external model {body.external_model_name!r}.")
        if ext.source_kind == "huggingface":
            raise ValidationFailed(
                f"{ext.name!r} is a Hugging Face Hub external model ({ext.repo_id}); "
                "remote bundles download it directly at its pinned revision instead of packing it.",
                suggested_action="Reference the Hub base directly in the bundle.",
                errors=[FieldProblem(loc=["external_model_name"], msg="hub model", code="invalid")],
            )

    cfg = PackStageConfig(
        pack_id=pack_id,
        kind=body.kind,
        dataset_version_id=body.dataset_version_id,
        model_version_id=body.model_version_id,
        external_model_name=body.external_model_name,
    ).model_dump(mode="json")
    job, first = job_service.create_job_from_plan(
        session,
        kind="export",
        spec={
            "kind": "export",
            "export_kind": "pack",
            "pack_id": pack_id,
            "pack_kind": body.kind,
            "dataset": dataset_slug,
            "stages": {STAGE: cfg},
        },
        plan=[(STAGE, cfg)],
        dataset_id=dataset_id,
        input_version_id=input_version_id,
    )
    return job, first, pack_id


def _copy_clean_blob(source: Path, target: Path, fmt: str | None) -> None:
    """Copy a dataset file into a Data Pack, stripping EXIF from images (ADR-0027 rule 7)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    ext = target.suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp") or (fmt or "").lower() in (
        "jpeg",
        "jpg",
        "png",
        "webp",
    ):
        from PIL import Image

        with Image.open(source) as opened:
            mode = opened.mode if opened.mode in ("RGB", "RGBA", "L", "P") else "RGB"
            converted = opened.convert(mode)
            clean = Image.new(mode, converted.size)
            if mode == "P":
                pal = converted.getpalette()
                if pal:
                    clean.putpalette(pal)
            clean.paste(converted)
            if ext in (".jpg", ".jpeg"):
                clean.convert("RGB").save(target, format="JPEG", quality=94)
            elif ext == ".webp":
                clean.save(target, format="WEBP", quality=94)
            else:
                clean.save(target, format="PNG")
    else:
        shutil.copyfile(source, target)


def _check_safetensors_header(path: Path) -> int:
    """Verify ``path`` is valid safetensors (zero pickle magic, NFR-8) and return tensor count."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        for magic in PICKLE_MAGIC_PREFIXES:
            if prefix.startswith(magic):
                raise StratalError(
                    f"{path.name} contains pickle magic bytes, not safetensors (NFR-8).",
                    suggested_action="Only valid safetensors weights can enter a Weights Pack.",
                )
        if len(prefix) < 8:
            raise StratalError(f"{path.name} is truncated (< 8 bytes).")
        header_len = int(struct.unpack("<Q", prefix)[0])
        if header_len <= 0 or header_len > MAX_HEADER_BYTES:
            raise StratalError(f"{path.name} has invalid safetensors header size {header_len}.")
        try:
            header = json.loads(handle.read(header_len).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise StratalError(f"{path.name} has malformed safetensors JSON header.") from exc
    if not isinstance(header, dict):
        raise StratalError(f"{path.name} safetensors header is not an object.")
    tensors = [k for k in header if k != "__metadata__"]
    if not tensors:
        raise StratalError(f"{path.name} contains zero tensors.")
    return len(tensors)


PACK_ROW_SCHEMA = _PACK_ROW_SCHEMA
copy_clean_blob = _copy_clean_blob
check_safetensors_header = _check_safetensors_header


def _stage_data_pack(
    run: StageRun,
    staging: Path,
    version_id: str,
) -> tuple[str, dict[str, Any]]:
    with Session(run.engine) as session:
        version = session.get(DatasetVersion, version_id)
        if version is None:
            raise NotFound(f"Dataset version {version_id!r} no longer exists.")
        dataset = session.get(Dataset, version.dataset_id)
        slug = dataset.slug if dataset is not None else "dataset"
        manifest_file = run.data_dir / version.manifest_path
        dtype = version.dtype or "image_caption"
        stage_name = version.stage

    if not manifest_file.is_file():
        raise NotFound(f"Manifest file for {version_id} is missing on disk.")

    meta = read_metadata(manifest_file)
    # Strip any accidental host path keys while preserving schema/classes/languages.
    safe_meta = {
        k: v
        for k, v in meta.items()
        if not any(bad in v for bad in ("/data/", "/sources/", "C:\\", "D:\\"))
    }
    blobs = BlobStore(run.data_dir)
    rows_parquet = staging / "rows.parquet"
    accepted_count = 0
    split_counts: dict[str, int] = {}
    file_index = 0
    mask_index = 0

    with (
        pq.ParquetFile(manifest_file, pre_buffer=False) as reader,
        pq.ParquetWriter(rows_parquet, _PACK_ROW_SCHEMA) as writer,
    ):
        avail = set(reader.schema_arrow.names)
        for batch in reader.iter_batches(batch_size=_BATCH_ROWS, use_threads=False):
            run.ctx.raise_if_cancelled()
            raw_rows: list[dict[str, Any]] = batch.to_pylist()
            out_rows: list[dict[str, Any]] = []
            for row in raw_rows:
                if row.get("status") != STATUS_ACCEPTED:
                    continue
                accepted_count += 1
                sp = str(row.get("split") or "")
                if sp:
                    split_counts[sp] = split_counts.get(sp, 0) + 1

                blob_sha = row.get("derived_sha256") or row.get("sha256")
                file_rel: str | None = None
                if isinstance(blob_sha, str) and blob_sha:
                    src_blob = blobs.path_for(blob_sha)
                    if src_blob.is_file():
                        file_index += 1
                        fmt = str(row.get("format") or "").lower()
                        ext = (
                            ".jpg"
                            if fmt in ("jpg", "jpeg")
                            else (
                                ".png"
                                if fmt == "png"
                                else (".webp" if fmt == "webp" else ".bin_data")
                            )
                        )
                        if ext == ".bin_data":
                            ext = ".dat"
                        file_rel = f"files/{file_index}{ext}"
                        _copy_clean_blob(src_blob, staging / file_rel, fmt)

                mask_sha = (
                    row.get("derived_mask_sha256") if "derived_mask_sha256" in avail else None
                ) or (row.get("mask_sha256") if "mask_sha256" in avail else None)
                mask_rel: str | None = None
                if isinstance(mask_sha, str) and mask_sha:
                    src_mask = blobs.path_for(mask_sha)
                    if src_mask.is_file():
                        mask_index += 1
                        mask_rel = f"masks/{mask_index}.png"
                        _copy_clean_blob(src_mask, staging / mask_rel, "png")

                w = row.get("derived_width") or row.get("width")
                h = row.get("derived_height") or row.get("height")
                out_rows.append(
                    {
                        "row_key": str(row["row_key"]),
                        "split": row.get("split"),
                        "label": row.get("label"),
                        "caption": row.get("refined_caption") or row.get("caption"),
                        "text": row.get("text"),
                        "record": row.get("record"),
                        "target_value": (
                            float(row["target_value"])
                            if row.get("target_value") is not None
                            else None
                        ),
                        "tokens": row.get("tokens"),
                        "token_count": (
                            int(row["token_count"]) if row.get("token_count") is not None else None
                        ),
                        "annotations": row.get("annotations") if "annotations" in avail else None,
                        "num_boxes": (
                            int(row["num_boxes"])
                            if ("num_boxes" in avail and row.get("num_boxes") is not None)
                            else None
                        ),
                        "file_rel": file_rel,
                        "mask_rel": mask_rel,
                        "width": int(w) if w is not None else None,
                        "height": int(h) if h is not None else None,
                    }
                )
            if out_rows:
                table = pa.Table.from_pylist(out_rows, schema=_PACK_ROW_SCHEMA)
                writer.write_table(table)
                run.ctx.emit(
                    stage=STAGE,
                    substage="rows",
                    message=f"Packed {accepted_count:,} accepted rows ({file_index:,} files)",
                    step=accepted_count,
                )

    if accepted_count == 0:
        raise ValidationFailed(f"Dataset version {version_id} yielded 0 accepted rows.")

    summary: dict[str, Any] = {
        "dataset": slug,
        "dataset_version_id": version_id,
        "dtype": dtype,
        "stage": stage_name,
        "accepted_rows": accepted_count,
        "splits": split_counts,
        "files_copied": file_index,
        "masks_copied": mask_index,
        "metadata": safe_meta,
    }
    return version_id, summary


def _sanitize_json_file(src: Path, dst: Path, extra_forbidden: list[str]) -> None:
    """Copy a JSON config file while stripping any local absolute path fields (rule 7)."""
    text = src.read_text(encoding="utf-8")
    for needle in ("/data/", "/sources/", "/local-models/", "/inspect/", *extra_forbidden):
        if needle and needle in text:
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                cleaned = _strip_paths_in_obj(cast(dict[str, Any], parsed), extra_forbidden)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(
                    json.dumps(cleaned, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _strip_paths_in_obj(obj: Any, extra: list[str]) -> Any:
    needles = ("/data/", "/sources/", "/local-models/", "/inspect/", "D:\\", "C:\\", *extra)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in cast(dict[str, Any], obj).items():
            out[str(k)] = _strip_paths_in_obj(v, extra)
        return out
    if isinstance(obj, list):
        return [_strip_paths_in_obj(x, extra) for x in cast(list[Any], obj)]
    if isinstance(obj, str) and any(n and n in obj for n in needles):
        return Path(obj.replace("\\", "/")).name
    return obj


def _stage_weights_pack(
    run: StageRun,
    staging: Path,
    *,
    model_version_id: str | None,
    external_model_name: str | None,
) -> tuple[str, dict[str, Any]]:
    extra_forbidden = [str(run.data_dir)]
    safetensors_count = 0
    tensor_count = 0

    if model_version_id is not None:
        with Session(run.engine) as session:
            mv = session.get(ModelVersion, model_version_id)
            if mv is None:
                raise NotFound(f"No model version {model_version_id!r}.")
            if mv.weights_status != "present" or not mv.weights_path:
                raise WeightsDeleted(f"Weights of {mv.id} were deleted.")
            src_root = run.data_dir / mv.weights_path
            weights_kind = mv.weights_kind
            base_model = mv.base_model
            mv_config = _strip_paths_in_obj(dict(mv.config or {}), extra_forbidden)
        source_id = model_version_id
        summary_meta: dict[str, Any] = {
            "model_version_id": model_version_id,
            "weights_kind": weights_kind,
            "base_model": base_model,
        }
        (staging / "version_meta.json").write_text(
            json.dumps(
                {
                    "model_version_id": model_version_id,
                    "weights_kind": weights_kind,
                    "base_model": base_model,
                    "config": mv_config,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        assert external_model_name is not None
        with Session(run.engine) as session:
            ext = session.get(ExternalModel, external_model_name)
            if ext is None:
                raise NotFound(f"No external model {external_model_name!r}.")
            if ext.source_kind == "huggingface":
                raise ValidationFailed(f"{ext.name!r} is a Hugging Face Hub model.")
            role = ext.role
            family = ext.family
            licence = ext.licence
        src_root = local_path(models_dir(run.data_dir), external_model_name)
        source_id = f"external:{external_model_name}"
        summary_meta = {
            "external_model_name": external_model_name,
            "role": role,
            "family": family,
            "licence": licence,
        }

    if not src_root.is_dir():
        raise NotFound(f"Weights directory for {source_id} is missing on disk.")

    resolved_root = src_root.resolve()
    for path in sorted(src_root.rglob("*")):
        if path.is_symlink():
            raise StratalError(f"Refusing symlink {path.name!r} in weights folder.")
        if not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise StratalError(f"{path.name!r} escapes weights root.")
        rel = resolved.relative_to(resolved_root).as_posix()
        if rel in ("stratal-model.json", PACK_MANIFEST_NAME):
            continue
        suffix = path.suffix.lower()
        if suffix not in _SAFE_WEIGHT_PACK_SUFFIXES:
            continue
        dst = staging / "weights" / rel
        if suffix == ".safetensors":
            tensor_count += _check_safetensors_header(resolved)
            safetensors_count += 1
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolved, dst)
        elif suffix == ".json":
            _sanitize_json_file(resolved, dst, extra_forbidden)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolved, dst)

    if safetensors_count == 0:
        raise ValidationFailed(
            f"{source_id} contains no .safetensors files; only safetensors can be packed (NFR-8).",
            suggested_action="Choose a safetensors model or adapter version.",
        )

    summary_meta["safetensors_files"] = safetensors_count
    summary_meta["tensor_count"] = tensor_count
    return source_id, summary_meta


def run_pack_export(run: StageRun) -> StageResult:
    """Execute the ``pack_export`` stage on ``worker-cpu`` (DATA-1.6)."""
    from stratal.runtime.stages import StageResult

    config = PackStageConfig.model_validate(run.config)
    target = pack_path(run.data_dir, config.pack_id)
    staging = target.with_name(f".{target.stem}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        if config.kind == "data":
            assert config.dataset_version_id is not None
            source_id, summary = _stage_data_pack(run, staging, config.dataset_version_id)
        else:
            source_id, summary = _stage_weights_pack(
                run,
                staging,
                model_version_id=config.model_version_id,
                external_model_name=config.external_model_name,
            )

        manifest = build_pack_manifest(
            staging,
            pack_id=config.pack_id,
            kind=config.kind,
            source_id=source_id,
            summary=summary,
            forbidden_strings=[str(run.data_dir)],
        )
        manifest_sha = manifest.manifest_sha256()
        summary_with_hash = {
            **summary,
            "manifest_sha256": manifest_sha,
            "file_count": len(manifest.files),
        }
        run.ctx.emit(
            stage=STAGE,
            substage="zip",
            message=(
                f"Writing {config.kind} pack {config.pack_id}.zip ({len(manifest.files):,} files)"
            ),
        )
        size, digest = write_pack_zip(staging, target, manifest)
        shutil.rmtree(staging, ignore_errors=True)

        # Immediate round-trip verification before publishing row (DATA-1.6.AC1).
        verify_pack(
            target,
            expected_pack_id=config.pack_id,
            expected_kind=config.kind,
            expected_manifest_sha256=manifest_sha,
        )
    except PackProblem as exc:
        shutil.rmtree(staging, ignore_errors=True)
        target.unlink(missing_ok=True)
        raise StratalError(
            f"Pack export failed verification ({exc.reason}): {exc.detail}",
            suggested_action="Inspect the source version/weights and export again.",
        ) from exc
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        target.unlink(missing_ok=True)
        raise

    with Session(run.engine) as session, session.begin():
        row = DataPack(
            id=config.pack_id,
            kind=config.kind,
            dataset_version_id=config.dataset_version_id,
            model_version_id=config.model_version_id,
            external_model_name=config.external_model_name,
            pack_path=target.relative_to(run.data_dir).as_posix(),
            pack_bytes=size,
            pack_sha256=digest,
            manifest_summary=summary_with_hash,
            export_job_id=run.ctx.job_id,
        )
        session.add(row)

    metrics: dict[str, MetricValue] = {
        "pack_id": config.pack_id,
        "pack_kind": config.kind,
        "pack_bytes": size,
        "pack_sha256": digest,
        "manifest_sha256": manifest_sha,
        "files": len(manifest.files),
    }
    run.ctx.emit(
        stage=STAGE,
        substage="done",
        message=f"Verified {config.kind} pack {config.pack_id}.zip ({size / MB:.1f} MB)",
        metrics=metrics,
    )
    return StageResult(metrics=metrics)
