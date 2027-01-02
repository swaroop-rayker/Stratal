"""Format-2 multi-family remote bundle export stage (RUN-1.14, RUN-1.15, EVAL-1.6, ADR-0035).

Runs on the ``cpu`` queue. Exports ``kind in ('train', 'eval', 'infer')`` across
``builder``, ``encoder_adapter``, ``vision_adapter``, ``seq2seq_adapter``, ``qlora``,
and ``image_lora`` (for ``infer``):
- Copies byte-identical standalone modules into ``stratal_remote/`` (and ``stratal/build/*``
  for builder graphs) with zero DB/Celery/API imports (`RUN-1.14.AC1`).
- Either embeds small data (`<= 250 MB`, EXIF-stripped) or references a verified Data Pack.
- Either embeds small starting weights (`<= 500 MB`, safetensors header checked) or
  references a verified Weights Pack; Hub bases stay unbundled at pinned revisions.
- Scans the finished zip with ``allow.scan_zip`` (rule 7) before offering it for download.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy.orm import Session

from stratal.bundles.allow import scan_zip
from stratal.bundles.config import (
    BUNDLE_FORMAT_V2,
    REQUIREMENTS_V2,
    STAGE_V2,
    BundleV2StageConfig,
)
from stratal.bundles.export_stage import bundle_path, sha256
from stratal.bundles.pack_stage import (
    PACK_ROW_SCHEMA,
    check_safetensors_header,
    copy_clean_blob,
)
from stratal.bundles.packs import canonical_pack_relpath
from stratal.core.errors import StratalError
from stratal.data import registry as data_registry
from stratal.db.models import (
    DataPack,
    Dataset,
    ExternalModel,
    ModelLineage,
    ModelVersion,
    RemoteRun,
)
from stratal.mon.events import MetricValue
from stratal.pretrained.catalog import CATALOG, get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, read_metadata

if TYPE_CHECKING:
    from stratal.runtime.stages import StageResult, StageRun

MB = 2**20
INLINE_DATA_LIMIT_BYTES = 250 * MB
INLINE_WEIGHTS_LIMIT_BYTES = 500 * MB
_BATCH_ROWS = 2_000

SRC_STRATAL = Path(__file__).resolve().parent.parent
FILES_DIR = Path(__file__).resolve().parent / "files"

# Byte-identical standalone modules copied into every format-2 bundle (RUN-1.14.AC1).
REMOTE_CORE_MODULES: tuple[tuple[Path, str], ...] = (
    (SRC_STRATAL / "bundles" / "packs.py", "stratal_remote/packs.py"),
    (SRC_STRATAL / "train" / "remote_runner.py", "stratal_remote/remote_runner.py"),
    (SRC_STRATAL / "train" / "adapter_core.py", "stratal_remote/adapter_core.py"),
)

# Byte-identical pure builder modules copied when family == "builder".
BUILDER_STANDALONE_MODULES: tuple[str, ...] = (
    "core/errors.py",
    "storage/manifest.py",
    "data/dataset_types.py",
    "build/__init__.py",
    "build/shapes.py",
    "build/layers.py",
    "build/spec.py",
    "build/spec_v2.py",
    "build/fixes.py",
    "build/compile.py",
    "build/compile_v2.py",
    "build/compile_layers_v2.py",
    "build/scratch.py",
    "build/scratch_v2.py",
)

_SAFE_INLINE_WEIGHT_FILES = {
    "model.safetensors",
    "adapter_model.safetensors",
    "adapter_config.json",
    "model.json",
    "config.json",
    "vocab.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "preprocessor_config.json",
    "merges.json",
    "merges.txt",
    "vocab.txt",
    "sentencepiece.bpe.model",
    "spiece.model",
    "source.spm",
    "target.spm",
}


def _copy_standalone_code(staging: Path, family: str) -> None:
    """Copy byte-identical Stratal modules into ``staging`` (RUN-1.14.AC1)."""
    shutil.copyfile(FILES_DIR / "run_v2.py", staging / "run.py")
    (staging / "stratal_remote").mkdir(parents=True, exist_ok=True)
    (staging / "stratal_remote" / "__init__.py").write_text(
        '"""Stratal standalone remote modules, copied byte-identically (ADR-0035 §4)."""\n',
        encoding="utf-8",
    )
    for src, rel in REMOTE_CORE_MODULES:
        dst = staging / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    if family == "builder":
        for pkg_init in (
            "stratal/__init__.py",
            "stratal/core/__init__.py",
            "stratal/storage/__init__.py",
            "stratal/data/__init__.py",
        ):
            p = staging / pkg_init
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("", encoding="utf-8")
        for rel_src in BUILDER_STANDALONE_MODULES:
            src = SRC_STRATAL / rel_src
            if src.is_file():
                dst = staging / "stratal" / rel_src
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        lib_dir = SRC_STRATAL / "build" / "library"
        if lib_dir.is_dir():
            for py in sorted(lib_dir.glob("*.py")):
                dst = staging / "stratal" / "build" / "library" / py.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(py, dst)


def _export_inline_data(
    run: StageRun,
    staging: Path,
    version_id: str,
    *,
    kind: str,
) -> dict[str, Any]:
    """Stream accepted rows into ``staging/data/`` (EXIF stripped, <= 250 MB cap)."""
    with Session(run.engine) as session:
        version, manifest_path = data_registry.manifest_for(session, run.data_dir, version_id)
        dtype = version.dtype
    meta = read_metadata(manifest_path)
    blobs = BlobStore(run.data_dir)
    data_dir = staging / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(manifest_path, pre_buffer=False)
    out_rows = data_dir / "rows.parquet"
    writer = pq.ParquetWriter(out_rows, PACK_ROW_SCHEMA, compression="snappy")
    total_rows = 0
    split_counts: dict[str, int] = {}
    classes_seen: set[str] = set()
    file_index = 0
    files_bytes = 0
    row_keys_hash = hashlib.sha256()
    target_rows = 0
    try:
        for batch in pf.iter_batches(batch_size=_BATCH_ROWS):
            run.ctx.raise_if_cancelled()
            out_batch: list[dict[str, Any]] = []
            for row in batch.to_pylist():
                if row.get("status") != STATUS_ACCEPTED:
                    continue
                sp = str(row.get("split") or "train")
                if kind == "eval" and sp != "test":
                    continue
                lbl = row.get("label")
                if lbl is not None:
                    classes_seen.add(str(lbl))
                file_rel: str | None = None
                mask_rel: str | None = None
                sha = row.get("sha256")
                if sha:
                    src = blobs.path_for(str(sha))
                    if src.is_file():
                        file_index += 1
                        fmt = row.get("format")
                        ext = f".{str(fmt).lower()}" if fmt else (src.suffix.lower() or ".bin")
                        if ext == ".jpeg":
                            ext = ".jpg"
                        file_rel = canonical_pack_relpath(f"files/{file_index}{ext}", kind="data")
                        dst = data_dir / file_rel
                        copy_clean_blob(src, dst, str(fmt) if fmt else None)
                        files_bytes += dst.stat().st_size
                        if files_bytes > INLINE_DATA_LIMIT_BYTES:
                            raise StratalError(
                                f"Dataset {version_id} exceeds the 250 MB inline bundle limit "
                                f"({files_bytes / MB:.1f} MB so far).",
                                suggested_action=(
                                    "Export a reusable Data Pack first (Datasets → Export data "
                                    "pack…) and attach it to this bundle."
                                ),
                            )
                mask_sha = row.get("mask_sha256")
                if mask_sha:
                    msrc = blobs.path_for(str(mask_sha))
                    if msrc.is_file():
                        file_index += 1
                        mask_rel = canonical_pack_relpath(f"files/{file_index}.png", kind="data")
                        mdst = data_dir / mask_rel
                        copy_clean_blob(msrc, mdst, "png")
                        files_bytes += mdst.stat().st_size

                rk = str(row.get("row_key") or f"row_{total_rows}")
                row_keys_hash.update((rk + "\n").encode("utf-8"))
                out_batch.append(
                    {
                        "row_key": rk,
                        "split": sp,
                        "label": str(lbl) if lbl is not None else None,
                        "caption": str(row["caption"]) if row.get("caption") is not None else None,
                        "text": str(row["text"]) if row.get("text") is not None else None,
                        "record": str(row["record"]) if row.get("record") is not None else None,
                        "target_value": float(row["target_value"])
                        if row.get("target_value") is not None
                        else None,
                        "tokens": str(row["tokens"]) if row.get("tokens") is not None else None,
                        "token_count": int(row["token_count"])
                        if row.get("token_count") is not None
                        else None,
                        "annotations": str(row["annotations"])
                        if row.get("annotations") is not None
                        else None,
                        "num_boxes": int(row["num_boxes"])
                        if row.get("num_boxes") is not None
                        else None,
                        "file_rel": file_rel,
                        "mask_rel": mask_rel,
                        "width": int(row["width"]) if row.get("width") is not None else None,
                        "height": int(row["height"]) if row.get("height") is not None else None,
                    }
                )
                total_rows += 1
                if kind == "eval" or sp == "test":
                    target_rows += 1
                split_counts[sp] = split_counts.get(sp, 0) + 1
            if out_batch:
                writer.write_table(pa.Table.from_pylist(out_batch, schema=PACK_ROW_SCHEMA))
    finally:
        writer.close()

    if total_rows == 0:
        raise StratalError(
            f"Version {version_id} has 0 eligible accepted rows for remote {kind}.",
            suggested_action="Export from a split version with accepted rows.",
        )
    total_bytes = out_rows.stat().st_size + files_bytes
    if total_bytes > INLINE_DATA_LIMIT_BYTES:
        raise StratalError(
            f"Inline dataset data is {total_bytes / MB:.1f} MB (over 250 MB cap).",
            suggested_action="Export a Data Pack first and reference its pack ID.",
        )
    return {
        "rows": total_rows,
        "target_rows": target_rows if kind == "eval" else total_rows,
        "splits": split_counts,
        "files": file_index,
        "bytes": total_bytes,
        "dtype": dtype,
        "classes": sorted(classes_seen),
        "table_schema": meta.get("table_schema"),
        "row_keys_sha256": row_keys_hash.hexdigest(),
    }


def _copy_inline_weights(src_dir: Path, staging: Path) -> list[str]:
    """Copy verified safetensors + JSON weights <= 500 MB into ``staging/weights/``."""
    w_dir = staging / "weights"
    w_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    total = 0
    for item in sorted(src_dir.iterdir()):
        if not item.is_file() or item.is_symlink():
            continue
        if item.name not in _SAFE_INLINE_WEIGHT_FILES:
            continue
        if item.suffix.lower() == ".safetensors":
            check_safetensors_header(item)
        total += item.stat().st_size
        if total > INLINE_WEIGHTS_LIMIT_BYTES:
            raise StratalError(
                f"Starting weights exceed the 500 MB inline bundle limit ({total / MB:.1f} MB).",
                suggested_action=(
                    "Export a Weights Pack first (Models → Export weights pack…) and attach it."
                ),
            )
        dst = w_dir / item.name
        shutil.copyfile(item, dst)
        copied.append(f"weights/{item.name}")
    if not copied:
        raise StratalError(
            f"No exportable safetensors weights found in {src_dir.name}.",
            suggested_action="Ensure the source model version has present safetensors weights.",
        )
    return copied


def _resolve_base_info(
    session: Session,
    data_dir: Path,
    base_name: str | None,
    staging: Path,
    *,
    weights_pack_id: str | None,
) -> tuple[dict[str, Any], str, str, str, list[str]]:
    """Return ``(base_dict, base_model_label, display, licence, extra_inline_weight_files)``."""
    if not base_name:
        return (
            {"model": "scratch:builder"},
            "scratch:builder",
            "Builder network (from scratch)",
            "Owner-authored architecture",
            [],
        )
    if base_name in CATALOG:
        entry = get_model(base_name)
        return (
            {
                "model": f"{entry.name}@{entry.revision}",
                "repo_id": entry.repo_id,
                "revision": entry.revision,
                "files": [
                    {"path": f.path, "size": f.size, "sha256": f.sha256, "git_oid": f.git_oid}
                    for f in entry.files
                ],
            },
            f"{entry.name}@{entry.revision}",
            entry.display,
            entry.licence,
            [],
        )
    ext = session.get(ExternalModel, base_name)
    if ext is not None:
        if ext.source_kind == "huggingface" and ext.repo_id:
            return (
                {
                    "model": f"{ext.name}@{ext.revision}",
                    "repo_id": ext.repo_id,
                    "revision": ext.revision,
                    "files": list(ext.files or []),
                },
                f"{ext.name}@{ext.revision}",
                ext.display,
                ext.licence,
                [],
            )
        # Local-only external base: inline <= 500 MB or require Weights Pack.
        inline_files: list[str] = []
        if not weights_pack_id:
            base_dir = local_path(models_dir(data_dir), ext.name)
            if base_dir.is_dir():
                inline_files = _copy_inline_weights(base_dir, staging)
        return (
            {"model": f"{ext.name}@{ext.revision}", "local_only": True},
            f"{ext.name}@{ext.revision}",
            ext.display,
            ext.licence,
            inline_files,
        )
    return (
        {"model": base_name},
        base_name,
        base_name,
        "See base model licence",
        [],
    )


def _readme_v2(
    *,
    bundle_id: str,
    kind: str,
    family: str,
    target_profile: str,
    packs: dict[str, Any],
) -> str:
    folder = bundle_id.replace("_", "-")
    pack_flags: list[str] = []
    if packs.get("data_pack"):
        pack_flags.append(f"--data-pack {packs['data_pack']['pack_id']}.zip")
    if packs.get("weights_pack"):
        pack_flags.append(f"--weights-pack {packs['weights_pack']['pack_id']}.zip")
    flags_str = (" " + " ".join(pack_flags)) if pack_flags else ""
    resume_note = (
        "\nAfter a disconnect, re-run with `python run.py --resume"
        f"{flags_str}`; checkpoints are kept in `work/checkpoints/`.\n"
        if kind == "train"
        else ""
    )
    return f"""# Stratal remote `{kind}` bundle `{bundle_id}` ({family})

Self-contained format-2 remote bundle targeting `{target_profile}` (ADR-0035).

## On Colab (recommended)

Download the generated Colab notebook from Stratal (**Download Colab notebook**) and choose
**Runtime → Run all**. It checks the GPU, verifies `{bundle_id}.zip` and any Data/Weights Packs
by SHA-256, removes incompatible old `torchao` if present, installs pinned packages, and runs
`run.py`.

## On Kaggle

1. Upload `{bundle_id}.zip` (and any Data / Weights Pack zip) as Kaggle Datasets.
2. Open a notebook with **Accelerator: GPU T4** and **Internet on** (for Hub bases).
3. Run:
   ```
   !cp -r /kaggle/input/{folder} /kaggle/working/bundle
   !cd /kaggle/working/bundle && pip install -q -r requirements.txt && python run.py{flags_str}
   ```
{resume_note}
## Importing back to Stratal

- Small results (`<= 200 MB`): download `output.zip`, rename to `{bundle_id}-output.zip`, and
  upload on **Models → Import remote result…** or save into Stratal's `.\\imports\\` drop folder.
- Large results (`> 200 MB`): copy the `output/` folder into `.\\remote\\{bundle_id}\\` and click
  **Import from folder** on Stratal (no browser upload limit).
"""


def _attribution_v2(slug: str, base_display: str, base_licence: str) -> str:
    return f"""Attribution for this bundle

Dataset: Stratal dataset "{slug}". The images, text, or tabular records keep the licences of
their original source; the owner who exported this bundle is responsible for honouring them.

Base model: {base_display} ({base_licence}). Any restrictions of the base model's licence carry
to adapters, predictions, and evaluation artefacts derived from it.
"""


def run_bundle_v2(run: StageRun) -> StageResult:
    """Execute the ``bundle_v2`` stage on ``worker-cpu`` (RUN-1.14, RUN-1.15, EVAL-1.6)."""
    from stratal.runtime.stages import StageResult

    cfg = BundleV2StageConfig.model_validate(run.config)
    ctx = run.ctx
    target = bundle_path(run.data_dir, cfg.remote_run_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.stem}.d")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    ctx.emit(
        stage=STAGE_V2,
        substage="code",
        message=f"Copying byte-identical standalone code for {cfg.kind}/{cfg.family}",
        step=1,
        total=5,
    )
    _copy_standalone_code(staging, cfg.family)

    packs_meta: dict[str, Any] = {}
    pack_ids: list[str] = []
    inline_data_meta: dict[str, Any] | None = None
    inline_weight_files: list[str] = []
    model_meta: dict[str, Any] = {}
    expected_adapter: dict[str, Any] | None = None

    with Session(run.engine) as session:
        version, split_manifest_path = data_registry.manifest_for(
            session, run.data_dir, cfg.split_version_id
        )
        dataset = session.get(Dataset, version.dataset_id)
        slug = dataset.slug if dataset is not None else "dataset"
        split_dtype = str(version.dtype or "")
        split_meta = read_metadata(split_manifest_path)

        if cfg.data_pack_id:
            dp = session.get(DataPack, cfg.data_pack_id)
            if dp is None or dp.kind != "data":
                raise StratalError(
                    f"Data Pack {cfg.data_pack_id!r} not found.",
                    suggested_action="Export a new Data Pack or leave data_pack_id empty.",
                )
            packs_meta["data_pack"] = {
                "pack_id": dp.id,
                "kind": dp.kind,
                "sha256": dp.pack_sha256,
                "manifest_sha256": (dp.manifest_summary or {}).get("manifest_sha256"),
                "bytes": dp.pack_bytes,
            }
            pack_ids.append(dp.id)

        if cfg.weights_pack_id:
            wp = session.get(DataPack, cfg.weights_pack_id)
            if wp is None or wp.kind != "weights":
                raise StratalError(
                    f"Weights Pack {cfg.weights_pack_id!r} not found.",
                    suggested_action="Export a new Weights Pack or leave weights_pack_id empty.",
                )
            packs_meta["weights_pack"] = {
                "pack_id": wp.id,
                "kind": wp.kind,
                "sha256": wp.pack_sha256,
                "manifest_sha256": (wp.manifest_summary or {}).get("manifest_sha256"),
                "bytes": wp.pack_bytes,
            }
            pack_ids.append(wp.id)

        mv_row: ModelVersion | None = None
        lineage_row: ModelLineage | None = None
        if cfg.model_version_id:
            mv_row = session.get(ModelVersion, cfg.model_version_id)
            if mv_row is not None:
                lineage_row = session.get(ModelLineage, mv_row.lineage_id)

        base_name = cfg.base_name
        if (
            not base_name
            and mv_row is not None
            and mv_row.base_model
            and not mv_row.base_model.startswith("version:")
        ):
            base_name = mv_row.base_model.split("@", 1)[0]
        base_dict, base_model_label, base_display, base_licence, base_inline = _resolve_base_info(
            session,
            run.data_dir,
            base_name,
            staging,
            weights_pack_id=cfg.weights_pack_id,
        )
        inline_weight_files.extend(base_inline)

        if mv_row is not None and not cfg.weights_pack_id:
            if not mv_row.weights_path:
                raise StratalError(
                    f"Model version {mv_row.id} has no weights on disk.",
                    suggested_action="Choose a version whose weights are present.",
                )
            src_weights = run.data_dir / mv_row.weights_path
            inline_weight_files.extend(_copy_inline_weights(src_weights, staging))

        if lineage_row is not None:
            model_meta = {
                "task": lineage_row.task,
                "classes": list(lineage_row.classes or []),
                "input_shape": list(lineage_row.input_shape or []),
                "parameters": int(lineage_row.parameters or 0),
                "model_spec": dict(lineage_row.model_spec or {}),
                "weights_kind": mv_row.weights_kind if mv_row is not None else "full",
            }
            if cfg.family == "builder" and "model" not in cfg.config and lineage_row.model_spec:
                cfg = cfg.model_copy(
                    update={"config": {**cfg.config, "model": dict(lineage_row.model_spec)}}
                )

    ctx.emit(
        stage=STAGE_V2,
        substage="data",
        message=(
            f"Referencing verified Data Pack {cfg.data_pack_id}"
            if cfg.data_pack_id
            else f"Streaming dataset {cfg.split_version_id} into bundle"
        ),
        step=2,
        total=5,
    )
    if not cfg.data_pack_id:
        inline_data_meta = _export_inline_data(run, staging, cfg.split_version_id, kind=cfg.kind)
        if not model_meta.get("classes") and inline_data_meta.get("classes"):
            model_meta["classes"] = list(inline_data_meta["classes"])
        if not model_meta.get("task"):
            dtype = str(inline_data_meta.get("dtype") or "")
            if cfg.family == "qlora":
                model_meta["task"] = "loss"
            elif cfg.family == "seq2seq_adapter":
                model_meta["task"] = "text"
            elif dtype == "tabular" and (inline_data_meta.get("table_schema") or {}).get("task"):
                model_meta["task"] = str(inline_data_meta["table_schema"]["task"])
            else:
                model_meta["task"] = "classification"
        if not model_meta.get("input_shape"):
            dtype = str(inline_data_meta.get("dtype") or "")
            if dtype in ("labelled_images", "image_caption", "boxes_masks"):
                model_meta["input_shape"] = [3, 32, 32]
            else:
                cols = (inline_data_meta.get("table_schema") or {}).get("features") or []
                model_meta["input_shape"] = [max(1, len(cols))]
    else:
        if not model_meta.get("task"):
            model_meta["task"] = (
                "loss"
                if cfg.family == "qlora"
                else ("text" if cfg.family == "seq2seq_adapter" else "classification")
            )

    # Record input_kind and vocab for builder models (image, vector, or tokenized text).
    if cfg.family == "builder":
        vocab_raw = split_meta.get("stratal.vocab")
        if vocab_raw and not model_meta.get("vocab"):
            try:
                vocab_obj = json.loads(vocab_raw)
                tokens_list = vocab_obj.get("tokens")
                if isinstance(tokens_list, list) and tokens_list:
                    model_meta["vocab"] = len(tokens_list)
            except Exception:
                pass
        if not model_meta.get("input_kind"):
            if model_meta.get("vocab") or split_dtype == "labelled_text":
                model_meta["input_kind"] = "tokens"
            elif len(model_meta.get("input_shape") or []) == 3 or split_dtype in (
                "labelled_images",
                "image_caption",
                "boxes_masks",
            ):
                model_meta["input_kind"] = "image"
            else:
                model_meta["input_kind"] = "vector"

    # Adapter contract metadata for train (and eval/infer of adapters).
    if cfg.family in ("encoder_adapter", "vision_adapter", "seq2seq_adapter", "qlora"):
        rank = int(cfg.config.get("rank", 8))
        alpha = int(cfg.config.get("alpha", rank * 2))
        targets = list(cfg.config.get("target_modules") or [])
        expected_adapter = {
            "rank": rank,
            "alpha": alpha,
            "target_modules": targets,
            "modules_to_save": list(cfg.config.get("modules_to_save") or []),
            "base_model": base_model_label,
        }
    elif cfg.family == "builder" and isinstance(cfg.config.get("lora"), dict):
        bl = dict(cfg.config["lora"])
        expected_adapter = {
            "rank": int(bl.get("rank", 8)),
            "alpha": int(bl.get("alpha", 16)),
            "target_kinds": list(bl.get("target_kinds") or ["linear"]),
            "base_model": f"version:{cfg.model_version_id}" if cfg.model_version_id else "builder",
        }

    reqs = REQUIREMENTS_V2.get(cfg.family, REQUIREMENTS_V2["builder"])
    (staging / "requirements.txt").write_text(
        "".join(f"{name}=={pin}\n" for name, pin in reqs.items()), encoding="utf-8"
    )
    (staging / "README.md").write_text(
        _readme_v2(
            bundle_id=cfg.remote_run_id,
            kind=cfg.kind,
            family=cfg.family,
            target_profile=cfg.target_profile,
            packs=packs_meta,
        ),
        encoding="utf-8",
    )
    (staging / "ATTRIBUTION.txt").write_text(
        _attribution_v2(slug, base_display, base_licence), encoding="utf-8"
    )

    listed = sorted(p for p in staging.rglob("*") if p.is_file())
    manifest: dict[str, Any] = {
        "bundle_id": cfg.remote_run_id,
        "format": BUNDLE_FORMAT_V2,
        "kind": cfg.kind,
        "family": cfg.family,
        "target_profile": cfg.target_profile,
        "dataset_version_id": cfg.split_version_id,
        "dataset": slug,
        "model_version_id": cfg.model_version_id,
        "config": cfg.config,
        "seed": cfg.seed,
        "base": base_dict,
        "model_meta": model_meta,
        "adapter": expected_adapter,
        "packs": packs_meta,
        "inline_data": inline_data_meta,
        "inline_weights": {"files": sorted(set(inline_weight_files))}
        if inline_weight_files
        else None,
        "stratal_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": [
            {
                "path": p.relative_to(staging).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
            for p in listed
        ],
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ctx.emit(
        stage=STAGE_V2,
        substage="zip",
        message=f"Zipping {len(listed) + 1:,} bundle files",
        step=3,
        total=5,
    )
    partial = target.with_name(f".{target.name}.part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as zf:
        for p in [staging / "manifest.json", *listed]:
            zf.write(p, p.relative_to(staging).as_posix())
    shutil.rmtree(staging, ignore_errors=True)

    problems = scan_zip(partial, extra=[str(run.data_dir)])
    if problems:
        partial.unlink(missing_ok=True)
        listing = "; ".join(f"{p.path}: {p.why}" for p in problems[:5])
        raise StratalError(
            f"Format-2 bundle failed its leak scan (ADR-0027 rule 7, ADR-0035): {listing}.",
            suggested_action="Nothing was offered for download. Report this as a bug.",
        )
    os.replace(partial, target)
    size, digest = target.stat().st_size, sha256(target)

    ctx.emit(
        stage=STAGE_V2,
        substage="scan",
        message="Rule-7 scan passed: allow-listed files only, no host paths, secrets, or EXIF",
        step=4,
        total=5,
    )

    with Session(run.engine) as session, session.begin():
        row = session.get(RemoteRun, cfg.remote_run_id)
        if row is None:
            row = RemoteRun(id=cfg.remote_run_id)
            session.add(row)
        row.kind = cfg.kind
        row.family = cfg.family
        row.target_profile = cfg.target_profile
        row.format_version = BUNDLE_FORMAT_V2
        row.export_job_id = ctx.job_id
        row.dataset_version_id = cfg.split_version_id
        row.model_version_id = cfg.model_version_id
        row.pack_ids = pack_ids
        row.config = {
            **cfg.config,
            "_model_meta": model_meta,
            "_adapter": expected_adapter,
            "_inline_data": inline_data_meta,
        }
        row.seed = cfg.seed
        row.base_model = base_model_label
        row.bundle_path = target.relative_to(run.data_dir).as_posix()
        row.bundle_bytes = size
        row.bundle_sha256 = digest
        row.state = "exported"

    metrics: dict[str, MetricValue] = {
        "remote_run_id": cfg.remote_run_id,
        "kind": cfg.kind,
        "family": cfg.family,
        "target_profile": cfg.target_profile,
        "bundle_bytes": size,
        "files": len(listed) + 1,
    }
    ctx.emit(
        stage=STAGE_V2,
        substage="done",
        message=(
            f"Bundle {cfg.remote_run_id}.zip ({cfg.kind}/{cfg.family}): "
            f"{size / MB:.1f} MB, {len(listed) + 1:,} files"
        ),
        metrics=metrics,
        step=5,
        total=5,
    )
    return StageResult(metrics=metrics)
