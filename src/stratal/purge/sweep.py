"""The blob sweep: remove files no remaining version uses (ADR-0024 rules 7 to 9).

Mark and sweep, bounded by the files on disk:

1. List the blob files (hash, size, modification time).
2. Mark those named by a remaining manifest's ``sha256`` or ``derived_sha256`` column,
   or by any 64-hex value in its metadata (a tokenize version's vocabulary, an index
   version's FAISS file). Columns are read a batch at a time and matched against the files
   with Arrow, so a table's millions of record hashes, which are not files, are never
   held as Python objects.
3. Drop the cached derivations of the image-keyed kinds whose input file no manifest
   names any more, then mark the files the remaining ``preprocess`` derivations name.
4. Delete the unmarked files older than the cutoff: the sweep's own start, and the start
   of every unfinished job, which may hold blobs its manifest does not name yet. Each
   file's time is read again just before it goes; ``BlobStore`` refreshes a reused blob's
   time, so a job starting during the sweep keeps what it reuses.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as _compute
import pyarrow.parquet as pq
from sqlalchemy import delete, func, select, tuple_
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from stratal.db.models import DatasetVersion, Derivation, Job
from stratal.registry.retention import ACTIVE_JOB_STATES
from stratal.storage.derivations import (
    KIND_CAPTION,
    KIND_CLIP_IMAGE,
    KIND_PHASH,
    KIND_PREPROCESS,
)

pc: Any = _compute

IMAGE_KINDS = (KIND_PHASH, KIND_PREPROCESS, KIND_CAPTION, KIND_CLIP_IMAGE)
"""Derivation kinds keyed by an image file's hash: cached facts about content. Not
``clip_score``, keyed by an image–caption pair's hash (``label.stage.pair_key``), which no
manifest names: dropping it by this rule dropped every score (E-029)."""
HASH = re.compile(r"\b[0-9a-f]{64}\b")
BATCH = 50_000
DELETE_CHUNK = 2_000

Emit = Callable[..., None]


@dataclass
class SweepTotals:
    files_on_disk: int = 0
    files_kept: int = 0
    files_removed: int = 0
    bytes_freed: int = 0
    too_recent: int = 0
    derivations_dropped: int = 0


def _files(root: Path) -> Iterator[tuple[str, int, float]]:
    if not root.is_dir():
        return
    for first in root.iterdir():
        if not first.is_dir():
            continue
        for second in first.iterdir():
            if not second.is_dir():
                continue
            for path in second.iterdir():
                name = path.name
                if len(name) == 64 and path.is_file():
                    stat = path.stat()
                    yield name, stat.st_size, stat.st_mtime


def cutoff(session: Session, started: datetime) -> float:
    """Files newer than this may belong to a manifest not written yet (rule 9)."""
    oldest = session.scalar(
        select(func.min(func.coalesce(Job.started_at, Job.created_at))).where(
            Job.state.in_(ACTIVE_JOB_STATES)
        )
    )
    moments = [started] + ([oldest] if oldest is not None else [])
    return min(moments).timestamp()


def _mark_manifest(path: Path, on_disk: Any, marked: set[str]) -> None:
    parquet = pq.ParquetFile(path, pre_buffer=False)
    try:
        metadata: dict[bytes, bytes] = parquet.schema_arrow.metadata or {}
        for value in metadata.values():
            for found in HASH.findall(value.decode("utf-8", errors="ignore")):
                marked.add(found)
        columns = [
            c
            for c in ("sha256", "derived_sha256", "mask_sha256", "derived_mask_sha256")
            if c in parquet.schema_arrow.names
        ]
        if not columns:
            return
        for batch in parquet.iter_batches(batch_size=BATCH, columns=columns, use_threads=False):
            for name in columns:
                column = batch.column(name)
                hits = pc.filter(column, pc.is_in(column, value_set=on_disk))
                marked.update(str(v) for v in pc.unique(hits).to_pylist() if v)
    finally:
        parquet.close()


def sweep(engine: Engine, data_dir: Path, emit: Emit, *, started: datetime) -> SweepTotals:
    """Remove the blob files no remaining version, index or vocabulary uses."""
    totals = SweepTotals()
    root = data_dir / "blobs" / "sha256"
    files = {name: (size, mtime) for name, size, mtime in _files(root)}
    totals.files_on_disk = len(files)
    if not files:
        return totals
    on_disk = pa.array(sorted(files), type=pa.string())
    marked: set[str] = set()
    with Session(engine) as session:
        manifests = [str(p) for p in session.scalars(select(DatasetVersion.manifest_path))]
        limit = cutoff(session, started)
    missing = 0
    for relative in manifests:
        path = data_dir / relative
        if not path.is_file():
            missing += 1
            continue
        _mark_manifest(path, on_disk, marked)
    if missing:
        emit(
            level="WARN",
            message=f"{missing} version rows have no manifest file; their blobs could not be "
            "read, and are kept only if another version names them",
            reason="INV-02 does not hold for these rows.",
            suggested_action="Run the disk audit; report it as a bug.",
        )
    # Cached facts about content no version holds any more go first (rule 8).
    with Session(engine) as session, session.begin():
        keys = session.execute(
            select(Derivation.kind, Derivation.input_hash, Derivation.params_hash).where(
                Derivation.kind.in_(IMAGE_KINDS)
            )
        ).all()
        gone = [(k, i, p) for k, i, p in keys if i not in marked]
        for start in range(0, len(gone), DELETE_CHUNK):
            chunk = gone[start : start + DELETE_CHUNK]
            session.execute(
                delete(Derivation).where(
                    tuple_(Derivation.kind, Derivation.input_hash, Derivation.params_hash).in_(
                        chunk
                    )
                )
            )
        totals.derivations_dropped = len(gone)
        for value in session.scalars(
            select(Derivation.value).where(Derivation.kind == KIND_PREPROCESS)
        ):
            derived = value.get("sha256") if isinstance(value, dict) else None
            if isinstance(derived, str):
                marked.add(derived)
    for name, (size, _) in files.items():
        if name in marked:
            totals.files_kept += 1
            continue
        path = root / name[:2] / name[2:4] / name
        try:
            if path.stat().st_mtime >= limit:  # read again: a job may have reused it
                totals.too_recent += 1
                continue
            os.unlink(path)
        except FileNotFoundError:
            continue
        totals.files_removed += 1
        totals.bytes_freed += size
    emit(
        substage="sweep",
        message=f"Swept the blob store: {totals.files_removed:,} unused files removed "
        f"({totals.bytes_freed / 2**20:.1f} MB), {totals.files_kept:,} kept"
        + (f", {totals.too_recent:,} too recent to judge" if totals.too_recent else "")
        + (
            f"; {totals.derivations_dropped:,} cached derivations of gone content dropped"
            if totals.derivations_dropped
            else ""
        ),
        metrics={
            "blob_files_removed": totals.files_removed,
            "blob_bytes_freed": totals.bytes_freed,
            "blob_files_kept": totals.files_kept,
            "blob_files_too_recent": totals.too_recent,
            "derivations_dropped": totals.derivations_dropped,
        },
    )
    return totals
