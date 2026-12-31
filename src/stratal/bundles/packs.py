"""Deterministic Data Pack & Weights Pack manifest builder and SHA-256 verifier (DATA-1.6).

Owner unit (ADR-0012, ADR-0035 §2). Zero imports from ``stratal.*`` so this file can be
copied byte-identically into ``stratal_remote/packs.py`` inside exported bundles (RUN-1.14.AC1).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

PACK_FORMAT = 1
PackKind = Literal["data", "weights"]

FORBIDDEN_PACK_STRINGS: tuple[str, ...] = (
    "/data/",
    "/sources/",
    "D:\\",
    "C:\\",
    "\\Users\\",
    "/home/",
    "postgresql://",
    "redis://",
    "STRATAL_",
    "docker/certs",
    "BEGIN CERTIFICATE",
    "PRIVATE KEY",
)

UNSAFE_PACK_SUFFIXES: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib", ".h5", ".py", ".pyc", ".so"}
)


class PackProblem(Exception):
    """Raised when a pack fails path safety, leak scanning, or SHA-256 verification."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class PackFileEntry:
    """One verified file inside a Data Pack or Weights Pack."""

    path: str
    bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class PackManifest:
    """Deterministic manifest stored as ``pack_manifest.json`` inside every pack."""

    pack_id: str
    format: int
    kind: PackKind
    source_id: str
    summary: dict[str, Any]
    files: tuple[PackFileEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Owner unit DATA-1.6: PackManifest.to_dict")

    def to_json(self) -> str:
        raise NotImplementedError("Owner unit DATA-1.6: PackManifest.to_json")

    def manifest_sha256(self) -> str:
        raise NotImplementedError("Owner unit DATA-1.6: PackManifest.manifest_sha256")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackManifest:
        raise NotImplementedError("Owner unit DATA-1.6: PackManifest.from_dict")


def canonical_pack_relpath(raw_path: str, *, kind: PackKind) -> str:
    """Validate and normalize a relative POSIX path inside a pack.

    Contract (DATA-1.6, ADR-0035 §2):
    - Rejects empty paths, leading ``/`` or ``\\``, Windows drive prefixes, ``.`` or ``..``
      segments, and control characters with ``PackProblem("unsafe_path", ...)``.
    - Rejects unsafe/executable/pickle extensions in ``UNSAFE_PACK_SUFFIXES`` with
      ``PackProblem("unsafe_file", ...)``.
    - For ``kind == "data"``, also rejects any ``.safetensors`` / ``.gguf`` / ``.onnx`` weight
      files (``PackProblem("unexpected_weights", ...)``).
    """
    raise NotImplementedError("Owner unit DATA-1.6: canonical_pack_relpath")


def build_pack_manifest(
    staging_dir: Path,
    *,
    pack_id: str,
    kind: PackKind,
    source_id: str,
    summary: Mapping[str, Any],
    forbidden_strings: Sequence[str] = (),
) -> PackManifest:
    """Scan ``staging_dir`` and build a deterministic ``PackManifest`` (DATA-1.6.AC1).

    Contract:
    - Rejects empty directories, symlinks anywhere under ``staging_dir``, unsafe paths/extensions,
      and text files containing any string in ``FORBIDDEN_PACK_STRINGS`` or ``forbidden_strings``.
    - Ignores an existing ``pack_manifest.json`` at root when building payload entries.
    - Streams SHA-256 in 1 MiB chunks and orders ``files`` lexicographically by POSIX path.
    """
    raise NotImplementedError("Owner unit DATA-1.6: build_pack_manifest")


def write_pack_zip(
    staging_dir: Path,
    target_zip: Path,
    manifest: PackManifest,
) -> tuple[int, str]:
    """Write ``pack_manifest.json`` and payload files atomically to ``target_zip``.

    Returns ``(zip_bytes, zip_sha256)``.
    """
    raise NotImplementedError("Owner unit DATA-1.6: write_pack_zip")


def verify_pack(
    pack_location: Path,
    *,
    expected_pack_id: str | None = None,
    expected_kind: PackKind | None = None,
    expected_manifest_sha256: str | None = None,
) -> PackManifest:
    """Verify a pack zip or unpacked directory against ``pack_manifest.json`` (DATA-1.6.AC1).

    Contract:
    - Accepts either a ``.zip`` archive or an unpacked directory.
    - Refuses missing/corrupt ``pack_manifest.json``, unsafe paths/symlinks, extra unlisted files,
      missing listed files, mismatched ``pack_id`` / ``kind`` / ``manifest_sha256``, or any file
      whose byte length or streamed SHA-256 differs from the manifest (``PackProblem``).
    """
    raise NotImplementedError("Owner unit DATA-1.6: verify_pack")
