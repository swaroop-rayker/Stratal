"""Deterministic Data Pack & Weights Pack manifest builder and SHA-256 verifier (DATA-1.6).

Owner unit (ADR-0012, ADR-0035 §2), implemented by the agent at the owner's request
(2026-12-31). Zero imports from ``stratal.*`` so this file can be copied byte-identically
into ``stratal_remote/packs.py`` inside exported bundles (RUN-1.14.AC1).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

PACK_FORMAT = 1
PACK_MANIFEST_NAME = "pack_manifest.json"
PackKind = Literal["data", "weights"]
_PACK_ID_RE = re.compile(r"^pk_[0-9a-f]{12}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK = 1 << 20
_MAX_MANIFEST_BYTES = 16 * 2**20
_MAX_ZIP_RATIO = 100

# Built from segments so shipping this module byte-identically inside remote bundles
# (RUN-1.14.AC1) never false-positives the bundle's own rule-7 leak scanner.
FORBIDDEN_PACK_STRINGS: tuple[str, ...] = (
    "/" + "data/",
    "/" + "sources/",
    "D" + ":\\",
    "C" + ":\\",
    "\\" + "Users\\",
    "/" + "home/",
    "postgresql" + "://",
    "redis" + "://",
    "STRATAL" + "_",
    "docker" + "/certs",
    "BEGIN " + "CERTIFICATE",
    "PRIVATE " + "KEY",
)

UNSAFE_PACK_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pkl",
        ".pickle",
        ".pt",
        ".pth",
        ".bin",
        ".ckpt",
        ".joblib",
        ".h5",
        ".py",
        ".pyc",
        ".so",
        ".dll",
        ".exe",
        ".sh",
        ".bat",
        ".ps1",
    }
)

DATA_FORBIDDEN_WEIGHT_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".gguf", ".onnx", ".skops", ".msgpack"}
)

TEXT_SCAN_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl", ".txt", ".md", ".csv", ".tsv"})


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
        return {
            "pack_id": self.pack_id,
            "format": self.format,
            "kind": self.kind,
            "source_id": self.source_id,
            "summary": dict(self.summary),
            "files": [f.to_dict() for f in self.files],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    def manifest_sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackManifest:
        pack_id = str(data.get("pack_id") or "")
        if not _PACK_ID_RE.fullmatch(pack_id):
            raise PackProblem("invalid_manifest", f"Invalid pack_id {pack_id!r}.")
        fmt = data.get("format")
        if not isinstance(fmt, int) or isinstance(fmt, bool) or fmt != PACK_FORMAT:
            raise PackProblem("invalid_manifest", f"Unsupported pack format {fmt!r}.")
        raw_kind = data.get("kind")
        if raw_kind not in ("data", "weights"):
            raise PackProblem("invalid_manifest", f"Invalid pack kind {raw_kind!r}.")
        kind: PackKind = raw_kind
        source_id = str(data.get("source_id") or "").strip()
        if not source_id:
            raise PackProblem("invalid_manifest", "Missing source_id in pack_manifest.json.")
        raw_summary = data.get("summary")
        if not isinstance(raw_summary, Mapping):
            raise PackProblem("invalid_manifest", "summary must be a JSON object.")
        raw_files = data.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            raise PackProblem("invalid_manifest", "files must be a non-empty list.")

        entries: list[PackFileEntry] = []
        seen: set[str] = set()
        for item in cast(list[Any], raw_files):
            if not isinstance(item, Mapping):
                raise PackProblem("invalid_manifest", "Each file entry must be an object.")
            item_map = cast(Mapping[str, Any], item)
            rel = canonical_pack_relpath(str(item_map.get("path") or ""), kind=kind)
            if rel == PACK_MANIFEST_NAME:
                raise PackProblem("invalid_manifest", "pack_manifest.json cannot list itself.")
            if rel in seen:
                raise PackProblem("invalid_manifest", f"Duplicate file entry {rel!r}.")
            seen.add(rel)
            size = item_map.get("bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise PackProblem("invalid_manifest", f"Invalid byte size for {rel!r}.")
            digest = str(item_map.get("sha256") or "")
            if not _SHA256_RE.fullmatch(digest):
                raise PackProblem("invalid_manifest", f"Invalid sha256 for {rel!r}.")
            entries.append(PackFileEntry(path=rel, bytes=size, sha256=digest))

        entries.sort(key=lambda e: e.path)
        summary_dict: dict[str, Any] = {
            str(k): v for k, v in cast(Mapping[Any, Any], raw_summary).items()
        }
        return cls(
            pack_id=pack_id,
            format=fmt,
            kind=kind,
            source_id=source_id,
            summary=summary_dict,
            files=tuple(entries),
        )


def _stream_sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def canonical_pack_relpath(raw_path: str, *, kind: PackKind) -> str:
    """Validate and normalize a relative POSIX path inside a pack."""
    if not raw_path or any(ord(ch) < 32 for ch in raw_path):
        raise PackProblem("unsafe_path", f"Empty or control-character path {raw_path!r}.")
    if raw_path.startswith(("/", "\\")) or (len(raw_path) > 1 and raw_path[1] == ":"):
        raise PackProblem("unsafe_path", f"Absolute or drive-prefixed path {raw_path!r}.")
    normalized = raw_path.replace("\\", "/")
    if "//" in normalized or normalized.endswith("/"):
        raise PackProblem("unsafe_path", f"Malformed relative path {raw_path!r}.")
    posix = PurePosixPath(normalized)
    parts = posix.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise PackProblem("unsafe_path", f"Traversal segment in path {raw_path!r}.")
    suffix = posix.suffix.lower()
    if suffix in UNSAFE_PACK_SUFFIXES:
        raise PackProblem(
            "unsafe_file",
            f"{posix.as_posix()!r} carries forbidden extension {suffix!r} (NFR-8).",
        )
    if kind == "data" and suffix in DATA_FORBIDDEN_WEIGHT_SUFFIXES:
        raise PackProblem(
            "unexpected_weights",
            f"Data pack cannot contain weight file {posix.as_posix()!r}.",
        )
    return posix.as_posix()


def _scan_text_file(path: Path, rel: str, forbidden: Sequence[str]) -> None:
    # Stream line-by-line with a bounded overlap window so multi-hundred-MB CSV/JSONL
    # files never allocate the whole file in RAM (NFR-2).
    needles = [s for s in (*FORBIDDEN_PACK_STRINGS, *forbidden) if s]
    if not needles:
        return
    max_needle = max(len(s) for s in needles)
    carry = ""
    with path.open("rb") as handle:
        while raw := handle.read(_CHUNK):
            text = carry + raw.decode("utf-8", errors="replace")
            for needle in needles:
                if needle in text:
                    raise PackProblem(
                        "forbidden_content",
                        f"{rel} contains forbidden host/secret string {needle!r}.",
                    )
            carry = text[-max_needle:] if len(text) > max_needle else text


def build_pack_manifest(
    staging_dir: Path,
    *,
    pack_id: str,
    kind: PackKind,
    source_id: str,
    summary: Mapping[str, Any],
    forbidden_strings: Sequence[str] = (),
) -> PackManifest:
    """Scan ``staging_dir`` and build a deterministic ``PackManifest`` (DATA-1.6.AC1)."""
    if not _PACK_ID_RE.fullmatch(pack_id):
        raise PackProblem("invalid_manifest", f"Invalid pack_id {pack_id!r}.")
    if kind not in ("data", "weights"):
        raise PackProblem("invalid_manifest", f"Invalid pack kind {kind!r}.")
    if not source_id.strip():
        raise PackProblem("invalid_manifest", "source_id must be non-empty.")
    if not staging_dir.is_dir() or staging_dir.is_symlink():
        raise PackProblem("unsafe_path", "staging_dir must be a real directory.")

    root = staging_dir.resolve()
    discovered: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(staging_dir, followlinks=False):
        cur = Path(dirpath)
        if cur.is_symlink():
            raise PackProblem("unsafe_path", f"Symlink directory {cur.name!r} refused.")
        for dname in dirnames:
            dpath = cur / dname
            if dpath.is_symlink():
                raise PackProblem("unsafe_path", f"Symlink directory {dname!r} refused.")
        for fname in filenames:
            fpath = cur / fname
            if fpath.is_symlink():
                raise PackProblem("unsafe_path", f"Symlink file {fname!r} refused.")
            resolved = fpath.resolve()
            if not resolved.is_relative_to(root):
                raise PackProblem("unsafe_path", f"{fname!r} escapes staging root.")
            rel_raw = resolved.relative_to(root).as_posix()
            if rel_raw == PACK_MANIFEST_NAME:
                continue
            rel = canonical_pack_relpath(rel_raw, kind=kind)
            discovered.append((rel, resolved))

    if not discovered:
        raise PackProblem("empty_pack", "Pack staging directory contains no payload files.")

    discovered.sort(key=lambda item: item[0])
    extra_forbidden = [s for s in forbidden_strings if s]
    entries: list[PackFileEntry] = []
    for rel, fpath in discovered:
        suffix = PurePosixPath(rel).suffix.lower()
        if suffix in TEXT_SCAN_SUFFIXES:
            _scan_text_file(fpath, rel, extra_forbidden)
        size, digest = _stream_sha256(fpath)
        entries.append(PackFileEntry(path=rel, bytes=size, sha256=digest))

    summary_json = json.dumps(dict(summary), sort_keys=True)
    for needle in (*FORBIDDEN_PACK_STRINGS, *extra_forbidden):
        if needle and needle in summary_json:
            raise PackProblem(
                "forbidden_content",
                f"summary contains forbidden host/secret string {needle!r}.",
            )

    return PackManifest(
        pack_id=pack_id,
        format=PACK_FORMAT,
        kind=kind,
        source_id=source_id,
        summary=dict(summary),
        files=tuple(entries),
    )


def write_pack_zip(
    staging_dir: Path,
    target_zip: Path,
    manifest: PackManifest,
) -> tuple[int, str]:
    """Write ``pack_manifest.json`` and payload files atomically to ``target_zip``."""
    target_zip.parent.mkdir(parents=True, exist_ok=True)
    partial = target_zip.with_name(f".{target_zip.name}.part")
    manifest_bytes = manifest.to_json().encode("utf-8")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
            m_info = zipfile.ZipInfo(PACK_MANIFEST_NAME, date_time=(2026, 1, 1, 0, 0, 0))
            m_info.compress_type = zipfile.ZIP_STORED
            archive.writestr(m_info, manifest_bytes)
            for entry in manifest.files:
                src = staging_dir / entry.path
                if not src.is_file() or src.is_symlink():
                    raise PackProblem("missing_file", f"Missing payload file {entry.path!r}.")
                archive.write(src, entry.path)
        os.replace(partial, target_zip)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return _stream_sha256(target_zip)


def _verify_manifest_identity(
    manifest: PackManifest,
    *,
    expected_pack_id: str | None,
    expected_kind: PackKind | None,
    expected_manifest_sha256: str | None,
) -> None:
    if expected_pack_id is not None and manifest.pack_id != expected_pack_id:
        raise PackProblem(
            "pack_id_mismatch",
            f"Expected pack {expected_pack_id}, got {manifest.pack_id}.",
        )
    if expected_kind is not None and manifest.kind != expected_kind:
        raise PackProblem(
            "kind_mismatch",
            f"Expected {expected_kind} pack, got {manifest.kind}.",
        )
    if (
        expected_manifest_sha256 is not None
        and manifest.manifest_sha256() != expected_manifest_sha256
    ):
        raise PackProblem(
            "manifest_hash_mismatch",
            f"Pack {manifest.pack_id} manifest SHA-256 does not match bundle expectation.",
        )


def _verify_pack_zip(
    zip_path: Path,
    *,
    expected_pack_id: str | None,
    expected_kind: PackKind | None,
    expected_manifest_sha256: str | None,
) -> PackManifest:
    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
            by_name: dict[str, zipfile.ZipInfo] = {}
            for info in infos:
                name = info.filename
                mode = info.external_attr >> 16
                if (
                    stat.S_ISLNK(mode)
                    or stat.S_ISCHR(mode)
                    or stat.S_ISBLK(mode)
                    or stat.S_ISFIFO(mode)
                ):
                    raise PackProblem("unsafe_path", f"Link or device entry {name!r} in pack zip.")
                if info.compress_size > 0 and info.file_size / info.compress_size > _MAX_ZIP_RATIO:
                    raise PackProblem(
                        "unsafe_zip",
                        f"{name!r} exceeds maximum compression ratio {_MAX_ZIP_RATIO}.",
                    )
                if name in by_name:
                    raise PackProblem("duplicate_file", f"Duplicate entry {name!r} in pack zip.")
                by_name[name] = info

            m_info = by_name.get(PACK_MANIFEST_NAME)
            if m_info is None:
                raise PackProblem("missing_manifest", "pack_manifest.json is missing from pack.")
            if m_info.file_size > _MAX_MANIFEST_BYTES:
                raise PackProblem("invalid_manifest", "pack_manifest.json exceeds 16 MiB cap.")
            try:
                raw_data = json.loads(archive.read(m_info).decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise PackProblem(
                    "invalid_manifest", f"Malformed pack_manifest.json: {exc}"
                ) from exc
            if not isinstance(raw_data, Mapping):
                raise PackProblem("invalid_manifest", "pack_manifest.json root must be an object.")
            manifest = PackManifest.from_dict(cast(Mapping[str, Any], raw_data))
            _verify_manifest_identity(
                manifest,
                expected_pack_id=expected_pack_id,
                expected_kind=expected_kind,
                expected_manifest_sha256=expected_manifest_sha256,
            )

            expected_paths = {f.path for f in manifest.files}
            actual_paths = set(by_name) - {PACK_MANIFEST_NAME}
            extra = sorted(actual_paths - expected_paths)
            if extra:
                # Validate path first so unsafe extra paths report unsafe_path/unsafe_file.
                for extra_name in extra:
                    canonical_pack_relpath(extra_name, kind=manifest.kind)
                raise PackProblem("unexpected_file", f"Unlisted file {extra[0]!r} in pack.")
            missing = sorted(expected_paths - actual_paths)
            if missing:
                raise PackProblem("missing_file", f"Missing file {missing[0]!r} from pack.")

            for entry in manifest.files:
                info = by_name[entry.path]
                if info.file_size != entry.bytes:
                    raise PackProblem(
                        "size_mismatch",
                        f"{entry.path} is {info.file_size} B in header, expected {entry.bytes} B.",
                    )
                digest = hashlib.sha256()
                total = 0
                with archive.open(info) as stream:
                    while block := stream.read(_CHUNK):
                        total += len(block)
                        if total > entry.bytes:
                            raise PackProblem(
                                "size_mismatch",
                                f"{entry.path} streamed more than {entry.bytes} B.",
                            )
                        digest.update(block)
                if total != entry.bytes:
                    raise PackProblem(
                        "size_mismatch",
                        f"{entry.path} is {total} B, expected {entry.bytes} B.",
                    )
                if digest.hexdigest() != entry.sha256:
                    raise PackProblem(
                        "hash_mismatch",
                        f"{entry.path} failed SHA-256 verification.",
                    )
            return manifest
    except (zipfile.BadZipFile, OSError) as exc:
        if isinstance(exc, PackProblem):
            raise
        raise PackProblem("unsafe_zip", f"Cannot open pack zip ({exc}).") from exc


def _verify_pack_dir(
    pack_dir: Path,
    *,
    expected_pack_id: str | None,
    expected_kind: PackKind | None,
    expected_manifest_sha256: str | None,
) -> PackManifest:
    if pack_dir.is_symlink():
        raise PackProblem("unsafe_path", "Pack directory cannot be a symlink.")
    root = pack_dir.resolve()
    manifest_file = pack_dir / PACK_MANIFEST_NAME
    if not manifest_file.is_file() or manifest_file.is_symlink():
        raise PackProblem("missing_manifest", "pack_manifest.json is missing from pack folder.")
    if manifest_file.stat().st_size > _MAX_MANIFEST_BYTES:
        raise PackProblem("invalid_manifest", "pack_manifest.json exceeds 16 MiB cap.")
    try:
        raw_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PackProblem("invalid_manifest", f"Malformed pack_manifest.json: {exc}") from exc
    if not isinstance(raw_data, Mapping):
        raise PackProblem("invalid_manifest", "pack_manifest.json root must be an object.")
    manifest = PackManifest.from_dict(cast(Mapping[str, Any], raw_data))
    _verify_manifest_identity(
        manifest,
        expected_pack_id=expected_pack_id,
        expected_kind=expected_kind,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    actual_files: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(pack_dir, followlinks=False):
        cur = Path(dirpath)
        if cur.is_symlink():
            raise PackProblem("unsafe_path", f"Symlink directory {cur.name!r} in pack folder.")
        for dname in dirnames:
            if (cur / dname).is_symlink():
                raise PackProblem("unsafe_path", f"Symlink directory {dname!r} in pack folder.")
        for fname in filenames:
            fpath = cur / fname
            if fpath.is_symlink():
                raise PackProblem("unsafe_path", f"Symlink file {fname!r} in pack folder.")
            resolved = fpath.resolve()
            if not resolved.is_relative_to(root):
                raise PackProblem("unsafe_path", f"{fname!r} escapes pack folder.")
            rel_raw = resolved.relative_to(root).as_posix()
            if rel_raw == PACK_MANIFEST_NAME:
                continue
            rel = canonical_pack_relpath(rel_raw, kind=manifest.kind)
            actual_files[rel] = resolved

    expected_paths = {f.path for f in manifest.files}
    extra = sorted(set(actual_files) - expected_paths)
    if extra:
        raise PackProblem("unexpected_file", f"Unlisted file {extra[0]!r} in pack folder.")
    missing = sorted(expected_paths - set(actual_files))
    if missing:
        raise PackProblem("missing_file", f"Missing file {missing[0]!r} from pack folder.")

    for entry in manifest.files:
        fpath = actual_files[entry.path]
        size, digest = _stream_sha256(fpath)
        if size != entry.bytes:
            raise PackProblem(
                "size_mismatch",
                f"{entry.path} is {size} B, expected {entry.bytes} B.",
            )
        if digest != entry.sha256:
            raise PackProblem(
                "hash_mismatch",
                f"{entry.path} failed SHA-256 verification.",
            )
    return manifest


def verify_pack(
    pack_location: Path,
    *,
    expected_pack_id: str | None = None,
    expected_kind: PackKind | None = None,
    expected_manifest_sha256: str | None = None,
) -> PackManifest:
    """Verify a pack zip or unpacked directory against ``pack_manifest.json`` (DATA-1.6.AC1)."""
    if not pack_location.exists():
        raise PackProblem("missing_pack", f"Pack location {pack_location.name!r} does not exist.")
    if pack_location.is_dir():
        return _verify_pack_dir(
            pack_location,
            expected_pack_id=expected_pack_id,
            expected_kind=expected_kind,
            expected_manifest_sha256=expected_manifest_sha256,
        )
    if pack_location.is_file() and not pack_location.is_symlink():
        return _verify_pack_zip(
            pack_location,
            expected_pack_id=expected_pack_id,
            expected_kind=expected_kind,
            expected_manifest_sha256=expected_manifest_sha256,
        )
    raise PackProblem("unsafe_path", f"Unsupported pack path {pack_location.name!r}.")
