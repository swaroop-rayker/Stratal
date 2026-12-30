r"""Local PC external model importer — drop folder & browser upload (REG-1.6, ADR-0034 §2).

Supports two offline local PC workflows:
1. **Drop folder (``.\local-models\`` or ``.\inspect\``):** scan headers/configs without
   loading weights, enforce NFR-8 security (refuse pickle, renamed pickle bytes, ``auto_map``,
   symlink escapes), stream approved files in 1 MiB chunks into ``/data/models/<name>/<rev>/``
   while computing SHA-256 hashes, write ``stratal-model.json``, and register in
   ``external_models`` + ``external-registry.json``.
2. **Browser folder / file picker:** lightweight preflight validating filenames, ``config.json``,
   and first-64 KiB safetensors/GGUF header slices (0 weight bytes transferred until approved),
   followed by per-file streamed 1 MiB uploads and atomic commit.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import struct
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

from sqlalchemy.orm import Session

from stratal.core.errors import (
    HeaderTooLarge,
    MalformedHeader,
    NotFound,
    PathOutsideRoot,
    PickleRefused,
    ValidationFailed,
)
from stratal.mon.events import utc_now
from stratal.pretrained.catalog import STAMP, ModelFile, PretrainedModel, model_dir
from stratal.pretrained.inspect import (
    MAX_CONFIG_BYTES,
    MAX_HEADER_BYTES,
    read_gguf_header,
    read_safetensors_header,
    resolve_contained,
)
from stratal.pretrained.propose import (
    ModelProposal,
    ProposalIssue,
    RefusedFile,
    evaluate_model_candidate,
    is_refused_weight_or_code,
    is_safe_model_file,
    register_external_model,
)
from stratal.pretrained.status import models_dir

CHUNK_BYTES = 1 << 20  # 1 MiB streaming copy/upload buffer (keeps api well within 400 MiB)
STAGING_DIR = ".staging"
_FRONTMATTER_LIC_RE = re.compile(r"(?im)^license:\s*([^\r\n#]+)")
PICKLE_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"PK\x03\x04",
    b"\x80\x02",
    b"\x80\x03",
    b"\x80\x04",
    b"\x80\x05",
)


def detect_licence_from_texts(
    *, license_text: str | None = None, readme_text: str | None = None
) -> str:
    """Best-effort licence detection from ``LICENSE*`` or ``README.md`` frontmatter."""
    if readme_text:
        m = _FRONTMATTER_LIC_RE.search(readme_text[:8192])
        if m:
            found = m.group(1).strip().strip("'\"")
            if found and found.lower() != "other":
                return found
    if license_text:
        sample = license_text[:4096].lower()
        if "apache license" in sample and "2.0" in sample:
            return "Apache-2.0"
        if "mit license" in sample or "permission is hereby granted, free of charge" in sample:
            return "MIT"
        if "bsd 3-clause" in sample or "neither the name of" in sample:
            return "BSD-3-Clause"
        if "creative commons" in sample and "noncommercial" in sample:
            return "CC-BY-NC-4.0"
        if "creative commons" in sample and "attribution 4.0" in sample:
            return "CC-BY-4.0"
        if "openrail" in sample:
            return "OpenRAIL"
        if "llama" in sample and "community license" in sample:
            return "Llama-Community"
        if "gemma" in sample and "terms of use" in sample:
            return "Gemma-Terms"
    return "local-custom (verify licence)"


def _check_header_bytes(filename: str, head: bytes) -> ProposalIssue | None:
    """Verify the leading bytes of a ``.safetensors`` or ``.gguf`` file are not pickle/corrupt."""
    lower = filename.lower()
    if any(head.startswith(magic) for magic in PICKLE_MAGIC_PREFIXES):
        return ProposalIssue(
            "pickle_disguised",
            f"{filename} begins with pickle/ZIP magic bytes despite its extension (NFR-8).",
            "Do not import pickled weights renamed to .safetensors; obtain genuine safetensors.",
        )
    if lower.endswith(".safetensors"):
        if len(head) < 8:
            return ProposalIssue(
                "malformed_weights",
                f"{filename} is too short to be a valid safetensors file.",
                "Re-download the complete safetensors file.",
            )
        header_len = struct.unpack("<Q", head[:8])[0]
        if header_len == 0 or header_len > MAX_HEADER_BYTES:
            return ProposalIssue(
                "malformed_weights",
                f"{filename} declares an invalid safetensors header size ({header_len} bytes).",
                "Check that the file is a genuine, uncorrupted safetensors file.",
            )
        if len(head) >= 8 + header_len:
            try:
                parsed = json.loads(head[8 : 8 + header_len].decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("not a JSON object")
            except (UnicodeDecodeError, ValueError):
                return ProposalIssue(
                    "malformed_weights",
                    f"{filename} has a malformed safetensors JSON header.",
                    "Re-download the safetensors file.",
                )
    elif lower.endswith(".gguf"):
        if not head.startswith(b"GGUF") or len(head) < 24:
            return ProposalIssue(
                "malformed_weights",
                f"{filename} does not start with the GGUF magic header.",
                "Choose a genuine GGUF v2/v3 file.",
            )
        version = struct.unpack("<I", head[4:8])[0]
        if version not in (2, 3):
            return ProposalIssue(
                "malformed_weights",
                f"{filename} uses unsupported GGUF version {version} (expected 2 or 3).",
                "Use a GGUF v2 or v3 quantization.",
            )
    return None


def validate_weight_file_on_disk(
    path: Path, rel_path: str
) -> tuple[ProposalIssue | None, dict[str, Any]]:
    """Header-only disk validation reusing ``inspect.py`` (zero weight tensor reading)."""
    gguf_meta: dict[str, Any] = {}
    try:
        with path.open("rb") as handle:
            head = handle.read(65536)
    except OSError as exc:
        return (
            ProposalIssue(
                "unreadable_file", f"Could not read {rel_path}: {exc}", "Check permissions."
            ),
            gguf_meta,
        )
    quick = _check_header_bytes(rel_path, head)
    if quick is not None:
        return quick, gguf_meta
    try:
        if rel_path.lower().endswith(".safetensors"):
            read_safetensors_header(path)
        elif rel_path.lower().endswith(".gguf"):
            info = read_gguf_header(path)
            gguf_meta = {
                "architecture": str(info.metadata.get("general.architecture") or "gguf"),
                "parameters": sum(t.parameters for t in info.tensors),
                "tensors": len(info.tensors),
            }
    except PickleRefused:
        return (
            ProposalIssue(
                "pickle_disguised",
                f"{rel_path} failed pickle refusal check (NFR-8).",
                "Obtain genuine safetensors or GGUF weights.",
            ),
            gguf_meta,
        )
    except (HeaderTooLarge, MalformedHeader) as exc:
        return (
            ProposalIssue(
                "malformed_weights",
                f"{rel_path} header validation failed: {exc.detail}",
                "Verify the file is not truncated or corrupted.",
            ),
            gguf_meta,
        )
    return None, gguf_meta


def _deterministic_revision(file_hashes: Sequence[tuple[str, str]]) -> str:
    """Compute a 40-char deterministic hex fingerprint from sorted ``(path, sha256)`` pairs."""
    digest = hashlib.sha256()
    for rel, sha in sorted(file_hashes):
        digest.update(f"{rel}\0{sha}\n".encode())
    return digest.hexdigest()[:40]


@dataclass(frozen=True)
class LocalFolderEntry:
    source_root: str
    """``local_models`` or ``inspect``."""
    rel_path: str
    name: str
    is_dir: bool
    files: int
    total_bytes: int
    has_safetensors: bool
    has_gguf: bool
    has_config: bool

    def view(self) -> dict[str, Any]:
        return {
            "source_root": self.source_root,
            "rel_path": self.rel_path,
            "name": self.name,
            "is_dir": self.is_dir,
            "files": self.files,
            "total_bytes": self.total_bytes,
            "has_safetensors": self.has_safetensors,
            "has_gguf": self.has_gguf,
            "has_config": self.has_config,
        }


def list_local_folders(roots: Sequence[tuple[str, Path]]) -> list[LocalFolderEntry]:
    """List candidate model folders or standalone GGUF/safetensors files across host roots."""
    entries: list[LocalFolderEntry] = []
    for root_label, root in roots:
        if not root.is_dir():
            continue
        root_resolved = root.resolve()
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if child.name.startswith("."):
                continue
            try:
                resolved = child.resolve()
                resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                continue
            if child.is_dir():
                count = 0
                size = 0
                has_st = has_gguf = has_cfg = False
                for p in child.rglob("*"):
                    if not p.is_file():
                        continue
                    try:
                        p.resolve().relative_to(root_resolved)
                    except (OSError, ValueError):
                        continue
                    count += 1
                    size += p.stat().st_size
                    low = p.name.lower()
                    if low.endswith(".safetensors"):
                        has_st = True
                    elif low.endswith(".gguf"):
                        has_gguf = True
                    elif low == "config.json":
                        has_cfg = True
                if count > 0:
                    entries.append(
                        LocalFolderEntry(
                            source_root=root_label,
                            rel_path=child.name,
                            name=child.name,
                            is_dir=True,
                            files=count,
                            total_bytes=size,
                            has_safetensors=has_st,
                            has_gguf=has_gguf,
                            has_config=has_cfg,
                        )
                    )
            elif child.is_file() and child.name.lower().endswith(".gguf"):
                entries.append(
                    LocalFolderEntry(
                        source_root=root_label,
                        rel_path=child.name,
                        name=child.stem,
                        is_dir=False,
                        files=1,
                        total_bytes=child.stat().st_size,
                        has_safetensors=False,
                        has_gguf=True,
                        has_config=False,
                    )
                )
    return entries


def _collect_disk_files(
    root: Path, rel_path: str
) -> tuple[Path, list[tuple[str, Path]], list[ProposalIssue]]:
    """Resolve ``rel_path`` safely inside ``root`` and list ``(rel, abs_path)`` files."""
    target = resolve_contained(root, rel_path)
    root_resolved = root.resolve()
    extra_issues: list[ProposalIssue] = []
    collected: list[tuple[str, Path]] = []
    if target.is_file():
        collected.append((target.name, target))
        return target, collected, extra_issues
    if not target.is_dir():
        raise NotFound(f"Local model path {rel_path!r} does not exist.")
    for path in sorted(target.rglob("*")):
        if path.is_symlink():
            try:
                path.resolve().relative_to(root_resolved)
            except ValueError:
                extra_issues.append(
                    ProposalIssue(
                        "path_outside_root",
                        f"Symlink {path.relative_to(target).as_posix()!r} points outside "
                        f"{root.name}.",
                        "Remove symlinks pointing outside the local models directory.",
                    )
                )
                continue
        if path.is_file():
            collected.append((path.relative_to(target).as_posix(), path))
    return target, collected, extra_issues


def scan_local_folder(
    root: Path,
    rel_path: str,
    *,
    name: str | None = None,
    display: str | None = None,
    role: str | None = None,
    licence: str | None = None,
) -> ModelProposal:
    """Header-only security scan & auto-configuration of a local PC folder (REG-1.6)."""
    try:
        target, disk_files, extra_issues = _collect_disk_files(root, rel_path)
    except PathOutsideRoot as exc:
        return evaluate_model_candidate(
            source_kind="local_folder",
            repo_id=f"local/{rel_path}",
            revision="0" * 40,
            files=(),
            refused_files=(),
            config_json=None,
            licence=licence or "unknown",
            name=name,
            display=display,
            role_override=role,
            extra_issues=[
                ProposalIssue(
                    "path_outside_root",
                    exc.detail,
                    "Place the model folder inside .\\local-models\\ without symlinks outside it.",
                )
            ],
        )

    included: list[ModelFile] = []
    refused: list[RefusedFile] = []
    config_json: dict[str, Any] | None = None
    license_text: str | None = None
    readme_text: str | None = None
    gguf_meta: dict[str, Any] = {}

    for rel, path in disk_files:
        size = path.stat().st_size
        reason = is_refused_weight_or_code(rel)
        if reason is not None:
            refused.append(RefusedFile(rel, size, reason))
            continue
        if not is_safe_model_file(rel):
            continue
        lower = rel.lower()
        if lower.endswith((".safetensors", ".gguf")):
            issue, gmeta = validate_weight_file_on_disk(path, rel)
            if issue is not None:
                extra_issues.append(issue)
                refused.append(RefusedFile(rel, size, issue.detail))
                continue
            if gmeta:
                gguf_meta = gmeta
        elif lower == "config.json":
            if size > MAX_CONFIG_BYTES:
                extra_issues.append(
                    ProposalIssue(
                        "invalid_config", "config.json exceeds 10 MiB.", "Inspect config.json."
                    )
                )
                continue
            try:
                config_json = dict(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                extra_issues.append(
                    ProposalIssue(
                        "invalid_config", "config.json is not valid JSON.", "Fix config.json."
                    )
                )
                continue
        elif lower.rsplit("/", 1)[-1].startswith("license") and size <= 256 * 1024:
            with contextlib.suppress(OSError):
                license_text = path.read_text(encoding="utf-8", errors="replace")
        elif lower == "readme.md" and size <= 512 * 1024:
            with contextlib.suppress(OSError):
                readme_text = path.read_text(encoding="utf-8", errors="replace")
        included.append(ModelFile(path=rel, size=size))

    detected_licence = licence or detect_licence_from_texts(
        license_text=license_text, readme_text=readme_text
    )
    preview_rev = hashlib.sha256(
        json.dumps([(f.path, f.size) for f in included], sort_keys=True).encode()
    ).hexdigest()[:40]

    return evaluate_model_candidate(
        source_kind="local_folder",
        repo_id=f"local/{target.name}",
        revision=preview_rev,
        files=included,
        refused_files=refused,
        config_json=config_json,
        licence=detected_licence,
        gated=False,
        name=name or target.stem if target.is_file() else (name or target.name),
        display=display,
        role_override=role,
        extra_issues=extra_issues,
        gguf_meta=gguf_meta or None,
    )


def _stream_copy_and_hash(src: Path, dst: Path) -> tuple[int, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + ".part")
    digest = hashlib.sha256()
    total = 0
    try:
        with src.open("rb") as inp, partial.open("wb") as out:
            while chunk := inp.read(CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
                total += len(chunk)
        os.replace(partial, dst)
    finally:
        partial.unlink(missing_ok=True)
    return total, digest.hexdigest()


def import_local_folder(
    session: Session,
    data_dir: Path,
    root: Path,
    rel_path: str,
    *,
    name: str | None = None,
    display: str | None = None,
    role: str | None = None,
    licence: str | None = None,
) -> tuple[PretrainedModel, ModelProposal]:
    """Stream-copy approved safe files from a local folder into ``/data/models/`` and register."""
    proposal = scan_local_folder(
        root, rel_path, name=name, display=display, role=role, licence=licence
    )
    if not proposal.approved_for_catalog:
        first = proposal.issues[0]
        raise ValidationFailed(
            first.detail,
            suggested_action=first.suggested_action,
            errors=[{"loc": ["folder"], "msg": i.detail, "code": i.code} for i in proposal.issues],
        )
    target_src, disk_files, _ = _collect_disk_files(root, rel_path)
    src_by_rel = dict(disk_files)

    # Stream approved files into a temporary staging folder while hashing every byte.
    stage_dir = models_dir(data_dir) / STAGING_DIR / f"local_{uuid.uuid4().hex[:12]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    hashed_files: list[ModelFile] = []
    file_hashes: list[tuple[str, str]] = []
    try:
        for mf in proposal.included_files:
            src_path = src_by_rel[mf.path]
            size, sha = _stream_copy_and_hash(src_path, stage_dir / mf.path)
            hashed_files.append(ModelFile(path=mf.path, size=size, sha256=sha))
            file_hashes.append((mf.path, sha))
        revision = _deterministic_revision(file_hashes)
        final_proposal = evaluate_model_candidate(
            source_kind="local_folder",
            repo_id=f"local/{target_src.name}",
            revision=revision,
            files=hashed_files,
            refused_files=proposal.refused_files,
            config_json=proposal.config_summary
            if "model_type" in proposal.config_summary
            else None,
            licence=proposal.licence,
            name=proposal.name,
            display=proposal.display,
            role_override=proposal.role,
            gguf_meta=proposal.config_summary.get("gguf"),
        )
        # Preserve original config_summary completely (including id2label, etc.).
        final_proposal = dataclasses.replace(
            final_proposal,
            config_summary=dict(proposal.config_summary),
            approved_for_catalog=True,
            issues=(),
        )
        model = final_proposal.to_pretrained_model()
        dest = model_dir(models_dir(data_dir), model)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(stage_dir, dest)
        stamp = {
            "name": model.name,
            "repo_id": model.repo_id,
            "revision": model.revision,
            "source_kind": "local_folder",
            "pulled_at": utc_now().isoformat(),
            "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in model.files],
        }
        (dest / STAMP).write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
        registered = register_external_model(session, data_dir, final_proposal)
        return registered, final_proposal
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


# -------------------------------------------------------------------- Path C: Browser PC upload


@dataclass(frozen=True)
class PreflightFile:
    path: str
    size: int
    head_b64: str | None = None
    """Optional base64 leading 64 KiB header slice for ``.safetensors`` / ``.gguf`` preflight."""


def session_dir(data_dir: Path, session_id: str) -> Path:
    if not re.fullmatch(r"up_[0-9a-f]{12}", session_id):
        raise ValidationFailed("Invalid upload session ID.")
    return models_dir(data_dir) / STAGING_DIR / session_id


def preflight_upload(
    data_dir: Path,
    *,
    folder_name: str,
    files: Sequence[PreflightFile],
    config_json: Mapping[str, Any] | None = None,
    license_text: str | None = None,
    readme_text: str | None = None,
    name: str | None = None,
    display: str | None = None,
    role: str | None = None,
    licence: str | None = None,
) -> tuple[ModelProposal, str | None]:
    """Validate browser-selected PC files BEFORE transferring any weight blobs (REG-1.6)."""
    included: list[ModelFile] = []
    refused: list[RefusedFile] = []
    extra_issues: list[ProposalIssue] = []

    for item in files:
        norm = item.path.replace("\\", "/").lstrip("/")
        if ".." in norm.split("/"):
            extra_issues.append(
                ProposalIssue(
                    "path_outside_root", f"Invalid relative path {item.path!r}.", "Remove '..'."
                )
            )
            continue
        reason = is_refused_weight_or_code(norm)
        if reason is not None:
            refused.append(RefusedFile(norm, item.size, reason))
            continue
        if not is_safe_model_file(norm):
            continue
        if norm.lower().endswith((".safetensors", ".gguf")) and item.head_b64:
            try:
                head = base64.b64decode(item.head_b64, validate=True)
            except ValueError:
                extra_issues.append(
                    ProposalIssue(
                        "malformed_weights", f"Invalid base64 header for {norm}.", "Retry."
                    )
                )
                continue
            issue = _check_header_bytes(norm, head)
            if issue is not None:
                extra_issues.append(issue)
                refused.append(RefusedFile(norm, item.size, issue.detail))
                continue
        included.append(ModelFile(path=norm, size=item.size))

    detected_licence = licence or detect_licence_from_texts(
        license_text=license_text, readme_text=readme_text
    )
    preview_rev = hashlib.sha256(
        json.dumps([(f.path, f.size) for f in included], sort_keys=True).encode()
    ).hexdigest()[:40]

    proposal = evaluate_model_candidate(
        source_kind="local_upload",
        repo_id=f"local/{folder_name}",
        revision=preview_rev,
        files=included,
        refused_files=refused,
        config_json=config_json,
        licence=detected_licence,
        gated=False,
        name=name or folder_name,
        display=display,
        role_override=role,
        extra_issues=extra_issues,
    )
    if not proposal.approved_for_catalog:
        return proposal, None

    session_id = f"up_{uuid.uuid4().hex[:12]}"
    sdir = session_dir(data_dir, session_id)
    (sdir / "files").mkdir(parents=True, exist_ok=True)
    meta = {
        "session_id": session_id,
        "folder_name": folder_name,
        "proposal": proposal.view(),
        "received": {},
        "created_at": utc_now().isoformat(),
    }
    (sdir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return proposal, session_id


def receive_upload_file(
    data_dir: Path,
    session_id: str,
    rel_path: str,
    chunks: Iterable[bytes] | BinaryIO,
) -> dict[str, Any]:
    """Stream one approved file into the upload session in 1 MiB chunks & verify header."""
    sdir = session_dir(data_dir, session_id)
    meta_path = sdir / "session.json"
    if not meta_path.is_file():
        raise NotFound(f"Upload session {session_id} not found.")
    meta = dict(json.loads(meta_path.read_text(encoding="utf-8")))
    norm = rel_path.replace("\\", "/").lstrip("/")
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
            if isinstance(chunks, (io.IOBase,)) or hasattr(chunks, "read"):
                reader = cast(BinaryIO, chunks)
                while buf := reader.read(CHUNK_BYTES):
                    digest.update(buf)
                    out.write(buf)
                    total += len(buf)
            else:
                for buf in cast(Iterable[bytes], chunks):
                    digest.update(buf)
                    out.write(buf)
                    total += len(buf)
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


def commit_upload_session(
    session: Session,
    data_dir: Path,
    session_id: str,
) -> tuple[PretrainedModel, ModelProposal]:
    """Verify all approved files were uploaded, move to ``/data/models/``, stamp & register."""
    sdir = session_dir(data_dir, session_id)
    meta_path = sdir / "session.json"
    if not meta_path.is_file():
        raise NotFound(f"Upload session {session_id} not found.")
    meta = dict(json.loads(meta_path.read_text(encoding="utf-8")))
    prop_data = cast(dict[str, Any], meta["proposal"])
    expected = [str(f["path"]) for f in prop_data["included_files"]]
    received = cast(dict[str, dict[str, Any]], meta.get("received") or {})
    missing = [p for p in expected if p not in received]
    if missing:
        raise ValidationFailed(
            f"Upload session is missing {len(missing)} file(s): {', '.join(missing[:5])}.",
            suggested_action="Upload every approved file before committing.",
        )

    hashed_files = tuple(
        ModelFile(path=p, size=int(received[p]["size"]), sha256=str(received[p]["sha256"]))
        for p in expected
    )
    revision = _deterministic_revision([(f.path, str(f.sha256)) for f in hashed_files])
    raw_refused = cast(list[dict[str, Any]], prop_data.get("refused_files") or [])
    final_proposal = ModelProposal(
        source_kind="local_upload",
        name=str(prop_data["name"]),
        display=str(prop_data["display"]),
        repo_id=str(prop_data["repo_id"]),
        revision=revision,
        licence=str(prop_data["licence"]),
        gated=False,
        model_type=str(prop_data["model_type"]),
        family=str(prop_data["family"]),
        role=str(prop_data["role"]),
        purpose=str(prop_data["purpose"]),
        approved_for_catalog=True,
        included_files=hashed_files,
        refused_files=tuple(
            RefusedFile(str(r["path"]), int(r["size"]), str(r["reason"])) for r in raw_refused
        ),
        issues=(),
        vram_estimate=None,
        config_summary=dict(prop_data.get("config_summary") or {}),
        catalog_snippet="",
        pull_command="",
    )
    model = final_proposal.to_pretrained_model()
    dest = model_dir(models_dir(data_dir), model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(sdir / "files", dest)
    stamp = {
        "name": model.name,
        "repo_id": model.repo_id,
        "revision": model.revision,
        "source_kind": "local_upload",
        "pulled_at": utc_now().isoformat(),
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in model.files],
    }
    (dest / STAMP).write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(sdir, ignore_errors=True)
    registered = register_external_model(session, data_dir, final_proposal)
    return registered, final_proposal
