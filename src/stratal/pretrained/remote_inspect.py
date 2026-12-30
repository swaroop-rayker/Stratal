"""Remote header-only Hugging Face model inspector via HTTP Range (REG-1.6 / REG-1.9 / REG-1.11).

Inspects any public Hugging Face repository (single-model ``transformers``, multi-component
``diffusers`` pipelines with ``model_index.json``, or ``.gguf`` quantizations) without
downloading weight tensors. Fetches only:
- Hub metadata JSON (``/api/models/...`` and ``/tree/...``),
- ``config.json`` / ``model_index.json`` (<= 10 MiB), and
- The leading JSON header of each ``.safetensors`` shard (first 64 KiB via HTTP ``Range``,
  plus exact remaining header bytes only if the JSON header exceeds 64 KiB, strictly capped
  at 100 MiB) or the leading GGUF v2/v3 metadata/tensor table (capped at 16 MiB).

Feeds the extracted headers into ``inspect.finalize_report`` so remote repos get the exact
same tied-weight parameter check, config view, template mapping (REG-1.10), grouped tensor
table, module tree, and universal tensor-to-diagram Canvas/List view (REG-1.11) as local
models — with 0 weight bytes downloaded.
"""

from __future__ import annotations

import io
import json
import struct
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, BinaryIO, cast

from stratal.core.errors import (
    DependencyUnavailable,
    HeaderTooLarge,
    MalformedHeader,
    NotFound,
    PickleRefused,
    ValidationFailed,
)
from stratal.pretrained.inspect import (
    MAX_CONFIG_BYTES,
    MAX_HEADER_BYTES,
    PICKLE_MAGIC_PREFIXES,
    ComponentSummary,
    GGUFHeader,
    InspectReport,
    SafetensorsHeader,
    TensorInfo,
    finalize_report,
    parse_safetensors_header_bytes,
    read_gguf_header_stream,
)
from stratal.pretrained.propose import HUB, extract_hf_licence, open_url, read_bounded

INITIAL_SAFETENSORS_PROBE = 64 * 1024  # 64 KiB: fits almost every safetensors header in 1 RTT
INITIAL_GGUF_PROBE = 2 * 1024 * 1024  # 2 MiB initial GGUF header probe
MAX_REMOTE_GGUF_HEADER = 16 * 1024 * 1024  # 16 MiB cap for remote GGUF header
MAX_REMOTE_SHARDS = 32  # Covers up to ~150B-parameter sharded models cleanly

Opener = Callable[[str], BinaryIO]
RangeOpener = Callable[[str, int, int], bytes]


def _fetch_range(url: str, start: int, end_inclusive: int) -> bytes:
    """Fetch an exact byte range ``[start, end_inclusive]`` using system CA certs (NFR-8)."""
    if end_inclusive < start:
        return b""
    expected_max = end_inclusive - start + 1
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "stratal-remote-inspector",
            "Range": f"bytes={start}-{end_inclusive}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            # Read at most expected_max bytes even if an origin ignores Range and sends 200.
            return resp.read(expected_max)
    except urllib.error.HTTPError as exc:
        raise DependencyUnavailable(
            f"Hugging Face returned HTTP {exc.code} while reading header of {url}.",
            suggested_action="Verify the repository is public and retry.",
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DependencyUnavailable(
            f"Could not read remote model header ({exc}).",
            suggested_action="Check network connectivity and retry.",
        ) from None


def read_remote_safetensors_header(
    url: str,
    *,
    file_size: int,
    name: str,
    range_opener: RangeOpener = _fetch_range,
) -> SafetensorsHeader:
    """Read ONLY the JSON header of a remote ``.safetensors`` file via HTTP Range requests."""
    if file_size < 8:
        raise MalformedHeader(f"'{name}' is too small ({file_size} bytes) for safetensors.")
    probe_end = min(file_size - 1, INITIAL_SAFETENSORS_PROBE - 1)
    head = range_opener(url, 0, probe_end)
    if len(head) < 8:
        raise MalformedHeader(f"'{name}' returned fewer than 8 header bytes.")
    for magic in PICKLE_MAGIC_PREFIXES:
        if head.startswith(magic):
            raise PickleRefused(
                f"'{name}' carries pickle/ZIP magic bytes and was refused without downloading.",
                suggested_action="Inspect a genuine safetensors or GGUF model (NFR-8).",
            )
    header_len = int(struct.unpack("<Q", head[:8])[0])
    if header_len == 0:
        raise MalformedHeader(f"'{name}' declares an empty safetensors header.")
    if header_len > MAX_HEADER_BYTES:
        raise HeaderTooLarge(
            f"'{name}' header is {header_len:,} bytes, over the 100 MiB safety cap.",
            suggested_action="Refuse oversized headers.",
        )
    if 8 + header_len > file_size:
        raise MalformedHeader(
            f"'{name}' header length ({header_len:,}) exceeds file size ({file_size:,})."
        )
    total_needed = 8 + header_len
    if len(head) >= total_needed:
        raw_header = head[8:total_needed]
    else:
        rest = range_opener(url, len(head), total_needed - 1)
        combined = head + rest
        if len(combined) < total_needed:
            raise MalformedHeader(f"'{name}' header was truncated during Range read.")
        raw_header = combined[8:total_needed]
    return parse_safetensors_header_bytes(raw_header, file_size=file_size, name=name)


def read_remote_gguf_header(
    url: str,
    *,
    file_size: int,
    name: str,
    range_opener: RangeOpener = _fetch_range,
) -> GGUFHeader:
    """Read ONLY the metadata & tensor table of a remote GGUF v2/v3 file via HTTP Range."""
    if file_size < 24:
        raise MalformedHeader(f"'{name}' is too small ({file_size} bytes) for GGUF.")
    first_end = min(file_size - 1, INITIAL_GGUF_PROBE - 1)
    buf = range_opener(url, 0, first_end)
    for magic in PICKLE_MAGIC_PREFIXES:
        if buf.startswith(magic):
            raise PickleRefused(
                f"'{name}' carries pickle/ZIP magic bytes and was refused without downloading.",
                suggested_action="Inspect a genuine GGUF file (NFR-8).",
            )
    try:
        return read_gguf_header_stream(io.BytesIO(buf), name=name, limit=len(buf))
    except (MalformedHeader, HeaderTooLarge):
        # Retry once with a larger header slice up to MAX_REMOTE_GGUF_HEADER (never weights).
        cap_end = min(file_size - 1, MAX_REMOTE_GGUF_HEADER - 1)
        if cap_end <= first_end:
            raise
        rest = range_opener(url, len(buf), cap_end)
        buf = buf + rest
        return read_gguf_header_stream(io.BytesIO(buf), name=name, limit=len(buf))


def _file_size_from_entry(entry: Mapping[str, Any]) -> int:
    lfs = entry.get("lfs")
    if isinstance(lfs, Mapping):
        sz = cast(Mapping[str, Any], lfs).get("size")
        if isinstance(sz, int) and sz > 0:
            return sz
    raw = entry.get("size")
    return int(raw) if isinstance(raw, int) and raw > 0 else 0


def _resolve_url(encoded_repo: str, sha: str, rel_path: str) -> str:
    quoted_path = urllib.parse.quote(rel_path.lstrip("/"), safe="/")
    return f"{HUB}/{encoded_repo}/resolve/{urllib.parse.quote(sha, safe='')}/{quoted_path}"


def inspect_hf_repo(
    repo_id: str,
    *,
    revision: str | None = None,
    component: str | None = None,
    opener: Opener = open_url,
    range_opener: RangeOpener = _fetch_range,
) -> InspectReport:
    """Inspect any public Hugging Face model repo via headers & configs only (0 weight bytes)."""
    cleaned_repo = repo_id.strip().strip("/")
    if not cleaned_repo or ".." in cleaned_repo or "\\" in cleaned_repo:
        raise ValidationFailed(
            f"Invalid Hugging Face repository ID {repo_id!r}.",
            suggested_action=(
                "Pass a repository ID like 'Qwen/Qwen-Image-2.1' or 'bert-base-uncased'."
            ),
        )
    encoded_repo = urllib.parse.quote(cleaned_repo, safe="/")
    info_url = (
        f"{HUB}/api/models/{encoded_repo}/revision/{urllib.parse.quote(revision.strip(), safe='')}"
        if revision
        else f"{HUB}/api/models/{encoded_repo}"
    )
    info_raw = read_bounded(opener, info_url, MAX_CONFIG_BYTES)
    info: dict[str, Any] = dict(json.loads(info_raw.decode("utf-8")))
    sha = str(info.get("sha") or revision or "main")
    gated = bool(info.get("gated"))
    if gated:
        raise ValidationFailed(
            f"{cleaned_repo} is gated on Hugging Face and requires authentication.",
            suggested_action=(
                "Stratal inspects public repositories without credentials. Download the model "
                "locally and place it in .\\inspect\\ to inspect it offline."
            ),
        )
    licence = extract_hf_licence(info)

    tree_url = (
        f"{HUB}/api/models/{encoded_repo}/tree/{urllib.parse.quote(sha, safe='')}?recursive=1"
    )
    tree_raw = read_bounded(opener, tree_url, 4 * 1024 * 1024)
    files: dict[str, int] = {}
    for raw_entry in cast(list[Any], json.loads(tree_raw.decode("utf-8"))):
        if not isinstance(raw_entry, dict):
            continue
        entry = cast(dict[str, Any], raw_entry)
        if entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "").lstrip("/")
        if path:
            files[path] = _file_size_from_entry(entry)

    total_repo_bytes = sum(files.values())
    total_repo_files = len(files)
    display_name = cleaned_repo.split("/")[-1]
    extra_metadata: dict[str, Any] = {
        "repo_id": cleaned_repo,
        "revision": sha[:12],
        "full_revision": sha,
        "licence": licence,
        "remote_hf": True,
    }
    if isinstance(info.get("pipeline_tag"), str) and info["pipeline_tag"]:
        extra_metadata["pipeline_tag"] = str(info["pipeline_tag"])
    if isinstance(info.get("library_name"), str) and info["library_name"]:
        extra_metadata["library_name"] = str(info["library_name"])

    header_bytes = len(info_raw) + len(tree_raw)
    components: list[ComponentSummary] = []
    active_component: str | None = None
    work_prefix = ""

    # 1. Diffusers multi-component pipeline (model_index.json)
    if "model_index.json" in files:
        idx_raw = read_bounded(
            opener, _resolve_url(encoded_repo, sha, "model_index.json"), MAX_CONFIG_BYTES
        )
        header_bytes += len(idx_raw)
        try:
            idx_json = dict(json.loads(idx_raw.decode("utf-8")))
        except ValueError as exc:
            raise MalformedHeader(f"model_index.json is not valid JSON: {exc}") from exc
        if isinstance(idx_json.get("_class_name"), str):
            extra_metadata["pipeline_class"] = str(idx_json["_class_name"])
        for comp_name, comp_val in sorted(idx_json.items()):
            if comp_name.startswith("_") or not isinstance(comp_val, list):
                continue
            comp_list = cast(list[Any], comp_val)
            if len(comp_list) < 2:
                continue
            prefix = f"{comp_name}/"
            has_w = any(
                p.startswith(prefix)
                and "/" not in p[len(prefix) :]
                and p.lower().endswith(".safetensors")
                for p in files
            )
            components.append(
                ComponentSummary(
                    name=comp_name,
                    class_name=str(comp_list[1]),
                    has_weights=has_w,
                )
            )
        weight_comps = [c.name for c in components if c.has_weights]
        if component:
            if component not in {c.name for c in components}:
                raise NotFound(f"Component '{component}' not found in '{cleaned_repo}'.")
            active_component = component
        elif "transformer" in weight_comps:
            active_component = "transformer"
        elif "unet" in weight_comps:
            active_component = "unet"
        elif weight_comps:
            active_component = weight_comps[0]
        if active_component:
            work_prefix = f"{active_component}/"

    # Collect direct safetensors / gguf files inside work_prefix
    def _direct_files(suffix: str) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        for p, sz in sorted(files.items()):
            if not p.startswith(work_prefix):
                continue
            rest = p[len(work_prefix) :]
            if "/" in rest:
                continue
            if rest.lower().endswith(suffix):
                out.append((p, sz))
        return out

    safetensors_shards = _direct_files(".safetensors")
    gguf_files = _direct_files(".gguf")

    # Fallback: if root has no direct weights, check nested .safetensors / .gguf files.
    if not safetensors_shards and not gguf_files and not work_prefix:
        safetensors_shards = [
            (p, sz) for p, sz in sorted(files.items()) if p.lower().endswith(".safetensors")
        ]
        gguf_files = [(p, sz) for p, sz in sorted(files.items()) if p.lower().endswith(".gguf")]

    # 2. GGUF repository
    if gguf_files and not safetensors_shards:
        if len(gguf_files) > 1 and not components:
            components = [
                ComponentSummary(name=p, class_name="GGUF", has_weights=True)
                for p, _ in gguf_files[:20]
            ]
        chosen_path, chosen_size = gguf_files[0]
        if component:
            matched = [(p, sz) for p, sz in gguf_files if p == component]
            if not matched:
                raise NotFound(f"GGUF file '{component}' not found in '{cleaned_repo}'.")
            chosen_path, chosen_size = matched[0]
            active_component = chosen_path
        elif components:
            active_component = chosen_path

        gh = read_remote_gguf_header(
            _resolve_url(encoded_repo, sha, chosen_path),
            file_size=chosen_size,
            name=chosen_path,
            range_opener=range_opener,
        )
        return finalize_report(
            source_kind="huggingface",
            source_id=cleaned_repo,
            display_name=display_name,
            fmt=f"GGUF v{gh.version}",
            header_bytes_read=header_bytes + gh.header_bytes_read,
            disk_bytes=chosen_size,
            file_count=total_repo_files,
            shard_count=1,
            tensors=gh.tensors,
            config=None,
            gguf_meta=gh.metadata,
            components=components,
            active_component=active_component,
            extra_metadata=extra_metadata,
        )

    if not safetensors_shards:
        has_pickle = any(
            p.lower().endswith((".bin", ".pt", ".pth", ".ckpt", ".pkl")) for p in files
        )
        if has_pickle:
            raise PickleRefused(
                f"'{cleaned_repo}' only provides pickle weights (.bin/.pt) "
                "and no safetensors/GGUF.",
                suggested_action="Pick a repository with .safetensors or .gguf weights (NFR-8).",
            )
        raise MalformedHeader(
            f"No .safetensors or .gguf weight files found in '{cleaned_repo}'"
            + (f" ({active_component})" if active_component else "")
            + ".",
            suggested_action="Choose a repository containing safetensors or GGUF weights.",
        )

    # 3. Safetensors (transformers or active diffusers component)
    truncated_shards = 0
    if len(safetensors_shards) > MAX_REMOTE_SHARDS:
        truncated_shards = len(safetensors_shards) - MAX_REMOTE_SHARDS
        safetensors_shards = safetensors_shards[:MAX_REMOTE_SHARDS]
        extra_metadata["truncated_shards"] = truncated_shards

    def _read_one(item: tuple[str, int]) -> SafetensorsHeader:
        path, sz = item
        return read_remote_safetensors_header(
            _resolve_url(encoded_repo, sha, path),
            file_size=sz,
            name=path,
            range_opener=range_opener,
        )

    if len(safetensors_shards) == 1:
        shard_headers = [_read_one(safetensors_shards[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(safetensors_shards))) as pool:
            shard_headers = list(pool.map(_read_one, safetensors_shards))

    seen: dict[str, TensorInfo] = {}
    tensors: list[TensorInfo] = []
    for sh in shard_headers:
        header_bytes += sh.header_bytes_read
        for t in sh.tensors:
            prev = seen.get(t.name)
            if prev is not None:
                if prev.shape != t.shape:
                    raise MalformedHeader(
                        f"Conflicting shapes for tensor '{t.name}' across remote shards."
                    )
                continue
            seen[t.name] = t
            tensors.append(t)

    # Read config.json for the active component (or repo root)
    cfg: dict[str, Any] | None = None
    cfg_rel = f"{work_prefix}config.json"
    if cfg_rel in files:
        cfg_raw = read_bounded(opener, _resolve_url(encoded_repo, sha, cfg_rel), MAX_CONFIG_BYTES)
        header_bytes += len(cfg_raw)
        try:
            parsed_cfg = json.loads(cfg_raw.decode("utf-8"))
            if isinstance(parsed_cfg, dict):
                cfg = cast(dict[str, Any], parsed_cfg)
        except ValueError:
            cfg = None

    return finalize_report(
        source_kind="huggingface",
        source_id=cleaned_repo,
        display_name=display_name,
        fmt="safetensors",
        header_bytes_read=header_bytes,
        disk_bytes=total_repo_bytes,
        file_count=total_repo_files,
        shard_count=len(safetensors_shards),
        tensors=tensors,
        config=cfg,
        gguf_meta=None,
        components=components,
        active_component=active_component,
        extra_metadata=extra_metadata,
    )


__all__ = [
    "inspect_hf_repo",
    "read_remote_gguf_header",
    "read_remote_safetensors_header",
]
