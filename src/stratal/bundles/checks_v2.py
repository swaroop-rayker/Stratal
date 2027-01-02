# pyright: basic, reportMissingImports=false
# Tensor & meta-device checks use PyTorch, installed in worker images.
"""Per-family 8-step import verification for format-2 remote results (REG-1.8, ADR-0035 §5).

Supports all three ingress paths:
- Streamed HTTP zip upload (`<= STRATAL_BUNDLE_UPLOAD_MAX_MB`, default 200 MB)
- Cap-free `.\\imports\\` drop-folder zip pickup
- Unlimited in-place `.\\remote\\<rr_id>\\` folder import (zero zip copy)

Runs checks in strict order (`unsafe_zip`/`unsafe_folder` -> `unexpected_file` ->
`not_safetensors` -> `unknown_bundle` -> `config_mismatch` -> `shape_mismatch` ->
`bad_values` -> `smoke_failed`/`spot_check_mismatch`). Never unpickles or executes any
file from the result (`NFR-8`).
"""

from __future__ import annotations

import re
import stat
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, ValidationError

from stratal.bundles.checks import CHECKS, Refused

MAX_JSON_V2 = 256 * 1024
MAX_RATIO = 100
MAX_ENTRIES_TRAIN = 16
MAX_ENTRIES_EVAL_INFER = 25_000
FORBIDDEN_SUFFIXES = frozenset(
    {".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin", ".py", ".sh", ".bat", ".exe", ".dll", ".so"}
)
REMOTE_ID_RE = re.compile(r"^rr_[0-9a-f]{12}$")


class ResultFileV2(BaseModel):
    """``result.json`` written by ``run_v2.py`` / ``remote_runner.py``."""

    model_config = ConfigDict(extra="allow")

    bundle_id: str
    format: Literal[2] = 2
    kind: Literal["train", "eval", "infer"]
    family: str
    gpu: str
    precision: str = "fp16"
    seconds: float
    versions: dict[str, str]
    # Train-only fields
    steps: int | None = None
    history: list[dict[str, Any]] | None = None
    base_val_loss: float | None = None
    val_loss: float | None = None
    # Eval / infer fields
    task: str | None = None
    rows_scored: int | None = None


class AdapterConfigV2(BaseModel):
    """``adapter_config.json`` written by ``remote_runner.py``."""

    model_config = ConfigDict(extra="allow")

    peft_type: Literal["LORA"]
    r: int
    lora_alpha: int
    target_modules: list[str]
    modules_to_save: list[str] = []
    base_model_name_or_path: str


@dataclass(frozen=True)
class ExpectedV2:
    """Trusted expectations from Postgres ``remote_runs``, never from the untrusted upload."""

    bundle_id: str
    kind: str
    family: str
    already_imported: bool
    is_adapter: bool
    base_model: str
    rank: int | None = None
    alpha: int | None = None
    target_modules: tuple[str, ...] = ()
    task: str | None = None
    classes: tuple[str, ...] = ()


def _redo() -> str:
    return "Re-import the exact output written by run.py, unchanged; or re-run the bundle."


# ------------------------------------------------------------------ Step 1: unsafe_zip / folder


def check_zip_v2(
    path: Path, *, kind: str, max_total_bytes: int | None = None
) -> list[zipfile.ZipInfo]:
    """Step 1 (``unsafe_zip``): reject bad zips, traversal, symlinks/devices, zip bombs."""
    try:
        with zipfile.ZipFile(path) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
    except (zipfile.BadZipFile, OSError) as exc:
        raise Refused("unsafe_zip", f"Not a valid zip archive ({exc}).", _redo()) from exc
    max_entries = MAX_ENTRIES_TRAIN if kind == "train" else MAX_ENTRIES_EVAL_INFER
    if not infos:
        raise Refused("unsafe_zip", "The zip archive is empty.", _redo())
    if len(infos) > max_entries:
        raise Refused(
            "unsafe_zip", f"Zip has {len(infos):,} entries (max {max_entries:,}).", _redo()
        )
    total = 0
    for info in infos:
        name = info.filename
        parts = PurePosixPath(name.replace("\\", "/")).parts
        mode = info.external_attr >> 16
        if name.startswith(("/", "\\")) or ".." in parts or (len(name) > 1 and name[1] == ":"):
            raise Refused("unsafe_zip", f"Unsafe path {name!r} inside zip.", _redo())
        if stat.S_ISLNK(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or stat.S_ISFIFO(mode):
            raise Refused("unsafe_zip", f"Entry {name!r} is a symlink or device.", _redo())
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            raise Refused("unsafe_zip", f"{name} exceeds 100× compression ratio.", _redo())
        total += info.file_size
    if max_total_bytes is not None and total > max_total_bytes:
        raise Refused(
            "unsafe_zip",
            f"Uncompressed size ({total // (2**20)} MB) exceeds upload limit.",
            "Use the .\\imports\\ drop folder or .\\remote\\ folder import for large results.",
        )
    return infos


def check_folder_safe(remote_root: Path, folder_name: str) -> tuple[Path, dict[str, Path]]:
    """Step 1 (``unsafe_folder``): verify ``.\\remote\\<rr_id>\\`` containment & no symlinks."""
    if not REMOTE_ID_RE.fullmatch(folder_name):
        raise Refused(
            "unsafe_zip",
            f"Folder name {folder_name!r} is not a valid remote run ID (rr_<12 hex>).",
            "Place remote results in a folder named exactly <remote_run_id> under .\\remote\\.",
        )
    root_resolved = remote_root.resolve()
    candidate = remote_root / folder_name
    if candidate.is_symlink():
        raise Refused("unsafe_zip", f"Folder {folder_name!r} is a symlink (refused).", _redo())
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise Refused(
            "unsafe_zip",
            f"Folder {folder_name!r} does not exist under the remote import folder.",
            "Copy the remote output folder into .\\remote\\<remote_run_id>\\ and retry.",
        ) from exc
    if not resolved.is_dir() or not resolved.is_relative_to(root_resolved):
        raise Refused(
            "unsafe_zip", f"Folder {folder_name!r} escapes the remote import root.", _redo()
        )

    files: dict[str, Path] = {}
    for p in sorted(resolved.rglob("*")):
        if p.is_symlink():
            raise Refused(
                "unsafe_zip",
                f"Symlink {p.name!r} found inside remote folder (refused).",
                "Remove symlinks and copy real output files only.",
            )
        st = p.lstat()
        if stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
            raise Refused("unsafe_zip", f"Special device {p.name!r} refused.", _redo())
        if p.is_file():
            p_res = p.resolve()
            if not p_res.is_relative_to(resolved):
                raise Refused("unsafe_zip", f"File {p.name!r} escapes remote folder.", _redo())
            rel = p.relative_to(resolved).as_posix()
            files[rel] = p
    if not files:
        raise Refused("unsafe_zip", f"Remote folder {folder_name!r} is empty.", _redo())
    return resolved, files


# ------------------------------------------------------------------ Step 2: unexpected_file


def _normalize_rel(name: str) -> str:
    clean = name.replace("\\", "/").lstrip("/")
    # Strip a single leading output/ wrapper if present (e.g. output/result.json -> result.json).
    parts = PurePosixPath(clean).parts
    if len(parts) >= 2 and parts[0] in ("output", "result"):
        return "/".join(parts[1:])
    return clean


def allowed_files_for(kind: str, is_adapter: bool) -> tuple[frozenset[str], frozenset[str]]:
    """Return ``(required, optional)`` exact filenames for ``kind`` + ``is_adapter``."""
    if kind == "train":
        if is_adapter:
            return (
                frozenset({"adapter_model.safetensors", "adapter_config.json", "result.json"}),
                frozenset({"model.json"}),
            )
        return (
            frozenset({"model.safetensors", "result.json"}),
            frozenset({"model.json"}),
        )
    # eval or infer
    return (
        frozenset({"per_row.parquet", "result.json"}),
        frozenset(),
    )


def check_files_v2(names: Sequence[str], *, kind: str, is_adapter: bool) -> dict[str, str]:
    """Step 2 (``unexpected_file``): enforce per-(kind, family) allow-list; forbid pickle/code."""
    required, optional = allowed_files_for(kind, is_adapter)
    allowed_exact = required | optional
    mapped: dict[str, str] = {}
    for raw in names:
        norm = _normalize_rel(raw)
        suffix = PurePosixPath(norm).suffix.lower()
        if suffix in FORBIDDEN_SUFFIXES:
            raise Refused(
                "unexpected_file",
                f"{raw} has forbidden extension {suffix!r} (never unpickled or executed, NFR-8).",
                "Import only the exact safetensors/JSON/Parquet output written by run.py.",
            )
        if kind == "infer" and re.fullmatch(r"outputs/[0-9a-zA-Z_.-]+\.(?:png|jpg|webp)", norm):
            if norm in mapped:
                raise Refused("unexpected_file", f"Duplicate file {norm!r}.", _redo())
            mapped[norm] = raw
            continue
        if norm not in allowed_exact:
            raise Refused(
                "unexpected_file",
                f"{raw} is not on the allow-list for remote {kind} "
                f"({', '.join(sorted(required))}).",
                "Import the exact output that run.py wrote, unchanged.",
            )
        if norm in mapped:
            raise Refused("unexpected_file", f"{norm} appears twice.", _redo())
        mapped[norm] = raw
    missing = sorted(required - set(mapped))
    if missing:
        raise Refused(
            "unexpected_file",
            f"Missing required output file(s): {', '.join(missing)}.",
            _redo(),
        )
    return mapped


def extract_zip_v2(
    zip_path: Path,
    infos: Sequence[zipfile.ZipInfo],
    mapped: dict[str, str],
    dest: Path,
    *,
    max_total_bytes: int | None = None,
) -> dict[str, Path]:
    """Stream allow-listed entries out of a zip into ``dest``; returns ``{norm: path}``."""
    by_raw = {i.filename: i for i in infos}
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    written = 0
    with zipfile.ZipFile(zip_path) as archive:
        for norm, raw in mapped.items():
            info = by_raw[raw]
            target = dest / norm
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, target.open("wb") as dst:
                while blk := src.read(1 << 20):
                    written += len(blk)
                    if max_total_bytes is not None and written > max_total_bytes:
                        raise Refused(
                            "unsafe_zip", "Archive exceeded declared size limit.", _redo()
                        )
                    dst.write(blk)
            out[norm] = target
    return out


# ------------------------------------------------------------------ Step 3: not_safetensors


def read_weights_v2(path: Path) -> dict[str, Any]:
    """Step 3 (``not_safetensors``) for ``train``: header + pickle-magic + safetensors load."""
    from stratal.core.errors import WeightsUnreadable
    from stratal.pretrained.inspect import MAX_HEADER_BYTES, PICKLE_MAGIC_PREFIXES
    from stratal.train.weights import read_tensors

    with path.open("rb") as fh:
        prefix = fh.read(8)
    for magic in PICKLE_MAGIC_PREFIXES:
        if prefix.startswith(magic):
            raise Refused(
                "not_safetensors",
                f"{path.name} begins with pickle magic bytes (refused by NFR-8).",
                "Import only safetensors weights produced by run.py.",
            )
    if len(prefix) < 8 or int.from_bytes(prefix, "little") > MAX_HEADER_BYTES:
        raise Refused("not_safetensors", f"{path.name} has an invalid safetensors header.", _redo())
    try:
        return read_tensors(path, suggested_action=_redo())
    except WeightsUnreadable as exc:
        raise Refused(
            "not_safetensors",
            f"{path.name} is not a valid safetensors file ({exc}).",
            _redo(),
        ) from exc


def check_parquet_v2(path: Path) -> tuple[int, list[str]]:
    """Step 3 (``not_safetensors``) for ``eval``/``infer``: validate Parquet schema."""
    try:
        pf = pq.ParquetFile(path, pre_buffer=False)
        cols = list(pf.schema_arrow.names)
        num_rows = int(pf.metadata.num_rows)
    except Exception as exc:
        raise Refused(
            "not_safetensors",
            f"per_row.parquet is unreadable ({exc}).",
            _redo(),
        ) from exc
    if "row_key" not in cols:
        raise Refused(
            "not_safetensors",
            "per_row.parquet is missing the required 'row_key' column.",
            _redo(),
        )
    if num_rows <= 0:
        raise Refused("not_safetensors", "per_row.parquet has 0 rows.", _redo())
    return num_rows, cols


# ------------------------------------------------------------------ Step 4 & 5: result & config


def _read_json_v2(path: Path, model: type[BaseModel], reason: str) -> Any:
    if path.stat().st_size > MAX_JSON_V2:
        raise Refused(reason, f"{path.name} exceeds 256 KB.", _redo())
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise Refused(reason, f"{path.name} failed validation at {where}.", _redo()) from exc


def check_result_v2(path: Path, expected: ExpectedV2) -> ResultFileV2:
    """Step 4 (``unknown_bundle``): verify bundle ID, format 2, and not already imported."""
    result: ResultFileV2 = _read_json_v2(path, ResultFileV2, "unknown_bundle")
    if result.bundle_id != expected.bundle_id:
        raise Refused(
            "unknown_bundle",
            f"Result belongs to {result.bundle_id}, not {expected.bundle_id}.",
            f"Import it onto {result.bundle_id}, or pick this bundle's own result.",
        )
    if expected.already_imported:
        raise Refused(
            "unknown_bundle",
            f"{expected.bundle_id} is already imported.",
            "Open the imported result in Stratal; each remote run imports once.",
        )
    return result


_TARGET_GROUP_ALIASES = frozenset(
    {"self_attn", "cross_attn", "ffn", "attention", "mlp", "qkv", "projections"}
)


def check_config_v2(
    result: ResultFileV2, adapter_cfg_path: Path | None, expected: ExpectedV2
) -> AdapterConfigV2 | None:
    """Step 5 (``config_mismatch``): verify kind, family, and adapter config fields."""
    if result.kind != expected.kind or result.family != expected.family:
        raise Refused(
            "config_mismatch",
            f"Result says {result.kind}/{result.family}, "
            f"expected {expected.kind}/{expected.family}.",
            _redo(),
        )
    if not expected.is_adapter or adapter_cfg_path is None:
        return None
    acfg: AdapterConfigV2 = _read_json_v2(adapter_cfg_path, AdapterConfigV2, "config_mismatch")
    wrong: list[str] = []
    if expected.rank is not None and acfg.r != expected.rank:
        wrong.append(f"rank {acfg.r} (expected {expected.rank})")
    if expected.alpha is not None and acfg.lora_alpha != expected.alpha:
        wrong.append(f"alpha {acfg.lora_alpha} (expected {expected.alpha})")
    if expected.target_modules:
        uses_group_aliases = any(t in _TARGET_GROUP_ALIASES for t in expected.target_modules)
        if uses_group_aliases:
            if not acfg.target_modules:
                wrong.append("target_modules is empty")
        elif sorted(acfg.target_modules) != sorted(expected.target_modules):
            wrong.append(
                f"target_modules {sorted(acfg.target_modules)} "
                f"(expected {sorted(expected.target_modules)})"
            )
    if wrong:
        raise Refused(
            "config_mismatch",
            "adapter_config.json mismatch: " + "; ".join(wrong) + ".",
            _redo(),
        )
    return acfg


# ------------------------------------------------------------------ Step 6: 0-VRAM meta shape check


def expected_shapes_meta_v2(
    *,
    family: str,
    is_adapter: bool,
    config: dict[str, Any],
    model_meta: dict[str, Any],
    adapter_cfg: AdapterConfigV2 | None,
    base_dir: Path | None,
) -> dict[str, tuple[int, ...]] | None:
    """Reconstruct exact expected tensor shapes at 0 MiB VRAM via ``torch.device('meta')``."""
    import torch

    if family == "builder":
        from stratal.train.remote_runner import _build_builder_model

        manifest_stub = {"config": config, "model_meta": model_meta}
        with torch.device("meta"):
            model, _ = _build_builder_model(manifest_stub, None, device="meta")
            if is_adapter and adapter_cfg is not None:
                from peft import LoraConfig, get_peft_model
                from peft.utils import get_peft_model_state_dict

                peft_m = get_peft_model(
                    model,
                    LoraConfig(
                        r=adapter_cfg.r,
                        lora_alpha=adapter_cfg.lora_alpha,
                        target_modules=list(adapter_cfg.target_modules),
                    ),
                )
                return {k: tuple(v.shape) for k, v in get_peft_model_state_dict(peft_m).items()}
            return {k: tuple(v.shape) for k, v in model.state_dict().items()}

    if base_dir is not None and (base_dir / "config.json").is_file() and adapter_cfg is not None:
        from peft import LoraConfig, get_peft_model
        from peft.utils import get_peft_model_state_dict
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageClassification,
            AutoModelForSeq2SeqLM,
            AutoModelForSequenceClassification,
        )

        hf_cfg = AutoConfig.from_pretrained(base_dir, local_files_only=True)
        classes = list(model_meta.get("classes") or [])
        if family in ("encoder_adapter", "vision_adapter"):
            hf_cfg.num_labels = max(1, len(classes))
        with torch.device("meta"):
            if family == "encoder_adapter":
                base_m = AutoModelForSequenceClassification.from_config(hf_cfg)
            elif family == "vision_adapter":
                base_m = AutoModelForImageClassification.from_config(hf_cfg)
            elif family == "seq2seq_adapter":
                base_m = AutoModelForSeq2SeqLM.from_config(hf_cfg)
            else:
                base_m = AutoModelForCausalLM.from_config(hf_cfg)
            peft_m = get_peft_model(
                base_m,
                LoraConfig(
                    r=adapter_cfg.r,
                    lora_alpha=adapter_cfg.lora_alpha,
                    target_modules=list(adapter_cfg.target_modules),
                    modules_to_save=list(adapter_cfg.modules_to_save) or None,
                ),
            )
            return {k: tuple(v.shape) for k, v in get_peft_model_state_dict(peft_m).items()}
    return None


def check_shapes_v2(
    tensors: dict[str, Any],
    expected: dict[str, tuple[int, ...]] | None,
    *,
    is_adapter: bool,
    rank: int | None,
) -> None:
    """Step 6 (``shape_mismatch``): assert exact names & shapes against meta architecture."""
    if not tensors:
        raise Refused("shape_mismatch", "Weights file holds zero tensors.", _redo())
    if expected is not None:
        missing = sorted(set(expected) - set(tensors))
        extra = sorted(set(tensors) - set(expected))
        wrong = sorted(
            k for k in set(tensors) & set(expected) if tuple(tensors[k].shape) != expected[k]
        )
        if missing or extra or wrong:
            if wrong:
                k = wrong[0]
                detail = f"{k} has shape {list(tensors[k].shape)}, expected {list(expected[k])}"
            else:
                k = (missing or extra)[0]
                detail = f"{k} is {'missing' if missing else 'unexpected'}"
            raise Refused(
                "shape_mismatch",
                f"{detail} ({len(wrong)} wrong shape, {len(missing)} missing, "
                f"{len(extra)} unexpected out of {len(expected)} expected tensors).",
                _redo(),
            )
        return
    # Fallback when the remote base config is not pulled locally: verify adapter tensor structure.
    if is_adapter and rank is not None:
        lora_a = [k for k in tensors if "lora_A" in k]
        lora_b = [k for k in tensors if "lora_B" in k]
        if not lora_a or len(lora_a) != len(lora_b):
            raise Refused(
                "shape_mismatch",
                f"Expected paired lora_A/lora_B tensors (found {len(lora_a)} A, {len(lora_b)} B).",
                _redo(),
            )
        for k in lora_a:
            shape = tuple(tensors[k].shape)
            if len(shape) < 2 or shape[0] != rank:
                raise Refused(
                    "shape_mismatch",
                    f"{k} has shape {list(shape)}, expected rank {rank} on axis 0.",
                    _redo(),
                )


# ------------------------------------------------------------------ Step 7: bad_values


def check_values_v2(tensors: dict[str, Any]) -> list[str]:
    """Step 7 (``bad_values``): dtype in {fp32, fp16, bf16} and zero NaN/Inf."""
    import torch

    allowed = (torch.float32, torch.float16, torch.bfloat16)
    dtypes: set[str] = set()
    for name, tensor in tensors.items():
        if tensor.dtype not in allowed:
            raise Refused(
                "bad_values",
                f"{name} has unsupported dtype {tensor.dtype} (expected fp32, fp16, or bf16).",
                _redo(),
            )
        if not bool(torch.isfinite(tensor).all()):
            raise Refused(
                "bad_values",
                f"{name} contains NaN or Inf values (the remote run diverged).",
                "Export a new bundle with a lower learning rate and train again.",
            )
        dtypes.add(str(tensor.dtype).removeprefix("torch."))
    return sorted(dtypes)


__all__ = [
    "CHECKS",
    "AdapterConfigV2",
    "ExpectedV2",
    "Refused",
    "ResultFileV2",
    "check_config_v2",
    "check_files_v2",
    "check_folder_safe",
    "check_parquet_v2",
    "check_result_v2",
    "check_shapes_v2",
    "check_values_v2",
    "check_zip_v2",
    "expected_shapes_meta_v2",
    "extract_zip_v2",
    "read_weights_v2",
]
