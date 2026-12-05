# pyright: basic, reportMissingImports=false
# The tensor checks use PyTorch, installed only in the worker images.
"""An uploaded ``output.zip``'s checks, in ADR-0027 rule 12's order (IMG-1.4). The first that
fails refuses the import with ``bundle_invalid``, its ``reason``, and a suggested action.

``unsafe_zip``, ``unexpected_file``, ``unknown_bundle`` and ``config_mismatch`` read only the
zip and two small JSON files; ``not_safetensors``, ``shape_mismatch`` and ``bad_values`` read
the tensors; ``smoke_failed`` (an image) is the import stage's. Nothing in the upload is
executed or used as a path: entries are read by name into a folder this code chooses.
"""

import stat
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

CHECKS = (
    "unsafe_zip",
    "unexpected_file",
    "not_safetensors",
    "unknown_bundle",
    "config_mismatch",
    "shape_mismatch",
    "bad_values",
    "smoke_failed",
)
EXPECTED = ("adapter_model.safetensors", "adapter_config.json", "result.json")
MAX_ENTRIES = 16
MAX_ENTRY = 150 * 2**20
MAX_TOTAL = 200 * 2**20
MAX_RATIO = 100
MAX_JSON = 64 * 1024
UPLOAD_LIMIT = 200 * 2**20


class Refused(Exception):
    """One check failed: the import is refused."""

    def __init__(self, reason: str, detail: str, action: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail
        self.action = action


class ResultFile(BaseModel):
    """``result.json`` as ``run.py`` writes it; unknown keys refuse it."""

    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    steps: int
    history: list[dict[str, Any]]
    base_val_loss: float
    val_loss: float
    gpu: str
    seconds: float
    versions: dict[str, str]


class AdapterConfigFile(BaseModel):
    """``adapter_config.json`` as ``run.py`` writes it; unknown keys refuse it."""

    model_config = ConfigDict(extra="forbid")

    peft_type: Literal["LORA"]
    r: int
    lora_alpha: int
    target_modules: list[str]
    init_lora_weights: str | bool
    base_model_name_or_path: str


@dataclass(frozen=True)
class Expected:
    """What this remote run's adapter must be: from its row, not from the upload."""

    bundle_id: str
    already_imported: bool
    rank: int
    alpha: int
    target_modules: Sequence[str]
    base_model: str


def check_zip(path: Path) -> list[zipfile.ZipInfo]:
    """``unsafe_zip``: no absolute or ``..`` path, link or device; at most 16 entries; no entry
    over 150 MB uncompressed, all under 200 MB; no compression ratio over 100."""
    try:
        with zipfile.ZipFile(path) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
    except (zipfile.BadZipFile, OSError) as exc:
        raise Refused("unsafe_zip", f"The upload is not a zip file ({exc}).", _redo()) from exc
    if len(infos) > MAX_ENTRIES:
        raise Refused("unsafe_zip", f"The zip has {len(infos)} entries; at most 16.", _redo())
    total = 0
    for info in infos:
        name = info.filename
        parts = PurePosixPath(name.replace("\\", "/")).parts
        mode = info.external_attr >> 16
        if name.startswith(("/", "\\")) or ".." in parts or (len(name) > 1 and name[1] == ":"):
            raise Refused("unsafe_zip", f"The entry {name!r} has an unsafe path.", _redo())
        if stat.S_ISLNK(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or stat.S_ISFIFO(mode):
            raise Refused("unsafe_zip", f"The entry {name!r} is a link or a device.", _redo())
        if info.file_size > MAX_ENTRY:
            raise Refused("unsafe_zip", f"{name} is over 150 MB uncompressed.", _redo())
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            raise Refused("unsafe_zip", f"{name} compresses over 100 times: refused.", _redo())
        total += info.file_size
    if total > MAX_TOTAL:
        raise Refused("unsafe_zip", "The zip's files are over 200 MB in all.", _redo())
    return infos


def check_files(infos: Sequence[zipfile.ZipInfo]) -> dict[str, zipfile.ZipInfo]:
    """``unexpected_file``: exactly the three files ``run.py`` writes, any folder prefix
    ignored, each once."""
    found: dict[str, zipfile.ZipInfo] = {}
    for info in infos:
        base = PurePosixPath(info.filename.replace("\\", "/")).name
        if base not in EXPECTED:
            raise Refused(
                "unexpected_file",
                f"{info.filename} is not one of {', '.join(EXPECTED)}.",
                "Upload the output.zip that run.py wrote, unchanged.",
            )
        if base in found:
            raise Refused("unexpected_file", f"{base} is in the zip twice.", _redo())
        found[base] = info
    missing = [n for n in EXPECTED if n not in found]
    if missing:
        raise Refused("unexpected_file", f"The zip has no {', '.join(missing)}.", _redo())
    return found


def extract(path: Path, found: dict[str, zipfile.ZipInfo], folder: Path) -> None:
    """The three files, by their base names, into ``folder``; nothing else is written."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for name, info in found.items():
            with archive.open(info) as source, (folder / name).open("wb") as target:
                remaining = MAX_ENTRY + 1
                while block := source.read(1 << 20):
                    remaining -= len(block)
                    if remaining < 0:
                        raise Refused("unsafe_zip", f"{name} is larger than it says.", _redo())
                    target.write(block)


def read_weights(path: Path) -> dict[str, Any]:
    """``not_safetensors``: the weights through the safetensors-only reader (NFR-8)."""
    from stratal.core.errors import WeightsUnreadable
    from stratal.train.weights import read_tensors

    try:
        return read_tensors(path, suggested_action="Upload the output.zip that run.py wrote.")
    except WeightsUnreadable as exc:
        raise Refused(
            "not_safetensors",
            "adapter_model.safetensors is not a valid safetensors file.",
            "Upload the output.zip that run.py wrote, unchanged.",
        ) from exc


def _json(path: Path, model: type[BaseModel], reason: str) -> Any:
    if path.stat().st_size > MAX_JSON:
        raise Refused(reason, f"{path.name} is over 64 KB.", _redo())
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise Refused(
            reason, f"{path.name} is not as run.py writes it ({where}).", _redo()
        ) from exc


def check_result(folder: Path, expected: Expected) -> ResultFile:
    """``unknown_bundle``: ``result.json`` names this remote run, not yet imported."""
    result = _json(folder / "result.json", ResultFile, "unknown_bundle")
    if result.bundle_id != expected.bundle_id:
        raise Refused(
            "unknown_bundle",
            f"That output.zip belongs to {result.bundle_id}, not {expected.bundle_id}.",
            f"Upload it on {result.bundle_id}, or this bundle's own result.",
        )
    if expected.already_imported:
        raise Refused(
            "unknown_bundle",
            f"{expected.bundle_id} is already imported.",
            "Open its version on Models; a run's result is imported once.",
        )
    return result


def check_config(folder: Path, expected: Expected) -> AdapterConfigFile:
    """``config_mismatch``: rank, alpha, target modules and base as the bundle set them."""
    config = _json(folder / "adapter_config.json", AdapterConfigFile, "config_mismatch")
    wrong = [
        f"{name} {got} (expected {want})"
        for name, got, want in (
            ("rank", config.r, expected.rank),
            ("alpha", config.lora_alpha, expected.alpha),
            ("target modules", config.target_modules, list(expected.target_modules)),
            ("base", config.base_model_name_or_path, expected.base_model),
        )
        if got != want
    ]
    if wrong:
        raise Refused(
            "config_mismatch",
            "adapter_config.json says " + "; ".join(wrong) + ".",
            "Upload the output.zip that this bundle's run.py wrote, unchanged.",
        )
    return config


def expected_shapes(
    unet_dir: Path, rank: int, targets: Sequence[str]
) -> dict[str, tuple[int, ...]]:
    """The LoRA tensors a run of this rank on this base's UNet has: built from the base's own
    UNet config without weights (meta tensors), never from the upload."""
    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    config = UNet2DConditionModel.load_config(unet_dir)
    with torch.device("meta"):
        unet = UNet2DConditionModel.from_config(config)
        unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=list(targets)))
    return {k: tuple(v.shape) for k, v in get_peft_model_state_dict(unet).items()}


def check_shapes(tensors: dict[str, Any], expected: dict[str, tuple[int, ...]]) -> None:
    """``shape_mismatch``: exactly the expected names, each with its shape."""
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    wrong = sorted(
        k for k in set(tensors) & set(expected) if tuple(tensors[k].shape) != expected[k]
    )
    if missing or extra or wrong:
        if wrong:
            first = wrong[0]
            got = list(tensors[first].shape)
            detail = f"{first} is {got}, expected {list(expected[first])}"
        else:
            detail = f"{(missing or extra)[0]} is {'missing' if missing else 'unexpected'}"
        raise Refused(
            "shape_mismatch",
            f"{detail}. Against a LoRA of this rank on SD 1.5's UNet ({len(expected)} tensors): "
            f"{len(wrong)} have another shape, {len(missing)} are missing, {len(extra)} are not "
            "expected.",
            "Upload the output.zip that this bundle's run.py wrote, unchanged.",
        )


def check_values(tensors: dict[str, Any]) -> None:
    """``bad_values``: fp32 or fp16, and every value finite."""
    import torch

    for name, tensor in tensors.items():
        if tensor.dtype not in (torch.float32, torch.float16):
            raise Refused("bad_values", f"{name} is {tensor.dtype}, not fp32 or fp16.", _redo())
        if not bool(torch.isfinite(tensor).all()):
            raise Refused(
                "bad_values",
                f"{name} holds NaN or Inf: the run diverged.",
                "Export a new bundle with a lower learning rate and train again.",
            )


def _redo() -> str:
    return "Upload the output.zip that run.py wrote, unchanged; or run the bundle again."
