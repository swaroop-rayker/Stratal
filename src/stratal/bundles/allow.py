"""What a bundle may hold, and the scan that fails an export holding anything else
(IMG-1.4, ADR-0027 rules 2 and 7).

The allow-list is exact: a path not matched here fails the export, so a bundle can only
grow by changing this file (and its test).
"""

import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast

ALLOWED = (
    re.compile(r"manifest\.json"),
    re.compile(r"images/[1-9][0-9]*\.jpg"),
    re.compile(r"validation/[1-9][0-9]*\.jpg"),
    re.compile(r"captions\.jsonl"),
    re.compile(r"ATTRIBUTION\.txt"),
    re.compile(r"requirements\.txt"),
    re.compile(r"run\.py"),
    re.compile(r"stratal_lora/[a-z_]+\.py"),
    re.compile(r"README\.md"),
    re.compile(r"parent/adapter_model\.safetensors"),
)
PARENT_ADAPTER = "parent/adapter_model.safetensors"
"""ADR-0027 Addendum B: the one weights file a bundle may hold, the LoRA it continues."""
PARENT_MAX_BYTES = 256 * 2**20
"""A rank-64 LoRA on every target group of SD 1.5's UNet is about 220 MB in fp32."""
PARENT_DTYPES = {"F32", "F16", "BF16"}
WEIGHT_SUFFIXES = {
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf", ".pkl", ".pickle",
    ".npz", ".npy", ".h5", ".msgpack", ".joblib", ".skops",
}  # fmt: skip
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".py"}
FORBIDDEN_TEXT = (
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
"""Host paths, connection strings, settings and certificates (rule 7)."""


@dataclass(frozen=True)
class Problem:
    path: str
    why: str


def outside_allow_list(paths: Iterable[str]) -> list[Problem]:
    """Paths the allow-list does not name (rule 2)."""
    return [
        Problem(p, "not on the bundle's allow-list")
        for p in paths
        if not any(rule.fullmatch(p) for rule in ALLOWED)
    ]


def scan_text(path: str, text: str, extra: Iterable[str] = ()) -> list[Problem]:
    """Forbidden strings in one text file; ``extra`` adds this machine's own paths."""
    found = [s for s in (*FORBIDDEN_TEXT, *extra) if s and s in text]
    return [Problem(path, f"contains {s!r}") for s in found]


def scan_zip(zip_path: Path, extra: Iterable[str] = ()) -> list[Problem]:
    """Rule 7 over a built bundle: every entry on the allow-list, no weights of any kind but
    the continued adapter of Addendum B, no host path or setting in any text file, no
    metadata in any JPEG."""
    from PIL import Image

    extras = list(extra)
    problems: list[Problem] = []
    with zipfile.ZipFile(zip_path) as bundle:
        names = [i.filename for i in bundle.infolist() if not i.is_dir()]
        problems += outside_allow_list(names)
        for name in names:
            suffix = PurePosixPath(name).suffix.lower()
            if name == PARENT_ADAPTER:  # Addendum B: allowed, and only as the manifest says
                problems += _parent_problems(bundle, name)
            elif suffix in WEIGHT_SUFFIXES:
                problems.append(Problem(name, "a weights file"))
            elif suffix in TEXT_SUFFIXES:
                text = bundle.read(name).decode("utf-8", errors="replace")
                problems += scan_text(name, text, extras)
            elif suffix == ".jpg":
                with bundle.open(name) as handle, Image.open(handle) as image:
                    if image.info.get("exif") or image.getexif():
                        problems.append(Problem(name, "carries EXIF metadata"))
    return problems


def _parent_problems(bundle: zipfile.ZipFile, name: str) -> list[Problem]:
    """ADR-0027 Addendum B: the continued adapter is accepted only when the manifest names
    it, it is under the size cap, and its safetensors header holds LoRA tensors and nothing
    else, in a float type. Only the header is read."""
    import json
    import struct

    info = bundle.getinfo(name)
    if info.file_size > PARENT_MAX_BYTES:
        return [Problem(name, f"{info.file_size:,} bytes, over the parent adapter's cap")]
    try:
        manifest = json.loads(bundle.read("manifest.json"))
    except (KeyError, ValueError):
        return [Problem(name, "a weights file the manifest does not name")]
    parent: Any = (
        cast(dict[str, Any], manifest).get("parent") if isinstance(manifest, dict) else None
    )
    if not isinstance(parent, dict) or cast(dict[str, Any], parent).get("file") != name:
        return [Problem(name, "a weights file the manifest does not name")]
    with bundle.open(name) as handle:
        head = handle.read(8)
        size = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
        if not 0 < size <= min(info.file_size - 8, 16 * 2**20):
            return [Problem(name, "not a safetensors file")]
        try:
            header = json.loads(handle.read(size))
        except ValueError:
            return [Problem(name, "not a safetensors file")]
    if not isinstance(header, dict):
        return [Problem(name, "not a safetensors file")]
    tensors: dict[str, Any] = {
        str(k): v for k, v in cast(dict[Any, Any], header).items() if k != "__metadata__"
    }
    if not tensors:
        return [Problem(name, "holds no tensors")]
    for key, value in tensors.items():
        if "lora_" not in key:
            return [Problem(name, f"holds {key!r}, not a LoRA weight")]
        if not isinstance(value, dict) or cast(dict[str, Any], value).get("dtype") not in (
            PARENT_DTYPES
        ):
            return [Problem(name, f"holds {key!r} in a type a LoRA does not use")]
    return []
