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
)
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
    """Rule 7 over a built bundle: every entry on the allow-list, no weights of any kind, no
    host path or setting in any text file, no metadata in any JPEG."""
    from PIL import Image

    extras = list(extra)
    problems: list[Problem] = []
    with zipfile.ZipFile(zip_path) as bundle:
        names = [i.filename for i in bundle.infolist() if not i.is_dir()]
        problems += outside_allow_list(names)
        for name in names:
            suffix = PurePosixPath(name).suffix.lower()
            if suffix in WEIGHT_SUFFIXES:
                problems.append(Problem(name, "a weights file"))
            elif suffix in TEXT_SUFFIXES:
                text = bundle.read(name).decode("utf-8", errors="replace")
                problems += scan_text(name, text, extras)
            elif suffix == ".jpg":
                with bundle.open(name) as handle, Image.open(handle) as image:
                    if image.info.get("exif") or image.getexif():
                        problems.append(Problem(name, "carries EXIF metadata"))
    return problems
