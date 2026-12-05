"""IMG-1.4 (ADR-0027 rules 2 and 7): a bundle holds exactly the allow-listed paths, and the scan
fails one holding weights, a host path, a setting or image metadata."""

import io
import zipfile
from pathlib import Path

from PIL import Image

from stratal.bundles.allow import outside_allow_list, scan_text, scan_zip

GOOD = [
    "manifest.json",
    "images/1.jpg",
    "images/7893.jpg",
    "validation/64.jpg",
    "captions.jsonl",
    "ATTRIBUTION.txt",
    "requirements.txt",
    "run.py",
    "stratal_lora/__init__.py",
    "stratal_lora/lora_train.py",
    "README.md",
]


def test_IMG_1_4_the_allow_list_names_every_bundle_file_and_nothing_else() -> None:
    assert outside_allow_list(GOOD) == []
    bad = [
        "images/0.jpg",
        "images/a.jpg",
        "images/1.png",
        "../run.py",
        "/etc/passwd",
        "stratal_lora/x/y.py",
        "model.safetensors",
        ".env",
        "manifest.json.bak",
    ]
    assert [p.path for p in outside_allow_list(bad)] == bad


def test_IMG_1_4_text_with_a_host_path_or_a_setting_is_found() -> None:
    assert scan_text("README.md", "Upload output.zip on Models.") == []
    for leak in ("D:\\Stratal\\x", "/data/models", "postgresql://u@h/db", "STRATAL_DATA_DIR=x"):
        assert scan_text("x.txt", f"see {leak}"), leak
    assert scan_text("x.txt", "/tmp/abc/run", extra=["/tmp/abc"])


def _zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return path


def _jpeg(exif: bool) -> bytes:
    image = Image.new("RGB", (8, 8), "red")
    out = io.BytesIO()
    if exif:
        data = Image.Exif()
        data[0x010F] = "Camera"
        image.save(out, format="JPEG", exif=data.tobytes())
    else:
        image.save(out, format="JPEG")
    return out.getvalue()


def test_IMG_1_4_the_scan_fails_weights_leaks_and_metadata(tmp_path: Path) -> None:
    clean = _zip(tmp_path / "a.zip", {"images/1.jpg": _jpeg(False), "run.py": b"print(1)\n"})
    assert scan_zip(clean) == []
    dirty = _zip(
        tmp_path / "b.zip",
        {
            "images/1.jpg": _jpeg(True),
            "run.py": b"open('/data/models/x')\n",
            "stratal_lora/w.safetensors": b"x",
        },
    )
    found = {(p.path, p.why.split(" ")[0]) for p in scan_zip(dirty)}
    assert ("images/1.jpg", "carries") in found
    assert ("run.py", "contains") in found
    assert ("stratal_lora/w.safetensors", "a") in found
    assert ("stratal_lora/w.safetensors", "not") in found
