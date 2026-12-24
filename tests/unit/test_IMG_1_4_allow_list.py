"""IMG-1.4 (ADR-0027 rules 2 and 7): a bundle holds exactly the allow-listed paths, and the scan
fails one holding weights, a host path, a setting or image metadata."""

import io
import zipfile
from collections.abc import Mapping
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


def _bundle_with(tmp_path: Path, files: dict[str, bytes]) -> Path:
    path = tmp_path / "b.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def _safetensors(header: Mapping[str, object]) -> bytes:
    import json
    import struct

    body = json.dumps(header).encode()
    return struct.pack("<Q", len(body)) + body + b"\0" * 64


LORA = {
    "unet.down.0.to_q.lora_A.weight": {"dtype": "F32", "shape": [4, 8], "data_offsets": [0, 128]}
}
NAMED = b'{"parent": {"version_id": "mv_aaaaaaaaaaaa", "file": "parent/adapter_model.safetensors"}}'


def test_IMG_1_4_B_a_bundle_may_hold_the_adapter_it_continues(tmp_path: Path) -> None:
    """ADR-0027 Addendum B: that one file, named by the manifest, LoRA tensors only."""
    ok = _bundle_with(
        tmp_path, {"manifest.json": NAMED, "parent/adapter_model.safetensors": _safetensors(LORA)}
    )
    assert scan_zip(ok) == []


def test_IMG_1_4_B_any_other_weights_stay_refused(tmp_path: Path) -> None:
    def problems(files: dict[str, bytes]) -> list[str]:
        return [p.why for p in scan_zip(_bundle_with(tmp_path, files))]

    adapter = _safetensors(LORA)
    assert "a weights file the manifest does not name" in problems(
        {"manifest.json": b"{}", "parent/adapter_model.safetensors": adapter}
    )
    assert "a weights file" in problems(
        {"manifest.json": NAMED, "parent/other.safetensors": adapter}
    )
    unet = {"conv_in.weight": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}
    assert any(
        "not a LoRA weight" in why
        for why in problems(
            {"manifest.json": NAMED, "parent/adapter_model.safetensors": _safetensors(unet)}
        )
    )
    assert "not a safetensors file" in problems(
        {"manifest.json": NAMED, "parent/adapter_model.safetensors": b"\x80\x04pickle"}
    )
