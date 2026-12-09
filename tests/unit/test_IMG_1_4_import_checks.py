"""IMG-1.4 (ADR-0027 rule 12): an uploaded output.zip is refused by the first check it fails,
with that check's reason. The zip and JSON checks are here; the tensor checks
(``not_safetensors``, ``shape_mismatch``, ``bad_values``) and ``smoke_failed`` run in
``test_IMG_1_4_round_trip`` on the card."""

import json
import stat
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from stratal.bundles.checks import (
    Expected,
    Refused,
    check_config,
    check_files,
    check_result,
    check_zip,
    extract,
)

EXPECTED = Expected(
    bundle_id="rr_3c91d07a5e12",
    already_imported=False,
    rank=8,
    alpha=8,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    base_model="sd-1.5@451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
)
RESULT = {
    "bundle_id": "rr_3c91d07a5e12",
    "steps": 788,
    "history": [{"step": 0, "val_loss": 0.11, "base": True}],
    "base_val_loss": 0.11,
    "val_loss": 0.10,
    "gpu": "Tesla T4",
    "seconds": 4000.0,
    "versions": {"torch": "2.6.0"},
}
CONFIG = {
    "peft_type": "LORA",
    "r": 8,
    "lora_alpha": 8,
    "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
    "init_lora_weights": "gaussian",
    "base_model_name_or_path": "sd-1.5@451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
}


def _zip(path: Path, files: dict[str, bytes], method: int = zipfile.ZIP_STORED) -> Path:
    with zipfile.ZipFile(path, "w", method) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def _good(
    path: Path, result: dict[str, object] | None = None, config: dict[str, object] | None = None
) -> Path:
    return _zip(
        path,
        {
            "output/adapter_model.safetensors": b"x" * 100,
            "output/adapter_config.json": json.dumps(config or CONFIG).encode(),
            "output/result.json": json.dumps(result or RESULT).encode(),
        },
    )


def _reason(error: pytest.ExceptionInfo[Refused]) -> str:
    return error.value.reason


def test_IMG_1_4_unsafe_zip_is_refused(tmp_path: Path) -> None:
    (tmp_path / "not.zip").write_bytes(b"hello")
    with pytest.raises(Refused) as error:
        check_zip(tmp_path / "not.zip")
    assert _reason(error) == "unsafe_zip"
    for name in ("../evil.json", "/etc/passwd", "C:/x.json"):
        with pytest.raises(Refused) as error:
            check_zip(_zip(tmp_path / "p.zip", {name: b"x"}))
        assert _reason(error) == "unsafe_zip", name
    many = _zip(tmp_path / "many.zip", {f"f{i}.json": b"x" for i in range(17)})
    with pytest.raises(Refused, match="17 entries"):
        check_zip(many)
    bomb = _zip(tmp_path / "bomb.zip", {"result.json": b"0" * 200_000}, zipfile.ZIP_DEFLATED)
    with pytest.raises(Refused, match="100 times"):
        check_zip(bomb)
    link = tmp_path / "link.zip"
    with zipfile.ZipFile(link, "w") as archive:
        info = zipfile.ZipInfo("result.json")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "/etc/passwd")
    with pytest.raises(Refused, match="link or a device"):
        check_zip(link)
    assert len(check_zip(_good(tmp_path / "ok.zip"))) == 3


def test_IMG_1_4_unexpected_file_is_refused(tmp_path: Path) -> None:
    extra = _zip(
        tmp_path / "e.zip",
        {
            "adapter_model.safetensors": b"x",
            "adapter_config.json": b"{}",
            "result.json": b"{}",
            "run.py": b"x",
        },
    )
    with pytest.raises(Refused) as error:
        check_files(check_zip(extra))
    assert _reason(error) == "unexpected_file" and "run.py" in error.value.detail
    missing = _zip(tmp_path / "m.zip", {"adapter_model.safetensors": b"x", "result.json": b"{}"})
    with pytest.raises(Refused, match=r"no adapter_config.json"):
        check_files(check_zip(missing))
    twice = _zip(
        tmp_path / "t.zip",
        {
            "a/result.json": b"{}",
            "b/result.json": b"{}",
            "adapter_model.safetensors": b"x",
            "adapter_config.json": b"{}",
        },
    )
    with pytest.raises(Refused, match="twice"):
        check_files(check_zip(twice))


def _extracted(tmp_path: Path, **kwargs: dict[str, object]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = _good(tmp_path / "u.zip", **kwargs)  # type: ignore[arg-type]
    folder = tmp_path / "out"
    extract(path, check_files(check_zip(path)), folder)
    return folder


def test_IMG_1_4_unknown_bundle_is_refused(tmp_path: Path) -> None:
    folder = _extracted(tmp_path)
    assert check_result(folder, EXPECTED).steps == 788
    with pytest.raises(Refused) as error:
        check_result(folder, replace(EXPECTED, bundle_id="rr_000000000000"))
    assert _reason(error) == "unknown_bundle" and "belongs to rr_3c91d07a5e12" in error.value.detail
    with pytest.raises(Refused, match="already imported"):
        check_result(folder, replace(EXPECTED, already_imported=True))
    odd = _extracted(tmp_path / "x", result={**RESULT, "exec": "import os"})
    with pytest.raises(Refused) as error:
        check_result(odd, EXPECTED)
    assert _reason(error) == "unknown_bundle" and "exec" in error.value.detail


def test_IMG_1_4_config_mismatch_is_refused(tmp_path: Path) -> None:
    assert check_config(_extracted(tmp_path), EXPECTED).r == 8
    cases: list[tuple[dict[str, object], str]] = [
        ({"r": 16}, "rank 16"),
        ({"lora_alpha": 4}, "alpha 4"),
        ({"base_model_name_or_path": "sd-1.5@other"}, "base sd-1.5@other"),
    ]
    for change, word in cases:
        folder = _extracted(tmp_path / word.replace(" ", "_"), config={**CONFIG, **change})
        with pytest.raises(Refused) as error:
            check_config(folder, EXPECTED)
        assert _reason(error) == "config_mismatch" and word in error.value.detail
