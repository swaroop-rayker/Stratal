"""Unit tests for format-2 bundles, allow-list, Colab notebook v2, and 8-step checks
(RUN-1.14, REG-1.8, ADR-0035)."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import os
import struct
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stratal.bundles.allow import outside_allow_list, scan_zip
from stratal.bundles.checks import Refused
from stratal.bundles.checks_v2 import (
    ExpectedV2,
    check_config_v2,
    check_files_v2,
    check_folder_safe,
    check_parquet_v2,
    check_result_v2,
    check_zip_v2,
)
from stratal.bundles.notebook import make_notebook_v2, notebook_problems, render


def _fake_safetensors_bytes(dtype: str = "F32") -> bytes:
    header = json.dumps(
        {"weight": {"dtype": dtype, "shape": [2, 2], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + (b"\x00" * 16)


def test_RUN_1_14_allow_list_v2_and_leak_scan(tmp_path: Path) -> None:
    good = [
        "manifest.json",
        "run.py",
        "README.md",
        "ATTRIBUTION.txt",
        "requirements.txt",
        "stratal_remote/packs.py",
        "stratal_remote/remote_runner.py",
        "stratal/build/compile_v2.py",
        "data/rows.parquet",
        "data/files/1.png",
        "weights/adapter_model.safetensors",
        "weights/adapter_config.json",
    ]
    assert outside_allow_list(good, format_version=2) == []
    bad = outside_allow_list(
        ["weights/model.pkl", ".env", "stratal/db/models.py"], format_version=2
    )
    assert [p.path for p in bad] == ["weights/model.pkl", ".env"]

    # Valid format-2 zip with declared inline safetensors passes scan_zip.
    z_ok = tmp_path / "ok.zip"
    manifest = {
        "bundle_id": "rr_112233445566",
        "format": 2,
        "kind": "train",
        "family": "builder",
        "inline_weights": {"files": ["weights/model.safetensors"]},
    }
    with zipfile.ZipFile(z_ok, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("run.py", "print('hello')\n")
        zf.writestr("weights/model.safetensors", _fake_safetensors_bytes("F32"))
    assert scan_zip(z_ok) == []

    # Undeclared weights or leaked host path fails scan_zip.
    z_bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z_bad, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"bundle_id": "rr_112233445566", "format": 2}))
        zf.writestr("README.md", "Secret path: D:\\Stratal\\data\\secret\n")
        zf.writestr("weights/model.safetensors", _fake_safetensors_bytes("F32"))
    problems = scan_zip(z_bad)
    assert any("D:\\" in p.why for p in problems)
    assert any("inline_weights" in p.why for p in problems)


def test_RUN_1_14_colab_notebook_v2_contains_pack_verification_and_passes_leak_scan() -> None:
    nb = make_notebook_v2(
        bundle_id="rr_abcdef012345",
        sha256="a" * 64,
        kind="train",
        family="qlora",
        target_profile="t4_16gb",
        dataset="dolly-small",
        packs=[{"pack_id": "pk_1234567890ab", "kind": "data", "sha256": "b" * 64}],
        drop_folder=".\\imports",
        remote_folder=".\\remote",
        base_display="Qwen 3 4B",
        base_licence="Apache-2.0",
    )
    text = render(nb)
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    assert "rr_abcdef012345" in text
    assert "pk_1234567890ab" in text
    assert "torchao" in text
    assert "--resume" in text
    assert "StratalRemote" in text
    assert notebook_problems(text, ["/data"]) == []

    nb_eval = make_notebook_v2(
        bundle_id="rr_abcdef012346",
        sha256="c" * 64,
        kind="eval",
        family="encoder_adapter",
        target_profile="l4_24gb",
        dataset="reviews",
        packs=[],
        drop_folder=".\\imports",
        remote_folder=".\\remote",
    )
    assert nb_eval["metadata"]["colab"]["gpuType"] == "L4"
    assert "--resume" not in render(nb_eval)


def test_REG_1_8_checks_v2_zip_and_folder_safety(tmp_path: Path) -> None:
    # 1. Path traversal inside zip refused
    bad_zip = tmp_path / "trav.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "oops")
    with pytest.raises(Refused) as exc_trav:
        check_zip_v2(bad_zip, kind="train")
    assert exc_trav.value.reason == "unsafe_zip"

    # 2. Forbidden pickle / code files refused
    with pytest.raises(Refused) as exc_pkl:
        check_files_v2(["model.pkl", "result.json"], kind="train", is_adapter=False)
    assert exc_pkl.value.reason == "unexpected_file"

    with pytest.raises(Refused) as exc_py:
        check_files_v2(["per_row.parquet", "result.json", "evil.py"], kind="eval", is_adapter=False)
    assert exc_py.value.reason == "unexpected_file"

    # 3. Folder safety: bad name & symlink refused
    remote_root = tmp_path / "remote"
    remote_root.mkdir()
    with pytest.raises(Refused) as exc_name:
        check_folder_safe(remote_root, "../outside")
    assert exc_name.value.reason == "unsafe_zip"

    folder = remote_root / "rr_1234567890ab"
    folder.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    try:
        os.symlink(secret, folder / "result.json")
        with pytest.raises(Refused) as exc_sym:
            check_folder_safe(remote_root, "rr_1234567890ab")
        assert exc_sym.value.reason == "unsafe_zip"
    except OSError:
        # Windows without symlink privileges; clean regular folder test still runs below.
        pass

    # 4. Result & config checks
    work = tmp_path / "work"
    work.mkdir()
    res_p = work / "result.json"
    res_p.write_text(
        json.dumps(
            {
                "bundle_id": "rr_1234567890ab",
                "format": 2,
                "kind": "train",
                "family": "encoder_adapter",
                "gpu": "Tesla T4",
                "precision": "fp16",
                "seconds": 12.3,
                "versions": {"torch": "2.6.0"},
                "steps": 10,
                "val_loss": 0.4,
            }
        ),
        encoding="utf-8",
    )
    acfg_p = work / "adapter_config.json"
    acfg_p.write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 8,
                "lora_alpha": 16,
                "target_modules": ["q_lin", "v_lin"],
                "base_model_name_or_path": "distilbert-base-uncased@rev",
            }
        ),
        encoding="utf-8",
    )
    exp = ExpectedV2(
        bundle_id="rr_1234567890ab",
        kind="train",
        family="encoder_adapter",
        already_imported=False,
        is_adapter=True,
        base_model="distilbert-base-uncased@rev",
        rank=8,
        alpha=16,
        target_modules=("q_lin", "v_lin"),
    )
    parsed = check_result_v2(res_p, exp)
    assert check_config_v2(parsed, acfg_p, exp) is not None

    wrong_rank = ExpectedV2(
        bundle_id="rr_1234567890ab",
        kind="train",
        family="encoder_adapter",
        already_imported=False,
        is_adapter=True,
        base_model="distilbert-base-uncased@rev",
        rank=16,
        alpha=32,
        target_modules=("q_lin", "v_lin"),
    )
    with pytest.raises(Refused) as exc_cfg:
        check_config_v2(parsed, acfg_p, wrong_rank)
    assert exc_cfg.value.reason == "config_mismatch"

    # 5. Parquet schema check requires row_key
    bad_pq = work / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([{"prediction": "cat"}]), bad_pq)
    with pytest.raises(Refused) as exc_pq:
        check_parquet_v2(bad_pq)
    assert exc_pq.value.reason == "not_safetensors"


def test_E046_builder_standalone_bundle_imports_without_installed_stratal(
    tmp_path: Path,
) -> None:
    """Every module imported by builder GraphSpec v1/v2 resolves inside the bundle itself
    with zero dependency on an installed ``stratal`` package (Colab/Kaggle guard, E-046)."""
    import subprocess
    import sys

    from stratal.bundles.allow import outside_allow_list
    from stratal.bundles.export_v2_stage import (
        _copy_standalone_code,  # pyright: ignore[reportPrivateUsage]
    )
    from stratal.train.remote_runner import (
        _parse_token_ids,  # pyright: ignore[reportPrivateUsage]
    )

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _copy_standalone_code(bundle, "builder")

    rel_paths = [p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()]
    assert outside_allow_list(rel_paths, format_version=2) == []

    # Because bundle/stratal/__init__.py sits first on sys.path, any missing transitive
    # stratal.* module raises ModuleNotFoundError instead of silently falling back.
    probe = (
        "import sys; from pathlib import Path; "
        "b = Path.cwd().resolve(); sys.path.insert(0, str(b)); "
        "import stratal.build.spec, stratal.build.spec_v2, stratal.build.shapes, "
        "stratal.build.fixes, stratal.data.dataset_types, stratal.storage.manifest, "
        "stratal_remote.remote_runner, stratal_remote.packs, stratal_remote.adapter_core; "
        "mods = [m for k, m in sys.modules.items() "
        "if k.startswith('stratal.') and getattr(m, '__file__', None)]; "
        "bad = [m.__file__ for m in mods if not Path(m.__file__).resolve().is_relative_to(b)]; "
        "assert not bad, f'leaked outside bundle: {bad}'; "
        "print('OK', len(mods))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=bundle,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout

    assert _parse_token_ids("2 132 57 3", seq_len=6, vocab=100) == [2, 99, 57, 3, 0, 0]
    assert _parse_token_ids("[4, 5, 6, 7]", seq_len=3, vocab=50) == [4, 5, 6]


def test_E047_adapter_import_allows_model_json_and_resolved_group_targets(
    tmp_path: Path,
) -> None:
    """Adapter train outputs include optional ``model.json`` and resolve semantic target
    group names (e.g. ``self_attn``, ``cross_attn``) to PEFT leaf linear names (E-047)."""
    mapped = check_files_v2(
        ["adapter_model.safetensors", "adapter_config.json", "model.json", "result.json"],
        kind="train",
        is_adapter=True,
    )
    assert set(mapped) == {
        "adapter_model.safetensors",
        "adapter_config.json",
        "model.json",
        "result.json",
    }

    res_p = tmp_path / "result.json"
    res_p.write_text(
        json.dumps(
            {
                "bundle_id": "rr_90d16cdd7bcb",
                "format": 2,
                "kind": "train",
                "family": "seq2seq_adapter",
                "gpu": "Tesla T4",
                "precision": "fp16",
                "seconds": 42.0,
                "versions": {"torch": "2.6.0"},
                "steps": 100,
                "val_loss": 1.2,
            }
        ),
        encoding="utf-8",
    )
    acfg_p = tmp_path / "adapter_config.json"
    acfg_p.write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 16,
                "lora_alpha": 16,
                "target_modules": ["k_proj", "out_proj", "q_proj", "v_proj"],
                "base_model_name_or_path": "opus-mt-en-hi@abc",
            }
        ),
        encoding="utf-8",
    )
    exp = ExpectedV2(
        bundle_id="rr_90d16cdd7bcb",
        kind="train",
        family="seq2seq_adapter",
        already_imported=False,
        is_adapter=True,
        base_model="opus-mt-en-hi@abc",
        rank=16,
        alpha=16,
        target_modules=("self_attn", "cross_attn"),
    )
    parsed = check_result_v2(res_p, exp)
    checked = check_config_v2(parsed, acfg_p, exp)
    assert checked is not None and checked.r == 16
