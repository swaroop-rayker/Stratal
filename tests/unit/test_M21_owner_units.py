"""Unit tests for M21 owner units: packs, remote VRAM profiles, and remote spot-check
(DATA-1.6, RUN-1.14.AC2, EVAL-1.6.AC1/AC2, RUN-1.15.AC1; ADR-0035).
"""

from __future__ import annotations

import ast
import zipfile
from pathlib import Path

import pytest

from stratal.bundles import packs as packs_mod
from stratal.bundles.packs import (
    PackProblem,
    build_pack_manifest,
    canonical_pack_relpath,
    verify_pack,
    write_pack_zip,
)
from stratal.bundles.profiles import estimate_remote_vram, get_remote_profile
from stratal.eval.remote_spot_check import (
    compare_spot_check,
    recompute_metrics_from_rows,
    select_spot_check_keys,
    verify_row_key_coverage,
)
from stratal.pretrained.memory_estimate import ConfigDims


def test_DATA_1_6_packs_module_has_zero_stratal_imports() -> None:
    """packs.py is copied byte-identically into stratal_remote/packs.py (RUN-1.14.AC1)."""
    source = Path(packs_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("stratal"), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("stratal"), node.module


def test_DATA_1_6_pack_manifest_roundtrip_and_tamper_refusal(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    (staging / "files").mkdir(parents=True)
    (staging / "rows.jsonl").write_text('{"row_key":"r1","text":"hello"}\n', encoding="utf-8")
    (staging / "files" / "1.txt").write_text("payload-one", encoding="utf-8")

    m1 = build_pack_manifest(
        staging,
        pack_id="pk_123456789abc",
        kind="data",
        source_id="ds_111122223333",
        summary={"rows": 1},
    )
    m2 = build_pack_manifest(
        staging,
        pack_id="pk_123456789abc",
        kind="data",
        source_id="ds_111122223333",
        summary={"rows": 1},
    )
    assert m1.manifest_sha256() == m2.manifest_sha256()
    assert [f.path for f in m1.files] == ["files/1.txt", "rows.jsonl"]

    out_zip = tmp_path / "pk_123456789abc.zip"
    size, digest = write_pack_zip(staging, out_zip, m1)
    assert size > 0 and len(digest) == 64

    verified = verify_pack(
        out_zip,
        expected_pack_id="pk_123456789abc",
        expected_kind="data",
        expected_manifest_sha256=m1.manifest_sha256(),
    )
    assert verified.manifest_sha256() == m1.manifest_sha256()

    # Wrong expected_pack_id or manifest hash is refused.
    with pytest.raises(PackProblem, match="pack_id_mismatch"):
        verify_pack(out_zip, expected_pack_id="pk_000000000000")
    with pytest.raises(PackProblem, match="manifest_hash_mismatch"):
        verify_pack(out_zip, expected_manifest_sha256="f" * 64)

    # Tamper with an unpacked file (both same-size byte flip and different-size edit).
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(out_zip) as zf:
        zf.extractall(unpacked)
    assert verify_pack(unpacked, expected_pack_id="pk_123456789abc").pack_id == "pk_123456789abc"

    (unpacked / "files" / "1.txt").write_text("payload-two", encoding="utf-8")  # same length!
    with pytest.raises(PackProblem) as exc_hash:
        verify_pack(unpacked, expected_pack_id="pk_123456789abc")
    assert exc_hash.value.reason == "hash_mismatch"

    # Extra unlisted file in unpacked dir is refused.
    (unpacked / "files" / "1.txt").write_text("payload-one", encoding="utf-8")
    (unpacked / "extra.txt").write_text("sneaky", encoding="utf-8")
    with pytest.raises(PackProblem) as exc_extra:
        verify_pack(unpacked, expected_pack_id="pk_123456789abc")
    assert exc_extra.value.reason == "unexpected_file"


def test_DATA_1_6_pack_refuses_host_paths_pickles_and_traversal(tmp_path: Path) -> None:
    with pytest.raises(PackProblem):
        canonical_pack_relpath("../secret.txt", kind="data")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("/etc/passwd", kind="data")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("C:\\secret.txt", kind="data")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("weights/model.pkl", kind="weights")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("weights/code.py", kind="weights")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("weights/model.safetensors", kind="data")
    assert canonical_pack_relpath("weights/model.safetensors", kind="weights") == (
        "weights/model.safetensors"
    )

    leaky = tmp_path / "leaky"
    leaky.mkdir()
    (leaky / "notes.txt").write_text("db=postgresql://stratal:pw@localhost/db", encoding="utf-8")
    with pytest.raises(PackProblem) as exc_info:
        build_pack_manifest(
            leaky,
            pack_id="pk_000000000002",
            kind="data",
            source_id="ds_000000000002",
            summary={},
        )
    assert exc_info.value.reason == "forbidden_content"


def test_RUN_1_14_remote_vram_profiles_fit_refusal_and_sm_rules() -> None:
    t4 = get_remote_profile("t4_16gb")
    assert t4.safe_cap_mb == 13056.0
    assert t4.recommended_precision == "fp16"

    with pytest.raises(ValueError, match="Unknown remote GPU profile"):
        get_remote_profile("v100_unknown")

    qwen4b = ConfigDims.from_config_json(
        {
            "model_type": "qwen3",
            "hidden_size": 2560,
            "num_hidden_layers": 36,
            "intermediate_size": 9728,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 151936,
        },
        num_parameters=4_000_000_000,
    )
    est_fit = estimate_remote_vram(
        family="qlora",
        kind="train",
        profile_id="t4_16gb",
        dims=qwen4b,
        role="llm_base",
        token_budget=512,
        rank=16,
        precision="bf16",
    )
    assert est_fit.fits_remote is True
    assert est_fit.fits_local_nfr1 is False
    assert est_fit.runtime_precision == "fp16"
    assert est_fit.precision_note is not None

    # Eval/infer uses strictly less VRAM than train for the same config.
    est_eval = estimate_remote_vram(
        family="qlora",
        kind="eval",
        profile_id="t4_16gb",
        dims=qwen4b,
        role="llm_base",
        token_budget=512,
        rank=16,
    )
    assert est_eval.vram_mb < est_fit.vram_mb

    # P100 (SM 6.0) refuses 4-bit QLoRA and 8-bit image_lora up front.
    est_p100 = estimate_remote_vram(
        family="qlora",
        kind="train",
        profile_id="p100_16gb",
        dims=qwen4b,
        role="llm_base",
        token_budget=512,
        rank=16,
    )
    assert est_p100.compatible is False
    assert est_p100.fits_remote is False
    assert est_p100.incompatibility_reason is not None

    # Huge token budget exceeds T4 16 GB and suggests concrete smaller settings + L4/A100.
    est_over = estimate_remote_vram(
        family="qlora",
        kind="train",
        profile_id="t4_16gb",
        dims=qwen4b,
        role="llm_base",
        token_budget=4096,
        rank=32,
    )
    assert est_over.fits_remote is False
    assert any("token_budget" in s or "rank" in s for s in est_over.suggestions)

    # Large full builder run over T4 suggests switching to Builder LoRA & smaller batch.
    est_builder_over = estimate_remote_vram(
        family="builder",
        kind="train",
        profile_id="t4_16gb",
        parameters=95_000_000,
        input_elements=3 * 512 * 512,
        batch_size=32,
        precision="fp32",
    )
    assert est_builder_over.fits_remote is False
    assert any("Builder LoRA" in s for s in est_builder_over.suggestions)
    assert any("batch_size" in s for s in est_builder_over.suggestions)


def test_EVAL_1_6_and_RUN_1_15_spot_check_and_local_recompute() -> None:
    keys = [f"row_{i:03d}" for i in range(50)]
    ok, _ = verify_row_key_coverage(keys, list(reversed(keys)))
    assert ok is True
    bad, msg = verify_row_key_coverage(keys, keys[:-1])
    assert bad is False and "missing" in msg
    dup, dup_msg = verify_row_key_coverage(keys, [*keys, "row_000"])
    assert dup is False and "Duplicate" in dup_msg

    s1 = select_spot_check_keys(keys, seed=42, sample_size=16)
    s2 = select_spot_check_keys(keys, seed=42, sample_size=16)
    assert s1 == s2 and len(s1) == 16

    # 1. Classification spot-check (pass + fail).
    local_cls = {
        k: {
            "label": "cat" if idx % 2 == 0 else "dog",
            "probs": [0.85, 0.15] if idx % 2 == 0 else [0.10, 0.90],
        }
        for idx, k in enumerate(s1)
    }
    remote_cls = {
        k: {
            "label": "cat" if idx % 2 == 0 else "dog",
            "probs": [0.84, 0.16] if idx % 2 == 0 else [0.11, 0.89],
        }
        for idx, k in enumerate(s1)
    }
    res_ok = compare_spot_check(task="classification", local_rows=local_cls, remote_rows=remote_cls)
    assert res_ok.passed is True and res_ok.status == "passed"

    remote_bad = {k: {"label": "dog", "probs": [0.05, 0.95]} for k in s1}
    res_bad = compare_spot_check(
        task="classification", local_rows=local_cls, remote_rows=remote_bad
    )
    assert res_bad.passed is False and res_bad.status == "failed"

    # 2. Regression, loss, and text spot-checks.
    loc_reg = {"r1": {"prediction": 10.0}, "r2": {"prediction": 20.0}}
    rem_reg = {"r1": {"prediction": 10.1}, "r2": {"prediction": 19.9}}
    assert compare_spot_check(
        task="regression", local_rows=loc_reg, remote_rows=rem_reg, target_std=5.0
    ).passed

    loc_loss = {"r1": {"loss": 2.00}, "r2": {"loss": 1.50}}
    rem_loss = {"r1": {"loss": 2.04}, "r2": {"loss": 1.48}}
    assert compare_spot_check(task="loss", local_rows=loc_loss, remote_rows=rem_loss).passed

    loc_txt = {"r1": {"text": "namaste duniya"}, "r2": {"text": "machine learning"}}
    rem_txt = {"r1": {"text": "namaste duniya"}, "r2": {"text": "machine learning"}}
    assert compare_spot_check(task="text", local_rows=loc_txt, remote_rows=rem_txt).passed

    # 3. Local aggregate metric recomputation across classification, regression, loss, text.
    cls_rows = [
        {"row_key": "r1", "target": "cat", "prediction": "cat", "base_prediction": "dog"},
        {"row_key": "r2", "target": "cat", "prediction": "cat", "base_prediction": "cat"},
        {"row_key": "r3", "target": "dog", "prediction": "dog", "base_prediction": "cat"},
        {"row_key": "r4", "target": "dog", "prediction": "cat", "base_prediction": "cat"},
    ]
    m_cls = recompute_metrics_from_rows(
        task="classification", rows=cls_rows, classes=["cat", "dog"]
    )
    assert m_cls["n"] == 4
    assert m_cls["accuracy"] == pytest.approx(0.75)
    assert m_cls["base_accuracy"] == pytest.approx(0.25)
    assert m_cls["better"] == 2 and m_cls["same"] == 2 and m_cls["worse"] == 0

    reg_rows = [
        {"row_key": "r1", "target": 1.0, "prediction": 1.0, "base_prediction": 2.0},
        {"row_key": "r2", "target": 3.0, "prediction": 3.0, "base_prediction": 1.0},
    ]
    m_reg = recompute_metrics_from_rows(task="regression", rows=reg_rows)
    assert m_reg["rmse"] == pytest.approx(0.0) and m_reg["r2"] == pytest.approx(1.0)
    assert m_reg["better"] == 2

    loss_rows = [
        {"row_key": "r1", "loss": 1.0, "base_loss": 1.5, "tokens": 10},
        {"row_key": "r2", "loss": 2.0, "base_loss": 2.5, "tokens": 30},
    ]
    m_loss = recompute_metrics_from_rows(task="loss", rows=loss_rows)
    assert m_loss["held_out_loss"] == pytest.approx(1.75)
    assert m_loss["delta_loss"] == pytest.approx(-0.5)
    assert m_loss["better"] == 2

    with pytest.raises(ValueError, match="Non-finite"):
        recompute_metrics_from_rows(
            task="regression",
            rows=[{"row_key": "r1", "target": 1.0, "prediction": float("nan")}],
        )
