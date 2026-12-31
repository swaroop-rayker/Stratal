"""Unit tests for M21 owner units: packs, remote VRAM profiles, and remote spot-check
(DATA-1.6, RUN-1.14.AC2, EVAL-1.6.AC1/AC2, RUN-1.15.AC1; ADR-0035).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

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


@pytest.mark.xfail(strict=True, reason="Owner unit DATA-1.6 stub")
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

    # Tamper with an unpacked file and confirm verify_pack refuses before compute.
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(out_zip) as zf:
        zf.extractall(unpacked)
    assert verify_pack(unpacked, expected_pack_id="pk_123456789abc").pack_id == "pk_123456789abc"
    (unpacked / "files" / "1.txt").write_text("tampered!", encoding="utf-8")
    with pytest.raises(PackProblem) as exc_info:
        verify_pack(unpacked, expected_pack_id="pk_123456789abc")
    assert exc_info.value.reason in ("size_mismatch", "hash_mismatch")


@pytest.mark.xfail(strict=True, reason="Owner unit DATA-1.6 stub")
def test_DATA_1_6_pack_refuses_host_paths_pickles_and_traversal(tmp_path: Path) -> None:
    with pytest.raises(PackProblem):
        canonical_pack_relpath("../secret.txt", kind="data")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("weights/model.pkl", kind="weights")
    with pytest.raises(PackProblem):
        canonical_pack_relpath("weights/model.safetensors", kind="data")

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


@pytest.mark.xfail(strict=True, reason="Owner unit RUN-1.14.AC2 stub")
def test_RUN_1_14_remote_vram_profiles_fit_refusal_and_sm_rules() -> None:
    t4 = get_remote_profile("t4_16gb")
    assert t4.safe_cap_mb == 13056.0
    assert t4.recommended_precision == "fp16"

    # A 4B decoder LLM QLoRA (~7-8 GB at token_budget=1024) exceeds local 5.1 GB but fits T4 16 GB.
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

    # P100 (SM 6.0) refuses 4-bit QLoRA up front.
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

    # Deliberately huge token budget exceeds T4 16 GB and returns concrete smaller settings.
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


@pytest.mark.xfail(strict=True, reason="Owner unit EVAL-1.6 / RUN-1.15 stub")
def test_EVAL_1_6_and_RUN_1_15_spot_check_and_local_recompute() -> None:
    keys = [f"row_{i:03d}" for i in range(50)]
    ok, _ = verify_row_key_coverage(keys, list(reversed(keys)))
    assert ok is True
    bad, msg = verify_row_key_coverage(keys, keys[:-1])
    assert bad is False and "missing" in msg

    s1 = select_spot_check_keys(keys, seed=42, sample_size=16)
    s2 = select_spot_check_keys(keys, seed=42, sample_size=16)
    assert s1 == s2 and len(s1) == 16

    # Small fp16-vs-bf16 probability drift passes classification spot-check.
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

    # Corrupted remote predictions fail spot-check.
    remote_bad = {k: {"label": "dog", "probs": [0.05, 0.95]} for k in s1}
    res_bad = compare_spot_check(
        task="classification", local_rows=local_cls, remote_rows=remote_bad
    )
    assert res_bad.passed is False and res_bad.status == "failed"

    # Local metric recomputation from per_row records (EVAL-1.6.AC2).
    rows = [
        {"row_key": "r1", "target": "cat", "prediction": "cat", "base_prediction": "dog"},
        {"row_key": "r2", "target": "cat", "prediction": "cat", "base_prediction": "cat"},
        {"row_key": "r3", "target": "dog", "prediction": "dog", "base_prediction": "cat"},
        {"row_key": "r4", "target": "dog", "prediction": "cat", "base_prediction": "cat"},
    ]
    metrics = recompute_metrics_from_rows(task="classification", rows=rows, classes=["cat", "dog"])
    assert metrics["n"] == 4
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["base_accuracy"] == pytest.approx(0.25)
    assert metrics["better"] == 2 and metrics["same"] == 2 and metrics["worse"] == 0
