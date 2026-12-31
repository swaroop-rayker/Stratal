"""Test fakes for M21 remote-compute owner units (ADR-0012, ADR-0035)."""

from __future__ import annotations

from pathlib import Path

from stratal.bundles.packs import PackFileEntry, PackKind, PackManifest
from stratal.bundles.profiles import RemoteVramEstimate
from stratal.eval.remote_spot_check import SpotCheckResult, SpotTask


def fake_pack_manifest(
    pack_id: str = "pk_000000000001",
    kind: PackKind = "data",
    source_id: str = "ds_000000000001",
) -> PackManifest:
    return PackManifest(
        pack_id=pack_id,
        format=1,
        kind=kind,
        source_id=source_id,
        summary={"rows": 10},
        files=(PackFileEntry(path="rows.parquet", bytes=128, sha256="0" * 64),),
    )


def fake_verify_pack(pack_location: Path, *, pack_id: str = "pk_000000000001") -> PackManifest:
    _ = pack_location
    return fake_pack_manifest(pack_id=pack_id)


def fake_remote_vram_estimate(
    *,
    vram_mb: float = 2048.0,
    safe_cap_mb: float = 13056.0,
    profile_id: str = "t4_16gb",
) -> RemoteVramEstimate:
    fits = vram_mb <= safe_cap_mb
    return RemoteVramEstimate(
        profile_id=profile_id,
        vram_mb=vram_mb,
        safe_cap_mb=safe_cap_mb,
        fits_remote=fits,
        fits_local_nfr1=vram_mb <= 5100.0,
        runtime_precision="fp16",
        suggestions=() if fits else ("Lower batch_size from 64 to 32",),
    )


def fake_spot_check_pass(
    task: SpotTask = "classification", sample_size: int = 16
) -> SpotCheckResult:
    return SpotCheckResult(
        passed=True,
        status="passed",
        task=task,
        sample_size=sample_size,
        matched_count=sample_size,
        agreement_rate=1.0,
        max_abs_diff=0.0,
        tolerance=0.05,
        detail=f"Fake spot-check passed ({sample_size}/{sample_size}).",
    )
