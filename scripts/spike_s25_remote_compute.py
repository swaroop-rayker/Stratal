"""Spike S-25: Multi-family bundle packaging, isolated --resume, T4 fp16-vs-bf16 spot-check
calibration, and 0-VRAM meta-device shape verification (ADR-0035).

Run via:
  docker compose run --rm --no-deps -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \\
      worker-gpu python scripts/spike_s25_remote_compute.py
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from stratal.bundles.packs import build_pack_manifest, verify_pack, write_pack_zip
from stratal.eval.remote_spot_check import compare_spot_check
from stratal.pretrained.catalog import local_path
from stratal.pretrained.status import models_dir

MB = float(2**20)
SRC_ROOT = Path("/app/src/stratal")


def anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def bench_packs(tmp: Path) -> dict[str, Any]:
    staging = tmp / "pack_stage"
    (staging / "files").mkdir(parents=True)
    rows = []
    for i in range(200):
        rel = f"files/{i + 1}.bin_img"
        # Use .dat (safe extension)
        rel = f"files/{i + 1}.dat"
        (staging / rel).write_bytes(os.urandom(16 * 1024))
        rows.append(
            {"row_key": f"r_{i:04d}", "split": "train" if i < 160 else "test", "file_rel": rel}
        )
    pq.write_table(pa.Table.from_pylist(rows), staging / "rows.parquet")

    t0 = time.perf_counter()
    manifest = build_pack_manifest(
        staging,
        pack_id="pk_250000000001",
        kind="data",
        source_id="ds_000000000001",
        summary={"rows": 200},
    )
    out_zip = tmp / "pk_250000000001.zip"
    size, _ = write_pack_zip(staging, out_zip, manifest)
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    verify_pack(
        out_zip,
        expected_pack_id="pk_250000000001",
        expected_kind="data",
        expected_manifest_sha256=manifest.manifest_sha256(),
    )
    verify_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "pack_mb": round(size / MB, 2),
        "build_ms": round(build_ms, 1),
        "verify_ms": round(verify_ms, 1),
        "rss_anon_mb": round(anon_mb(), 1),
    }


def bench_isolated_families(tmp: Path) -> list[dict[str, Any]]:
    """Run run_v2.py --tiny in python -I (no /app/src on sys.path) + --resume for every family."""
    results: list[dict[str, Any]] = []
    families = [
        (
            "builder",
            {
                "model": {"name": "mlp"},
                "epochs": 2,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "seed": 7,
            },
        ),
        ("encoder_adapter", {"epochs": 2, "batch_size": 4, "rank": 4, "alpha": 8, "seed": 7}),
        ("vision_adapter", {"epochs": 2, "batch_size": 4, "rank": 4, "alpha": 8, "seed": 7}),
        ("seq2seq_adapter", {"epochs": 2, "batch_size": 4, "rank": 4, "alpha": 8, "seed": 7}),
        ("qlora", {"epochs": 2, "batch_size": 4, "rank": 4, "alpha": 8, "seed": 7}),
    ]

    for fam, cfg in families:
        bdir = tmp / f"bundle_{fam}"
        (bdir / "stratal_remote").mkdir(parents=True)
        (bdir / "data").mkdir()

        shutil.copyfile(SRC_ROOT / "bundles" / "files" / "run_v2.py", bdir / "run.py")
        (bdir / "stratal_remote" / "__init__.py").write_text("", encoding="utf-8")
        shutil.copyfile(SRC_ROOT / "bundles" / "packs.py", bdir / "stratal_remote" / "packs.py")
        shutil.copyfile(
            SRC_ROOT / "train" / "remote_runner.py", bdir / "stratal_remote" / "remote_runner.py"
        )
        if fam == "builder":
            # Byte-identical standalone adapter_core (zero stratal.* imports).
            shutil.copyfile(
                SRC_ROOT / "train" / "adapter_core.py", bdir / "stratal_remote" / "adapter_core.py"
            )

        rows = []
        for i in range(12):
            sp = "train" if i < 8 else ("val" if i < 10 else "test")
            lbl = "cat" if i % 2 == 0 else "dog"
            rows.append(
                {
                    "row_key": f"row_{i:03d}",
                    "split": sp,
                    "label": lbl,
                    "text": json.dumps({"source": f"hello {i}", "target": f"world {i}"})
                    if fam in ("seq2seq_adapter", "qlora")
                    else f"sample text {lbl} {i}",
                    "record": json.dumps({"f1": float(i), "f2": float(i % 2)}),
                }
            )
        pq.write_table(pa.Table.from_pylist(rows), bdir / "data" / "rows.parquet")

        files = []
        for p in sorted(bdir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(bdir).as_posix()
                files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        manifest = {
            "bundle_id": f"rr_25000000000{len(results)}",
            "format": 2,
            "kind": "train",
            "family": fam,
            "seed": 7,
            "config": cfg,
            "model_meta": {
                "task": "classification" if fam not in ("seq2seq_adapter", "qlora") else "lm",
                "classes": ["cat", "dog"],
                "input_shape": [2],
            },
            "base": {"model": f"tiny-{fam}@0000000"},
            "files": files,
        }
        (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        t0 = time.perf_counter()
        # Run 1: stop after 1 step to simulate disconnect.
        p1 = subprocess.run(
            [
                sys.executable,
                "-I",
                str(bdir / "run.py"),
                "--tiny",
                "--device",
                "cpu",
                "--max-steps",
                "1",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, f"{fam} run1 failed:\n{p1.stdout}\n{p1.stderr}"

        # Run 2: resume from work/checkpoints.
        p2 = subprocess.run(
            [sys.executable, "-I", str(bdir / "run.py"), "--tiny", "--device", "cpu", "--resume"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, f"{fam} resume failed:\n{p2.stdout}\n{p2.stderr}"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        res = json.loads((bdir / "output" / "result.json").read_text(encoding="utf-8"))
        assert "Resumed" in p2.stdout, f"{fam} did not resume:\n{p2.stdout}"
        assert (bdir / "output.zip").is_file()
        results.append(
            {
                "family": fam,
                "steps": res["steps"],
                "resumed": True,
                "elapsed_ms": round(elapsed_ms, 1),
                "output_zip_kb": round((bdir / "output.zip").stat().st_size / 1024.0, 1),
            }
        )
    return results


def bench_fp16_vs_bf16_spot_check(data_dir: Path) -> list[dict[str, Any]]:
    """Measure real RTX 4050 fp16 (T4 proxy) vs bf16 (local) spot-check drift on pulled bases."""
    out: list[dict[str, Any]] = []
    torch.cuda.set_per_process_memory_fraction(0.85)

    # 1. DistilBERT (16 rows)
    try:
        db_dir = local_path(models_dir(data_dir), "distilbert-base-uncased")
        torch.manual_seed(42)
        m = (
            AutoModelForSequenceClassification.from_pretrained(
                db_dir, num_labels=4, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        ids = torch.randint(100, 10000, (16, 64), device="cuda")
        mask = torch.ones_like(ids)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_bf16 = (
                torch.softmax(m(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
                .cpu()
                .tolist()
            )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            p_fp16 = (
                torch.softmax(m(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
                .cpu()
                .tolist()
            )
        loc = {
            f"r{i}": {"label": str(max(range(4), key=lambda c: p_bf16[i][c])), "probs": p_bf16[i]}
            for i in range(16)
        }
        rem = {
            f"r{i}": {"label": str(max(range(4), key=lambda c: p_fp16[i][c])), "probs": p_fp16[i]}
            for i in range(16)
        }
        sc = compare_spot_check(task="classification", local_rows=loc, remote_rows=rem)
        out.append({"model": "distilbert-base-uncased", **sc.to_dict()})
        del m
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        out.append({"model": "distilbert-base-uncased", "error": str(exc)})

    # 2. ViT-base (16 rows)
    try:
        vit_dir = local_path(models_dir(data_dir), "vit-base-patch16-224")
        torch.manual_seed(42)
        m = (
            AutoModelForImageClassification.from_pretrained(
                vit_dir, num_labels=4, ignore_mismatched_sizes=True, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        px = torch.rand((16, 3, 224, 224), device="cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_bf16 = torch.softmax(m(pixel_values=px).logits.float(), dim=-1).cpu().tolist()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            p_fp16 = torch.softmax(m(pixel_values=px).logits.float(), dim=-1).cpu().tolist()
        loc = {
            f"r{i}": {"label": str(max(range(4), key=lambda c: p_bf16[i][c])), "probs": p_bf16[i]}
            for i in range(16)
        }
        rem = {
            f"r{i}": {"label": str(max(range(4), key=lambda c: p_fp16[i][c])), "probs": p_fp16[i]}
            for i in range(16)
        }
        sc = compare_spot_check(task="classification", local_rows=loc, remote_rows=rem)
        out.append({"model": "vit-base-patch16-224", **sc.to_dict()})
        del m
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        out.append({"model": "vit-base-patch16-224", "error": str(exc)})

    return out


def bench_meta_shape_and_large_folder_import(tmp: Path) -> dict[str, Any]:
    """Verify 0-VRAM meta-device shape check on a 4B config + >250 MB safetensors folder stream."""
    torch.cuda.empty_cache()
    vram_before = torch.cuda.memory_allocated() / MB
    t0 = time.perf_counter()
    cfg_4b = Qwen2Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
    )
    with torch.device("meta"):
        model_meta = Qwen2ForCausalLM(cfg_4b)
        from peft import get_peft_model

        peft_meta = get_peft_model(
            model_meta,
            LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        )
        expected = {k: tuple(v.shape) for k, v in get_peft_model_state_dict(peft_meta).items()}
    meta_ms = (time.perf_counter() - t0) * 1000.0
    vram_after = torch.cuda.memory_allocated() / MB

    # Synthetic 260 MB safetensors file in a folder: check load/finite stays inside worker RAM.
    big_dir = tmp / "big_remote_folder"
    big_dir.mkdir()
    big_file = big_dir / "model.safetensors"
    save_file({"big_w": torch.zeros((65, 1024, 1024), dtype=torch.float32)}, str(big_file))
    big_mb = big_file.stat().st_size / MB
    t1 = time.perf_counter()
    loaded = load_file(str(big_file))
    all_finite = all(bool(torch.isfinite(t).all()) for t in loaded.values())
    check_ms = (time.perf_counter() - t1) * 1000.0
    rss_after = anon_mb()
    del loaded
    gc.collect()
    return {
        "meta_4b_tensors": len(expected),
        "meta_4b_ms": round(meta_ms, 1),
        "meta_vram_delta_mb": round(vram_after - vram_before, 3),
        "folder_safetensors_mb": round(big_mb, 1),
        "folder_check_ms": round(check_ms, 1),
        "all_finite": all_finite,
        "rss_anon_mb": round(rss_after, 1),
    }


def main() -> None:
    data_dir = Path(os.environ.get("STRATAL_DATA_DIR", "/data"))
    with tempfile.TemporaryDirectory(prefix="spike_s25_") as tmp_str:
        tmp = Path(tmp_str)
        report = {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "pack_bench": bench_packs(tmp),
            "isolated_families": bench_isolated_families(tmp),
            "fp16_vs_bf16_spot_check": bench_fp16_vs_bf16_spot_check(data_dir),
            "meta_4b_and_large_folder": bench_meta_shape_and_large_folder_import(tmp),
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
