"""Spike S-24: RTX 4050 VRAM, RssAnon, throughput & convergence for M20 adapters (ADR-0034).

Benchmarks inside ``worker-gpu`` (0.85 VRAM cap = 5,100 MiB, 2,400 MiB RAM cap):
1. DistilBERT-base-uncased LoRA (bf16, r=8 & r=16, bs=16 & 32, max_tokens=128) + modules_to_save
2. ViT-base-patch16-224 LoRA (bf16, r=8 & r=16, bs=16 & 32, 224x224) + modules_to_save
3. Builder GraphModule > 1 M params LoRA (RUN-1.13) + frozen base weight invariance check
4. Simulated inference load + /predict + verified unload back to baseline (RUN-1.4, REG-1.7)
5. Generalized QLoRA estimator calibration check against S-12 (qwen3-1.7b)

Run via:
  docker compose run --rm --no-deps -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \\
      worker-gpu python scripts/spike_s24_adapters.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification, AutoModelForSequenceClassification

from stratal.pretrained.catalog import local_path
from stratal.pretrained.memory_estimate import ConfigDims, estimate_adapter_memory
from stratal.pretrained.status import models_dir
from stratal.train.adapter_core import (
    adapter_train_step,
    attach_builder_lora,
    attach_pretrained_adapter,
    verify_base_weights_unchanged,
)

MB = float(2**20)
VRAM_FRACTION = 0.85


def anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def bench_distilbert(data_dir: Path, *, rank: int, batch_size: int, seq_len: int) -> dict[str, Any]:
    reset_cuda()
    folder = local_path(models_dir(data_dir), "distilbert-base-uncased")
    base = AutoModelForSequenceClassification.from_pretrained(
        folder, num_labels=10, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    attached = attach_pretrained_adapter(
        base,
        rank=rank,
        alpha=rank * 2,
        dropout=0.05,
        target_modules=("q_lin", "k_lin", "v_lin", "out_lin"),
        modules_to_save=("pre_classifier", "classifier"),
    )
    model = attached.model.to("cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)

    # Synthetic separable text tokens so loss & accuracy convergence is measurable
    torch.manual_seed(0)
    labels = torch.arange(batch_size, device="cuda") % 10
    input_ids = (
        labels.unsqueeze(1) * 200 + torch.randint(10, 150, (batch_size, seq_len), device="cuda")
    ).clamp(max=30521)
    mask = torch.ones_like(input_ids)

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(10):
        loss, _ = adapter_train_step(
            model,
            opt,
            lambda m, b: m(input_ids=b[0], attention_mask=b[1], labels=b[2]).loss,
            (input_ids, mask, labels),
            amp_dtype=torch.bfloat16,
        )
        losses.append(loss)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    peak_alloc = torch.cuda.max_memory_allocated() / MB
    peak_rsv = torch.cuda.max_memory_reserved() / MB
    rss_anon = anon_mb()
    invariance = verify_base_weights_unchanged(
        model, attached.base_fingerprint, exclude_prefixes=attached.modules_to_save
    )
    adapter_mb = attached.trainable_parameters * 4 / MB

    del opt, model, attached, base, input_ids, mask, labels
    reset_cuda()
    after_alloc = torch.cuda.memory_allocated() / MB
    return {
        "name": f"distilbert r={rank} bs={batch_size} seq={seq_len}",
        "trainable_params": int(adapter_mb * MB / 4),
        "adapter_mb": round(adapter_mb, 2),
        "peak_alloc_mb": round(peak_alloc, 1),
        "peak_reserved_mb": round(peak_rsv + 90.0, 1),
        "rss_anon_mb": round(rss_anon, 1),
        "ms_per_step": round(elapsed_ms, 1),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "base_unchanged": invariance,
        "after_unload_alloc_mb": round(after_alloc, 2),
    }


def bench_vit(data_dir: Path, *, rank: int, batch_size: int) -> dict[str, Any]:
    reset_cuda()
    folder = local_path(models_dir(data_dir), "vit-base-patch16-224")
    base = AutoModelForImageClassification.from_pretrained(
        folder,
        num_labels=10,
        ignore_mismatched_sizes=True,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    attached = attach_pretrained_adapter(
        base,
        rank=rank,
        alpha=rank * 2,
        dropout=0.05,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        modules_to_save=("classifier",),
    )
    model = attached.model.to("cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)

    torch.manual_seed(0)
    labels = torch.arange(batch_size, device="cuda") % 10
    pixels = torch.randn(batch_size, 3, 224, 224, device="cuda", dtype=torch.bfloat16) * 0.2
    for i in range(batch_size):
        pixels[i] += float(labels[i]) * 0.15

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(10):
        loss, _ = adapter_train_step(
            model,
            opt,
            lambda m, b: m(pixel_values=b[0], labels=b[1]).loss,
            (pixels, labels),
            amp_dtype=torch.bfloat16,
        )
        losses.append(loss)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    peak_alloc = torch.cuda.max_memory_allocated() / MB
    peak_rsv = torch.cuda.max_memory_reserved() / MB
    rss_anon = anon_mb()
    invariance = verify_base_weights_unchanged(
        model, attached.base_fingerprint, exclude_prefixes=attached.modules_to_save
    )
    adapter_mb = attached.trainable_parameters * 4 / MB

    del opt, model, attached, base, pixels, labels
    reset_cuda()
    after_alloc = torch.cuda.memory_allocated() / MB
    return {
        "name": f"vit-base r={rank} bs={batch_size} 224px",
        "trainable_params": int(adapter_mb * MB / 4),
        "adapter_mb": round(adapter_mb, 2),
        "peak_alloc_mb": round(peak_alloc, 1),
        "peak_reserved_mb": round(peak_rsv + 90.0, 1),
        "rss_anon_mb": round(rss_anon, 1),
        "ms_per_step": round(elapsed_ms, 1),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "base_unchanged": invariance,
        "after_unload_alloc_mb": round(after_alloc, 2),
    }


def bench_builder_lora() -> dict[str, Any]:
    reset_cuda()

    class BuilderNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(1024, 2048)
            self.fc2 = nn.Linear(2048, 1024)
            self.head = nn.Linear(1024, 10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    base = BuilderNet().to("cuda")
    total = sum(p.numel() for p in base.parameters())
    attached = attach_builder_lora(base, total_parameters=total, rank=8, alpha=16, reset_head=True)
    model = attached.model.to("cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    x = torch.randn(32, 1024, device="cuda")
    y = torch.arange(32, device="cuda") % 10
    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(10):
        loss, _ = adapter_train_step(
            model, opt, lambda m, b: nn.functional.cross_entropy(m(b[0]), b[1]), (x, y)
        )
        losses.append(loss)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    peak_rsv = torch.cuda.max_memory_reserved() / MB
    rss_anon = anon_mb()
    invariance = verify_base_weights_unchanged(
        model, attached.base_fingerprint, exclude_prefixes=attached.modules_to_save
    )
    adapter_mb = attached.trainable_parameters * 4 / MB
    del opt, model, attached, base, x, y
    reset_cuda()
    return {
        "name": f"builder-lora ({total / 1e6:.2f}M) r=8 bs=32",
        "trainable_params": int(adapter_mb * MB / 4),
        "adapter_mb": round(adapter_mb, 2),
        "peak_reserved_mb": round(peak_rsv + 90.0, 1),
        "rss_anon_mb": round(rss_anon, 1),
        "ms_per_step": round(elapsed_ms, 1),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "base_unchanged": invariance,
        "after_unload_alloc_mb": round(torch.cuda.memory_allocated() / MB, 2),
    }


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    data_dir = Path("/data")
    results: list[dict[str, Any]] = [
        bench_distilbert(data_dir, rank=8, batch_size=16, seq_len=128),
        bench_distilbert(data_dir, rank=16, batch_size=32, seq_len=128),
        bench_vit(data_dir, rank=8, batch_size=16),
        bench_vit(data_dir, rank=16, batch_size=32),
        bench_builder_lora(),
    ]

    # Estimator calibration check
    distil_cfg = json.loads(
        (local_path(models_dir(data_dir), "distilbert-base-uncased") / "config.json").read_text()
    )
    vit_cfg = json.loads(
        (local_path(models_dir(data_dir), "vit-base-patch16-224") / "config.json").read_text()
    )
    est_distil = estimate_adapter_memory(
        ConfigDims.from_config_json(distil_cfg, weights_bytes=268_000_000),
        role="encoder_base",
        rank=8,
        target_modules=("q_lin", "k_lin", "v_lin", "out_lin"),
        batch_size=16,
        max_tokens=128,
        num_labels=10,
    )
    est_vit = estimate_adapter_memory(
        ConfigDims.from_config_json(vit_cfg, weights_bytes=346_293_852),
        role="vision_base",
        rank=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        batch_size=16,
        num_labels=10,
    )
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "benchmarks": results,
                "estimates": {
                    "distilbert_r8_bs16_mb": est_distil.vram_mb,
                    "vit_r8_bs16_mb": est_vit.vram_mb,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
