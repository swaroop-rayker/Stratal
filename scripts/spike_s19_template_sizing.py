"""Spike S-19: Template sizing, VRAM, step time and host memory (worker-gpu, 0.85 VRAM cap).

Verifies compiled ``sum(p.numel())`` for all 10 architecture templates and all 12 known-model
presets (using ``torch.device('meta')`` for >100M presets), and measures GPU VRAM, step time
and ``peak_anon_mb`` at Stratal's defaults plus mockup frame A (``image_text_moe``).

Run inside ``worker-gpu``::

    docker compose run --rm --no-deps -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \\
      worker-gpu python scripts/spike_s19_template_sizing.py
"""

from __future__ import annotations

import gc
import json
import resource
import time
from typing import Any

import torch

from stratal.build.arch_templates import (
    TEMPLATE_ORDER,
    TEMPLATES,
    build_template,
    spec_input_shapes,
)
from stratal.build.compile_v2 import compile_graph_v2
from stratal.build.spec_v2 import GraphSpecV2


def _trainable_numel(module: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        total += int(p.numel())
    return total


def _anon_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _make_batch(
    spec: GraphSpecV2, device: torch.device, batch_size: int = 2
) -> dict[str, torch.Tensor]:
    shapes = spec_input_shapes(spec)
    batch: dict[str, torch.Tensor] = {}
    for name, shp in shapes.items():
        if shp.kind == "tokens":
            batch[name] = torch.randint(0, shp.vocab or 100, (batch_size, *shp.dims), device=device)
        elif name == "label":
            batch[name] = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        else:
            batch[name] = torch.randn((batch_size, *shp.dims), device=device)
    return batch


def _run_step(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
) -> None:
    opt.zero_grad(set_to_none=True)
    outs = model(batch)
    loss: torch.Tensor | None = None
    for t in outs.values():
        term = t.float().pow(2).mean()
        loss = term if loss is None else loss + term
    assert loss is not None
    loss.backward()
    opt.step()


def _measure_step(spec: GraphSpecV2, device: torch.device, batch_size: int = 2) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    anon_before = _anon_mb()
    shapes = spec_input_shapes(spec)
    model = compile_graph_v2(spec, shapes).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    batch = _make_batch(spec, device, batch_size=batch_size)

    # Warmup + 2 timed steps
    _run_step(model, opt, batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(2):
        _run_step(model, opt, batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_ms = (time.perf_counter() - t0) * 1000.0 / 2.0
    peak_vram_mb = (
        torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    peak_alloc_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    anon_after = _anon_mb()
    del opt, model, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "batch_size": batch_size,
        "step_ms": round(step_ms, 1),
        "peak_vram_reserved_mb": round(peak_vram_mb, 1),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 1),
        "anon_mb": round(max(anon_before, anon_after), 1),
    }


def main() -> None:
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    if has_cuda:
        torch.cuda.set_per_process_memory_fraction(0.85, 0)  # E-005 mandatory cap

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "cuda_available": has_cuda,
        "presets": [],
        "defaults": [],
    }

    # 1. Meta-device parity for all 12 known models
    for tid in TEMPLATE_ORDER:
        t = TEMPLATES[tid]
        variants: list[str | None] = [None] if tid == "encdec" else list(t.presets.keys())
        for preset in variants:
            built = build_template(tid, preset=preset)
            assert built.spec is not None
            with torch.device("meta"):
                m = compile_graph_v2(built.spec, spec_input_shapes(built.spec))
                compiled = _trainable_numel(m)
            results["presets"].append(
                {
                    "template": tid,
                    "preset": preset or "EVAL-1.4 (default)",
                    "expected_trainable": built.trainable_parameters,
                    "compiled_trainable": compiled,
                    "match": compiled == built.trainable_parameters,
                    "frozen": built.frozen_parameters,
                    "fixed": built.fixed_parameters,
                }
            )

    # 2. Live GPU step measurements for all 10 defaults
    for tid in TEMPLATE_ORDER:
        built = build_template(tid)
        assert built.spec is not None
        row: dict[str, Any] = {
            "template": tid,
            "trainable": built.trainable_parameters,
            "frozen": built.frozen_parameters,
        }
        try:
            row.update(_measure_step(built.spec, device, batch_size=2))
            row["status"] = "ok"
        except Exception as exc:
            row["status"] = f"error: {type(exc).__name__}: {exc}"
        results["defaults"].append(row)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
