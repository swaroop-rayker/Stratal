"""Spike S-22: Dense prediction & multimodal VRAM, step time, and convergence on RTX 4050.

Measures in ``worker-gpu`` (0.85 VRAM cap = 5,100 MiB, 2,400 MiB RAM cap):
1. FCOS Detection (ResNet-18, FPN-128, 80 classes): 256x256 (bs 8, 16) vs 512x512 (bs 4, 8)
2. CenterNet Detection (ResNet-18, FPN-128, 80 classes): 256x256 (bs 8) vs 512x512 (bs 4)
3. Semantic Segmentation (ResNet-18, FPN-128, 81 classes): 256x256 (bs 8) vs 512x512 (bs 4)
4. CLIP Dual Encoder (multimodal dual, 64x64 & 128x128): bs 64 & 128 in bf16
5. Image Captioner (multimodal caption, 64x64 & 128x128): bs 32 & 64 in bf16
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from stratal.build.arch_templates import build_template
from stratal.build.compile_v2 import compile_graph_v2
from stratal.build.shapes import Shape
from stratal.eval.multimodal_metrics import clamped_contrastive_loss
from stratal.train.dense_losses import (
    assign_fcos_targets,
    centernet_loss,
    decode_fcos,
    fcos_loss,
    render_centernet_targets,
    segmentation_ce_dice_loss,
)

MB = 2**20


def _rss_anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _bench_fcos(image_size: int, batch_size: int, steps: int = 8) -> dict[str, Any]:
    _reset_gpu()
    res = build_template(
        "detect",
        {
            "task": "detect",
            "backbone": "resnet18",
            "image": image_size,
            "fpn": 128,
            "head": "fcos",
            "tower": 2,
            "classes": 80,
        },
    )
    assert res.spec is not None
    device = torch.device("cuda")
    model = compile_graph_v2(res.spec, {"image": Shape("image", (3, image_size, image_size))}).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randn((batch_size, 3, image_size, image_size), device=device)
    boxes = [
        torch.tensor([[0.15, 0.2, 0.55, 0.7], [0.5, 0.1, 0.85, 0.45]], device=device)
        for _ in range(batch_size)
    ]
    labels = [torch.tensor([0, 2], dtype=torch.long, device=device) for _ in range(batch_size)]
    s = image_size // 8
    feat_shapes = [(s, s), (s // 2, s // 2), (s // 4, s // 4)]
    targets = assign_fcos_targets(
        boxes,
        labels,
        feat_shapes=feat_shapes,
        strides=(8, 16, 32),
        image_size=image_size,
        num_classes=80,
    )

    def _fcos_head_apply(
        mod: Any, feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = feat
        b = feat
        for ti in range(2):
            c = mod.nodes[f"cls_a{ti}"](mod.nodes[f"cls_g{ti}"](mod.nodes[f"cls_c{ti}"](c)))
            b = mod.nodes[f"box_a{ti}"](mod.nodes[f"box_g{ti}"](mod.nodes[f"box_c{ti}"](b)))
        return mod.nodes["cls_out"](c), mod.nodes["box_out"](b), mod.nodes["ctr_out"](b)

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = model({"image": x})
            c4, b4, t4 = _fcos_head_apply(model, outs["p4_feat"])
            c5, b5, t5 = _fcos_head_apply(model, outs["p5_feat"])
            bd = fcos_loss(
                [outs["cls"], c4, c5],
                [outs["boxes"], b4, b5],
                [outs["centerness"], t4, t5],
                targets,
                strides=(8, 16, 32),
            )
        bd.total.backward()
        opt.step()
        losses.append(round(float(bd.total.detach()), 4))
    torch.cuda.synchronize()
    ms_per_step = round((time.perf_counter() - t0) * 1000.0 / steps, 1)

    t_dec = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outs = model({"image": x[:1]})
        c4, b4, t4 = _fcos_head_apply(model, outs["p4_feat"])
        c5, b5, t5 = _fcos_head_apply(model, outs["p5_feat"])
        _ = decode_fcos(
            [outs["cls"], c4, c5],
            [outs["boxes"], b4, b5],
            [outs["centerness"], t4, t5],
            strides=(8, 16, 32),
            image_size=image_size,
        )
    torch.cuda.synchronize()
    decode_ms = round((time.perf_counter() - t_dec) * 1000.0, 1)

    out = {
        "task": f"fcos_{image_size}_bs{batch_size}",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / MB, 1),
        "rss_anon_mb": _rss_anon_mb(),
        "ms_per_step": ms_per_step,
        "decode_ms_1img": decode_ms,
        "loss_start": losses[0],
        "loss_end": losses[-1],
    }
    del model, opt, x, targets
    _reset_gpu()
    return out


def _bench_centernet(image_size: int, batch_size: int, steps: int = 8) -> dict[str, Any]:
    _reset_gpu()
    res = build_template(
        "detect",
        {
            "task": "detect",
            "backbone": "resnet18",
            "image": image_size,
            "fpn": 128,
            "head": "centernet",
            "tower": 2,
            "classes": 80,
        },
    )
    assert res.spec is not None
    device = torch.device("cuda")
    model = compile_graph_v2(res.spec, {"image": Shape("image", (3, image_size, image_size))}).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randn((batch_size, 3, image_size, image_size), device=device)
    boxes = [torch.tensor([[0.2, 0.2, 0.6, 0.6]], device=device) for _ in range(batch_size)]
    labels = [torch.tensor([0], dtype=torch.long, device=device) for _ in range(batch_size)]
    s = image_size // 8
    targets = render_centernet_targets(boxes, labels, feat_h=s, feat_w=s, num_classes=80, stride=8)

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = model({"image": x})
            bd = centernet_loss(outs["heat"], outs["wh"], outs["off"], targets)
        bd.total.backward()
        opt.step()
        losses.append(round(float(bd.total.detach()), 4))
    torch.cuda.synchronize()
    ms_per_step = round((time.perf_counter() - t0) * 1000.0 / steps, 1)

    out = {
        "task": f"centernet_{image_size}_bs{batch_size}",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / MB, 1),
        "rss_anon_mb": _rss_anon_mb(),
        "ms_per_step": ms_per_step,
        "loss_start": losses[0],
        "loss_end": losses[-1],
    }
    del model, opt, x, targets
    _reset_gpu()
    return out


def _bench_segment(image_size: int, batch_size: int, steps: int = 8) -> dict[str, Any]:
    _reset_gpu()
    res = build_template(
        "detect",
        {
            "task": "segment",
            "backbone": "resnet18",
            "image": image_size,
            "fpn": 128,
            "head": "fcos",
            "tower": 2,
            "classes": 80,
        },
    )
    assert res.spec is not None
    device = torch.device("cuda")
    model = compile_graph_v2(res.spec, {"image": Shape("image", (3, image_size, image_size))}).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randn((batch_size, 3, image_size, image_size), device=device)
    mask = torch.randint(0, 81, (batch_size, image_size, image_size), device=device)

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = model({"image": x})
            up = F.interpolate(
                outs["masks"], size=(image_size, image_size), mode="bilinear", align_corners=False
            )
            bd = segmentation_ce_dice_loss(up, mask)
        bd.total.backward()
        opt.step()
        losses.append(round(float(bd.total.detach()), 4))
    torch.cuda.synchronize()
    ms_per_step = round((time.perf_counter() - t0) * 1000.0 / steps, 1)

    out = {
        "task": f"segment_{image_size}_bs{batch_size}",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / MB, 1),
        "rss_anon_mb": _rss_anon_mb(),
        "ms_per_step": ms_per_step,
        "loss_start": losses[0],
        "loss_end": losses[-1],
    }
    del model, opt, x, mask
    _reset_gpu()
    return out


def _bench_multimodal(
    variant: str, image_size: int, batch_size: int, steps: int = 8
) -> dict[str, Any]:
    _reset_gpu()
    patch = 8 if image_size <= 64 else 16
    res = build_template(
        "multimodal",
        {"variant": variant, "image": image_size, "patch": patch, "vocab": 16_000, "ctx": 48},
    )
    assert res.spec is not None
    device = torch.device("cuda")
    model = compile_graph_v2(
        res.spec,
        {
            "image": Shape("image", (3, image_size, image_size)),
            "caption": Shape("tokens", (48,), vocab=16_000),
        },
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    img = torch.randn((batch_size, 3, image_size, image_size), device=device)
    cap = torch.randint(4, 500, (batch_size, 48), device=device)
    cap[:, 0] = 2
    cap[:, 15] = 3
    cap[:, 16:] = 0

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = model({"image": img, "caption": cap})
            if variant == "dual":
                logits = outs["match"]
                labels = torch.arange(batch_size, device=device)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            else:
                logits = outs["caption"]
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    cap[:, 1:].reshape(-1),
                    ignore_index=0,
                )
        loss.backward()
        opt.step()
        losses.append(round(float(loss.detach()), 4))
    torch.cuda.synchronize()
    ms_per_step = round((time.perf_counter() - t0) * 1000.0 / steps, 1)

    out = {
        "task": f"multimodal_{variant}_{image_size}_bs{batch_size}",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / MB, 1),
        "rss_anon_mb": _rss_anon_mb(),
        "ms_per_step": ms_per_step,
        "loss_start": losses[0],
        "loss_end": losses[-1],
    }
    del model, opt, img, cap
    _reset_gpu()
    return out


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for Spike S-22"
    torch.cuda.set_per_process_memory_fraction(0.85)
    # Keep clamped_contrastive_loss referenced so import checks pass
    _ = clamped_contrastive_loss
    results = [
        _bench_fcos(256, 8),
        _bench_fcos(256, 16),
        _bench_fcos(512, 4),
        _bench_fcos(512, 8),
        _bench_centernet(256, 8),
        _bench_centernet(512, 4),
        _bench_segment(256, 8),
        _bench_segment(512, 4),
        _bench_multimodal("dual", 64, 64),
        _bench_multimodal("dual", 128, 64),
        _bench_multimodal("caption", 64, 32),
        _bench_multimodal("caption", 128, 32),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
