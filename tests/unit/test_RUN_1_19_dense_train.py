# pyright: basic, reportMissingImports=false
"""RUN-1.19 tests: FCOS, CenterNet, and Semantic Segmentation end-to-end training & overlays."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from stratal.build.arch_templates import build_template  # noqa: E402
from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.train.config import ModelSpec, TrainConfig  # noqa: E402
from stratal.train.dense_runtime import BoxesMasksDataset, collate_dense, is_dense_spec  # noqa: E402
from stratal.train.dense_train import (  # noqa: E402
    _apply_focal_prior_init,
    _compute_dense_step,
    _evaluate_dense,
)


def _tiny_boxes_dataset(tmp_path: Path, *, load_masks: bool) -> BoxesMasksDataset:
    items = []
    for i in range(4):
        ip = tmp_path / f"img_{i}.png"
        Image.new("RGB", (64, 64), (30 + i * 20, 80, 140)).save(ip)
        mp = None
        if load_masks:
            mp = tmp_path / f"mask_{i}.png"
            m = Image.new("L", (64, 64), 0)
            for y in range(16, 48):
                for x in range(16, 48):
                    m.putpixel((x, y), 1 + (i % 2))
            m.save(mp)
        ann = json.dumps([{"x1": 0.25, "y1": 0.25, "x2": 0.75, "y2": 0.75, "class_id": i % 2}])
        items.append((ip, ann, mp))
    return BoxesMasksDataset(items, image_size=64, load_masks=load_masks)


@pytest.mark.parametrize("head", ["fcos", "centernet"])
def test_RUN_1_19_detection_trains_and_writes_overlay_grid(tmp_path: Path, head: str) -> None:
    res = build_template(
        "detect",
        {
            "task": "detect",
            "backbone": "resnet18",
            "image": 64,
            "fpn": 32,
            "head": head,
            "tower": 1,
            "classes": 2,
        },
    )
    assert res.spec is not None
    assert is_dense_spec(res.spec) == head

    ds = _tiny_boxes_dataset(tmp_path, load_masks=False)
    model = compile_graph_v2(res.spec, {"image": Shape("image", (3, 64, 64))})
    _apply_focal_prior_init(model, head)
    cfg = TrainConfig(
        model=ModelSpec(name="graph", graph=res.spec), epochs=1, batch_size=2, device="cpu"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    images, targets = collate_dense([ds[0], ds[1]])
    loss0, _ = _compute_dense_step(
        model, head, images, targets, image_size=64, num_classes=2, config=cfg
    )
    for _ in range(4):
        opt.zero_grad()
        lt, _ = _compute_dense_step(
            model, head, images, targets, image_size=64, num_classes=2, config=cfg
        )
        lt.backward()
        opt.step()
    loss_end, _ = _compute_dense_step(
        model, head, images, targets, image_size=64, num_classes=2, config=cfg
    )
    assert float(loss_end.detach()) < float(loss0.detach())

    samples_dir = tmp_path / "samples"
    val_m = _evaluate_dense(
        model,
        head,
        ds,
        device="cpu",
        image_size=64,
        classes=["cat", "dog"],
        config=cfg,
        samples_dir=samples_dir,
        sample_step=4,
    )
    assert "val_loss" in val_m and "val_map50" in val_m
    assert (samples_dir / "step-0000004" / "grid.png").is_file()


def test_RUN_1_19_segmentation_trains_and_writes_triptych_grid(tmp_path: Path) -> None:
    res = build_template(
        "detect",
        {
            "task": "segment",
            "backbone": "resnet18",
            "image": 64,
            "fpn": 32,
            "head": "fcos",
            "tower": 1,
            "classes": 2,
        },
    )
    assert res.spec is not None
    assert is_dense_spec(res.spec) == "segment"

    ds = _tiny_boxes_dataset(tmp_path, load_masks=True)
    model = compile_graph_v2(res.spec, {"image": Shape("image", (3, 64, 64))})
    cfg = TrainConfig(
        model=ModelSpec(name="graph", graph=res.spec), epochs=1, batch_size=2, device="cpu"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    images, targets = collate_dense([ds[0], ds[1]])
    loss0, _ = _compute_dense_step(
        model, "segment", images, targets, image_size=64, num_classes=2, config=cfg
    )
    for _ in range(4):
        opt.zero_grad()
        lt, _ = _compute_dense_step(
            model, "segment", images, targets, image_size=64, num_classes=2, config=cfg
        )
        lt.backward()
        opt.step()
    loss_end, _ = _compute_dense_step(
        model, "segment", images, targets, image_size=64, num_classes=2, config=cfg
    )
    assert float(loss_end.detach()) < float(loss0.detach())

    samples_dir = tmp_path / "seg_samples"
    val_m = _evaluate_dense(
        model,
        "segment",
        ds,
        device="cpu",
        image_size=64,
        classes=["cat", "dog"],
        config=cfg,
        samples_dir=samples_dir,
        sample_step=4,
    )
    assert "val_miou" in val_m
    assert (samples_dir / "step-0000004" / "grid.png").is_file()
