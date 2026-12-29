# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images.
"""Dense prediction runtime helpers (RUN-1.19, ADR-0033 §2):

- ``is_dense_spec`` / ``is_multimodal_spec`` classifiers for v2 graph specs;
- ``BoxesMasksDataset`` & ``collate_dense`` reading normalized boxes and optional masks;
- ``fcos_forward_multilevel`` sharing compiled M16 FCOS towers across ``(P3, P4, P5)``;
- Pure-Pillow SCR-04 preview renderers (detection boxes, segmentation triptychs,
  CLIP retrieval cards, and captioner image+text cards).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from stratal.build.spec_v2 import GraphSpecV2
from stratal.train.data import to_tensor

# Fixed categorical RGB palette for boxes & masks (never relies on raw hex outside tokens)
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (90, 169, 245),
    (242, 158, 76),
    (60, 196, 180),
    (229, 138, 214),
    (163, 211, 92),
    (183, 156, 255),
    (240, 210, 100),
    (244, 115, 123),
)


def is_dense_spec(spec: GraphSpecV2 | None) -> str | None:
    """Return ``'fcos'``, ``'centernet'``, or ``'segment'`` for dense ``detect`` specs."""
    if spec is None:
        return None
    if spec.template is not None and spec.template.id == "detect":
        params = spec.template.params or {}
        task = str(params.get("task", "detect"))
        if task == "segment":
            return "segment"
        if task == "detect":
            head = str(params.get("head", "fcos"))
            return "centernet" if head == "centernet" else "fcos"
        return None
    if "masks" in spec.outputs and "p4_feat" in spec.outputs:
        return "segment"
    if "cls" in spec.outputs and "boxes" in spec.outputs and "centerness" in spec.outputs:
        return "fcos"
    if "heat" in spec.outputs and "wh" in spec.outputs and "off" in spec.outputs:
        return "centernet"
    return None


def is_multimodal_spec(spec: GraphSpecV2 | None) -> str | None:
    """Return ``'dual'``, ``'caption'``, or ``'hybrid'`` for ``multimodal`` specs, else ``None``."""
    if spec is None:
        return None
    if spec.template is not None and spec.template.id == "multimodal":
        variant = str((spec.template.params or {}).get("variant", "dual"))
        if variant == "hybrid":
            return "hybrid"
        return "caption" if variant == "caption" else "dual"
    return None


def fcos_tower_depth(model: Any) -> int:
    """Infer compiled FCOS tower conv count from ``model.nodes``."""
    nodes = getattr(model, "nodes", None)
    if nodes is None:
        return 0
    depth = 0
    while f"cls_c{depth}" in nodes:
        depth += 1
    return depth


def _apply_fcos_head(
    model: Any, feat: torch.Tensor, depth: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nodes = model.nodes
    c = feat
    b = feat
    for ti in range(depth):
        c = nodes[f"cls_a{ti}"](nodes[f"cls_g{ti}"](nodes[f"cls_c{ti}"](c)))
        b = nodes[f"box_a{ti}"](nodes[f"box_g{ti}"](nodes[f"box_c{ti}"](b)))
    return nodes["cls_out"](c), nodes["box_out"](b), nodes["ctr_out"](b)


def fcos_forward_multilevel(
    model: Any, image_tensor: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Run compiled M16 FCOS graph and share its head across ``(P3, P4, P5)`` (0 extra params)."""
    outs = model({"image": image_tensor})
    depth = fcos_tower_depth(model)
    cls_list = [outs["cls"]]
    box_list = [outs["boxes"]]
    ctr_list = [outs["centerness"]]
    for feat_key in ("p4_feat", "p5_feat"):
        if feat_key in outs:
            c_l, b_l, t_l = _apply_fcos_head(model, outs[feat_key], depth)
            cls_list.append(c_l)
            box_list.append(b_l)
            ctr_list.append(t_l)
    return cls_list, box_list, ctr_list


class BoxesMasksDataset(Dataset):
    """Dataset for ``boxes_masks`` splits yielding square RGB images + normalized boxes/masks."""

    def __init__(
        self,
        items: Sequence[tuple[Path, str, Path | None]],
        *,
        image_size: int = 256,
        load_masks: bool = False,
    ) -> None:
        self.items = list(items)
        self.image_size = int(image_size)
        self.load_masks = bool(load_masks)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        img_path, ann_json, mask_path = self.items[index]
        sz = self.image_size
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR)
            img_t = to_tensor(rgb)

        raw_boxes = json.loads(ann_json) if ann_json else []
        boxes_coords: list[list[float]] = []
        labels: list[int] = []
        iscrowd: list[bool] = []
        for b in raw_boxes:
            boxes_coords.append([float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])])
            labels.append(int(b["class_id"]))
            iscrowd.append(bool(b.get("iscrowd", False)))

        out: dict[str, Any] = {
            "image": img_t,
            "boxes": (
                torch.tensor(boxes_coords, dtype=torch.float32)
                if boxes_coords
                else torch.zeros((0, 4), dtype=torch.float32)
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.bool),
        }
        if self.load_masks:
            if mask_path is not None and mask_path.is_file():
                with Image.open(mask_path) as m_im:
                    m_resized = m_im.convert("L").resize((sz, sz), Image.Resampling.NEAREST)
                    out["mask"] = torch.from_numpy(np.array(m_resized, dtype=np.int64))
            else:
                out["mask"] = torch.zeros((sz, sz), dtype=torch.long)
        return out


def collate_dense(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collate variable-count box lists alongside stacked image (and optional mask) tensors."""
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets: dict[str, Any] = {
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "iscrowd": [b["iscrowd"] for b in batch],
    }
    if "mask" in batch[0]:
        targets["masks"] = torch.stack([b["mask"] for b in batch], dim=0)
    return images, targets


def _atomic_save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = (tensor.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(
        np.uint8
    )
    return Image.fromarray(arr, mode="RGB")


def draw_detection_overlay(
    image: Image.Image,
    *,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_labels: np.ndarray,
    class_names: Sequence[str],
    gt_boxes: np.ndarray | None = None,
) -> Image.Image:
    """Draw predicted boxes (solid + label/score) over optional GT boxes (green dashed)."""
    canvas = image.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    if gt_boxes is not None:
        for bx in gt_boxes:
            x1, y1, x2, y2 = float(bx[0]) * w, float(bx[1]) * h, float(bx[2]) * w, float(bx[3]) * h
            draw.rectangle([x1, y1, x2, y2], outline=(63, 185, 127), width=2)
    for bx, sc, cid in zip(pred_boxes, pred_scores, pred_labels, strict=True):
        x1, y1, x2, y2 = float(bx[0]) * w, float(bx[1]) * h, float(bx[2]) * w, float(bx[3]) * h
        color = _PALETTE[int(cid) % len(_PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        name = class_names[int(cid)] if 0 <= int(cid) < len(class_names) else f"c{int(cid)}"
        tag = f"{name} {float(sc):.2f}"
        draw.rectangle([x1, max(0, y1 - 12), min(w, x1 + len(tag) * 6 + 4), y1], fill=color)
        draw.text((x1 + 2, max(0, y1 - 11)), tag, fill=(14, 17, 22))
    return canvas


def colorize_mask(mask: np.ndarray) -> Image.Image:
    """Colorize an ``(H, W)`` integer semantic mask (0 = dark background, 1..C = palette)."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid in np.unique(mask):
        if cid <= 0 or cid == 255:
            continue
        rgb[mask == cid] = _PALETTE[(int(cid) - 1) % len(_PALETTE)]
    return Image.fromarray(rgb, mode="RGB")


def draw_segmentation_triptych(
    image: Image.Image,
    *,
    gt_mask: np.ndarray | None,
    pred_mask: np.ndarray,
    alpha: float = 0.48,
) -> Image.Image:
    """Render Image | GT overlay | Predicted overlay triptych."""
    base = image.convert("RGB")
    w, h = base.size
    pred_col = colorize_mask(pred_mask).resize((w, h), Image.Resampling.NEAREST)
    pred_blend = Image.blend(base, pred_col, alpha)
    if gt_mask is None:
        return pred_blend
    gt_col = colorize_mask(gt_mask).resize((w, h), Image.Resampling.NEAREST)
    gt_blend = Image.blend(base, gt_col, alpha)
    trip = Image.new("RGB", (w * 3, h), (14, 17, 22))
    trip.paste(base, (0, 0))
    trip.paste(gt_blend, (w, 0))
    trip.paste(pred_blend, (w * 2, 0))
    return trip


def save_sample_tiles(tiles: Sequence[Image.Image], sample_dir: Path) -> None:
    """Save individual tiles ``0.png..3.png`` plus combined ``grid.png`` (M14/M18 format)."""
    if not tiles:
        return
    sample_dir.mkdir(parents=True, exist_ok=True)
    for idx, tile in enumerate(tiles[:4]):
        _atomic_save_png(tile, sample_dir / f"{idx}.png")
    tw, th = tiles[0].size
    cols = 2 if len(tiles) >= 2 else 1
    rows = 2 if len(tiles) > 2 else 1
    grid = Image.new("RGB", (cols * tw, rows * th), (14, 17, 22))
    for idx, tile in enumerate(tiles[:4]):
        r, c = divmod(idx, cols)
        grid.paste(tile.resize((tw, th)), (c * tw, r * th))
    _atomic_save_png(grid, sample_dir / "grid.png")


def draw_caption_tile(image: Image.Image, *, pred_text: str, ref_text: str) -> Image.Image:
    """Render an image tile with predicted and reference caption footer lines."""
    base = image.convert("RGB").resize((256, 256))
    canvas = Image.new("RGB", (256, 304), (14, 17, 22))
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 260), f"Pred: {pred_text[:34]}", fill=(230, 233, 239))
    draw.text((6, 280), f"Ref:  {ref_text[:34]}", fill=(169, 177, 191))
    return canvas


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return _tensor_to_pil(tensor)
