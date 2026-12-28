"""Owner unit (EVAL-1.9, ADR-0033): pure-NumPy COCO-style mAP and segmentation mIoU metrics.

Zero PyTorch or pycocotools dependencies so ``api``, ``dev``, and workers can compute and
verify dense-prediction evaluation metrics deterministically.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))


@dataclass(frozen=True)
class DetectionEvalMetrics:
    """COCO-style object detection evaluation summary."""

    map_50_95: float
    map_50: float
    map_75: float
    ar_100: float
    per_class_ap50: dict[int, float]
    per_class_ap: dict[int, float]
    total_gt: int
    total_pred: int

    def to_dict(self, class_names: Sequence[str] | None = None) -> dict[str, Any]:
        names = list(class_names) if class_names is not None else []
        per_class = [
            {
                "class_id": cid,
                "label": names[cid] if 0 <= cid < len(names) else f"class_{cid}",
                "ap_50": round(self.per_class_ap50.get(cid, 0.0), 5),
                "ap_50_95": round(self.per_class_ap.get(cid, 0.0), 5),
            }
            for cid in sorted(self.per_class_ap)
        ]
        return {
            "map_50_95": round(self.map_50_95, 5),
            "map_50": round(self.map_50, 5),
            "map_75": round(self.map_75, 5),
            "ar_100": round(self.ar_100, 5),
            "total_gt": self.total_gt,
            "total_pred": self.total_pred,
            "per_class": per_class,
        }


@dataclass(frozen=True)
class SegmentationEvalMetrics:
    """Semantic segmentation confusion-matrix summary."""

    miou: float
    pixel_accuracy: float
    mean_class_accuracy: float
    macro_dice: float
    per_class_iou: dict[int, float]
    per_class_dice: dict[int, float]
    total_pixels: int

    def to_dict(self, class_names: Sequence[str] | None = None) -> dict[str, Any]:
        names = list(class_names) if class_names is not None else []
        per_class = [
            {
                "class_id": cid,
                "label": (
                    "background"
                    if cid == 0
                    else (names[cid - 1] if 0 <= cid - 1 < len(names) else f"class_{cid}")
                ),
                "iou": round(self.per_class_iou.get(cid, 0.0), 5),
                "dice": round(self.per_class_dice.get(cid, 0.0), 5),
            }
            for cid in sorted(self.per_class_iou)
        ]
        return {
            "miou": round(self.miou, 5),
            "pixel_accuracy": round(self.pixel_accuracy, 5),
            "mean_class_accuracy": round(self.mean_class_accuracy, 5),
            "macro_dice": round(self.macro_dice, 5),
            "total_pixels": self.total_pixels,
            "per_class": per_class,
        }


def compute_map(
    predictions: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    *,
    num_classes: int,
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    max_detections: int = 100,
) -> DetectionEvalMetrics:
    """Compute COCO-style 101-point interpolated mAP@[.50:.95], mAP@50, mAP@75, and AR@100.

    Each element of ``predictions`` has ``{"boxes": (N, 4) xyxy, "scores": (N,), "labels": (N,)}``.
    Each element of ``ground_truths`` has ``{"boxes": (M, 4) xyxy, "labels": (M,)}``
    (optional ``"iscrowd": (M,)`` bool mask).
    """
    raise NotImplementedError("Owner unit: EVAL-1.9 compute_map")


def compute_segmentation_metrics(
    pred_masks: Sequence[np.ndarray],
    target_masks: Sequence[np.ndarray],
    *,
    num_classes: int,
    ignore_index: int = 255,
) -> SegmentationEvalMetrics:
    """Compute confusion matrix, per-class IoU/Dice, mIoU, pixel accuracy, and macro Dice."""
    raise NotImplementedError("Owner unit: EVAL-1.9 compute_segmentation_metrics")
