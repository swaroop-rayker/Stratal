# pyright: basic, reportMissingImports=false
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
_RECALL_POINTS = np.linspace(0.0, 1.0, 101, dtype=np.float64)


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


def _box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if boxes1.size == 0 or boxes2.size == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float64)
    b1 = np.asarray(boxes1, dtype=np.float64)
    b2 = np.asarray(boxes2, dtype=np.float64)
    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[..., 0] * wh[..., 1]
    union = np.maximum(1e-12, area1[:, None] + area2[None, :] - inter)
    return inter / union


def _ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0:
        return 0.0
    # Monotonic non-increasing precision envelope
    mpre = np.maximum.accumulate(precisions[::-1])[::-1]
    ap_vals = np.zeros_like(_RECALL_POINTS)
    for idx, r_thr in enumerate(_RECALL_POINTS):
        matches = recalls >= r_thr
        if np.any(matches):
            ap_vals[idx] = float(mpre[matches][0])
    return float(ap_vals.mean())


def compute_map(
    predictions: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    *,
    num_classes: int,
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    max_detections: int = 100,
) -> DetectionEvalMetrics:
    """Compute COCO-style 101-point interpolated mAP@[.50:.95], mAP@50, mAP@75, and AR@100."""
    n_imgs = len(ground_truths)
    thrs = [float(t) for t in iou_thresholds]
    total_gt = 0
    total_pred = 0

    # Pre-unpack per-image arrays
    gt_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    pred_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n_imgs):
        g = ground_truths[i]
        gb = np.asarray(g.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        gl = np.asarray(g.get("labels", np.zeros((0,))), dtype=np.int64).reshape(-1)
        gc = np.asarray(g.get("iscrowd", np.zeros((len(gl),), dtype=bool)), dtype=bool).reshape(-1)
        gt_data.append((gb, gl, gc))
        total_gt += int((~gc).sum())

        p = predictions[i] if i < len(predictions) else {}
        pb = np.asarray(p.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        ps = np.asarray(p.get("scores", np.zeros((0,))), dtype=np.float64).reshape(-1)
        pl = np.asarray(p.get("labels", np.zeros((0,))), dtype=np.int64).reshape(-1)
        if len(ps) > max_detections:
            order = np.argsort(-ps, kind="stable")[:max_detections]
            pb, ps, pl = pb[order], ps[order], pl[order]
        pred_data.append((pb, ps, pl))
        total_pred += len(ps)

    per_class_ap: dict[int, float] = {}
    per_class_ap50: dict[int, float] = {}
    ap_matrix: list[list[float]] = []
    rec_matrix: list[list[float]] = []

    for cid in range(num_classes):
        # Gather GTs and predictions for this class across images
        cls_gt_count = 0
        gt_by_img: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        cls_preds: list[tuple[float, int, np.ndarray]] = []
        for img_i in range(n_imgs):
            gb, gl, gc = gt_data[img_i]
            gmask = gl == cid
            if np.any(gmask):
                gt_by_img[img_i] = (gb[gmask], gc[gmask])
                cls_gt_count += int((~gc[gmask]).sum())
            pb, ps, pl = pred_data[img_i]
            pmask = pl == cid
            if np.any(pmask):
                for box, score in zip(pb[pmask], ps[pmask], strict=True):
                    cls_preds.append((float(score), img_i, box))

        if cls_gt_count == 0:
            continue

        cls_preds.sort(key=lambda x: -x[0])
        cls_aps: list[float] = []
        cls_recs: list[float] = []

        for thr in thrs:
            matched: dict[int, np.ndarray] = {
                img_i: np.zeros(len(boxes), dtype=bool) for img_i, (boxes, _) in gt_by_img.items()
            }
            tps = np.zeros(len(cls_preds), dtype=np.float64)
            fps = np.zeros(len(cls_preds), dtype=np.float64)

            for p_idx, (_, img_i, pbox) in enumerate(cls_preds):
                if img_i not in gt_by_img:
                    fps[p_idx] = 1.0
                    continue
                gboxes, gcrowd = gt_by_img[img_i]
                ious = _box_iou_np(pbox[None, :], gboxes)[0]
                best_iou = -1.0
                best_g = -1
                for g_i in range(len(gboxes)):
                    if matched[img_i][g_i] and not gcrowd[g_i]:
                        continue
                    if ious[g_i] > best_iou:
                        best_iou = float(ious[g_i])
                        best_g = g_i
                if best_g >= 0 and best_iou >= thr:
                    if not gcrowd[best_g]:
                        matched[img_i][best_g] = True
                        tps[p_idx] = 1.0
                else:
                    fps[p_idx] = 1.0

            tp_cum = np.cumsum(tps)
            fp_cum = np.cumsum(fps)
            recalls = tp_cum / float(cls_gt_count)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            cls_aps.append(_ap_101(recalls, precisions))
            cls_recs.append(float(recalls[-1]) if recalls.size else 0.0)

        ap_matrix.append(cls_aps)
        rec_matrix.append(cls_recs)
        per_class_ap[cid] = float(np.mean(cls_aps))
        idx_50 = next((i for i, t in enumerate(thrs) if abs(t - 0.50) < 1e-6), 0)
        per_class_ap50[cid] = cls_aps[idx_50]

    if not ap_matrix:
        return DetectionEvalMetrics(
            map_50_95=0.0,
            map_50=0.0,
            map_75=0.0,
            ar_100=0.0,
            per_class_ap50={},
            per_class_ap={},
            total_gt=total_gt,
            total_pred=total_pred,
        )

    mat = np.asarray(ap_matrix, dtype=np.float64)
    rmat = np.asarray(rec_matrix, dtype=np.float64)
    idx_50 = next((i for i, t in enumerate(thrs) if abs(t - 0.50) < 1e-6), 0)
    idx_75 = next((i for i, t in enumerate(thrs) if abs(t - 0.75) < 1e-6), idx_50)
    return DetectionEvalMetrics(
        map_50_95=float(mat.mean()),
        map_50=float(mat[:, idx_50].mean()),
        map_75=float(mat[:, idx_75].mean()),
        ar_100=float(rmat.mean()),
        per_class_ap50=per_class_ap50,
        per_class_ap=per_class_ap,
        total_gt=total_gt,
        total_pred=total_pred,
    )


def compute_segmentation_metrics(
    pred_masks: Sequence[np.ndarray],
    target_masks: Sequence[np.ndarray],
    *,
    num_classes: int,
    ignore_index: int = 255,
) -> SegmentationEvalMetrics:
    """Compute confusion matrix, per-class IoU/Dice, mIoU, pixel accuracy, and macro Dice."""
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_pixels = 0
    for pred, tgt in zip(pred_masks, target_masks, strict=True):
        p = np.asarray(pred, dtype=np.int64).reshape(-1)
        t = np.asarray(tgt, dtype=np.int64).reshape(-1)
        valid = (t != ignore_index) & (t >= 0) & (t < num_classes) & (p >= 0) & (p < num_classes)
        pv = p[valid]
        tv = t[valid]
        total_pixels += int(tv.size)
        if tv.size > 0:
            bins = np.bincount(tv * num_classes + pv, minlength=num_classes * num_classes)
            conf += bins.reshape(num_classes, num_classes)

    if total_pixels == 0:
        return SegmentationEvalMetrics(
            miou=0.0,
            pixel_accuracy=0.0,
            mean_class_accuracy=0.0,
            macro_dice=0.0,
            per_class_iou={},
            per_class_dice={},
            total_pixels=0,
        )

    tp = np.diag(conf).astype(np.float64)
    gt_sum = conf.sum(axis=1).astype(np.float64)
    pred_sum = conf.sum(axis=0).astype(np.float64)
    union = gt_sum + pred_sum - tp

    per_class_iou: dict[int, float] = {}
    per_class_dice: dict[int, float] = {}
    class_accs: list[float] = []
    for cid in range(num_classes):
        if union[cid] > 0:
            per_class_iou[cid] = float(tp[cid] / union[cid])
            per_class_dice[cid] = float((2.0 * tp[cid]) / (gt_sum[cid] + pred_sum[cid]))
        if gt_sum[cid] > 0:
            class_accs.append(float(tp[cid] / gt_sum[cid]))

    miou = float(np.mean(list(per_class_iou.values()))) if per_class_iou else 0.0
    macro_dice = float(np.mean(list(per_class_dice.values()))) if per_class_dice else 0.0
    pixel_acc = float(tp.sum() / float(total_pixels))
    mean_cls_acc = float(np.mean(class_accs)) if class_accs else 0.0

    return SegmentationEvalMetrics(
        miou=miou,
        pixel_accuracy=pixel_acc,
        mean_class_accuracy=mean_cls_acc,
        macro_dice=macro_dice,
        per_class_iou=per_class_iou,
        per_class_dice=per_class_dice,
        total_pixels=total_pixels,
    )
