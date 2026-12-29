# pyright: basic, reportMissingImports=false
"""Deterministic fakes for M19 owner units (ADR-0012, ADR-0033)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from stratal.eval.dense_metrics import DetectionEvalMetrics, SegmentationEvalMetrics
from stratal.eval.multimodal_metrics import RetrievalMetrics


def fake_compute_map(
    predictions: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    *,
    num_classes: int,
    **_: Any,
) -> DetectionEvalMetrics:
    total_gt = sum(len(g.get("boxes", [])) for g in ground_truths)
    total_pred = sum(len(p.get("boxes", [])) for p in predictions)
    val = 0.5 if total_gt and total_pred else 0.0
    return DetectionEvalMetrics(
        map_50_95=val * 0.6,
        map_50=val,
        map_75=val * 0.7,
        ar_100=val,
        per_class_ap50={c: val for c in range(num_classes)},
        per_class_ap={c: val * 0.6 for c in range(num_classes)},
        total_gt=total_gt,
        total_pred=total_pred,
    )


def fake_compute_segmentation_metrics(
    pred_masks: Sequence[np.ndarray],
    target_masks: Sequence[np.ndarray],
    *,
    num_classes: int,
    **_: Any,
) -> SegmentationEvalMetrics:
    pixels = int(sum(m.size for m in target_masks))
    return SegmentationEvalMetrics(
        miou=0.5 if pixels else 0.0,
        pixel_accuracy=0.75 if pixels else 0.0,
        mean_class_accuracy=0.6 if pixels else 0.0,
        macro_dice=0.65 if pixels else 0.0,
        per_class_iou={c: 0.5 for c in range(num_classes)},
        per_class_dice={c: 0.65 for c in range(num_classes)},
        total_pixels=pixels,
    )


def fake_compute_retrieval_metrics(
    image_embeds: np.ndarray,
    text_embeds: np.ndarray,
) -> RetrievalMetrics:
    n = int(image_embeds.shape[0])
    return RetrievalMetrics(
        i2t_r1=0.25 if n else 0.0,
        i2t_r5=0.5 if n else 0.0,
        i2t_r10=0.75 if n else 0.0,
        t2i_r1=0.25 if n else 0.0,
        t2i_r5=0.5 if n else 0.0,
        t2i_r10=0.75 if n else 0.0,
        i2t_medr=2.0 if n else 0.0,
        t2i_medr=2.0 if n else 0.0,
        pos_sim_mean=0.6 if n else 0.0,
        neg_sim_mean=0.1 if n else 0.0,
        num_pairs=n,
    )
