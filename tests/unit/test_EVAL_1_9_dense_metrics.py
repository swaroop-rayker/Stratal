# pyright: basic, reportMissingImports=false
"""EVAL-1.9 owner unit contract tests: pure-NumPy COCO mAP and semantic segmentation mIoU."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.torch

from stratal.eval.dense_metrics import compute_map, compute_segmentation_metrics  # noqa: E402
from stratal.testing.fake_m19 import (  # noqa: E402
    fake_compute_map,
    fake_compute_segmentation_metrics,
)


def test_EVAL_1_9_dense_fakes_match_contract() -> None:
    dm = fake_compute_map(
        [{"boxes": [[0, 0, 1, 1]], "scores": [0.9], "labels": [0]}],
        [{"boxes": [[0, 0, 1, 1]], "labels": [0]}],
        num_classes=2,
    )
    assert dm.map_50 == 0.5
    sm = fake_compute_segmentation_metrics(
        [np.zeros((4, 4), dtype=np.int64)],
        [np.zeros((4, 4), dtype=np.int64)],
        num_classes=2,
    )
    assert sm.total_pixels == 16


def test_EVAL_1_9_perfect_detection_gives_map_one() -> None:
    gt = [
        {
            "boxes": np.array([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]]),
            "labels": np.array([0, 1]),
        },
        {"boxes": np.array([[0.2, 0.2, 0.6, 0.6]]), "labels": np.array([0])},
    ]
    preds = [
        {
            "boxes": np.array([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]]),
            "scores": np.array([0.95, 0.88]),
            "labels": np.array([0, 1]),
        },
        {
            "boxes": np.array([[0.2, 0.2, 0.6, 0.6]]),
            "scores": np.array([0.91]),
            "labels": np.array([0]),
        },
    ]
    res = compute_map(preds, gt, num_classes=2)
    assert abs(res.map_50_95 - 1.0) < 1e-5
    assert abs(res.map_50 - 1.0) < 1e-5
    assert abs(res.map_75 - 1.0) < 1e-5
    assert abs(res.ar_100 - 1.0) < 1e-5


def test_EVAL_1_9_partial_overlap_and_false_positive_ap() -> None:
    # Single GT box [0, 0, 1, 1]; one FP (score 0.9) and one TP at IoU=0.6 (score 0.8)
    # At IoU=0.5: ranked [FP, TP] -> precisions [0, 0.5], recalls [0, 1.0] -> AP@50 = 0.5
    # At IoU=0.75: no match -> AP@75 = 0.0
    gt = [{"boxes": np.array([[0.0, 0.0, 1.0, 1.0]]), "labels": np.array([0])}]
    preds = [
        {
            "boxes": np.array([[0.0, 0.0, 0.1, 0.1], [0.0, 0.0, 0.6, 1.0]]),
            "scores": np.array([0.9, 0.8]),
            "labels": np.array([0, 0]),
        }
    ]
    res = compute_map(preds, gt, num_classes=1)
    assert abs(res.map_50 - 0.5) < 1e-5
    assert abs(res.map_75 - 0.0) < 1e-5


def test_EVAL_1_9_segmentation_miou_and_ignore_index() -> None:
    # 2x2 mask: classes {0, 1} plus ignore=255
    # target: [[0, 1], [1, 255]]
    # pred:   [[0, 1], [0, 1]]
    # Valid pixels (3): (0,0)=TP0, (0,1)=TP1, (1,0)=FN1/FP0
    # Class 0: TP=1, FP=1, FN=0 -> IoU=0.5, Dice=2/3
    # Class 1: TP=1, FP=0, FN=1 -> IoU=0.5, Dice=2/3
    target = np.array([[0, 1], [1, 255]], dtype=np.int64)
    pred = np.array([[0, 1], [0, 1]], dtype=np.int64)
    res = compute_segmentation_metrics([pred], [target], num_classes=2, ignore_index=255)
    assert res.total_pixels == 3
    assert abs(res.miou - 0.5) < 1e-5
    assert abs(res.pixel_accuracy - (2.0 / 3.0)) < 1e-5
    assert abs(res.macro_dice - (2.0 / 3.0)) < 1e-5
