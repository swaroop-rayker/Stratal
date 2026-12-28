"""RUN-1.19 owner unit contract tests: FCOS, CenterNet, NMS, and CE+Dice losses."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from stratal.train.dense_losses import (  # noqa: E402
    assign_fcos_targets,
    box_iou,
    centernet_loss,
    decode_centernet,
    decode_fcos,
    fcos_loss,
    giou_loss,
    nms,
    render_centernet_targets,
    segmentation_ce_dice_loss,
    sigmoid_focal_loss,
)

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="M19 owner unit stub")


@OWNER
def test_RUN_1_19_box_iou_giou_and_nms() -> None:
    b1 = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]])
    b2 = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    iou = box_iou(b1, b2)
    assert torch.allclose(iou.squeeze(1), torch.tensor([1.0, 1.0 / 7.0]), atol=1e-5)

    loss_same = giou_loss(b2, b2)
    assert float(loss_same) < 1e-5
    loss_disjoint = giou_loss(
        torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([[2.0, 2.0, 3.0, 3.0]])
    )
    assert float(loss_disjoint) > 1.0

    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.05, 0.05, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    kept = nms(boxes, scores, iou_threshold=0.5)
    assert kept.tolist() == [0, 2]


@OWNER
def test_RUN_1_19_fcos_assign_loss_and_decode() -> None:
    boxes = [torch.tensor([[0.25, 0.25, 0.50, 0.50]])]
    labels = [torch.tensor([1], dtype=torch.long)]
    feat_shapes = [(16, 16), (8, 8), (4, 4)]
    targets = assign_fcos_targets(
        boxes, labels, feat_shapes=feat_shapes, strides=(8, 16, 32), image_size=128, num_classes=3
    )
    cls_l = [torch.zeros((1, 3, h, w), requires_grad=True) for h, w in feat_shapes]
    box_l = [torch.full((1, 4, h, w), 16.0, requires_grad=True) for h, w in feat_shapes]
    ctr_l = [torch.zeros((1, 1, h, w), requires_grad=True) for h, w in feat_shapes]
    bd = fcos_loss(cls_l, box_l, ctr_l, targets, strides=(8, 16, 32))
    assert bd.num_positives > 0
    assert torch.isfinite(bd.total)
    bd.total.backward()
    assert cls_l[0].grad is not None

    fl = sigmoid_focal_loss(torch.zeros((2, 3)), torch.ones((2, 3)))
    assert fl.shape == (2, 3)

    decoded = decode_fcos(cls_l, box_l, ctr_l, strides=(8, 16, 32), image_size=128, conf_threshold=0.1)
    assert len(decoded) == 1


@OWNER
def test_RUN_1_19_centernet_and_segmentation_losses() -> None:
    boxes = [torch.tensor([[0.25, 0.25, 0.75, 0.75]])]
    labels = [torch.tensor([0], dtype=torch.long)]
    ct = render_centernet_targets(boxes, labels, feat_h=16, feat_w=16, num_classes=2, stride=8)
    assert float(ct.heatmap.max()) == pytest.approx(1.0)
    heat = torch.zeros((1, 2, 16, 16), requires_grad=True)
    wh = torch.full((1, 2, 16, 16), 8.0, requires_grad=True)
    off = torch.zeros((1, 2, 16, 16), requires_grad=True)
    cd = centernet_loss(heat, wh, off, ct)
    assert cd.num_positives == 1
    assert torch.isfinite(cd.total)
    cd.total.backward()

    # High logit at center (8, 8) should decode back near [0.25, 0.25, 0.75, 0.75]
    heat_peak = torch.full((1, 2, 16, 16), -6.0)
    heat_peak[0, 0, 8, 8] = 6.0
    dec = decode_centernet(heat_peak, wh.detach(), off.detach(), conf_threshold=0.5)
    assert len(dec) == 1 and len(dec[0].boxes) == 1

    seg_logits = torch.randn((2, 3, 16, 16), requires_grad=True)
    seg_mask = torch.randint(0, 3, (2, 16, 16))
    seg_mask[0, 0, 0] = 255
    sd = segmentation_ce_dice_loss(seg_logits, seg_mask, ce_weight=1.0, dice_weight=1.0)
    assert torch.isfinite(sd.total)
    sd.total.backward()
