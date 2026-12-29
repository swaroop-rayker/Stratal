# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images.
"""Owner unit (RUN-1.19, ADR-0033): dense detection & semantic segmentation losses and decoding.

Pure-PyTorch implementations (zero torchvision dependency) for:
- Box IoU & Generalized IoU (GIoU) loss;
- Sigmoid Focal Loss (FCOS) & penalty-reduced Gaussian Focal Loss (CenterNet);
- FCOS multi-level (P3-P5) target assignment, loss, and pure-PyTorch class-wise NMS decoding;
- CenterNet P3 Gaussian heatmap rendering, loss, and 3x3 max-pool peak decoding;
- Semantic segmentation Cross-Entropy + Soft Multi-Class Dice loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FcosTargets:
    """Per-level FCOS dense targets aligned to ``(P3, P4, P5)`` feature maps."""

    cls_targets: list[torch.Tensor]  # each (B, H, W) int64 in {-1: bg, 0..C-1: class}
    reg_targets: list[torch.Tensor]  # each (B, 4, H, W) float32 (l, t, r, b) in pixels
    ctr_targets: list[torch.Tensor]  # each (B, 1, H, W) float32 in [0, 1]


@dataclass(frozen=True)
class CenterNetTargets:
    """CenterNet P3 heatmap, width/height, and sub-pixel offset targets."""

    heatmap: torch.Tensor  # (B, C, H, W) float32 in [0, 1]
    wh: torch.Tensor  # (B, 2, H, W) float32
    offset: torch.Tensor  # (B, 2, H, W) float32
    mask: torch.Tensor  # (B, 1, H, W) bool (True at GT centers)


@dataclass(frozen=True)
class DenseLossBreakdown:
    """Total dense detection loss and named scalar components."""

    total: torch.Tensor
    components: dict[str, torch.Tensor]
    num_positives: int


@dataclass(frozen=True)
class SegLossBreakdown:
    """Total semantic segmentation loss (CE + Soft Dice)."""

    total: torch.Tensor
    ce_loss: torch.Tensor
    dice_loss: torch.Tensor


@dataclass(frozen=True)
class DetectionResult:
    """Decoded detections for a single image in normalized ``[0, 1]`` coordinates."""

    boxes: torch.Tensor  # (K, 4) xyxy in [0, 1]
    scores: torch.Tensor  # (K,)
    labels: torch.Tensor  # (K,) int64


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between ``boxes1`` ``(N, 4)`` and ``boxes2`` ``(M, 4)`` in xyxy."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros(
            (boxes1.shape[0], boxes2.shape[0]), device=boxes1.device, dtype=boxes1.dtype
        )
    b1 = boxes1.float()
    b2 = boxes2.float()
    area1 = (b1[:, 2] - b1[:, 0]).clamp_min(0.0) * (b1[:, 3] - b1[:, 1]).clamp_min(0.0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp_min(0.0) * (b2[:, 3] - b2[:, 1]).clamp_min(0.0)
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = (area1[:, None] + area2[None, :] - inter).clamp_min(1e-7)
    return inter / union


def giou_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Element-wise Generalized IoU loss ``1 - GIoU`` over matched ``(N, 4)`` xyxy boxes."""
    if pred_boxes.numel() == 0:
        return pred_boxes.sum() * 0.0
    p = pred_boxes.float()
    t = target_boxes.float()
    px1, py1, px2, py2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    tx1, ty1, tx2, ty2 = t[:, 0], t[:, 1], t[:, 2], t[:, 3]

    p_area = (px2 - px1).clamp_min(0.0) * (py2 - py1).clamp_min(0.0)
    t_area = (tx2 - tx1).clamp_min(0.0) * (ty2 - ty1).clamp_min(0.0)

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
    union = (p_area + t_area - inter).clamp_min(1e-7)
    iou = inter / union

    cx1 = torch.minimum(px1, tx1)
    cy1 = torch.minimum(py1, ty1)
    cx2 = torch.maximum(px2, tx2)
    cy2 = torch.maximum(py2, ty2)
    c_area = ((cx2 - cx1).clamp_min(0.0) * (cy2 - cy1).clamp_min(0.0)).clamp_min(1e-7)

    giou = iou - (c_area - union) / c_area
    losses = 1.0 - giou
    if weight is not None:
        w = weight.float().reshape(-1)
        return (losses * w).sum() / w.sum().clamp_min(1e-6)
    return losses.mean()


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Unreduced Sigmoid Focal Loss for binary/one-hot multi-label classification targets."""
    log_f = logits.float()
    tgt_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(log_f, tgt_f, reduction="none")
    prob = torch.sigmoid(log_f)
    p_t = prob * tgt_f + (1.0 - prob) * (1.0 - tgt_f)
    alpha_t = alpha * tgt_f + (1.0 - alpha) * (1.0 - tgt_f)
    return alpha_t * ((1.0 - p_t).clamp_min(1e-6) ** gamma) * bce


def _fcos_size_ranges(num_levels: int, image_size: int) -> list[tuple[float, float]]:
    scale = float(image_size) / 512.0
    if num_levels == 1:
        return [(0.0, float("inf"))]
    if num_levels == 2:
        return [(0.0, 96.0 * scale), (96.0 * scale, float("inf"))]
    return [(0.0, 64.0 * scale), (64.0 * scale, 128.0 * scale), (128.0 * scale, float("inf"))]


def assign_fcos_targets(
    boxes_list: list[torch.Tensor],
    labels_list: list[torch.Tensor],
    *,
    feat_shapes: list[tuple[int, int]],
    strides: tuple[int, ...] = (8, 16, 32),
    image_size: int = 512,
    num_classes: int = 80,
) -> FcosTargets:
    """Assign normalized xyxy GT boxes to multi-level FCOS grid locations."""
    bsz = len(boxes_list)
    device = boxes_list[0].device if bsz > 0 else torch.device("cpu")
    ranges = _fcos_size_ranges(len(feat_shapes), image_size)

    cls_targets = [
        torch.full((bsz, h, w), -1, dtype=torch.long, device=device) for h, w in feat_shapes
    ]
    reg_targets = [
        torch.zeros((bsz, 4, h, w), dtype=torch.float32, device=device) for h, w in feat_shapes
    ]
    ctr_targets = [
        torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=device) for h, w in feat_shapes
    ]

    for b in range(bsz):
        gt_norm = boxes_list[b].float()
        gt_lbl = labels_list[b].long()
        if gt_norm.numel() == 0:
            continue
        gt_px = gt_norm * float(image_size)
        gt_areas = (gt_px[:, 2] - gt_px[:, 0]).clamp_min(1e-4) * (
            gt_px[:, 3] - gt_px[:, 1]
        ).clamp_min(1e-4)
        num_gt = gt_px.shape[0]
        assigned_gt = torch.zeros(num_gt, dtype=torch.bool, device=device)

        for lvl, ((fh, fw), stride, (r_min, r_max)) in enumerate(
            zip(feat_shapes, strides, ranges, strict=True)
        ):
            ys = (torch.arange(fh, device=device, dtype=torch.float32) + 0.5) * float(stride)
            xs = (torch.arange(fw, device=device, dtype=torch.float32) + 0.5) * float(stride)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)

            # (H, W, G)
            left = gx[:, :, None] - gt_px[None, None, :, 0]
            top = gy[:, :, None] - gt_px[None, None, :, 1]
            right = gt_px[None, None, :, 2] - gx[:, :, None]
            bottom = gt_px[None, None, :, 3] - gy[:, :, None]
            ltrb = torch.stack([left, top, right, bottom], dim=-1)  # (H, W, G, 4)

            inside = ltrb.min(dim=-1).values > 0.0
            max_dist = ltrb.max(dim=-1).values
            in_range = (max_dist >= r_min) & (max_dist <= r_max)
            valid = inside & in_range

            if not valid.any():
                continue

            areas_grid = gt_areas[None, None, :].expand(fh, fw, num_gt).clone()
            areas_grid[~valid] = float("inf")
            min_area, min_idx = areas_grid.min(dim=-1)  # (H, W)
            pos_mask = torch.isfinite(min_area)

            if pos_mask.any():
                matched = min_idx[pos_mask]
                assigned_gt[matched] = True
                cls_targets[lvl][b][pos_mask] = gt_lbl[matched].clamp(0, num_classes - 1)
                py, px = pos_mask.nonzero(as_tuple=True)
                sel_ltrb = ltrb[py, px, matched]  # (P, 4)
                reg_targets[lvl][b, :, py, px] = sel_ltrb.T
                lr_min = torch.minimum(sel_ltrb[:, 0], sel_ltrb[:, 2])
                lr_max = torch.maximum(sel_ltrb[:, 0], sel_ltrb[:, 2]).clamp_min(1e-6)
                tb_min = torch.minimum(sel_ltrb[:, 1], sel_ltrb[:, 3])
                tb_max = torch.maximum(sel_ltrb[:, 1], sel_ltrb[:, 3]).clamp_min(1e-6)
                ctr = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max))
                ctr_targets[lvl][b, 0, py, px] = ctr

        # Fallback: ensure every tiny GT box gets at least its center cell on P3
        unassigned = (~assigned_gt).nonzero(as_tuple=True)[0]
        if unassigned.numel() > 0:
            fh0, fw0 = feat_shapes[0]
            s0 = float(strides[0])
            for gi in unassigned.tolist():
                x1, y1, x2, y2 = gt_px[gi].tolist()
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                ix = max(0, min(fw0 - 1, int(cx / s0)))
                iy = max(0, min(fh0 - 1, int(cy / s0)))
                px_c = (ix + 0.5) * s0
                py_c = (iy + 0.5) * s0
                l_v = max(px_c - x1, 1.0)
                t_v = max(py_c - y1, 1.0)
                r_v = max(x2 - px_c, 1.0)
                b_v = max(y2 - py_c, 1.0)
                cls_targets[0][b, iy, ix] = int(gt_lbl[gi].item())
                reg_targets[0][b, :, iy, ix] = torch.tensor(
                    [l_v, t_v, r_v, b_v], device=device, dtype=torch.float32
                )
                ctr_val = math.sqrt(
                    (min(l_v, r_v) / max(l_v, r_v)) * (min(t_v, b_v) / max(t_v, b_v))
                )
                ctr_targets[0][b, 0, iy, ix] = ctr_val

    return FcosTargets(cls_targets=cls_targets, reg_targets=reg_targets, ctr_targets=ctr_targets)


def fcos_loss(
    cls_logits: list[torch.Tensor],
    box_preds: list[torch.Tensor],
    ctr_logits: list[torch.Tensor],
    targets: FcosTargets,
    *,
    strides: tuple[int, ...] = (8, 16, 32),
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> DenseLossBreakdown:
    """Compute FCOS Focal + centerness-weighted GIoU + BCE centerness loss across P3-P5."""
    device = cls_logits[0].device
    total_pos = 0
    cls_sum = torch.zeros((), device=device, dtype=torch.float32)
    box_terms: list[torch.Tensor] = []
    box_weights: list[torch.Tensor] = []
    ctr_terms: list[torch.Tensor] = []

    for lvl, (cl, bp, ct, stride) in enumerate(
        zip(cls_logits, box_preds, ctr_logits, strides, strict=True)
    ):
        cls_t = targets.cls_targets[lvl].to(device)  # (B, H, W)
        reg_t = targets.reg_targets[lvl].to(device)  # (B, 4, H, W)
        ctr_t = targets.ctr_targets[lvl].to(device)  # (B, 1, H, W)
        pos_mask = cls_t >= 0
        n_pos = int(pos_mask.sum().item())
        total_pos += n_pos

        one_hot = torch.zeros_like(cl, dtype=torch.float32)
        if n_pos > 0:
            pb, py, px = pos_mask.nonzero(as_tuple=True)
            one_hot[pb, cls_t[pb, py, px], py, px] = 1.0
        cls_sum = cls_sum + sigmoid_focal_loss(cl, one_hot, alpha=alpha, gamma=gamma).sum()

        if n_pos > 0:
            pb, py, px = pos_mask.nonzero(as_tuple=True)
            # Positive predicted distances (l, t, r, b) in pixels
            pred_ltrb = F.softplus(bp[pb, :, py, px].float()) * float(stride)
            tgt_ltrb = reg_t[pb, :, py, px].float()
            # Centered coordinates: box = (-l, -t, +r, +b) gives identical GIoU as shifted xyxy
            pred_xyxy = torch.stack(
                [-pred_ltrb[:, 0], -pred_ltrb[:, 1], pred_ltrb[:, 2], pred_ltrb[:, 3]], dim=-1
            )
            tgt_xyxy = torch.stack(
                [-tgt_ltrb[:, 0], -tgt_ltrb[:, 1], tgt_ltrb[:, 2], tgt_ltrb[:, 3]], dim=-1
            )
            w_ctr = ctr_t[pb, 0, py, px].float()
            box_terms.append(giou_loss(pred_xyxy, tgt_xyxy, weight=w_ctr) * w_ctr.sum())
            box_weights.append(w_ctr.sum())

            pred_ctr = ct[pb, 0, py, px].float()
            ctr_terms.append(F.binary_cross_entropy_with_logits(pred_ctr, w_ctr, reduction="sum"))

    denom = float(max(total_pos, 1))
    loss_cls = cls_sum / denom
    if box_terms:
        w_sum = sum(box_weights[1:], box_weights[0]).clamp_min(1e-6)
        loss_box = sum(box_terms[1:], box_terms[0]) / w_sum
        loss_ctr = sum(ctr_terms[1:], ctr_terms[0]) / denom
    else:
        zero = cls_logits[0].sum() * 0.0
        loss_box = zero
        loss_ctr = zero

    total = loss_cls + loss_box + loss_ctr
    return DenseLossBreakdown(
        total=total,
        components={"cls": loss_cls, "box": loss_box, "ctr": loss_ctr},
        num_positives=total_pos,
    )


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Pure-PyTorch greedy non-maximum suppression returning kept indices (descending score)."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[i : i + 1], boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


@torch.no_grad()
def decode_fcos(
    cls_logits: list[torch.Tensor],
    box_preds: list[torch.Tensor],
    ctr_logits: list[torch.Tensor],
    *,
    strides: tuple[int, ...] = (8, 16, 32),
    image_size: int = 512,
    conf_threshold: float = 0.25,
    nms_iou: float = 0.5,
    max_detections: int = 100,
) -> list[DetectionResult]:
    """Decode multi-level FCOS outputs with class-wise NMS into normalized xyxy boxes."""
    bsz = cls_logits[0].shape[0]
    device = cls_logits[0].device
    results: list[DetectionResult] = []
    inv_sz = 1.0 / float(max(image_size, 1))

    for b in range(bsz):
        all_boxes: list[torch.Tensor] = []
        all_scores: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for cl, bp, ct, stride in zip(cls_logits, box_preds, ctr_logits, strides, strict=True):
            cls_p = torch.sigmoid(cl[b].float())  # (C, H, W)
            ctr_p = torch.sigmoid(ct[b, 0].float())  # (H, W)
            scores = torch.sqrt((cls_p * ctr_p[None, :, :]).clamp_min(0.0))  # (C, H, W)
            keep_mask = scores >= conf_threshold
            if not keep_mask.any():
                continue
            kc, ky, kx = keep_mask.nonzero(as_tuple=True)
            k_scores = scores[kc, ky, kx]
            ltrb = F.softplus(bp[b, :, ky, kx].float().T) * float(stride)  # (K, 4)
            cx = (kx.float() + 0.5) * float(stride)
            cy = (ky.float() + 0.5) * float(stride)
            x1 = ((cx - ltrb[:, 0]) * inv_sz).clamp(0.0, 1.0)
            y1 = ((cy - ltrb[:, 1]) * inv_sz).clamp(0.0, 1.0)
            x2 = ((cx + ltrb[:, 2]) * inv_sz).clamp(0.0, 1.0)
            y2 = ((cy + ltrb[:, 3]) * inv_sz).clamp(0.0, 1.0)
            valid_wh = (x2 > x1) & (y2 > y1)
            if not valid_wh.any():
                continue
            all_boxes.append(torch.stack([x1, y1, x2, y2], dim=-1)[valid_wh])
            all_scores.append(k_scores[valid_wh])
            all_labels.append(kc[valid_wh].long())

        if not all_boxes:
            results.append(
                DetectionResult(
                    boxes=torch.zeros((0, 4), device=device),
                    scores=torch.zeros((0,), device=device),
                    labels=torch.zeros((0,), dtype=torch.long, device=device),
                )
            )
            continue

        boxes_cat = torch.cat(all_boxes, dim=0)
        scores_cat = torch.cat(all_scores, dim=0)
        labels_cat = torch.cat(all_labels, dim=0)

        # Standard pre-NMS top-K cap (guards against untrained step-0 logit floods)
        pre_nms_topk = max(1000, max_detections * 10)
        if scores_cat.numel() > pre_nms_topk:
            top_scores, top_idx = torch.topk(scores_cat, pre_nms_topk)
            boxes_cat = boxes_cat[top_idx]
            scores_cat = top_scores
            labels_cat = labels_cat[top_idx]

        # Class-wise NMS via coordinate offset (standard fast Batched-NMS trick)
        offsets = labels_cat.float() * 2.0
        kept = nms(boxes_cat + offsets[:, None], scores_cat, nms_iou)[:max_detections]
        results.append(
            DetectionResult(
                boxes=boxes_cat[kept],
                scores=scores_cat[kept],
                labels=labels_cat[kept],
            )
        )
    return results


def _gaussian_radius(box_h: float, box_w: float, min_overlap: float = 0.7) -> int:
    a1 = 1.0
    b1 = box_h + box_w
    c1 = box_w * box_h * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (box_h + box_w)
    c2 = (1.0 - min_overlap) * box_w * box_h
    sq2 = math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (box_h + box_w)
    c3 = (min_overlap - 1.0) * box_w * box_h
    sq3 = math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))
    r3 = (b3 + sq3) / (2.0 * a3)
    return max(0, int(min(r1, r2, r3)))


def render_centernet_targets(
    boxes_list: list[torch.Tensor],
    labels_list: list[torch.Tensor],
    *,
    feat_h: int,
    feat_w: int,
    num_classes: int,
    stride: int = 8,
) -> CenterNetTargets:
    """Render per-class 2-D Gaussian center heatmaps, sizes, and sub-pixel offsets."""
    bsz = len(boxes_list)
    device = boxes_list[0].device if bsz > 0 else torch.device("cpu")
    heatmap = torch.zeros((bsz, num_classes, feat_h, feat_w), dtype=torch.float32, device=device)
    wh = torch.zeros((bsz, 2, feat_h, feat_w), dtype=torch.float32, device=device)
    offset = torch.zeros((bsz, 2, feat_h, feat_w), dtype=torch.float32, device=device)
    mask = torch.zeros((bsz, 1, feat_h, feat_w), dtype=torch.bool, device=device)

    for b in range(bsz):
        gt_norm = boxes_list[b].float()
        gt_lbl = labels_list[b].long()
        for gi in range(gt_norm.shape[0]):
            x1 = float(gt_norm[gi, 0].item()) * feat_w
            y1 = float(gt_norm[gi, 1].item()) * feat_h
            x2 = float(gt_norm[gi, 2].item()) * feat_w
            y2 = float(gt_norm[gi, 3].item()) * feat_h
            bw, bh = max(x2 - x1, 1e-4), max(y2 - y1, 1e-4)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            ix = max(0, min(feat_w - 1, int(cx)))
            iy = max(0, min(feat_h - 1, int(cy)))
            cls_id = max(0, min(num_classes - 1, int(gt_lbl[gi].item())))

            radius = _gaussian_radius(bh, bw)
            sigma = max((2 * radius + 1) / 6.0, 1e-4)
            y0, y1_g = max(0, iy - radius), min(feat_h, iy + radius + 1)
            x0, x1_g = max(0, ix - radius), min(feat_w, ix + radius + 1)
            gy = torch.arange(y0, y1_g, device=device, dtype=torch.float32)[:, None] - float(iy)
            gx = torch.arange(x0, x1_g, device=device, dtype=torch.float32)[None, :] - float(ix)
            g = torch.exp(-(gx * gx + gy * gy) / (2.0 * sigma * sigma))
            heatmap[b, cls_id, y0:y1_g, x0:x1_g] = torch.maximum(
                heatmap[b, cls_id, y0:y1_g, x0:x1_g], g
            )
            heatmap[b, cls_id, iy, ix] = 1.0
            wh[b, 0, iy, ix] = bw
            wh[b, 1, iy, ix] = bh
            offset[b, 0, iy, ix] = cx - float(ix)
            offset[b, 1, iy, ix] = cy - float(iy)
            mask[b, 0, iy, ix] = True

    return CenterNetTargets(heatmap=heatmap, wh=wh, offset=offset, mask=mask)


def centernet_loss(
    heat_logits: torch.Tensor,
    wh_pred: torch.Tensor,
    off_pred: torch.Tensor,
    targets: CenterNetTargets,
    *,
    wh_weight: float = 0.1,
    off_weight: float = 1.0,
) -> DenseLossBreakdown:
    """Compute CenterNet penalty-reduced Focal Loss + masked L1 for wh and offset."""
    device = heat_logits.device
    gt_heat = targets.heatmap.to(device)
    gt_wh = targets.wh.to(device)
    gt_off = targets.offset.to(device)
    pos_mask = targets.mask.to(device)

    pred = torch.sigmoid(heat_logits.float()).clamp(1e-4, 1.0 - 1e-4)
    pos_inds = gt_heat.eq(1.0)
    neg_inds = ~pos_inds
    neg_weights = torch.pow(1.0 - gt_heat, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_inds.float()
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_inds.float()
    n_pos = int(pos_inds.sum().item())
    denom = float(max(n_pos, 1))
    loss_heat = (pos_loss.sum() + neg_loss.sum()) / denom

    if pos_mask.any():
        m2 = pos_mask.expand_as(wh_pred)
        loss_wh = F.l1_loss(F.softplus(wh_pred.float())[m2], gt_wh.float()[m2], reduction="mean")
        loss_off = F.l1_loss(off_pred.float()[m2], gt_off.float()[m2], reduction="mean")
    else:
        zero = heat_logits.sum() * 0.0
        loss_wh = zero
        loss_off = zero

    total = loss_heat + wh_weight * loss_wh + off_weight * loss_off
    return DenseLossBreakdown(
        total=total,
        components={"heat": loss_heat, "wh": loss_wh, "off": loss_off},
        num_positives=n_pos,
    )


@torch.no_grad()
def decode_centernet(
    heat_logits: torch.Tensor,
    wh_pred: torch.Tensor,
    off_pred: torch.Tensor,
    *,
    conf_threshold: float = 0.25,
    max_detections: int = 100,
) -> list[DetectionResult]:
    """Decode CenterNet P3 maps via 3x3 max-pool peak extraction into normalized xyxy boxes."""
    bsz, _c_dim, fh, fw = heat_logits.shape
    device = heat_logits.device
    heat = torch.sigmoid(heat_logits.float())
    hmax = F.max_pool2d(heat, kernel_size=3, stride=1, padding=1)
    peaks = heat * (heat == hmax).float()
    wh_pos = F.softplus(wh_pred.float())

    results: list[DetectionResult] = []
    for b in range(bsz):
        flat = peaks[b].reshape(-1)
        k = min(max_detections, flat.numel())
        top_scores, top_idx = torch.topk(flat, k)
        keep = top_scores >= conf_threshold
        top_scores = top_scores[keep]
        top_idx = top_idx[keep]
        if top_idx.numel() == 0:
            results.append(
                DetectionResult(
                    boxes=torch.zeros((0, 4), device=device),
                    scores=torch.zeros((0,), device=device),
                    labels=torch.zeros((0,), dtype=torch.long, device=device),
                )
            )
            continue
        hw = fh * fw
        cls_ids = top_idx // hw
        rem = top_idx % hw
        ys = rem // fw
        xs = rem % fw
        ox = off_pred[b, 0, ys, xs].float()
        oy = off_pred[b, 1, ys, xs].float()
        bw = wh_pos[b, 0, ys, xs]
        bh = wh_pos[b, 1, ys, xs]
        cx = xs.float() + ox
        cy = ys.float() + oy
        x1 = ((cx - 0.5 * bw) / float(fw)).clamp(0.0, 1.0)
        y1 = ((cy - 0.5 * bh) / float(fh)).clamp(0.0, 1.0)
        x2 = ((cx + 0.5 * bw) / float(fw)).clamp(0.0, 1.0)
        y2 = ((cy + 0.5 * bh) / float(fh)).clamp(0.0, 1.0)
        valid = (x2 > x1) & (y2 > y1)
        results.append(
            DetectionResult(
                boxes=torch.stack([x1, y1, x2, y2], dim=-1)[valid],
                scores=top_scores[valid],
                labels=cls_ids[valid].long(),
            )
        )
    return results


def segmentation_ce_dice_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    ce_weight: float = 1.0,
    dice_weight: float = 1.0,
    ignore_index: int = 255,
) -> SegLossBreakdown:
    """Compute Cross-Entropy + Soft Multi-Class Dice loss over ``(B, C, H, W)`` logits."""
    log_f = logits.float()
    tgt = target_mask.long()
    valid = tgt != ignore_index
    if not valid.any():
        zero = log_f.sum() * 0.0
        return SegLossBreakdown(total=zero, ce_loss=zero, dice_loss=zero)

    ce = F.cross_entropy(log_f, tgt, ignore_index=ignore_index)

    num_classes = log_f.shape[1]
    probs = F.softmax(log_f, dim=1)
    safe_tgt = tgt.clamp(0, num_classes - 1)
    one_hot = F.one_hot(safe_tgt, num_classes=num_classes).permute(0, 3, 1, 2).float()
    mask_f = valid.unsqueeze(1).float()
    probs_v = probs * mask_f
    one_hot_v = one_hot * mask_f

    dims = (0, 2, 3)
    inter = (probs_v * one_hot_v).sum(dim=dims)
    denom = probs_v.sum(dim=dims) + one_hot_v.sum(dim=dims)
    present = one_hot_v.sum(dim=dims) > 0
    dice_per_cls = (2.0 * inter + 1e-5) / (denom + 1e-5)
    dice = 1.0 - (dice_per_cls[present].mean() if present.any() else dice_per_cls.mean())

    total = ce_weight * ce + dice_weight * dice
    return SegLossBreakdown(total=total, ce_loss=ce, dice_loss=dice)
