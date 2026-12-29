# pyright: basic, reportMissingImports=false
# PyTorch, numpy, and Pillow exist in worker images.
"""Held-out dense prediction evaluation stage (EVAL-1.9, ADR-0033 §4).

Evaluates trained FCOS, CenterNet, or semantic segmentation models once on their
split's held-out test images (pure-NumPy COCO mAP@[.50:.95]/@50/@75/AR@100 or
mIoU/pixel accuracy/macro Dice), renders a GT-vs-predicted visual grid, compares
against optional ``others`` on the same split, and saves ``EvalReport(kind='dense_eval')``.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.data.records import classes_of
from stratal.db.models import EvalReport, ModelVersion
from stratal.runtime.gpu_lease import gpu_lease
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

if TYPE_CHECKING:
    from stratal.runtime.stages import StageResult, StageRun

STAGE = "dense_eval"
VRAM_FRACTION = 0.85


class DenseEvalConfig(BaseModel):
    """Settings for the ``dense_eval`` held-out report stage (EVAL-1.9)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version_id: str
    conf_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    nms_iou: float = Field(default=0.50, gt=0.0, lt=1.0)
    max_samples: int = Field(default=500, ge=1, le=5000)
    others: list[str] = Field(default_factory=list)


def _save_jpeg_grid(tiles: list[Image.Image], path: Path) -> None:
    if not tiles:
        return
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    canvas = Image.new("RGB", (cols * tw, rows * th), (14, 17, 22))
    for i, tile in enumerate(tiles[:8]):
        r, c = divmod(i, cols)
        canvas.paste(tile.resize((tw, th)), (c * tw, r * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    canvas.save(tmp, format="JPEG", quality=88)
    os.replace(tmp, path)


def _evaluate_one_dense(
    weights_folder: Path,
    manifest: Path,
    data_dir: Path,
    *,
    conf_threshold: float,
    nms_iou: float,
    device: str,
    max_samples: int = 500,
) -> tuple[dict[str, Any], list[Image.Image]]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.build.shapes import Shape
    from stratal.build.spec_v2 import GraphSpecV2
    from stratal.eval.dense_metrics import compute_map, compute_segmentation_metrics
    from stratal.train import weights
    from stratal.train.config import ModelSpec
    from stratal.train.dense_losses import decode_centernet, decode_fcos
    from stratal.train.dense_runtime import (
        BoxesMasksDataset,
        collate_dense,
        draw_detection_overlay,
        draw_segmentation_triptych,
        fcos_forward_multilevel,
        is_dense_spec,
        tensor_to_pil,
    )

    meta = json.loads((weights_folder / "model.json").read_text(encoding="utf-8"))
    mspec = ModelSpec.model_validate(meta["model"])
    assert isinstance(mspec.graph, GraphSpecV2)
    dense_kind = str(meta.get("dense_kind") or is_dense_spec(mspec.graph) or "fcos")
    image_size = int(meta.get("image_size") or 256)
    classes = list(meta.get("classes") or classes_of(manifest))
    need_masks = dense_kind == "segment"

    blobs = BlobStore(data_dir)
    test_items: list[tuple[Path, str, Path | None]] = []
    val_items: list[tuple[Path, str, Path | None]] = []
    for row in iter_rows(
        manifest,
        columns=[
            "status",
            "split",
            "sha256",
            "derived_sha256",
            "annotations",
            "mask_sha256",
            "derived_mask_sha256",
        ],
    ):
        if row.get("status") != STATUS_ACCEPTED:
            continue
        sp = str(row.get("split") or "")
        if sp not in ("test", "val"):
            continue
        img_sha = str(row.get("derived_sha256") or row["sha256"])
        mask_sha = row.get("derived_mask_sha256") or row.get("mask_sha256")
        mask_p = blobs.path_for(str(mask_sha)) if isinstance(mask_sha, str) and mask_sha else None
        tup = (blobs.path_for(img_sha), str(row.get("annotations") or "[]"), mask_p)
        if sp == "test":
            test_items.append(tup)
        else:
            val_items.append(tup)

    used_split = "test" if test_items else "val"
    chosen_items = (test_items or val_items)[:max_samples]
    ds = BoxesMasksDataset(chosen_items, image_size=image_size, load_masks=need_masks)
    model = compile_graph_v2(mspec.graph, {"image": Shape("image", (3, image_size, image_size))})
    weights.load_into(model, weights_folder)
    model = model.to(device).eval()

    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_dense)
    tiles: list[Image.Image] = []
    try:
        with torch.no_grad():
            if dense_kind in ("fcos", "centernet"):
                det_preds: list[dict[str, Any]] = []
                det_gts: list[dict[str, Any]] = []
                for images, targets in loader:
                    imgs_dev = images.to(device)
                    if dense_kind == "fcos":
                        cls_l, box_l, ctr_l = fcos_forward_multilevel(model, imgs_dev)
                        strides = (8, 16, 32)[: len(cls_l)]
                        decoded = decode_fcos(
                            cls_l,
                            box_l,
                            ctr_l,
                            strides=strides,
                            image_size=image_size,
                            conf_threshold=conf_threshold,
                            nms_iou=nms_iou,
                        )
                    else:
                        outs = model({"image": imgs_dev})
                        decoded = decode_centernet(
                            outs["heat"], outs["wh"], outs["off"], conf_threshold=conf_threshold
                        )
                    for idx_b, dec in enumerate(decoded):
                        pb = dec.boxes.cpu().numpy()
                        ps = dec.scores.cpu().numpy()
                        pl = dec.labels.cpu().numpy()
                        gb = targets["boxes"][idx_b].cpu().numpy()
                        gl = targets["labels"][idx_b].cpu().numpy()
                        gc_arr = targets["iscrowd"][idx_b].cpu().numpy()
                        det_preds.append({"boxes": pb, "scores": ps, "labels": pl})
                        det_gts.append({"boxes": gb, "labels": gl, "iscrowd": gc_arr})
                        if len(tiles) < 8:
                            tiles.append(
                                draw_detection_overlay(
                                    tensor_to_pil(images[idx_b]),
                                    pred_boxes=pb,
                                    pred_scores=ps,
                                    pred_labels=pl,
                                    class_names=classes,
                                    gt_boxes=gb,
                                )
                            )
                dm = compute_map(det_preds, det_gts, num_classes=len(classes))
                summary: dict[str, Any] = {
                    "task": "detection",
                    "dense_kind": dense_kind,
                    "split": used_split,
                    "num_images": len(ds),
                    "parameters": int(meta.get("parameters") or 0),
                    **dm.to_dict(classes),
                }
            else:
                seg_preds: list[np.ndarray] = []
                seg_tgts: list[np.ndarray] = []
                for images, targets in loader:
                    imgs_dev = images.to(device)
                    outs = model({"image": imgs_dev})
                    mask_t = targets["masks"]
                    up = F.interpolate(
                        outs["masks"].float(),
                        size=(int(mask_t.shape[1]), int(mask_t.shape[2])),
                        mode="bilinear",
                        align_corners=False,
                    )
                    preds_np = up.argmax(dim=1).cpu().numpy()
                    tgts_np = mask_t.cpu().numpy()
                    for idx_b in range(int(images.shape[0])):
                        seg_preds.append(preds_np[idx_b])
                        seg_tgts.append(tgts_np[idx_b])
                        if len(tiles) < 4:
                            tiles.append(
                                draw_segmentation_triptych(
                                    tensor_to_pil(images[idx_b]),
                                    gt_mask=tgts_np[idx_b],
                                    pred_mask=preds_np[idx_b],
                                )
                            )
                sm = compute_segmentation_metrics(seg_preds, seg_tgts, num_classes=len(classes) + 1)
                summary = {
                    "task": "segmentation",
                    "dense_kind": dense_kind,
                    "split": used_split,
                    "num_images": len(ds),
                    "parameters": int(meta.get("parameters") or 0),
                    **sm.to_dict(classes),
                }
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return summary, tiles


def run_dense_eval(run: StageRun) -> StageResult:
    """Execute ``dense_eval`` and persist ``EvalReport(kind='dense_eval')`` (EVAL-1.9)."""
    import torch

    from stratal.runtime.stages import StageResult

    started = time.monotonic()
    config = DenseEvalConfig.model_validate(run.config)
    ctx = run.ctx

    with Session(run.engine) as session:
        ver = session.get(ModelVersion, config.model_version_id)
        if ver is None or ver.weights_status != "present" or not ver.weights_path:
            raise StratalError(f"Model version {config.model_version_id} has no weights on disk.")
        split_id = ver.dataset_version_id
        if not split_id:
            raise StratalError(f"Model version {config.model_version_id} has no dataset split.")
        _, manifest = registry.manifest_for(session, run.data_dir, split_id)
        primary_folder = run.data_dir / str(ver.weights_path)
        other_folders: list[tuple[str, Path]] = []
        for oid in config.others:
            if oid == config.model_version_id:
                continue
            ov = session.get(ModelVersion, oid)
            if ov is not None and ov.weights_status == "present" and ov.weights_path:
                other_folders.append((oid, run.data_dir / str(ov.weights_path)))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _work() -> tuple[dict[str, Any], list[dict[str, Any]], list[Image.Image]]:
        primary, tiles = _evaluate_one_dense(
            primary_folder,
            manifest,
            run.data_dir,
            conf_threshold=config.conf_threshold,
            nms_iou=config.nms_iou,
            device=device,
            max_samples=config.max_samples,
        )
        comparisons: list[dict[str, Any]] = [
            {"model_version_id": config.model_version_id, **primary}
        ]
        for oid, ofolder in other_folders:
            osumm, _ = _evaluate_one_dense(
                ofolder,
                manifest,
                run.data_dir,
                conf_threshold=config.conf_threshold,
                nms_iou=config.nms_iou,
                device=device,
                max_samples=config.max_samples,
            )
            comparisons.append({"model_version_id": oid, **osumm})
        return primary, comparisons, tiles

    if device == "cuda":
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            primary, comparisons, tiles = _work()
    else:
        primary, comparisons, tiles = _work()

    report_body: dict[str, Any] = {
        "model_version_id": config.model_version_id,
        "dataset_version_id": split_id,
        **primary,
        "comparison": comparisons,
        "seconds": round(time.monotonic() - started, 1),
    }

    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=split_id,
            kind="dense_eval",
            report=report_body,
            job_id=ctx.job_id,
            model_version_id=config.model_version_id,
        )
        session.add(row)
        session.flush()
        report_id = int(row.id)
        if tiles:
            grid_rel = f"reports/{report_id}/grid.jpg"
            _save_jpeg_grid(tiles, run.data_dir / grid_rel)
            row.report = {**report_body, "grid": grid_rel}

    ctx.emit(
        stage=STAGE,
        substage="finish",
        message=f"Dense evaluation report #{report_id} complete ({primary['task']})",
        metrics={
            "report_id": report_id,
            **(
                {"map_50": float(primary["map_50"]), "map_50_95": float(primary["map_50_95"])}
                if primary["task"] == "detection"
                else {"miou": float(primary["miou"]), "macro_dice": float(primary["macro_dice"])}
            ),
        },
    )
    return StageResult(metrics={"report_id": report_id})
