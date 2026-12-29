# pyright: basic, reportMissingImports=false
# PyTorch, numpy, and safetensors exist only in worker images.
"""Dense prediction training loop: FCOS, CenterNet, and Semantic Segmentation (RUN-1.19, ADR-0033).

Handles:
- ``boxes_masks`` splits via ``BoxesMasksDataset`` + ``collate_dense``;
- FCOS multi-level (P3-P5) shared head + Focal / GIoU / centerness losses + pure-PyTorch NMS;
- CenterNet P3 Gaussian heatmap + penalty-reduced Focal + masked L1 + peak decoding;
- Semantic segmentation P3 + bilinear upsample + CE + Soft Dice loss;
- Focal prior bias initialization (Spike S-22), bf16 autocast, cosine warmup, gradient
  accumulation, exact checkpoint pause/resume, VRAM 0.85 cap + OOM batch suggestion,
  validation mAP@50 / mIoU, and periodic 2x2 validation overlay grids on SCR-04.
"""

from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sqlalchemy.orm import Session
from torch import nn
from torch.utils.data import DataLoader

from stratal.build.compile_v2 import compile_graph_v2
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import GraphSpecV2
from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.data.records import classes_of, has_masks_of
from stratal.db.models import Dataset as DatasetRow
from stratal.eval.dense_metrics import compute_map, compute_segmentation_metrics
from stratal.mon.events import MetricValue, utc_now
from stratal.registry import store
from stratal.runtime.context import JobCancelled, JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train import checkpoint as ckpt
from stratal.train import weights
from stratal.train.config import TrainConfig
from stratal.train.data import EpochOrder
from stratal.train.dense_losses import (
    assign_fcos_targets,
    centernet_loss,
    decode_centernet,
    decode_fcos,
    fcos_loss,
    render_centernet_targets,
    segmentation_ce_dice_loss,
)
from stratal.train.dense_runtime import (
    BoxesMasksDataset,
    collate_dense,
    draw_detection_overlay,
    draw_segmentation_triptych,
    fcos_forward_multilevel,
    is_dense_spec,
    save_sample_tiles,
    tensor_to_pil,
)
from stratal.train.memory import suggest_batch_size, training_oom_error

STAGE = "train"
VRAM_FRACTION = 0.85
MB = 2**20
PROGRESS_EVERY_S = 1.5


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "gpu":
        raise StratalError(
            "GPU training requested but CUDA is not available.",
            suggested_action="Run with device='cpu' or start worker-gpu.",
        )
    return "cpu"


def _apply_focal_prior_init(model: Any, dense_kind: str) -> None:
    """Initialize detection classification bias to low foreground prior (Spike S-22)."""
    nodes = getattr(model, "nodes", None)
    if nodes is None:
        return
    with torch.no_grad():
        if dense_kind == "fcos" and "cls_out" in nodes:
            bias: Any = getattr(nodes["cls_out"], "bias", None)
            if bias is not None:
                bias.fill_(-math.log((1.0 - 0.01) / 0.01))
        elif dense_kind == "centernet" and "heat_out" in nodes:
            bias = getattr(nodes["heat_out"], "bias", None)
            if bias is not None:
                bias.fill_(-2.19)


def _make_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)


def _make_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainConfig, opt_steps_total: int
) -> Any:
    warmup = min(int(config.warmup_steps), max(1, opt_steps_total))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if config.schedule == "constant":
            return 1.0
        prog = float(step - warmup) / float(max(1, opt_steps_total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _load_dense_splits(
    manifest: Path, data_dir: Path, *, image_size: int, need_masks: bool
) -> tuple[BoxesMasksDataset, BoxesMasksDataset, BoxesMasksDataset, list[str], bool]:
    classes = list(classes_of(manifest))
    has_masks = has_masks_of(manifest)
    if need_masks and not has_masks:
        raise StratalError(
            "This boxes_masks split has no segmentation masks.",
            suggested_action="Switch task to 'detect' or ingest a dataset with polygon/PNG masks.",
        )
    blobs = BlobStore(data_dir)
    by_split: dict[str, list[tuple[Path, str, Path | None]]] = {"train": [], "val": [], "test": []}
    for row in iter_rows(
        manifest,
        columns=[
            "row_key",
            "status",
            "split",
            "sha256",
            "derived_sha256",
            "annotations",
            "mask_sha256",
            "derived_mask_sha256",
        ],
    ):
        if row.get("status") != STATUS_ACCEPTED or not row.get("split"):
            continue
        img_sha = str(row.get("derived_sha256") or row["sha256"])
        mask_sha = row.get("derived_mask_sha256") or row.get("mask_sha256")
        mask_path = (
            blobs.path_for(str(mask_sha)) if isinstance(mask_sha, str) and mask_sha else None
        )
        by_split.setdefault(str(row["split"]), []).append(
            (blobs.path_for(img_sha), str(row.get("annotations") or "[]"), mask_path)
        )
    return (
        BoxesMasksDataset(by_split["train"], image_size=image_size, load_masks=need_masks),
        BoxesMasksDataset(by_split["val"], image_size=image_size, load_masks=need_masks),
        BoxesMasksDataset(by_split["test"], image_size=image_size, load_masks=need_masks),
        classes,
        has_masks,
    )


def _compute_dense_step(
    model: Any,
    dense_kind: str,
    images: torch.Tensor,
    targets: dict[str, Any],
    *,
    image_size: int,
    num_classes: int,
    config: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    if dense_kind == "fcos":
        cls_l, box_l, ctr_l = fcos_forward_multilevel(model, images)
        feat_shapes = [(int(c.shape[2]), int(c.shape[3])) for c in cls_l]
        strides = (8, 16, 32)[: len(feat_shapes)]
        f_tgt = assign_fcos_targets(
            targets["boxes"],
            targets["labels"],
            feat_shapes=feat_shapes,
            strides=strides,
            image_size=image_size,
            num_classes=num_classes,
        )
        bd = fcos_loss(
            cls_l,
            box_l,
            ctr_l,
            f_tgt,
            strides=strides,
            alpha=config.focal_alpha if config.focal_alpha is not None else 0.25,
            gamma=config.focal_gamma if config.focal_gamma is not None else 2.0,
        )
        return bd.total, {f"loss_{k}": float(v.detach()) for k, v in bd.components.items()}

    if dense_kind == "centernet":
        outs = model({"image": images})
        heat = outs["heat"]
        fh, fw = int(heat.shape[2]), int(heat.shape[3])
        c_tgt = render_centernet_targets(
            targets["boxes"],
            targets["labels"],
            feat_h=fh,
            feat_w=fw,
            num_classes=num_classes,
            stride=max(1, image_size // max(1, fh)),
        )
        bd = centernet_loss(heat, outs["wh"], outs["off"], c_tgt)
        return bd.total, {f"loss_{k}": float(v.detach()) for k, v in bd.components.items()}

    # Semantic segmentation
    outs = model({"image": images})
    mask_t = targets["masks"].to(images.device)
    logits_up = F.interpolate(
        outs["masks"],
        size=(int(mask_t.shape[1]), int(mask_t.shape[2])),
        mode="bilinear",
        align_corners=False,
    )
    sd = segmentation_ce_dice_loss(
        logits_up,
        mask_t,
        ce_weight=config.ce_weight if config.ce_weight is not None else 1.0,
        dice_weight=config.dice_weight if config.dice_weight is not None else 1.0,
    )
    return sd.total, {
        "loss_ce": float(sd.ce_loss.detach()),
        "loss_dice": float(sd.dice_loss.detach()),
    }


@torch.no_grad()
def _evaluate_dense(
    model: Any,
    dense_kind: str,
    dataset: BoxesMasksDataset,
    *,
    device: str,
    image_size: int,
    classes: list[str],
    config: TrainConfig,
    samples_dir: Path | None = None,
    sample_step: int | None = None,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=min(config.batch_size, 16),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_dense,
    )
    loss_sum = 0.0
    comp_sums: dict[str, float] = {}
    seen = 0
    num_classes = len(classes)
    conf_thr = config.conf_threshold if config.conf_threshold is not None else 0.25
    nms_iou = config.nms_iou if config.nms_iou is not None else 0.50

    det_preds: list[dict[str, Any]] = []
    det_gts: list[dict[str, Any]] = []
    seg_preds: list[np.ndarray] = []
    seg_tgts: list[np.ndarray] = []
    tiles: list[Any] = []

    for images, targets in loader:
        bsz = int(images.shape[0])
        images_dev = images.to(device)
        loss_t, comps = _compute_dense_step(
            model,
            dense_kind,
            images_dev,
            targets,
            image_size=image_size,
            num_classes=num_classes,
            config=config,
        )
        loss_sum += float(loss_t.detach()) * bsz
        for k, v in comps.items():
            comp_sums[k] = comp_sums.get(k, 0.0) + v * bsz
        seen += bsz

        if dense_kind in ("fcos", "centernet"):
            if dense_kind == "fcos":
                cls_l, box_l, ctr_l = fcos_forward_multilevel(model, images_dev)
                strides = (8, 16, 32)[: len(cls_l)]
                decoded = decode_fcos(
                    cls_l,
                    box_l,
                    ctr_l,
                    strides=strides,
                    image_size=image_size,
                    conf_threshold=conf_thr,
                    nms_iou=nms_iou,
                )
            else:
                outs = model({"image": images_dev})
                decoded = decode_centernet(
                    outs["heat"], outs["wh"], outs["off"], conf_threshold=conf_thr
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
                if samples_dir is not None and len(tiles) < 4:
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
        else:
            outs = model({"image": images_dev})
            mask_t = targets["masks"]
            logits_up = F.interpolate(
                outs["masks"].float(),
                size=(int(mask_t.shape[1]), int(mask_t.shape[2])),
                mode="bilinear",
                align_corners=False,
            )
            preds_np = logits_up.argmax(dim=1).cpu().numpy()
            tgts_np = mask_t.cpu().numpy()
            for idx_b in range(bsz):
                seg_preds.append(preds_np[idx_b])
                seg_tgts.append(tgts_np[idx_b])
                if samples_dir is not None and len(tiles) < 4:
                    tiles.append(
                        draw_segmentation_triptych(
                            tensor_to_pil(images[idx_b]),
                            gt_mask=tgts_np[idx_b],
                            pred_mask=preds_np[idx_b],
                        )
                    )

    if samples_dir is not None and sample_step is not None and tiles:
        save_sample_tiles(tiles, samples_dir / f"step-{sample_step:07d}")

    model.train()
    denom = max(seen, 1)
    out_m: dict[str, float] = {"val_loss": round(loss_sum / denom, 5)}
    for k, v in comp_sums.items():
        out_m[f"val_{k}"] = round(v / denom, 5)
    if dense_kind in ("fcos", "centernet"):
        dm = compute_map(det_preds, det_gts, num_classes=num_classes)
        out_m["val_map50"] = round(dm.map_50, 5)
        out_m["val_map"] = round(dm.map_50_95, 5)
    else:
        sm = compute_segmentation_metrics(seg_preds, seg_tgts, num_classes=num_classes + 1)
        out_m["val_miou"] = round(sm.miou, 5)
        out_m["val_pixel_acc"] = round(sm.pixel_accuracy, 5)
    return out_m


def run_dense_train(run: StageRun, config: TrainConfig) -> StageResult:
    """Execute one dense detection or semantic segmentation training run (RUN-1.19)."""
    started = time.monotonic()
    ctx = run.ctx
    spec = config.model.graph
    assert isinstance(spec, GraphSpecV2)
    dense_kind = is_dense_spec(spec)
    assert dense_kind is not None

    version_id = run.input_version_id
    if version_id is None:
        raise StratalError("The train stage was given no dataset version.")

    with Session(run.engine) as session:
        version, manifest = registry.manifest_for(session, run.data_dir, version_id)
        dataset = session.get(DatasetRow, version.dataset_id)
        assert dataset is not None
        dataset_id, dataset_slug = dataset.id, dataset.slug

    img_inp = spec.inputs.get("image")
    image_size = (
        int(img_inp.dims[1])
        if img_inp is not None and img_inp.dims is not None and len(img_inp.dims) == 3
        else 256
    )
    need_masks = dense_kind == "segment"
    train_ds, val_ds, _test_ds, classes, has_masks = _load_dense_splits(
        manifest, run.data_dir, image_size=image_size, need_masks=need_masks
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise StratalError(
            f"{version_id} has {len(train_ds)} train and {len(val_ds)} val rows; "
            "training needs both."
        )

    dev = _select_device(config.device)
    cuda = dev == "cuda"
    _seed_everything(config.seed)
    input_shape = Shape("image", (3, image_size, image_size))
    model = compile_graph_v2(spec, {"image": input_shape})
    _apply_focal_prior_init(model, dense_kind)
    params = sum(p.numel() for p in model.parameters())
    cfg_h = config_hash(config.model_dump(mode="json"))
    folder = ckpt.checkpoint_dir(run.data_dir, ctx.job_id)
    samples_dir = folder.parent / "samples"
    task_name = "segmentation" if dense_kind == "segment" else "detection"

    with Session(run.engine) as session, session.begin():
        lineage = store.ensure_lineage(
            session,
            model_spec=config.model.identity(),
            name=config.model.display,
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            input_shape=input_shape.dims,
            classes=classes,
            parameters=params,
            task=task_name,
        )
        lineage_id = lineage.id
        base = store.base_of(session, lineage_id)
        if base is None:
            base_id = store.new_version_id()
            base_meta = {
                "lineage_id": lineage_id,
                "version_id": base_id,
                "state": "base",
                "parent_version_id": None,
                "model": config.model.model_dump(mode="json"),
                "input_shape": list(input_shape.dims),
                "input": input_shape.as_json(),
                "task": task_name,
                "dense_kind": dense_kind,
                "image_size": image_size,
                "has_masks": has_masks,
                "dataset_type": "boxes_masks",
                "classes": classes,
                "parameters": params,
                "dataset_version": version_id,
                "config": config.model_dump(mode="json"),
                "config_hash": cfg_h,
                "history": [],
            }
            size = weights.write(
                run.data_dir / store.version_folder(lineage_id, base_id), model, base_meta
            )
            store.add_base(
                session,
                lineage=lineage,
                version_id=base_id,
                job_id=ctx.job_id,
                dataset_version_id=version_id,
                config=config.model_dump(mode="json"),
                config_hash=cfg_h,
                weights_bytes=size,
                note=f"Initial {dense_kind} weights from seed {config.seed}",
            )
        else:
            base_id = base.id
            if base.weights_path:
                weights.load_into(model, run.data_dir / base.weights_path)

    def _run_loop() -> StageResult:
        nonlocal model
        model = model.to(dev)
        optimizer = _make_optimizer(model, config)
        steps_per_epoch = max(1, math.ceil(len(train_ds) / config.batch_size))
        total_steps = steps_per_epoch * config.epochs
        accum = max(1, int(config.grad_accum_steps))
        opt_steps_total = max(1, math.ceil(total_steps / accum))
        scheduler = _make_scheduler(optimizer, config, opt_steps_total)

        use_amp = cuda and config.precision in ("bf16", "fp16")
        if config.precision == "bf16" and cuda and not torch.cuda.is_bf16_supported():
            use_amp = False
        amp_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and config.precision == "fp16")

        state = ckpt.Checkpoint(ckpt.Position(0, 0, 0), cfg_h)
        found = ckpt.latest(folder)
        if found is not None:
            loaded = ckpt.load(found)
            if loaded.checkpoint.config_hash == cfg_h:
                ckpt.restore(loaded, model=model, optimizer=optimizer, scheduler=scheduler)
                state = loaded.checkpoint
                p = state.position
                ctx.emit(
                    stage=STAGE,
                    substage="resume",
                    message=f"Resuming {dense_kind} from epoch {p.epoch + 1}/{config.epochs}, "
                    f"step {p.batches_done}/{steps_per_epoch}",
                    metrics={"resumed_at_step": p.global_step, "resumed_epoch": p.epoch + 1},
                )

        position = state.position
        global_step = position.global_step
        last_ckpt = time.monotonic()
        checkpoint_bytes = 0
        workers = config.loader_workers if config.loader_workers is not None else (2 if cuda else 0)

        ctx.emit(
            stage=STAGE,
            substage="setup",
            message=f"Training {config.model.display} ({dense_kind}, {params / 1e6:.2f} M params) "
            f"on {'GPU' if cuda else 'CPU'} · {len(train_ds):,} images · {image_size}px · "
            f"{config.epochs} epochs · bs={config.batch_size}",
            metrics={
                "parameters": params,
                "device": "gpu" if cuda else "cpu",
                "dense_kind": dense_kind,
                "image_size": image_size,
                "train_rows": len(train_ds),
                "val_rows": len(val_ds),
            },
        )

        for epoch in range(position.epoch, config.epochs):
            model.train()
            first = position.batches_done if epoch == position.epoch else 0
            sampler = EpochOrder(
                len(train_ds), seed=config.seed, epoch=epoch, start=first * config.batch_size
            )
            loader = DataLoader(
                train_ds,
                batch_size=config.batch_size,
                sampler=sampler,
                num_workers=workers,
                pin_memory=cuda,
                collate_fn=collate_dense,
                generator=torch.Generator().manual_seed(0),
            )
            win_start, win_steps, win_samples = time.monotonic(), 0, 0
            loss_sum = 0.0
            comp_sums: dict[str, float] = {}
            seen = 0
            grad_norm = torch.zeros((), device=dev)
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, (images, targets) in enumerate(loader, start=first):
                at_start = (batch_idx - first) % accum == 0
                if at_start:
                    req = ctx.stop_request()
                    if req == "cancel":
                        raise JobCancelled(ctx.job_id)
                    if req == "pause":
                        cur_state = ckpt.Checkpoint(position, cfg_h, state.history)
                        ckpt.save(
                            folder,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            checkpoint=cur_state,
                        )
                        with Session(run.engine) as session, session.begin():
                            store.record_run(
                                session,
                                lineage_id=lineage_id,
                                job_id=ctx.job_id,
                                state="partial",
                                parent_version_id=base_id,
                                dataset_version_id=version_id,
                                config=config.model_dump(mode="json"),
                                config_hash=cfg_h,
                                history=state.history,
                            )
                        raise JobPaused(ctx.job_id)

                bsz = int(images.shape[0])
                last_of_epoch = batch_idx + 1 == steps_per_epoch
                do_step = ((batch_idx - first + 1) % accum == 0) or last_of_epoch
                oom = False
                loss_t: torch.Tensor | None = None
                comps: dict[str, float] = {}
                try:
                    images_dev = images.to(dev, non_blocking=cuda)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        loss_t, comps = _compute_dense_step(
                            model,
                            dense_kind,
                            images_dev,
                            targets,
                            image_size=image_size,
                            num_classes=len(classes),
                            config=config,
                        )
                        assert loss_t is not None
                        scaled = loss_t / accum
                    if scaler.is_enabled():
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    if do_step:
                        if scaler.is_enabled():
                            scaler.unscale_(optimizer)
                        clip_max = (
                            config.grad_clip_norm if config.grad_clip_norm > 0 else float("inf")
                        )
                        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip_max)
                        if scaler.is_enabled():
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                except torch.cuda.OutOfMemoryError:
                    oom = True
                if oom:
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    peak = torch.cuda.max_memory_allocated() / MB
                    cap = torch.cuda.get_device_properties(0).total_memory / MB * VRAM_FRACTION
                    fixed = torch.cuda.memory_allocated() / MB
                    torch.cuda.empty_cache()
                    per_s = max(peak - fixed, 0.0) / max(config.batch_size, 1)
                    sugg = suggest_batch_size(
                        failed_batch=config.batch_size,
                        fixed_mb=fixed,
                        per_sample_mb=per_s,
                        cap_mb=cap,
                    )
                    raise training_oom_error(
                        failed_batch=config.batch_size, suggested=sugg, peak_mb=peak, cap_mb=cap
                    ) from None

                assert loss_t is not None
                global_step += 1
                loss_sum += float(loss_t.detach()) * bsz
                for k, v in comps.items():
                    comp_sums[k] = comp_sums.get(k, 0.0) + v * bsz
                seen += bsz
                win_steps += 1
                win_samples += bsz
                position = ckpt.Position(epoch, batch_idx + 1, global_step)
                now = time.monotonic()

                if now - win_start >= PROGRESS_EVERY_S or last_of_epoch:
                    elapsed = max(now - win_start, 1e-9)
                    mean_l = loss_sum / max(seen, 1)
                    step_m: dict[str, MetricValue] = {
                        "epoch": epoch + 1,
                        "loss": round(mean_l, 5),
                        **{k: round(v / max(seen, 1), 5) for k, v in comp_sums.items()},
                        "learning_rate": round(scheduler.get_last_lr()[0], 8),
                        "grad_norm": round(float(grad_norm), 5),
                        "step_ms": round(1000 * elapsed / max(win_steps, 1), 2),
                        "samples_per_s": round(win_samples / elapsed, 1),
                    }
                    ctx.emit(
                        stage=STAGE,
                        substage="train",
                        message=f"Epoch {epoch + 1}/{config.epochs} · step "
                        f"{batch_idx + 1}/{steps_per_epoch} · {dense_kind} · loss {mean_l:.4f}",
                        step=global_step,
                        total=total_steps,
                        metrics=step_m,
                    )
                    win_start, win_steps, win_samples = now, 0, 0

                if do_step and not last_of_epoch and now - last_ckpt >= config.checkpoint_every_s:
                    state = ckpt.Checkpoint(position, cfg_h, state.history)
                    meta_p = ckpt.save(
                        folder,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        checkpoint=state,
                    )
                    checkpoint_bytes = (
                        meta_p.stat().st_size + meta_p.with_suffix(".safetensors").stat().st_size
                    )
                    last_ckpt = time.monotonic()

            val_m = _evaluate_dense(
                model,
                dense_kind,
                val_ds,
                device=dev,
                image_size=image_size,
                classes=classes,
                config=config,
                samples_dir=samples_dir,
                sample_step=global_step,
            )
            record: dict[str, Any] = {
                "epoch": epoch + 1,
                "train_loss": round(loss_sum / max(seen, 1), 5),
                **{f"train_{k}": round(v / max(seen, 1), 5) for k, v in comp_sums.items()},
                **val_m,
            }
            position = ckpt.Position(epoch + 1, 0, global_step)
            state = ckpt.Checkpoint(position, cfg_h, [*state.history, record])
            primary_k = "val_miou" if dense_kind == "segment" else "val_map50"
            ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Epoch {epoch + 1}/{config.epochs}: val loss {val_m['val_loss']:.4f} · "
                f"{primary_k} {val_m.get(primary_k, 0.0):.4f}",
                metrics=dict(record),
            )
            meta_p = ckpt.save(
                folder, model=model, optimizer=optimizer, scheduler=scheduler, checkpoint=state
            )
            checkpoint_bytes = (
                meta_p.stat().st_size + meta_p.with_suffix(".safetensors").stat().st_size
            )
            last_ckpt = time.monotonic()

        last = state.history[-1] if state.history else {}
        metrics: dict[str, MetricValue] = {
            "epochs": config.epochs,
            "steps": global_step,
            "parameters": params,
            "device": "gpu" if cuda else "cpu",
            "dense_kind": dense_kind,
            "task": task_name,
            "train_loss": float(last.get("train_loss", 0.0)),
            "val_loss": float(last.get("val_loss", 0.0)),
            "checkpoint_bytes": checkpoint_bytes,
            "seconds": round(time.monotonic() - started, 1),
        }
        for k in ("val_map50", "val_map", "val_miou", "val_pixel_acc"):
            if k in last:
                metrics[k] = float(last[k])
        if cuda:
            metrics["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / MB, 1)
            metrics["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / MB, 1)

        with Session(run.engine) as session, session.begin():
            store.lock_lineage(session, lineage_id)
            existing = store.run_version(session, ctx.job_id)
            vid = existing.id if existing is not None else store.new_version_id()
            final_meta = {
                "lineage_id": lineage_id,
                "version_id": vid,
                "state": "trained",
                "parent_version_id": base_id,
                "model": config.model.model_dump(mode="json"),
                "input_shape": list(input_shape.dims),
                "input": input_shape.as_json(),
                "task": task_name,
                "dense_kind": dense_kind,
                "image_size": image_size,
                "has_masks": has_masks,
                "dataset_type": "boxes_masks",
                "classes": classes,
                "parameters": params,
                "dataset_version": version_id,
                "config": config.model_dump(mode="json"),
                "config_hash": cfg_h,
                "history": state.history,
            }
            w_bytes = weights.write(
                run.data_dir / store.version_folder(lineage_id, vid), model.cpu(), final_meta
            )
            metrics["weights_bytes"] = w_bytes
            store.record_run(
                session,
                lineage_id=lineage_id,
                job_id=ctx.job_id,
                state="trained",
                parent_version_id=base_id,
                dataset_version_id=version_id,
                config=config.model_dump(mode="json"),
                config_hash=cfg_h,
                history=state.history,
                metrics=dict(metrics),
                version_id=vid,
                weights_bytes=w_bytes,
                trained_at=utc_now(),
            )
        ckpt.remove_all(folder)
        with Session(run.engine) as session, session.begin():
            store.drop_checkpoint(session, ctx.job_id)
        ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Dense run complete: registered {vid}",
            metrics={"model_version_id": vid},
        )
        return StageResult(metrics=metrics)

    if cuda:
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            res = _run_loop()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            return res
    return _run_loop()
