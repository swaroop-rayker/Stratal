# pyright: basic, reportMissingImports=false
# PyTorch, numpy, and safetensors exist only in worker images.
"""Multimodal CLIP-style dual encoder & captioner training loop (RUN-1.20, ADR-0033 §3).

Handles:
- ``image_caption`` splits with persisted ``vocab.json`` (or recorded pulled CLIP B/32
  tokenizer) saved in checkpoints and registered model folders (NFR-7);
- CLIP dual encoder (``variant == "dual"``): EOS-indexed text pooling, L2-normalized
  projections, clamped learned temperature (``<= ln(100)``), symmetric InfoNCE, full
  validation-split I2T/T2I Recall@1/5/10 & MedR, and periodic retrieval preview tiles;
- Image captioner (``variant == "caption"``): shifted next-token CE (ignoring PAD),
  validation perplexity, and periodic 2x2 autoregressive caption preview grids on SCR-04;
- ``bf16`` mixed precision, cosine warmup, gradient accumulation, exact pause/resume,
  and VRAM 0.85 cap + OOM batch suggestion.
"""

from __future__ import annotations

import gc
import json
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
from stratal.build.io import (
    IMAGE_CAPTION_DEFAULT_MAX_LEN,
    IMAGE_CAPTION_DEFAULT_SIZE,
    IMAGE_CAPTION_DEFAULT_VOCAB,
)
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import GraphSpecV2
from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.data.dataset_types import validate_image_caption
from stratal.db.models import Dataset as DatasetRow
from stratal.eval.multimodal_metrics import (
    compute_retrieval_metrics,
    eos_token_indices,
    generate_caption,
)
from stratal.mon.events import MetricValue, utc_now
from stratal.registry import store
from stratal.runtime.context import JobCancelled, JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED
from stratal.train import checkpoint as ckpt
from stratal.train import weights
from stratal.train.config import TrainConfig
from stratal.train.data import EpochOrder
from stratal.train.dense_runtime import (
    draw_caption_tile,
    is_multimodal_spec,
    save_sample_tiles,
    tensor_to_pil,
)
from stratal.train.memory import suggest_batch_size, training_oom_error
from stratal.train.multi_loss import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    CaptionVocab,
    ClipCaptionTokenizer,
    ImageCaptionDataset,
)

STAGE = "train"
VOCAB_FILE = "vocab.json"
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
        raise StratalError("GPU training requested but CUDA is not available.")
    return "cpu"


def _decode_ids(tok: CaptionVocab | ClipCaptionTokenizer, ids: list[int]) -> str:
    if isinstance(tok, CaptionVocab):
        itos = {v: k for k, v in tok.stoi.items()}
        words = [itos.get(i, "") for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID)]
        return " ".join(w for w in words if w)
    try:
        return str(tok._tok.decode(ids, skip_special_tokens=True)).strip()
    except Exception:
        return ""


def _vocab_payload(tok: CaptionVocab | ClipCaptionTokenizer) -> str:
    if isinstance(tok, CaptionVocab):
        return json.dumps(tok.to_json())
    return json.dumps({"kind": "clip_b32", "size": tok.size, "model": "clip-vit-b-32-laion2b"})


def _vocab_eos_pad(tok: CaptionVocab | ClipCaptionTokenizer) -> tuple[int, int, int]:
    if isinstance(tok, CaptionVocab):
        return BOS_ID, EOS_ID, PAD_ID
    bos = int(getattr(tok._tok, "bos_token_id", None) or BOS_ID)
    eos = int(getattr(tok._tok, "eos_token_id", None) or EOS_ID)
    pad = int(getattr(tok._tok, "pad_token_id", None) or PAD_ID)
    return bos, eos, pad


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


@torch.no_grad()
def _evaluate_dual(
    model: Any,
    dataset: ImageCaptionDataset,
    *,
    device: str,
    image_key: str,
    caption_key: str,
    eos_id: int,
    pad_id: int,
    batch_size: int,
    samples_dir: Path | None = None,
    sample_step: int | None = None,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=min(batch_size, 128), shuffle=False, num_workers=0)
    loss_sum = 0.0
    seen = 0
    img_embs: list[np.ndarray] = []
    txt_embs: list[np.ndarray] = []

    match_node = (
        model.nodes["match"] if hasattr(model, "nodes") and "match" in model.nodes else None
    )
    for inputs, _ in loader:
        img = inputs[image_key].to(device)
        cap = inputs[caption_key].to(device)
        eos_idx = eos_token_indices(cap, eos_id=eos_id, pad_id=pad_id)
        outs = model({image_key: img, caption_key: cap}, eos_indices=eos_idx)
        logits = outs["match"].float()
        bsz = int(logits.shape[0])
        labels = torch.arange(bsz, device=device, dtype=torch.long)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss_sum += float(loss.detach()) * bsz
        seen += bsz
        if match_node is not None and match_node.last_image_embeds is not None:
            img_embs.append(match_node.last_image_embeds.detach().cpu().numpy())
            txt_embs.append(match_node.last_text_embeds.detach().cpu().numpy())

    out_m: dict[str, float] = {"val_loss": round(loss_sum / max(seen, 1), 5)}
    if img_embs:
        all_img = np.concatenate(img_embs, axis=0)
        all_txt = np.concatenate(txt_embs, axis=0)
        rm = compute_retrieval_metrics(all_img, all_txt)
        out_m.update(
            {
                "val_i2t_r1": round(rm.i2t_r1, 5),
                "val_i2t_r5": round(rm.i2t_r5, 5),
                "val_t2i_r1": round(rm.t2i_r1, 5),
                "val_t2i_r5": round(rm.t2i_r5, 5),
                "val_medr": round(rm.i2t_medr, 2),
                "val_pos_sim": round(rm.pos_sim_mean, 5),
            }
        )
        if samples_dir is not None and sample_step is not None and len(dataset) > 0:
            sim = all_img @ all_txt.T
            tiles = []
            for idx in range(min(4, len(dataset))):
                top_j = int(np.argmax(sim[idx]))
                top_score = float(sim[idx, top_j])
                img_t, _ = dataset[idx]
                ref_cap = dataset.items[idx][1]
                ret_cap = dataset.items[top_j][1]
                tiles.append(
                    draw_caption_tile(
                        tensor_to_pil(img_t[image_key]),
                        pred_text=f"({top_score:.2f}) {ret_cap}",
                        ref_text=ref_cap,
                    )
                )
            save_sample_tiles(tiles, samples_dir / f"step-{sample_step:07d}")
    model.train()
    return out_m


@torch.no_grad()
def _evaluate_caption(
    model: Any,
    dataset: ImageCaptionDataset,
    tok: CaptionVocab | ClipCaptionTokenizer,
    *,
    device: str,
    image_key: str,
    caption_key: str,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
    batch_size: int,
    samples_dir: Path | None = None,
    sample_step: int | None = None,
) -> tuple[dict[str, float], list[dict[str, str]]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=min(batch_size, 64), shuffle=False, num_workers=0)
    loss_sum = 0.0
    seen = 0
    for inputs, targets in loader:
        img = inputs[image_key].to(device)
        cap = inputs[caption_key].to(device)
        tgt = targets["caption"].to(device)
        outs = model({image_key: img, caption_key: cap})
        logits = outs["caption"].float()
        shifted_l = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shifted_t = tgt[:, 1:].long().reshape(-1)
        loss = (
            F.cross_entropy(shifted_l, shifted_t, ignore_index=pad_id)
            if (shifted_t != pad_id).any()
            else F.cross_entropy(shifted_l, shifted_t)
        )
        bsz = int(img.shape[0])
        loss_sum += float(loss.detach()) * bsz
        seen += bsz

    mean_loss = loss_sum / max(seen, 1)
    previews: list[dict[str, str]] = []
    if samples_dir is not None and sample_step is not None and len(dataset) > 0:
        tiles = []
        for idx in range(min(4, len(dataset))):
            inp, _ = dataset[idx]
            gen_ids = generate_caption(
                model,
                inp[image_key],
                bos_id=bos_id,
                eos_id=eos_id,
                pad_id=pad_id,
                max_len=max_len,
                image_key=image_key,
                caption_key=caption_key,
                output_key="caption",
                temperature=0.0,
            )
            pred_str = _decode_ids(tok, gen_ids)
            ref_str = dataset.items[idx][1]
            previews.append({"pred": pred_str, "ref": ref_str})
            tiles.append(
                draw_caption_tile(
                    tensor_to_pil(inp[image_key]), pred_text=pred_str, ref_text=ref_str
                )
            )
        save_sample_tiles(tiles, samples_dir / f"step-{sample_step:07d}")

    model.train()
    return (
        {
            "val_loss": round(mean_loss, 5),
            "val_perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
        },
        previews,
    )


def run_multimodal_train(run: StageRun, config: TrainConfig) -> StageResult:
    """Execute one CLIP-style dual encoder or image captioner training run (RUN-1.20)."""
    started = time.monotonic()
    ctx = run.ctx
    spec = config.model.graph
    assert isinstance(spec, GraphSpecV2)
    variant = is_multimodal_spec(spec)
    assert variant is not None

    version_id = run.input_version_id
    if version_id is None:
        raise StratalError("The train stage was given no dataset version.")

    with Session(run.engine) as session:
        version, _ = registry.manifest_for(session, run.data_dir, version_id)
        dataset = session.get(DatasetRow, version.dataset_id)
        assert dataset is not None
        dataset_id, dataset_slug = dataset.id, dataset.slug
        rows = list(registry.load_version(session, run.data_dir, version_id))

    blobs = BlobStore(run.data_dir)
    report = validate_image_caption(rows, blobs.exists)
    if not report.is_valid:
        raise StratalError(
            f"{len(report.problems):,} rows of {version_id} fail image_caption schema: "
            f"{report.by_reason()}."
        )

    image_key = next(
        (k for k, v in spec.inputs.items() if v.kind == "image" or v.source == "image"), "image"
    )
    caption_key = next(
        (k for k, v in spec.inputs.items() if v.kind == "tokens" or v.source == "caption"),
        "caption",
    )
    img_inp = spec.inputs.get(image_key)
    cap_inp = spec.inputs.get(caption_key)
    if img_inp is not None and img_inp.dims is not None and len(img_inp.dims) == 3:
        h, w = int(img_inp.dims[1]), int(img_inp.dims[2])
    else:
        h = w = IMAGE_CAPTION_DEFAULT_SIZE
    max_len = (
        int(cap_inp.dims[0])
        if cap_inp is not None and cap_inp.dims is not None and len(cap_inp.dims) >= 1
        else IMAGE_CAPTION_DEFAULT_MAX_LEN
    )
    vocab_limit = (
        int(cap_inp.vocab)
        if cap_inp is not None and cap_inp.vocab is not None
        else IMAGE_CAPTION_DEFAULT_VOCAB
    )

    accepted = sorted(
        (r for r in rows if r.get("status") == STATUS_ACCEPTED and r.get("split")),
        key=lambda r: str(r["row_key"]),
    )
    by_split: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
    for row in accepted:
        sha = str(row.get("derived_sha256") or row["sha256"])
        by_split.setdefault(str(row["split"]), []).append(
            (blobs.path_for(sha), str(row["caption"]))
        )

    tok: CaptionVocab | ClipCaptionTokenizer | None = None
    if vocab_limit >= 49_408:
        tok = ClipCaptionTokenizer.try_load(run.data_dir, vocab_limit=vocab_limit)
    if tok is None:
        tok = CaptionVocab.fit((c for _, c in by_split["train"]), max_vocab=vocab_limit)
    bos_id, eos_id, pad_id = _vocab_eos_pad(tok)
    vocab_json = _vocab_payload(tok)

    train_ds = ImageCaptionDataset(
        by_split["train"],
        image_size=(h, w),
        max_len=max_len,
        vocab=tok,
        image_key=image_key,
        caption_key=caption_key,
    )
    val_ds = ImageCaptionDataset(
        by_split["val"],
        image_size=(h, w),
        max_len=max_len,
        vocab=tok,
        image_key=image_key,
        caption_key=caption_key,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise StratalError(
            f"{version_id} has {len(train_ds)} train and {len(val_ds)} val rows; "
            "training needs both."
        )

    dev = _select_device(config.device)
    cuda = dev == "cuda"
    _seed_everything(config.seed)
    v2_inputs = {
        image_key: Shape("image", (3, h, w)),
        caption_key: Shape("tokens", (max_len,), vocab=tok.size),
    }
    model = compile_graph_v2(spec, v2_inputs)
    params = sum(p.numel() for p in model.parameters())
    cfg_h = config_hash(config.model_dump(mode="json"))
    folder = ckpt.checkpoint_dir(run.data_dir, ctx.job_id)
    samples_dir = folder.parent / "samples"
    task_name = "multimodal_dual" if variant == "dual" else "multimodal_caption"

    with Session(run.engine) as session, session.begin():
        lineage = store.ensure_lineage(
            session,
            model_spec=config.model.identity(),
            name=config.model.display,
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            input_shape=(3, h, w),
            classes=[],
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
                "input_shape": [3, h, w],
                "input": Shape("image", (3, h, w)).as_json(),
                "task": task_name,
                "multimodal_variant": variant,
                "image_size": h,
                "max_len": max_len,
                "vocab_size": tok.size,
                "vocab_file": VOCAB_FILE,
                "dataset_type": "image_caption",
                "classes": [],
                "parameters": params,
                "dataset_version": version_id,
                "config": config.model_dump(mode="json"),
                "config_hash": cfg_h,
                "history": [],
            }
            size = weights.write(
                run.data_dir / store.version_folder(lineage_id, base_id),
                model,
                base_meta,
                {VOCAB_FILE: vocab_json},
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
                note=f"Initial multimodal ({variant}) weights from seed {config.seed}",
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
                    message=f"Resuming multimodal ({variant}) at epoch "
                    f"{p.epoch + 1}/{config.epochs}, step {p.batches_done}/{steps_per_epoch}",
                    metrics={"resumed_at_step": p.global_step, "resumed_epoch": p.epoch + 1},
                )

        position = state.position
        global_step = position.global_step
        last_ckpt = time.monotonic()
        checkpoint_bytes = 0
        workers = config.loader_workers if config.loader_workers is not None else (2 if cuda else 0)
        match_node = (
            model.nodes["match"] if hasattr(model, "nodes") and "match" in model.nodes else None
        )

        ctx.emit(
            stage=STAGE,
            substage="setup",
            message=f"Training {config.model.display} (multimodal {variant}, {params / 1e6:.2f} M) "
            f"on {'GPU' if cuda else 'CPU'} · {len(train_ds):,} pairs · {h}px · "
            f"{config.epochs} epochs · bs={config.batch_size}",
            metrics={
                "parameters": params,
                "device": "gpu" if cuda else "cpu",
                "multimodal_variant": variant,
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
                generator=torch.Generator().manual_seed(0),
            )
            win_start, win_steps, win_samples = time.monotonic(), 0, 0
            loss_sum = 0.0
            seen = 0
            grad_norm = torch.zeros((), device=dev)
            optimizer.zero_grad(set_to_none=True)

            for batch_idx, (inputs, targets) in enumerate(loader, start=first):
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
                        (folder / VOCAB_FILE).write_text(vocab_json, encoding="utf-8")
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

                img = inputs[image_key].to(dev, non_blocking=cuda)
                cap = inputs[caption_key].to(dev, non_blocking=cuda)
                tgt = targets["caption"].to(dev, non_blocking=cuda)
                bsz = int(img.shape[0])
                last_of_epoch = batch_idx + 1 == steps_per_epoch
                do_step = ((batch_idx - first + 1) % accum == 0) or last_of_epoch
                oom = False
                loss_t: torch.Tensor | None = None
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        if variant == "dual":
                            eos_idx = eos_token_indices(cap, eos_id=eos_id, pad_id=pad_id)
                            outs = model({image_key: img, caption_key: cap}, eos_indices=eos_idx)
                            logits = outs["match"].float()
                            labels = torch.arange(bsz, device=dev, dtype=torch.long)
                            loss_t = 0.5 * (
                                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
                            )
                        else:
                            outs = model({image_key: img, caption_key: cap})
                            logits = outs["caption"].float()
                            sl = logits[:, :-1, :].reshape(-1, logits.shape[-1])
                            st = tgt[:, 1:].long().reshape(-1)
                            loss_t = (
                                F.cross_entropy(sl, st, ignore_index=pad_id)
                                if (st != pad_id).any()
                                else F.cross_entropy(sl, st)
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
                    cap_mb = torch.cuda.get_device_properties(0).total_memory / MB * VRAM_FRACTION
                    fixed = torch.cuda.memory_allocated() / MB
                    torch.cuda.empty_cache()
                    per_s = max(peak - fixed, 0.0) / max(config.batch_size, 1)
                    sugg = suggest_batch_size(
                        failed_batch=config.batch_size,
                        fixed_mb=fixed,
                        per_sample_mb=per_s,
                        cap_mb=cap_mb,
                    )
                    raise training_oom_error(
                        failed_batch=config.batch_size, suggested=sugg, peak_mb=peak, cap_mb=cap_mb
                    ) from None

                assert loss_t is not None
                global_step += 1
                loss_sum += float(loss_t.detach()) * bsz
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
                        "learning_rate": round(scheduler.get_last_lr()[0], 8),
                        "grad_norm": round(float(grad_norm), 5),
                        "step_ms": round(1000 * elapsed / max(win_steps, 1), 2),
                        "samples_per_s": round(win_samples / elapsed, 1),
                    }
                    if variant == "dual" and match_node is not None:
                        ls = float(
                            match_node.logit_scale.detach()
                            .clamp(-math.log(100.0), math.log(100.0))
                            .item()
                        )
                        step_m["logit_scale"] = round(ls, 4)
                        step_m["temperature"] = round(math.exp(-ls), 5)
                    elif variant == "caption":
                        step_m["perplexity"] = round(math.exp(min(mean_l, 20.0)), 4)
                    ctx.emit(
                        stage=STAGE,
                        substage="train",
                        message=f"Epoch {epoch + 1}/{config.epochs} · step "
                        f"{batch_idx + 1}/{steps_per_epoch} · multimodal {variant} · "
                        f"loss {mean_l:.4f}",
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
                    (folder / VOCAB_FILE).write_text(vocab_json, encoding="utf-8")
                    checkpoint_bytes = (
                        meta_p.stat().st_size + meta_p.with_suffix(".safetensors").stat().st_size
                    )
                    last_ckpt = time.monotonic()

            if variant == "dual":
                val_m = _evaluate_dual(
                    model,
                    val_ds,
                    device=dev,
                    image_key=image_key,
                    caption_key=caption_key,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    batch_size=config.batch_size,
                    samples_dir=samples_dir,
                    sample_step=global_step,
                )
            else:
                val_m, previews = _evaluate_caption(
                    model,
                    val_ds,
                    tok,
                    device=dev,
                    image_key=image_key,
                    caption_key=caption_key,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    max_len=max_len,
                    batch_size=config.batch_size,
                    samples_dir=samples_dir,
                    sample_step=global_step,
                )
                if previews:
                    ctx.emit(
                        stage=STAGE,
                        substage="sample",
                        message=f"Caption preview (ep {epoch + 1}): {previews[0]['pred']} "
                        f"(ref: {previews[0]['ref']})",
                        step=global_step,
                        total=total_steps,
                        metrics={"sample_step": global_step},
                    )

            record: dict[str, Any] = {
                "epoch": epoch + 1,
                "train_loss": round(loss_sum / max(seen, 1), 5),
                **val_m,
            }
            position = ckpt.Position(epoch + 1, 0, global_step)
            state = ckpt.Checkpoint(position, cfg_h, [*state.history, record])
            ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Epoch {epoch + 1}/{config.epochs}: val loss {val_m['val_loss']:.4f}",
                metrics=dict(record),
            )
            meta_p = ckpt.save(
                folder, model=model, optimizer=optimizer, scheduler=scheduler, checkpoint=state
            )
            (folder / VOCAB_FILE).write_text(vocab_json, encoding="utf-8")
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
            "multimodal_variant": variant,
            "task": task_name,
            "train_loss": float(last.get("train_loss", 0.0)),
            "val_loss": float(last.get("val_loss", 0.0)),
            "checkpoint_bytes": checkpoint_bytes,
            "seconds": round(time.monotonic() - started, 1),
        }
        for k in (
            "val_i2t_r1",
            "val_i2t_r5",
            "val_t2i_r1",
            "val_t2i_r5",
            "val_medr",
            "val_perplexity",
        ):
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
                "input_shape": [3, h, w],
                "input": Shape("image", (3, h, w)).as_json(),
                "task": task_name,
                "multimodal_variant": variant,
                "image_size": h,
                "max_len": max_len,
                "vocab_size": tok.size,
                "vocab_file": VOCAB_FILE,
                "dataset_type": "image_caption",
                "classes": [],
                "parameters": params,
                "dataset_version": version_id,
                "config": config.model_dump(mode="json"),
                "config_hash": cfg_h,
                "history": state.history,
            }
            w_bytes = weights.write(
                run.data_dir / store.version_folder(lineage_id, vid),
                model.cpu(),
                final_meta,
                {VOCAB_FILE: vocab_json},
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
            message=f"Multimodal ({variant}) run complete: registered {vid}",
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
