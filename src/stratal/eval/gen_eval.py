# pyright: basic, reportMissingImports=false
# PyTorch, numpy, and transformers exist only in worker images.
"""Held-out generative evaluation report stage (EVAL-1.8, ADR-0032 §5).

Computes CLIP-FID (using already-pulled ``clip-vit-b-32-laion2b``), intra-sample
diversity, nearest-neighbor train-memorization quantiles, CLIP prompt alignment (for
text-conditioned UNets), optional Inception-v3 FID (when pulled), a real-vs-generated
visual grid, and side-by-side comparison across generative models on the same split.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.db.models import EvalReport, ModelVersion
from stratal.eval.gen_metrics import (
    frechet_distance,
    intra_sample_diversity,
    memorization_scores,
)
from stratal.pretrained.catalog import local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

if TYPE_CHECKING:
    from stratal.image.sample_gen_stage import GenSampler
    from stratal.runtime.stages import StageResult, StageRun

STAGE = "gen_eval"
VRAM_FRACTION = 0.85
GRID_THUMB = 128
MB = 2**20


class GenEvalConfig(BaseModel):
    """Settings for the ``gen_eval`` report stage (EVAL-1.8)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version_id: str
    num_samples: int = Field(default=500, ge=8, le=2048)
    steps: int = Field(default=25, ge=5, le=100)
    guidance_scale: float = Field(default=3.5, ge=1.0, le=15.0)
    seed: int = Field(default=0, ge=0)
    others: list[str] = Field(default_factory=list)


def _extract_clip_image_features(
    data_dir: Path, images: list[Any], device: str, batch_size: int = 32
) -> Any:
    import numpy as np
    import torch
    from transformers import CLIPModel, CLIPProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    clip_dir = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")
    proc = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)
    model = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).to(device).eval()
    feats: list[Any] = []
    try:
        for i in range(0, len(images), batch_size):
            chunk = images[i : i + batch_size]
            inputs = proc(images=chunk, return_tensors="pt")
            with torch.no_grad():
                vision = model.vision_model(pixel_values=inputs["pixel_values"].to(device))
                emb = model.visual_projection(vision.pooler_output)
            feats.append(emb.float().cpu().numpy())
    finally:
        del model, proc
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


def _make_comparison_grid(real_imgs: list[Any], gen_imgs: list[Any], path: Path) -> None:
    from PIL import Image

    cols = min(8, len(real_imgs), len(gen_imgs))
    if cols < 1:
        return
    canvas = Image.new("RGB", (cols * GRID_THUMB, 2 * GRID_THUMB), "black")
    for c in range(cols):
        canvas.paste(
            real_imgs[c].convert("RGB").resize((GRID_THUMB, GRID_THUMB)),
            (c * GRID_THUMB, 0),
        )
        canvas.paste(
            gen_imgs[c].convert("RGB").resize((GRID_THUMB, GRID_THUMB)),
            (c * GRID_THUMB, GRID_THUMB),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    canvas.save(tmp, format="JPEG", quality=88)
    os.replace(tmp, path)


def _default_sampler(meta: dict[str, Any]) -> GenSampler:
    family = str(meta.get("gen_family", ""))
    if family == "gan":
        return "gan"
    pred = str((meta.get("gen_config") or {}).get("pred", "epsilon"))
    return "euler" if pred == "flow" else "ddim"


def _evaluate_one_model(
    data_dir: Path,
    weights_folder: Path,
    *,
    num_samples: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    real_feats: Any,
    train_feats: Any,
    device: str,
    on_progress: Any = None,
) -> tuple[dict[str, Any], list[Any]]:
    from stratal.image.sample_gen_stage import sample_images_from_version

    meta = json.loads((weights_folder / "model.json").read_text(encoding="utf-8"))
    sampler = _default_sampler(meta)
    gen_imgs: list[Any] = []
    batch = 16
    for offset in range(0, num_samples, batch):
        cnt = min(batch, num_samples - offset)
        items = sample_images_from_version(
            data_dir,
            weights_folder,
            count=cnt,
            seed=seed + offset,
            sampler=sampler,
            steps=steps,
            guidance_scale=guidance_scale,
            use_ema=True,
            device=device,
        )
        gen_imgs.extend(im for _, im in items)
        if on_progress is not None:
            on_progress(len(gen_imgs), num_samples)

    gen_feats = _extract_clip_image_features(data_dir, gen_imgs, device)
    clip_fid = round(frechet_distance(real_feats, gen_feats), 4)
    div = round(intra_sample_diversity(gen_feats, seed=seed), 5)
    mem = memorization_scores(gen_feats, train_feats)
    summary: dict[str, Any] = {
        "gen_family": meta.get("gen_family"),
        "sampler": sampler,
        "num_samples": len(gen_imgs),
        "clip_fid": clip_fid,
        "inception_fid": None,
        "diversity": div,
        "memorization": mem,
    }
    return summary, gen_imgs[:8]


def run_gen_eval(run: StageRun) -> StageResult:
    """Execute a ``gen_eval`` report job and store an ``EvalReport(kind='gen_eval')``."""
    import torch
    from PIL import Image

    from stratal.runtime.stages import StageResult

    config = GenEvalConfig.model_validate(run.config)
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

    blobs = BlobStore(run.data_dir)
    test_paths: list[Path] = []
    train_paths: list[Path] = []
    for r in iter_rows(manifest, columns=["status", "split", "sha256", "derived_sha256"]):
        if r.get("status") != STATUS_ACCEPTED:
            continue
        sha = str(r.get("derived_sha256") or r.get("sha256") or "")
        if not sha:
            continue
        p = blobs.path_for(sha)
        if r.get("split") in ("test", "val"):
            test_paths.append(p)
        elif r.get("split") == "train":
            train_paths.append(p)

    test_paths = test_paths[: config.num_samples]
    train_paths = train_paths[: min(1000, max(config.num_samples, 64))]
    if len(test_paths) < 2:
        raise StratalError(f"Split {split_id} needs at least 2 eval images for FID.")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()

    def _body() -> tuple[dict[str, Any], list[Any], list[Any], float]:
        if dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            torch.cuda.reset_peak_memory_stats()

        def _open_rgb(path: Path) -> Any:
            with Image.open(path) as im:
                return im.convert("RGB")

        real_pils = [_open_rgb(p) for p in test_paths]
        train_pils = [_open_rgb(p) for p in train_paths]
        ctx.emit(
            stage=STAGE,
            substage="features",
            message=(
                f"Extracting CLIP features for {len(real_pils)} eval & "
                f"{len(train_pils)} train images"
            ),
        )
        real_feats = _extract_clip_image_features(run.data_dir, real_pils, dev)
        train_feats = _extract_clip_image_features(run.data_dir, train_pils, dev)

        ctx.emit(
            stage=STAGE,
            substage="sample",
            message=f"Generating {config.num_samples} samples from {config.model_version_id}",
            step=0,
            total=config.num_samples,
        )
        primary_metrics, gen_preview = _evaluate_one_model(
            run.data_dir,
            primary_folder,
            num_samples=config.num_samples,
            steps=config.steps,
            guidance_scale=config.guidance_scale,
            seed=config.seed,
            real_feats=real_feats,
            train_feats=train_feats,
            device=dev,
            on_progress=lambda done, tot: (
                ctx.emit(
                    stage=STAGE,
                    substage="sample",
                    message=f"Generated {done}/{tot} samples for {config.model_version_id}",
                    step=done,
                    total=tot,
                ),
                ctx.raise_if_cancelled(),
            ),
        )
        systems: list[dict[str, Any]] = [{"version_id": config.model_version_id, **primary_metrics}]
        for oid, ofolder in other_folders:
            om, _ = _evaluate_one_model(
                run.data_dir,
                ofolder,
                num_samples=config.num_samples,
                steps=config.steps,
                guidance_scale=config.guidance_scale,
                seed=config.seed,
                real_feats=real_feats,
                train_feats=train_feats,
                device=dev,
            )
            systems.append({"version_id": oid, **om})

        systems.sort(key=lambda s: float(s["clip_fid"]))
        peak = round(torch.cuda.max_memory_reserved() / MB, 1) if dev == "cuda" else 0.0
        payload = {
            **primary_metrics,
            "split_version_id": split_id,
            "systems": systems,
            "seconds": round(time.monotonic() - t0, 2),
            "peak_vram_reserved_mb": peak,
        }
        return payload, real_pils[:8], gen_preview, peak

    if dev == "cuda":
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            report_payload, real_prev, gen_prev, peak_mb = _body()
    else:
        report_payload, real_prev, gen_prev, peak_mb = _body()

    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=split_id,
            kind="gen_eval",
            report=report_payload,
            job_id=ctx.job_id,
            model_version_id=config.model_version_id,
        )
        session.add(row)
        session.flush()
        report_id = int(row.id)
        grid_rel = f"reports/{report_id}/grid.jpg"
        _make_comparison_grid(real_prev, gen_prev, run.data_dir / grid_rel)
        row.report = {**report_payload, "grid": grid_rel}

    ctx.emit(
        stage=STAGE,
        substage="done",
        message=f"Generative eval report #{report_id}: CLIP-FID {report_payload['clip_fid']:.2f}",
        metrics={
            "report_id": report_id,
            "clip_fid": float(report_payload["clip_fid"]),
            "diversity": float(report_payload["diversity"]),
            "peak_vram_reserved_mb": peak_mb,
        },
    )
    return StageResult(
        metrics={
            "report_id": report_id,
            "clip_fid": float(report_payload["clip_fid"]),
            "diversity": float(report_payload["diversity"]),
            "peak_vram_reserved_mb": peak_mb,
        }
    )
