"""What an image LoRA run would take, before it is started (IMG-1.2, SCR-09's estimate).

Plumbing for ``POST /jobs/validate`` with ``lora``: the rows the run trains on, its steps,
whether the encode cache exists, the trainable parameters at the chosen rank, the VRAM it
reserves, and the time it takes. The timings and the parameter count are measured, not
modelled, so they are constants here with where they came from; no PyTorch is imported.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.data import registry
from stratal.db.models import ResourceSample
from stratal.image.encode_stage import VALIDATION_ROWS, cache_key, cache_path
from stratal.pretrained.catalog import get_model
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train.config import LoraConfig

PARAMS_PER_RANK = 199_296
"""Trainable parameters per unit of rank: LoRA A and B on the UNet's attention projections
(to_q, to_k, to_v, to_out.0). Measured on job_0235: 1,594,368 at rank 8."""
PARAMS_PER_RANK_BY_GROUP: dict[str, int] = {
    "attention": PARAMS_PER_RANK,
    "feed_forward": 174_720,
    "resnet_convs": 489_600,
}
"""ADR-0026 Addendum A1: per unit of rank, counted by PEFT on SD 1.5's own UNet config
(2026-12-23): 128 attention projections, 32 feed-forward layers, 44 ResNet convolutions."""
STEP_S = 0.55
"""Seconds a micro-step takes per image of batch on this laptop: job_0235, 788 steps in
430 s at batch 1 (S-15 guessed 0.3)."""
ENCODE_S = 0.128
"""Seconds to encode one image and its caption: job_0235, 852 images in 109 s."""
SAMPLE_S = 14.0
"""One sample step: 4 images at 25 steps, with the VAE and text encoder loaded and freed."""
ESTIMATE_MB = 3400.0
"""The run's VRAM estimate (ADR-0026 rule 16): its sample step, not training, peaks."""
TRAIN_FRACTION = 0.85
CARD_MB = 6141.0
"""The RTX 4050's memory, when no monitor sample says otherwise."""
MiB = 2**20
UNET_FILE = "unet/diffusion_pytorch_model.fp16.safetensors"


@dataclass(frozen=True)
class LoraVram:
    unet_bytes: int
    """The UNet's fp16 weights, frozen."""
    lora_bytes: int
    """The LoRA in fp32, its gradients and 8-bit AdamW's two states."""
    rest_bytes: int
    """Activations under gradient checkpointing, the sample step's VAE and text encoder,
    the CUDA context: the remainder of the measured estimate."""
    total_bytes: int
    cap_bytes: int
    card_bytes: int
    fits: bool


@dataclass(frozen=True)
class LoraEstimate:
    train_rows: int
    validation_rows: int
    steps: int
    updates: int
    trainable_parameters: int
    adapter_bytes: int
    cache_hit: bool
    cache_bytes: int | None
    encode_seconds: float
    train_seconds: float
    seconds: float
    step_seconds: float
    vram: LoraVram


def card_mb(session: Session) -> float:
    card = session.scalar(
        select(ResourceSample.vram_total_mb)
        .where(ResourceSample.vram_total_mb.is_not(None))
        .order_by(ResourceSample.ts.desc())
        .limit(1)
    )
    return float(card or CARD_MB)


def count_rows(session: Session, data_dir: Path, version_id: str) -> tuple[int, int]:
    """Accepted, captioned train rows, and the validation rows (the first test rows, at most
    64): as the encode stage counts them."""
    _, manifest = registry.manifest_for(session, data_dir, version_id)
    train = test = 0
    columns = ["status", "split", "derived_sha256", "caption"]
    for r in iter_rows(manifest, columns=columns):
        if r["status"] != STATUS_ACCEPTED or not r["derived_sha256"] or not r["caption"]:
            continue
        if r["split"] == "train":
            train += 1
        elif r["split"] == "test":
            test += 1
    return train, min(test, VALIDATION_ROWS)


def estimate(session: Session, data_dir: Path, config: LoraConfig, version_id: str) -> LoraEstimate:
    base = get_model(config.base)
    train, validation = count_rows(session, data_dir, version_id)
    per_epoch = train // config.batch_size
    steps = (per_epoch * config.epochs // config.accumulate) * config.accumulate
    updates = steps // config.accumulate
    trainable = config.rank * sum(PARAMS_PER_RANK_BY_GROUP[g] for g in config.target_modules)
    cache = cache_path(data_dir, cache_key(version_id, base.name, base.revision, config.size))
    hit = cache.is_file()
    samples = (steps // config.sample_every_steps if config.sample_every_steps else 0) + 2
    encode_s = 0.0 if hit else (train + validation) * ENCODE_S
    train_s = steps * STEP_S * config.batch_size + samples * SAMPLE_S
    unet = next((f.size for f in base.files if f.path == UNET_FILE), 0)
    lora = trainable * (4 + 4 + 2)
    total = int(ESTIMATE_MB * MiB)
    card = card_mb(session)
    cap = int(card * TRAIN_FRACTION * MiB)
    return LoraEstimate(
        train_rows=train,
        validation_rows=validation,
        steps=steps,
        updates=updates,
        trainable_parameters=trainable,
        adapter_bytes=trainable * 4,
        cache_hit=hit,
        cache_bytes=cache.stat().st_size if hit else None,
        encode_seconds=round(encode_s, 1),
        train_seconds=round(train_s, 1),
        seconds=float(math.ceil(encode_s + train_s)),
        step_seconds=STEP_S * config.batch_size,
        vram=LoraVram(
            unet_bytes=unet,
            lora_bytes=lora,
            rest_bytes=max(0, total - unet - lora),
            total_bytes=total,
            cap_bytes=cap,
            card_bytes=int(card * MiB),
            fits=total <= cap,
        ),
    )
