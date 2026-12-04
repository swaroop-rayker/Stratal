# pyright: basic, reportMissingImports=false
# PyTorch, diffusers and transformers are installed only in the GPU image.
"""The ``encode`` stage of an image LoRA run (IMG-1.2, ADR-0026 rule 11; K4).

For every accepted train row of the split, and the first ``VALIDATION_ROWS`` accepted test
rows by row key, the preprocessed image and the raw Florence-2 caption (K6) are encoded once
and kept in ``cache/lora-encode/<key>.safetensors``. The key is a hash of the split version,
the base's name and revision, the size and ``ENCODE_VERSION``, so a second run on the same
split reuses the file. It makes no dataset version; the ``lora`` stage reads the file.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.image.encode import (
    ENCODE_VERSION,
    encode_captions,
    encode_images,
    load_encoders,
    save_encoded,
)
from stratal.image.lora_train import EncodedSet
from stratal.label.models import ModelInfo
from stratal.pretrained.catalog import get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train.config import LoraStageConfig

STAGE = "encode"
VALIDATION_ROWS = 64
VRAM_FRACTION = 0.85
ESTIMATE_MB = 3000.0
"""The VAE at batches of 4 and the text encoder (S-15: 4.8 GB at batches of 8)."""
MB = 2**20


@dataclass(frozen=True)
class Row:
    key: str
    sha256: str
    caption: str


@dataclass(frozen=True)
class SplitRows:
    train: list[Row]
    validation: list[Row]


def cache_key(split_version_id: str, base: str, revision: str, size: int) -> str:
    text = json.dumps(
        {
            "split": split_version_id,
            "base": base,
            "revision": revision,
            "size": size,
            "v": ENCODE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def cache_path(data_dir: Path, key: str) -> Path:
    return data_dir / "cache" / "lora-encode" / f"{key}.safetensors"


def split_rows(run: StageRun, split_version_id: str) -> SplitRows:
    """Accepted train rows (by row key), and the first test rows by row key, each with its
    preprocessed image and raw caption."""
    with Session(run.engine) as session:
        _, manifest = registry.manifest_for(session, run.data_dir, split_version_id)
    columns = ["row_key", "status", "split", "derived_sha256", "caption"]
    train: list[Row] = []
    test: list[Row] = []
    for r in iter_rows(manifest, columns=columns):
        if r["status"] != STATUS_ACCEPTED or not r["derived_sha256"] or not r["caption"]:
            continue
        row = Row(str(r["row_key"]), str(r["derived_sha256"]), str(r["caption"]))
        if r["split"] == "train":
            train.append(row)
        elif r["split"] == "test":
            test.append(row)
    train.sort(key=lambda x: x.key)
    test.sort(key=lambda x: x.key)
    return SplitRows(train, test[:VALIDATION_ROWS])


@dataclass
class _Encoders:
    """The VAE and text encoder as the VAE manager's model: ``info`` and ``close``."""

    vae: object
    text: object
    tokenizer: object
    _info: ModelInfo

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        self.vae = self.text = None


def run_encode(run: StageRun) -> StageResult:
    import torch

    from stratal.label.hf import TorchGpu
    from stratal.label.vram import VramManager

    config = LoraStageConfig.model_validate(run.config)
    ctx = run.ctx
    base = get_model(config.base)
    key = cache_key(config.split_version_id, base.name, base.revision, config.size)
    path = cache_path(run.data_dir, key)
    rows = split_rows(run, config.split_version_id)
    if len(rows.train) < config.batch_size or not rows.validation:
        raise StratalError(
            f"{config.split_version_id} has {len(rows.train)} captioned train rows and "
            f"{len(rows.validation)} test rows; a LoRA needs at least {config.batch_size} and 1.",
            suggested_action="Train on a split with captioned train and test rows.",
        )
    meta_wanted = {
        "train": [r.key for r in rows.train],
        "validation": [r.key for r in rows.validation],
    }
    if path.is_file():
        from stratal.image.encode import load_encoded

        try:
            _, _, meta = load_encoded(path)
        except Exception:  # an unreadable cache is made again
            meta = {}
        if (
            meta.get("train") == meta_wanted["train"]
            and meta.get("validation") == meta_wanted["validation"]
        ):
            size_mb = path.stat().st_size / MB
            ctx.emit(
                stage=STAGE,
                substage="cache",
                message=f"Cached: {len(rows.train):,} images and {len(rows.validation)} for "
                f"validation, {size_mb:.0f} MB (reused)",
                metrics={"rows": len(rows.train), "file_mb": round(size_mb, 1)},
            )
            return StageResult(
                cache_hit=True,
                metrics={
                    "rows": len(rows.train),
                    "validation_rows": len(rows.validation),
                    "upscaled": int(meta.get("upscaled", 0)),
                    "file_mb": round(size_mb, 1),
                    "cache_key": key,
                },
            )
    model_dir = local_path(models_dir(run.data_dir), config.base)
    blobs = BlobStore(run.data_dir)
    started = time.monotonic()
    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        manager = VramManager(TorchGpu(), sink=ctx, stage=STAGE)
        info = ModelInfo(base.name, base.revision, "SD 1.5's VAE and text encoder (fp16)", "fp16")
        loaded = manager.load(
            lambda: _Encoders(*load_encoders(model_dir), info),
            name=info.display,
            estimate_mb=ESTIMATE_MB,
        )
        try:
            total = len(rows.train) + len(rows.validation)

            def progress(done: int, offset: int) -> None:
                ctx.emit(
                    stage=STAGE,
                    substage="images",
                    message=f"Encoding images · {offset + done:,} of {total:,}",
                    step=offset + done,
                    total=total,
                )
                ctx.raise_if_cancelled()

            train_mean, train_std, up_train = encode_images(
                loaded.vae,
                [blobs.path_for(r.sha256) for r in rows.train],
                config.size,
                on_batch=lambda d, _: progress(d, 0),
            )
            val_mean, val_std, _ = encode_images(
                loaded.vae,
                [blobs.path_for(r.sha256) for r in rows.validation],
                config.size,
                on_batch=lambda d, _: progress(d, len(rows.train)),
            )
            ctx.emit(stage=STAGE, substage="captions", message=f"Encoding {total:,} captions")
            train_hidden = encode_captions(
                loaded.text, loaded.tokenizer, [r.caption for r in rows.train]
            )
            val_hidden = encode_captions(
                loaded.text, loaded.tokenizer, [r.caption for r in rows.validation]
            )
            peak_mb = torch.cuda.max_memory_reserved() / MB
        finally:
            manager.unload()
    save_encoded(
        path,
        EncodedSet(train_mean, train_std, train_hidden),
        EncodedSet(val_mean, val_std, val_hidden),
        {
            **meta_wanted,
            "upscaled": up_train,
            "split": config.split_version_id,
            "size": config.size,
        },
    )
    seconds = time.monotonic() - started
    size_mb = path.stat().st_size / MB
    ctx.emit(
        stage=STAGE,
        substage="saved",
        message=f"Encoded {len(rows.train):,} images and {len(rows.validation)} for validation "
        f"in {seconds:.0f} s ({up_train:,} enlarged to {config.size} px), {size_mb:.0f} MB",
        metrics={"rows": len(rows.train), "upscaled": up_train, "file_mb": round(size_mb, 1)},
    )
    return StageResult(
        metrics={
            "rows": len(rows.train),
            "validation_rows": len(rows.validation),
            "upscaled": up_train,
            "seconds": round(seconds, 1),
            "file_mb": round(size_mb, 1),
            "peak_vram_reserved_mb": round(peak_mb, 1),
            "cache_key": key,
        }
    )
