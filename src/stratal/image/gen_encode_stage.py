# pyright: basic, reportMissingImports=false
# PyTorch, diffusers and transformers are installed only in the GPU image.
"""Memoized latent & text pre-encoding stage for scratch DiT/UNet runs (RUN-1.18, ADR-0032 §1).

Mirrors M14's ``encode`` stage: encodes train and validation images once with the pulled
frozen SD 1.5 fp16 VAE (``scale_factor = 0.18215``) and, when ``cond == "text"``, encodes
captions with pulled ``clip-vit-b-32-laion2b`` (``xdim=512``) or ``sd-1.5`` CLIP (``xdim=768``),
plus an empty-prompt unconditional embedding for CFG dropout. Writes a single content-keyed
safetensors file under ``cache/gen-encode/<key>.safetensors`` and exits, releasing 100% of
encoder VRAM before the ``train`` stage starts.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.pretrained.catalog import get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train.config import GenEncodeConfig

STAGE = "gen_encode"
GEN_ENCODE_VERSION = 1
VALIDATION_ROWS = 64
VRAM_FRACTION = 0.85
VAE_SCALE = 0.18215
MB = 2**20


@dataclass(frozen=True)
class GenRow:
    key: str
    sha256: str
    caption: str
    label: str


def gen_cache_key(
    split_version_id: str,
    image_size: int,
    space: str,
    cond: str,
    xdim: int,
    vae_rev: str,
    text_rev: str,
) -> str:
    payload = json.dumps(
        {
            "split": split_version_id,
            "size": image_size,
            "space": space,
            "cond": cond,
            "xdim": xdim,
            "vae_rev": vae_rev,
            "text_rev": text_rev,
            "v": GEN_ENCODE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def gen_cache_path(data_dir: Path, key: str) -> Path:
    return data_dir / "cache" / "gen-encode" / f"{key}.safetensors"


def _collect_rows(run: StageRun, split_version_id: str) -> tuple[list[GenRow], list[GenRow]]:
    with Session(run.engine) as session:
        _, manifest = registry.manifest_for(session, run.data_dir, split_version_id)
    cols = ["row_key", "status", "split", "sha256", "derived_sha256", "caption", "label"]
    train: list[GenRow] = []
    val: list[GenRow] = []
    test_fallback: list[GenRow] = []
    for r in iter_rows(manifest, columns=cols):
        if r.get("status") != STATUS_ACCEPTED:
            continue
        sha = str(r.get("derived_sha256") or r.get("sha256") or "")
        if not sha:
            continue
        row = GenRow(
            key=str(r["row_key"]),
            sha256=sha,
            caption=str(r.get("caption") or ""),
            label=str(r.get("label") or ""),
        )
        sp = r.get("split")
        if sp == "train":
            train.append(row)
        elif sp == "val":
            val.append(row)
        elif sp == "test":
            test_fallback.append(row)
    train.sort(key=lambda x: x.key)
    val.sort(key=lambda x: x.key)
    test_fallback.sort(key=lambda x: x.key)
    eval_rows = val[:VALIDATION_ROWS] if val else test_fallback[:VALIDATION_ROWS]
    return train, eval_rows


def load_gen_encoded(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load tensors and JSON metadata from a ``gen_encode`` safetensors cache file."""
    from safetensors import safe_open

    tensors: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta_raw = f.metadata() or {}
        for k in list(f.keys()):
            tensors[k] = f.get_tensor(k)
    meta = {k: json.loads(v) for k, v in meta_raw.items()}
    return tensors, meta


def _save_gen_encoded(path: Path, tensors: dict[str, Any], meta: dict[str, Any]) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    packed = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(packed, str(tmp), metadata={k: json.dumps(v) for k, v in meta.items()})
    os.replace(tmp, path)


def _encode_images_vae(
    vae: Any, paths: list[Path], size: int, batch_size: int, on_progress: Any
) -> Any:
    import numpy as np
    import torch
    from PIL import Image

    latents: list[torch.Tensor] = []
    done = 0
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        imgs: list[torch.Tensor] = []
        for p in chunk:
            with Image.open(p) as im:
                rgb = im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
                arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
        batch = torch.stack(imgs, dim=0).to(device="cuda", dtype=torch.float16)
        with torch.no_grad():
            lat = vae.encode(batch).latent_dist.mean * VAE_SCALE
        latents.append(lat.cpu().to(torch.float16).contiguous())
        done += len(chunk)
        on_progress(done)
    return torch.cat(latents, dim=0).contiguous()


def _encode_captions(
    text_encoder: Any, tokenizer: Any, captions: list[str], batch_size: int
) -> Any:
    import torch

    out: list[torch.Tensor] = []
    for i in range(0, len(captions), batch_size):
        chunk = captions[i : i + batch_size]
        toks = tokenizer(
            chunk, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
        )
        with torch.no_grad():
            emb = text_encoder(input_ids=toks["input_ids"].to("cuda")).last_hidden_state
        out.append(emb.cpu().to(torch.float16).contiguous())
    return torch.cat(out, dim=0).contiguous()


def run_gen_encode(run: StageRun) -> StageResult:
    """Run the ``gen_encode`` pre-encoding stage (ADR-0032 §1)."""
    import gc

    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    config = GenEncodeConfig.model_validate(run.config)
    ctx = run.ctx
    sd_model = get_model("sd-1.5") if (config.space == "latent" or config.xdim == 768) else None
    clip_model = (
        get_model("clip-vit-b-32-laion2b")
        if (config.cond == "text" and config.xdim == 512)
        else None
    )
    vae_rev = sd_model.revision if sd_model and config.space == "latent" else "none"
    text_rev = (
        clip_model.revision
        if clip_model
        else (sd_model.revision if sd_model and config.cond == "text" else "none")
    )
    key = gen_cache_key(
        config.split_version_id,
        config.image_size,
        config.space,
        config.cond,
        config.xdim,
        vae_rev,
        text_rev,
    )
    path = gen_cache_path(run.data_dir, key)
    train_rows, val_rows = _collect_rows(run, config.split_version_id)
    if not train_rows or not val_rows:
        raise StratalError(
            f"{config.split_version_id} has {len(train_rows)} train and {len(val_rows)} eval rows.",
            suggested_action="Use a split version with both train and val/test rows.",
        )

    expected_meta = {
        "train_keys": [r.key for r in train_rows],
        "val_keys": [r.key for r in val_rows],
    }
    if path.is_file():
        try:
            _, meta = load_gen_encoded(path)
            if (
                meta.get("train_keys") == expected_meta["train_keys"]
                and meta.get("val_keys") == expected_meta["val_keys"]
            ):
                size_mb = path.stat().st_size / MB
                ctx.emit(
                    stage=STAGE,
                    substage="cache",
                    message=f"Cached latents/text reused: {len(train_rows):,} train, "
                    f"{len(val_rows)} val ({size_mb:.1f} MB)",
                    metrics={"rows": len(train_rows), "file_mb": round(size_mb, 1)},
                )
                return StageResult(
                    cache_hit=True,
                    metrics={
                        "rows": len(train_rows),
                        "val_rows": len(val_rows),
                        "file_mb": round(size_mb, 1),
                        "cache_key": key,
                    },
                )
        except Exception:
            pass

    blobs = BlobStore(run.data_dir)
    tensors: dict[str, Any] = {}
    t0 = time.monotonic()

    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()

        if config.space == "latent":
            from diffusers import AutoencoderKL

            sd_dir = local_path(models_dir(run.data_dir), "sd-1.5")
            ctx.emit(
                stage=STAGE,
                substage="vae",
                message="Loading SD 1.5 fp16 VAE to GPU for latent pre-encoding",
            )
            vae = AutoencoderKL.from_pretrained(
                sd_dir / "vae",
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
                local_files_only=True,
            ).cuda()
            vae.eval()
            try:
                total = len(train_rows) + len(val_rows)
                tensors["train_latents"] = _encode_images_vae(
                    vae,
                    [blobs.path_for(r.sha256) for r in train_rows],
                    config.image_size,
                    config.batch_size,
                    lambda d: (
                        ctx.emit(
                            stage=STAGE,
                            substage="vae",
                            message=f"Encoding latents · {d:,}/{total:,}",
                            step=d,
                            total=total,
                        ),
                        ctx.raise_if_cancelled(),
                    ),
                )
                tensors["val_latents"] = _encode_images_vae(
                    vae,
                    [blobs.path_for(r.sha256) for r in val_rows],
                    config.image_size,
                    config.batch_size,
                    lambda d: (
                        ctx.emit(
                            stage=STAGE,
                            substage="vae",
                            message=f"Encoding latents · {len(train_rows) + d:,}/{total:,}",
                            step=len(train_rows) + d,
                            total=total,
                        ),
                        ctx.raise_if_cancelled(),
                    ),
                )
            finally:
                del vae
                gc.collect()
                torch.cuda.empty_cache()

        if config.cond == "text":
            from transformers import CLIPTextModel, CLIPTokenizerFast

            if config.xdim == 512:
                clip_dir = local_path(models_dir(run.data_dir), "clip-vit-b-32-laion2b")
                tok = CLIPTokenizerFast.from_pretrained(str(clip_dir), local_files_only=True)
                txt = CLIPTextModel.from_pretrained(
                    str(clip_dir), torch_dtype=torch.float16, local_files_only=True
                ).cuda()
            else:
                sd_dir = local_path(models_dir(run.data_dir), "sd-1.5")
                tok = CLIPTokenizerFast.from_pretrained(
                    str(sd_dir / "tokenizer"), local_files_only=True
                )
                txt = CLIPTextModel.from_pretrained(
                    str(sd_dir / "text_encoder"),
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True,
                    local_files_only=True,
                ).cuda()
            txt.eval()
            try:
                ctx.emit(
                    stage=STAGE,
                    substage="text",
                    message=(
                        f"Encoding {len(train_rows) + len(val_rows):,} captions "
                        f"(xdim={config.xdim})"
                    ),
                )
                tensors["train_text"] = _encode_captions(
                    txt, tok, [r.caption for r in train_rows], batch_size=64
                )
                tensors["val_text"] = _encode_captions(
                    txt, tok, [r.caption for r in val_rows], batch_size=64
                )
                tensors["uncond_text"] = _encode_captions(txt, tok, [""], batch_size=1)
            finally:
                del txt, tok
                gc.collect()
                torch.cuda.empty_cache()

        peak_mb = round(torch.cuda.max_memory_reserved() / MB, 1)

    classes = sorted({r.label for r in train_rows if r.label})
    meta_out = {
        **expected_meta,
        "image_size": config.image_size,
        "space": config.space,
        "cond": config.cond,
        "xdim": config.xdim,
        "classes": classes,
        "train_labels": [r.label for r in train_rows],
        "val_labels": [r.label for r in val_rows],
        "val_captions": [r.caption for r in val_rows[:8]],
    }
    _save_gen_encoded(path, tensors, meta_out)
    size_mb = round(path.stat().st_size / MB, 1)
    seconds = round(time.monotonic() - t0, 1)
    ctx.emit(
        stage=STAGE,
        substage="done",
        message=(
            f"Encoded {len(train_rows):,} train + {len(val_rows)} val "
            f"({size_mb:.1f} MB in {seconds}s)"
        ),
        metrics={"file_mb": size_mb, "peak_vram_reserved_mb": peak_mb, "seconds": seconds},
    )
    return StageResult(
        metrics={
            "rows": len(train_rows),
            "val_rows": len(val_rows),
            "file_mb": size_mb,
            "cache_key": key,
            "peak_vram_reserved_mb": peak_mb,
        }
    )
