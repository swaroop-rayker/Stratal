# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, transformers and PIL are installed only in the worker images.
"""K4's cache: images to latent distributions and captions to CLIP states (ADR-0026 rule 11).

**Self-contained (ADR-0027 rule 4):** imports nothing from Stratal outside this package, so a
bundle's ``run.py`` encodes exactly as the ``encode`` stage does.

Each image's centre square is resized to ``size`` (bicubic) and goes through SD 1.5's VAE in
fp16, in batches of ``VAE_BATCH`` (S-15: batches of 8 peaked at 4.8 GB); the latent
distribution's mean and standard deviation are kept. Each caption goes through CLIP's text
encoder (77 tokens, truncated) and its last hidden state is kept. All fp16, on the CPU.
"""

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .lora_train import EncodedSet

ENCODE_VERSION = 1
"""Bumped whenever encoding changes what a cache holds; part of the cache key."""
VAE_BATCH = 4
TEXT_BATCH = 16


def square(path: Path, size: int) -> tuple[Any, bool]:
    """The image's centre square resized to ``size``, as a (3, size, size) float tensor in
    [-1, 1], and whether it had to be enlarged (its short side below ``size``)."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize(
            (size, size), Image.Resampling.BICUBIC
        )
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1), side < size


def load_encoders(base_dir: Path, device: str = "cuda") -> tuple[Any, Any, Any]:
    """SD 1.5's VAE and text encoder in fp16 on ``device``, and its tokenizer."""
    import torch
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer

    vae = AutoencoderKL.from_pretrained(base_dir / "vae", variant="fp16", dtype=torch.float16)
    text = CLIPTextModel.from_pretrained(
        base_dir / "text_encoder", variant="fp16", dtype=torch.float16
    )
    tokenizer = CLIPTokenizer.from_pretrained(base_dir / "tokenizer")
    return vae.to(device).eval(), text.to(device).eval(), tokenizer


def encode_images(
    vae: Any,
    paths: Sequence[Path],
    size: int,
    *,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[Any, Any, int]:
    """Latent means and standard deviations, fp16 on the CPU, and how many were enlarged."""
    import torch

    device = next(vae.parameters()).device
    means, stds, upscaled = [], [], 0
    with torch.inference_mode():
        for start in range(0, len(paths), VAE_BATCH):
            squares = [square(p, size) for p in paths[start : start + VAE_BATCH]]
            upscaled += sum(1 for _, enlarged in squares if enlarged)
            pixels = torch.stack([t for t, _ in squares]).to(device, torch.float16)
            dist = vae.encode(pixels).latent_dist
            means.append(dist.mean.to("cpu", torch.float16))
            stds.append(dist.std.to("cpu", torch.float16))
            if on_batch is not None:
                on_batch(min(start + VAE_BATCH, len(paths)), len(paths))
    return torch.cat(means), torch.cat(stds), upscaled


def encode_captions(text: Any, tokenizer: Any, captions: Sequence[str]) -> Any:
    """CLIP's last hidden state per caption, fp16 on the CPU: [rows, 77, 768]."""
    import torch

    device = next(text.parameters()).device
    hidden = []
    with torch.inference_mode():
        for start in range(0, len(captions), TEXT_BATCH):
            ids = tokenizer(
                list(captions[start : start + TEXT_BATCH]),
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids
            hidden.append(text(ids.to(device))[0].to("cpu", torch.float16))
    return torch.cat(hidden)


def save_encoded(
    path: Path, train: EncodedSet, validation: EncodedSet, meta: dict[str, Any]
) -> None:
    """One safetensors file, written atomically; ``meta`` (row keys, counts) in its header."""
    from safetensors.torch import save_file

    tensors = {
        f"{name}/{part}": getattr(encoded, part).contiguous()
        for name, encoded in (("train", train), ("validation", validation))
        for part in ("mean", "std", "hidden")
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.part")
    save_file(tensors, str(staging), metadata={"stratal": json.dumps(meta)})
    with staging.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(staging, path)


def load_encoded(path: Path) -> tuple[EncodedSet, EncodedSet, dict[str, Any]]:
    """The cache as two sets and its metadata. A file that is not safetensors is refused by
    the library before anything is read (NFR-8)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        meta = json.loads((handle.metadata() or {}).get("stratal", "{}"))
        sets = {
            name: EncodedSet(
                mean=handle.get_tensor(f"{name}/mean"),
                std=handle.get_tensor(f"{name}/std"),
                hidden=handle.get_tensor(f"{name}/hidden"),
            )
            for name in ("train", "validation")
        }
    return sets["train"], sets["validation"], meta
