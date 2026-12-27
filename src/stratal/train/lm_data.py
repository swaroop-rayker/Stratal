# pyright: basic, reportMissingImports=false
# PyTorch and NumPy live in the GPU/ML images (DECISIONS.md).
"""Memory-mapped packed token window dataset for from-scratch LM training (RUN-1.16, ADR-0031 §2).

Reads little-endian ``uint32`` token streams produced by ``train_tokenizer`` via
``np.memmap`` so host RAM stays flat regardless of corpus size (NFR-2).
Each item ``i`` slices window ``[i * ctx : i * ctx + ctx + 1]`` and yields:
- ``inputs = {"tokens": w[:-1]}`` (``torch.long``, length ``ctx``)
- ``targets = {"tokens": w[1:]}`` (``torch.long``, length ``ctx``)
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from stratal.data.tokenizer_stage import tokenizer_metadata
from stratal.storage.blobs import BlobStore


class PackedTokenDataset(Dataset[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]):
    """Non-overlapping causal LM windows over a memory-mapped ``uint32`` token blob."""

    def __init__(
        self,
        blob_path: Path,
        *,
        ctx_len: int,
        utf8_bytes: int = 0,
        input_name: str = "tokens",
        output_name: str = "logits",
    ) -> None:
        if ctx_len < 1:
            raise ValueError(f"ctx_len must be >= 1, got {ctx_len}")
        self.blob_path = blob_path
        self.ctx_len = int(ctx_len)
        self.utf8_bytes = int(utf8_bytes)
        self.input_name = input_name
        self.output_name = output_name
        file_bytes = blob_path.stat().st_size
        self.total_tokens = file_bytes // 4
        self._mmap = np.memmap(blob_path, dtype="<u4", mode="r", shape=(self.total_tokens,))
        # Each window needs ctx_len + 1 tokens (x = w[:-1], y = w[1:])
        self._num_windows = max(0, (self.total_tokens - 1) // self.ctx_len)

    def __len__(self) -> int:
        return self._num_windows

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        start = index * self.ctx_len
        window = np.asarray(self._mmap[start : start + self.ctx_len + 1], dtype=np.int64)
        x = torch.from_numpy(window[:-1].copy())
        y = torch.from_numpy(window[1:].copy())
        return {self.input_name: x}, {self.output_name: y}


def load_lm_datasets(
    manifest: Path,
    data_dir: Path,
    *,
    ctx_len: int | None = None,
    input_name: str = "tokens",
    output_name: str = "logits",
) -> tuple[PackedTokenDataset, PackedTokenDataset, PackedTokenDataset, dict[str, Any]]:
    """Open train/val/test :class:`PackedTokenDataset` views from a ``train_tokenizer`` version."""
    meta = tokenizer_metadata(manifest)
    if meta is None:
        raise ValueError(f"Manifest {manifest} has no stratal.tokenizer metadata")
    ctx = int(ctx_len if ctx_len is not None else meta["max_length"])
    blobs = BlobStore(data_dir)
    train_ds = PackedTokenDataset(
        blobs.path_for(str(meta["train_tokens_sha256"])),
        ctx_len=ctx,
        utf8_bytes=int(meta.get("train_bytes", 0)),
        input_name=input_name,
        output_name=output_name,
    )
    val_ds = PackedTokenDataset(
        blobs.path_for(str(meta["val_tokens_sha256"])),
        ctx_len=ctx,
        utf8_bytes=int(meta.get("val_bytes", 0)),
        input_name=input_name,
        output_name=output_name,
    )
    test_ds = PackedTokenDataset(
        blobs.path_for(str(meta["test_tokens_sha256"])),
        ctx_len=ctx,
        utf8_bytes=int(meta.get("test_bytes", 0)),
        input_name=input_name,
        output_name=output_name,
    )
    return train_ds, val_ds, test_ds, meta
