# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""Compact files read a row at a time, and one-hot columns expanded per batch
(NFR-2.AC2 to AC4, ADR-0023 rules 5 and 6).

👤 :class:`CompactRows` and :func:`expand_batch` are owner units (ADR-0023, "Who writes
what"), written by the agent at the owner's request on 2026-11-28 ("You write them";
ADR-0012's table). The file format is in :mod:`stratal.train.table_stream`.
"""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from stratal.train.table_prep import TablePrep
from stratal.train.table_stream import CompactFile

_DTYPES = {"float32": "<f4", "int32": "<i4", "int64": "<i8"}


class CompactRows(Dataset):
    """A split's compact file as a dataset: row *i* is a slice of the memory-mapped
    inputs, with its target (ADR-0023 rule 5). Replaces :class:`~stratal.train.data.TensorRows`
    for tables and texts.

    Contract:

    * ``len(rows) == file.rows``.
    * ``rows[i]`` is ``(x, y)``: ``x`` has ``file.width`` numbers, float32 for a table
      (``input_type == "float32"``), int64 for a text (``"int32"`` widened, as
      ``torch.long`` is today); ``y`` is a 0-dimensional int64 for ``target_type
      "int64"``, float32 for ``"float32"``. Equal to ``TensorRows``'s ``(x, y)`` for the
      same row, before expansion.
    * Opens the files with ``numpy.memmap``, read-only, lazily on first access in each
      process, so a loader's worker processes each map them; never reads a whole file into
      memory.
    * Any index order works (``EpochOrder`` permutes); the result depends only on ``i``.
    """

    def __init__(self, file: CompactFile) -> None:
        self.file = file
        self._inputs: Any = None
        self._targets: Any = None

    def __len__(self) -> int:
        return self.file.rows

    def __getstate__(self) -> dict[str, Any]:
        # A loader's worker process maps the files itself; a mapping is never pickled.
        return {"file": self.file, "_inputs": None, "_targets": None}

    def _open(self) -> None:
        file = self.file
        self._inputs = np.memmap(
            file.inputs, dtype=_DTYPES[file.input_type], mode="r", shape=(file.rows, file.width)
        )
        self._targets = np.memmap(
            file.targets, dtype=_DTYPES[file.target_type], mode="r", shape=(file.rows,)
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < self.file.rows:
            raise IndexError(f"row {index} of {self.file.rows}")
        if self._inputs is None:  # an empty file cannot be mapped; it has no rows to ask for
            self._open()
        inputs: Any = self._inputs
        targets: Any = self._targets
        # np.array copies the row out of the mapping, so the tensor owns its memory.
        x = torch.from_numpy(np.array(inputs[index]))
        if self.file.input_type == "int32":
            x = x.long()  # token IDs, as torch.long today
        y = torch.from_numpy(np.array(targets[index]))
        return x, y

    def __getitems__(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """A whole batch in one read: the rows at ``indices``, in that order, stacked
        (``(B, width)`` inputs and ``(B,)`` targets), equal to stacking ``rows[i]`` for each
        index. PyTorch's ``DataLoader`` calls this instead of ``rows[i]`` once per row, so a
        batch costs one fancy-indexed copy out of the mapping, not B Python calls. The
        loader's ``collate_fn`` must then take the pair as it is: :func:`as_batch`."""
        order = np.asarray(indices, dtype=np.int64)
        if order.size and (order.min() < 0 or order.max() >= self.file.rows):
            raise IndexError(f"rows {int(order.min())}..{int(order.max())} of {self.file.rows}")
        if self._inputs is None:
            self._open()
        inputs: Any = self._inputs
        targets: Any = self._targets
        x = torch.from_numpy(np.ascontiguousarray(inputs[order]))
        if self.file.input_type == "int32":
            x = x.long()
        y = torch.from_numpy(np.ascontiguousarray(targets[order]))
        return x, y


def as_batch(batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``collate_fn`` for a ``DataLoader`` over :class:`CompactRows`: the batch read by
    ``__getitems__`` is already stacked, so it passes through. (PyTorch's default collate
    would stack the pair itself.) Module level, so worker processes can pickle it."""
    return batch


def expand_batch(prep: TablePrep, x: torch.Tensor) -> torch.Tensor:
    """A batch of compact table rows ``(B, compact_width(prep))`` as the vectors
    :meth:`TablePrep.encode` gives, ``(B, prep.raw_width)``, float32 (ADR-0023 rule 6).

    Contract:

    * Numeric and ordinal values pass through unchanged.
    * Each one-hot column's slot index becomes ``len(categories) + 1`` slots with 1.0 at
      the index and 0.0 elsewhere, in the column order of ``prep.categorical``.
    * Embedding indices pass through unchanged, last, as ``encode`` places them.
    * Works on the batch's device (CPU in the loader's collate step); the result equals
      ``torch.tensor(prep.encode(columns), dtype=torch.float32)`` for the same rows.
    * A text's batch is never passed here: token IDs need no expansion.
    """
    if not prep.categorical:
        return x
    lead = len(prep.numeric) + len(prep.ordinal)
    parts = [x[:, :lead]]
    for k, column in enumerate(prep.categorical):
        slots = x[:, lead + k].long()
        parts.append(F.one_hot(slots, num_classes=len(column.categories) + 1).to(x.dtype))
    parts.append(x[:, lead + len(prep.categorical) :])
    return torch.cat(parts, dim=1)
