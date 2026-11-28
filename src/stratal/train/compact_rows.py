# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""Compact files read a row at a time, and one-hot columns expanded per batch
(NFR-2.AC2 to AC4, ADR-0023 rules 5 and 6).

👤 The owner implements :class:`CompactRows` and :func:`expand_batch` (ADR-0023, "Who
writes what"). Until then they raise ``NotImplementedError`` and their tests are strict
expected failures. The file format is in :mod:`stratal.train.table_stream`.
"""

import torch
from torch.utils.data import Dataset

from stratal.train.table_prep import TablePrep
from stratal.train.table_stream import CompactFile


class CompactRows(Dataset):  # 👤 owner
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
        raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 5")

    def __len__(self) -> int:
        raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 5")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 5")


def expand_batch(prep: TablePrep, x: torch.Tensor) -> torch.Tensor:  # 👤 owner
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
    raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 6")
