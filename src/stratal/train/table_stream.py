"""Tables and texts streamed into training (NFR-2.AC2 to AC4, ADR-0023 rules 3, 4 and 7).

Plain Python: no PyTorch and no NumPy, so this module and its tests run in ``dev``. The
reading side, a dataset over the files and the per-batch one-hot expansion, is in
:mod:`stratal.train.compact_rows`.

👤 The owner implements :func:`fit_streamed`, :func:`encode_compact` and
:func:`encode_tokens_compact` (ADR-0023, "Who writes what"). Until then each raises
``NotImplementedError`` and its tests are strict expected failures. The agent wrote the
file format, :class:`CompactFile` and :func:`compact_width`, which ADR-0023 rule 4 fixes.

**The compact file format.** One split is two flat files of little-endian numbers, with
no header, rows in ``row_key`` order (the manifest's order, so batches are today's):

* ``<split>.inputs``: ``rows × width`` float32 for a table, row-major; int32 token IDs
  for a text (``width`` is L).
* ``<split>.targets``: one per row: int64 class indices for classification and texts,
  float32 standardised values for regression (as :meth:`TablePrep.target` gives them).

A table row's compact vector, in this order (``compact_width`` numbers):

1. each numeric column as :meth:`TablePrep.encode` gives it (median for missing or
   non-finite, then standardised);
2. each ordinal column as ``encode`` gives it;
3. each one-hot column's **slot index**: the category's index in ``categories``, or
   ``len(categories)`` for an unknown or missing value (where ``encode`` puts its 1.0);
4. each embedding column's index, as ``encode`` gives it.

Expanding part 3 into one-hot slots gives exactly ``encode``'s vector, after the float32
rounding that ``torch.tensor(..., dtype=torch.float32)`` applies today.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stratal.train.table_prep import TablePrep

INPUTS_SUFFIX = ".inputs"
TARGETS_SUFFIX = ".targets"


@dataclass(frozen=True)
class CompactFile:
    """One split's two files and what they hold."""

    inputs: Path
    targets: Path
    rows: int
    width: int
    """Numbers per row: :func:`compact_width` for a table, L for a text."""
    input_type: Literal["float32", "int32"]
    target_type: Literal["int64", "float32"]


def compact_width(prep: TablePrep) -> int:
    """Numbers per row in a table's compact file: one per numeric, ordinal, one-hot and
    embedding column (ADR-0023 rule 4)."""
    return len(prep.numeric) + len(prep.ordinal) + len(prep.categorical) + len(prep.embedded)


def fit_streamed(manifest: Path) -> TablePrep:  # 👤 owner
    """The table's preprocessing, **equal** to ``fit(load_tabular(manifest))``, from one
    streamed pass over the manifest (NFR-2.AC2, AC4; ADR-0023 rule 3).

    Contract:

    * Reads the manifest with :func:`stratal.storage.manifest.iter_rows` in batches; never
      calls ``load_tabular`` or ``pyarrow.parquet.read_table``.
    * Holds no more than: each numeric column's finite train values (``array('d')``),
      each ordinal column's train positions, each one-hot and embedding column's distinct
      train values, and the classes, or the target values for regression.
    * Uses :mod:`stratal.train.table_prep`'s own ``_median`` and ``_spread`` on those
      arrays, so every mean, standard deviation and median is bit-for-bit ``fit``'s
      (NumPy's pairwise ``sum`` would differ in the last bits).
    * Raises the same :class:`~stratal.core.errors.StratalError` as ``load_tabular`` for a
      manifest with no table schema or no accepted train rows.
    """
    raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 3")


def encode_compact(prep: TablePrep, manifest: Path, split: str, out_dir: Path) -> CompactFile:  # 👤
    """Write ``split``'s accepted rows of a table as a compact file (ADR-0023 rule 4).

    Contract:

    * Streams the manifest in batches (as :func:`fit_streamed`), keeping only the rows
      with ``status == "accepted"`` and ``split == split``, in file order.
    * Writes ``out_dir / f"{split}.inputs"`` and ``out_dir / f"{split}.targets"`` in the
      format of this module's docstring, a batch at a time, and returns their
      :class:`CompactFile` (``input_type="float32"``; ``target_type`` ``"int64"`` for
      classification, ``"float32"`` for regression).
    * Writes to a temporary name and renames, so a half-written file is never read.
    * A split with no rows writes two empty files and ``rows=0``.
    """
    raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 4")


def encode_tokens_compact(
    manifest: Path, split: str, out_dir: Path, *, length: int, classes: list[str]
) -> CompactFile:  # 👤 owner
    """Write ``split``'s accepted rows of a tokenize version as a compact file (rule 7).

    Contract:

    * Streams the manifest in batches; each accepted row of ``split``, in file order,
      gives its ``tokens`` (:func:`stratal.data.tokenize.decode_tokens`, exactly
      ``length`` IDs) as int32, and its label's index in ``classes`` as int64.
    * Same files, temporary-name rule and empty-split rule as :func:`encode_compact`,
      with ``width=length``, ``input_type="int32"``, ``target_type="int64"``.
    """
    raise NotImplementedError("NFR-2.AC4: owner unit, ADR-0023 rule 7")
