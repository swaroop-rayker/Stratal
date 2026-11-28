"""Tables and texts streamed into training (NFR-2.AC2 to AC4, ADR-0023 rules 3, 4 and 7).

Plain Python: no PyTorch and no NumPy, so this module and its tests run in ``dev``. The
reading side, a dataset over the files and the per-batch one-hot expansion, is in
:mod:`stratal.train.compact_rows`.

👤 :func:`fit_streamed`, :func:`encode_compact` and :func:`encode_tokens_compact` are owner
units (ADR-0023, "Who writes what"), written by the agent at the owner's request on
2026-11-28 ("You write them"; ADR-0012's table). The file format, :class:`CompactFile` and
:func:`compact_width` follow ADR-0023 rule 4.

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

import json
import math
import os
import sys
from array import array
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from stratal.build.tabular import default_embedding_dim
from stratal.core.errors import StratalError
from stratal.data.dataset_types import TableSchema
from stratal.data.records import table_schema_of, table_task
from stratal.data.tokenize import decode_tokens
from stratal.ml.data import TabularData
from stratal.ml.params import SupervisedTask
from stratal.storage.manifest import STATUS_ACCEPTED, Row, iter_rows
from stratal.train.table_prep import (
    CategoricalColumn,
    EmbeddedColumn,
    NumericColumn,
    OrdinalColumn,
    TablePrep,
    _median,  # pyright: ignore[reportPrivateUsage]  # fit's own, so the numbers are equal
    _spread,  # pyright: ignore[reportPrivateUsage]
)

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


_BATCH = 20_000
"""Manifest rows per read batch."""
_CHUNK = 4_096
"""Rows encoded and written at a time."""


def _schema_and_task(manifest: Path) -> tuple[TableSchema, SupervisedTask]:
    schema = table_schema_of(manifest)
    if schema is None:  # load_tabular's own message
        raise StratalError(
            f"{manifest.name} carries no table schema; it is not a tabular version.",
            suggested_action="Train classical models on a split of a tabular dataset.",
        )
    return schema, table_task(schema)


def _table_rows(manifest: Path, task: SupervisedTask, split: str) -> Iterator[Row]:
    """The accepted rows of ``split``, in file order, with the columns a table needs."""
    target = "label" if task == "classification" else "target_value"
    columns = ["status", "split", "record", target]
    for row in iter_rows(manifest, columns=columns, batch_size=_BATCH):
        if row["status"] == STATUS_ACCEPTED and row["split"] == split:
            yield row


def fit_streamed(manifest: Path) -> TablePrep:  # 👤 written by the agent at the owner's request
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

    An ordinal column keeps each row's position, NaN where ``fit`` takes the median (a
    missing or unknown category); the median is known only after the pass.
    """
    schema, task = _schema_and_task(manifest)
    lists = TabularData(schema, task, {})  # the column lists, no rows
    numeric: dict[str, array[float]] = {name: array("d") for name in lists.numeric}
    ordinal_index = {
        name: {category: float(k) for k, category in enumerate(order)}
        for name, order in lists.ordinal
    }
    # a position, or NaN where fit takes the median (a missing or unknown category)
    positions: dict[str, array[float]] = {name: array("d") for name in ordinal_index}
    seen: dict[str, set[str]] = {name: set() for name in [*lists.one_hot, *lists.embedded]}
    classes: set[str] = set()
    targets: array[float] = array("d")
    rows = 0
    for row in _table_rows(manifest, task, "train"):
        rows += 1
        values: dict[str, Any] = json.loads(row["record"]) if row["record"] else {}
        for name, kept in numeric.items():
            value = values.get(name)
            if value is not None and math.isfinite(float(value)):
                kept.append(float(value))
        for name, index in ordinal_index.items():
            value = values.get(name)
            position = index.get(str(value)) if value is not None else None
            positions[name].append(math.nan if position is None else position)
        for name, found in seen.items():
            value = values.get(name)
            if value is not None:
                found.add(str(value))
        if task == "classification":
            classes.add(str(row["label"]))
        else:
            targets.append(float(row["target_value"]))
    if not rows:  # load_tabular's own message
        raise StratalError(
            f"{manifest.name} has no accepted train rows.",
            suggested_action="Check the split's proportions and the clean stage's rejections.",
        )

    numeric_columns: list[NumericColumn] = []
    for name in lists.numeric:
        mean, std = _spread(numeric[name])
        numeric_columns.append(NumericColumn(name, mean, std, _median(numeric[name])))
    ordinal_columns: list[OrdinalColumn] = []
    for name, order in lists.ordinal:
        raw = positions[name]
        known = array("d", (p for p in raw if not math.isnan(p)))
        median = _median(known) if known else (len(order) - 1) / 2
        filled = array("d", (median if math.isnan(p) else p for p in raw))
        mean, std = _spread(filled)
        ordinal_columns.append(OrdinalColumn(name, tuple(order), mean, std, median))

    def categories(name: str) -> tuple[str, ...]:
        return tuple(sorted(seen[name]))

    one_hot = tuple(CategoricalColumn(name, categories(name)) for name in lists.one_hot)
    embedded = tuple(
        EmbeddedColumn(name, categories(name), default_embedding_dim(max(1, len(seen[name]))))
        for name in lists.embedded
    )
    if task == "classification":
        return TablePrep(
            tuple(numeric_columns),
            one_hot,
            "classification",
            tuple(sorted(classes)),
            ordinal=tuple(ordinal_columns),
            embedded=embedded,
        )
    target_mean, target_std = _spread(targets)
    return TablePrep(
        tuple(numeric_columns),
        one_hot,
        "regression",
        (),
        target_mean,
        target_std,
        ordinal=tuple(ordinal_columns),
        embedded=embedded,
    )


class _Writer:
    """Two little-endian files written under temporary names, renamed when complete."""

    def __init__(self, out_dir: Path, split: str, input_code: str, target_code: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.inputs = out_dir / f"{split}{INPUTS_SUFFIX}"
        self.targets = out_dir / f"{split}{TARGETS_SUFFIX}"
        self.codes = (input_code, target_code)
        self._parts = [p.with_name(p.name + ".part") for p in (self.inputs, self.targets)]
        self._files = [part.open("wb") for part in self._parts]
        self.rows = 0

    def write(
        self, inputs: Iterable[float | int], targets: Iterable[float | int], rows: int
    ) -> None:
        for code, values, file in zip(self.codes, (inputs, targets), self._files, strict=True):
            numbers = array(code, values)
            if sys.byteorder == "big":
                numbers.byteswap()
            numbers.tofile(file)
        self.rows += rows

    def close(self, *, ok: bool) -> None:
        for file in self._files:
            file.close()
        for part, final in zip(self._parts, (self.inputs, self.targets), strict=True):
            if ok:
                os.replace(part, final)
            else:
                part.unlink(missing_ok=True)


def _check_codes() -> None:
    sizes = {code: array(code).itemsize for code in "fiq"}
    if sizes != {"f": 4, "i": 4, "q": 8}:  # the format's float32, int32 and int64
        raise StratalError(f"This platform's array sizes {sizes} do not match the file format.")


def encode_compact(prep: TablePrep, manifest: Path, split: str, out_dir: Path) -> CompactFile:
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

    👤 Written by the agent at the owner's request (2026-11-28). The values come from
    :meth:`TablePrep.compact`, the same code :meth:`TablePrep.encode` expands.
    """
    _check_codes()
    regression = prep.task == "regression"
    target_name = "target_value" if regression else "label"
    names = prep.names
    writer = _Writer(out_dir, split, "f", "f" if regression else "q")
    ok = False
    try:
        chunk: list[Row] = []

        def flush() -> None:
            records: list[dict[str, Any]] = [
                json.loads(r["record"]) if r["record"] else {} for r in chunk
            ]
            columns = {name: [v.get(name) for v in records] for name in names}
            vectors: list[list[float]] = prep.compact(columns) if names else [[] for _ in chunk]
            writer.write(
                (value for vector in vectors for value in vector),
                prep.target([r[target_name] for r in chunk]),
                len(chunk),
            )
            chunk.clear()

        for row in _table_rows(manifest, prep.task, split):
            chunk.append(row)
            if len(chunk) == _CHUNK:
                flush()
        if chunk:
            flush()
        ok = True
    finally:
        writer.close(ok=ok)
    return CompactFile(
        writer.inputs,
        writer.targets,
        writer.rows,
        compact_width(prep),
        "float32",
        "float32" if regression else "int64",
    )


def encode_tokens_compact(
    manifest: Path, split: str, out_dir: Path, *, length: int, classes: list[str]
) -> CompactFile:
    """Write ``split``'s accepted rows of a tokenize version as a compact file (rule 7).

    Contract:

    * Streams the manifest in batches; each accepted row of ``split``, in file order,
      gives its ``tokens`` (:func:`stratal.data.tokenize.decode_tokens`, exactly
      ``length`` IDs) as int32, and its label's index in ``classes`` as int64.
    * Same files, temporary-name rule and empty-split rule as :func:`encode_compact`,
      with ``width=length``, ``input_type="int32"``, ``target_type="int64"``.

    👤 Written by the agent at the owner's request (2026-11-28).
    """
    _check_codes()
    index = {name: k for k, name in enumerate(classes)}
    writer = _Writer(out_dir, split, "i", "q")
    ok = False
    try:
        ids: list[int] = []
        labels: list[int] = []
        columns = ["row_key", "status", "split", "label", "tokens"]
        for row in iter_rows(manifest, columns=columns, batch_size=_BATCH):
            if row["status"] != STATUS_ACCEPTED or row["split"] != split:
                continue
            tokens = decode_tokens(str(row["tokens"] or ""))
            if len(tokens) != length:
                raise StratalError(
                    f"{row['row_key']} has {len(tokens)} token IDs; the vocabulary's length "
                    f"is {length}.",
                    suggested_action="Re-run the tokenize stage on this dataset.",
                )
            ids.extend(tokens)
            labels.append(index[str(row["label"])])
            if len(labels) == _CHUNK:
                writer.write(ids, labels, len(labels))
                ids.clear()
                labels.clear()
        if labels:
            writer.write(ids, labels, len(labels))
        ok = True
    finally:
        writer.close(ok=ok)
    return CompactFile(writer.inputs, writer.targets, writer.rows, length, "int32", "int64")
