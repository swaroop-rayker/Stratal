"""A tabular split as columns, for classical models and their checks (ADR-0019 rules 13 and 17).

PyArrow only (a core dependency), so ``api`` can compute :class:`DataFacts` for
the rules that depend on the data, and the workers can hand scikit-learn a
table with named columns (scikit-learn 1.9 takes PyArrow tables; pandas is not
installed).
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as _compute

from stratal.core.errors import StratalError
from stratal.data.dataset_types import TableSchema
from stratal.data.records import table_schema_of, table_task
from stratal.ml.params import DataFacts, SupervisedTask
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

pc: Any = _compute  # its functions are generated at import, unknown to pyright
_LOAD_CHUNK = 50_000
"""Rows turned into Arrow arrays at a time by :func:`load_tabular`."""


@dataclass
class SplitTable:
    """The accepted rows of one split: the features, and the targets.

    The features are either ``columns`` (Python lists, as tests build them) or ``table``
    (a PyArrow table, as :func:`load_tabular` builds it, NFR-2: one 8-byte number or one
    short string per value instead of a Python object). Read them through
    :meth:`column` and :meth:`features`, which work with either.
    """

    columns: dict[str, list[Any]] = field(default_factory=lambda: dict[str, list[Any]]())
    target: list[Any] = field(default_factory=lambda: list[Any]())
    groups: list[str] = field(default_factory=lambda: list[str]())
    """Each row's split group (DATA-4.2), so cross-validation folds keep groups whole."""
    table: Any = None
    """The features as :func:`to_arrow` builds them, when the split was loaded columnar."""

    def __len__(self) -> int:
        return len(self.target)

    def column(self, name: str) -> list[Any]:
        """One feature's values as a list (built from ``table`` if the split is columnar)."""
        if self.table is not None:
            return list(self.table.column(name).to_pylist())
        return self.columns[name]

    def names(self) -> list[str]:
        return list(self.table.column_names) if self.table is not None else list(self.columns)

    def take(self, rows: Sequence[int]) -> "SplitTable":
        """The rows at ``rows``, in that order: a cross-validation fold (HPO-1.2)."""
        index = [int(i) for i in rows]
        target = [self.target[i] for i in index]
        groups = [self.groups[i] for i in index]
        if self.table is not None:
            positions = pa.array(index, type=pa.int64())  # typed, so an empty fold works
            return SplitTable(target=target, groups=groups, table=self.table.take(positions))
        return SplitTable(
            {name: [values[i] for i in index] for name, values in self.columns.items()},
            target,
            groups,
        )

    def empty(self) -> "SplitTable":
        """No rows, the same features."""
        return self.take([])

    def distinct(self, name: str) -> int:
        """How many distinct values a feature has, missing values aside."""
        if self.table is not None:
            return int(pc.count_distinct(self.table.column(name), mode="only_valid").as_py())
        return len({v for v in self.columns[name] if v is not None})


@dataclass(frozen=True)
class TabularData:
    schema: TableSchema
    task: SupervisedTask
    splits: dict[str, SplitTable]

    @property
    def features(self) -> list[str]:
        """The features a model sees: every feature but those set to ``ignore`` (DATA-7.3)."""
        return [c.name for c in self.schema.columns if c.role == "feature" and not c.ignored]

    def _encoded(self, *encodings: str) -> list[str]:
        return [
            c.name
            for c in self.schema.columns
            if c.role == "feature" and c.effective_encoding() in encodings
        ]

    @property
    def numeric(self) -> list[str]:
        return self._encoded("number")

    @property
    def categorical(self) -> list[str]:
        """One-hot columns. A classical model one-hot encodes ``embedding`` columns too
        (ADR-0019 rule 29)."""
        return self._encoded("one_hot", "embedding")

    @property
    def one_hot(self) -> list[str]:
        """One-hot columns for a network (``embedding`` columns are apart there)."""
        return self._encoded("one_hot")

    @property
    def embedded(self) -> list[str]:
        """``embedding`` columns: a network looks each category up in an ``Embedding``."""
        return self._encoded("embedding")

    @property
    def ordinal(self) -> list[tuple[str, tuple[str, ...]]]:
        """``ordinal`` columns with their category order (DATA-7.3)."""
        return [
            (c.name, c.order or ())
            for c in self.schema.columns
            if c.role == "feature" and c.effective_encoding() == "ordinal"
        ]

    @property
    def text_columns(self) -> list[str]:
        """Columns handed to scikit-learn as strings: one-hot, then ordinal."""
        return [*self.categorical, *(name for name, _ in self.ordinal)]

    @property
    def classes(self) -> list[str]:
        """The train split's classes, sorted; empty for regression."""
        if self.task != "classification":
            return []
        return sorted({str(v) for v in self.splits["train"].target})

    def arrow(self, split: str) -> Any:
        """The split's features as a PyArrow table: numbers as float64, categories as strings."""
        part = self.splits[split]
        if part.table is not None:
            return part.table
        return to_arrow(part.columns, self.numeric, self.text_columns)

    def facts(self) -> DataFacts:
        train = self.splits["train"]
        width = (
            len(self.numeric)
            + len(self.ordinal)
            + sum(train.distinct(name) + 1 for name in self.categorical)
        )
        return DataFacts(train_rows=len(train), encoded_width=width)


@dataclass(frozen=True)
class TabularSummary:
    """What checks on a tabular split need, without its rows (NFR-2, E-026): the schema,
    the task, the train split's size, each categorical column's distinct train values and
    the classes. :func:`summarise_tabular` makes it in one streamed pass."""

    schema: TableSchema
    task: SupervisedTask
    train_rows: int
    distinct: Mapping[str, frozenset[Any]]
    """Per one-hot and embedding column, its non-null values in the train split."""
    classes: tuple[str, ...]
    """The train split's classes, sorted, as :attr:`TabularData.classes`; empty for
    regression."""

    @property
    def columns(self) -> TabularData:
        """The column lists (:attr:`TabularData.numeric` and the rest), with no rows."""
        return TabularData(self.schema, self.task, {})

    def facts(self) -> DataFacts:
        """Equal to ``load_tabular(manifest).facts()``."""
        lists = self.columns
        width = (
            len(lists.numeric)
            + len(lists.ordinal)
            + sum(len(self.distinct[name]) + 1 for name in lists.categorical)
        )
        return DataFacts(train_rows=self.train_rows, encoded_width=width)


def summarise_tabular(manifest: Path) -> TabularSummary:
    """A tabular split version's :class:`TabularSummary`, holding one batch of rows at a
    time and only the distinct values (NFR-2, E-026)."""
    schema = table_schema_of(manifest)
    if schema is None:
        raise StratalError(
            f"{manifest.name} carries no table schema; it is not a tabular version.",
            suggested_action="Train classical models on a split of a tabular dataset.",
        )
    task = table_task(schema)
    wanted = TabularData(schema, task, {}).categorical
    seen: dict[str, set[Any]] = {name: set() for name in wanted}
    classes: set[str] = set()
    train_rows = 0
    columns = ["status", "split", *(["record"] if wanted else [])]
    columns += ["label"] if task == "classification" else []
    for row in iter_rows(manifest, columns=columns, batch_size=20_000):
        if row["status"] != STATUS_ACCEPTED or row["split"] != "train":
            continue
        train_rows += 1
        if task == "classification":
            classes.add(str(row["label"]))
        if wanted:
            values: dict[str, Any] = json.loads(row["record"]) if row["record"] else {}
            for name in wanted:
                if (value := values.get(name)) is not None:
                    seen[name].add(value)
    if not train_rows:
        raise StratalError(
            f"{manifest.name} has no accepted train rows.",
            suggested_action="Check the split's proportions and the clean stage's rejections.",
        )
    return TabularSummary(
        schema,
        task,
        train_rows,
        {name: frozenset(values) for name, values in seen.items()},
        tuple(sorted(classes)),
    )


def to_arrow(
    columns: Mapping[str, Sequence[Any]], numeric: Sequence[str], categorical: Sequence[str]
) -> Any:
    # float() first, as table_prep does for networks: Arrow refuses an integer beyond 2**53
    # in a float64 column instead of rounding it, which crashed classical runs on such data.
    arrays = [
        pa.array([None if v is None else float(v) for v in columns[n]], type=pa.float64())
        for n in numeric
    ]
    arrays += [pa.array(list(columns[n]), type=pa.string()) for n in categorical]
    return pa.Table.from_arrays(arrays, names=[*numeric, *categorical])


def records_table(
    records: Iterable[Mapping[str, Any]], numeric: Sequence[str], categorical: Sequence[str]
) -> Any:
    """Records (values by column name) as a table, e.g. the one record ``/predict`` scores."""
    rows = list(records)
    columns = {n: [r.get(n) for r in rows] for n in [*numeric, *categorical]}
    return to_arrow(columns, numeric, categorical)


def load_tabular(manifest: Path) -> TabularData:
    """A tabular split version's accepted rows, by split, columnar (NFR-2, ADR-0019 rule 34).

    Each split's features become one PyArrow table, built ``_LOAD_CHUNK`` rows at a time
    with :func:`to_arrow`, so the values are exactly those it gives for the same lists;
    only one chunk is ever held as Python objects.
    """
    schema = table_schema_of(manifest)
    if schema is None:
        raise StratalError(
            f"{manifest.name} carries no table schema; it is not a tabular version.",
            suggested_action="Train classical models on a split of a tabular dataset.",
        )
    task = table_task(schema)
    lists = TabularData(schema, task, {})
    numeric, text = lists.numeric, lists.text_columns
    names = [*numeric, *text]
    splits: dict[str, SplitTable] = {s: SplitTable() for s in ("train", "val", "test")}
    pending: dict[str, dict[str, list[Any]]] = {s: {n: [] for n in names} for s in splits}
    chunks: dict[str, list[Any]] = {s: [] for s in splits}

    def flush(split: str) -> None:
        chunks[split].append(to_arrow(pending[split], numeric, text))
        pending[split] = {n: [] for n in names}

    columns = ["row_key", "status", "split", "record", "label", "target_value", "split_group"]
    for row in iter_rows(manifest, columns=columns, batch_size=20_000):
        if row["status"] != STATUS_ACCEPTED or row["split"] not in splits:
            continue
        split = str(row["split"])
        values: dict[str, Any] = json.loads(row["record"]) if row["record"] else {}
        buffer = pending[split]
        for name in names:
            buffer[name].append(values.get(name))
        part = splits[split]
        part.target.append(row["label"] if task == "classification" else row["target_value"])
        part.groups.append(str(row["split_group"] or row["row_key"]))
        if names and len(buffer[names[0]]) == _LOAD_CHUNK:
            flush(split)
    for split, part in splits.items():
        flush(split)
        part.table = pa.concat_tables(chunks[split]).combine_chunks()
        chunks[split].clear()
    if not splits["train"]:
        raise StratalError(
            f"{manifest.name} has no accepted train rows.",
            suggested_action="Check the split's proportions and the clean stage's rejections.",
        )
    return TabularData(schema, task, splits)
