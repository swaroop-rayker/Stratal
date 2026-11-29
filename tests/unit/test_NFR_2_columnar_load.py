"""NFR-2, ADR-0019 rule 34: the columnar load gives exactly what the old list-based load did.

``load_tabular`` used to hold every value as a Python object, and ``TabularData.arrow``
then converted those lists with ``to_arrow``. Now each split is built as an Arrow table, a
chunk at a time. These tests keep a copy of the old load and require the same tables, the
same targets and groups, the same facts and the same cross-validation folds, on values
chosen to be awkward: missing, large integers, Unicode, empty strings, booleans.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from stratal.data.dataset_types import Column, TableSchema
from stratal.data.records import META_TABLE_SCHEMA, schema_to_json, table_schema_of, table_task
from stratal.ml import data as ml_data
from stratal.ml.data import TabularData, load_tabular, to_arrow
from stratal.storage.manifest import STATUS_ACCEPTED, Row, iter_rows, write_manifest

SCHEMA = TableSchema(
    (
        Column("x", "numeric"),
        Column("big", "numeric"),
        Column("skip", "numeric", encoding="ignore"),
        Column("grade", "categorical", encoding="ordinal", order=("lo", "hi")),
        Column("word", "categorical"),
        Column("tag", "categorical", encoding="embedding"),
        Column("y", "categorical", "target"),
    )
)
WORDS = ("rouge", "été", "", "naïve", "日本", None)


def _record(i: int) -> dict[str, Any]:
    return {
        "x": None if i % 9 == 0 else (i if i % 2 else i + 0.25),
        "big": 2**60 + i,  # beyond float64's exact integers: rounded the same either way
        "skip": "never read",
        "grade": ("lo", "hi", "mid", None)[i % 4],
        "word": WORDS[i % len(WORDS)],
        "tag": f"t{i % 5}",
    }


def _manifest(path: Path, records: list[dict[str, Any]]) -> Path:
    def rows() -> list[Row]:
        out: list[Row] = []
        for i, record in enumerate(records):
            rejected = i % 11 == 0
            out.append(
                {
                    "row_key": f"t.csv#{i:07d}",
                    "sha256": "a" * 64,
                    "status": "rejected" if rejected else "accepted",
                    "decided_at_stage": "clean" if rejected else None,
                    "reason_code": "missing_value" if rejected else None,
                    "split": None if rejected else ("train", "train", "val", "test")[i % 4],
                    "split_group": f"g{i // 3}" if i % 5 else None,
                    "record": json.dumps(record),
                    "label": ("a", "b")[i % 2],
                }
            )
        return out

    write_manifest(path, rows(), metadata={META_TABLE_SCHEMA: schema_to_json(SCHEMA)})
    return path


def _old_load(manifest: Path) -> dict[str, dict[str, list[Any]]]:
    """The list-based load as it was before rule 34 (columns, target and groups by split)."""
    schema = table_schema_of(manifest)
    assert schema is not None
    task = table_task(schema)
    features = [c.name for c in schema.columns if c.role == "feature" and not c.ignored]
    splits: dict[str, dict[str, list[Any]]] = {
        s: {**{n: [] for n in features}, "__target": [], "__groups": []}
        for s in ("train", "val", "test")
    }
    for row in iter_rows(
        manifest,
        columns=["row_key", "status", "split", "record", "label", "target_value", "split_group"],
    ):
        if row["status"] != STATUS_ACCEPTED or row["split"] not in splits:
            continue
        values: dict[str, Any] = json.loads(row["record"]) if row["record"] else {}
        part = splits[str(row["split"])]
        for name in features:
            part[name].append(values.get(name))
        part["__target"].append(row["label"] if task == "classification" else row["target_value"])
        part["__groups"].append(str(row["split_group"] or row["row_key"]))
    return splits


def _outcome(make: Any) -> Any:
    """A table, or the type of the error making it raised."""
    try:
        return make()
    except Exception as exc:  # the old and new paths must fail alike, too
        return type(exc).__name__


@pytest.mark.parametrize("rows", [200, 5])
def test_NFR_2_the_columnar_load_equals_the_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    monkeypatch.setattr(ml_data, "_LOAD_CHUNK", 7)  # every split crosses chunk boundaries
    path = _manifest(tmp_path / "m.parquet", [_record(i) for i in range(rows)])
    old = _old_load(path)
    data = load_tabular(path)
    lists = TabularData(data.schema, data.task, {})

    for split, columns in old.items():
        expected = to_arrow(columns, lists.numeric, lists.text_columns)
        assert data.arrow(split).equals(expected), split
        assert data.splits[split].target == columns["__target"]
        assert data.splits[split].groups == columns["__groups"]
        for name in lists.numeric + lists.text_columns:
            assert data.splits[split].column(name) == expected.column(name).to_pylist()
    assert data.arrow("train").column_names == ["x", "big", "word", "tag", "grade"]


def test_NFR_2_facts_and_folds_are_the_same_columnar_or_not(tmp_path: Path) -> None:
    path = _manifest(tmp_path / "m.parquet", [_record(i) for i in range(120)])
    data = load_tabular(path)
    train = data.splits["train"]
    as_lists = ml_data.SplitTable(
        {n: train.column(n) for n in train.names()}, list(train.target), list(train.groups)
    )
    listed = TabularData(data.schema, data.task, {**data.splits, "train": as_lists})

    assert data.facts() == listed.facts()
    fold = [5, 0, 17, 3]
    assert train.take(fold).table.equals(listed.arrow("train").take(fold))
    assert train.take(fold).target == as_lists.take(fold).target
    assert train.empty().table.num_rows == 0
    assert train.empty().table.column_names == train.table.column_names


def test_NFR_2_a_value_the_lists_refused_is_refused_alike(tmp_path: Path) -> None:
    """A boolean in a categorical column: whatever the old conversion did, the new one does."""
    records = [_record(i) for i in range(30)]
    records[4]["word"] = True
    path = _manifest(tmp_path / "m.parquet", records)
    old = _old_load(path)
    lists = TabularData(SCHEMA, "classification", {})

    def old_tables() -> list[Any]:
        return [to_arrow(c, lists.numeric, lists.text_columns) for c in old.values()]

    def new_tables() -> list[Any]:
        data = load_tabular(path)
        return [data.arrow(s) for s in ("train", "val", "test")]

    before, after = _outcome(old_tables), _outcome(new_tables)
    if isinstance(before, str):
        assert after == before
    else:
        assert all(a.equals(b) for a, b in zip(after, before, strict=True))
