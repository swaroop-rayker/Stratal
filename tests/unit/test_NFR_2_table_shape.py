"""NFR-2 (E-025): the builder's ends of a table come from one streamed pass, not the table.

SCR-08's spec check on a 2-million-row table killed the api: it fitted the training
preprocessing on every train row to learn two numbers. ``table_shape`` keeps only the
distinct categories and classes; these tests hold its shape equal to ``fit``'s, as
ADR-0017 rule 5 requires of the builder and training.
"""

from pathlib import Path

import pytest

from stratal.build.io import table_shape
from stratal.ml.data import load_tabular, summarise_tabular
from stratal.testing.synthetic_tables import table_split
from stratal.train.table_prep import fit


def _manifest(tmp_path: Path, *, regression: bool) -> Path:
    return table_split(tmp_path / "split.parquet", regression=regression)


@pytest.mark.parametrize("regression", [False, True])
def test_NFR_2_table_shape_equals_fit(tmp_path: Path, regression: bool) -> None:
    path = _manifest(tmp_path, regression=regression)

    shape, fitted = table_shape(path), fit(load_tabular(path))

    assert shape.width == fitted.width and shape.width > 0
    assert shape.outputs == fitted.outputs
    assert shape.classes == fitted.classes
    assert shape.task == fitted.task
    assert shape.names == fitted.names
    assert shape.categorical == fitted.categorical
    assert shape.embedded == fitted.embedded
    assert [c.order for c in shape.ordinal] == [c.order for c in fitted.ordinal]
    assert shape.columns() == fitted.columns()


@pytest.mark.parametrize("regression", [False, True])
def test_NFR_2_the_summary_gives_the_full_loads_facts(tmp_path: Path, regression: bool) -> None:
    """E-026: run requests are checked against a summary, not the loaded table."""
    path = _manifest(tmp_path, regression=regression)

    summary, data = summarise_tabular(path), load_tabular(path)

    assert summary.facts() == data.facts()
    assert summary.task == data.task
    assert list(summary.classes) == data.classes
    assert summary.train_rows == len(data.splits["train"])


def test_NFR_2_table_shape_skips_rows_outside_train(tmp_path: Path) -> None:
    shape = table_shape(_manifest(tmp_path, regression=False))

    [colour] = shape.categorical
    assert colour.categories == ("red", "rose", "white")
    assert shape.classes == ("a", "b", "c")
