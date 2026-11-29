"""NFR-2.AC4 (ADR-0023 rules 3, 4 and 7): the streamed fit and the compact files change no
result. Plain Python, so these run in ``dev``.

👤 ``fit_streamed``, ``encode_compact`` and ``encode_tokens_compact`` are the owner's; their
tests are strict expected failures until they are implemented, then the markers go.
Expected values come from today's in-memory path (``load_tabular``, ``fit``, ``encode``).
"""

import sys
from array import array
from pathlib import Path
from typing import Any

import pytest

from stratal.data.tokenize import decode_tokens
from stratal.ml.data import load_tabular
from stratal.storage.manifest import iter_rows
from stratal.testing.synthetic_tables import table_split, token_split
from stratal.train.table_prep import TablePrep, fit
from stratal.train.table_stream import (
    compact_width,
    encode_compact,
    encode_tokens_compact,
    fit_streamed,
)

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0023")
TASKS = pytest.mark.parametrize("regression", [False, True], ids=["classification", "regression"])


def _numbers(path: Path, typecode: str) -> list[Any]:
    values: array[Any] = array(typecode)
    values.frombytes(path.read_bytes())
    if sys.byteorder == "big":
        values.byteswap()  # the files are little-endian
    return values.tolist()


def _compact(prep: TablePrep, encoded: list[float]) -> list[float]:
    """``encode``'s vector back to the compact layout: one-hot blocks become slot indices."""
    lead = len(prep.numeric) + len(prep.ordinal)
    out, at = list(encoded[:lead]), lead
    for column in prep.categorical:
        block = encoded[at : at + len(column.categories) + 1]
        out.append(float(block.index(1.0)))
        at += len(block)
    return out + list(encoded[at:])


def _forbid_whole_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def whole(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the table was loaded whole")

    monkeypatch.setattr("stratal.ml.data.load_tabular", whole)
    monkeypatch.setattr("pyarrow.parquet.read_table", whole)


def test_NFR_2_AC4_compact_width_is_one_number_per_column(tmp_path: Path) -> None:
    prep = fit(load_tabular(table_split(tmp_path / "t.parquet", regression=False)))

    assert compact_width(prep) == 4  # alcohol, quality, colour, city; ash is ignored
    assert prep.raw_width == 1 + 1 + (3 + 1) + 1  # colour expands to its 3 categories + unknown


@TASKS
def test_NFR_2_AC4_streamed_fit_equals_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regression: bool
) -> None:
    path = table_split(tmp_path / "t.parquet", regression=regression)
    expected = fit(load_tabular(path))
    _forbid_whole_reads(monkeypatch)

    assert fit_streamed(path) == expected  # every statistic bit for bit, not approximately


@TASKS
def test_NFR_2_AC4_compact_file_holds_the_layout(tmp_path: Path, regression: bool) -> None:
    path = table_split(tmp_path / "t.parquet", regression=regression)
    data = load_tabular(path)
    prep = fit(data)

    for split in ("train", "val", "test"):
        part = data.splits[split]
        file = encode_compact(prep, path, split, tmp_path / "compact")

        assert (file.rows, file.width) == (len(part), compact_width(prep))
        assert file.input_type == "float32"
        assert file.target_type == ("float32" if regression else "int64")
        assert file.inputs == tmp_path / "compact" / f"{split}.inputs"
        rows = [
            _compact(prep, vector)
            for vector in prep.encode({n: part.column(n) for n in prep.names})
        ]
        flat = array("f", [value for row in rows for value in row]).tolist()  # float32 rounding
        assert _numbers(file.inputs, "f") == flat
        targets = array("f" if regression else "q", prep.target(part.target)).tolist()
        assert _numbers(file.targets, "f" if regression else "q") == targets


def test_NFR_2_AC4_compact_file_streams_and_handles_an_empty_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = table_split(tmp_path / "t.parquet", regression=False)
    prep = fit(load_tabular(path))
    _forbid_whole_reads(monkeypatch)

    file = encode_compact(prep, path, "holdout", tmp_path / "compact")

    assert file.rows == 0
    assert file.inputs.read_bytes() == b"" and file.targets.read_bytes() == b""
    assert not list((tmp_path / "compact").glob("*.part*"))


def test_NFR_2_AC4_token_file_holds_the_ids(tmp_path: Path) -> None:
    path = token_split(tmp_path / "tok.parquet", length=8)
    accepted = [r for r in iter_rows(path) if r["status"] == "accepted" and r["split"]]
    classes = sorted({str(r["label"]) for r in accepted})

    for split in ("train", "val", "test"):
        part = [r for r in accepted if r["split"] == split]
        file = encode_tokens_compact(path, split, tmp_path / "compact", length=8, classes=classes)

        assert (file.rows, file.width) == (len(part), 8)
        assert (file.input_type, file.target_type) == ("int32", "int64")
        ids = [i for r in part for i in decode_tokens(str(r["tokens"]))]
        assert _numbers(file.inputs, "i") == ids
        assert _numbers(file.targets, "q") == [classes.index(str(r["label"])) for r in part]
