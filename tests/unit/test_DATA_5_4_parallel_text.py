# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""DATA-5.4: parallel text is read, sampled and checked (ADR-0028 rules 9 to 13).

The ingest reader and the pair checks, on small files written here; the pipeline through
ingest, clean_text and split is ``tests/integration/test_DATA_5_4_parallel_pipeline.py``.
"""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from stratal.core.errors import StratalError, ValidationFailed
from stratal.data.parallel import (
    PairChecks,
    ParallelIngest,
    check_record,
    clean_side,
    file_split,
    own_split_of,
    pair_problem,
    parallel_rows,
    script_share,
)
from stratal.data.parallel_view import preview
from stratal.data.record_clean import CleanTextConfig

CHECKS = PairChecks()
HI = "आपकी कार में ब्लैक बॉक्स?"


def test_DATA_5_4_AC1_empty_and_mismatched_pairs_are_rejected() -> None:
    assert pair_problem("", HI, "en", "hi", CHECKS) == ("empty_side", "the source is empty")
    assert pair_problem("A box?", "", "en", "hi", CHECKS) == ("empty_side", "the target is empty")
    code, detail = pair_problem("Open", "फ़ाइल खोलने के लिए ऊपर दिए गए मेनू", "en", "hi", CHECKS) or (
        "",
        "",
    )
    assert code == "length_ratio" and "4 characters" in detail
    assert pair_problem("GNOME panel", "GNOME panel", "en", "hi", CHECKS) == (
        "script_mismatch",
        "the target is 0% Hindi script",
    )
    assert pair_problem("x" * 1001, "y" * 1001, "en", "hi", CHECKS)[0] == "too_long"  # type: ignore[index]
    assert pair_problem("A black box in your car?", HI, "en", "hi", CHECKS) is None


def test_DATA_5_4_scripts_and_cleaning() -> None:
    assert script_share(HI, "hi") == pytest.approx(1.0)
    assert script_share("ನಿಮ್ಮ ಕಾರಿನಲ್ಲಿ", "kn") == pytest.approx(1.0)
    assert script_share("GNOME पटल", "hi") < 0.5
    assert script_share("2026 · 14:05", "en") == 1.0  # no letters: nothing to mismatch
    assert clean_side("  <b>Hello</b>\x07  world \n") == "Hello world"
    assert [
        file_split(p)
        for p in ("train-0.parquet", "validation.tsv", "dev_1.csv", "test.jsonl", "all.tsv")
    ] == [
        "train",
        "val",
        "val",
        "test",
        None,
    ]


def test_DATA_5_4_ingest_languages_must_differ() -> None:
    with pytest.raises(ValidationError):
        ParallelIngest(source_lang="en", target_lang="en")
    with pytest.raises(ValidationError):
        ParallelIngest(source_lang="en", target_lang="fr")  # type: ignore[arg-type]


def _iitb_like(folder: Path) -> None:
    def write(name: str, pairs: list[tuple[str, str]]) -> None:
        table = pa.table({"translation": [{"en": e, "hi": h} for e, h in pairs]})
        pq.write_table(table, folder / name)

    write(
        "train-00000-of-00001.parquet",
        [(f"Sentence number {i}.", f"वाक्य संख्या {i}।") for i in range(20)] + [("GNOME", "GNOME")],
    )
    write("validation-00000-of-00001.parquet", [("A box?", "एक बक्सा?")])
    write("test-00000-of-00001.parquet", [("A black box in your car?", HI), ("Open", "")])
    (folder / "README.md").write_text("not data", encoding="utf-8")


def test_DATA_5_4_parquet_nested_columns_own_split_and_order(tmp_path: Path) -> None:
    _iitb_like(tmp_path)
    config = ParallelIngest(
        source_column="translation.en",
        target_column="translation.hi",
        source_lang="en",
        target_lang="hi",
        own_split=True,
    )
    rows = list(
        parallel_rows(tmp_path, [p.name for p in tmp_path.iterdir()], config, stage="ingest")
    )
    keys = [r["row_key"] for r in rows]
    assert keys == sorted(keys) and len(rows) == 25
    readme = next(r for r in rows if r["row_key"] == "README.md")
    assert readme["reason_code"] == "unsupported_format"
    first = next(r for r in rows if r["row_key"] == "test-00000-of-00001.parquet#000000001")
    assert json.loads(first["record"]) == {
        "source": "A black box in your car?",
        "target": HI,
        "own_split": "test",
    }
    assert first["text"] == f"A black box in your car?\n{HI}"
    assert own_split_of(first["record"]) == "test" and own_split_of('{"a":1}') is None


def test_DATA_5_4_sample_draws_good_training_pairs_and_keeps_the_rest(tmp_path: Path) -> None:
    _iitb_like(tmp_path)
    config = ParallelIngest(
        source_column="translation.en",
        target_column="translation.hi",
        source_lang="en",
        target_lang="hi",
        own_split=True,
        sample_train=5,
        sample_seed=17,
    )
    names = [p.name for p in tmp_path.iterdir()]
    rows = [r for r in parallel_rows(tmp_path, names, config, stage="ingest") if r.get("record")]
    by_split: dict[str | None, int] = {}
    for row in rows:
        split = own_split_of(row["record"])
        by_split[split] = by_split.get(split, 0) + 1
    assert by_split == {"train": 5, "val": 1, "test": 2}  # the bad "Open" test pair is kept
    assert all("GNOME" not in r["text"] for r in rows)  # a failing training pair is never drawn
    again = [r["row_key"] for r in parallel_rows(tmp_path, names, config, stage="ingest")]
    assert again == [r["row_key"] for r in parallel_rows(tmp_path, names, config, stage="ingest")]


def test_DATA_5_4_tsv_and_jsonl_sources(tmp_path: Path) -> None:
    (tmp_path / "pairs.tsv").write_text("src\ttgt\nGood morning.\tಶುಭೋದಯ.\n", encoding="utf-8")
    (tmp_path / "more.jsonl").write_text(
        json.dumps({"src": "Thank you.", "tgt": "ಧನ್ಯವಾದ."}) + "\nnot json\n", encoding="utf-8"
    )
    config = ParallelIngest(source_lang="en", target_lang="kn")
    rows = list(parallel_rows(tmp_path, ["pairs.tsv", "more.jsonl"], config, stage="ingest"))
    accepted = [json.loads(r["record"])["target"] for r in rows if r["status"] == "accepted"]
    assert accepted == ["ಧನ್ಯವಾದ.", "ಶುಭೋದಯ."]
    assert [r["reason_code"] for r in rows if r["status"] == "rejected"] == ["missing_field"]


def test_DATA_5_4_clean_record_and_config_ids() -> None:
    record = json.dumps({"source": " A <i>black</i> box ", "target": HI, "own_split": "test"})
    cleaned, text, problem = check_record(record, "en", "hi", CHECKS)
    assert problem is None and json.loads(cleaned)["source"] == "A black box"
    assert json.loads(cleaned)["own_split"] == "test" and text.startswith("A black box\n")
    assert "pairs" not in CleanTextConfig().model_dump(mode="json")  # old versions keep their IDs
    assert (
        CleanTextConfig(pairs=PairChecks()).model_dump(mode="json")["pairs"]["max_length_ratio"]
        == 3.0
    )


def test_DATA_5_4_preview_reads_the_folder_with_defaults(tmp_path: Path) -> None:
    source = tmp_path / "iitb"
    source.mkdir()
    _iitb_like(source)
    found = preview(str(source), tmp_path)
    assert [(f["path"], f["rows"], f["split"]) for f in found["files"]] == [
        ("test-00000-of-00001.parquet", 2, "test"),
        ("train-00000-of-00001.parquet", 21, "train"),
        ("validation-00000-of-00001.parquet", 1, "val"),
    ]  # the README is not a pair file
    assert found["columns"] == ["translation.en", "translation.hi"]
    assert (found["source_column"], found["target_column"]) == ("translation.en", "translation.hi")
    assert (found["source_lang"], found["target_lang"]) == ("en", "hi")
    assert found["own_split"] is True and found["problem"] is None
    assert [p["source"] for p in found["pairs"]] == [f"Sentence number {i}." for i in range(5)]
    assert found["script"]["target"]["share"] > 0.9
    assert found["script"]["target"]["looks_like"] == "hi"


def test_DATA_5_4_preview_flags_a_column_in_the_wrong_script(tmp_path: Path) -> None:
    source = tmp_path / "iitb"
    source.mkdir()
    _iitb_like(source)
    found = preview(str(source), tmp_path, target_column="translation.en", target_lang="hi")
    assert found["problem"] == {
        "title": "The target column is 0 % Devanagari: is it Hindi?",
        "detail": "The column translation.en was chosen as the target; it looks like English.",
    }
    with pytest.raises(ValidationFailed):
        preview(str(tmp_path.parent), source)  # only folders under the sources folder
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValidationFailed, match="holds no"):
        preview(str(tmp_path / "empty"), tmp_path)


def test_DATA_5_4_tsv_preview_and_plain_columns(tmp_path: Path) -> None:
    source = tmp_path / "pairs"
    source.mkdir()
    (source / "pairs.tsv").write_text("src\ttgt\nGood morning.\tಶುಭೋದಯ.\n", encoding="utf-8")
    found = preview(str(source), tmp_path)
    assert found["columns"] == ["src", "tgt"] and found["files"][0]["rows"] == 1
    assert (found["source_lang"], found["target_lang"]) == (None, None)  # not in the names
    assert found["own_split"] is False and found["problem"] is None
    assert found["script"]["target"]["looks_like"] == "kn"


def test_DATA_5_4_ingest_refuses_a_column_in_the_wrong_script(tmp_path: Path) -> None:
    _iitb_like(tmp_path)
    config = ParallelIngest(
        source_column="translation.en",
        target_column="translation.en",
        source_lang="en",
        target_lang="hi",
    )
    with pytest.raises(StratalError, match="is it Hindi"):
        list(parallel_rows(tmp_path, [p.name for p in tmp_path.iterdir()], config, stage="ingest"))
