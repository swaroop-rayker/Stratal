# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Tests for DATA-4.10: auto-detecting & streaming .parquet and .jsonl in text_corpus ingest."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from stratal.data.corpus import CorpusIngest, corpus_rows


def test_DATA_4_10_parquet_auto_detects_text_column_and_streams(tmp_path: Path) -> None:
    # 1. Standard column name ('text') alongside other string & int columns
    pq.write_table(
        pa.table({"id": [1, 2], "title": ["A", "B"], "text": ["Hello world.", "Second doc."]}),
        tmp_path / "std.parquet",
    )
    # 2. Single string column with custom name ('prose') alongside numeric columns
    pq.write_table(
        pa.table({"idx": [10, 20], "prose": ["Single string col 1.", "Single string col 2."]}),
        tmp_path / "single.parquet",
    )
    # 3. No text column (only ints) -> rejected with missing_text_column
    pq.write_table(pa.table({"a": [1, 2], "b": [3, 4]}), tmp_path / "no_str.parquet")
    # 4. Ambiguous multiple non-standard string columns -> rejected with missing_text_column
    pq.write_table(
        pa.table({"foo": ["x"], "bar": ["y"]}),
        tmp_path / "ambig.parquet",
    )
    # 5. Corrupt parquet -> rejected with invalid_parquet
    (tmp_path / "broken.parquet").write_bytes(b"not a parquet file")

    rows = list(
        corpus_rows(
            tmp_path,
            ["std.parquet", "single.parquet", "no_str.parquet", "ambig.parquet", "broken.parquet"],
            CorpusIngest(),
            stage="ingest",
        )
    )
    by_key = {str(r["row_key"]): r for r in rows}

    assert by_key["std.parquet#0000001"]["status"] == "accepted"
    assert by_key["std.parquet#0000001"]["text"] == "Hello world."
    assert by_key["std.parquet#0000001"]["format"] == "PARQUET"
    assert by_key["std.parquet#0000002"]["text"] == "Second doc."

    assert by_key["single.parquet#0000001"]["status"] == "accepted"
    assert by_key["single.parquet#0000001"]["text"] == "Single string col 1."

    assert by_key["no_str.parquet"]["status"] == "rejected"
    assert by_key["no_str.parquet"]["reason_code"] == "missing_text_column"

    assert by_key["ambig.parquet"]["status"] == "rejected"
    assert by_key["ambig.parquet"]["reason_code"] == "missing_text_column"
    assert "text_field" in str(by_key["ambig.parquet"]["reason_detail"])

    assert by_key["broken.parquet"]["status"] == "rejected"
    assert by_key["broken.parquet"]["reason_code"] == "invalid_parquet"

    # Explicit text_field override resolves ambiguous Parquet cleanly
    override_rows = list(
        corpus_rows(tmp_path, ["ambig.parquet"], CorpusIngest(text_field="bar"), stage="ingest")
    )
    assert len(override_rows) == 1
    assert override_rows[0]["status"] == "accepted"
    assert override_rows[0]["text"] == "y"


def test_DATA_4_10_jsonl_and_mixed_folder_stream_deterministically(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Heading\n\nMarkdown body.", encoding="utf-8")
    (tmp_path / "plain.txt").write_text("Plain text body.", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"\x00\x01")
    lines = [
        json.dumps({"content": "First jsonl doc."}),
        json.dumps({"id": 7, "passage_only": "Single string field."}),
        json.dumps({"a": 1, "b": 2}),
        "{broken json",
    ]
    (tmp_path / "data.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = list(
        corpus_rows(
            tmp_path,
            ["notes.md", "plain.txt", "skip.bin", "data.jsonl"],
            CorpusIngest(),
            stage="ingest",
        )
    )
    by_key = {str(r["row_key"]): r for r in rows}

    assert by_key["notes.md"]["status"] == "accepted"
    assert by_key["plain.txt"]["status"] == "accepted"
    assert by_key["skip.bin"]["reason_code"] == "unsupported_format"

    assert by_key["data.jsonl#0000001"]["status"] == "accepted"
    assert by_key["data.jsonl#0000001"]["text"] == "First jsonl doc."
    assert by_key["data.jsonl#0000001"]["format"] == "JSONL"

    assert by_key["data.jsonl#0000002"]["status"] == "accepted"
    assert by_key["data.jsonl#0000002"]["text"] == "Single string field."

    assert by_key["data.jsonl#0000003"]["status"] == "rejected"
    assert by_key["data.jsonl#0000003"]["reason_code"] == "missing_text_column"

    assert by_key["data.jsonl#0000004"]["status"] == "rejected"
    assert by_key["data.jsonl#0000004"]["reason_code"] == "invalid_json"
