"""Tests for M17 Part 1: text_corpus LM branch, train_tokenizer, and SampleTokenizer (DATA-4.9)."""

import array
import json
from pathlib import Path
from typing import Any

import pytest

from stratal.data.records import TEXT_CORPUS, content_hash
from stratal.data.split_stage import SplitConfig, run_split
from stratal.data.tokenizer_stage import (
    SampleTokenizer,
    TrainTokenizerConfig,
    run_train_tokenizer,
    tokenizer_metadata,
)
from stratal.data.versioning import derive_version_identity
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import COLUMNS, STATUS_ACCEPTED, Row, write_manifest


class _NullSink:
    def emit(self, **kwargs: Any) -> None:
        return None


def _write_clean_corpus_manifest(path: Path, docs: list[str]) -> None:
    rows: list[Row] = []
    for idx, text in enumerate(docs):
        r: Row = {c: None for c in COLUMNS}
        r["row_key"] = f"doc_{idx:03d}.txt"
        r["status"] = STATUS_ACCEPTED
        r["sha256"] = content_hash(text)
        r["text"] = text
        rows.append(r)
    write_manifest(path, rows, metadata={"stratal.stage": "clean_text"})


def test_DATA_4_9_sample_tokenizer_bpe_and_unigram_pure_python() -> None:
    bpe_json = json.dumps(
        {
            "added_tokens": [
                {"id": 0, "content": "<pad>"},
                {"id": 1, "content": "<bos>"},
                {"id": 2, "content": "<eos>"},
                {"id": 3, "content": "<unk>"},
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<pad>": 0,
                    "<bos>": 1,
                    "<eos>": 2,
                    "<unk>": 3,
                    "h": 4,
                    "e": 5,
                    "l": 6,
                    "o": 7,
                    "he": 8,
                    "ll": 9,
                    "hello": 10,
                    "Ġ": 11,
                    "w": 12,
                    "r": 13,
                    "d": 14,
                    "Ġworld": 15,
                    "Ġw": 16,
                    "or": 17,
                    "ld": 18,
                    "Ġwor": 19,
                },
                "merges": [
                    "h e",
                    "l l",
                    "he ll",
                    "hell o",
                    "Ġ w",
                    "o r",
                    "l d",
                    "Ġw or",
                    "Ġwor ld",
                ],
            },
        }
    )
    # Note: merges includes "hell o" after "he ll" -> let's ensure vocab has "hell"
    raw = json.loads(bpe_json)
    raw["model"]["vocab"]["hell"] = 20
    tok = SampleTokenizer.from_json(json.dumps(raw))
    pieces = tok.encode_pieces("hello world")
    assert [p.id for p in pieces] == [10, 15]
    assert tok.decode([p.id for p in pieces]) == "hello world"

    uni_json = json.dumps(
        {
            "added_tokens": [{"id": 3, "content": "<unk>"}],
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
            "model": {
                "type": "Unigram",
                "unk_id": 3,
                "vocab": [
                    ["<pad>", 0.0],
                    ["<bos>", 0.0],
                    ["<eos>", 0.0],
                    ["<unk>", 0.0],
                    ["▁hello", -1.0],
                    ["▁world", -1.2],
                    ["▁", -5.0],
                    ["h", -6.0],
                ],
            },
        }
    )
    utok = SampleTokenizer.from_json(uni_json)
    upieces = utok.encode_pieces("hello world")
    assert [p.id for p in upieces] == [4, 5]
    assert utok.decode([p.id for p in upieces]).strip() == "hello world"


@pytest.mark.ml
def test_DATA_4_9_split_and_train_tokenizer_bpe_and_unigram(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    data_dir = tmp_path / "data"
    clean_manifest = tmp_path / "clean.parquet"
    docs = [
        f"Document {i}: the quick brown fox jumps over the lazy dog near river {i % 7}."
        for i in range(40)
    ]
    _write_clean_corpus_manifest(clean_manifest, docs)

    split_res = run_split(
        parent_manifest=clean_manifest,
        parent_version_id="ds_clean0000001",
        data_dir=data_dir,
        config=SplitConfig(
            train=0.8, val=0.1, test=0.1, seed=42, stratum_keys=(), leakage_distance=0
        ),
        derive=derive_version_identity,
        sink=_NullSink(),
        previous=None,
        dtype=TEXT_CORPUS,
    )
    assert split_res.report["leakage_check"]["passed"] is True
    assert split_res.report["splits"]["train"]["rows"] > 0
    assert split_res.report["splits"]["val"]["rows"] > 0
    assert split_res.report["splits"]["test"]["rows"] > 0

    split_manifest = data_dir / split_res.record.manifest_relpath

    # Train BPE tokenizer strictly on train split
    bpe_res = run_train_tokenizer(
        parent_manifest=split_manifest,
        parent_version_id=split_res.record.version_id,
        data_dir=data_dir,
        config=TrainTokenizerConfig(kind="bpe", vocab_size=300, min_frequency=1, max_length=64),
        derive=derive_version_identity,
        sink=_NullSink(),
    )
    bpe_manifest = data_dir / bpe_res.record.manifest_relpath
    meta = tokenizer_metadata(bpe_manifest)
    assert meta is not None
    assert meta["kind"] == "bpe"
    assert meta["actual_vocab_size"] <= 300
    assert meta["train_tokens"] > 0
    assert meta["val_tokens"] > 0
    assert meta["test_tokens"] > 0
    assert meta["test_bytes"] > 0

    blobs = BlobStore(data_dir)
    for key in ("sha256", "train_tokens_sha256", "val_tokens_sha256", "test_tokens_sha256"):
        assert blobs.path_for(meta[key]).is_file()

    # Verify packed uint32 blob length matches reported train_tokens
    raw_u32 = blobs.path_for(meta["train_tokens_sha256"]).read_bytes()
    arr = array.array("I")
    arr.frombytes(raw_u32)
    assert len(arr) == meta["train_tokens"]

    # Verify pure-Python SampleTokenizer reads the exact Rust-generated tokenizer.json
    tok_json = blobs.path_for(meta["sha256"]).read_text(encoding="utf-8")
    sample_tok = SampleTokenizer.from_json(tok_json)
    pieces = sample_tok.encode_pieces("the quick brown fox")
    assert len(pieces) > 0
    assert sample_tok.decode([p.id for p in pieces]) == "the quick brown fox"

    # Diagnostics recorded in counts["tokenizer"]
    diag = bpe_res.record.counts["tokenizer"]
    assert diag["splits"]["train"]["unk_rate"] == 0.0
    assert diag["splits"]["train"]["bytes_per_token"] > 0.0

    # Also verify Unigram tokenizer succeeds
    uni_res = run_train_tokenizer(
        parent_manifest=split_manifest,
        parent_version_id=split_res.record.version_id,
        data_dir=data_dir,
        config=TrainTokenizerConfig(kind="unigram", vocab_size=260, min_frequency=1, max_length=64),
        derive=derive_version_identity,
        sink=_NullSink(),
    )
    assert uni_res.tokenizer_meta["kind"] == "unigram"
    assert uni_res.tokenizer_meta["train_tokens"] > 0


def test_E044_streaming_diagnostics_matches_batch_exactly() -> None:
    from stratal.data.tokenizer_stats import (
        StreamingTokenizerDiagnostics,
        compute_tokenizer_diagnostics,
    )

    split_docs = {
        "train": [
            ("hello world", [10, 11, 12]),
            ("hello stratal", [10, 13, 3, 14]),
        ],
        "val": [("world", [11])],
        "test": [("stratal test", [13, 15])],
    }
    expected = compute_tokenizer_diagnostics(
        split_docs, vocab_size=32, actual_vocab_size=20, unk_id=3
    )
    acc = StreamingTokenizerDiagnostics(vocab_size=32, actual_vocab_size=20, unk_id=3)
    for split_name, pairs in split_docs.items():
        for text, ids in pairs:
            acc.update(split_name, text, ids)
    assert acc.finalize().to_dict() == expected.to_dict()
