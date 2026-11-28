"""Synthetic split versions for tables and texts, written as real manifests (NFR-2 tests).

A table split has every encoding (number, ignore, ordinal, one-hot, embedding), missing
values, a one-hot value seen only outside train, and rejected rows; a token split has
token IDs as the tokenize stage writes them. Rows are in ``row_key`` order, as every
manifest is.
"""

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from stratal.data.dataset_types import Column, TableSchema
from stratal.data.records import META_TABLE_SCHEMA, META_VOCAB, schema_to_json
from stratal.storage.manifest import Row, write_manifest

COLOURS = ("red", "white", "rose")
CITIES = tuple(f"city{i}" for i in range(40))
SPLITS = ("train", "train", "val", "test")


def table_schema(target_kind: Literal["numeric", "categorical"]) -> TableSchema:
    return TableSchema(
        (
            Column("alcohol", "numeric"),
            Column("ash", "numeric", encoding="ignore"),
            Column("quality", "categorical", encoding="ordinal", order=("low", "mid", "high")),
            Column("colour", "categorical"),
            Column("city", "categorical", encoding="embedding"),
            Column("y", target_kind, "target"),
        )
    )


def table_split(path: Path, *, regression: bool, rows: int = 300) -> Path:
    """A tabular split version's manifest at ``path``, with ``rows`` rows."""

    def generate() -> Iterator[Row]:
        for i in range(rows):
            split = SPLITS[i % 4]
            record = {
                "alcohol": 10.0 + i % 7 if i % 17 else None,
                "ash": float(i),
                "quality": ("low", "mid", "high", None)[i % 4],
                "colour": COLOURS[i % 3] if i % 11 else None,
                "city": CITIES[i % 40],
            }
            if split != "train":
                record["colour"] = "green"  # seen only outside train: not a category
            rejected = i % 13 == 0
            yield {
                "row_key": f"t.csv#{i:07d}",
                "sha256": "a" * 64,
                "status": "rejected" if rejected else "accepted",
                "decided_at_stage": "clean" if rejected else None,
                "reason_code": "missing_value" if rejected else None,
                "split": None if rejected else split,
                "record": json.dumps(record),
                "label": None if regression else ("a", "b", "c")[i % 3],
                "target_value": float(i % 9) if regression else None,
            }

    schema = table_schema("numeric" if regression else "categorical")
    write_manifest(path, generate(), metadata={META_TABLE_SCHEMA: schema_to_json(schema)})
    return path


def token_split(path: Path, *, rows: int = 200, length: int = 8, size: int = 50) -> Path:
    """A tokenize version's manifest at ``path``: ``length`` token IDs below ``size`` per
    accepted row, three labels."""
    rng = random.Random(7)

    def generate() -> Iterator[Row]:
        for i in range(rows):
            rejected = i % 13 == 0
            yield {
                "row_key": f"t.jsonl#{i:07d}",
                "sha256": "a" * 64,
                "status": "rejected" if rejected else "accepted",
                "decided_at_stage": "clean" if rejected else None,
                "reason_code": "empty_text" if rejected else None,
                "split": None if rejected else SPLITS[i % 4],
                "label": ("a", "b", "c")[i % 3],
                "tokens": None
                if rejected
                else " ".join(str(rng.randrange(size)) for _ in range(length)),
            }

    vocab = {"sha256": "b" * 64, "size": size, "max_length": length}
    write_manifest(path, generate(), metadata={META_VOCAB: json.dumps(vocab)})
    return path
