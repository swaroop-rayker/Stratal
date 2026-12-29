"""What tables and texts share on their way through the pipeline (DATA-1.4, DATA-2.4, ADR-0019).

A tabular or labelled-text dataset has one manifest row per record, not per
file. The row keeps its values in fixed nullable columns (DATA_MODEL §5):

* a table: ``record`` (the feature values as canonical JSON), and the target in
  ``label`` (a category) or ``target_value`` (a number);
* a text: ``text``, its class in ``label``, and ``text_group`` for rows that
  must stay in one split group (the captions of one image).

``sha256`` is the hash of the row's content (the canonical record, or the
text), so exact duplicates are found the way they are for files. The table's
schema travels with every version as manifest metadata (``stratal.table_schema``),
and so does a tokenized version's vocabulary (``stratal.vocab``).
"""

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

from stratal.data.dataset_types import Column, TableSchema
from stratal.storage.manifest import read_metadata

TABULAR = "tabular"
LABELLED_TEXT = "labelled_text"
TEXT_CORPUS = "text_corpus"
"""Documents for retrieval, one row per file; chunked and indexed (DATA-5.3, ADR-0022)."""
INSTRUCTION_PAIRS = "instruction_pairs"
"""Instruction, optional input, output (DATA-5.3); M13's QLoRA data."""
PARALLEL_TEXT = "parallel_text"
"""Sentence pairs in two languages, for translation (DATA-5.4, ADR-0028 rules 9 to 13)."""
BOXES_MASKS = "boxes_masks"
"""Images with bounding boxes and optional per-pixel semantic masks (DATA-5.7, ADR-0033)."""
RECORD_TYPES = (TABULAR, LABELLED_TEXT, INSTRUCTION_PAIRS, PARALLEL_TEXT)
"""Dataset types whose rows are records rather than files, and which a split divides."""
TEXT_TYPES = (LABELLED_TEXT, TEXT_CORPUS, INSTRUCTION_PAIRS, PARALLEL_TEXT)
"""Dataset types whose rows carry a ``text``."""

META_TABLE_SCHEMA = "stratal.table_schema"
META_VOCAB = "stratal.vocab"
META_TOKENIZER = "stratal.tokenizer"
"""A text_corpus train_tokenizer version's subword tokenizer and packed token blobs (DATA-4.9)."""
META_LANGUAGES = "stratal.languages"
"""A parallel-text version's pair of languages, "en>hi" (DATA-5.4, ADR-0028 rule 9)."""
META_CLASSES = "stratal.classes"
"""JSON list of class names ordered by class_id for boxes_masks versions (DATA-5.7)."""
META_HAS_MASKS = "stratal.has_masks"
"""Whether a boxes_masks version has per-pixel semantic masks ("true"/"false", DATA-5.7)."""
INHERITED_METADATA = (
    META_TABLE_SCHEMA,
    META_VOCAB,
    META_TOKENIZER,
    META_LANGUAGES,
    META_CLASSES,
    META_HAS_MASKS,
)
"""Metadata a stage that keeps the rows passes on to the version it makes."""

Task = Literal["classification", "regression"]


def canonical_json(value: Any) -> str:
    """One fixed text form: keys sorted, no spaces, no NaN or infinity."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def table_task(schema: TableSchema) -> Task:
    """A categorical target is classification; a numeric one regression (ADR-0019 rule 2)."""
    target = next(c for c in schema.columns if c.role == "target")
    return "classification" if target.kind == "categorical" else "regression"


def column_to_json(column: Column) -> dict[str, Any]:
    """A column as stored. ``encoding`` and ``order`` only when set, so a schema without
    encodings is written exactly as before DATA-7.3 (ADR-0019 rule 29)."""
    out: dict[str, Any] = {"name": column.name, "kind": column.kind, "role": column.role}
    if column.encoding is not None:
        out["encoding"] = column.encoding
    if column.order is not None:
        out["order"] = list(column.order)
    return out


def column_from_json(raw: Mapping[str, Any]) -> Column:
    order = raw.get("order")
    return Column(
        str(raw["name"]),
        raw["kind"],
        raw["role"],
        raw.get("encoding"),
        tuple(str(x) for x in order) if order is not None else None,
    )


def schema_to_json(schema: TableSchema) -> str:
    return canonical_json(
        {"columns": [column_to_json(c) for c in schema.columns], "task": table_task(schema)}
    )


def schema_hash(schema: TableSchema) -> str:
    """The schema's SHA-256, recorded by the stages after ``transform`` in their config, so a
    table's schema is part of its versions' identity (ADR-0019 Addendum B, as built)."""
    return content_hash(schema_to_json(schema))


def schema_from_json(text: str) -> TableSchema:
    raw: dict[str, Any] = json.loads(text)
    return TableSchema(tuple(column_from_json(c) for c in raw["columns"]))


def table_schema_of(manifest: Path) -> TableSchema | None:
    """The table schema a version carries, or ``None`` for any other kind of data."""
    text = read_metadata(manifest).get(META_TABLE_SCHEMA)
    return schema_from_json(text) if text else None


def inherited_metadata(manifest: Path) -> dict[str, str]:
    """The data-describing metadata of ``manifest``, for the version made from it."""
    found = read_metadata(manifest)
    return {key: found[key] for key in INHERITED_METADATA if key in found}


def classes_of(manifest: Path) -> tuple[str, ...]:
    """Class names stored in ``stratal.classes`` metadata, or empty tuple."""
    raw = read_metadata(manifest).get(META_CLASSES)
    if not raw:
        return ()
    parsed: Any = json.loads(raw)
    if not isinstance(parsed, list):
        return ()
    items = cast(list[Any], parsed)
    return tuple(str(c) for c in items)


def has_masks_of(manifest: Path) -> bool:
    """Whether ``stratal.has_masks`` metadata marks semantic masks present."""
    return read_metadata(manifest).get(META_HAS_MASKS) == "true"


_SPACE = re.compile(r"\s+")
_INLINE_SPACE = re.compile(r"[ \t\f\v\u00a0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def normalise_text(text: str, *, form: Literal["NFKC"] = "NFKC", keep_lines: bool = False) -> str:
    """DATA-2.4: Unicode normalised, whitespace runs collapsed to one space, ends trimmed.

    With ``keep_lines`` (documents of a corpus, ADR-0022 *As built*), line breaks stay:
    spaces and tabs collapse within each line, lines lose their trailing spaces, and three
    or more line breaks become two, so headings and paragraphs survive for ``chunk``."""
    text = unicodedata.normalize(form, text)
    if not keep_lines:
        return _SPACE.sub(" ", text).strip()
    lines = [
        _INLINE_SPACE.sub(" ", line).rstrip() for line in text.replace("\r\n", "\n").split("\n")
    ]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def row_values(row: Mapping[str, Any], schema: TableSchema) -> dict[str, Any]:
    """A table row's values by column name, the target included, from its manifest row."""
    values: dict[str, Any] = json.loads(row["record"]) if row.get("record") else {}
    target = next(c for c in schema.columns if c.role == "target")
    values[target.name] = (
        row.get("label") if target.kind == "categorical" else row.get("target_value")
    )
    return values
