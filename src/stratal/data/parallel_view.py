# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false, reportUnknownParameterType=false
# PyArrow ships without complete type information (as storage/manifest.py).
"""What SCR-02's drawer and SCR-03 show of parallel text (DATA-5.4; SCREENS.md v9 §3f).

* :func:`preview`, for the *Start pipeline* drawer before *Start*: a source folder's files
  with their rows and the split each name gives, the columns to choose from, defaults for the
  columns and languages, the first 5 pairs, and whether a column's script fits its language.
* :func:`pair_facts`, SCR-03's tiles: pairs per split, the mean length of each side, the
  length-ratio histogram and the language pair.
* :func:`random_pair` and :func:`pair_at`: one pair of a version, for *Translate a sample*.

Nothing here writes. Manifests are streamed, never read whole (E-024).
"""

import json
import os
import random
import statistics
from array import array
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from stratal.core.errors import NotFound, ValidationFailed
from stratal.data.parallel import (
    FORMATS,
    LANGUAGE_NAMES,
    PROBE_PAIRS,
    cleaned_pair,
    column_share,
    file_split,
    looks_like,
    raw_pairs,
    script_problem,
)
from stratal.data.records import META_LANGUAGES
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows, read_metadata, select_rows

Json = dict[str, Any]
PREVIEW_PAIRS = 5
RATIO_EDGES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
"""The length-ratio histogram's bins; a ratio over 3 (a version before clean_text) counts
in the last."""


def _files(folder: Path) -> list[str]:
    found: list[str] = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in names:
            if not name.startswith(".") and Path(name).suffix.lower() in FORMATS:
                found.append((Path(root) / name).relative_to(folder).as_posix())
    return sorted(found)


def _rows_in(path: Path) -> int | None:
    """A file's records: Parquet's from its footer; a text file's lines (CSV, TSV less the
    header). ``None`` when it cannot be read."""
    try:
        if path.suffix.lower() == ".parquet":
            return int(pq.ParquetFile(path).metadata.num_rows)
        lines = 0
        with path.open("rb") as handle:
            for line in handle:
                if line.strip():
                    lines += 1
        return lines if path.suffix.lower() == ".jsonl" else max(0, lines - 1)
    except (OSError, pa.ArrowException):
        return None


def _flatten(schema: pa.Schema) -> list[str]:
    """A Parquet file's columns, a struct's fields as dotted paths (``translation.en``)."""
    names: list[str] = []
    for field in schema:
        if pa.types.is_struct(field.type):
            names.extend(f"{field.name}.{child.name}" for child in field.type)
        else:
            names.append(field.name)
    return names


def _columns(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return _flatten(pq.read_schema(path))
    if suffix == ".jsonl":
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    return []
                if not isinstance(obj, dict):
                    return []
                names: list[str] = []
                for key, value in obj.items():
                    if isinstance(value, dict):
                        names.extend(f"{key}.{child}" for child in value)
                    else:
                        names.append(str(key))
                return names
        return []
    delimiter = "\t" if suffix == ".tsv" else ","
    with path.open(encoding="utf-8", errors="replace") as handle:
        header = handle.readline().rstrip("\r\n")
    return [name.strip().strip('"') for name in header.split(delimiter) if name.strip()]


def _default_columns(columns: list[str]) -> tuple[str | None, str | None]:
    """``src`` and ``tgt``, or a nested file's two language codes, English first."""
    if "src" in columns and "tgt" in columns:
        return "src", "tgt"
    coded = [c for c in columns if "." in c and c.rsplit(".", 1)[1] in LANGUAGE_NAMES]
    if len(coded) == 2:
        coded.sort(key=lambda c: c.rsplit(".", 1)[1] != "en")
        return coded[0], coded[1]
    return None, None


def _code(column: str | None) -> str | None:
    if column is None or "." not in column:
        return None
    code = column.rsplit(".", 1)[1]
    return code if code in LANGUAGE_NAMES else None


def _inside(folder: str, root: Path) -> Path:
    path = Path(folder)
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValidationFailed(
            f"{folder} is not under the sources folder.",
            suggested_action="Choose a folder the drawer lists.",
            errors=[{"loc": ["body", "source", "path"], "msg": "not a source", "code": "invalid"}],
        ) from None
    if not path.is_dir():
        raise ValidationFailed(
            f"Source folder {folder} does not exist or is not a folder.",
            errors=[
                {"loc": ["body", "source", "path"], "msg": "no such folder", "code": "invalid"}
            ],
        )
    return path


def preview(
    folder: str,
    sources_dir: Path,
    *,
    source_column: str | None = None,
    target_column: str | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> Json:
    """The drawer's preview of a parallel-text folder (``POST /pipelines/preview``).

    Unset columns and languages get defaults: ``src`` and ``tgt``, or the language codes of
    a nested ``translation`` column. The pairs come from the first training file (the first
    file when none is named so), before cleaning. ``script`` gives each side's share of its
    language's script over the first 200 pairs of every file, as the ingest checks it.
    """
    path = _inside(folder, sources_dir)
    relpaths = _files(path)
    if not relpaths:
        raise ValidationFailed(
            f"{folder} holds no {', '.join(FORMATS)} file.",
            suggested_action="Put the pairs in a TSV, CSV, JSONL or Parquet file.",
            errors=[{"loc": ["body", "source", "path"], "msg": "no pair file", "code": "invalid"}],
        )
    files = [
        {
            "path": rel,
            "format": Path(rel).suffix.lstrip(".").upper(),
            "bytes": (path / rel).stat().st_size,
            "rows": _rows_in(path / rel),
            "split": file_split(rel),
        }
        for rel in relpaths
    ]
    first = next((f for f in files if f["split"] == "train"), files[0])
    columns = _columns(path / str(first["path"]))
    default_source, default_target = _default_columns(columns)
    source_column = source_column or default_source
    target_column = target_column or default_target
    source_lang = source_lang or _code(source_column)
    target_lang = target_lang or _code(target_column)
    pairs: list[Json] = []
    probe: list[tuple[str, str]] = []
    if source_column and target_column:
        for raw in islice(
            raw_pairs(path / str(first["path"]), source_column, target_column, batch_size=256),
            PREVIEW_PAIRS,
        ):
            source, target = raw
            pairs.append(
                {
                    "source": source if isinstance(source, str) else None,
                    "target": target if isinstance(target, str) else None,
                }
            )
        for rel in relpaths:
            for raw in islice(
                raw_pairs(path / rel, source_column, target_column, batch_size=256), PROBE_PAIRS
            ):
                pair = cleaned_pair(raw)
                if pair is not None:
                    probe.append(pair)
    script: Json = {}
    for side, index, language in (("source", 0, source_lang), ("target", 1, target_lang)):
        texts = [pair[index] for pair in probe]
        script[side] = {
            "share": round(column_share(texts, language), 3) if language and texts else None,
            "looks_like": looks_like(texts) if texts else None,
        }
    problem = (
        script_problem(
            probe,
            source_lang,
            target_lang,
            source_column=source_column or "source",
            target_column=target_column or "target",
        )
        if probe and source_lang and target_lang
        else None
    )
    return {
        "path": folder,
        "files": files,
        "columns": columns,
        "source_column": source_column,
        "target_column": target_column,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "own_split": all(f["split"] is not None for f in files),
        "pairs": pairs,
        "script": script,
        "problem": None if problem is None else {"title": problem[0], "detail": problem[1]},
    }


def languages(path: Path) -> Json | None:
    """A version's language pair from its manifest (``stratal.languages`` = ``en>hi``)."""
    value = read_metadata(path).get(META_LANGUAGES, "")
    source, _, target = value.partition(">")
    return {"source": source, "target": target} if source and target else None


def _sides(record: str | None) -> tuple[str, str] | None:
    if not record:
        return None
    value = json.loads(record)
    source, target = value.get("source"), value.get("target")
    return (source, target) if isinstance(source, str) and isinstance(target, str) else None


def pair_facts(path: Path, version_id: str) -> Json:
    """SCR-03's tiles for a parallel-text version, over its accepted pairs."""
    by_split: Counter[str] = Counter()
    pairs = 0
    source_chars = 0
    target_chars = 0
    ratios = array("f")
    for row in iter_rows(path, columns=["status", "split", "record"], batch_size=20_000):
        if row["status"] != STATUS_ACCEPTED:
            continue
        sides = _sides(row["record"])
        if sides is None:
            continue
        pairs += 1
        if row["split"]:
            by_split[str(row["split"])] += 1
        source_chars += len(sides[0])
        target_chars += len(sides[1])
        short, long = sorted((len(sides[0]), len(sides[1])))
        ratios.append(long / short if short else RATIO_EDGES[-1])
    counts = [0] * (len(RATIO_EDGES) - 1)
    for ratio in ratios:
        index = next((i for i, edge in enumerate(RATIO_EDGES[1:]) if ratio < edge), len(counts) - 1)
        counts[index] += 1
    return {
        "version_id": version_id,
        "languages": languages(path),
        "pairs": pairs,
        "by_split": dict(by_split) or None,
        "mean_chars": {
            "source": round(source_chars / pairs, 1) if pairs else None,
            "target": round(target_chars / pairs, 1) if pairs else None,
        },
        "ratio": {
            "edges": list(RATIO_EDGES),
            "counts": counts,
            "median": round(statistics.median(ratios), 2) if ratios else None,
        },
    }


def row_number(row_key: str) -> int | None:
    """A pair's record number in its source file, from its key (``test-…parquet#000000043``)."""
    _, _, number = row_key.rpartition("#")
    return int(number) if number.isdigit() else None


def _pair_view(row: Json) -> Json:
    sides = _sides(row.get("record"))
    if sides is None:
        raise NotFound(f"Row {row['row_key']} holds no pair.")
    return {
        "row_key": row["row_key"],
        "row": row_number(str(row["row_key"])),
        "split": row.get("split"),
        "source": sides[0],
        "target": sides[1],
    }


def pair_at(path: Path, row_key: str) -> Json:
    """One pair by its row key; :class:`NotFound` when the version has no such row."""
    page = select_rows(path, equals={"row_key": row_key}, limit=1)
    if not page.rows:
        raise NotFound(f"No row {row_key!r} in this version.")
    return _pair_view(page.rows[0])


def random_pair(path: Path, split: str | None, seed: int | None = None) -> Json:
    """An accepted pair drawn at random, from one split when given (*Translate a sample*)."""
    keys = [
        str(row["row_key"])
        for row in iter_rows(path, columns=["row_key", "status", "split"], batch_size=20_000)
        if row["status"] == STATUS_ACCEPTED and (split is None or row["split"] == split)
    ]
    if not keys:
        raise NotFound(
            f"No accepted pair{f' in {split}' if split else ''} in this version.",
            suggested_action="Open a version with accepted pairs.",
        )
    return pair_at(path, random.Random(seed).choice(keys))
