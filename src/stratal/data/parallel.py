# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
# PyArrow ships without complete type information (as storage/manifest.py).
"""Parallel text: reading sentence pairs at ingest, and checking them (DATA-5.4, ADR-0028).

* **Ingest** (rule 9) reads a TSV, CSV, JSONL or Parquet file per split, takes the two
  columns (a dotted path reaches into a nested column, as in Hugging Face's
  ``translation.en``), and writes one record per pair: ``{"source", "target"}`` with the two
  languages and, with ``own_split``, the split the file's name gives (rule 12, as built).
* **Sampling** (rule 13, as built: at ingest, not in the split, so the full corpus never
  enters the pipeline, E-027's memory). With ``sample_train``, that many training pairs are
  drawn by ``sample_seed`` from those that pass the pair checks; validation and test pairs are
  all kept. The file is streamed twice: once to count the good training pairs, once to write.
* **The pair checks** (rule 10) are :func:`pair_problem`: ``empty_side``, ``too_long``,
  ``length_ratio`` and ``script_mismatch``. ``clean_text`` runs them on every pair; exact
  duplicates are then marked by the usual dedupe.
"""

import csv
import json
import random
import re
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratal.core.errors import StratalError
from stratal.data.records import canonical_json, content_hash, normalise_text
from stratal.storage.manifest import STATUS_ACCEPTED, STATUS_REJECTED, Row

Language = Literal["en", "hi", "kn"]
LANGUAGE_NAMES: dict[str, str] = {"en": "English", "hi": "Hindi", "kn": "Kannada"}
SCRIPTS: dict[str, tuple[tuple[int, int], ...]] = {
    "en": ((0x41, 0x5A), (0x61, 0x7A)),
    "hi": ((0x0900, 0x097F),),
    "kn": ((0x0C80, 0x0CFF),),
}
"""Each language's letters: Latin, Devanagari, Kannada."""
FORMATS = (".tsv", ".csv", ".jsonl", ".parquet")
OWN_SPLITS: dict[str, str] = {
    "train": "train",
    "validation": "val",
    "valid": "val",
    "dev": "val",
    "val": "val",
    "test": "test",
}
"""A file's name, up to its first '-', '_' or '.', and the split it gives."""
MAX_RATIO = 3.0
MIN_SCRIPT_SHARE = 0.5
MAX_SIDE_CHARS = 1000
_TAG = re.compile(r"<[^>]{1,200}>")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PairChecks(BaseModel):
    """The pair checks' thresholds (rule 10). Part of ``clean_text``'s config for pairs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_length_ratio: float = Field(
        default=MAX_RATIO, ge=1.0, description="The longer side over the shorter, in characters."
    )
    min_script_share: float = Field(
        default=MIN_SCRIPT_SHARE,
        ge=0.0,
        le=1.0,
        description="The share of a side's letters that must be in its language's script.",
    )
    max_side_chars: int = Field(default=MAX_SIDE_CHARS, ge=1, description="Per side.")


class ParallelIngest(BaseModel):
    """How sentence pairs are read (DATA-5.4, rule 9). Part of the ingest config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_column: str = Field(
        default="src",
        min_length=1,
        description="The source sentence's column; a dotted path reaches into a nested "
        "column, e.g. translation.en.",
    )
    target_column: str = Field(default="tgt", min_length=1, description="The target's column.")
    source_lang: Language = Field(description="The source sentences' language.")
    target_lang: Language = Field(description="The target sentences' language.")
    own_split: bool = Field(
        default=False,
        description="Keep the split each file's name gives (train…, validation… or dev…, "
        "test…): the split stage then uses it instead of drawing one (ADR-0028 rule 12).",
    )
    sample_train: int | None = Field(
        default=None,
        ge=1,
        description="Keep only this many training pairs, drawn by sample_seed from those that "
        "pass the pair checks; validation and test pairs are all kept (rule 13, as built).",
    )
    sample_seed: int = Field(default=0, description="Seeds sample_train's draw.")

    @model_validator(mode="after")
    def _two_languages(self) -> "ParallelIngest":
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must differ")
        return self


def clean_side(text: str) -> str:
    """A side as stored: HTML tags and control characters removed, then DATA-2.4's
    normalising (NFKC, whitespace collapsed, ends trimmed)."""
    return normalise_text(_CONTROL.sub(" ", _TAG.sub(" ", text)))


def script_share(text: str, language: str) -> float:
    """The share of ``text``'s letters in ``language``'s script; 1.0 when it has no letters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    ranges = SCRIPTS[language]
    inside = sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters)
    return inside / len(letters)


def pair_problem(
    source: str, target: str, source_lang: str, target_lang: str, checks: PairChecks
) -> tuple[str, str] | None:
    """The first check a cleaned pair fails, as (reason code, detail), or ``None``."""
    if not source or not target:
        return "empty_side", f"the {'source' if not source else 'target'} is empty"
    longest = max(len(source), len(target))
    if longest > checks.max_side_chars:
        return "too_long", f"{longest:,} characters; at most {checks.max_side_chars:,}"
    ratio = longest / min(len(source), len(target))
    if ratio > checks.max_length_ratio:
        return "length_ratio", f"{len(source):,} characters against {len(target):,}"
    for side, text, language in (("source", source, source_lang), ("target", target, target_lang)):
        share = script_share(text, language)
        if share < checks.min_script_share:
            name = LANGUAGE_NAMES[language]
            return "script_mismatch", f"the {side} is {share:.0%} {name} script"
    return None


def pair_record(source: str, target: str, own_split: str | None) -> dict[str, Any]:
    record: dict[str, Any] = {"source": source, "target": target}
    if own_split is not None:
        record["own_split"] = own_split
    return record


def pair_text(record: dict[str, Any]) -> str:
    """A pair's ``text``: the two sides on two lines, which search and dedupe read."""
    return f"{record['source']}\n{record['target']}"


def file_split(relpath: str) -> str | None:
    stem = Path(relpath).name.lower()
    head = re.split(r"[-_.]", stem, maxsplit=1)[0]
    return OWN_SPLITS.get(head)


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(part)  # pyright: ignore[reportUnknownMemberType]
    return obj


def raw_pairs(
    path: Path, source_column: str, target_column: str, *, batch_size: int = 20_000
) -> Iterator[tuple[Any, Any]]:
    """(source, target) for each record of one file, in file order."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        names = set(pq.read_schema(path).names)
        tops = sorted({c.split(".")[0] for c in (source_column, target_column)} & names)
        if not tops:  # neither column exists: every record lacks both sides
            for _ in range(pq.ParquetFile(path).metadata.num_rows):
                yield None, None
            return
        with pq.ParquetFile(path, pre_buffer=False) as file:
            for batch in file.iter_batches(batch_size=batch_size, columns=tops):
                for row in batch.to_pylist():
                    yield _get(row, source_column), _get(row, target_column)
    elif suffix == ".jsonl":
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    yield None, None
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    yield None, None
                    continue
                yield _get(obj, source_column), _get(obj, target_column)
    else:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            for row in csv.DictReader(handle, delimiter=delimiter):
                yield row.get(source_column), row.get(target_column)


def _raw_pairs(path: Path, config: ParallelIngest) -> Iterator[tuple[Any, Any]]:
    return raw_pairs(path, config.source_column, config.target_column)


def cleaned_pair(raw: tuple[Any, Any]) -> tuple[str, str] | None:
    """A raw pair's two sides as stored, or ``None`` when either is not a string."""
    return _cleaned(raw)


SCRIPT_NAMES: dict[str, str] = {"en": "Latin", "hi": "Devanagari", "kn": "Kannada"}
PROBE_PAIRS = 200
"""Pairs read from the start of each file to check the columns' scripts (SCREENS.md v9 §3f)."""


def column_share(texts: Iterable[str], language: str) -> float:
    """The share of all ``texts``' letters in ``language``'s script; 1.0 with no letters."""
    return script_share("".join(texts), language)


def looks_like(texts: list[str]) -> str | None:
    """The language whose script most of the texts' letters are in, if over half are."""
    shares = {lang: column_share(texts, lang) for lang in SCRIPTS}
    best = max(shares, key=lambda lang: shares[lang])
    return (
        best
        if shares[best] >= MIN_SCRIPT_SHARE and any(c.isalpha() for t in texts for c in t)
        else None
    )


def script_problem(
    pairs: list[tuple[str, str]],
    source_lang: str,
    target_lang: str,
    *,
    source_column: str = "source",
    target_column: str = "target",
) -> tuple[str, str] | None:
    """When a whole column is not in its language's script: (title, detail), else ``None``.

    The ingest refuses then, before writing a version (SCREENS.md v9 §3f: "the target column
    is 3 % Devanagari: is it Hindi?"), and the drawer's preview says so before *Start*.
    """
    for side, index, language, column in (
        ("source", 0, source_lang, source_column),
        ("target", 1, target_lang, target_column),
    ):
        texts = [pair[index] for pair in pairs]
        share = column_share(texts, language)
        if share >= MIN_SCRIPT_SHARE:
            continue
        title = (
            f"The {side} column is {round(share * 100)} % {SCRIPT_NAMES[language]}: "
            f"is it {LANGUAGE_NAMES[language]}?"
        )
        found = looks_like(texts)
        detail = f"The column {column} was chosen as the {side}" + (
            f"; it looks like {LANGUAGE_NAMES[found]}." if found else "."
        )
        return title, detail
    return None


def _cleaned(raw: tuple[Any, Any]) -> tuple[str, str] | None:
    source, target = raw
    if not isinstance(source, str) or not isinstance(target, str):
        return None
    return clean_side(source), clean_side(target)


def parallel_rows(
    source: Path, relpaths: Iterable[str], config: ParallelIngest, *, stage: str
) -> Iterator[Row]:
    """One row per pair, sorted by row key (``<file>#<record number>``), streamed."""
    checks = PairChecks()
    files = sorted(p for p in relpaths if Path(p).suffix.lower() in FORMATS)
    others = sorted(p for p in relpaths if Path(p).suffix.lower() not in FORMATS)
    splits = {p: file_split(p) if config.own_split else None for p in files}
    unknown = [p for p in files if config.own_split and splits[p] is None]
    if unknown:
        raise StratalError(
            f"{unknown[0]}'s name gives no split; with own_split every file must start with "
            "train, validation (or dev) or test.",
            suggested_action="Rename the files, or turn off own_split to let the split stage "
            "draw the splits.",
        )
    probe: list[tuple[str, str]] = []
    for relpath in files:
        for raw in islice(_raw_pairs(source / relpath, config), PROBE_PAIRS):
            pair = _cleaned(raw)
            if pair is not None:
                probe.append(pair)
    wrong = script_problem(
        probe,
        config.source_lang,
        config.target_lang,
        source_column=config.source_column,
        target_column=config.target_column,
    )
    if wrong is not None:
        title, detail = wrong
        raise StratalError(
            f"{title} {detail}",
            suggested_action="Change the columns or the languages, then start again.",
        )
    keep = _sample(source, files, splits, config, checks) if config.sample_train else None

    def rows() -> Iterator[Row]:
        train_index = 0
        for relpath in files:
            is_train = splits[relpath] in (None, "train")
            for number, raw in enumerate(_raw_pairs(source / relpath, config), start=1):
                key = f"{relpath}#{number:09d}"
                pair = _cleaned(raw)
                if keep is not None and is_train:
                    good = (
                        pair is not None
                        and pair_problem(*pair, config.source_lang, config.target_lang, checks)
                        is None
                    )
                    if not good:
                        continue
                    chosen = train_index in keep
                    train_index += 1
                    if not chosen:
                        continue
                yield _row(key, raw, splits[relpath], relpath, stage)

    yield from _merge(rows(), others, stage)


def _row(key: str, raw: tuple[Any, Any], own_split: str | None, relpath: str, stage: str) -> Row:
    fmt = Path(relpath).suffix.lstrip(".").upper()
    source, target = raw
    if not isinstance(source, str) or not isinstance(target, str):
        return {
            "row_key": key,
            "format": fmt,
            "status": STATUS_REJECTED,
            "decided_at_stage": stage,
            "reason_code": "missing_field",
            "reason_detail": "the record has no string source or target",
        }
    record = pair_record(source, target, own_split)
    text = pair_text(record)
    return {
        "row_key": key,
        "format": fmt,
        "sha256": content_hash(text),
        "size_bytes": len(text.encode("utf-8")),
        "text": text,
        "record": canonical_json(record),
        "status": STATUS_ACCEPTED,
    }


def _merge(rows: Iterator[Row], others: list[str], stage: str) -> Iterator[Row]:
    """The pairs and the source's other files (rejected) in row-key order."""
    import heapq

    rejected = (
        {
            "row_key": p,
            "status": STATUS_REJECTED,
            "decided_at_stage": stage,
            "reason_code": "unsupported_format",
            "reason_detail": f"not one of {', '.join(FORMATS)}",
        }
        for p in others
    )
    yield from heapq.merge(rows, rejected, key=lambda r: str(r["row_key"]))


def _sample(
    source: Path,
    files: list[str],
    splits: dict[str, str | None],
    config: ParallelIngest,
    checks: PairChecks,
) -> set[int]:
    """Pass 1: count the training pairs that pass the checks, then draw ``sample_train``."""
    good = 0
    for relpath in files:
        if splits[relpath] not in (None, "train"):
            continue
        for raw in _raw_pairs(source / relpath, config):
            pair = _cleaned(raw)
            if pair is not None and not pair_problem(
                *pair, config.source_lang, config.target_lang, checks
            ):
                good += 1
    wanted = min(config.sample_train or 0, good)
    return set(random.Random(config.sample_seed).sample(range(good), wanted))


def own_split_of(record_json: str | None) -> str | None:
    """The split a pair's source file gave it at ingest, if any (rule 12)."""
    if not record_json or '"own_split"' not in record_json:  # cheap for a table's records
        return None
    value = json.loads(record_json).get("own_split")
    return str(value) if value else None


def check_record(
    record_json: str, source_lang: str, target_lang: str, checks: PairChecks
) -> tuple[str, str, tuple[str, str] | None]:
    """``clean_text`` on one pair: (cleaned record JSON, its text, the problem or ``None``)."""
    record: dict[str, Any] = json.loads(record_json)
    source, target = clean_side(str(record["source"])), clean_side(str(record["target"]))
    cleaned = pair_record(source, target, record.get("own_split"))
    problem = pair_problem(source, target, source_lang, target_lang, checks)
    return canonical_json(cleaned), pair_text(cleaned), problem
