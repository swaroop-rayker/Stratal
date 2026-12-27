"""The ``train_tokenizer`` stage: subword BPE / Unigram tokenizers for language modeling (DATA-4.9).

Follows ADR-0031 §1:
* Fits strictly on accepted ``split == "train"`` documents (sorted by ``row_key`` for NFR-4).
* Uses HuggingFace Rust ``tokenizers`` (installed in ``worker-cpu`` and ``worker-gpu``).
* Stores four immutable content-addressed blobs protected by blob GC (ADR-0024):
  1. canonical ``tokenizer.json`` (``sha256``),
  2. packed little-endian ``uint32`` train token stream (``train_tokens_sha256``),
  3. packed little-endian ``uint32`` val token stream (``val_tokens_sha256``),
  4. packed little-endian ``uint32`` test token stream (``test_tokens_sha256``).
* Records ``stratal.tokenizer`` in manifest metadata and owner-unit
  ``tokenizer_diagnostics`` in ``counts["tokenizer"]``.
* Provides a lightweight pure-Python :class:`SampleTokenizer` (zero ML imports)
  so ``api`` can serve ``POST /versions/{id}/tokenize-sample`` in milliseconds.
"""

import array
import dataclasses
import importlib
import json
import math
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from stratal.core.errors import StratalError
from stratal.data.commit import VersionRecord, commit_version
from stratal.data.records import (
    META_TOKENIZER,
    TEXT_CORPUS,
    canonical_json,
    inherited_metadata,
)
from stratal.data.tokenizer_stats import StreamingTokenizerDiagnostics
from stratal.data.versioning import VersionDeriver
from stratal.mon.events import MetricValue
from stratal.mon.sink import EventSink
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows, read_metadata

STAGE = "train_tokenizer"
DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SAMPLE_MAX_CHARS = 4_096


class TrainTokenizerConfig(BaseModel):
    """Settings for ``train_tokenizer`` (DATA-4.9, ADR-0031 §1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["bpe", "unigram"] = Field(
        default="bpe",
        description="Subword algorithm: Byte-level BPE (lossless, 0 <unk>) or Unigram.",
    )
    vocab_size: int = Field(
        default=8_192,
        ge=256,
        le=65_536,
        description="Target vocabulary size including special tokens.",
    )
    min_frequency: int = Field(
        default=2,
        ge=1,
        le=100,
        description="Minimum pair/piece frequency in the train split (BPE).",
    )
    max_length: int = Field(
        default=256,
        ge=32,
        le=2_048,
        description="Default context window (ctx) for packed training windows.",
    )
    special_tokens: tuple[str, ...] = Field(
        default=DEFAULT_SPECIAL_TOKENS,
        description="Special tokens in fixed ID order: pad, bos, eos, unk.",
    )
    seed: int = Field(default=0, ge=0, description="Deterministic training seed.")
    algorithm_version: int = Field(default=1, ge=1, json_schema_extra={"readOnly": True})


@dataclass(frozen=True)
class TrainTokenizerResult:
    record: VersionRecord
    tokenizer_meta: dict[str, Any]
    metrics: dict[str, MetricValue]
    duration_s: float


def tokenizer_metadata(manifest: Path) -> dict[str, Any] | None:
    """Return the ``stratal.tokenizer`` JSON metadata of a manifest, or ``None``."""
    raw = read_metadata(manifest).get(META_TOKENIZER)
    if not raw:
        return None
    parsed: Any = json.loads(raw)
    return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else None


# ------------------------------------------------------------------ pure-Python reader (for api)


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / HuggingFace ByteLevel byte-to-unicode bijective table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


_BYTE_TO_UNI = _bytes_to_unicode()
_UNI_TO_BYTE = {v: k for k, v in _BYTE_TO_UNI.items()}


@dataclass(frozen=True)
class SamplePiece:
    """One token returned by ``POST /versions/{id}/tokenize-sample``."""

    id: int
    text: str
    bytes: int


class SampleTokenizer:
    """Pure-Python reader for HuggingFace ``tokenizer.json`` (BPE & Unigram).

    Requires zero ML imports so ``api`` stays free of PyTorch and ``tokenizers``.
    """

    def __init__(
        self,
        *,
        kind: Literal["bpe", "unigram"],
        vocab: dict[str, int],
        id_to_token: dict[int, str],
        special_tokens: dict[str, int],
        merges: dict[tuple[str, str], int] | None = None,
        unigram_scores: dict[str, float] | None = None,
        unk_id: int = UNK_ID,
        byte_level: bool = False,
        metaspace: str | None = None,
    ) -> None:
        self.kind = kind
        self.vocab = vocab
        self.id_to_token = id_to_token
        self.special_tokens = special_tokens
        self.merges = merges or {}
        self.unigram_scores = unigram_scores or {}
        self.unk_id = unk_id
        self.byte_level = byte_level
        self.metaspace = metaspace

    @classmethod
    def from_json(cls, raw_json: str) -> "SampleTokenizer":
        data: dict[str, Any] = json.loads(raw_json)
        model: dict[str, Any] = data.get("model", {})
        model_type = str(model.get("type", "")).lower()

        special_tokens: dict[str, int] = {}
        for item in cast(list[Any], data.get("added_tokens", [])):
            if isinstance(item, dict):
                item_d = cast(dict[str, Any], item)
                if "content" in item_d and "id" in item_d:
                    special_tokens[str(item_d["content"])] = int(item_d["id"])

        pre_tok_raw: Any = data.get("pre_tokenizer")
        pre_tok: dict[str, Any] = (
            cast(dict[str, Any], pre_tok_raw) if isinstance(pre_tok_raw, dict) else {}
        )
        pre_type = str(pre_tok.get("type", "")).lower()
        byte_level = pre_type == "bytelevel"
        metaspace: str | None = None
        if pre_type == "metaspace":
            metaspace = str(pre_tok.get("replacement", "▁"))

        if model_type == "bpe":
            raw_vocab = cast(dict[str, Any], model.get("vocab", {}))
            vocab: dict[str, int] = {str(k): int(v) for k, v in raw_vocab.items()}
            id_to_token: dict[int, str] = {v: k for k, v in vocab.items()}
            merges: dict[tuple[str, str], int] = {}
            for rank, entry in enumerate(cast(list[Any], model.get("merges", []))):
                if isinstance(entry, str):
                    parts = entry.split(" ", 1)
                    if len(parts) == 2:
                        merges[(parts[0], parts[1])] = rank
                elif isinstance(entry, list):
                    pair_list = cast(list[Any], entry)
                    if len(pair_list) == 2:
                        merges[(str(pair_list[0]), str(pair_list[1]))] = rank
            unk_tok = str(model.get("unk_token") or "<unk>")
            unk_id = vocab.get(unk_tok, special_tokens.get(unk_tok, UNK_ID))
            return cls(
                kind="bpe",
                vocab=vocab,
                id_to_token=id_to_token,
                special_tokens=special_tokens,
                merges=merges,
                unk_id=unk_id,
                byte_level=byte_level,
            )

        if model_type == "unigram":
            raw_list = cast(list[Any], model.get("vocab", []))
            u_vocab: dict[str, int] = {}
            unigram_scores: dict[str, float] = {}
            for idx, entry in enumerate(raw_list):
                pair = cast(list[Any], entry)
                tok = str(pair[0])
                score = float(pair[1])
                u_vocab[tok] = idx
                unigram_scores[tok] = score
            u_id_to_token: dict[int, str] = {v: k for k, v in u_vocab.items()}
            unk_id = int(model.get("unk_id", UNK_ID))
            return cls(
                kind="unigram",
                vocab=u_vocab,
                id_to_token=u_id_to_token,
                special_tokens=special_tokens,
                unigram_scores=unigram_scores,
                unk_id=unk_id,
                metaspace=metaspace or "▁",
            )

        raise StratalError(
            f"Unsupported tokenizer.json model type {model_type!r}.",
            suggested_action="Re-run train_tokenizer with kind='bpe' or kind='unigram'.",
        )

    def _bpe_word(self, word: str) -> list[str]:
        if not word:
            return []
        symbols = list(word)
        if len(symbols) == 1:
            return symbols
        while len(symbols) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank: int | None = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def _unigram_viterbi(self, text: str) -> list[str]:
        n = len(text)
        if n == 0:
            return []
        best_score = [-math.inf] * (n + 1)
        best_prev = [-1] * (n + 1)
        best_score[0] = 0.0
        for end in range(1, n + 1):
            for start in range(max(0, end - 32), end):
                piece = text[start:end]
                score = self.unigram_scores.get(piece)
                if score is not None and best_score[start] + score > best_score[end]:
                    best_score[end] = best_score[start] + score
                    best_prev[end] = start
            if best_prev[end] == -1:
                # Single-character fallback as <unk>
                best_score[end] = best_score[end - 1] - 20.0
                best_prev[end] = end - 1
        pieces: list[str] = []
        pos = n
        while pos > 0:
            prev = best_prev[pos]
            pieces.append(text[prev:pos])
            pos = prev
        pieces.reverse()
        return pieces

    def _display_token(self, token: str) -> tuple[str, int]:
        if self.byte_level:
            raw_bytes = bytes(_UNI_TO_BYTE[c] for c in token if c in _UNI_TO_BYTE)
            return raw_bytes.decode("utf-8", errors="replace"), len(raw_bytes)
        if self.metaspace:
            shown = token.replace(self.metaspace, " ")
            return shown, len(shown.encode("utf-8"))
        return token, len(token.encode("utf-8"))

    def encode_pieces(self, text: str) -> list[SamplePiece]:
        """Encode ``text`` into token IDs with human-readable display strings and byte sizes."""
        if not text:
            return []
        pieces: list[SamplePiece] = []
        if self.kind == "bpe":
            if self.byte_level:
                # ByteLevel splits on whitespace boundaries keeping leading space on next word
                chunks: list[str] = []
                buf = ""
                for ch in text:
                    if ch in (" ", "\t", "\n", "\r") and buf and not buf[-1].isspace():
                        chunks.append(buf)
                        buf = ch
                    else:
                        buf += ch
                if buf:
                    chunks.append(buf)
                for chunk in chunks:
                    encoded = "".join(_BYTE_TO_UNI[b] for b in chunk.encode("utf-8"))
                    for tok in self._bpe_word(encoded):
                        tid = self.vocab.get(tok, self.unk_id)
                        shown, nbytes = self._display_token(tok)
                        pieces.append(SamplePiece(id=tid, text=shown, bytes=nbytes))
            else:
                for tok in self._bpe_word(text):
                    tid = self.vocab.get(tok, self.unk_id)
                    pieces.append(SamplePiece(id=tid, text=tok, bytes=len(tok.encode("utf-8"))))
        else:
            ms = self.metaspace or "▁"
            normalized = ms + text.replace(" ", ms)
            for tok in self._unigram_viterbi(normalized):
                tid = self.vocab.get(tok, self.unk_id)
                shown, nbytes = self._display_token(tok)
                pieces.append(SamplePiece(id=tid, text=shown, bytes=nbytes))
        return pieces

    def encode_ids(self, text: str) -> list[int]:
        return [p.id for p in self.encode_pieces(text)]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        special_ids = set(self.special_tokens.values())
        if self.byte_level:
            raw = bytearray()
            for tid in ids:
                if skip_special_tokens and tid in special_ids:
                    continue
                tok = self.id_to_token.get(int(tid), "")
                for ch in tok:
                    if ch in _UNI_TO_BYTE:
                        raw.append(_UNI_TO_BYTE[ch])
            return raw.decode("utf-8", errors="replace")
        parts: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in special_ids:
                continue
            tok = self.id_to_token.get(int(tid), "")
            if self.metaspace:
                tok = tok.replace(self.metaspace, " ")
            parts.append(tok)
        return "".join(parts)


# ------------------------------------------------------------------ Rust tokenizers stage


ENCODE_BATCH_DOCS = 512


def _iter_train_batches(
    parent_manifest: Path, *, batch_size: int = ENCODE_BATCH_DOCS
) -> Iterator[list[str]]:
    """Yield bounded batches of accepted ``train`` document texts (E-044, NFR-2)."""
    buf: list[str] = []
    for row in iter_rows(parent_manifest, columns=["status", "split", "text"]):
        if row["status"] != STATUS_ACCEPTED or row["split"] != "train":
            continue
        buf.append(str(row["text"] or ""))
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


def _train_hf_tokenizer(
    train_batches: Iterable[list[str]],
    config: TrainTokenizerConfig,
) -> Any:
    """Train a Rust HuggingFace ``tokenizers.Tokenizer`` from a streaming iterator."""
    try:
        hf_tok: Any = importlib.import_module("tokenizers")
    except ImportError as exc:
        raise StratalError(
            "The Rust 'tokenizers' library is not installed in this image.",
            suggested_action="Run train_tokenizer on worker-cpu or worker-gpu.",
        ) from exc

    specials = list(config.special_tokens)
    if config.kind == "bpe":
        tok: Any = hf_tok.Tokenizer(hf_tok.models.BPE(unk_token=specials[UNK_ID]))
        tok.pre_tokenizer = hf_tok.pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = hf_tok.decoders.ByteLevel()
        trainer: Any = hf_tok.trainers.BpeTrainer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            special_tokens=specials,
            initial_alphabet=hf_tok.pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(train_batches, trainer=trainer)
    else:
        tok = hf_tok.Tokenizer(hf_tok.models.Unigram())
        tok.pre_tokenizer = hf_tok.pre_tokenizers.Metaspace()
        tok.decoder = hf_tok.decoders.Metaspace()
        trainer = hf_tok.trainers.UnigramTrainer(
            vocab_size=config.vocab_size,
            special_tokens=specials,
            unk_token=specials[UNK_ID],
        )
        tok.train_from_iterator(train_batches, trainer=trainer)
    return tok


def _write_u32_chunk(handle: Any, token_ids: Sequence[int]) -> None:
    arr = array.array("I", token_ids)
    if sys.byteorder != "little":
        arr.byteswap()
    arr.tofile(handle)


def run_train_tokenizer(
    *,
    parent_manifest: Path,
    parent_version_id: str,
    data_dir: Path,
    config: TrainTokenizerConfig,
    derive: VersionDeriver,
    sink: EventSink,
    checkpoint: Callable[[], None] = lambda: None,
) -> TrainTokenizerResult:
    """Train a BPE/Unigram tokenizer on a ``text_corpus`` split and pack token blobs (DATA-4.9).

    Streams documents in bounded batches and writes packed ``uint32`` blobs via
    ``BlobStore.put_file`` so large corpora stay well within ``worker-cpu``'s RAM cap (E-044).
    """
    started = time.monotonic()
    parent_meta = read_metadata(parent_manifest)
    made_by = parent_meta.get("stratal.stage")
    if made_by != "split":
        raise StratalError(
            f"train_tokenizer needs a split version; {parent_version_id} was made by {made_by!r}.",
            suggested_action="Run the text_corpus LM pipeline through split first.",
        )

    # Lightweight count pass (reads only status + split, zero text in memory)
    train_doc_count = 0
    for row in iter_rows(parent_manifest, columns=["status", "split"]):
        if row["status"] == STATUS_ACCEPTED and row["split"] == "train":
            train_doc_count += 1

    if train_doc_count == 0:
        raise StratalError(
            "Cannot train a tokenizer: the train split has zero accepted documents.",
            suggested_action="Check the corpus folder and split ratios.",
        )

    sink.emit(
        stage=STAGE,
        substage="fit",
        message=f"Fitting {config.kind} tokenizer (target vocab {config.vocab_size:,}) on "
        f"{train_doc_count:,} train documents",
        metrics={"train_docs": train_doc_count, "vocab_size": config.vocab_size},
    )
    checkpoint()

    tok = _train_hf_tokenizer(_iter_train_batches(parent_manifest), config)
    raw_json = tok.to_str()
    # Canonicalize JSON so identical training yields byte-identical blob sha256
    canonical_tok_json = canonical_json(json.loads(raw_json))
    actual_vocab_size = int(tok.get_vocab_size())

    blobs = BlobStore(data_dir)
    tok_blob = blobs.put_bytes(canonical_tok_json.encode("utf-8"))

    eos_id = int(tok.token_to_id(config.special_tokens[EOS_ID]) or EOS_ID)
    pad_id = int(tok.token_to_id(config.special_tokens[PAD_ID]) or PAD_ID)
    bos_id = int(tok.token_to_id(config.special_tokens[BOS_ID]) or BOS_ID)
    unk_id = int(tok.token_to_id(config.special_tokens[UNK_ID]) or UNK_ID)

    sink.emit(
        stage=STAGE,
        substage="encode",
        message=f"Encoding train/val/test splits into packed uint32 token streams "
        f"(actual vocab {actual_vocab_size:,})",
        metrics={"actual_vocab_size": actual_vocab_size},
    )
    checkpoint()

    diag_acc = StreamingTokenizerDiagnostics(
        vocab_size=config.vocab_size,
        actual_vocab_size=actual_vocab_size,
        unk_id=unk_id,
    )
    split_blobs: dict[str, str] = {}
    split_token_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_byte_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    tmp_root = data_dir / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="tok-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tmp_paths = {s: tmp_dir / f"{s}.u32" for s in ("train", "val", "test")}
        buffers: dict[str, list[str]] = {"train": [], "val": [], "test": []}

        with (
            tmp_paths["train"].open("wb") as f_train,
            tmp_paths["val"].open("wb") as f_val,
            tmp_paths["test"].open("wb") as f_test,
        ):
            handles = {"train": f_train, "val": f_val, "test": f_test}

            def _flush(split_name: str) -> None:
                batch = buffers[split_name]
                if not batch:
                    return
                encoded = tok.encode_batch(batch)
                out_handle = handles[split_name]
                chunk_ids: list[int] = []
                for text, enc in zip(batch, encoded, strict=True):
                    ids = [int(i) for i in enc.ids]
                    diag_acc.update(split_name, text, ids)
                    split_byte_counts[split_name] += len(text.encode("utf-8"))
                    chunk_ids.extend(ids)
                    chunk_ids.append(eos_id)
                _write_u32_chunk(out_handle, chunk_ids)
                split_token_counts[split_name] += len(chunk_ids)
                batch.clear()

            for row in iter_rows(parent_manifest, columns=["status", "split", "text"]):
                if row["status"] != STATUS_ACCEPTED:
                    continue
                split_name = str(row["split"] or "")
                if split_name not in buffers:
                    continue
                buffers[split_name].append(str(row["text"] or ""))
                if len(buffers[split_name]) >= ENCODE_BATCH_DOCS:
                    _flush(split_name)
                    checkpoint()

            for split_name in ("train", "val", "test"):
                _flush(split_name)

        for split_name in ("train", "val", "test"):
            split_blobs[split_name] = blobs.put_file(tmp_paths[split_name]).sha256

    diagnostics = diag_acc.finalize()

    tok_meta: dict[str, Any] = {
        "sha256": tok_blob.sha256,
        "kind": config.kind,
        "vocab_size": config.vocab_size,
        "actual_vocab_size": actual_vocab_size,
        "max_length": config.max_length,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": unk_id,
        "train_tokens_sha256": split_blobs["train"],
        "val_tokens_sha256": split_blobs["val"],
        "test_tokens_sha256": split_blobs["test"],
        "train_tokens": split_token_counts["train"],
        "val_tokens": split_token_counts["val"],
        "test_tokens": split_token_counts["test"],
        "train_bytes": split_byte_counts["train"],
        "val_bytes": split_byte_counts["val"],
        "test_bytes": split_byte_counts["test"],
    }

    meta = {
        **inherited_metadata(parent_manifest),
        META_TOKENIZER: canonical_json(tok_meta),
    }
    record = commit_version(
        data_dir=data_dir,
        stage=STAGE,
        parent_version_id=parent_version_id,
        rows=iter_rows(parent_manifest),
        config=config.model_dump(mode="json"),
        derive=derive,
        sink=sink,
        metadata=meta,
    )
    record = dataclasses.replace(
        record,
        dtype=TEXT_CORPUS,
        counts={**record.counts, "tokenizer": diagnostics.to_dict()},
    )
    tr_stats = diagnostics.splits["train"]
    metrics: dict[str, MetricValue] = {
        "actual_vocab_size": actual_vocab_size,
        "train_tokens": split_token_counts["train"],
        "val_tokens": split_token_counts["val"],
        "test_tokens": split_token_counts["test"],
        "bytes_per_token": round(tr_stats.bytes_per_token, 4),
        "vocab_utilization": round(diagnostics.vocab_utilization, 4),
    }
    return TrainTokenizerResult(record, tok_meta, metrics, round(time.monotonic() - started, 3))
