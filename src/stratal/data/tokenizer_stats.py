"""Tokenizer corpus diagnostics for M17 (DATA-4.9, ADR-0031 §1).

Owner unit (ADR-0012), handed to the agent on 2026-12-26 ("you write it fully").
Pure Python with zero ML imports so both ``worker-cpu`` and ``dev`` run it.
"""

import array
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SplitTokenizerStats:
    """Compression, coverage, and length statistics for one dataset split."""

    documents: int
    tokens: int
    utf8_bytes: int
    words: int
    unk_tokens: int
    bytes_per_token: float
    tokens_per_word: float
    unk_rate: float
    doc_len_p50: int
    doc_len_p95: int
    doc_len_max: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "tokens": self.tokens,
            "utf8_bytes": self.utf8_bytes,
            "words": self.words,
            "unk_tokens": self.unk_tokens,
            "bytes_per_token": self.bytes_per_token,
            "tokens_per_word": self.tokens_per_word,
            "unk_rate": self.unk_rate,
            "doc_len_p50": self.doc_len_p50,
            "doc_len_p95": self.doc_len_p95,
            "doc_len_max": self.doc_len_max,
        }


@dataclass(frozen=True, slots=True)
class TokenizerDiagnostics:
    """Whole-corpus tokenizer diagnostics recorded on a ``train_tokenizer`` version."""

    vocab_size: int
    actual_vocab_size: int
    vocab_utilization: float
    splits: dict[str, SplitTokenizerStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "actual_vocab_size": self.actual_vocab_size,
            "vocab_utilization": self.vocab_utilization,
            "splits": {name: s.to_dict() for name, s in self.splits.items()},
        }


def _nearest_rank_quantile(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def compute_tokenizer_diagnostics(
    split_docs: Mapping[str, Sequence[tuple[str, Sequence[int]]]],
    *,
    vocab_size: int,
    actual_vocab_size: int,
    unk_id: int,
) -> TokenizerDiagnostics:
    """Compute per-split compression, `<unk>` rate, quantiles, and train vocab utilization."""
    splits: dict[str, SplitTokenizerStats] = {}
    train_seen: set[int] = set()
    all_seen: set[int] = set()
    has_train = "train" in split_docs

    for split_name, docs in split_docs.items():
        doc_count = len(docs)
        total_tokens = 0
        total_bytes = 0
        total_words = 0
        unk_count = 0
        lengths: list[int] = []

        for text, token_ids in docs:
            n_tok = len(token_ids)
            total_tokens += n_tok
            total_bytes += len(text.encode("utf-8"))
            total_words += len(text.split())
            lengths.append(n_tok)
            for tid in token_ids:
                if tid == unk_id:
                    unk_count += 1
                if split_name == "train":
                    train_seen.add(tid)
                elif not has_train:
                    all_seen.add(tid)

        lengths.sort()
        splits[split_name] = SplitTokenizerStats(
            documents=doc_count,
            tokens=total_tokens,
            utf8_bytes=total_bytes,
            words=total_words,
            unk_tokens=unk_count,
            bytes_per_token=(total_bytes / total_tokens) if total_tokens > 0 else 0.0,
            tokens_per_word=(total_tokens / total_words) if total_words > 0 else 0.0,
            unk_rate=(unk_count / total_tokens) if total_tokens > 0 else 0.0,
            doc_len_p50=_nearest_rank_quantile(lengths, 0.50),
            doc_len_p95=_nearest_rank_quantile(lengths, 0.95),
            doc_len_max=lengths[-1] if lengths else 0,
        )

    seen_ids = train_seen if has_train else all_seen
    vocab_util = (len(seen_ids) / actual_vocab_size) if actual_vocab_size > 0 else 0.0
    return TokenizerDiagnostics(
        vocab_size=vocab_size,
        actual_vocab_size=actual_vocab_size,
        vocab_utilization=min(1.0, vocab_util),
        splits=splits,
    )


class StreamingTokenizerDiagnostics:
    """Bounded-memory streaming accumulator producing identical :class:`TokenizerDiagnostics`.

    Stores only scalar sums, an ``array("I")`` of per-document lengths (4 bytes/doc), and a
    ``bytearray(actual_vocab_size)`` bitmap for train vocab utilization (E-044, NFR-2).
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        actual_vocab_size: int,
        unk_id: int,
        splits: Sequence[str] = ("train", "val", "test"),
    ) -> None:
        self.vocab_size = vocab_size
        self.actual_vocab_size = actual_vocab_size
        self.unk_id = unk_id
        self._docs: dict[str, int] = dict.fromkeys(splits, 0)
        self._tokens: dict[str, int] = dict.fromkeys(splits, 0)
        self._bytes: dict[str, int] = dict.fromkeys(splits, 0)
        self._words: dict[str, int] = dict.fromkeys(splits, 0)
        self._unks: dict[str, int] = dict.fromkeys(splits, 0)
        self._lengths: dict[str, array.array[int]] = {s: array.array("I") for s in splits}
        self._train_seen = bytearray(max(0, actual_vocab_size))
        self._all_seen = bytearray(max(0, actual_vocab_size))

    def update(self, split_name: str, text: str, token_ids: Sequence[int]) -> None:
        n_tok = len(token_ids)
        self._docs[split_name] = self._docs.get(split_name, 0) + 1
        self._tokens[split_name] = self._tokens.get(split_name, 0) + n_tok
        self._bytes[split_name] = self._bytes.get(split_name, 0) + len(text.encode("utf-8"))
        self._words[split_name] = self._words.get(split_name, 0) + len(text.split())
        if split_name not in self._lengths:
            self._lengths[split_name] = array.array("I")
        self._lengths[split_name].append(n_tok)

        unk = self.unk_id
        unk_hits = 0
        limit = self.actual_vocab_size
        bitmap = self._train_seen if split_name == "train" else self._all_seen
        for tid in token_ids:
            if tid == unk:
                unk_hits += 1
            if 0 <= tid < limit:
                bitmap[tid] = 1
        self._unks[split_name] = self._unks.get(split_name, 0) + unk_hits

    def finalize(self) -> TokenizerDiagnostics:
        out_splits: dict[str, SplitTokenizerStats] = {}
        for name in self._docs:
            lengths = sorted(self._lengths[name])
            docs = self._docs[name]
            tokens = self._tokens[name]
            utf8_bytes = self._bytes[name]
            words = self._words[name]
            unks = self._unks[name]
            out_splits[name] = SplitTokenizerStats(
                documents=docs,
                tokens=tokens,
                utf8_bytes=utf8_bytes,
                words=words,
                unk_tokens=unks,
                bytes_per_token=(utf8_bytes / tokens) if tokens > 0 else 0.0,
                tokens_per_word=(tokens / words) if words > 0 else 0.0,
                unk_rate=(unks / tokens) if tokens > 0 else 0.0,
                doc_len_p50=_nearest_rank_quantile(lengths, 0.50),
                doc_len_p95=_nearest_rank_quantile(lengths, 0.95),
                doc_len_max=lengths[-1] if lengths else 0,
            )
        has_train = self._docs.get("train", 0) > 0
        seen = sum(self._train_seen if has_train else self._all_seen)
        util = (seen / self.actual_vocab_size) if self.actual_vocab_size > 0 else 0.0
        return TokenizerDiagnostics(
            vocab_size=self.vocab_size,
            actual_vocab_size=self.actual_vocab_size,
            vocab_utilization=min(1.0, util),
            splits=out_splits,
        )
