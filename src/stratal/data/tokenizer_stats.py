"""Tokenizer corpus diagnostics for M17 (DATA-4.9, ADR-0031 §1).

Owner unit (ADR-0012), handed to the agent on 2026-12-26 ("you write it fully").
Pure Python with zero ML imports so both ``worker-cpu`` and ``dev`` run it.
"""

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
