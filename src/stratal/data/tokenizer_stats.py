"""Tokenizer corpus diagnostics for M17 (DATA-4.9, ADR-0031 §1).

Owner unit (ADR-0012), handed to the agent on 2026-12-26 ("you write it fully").
Pure Python with zero ML imports so both ``worker-cpu`` and ``dev`` run it.
"""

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


def compute_tokenizer_diagnostics(
    split_docs: Mapping[str, Sequence[tuple[str, Sequence[int]]]],
    *,
    vocab_size: int,
    actual_vocab_size: int,
    unk_id: int,
) -> TokenizerDiagnostics:
    """Compute per-split compression, `<unk>` rate, quantiles, and train vocab utilization.

    Contract:
    - ``split_docs`` maps split name (e.g. ``"train"``, ``"val"``, ``"test"``) to
      a sequence of ``(text, token_ids)`` pairs for accepted documents in that split.
    - ``utf8_bytes`` is the sum of ``len(text.encode("utf-8"))`` across documents.
    - ``bytes_per_token = utf8_bytes / tokens`` (0.0 when ``tokens == 0``).
    - ``tokens_per_word = tokens / words`` (0.0 when ``words == 0``).
    - ``unk_rate = unk_tokens / tokens`` (0.0 when ``tokens == 0``).
    - ``doc_len_p50``, ``doc_len_p95``, ``doc_len_max`` are nearest-rank quantiles
      over document token lengths (0 when ``documents == 0``).
    - ``vocab_utilization`` is the fraction of ``actual_vocab_size`` distinct token
      IDs observed across the ``"train"`` split (or all splits if ``"train"`` is absent).
    """
    raise NotImplementedError("Owner unit tokenizer_diagnostics (DATA-4.9)")
