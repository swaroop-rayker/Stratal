"""Unit tests for M17 pure-Python owner units (DATA-4.9, RUN-1.16, RUN-1.21, EVAL-1.7)."""

import math

import pytest

from stratal.data.tokenizer_stats import compute_tokenizer_diagnostics
from stratal.eval.lm_metrics import compute_lm_metrics, compute_router_health


def test_DATA_4_9_tokenizer_diagnostics_computes_compression_and_utilization() -> None:
    split_docs = {
        "train": [
            ("hello world", [10, 11, 12]),
            ("hello stratal", [10, 13, 3, 14]),
        ],
        "val": [
            ("world", [11]),
        ],
    }
    diag = compute_tokenizer_diagnostics(
        split_docs,
        vocab_size=32,
        actual_vocab_size=20,
        unk_id=3,
    )
    assert diag.vocab_size == 32
    assert diag.actual_vocab_size == 20
    # Distinct train token IDs: {3, 10, 11, 12, 13, 14} -> 6 / 20 = 0.3
    assert math.isclose(diag.vocab_utilization, 0.3, rel_tol=1e-6)
    tr = diag.splits["train"]
    assert tr.documents == 2
    assert tr.tokens == 7
    assert tr.utf8_bytes == len(b"hello world") + len(b"hello stratal")
    assert tr.words == 4
    assert tr.unk_tokens == 1
    assert math.isclose(tr.unk_rate, 1 / 7, rel_tol=1e-6)
    assert math.isclose(tr.bytes_per_token, 24 / 7, rel_tol=1e-6)
    assert math.isclose(tr.tokens_per_word, 7 / 4, rel_tol=1e-6)
    assert tr.doc_len_p50 == 3
    assert tr.doc_len_p95 == 4
    assert tr.doc_len_max == 4


def test_DATA_4_9_tokenizer_diagnostics_handles_empty_splits() -> None:
    diag = compute_tokenizer_diagnostics(
        {"train": [], "val": []}, vocab_size=100, actual_vocab_size=50, unk_id=3
    )
    assert diag.vocab_utilization == 0.0
    assert diag.splits["train"].bytes_per_token == 0.0
    assert diag.splits["train"].doc_len_max == 0


def test_EVAL_1_7_lm_metrics_bpb_is_exact_and_tokenizer_independent() -> None:
    # Two tokenizers with different token counts on the exact same 100 UTF-8 bytes
    # and the exact same total negative log-likelihood (100 * ln(2)) must yield BPB = 1.0.
    total_nll = 100.0 * math.log(2.0)
    m_small = compute_lm_metrics(total_nll=total_nll, token_count=50, utf8_bytes=100)
    m_large = compute_lm_metrics(total_nll=total_nll, token_count=25, utf8_bytes=100)
    assert math.isclose(m_small.bpb, 1.0, rel_tol=1e-6)
    assert math.isclose(m_large.bpb, 1.0, rel_tol=1e-6)
    assert m_small.perplexity != m_large.perplexity
    assert math.isclose(m_small.loss, total_nll / 50, rel_tol=1e-6)

    # Perplexity is capped at exp(20) to avoid inf on untrained/diverged models
    huge = compute_lm_metrics(total_nll=5000.0, token_count=10, utf8_bytes=40)
    assert math.isclose(huge.perplexity, math.exp(20.0), rel_tol=1e-6)

    with pytest.raises(ValueError):
        compute_lm_metrics(total_nll=-1.0, token_count=10, utf8_bytes=10)


def test_RUN_1_21_router_health_detects_uniform_and_collapsed_routing() -> None:
    healthy = compute_router_health([[25, 25, 25, 25], [26, 24, 25, 25]])
    assert healthy.num_experts == 4
    assert healthy.dead_experts == 0
    assert healthy.status == "healthy"
    assert healthy.expert_entropy > 0.99
    assert math.isclose(sum(healthy.expert_loads), 1.0, rel_tol=1e-6)

    collapsed = compute_router_health([[90, 10, 0, 0], [88, 12, 0, 0]])
    assert collapsed.dead_experts == 2
    assert collapsed.status == "collapsed"
    assert collapsed.max_expert_load > 0.85
    assert collapsed.expert_entropy < 0.5

    zero = compute_router_health([[0, 0, 0, 0]])
    assert zero.status == "healthy"
    assert zero.dead_experts == 0
    assert zero.expert_entropy == 1.0
