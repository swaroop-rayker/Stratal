"""LLM-3.1.AC1 (ADR-0025 rule 6): 👤 scoring a run of the router, and the request sets.

``routing_report`` is the owner's unit, written by the agent at the owner's request
(2026-12-02). Reading a set, and the dev set itself, are the agent's.
"""

from collections import Counter
from importlib import resources
from pathlib import Path

import pytest

from stratal.eval.report_stats import wilson_interval
from stratal.eval.routing import ROUTES, RouteScore, read_requests, routing_report

EXPECTED = ["llm", "llm", "llm", "rag", "rag", "captioner", "translator", "translator"]
GOT = ["llm", "rag", "rag", "rag", "rag", "captioner", "invalid", "translator"]
ONE = '{"id": "a", "text": "x", "route": "llm"}'


def test_LLM_3_1_the_dev_set_is_well_formed() -> None:
    path = Path(str(resources.files("stratal.eval").joinpath("router/requests-dev-v1.jsonl")))
    requests, sha256 = read_requests(path)
    assert len(sha256) == 64
    per_route = Counter(r.route for r in requests)
    assert set(per_route) == set(ROUTES) and min(per_route.values()) >= 20
    texts = Counter(r.text.lower() for r in requests)
    assert [t for t, n in texts.items() if n > 1] == []
    assert not any(r.image for r in requests), "an attached image is routed by rule"


@pytest.mark.parametrize(
    ("lines", "match"),
    [(ONE.replace("llm", "chat"), "unknown route 'chat'"), (f"{ONE}\n{ONE}", "line 2")],
    ids=["unknown route", "repeated id"],
)
def test_LLM_3_1_a_bad_set_is_refused(tmp_path: Path, lines: str, match: str) -> None:
    path = tmp_path / "set.jsonl"
    path.write_text(lines, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_requests(path)


def test_LLM_3_1_counts_and_accuracy() -> None:
    report = routing_report(EXPECTED, GOT)
    assert (report.total, report.correct) == (8, 5)
    assert report.accuracy == wilson_interval(5, 8)
    other = routing_report(EXPECTED, GOT, confidence=0.8)
    assert other.accuracy == wilson_interval(5, 8, confidence=0.8)


def test_LLM_3_1_per_route_in_the_routes_order() -> None:
    report = routing_report(EXPECTED, GOT)
    assert list(report.per_route.items()) == [
        ("llm", RouteScore(3, 1)),
        ("rag", RouteScore(2, 2)),
        ("captioner", RouteScore(1, 1)),
        ("translator", RouteScore(2, 1)),
    ]


def test_LLM_3_1_confusion_adds_up_and_names_a_failure() -> None:
    confusion = routing_report(EXPECTED, GOT).confusion
    assert {k: dict(v) for k, v in confusion.items()} == {
        "llm": {"llm": 1, "rag": 2},
        "rag": {"rag": 2},
        "captioner": {"captioner": 1},
        "translator": {"invalid": 1, "translator": 1},
    }
    assert sum(n for row in confusion.values() for n in row.values()) == 8


def test_LLM_3_1_inputs_are_not_changed_and_order_does_not_matter() -> None:
    expected, got = list(EXPECTED), list(GOT)
    report = routing_report(expected, got)
    assert (expected, got) == (EXPECTED, GOT)
    flipped = routing_report(expected[::-1], got[::-1])
    assert flipped == report


def test_LLM_3_1_all_right_and_all_wrong() -> None:
    assert routing_report(EXPECTED, EXPECTED).correct == 8
    wrong = routing_report(["llm", "rag"], ["rag", "llm"])
    assert wrong.correct == 0 and wrong.accuracy.low == 0.0


@pytest.mark.parametrize(
    ("expected", "got", "match"),
    [
        (["llm"], ["llm", "rag"], "1 labels but 2 answers"),
        ([], [], "nothing to score"),
        (["lmm"], ["llm"], r"not among the routes: \['lmm'\]"),
    ],
    ids=["lengths", "empty", "a typo in a label"],
)
def test_LLM_3_1_a_broken_input_is_refused(expected: list[str], got: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        routing_report(expected, got)
