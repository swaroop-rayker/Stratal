"""Stand-ins for the LLM as a refiner and for M13's owner units (ADR-0012, ADR-0025).

- :class:`FakeRefiner` gives valid JSON made from the caption's words, can give invalid
  output a set number of times per caption, and can fail as a service that went down. It
  records every caption it was asked for, so tests can prove nothing was refined twice.
- :func:`refine_without_retry` is the simplest thing the refine stage can run with until
  :func:`stratal.label.refining.refine_items` exists: no retries, one commit at the end.
- :func:`count_only_report` and :func:`means_only` are the same for the two statistics:
  right totals, crude intervals.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from stratal.core.errors import LlmUnavailable
from stratal.eval.caption_compare import TIE, CaptionComparison
from stratal.eval.report_stats import Interval
from stratal.eval.routing import ROUTES, RoutingReport
from stratal.label.refining import (
    Commit,
    RefineItem,
    RefineOutcome,
    Refiner,
    RefineReport,
    parse_fields,
)
from stratal.mon.sink import EventSink

BAD_OUTPUT = '{"subject": "", "attributes": [], "setting": "", "style": ""}'
"""Fits the JSON's shape but not the schema: the subject is empty."""


@dataclass
class FakeRefiner:
    bad: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    """How many invalid outputs a caption gives before a valid one."""
    fail_on: str | None = None
    """The caption at which the service is down."""
    display: str = "Fake LLM"
    asked: list[str] = field(default_factory=lambda: list[str]())

    def refine(self, caption: str) -> str:
        self.asked.append(caption)
        if caption == self.fail_on:
            raise LlmUnavailable("The LLM service did not answer (fake).")
        if self.asked.count(caption) <= self.bad.get(caption, 0):
            return BAD_OUTPUT
        words = caption.split()
        return json.dumps(
            {"subject": words[-1], "attributes": words[:-1][:8], "setting": "", "style": ""}
        )


def refine_without_retry(
    items: Sequence[RefineItem],
    *,
    refiner: Refiner,
    commit_every: int,
    commit: Commit,
    sink: EventSink,
    checkpoint: Callable[[], None],
    stage: str = "refine",
) -> RefineReport:
    done = {
        item.key: RefineOutcome(parse_fields(refiner.refine(item.caption)), None) for item in items
    }
    if done:
        commit(done)
    return RefineReport(refined=len(done), failed=0, retries=0, commits=int(bool(done)))


def count_only_report(
    expected: Sequence[str],
    got: Sequence[str],
    *,
    routes: Sequence[str] = ROUTES,
    confidence: float = 0.95,
) -> RoutingReport:
    correct = sum(e == g for e, g in zip(expected, got, strict=True))
    share = correct / len(expected)
    return RoutingReport(len(expected), correct, Interval(share, 0.0, 1.0, confidence), {}, {})


def means_only(
    raw: Sequence[float],
    refined: Sequence[float],
    *,
    confidence: float = 0.95,
    tie: float = TIE,
) -> CaptionComparison:
    a, b = sum(raw) / len(raw), sum(refined) / len(refined)
    return CaptionComparison(len(raw), a, b, Interval(b - a, -2.0, 2.0, confidence), 0, 0, 0)
