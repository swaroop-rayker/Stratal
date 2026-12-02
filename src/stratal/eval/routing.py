"""How well the router classified a labelled request set (LLM-3.1.AC1, ADR-0025 rule 6).

👤 :func:`routing_report` is the owner's unit (SPEC §9.1, evaluation), written by the agent at
the owner's request on 2026-12-02 ("Do it yourself"). The set's file format and its reading
are the agent's. Tests: ``tests/unit/test_LLM_3_1_routing_report.py``.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from stratal.eval.report_stats import Interval, wilson_interval

ROUTES = ("llm", "rag", "image_gen", "captioner", "translator", "images", "assistant")
"""Every route (ADR-0025 rule 3)."""
SPEC_ROUTES = ROUTES[:5]
"""LLM-3.1's routes: what the 50 test requests cover (SPEC OC-17)."""


class LabelledRequest(BaseModel):
    """One line of a request set."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=8_000)
    image: bool = False
    """Whether an image is attached: such a request is routed by rule (ADR-0025 rule 3)."""
    route: str


def read_requests(path: Path) -> tuple[list[LabelledRequest], str]:
    """The requests of a JSONL file and the file's SHA-256. ``ValueError`` for an unknown
    route or a repeated ID, naming the line."""
    raw = path.read_bytes()
    found: list[LabelledRequest] = []
    seen: set[str] = set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        request = LabelledRequest.model_validate(json.loads(line))
        if request.route not in ROUTES:
            raise ValueError(f"{path.name} line {number}: unknown route {request.route!r}")
        if request.id in seen:
            raise ValueError(f"{path.name} line {number}: {request.id!r} is repeated")
        seen.add(request.id)
        found.append(request)
    return found, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class RouteScore:
    total: int
    correct: int


@dataclass(frozen=True)
class RoutingReport:
    total: int
    correct: int
    accuracy: Interval
    """The share correct, with its Wilson interval."""
    per_route: Mapping[str, RouteScore]
    """By expected route, for the routes that occur, in ``routes``' order."""
    confusion: Mapping[str, Mapping[str, int]]
    """``confusion[expected][got]``: how many. Only counts above zero are present."""


def routing_report(
    expected: Sequence[str],
    got: Sequence[str],
    *,
    routes: Sequence[str] = ROUTES,
    confidence: float = 0.95,
) -> RoutingReport:  # 👤 owner
    """Score a run of the router: ``expected[i]`` is request ``i``'s label, ``got[i]`` the
    route it was given.

    Must satisfy:

    1. A request is correct when the two names are equal. A ``got`` that is not one of
       ``routes`` (a classifier failure, say ``"invalid"``) is simply wrong, and appears in
       the confusion counts under its own name.
    2. ``accuracy`` is :func:`stratal.eval.report_stats.wilson_interval` of the correct
       count at ``confidence``.
    3. ``per_route`` holds every expected route that occurs and no other, in the order of
       ``routes``; the totals and correct counts add up to the report's.
    4. ``confusion`` adds up to ``total``, correct requests included (on its diagonal), and
       holds no zero counts.
    5. ``ValueError`` when the two sequences differ in length, are empty, or an expected
       route is not in ``routes`` (a typo in a label must not count as a miss).

    How: one pass counting (expected, got) pairs; everything else is read from those counts,
    so the totals add up by construction. Only ``expected`` is checked against ``routes``:
    the router's answer may be anything, and a strange one is a miss worth seeing.
    """
    if len(expected) != len(got):
        raise ValueError(f"{len(expected)} labels but {len(got)} answers")
    if not expected:
        raise ValueError("nothing to score")
    unknown = sorted({e for e in expected if e not in routes})
    if unknown:
        raise ValueError(f"labels not among the routes: {unknown}")
    pairs = Counter(zip(expected, got, strict=True))
    correct = sum(n for (e, g), n in pairs.items() if e == g)
    per_route = {
        route: RouteScore(
            total=sum(n for (e, _), n in pairs.items() if e == route),
            correct=pairs[(route, route)],
        )
        for route in routes
        if any(e == route for e, _ in pairs)
    }
    confusion: dict[str, dict[str, int]] = {route: {} for route in per_route}
    for (e, g), n in sorted(pairs.items()):
        confusion[e][g] = n
    return RoutingReport(
        total=len(expected),
        correct=correct,
        accuracy=wilson_interval(correct, len(expected), confidence=confidence),
        per_route=per_route,
        confusion=confusion,
    )
