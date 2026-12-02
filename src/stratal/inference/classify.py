"""Which route a chat request takes (LLM-3.1; ADR-0025 rules 3 to 6, spike S-13).

Nearest centroid, several per route: the dev set's requests are embedded once with bge-small
(the embedder retrieval already uses, on the CPU), each route's split into :data:`PER_ROUTE`
groups by k-means, and a request goes to the route of the most alike group mean (cosine). One
mean per route could not hold a route as wide as "anything general" (S-13, addendum of
2026-12-02). No GPU, no lease, no randomness: the same examples always give the same
centroids. The examples and this rule are what is frozen before the owner's test set is run
(rule 6).

Plain Python: the vectors come in as lists, so this is checked and tested without NumPy.
"""

import math
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

from stratal.eval.routing import ROUTES, LabelledRequest, read_requests

DEV_SET = "router/requests-dev-v2.jsonl"
"""Frozen on 2026-12-02 with :data:`PER_ROUTE` (ADR-0025 rule 6): a change is a new version."""
DEV_SET_SHA256 = "268f0990b9bc22475d1cf6a3b8a03d9b775dd055ddfb29f6fc18de1dac0207c2"
"""What the frozen file must hash to: an edit made in place is caught by a test."""
PER_ROUTE = 3
"""Centroids per route (S-13, addendum): 92.9 % leave-one-out on the dev set, 87.4 % with one."""
ITERATIONS = 50
Vector = Sequence[float]
Embed = Callable[[Sequence[str]], Sequence[Vector]]
"""Texts to normalised vectors."""
ChosenBy = Literal["rule", "classifier", "unavailable"]


@dataclass(frozen=True)
class RouteChoice:
    route: str
    by: ChosenBy
    score: float | None = None
    runner_up: str | None = None
    runner_up_score: float | None = None


def dev_examples() -> list[LabelledRequest]:
    path = Path(str(resources.files("stratal.eval").joinpath(DEV_SET)))
    requests, _ = read_requests(path)
    return requests


def _normalised(vector: Vector) -> list[float]:
    length = math.sqrt(sum(v * v for v in vector))
    if length == 0.0:
        raise ValueError("a zero vector has no direction")
    return [v / length for v in vector]


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _mean(group: Sequence[Vector]) -> list[float]:
    return _normalised([math.fsum(column) for column in zip(*group, strict=True)])


def _nearest(vector: Vector, centres: Sequence[Vector]) -> int:
    """The most alike centre; the first one on a tie."""
    scores = [_dot(vector, c) for c in centres]
    return scores.index(max(scores))


def group_means(vectors: Sequence[Vector], k: int) -> list[list[float]]:
    """At most ``k`` centroids of one route's normalised vectors, by spherical k-means.

    Deterministic: it starts from the example most like the route's mean, then adds, one at a
    time, the example least like every start so far (the first one on a tie). Then it assigns
    each example to its most alike centre and takes each group's mean, until no example moves
    or :data:`ITERATIONS` rounds have passed. A group left empty keeps its centre.
    """
    if not vectors:
        raise ValueError("a route needs at least one example")
    starts = [_nearest(_mean(vectors), vectors)]
    while len(starts) < min(k, len(vectors)):
        closeness = [max(_dot(v, vectors[s]) for s in starts) for v in vectors]
        starts.append(closeness.index(min(closeness)))
    centres = [list(vectors[s]) for s in starts]
    assigned: list[int] | None = None
    for _ in range(ITERATIONS):
        now = [_nearest(v, centres) for v in vectors]
        if now == assigned:
            break
        assigned = now
        for c in range(len(centres)):
            members = [v for v, a in zip(vectors, now, strict=True) if a == c]
            if members:
                centres[c] = _mean(members)
    return centres


class CentroidClassifier:
    """Built at first use (about 3 s for the dev set), then one embedding per request."""

    def __init__(
        self,
        embed: Embed,
        examples: Sequence[LabelledRequest] | None = None,
        *,
        per_route: int = PER_ROUTE,
    ) -> None:
        self._embed = embed
        self._examples = examples
        self._per_route = per_route
        self._centroids: Mapping[str, list[list[float]]] | None = None
        self._lock = threading.Lock()

    def prepare(self) -> None:
        with self._lock:
            if self._centroids is not None:
                return
            examples = dev_examples() if self._examples is None else self._examples
            vectors = self._embed([e.text for e in examples])
            by_route: defaultdict[str, list[Vector]] = defaultdict(list)
            for example, vector in zip(examples, vectors, strict=True):
                by_route[example.route].append(_normalised(vector))
            self._centroids = {
                route: group_means(group, self._per_route)
                for route, group in sorted(by_route.items())
            }

    def choose(self, text: str) -> RouteChoice:
        self.prepare()
        assert self._centroids is not None
        [vector] = self._embed([text])
        vector = _normalised(vector)
        # A route scores as its most alike centroid.
        scores = {
            route: max(_dot(vector, c) for c in centres)
            for route, centres in self._centroids.items()
        }
        # Equal scores: the earlier route in ROUTES, so the same request always goes the same way.
        ranked = sorted(scores, key=lambda r: (-scores[r], ROUTES.index(r)))
        second = ranked[1] if len(ranked) > 1 else None
        return RouteChoice(
            route=ranked[0],
            by="classifier",
            score=round(scores[ranked[0]], 4),
            runner_up=second,
            runner_up_score=None if second is None else round(scores[second], 4),
        )
