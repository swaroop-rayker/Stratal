"""Which route a chat request takes (LLM-3.1; ADR-0025 rules 3 to 5, spike S-13).

Nearest centroid: the dev set's requests are embedded once with bge-small (the embedder
retrieval already uses, on the CPU), averaged per route, and a request goes to the route
whose mean vector is most alike (cosine). No GPU, no lease, no training run; the examples
and this rule are what is frozen before the owner's test set is run (rule 6).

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

DEV_SET = "router/requests-dev-v1.jsonl"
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


class CentroidClassifier:
    """Built at first use (about 3 s for the dev set), then one embedding per request."""

    def __init__(self, embed: Embed, examples: Sequence[LabelledRequest] | None = None) -> None:
        self._embed = embed
        self._examples = examples
        self._centroids: Mapping[str, list[float]] | None = None
        self._lock = threading.Lock()

    def prepare(self) -> None:
        with self._lock:
            if self._centroids is not None:
                return
            examples = dev_examples() if self._examples is None else self._examples
            vectors = self._embed([e.text for e in examples])
            by_route: defaultdict[str, list[Vector]] = defaultdict(list)
            for example, vector in zip(examples, vectors, strict=True):
                by_route[example.route].append(vector)
            self._centroids = {
                route: _normalised([math.fsum(column) for column in zip(*group, strict=True)])
                for route, group in sorted(by_route.items())
            }

    def choose(self, text: str) -> RouteChoice:
        self.prepare()
        assert self._centroids is not None
        [vector] = self._embed([text])
        vector = _normalised(vector)
        scores = {route: _dot(vector, c) for route, c in self._centroids.items()}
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
