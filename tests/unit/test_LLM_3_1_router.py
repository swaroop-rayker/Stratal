"""LLM-3.1 and LLM-3.2 (ADR-0025 rules 1 to 7): the graph, its classifier and every fallback
of K7's table, with fake services. The classifier's real vectors are tested in the worker
images; the owner's 50 requests in the acceptance run.
"""

import socket
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from stratal.core.errors import (
    GpuBusy,
    LlmBusy,
    LlmUnavailable,
    ModelNotPulled,
    NoImageEmbeddings,
    NotFound,
    StratalError,
    VramInsufficient,
)
from stratal.eval.routing import ROUTES, LabelledRequest
from stratal.inference.classify import (
    DEV_SET,
    DEV_SET_SHA256,
    PER_ROUTE,
    CentroidClassifier,
    dev_examples,
    group_means,
)
from stratal.inference.router import AutoRequest, AutoRouter, Handlers, fallback_for
from stratal.testing.fakes import ListSink

Json = dict[str, Any]
WORDS = {route: n for n, route in enumerate(ROUTES)}


def _embed(texts: Sequence[str]) -> list[list[float]]:
    """One axis per route: a text points at the routes whose names it contains."""
    return [[1.0 if r in t.split() else 0.01 for r in ROUTES] for t in texts]


EXAMPLES = [LabelledRequest(id=r, text=r, route=r) for r in ROUTES]


class Service:
    """A route's service: records its calls, and fails or answers as told."""

    def __init__(self, name: str, error: Exception | None = None) -> None:
        self.name, self.error = name, error
        self.calls: list[AutoRequest] = []
        self.closed = False
        self.before_first: Callable[[], None] | None = None
        self.fails_after: Exception | None = None

    def __call__(self, request: AutoRequest) -> Iterator[Json]:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self._events()

    def _events(self) -> Iterator[Json]:
        try:
            if self.before_first is not None:
                self.before_first()
            yield {"event": "meta", "route": self.name}
            yield {"event": "token", "text": f"from {self.name}"}
            if self.fails_after is not None:
                raise self.fails_after
            yield {"event": "done", "ttft_ms": 0.0, "total_ms": 0.0, "output_tokens": 3}
        finally:
            self.closed = True


class Setup:
    def __init__(self, **errors: Exception) -> None:
        names = ("llm", "rag", "captioner", "images", "assistant")
        self.services = {n: Service(n, errors.get(n)) for n in names}
        self.sources = Service("sources")
        self.sink = ListSink()
        self.classifier = CentroidClassifier(_embed, EXAMPLES)

        def sources_only(request: AutoRequest, error: StratalError) -> Iterator[Json]:
            return self.sources(request)

        self.router = AutoRouter(
            classifier=self.classifier,
            handlers=Handlers(routes=self.services, sources_only=sources_only),
            sink=self.sink,
        )

    def ask(self, text: str, **more: Any) -> list[Json]:
        request = AutoRequest(question=text, messages=[], request_id="r_918", **more)
        return list(self.router.start(request))


def _names(events: list[Json]) -> list[str]:
    return [e["event"] for e in events]


# ------------------------------------------------------------------ choosing


@pytest.mark.parametrize("route", ["llm", "rag", "images", "assistant"])
def test_LLM_3_1_a_request_goes_to_its_routes_service(route: str) -> None:
    setup = Setup()
    events = setup.ask(f"please {route} now")
    assert _names(events) == ["route", "meta", "token", "done"]
    assert events[0]["route"] == route and events[0]["by"] == "classifier"
    assert events[0]["runner_up"] in ROUTES and events[0]["runner_up"] != route
    assert events[1]["route"] == route
    assert [n for n, s in setup.services.items() if s.calls] == [route]


def test_LLM_3_1_an_attached_image_goes_to_the_captioner_by_rule() -> None:
    setup = Setup()
    events = setup.ask("rag", image=object())
    assert (events[0]["route"], events[0]["by"]) == ("captioner", "rule")
    assert events[1]["route"] == "captioner"


def test_LLM_3_1_ties_always_go_the_same_way() -> None:
    choice = CentroidClassifier(_embed, EXAMPLES).choose("nothing known")
    assert choice.route == "llm" and choice.score == choice.runner_up_score


def test_LLM_3_1_the_examples_are_the_dev_set_embedded_once() -> None:
    asked: list[int] = []

    def embed(texts: Sequence[str]) -> list[list[float]]:
        asked.append(len(texts))
        return [[1.0, float(len(t))] for t in texts]

    classifier = CentroidClassifier(embed)
    classifier.choose("a")
    classifier.choose("b")
    assert asked == [len(dev_examples()), 1, 1]


def _table(texts: dict[str, tuple[float, float, float]]) -> Callable[..., Any]:
    def embed(asked: Sequence[str]) -> list[list[float]]:
        return [list(texts[t]) for t in asked]

    return embed


# Two kinds of llm request far apart, rag between them: one mean per route sends a request of
# either kind to rag, several do not (S-13, addendum).
WIDE = {
    "poem": (1.0, 0.0, 0.0),
    "poem 2": (0.98, 0.0, 0.2),
    "fact": (0.0, 1.0, 0.0),
    "fact 2": (0.0, 0.98, 0.2),
    "docs": (0.66, 0.66, 0.36),
    "docs 2": (0.65, 0.67, 0.36),
    "a new poem": (0.9, 0.0, 0.44),
}
WIDE_EXAMPLES = [
    LabelledRequest(id=t, text=t, route="rag" if t.startswith("docs") else "llm")
    for t in ("poem", "poem 2", "fact", "fact 2", "docs", "docs 2")
]


def test_LLM_3_1_a_wide_route_is_held_by_several_centroids() -> None:
    embed = _table(WIDE)
    assert CentroidClassifier(embed, WIDE_EXAMPLES).choose("a new poem").route == "llm"
    one = CentroidClassifier(embed, WIDE_EXAMPLES, per_route=1).choose("a new poem")
    assert one.route == "rag", "one mean per route gets this wrong: the test means something"


def test_LLM_3_1_an_examples_length_does_not_count() -> None:
    # bge's vectors come normalised; another embedder's might not. Only direction counts.
    scale = {"poem": 9.0, "fact": 0.1, "docs 2": 25.0, "fact 2": 3.0}
    longer = {t: tuple(x * scale.get(t, 1.0) for x in v) for t, v in WIDE.items()}
    for text in ("a new poem", "docs", "fact 2"):
        plain = CentroidClassifier(_table(WIDE), WIDE_EXAMPLES).choose(text)
        scaled = CentroidClassifier(_table(longer), WIDE_EXAMPLES).choose(text)  # type: ignore[arg-type]
        assert scaled == plain


def test_LLM_3_1_centroids_are_the_same_every_time_and_at_most_k() -> None:
    vectors = [list(v) for v in WIDE.values()]
    vectors = [[x / sum(y * y for y in v) ** 0.5 for x in v] for v in vectors]
    first = group_means(vectors, 3)
    assert first == group_means(vectors, 3) and len(first) == 3
    assert len(group_means(vectors[:2], 3)) == 2, "never more centroids than examples"
    [one] = group_means(vectors, 1)
    mean = [sum(column) for column in zip(*vectors, strict=True)]
    length = sum(m * m for m in mean) ** 0.5
    assert one == pytest.approx([m / length for m in mean]), "k = 1 is the plain mean"
    with pytest.raises(ValueError):
        group_means([], 3)


def test_LLM_3_1_the_dev_set_and_the_rule_are_frozen() -> None:
    import hashlib
    from importlib import resources

    raw = resources.files("stratal.eval").joinpath(DEV_SET).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEV_SET_SHA256, "a change is a new version (rule 6)"
    assert DEV_SET.endswith("-v2.jsonl") and PER_ROUTE == 3
    assert len(dev_examples()) == 182


def test_MON_3_1_a_routed_request_says_where_it_went() -> None:
    setup = Setup()
    setup.ask("describe", image=object())
    [event] = setup.sink.events
    assert event["message"] == "Request r_918 → router → captioner"
    assert event["stage"] == "inference" and event["metrics"]["chosen_by"] == "rule"


# ------------------------------------------------------------------ fallbacks (K7)


@pytest.mark.parametrize(
    ("route", "phase"),
    [("translator", "Translation is not available here")],
)
def test_LLM_3_2_a_route_not_built_names_its_phase(route: str, phase: str) -> None:
    """A service started without a route's handler answers ``route_unavailable``: since M15
    ``translator`` has one in the real service (ADR-0025 Addendum A rule 7); this ``Setup``
    has none."""
    setup = Setup()
    with pytest.raises(StratalError, match=phase) as caught:
        setup.ask(route)
    assert caught.value.code == "route_unavailable" and caught.value.suggested_action
    assert not any(s.calls for s in setup.services.values()), "no other model answered"


def test_LLM_3_2_an_image_request_without_an_image_asks_for_it() -> None:
    setup = Setup()
    with pytest.raises(StratalError) as caught:
        setup.ask("captioner")
    assert caught.value.code == "image_required"
    assert not setup.services["captioner"].calls


@pytest.mark.parametrize(
    "error",
    [NotFound("No index version."), ModelNotPulled("bge is not pulled"), OSError("index gone")],
    ids=["no index", "no embedder", "unreadable"],
)
def test_LLM_3_2_rag_that_cannot_retrieve_is_answered_by_the_llm_and_says_so(
    error: Exception,
) -> None:
    setup = Setup(rag=error)
    events = setup.ask("rag")
    assert _names(events) == ["route", "fallback", "meta", "token", "done"]
    told = events[1]
    assert (told["from"], told["to"], told["detail"]) == ("rag", "llm", str(error))
    assert events[2]["route"] == "llm"
    assert [e["level"] for e in setup.sink.events] == ["INFO", "WARN"]


@pytest.mark.parametrize(
    "error",
    [GpuBusy("in use by job_0181"), LlmUnavailable("down"), VramInsufficient("full")],
    ids=lambda e: e.code,
)
def test_LLM_3_2_rag_without_the_llm_gives_its_sources(error: StratalError) -> None:
    setup = Setup(rag=error)
    events = setup.ask("rag")
    assert (events[1]["to"], events[1]["code"]) == ("sources", error.code)
    assert events[2]["route"] == "sources"
    assert not setup.services["llm"].calls


@pytest.mark.parametrize(
    ("route", "error"),
    [
        ("llm", LlmUnavailable("down")),
        ("llm", GpuBusy("in use by job_0181")),
        ("llm", LlmBusy("queue full")),
        ("rag", LlmBusy("queue full")),
        ("captioner", GpuBusy("in use by job_0181")),
        ("images", NoImageEmbeddings("no vectors")),
    ],
    ids=lambda v: v if isinstance(v, str) else v.code,
)
def test_LLM_3_2_the_other_failures_are_clear_errors(route: str, error: StratalError) -> None:
    setup = Setup(**{route: error})
    with pytest.raises(type(error)):
        setup.ask(route, image=object() if route == "captioner" else None)
    used = [n for n, s in setup.services.items() if s.calls]
    assert used == [route], "nothing answered instead"
    assert fallback_for(route, error) is None


def test_LLM_3_2_a_fallback_that_fails_too_gives_its_own_error() -> None:
    setup = Setup(rag=NotFound("No index version."), llm=GpuBusy("in use by job_0181"))
    request = AutoRequest(question="rag", messages=[])
    seen: list[Json] = []
    with pytest.raises(GpuBusy):
        for event in setup.router.start(request):
            seen.append(event)
    assert _names(seen) == ["route", "fallback"]


def test_LLM_3_2_an_abstention_is_not_a_failure() -> None:
    """RAG below the threshold answers "I don't know" itself (LLM-2.3): the LLM is not asked."""
    setup = Setup()
    setup.ask("rag")
    assert not setup.services["llm"].calls


def test_LLM_3_2_a_broken_classifier_goes_to_the_llm_marked_unavailable() -> None:
    setup = Setup()

    def broken(texts: Sequence[str]) -> list[list[float]]:
        raise ModelNotPulled("bge is not pulled")

    setup.router._classifier = CentroidClassifier(broken, EXAMPLES)  # pyright: ignore[reportPrivateUsage]
    events = setup.ask("rag")
    assert (events[0]["route"], events[0]["by"]) == ("llm", "unavailable")
    assert events[1]["route"] == "llm"


def test_LLM_3_2_no_fallback_after_the_first_token() -> None:
    setup = Setup()
    setup.services["rag"].fails_after = LlmUnavailable("died")
    seen: list[Json] = []
    with pytest.raises(LlmUnavailable):
        for event in setup.router.start(AutoRequest(question="rag", messages=[])):
            seen.append(event)
    assert _names(seen) == ["route", "meta", "token"], "the partial answer is kept"
    assert not setup.services["llm"].calls and not setup.sources.calls


# ------------------------------------------------------------------ stopping and time


@pytest.mark.parametrize("after", [1, 2, 3])
def test_LLM_1_1_stopping_a_routed_answer_closes_its_service(after: int) -> None:
    """Closed wherever it was stopped, so the LLM's slot and lease are freed. Stopped after
    the ``route`` event, the service has not started, so there is nothing to close."""
    setup = Setup()
    events = setup.router.start(AutoRequest(question="llm", messages=[]))
    for _ in range(after):
        next(events)
    events.close()  # type: ignore[attr-defined]
    service = setup.services["llm"]
    assert service.closed is bool(service.calls)


def test_LLM_1_1_stopping_at_the_fallback_notice_closes_the_service_that_answered() -> None:
    setup = Setup(rag=NotFound("No index version."))
    events = setup.router.start(AutoRequest(question="rag", messages=[]))
    assert [next(events)["event"], next(events)["event"]] == ["route", "fallback"]
    events.close()  # type: ignore[attr-defined]
    assert setup.services["llm"].closed is True


def test_NFR_6_the_timings_count_from_the_request() -> None:
    setup = Setup()
    setup.services["llm"].before_first = lambda: time.sleep(0.05)
    done = setup.ask("llm")[-1]
    assert done["ttft_ms"] >= 50 and done["total_ms"] >= done["ttft_ms"]
    assert done["output_tokens"] == 3


def test_NFR_6_an_answer_without_tokens_keeps_its_time_to_the_first_result() -> None:
    """Image results arrive at once (a time); passages with no answer have no first token."""

    def events(ttft: float | None) -> Iterator[Json]:
        yield {"event": "meta", "route": "images"}
        yield {"event": "done", "ttft_ms": ttft, "total_ms": 1.0}

    for given in (1.0, None):
        router = AutoRouter(
            classifier=CentroidClassifier(_embed, EXAMPLES),
            handlers=Handlers(
                routes={"images": lambda _r, g=given: events(g)},
                sources_only=lambda _r, _e: events(None),
            ),
        )
        done = list(router.start(AutoRequest(question="images", messages=[])))[-1]
        assert (done["ttft_ms"] is None) == (given is None)
        assert given is None or done["ttft_ms"] == done["total_ms"]


def test_NFR_7_a_routed_request_opens_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[Any] = []

    def refuse(*args: Any, **_: Any) -> Any:
        attempts.append(args)
        raise OSError("outbound connections are refused (NFR-7)")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    assert _names(Setup().ask("llm"))[-1] == "done"
    assert attempts == []


@pytest.mark.torch
def test_IMG_1_1_auto_hands_image_requests_to_generate() -> None:
    """ADR-0026 rule 29: the service's ``image_gen`` route answers with one ``handoff``, and
    the API makes the images; no model in ``inference`` is asked. (The service's module
    needs PyTorch: it runs in ``worker-gpu``.)"""
    pytest.importorskip("torch")
    from stratal.inference.__main__ import auto_handlers

    handlers = auto_handlers(None, None, None, None, None, None)  # type: ignore[arg-type]
    request = AutoRequest(question="a lighthouse at dusk", messages=[])
    events = list(handlers.routes["image_gen"](request))
    assert events == [{"event": "handoff", "to": "generate", "prompt": "a lighthouse at dusk"}]
