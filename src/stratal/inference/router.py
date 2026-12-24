# pyright: reportMissingTypeStubs=false
"""The router: one LangGraph graph that chooses and starts an answer (LLM-3.1, LLM-3.2;
ADR-0025 rules 1 to 7).

``classify`` picks the route, a node per route *starts* that route's existing service and
puts its event iterator (or its error) in the state, and an error may lead to ``fallback``.
The graph never carries tokens: the iterator it leaves behind is streamed as before, so
*Stop* still closes the whole chain (LLM-1.1). There is no checkpointer: conversations are
in PostgreSQL.

LangGraph is imported here and nowhere else.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from stratal.core.errors import (
    CudaUnavailable,
    GpuBusy,
    ImageRequired,
    LlmBusy,
    LlmUnavailable,
    RouteUnavailable,
    StratalError,
    VramInsufficient,
)
from stratal.core.logging import get_logger
from stratal.eval.routing import ROUTES
from stratal.inference.auto import AutoRequest, Events, Json
from stratal.inference.classify import CentroidClassifier, RouteChoice
from stratal.mon.sink import EventSink, LogSink

log = get_logger("stratal.inference.router")

NO_LLM = (LlmUnavailable, GpuBusy, VramInsufficient, CudaUnavailable)
"""Errors that mean the LLM cannot answer now, whatever it is asked."""


Handler = Callable[[AutoRequest], Events]
"""Starts a route's answer. Everything that can be refused is refused here, before the
first event; after it there is no fallback (rule 7)."""


@dataclass(frozen=True)
class Handlers:
    routes: Mapping[str, Handler]
    """Route → how to start it; a route left out is ``route_unavailable``."""
    sources_only: Callable[[AutoRequest, StratalError], Events]
    """RAG's passages with no written answer, when the LLM cannot answer."""


UNAVAILABLE = {
    "image_gen": "Image generation is not available here.",
    "translator": "Translation is not available here.",
}
"""What a route left out of the handlers answers. ``image_gen`` has a handler since M14 (it
hands off to the API's generation, ADR-0026 rule 29) and ``translator`` since M15 (ADR-0025
Addendum A); their lines stay for a service started without one."""

FallbackTo = Literal["llm", "sources"]


class State(TypedDict):
    """The graph's state. It is filled as the graph runs: a node reads only what the nodes
    before it wrote (``request`` from the start, ``choice`` after ``classify``)."""

    request: AutoRequest
    choice: RouteChoice
    events: NotRequired[Events | None]
    error: NotRequired[Exception | None]
    fallback: NotRequired[Json | None]


class Change(TypedDict, total=False):
    """What one node writes."""

    choice: RouteChoice
    events: Events | None
    error: Exception | None
    fallback: Json | None


def fallback_for(route: str, error: Exception) -> FallbackTo | None:
    """What answers instead when ``route`` failed to start with ``error`` (K7's table).
    ``None``: the error is the answer."""
    if route != "rag" or isinstance(error, LlmBusy):
        return None
    return "sources" if isinstance(error, NO_LLM) else "llm"


def _fallback_event(source: str, to: FallbackTo, error: Exception) -> Json:
    code = error.code if isinstance(error, StratalError) else "retrieval_failed"
    return {"event": "fallback", "from": source, "to": to, "code": code, "detail": str(error)}


def unavailable(route: str) -> RouteUnavailable:
    detail = UNAVAILABLE.get(route, f"The {route} route is not available.")
    return RouteUnavailable(
        detail, suggested_action="Ask the LLM instead, or use a mode that is available."
    )


@dataclass
class _Run:
    """One answer in progress: the clock, and what must be closed."""

    started: float = field(default_factory=time.monotonic)
    first_token: float | None = None
    events: Events | None = None

    def ms(self, at: float | None = None) -> float:
        return round(1000 * ((time.monotonic() if at is None else at) - self.started), 1)

    def close(self) -> None:
        close = getattr(self.events, "close", None)
        if close is not None:
            close()


class AutoRouter:
    def __init__(
        self,
        *,
        classifier: CentroidClassifier,
        handlers: Handlers,
        sink: EventSink | None = None,
    ) -> None:
        self._classifier = classifier
        self._handlers = handlers
        self._sink: EventSink = sink or LogSink()
        self._graph = self._build()

    # ------------------------------------------------------------------ the graph
    def _build(self) -> Any:
        graph: Any = StateGraph(State)
        graph.add_node("classify", self._classify)
        for route in ROUTES:
            graph.add_node(route, self._starter(route))
        graph.add_node("fallback", self._fallback)
        graph.add_edge(START, "classify")
        graph.add_conditional_edges("classify", self._chosen, list(ROUTES))
        for route in ROUTES:
            graph.add_conditional_edges(route, self._after, ["fallback", END])
        graph.add_edge("fallback", END)
        return graph.compile()

    def _classify(self, state: State) -> Change:
        request = state["request"]
        if request.image is not None:
            return {"choice": RouteChoice("captioner", "rule")}
        try:
            return {"choice": self._classifier.choose(request.question)}
        except Exception as exc:
            log.warning("router_unavailable", reason=str(exc))
            return {"choice": RouteChoice("llm", "unavailable")}

    def _starter(self, route: str) -> Callable[[State], Change]:
        def node(state: State) -> Change:
            request = state["request"]
            try:
                if route == "captioner" and request.image is None:
                    raise ImageRequired(
                        "There is no image to describe.",
                        suggested_action="Attach the image to describe, then ask again.",
                    )
                handler = self._handlers.routes.get(route)
                if handler is None:
                    raise unavailable(route)
                return {"events": handler(request), "error": None}
            except Exception as exc:
                return {"events": None, "error": exc}

        return node

    @staticmethod
    def _chosen(state: State) -> str:
        return state["choice"].route

    @staticmethod
    def _after(state: State) -> str:
        error = state.get("error")
        if error is not None and fallback_for(state["choice"].route, error) is not None:
            return "fallback"
        return END

    def _fallback(self, state: State) -> Change:
        request, error = state["request"], state.get("error")
        assert error is not None
        route = state["choice"].route
        to = fallback_for(route, error)
        assert to is not None
        told = _fallback_event(route, to, error)
        try:
            if to == "sources":
                assert isinstance(error, StratalError)
                events = self._handlers.sources_only(request, error)
            else:
                events = self._handlers.routes["llm"](request)
            return {"events": events, "error": None, "fallback": told}
        except Exception as exc:
            return {"events": None, "error": exc, "fallback": told}

    # ------------------------------------------------------------------ one answer
    def start(self, request: AutoRequest) -> Events:
        """The answer's events: ``route`` at once, then ``fallback`` if one was needed, then
        the chosen service's own. An error before the answer is raised from the iterator."""
        run = _Run()
        try:
            state = cast(State, {"request": request})
            for update in self._graph.stream(state, stream_mode="updates"):
                for node, change in cast(dict[str, Change], update).items():
                    state = cast(State, {**state, **change})
                    run.events = state.get("events")
                    if node == "classify":
                        yield self._route_event(request, state["choice"], run)
            error = state.get("error")
            told = state.get("fallback")
            if error is not None:
                if told is not None:
                    yield told
                raise error
            assert run.events is not None
            # Started before anything else is yielded: closing a generator that never
            # started would not run the ``finally`` that frees the LLM.
            first = next(run.events, None)
            if told is not None:
                self._warn(request, told)
                yield told
            if first is not None:
                yield self._seen(first, run)
                for event in run.events:
                    yield self._seen(event, run)
        finally:
            run.close()

    def _route_event(self, request: AutoRequest, choice: RouteChoice, run: _Run) -> Json:
        self._sink.emit(
            stage="inference",
            substage="router",
            message=f"Request {request.request_id} → router → {choice.route}",
            metrics={"choose_ms": run.ms(), "chosen_by": choice.by},
        )
        return {
            "event": "route",
            "route": choice.route,
            "by": choice.by,
            "score": choice.score,
            "runner_up": choice.runner_up,
            "runner_up_score": choice.runner_up_score,
            "choose_ms": run.ms(),
        }

    def _warn(self, request: AutoRequest, told: Json) -> None:
        self._sink.emit(
            stage="inference",
            substage="router",
            level="WARN",
            message=f"Request {request.request_id}: {told['from']} failed, "
            f"answered by {told['to']}",
            reason=f"{told['code']}: {told['detail']}",
            suggested_action="The answer names the fallback; see the reason to fix its cause.",
        )

    @staticmethod
    def _seen(event: Json, run: _Run) -> Json:
        """The answer's timings counted from the request, so choosing and a fallback are in
        them (NFR-6)."""
        if event["event"] == "token" and run.first_token is None:
            run.first_token = time.monotonic()
        if event["event"] == "done":
            total = run.ms()
            if run.first_token is not None:
                ttft = run.ms(run.first_token)
            else:  # image results have no tokens: they arrive all at once, or not at all
                ttft = None if event.get("ttft_ms") is None else total
            return {**event, "ttft_ms": ttft, "total_ms": total}
        return event
