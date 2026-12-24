"""LLM-3.1 and LLM-3.2 (ADR-0025): ``POST /chat`` in *Auto* mode through the API, with the real
database, the real router graph and LLM adapter in process, and Ollama, the classifier's
vectors, retrieval and image search faked. The live router is checked in the acceptance run.
"""

import base64
import io
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

pytest.importorskip("langgraph")  # in dev and worker-gpu; not in worker-cpu

from stratal.api import chat as chat_api
from stratal.api.app import create_app
from stratal.core.bus import Bus
from stratal.core.errors import GpuBusy, NotFound, StratalError
from stratal.core.settings import Settings
from stratal.db.engine import get_engine
from stratal.db.models import ChatMessage, InferenceRequest
from stratal.eval.routing import ROUTES, LabelledRequest
from stratal.inference.app import create_inference_app
from stratal.inference.auto import AutoRequest
from stratal.inference.classify import CentroidClassifier
from stratal.inference.llm import LlmAdapter
from stratal.inference.router import AutoRouter, Handlers
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.testing.fake_llm import FakeCard, FakeOllama
from stratal.testing.fakes import ListSink

pytestmark = [pytest.mark.integration]
Json = dict[str, Any]


class Owner:
    def __init__(self) -> None:
        self.busy_with: str | None = None

    def claim_gpu_for_llm(self) -> None:
        if self.busy_with:
            raise GpuBusy(f"The GPU is in use by {self.busy_with}.")

    def note_gpu_use(self) -> None:
        pass


class NoPredictor:
    def status(self) -> Json:
        return {}


def _embed(texts: Sequence[str]) -> list[list[float]]:
    """One axis per route: a text goes to the route it names."""
    return [[1.0 if r in t.split() else 0.01 for r in ROUTES] for t in texts]


def _decode(**_: Any) -> object:
    return object()


class Auto:
    def __init__(self, tmp_path: Path) -> None:
        entry = get_model("qwen3-1.7b-q4km")
        folder = model_dir(tmp_path / "models", entry)
        folder.mkdir(parents=True)
        (folder / entry.files[0].path).write_bytes(b"gguf")
        (folder / STAMP).write_text("{}", encoding="utf-8")
        self.ollama, self.card, self.owner = FakeOllama(), FakeCard(), Owner()
        self.ollama.card = self.card
        settings = Settings(data_dir=tmp_path, llm_unload_wait_s=0.2, inference_timeout_s=2.0)
        llm = LlmAdapter(api=self.ollama, owner=self.owner, settings=settings, card=self.card)
        self.rag_error: StratalError | None = None
        self.sink = ListSink()
        self.sent: list[Json] = []

        def ask_llm(request: AutoRequest) -> Iterator[Json]:
            return llm.start(request.messages, model=request.model).events()

        def ask_rag(request: AutoRequest) -> Iterator[Json]:
            if self.rag_error is not None:
                raise self.rag_error
            return llm.start(request.messages, route="rag").events()

        def describe(request: AutoRequest) -> Iterator[Json]:
            yield {"event": "meta", "route": "captioner", "model": "florence-2-base"}
            yield {"event": "token", "text": "a red square"}
            yield {"event": "done", "output_tokens": 3}

        def sources(request: AutoRequest, error: StratalError) -> Iterator[Json]:
            yield {"event": "meta", "route": "rag", "device": "cpu"}
            yield {
                "event": "citations",
                "citations": [],
                "sources": [{"n": 1, "document": "SPEC.md"}],
                "unanswered": {"code": error.code, "detail": str(error)},
            }
            yield {"event": "done", "output_tokens": 0}

        router = AutoRouter(
            classifier=CentroidClassifier(
                _embed, [LabelledRequest(id=r, text=r, route=r) for r in ROUTES]
            ),
            handlers=Handlers(
                routes={"llm": ask_llm, "rag": ask_rag, "captioner": describe},
                sources_only=sources,
            ),
            sink=self.sink,
        )
        inference = TestClient(
            create_inference_app(NoPredictor(), _decode, llm, auto=router),  # type: ignore[arg-type]
            raise_server_exceptions=False,
        )
        sent = self.sent

        class InProcess:
            def __init__(self, body: Json) -> None:
                sent.append(body)
                self._response = inference.post("/chat", json=body)
                self.problem = None if self._response.status_code == 200 else self._response.json()

            def lines(self) -> Iterator[Json]:
                for line in self._response.text.splitlines():
                    if line.strip():
                        yield json.loads(line)

            def close(self) -> None:
                pass

        app = create_app()
        app.dependency_overrides[chat_api.get_chat_forward] = lambda: InProcess
        self.client = TestClient(app)

    def ask(self, message: str, **body: Any) -> list[tuple[str, Json]]:
        response = self.client.post(
            "/api/v1/chat", json={"mode": "auto", "message": message, **body}
        )
        assert response.status_code == 200, response.text
        events: list[tuple[str, Json]] = []
        name = ""
        for line in response.text.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
        return events

    def last(self, events: list[tuple[str, Json]]) -> Json:
        session_id = events[0][1]["session_id"]
        return self.client.get(f"/api/v1/chat/sessions/{session_id}").json()["messages"][-1]


@pytest.fixture
def auto(bus: Bus, tmp_path: Path) -> Auto:
    return Auto(tmp_path)


def _png(size: tuple[int, int] = (640, 480), fmt: str = "PNG") -> str:
    out = io.BytesIO()
    Image.new("RGB", size, "red").save(out, fmt)
    return base64.b64encode(out.getvalue()).decode()


def test_LLM_3_1_auto_streams_the_route_and_stores_what_chose_it(auto: Auto) -> None:
    events = auto.ask("hello llm")
    assert [n for n, _ in events] == ["session", "route", "meta", "token", "token", "done"]
    assert events[1][1]["route"] == "llm" and events[1][1]["by"] == "classifier"
    answer = auto.last(events)
    assert answer["content"] == "Hello there." and answer["mode"] == "auto"
    assert answer["details"]["route"]["runner_up"]
    timing = answer["request"]
    assert (timing["route"], timing["routed_by"], timing["status"]) == ("llm", "classifier", "ok")
    assert timing["fallback_from"] is None
    listed = auto.client.get("/api/v1/chat/sessions").json()["items"]
    assert listed[0]["mode"] == "auto"


def test_MON_3_1_the_events_name_the_stored_request(auto: Auto) -> None:
    events = auto.ask("hello llm")
    with Session(get_engine()) as session:
        row = session.scalars(select(InferenceRequest)).one()
    assert auto.sink.events[0]["message"] == f"Request r_{row.id.hex[:8]} → router → llm"
    assert events[0][0] == "session"


def test_LLM_3_2_a_fallback_is_streamed_and_stored(auto: Auto) -> None:
    auto.rag_error = NotFound("There is no index version to answer from.")
    events = auto.ask("what does rag say")
    assert [n for n, _ in events][:4] == ["session", "route", "fallback", "meta"]
    answer = auto.last(events)
    assert answer["details"]["fallback"]["to"] == "llm"
    timing = answer["request"]
    assert (timing["route"], timing["fallback_from"], timing["fallback_reason"]) == (
        "llm",
        "rag",
        "not_found",
    )


def test_LLM_3_2_rag_while_a_job_holds_the_gpu_gives_the_sources(auto: Auto) -> None:
    auto.owner.busy_with = "job_0181"
    events = auto.ask("what does rag say")
    assert "error" not in [n for n, _ in events]
    answer = auto.last(events)
    assert answer["content"] == "" and answer["details"]["sources"]
    assert "job_0181" in answer["details"]["unanswered"]["detail"]
    assert answer["request"]["status"] == "ok"


@pytest.mark.parametrize(
    ("message", "code"),
    [("translator please", "route_unavailable"), ("captioner", "image_required")],
)
def test_LLM_3_2_a_refusal_keeps_the_route_it_took(auto: Auto, message: str, code: str) -> None:
    events = auto.ask(message)
    # since M15 a translator answer whose runner-up is the LLM also offers it (ADR-0025 A r5)
    assert [n for n, _ in events if n != "alternative"] == ["session", "route", "error"]
    assert events[-1][1]["code"] == code and events[-1][1]["suggested_action"]
    answer = auto.last(events)
    assert answer["details"]["error"]["code"] == code
    assert answer["request"]["status"] == "refused"
    assert answer["request"]["route"] == message.split()[0]


def test_LLM_3_2_inference_down_is_an_error(auto: Auto) -> None:
    from stratal.core.errors import DependencyUnavailable

    def down(body: Json) -> Any:
        raise DependencyUnavailable("The inference service did not answer.")

    auto.client.app.dependency_overrides[chat_api.get_chat_forward] = lambda: down  # type: ignore[attr-defined]
    events = auto.ask("hello llm")
    assert [n for n, _ in events] == ["session", "error"]
    assert events[-1][1]["code"] == "dependency_unavailable"


def test_LLM_3_1_the_llm_sees_autos_own_turns_and_not_the_other_routes(auto: Auto) -> None:
    session_id = auto.ask("first llm")[0][1]["session_id"]
    auto.ask("a captioner one", session_id=session_id, image_b64=_png())
    auto.ask("a translator one", session_id=session_id)
    auto.ask("second llm", session_id=session_id)
    sent = [c[1] for c in auto.ollama.calls if c[0] == "chat"][-1]["messages"]
    assert [m["content"] for m in sent[1:]] == ["first llm", "Hello there.", "second llm"]


def test_LLM_3_1_manual_llm_after_auto_keeps_the_conversation(auto: Auto) -> None:
    session_id = auto.ask("first llm")[0][1]["session_id"]
    auto.ask("then by hand", session_id=session_id, mode="llm")
    assert [m["content"] for m in auto.sent[-1]["messages"][1:]] == [
        "first llm",
        "Hello there.",
        "then by hand",
    ]


# ------------------------------------------------------------------ the attached image (K5)


def test_LLM_3_1_an_attached_image_goes_to_the_captioner_and_is_not_stored(auto: Auto) -> None:
    sent = _png((640, 480))
    events = auto.ask("what is this", image_b64=sent)
    assert events[1][1] == {**events[1][1], "route": "captioner", "by": "rule"}
    assert auto.last(events)["content"] == "a red square"
    with Session(get_engine()) as session:
        question = session.scalars(select(ChatMessage).where(ChatMessage.role == "user")).one()
    assert question.details is not None
    kept = question.details["image"]
    assert (kept["width"], kept["height"]) == (640, 480)
    with Image.open(io.BytesIO(base64.b64decode(kept["thumbnail"]))) as thumbnail:
        assert thumbnail.size == (256, 192) and thumbnail.format == "JPEG"
    assert sent not in json.dumps(question.details), "only the thumbnail is kept"


@pytest.mark.parametrize(
    ("image", "code"),
    [
        ("not base64!", "invalid"),
        (base64.b64encode(b"not a picture").decode(), "invalid"),
        (_png((10, 10), "GIF"), "invalid"),
        (_png((5000, 4000)), "too_large"),
        (base64.b64encode(b"\x89PNG" + b"0" * (8 * 2**20)).decode(), "too_large"),
    ],
    ids=["base64", "not a picture", "a gif", "too many pixels", "too many bytes"],
)
def test_LLM_3_1_an_unusable_image_is_refused_before_anything_is_stored(
    auto: Auto, image: str, code: str
) -> None:
    response = auto.client.post(
        "/api/v1/chat", json={"mode": "auto", "message": "what is this", "image_b64": image}
    )
    assert response.status_code == 422
    [problem] = response.json()["errors"]
    assert problem["loc"] == ["body", "image_b64"] and problem["code"] == code
    assert auto.sent == []
    with Session(get_engine()) as session:
        assert session.scalars(select(ChatMessage)).all() == []


def test_LLM_3_1_only_auto_takes_an_image(auto: Auto) -> None:
    response = auto.client.post(
        "/api/v1/chat", json={"mode": "llm", "message": "what is this", "image_b64": _png()}
    )
    assert response.status_code == 422
