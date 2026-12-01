"""LLM-1.1, NFR-6 (ADR-0021 rules 8 and 9): ``POST /chat`` through the API, with the real
database and the inference app in process (the real adapter, Ollama faked).

The live model is checked in ``tests/gpu/``; here the stream, what is stored, the
context each mode sends, refusals and a stopped answer.
"""

import json
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from stratal.api import chat as chat_api
from stratal.api.app import create_app
from stratal.core.bus import Bus
from stratal.core.errors import GpuBusy
from stratal.core.settings import Settings, get_settings
from stratal.db.engine import get_engine
from stratal.db.models import ChatMessage, InferenceRequest
from stratal.inference.app import create_inference_app
from stratal.inference.llm import LlmAdapter
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.testing.fake_llm import FakeCard, FakeOllama

pytestmark = [pytest.mark.integration]


class Owner:
    def __init__(self) -> None:
        self.busy_with: str | None = None

    def claim_gpu_for_llm(self) -> None:
        if self.busy_with:
            raise GpuBusy(f"The GPU is in use by {self.busy_with}.")

    def note_gpu_use(self) -> None:
        pass


class NoPredictor:
    def status(self) -> dict[str, Any]:
        return {}


class Chat:
    def __init__(self, tmp_path: Path) -> None:
        entry = get_model("qwen3-1.7b-q4km")
        folder = model_dir(tmp_path / "models", entry)
        folder.mkdir(parents=True)
        (folder / entry.files[0].path).write_bytes(b"gguf")
        (folder / STAMP).write_text("{}", encoding="utf-8")
        self.ollama, self.card, self.owner = FakeOllama(), FakeCard(), Owner()
        self.ollama.card = self.card
        settings = Settings(data_dir=tmp_path, llm_unload_wait_s=0.2, inference_timeout_s=2.0)
        self.llm = LlmAdapter(api=self.ollama, owner=self.owner, settings=settings, card=self.card)
        inference = TestClient(
            create_inference_app(NoPredictor(), lambda **_: None, self.llm),  # type: ignore[arg-type]
            raise_server_exceptions=False,
        )

        class InProcess:
            def __init__(self, body: dict[str, Any]) -> None:
                self._response = inference.post("/chat", json=body)
                self.problem = None if self._response.status_code == 200 else self._response.json()

            def lines(self) -> Iterator[dict[str, Any]]:
                for line in self._response.text.splitlines():
                    if line.strip():
                        yield json.loads(line)

            def close(self) -> None:
                pass

        app = create_app()
        app.dependency_overrides[chat_api.get_chat_forward] = lambda: InProcess
        self.client = TestClient(app)

    def ask(self, message: str, **body: Any) -> list[tuple[str, dict[str, Any]]]:
        response = self.client.post(
            "/api/v1/chat", json={"mode": "llm", "message": message, **body}
        )
        assert response.status_code == 200, response.text
        events: list[tuple[str, dict[str, Any]]] = []
        name = ""
        for line in response.text.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
        return events


@pytest.fixture
def chat(bus: Bus, tmp_path: Path) -> Chat:
    return Chat(tmp_path)


def test_LLM_1_1_chat_streams_and_stores_the_answer(chat: Chat) -> None:
    events = chat.ask("What is a learning rate?")
    assert [n for n, _ in events] == ["session", "meta", "token", "token", "done"]
    session_id = events[0][1]["session_id"]
    assert session_id.startswith("cs_")
    view = chat.client.get(f"/api/v1/chat/sessions/{session_id}").json()
    assert view["title"] == "What is a learning rate?"
    user, answer = view["messages"]
    assert (user["role"], answer["role"]) == ("user", "assistant")
    assert answer["content"] == "Hello there."
    timings = answer["request"]
    assert timings["status"] == "ok" and timings["cold_start"] is True
    assert timings["model"] == "qwen3-1.7b-q4km" and timings["device"] == "gpu"
    assert timings["output_tokens"] == 3 and timings["tokens_per_s"] == 100.0
    listed = chat.client.get("/api/v1/chat/sessions").json()["items"]
    assert [(s["id"], s["mode"]) for s in listed] == [(session_id, "llm")]


def test_LLM_1_1_llm_mode_sends_the_earlier_turns(chat: Chat) -> None:
    session_id = chat.ask("First question")[0][1]["session_id"]
    chat.ask("Second question", session_id=session_id)
    sent = [c[1] for c in chat.ollama.calls if c[0] == "chat"][-1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"] == "First question" and sent[2]["content"] == "Hello there."
    assert sent[-1]["content"] == "Second question"


def test_LLM_1_1_gpu_busy_is_an_error_event_and_stored_as_refused(chat: Chat) -> None:
    chat.owner.busy_with = "job_0131"
    events = chat.ask("Hello")
    assert [n for n, _ in events] == ["session", "error"]
    problem = events[1][1]
    assert problem["code"] == "gpu_busy" and "job_0131" in problem["detail"]
    with Session(get_engine()) as session:
        row = session.scalars(select(InferenceRequest)).one()
        assert (row.status, row.error_code) == ("refused", "gpu_busy")
        answer = session.scalars(select(ChatMessage).where(ChatMessage.role == "assistant")).one()
        assert answer.details is not None and answer.details["error"]["code"] == "gpu_busy"


def test_LLM_1_1_a_stopped_answer_is_stored_with_its_text_and_time(chat: Chat) -> None:
    """A stopped answer gets no ``done`` from inference: the API times it itself."""
    session_id = chat.ask("Hello")[0][1]["session_id"]
    turn = chat_api._Turn(session_id=session_id, mode="llm")  # pyright: ignore[reportPrivateUsage]
    turn.see("meta", {"route": "llm", "model": "qwen3-1.7b-q4km", "device": "gpu"})
    turn.see("token", {"text": "B-trees were"})
    turn.started -= 1.5
    chat_api._store(turn)  # pyright: ignore[reportPrivateUsage]
    last = chat.client.get(f"/api/v1/chat/sessions/{session_id}").json()["messages"][-1]
    assert last["content"] == "B-trees were" and last["details"] == {"stopped": True}
    assert last["request"]["status"] == "stopped"
    assert last["request"]["total_ms"] >= 1500 and last["request"]["ttft_ms"] is None


def test_LLM_2_1_rag_needs_an_index_version(chat: Chat) -> None:
    response = chat.client.post("/api/v1/chat", json={"mode": "rag", "message": "Hi"})
    assert response.status_code == 422
    assert response.json()["errors"][0]["loc"] == ["body", "index_version_id"]


def test_NFR_6_deleting_a_conversation_keeps_its_timings(chat: Chat) -> None:
    session_id = chat.ask("Hello")[0][1]["session_id"]
    assert chat.client.delete(f"/api/v1/chat/sessions/{session_id}").status_code == 204
    assert chat.client.get(f"/api/v1/chat/sessions/{session_id}").status_code == 404
    with Session(get_engine()) as session:
        assert session.scalar(select(func.count()).select_from(ChatMessage)) == 0
        row = session.scalars(select(InferenceRequest)).one()
        assert row.session_id is None and row.status == "ok"


@pytest.fixture
def pulled_llm() -> Iterator[None]:
    """The LLM pulled in the API's own data folder, where GET /chat/sources looks."""
    entry = get_model("qwen3-1.7b-q4km")
    folder = model_dir(get_settings().data_dir / "models", entry)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text("{}", encoding="utf-8")
    yield
    shutil.rmtree(get_settings().data_dir / "models" / entry.name, ignore_errors=True)


def test_UI_1_1_sources_offer_the_pulled_llms(chat: Chat, pulled_llm: None) -> None:
    llms = chat.client.get("/api/v1/chat/sources").json()["llms"]
    assert [(m["name"], m["default"]) for m in llms] == [("qwen3-1.7b-q4km", True)]
    assert llms[0]["display"] and llms[0]["revision"]


def test_UI_1_1_the_llm_picked_answers(chat: Chat, pulled_llm: None) -> None:
    events = chat.ask("Hello", model="qwen3-1.7b-q4km")
    assert events[1][1]["model"] == "qwen3-1.7b-q4km" and events[-1][0] == "done"


def test_UI_1_1_an_llm_not_offered_is_refused_before_anything_is_stored(chat: Chat) -> None:
    for model in ("qwen3-1.7b-q4km", "llama-9-huge"):  # not pulled here; not on the list
        response = chat.client.post(
            "/api/v1/chat", json={"mode": "llm", "message": "Hi", "model": model}
        )
        assert response.status_code == 422, response.text
        assert response.json()["errors"][0]["loc"] == ["body", "model"]
    bad = chat.client.post("/api/v1/chat", json={"mode": "llm", "message": "Hi", "model": "A B"})
    assert bad.status_code == 422
    with Session(get_engine()) as session:
        assert session.scalar(select(func.count()).select_from(ChatMessage)) == 0


def test_UI_1_1_a_deleted_version_is_refused_before_anything_is_stored(chat: Chat) -> None:
    response = chat.client.post(
        "/api/v1/chat",
        json={"mode": "rag", "message": "Hi", "index_version_id": "ds_0123456789ab"},
    )
    assert response.status_code == 404 and response.json()["code"] == "not_found"


def _aged(session_id: str, hours: float) -> None:
    with get_engine().begin() as connection:
        connection.execute(
            text(
                "UPDATE chat_sessions SET updated_at = now() - make_interval(secs => :s) "
                "WHERE id = :id"
            ),
            {"s": hours * 3600, "id": session_id},
        )


def test_LLM_1_2_conversations_go_by_id_and_by_period(chat: Chat) -> None:
    ids = [chat.ask(f"Question {i}")[0][1]["session_id"] for i in range(4)]
    for session_id, hours in zip(ids, (1, 30, 40, 24 * 10), strict=True):
        _aged(session_id, hours)
    now = datetime.now(UTC)
    yesterday = {
        "updated_from": (now - timedelta(hours=48)).isoformat(),
        "updated_to": (now - timedelta(hours=24)).isoformat(),
    }

    by_period = chat.client.post("/api/v1/chat/sessions/delete", json=yesterday).json()
    assert by_period == {"deleted": 2, "ids": sorted(ids[1:3])}
    by_id = chat.client.post("/api/v1/chat/sessions/delete", json={"ids": [ids[3], "cs_gone"]})
    assert by_id.json() == {"deleted": 1, "ids": [ids[3]]}
    left = [s["id"] for s in chat.client.get("/api/v1/chat/sessions").json()["items"]]
    assert left == [ids[0]]
    with Session(get_engine()) as session:  # NFR-6: every answer's timings stay
        assert session.scalar(select(func.count()).select_from(InferenceRequest)) == 4
        assert session.scalar(select(func.count()).select_from(ChatMessage)) == 2

    half = chat.client.post(
        "/api/v1/chat/sessions/delete", json={"updated_from": yesterday["updated_from"]}
    )
    assert half.status_code == 422
    assert chat.client.post("/api/v1/chat/sessions/delete", json={}).status_code == 422
