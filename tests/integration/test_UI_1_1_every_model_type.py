"""UI-1.1.AC1: each of the four model types answers in its manual mode and through *Auto*
(ADR-0028 rule 36's table: LLM, image to text, text to image, translation).

These check what ``api`` does for each cell: the mode ``inference`` is asked for, the answer
relayed, and what the conversation keeps. ``inference`` is scripted; its own choice of route
is tested by ``test_LLM_3_1_*`` and ``test_TRANS_1_1_auto_*``. Text to image is a GPU job, so
its two cells run it on the card with a tiny pipeline (marker ``torch``). The same table on
the live stack, with the real models, is ``tests/acceptance/test_M15_phase5_acceptance.py``.
"""

import base64
import io
import json
import shutil
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from stratal.api import chat as chat_api
from stratal.api.app import create_app
from stratal.api.jobs import get_enqueue
from stratal.core.settings import get_settings
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.runtime import jobs as job_service
from stratal.testing.harness import Runner

pytestmark = pytest.mark.integration
Json = dict[str, Any]
Events = list[tuple[str, Json]]


def _png() -> str:
    out = io.BytesIO()
    Image.new("RGB", (64, 48), "teal").save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def _meta(route: str, model: str) -> Json:
    return {
        "event": "meta",
        "route": route,
        "model": model,
        "revision": "5" * 40,
        "display": model,
        "device": "gpu",
        "cold_start": False,
        "load_ms": None,
    }


DONE: Json = {"event": "done", "ttft_ms": 90.0, "total_ms": 120.0}
TRANSLATED: Json = {
    "event": "answer",
    "text": "एक डिब्बा।",
    "source": "en",
    "target": "hi",
    "detected": True,
    "sentences": 1,
    "pairs": [{"source": "A box.", "target": "एक डिब्बा।"}],
}

CELLS: dict[str, tuple[str, str, Json, list[Json], str]] = {
    # type: (manual mode, route, the request's other fields, what inference answers, the text)
    "llm": (
        "llm",
        "llm",
        {"message": "What is a hash?"},
        [_meta("llm", "qwen3-1.7b-q4km"), {"event": "token", "text": "A digest."}, DONE],
        "A digest.",
    ),
    "image to text": (
        "caption",
        "captioner",
        {"message": "What is this?", "image_b64": _png()},
        [_meta("captioner", "florence-2-base"), {"event": "token", "text": "A teal box."}, DONE],
        "A teal box.",
    ),
    "translation": (
        "translate",
        "translator",
        {"message": "A box."},
        [_meta("translator", "opus-mt-en-hi"), TRANSLATED, DONE],
        "एक डिब्बा।",
    ),
}


class Scripted:
    """``inference`` answering with fixed events; the bodies it was sent are kept."""

    script: ClassVar[list[Json]] = []
    bodies: ClassVar[list[Json]] = []

    def __init__(self, body: Json) -> None:
        Scripted.bodies.append(body)
        self.problem = None

    def lines(self) -> Iterator[Json]:
        yield from (dict(e) for e in Scripted.script)

    def close(self) -> None:
        pass


class Client:
    def __init__(self, enqueue: Callable[[job_service.Enqueue], None]) -> None:
        app = create_app()
        app.dependency_overrides[get_enqueue] = lambda: enqueue
        app.dependency_overrides[chat_api.get_chat_forward] = lambda: Scripted
        self.http = TestClient(app)

    def ask(self, body: Json) -> Events:
        response = self.http.post("/api/v1/chat", json=body)
        assert response.status_code == 200, response.text
        events: Events = []
        name = ""
        for line in response.text.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
        return events

    def answer(self, events: Events) -> Json:
        session_id = events[0][1]["session_id"]
        return self.http.get(f"/api/v1/chat/sessions/{session_id}").json()["messages"][1]


@pytest.fixture(autouse=True)
def fresh(runner: Runner) -> None:
    del runner  # the database and Redis, cleaned
    Scripted.script, Scripted.bodies = [], []


def _no_jobs(item: job_service.Enqueue) -> None:
    raise AssertionError(f"no job is made for this cell: {item}")


@pytest.mark.parametrize("through", ["manual", "auto"])
@pytest.mark.parametrize("kind", list(CELLS))
def test_UI_1_1_AC1_a_model_type_answers(kind: str, through: str) -> None:
    mode, route, fields, script, text = CELLS[kind]
    chosen: Json = {"event": "route", "route": route, "by": "classifier", "choose_ms": 3.0}
    Scripted.script = script if through == "manual" else [chosen, *script]
    body = {**fields, "mode": mode if through == "manual" else "auto"}
    if body["mode"] == "translate":
        body["translate"] = {"target": "hi"}
    client = Client(_no_jobs)

    events = client.ask(body)

    names = [n for n, _ in events]
    assert names[0] == "session" and names[-1] == "done" and "error" not in names, events
    assert ("route" in names) == (through == "auto"), "only Auto says which route it took"
    assert Scripted.bodies[-1]["mode"] == body["mode"]
    answer = client.answer(events)
    assert (answer["mode"], answer["content"]) == (body["mode"], text)
    record = answer["request"]
    assert (record["status"], record["route"], record["model"]) == ("ok", route, script[0]["model"])


@pytest.mark.torch
@pytest.mark.parametrize("through", ["manual", "auto"])
def test_UI_1_1_AC1_text_to_image_answers(runner: Runner, through: str) -> None:
    pytest.importorskip("torch")
    from stratal.testing.tiny_sd import save_tiny_sd

    model = get_model("sd-1.5")
    real = Path("/data/models/sd-1.5") / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("sd-1.5 is not pulled; its tokenizer is needed")
    folder = save_tiny_sd(model_dir(models_dir(get_settings().data_dir), model), real)
    Scripted.script = [
        {"event": "route", "route": "image_gen", "by": "classifier", "choose_ms": 3.0},
        {"event": "handoff", "to": "generate", "prompt": "a red bus"},
    ]
    stop = threading.Event()

    def collect() -> None:
        while not stop.is_set():
            runner.collect()

    def run_now(item: job_service.Enqueue) -> None:
        runner.queue.append(item)
        runner.run_in_thread()

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    try:
        client = Client(run_now)
        if through == "manual":
            generate = {"images": 1, "seed": 9, "steps": 10}
            events = client.ask({"message": "a red bus", "mode": "generate", "generate": generate})
        else:
            events = client.ask({"message": "Draw a red bus", "mode": "auto"})
    finally:
        stop.set()
        collector.join(10)
        shutil.rmtree(folder, ignore_errors=True)

    names = [n for n, _ in events]
    assert names[-2:] == ["generated", "done"], events
    assert ("route" in names) == (through == "auto")
    image = client.http.get(dict(events)["generated"]["images"][0]["url"])
    assert image.status_code == 200 and image.content[:4] == b"\x89PNG"
    record = client.answer(events)["request"]
    assert (record["status"], record["route"], record["model"]) == ("ok", "image_gen", "sd-1.5")
