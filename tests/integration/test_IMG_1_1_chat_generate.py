"""IMG-1.1 in chat (ADR-0026 rules 27–31): *Generate* mode, *Auto*'s hand-off, the
*Search instead* / *Generate instead* offer, and a conversation's deletion taking its images.

The dev tests stop before any image is made: the refusals, and a hand-off refused because
another GPU job is in the way. The last test runs on the card (marker ``torch``): the
whole stream, progress to images, with a tiny pipeline saved as ``sd-1.5``.
"""

import json
import shutil
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stratal.api import chat as chat_api
from stratal.api.app import create_app
from stratal.api.jobs import get_enqueue
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Generation
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.runtime import jobs as job_service
from stratal.testing.harness import Runner

pytestmark = pytest.mark.integration
Events = list[tuple[str, dict[str, Any]]]


class Scripted:
    """``inference`` answering *Auto* with fixed events: a route, then the hand-off."""

    script: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.problem = None

    def lines(self) -> Iterator[dict[str, Any]]:
        yield from (dict(e) for e in Scripted.script)

    def close(self) -> None:
        pass


class Client:
    def __init__(self, enqueue: Callable[[job_service.Enqueue], None]) -> None:
        app = create_app()
        app.dependency_overrides[get_enqueue] = lambda: enqueue
        app.dependency_overrides[chat_api.get_chat_forward] = lambda: Scripted
        self.http = TestClient(app)

    def ask(self, message: str, **body: Any) -> Events:
        response = self.http.post("/api/v1/chat", json={"message": message, **body})
        assert response.status_code == 200, response.text
        events: Events = []
        name = ""
        for line in response.text.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
        return events

    def stored(self, session_id: str) -> dict[str, Any]:
        return self.http.get(f"/api/v1/chat/sessions/{session_id}").json()


@pytest.fixture
def queued() -> list[job_service.Enqueue]:
    return []


@pytest.fixture
def client(runner: Runner, queued: list[job_service.Enqueue]) -> Client:
    del runner  # the database and Redis, cleaned
    return Client(queued.append)


def _base_folder() -> Path:
    return model_dir(models_dir(get_settings().data_dir), get_model("sd-1.5"))


@pytest.fixture
def stamped_base() -> Iterator[Path]:
    """``sd-1.5`` marked as pulled in the test's data folder (no weights: nothing runs)."""
    folder = _base_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": "sd-1.5"}), encoding="utf-8")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def no_base() -> None:
    shutil.rmtree(_base_folder(), ignore_errors=True)


def _names(events: Events) -> list[str]:
    return [n for n, _ in events]


@pytest.mark.usefixtures("no_base")
def test_IMG_1_1_generate_without_sd_1_5_is_refused_and_stored(client: Client) -> None:
    events = client.ask("a red bus", mode="generate")
    assert _names(events) == ["session", "error"]
    assert events[1][1]["code"] == "model_not_pulled"
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["mode"] == "generate" and answer["request"]["status"] == "failed"


def test_IMG_1_1_a_prompt_over_1000_characters_is_refused_before_anything(client: Client) -> None:
    response = client.http.post("/api/v1/chat", json={"mode": "generate", "message": "x" * 1001})
    assert response.status_code == 422
    assert response.json()["errors"][0]["loc"] == ["body", "message"]
    assert client.http.get("/api/v1/chat/sessions").json()["items"] == []


def test_IMG_1_1_generate_while_another_gpu_job_waits_is_gpu_busy(
    client: Client, stamped_base: Path, queued: list[job_service.Enqueue]
) -> None:
    del stamped_base
    first = client.http.post("/api/v1/generations", json={"prompt": "a"}).json()["job"]["id"]
    events = client.ask("a red bus", mode="generate", generate={"images": 2, "seed": 3})
    assert _names(events) == ["session", "error"]
    assert events[1][1]["code"] == "gpu_busy" and first in events[1][1]["detail"]
    assert len(queued) == 1, "nothing queued behind the first"


def test_IMG_1_1_auto_hands_off_and_offers_the_other_mode(
    client: Client, stamped_base: Path
) -> None:
    del stamped_base
    client.http.post("/api/v1/generations", json={"prompt": "a"})  # in the way: ends quickly
    Scripted.script = [
        {"event": "route", "route": "image_gen", "by": "classifier", "runner_up": "images"},
        {"event": "handoff", "to": "generate", "prompt": "a cabin in the snow"},
    ]
    events = client.ask("I need a picture of a cabin in the snow", mode="auto")
    assert _names(events) == ["session", "route", "alternative", "handoff", "error"]
    assert events[2][1] == {"mode": "images"}  # Search instead
    assert events[4][1]["code"] == "gpu_busy"
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["details"]["alternative"] == {"mode": "images"}
    assert answer["details"]["handoff"]["to"] == "generate"
    assert answer["request"]["route"] == "image_gen"


def test_IMG_1_1_search_with_generate_as_runner_up_offers_generate(client: Client) -> None:
    Scripted.script = [
        {"event": "route", "route": "images", "by": "classifier", "runner_up": "image_gen"},
        {"event": "done", "total_ms": 5.0},
    ]
    events = client.ask("pictures of dogs at night", mode="auto")
    assert ("alternative", {"mode": "generate"}) in events


def test_IMG_1_1_deleting_a_conversation_removes_its_images(client: Client) -> None:
    Scripted.script = [{"event": "done", "total_ms": 1.0}]
    session_id = client.ask("hello", mode="auto")[0][1]["session_id"]
    data = get_settings().data_dir
    folder = data / "generated" / "gen_00000000aaaa"
    folder.mkdir(parents=True)
    (folder / "0.png").write_bytes(b"\x89PNG")
    with Session(get_engine()) as session, session.begin():
        session.add(
            Generation(
                id="gen_00000000aaaa",
                session_id=session_id,
                prompt="a",
                seed=1,
                images=1,
                steps=25,
                guidance=7.5,
                scheduler="dpm_solver_pp",
                size=512,
                base_model="sd-1.5@x",
            )
        )
    assert client.http.delete(f"/api/v1/chat/sessions/{session_id}").status_code == 204
    assert not folder.exists()
    with Session(get_engine()) as session:
        assert session.get(Generation, "gen_00000000aaaa") is None


@pytest.mark.torch
def test_IMG_1_1_generate_streams_progress_then_its_images(runner: Runner) -> None:
    pytest.importorskip("torch")
    from stratal.testing.tiny_sd import save_tiny_sd

    model = get_model("sd-1.5")
    real = Path("/data/models/sd-1.5") / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("sd-1.5 is not pulled; its tokenizer is needed")
    folder = save_tiny_sd(model_dir(models_dir(get_settings().data_dir), model), real)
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
        events = client.ask(
            "a red bus", mode="generate", generate={"images": 2, "seed": 9, "steps": 10}
        )
    finally:
        stop.set()
        collector.join(10)
        shutil.rmtree(folder, ignore_errors=True)
    names = _names(events)
    assert names[:2] == ["session", "meta"] and names[-2:] == ["generated", "done"], names
    assert "progress" in names
    meta = events[1][1]
    assert (meta["route"], meta["model"], meta["images"]) == ("image_gen", "sd-1.5", 2)
    generated = dict(events)["generated"]
    assert [(i["n"], i["seed"]) for i in generated["images"]] == [(0, 9), (1, 10)]
    image = client.http.get(generated["images"][0]["url"])
    assert image.status_code == 200 and image.content[:4] == b"\x89PNG"
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["details"]["generation"]["generation_id"] == generated["generation_id"]
    timings = answer["request"]
    assert (timings["status"], timings["route"], timings["model"]) == ("ok", "image_gen", "sd-1.5")
    assert timings["load_ms"] is not None and timings["total_ms"] > 0
