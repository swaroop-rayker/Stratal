"""TRANS-1.1 and UI-1.1 in chat (ADR-0028 rule 33, Addendum A1–A5): *Translate* mode.

The dev tests check what ``api`` does around the translation:
- the refusals made before anything is stored;
- *Fast* relayed from a scripted ``inference``, and stored with its record;
- Hindi↔Kannada with *Fast*, refused with *Better* offered;
- *Better* refused when NLLB is not pulled, or when another GPU job is in the way;
- *Better* making a queued ``translate`` job.

The last test runs NLLB-200 itself on the card (marker ``torch``), linked from the pulled
models into the test's data folder: the whole stream, progress to the translation.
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
from stratal.core.errors import ValidationFailed
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Job, JobStage
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.runtime import jobs as job_service
from stratal.testing.harness import Runner
from stratal.translate.pairs import NLLB

pytestmark = pytest.mark.integration
Events = list[tuple[str, dict[str, Any]]]


class Scripted:
    """``inference`` answering with fixed events; the bodies it was sent are kept."""

    script: ClassVar[list[dict[str, Any]]] = []
    bodies: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, body: dict[str, Any]) -> None:
        Scripted.bodies.append(body)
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
        response = self.http.post(
            "/api/v1/chat", json={"message": message, "mode": "translate", **body}
        )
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
    Scripted.script, Scripted.bodies = [], []
    return Client(queued.append)


def _nllb_folder() -> Path:
    return model_dir(models_dir(get_settings().data_dir), get_model(NLLB))


@pytest.fixture
def stamped_nllb() -> Iterator[Path]:
    """NLLB marked as pulled in the test's data folder (no weights: nothing runs)."""
    folder = _nllb_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": NLLB}), encoding="utf-8")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def no_nllb() -> None:
    shutil.rmtree(_nllb_folder(), ignore_errors=True)


def _names(events: Events) -> list[str]:
    return [n for n, _ in events]


@pytest.mark.parametrize(
    ("message", "translate", "code", "loc"),
    [
        ("Hello.", None, "validation_error", ["body", "translate", "target"]),
        ("x " * 1001, {"target": "hi"}, "text_too_long", None),
        ("12:05 — 3/4", {"target": "hi"}, "no_text", None),
        ("Hello there.", {"target": "en"}, "validation_error", ["body", "translate", "target"]),
        (
            "Hello.",
            {"target": "hi", "engine": "better", "adapter_version_id": "mv_000000000001"},
            "validation_error",
            ["body", "translate", "adapter_version_id"],
        ),
    ],
)
def test_TRANS_1_1_refusals_come_before_anything_is_stored(
    client: Client, message: str, translate: dict[str, Any] | None, code: str, loc: Any
) -> None:
    body: dict[str, Any] = {"mode": "translate", "message": message}
    if translate is not None:
        body["translate"] = translate
    response = client.http.post("/api/v1/chat", json=body)
    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == code
    if loc is not None:
        assert problem["errors"][0]["loc"] == loc
    assert client.http.get("/api/v1/chat/sessions").json()["items"] == []


FAST = [
    {
        "event": "meta",
        "route": "translator",
        "engine": "fast",
        "model": "opus-mt-en-hi",
        "revision": "4" * 40,
        "device": "gpu",
        "cold_start": True,
        "load_ms": 1180.0,
        "source": "en",
        "target": "hi",
        "detected": True,
        "adapter_version_id": None,
    },
    {
        "event": "answer",
        "text": "एक डिब्बा।",
        "pairs": [{"source": "A box.", "text": "एक डिब्बा।"}],
        "engine": "fast",
        "source": "en",
        "target": "hi",
        "detected": True,
        "model": "opus-mt-en-hi",
        "revision": "4" * 40,
        "display": "MarianMT en→hi",
        "licence": "CC-BY-4.0",
        "adapter_version_id": None,
        "sentences": 1,
        "stopped": False,
    },
    {"event": "done", "total_ms": 1400.0, "load_ms": 1180.0, "translate_ms": 170.0, "sentences": 1},
]


def test_TRANS_1_1_fast_is_relayed_and_stored_with_its_record(client: Client) -> None:
    Scripted.script = FAST
    events = client.ask("A box.", translate={"target": "hi"})
    assert _names(events) == ["session", "meta", "answer", "done"]
    sent = Scripted.bodies[-1]
    assert (sent["mode"], sent["question"], sent["target"]) == ("translate", "A box.", "hi")
    assert sent["source"] is None, "a detected source is found again by inference, so it says so"
    messages = client.stored(events[0][1]["session_id"])["messages"]
    assert [m["mode"] for m in messages] == ["translate", "translate"]
    answer = messages[1]
    assert answer["content"] == "एक डिब्बा।"
    assert answer["details"]["translation"]["pairs"][0]["source"] == "A box."
    record = answer["request"]
    assert (record["status"], record["route"], record["model"]) == (
        "ok",
        "translator",
        "opus-mt-en-hi",
    )
    assert record["load_ms"] == 1180.0 and record["total_ms"] == 1400.0


def test_TRANS_1_1_a_chosen_source_is_sent(client: Client) -> None:
    Scripted.script = FAST
    client.ask("Namaste.", translate={"target": "en", "source": "hi"})
    assert Scripted.bodies[-1]["source"] == "hi"


def test_TRANS_1_1_hindi_to_kannada_with_fast_offers_better(client: Client) -> None:
    events = client.ask("नमस्ते, आप कैसे हैं?", translate={"target": "kn"})
    assert _names(events) == ["session", "error", "alternative"]
    assert events[1][1]["code"] == "pair_unsupported"
    assert events[2][1] == {"mode": "translate", "engine": "better"}
    assert Scripted.bodies == [], "inference is not asked"
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["request"]["status"] == "refused"
    assert answer["details"]["alternative"]["engine"] == "better"


def test_TRANS_1_1_a_language_fast_lacks_offers_better(client: Client) -> None:
    """ADR-0028 Addendum B1: Marathi with Fast is refused, saying so, with Better offered."""
    events = client.ask("Where is the station?", translate={"target": "mr"})
    assert _names(events) == ["session", "error", "alternative"]
    assert events[1][1]["detail"] == "Fast does not translate Marathi."
    assert events[2][1] == {"mode": "translate", "engine": "better"}
    assert Scripted.bodies == []


def test_TRANS_1_1_an_unknown_language_is_refused_before_anything_is_stored(
    client: Client,
) -> None:
    response = client.http.post(
        "/api/v1/chat",
        json={"message": "Hello.", "mode": "translate", "translate": {"target": "tlh"}},
    )
    assert response.status_code == 422
    assert response.json()["errors"][0]["loc"][-1] == "target"
    assert client.http.get("/api/v1/chat/sessions").json()["items"] == []


def test_TRANS_1_1_better_takes_any_nllb_language(
    client: Client, stamped_nllb: Path, queued: list[job_service.Enqueue]
) -> None:
    """Addendum B1: an Arabic text into Marathi; the source found from the Arabic script."""
    del stamped_nllb, client, queued
    with Session(get_engine()) as session, session.begin():
        job, _, config = job_service.create_translate_job(session, "أين المحطة؟", target="mr")
        job_id = job.id
    with Session(get_engine()) as session:
        stage = session.query(JobStage).filter_by(job_id=job_id).one()
        assert stage.config["source"] == "ar" and stage.config["target"] == "mr"
        assert stage.config["detected"] is True
    assert config.target == "mr"
    with (
        Session(get_engine()) as session,
        session.begin(),
        pytest.raises(ValidationFailed, match="does not know the language 'tlh'"),
    ):
        job_service.create_translate_job(session, "Hello.", target="tlh")


def test_TRANS_1_1_the_languages_each_engine_offers(client: Client) -> None:
    """SCREENS.md v10's menus: Better's 202, A to Z; Fast's ten directions with their scores."""
    found = client.http.get("/api/v1/translate/languages").json()
    languages = found["languages"]
    assert len(languages) == 202
    names = [lang["name"] for lang in languages]
    assert names == sorted(names)
    by_code = {lang["code"]: lang for lang in languages}
    assert by_code["hi"]["measured"] and not by_code["mr"]["measured"]
    assert by_code["ar"]["rtl"] and not by_code["ta"]["rtl"]
    assert by_code["mr"]["nllb"] == "mar_Deva" and by_code["mr"]["script"] == "Deva"
    fast = {(d["source"], d["target"]): d for d in found["fast"]}
    assert len(fast) == 10 and fast[("en", "ml")]["score"] == "Tatoeba BLEU 13.1"
    assert (
        found["script_defaults"]["Latn"] == "en" and found["script_names"]["Deva"] == "Devanagari"
    )


@pytest.mark.usefixtures("no_nllb")
def test_TRANS_1_1_better_without_nllb_is_refused_and_stored(client: Client) -> None:
    events = client.ask("नमस्ते।", translate={"target": "kn", "engine": "better"})
    assert _names(events) == ["session", "error"]
    assert events[1][1]["code"] == "model_not_pulled"
    assert "NLLB-200 is not downloaded" in events[1][1]["detail"]
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["request"]["status"] == "failed", "as Generate's"


def test_TRANS_1_1_better_while_another_gpu_job_waits_is_gpu_busy(
    client: Client, stamped_nllb: Path, queued: list[job_service.Enqueue]
) -> None:
    del stamped_nllb
    with Session(get_engine()) as session, session.begin():
        first, _, _ = job_service.create_translate_job(session, "Hello.", target="hi")
        first_id = first.id
    events = client.ask("नमस्ते।", translate={"target": "kn", "engine": "better"})
    assert _names(events) == ["session", "error"]
    assert events[1][1]["code"] == "gpu_busy" and first_id in events[1][1]["detail"]
    assert queued == [], "nothing queued behind the first"


def test_TRANS_1_1_better_makes_a_queued_translate_job(
    client: Client, stamped_nllb: Path, queued: list[job_service.Enqueue]
) -> None:
    """The job is made and queued; with no worker the stream would wait, so the job is
    checked straight from the service the endpoint calls."""
    del stamped_nllb
    with Session(get_engine()) as session, session.begin():
        job, _, config = job_service.create_translate_job(
            session, "नमस्ते। आप कैसे हैं?", target="kn", session_id="cs_00000000abcd"
        )
        job_id = job.id
    with Session(get_engine()) as session:
        row = session.get(Job, job_id)
        stage = session.query(JobStage).filter_by(job_id=job_id).one()
        assert row is not None and row.kind == "translate"
        assert (stage.name, stage.queue) == ("translate", "gpu")
        assert stage.config["source"] == "hi" and stage.config["detected"] is True
        assert stage.config["model"] == NLLB and stage.config["session_id"] == "cs_00000000abcd"
    assert config.target == "kn"
    del queued


@pytest.mark.torch
def test_TRANS_1_1_better_streams_progress_then_the_translation(runner: Runner) -> None:
    """Addendum A9's cell: Hindi→Kannada through *Better*, on the card."""
    pytest.importorskip("torch")
    pulled = Path("/data/models") / NLLB / get_model(NLLB).revision
    if not (pulled / STAMP).is_file():
        pytest.skip("NLLB-200 is not pulled")
    folder = _nllb_folder()
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(pulled, target_is_directory=True)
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
        events = client.ask("नमस्ते। आज मौसम अच्छा है।", translate={"target": "kn", "engine": "better"})
    finally:
        stop.set()
        collector.join(10)
        folder.unlink()
    names = _names(events)
    assert names[:2] == ["session", "meta"] and names[-2:] == ["answer", "done"], events
    assert "progress" in names
    meta = events[1][1]
    assert (meta["engine"], meta["model"], meta["source"]) == ("better", NLLB, "hi")
    assert meta["detected"] is True and meta["display"] == "NLLB-200 distilled 600M"
    answer = dict(events)["answer"]
    assert answer["sentences"] == 2 and len(answer["pairs"]) == 2
    assert any("ಀ" <= c <= "೿" for c in answer["text"]), answer["text"]
    assert answer["licence"] == "CC-BY-NC-4.0" and answer["stopped"] is False
    assert answer["detected"] is True, "found from the script, though api names the source"
    stored = client.stored(events[0][1]["session_id"])["messages"][1]
    assert stored["content"] == answer["text"]
    record = stored["request"]
    assert (record["status"], record["route"], record["model"]) == ("ok", "translator", NLLB)
    assert record["cold_start"] is True and record["load_ms"] > 0
    job = runner.job(meta["job_id"])
    assert job["state"] == "completed"
    data = get_settings().data_dir
    assert not (data / "translated" / f"{meta['job_id']}.json").exists(), "removed once read"


# ------------------------------------------------- Auto's translator route (ADR-0025 Addendum A)


def _route(runner_up: str = "rag") -> dict[str, Any]:
    return {
        "event": "route",
        "route": "translator",
        "by": "classifier",
        "score": 0.71,
        "runner_up": runner_up,
        "runner_up_score": 0.42,
        "choose_ms": 3.0,
    }


@pytest.mark.usefixtures("no_nllb")
def test_TRANS_1_1_auto_hands_hindi_to_kannada_to_better(client: Client) -> None:
    """Addendum A6: the route hands off; ``api`` makes the NLLB job (refused here, as NLLB is
    not pulled, so no worker is needed)."""
    Scripted.script = [
        _route(),
        {
            "event": "handoff",
            "to": "translate",
            "text": "आप कैसे हैं?",
            "source": "hi",
            "target": "kn",
            "how": "Hindi → Kannada, found from the script; into Kannada, as you asked",
        },
    ]
    events = client.ask("Translate: आप कैसे हैं? into Kannada", mode="auto")
    assert _names(events) == ["session", "route", "handoff", "error"]
    assert events[-1][1]["code"] == "model_not_pulled"
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["mode"] == "auto" and answer["details"]["handoff"]["to"] == "translate"


def test_TRANS_1_1_auto_hand_off_while_the_gpu_is_busy(client: Client, stamped_nllb: Path) -> None:
    del stamped_nllb
    with Session(get_engine()) as session, session.begin():
        first, _, _ = job_service.create_translate_job(session, "Hello.", target="hi")
        first_id = first.id
    Scripted.script = [
        _route(),
        {"event": "handoff", "to": "translate", "text": "नमस्ते", "source": "hi", "target": "kn"},
    ]
    events = client.ask("नमस्ते in Kannada", mode="auto")
    assert events[-1][0] == "error" and first_id in events[-1][1]["detail"]
    assert events[-1][1]["code"] == "gpu_busy"


def test_TRANS_1_1_auto_asks_back_and_stores_it(client: Client) -> None:
    question = "What should I translate, and into which language?"
    Scripted.script = [
        _route(),
        {"event": "asked", "question": question, "text": None, "target": None},
        {"event": "token", "text": question},
        {"event": "done", "load_ms": None, "total_ms": 4.0},
    ]
    events = client.ask("Can you translate something?", mode="auto")
    assert _names(events) == ["session", "route", "asked", "token", "done"]
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["content"] == question and answer["details"]["asked"]["text"] is None
    assert answer["request"]["status"] == "ok"


def test_TRANS_1_1_translator_and_llm_offer_each_other(client: Client) -> None:
    """Addendum A rule 5, as ADR-0026 rule 30 for images."""
    Scripted.script = [_route(runner_up="llm"), *FAST]
    events = client.ask("Translate 'hello' into Hindi please", mode="auto")
    assert _names(events)[:3] == ["session", "route", "alternative"]
    assert events[2][1] == {"mode": "llm"}
    answer = client.stored(events[0][1]["session_id"])["messages"][1]
    assert answer["details"]["alternative"] == {"mode": "llm"}
    assert answer["content"] == "एक डिब्बा।"


# ------------------------------------------------------------ manual Caption (ADR-0028 rule 34)


def _png() -> str:
    import base64
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (320, 240), "teal").save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def test_TRANS_1_1_caption_needs_an_image(client: Client) -> None:
    response = client.http.post("/api/v1/chat", json={"mode": "caption", "message": "Caption"})
    assert response.status_code == 422
    assert response.json()["errors"][0]["loc"] == ["body", "image_b64"]
    llm = client.http.post(
        "/api/v1/chat", json={"mode": "llm", "message": "Hi", "image_b64": _png()}
    )
    assert llm.status_code == 422 and llm.json()["errors"][0]["loc"] == ["body", "image_b64"]


def test_TRANS_1_1_caption_sends_the_image_alone_and_stores_the_thumbnail(client: Client) -> None:
    Scripted.script = [
        {
            "event": "meta",
            "route": "captioner",
            "model": "florence-2-base",
            "revision": "5" * 40,
            "display": "Florence-2-base",
            "device": "gpu",
            "cold_start": False,
            "load_ms": None,
        },
        {"event": "token", "text": "A teal square."},
        {"event": "done", "ttft_ms": 900.0, "total_ms": 900.0},
    ]
    image = _png()
    response = client.http.post(
        "/api/v1/chat", json={"mode": "caption", "message": "my note", "image_b64": image}
    )
    assert response.status_code == 200
    assert Scripted.bodies[-1] == {"mode": "caption", "image_b64": image}, "the note is not sent"
    session_id = json.loads(response.text.split("data: ", 1)[1].split("\n", 1)[0])["session_id"]
    question, answer = client.stored(session_id)["messages"]
    assert question["mode"] == "caption" and question["details"]["image"]["width"] == 320
    assert answer["content"] == "A teal square."
    assert (answer["request"]["route"], answer["request"]["model"]) == (
        "captioner",
        "florence-2-base",
    )
