# pyright: basic
"""Phase-5 (M15, K11) acceptance on the running stack, through the API as the screens use it:

    docker compose --profile gpu up -d
    docker compose run --rm dev pytest -q -s -m acceptance
        tests/acceptance/test_M15_phase5_acceptance.py

The GPU must be free when it starts, and nobody should use chat meanwhile. About 30 minutes;
longer when the card gets hot and the report pauses.

- **UI-1.1.AC1:** the 4 model types answer in their manual mode and through *Auto*.
- **TRANS-1.1.AC1 (OC-24):** all ten *Fast* and all six *Better* directions translate, on
  pairs of the IITB and OPUS-100 test splits; Hindi→Kannada through *Auto* too.
- **LLM-3.2 / TRANS-1.1:** while a job holds the card, chat says ``gpu_busy`` and names it.
- **TRANS-1.2.AC1 (OC-25):** a LoRA on ``iitb50k`` beats the base's BLEU on IITB's test set,
  the 95 % interval above 0.
- **EVAL-1.4.AC1 (OC-26):** the stored report shows scratch and MarianMT on one split.
- **NFR-4:** the same text gives the same translation, and a second LoRA run with the first
  one's config and seed agrees with it (as OC-22: final validation losses within 2 %).
- **NFR-1:** the card stays under 5.5 GB; **NFR-2:** the WSL VM's RAM under 9 GB; both over
  every test here.

Each prints an ``ACCEPTANCE`` line of figures. The conversations it makes are deleted.
"""

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from PIL import Image, ImageDraw
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from stratal.db.engine import get_engine
from stratal.db.models import ResourceSample

pytestmark = pytest.mark.acceptance

API = os.environ.get("STRATAL_ACCEPTANCE_API", "http://api:8000/api/v1")
IITB = os.environ.get("STRATAL_ACCEPTANCE_PAIRS_SPLIT", "ds_9acf9ce02c78")
OPUS_KN = os.environ.get("STRATAL_ACCEPTANCE_KN_SPLIT", "ds_b2944365c8cd")
FIRST_RUN = os.environ.get("STRATAL_ACCEPTANCE_FIRST_LORA", "mv_35a72544e8d0")
EVAL_REPORT = int(os.environ.get("STRATAL_ACCEPTANCE_EVAL_REPORT", "39"))
SEED = 17  # FIRST_RUN's
LORA_RUN: dict[str, str] = {}
"""The training test's job, for the result test; or an earlier acceptance run's finished job,
named by STRATAL_ACCEPTANCE_LORA_JOB, to check its result without training again."""
if "STRATAL_ACCEPTANCE_LORA_JOB" in os.environ:
    LORA_RUN["job"] = os.environ["STRATAL_ACCEPTANCE_LORA_JOB"]
RAM_BUDGET_MB = 9 * 1024
VRAM_BUDGET_MB = 5.5 * 1024
SCRIPTS = {
    "en": (0x41, 0x7A),
    "hi": (0x900, 0x97F),
    "kn": (0xC80, 0xCFF),
    "ml": (0xD00, 0xD7F),
    "ta": (0xB80, 0xBFF),
    "te": (0xC00, 0xC7F),
}
SESSIONS: set[str] = set()
Json = dict[str, Any]


def _call(method: str, path: str, body: Json | None = None) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{API}{path}", data=data, method=method, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
            return json.loads(content) if content else None
    except urllib.error.HTTPError as exc:
        raise AssertionError(f"{method} {path}: {exc.code} {exc.read().decode()[:600]}") from None


def _chat(mode: str, message: str, **fields: Any) -> tuple[Json, float]:
    """One answer: its events by name (tokens joined under ``text``) and its seconds."""
    request = urllib.request.Request(
        f"{API}/chat",
        data=json.dumps({"mode": mode, "message": message, **fields}).encode(),
        method="POST",
        headers={"content-type": "application/json", "accept": "text/event-stream"},
    )
    got: Json = {"text": ""}
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=400) as response:
        name = ""
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if name == "token":
                    got["text"] += str(data.get("text", ""))
                else:
                    got[name] = data
                if name == "session":
                    SESSIONS.add(data["session_id"])
    if "answer" in got:
        got["text"] = got["answer"]["text"]
    return got, time.monotonic() - started


def _translate(text: str, source: str, target: str, engine: str) -> tuple[str, float]:
    settings = {"source": source, "target": target, "engine": engine}
    got, seconds = _chat("translate", text, translate=settings)
    assert "error" not in got and "done" in got, f"{source}→{target} {engine}: {got}"
    return got["text"], seconds


def _share(text: str, language: str) -> float:
    """The share of the text's letters written in the language's script."""
    low, high = SCRIPTS[language]
    letters = [c for c in text if c.isalpha()]
    return sum(low <= ord(c) <= high for c in letters) / max(1, len(letters))


def _sentences(version: str, side: str, n: int = 3) -> str:
    """``n`` whole sentences of a test split's source or target side, as one text."""
    rows = _call("GET", f"/versions/{version}/rows?split=test&status=accepted&limit=100")["items"]
    texts = [str(json.loads(r["record"])[side]).strip() for r in rows]
    whole = [t for t in texts if 5 <= len(t.split()) <= 15 and t[-1] in ".।?"]
    assert len(whole) >= n, f"{version} has only {len(whole)} whole sentences in its first rows"
    return " ".join(whole[:n])


def _picture() -> str:
    image = Image.new("RGB", (320, 240), (90, 150, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 160, 320, 240), fill=(60, 140, 60))
    draw.ellipse((120, 60, 200, 140), fill=(230, 60, 40))
    out = io.BytesIO()
    image.save(out, format="JPEG")
    return base64.b64encode(out.getvalue()).decode()


def _peaks(since: datetime, until: datetime) -> tuple[float, float]:
    """The highest RAM and VRAM sampled in the window, from which the first sample after it
    is not left out: the monitor samples every 10 s when no job runs, and an answer can be
    shorter. The model it loaded is still held then (60 s), so the sample shows it."""
    ram = card = None
    for _ in range(8):
        with Session(get_engine()) as session:
            last, ram, card = session.execute(
                select(
                    func.max(ResourceSample.ts),
                    func.max(ResourceSample.ram_used_mb),
                    func.max(ResourceSample.vram_used_mb),
                ).where(ResourceSample.ts >= since)
            ).one()
        if last is not None and last >= until:
            break
        time.sleep(3)
    assert ram is not None and card is not None, "no resource samples: is the monitor running?"
    return float(ram), float(card)


@pytest.fixture(autouse=True)
def budgets(request: pytest.FixtureRequest) -> Iterator[None]:
    """NFR-1 and NFR-2 over each test, from the monitor's samples."""
    since = datetime.now(UTC)
    yield
    ram, card = _peaks(since, datetime.now(UTC))
    minutes = (datetime.now(UTC) - since).total_seconds() / 60
    print(
        f"ACCEPTANCE NFR-1 NFR-2 {request.node.name}: vram_peak_mb={card:.0f} "
        f"ram_peak_mb={ram:.0f} minutes={minutes:.1f}",
        flush=True,
    )
    assert card < VRAM_BUDGET_MB, f"NFR-1: {card:.0f} MiB of VRAM"
    assert ram < RAM_BUDGET_MB, f"NFR-2: {ram:.0f} MiB of RAM"


@pytest.fixture(scope="module", autouse=True)
def tidy() -> Iterator[None]:
    yield
    if SESSIONS:
        _call("POST", "/chat/sessions/delete", {"ids": sorted(SESSIONS)})


CELLS: list[tuple[str, str, str, str, Json]] = [
    # model type, mode, the route it must take, message, the request's other fields
    ("LLM", "llm", "llm", "In one sentence, what is a hash function?", {}),
    ("LLM", "auto", "llm", "Explain in one sentence what a hash function is.", {}),
    ("image to text", "caption", "captioner", "Caption", {"image_b64": _picture()}),
    ("image to text", "auto", "captioner", "What is in this image?", {"image_b64": _picture()}),
    (
        "text to image",
        "generate",
        "image_gen",
        "a red bus in the snow",
        {"generate": {"images": 1, "steps": 15, "seed": 7}},
    ),
    (
        "text to image",
        "auto",
        "image_gen",
        "Draw a picture of a red bus in the snow",
        {"generate": {"images": 1, "steps": 15, "seed": 7}},
    ),
    (
        "translation",
        "translate",
        "translator",
        "Where is the station?",
        {"translate": {"target": "hi"}},
    ),
    ("translation", "auto", "translator", "Translate into Hindi: Where is the station?", {}),
]


@pytest.mark.parametrize(
    ("kind", "mode", "route", "message", "fields"), CELLS, ids=[f"{c[0]}-{c[1]}" for c in CELLS]
)
def test_UI_1_1_AC1_a_model_type_answers(
    kind: str, mode: str, route: str, message: str, fields: Json
) -> None:
    got, seconds = _chat(mode, message, **fields)
    assert "error" not in got and "done" in got, got
    if mode == "auto":
        assert got["route"]["route"] == route, got["route"]
    session_id = got["session"]["session_id"]
    record = _call("GET", f"/chat/sessions/{session_id}")["messages"][1]["request"]
    assert (record["status"], record["route"]) == ("ok", route)
    if route == "image_gen":
        assert len(got["generated"]["images"]) >= 1
        shown = f"{len(got['generated']['images'])} image"
    else:
        assert got["text"].strip()
        shown = got["text"].strip()[:80]
    if route == "translator":
        assert _share(got["text"], "hi") > 0.9
    print(f"ACCEPTANCE UI-1.1 {kind} {mode}: {record['model']} {seconds:.1f}s {shown!r}")


def test_TRANS_1_1_AC1_fast_translates_its_ten_directions_and_repeats_itself() -> None:
    english = _sentences(IITB, "source")
    texts = {"hi": _sentences(IITB, "target", n=1), "kn": _sentences(OPUS_KN, "target", n=1)}
    for language in ("hi", "kn", "ml", "ta", "te"):
        out, seconds = _translate(english, "en", language, "fast")
        again, _ = _translate(english, "en", language, "fast")
        assert _share(out, language) > 0.5, f"en→{language}: {out}"
        assert out == again, f"NFR-4: en→{language} differs from one time to the next"
        back, back_s = _translate(texts.get(language, out), language, "en", "fast")
        assert _share(back, "en") > 0.5, f"{language}→en: {back}"
        print(f"ACCEPTANCE TRANS-1.1 fast en→{language} {seconds:.1f}s, back {back_s:.1f}s")


def test_TRANS_1_1_AC1_better_translates_its_six_directions_and_repeats_itself() -> None:
    texts = {
        "en": _sentences(IITB, "source"),
        "hi": _sentences(IITB, "target", n=1),
        "kn": _sentences(OPUS_KN, "target", n=1),
    }
    first = ""
    for source, target in [(s, t) for s in texts for t in texts if s != t]:
        out, seconds = _translate(texts[source], source, target, "better")
        assert _share(out, target) > 0.5, f"{source}→{target}: {out}"
        first = out if (source, target) == ("hi", "kn") else first
        print(f"ACCEPTANCE TRANS-1.1 better {source}→{target} {seconds:.1f}s")
    again, _ = _translate(texts["hi"], "hi", "kn", "better")
    assert again == first, "NFR-4: Better's hi→kn differs from one time to the next"


def test_TRANS_1_1_auto_hands_hindi_to_kannada_to_better() -> None:
    got, seconds = _chat("auto", "Translate into Kannada: आज मौसम बहुत अच्छा है।")
    assert "error" not in got and "done" in got, got
    assert got["route"]["route"] == "translator" and got["handoff"]["to"] == "translate"
    assert got["meta"]["engine"] == "better" and _share(got["text"], "kn") > 0.9
    print(f"ACCEPTANCE TRANS-1.1 auto hi→kn {seconds:.1f}s {got['text']!r}")


def _wait(what: str, minutes: float, done: Any) -> Any:
    end = time.monotonic() + minutes * 60
    while time.monotonic() < end:
        value = done()
        if value:
            return value
        time.sleep(5)
    raise AssertionError(f"{what}: not in {minutes:.0f} minutes")


def test_TRANS_1_2_a_lora_trains_and_chat_is_gpu_busy_meanwhile() -> None:
    body = {"kind": "train", "dataset_version": IITB, "seq2seq": {"seed": SEED}}
    job_id = _call("POST", "/jobs", body)["id"]

    def training() -> bool:
        job = _call("GET", f"/jobs/{job_id}")
        assert job["state"] not in ("failed", "cancelled"), job
        return job["state"] == "running" and bool(job["stages"][0].get("step"))

    _wait(f"{job_id} training", 5, training)
    for mode, fields in (
        ("llm", {}),
        ("translate", {"translate": {"target": "hi"}}),
        ("translate", {"translate": {"target": "hi", "engine": "better"}}),
        ("generate", {"generate": {"images": 1}}),
    ):
        got, _ = _chat(mode, "Where is the station?", **fields)
        assert got.get("error", {}).get("code") == "gpu_busy", f"{mode} {fields}: {got}"
        assert job_id in json.dumps(got["error"]), f"{mode}: the job is not named"
    print(f"ACCEPTANCE gpu_busy: llm, translate fast and better, generate all name {job_id}")

    def finished() -> Json | None:
        job = _call("GET", f"/jobs/{job_id}")
        assert job["state"] not in ("failed", "cancelled"), job
        return job if job["state"] == "completed" else None

    _wait(job_id, 60, finished)
    LORA_RUN["job"] = job_id


def test_TRANS_1_2_AC1_the_lora_beats_its_base_and_repeats_the_first_run() -> None:
    assert "job" in LORA_RUN, "the training test did not finish"
    job_id = LORA_RUN["job"]
    job = _call("GET", f"/jobs/{job_id}")
    config = job["stages"][0]["config"]
    assert (job["state"], config["seed"], config["split_version_id"]) == ("completed", SEED, IITB)
    version_id = job["model_version_id"]

    def reported() -> Json | None:
        found = _call("GET", f"/model-versions/{version_id}/reports")["items"]
        return found[0] if found else None

    listed = _wait(f"{version_id}'s report", 60, reported)
    report = _call("GET", f"/reports/{listed['id']}")["report"]
    base, tuned = report["systems"][0], report["systems"][1]
    gain = tuned["bleu_vs_base"]
    assert base["kind"] == "base" and tuned["version_id"] == version_id
    assert gain["low"] > 0 and gain["verdict"] == "better", gain
    first = _call("GET", f"/model-versions/{FIRST_RUN}")
    second = _call("GET", f"/model-versions/{version_id}")
    losses = [float(v["metrics"]["val_loss"]) for v in (first, second)]
    print(
        f"ACCEPTANCE TRANS-1.2 {job_id} {version_id} report {listed['id']}: BLEU "
        f"{base['bleu']:.2f} → {tuned['bleu']:.2f} ({gain['low']:+.2f} to {gain['high']:+.2f}), "
        f"chrF {base['chrf']:.1f} → {tuned['chrf']:.1f}; NFR-4 val loss first {losses[0]:.4f}, "
        f"second {losses[1]:.4f}",
        flush=True,
    )
    assert abs(losses[1] - losses[0]) / losses[0] <= 0.02, f"NFR-4: {losses}"


def test_EVAL_1_4_AC1_the_report_shows_scratch_and_marianmt_on_one_split() -> None:
    stored = _call("GET", f"/reports/{EVAL_REPORT}")
    report = stored["report"]
    by_kind = {s["kind"]: s for s in report["systems"]}
    assert stored["kind"] == "translate_compare" and stored["version_id"] == IITB
    assert {"base", "scratch"} <= set(by_kind)
    assert all(by_kind[k]["bleu"] > 0 for k in ("base", "scratch"))
    print(
        f"ACCEPTANCE EVAL-1.4 report {EVAL_REPORT}: {report['pairs']} pairs, BLEU "
        + ", ".join(f"{k} {s['bleu']:.2f}" for k, s in by_kind.items())
    )
