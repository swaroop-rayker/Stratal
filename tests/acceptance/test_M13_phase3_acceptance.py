# pyright: basic
"""Phase-3 (M13) acceptance on the running stack: the router's test set routed through the API
(LLM-3.1.AC1), and NFR-1 and NFR-2 measured while the LLM refines captions and while chat runs.
Together with ``test_M12_llm_acceptance.py`` (NFR-6, LLM-2.1's citations), this is phase 3's
done-definition (MILESTONES, M13).

    docker compose --profile gpu up -d
    docker compose run --rm dev pytest -q -s -m acceptance
        tests/acceptance/test_M13_phase3_acceptance.py tests/acceptance/test_M12_llm_acceptance.py

The GPU must be free when it starts. Through the API, as SCR-12 does: each test request is sent
in *Auto* (with a small picture when the request has one), read until its ``route`` event, and
closed; its conversation is deleted afterwards. The refinement runs on coco1k's filter version
(``STRATAL_ACCEPTANCE_FILTER``) with ``max_tokens`` 190, so nothing comes from the cache.

- **LLM-3.1.AC1:** at least 45 of the 50 requests of SPEC's routes go to their route, and every
  one of the 70 goes where the one recorded run sent it (the router is frozen).
- **NFR-1:** the card's VRAM stays under 5.5 GB while refining and while chat runs.
- **NFR-2:** the WSL VM's RAM stays under 9 GB over the same windows.

Each prints an ``ACCEPTANCE`` line of figures for the README.
"""

import base64
import io
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from stratal.db.engine import get_engine
from stratal.db.models import ResourceSample
from stratal.eval.routing import SPEC_ROUTES, read_requests, routing_report

pytestmark = pytest.mark.acceptance

API = os.environ.get("STRATAL_ACCEPTANCE_API", "http://api:8000/api/v1")
FILTER = os.environ.get("STRATAL_ACCEPTANCE_FILTER", "ds_893b69f5905b")
RAM_BUDGET_MB = 9 * 1024
VRAM_BUDGET_MB = 5.5 * 1024
WINDOWS: dict[str, tuple[datetime, datetime]] = {}


def _call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{API}{path}", data=data, method=method, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise AssertionError(f"{method} {path}: {exc.code} {exc.read().decode()[:600]}") from None


def _picture() -> str:
    image = Image.new("RGB", (96, 64), (180, 120, 60))
    out = io.BytesIO()
    image.save(out, format="JPEG")
    return base64.b64encode(out.getvalue()).decode()


def _route(text: str, image: bool) -> tuple[dict[str, Any], str | None]:
    """The ``route`` event of one *Auto* request, and its conversation's ID."""
    body: dict[str, Any] = {"mode": "auto", "message": text}
    if image:
        body["image_b64"] = _picture()
    request = urllib.request.Request(
        f"{API}/chat",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"content-type": "application/json", "accept": "text/event-stream"},
    )
    session: str | None = None
    with urllib.request.urlopen(request, timeout=180) as response:
        name = ""
        for raw in response:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if name == "session":
                    session = data["session_id"]
                elif name == "route":
                    return data, session  # closing the stream stops the answer
                elif name == "error":
                    raise AssertionError(f"{text!r}: {data}")
    raise AssertionError(f"{text!r}: no route event")


def _peaks(since: datetime, until: datetime) -> tuple[float | None, float | None]:
    with Session(get_engine()) as session:
        ram = session.scalar(
            select(func.max(ResourceSample.ram_used_mb)).where(
                ResourceSample.ts >= since, ResourceSample.ts <= until
            )
        )
        card = session.scalar(
            select(func.max(ResourceSample.vram_used_mb)).where(
                ResourceSample.ts >= since, ResourceSample.ts <= until
            )
        )
    return ram, card


def _here(name: str) -> Path:
    return Path(str(resources.files("stratal.eval").joinpath(f"router/{name}")))


def test_LLM_3_1_AC1_the_test_set_routed_live() -> None:
    requests, _ = read_requests(_here("requests-test-v1.jsonl"))
    recorded = json.loads(_here("requests-test-v1-result.json").read_text(encoding="utf-8"))
    expected_got = {row["id"]: row["got"] for row in recorded["rows"]}
    started = datetime.now(UTC)
    got: dict[str, str] = {}
    choose_ms: list[float] = []
    sessions: list[str] = []
    try:
        for r in requests:
            event, session = _route(r.text, r.image)
            got[r.id] = event["route"]
            if event["by"] == "classifier":
                choose_ms.append(float(event["choose_ms"]))
            if session:
                sessions.append(session)
            time.sleep(0.5)
    finally:
        if sessions:
            _call("POST", "/chat/sessions/delete", {"ids": sessions})
    WINDOWS["chat"] = (started, datetime.now(UTC))
    spec = [r for r in requests if r.route in SPEC_ROUTES]
    report = routing_report([r.route for r in spec], [got[r.id] for r in spec])
    changed = {k: (expected_got[k], v) for k, v in got.items() if expected_got[k] != v}
    print(
        f"ACCEPTANCE LLM-3.1: {report.correct}/{report.total} of SPEC's routes "
        f"(95 % {report.accuracy.low:.1%} to {report.accuracy.high:.1%}); "
        f"images {sum(got[r.id] == 'images' for r in requests if r.route == 'images')}/10, "
        f"assistant {sum(got[r.id] == 'assistant' for r in requests if r.route == 'assistant')}"
        f"/10; choosing median {statistics.median(choose_ms):.0f} ms, max {max(choose_ms):.0f} ms; "
        f"{len(sessions)} conversations deleted; changed from the recorded run: {changed}",
        flush=True,
    )
    assert report.correct >= 45
    assert not changed, "the live service routes differently from the frozen router's run"


def test_NFR_1_NFR_2_while_the_llm_refines_captions() -> None:
    job = _call(
        "POST",
        "/jobs",
        {
            "kind": "pipeline",
            "from_version": FILTER,
            "dataset_type": "image_caption",
            "stages": {"refine": {"max_tokens": 190}},
            "until_stage": "refine",
        },
    )
    deadline = time.monotonic() + 40 * 60
    while time.monotonic() < deadline:
        job = _call("GET", f"/jobs/{job['id']}")
        if job["state"] in ("completed", "failed", "cancelled"):
            break
        stage = job["stages"][0]
        print(f"{job['id']} {job['state']} {stage.get('step')}/{stage.get('total')}", flush=True)
        time.sleep(15)
    assert job["state"] == "completed", job.get("error")
    since = datetime.fromisoformat(job["started_at"])
    until = datetime.fromisoformat(job["finished_at"])
    WINDOWS["refine"] = (since, until)
    metrics = job["stages"][0]["metrics"] or {}
    ram, card = _peaks(since, until)
    print(
        f"ACCEPTANCE NFR refine: {job['id']} {metrics.get('captions')} captions, "
        f"{metrics.get('captions_failed')} failed, {metrics.get('refine_cache_hits')} from cache, "
        f"{metrics.get('captions_per_s')} /s, {(until - since).total_seconds() / 60:.1f} min; "
        f"card VRAM peak {card} MB; "
        f"VM RAM peak {ram} MB",
        flush=True,
    )
    assert metrics.get("refine_cache_hits") == 0, "the run must refine, not read the cache"
    assert card is not None and card < VRAM_BUDGET_MB, f"NFR-1: {card} MB"
    assert ram is not None and ram < RAM_BUDGET_MB, f"NFR-2: {ram} MB"


def test_NFR_1_NFR_2_while_chat_runs() -> None:
    if "chat" not in WINDOWS:
        pytest.skip("runs after test_LLM_3_1_AC1_the_test_set_routed_live")
    ram, card = _peaks(*WINDOWS["chat"])
    print(f"ACCEPTANCE NFR chat: card VRAM peak {card} MB; VM RAM peak {ram} MB", flush=True)
    assert card is not None and card < VRAM_BUDGET_MB, f"NFR-1: {card} MB"
    assert ram is not None and ram < RAM_BUDGET_MB, f"NFR-2: {ram} MB"
