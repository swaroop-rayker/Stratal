# pyright: basic
"""Phase-4 (M14) acceptance on the running stack, through the API as the screens use it: an
image generated twice from one request (IMG-1.1, NFR-4 as OC-22), a LoRA on coco10k with its
before/after report and grid (IMG-1.2, IMG-1.3), two identical LoRA runs on coco1k agreeing
(NFR-4 as OC-22), and NFR-1 and NFR-2 measured over each.

    docker compose --profile gpu up -d
    docker compose run --rm dev pytest -q -s -m acceptance
        tests/acceptance/test_M14_img_acceptance.py

The GPU must be free when it starts. About three hours: coco10k's encode and one epoch (about
1h 30m), its report (about 20 min), two coco1k runs and their reports (about 1 h).

- **IMG-1.1 / OC-22:** the same request (prompt, seed, settings, no adapter) gives the same PNG.
- **IMG-1.2.AC1:** a LoRA trains on coco10k's split locally, registers an adapter on the pulled
  SD 1.5 under 100 MB, with fp16, gradient checkpointing and 8-bit AdamW in its events.
- **IMG-1.3.AC1:** its before/after report is generated, with its grid.
- **NFR-4 / OC-22:** two runs with the same split, config and seed: final validation losses
  within 2 %, CLIP-score means within 0.005, and the second encode a cache hit.
- **NFR-1:** the card stays under 5.5 GB; **NFR-2:** the WSL VM's RAM under 9 GB.

Each prints an ``ACCEPTANCE`` line of figures for the README.
"""

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from stratal.db.engine import get_engine
from stratal.db.models import ResourceSample

pytestmark = pytest.mark.acceptance

API = os.environ.get("STRATAL_ACCEPTANCE_API", "http://api:8000/api/v1")
COCO10K = os.environ.get("STRATAL_ACCEPTANCE_LORA_SPLIT", "ds_a865c2c019b7")
COCO1K = os.environ.get("STRATAL_ACCEPTANCE_REPRO_SPLIT", "ds_5eb29915668d")
RAM_BUDGET_MB = 9 * 1024
VRAM_BUDGET_MB = 5.5 * 1024
SEED = 20261208


def _call(method: str, path: str, body: dict[str, Any] | None = None, raw: bool = False) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{API}{path}", data=data, method=method, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
            return content if raw else json.loads(content)
    except urllib.error.HTTPError as exc:
        raise AssertionError(f"{method} {path}: {exc.code} {exc.read().decode()[:600]}") from None


def _wait(job_id: str, hours: float) -> dict[str, Any]:
    deadline = time.monotonic() + hours * 3600
    while time.monotonic() < deadline:
        job = _call("GET", f"/jobs/{job_id}")
        if job["state"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(20)
    raise AssertionError(f"{job_id} did not finish in {hours} h")


def _report(version_id: str, hours: float = 1.0) -> dict[str, Any]:
    """The adapter's before/after report, queued after its run: wait for it to be built."""
    deadline = time.monotonic() + hours * 3600
    while time.monotonic() < deadline:
        listed = _call("GET", f"/model-versions/{version_id}/reports")
        built = [r for r in listed["items"] if r["kind"] == "img_compare"]
        if built and listed.get("building") is None:
            return built[0]
        if listed.get("building"):
            job = _call("GET", f"/jobs/{listed['building']['id']}")
            assert job["state"] != "failed", job.get("error")
        time.sleep(30)
    raise AssertionError(f"no report for {version_id} in {hours} h")


def _peaks(since: datetime, until: datetime) -> tuple[float, float]:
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
    assert ram is not None and card is not None, "no resource samples: is the monitor running?"
    return float(ram), float(card)


def _budgets(name: str, since: datetime) -> str:
    ram, card = _peaks(since, datetime.now(UTC))
    assert card < VRAM_BUDGET_MB, f"NFR-1: {name} reached {card:.0f} MiB of VRAM"
    assert ram < RAM_BUDGET_MB, f"NFR-2: {name} reached {ram:.0f} MiB of RAM"
    return f"vram_peak_mb={card:.0f} ram_peak_mb={ram:.0f}"


def _lora(split: str, **extra: Any) -> dict[str, Any]:
    body = {"kind": "train", "dataset_version": split, "lora": {"seed": SEED, **extra}}
    started = _call("POST", "/jobs", body)
    return _wait(started["id"], hours=3)


def _messages(job_id: str) -> str:
    events = _call("GET", f"/jobs/{job_id}/events?limit=500")["items"]
    return " ".join(str(e["message"]) for e in events)


def _seconds(job: dict[str, Any]) -> float:
    start = datetime.fromisoformat(job["started_at"])
    end = datetime.fromisoformat(job["finished_at"])
    return (end - start).total_seconds()


def test_IMG_1_1_the_same_request_gives_the_same_image() -> None:
    since = datetime.now(UTC)
    request = {"prompt": "a red double-decker bus on a city street", "seed": SEED, "images": 1}
    digests, peaks = [], []
    for _ in range(2):
        made = _call("POST", "/generations", request)
        job = _wait(made["job"]["id"], hours=0.5)
        assert job["state"] == "completed", job.get("error")
        generation = _call("GET", f"/generations/{made['generation']['id']}")
        png = _call("GET", f"/generations/{generation['id']}/images/0", raw=True)
        digests.append(hashlib.sha256(png).hexdigest())
        peaks.append(generation["peak_vram_reserved_mb"])
    assert digests[0] == digests[1], "OC-22: one request, one image"
    print(
        f"ACCEPTANCE IMG-1.1 same_image=yes sha256={digests[0][:12]} "
        f"reserved_peak_mb={max(peaks):.0f} {_budgets('generation', since)}"
    )


def test_IMG_1_2_and_IMG_1_3_a_lora_on_coco10k_and_its_report() -> None:
    since = datetime.now(UTC)
    job = _lora(COCO10K)
    assert job["state"] == "completed", job.get("error")
    stages = {s["name"]: s for s in job["stages"]}
    lora = stages["lora"]["metrics"] or {}
    version_id = str(lora["model_version_id"])
    version = _call("GET", f"/model-versions/{version_id}")
    assert version["weights_kind"] == "adapter" and version["base_model"].startswith("sd-1.5@")
    assert version["weights_bytes"] < 100 * 2**20, "REG-1.3: an adapter, not a copy"
    text = _messages(job["id"])
    assert "Gradient checkpointing on · fp16 · 8-bit AdamW" in text
    training = _budgets("the coco10k LoRA", since)
    report_since = datetime.now(UTC)
    report = _report(version_id, hours=1.5)
    body = report["report"]
    assert body["to_prompt"]["pairs"] >= 2 and body["grid"]
    grid = _call("GET", f"/reports/{report['id']}/grid.jpg", raw=True)
    assert grid[:2] == b"\xff\xd8", "the grid is a JPEG"
    print(
        f"ACCEPTANCE IMG-1.2 job={job['id']} version={version_id} "
        f"steps={lora.get('steps')} encode_s={_seconds_of(stages['encode']):.0f} "
        f"train_s={_seconds_of(stages['lora']):.0f} adapter_bytes={version['weights_bytes']} "
        f"val_loss={lora.get('val_loss')} base_val_loss={lora.get('base_val_loss')} {training}"
    )
    print(
        f"ACCEPTANCE IMG-1.3 report={report['id']} pairs={body['to_prompt']['pairs']} "
        f"to_prompt={body['to_prompt']['mean_difference']:+.4f} "
        f"[{body['to_prompt']['ci_low']:+.4f}, {body['to_prompt']['ci_high']:+.4f}] "
        f"to_photo={(body.get('to_photo') or {}).get('mean_difference', float('nan')):+.4f} "
        f"seconds={body['seconds']} {_budgets('the coco10k report', report_since)}"
    )


def _seconds_of(stage: dict[str, Any]) -> float:
    return _seconds(stage) if stage.get("started_at") and stage.get("finished_at") else float("nan")


def test_NFR_4_two_identical_lora_runs_agree() -> None:
    """OC-22 on coco1k: the same split, config and seed twice."""
    since = datetime.now(UTC)
    runs = []
    for _ in range(2):
        job = _lora(COCO1K)
        assert job["state"] == "completed", job.get("error")
        encode = next(s for s in job["stages"] if s["name"] == "encode")
        lora = next(s for s in job["stages"] if s["name"] == "lora")["metrics"] or {}
        report = _report(str(lora["model_version_id"]), hours=1.0)
        runs.append((job, encode, lora, report["report"]))
    (_, _, a, ra), (_, encode_b, b, rb) = runs
    assert encode_b["cache_hit"] is True, "OC-22: the same encode cache key"
    loss_gap = abs(a["val_loss"] - b["val_loss"]) / a["val_loss"]
    clip_gap = abs(ra["to_prompt"]["lora_mean"] - rb["to_prompt"]["lora_mean"])
    assert loss_gap <= 0.02, f"OC-22: validation losses {a['val_loss']} and {b['val_loss']}"
    assert clip_gap <= 0.005, f"OC-22: CLIP means differ by {clip_gap:.4f}"
    print(
        f"ACCEPTANCE NFR-4 val_loss={a['val_loss']}/{b['val_loss']} gap={loss_gap:.4%} "
        f"clip_lora_mean={ra['to_prompt']['lora_mean']:.4f}/{rb['to_prompt']['lora_mean']:.4f} "
        f"gap={clip_gap:.5f} cache_hit=yes {_budgets('two coco1k runs', since)}"
    )
