# pyright: basic
"""NFR-2 at scale on the live stack: every path that reads a table, on 2,000,000 rows.

E-024 to E-026 and job_0142 each found one path that loaded a whole table, one at a time,
because every test used a few hundred rows. This test drives a synthetic table shaped like
the household power data (``date`` and ``time`` one-hot, about 2,880 inputs; six numbers; a
numeric target with missing values) through every screen endpoint and job kind that reads
a table, and fails if any job dies or is killed, if the api stops answering, or if a job's
memory passes its container's limit.

    docker compose --profile gpu up -d
    docker compose run --rm dev pytest -q -s -m acceptance tests/acceptance/test_NFR_2_scale.py

The table is written once to ``sources/scale-2m/`` (about 140 MB, ignored by git) and
ingested as the dataset ``scale-2m``; later runs reuse both (the pipeline is a cache hit).
It needs the GPU free for the network's epoch. Each test prints an ``ACCEPTANCE`` line.
"""

import csv
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from stratal.db.engine import get_engine
from stratal.db.models import DatasetVersion, ProcessSample

pytestmark = pytest.mark.acceptance

API = os.environ.get("STRATAL_ACCEPTANCE_API", "http://api:8000/api/v1")
ROWS = 2_000_000
SLUG = "scale-2m"
SOURCE = Path("/app/sources") / SLUG  # the repository's sources/, seen by services as /sources
TABLE = "table.csv"
GENERATOR = "1"  # bump to rewrite the table
LIMIT_MB = {"worker-cpu": 1900, "worker-gpu": 2750}  # compose.yaml's mem_limit
HEADROOM = 0.9
"""A job above 90 % of its container's limit fails: the next, slightly larger table dies."""


def _call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{API}{path}", data=data, method=method, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise AssertionError(f"{method} {path}: {exc.code} {exc.read().decode()[:600]}") from None
    except (urllib.error.URLError, ConnectionError) as exc:  # the api died mid-request
        raise AssertionError(f"{method} {path}: the api did not answer ({exc})") from None


def _wait(job_id: str, *, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = _call("GET", f"/jobs/{job_id}")
        if job["state"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(5)
    raise TimeoutError(f"{job_id} did not finish in {timeout_s} s")


def _peak_rss_mb(job_id: str) -> float:
    with Session(get_engine()) as session:
        peak = session.scalar(
            select(func.max(ProcessSample.rss_mb)).where(ProcessSample.job_id == job_id)
        )
    return float(peak or 0.0)


def _assert_ran_within(job: dict[str, Any], worker: str, *, headroom: bool = True) -> float:
    """The job completed, and its peak RSS stayed under its container's limit, with
    ``HEADROOM`` to spare unless ``headroom`` is false."""
    error = job.get("error") or {}
    assert job["state"] == "completed", f"{job['id']} {job['state']}: {error}"
    peak = _peak_rss_mb(job["id"])
    assert peak < LIMIT_MB[worker], f"{job['id']} peaked at {peak:.0f} MiB in {worker}"
    if headroom:
        _assert_headroom(peak, worker, job["id"])
    return peak


def _assert_headroom(peak: float, worker: str, what: str) -> None:
    allowed = LIMIT_MB[worker] * HEADROOM
    assert peak <= allowed, (
        f"{what} peaked at {peak:.0f} MiB of {worker}'s {LIMIT_MB[worker]}: more than "
        f"{HEADROOM:.0%} ({allowed:.0f} MiB)"
    )


def _tabular_mlp() -> dict[str, Any]:
    listed: Any = _call("GET", "/model-templates?dataset_type=tabular")
    templates: list[dict[str, Any]] = list(listed)
    [spec] = [t["spec"] for t in templates if t["name"] == "Tabular MLP"]
    return spec


def _write_table() -> None:
    """A table shaped like the household power data, deterministic, written once."""
    marker = SOURCE.parent / f"{SLUG}.generator"  # beside the folder: ingest reads every file in it
    if marker.is_file() and marker.read_text() == GENERATOR and (SOURCE / TABLE).is_file():
        return
    SOURCE.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    part = SOURCE / f"{TABLE}.part"
    with part.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["date", "time", "a", "b", "c", "d", "e", "f", "voltage"])
        for i in range(ROWS):
            minute = i % 1440
            day = i // 1440
            a, b = rng.uniform(0, 8), rng.uniform(0, 0.5)
            numbers = [a, b, rng.uniform(0, 40), rng.uniform(0, 80), rng.uniform(0, 30), a * 4]
            voltage = "" if rng.random() < 0.012 else f"{238 + a - 2 * b + rng.gauss(0, 1):.3f}"
            out.writerow(
                [
                    f"{1 + day % 28}/{1 + day // 28 % 12}/{2006 + day // 336}",
                    f"{minute // 60:02d}:{minute % 60:02d}:00",
                    *(f"{v:.3f}" for v in numbers),
                    voltage,
                ]
            )
    os.replace(part, SOURCE / TABLE)
    marker.write_text(GENERATOR)


@pytest.fixture(scope="module")
def scale() -> dict[str, str]:
    """The table ingested, cleaned and split: the three versions' IDs."""
    _write_table()
    started = time.monotonic()
    job = _call(
        "POST",
        "/jobs",
        {
            "kind": "pipeline",
            "dataset": SLUG,
            "source": {"path": f"/sources/{SLUG}"},
            "dataset_type": "tabular",
            "stages": {"ingest": {"table": {"target": "voltage"}}},
        },
    )
    done = _wait(job["id"], timeout_s=3600)
    peak = _assert_ran_within(done, "worker-cpu", headroom=False)  # its own test below
    # This job's own versions: the dataset keeps every earlier run's too.
    split = _call("GET", f"/versions/{done['output_version_id']}")
    clean = _call("GET", f"/versions/{split['parent_version_id']}")
    raw = _call("GET", f"/versions/{clean['parent_version_id']}")
    assert (split["stage"], clean["stage"], raw["stage"]) == ("split", "clean_table", "ingest")
    # A rerun is a cache hit that computes nothing: the split's memory is that of the job
    # that made it.
    with Session(get_engine()) as session:
        made_by = session.scalar(
            select(DatasetVersion.created_by_job_id).where(
                DatasetVersion.version_id == split["version_id"]
            )
        )
    maker = str(made_by or job["id"])
    print(
        f"ACCEPTANCE NFR-2 scale pipeline {job['id']}: {split['row_count']:,} rows "
        f"in {time.monotonic() - started:.0f} s, peak RSS {peak:.0f} MiB"
    )
    return {
        "raw": raw["version_id"],
        "parent": clean["version_id"],
        "split": split["version_id"],
        "pipeline": maker,
        "pipeline_peak": f"{_peak_rss_mb(maker):.0f}",
    }


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-29: the split stage (DATA-4, the owner's) holds every row's group in "
    "memory and peaked at 1,884 MiB of worker-cpu's 1,900 on this table; the owner decides",
)
def test_NFR_2_the_pipeline_keeps_headroom_on_a_2m_row_table(scale: dict[str, str]) -> None:
    """Ingest, clean and split completed; this checks they had room to spare."""
    _assert_headroom(float(scale["pipeline_peak"]), "worker-cpu", scale["pipeline"])


def _timed(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[Any, float]:
    started = time.monotonic()
    return _call(method, path, body), time.monotonic() - started


def test_NFR_2_every_screen_endpoint_answers_on_a_2m_row_table(scale: dict[str, str]) -> None:
    """SCR-03's tabs (E-024, E-025), SCR-15's preview, the version diff (E-025), and the
    checks behind SCR-08 and SCR-09 (E-025, E-026): each answers, so the api survived."""
    split, raw, parent = scale["split"], scale["raw"], scale["parent"]
    mlp = _tabular_mlp()
    timings: dict[str, float] = {}
    calls: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("version", "GET", f"/versions/{split}", None),
        ("lineage", "GET", f"/versions/{split}/lineage", None),
        ("rows", "GET", f"/versions/{split}/rows?limit=50", None),
        (
            "rows filtered",
            "GET",
            f"/versions/{split}/rows?limit=50&status=accepted&split=test",
            None,
        ),
        ("rows searched", "GET", f"/versions/{split}/rows?limit=50&q=1999999", None),
        ("distributions", "GET", f"/versions/{split}/distributions", None),
        ("columns", "GET", f"/versions/{split}/columns", None),
        ("diff", "GET", f"/versions/{split}/diff?with={parent}", None),
        ("transform preview", "POST", f"/versions/{raw}/transform/preview", {"operations": []}),
        (
            "spec check",
            "POST",
            "/model-specs/validate",
            {"graph": mlp, "dataset_version": split},
        ),
    ]
    for name, method, path, body in calls:
        result, seconds = _timed(method, path, body)
        timings[name] = seconds
        if name == "distributions":
            assert result["row_count"] == ROWS
        if name == "spec check":
            assert result["dataset"]["input"]["dims"][0] > 2800, "date and time one-hot"
        if name == "diff":
            assert result["same"] + result["added"] + result["changed"] > 0
    # A classifier on a regression table is refused after the same table check a run gets.
    try:
        _call(
            "POST",
            "/jobs",
            {
                "kind": "train",
                "dataset_version": split,
                "classical": {"model": {"kind": "sklearn", "estimator": "logistic_regression"}},
            },
        )
        raise AssertionError("a classifier on a regression table was accepted")
    except AssertionError as exc:
        assert "422" in str(exc), exc
    print(
        "ACCEPTANCE NFR-2 scale endpoints: "
        + ", ".join(f"{name} {seconds:.1f} s" for name, seconds in timings.items())
    )


def test_NFR_2_a_network_trains_on_a_2m_row_table_and_fine_tune_checks(
    scale: dict[str, str],
) -> None:
    """M12b on the live stack, then the fine-tune check (E-026) against the trained version."""
    mlp = _tabular_mlp()
    config = {
        "model": {"name": "graph", "graph": mlp},
        "epochs": 1,
        "batch_size": 256,
        "device": "gpu",
    }
    job = _call(
        "POST", "/jobs", {"kind": "train", "dataset_version": scale["split"], "config": config}
    )
    done = _wait(job["id"], timeout_s=3600)
    peak = _assert_ran_within(done, "worker-gpu")
    version = done["model_version_id"]
    check, seconds = _timed(
        "POST",
        "/jobs/validate",
        {
            "kind": "train",
            "dataset_version": scale["split"],
            "config": {**config, "init_from": version},
        },
    )
    assert all(c["ok"] for c in check["checks"]), check["checks"]
    print(
        f"ACCEPTANCE NFR-2 scale network {job['id']}: peak RSS {peak:.0f} MiB of "
        f"{LIMIT_MB['worker-gpu']}, {done['stages'][0]['metrics'].get('peak_rss_mb')} by the "
        f"stage; fine-tune check {seconds:.1f} s"
    )


def test_NFR_2_gradient_boosting_trains_on_a_2m_row_table(scale: dict[str, str]) -> None:
    """ADR-0019 rule 37: too wide for one-hot, so boosting switches to native categories by
    itself, trains, and registers (its model's types are trusted by skops, NFR-8)."""
    job = _call(
        "POST",
        "/jobs",
        {
            "kind": "train",
            "dataset_version": scale["split"],
            "classical": {
                "model": {
                    "kind": "sklearn",
                    "estimator": "gradient_boosting",
                    "params": {"max_iter": 50},
                }
            },
        },
    )
    done = _wait(job["id"], timeout_s=3600)
    peak = _assert_ran_within(done, "worker-cpu")
    metrics = done["stages"][0]["metrics"]
    assert done.get("model_version_id"), "registered"
    print(
        f"ACCEPTANCE NFR-2 scale boosting {job['id']}: peak RSS {peak:.0f} MiB, "
        f"val R² {metrics.get('val_r2')}, {metrics.get('seconds')} s"
    )


def test_NFR_2_a_classical_model_trains_on_a_2m_row_table(scale: dict[str, str]) -> None:
    job = _call(
        "POST",
        "/jobs",
        {
            "kind": "train",
            "dataset_version": scale["split"],
            "classical": {"model": {"kind": "sklearn", "estimator": "lasso"}},
        },
    )
    done = _wait(job["id"], timeout_s=3600)
    print(f"ACCEPTANCE NFR-2 scale classical {job['id']}: {done['state']} {done.get('error')}")
    peak = _assert_ran_within(done, "worker-cpu")
    print(f"ACCEPTANCE NFR-2 scale classical {job['id']}: peak RSS {peak:.0f} MiB")
