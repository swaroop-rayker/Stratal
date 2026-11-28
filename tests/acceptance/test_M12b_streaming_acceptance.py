"""NFR-2.AC3 on the live stack: the household power split, with ``Date`` and ``Time`` one-hot
(2,881 inputs), trains one epoch inside ``worker-gpu``'s memory limit (ADR-0023).

Run with the stack up and the images rebuilt::

    docker compose run --rm dev pytest -q -s -m acceptance \
        tests/acceptance/test_M12b_streaming_acceptance.py

``STRATAL_ACCEPTANCE_POWER`` names the split (default ``ds_1c0761f1fe23``, the owner's).
The GPU must be free. It prints an ``ACCEPTANCE`` line of figures.
"""

import json
import os
import time
import urllib.request
from typing import Any

import pytest

from stratal.build.templates import BUILTINS

pytestmark = pytest.mark.acceptance

API = os.environ.get("STRATAL_ACCEPTANCE_API", "http://api:8000/api/v1")
SPLIT = os.environ.get("STRATAL_ACCEPTANCE_POWER", "ds_1c0761f1fe23")
WORKER_GPU_LIMIT_MB = 2750  # compose.yaml's mem_limit for worker-gpu
TIMEOUT_S = 3600


def _call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        f"{API}{path}", data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def test_NFR_2_AC3_the_power_table_trains_one_epoch_with_one_hot_dates() -> None:
    [mlp] = [b for b in BUILTINS if b.name == "Tabular MLP"]
    ends = _call(
        "POST",
        "/model-specs/validate",
        {"graph": mlp.spec.model_dump(mode="json"), "dataset_version": SPLIT},
    )
    assert ends["dataset"]["input"]["dims"] == [2881], "Date and Time one-hot"

    started = time.monotonic()
    job = _call(
        "POST",
        "/jobs",
        {
            "kind": "train",
            "dataset_version": SPLIT,
            "config": {
                "model": {"name": "graph", "graph": mlp.spec.model_dump(mode="json")},
                "epochs": 1,
                "batch_size": 256,
                "device": "gpu",
            },
        },
    )
    while True:
        state = _call("GET", f"/jobs/{job['id']}")
        if state["state"] in ("completed", "failed", "cancelled"):
            break
        assert time.monotonic() - started < TIMEOUT_S, "the run did not finish in an hour"
        time.sleep(10)

    assert state["state"] == "completed", state
    metrics = state["stages"][0]["metrics"]
    peak = metrics["peak_rss_mb"]
    page: Any = _call("GET", f"/jobs/{job['id']}/events?limit=500")
    items: list[dict[str, Any]] = list(page["items"])
    prepare = [str(e["message"]) for e in items if e.get("substage") == "prepare"]
    print(
        f"ACCEPTANCE NFR-2.AC3 {job['id']}: peak RSS {peak} MiB of {WORKER_GPU_LIMIT_MB}; "
        f"{metrics.get('train_rows') or ''} {time.monotonic() - started:.0f} s; "
        + " | ".join(prepare)
    )
    assert peak < WORKER_GPU_LIMIT_MB
