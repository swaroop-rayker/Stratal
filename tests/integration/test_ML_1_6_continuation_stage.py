# pyright: basic, reportMissingImports=false
"""Integration tests for ML-1.6 classical continuation (warm_start, partial_fit, refit)
on real Postgres/Redis in worker-cpu."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stratal.api.app import create_app
from stratal.api.jobs import get_enqueue
from stratal.core.bus import Bus
from stratal.core.settings import get_settings
from stratal.data.commit import commit_version
from stratal.data.dataset_types import Column, TableSchema
from stratal.data.records import META_TABLE_SCHEMA, TABULAR, schema_to_json
from stratal.data.registry import ensure_dataset, register_version
from stratal.data.versioning import derive_version_identity
from stratal.db.engine import get_engine
from stratal.db.models import ModelVersion
from stratal.ml import persist
from stratal.mon.sink import LogSink
from stratal.storage.manifest import STATUS_ACCEPTED, Row
from stratal.testing.harness import Runner

pytestmark = [pytest.mark.integration, pytest.mark.ml, pytest.mark.usefixtures("fake_units")]


def _make_tabular_split(data_dir: Path, slug: str) -> str:
    schema = TableSchema(
        columns=(
            Column(name="x1", kind="numeric", role="feature"),
            Column(name="x2", kind="numeric", role="feature"),
            Column(name="cat", kind="categorical", role="feature"),
            Column(name="label", kind="categorical", role="target"),
        )
    )
    rows: list[Row] = []
    idx = 0
    for split_name, n in (("train", 40), ("val", 12), ("test", 12)):
        for i in range(n):
            idx += 1
            pos = i % 2 == 0
            rec = {
                "x1": (2.0 if pos else -2.0) + (i % 5) * 0.1,
                "x2": (1.5 if pos else -1.5) - (i % 3) * 0.1,
                "cat": "a" if pos else "b",
            }
            rows.append(
                {
                    "row_key": f"row{idx:04d}",
                    "status": STATUS_ACCEPTED,
                    "split": split_name,
                    "record": json.dumps(rec),
                    "label": "yes" if pos else "no",
                }
            )
    record = commit_version(
        data_dir=data_dir,
        stage="split",
        parent_version_id=None,
        config={"seed": 0},
        rows=rows,
        derive=derive_version_identity,
        sink=LogSink(),
        metadata={META_TABLE_SCHEMA: schema_to_json(schema)},
    )
    record = dataclasses.replace(record, dtype=TABULAR)
    with Session(get_engine()) as session, session.begin():
        ds = ensure_dataset(session, slug=slug, modality="tabular", source_uri=None)
        register_version(
            session, dataset=ds, record=record, new_blob_bytes=0, created_by_job_id=None
        )
    return record.version_id


def test_ML_1_6_warm_start_partial_fit_and_refit(bus: Bus, runner: Runner) -> None:
    del bus
    data_dir = get_settings().data_dir
    split = _make_tabular_split(data_dir, "m20-classical-cont")
    app = create_app()
    app.dependency_overrides[get_enqueue] = lambda: runner.queue.append
    client = TestClient(app)

    # 1. RandomForest warm_start: 10 trees -> 25 trees
    rf1_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {"model": {"estimator": "random_forest", "params": {"n_estimators": 10}}},
        },
    )
    assert rf1_resp.status_code == 202, rf1_resp.text
    runner.run_queued()
    rf1_mv = client.get(f"/api/v1/jobs/{rf1_resp.json()['id']}").json()["model_version_id"]
    assert rf1_mv is not None

    # Validate continuation preview
    val_rf = client.post(
        "/api/v1/jobs/validate",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {
                "model": {"estimator": "random_forest", "params": {"n_estimators": 25}},
                "init_from": rf1_mv,
            },
        },
    )
    assert val_rf.status_code == 200, val_rf.text
    assert val_rf.json()["classical"]["continuation_mode"] == "warm_start"

    rf2_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {
                "model": {"estimator": "random_forest", "params": {"n_estimators": 25}},
                "init_from": rf1_mv,
            },
        },
    )
    assert rf2_resp.status_code == 202, rf2_resp.text
    runner.run_queued()
    rf2_job = client.get(f"/api/v1/jobs/{rf2_resp.json()['id']}").json()
    assert rf2_job["state"] == "completed", rf2_job
    rf2_mv = rf2_job["model_version_id"]
    with Session(get_engine()) as session:
        mv2 = session.get(ModelVersion, rf2_mv)
        assert mv2 is not None
        assert mv2.parent_version_id == rf1_mv
        assert mv2.metrics is not None
        assert mv2.metrics["continuation_mode"] == "warm_start"
        pipe2 = persist.load(data_dir / str(mv2.weights_path) / persist.MODEL_FILE)
        assert len(pipe2.named_steps["model"].estimators_) == 25

    # 2. Naive Bayes partial_fit
    nb1_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {"model": {"estimator": "naive_bayes"}},
        },
    )
    assert nb1_resp.status_code == 202, nb1_resp.text
    runner.run_queued()
    nb1_mv = client.get(f"/api/v1/jobs/{nb1_resp.json()['id']}").json()["model_version_id"]

    nb2_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {"model": {"estimator": "naive_bayes"}, "init_from": nb1_mv},
        },
    )
    assert nb2_resp.status_code == 202, nb2_resp.text
    runner.run_queued()
    nb2_mv = client.get(f"/api/v1/jobs/{nb2_resp.json()['id']}").json()["model_version_id"]
    with Session(get_engine()) as session:
        nb_row = session.get(ModelVersion, nb2_mv)
        assert nb_row is not None
        assert nb_row.parent_version_id == nb1_mv
        assert nb_row.metrics is not None
        assert nb_row.metrics["continuation_mode"] == "partial_fit"

    # 3. DecisionTree unsupported -> explicit refit fallback with reason
    dt1_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {"model": {"estimator": "decision_tree"}},
        },
    )
    assert dt1_resp.status_code == 202, dt1_resp.text
    runner.run_queued()
    dt1_mv = client.get(f"/api/v1/jobs/{dt1_resp.json()['id']}").json()["model_version_id"]

    dt2_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "classical": {"model": {"estimator": "decision_tree"}, "init_from": dt1_mv},
        },
    )
    assert dt2_resp.status_code == 202, dt2_resp.text
    runner.run_queued()
    dt2_mv = client.get(f"/api/v1/jobs/{dt2_resp.json()['id']}").json()["model_version_id"]
    with Session(get_engine()) as session:
        dt_row = session.get(ModelVersion, dt2_mv)
        assert dt_row is not None
        assert dt_row.parent_version_id == dt1_mv
        assert dt_row.metrics is not None
        assert dt_row.metrics["continuation_mode"] == "refit"
        assert "decision_tree" in str(dt_row.metrics["continuation_reason"])
