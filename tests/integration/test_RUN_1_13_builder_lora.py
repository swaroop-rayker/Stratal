# pyright: basic, reportMissingImports=false
"""Integration tests for RUN-1.13 opt-in builder LoRA (> 1 M params, adapter-only storage,
base-weight invariance, <= 1 M refusal, and EVAL-1.5 adapter_eval report)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
from fastapi.testclient import TestClient
from sqlalchemy import select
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
from stratal.db.models import EvalReport, ModelVersion
from stratal.mon.sink import LogSink
from stratal.storage.manifest import STATUS_ACCEPTED, Row
from stratal.testing.harness import Runner

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]


def _make_tabular_split(data_dir: Path, slug: str) -> str:
    schema = TableSchema(
        columns=(
            Column(name="f1", kind="numeric", role="feature"),
            Column(name="f2", kind="numeric", role="feature"),
            Column(name="f3", kind="numeric", role="feature"),
            Column(name="f4", kind="numeric", role="feature"),
            Column(name="label", kind="categorical", role="target"),
        )
    )
    rows: list[Row] = []
    idx = 0
    for split_name, n in (("train", 32), ("val", 12), ("test", 12)):
        for i in range(n):
            idx += 1
            pos = i % 2 == 0
            rec = {
                "f1": 1.0 if pos else -1.0,
                "f2": 0.5 if pos else -0.5,
                "f3": float(i % 4),
                "f4": -0.2 if pos else 0.2,
            }
            rows.append(
                {
                    "row_key": f"r{idx:04d}",
                    "status": STATUS_ACCEPTED,
                    "split": split_name,
                    "record": json.dumps(rec),
                    "label": "pos" if pos else "neg",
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


def _mlp_graph(width: int, label: str) -> dict[str, Any]:
    from stratal.build import layers as L
    from stratal.build.spec import GraphSpec, Node

    spec = GraphSpec(
        label=label,
        nodes=[
            Node(id="n0", layer=L.Linear(out_features=width)),
            Node(id="n1", layer=L.ReLU()),
            Node(id="n2", layer=L.Linear(out_features=width)),
            Node(id="n3", layer=L.ReLU()),
        ],
        edges=[("input", "n0"), ("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "output")],
    )
    return spec.model_dump(mode="json")


def test_RUN_1_13_builder_lora_e2e_and_small_model_refusal(bus: Bus, runner: Runner) -> None:
    del bus
    data_dir = get_settings().data_dir
    split = _make_tabular_split(data_dir, "m20-builder-lora")
    app = create_app()
    app.dependency_overrides[get_enqueue] = lambda: runner.queue.append
    client = TestClient(app)

    # 1. Small builder model (<< 1 M params) refuses builder LoRA
    small_graph = _mlp_graph(32, "SmallMLP")
    small_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "config": {
                "model": {"name": "graph", "graph": small_graph},
                "epochs": 1,
                "batch_size": 16,
                "device": "cpu",
            },
        },
    )
    assert small_resp.status_code == 202, small_resp.text
    runner.run_queued()
    small_mv = client.get(f"/api/v1/jobs/{small_resp.json()['id']}").json()["model_version_id"]
    assert small_mv is not None

    refused_small = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "config": {
                "model": {"name": "graph", "graph": small_graph},
                "epochs": 1,
                "batch_size": 16,
                "device": "cpu",
                "init_from": small_mv,
                "lora": {"rank": 4, "alpha": 8},
            },
        },
    )
    assert refused_small.status_code == 422, refused_small.text
    assert any(e["code"] == "builder_lora_too_small" for e in refused_small.json()["errors"])

    # 2. Large builder model (> 1 M params: 1024x1024 linear ~ 1.06 M params)
    big_graph = _mlp_graph(1024, "BigMLP")
    big_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "config": {
                "model": {"name": "graph", "graph": big_graph},
                "epochs": 1,
                "batch_size": 16,
                "device": "cpu",
            },
        },
    )
    assert big_resp.status_code == 202, big_resp.text
    runner.run_queued()
    big_mv = client.get(f"/api/v1/jobs/{big_resp.json()['id']}").json()["model_version_id"]
    assert big_mv is not None

    with Session(get_engine()) as session:
        parent_row = session.get(ModelVersion, big_mv)
        assert parent_row is not None and parent_row.weights_bytes is not None
        parent_bytes = parent_row.weights_bytes

    # 3. Opt-in builder LoRA on > 1 M parent (RUN-1.13.AC1, AC2 + EVAL-1.5)
    lora_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split,
            "config": {
                "model": {"name": "graph", "graph": big_graph},
                "epochs": 2,
                "batch_size": 16,
                "device": "cpu",
                "init_from": big_mv,
                "lora": {"rank": 4, "alpha": 8, "target_kinds": ["linear"]},
            },
        },
    )
    assert lora_resp.status_code == 202, lora_resp.text
    runner.run_queued()
    lora_done = client.get(f"/api/v1/jobs/{lora_resp.json()['id']}").json()
    assert lora_done["state"] == "completed", lora_done
    lora_mv = lora_done["model_version_id"]
    assert lora_mv is not None

    with Session(get_engine()) as session:
        row = session.get(ModelVersion, lora_mv)
        assert row is not None
        assert row.weights_kind == "adapter"
        assert row.parent_version_id == big_mv
        assert row.base_model == f"version:{big_mv}"
        assert row.weights_bytes is not None and row.weights_bytes < parent_bytes // 5
        folder = data_dir / str(row.weights_path)
        assert (folder / "adapter_model.safetensors").is_file()
        assert (folder / "adapter_config.json").is_file()
        assert (folder / "model.json").is_file()
        assert not (folder / "model.safetensors").exists()

        reports = session.scalars(
            select(EvalReport).where(
                EvalReport.model_version_id == lora_mv, EvalReport.kind == "adapter_eval"
            )
        ).all()
        assert len(reports) == 1
        assert reports[0].report["primary_metric"] == "macro_f1"
        assert reports[0].report["base_model"] == f"version:{big_mv}"
