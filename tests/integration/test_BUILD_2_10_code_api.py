"""BUILD-2.10 API integration tests: /model-specs/code (with block snapshotting) & /import."""

from pathlib import Path
from typing import Any

import pytest

from stratal.testing.harness import Runner
from stratal.testing.labelled import labelled_split
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def test_BUILD_2_10_code_snapshots_blocks_and_import_preserves_structure_hash(
    runner: Runner, tmp_path: Path
) -> None:
    """Export via POST /model-specs/code snapshots block_id into spec.blocks and strips block_id;
    re-importing via POST /model-specs/import preserves structure_hash (AC1) and refuses code."""
    api = PipelineApi(runner)
    version = labelled_split(runner, tmp_path / "src", "m16code")

    blk = api.client.post(
        "/api/v1/model-blocks",
        json={
            "name": "SimpleConv",
            "description": "conv + relu",
            "spec": {
                "params": [],
                "inputs": ["x"],
                "outputs": ["y"],
                "nodes": [
                    {"id": "c", "layer": {"type": "conv2d", "out_channels": 8, "kernel_size": 3}},
                    {"id": "r", "layer": {"type": "relu"}},
                ],
                "edges": [["x", "c"], ["c", "r"], ["r", "y"]],
            },
        },
    ).json()

    spec: dict[str, Any] = {
        "spec_version": 2,
        "label": "export_demo",
        "inputs": {"image": {"kind": "image", "source": "image"}},
        "blocks": {},
        "nodes": [
            {"id": "blk", "block": {"name": "SimpleConv", "block_id": blk["id"], "repeat": 1}},
            {"id": "pool", "layer": {"type": "global_avg_pool"}},
            {"id": "head", "layer": {"type": "linear", "out_features": 2}},
        ],
        "edges": [["image", "blk"], ["blk", "pool"], ["pool", "head"]],
        "outputs": {"head": {"source": "head", "loss": "cross_entropy", "target": "label"}},
    }

    code_resp = api.client.post(
        "/api/v1/model-specs/code", json={"graph": spec, "dataset_version": version}
    )
    assert code_resp.status_code == 200, code_resp.text
    code_body = code_resp.json()
    assert "class ExportDemo(nn.Module):" in code_body["python"]
    assert "class SimpleConv(nn.Module):" in code_body["python"]
    assert "SimpleConv" in code_body["spec"]["blocks"]
    blk_node = next(n for n in code_body["spec"]["nodes"] if n["id"] == "blk")
    assert blk_node["block"]["block_id"] is None

    # Re-import the exported JSON string and assert structure_hash matches identically (AC1)
    imp_resp = api.client.post(
        "/api/v1/model-specs/import",
        json={"raw": code_body["spec_json"], "dataset_version": version},
    )
    assert imp_resp.status_code == 200, imp_resp.text
    imp_body = imp_resp.json()
    assert imp_body["structure_hash"] == code_body["structure_hash"]
    assert imp_body["report"]["valid"]

    # Refuse Python code / malicious input without executing (NFR-8)
    bad = api.client.post(
        "/api/v1/model-specs/import",
        json={"raw": "import os\nos.system('rm -rf /')"},
    )
    assert bad.status_code == 422
    assert bad.json()["code"] == "validation_error"
