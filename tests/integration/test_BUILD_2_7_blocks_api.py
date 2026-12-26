"""BUILD-2.7: `/model-blocks` CRUD, usages, ?detach=true, live validation & job snapshot."""

from pathlib import Path
from typing import Any

import pytest

from stratal.testing.harness import Runner
from stratal.testing.labelled import labelled_split
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _conv_block_payload(out_ch: int = 8) -> dict[str, Any]:
    return {
        "name": "ConvBlock",
        "description": "3x3 conv + relu",
        "spec": {
            "params": [{"name": "ch", "type": "int", "default": out_ch, "min": 1, "max": 256}],
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [
                {
                    "id": "conv",
                    "layer": {"type": "conv2d", "out_channels": {"$param": "ch"}, "kernel_size": 3},
                },
                {"id": "act", "layer": {"type": "relu"}},
            ],
            "edges": [["x", "conv"], ["conv", "act"], ["act", "y"]],
        },
    }


def _v2_spec_using_block(block_id: str, *, repeat: int = 1) -> dict[str, Any]:
    return {
        "spec_version": 2,
        "label": "uses_block",
        "inputs": {"image": {"kind": "image", "source": "image"}},
        "blocks": {},
        "nodes": [
            {
                "id": "stem",
                "layer": {"type": "conv2d", "out_channels": 8, "kernel_size": 3},
            },
            {
                "id": "body",
                "block": {
                    "name": "ConvBlock",
                    "block_id": block_id,
                    "repeat": repeat,
                    "share_across_repeats": False,
                    "args": {},
                },
            },
            {"id": "pool", "layer": {"type": "global_avg_pool"}},
            {"id": "head", "layer": {"type": "linear", "out_features": 2}},
        ],
        "edges": [
            ["image", "stem"],
            ["stem", "body"],
            ["body", "pool"],
            ["pool", "head"],
        ],
        "outputs": {
            "head": {
                "source": "head",
                "loss": "cross_entropy",
                "target": "label",
                "weight": 1.0,
                "metric": "accuracy",
            }
        },
    }


def test_BUILD_2_7_blocks_crud_usages_detach_and_live_validation(
    runner: Runner, tmp_path: Path
) -> None:
    api = PipelineApi(runner)
    version = labelled_split(runner, tmp_path / "src", "m16blk")

    # Create block
    created = api.client.post("/api/v1/model-blocks", json=_conv_block_payload(8))
    assert created.status_code == 201, created.text
    block = created.json()
    block_id = block["id"]
    assert block_id.startswith("mb_")
    assert block["usages"] == []

    # Live validation resolves block_id from DB
    spec = _v2_spec_using_block(block_id, repeat=2)
    val1 = api.client.post(
        "/api/v1/model-specs/validate", json={"graph": spec, "dataset_version": version}
    )
    assert val1.status_code == 200, val1.text
    rep1 = val1.json()["report"]
    assert rep1["valid"], rep1["problems"]
    params1 = rep1["trainable_parameters"]

    # Save a template referencing the block
    tpl_resp = api.client.post(
        "/api/v1/model-templates",
        json={
            "name": "Uses ConvBlock",
            "description": "Template with live block link",
            "dataset_type": "labelled_images",
            "spec": spec,
        },
    )
    assert tpl_resp.status_code == 201, tpl_resp.text
    tpl_id = tpl_resp.json()["id"]

    # Usage list reports the referencing template
    got = api.client.get(f"/api/v1/model-blocks/{block_id}")
    assert got.status_code == 200
    assert len(got.json()["usages"]) == 1
    assert got.json()["usages"][0]["id"] == tpl_id

    # Updating the block changes live validation immediately (add a second conv inside)
    updated_payload = _conv_block_payload(8)
    updated_payload["spec"]["nodes"].append(
        {"id": "conv2", "layer": {"type": "conv2d", "out_channels": 8, "kernel_size": 3}}
    )
    updated_payload["spec"]["edges"] = [
        ["x", "conv"],
        ["conv", "act"],
        ["act", "conv2"],
        ["conv2", "y"],
    ]
    put = api.client.put(f"/api/v1/model-blocks/{block_id}", json={"spec": updated_payload["spec"]})
    assert put.status_code == 200, put.text

    val2 = api.client.post(
        "/api/v1/model-specs/validate", json={"graph": spec, "dataset_version": version}
    )
    assert val2.status_code == 200
    assert val2.json()["report"]["trainable_parameters"] > params1

    # Delete refuses while referenced by the template
    refused = api.client.delete(f"/api/v1/model-blocks/{block_id}")
    assert refused.status_code == 409

    # Delete with ?detach=true inlines the block into the template and clears block_id
    detached = api.client.delete(f"/api/v1/model-blocks/{block_id}?detach=true")
    assert detached.status_code == 204
    tpl_after = api.client.get(f"/api/v1/model-templates/{tpl_id}").json()
    assert "ConvBlock" in tpl_after["spec"]["blocks"]
    body_node = next(n for n in tpl_after["spec"]["nodes"] if n["id"] == "body")
    assert body_node["block"]["block_id"] is None


def test_BUILD_2_7_post_jobs_snapshots_blocks_and_strips_block_id(
    runner: Runner, tmp_path: Path
) -> None:
    """INV-01: POST /jobs resolves block_id into spec.blocks and strips block_id from config."""
    api = PipelineApi(runner)
    version = labelled_split(runner, tmp_path / "src", "m16snap")

    block = api.client.post("/api/v1/model-blocks", json=_conv_block_payload(8)).json()
    block_id = block["id"]
    spec = _v2_spec_using_block(block_id, repeat=1)

    job_resp = api.client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": version,
            "config": {
                "model": {"name": "graph", "graph": spec},
                "epochs": 1,
                "batch_size": 4,
                "device": "cpu",
            },
        },
    )
    assert job_resp.status_code == 202, job_resp.text
    job = job_resp.json()
    stored_graph = job["stages"][0]["config"]["model"]["graph"]
    assert "ConvBlock" in stored_graph["blocks"]
    body_node = next(n for n in stored_graph["nodes"] if n["id"] == "body")
    assert body_node["block"]["block_id"] is None
