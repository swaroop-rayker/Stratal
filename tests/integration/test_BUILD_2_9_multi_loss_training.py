# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""BUILD-2.5.AC1 & BUILD-2.9.AC1: end-to-end multi-input, multi-loss v2 training through
POST /jobs on an image_caption split, verifying per-output loss events and registration."""

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from stratal.build.library import parse_layer_v2  # noqa: E402
from stratal.build.spec_v2 import (  # noqa: E402
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
)
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402
from stratal.testing.synthetic import make_image_folder  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]


def _node(nid: str, layer: dict[str, Any], *, advanced: NodeAdvanced | None = None) -> NodeV2:
    return NodeV2(id=nid, layer=parse_layer_v2(layer), advanced=advanced or NodeAdvanced())


def _compact_image_text_moe() -> GraphSpecV2:
    return GraphSpecV2(
        label="image_text_moe_e2e",
        inputs={
            "image": InputSpec(kind="image", dims=(3, 64, 64), source="image"),
            "caption": InputSpec(kind="tokens", dims=(16,), vocab=128, source="caption"),
        },
        nodes=[
            _node("patchify", {"type": "patchify", "patch_size": 8, "out_channels": 32}),
            _node("img_pos", {"type": "learned_positions"}),
            _node("img_pool", {"type": "pool_tokens", "mode": "mean"}),
            _node("img_proj", {"type": "linear", "out_features": 16, "bias": False}),
            _node("embed", {"type": "embedding", "embedding_dim": 32}),
            _node("fuse", {"type": "cross_attention", "num_heads": 4, "norm": "pre_layer"}),
            _node("gate", {"type": "gate", "mode": "tanh_alpha", "init_value": 0.0}),
            _node("residual", {"type": "add"}),
            _node(
                "experts",
                {"type": "moe_ffn", "num_experts": 4, "top_k": 1, "hidden_dim": 64},
            ),
            _node(
                "lm_head",
                {"type": "linear", "out_features": 128, "bias": False},
                advanced=NodeAdvanced(share_weights_with="embed"),
            ),
            _node("txt_pool", {"type": "pool_tokens", "mode": "last"}),
            _node("txt_proj", {"type": "linear", "out_features": 16, "bias": False}),
            _node("match", {"type": "contrastive_head"}),
        ],
        edges=[
            EdgeV2.model_validate(["image", "patchify"]),
            EdgeV2.model_validate(["patchify", "img_pos"]),
            EdgeV2.model_validate(["img_pos", "fuse.kv"]),
            EdgeV2.model_validate(["img_pos", "img_pool"]),
            EdgeV2.model_validate(["img_pool", "img_proj"]),
            EdgeV2.model_validate(["caption", "embed"]),
            EdgeV2.model_validate(["embed", "fuse.q"]),
            EdgeV2.model_validate(["fuse", "gate"]),
            EdgeV2.model_validate(["embed", "residual.a"]),
            EdgeV2.model_validate(["gate", "residual.b"]),
            EdgeV2.model_validate(["residual", "experts"]),
            EdgeV2.model_validate(["experts", "lm_head"]),
            EdgeV2.model_validate(["experts", "txt_pool"]),
            EdgeV2.model_validate(["txt_pool", "txt_proj"]),
            EdgeV2.model_validate(["img_proj", "match.image"]),
            EdgeV2.model_validate(["txt_proj", "match.text"]),
        ],
        outputs={
            "lm_head": OutputSpec(
                source="lm_head",
                loss="next_token",
                target="caption",
                weight=0.5,
                metric="perplexity",
            ),
            "match": OutputSpec(
                source="match",
                loss="contrastive",
                target="pair",
                weight=1.0,
                metric="recall_at_5",
            ),
        },
    )


def _make_image_caption_split(runner: Runner, folder: Path) -> str:
    make_image_folder(folder, valid=20)
    api = PipelineApi(runner)
    resp = api.client.post(
        "/api/v1/jobs",
        json={
            "kind": "pipeline",
            "dataset": "m16cap",
            "dataset_type": "image_caption",
            "source": {"path": str(folder)},
            "until_stage": "split",
        },
    )
    assert resp.status_code == 202, resp.text
    api.runner.queue.extend(api.queued)
    api.queued.clear()
    api.runner.run_queued()
    api.runner.collect()
    job = api.client.get(f"/api/v1/jobs/{resp.json()['id']}").json()
    assert job["state"] == "completed", job
    return str(job["output_version_id"])


def test_BUILD_2_9_image_text_moe_trains_through_post_jobs_and_emits_per_output_losses(
    runner: Runner, tmp_path: Path
) -> None:
    """BUILD-2.5.AC1 & BUILD-2.9.AC1: trains multi-input v2 graph on an image_caption split,
    emitting loss_lm_head, loss_match, val_loss_lm_head, val_loss_match and registering weights."""
    split_version = _make_image_caption_split(runner, tmp_path / "cap_src")
    api = PipelineApi(runner)
    spec = _compact_image_text_moe()

    # Validate endpoint accepts image_caption split for v2
    val = api.client.post(
        "/api/v1/model-specs/validate",
        json={"graph": spec.model_dump(mode="json"), "dataset_version": split_version},
    )
    assert val.status_code == 200, val.text
    assert val.json()["report"]["valid"], val.json()["report"]["problems"]

    # Queue and execute training job
    resp = api.client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": split_version,
            "config": {
                "model": {"name": "graph", "graph": spec.model_dump(mode="json")},
                "epochs": 2,
                "batch_size": 4,
                "device": "cpu",
                "loader_workers": 0,
            },
        },
    )
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["id"]
    api.runner.queue.extend(api.queued)
    api.queued.clear()
    api.runner.run_queued()
    api.runner.collect()

    job = api.client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["state"] == "completed", job
    assert job["model_version_id"] is not None

    events = api.client.get(f"/api/v1/jobs/{job_id}/events", params={"limit": 500}).json()["items"]
    progress = [e for e in events if e["type"] == "stage_progress" and e["substage"] == "train"]
    validates = [e for e in events if e["substage"] == "validate"]
    assert progress and validates
    assert "loss" in progress[-1]["metrics"]
    assert "loss_lm_head" in progress[-1]["metrics"]
    assert "loss_match" in progress[-1]["metrics"]
    assert "loss_aux" in progress[-1]["metrics"]
    assert "val_loss" in validates[-1]["metrics"]
    assert "val_loss_lm_head" in validates[-1]["metrics"]
    assert "val_loss_match" in validates[-1]["metrics"]
