# pyright: basic, reportMissingImports=false
"""Integration tests for REG-1.7 (serving encoder, vision, and builder-LoRA adapters via
POST /api/v1/models/{id}/predict, 422 adapter_not_servable on llm_base, 409 weights_deleted,
422 wrong_input, and clean unload)."""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.orm import Session

from stratal.api.app import create_app
from stratal.api.jobs import get_enqueue
from stratal.api.models import get_forward
from stratal.build import layers as L
from stratal.build.spec import GraphSpec, Node
from stratal.core.bus import Bus
from stratal.core.settings import get_settings
from stratal.data.commit import commit_version
from stratal.data.dataset_types import Column, TableSchema
from stratal.data.records import LABELLED_TEXT, META_TABLE_SCHEMA, TABULAR, schema_to_json
from stratal.data.registry import ensure_dataset, register_version
from stratal.data.versioning import derive_version_identity
from stratal.db.engine import get_engine
from stratal.db.models import ModelVersion
from stratal.inference.app import create_inference_app
from stratal.inference.holder import ModelHolder, decode_image
from stratal.mon.sink import LogSink
from stratal.pretrained.catalog import (
    EXTERNAL_REGISTRY_FILE,
    STAMP,
    ModelFile,
    PretrainedModel,
    model_dir,
    save_external_registry,
)
from stratal.pretrained.status import models_dir
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, Row
from stratal.testing.harness import Runner

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]


def _register_tiny_distilbert(mdir: Path, name: str) -> PretrainedModel:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    rev = "a" * 40
    model = PretrainedModel(
        name=name,
        repo_id=f"local/{name}",
        revision=rev,
        role="encoder_base",
        display="Tiny DistilBERT (serve)",
        licence="Apache-2.0",
        purpose="Test encoder_base serving",
        files=(ModelFile("model.safetensors", 500_000, sha256="0" * 64),),
        source_kind="local_folder",
        family="distilbert",
    )
    folder = model_dir(mdir, model)
    folder.mkdir(parents=True, exist_ok=True)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "good": 4,
        "great": 5,
        "happy": 6,
        "bad": 7,
        "terrible": 8,
        "sad": 9,
        "movie": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    ).save_pretrained(str(folder))
    cfg = DistilBertConfig(
        vocab_size=len(vocab),
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=2,
        max_position_embeddings=64,
        num_labels=2,
    )
    DistilBertForSequenceClassification(cfg).save_pretrained(str(folder), safe_serialization=True)
    (folder / STAMP).write_text(json.dumps({"name": name, "revision": rev}), encoding="utf-8")
    return model


def _register_tiny_vit(mdir: Path, name: str) -> PretrainedModel:
    from transformers import ViTConfig, ViTForImageClassification

    rev = "b" * 40
    model = PretrainedModel(
        name=name,
        repo_id=f"local/{name}",
        revision=rev,
        role="vision_base",
        display="Tiny ViT (serve)",
        licence="Apache-2.0",
        purpose="Test vision_base serving",
        files=(ModelFile("model.safetensors", 500_000, sha256="1" * 64),),
        source_kind="local_folder",
        family="vit",
    )
    folder = model_dir(mdir, model)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = ViTConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        image_size=32,
        patch_size=8,
        num_channels=3,
        num_labels=2,
    )
    ViTForImageClassification(cfg).save_pretrained(str(folder), safe_serialization=True)
    (folder / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "ViTImageProcessor",
                "do_resize": True,
                "size": {"height": 32, "width": 32},
                "do_rescale": True,
                "do_normalize": True,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            }
        ),
        encoding="utf-8",
    )
    (folder / STAMP).write_text(json.dumps({"name": name, "revision": rev}), encoding="utf-8")
    return model


def _make_text_split(data_dir: Path, slug: str) -> str:
    rows: list[Row] = []
    samples = [("good great happy movie", "pos"), ("bad terrible sad movie", "neg")]
    idx = 0
    for split_name, repeat in (("train", 4), ("val", 2), ("test", 2)):
        for _ in range(repeat):
            for text, label in samples:
                idx += 1
                rows.append(
                    {
                        "row_key": f"r{idx:04d}",
                        "status": STATUS_ACCEPTED,
                        "split": split_name,
                        "text": text,
                        "label": label,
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
    )
    record = dataclasses.replace(
        record,
        dtype=LABELLED_TEXT,
        counts={
            **record.counts,
            "classes": ["neg", "pos"],
            "split": {"splits": {"train": {"rows": 8}, "val": {"rows": 4}, "test": {"rows": 4}}},
        },
    )
    with Session(get_engine()) as session, session.begin():
        ds = ensure_dataset(session, slug=slug, modality="text", source_uri=None)
        register_version(
            session, dataset=ds, record=record, new_blob_bytes=0, created_by_job_id=None
        )
    return record.version_id


def _make_image_split(data_dir: Path, tmp_path: Path, slug: str) -> str:
    blobs = BlobStore(data_dir)
    rows: list[Row] = []
    idx = 0
    for split_name, count in (("train", 6), ("val", 2), ("test", 4)):
        for i in range(count):
            idx += 1
            label = "red" if i % 2 == 0 else "blue"
            color = (220, 20, 20) if label == "red" else (20, 20, 220)
            img_path = tmp_path / f"{slug}_{idx}.png"
            Image.new("RGB", (32, 32), color).save(img_path)
            stored = blobs.put_file(img_path)
            rows.append(
                {
                    "row_key": f"img{idx:04d}",
                    "status": STATUS_ACCEPTED,
                    "split": split_name,
                    "label": label,
                    "sha256": stored.sha256,
                    "derived_sha256": stored.sha256,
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
    )
    record = dataclasses.replace(
        record,
        dtype="labelled_images",
        counts={
            **record.counts,
            "classes": ["blue", "red"],
            "split": {"splits": {"train": {"rows": 6}, "val": {"rows": 2}, "test": {"rows": 4}}},
        },
    )
    with Session(get_engine()) as session, session.begin():
        ds = ensure_dataset(session, slug=slug, modality="image", source_uri=None)
        register_version(
            session, dataset=ds, record=record, new_blob_bytes=0, created_by_job_id=None
        )
    return record.version_id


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
    for split_name, n in (("train", 32), ("val", 8), ("test", 8)):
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
                    "row_key": f"tr{idx:04d}",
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
    return GraphSpec(
        label=label,
        nodes=[
            Node(id="n0", layer=L.Linear(out_features=width)),
            Node(id="n1", layer=L.ReLU()),
            Node(id="n2", layer=L.Linear(out_features=width)),
            Node(id="n3", layer=L.ReLU()),
        ],
        edges=[("input", "n0"), ("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "output")],
    ).model_dump(mode="json")


@pytest.fixture
def serving_models() -> Any:
    mdir = models_dir(get_settings().data_dir)
    m_enc = _register_tiny_distilbert(mdir, name="serve-tiny-distilbert")
    m_vis = _register_tiny_vit(mdir, name="serve-tiny-vit")
    reg_path = mdir / EXTERNAL_REGISTRY_FILE
    backup = reg_path.read_text(encoding="utf-8") if reg_path.is_file() else None
    save_external_registry(
        mdir,
        [
            (m_enc, {"model_type": "distilbert"}),
            (m_vis, {"model_type": "vit"}),
        ],
    )
    yield {"encoder": m_enc, "vision": m_vis}
    for m in (m_enc, m_vis):
        shutil.rmtree(mdir / m.name, ignore_errors=True)
    if backup is not None:
        reg_path.write_text(backup, encoding="utf-8")
    else:
        reg_path.unlink(missing_ok=True)


def test_REG_1_7_serve_encoder_vision_and_builder_adapters(
    bus: Bus, runner: Runner, tmp_path: Path, serving_models: dict[str, PretrainedModel]
) -> None:
    del serving_models
    settings = get_settings()
    data_dir = settings.data_dir

    holder = ModelHolder(engine=get_engine(), settings=settings, bus=bus)
    inf_app = create_inference_app(
        holder,
        lambda *, image_b64=None, blob=None: decode_image(
            image_b64=image_b64, blob=blob, data_dir=data_dir
        ),
    )
    inf_client = TestClient(inf_app)

    def _forward(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        resp = inf_client.post("/predict", json=body)
        return resp.status_code, resp.json()

    app = create_app()
    app.dependency_overrides[get_enqueue] = lambda: runner.queue.append
    app.dependency_overrides[get_forward] = lambda: _forward
    client = TestClient(app)

    try:
        # 1. Train & serve encoder_base adapter
        text_split = _make_text_split(data_dir, "m20-serve-text")
        enc_job = client.post(
            "/api/v1/jobs",
            json={
                "kind": "train",
                "dataset_version": text_split,
                "adapter": {
                    "base": "serve-tiny-distilbert",
                    "rank": 4,
                    "alpha": 8,
                    "batch_size": 8,
                    "epochs": 1,
                    "precision": "fp32",
                },
            },
        )
        assert enc_job.status_code == 202, enc_job.text
        runner.run_queued()
        enc_mv = client.get(f"/api/v1/jobs/{enc_job.json()['id']}").json()["model_version_id"]
        assert enc_mv is not None

        pred_text = client.post(
            f"/api/v1/models/{enc_mv}/predict", json={"text": "good great happy movie"}
        )
        assert pred_text.status_code == 200, pred_text.text
        pbody = pred_text.json()
        assert pbody["version_id"] == enc_mv
        assert pbody["task"] == "classification"
        assert len(pbody["top"]) == 2
        assert abs(sum(c["probability"] for c in pbody["top"]) - 1.0) < 1e-4

        # Wrong input (image sent to text encoder) -> 422 wrong_input
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        wrong = client.post(f"/api/v1/models/{enc_mv}/predict", json={"image_b64": img_b64})
        assert wrong.status_code == 422 and wrong.json()["code"] == "wrong_input"

        # 2. Train & serve vision_base adapter
        img_split = _make_image_split(data_dir, tmp_path, "m20-serve-img")
        vis_job = client.post(
            "/api/v1/jobs",
            json={
                "kind": "train",
                "dataset_version": img_split,
                "adapter": {
                    "base": "serve-tiny-vit",
                    "rank": 4,
                    "alpha": 8,
                    "batch_size": 3,
                    "epochs": 1,
                    "precision": "fp32",
                },
            },
        )
        assert vis_job.status_code == 202, vis_job.text
        runner.run_queued()
        vis_mv = client.get(f"/api/v1/jobs/{vis_job.json()['id']}").json()["model_version_id"]
        assert vis_mv is not None

        pred_img = client.post(f"/api/v1/models/{vis_mv}/predict", json={"image_b64": img_b64})
        assert pred_img.status_code == 200, pred_img.text
        assert len(pred_img.json()["top"]) == 2

        # 3. Train & serve builder LoRA adapter (> 1 M params, RUN-1.13 + REG-1.7)
        tab_split = _make_tabular_split(data_dir, "m20-serve-builder")
        big_graph = _mlp_graph(1024, "ServeBigMLP")
        p_job = client.post(
            "/api/v1/jobs",
            json={
                "kind": "train",
                "dataset_version": tab_split,
                "config": {
                    "model": {"name": "graph", "graph": big_graph},
                    "epochs": 1,
                    "batch_size": 16,
                    "device": "cpu",
                },
            },
        )
        assert p_job.status_code == 202, p_job.text
        runner.run_queued()
        parent_mv = client.get(f"/api/v1/jobs/{p_job.json()['id']}").json()["model_version_id"]

        b_job = client.post(
            "/api/v1/jobs",
            json={
                "kind": "train",
                "dataset_version": tab_split,
                "config": {
                    "model": {"name": "graph", "graph": big_graph},
                    "epochs": 1,
                    "batch_size": 16,
                    "device": "cpu",
                    "init_from": parent_mv,
                    "lora": {"rank": 4, "alpha": 8},
                },
            },
        )
        assert b_job.status_code == 202, b_job.text
        runner.run_queued()
        builder_mv = client.get(f"/api/v1/jobs/{b_job.json()['id']}").json()["model_version_id"]

        pred_rec = client.post(
            f"/api/v1/models/{builder_mv}/predict",
            json={"record": {"f1": 1.0, "f2": 0.5, "f3": 2.0, "f4": -0.2}},
        )
        assert pred_rec.status_code == 200, pred_rec.text
        assert len(pred_rec.json()["top"]) == 2

        # 4. Deleted weights -> 409 weights_deleted
        with Session(get_engine()) as session, session.begin():
            row = session.get(ModelVersion, enc_mv)
            assert row is not None
            row.weights_status = "weights_deleted"
        deleted = client.post(f"/api/v1/models/{enc_mv}/predict", json={"text": "good"})
        assert deleted.status_code == 409 and deleted.json()["code"] == "weights_deleted"

        # 5. llm_base adapter remains 422 adapter_not_servable
        with Session(get_engine()) as session, session.begin():
            row = session.get(ModelVersion, enc_mv)
            assert row is not None
            row.weights_status = "present"
            row.base_model = "qwen3-1.7b@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
        llm_refused = client.post(f"/api/v1/models/{enc_mv}/predict", json={"text": "hello"})
        assert llm_refused.status_code == 422
        assert llm_refused.json()["code"] == "adapter_not_servable"
    finally:
        holder.shutdown()
