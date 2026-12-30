# pyright: basic, reportMissingImports=false
"""Integration tests for RUN-1.12, REG-1.3, and EVAL-1.5: unified pretrained adapter stage
(tiny DistilBERT on labelled_text, tiny ViT on labelled_images, pre-run NFR-1 VRAM refusal,
fine-tune/bases discovery, pause/resume, and adapter_eval persistence).

Runs in worker-gpu (works on CPU or CUDA) using synthetic tiny HF configs — zero downloads.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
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
from stratal.data.records import LABELLED_TEXT
from stratal.data.registry import ensure_dataset, register_version
from stratal.data.versioning import derive_version_identity
from stratal.db.engine import get_engine
from stratal.db.models import EvalReport, ModelVersion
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


def _register_tiny_distilbert(mdir: Path, name: str = "tiny-distilbert-test") -> PretrainedModel:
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
        display="Tiny DistilBERT (test)",
        licence="Apache-2.0",
        purpose="Test encoder_base model",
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
        "film": 11,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    hf_tok.save_pretrained(str(folder))

    cfg = DistilBertConfig(
        vocab_size=len(vocab),
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=2,
        max_position_embeddings=64,
        num_labels=2,
    )
    hf_model = DistilBertForSequenceClassification(cfg)
    hf_model.save_pretrained(str(folder), safe_serialization=True)
    (folder / STAMP).write_text(json.dumps({"name": name, "revision": rev}), encoding="utf-8")
    return model


def _register_tiny_vit(mdir: Path, name: str = "tiny-vit-test") -> PretrainedModel:
    from transformers import ViTConfig, ViTForImageClassification

    rev = "b" * 40
    model = PretrainedModel(
        name=name,
        repo_id=f"local/{name}",
        revision=rev,
        role="vision_base",
        display="Tiny ViT (test)",
        licence="Apache-2.0",
        purpose="Test vision_base model",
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
    hf_model = ViTForImageClassification(cfg)
    hf_model.save_pretrained(str(folder), safe_serialization=True)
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


def _register_giant_encoder(mdir: Path, name: str = "giant-encoder-test") -> PretrainedModel:
    rev = "c" * 40
    model = PretrainedModel(
        name=name,
        repo_id=f"local/{name}",
        revision=rev,
        role="encoder_base",
        display="Giant Encoder (test)",
        licence="Apache-2.0",
        purpose="Test NFR-1 refusal",
        files=(ModelFile("model.safetensors", 10 * 2**30, sha256="2" * 64),),
        source_kind="local_folder",
        family="bert",
    )
    folder = model_dir(mdir, model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "hidden_size": 4096,
                "num_hidden_layers": 48,
                "intermediate_size": 16384,
                "num_attention_heads": 32,
                "vocab_size": 50000,
            }
        ),
        encoding="utf-8",
    )
    (folder / STAMP).write_text(json.dumps({"name": name, "revision": rev}), encoding="utf-8")
    return model


def _make_text_split(data_dir: Path, slug: str) -> str:
    rows: list[Row] = []
    samples = [
        ("good great happy movie", "pos"),
        ("great happy film", "pos"),
        ("good happy movie", "pos"),
        ("bad terrible sad movie", "neg"),
        ("terrible sad film", "neg"),
        ("bad sad movie", "neg"),
    ]
    idx = 0
    for split_name, repeat in (("train", 4), ("val", 1), ("test", 2)):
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
            "split": {"splits": {"train": {"rows": 24}, "val": {"rows": 6}, "test": {"rows": 12}}},
        },
    )
    with Session(get_engine()) as session, session.begin():
        ds = ensure_dataset(session, slug=slug, modality="text", source_uri=None)
        register_version(
            session, dataset=ds, record=record, new_blob_bytes=0, created_by_job_id=None
        )
    return record.version_id


def _make_image_split(data_dir: Path, tmp_path: Path, slug: str) -> str:
    from PIL import Image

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


@pytest.fixture
def external_test_models() -> Any:
    data_dir = get_settings().data_dir
    mdir = models_dir(data_dir)
    m_enc = _register_tiny_distilbert(mdir)
    m_vis = _register_tiny_vit(mdir)
    m_big = _register_giant_encoder(mdir)
    reg_path = mdir / EXTERNAL_REGISTRY_FILE
    backup = reg_path.read_text(encoding="utf-8") if reg_path.is_file() else None
    save_external_registry(
        mdir,
        [
            (m_enc, {"model_type": "distilbert"}),
            (m_vis, {"model_type": "vit"}),
            (m_big, {"model_type": "bert"}),
        ],
    )
    yield {"encoder": m_enc, "vision": m_vis, "giant": m_big}
    for m in (m_enc, m_vis, m_big):
        shutil.rmtree(mdir / m.name, ignore_errors=True)
    if backup is not None:
        reg_path.write_text(backup, encoding="utf-8")
    else:
        reg_path.unlink(missing_ok=True)


def test_RUN_1_12_encoder_and_vision_adapter_e2e_and_nfr1_refusal(
    bus: Bus, runner: Runner, tmp_path: Path, external_test_models: dict[str, PretrainedModel]
) -> None:
    del bus
    data_dir = get_settings().data_dir
    text_split = _make_text_split(data_dir, "m20-text-cls")
    img_split = _make_image_split(data_dir, tmp_path, "m20-img-cls")
    app = create_app()
    app.dependency_overrides[get_enqueue] = lambda: runner.queue.append
    client = TestClient(app)

    # 1. GET /fine-tune/bases includes external encoder_base and vision_base models
    bases = client.get("/api/v1/fine-tune/bases")
    assert bases.status_code == 200, bases.text
    by_name = {item["name"]: item for item in bases.json()["items"]}
    assert "tiny-distilbert-test" in by_name
    assert by_name["tiny-distilbert-test"]["group"] == "encoders"
    assert by_name["tiny-distilbert-test"]["methods"][0]["shape"] == "adapter"
    assert "tiny-vit-test" in by_name
    assert by_name["tiny-vit-test"]["group"] == "vision"

    # 2. RUN-1.12.AC2: Pre-run NFR-1 VRAM refusal on giant model with concrete suggestions
    refused = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": text_split,
            "adapter": {
                "base": "giant-encoder-test",
                "rank": 16,
                "batch_size": 32,
                "epochs": 1,
            },
        },
    )
    assert refused.status_code == 422, refused.text
    body = refused.json()
    assert body["code"] == "vram_exceeds_nfr1"
    assert body["vram_mb"] > body["cap_mb"]
    assert body["suggestions"]

    # 3. /jobs/validate succeeds for tiny DistilBERT
    val_resp = client.post(
        "/api/v1/jobs/validate",
        json={
            "kind": "train",
            "dataset_version": text_split,
            "adapter": {
                "base": "tiny-distilbert-test",
                "rank": 4,
                "alpha": 8,
                "batch_size": 8,
                "epochs": 2,
                "precision": "fp32",
            },
        },
    )
    assert val_resp.status_code == 200, val_resp.text
    assert val_resp.json()["adapter"]["fits"] is True
    assert val_resp.json()["adapter"]["role"] == "encoder_base"

    # 4. Run tiny DistilBERT adapter job end-to-end (RUN-1.12, REG-1.3, EVAL-1.5)
    enc_job_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": text_split,
            "adapter": {
                "base": "tiny-distilbert-test",
                "rank": 4,
                "alpha": 8,
                "batch_size": 8,
                "epochs": 2,
                "learning_rate": 5e-3,
                "precision": "fp32",
            },
        },
    )
    assert enc_job_resp.status_code == 202, enc_job_resp.text
    enc_job_id = enc_job_resp.json()["id"]
    runner.run_queued()

    job_done = client.get(f"/api/v1/jobs/{enc_job_id}").json()
    assert job_done["state"] == "completed", job_done
    mv_id = job_done["model_version_id"]
    assert mv_id is not None

    with Session(get_engine()) as session:
        mv = session.get(ModelVersion, mv_id)
        assert mv is not None
        assert mv.weights_kind == "adapter"
        assert mv.base_model == f"tiny-distilbert-test@{'a' * 40}"
        assert mv.weights_bytes is not None and mv.weights_bytes < 5_000_000
        weights_dir = data_dir / str(mv.weights_path)
        assert (weights_dir / "adapter_model.safetensors").is_file()
        assert (weights_dir / "adapter_config.json").is_file()
        assert (weights_dir / "model.json").is_file()

        reports = session.scalars(
            select(EvalReport).where(
                EvalReport.model_version_id == mv_id, EvalReport.kind == "adapter_eval"
            )
        ).all()
        assert len(reports) == 1
        rep = reports[0].report
        assert rep["primary_metric"] == "macro_f1"
        assert len(rep["ci_95"]) == 2
        assert rep["better"] + rep["same"] + rep["worse"] == rep["rows"]

    # Visible via GET /model-versions/{id}/reports
    rep_resp = client.get(f"/api/v1/model-versions/{mv_id}/reports")
    assert rep_resp.status_code == 200
    assert any(r["kind"] == "adapter_eval" for r in rep_resp.json()["items"])

    # 5. Continuation via init_from (RUN-1.10.AC4)
    cont_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": text_split,
            "adapter": {
                "base": "tiny-distilbert-test",
                "init_from": mv_id,
                "batch_size": 8,
                "epochs": 1,
                "precision": "fp32",
            },
        },
    )
    assert cont_resp.status_code == 202, cont_resp.text
    runner.run_queued()
    cont_done = client.get(f"/api/v1/jobs/{cont_resp.json()['id']}").json()
    assert cont_done["state"] == "completed", cont_done

    # 6. Run tiny ViT adapter job end-to-end on labelled_images (RUN-1.12)
    vis_resp = client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": img_split,
            "adapter": {
                "base": "tiny-vit-test",
                "rank": 4,
                "alpha": 8,
                "batch_size": 3,
                "epochs": 2,
                "learning_rate": 5e-3,
                "precision": "fp32",
            },
        },
    )
    assert vis_resp.status_code == 202, vis_resp.text
    vis_job_id = vis_resp.json()["id"]
    runner.run_queued()
    vis_done = client.get(f"/api/v1/jobs/{vis_job_id}").json()
    assert vis_done["state"] == "completed", vis_done
    vis_mv = vis_done["model_version_id"]
    assert vis_mv is not None
    vis_reports = client.get(f"/api/v1/model-versions/{vis_mv}/reports").json()["items"]
    assert any(r["kind"] == "adapter_eval" for r in vis_reports)
