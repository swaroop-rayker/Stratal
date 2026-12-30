"""Integration tests for external model onboarding API & DB registry (REG-1.6, ADR-0034)."""

from __future__ import annotations

import base64
import json
import shutil
import struct
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from stratal.api.app import create_app
from stratal.core.bus import Bus
from stratal.core.settings import get_settings
from stratal.pretrained.catalog import EXTERNAL_REGISTRY_FILE, all_models, local_path
from stratal.pretrained.status import models_dir

pytestmark = pytest.mark.integration


def _make_safetensors_bytes() -> bytes:
    header = {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
    hdr = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16)


def test_REG_1_6_local_folder_scan_import_and_immediate_catalog_visibility(
    bus: Bus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del bus
    client = TestClient(create_app())
    local_root = tmp_path / "local-models"
    model_folder = local_root / "my-distilbert"
    model_folder.mkdir(parents=True)
    (model_folder / "model.safetensors").write_bytes(_make_safetensors_bytes())
    (model_folder / "pytorch_model.bin").write_bytes(b"PK\x03\x04pickle")
    (model_folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "distilbert",
                "dim": 768,
                "n_layers": 6,
                "hidden_dim": 3072,
                "n_heads": 12,
                "vocab_size": 30522,
            }
        ),
        encoding="utf-8",
    )
    (model_folder / "LICENSE").write_text("Apache License, Version 2.0", encoding="utf-8")
    monkeypatch.setattr(get_settings(), "local_models_dir", local_root)

    # 1. List discovered local folders
    res = client.get("/api/v1/pretrained-models/local/folders")
    assert res.status_code == 200
    items: list[dict[str, Any]] = res.json()["items"]
    assert any(
        i["rel_path"] == "my-distilbert" and i["source_root"] == "local_models" for i in items
    )

    # 2. Scan header-only
    scan = client.post(
        "/api/v1/pretrained-models/local/scan",
        json={"source_root": "local_models", "rel_path": "my-distilbert"},
    )
    assert scan.status_code == 200
    body = scan.json()
    assert body["approved_for_catalog"] is True
    assert body["role"] == "encoder_base"
    assert body["family"] == "distilbert"

    # 3. Approve & import
    imp = client.post(
        "/api/v1/pretrained-models/local/import",
        json={"source_root": "local_models", "rel_path": "my-distilbert"},
    )
    assert imp.status_code == 200
    assert imp.json()["registered"] is True
    imported_name = imp.json()["imported_name"]

    # 4. Immediately visible in /pretrained-models and catalog.local_path without rebuild!
    listed = client.get("/api/v1/pretrained-models")
    assert listed.status_code == 200
    found = next(m for m in listed.json()["items"] if m["name"] == imported_name)
    assert found["pulled"] is True
    assert found["external"] is True
    assert found["source_kind"] == "local_folder"
    assert found["role"] == "encoder_base"

    data_dir = get_settings().data_dir
    assert imported_name in all_models(models_dir(data_dir))
    folder_on_disk = local_path(models_dir(data_dir), imported_name)
    assert (folder_on_disk / "model.safetensors").is_file()
    assert not (folder_on_disk / "pytorch_model.bin").exists()
    shutil.rmtree(models_dir(data_dir) / imported_name, ignore_errors=True)
    (models_dir(data_dir) / EXTERNAL_REGISTRY_FILE).unlink(missing_ok=True)


def test_REG_1_6_browser_upload_preflight_stream_and_commit(bus: Bus) -> None:
    del bus
    client = TestClient(create_app())
    st_bytes = _make_safetensors_bytes()
    cfg = {
        "model_type": "vit",
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "num_attention_heads": 12,
        "image_size": 224,
        "patch_size": 16,
    }
    cfg_bytes = json.dumps(cfg).encode("utf-8")

    pre = client.post(
        "/api/v1/pretrained-models/local/preflight",
        json={
            "folder_name": "uploaded-vit",
            "files": [
                {
                    "path": "model.safetensors",
                    "size": len(st_bytes),
                    "head_b64": base64.b64encode(st_bytes[:64]).decode("ascii"),
                },
                {"path": "config.json", "size": len(cfg_bytes)},
            ],
            "config_json": cfg,
            "license_text": "Apache License, Version 2.0",
        },
    )
    assert pre.status_code == 200
    session_id = pre.json()["session_id"]
    assert session_id is not None

    u1 = client.put(
        f"/api/v1/pretrained-models/local/sessions/{session_id}/files?path=model.safetensors",
        content=st_bytes,
    )
    assert u1.status_code == 200
    u2 = client.put(
        f"/api/v1/pretrained-models/local/sessions/{session_id}/files?path=config.json",
        content=cfg_bytes,
    )
    assert u2.status_code == 200

    done = client.post(f"/api/v1/pretrained-models/local/sessions/{session_id}/commit")
    assert done.status_code == 200
    assert done.json()["registered"] is True
    assert done.json()["role"] == "vision_base"
    data_dir = get_settings().data_dir
    shutil.rmtree(models_dir(data_dir) / done.json()["imported_name"], ignore_errors=True)
    (models_dir(data_dir) / EXTERNAL_REGISTRY_FILE).unlink(missing_ok=True)
