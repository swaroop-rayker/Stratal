"""REG-1.9 & REG-1.10 API tests: /inspect-files and /pretrained-models/{name}/inspect."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stratal.api.app import create_app
from stratal.core import settings as settings_mod
from stratal.pretrained.inspect import MAX_HEADER_BYTES

pytestmark = pytest.mark.integration


def test_REG_1_9_inspect_files_and_pretrained_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inspect_root = tmp_path / "inspect"
    inspect_root.mkdir()
    (inspect_root / "pytorch_model.bin").write_bytes(b"pickle")
    (inspect_root / "oversize.safetensors").write_bytes(
        struct.pack("<Q", MAX_HEADER_BYTES + 1) + b"{}"
    )

    good_hdr = json.dumps({"w": {"dtype": "F32", "shape": [8, 4], "data_offsets": [0, 0]}}).encode(
        "utf-8"
    )
    (inspect_root / "ok.safetensors").write_bytes(struct.pack("<Q", len(good_hdr)) + good_hdr)

    cur = settings_mod.get_settings()
    patched = cur.model_copy(
        update={"inspect_dir": inspect_root, "inspect_dir_shown": ".\\inspect"}
    )
    monkeypatch.setattr(settings_mod, "get_settings", lambda: patched)
    monkeypatch.setattr("stratal.api.purge.get_settings", lambda: patched)

    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/v1/inspect-files")
        assert r.status_code == 200
        body = r.json()
        assert body["folder_shown"] == ".\\inspect"
        by_name = {item["name"]: item for item in body["items"]}
        assert by_name["pytorch_model.bin"]["status"] == "refused"
        assert by_name["oversize.safetensors"]["status"] == "refused"
        assert by_name["ok.safetensors"]["status"] == "ready"

        ok = client.get("/api/v1/inspect-files/ok.safetensors/inspect")
        assert ok.status_code == 200
        assert ok.json()["unique_parameters"] == 32

        bad_pkl = client.get("/api/v1/inspect-files/pytorch_model.bin/inspect")
        assert bad_pkl.status_code == 422
        assert bad_pkl.json()["code"] == "pickle_refused"

        bad_hdr = client.get("/api/v1/inspect-files/oversize.safetensors/inspect")
        assert bad_hdr.status_code == 422
        assert bad_hdr.json()["code"] == "header_too_large"

        unknown = client.get("/api/v1/pretrained-models/does-not-exist/inspect")
        assert unknown.status_code == 404
