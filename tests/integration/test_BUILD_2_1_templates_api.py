"""BUILD-2.1–2.3 API integration tests: /model-specs/templates and /templates/{id}/build."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from stratal.api.app import create_app

pytestmark = pytest.mark.integration


def test_BUILD_2_1_templates_gallery_and_build_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/v1/model-specs/templates")
        assert r.status_code == 200
        items = r.json()
        assert len(items) == 10
        assert [i["id"] for i in items] == [
            "vit",
            "detect",
            "encoder",
            "decoder",
            "encdec",
            "moe",
            "gan",
            "unet",
            "dit",
            "multimodal",
        ]

        # Build default decoder
        b = client.post("/api/v1/model-specs/templates/decoder/build", json={})
        assert b.status_code == 200
        body = b.json()
        assert body["spec"]["spec_version"] == 2
        assert body["problems"] == []
        assert body["report"]["valid"] is True
        assert body["report"]["trainable"] is True
        assert body["trainable_parameters"] == body["report"]["trainable_parameters"]

        # Build >100M preset (Qwen3-1.7B): buildable, not trainable (BUILD-2.4)
        q = client.post(
            "/api/v1/model-specs/templates/decoder/build",
            json={"preset": "Qwen3-1.7B shape"},
        )
        assert q.status_code == 200
        qb = q.json()
        assert qb["trainable_parameters"] == 1_720_574_976
        assert qb["report"]["valid"] is True
        assert qb["report"]["trainable"] is False
        assert any(p["code"] == "over_param_limit" for p in qb["report"]["train_problems"])

        # Cross-field problem (ViT patch=5 on image=32)
        bad = client.post(
            "/api/v1/model-specs/templates/vit/build",
            json={"config": {"patch": 5}},
        )
        assert bad.status_code == 200
        bb = bad.json()
        assert bb["spec"] is None
        assert any(p["field"] == "patch" for p in bb["problems"])
        assert bb["diagram"]["cols"]

        # Unknown template -> 404
        miss = client.post("/api/v1/model-specs/templates/nope/build", json={})
        assert miss.status_code == 404
