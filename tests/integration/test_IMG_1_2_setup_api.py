"""IMG-1.2 (SCR-09's LoRA setup, SCR-04's samples; M14-sheets_v1, SCR-04finetune_v1): the
LoRA form's schema, ``POST /jobs/validate``'s estimate for an image LoRA, and a run's samples
through ``GET /jobs/{id}/samples``, against the real database. Nothing trains here: SD 1.5 is
only stamped as pulled, and a split of image-caption pairs is made by the pipeline with the
fake captioner.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from stratal.core.settings import get_settings
from stratal.image.lora_estimate import PARAMS_PER_RANK
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi
from stratal.testing.synthetic import make_image_folder

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]


def _base_folder() -> Path:
    return model_dir(models_dir(get_settings().data_dir), get_model("sd-1.5"))


@pytest.fixture
def stamped_base() -> Iterator[Path]:
    folder = _base_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": "sd-1.5"}), encoding="utf-8")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def no_base() -> None:
    shutil.rmtree(_base_folder(), ignore_errors=True)


def _split(runner: Runner, root: Path, slug: str) -> str:
    source = str(make_image_folder(root, valid=12, corrupt=0).root)
    job = PipelineApi(runner).run(
        {
            "dataset": slug,
            "source": {"path": source},
            "stages": {"ingest": {"min_size": 32}, "preprocess": {"max_side": 128}},
        }
    )
    assert job["state"] == "completed", job
    return next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")


def test_IMG_1_2_the_lora_form_is_the_request_schema(runner: Runner) -> None:
    schema = PipelineApi(runner).client.get("/api/v1/config/schemas/lora").json()
    fields = set(schema["properties"])
    assert {"rank", "alpha", "epochs", "learning_rate", "batch_size", "seed"} <= fields
    assert "split_version_id" not in fields and "seed" not in schema.get("required", [])
    assert schema["properties"]["base"]["readOnly"] is True


def test_IMG_1_2_validate_estimates_an_image_lora(
    runner: Runner, tmp_path: Path, stamped_base: Path
) -> None:
    del stamped_base
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-estimate")
    response = api.client.post(
        "/api/v1/jobs/validate",
        json={
            "kind": "train",
            "dataset_version": version,
            "lora": {"epochs": 2, "batch_size": 2, "rank": 4},
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    found = body["lora"]
    assert found["train_rows"] > 0 and 0 < found["validation_rows"] <= 64
    assert found["steps"] == (found["train_rows"] // 2) * 2
    assert found["trainable_parameters"] == 4 * PARAMS_PER_RANK == body["trainable_parameters"]
    assert found["cache_hit"] is False and found["encode_seconds"] > 0
    assert found["vram"]["fits"] is True
    assert found["vram"]["total_bytes"] <= found["vram"]["cap_bytes"]
    assert body["lineage"]["name"] == "SD 1.5 · LoRA · lora-estimate"
    assert body["lineage"]["joins"] is False
    assert api.queued == [], "validation creates nothing"


@pytest.mark.usefixtures("no_base")
def test_IMG_1_2_validate_refuses_without_sd_1_5(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-nobase")
    response = api.client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": version, "lora": {}},
    )
    assert response.status_code == 422, response.text
    assert response.json()["errors"][0]["loc"] == ["lora", "base"]


def test_IMG_1_2_samples_are_listed_by_step_and_served(
    runner: Runner, tmp_path: Path, stamped_base: Path
) -> None:
    del stamped_base
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-samples")
    started = api.client.post(
        "/api/v1/jobs", json={"kind": "train", "dataset_version": version, "lora": {}}
    )
    assert started.status_code == 202, started.text
    job_id = started.json()["id"]
    assert api.client.get(f"/api/v1/jobs/{job_id}/samples").json() == {"items": []}
    root = get_settings().data_dir / "jobs" / job_id / "samples"
    for step in (0, 500):
        folder = root / f"step-{step:07d}"
        folder.mkdir(parents=True)
        (folder / "0.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (folder / "prompts.json").write_text(json.dumps(["a red bus"]), encoding="utf-8")
    (root / "step-0001000").mkdir()  # still being written: no prompts.json yet
    listed = api.client.get(f"/api/v1/jobs/{job_id}/samples").json()["items"]
    assert listed == [
        {"step": 0, "prompts": ["a red bus"]},
        {"step": 500, "prompts": ["a red bus"]},
    ]
    image = api.client.get(f"/api/v1/jobs/{job_id}/samples/500/0.png")
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert api.client.get(f"/api/v1/jobs/{job_id}/samples/500/3.png").status_code == 404
    assert api.client.get("/api/v1/jobs/job_9999/samples").status_code == 404
