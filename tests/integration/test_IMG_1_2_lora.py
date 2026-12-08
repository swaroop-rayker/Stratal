# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and bitsandbytes are installed only in the GPU image.
"""IMG-1.2 end to end (ADR-0026 rules 9–21, ADR-0015 Addendum B): an image-caption split made
by the pipeline (fake captioner), a LoRA job through ``POST /jobs`` on the card, killed at
its first checkpoint and retried, the adapter registered on the pulled base, used by a
generation; a second run reuses the encode cache.

The "pulled" SD 1.5 is :func:`~stratal.testing.tiny_sd.save_tiny_sd`'s tiny pipeline with
the real tokenizer, so nothing is downloaded. Skipped when ``sd-1.5`` is not pulled.

Markers ``integration`` and ``torch``: run in the GPU image with the stack up.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from sqlalchemy.orm import Session  # noqa: E402

from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.db.models import ModelVersion  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.pretrained.status import models_dir  # noqa: E402
from stratal.registry import store  # noqa: E402
from stratal.runtime.context import CRASH_AT_ENV  # noqa: E402
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402
from stratal.testing.synthetic import make_image_folder  # noqa: E402
from stratal.testing.tiny_sd import save_tiny_sd  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

PULLED = Path("/data/models/sd-1.5")
CONFIG = {
    "epochs": 2,
    "seed": 7,
    "checkpoint_every_steps": 4,
    "validate_every_steps": 50,
    "sample_every_steps": 0,
    "learning_rate": 1e-3,
}


@pytest.fixture
def tiny_sd() -> Iterator[Path]:
    model = get_model("sd-1.5")
    real = PULLED / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("sd-1.5 is not pulled; its tokenizer is needed")
    folder = save_tiny_sd(model_dir(models_dir(get_settings().data_dir), model), real)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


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


def _start(api: PipelineApi, runner: Runner, version: str, **extra: Any) -> str:
    response = api.client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": version, "lora": {**CONFIG, **extra}},
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    return str(response.json()["id"])


def _messages(runner: Runner, job_id: str, substage: str) -> list[str]:
    return [str(e["message"]) for e in runner.events(job_id) if e["substage"] == substage]


def test_IMG_1_2_a_lora_run_resumes_registers_and_generates(
    runner: Runner, tmp_path: Path, tiny_sd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del tiny_sd
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-shapes")
    monkeypatch.setenv(CRASH_AT_ENV, "lora:substage:checkpoint")  # killed after its first one
    job_id = _start(api, runner, version)
    job = runner.job(job_id)
    assert [s["name"] for s in job["stages"]] == ["encode", "lora"]
    assert all(s["queue"] == "gpu" for s in job["stages"])
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "failed", "killed after its first checkpoint"
    monkeypatch.delenv(CRASH_AT_ENV)
    retried = api.client.post(f"/api/v1/jobs/{job_id}/retry")
    assert retried.status_code == 202, retried.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    job = runner.job(job_id)
    assert job["state"] == "completed", job
    assert any("Resuming at step 4" in m for m in _messages(runner, job_id, "resume"))
    assert "Gradient checkpointing on · fp16 · 8-bit AdamW" in " ".join(
        _messages(runner, job_id, "setup")
    )
    validated = _messages(runner, job_id, "validate")
    assert validated[0].startswith("Validation loss of the base") and len(validated) >= 2

    data = get_settings().data_dir
    model = get_model("sd-1.5")
    with Session(get_engine()) as session:
        row = store.run_version(session, job_id)
        assert row is not None and row.state == "trained" and row.weights_kind == "adapter"
        assert row.base_model == f"sd-1.5@{model.revision}"
        assert row.dataset_version_id == version
        metrics = row.metrics or {}
        assert {"val_loss", "base_val_loss", "steps", "adapter_bytes", "peak_anon_mb"} <= set(
            metrics
        )
        base = session.get(ModelVersion, row.parent_version_id)
        assert base is not None and base.weights_kind == "pulled"
        folder = data / str(row.weights_path)
        adapter_id = row.id
    assert sorted(p.name for p in folder.iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "run.json",
    ]
    assert not list((data / "jobs" / job_id / "checkpoints").glob("ckpt-*"))
    samples = sorted((data / "jobs" / job_id / "samples").glob("step-*/*.png"))
    assert samples, "samples after the last step (rule 16)"

    # The adapter generates (ADR-0026 rule 6).
    made = api.client.post(
        "/api/v1/generations",
        json={"prompt": "a red square", "steps": 10, "adapter_version_id": adapter_id},
    )
    assert made.status_code == 202, made.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    generation = api.client.get(f"/api/v1/generations/{made.json()['generation']['id']}").json()
    assert generation["job_state"] == "completed" and len(generation["files"]) == 1
    assert generation["adapter"] and "LoRA" in generation["adapter"]


def test_IMG_1_2_a_second_run_reuses_the_encode_cache(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    del tiny_sd
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-cache")
    first = _start(api, runner, version, epochs=1)
    runner.run_queued()
    runner.collect()
    assert runner.job(first)["state"] == "completed"
    second = _start(api, runner, version, epochs=1, seed=8)
    runner.run_queued()
    runner.collect()
    job = runner.job(second)
    assert job["state"] == "completed", job
    encode = next(s for s in job["stages"] if s["name"] == "encode")
    assert encode["cache_hit"] is True
    assert any("(reused)" in m for m in _messages(runner, second, "cache"))


def test_IMG_1_2_a_lora_needs_an_image_caption_split(runner: Runner, tmp_path: Path) -> None:
    api = PipelineApi(runner)
    response = api.client.post(
        "/api/v1/jobs", json={"kind": "train", "dataset_version": "ds_000000000000", "lora": CONFIG}
    )
    assert response.status_code in (404, 422)
    del tmp_path


def test_MON_3_1_a_lora_run_reports_its_fine_tuning_messages_and_samples(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    """SPEC's Fine-tuning row: "Loading base SD 1.5 + LoRA rank 8", "Gradient checkpointing on",
    "Step n/N · saving adapter"; loss, learning rate, VRAM headroom, step time, adapter size;
    samples every N steps, the base's at step 0 (SCREENS v8 §3e)."""
    del tiny_sd
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-mon")
    job_id = _start(api, runner, version, epochs=1, sample_every_steps=4, rank=8)
    runner.run_queued()
    runner.collect()
    job = runner.job(job_id)
    assert job["state"] == "completed", job
    events = [e for e in runner.events(job_id) if e["stage"] == "lora"]
    text = " ".join(str(e["message"]) for e in events)
    assert "base SD 1.5 + LoRA rank 8" in text and "Gradient checkpointing on" in text
    assert "· saving adapter" in text
    train = [e for e in events if e["substage"] == "train"]
    assert train and {"loss", "learning_rate", "update_s", "vram_headroom_mb"} <= set(
        train[-1]["metrics"] or {}
    )
    finish = next(e for e in events if e["substage"] == "finish")
    assert (finish["metrics"] or {})["adapter_bytes"] > 0
    steps = [s["step"] for s in api.client.get(f"/api/v1/jobs/{job_id}/samples").json()["items"]]
    assert steps[0] == 0 and steps[-1] > 4 and 4 in steps, steps
    image = api.client.get(f"/api/v1/jobs/{job_id}/samples/0/0.png")
    assert image.status_code == 200 and image.content[:4] == b"\x89PNG"
