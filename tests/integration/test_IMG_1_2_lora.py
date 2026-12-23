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

import json
import os
import re
import shutil
import time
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
from stratal.testing.harness import Runner, wait_until  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402
from stratal.testing.synthetic import make_image_folder  # noqa: E402
from stratal.testing.tiny_sd import save_tiny_sd  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

PULLED = Path("/data/models/sd-1.5")
OOM_MODULE = "stratal.testing.lora_oom"
PAUSE_AT_MODULE = "stratal.testing.lora_pause_at"
PAUSE_AT_ENV = "STRATAL_TEST_LORA_PAUSE_AT"  # lora_pause_at's; not imported: it patches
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


def _version_row(job_id: str) -> ModelVersion | None:
    with Session(get_engine()) as session:
        row = store.run_version(session, job_id)
        if row is not None:
            session.expunge(row)
        return row


def _history(job_id: str) -> list[dict[str, Any]]:
    """From the version's row: retention may already have removed an older run's files."""
    row = _version_row(job_id)
    assert row is not None and row.state == "trained", row
    return list(row.history or [])


def test_IMG_1_2_a_paused_run_resumes_and_matches_one_never_paused(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    """The same run twice: once straight through, once paused by ``POST /pause`` just after
    its validation at step 50 and resumed. The pause keeps a checkpoint and a ``partial``
    version; the resume starts at the paused step; the validation losses at every step match
    the unpaused run's within 1e-4 (rule 13; S-15: GPU kernels are not bit-for-bit).

    110 steps, not more: measured 2026-12-09, three identical unpaused runs of this tiny
    UNet at 1e-3 agree within 2e-5 up to step 150, then drift apart by up to 0.0021 by
    step 200, where the loss falls fastest. The drift is the kernels', not the pause's."""
    del tiny_sd
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-pause")
    # 10 epochs of 11 rows; only the pause writes a checkpoint.
    long = {"epochs": 10, "checkpoint_every_steps": 100_000, "checkpoint_every_s": 3600}

    straight = _start(api, runner, version, **long)
    runner.run_queued()
    runner.collect()
    assert runner.job(straight)["state"] == "completed"

    paused = _start(api, runner, version, **long)
    spool = get_settings().data_dir / "jobs" / paused / "events.jsonl"

    def validated_at_50() -> bool:
        if not spool.is_file():
            return False
        lines = [json.loads(line) for line in spool.read_text(encoding="utf-8").splitlines()]
        return any(
            e.get("substage") == "validate" and "at step 50" in str(e.get("message", ""))
            for e in lines
        )

    thread = runner.run_in_thread()
    wait_until(validated_at_50, timeout_s=180, what="the validation at step 50")
    assert api.client.post(f"/api/v1/jobs/{paused}/pause").status_code == 202
    thread.join(300)
    runner.collect()
    assert runner.job(paused)["state"] == "paused"
    said = _messages(runner, paused, "pause")
    found = re.search(r"Paused at step ([\d,]+) of ([\d,]+)", " ".join(said))
    assert found, said
    at, total = (int(g.replace(",", "")) for g in found.groups())
    assert 50 <= at < total, (at, total)
    row = _version_row(paused)
    assert row is not None and row.state == "partial" and row.weights_kind == "adapter"
    assert list((get_settings().data_dir / "jobs" / paused / "checkpoints").glob("ckpt-*"))

    assert api.client.post(f"/api/v1/jobs/{paused}/resume").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(paused)["state"] == "completed"
    assert any(
        f"Resuming at step {at:,} of {total:,}" in m for m in _messages(runner, paused, "resume")
    )
    based = [m for m in _messages(runner, paused, "validate") if "of the base" in m]
    assert len(based) == 1, "the base is measured once; the checkpoint keeps it"

    expected, got = _history(straight), _history(paused)
    assert [h["step"] for h in got] == [h["step"] for h in expected]
    assert [h["val_loss"] for h in got] == pytest.approx(
        [h["val_loss"] for h in expected], abs=1e-4
    )
    print(f"IMG-1.2: paused at {at:,} of {total:,}; validation losses {got}")


def test_E037_a_pause_on_a_validation_step_keeps_that_validation_and_samples(
    runner: Runner, tmp_path: Path, tiny_sd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E-037: a pause that lands exactly on step 50, where a validation and samples are due,
    stopped before them, and the resumed run went on to step 100, so step 50 was missing
    from the history and the samples. ``lora_pause_at`` aims the pause at step 50."""
    del tiny_sd
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-pause-50")
    extra = os.environ["STRATAL_EXTRA_STAGES"]
    monkeypatch.setenv("STRATAL_EXTRA_STAGES", f"{extra},{PAUSE_AT_MODULE}")
    job_id = _start(
        api, runner, version, epochs=10, sample_every_steps=50, checkpoint_every_steps=100_000
    )
    monkeypatch.setenv(PAUSE_AT_ENV, f"{job_id}:50")
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "paused"
    assert any("Paused at step 50 of 110" in m for m in _messages(runner, job_id, "pause"))

    monkeypatch.setenv("STRATAL_EXTRA_STAGES", extra)
    monkeypatch.delenv(PAUSE_AT_ENV)
    assert api.client.post(f"/api/v1/jobs/{job_id}/resume").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "completed"
    assert [h["step"] for h in _history(job_id)] == [0, 50, 100, 110]
    steps = [s["step"] for s in api.client.get(f"/api/v1/jobs/{job_id}/samples").json()["items"]]
    assert steps == [0, 50, 100, 110], steps


def test_IMG_1_2_out_of_memory_fails_cleanly_and_a_retry_completes(
    runner: Runner, tmp_path: Path, tiny_sd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine CUDA out-of-memory error at the first training step (``lora_oom`` lowers
    PyTorch's cap in the stage's process; ADR-0026 rule 19). The job fails with
    ``gpu_oom``, the reason names the peak and the cap, the suggested action a smaller rank
    (batch 1, rank 8); no version is trained. The retry, without the lowered cap, takes the
    GPU lease at once and completes: the failure gave back the card and the lease."""
    del tiny_sd
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-oom")
    extra = os.environ["STRATAL_EXTRA_STAGES"]
    monkeypatch.setenv("STRATAL_EXTRA_STAGES", f"{extra},{OOM_MODULE}")
    job_id = _start(api, runner, version, epochs=1)
    runner.run_queued()
    runner.collect()
    job = runner.job(job_id)
    assert job["state"] == "failed", job
    error = job["error"]
    assert error["code"] == "gpu_oom", error
    assert re.search(r"Out of GPU memory while training: peak \d+ of \d+ MiB", error["reason"])
    assert "rank 4 (it was 8)" in error["suggested_action"], error
    row = _version_row(job_id)
    assert row is None or row.state != "trained"
    stages = {s["name"]: s["status"] for s in job["stages"]}
    assert stages["encode"] == "completed", stages

    monkeypatch.setenv("STRATAL_EXTRA_STAGES", extra)
    retried = api.client.post(f"/api/v1/jobs/{job_id}/retry")
    assert retried.status_code == 202, retried.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    started = time.monotonic()
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "completed"
    assert time.monotonic() - started < 60, "the lease was free (gpu_lease waits up to 60 s)"
    row = _version_row(job_id)
    assert row is not None and row.state == "trained"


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


def test_RUN_1_10_AC4_an_image_lora_continues_and_its_targets_run(
    runner: Runner, tmp_path: Path, tiny_sd: Path
) -> None:
    """ADR-0026 Addendum A: an image LoRA continues its own adapter, rank and targets locked
    (A1, A4); feed-forward and convolution targets train, and generation loads them (A3)."""
    import json as jsonlib

    from stratal.image.generate_stage import load_adapter
    from stratal.image.lora_state import modules_for

    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "lora-continue")
    first_job = _start(api, runner, version, rank=4)
    runner.run_queued()
    runner.collect()
    assert runner.job(first_job)["state"] == "completed"
    first = _version_row(first_job)
    assert first is not None
    first_loss = float((first.metrics or {})["val_loss"])

    locked = api.client.post(
        "/api/v1/jobs/validate",
        json={"kind": "train", "dataset_version": version,
              "lora": {**CONFIG, "init_from": first.id, "rank": 8}},
    )  # fmt: skip
    assert locked.status_code == 422, locked.text
    assert [e["loc"] for e in locked.json()["errors"]] == [["lora", "rank"]]

    second_job = _start(api, runner, version, init_from=first.id, epochs=1)
    runner.run_queued()
    runner.collect()
    assert runner.job(second_job)["state"] == "completed"
    second = _version_row(second_job)
    assert second is not None and second.parent_version_id == first.id
    assert float((second.metrics or {})["start_val_loss"]) == pytest.approx(first_loss, abs=1e-3)
    assert (second.config or {})["rank"] == 4

    groups = ["attention", "feed_forward", "resnet_convs"]
    third_job = _start(api, runner, version, target_modules=groups, schedule="linear", epochs=1)
    runner.run_queued()
    runner.collect()
    assert runner.job(third_job)["state"] == "completed"
    third = _version_row(third_job)
    assert third is not None
    folder = get_settings().data_dir / str(third.weights_path)
    adapter = jsonlib.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter["target_modules"] == list(modules_for(groups))
    attention_only = int((first.metrics or {})["trainable_parameters"])
    assert int((third.metrics or {})["trainable_parameters"]) > attention_only * 2

    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(tiny_sd / "unet", variant="fp16")
    load_adapter(unet, folder)  # A3: generation takes convolution adapters too
    assert any("conv1.lora_A" in name for name, _ in unet.named_parameters())
