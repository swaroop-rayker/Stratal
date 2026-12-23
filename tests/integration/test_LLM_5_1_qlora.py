# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and bitsandbytes are installed only in the GPU image.
"""LLM-5.1 end to end on a tiny Qwen3 (ADR-0014 Addendum B): instruction pairs through
ingest, clean and split; a QLoRA run through ``POST /jobs`` on the card; its adapter
registered as MBs on a pulled base; a kill and a pause resumed from the checkpoint; the
held-out loss of base and adapter stored; ``/predict`` and the base's removal refused.

The "pulled" base is a two-layer Qwen3 built from a config with random weights, saved
under the test's data folder as ``qwen3-1.7b`` with the real pulled tokenizer (its chat
template), so nothing is downloaded. Skipped when ``qwen3-1.7b`` is not pulled.

Markers ``integration`` and ``torch``: run in the GPU image with the stack up.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.db.models import ModelLineage, ModelVersion  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.pretrained.status import models_dir  # noqa: E402
from stratal.registry import store  # noqa: E402
from stratal.runtime.context import CRASH_AT_ENV  # noqa: E402
from stratal.testing.harness import Runner, wait_until  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.usefixtures("fake_units")]

PULLED = Path("/data/models/qwen3-1.7b")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
CONFIG = {
    "rank": 4,
    "alpha": 8,
    "max_tokens": 128,
    "token_budget": 256,
    "accumulate": 2,
    "epochs": 2,
    "warmup_steps": 1,
    "learning_rate": 5e-3,
}
CONFIG_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@pytest.fixture
def tiny_base() -> Path:
    """A tiny Qwen3 where ``models pull`` would put ``qwen3-1.7b``, stamped as pulled."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

    model = get_model("qwen3-1.7b")
    real = PULLED / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("qwen3-1.7b is not pulled; its tokenizer is needed")
    folder = model_dir(models_dir(get_settings().data_dir), model)
    folder.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        shutil.copy(real / name, folder / name)
    vocab = len(AutoTokenizer.from_pretrained(folder))
    config = Qwen3Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(folder)
    (folder / STAMP).write_text(json.dumps({"name": model.name}), encoding="utf-8")
    return folder


def _split(runner: Runner, root: Path, slug: str) -> str:
    root.mkdir(parents=True)
    pairs = [
        {
            "instruction": f"What is {i} plus {i}?",
            "input": "Answer with the number only." if i % 3 else "",
            "output": str(2 * i),
        }
        for i in range(60)
    ]
    (root / "pairs.jsonl").write_text("\n".join(json.dumps(p) for p in pairs), encoding="utf-8")
    job = PipelineApi(runner).run(
        {"dataset": slug, "source": {"path": str(root)}, "dataset_type": "instruction_pairs"}
    )
    assert job["state"] == "completed", job
    return next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")


def _start(api: PipelineApi, runner: Runner, version: str, **extra: Any) -> str:
    response = api.client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": version, "qlora": {**CONFIG, **extra}},
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    return str(response.json()["id"])


def _messages(runner: Runner, job_id: str, substage: str) -> list[str]:
    return [str(e["message"]) for e in runner.events(job_id) if e["substage"] == substage]


def test_LLM_5_1_a_qlora_run_registers_an_adapter_on_the_pulled_base(
    runner: Runner, tmp_path: Path, tiny_base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "qlora-sums")
    # A kill right after the first checkpoint: the retry resumes from it (RUN-1.3, NFR-5).
    monkeypatch.setenv(CRASH_AT_ENV, "qlora:substage:checkpoint")
    job_id = _start(api, runner, version)
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "failed", "killed after its first checkpoint"
    retried = api.client.post(f"/api/v1/jobs/{job_id}/retry")
    assert retried.status_code == 202, retried.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    job = runner.job(job_id)
    assert job["state"] == "completed", job
    assert any("Resuming at update" in m for m in _messages(runner, job_id, "resume"))
    held = _messages(runner, job_id, "held_out")
    assert held[0].startswith("Held-out loss of the base")
    assert "Gradient checkpointing on" in " ".join(_messages(runner, job_id, "setup"))

    data = get_settings().data_dir
    with Session(get_engine()) as session:
        version_row = store.run_version(session, job_id)
        assert version_row is not None and version_row.state == "trained"
        assert version_row.weights_kind == "adapter"
        model = get_model("qwen3-1.7b")
        assert version_row.base_model == f"{model.name}@{model.revision}"
        metrics = version_row.metrics or {}
        assert {"held_out_loss", "base_held_out_loss", "held_out_tokens"} <= set(metrics)
        assert float(metrics["peak_anon_mb"]) > 0  # rule 19: anonymous memory, not RSS
        base = session.get(ModelVersion, version_row.parent_version_id)
        assert base is not None and base.state == "base" and base.weights_kind == "pulled"
        assert base.weights_path == tiny_base.relative_to(data).as_posix()
        lineage = session.get(ModelLineage, version_row.lineage_id)
        assert lineage is not None and lineage.name == "Qwen3-1.7B · QLoRA · qlora-sums"
        folder = data / str(version_row.weights_path)
        version_id = version_row.id
    # The version's detail says what its weights are and which base they need.
    detail = api.client.get(f"/api/v1/model-versions/{version_id}").json()
    assert (detail["weights_kind"], detail["base_model"]) == ("adapter", version_row.base_model)
    base_detail = api.client.get(f"/api/v1/model-versions/{detail['parent_version_id']}").json()
    assert (base_detail["weights_kind"], base_detail["base_model"]) == (
        "pulled",
        version_row.base_model,
    )
    files = sorted(p.name for p in folder.iterdir())
    assert files == ["adapter_config.json", "adapter_model.safetensors", "run.json"]
    assert sum(p.stat().st_size for p in folder.iterdir()) < 5 * 2**20  # REG-1.3.AC1: MBs
    assert not list((data / "jobs" / job_id / "checkpoints").glob("ckpt-*"))

    # /predict refuses an adapter (rule 17).
    refused = api.client.post(f"/api/v1/models/{version_id}/predict", json={"text": "hi"})
    assert refused.status_code == 422 and refused.json()["code"] == "adapter_not_servable"
    # The pulled base cannot be removed while the adapter holds weights (rule 13).
    plan = api.client.post("/api/v1/purge/plan", json={"pretrained": ["qwen3-1.7b"]}).json()
    blocked = plan["blocked"]
    assert blocked and version_id in blocked[0]["by"], plan
    # A lineage's purge leaves the pulled model's folder alone (rule 13).
    request = {"lineages": [str(version_row.lineage_id)]}
    plan = api.client.post("/api/v1/purge/plan", json=request).json()
    response = api.client.post(
        "/api/v1/purge/run", json={"request": request, "token": plan["token"]}
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert (tiny_base / STAMP).is_file() and (tiny_base / "model.safetensors").is_file()
    with Session(get_engine()) as session:
        assert session.scalar(select(ModelVersion).where(ModelVersion.id == version_id)) is None


def test_LLM_5_1_a_paused_qlora_run_resumes_and_completes(
    runner: Runner, tmp_path: Path, tiny_base: Path
) -> None:
    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "qlora-pause")
    job_id = _start(api, runner, version, epochs=6, checkpoint_every_s=3600)
    spool = get_settings().data_dir / "jobs" / job_id / "events.jsonl"

    def trained() -> bool:
        if not spool.is_file():
            return False
        lines = spool.read_text(encoding="utf-8").splitlines()
        return any(json.loads(line).get("substage") == "train" for line in lines)

    thread = runner.run_in_thread()
    wait_until(trained, timeout_s=180, what="a first progress report")
    assert api.client.post(f"/api/v1/jobs/{job_id}/pause").status_code == 202
    thread.join(180)
    runner.collect()
    assert runner.job(job_id)["state"] == "paused"
    with Session(get_engine()) as session:
        partial = store.run_version(session, job_id)
        assert partial is not None and partial.state == "partial"
        assert partial.weights_kind == "adapter"

    assert api.client.post(f"/api/v1/jobs/{job_id}/resume").status_code == 202
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    assert runner.job(job_id)["state"] == "completed"
    assert _messages(runner, job_id, "resume"), "the resume continued from the checkpoint"
    base_messages = [m for m in _messages(runner, job_id, "held_out") if "of the base" in m]
    assert len(base_messages) == 1, "the base's loss is measured once, kept in the checkpoint"


def test_LLM_5_1_a_qlora_run_needs_a_split_of_instruction_pairs(runner: Runner) -> None:
    api = PipelineApi(runner)
    response = api.client.post(
        "/api/v1/jobs",
        json={"kind": "train", "dataset_version": "ds_000000000000", "qlora": CONFIG},
    )
    assert response.status_code == 422
    response = api.client.post(
        "/api/v1/jobs",
        json={
            "kind": "train",
            "dataset_version": "ds_000000000000",
            "qlora": {**CONFIG, "max_tokens": 512, "token_budget": 256},
        },
    )
    assert response.status_code == 422
    assert "max_tokens" in response.text


def test_RUN_1_10_AC4_a_qlora_adapter_continues_and_settings_run(
    runner: Runner, tmp_path: Path, tiny_base: Path
) -> None:
    """ADR-0014 Addendum C: a QLoRA continues its own adapter, its quantisation locked (Q4);
    target modules, a linear schedule and weight decay are settings (Q1)."""
    from stratal.train.config import qlora_trainable

    api = PipelineApi(runner)
    version = _split(runner, tmp_path / "src", "qlora-continue")
    first_job = _start(api, runner, version)
    runner.run_queued()
    runner.collect()
    assert runner.job(first_job)["state"] == "completed"
    with Session(get_engine()) as session:
        first = store.run_version(session, first_job)
        assert first is not None
        first_id, first_loss = first.id, float((first.metrics or {})["held_out_loss"])

    def validate(**qlora: Any) -> Any:
        return api.client.post(
            "/api/v1/jobs/validate",
            json={"kind": "train", "dataset_version": version, "qlora": {**CONFIG, **qlora}},
        )

    locked = validate(init_from=first_id, quant_type="fp4")
    assert locked.status_code == 422, locked.text
    assert [e["loc"] for e in locked.json()["errors"]] == [["qlora", "quant_type"]]
    estimate = validate(init_from=first_id)
    assert estimate.status_code == 200, estimate.text
    body = estimate.json()
    assert body["parent_version_id"] == first_id
    assert body["qlora"]["trainable_parameters"] == qlora_trainable(4, CONFIG_TARGETS)

    second_job = _start(api, runner, version, init_from=first_id, epochs=1)
    runner.run_queued()
    runner.collect()
    assert runner.job(second_job)["state"] == "completed"
    with Session(get_engine()) as session:
        second = store.run_version(session, second_job)
        assert second is not None and second.parent_version_id == first_id
        metrics = second.metrics or {}
        assert float(metrics["start_held_out_loss"]) == pytest.approx(first_loss, abs=1e-3)
        assert (second.config or {})["quant_type"] == "nf4"

    third_job = _start(
        api,
        runner,
        version,
        target_modules=["q_proj", "v_proj"],
        schedule="linear",
        weight_decay=0.01,
        epochs=1,
    )
    runner.run_queued()
    runner.collect()
    assert runner.job(third_job)["state"] == "completed"
    with Session(get_engine()) as session:
        third = store.run_version(session, third_job)
        assert third is not None and third.parent_version_id != first_id
        # The tiny Qwen3: q 64 -> 64 and v 64 -> 32 in each of 2 blocks, at rank 4.
        assert (third.metrics or {})["trainable_parameters"] == 4 * (128 + 96) * 2
