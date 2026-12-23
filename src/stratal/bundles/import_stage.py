# pyright: basic, reportMissingImports=false
# PyTorch, diffusers and PEFT are installed only in the GPU image.
"""The ``lora_import`` stage: a remote run's ``output.zip`` checked, tried and registered
(IMG-1.4, ADR-0027 rules 11–14).

Rule 12's checks run in order; the first failure refuses the import (``bundle_invalid``),
records the refusal on the remote run, and fails the job. Then the smoke test (rule 13): SD
1.5 with the adapter makes one image of the bundle's first validation caption, seed 0, 25
steps; it must finish and not be one flat colour. The validation loss is measured here on
the same 64 rows and kept beside the remote one. Registration (rule 14): an ``adapter``
version in the lineage a local run would use, with ``remote_run_id`` set; its report is
queued after the job, as after a local run.
"""

import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sqlalchemy.orm import Session

from stratal.bundles import checks
from stratal.bundles.checks import CHECKS, Expected, Refused
from stratal.bundles.import_config import ImportStageConfig
from stratal.core.errors import BundleInvalid
from stratal.data import registry
from stratal.db.models import Dataset, RemoteRun
from stratal.image.lora_state import modules_for
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun

STAGE = "lora_import"
VRAM_FRACTION = 0.85
LICENCE = "CreativeML OpenRAIL-M (SD 1.5's use restrictions carry to this adapter)"
SMOKE_STEPS = 25


def upload_path(data_dir: Path, remote_run_id: str) -> Path:
    return data_dir / "bundles" / f"{remote_run_id}-import.zip"


class _Checks:
    def __init__(self, run: StageRun) -> None:
        self.run = run

    def report(self, name: str, result: str, detail: str) -> None:
        index = CHECKS.index(name)
        self.run.ctx.emit(
            stage=STAGE,
            substage="check",
            message=f"{name}: {result}" + (f" · {detail}" if detail else ""),
            metrics={"check": name, "result": result, "index": index},
            step=index + (1 if result == "passed" else 0),
            total=len(CHECKS),
        )


def _validation_set(run: StageRun, split_id: str, base: Any, model_dir: Path) -> Any:
    """The 64 validation rows encoded: from the split's encode cache when it exists, else
    encoded now (the same rows and functions as the encode stage)."""
    from stratal.image.encode import encode_captions, encode_images, load_encoded, load_encoders
    from stratal.image.encode_stage import VALIDATION_ROWS, cache_key, cache_path, split_rows
    from stratal.image.lora_train import EncodedSet
    from stratal.storage.blobs import BlobStore

    cached = cache_path(run.data_dir, cache_key(split_id, base.name, base.revision, 512))
    if cached.is_file():
        return load_encoded(cached)[1]
    rows = split_rows(run, split_id).validation[:VALIDATION_ROWS]
    blobs = BlobStore(run.data_dir)
    vae, text, tokenizer = load_encoders(model_dir)
    mean, std, _ = encode_images(vae, [blobs.path_for(r.sha256) for r in rows], 512)
    hidden = encode_captions(text, tokenizer, [r.caption for r in rows])
    del vae, text
    return EncodedSet(mean=mean, std=std, hidden=hidden)


def _smoke(model_dir: Path, folder: Path, prompt: str) -> tuple[Any, Any, float]:
    """Rule 13: one image with the adapter; refused if it fails or is one flat colour."""
    import torch

    from stratal.image.generate_stage import Adapter, load_pipeline

    started = time.monotonic()
    try:
        pipe = load_pipeline(model_dir, Adapter("upload", folder, None))
        generator = torch.Generator("cuda").manual_seed(0)
        with torch.inference_mode():
            image = pipe(prompt, num_inference_steps=SMOKE_STEPS, generator=generator).images[0]
    except Exception as exc:
        raise Refused(
            "smoke_failed",
            f"The test image could not be made with this adapter ({type(exc).__name__}: {exc}).",
            "Run the bundle again; if it fails again, export a new bundle.",
        ) from exc
    extrema = image.convert("L").getextrema()
    if extrema[0] == extrema[1]:
        raise Refused(
            "smoke_failed",
            "The test image is one flat colour: the adapter breaks the model.",
            "Export a new bundle with a lower learning rate and train again.",
        )
    return pipe, image, time.monotonic() - started


def _register(
    run: StageRun,
    row: RemoteRun,
    split_id: str,
    folder: Path,
    result: Any,
    local_val: float,
    size: int,
) -> str:
    """Rule 14: an adapter version in the lineage a local run of this split would use."""
    base = get_model(str(row.config.get("base", "sd-1.5")))
    base_model = f"{base.name}@{base.revision}"
    model_dir = local_path(models_dir(run.data_dir), base.name)
    ctx = run.ctx
    with Session(run.engine) as session, session.begin():
        version = registry.get_version(session, split_id)
        dataset = session.get(Dataset, version.dataset_id)
        assert dataset is not None
        lineage = store.ensure_lineage(
            session,
            model_spec={"name": "lora", "base": base.name, "revision": base.revision},
            dataset_id=dataset.id,
            dataset_slug=dataset.slug,
            input_shape=[],
            classes=[],
            parameters=0,
            task="image_generation",
            name="SD 1.5 · LoRA",  # ADR-0015 Addendum B rule 2
        )
        parent = store.base_of(session, lineage.id)
        if parent is None:
            parent = store.add_base(
                session,
                lineage=lineage,
                version_id=store.new_version_id(),
                job_id=ctx.job_id,
                dataset_version_id=split_id,
                config={"base": base.name, "revision": base.revision},
                config_hash=base_model,
                weights_bytes=base.weights_bytes,
                note=f"The pulled {base.display}, referenced, not copied (REG-1.3)",
                pulled=(base_model, model_dir.relative_to(run.data_dir).as_posix()),
            )
        version_id = store.new_version_id()
        target = run.data_dir / store.version_folder(lineage.id, version_id)
        partial = target.with_name(target.name + ".part")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(folder / name, partial / name)
        history = [*result.history]
        (partial / "run.json").write_text(
            json.dumps(
                {
                    "version_id": version_id,
                    "base_model": base_model,
                    "licence": LICENCE,
                    "config": row.config,
                    "remote_run_id": row.id,
                    "remote": result.model_dump(mode="json"),
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(partial, target)
        weights = sum(p.stat().st_size for p in target.iterdir())
        metrics = {
            "val_loss": round(local_val, 6),
            "base_val_loss": result.base_val_loss,
            "remote_val_loss": result.val_loss,
            "remote_val_history": "reported by the remote run",
            "steps": result.steps,
            "adapter_bytes": weights,
            "gpu": result.gpu,
            "remote_seconds": result.seconds,
            "upload_bytes": size,
        }
        made = store.record_run(
            session,
            lineage_id=lineage.id,
            job_id=ctx.job_id,
            state="trained",
            parent_version_id=str(row.config.get("init_from") or parent.id),
            dataset_version_id=split_id,
            config=row.config,
            config_hash=config_hash(row.config),
            history=history,
            metrics=metrics,
            version_id=version_id,
            weights_bytes=weights,
            trained_at=utc_now(),
            adapter_of=base_model,
        )
        made.remote_run_id = row.id
        live = session.get(RemoteRun, row.id)
        assert live is not None
        live.state = "imported"
        live.version_id = version_id
        live.imported_at = utc_now()
        live.refusal = None
        live.import_job_id = ctx.job_id
    return version_id


def run_import(run: StageRun) -> StageResult:
    import torch

    from stratal.image.encode_stage import split_rows
    from stratal.image.lora_train import validation_loss

    config = ImportStageConfig.model_validate(run.config)
    ctx = run.ctx
    upload = run.data_dir / config.upload
    if config.source == "drop_folder":
        ctx.emit(
            stage=STAGE,
            substage="pickup",
            message=f"Picked up from the drop folder: {config.dropped}",
        )
    with Session(run.engine) as session:
        row = session.get(RemoteRun, config.remote_run_id)
        if row is None:
            raise BundleInvalid("unknown_bundle", f"No remote run {config.remote_run_id}.")
        session.expunge(row)
    if row.dataset_version_id is None:
        raise BundleInvalid(
            "unknown_bundle",
            f"{row.id}'s split version was deleted, so its result cannot be checked.",
            "Export a new bundle from a split that exists.",
        )
    split_id: str = row.dataset_version_id
    base = get_model(str(row.config.get("base", "sd-1.5")))
    model_dir = local_path(models_dir(run.data_dir), base.name)
    expected = Expected(
        bundle_id=row.id,
        already_imported=row.state == "imported",
        rank=int(row.config["rank"]),
        alpha=int(row.config["alpha"]),
        target_modules=list(modules_for(list(row.config.get("target_modules") or ["attention"]))),
        base_model=f"{base.name}@{base.revision}",
    )
    work = upload.with_name(f".{upload.stem}.d")
    shutil.rmtree(work, ignore_errors=True)
    report = _Checks(run).report
    current = CHECKS[0]
    try:
        report(current, "checking", "")
        infos = checks.check_zip(upload)
        report(current, "passed", f"{len(infos)} entries")
        current = "unexpected_file"
        found = checks.check_files(infos)
        checks.extract(upload, found, work)
        report(current, "passed", ", ".join(sorted(found)))
        current = "not_safetensors"
        tensors = checks.read_weights(work / "adapter_model.safetensors")
        report(current, "passed", f"{len(tensors)} tensors")
        current = "unknown_bundle"
        result = checks.check_result(work, expected)
        report(current, "passed", row.id)
        current = "config_mismatch"
        checks.check_config(work, expected)
        report(current, "passed", f"rank {expected.rank}, alpha {expected.alpha}")
        current = "shape_mismatch"
        checks.check_shapes(
            tensors,
            checks.expected_shapes(model_dir / "unet", expected.rank, expected.target_modules),
        )
        report(
            current, "passed", f"{len(tensors)} tensors fit SD 1.5's UNet at rank {expected.rank}"
        )
        current = "bad_values"
        checks.check_values(tensors)
        dtypes = sorted({str(t.dtype).removeprefix("torch.") for t in tensors.values()})
        report(current, "passed", f"{', '.join(dtypes)}, no NaN or Inf")
        current = "smoke_failed"
        prompt = split_rows(run, split_id).validation[0].caption
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            pipe, image, seconds = _smoke(model_dir, work, prompt)
            smoke = run.data_dir / "jobs" / ctx.job_id / "samples" / "smoke"
            smoke.mkdir(parents=True, exist_ok=True)
            image.save(smoke / "0.png")
            (smoke / "prompts.json").write_text(json.dumps([prompt]), encoding="utf-8")
            report(current, "passed", f"one image in {seconds:.1f} s, not blank")
            validation = _validation_set(run, split_id, base, model_dir)
            from diffusers import DDPMScheduler

            opened = SimpleNamespace(
                unet=pipe.unet, noise=DDPMScheduler.from_pretrained(model_dir / "scheduler")
            )
            local_val = validation_loss(opened, validation, seed=int(row.config["seed"]))
            del pipe, opened
            torch.cuda.empty_cache()
    except Refused as refused:
        report(current, "failed", refused.detail)
        with Session(run.engine) as session, session.begin():
            live = session.get(RemoteRun, row.id)
            if live is not None:
                live.refusal = {
                    "reason": refused.reason,
                    "detail": refused.detail,
                    "suggested_action": refused.action,
                    "source": config.source,
                    "dropped": config.dropped,
                }
                if live.state != "imported":
                    live.state = "refused"
                live.import_job_id = ctx.job_id
        shutil.rmtree(work, ignore_errors=True)
        upload.unlink(missing_ok=True)
        raise BundleInvalid(refused.reason, refused.detail, refused.action) from refused
    ctx.emit(
        stage=STAGE,
        substage="validate",
        message=f"Validation loss {local_val:.4f} here, {result.val_loss:.4f} reported by the "
        f"remote run on a {result.gpu} (base {result.base_val_loss:.4f})",
        metrics={"val_loss": round(local_val, 6), "remote_val_loss": result.val_loss},
    )
    size = upload.stat().st_size
    version_id = _register(run, row, split_id, work, result, local_val, size)
    shutil.rmtree(work, ignore_errors=True)
    upload.unlink(missing_ok=True)
    metrics: dict[str, MetricValue] = {
        "model_version_id": version_id,
        "remote_run_id": row.id,
        "val_loss": round(local_val, 6),
        "remote_val_loss": result.val_loss,
        "base_val_loss": result.base_val_loss,
        "gpu": result.gpu,
    }
    ctx.emit(
        stage=STAGE,
        substage="finish",
        message=f"Registered {version_id}: adapter trained remotely on a {result.gpu} ({row.id})",
        metrics=metrics,
    )
    return StageResult(metrics=metrics)
