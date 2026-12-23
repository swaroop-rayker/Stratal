# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and bitsandbytes are installed only in the GPU image.
"""The ``lora`` stage: an image LoRA of SD 1.5 on the encoded split (IMG-1.2, ADR-0026 rules
12 to 21; ADR-0015 Addendum B).

It opens the UNet with its LoRA (the owner's :class:`LoraTrainingState`), measures the base's
fixed validation loss, then trains with :func:`train_lora_steps` in chunks that end at the
next validation, sample or checkpoint boundary. A pause writes a checkpoint and stops; a
resume or a retry after a kill continues from it, replaying the missed steps exactly
(rule 13). At the end: the validation loss, four samples, and an ``adapter`` version on the
pulled SD 1.5, holding only the LoRA's files.
"""

import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import GpuOom, StratalError
from stratal.data import registry
from stratal.db.models import Dataset, ModelVersion
from stratal.image import lora_checkpoint
from stratal.image.encode import load_encoded
from stratal.image.encode_stage import cache_key, cache_path, split_rows
from stratal.image.lora_plan import lr_factor, next_boundary
from stratal.image.lora_state import LoraOutOfMemory, LoraSettings, LoraTrainingState, modules_for
from stratal.image.lora_train import UpdateReport, train_lora_steps, validation_loss
from stratal.label.models import ModelInfo
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import PretrainedModel, get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.context import JobCancelled, JobContext, JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.train import checkpoint as ckpt
from stratal.train.config import LoraStageConfig

STAGE = "lora"
VRAM_FRACTION = 0.85
ESTIMATE_MB = 3400.0
"""The sample step peaks near 3.3 GB (S-15); training alone about 2.1 GB."""
MB = 2**20
PROGRESS_EVERY_S = 1.0
SAMPLES = 4
SAMPLE_STEPS = 25
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
RUN_FILE = "run.json"
LICENCE = "CreativeML OpenRAIL-M (SD 1.5's use restrictions carry to this adapter)"


def anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class _Loaded:
    def __init__(self, state: LoraTrainingState, info: ModelInfo) -> None:
        self.state = state
        self._info = info

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        self.state.close()


class _LoraRun:
    def __init__(self, run: StageRun, config: LoraStageConfig) -> None:
        self.run = run
        self.ctx: JobContext = run.ctx
        self.config = config
        self.hash = config_hash(config.model_dump(mode="json"))
        self.folder = ckpt.checkpoint_dir(run.data_dir, run.ctx.job_id)
        self.samples_dir = run.data_dir / "jobs" / run.ctx.job_id / "samples"
        self.base: PretrainedModel = get_model(config.base)
        self.model_dir = local_path(models_dir(run.data_dir), config.base)
        self.base_model = f"{self.base.name}@{self.base.revision}"
        self.lineage_id = ""
        self.base_id = ""
        self.peak_anon_mb = anon_mb()
        self.parent_folder: Path | None = None
        """Addendum A4: the adapter this run continues, when ``init_from`` is set."""

    # ------------------------------------------------------------------ registry
    def attach_lineage(self) -> None:
        with Session(self.run.engine) as session, session.begin():
            version = registry.get_version(session, self.config.split_version_id)
            dataset = session.get(Dataset, version.dataset_id)
            assert dataset is not None
            spec = {"name": "lora", "base": self.base.name, "revision": self.base.revision}
            lineage = store.ensure_lineage(
                session,
                model_spec=spec,
                dataset_id=dataset.id,
                dataset_slug=dataset.slug,
                input_shape=[],
                classes=[],
                parameters=0,
                task="image_generation",
                name="SD 1.5 · LoRA",  # ADR-0015 Addendum B rule 2
            )
            self.lineage_id = lineage.id
            base = store.base_of(session, lineage.id)
            if base is None:
                base = store.add_base(
                    session,
                    lineage=lineage,
                    version_id=store.new_version_id(),
                    job_id=self.ctx.job_id,
                    dataset_version_id=self.config.split_version_id,
                    config={"base": self.base.name, "revision": self.base.revision},
                    config_hash=self.base_model,
                    weights_bytes=self.base.weights_bytes,
                    note=f"The pulled {self.base.display}, referenced, not copied (REG-1.3)",
                    pulled=(
                        self.base_model,
                        self.model_dir.relative_to(self.run.data_dir).as_posix(),
                    ),
                )
            self.base_id = base.id
            if self.config.init_from:  # Addendum A4, ADR-0028 C3: checked at job creation
                parent = session.get(ModelVersion, self.config.init_from)
                if parent is None or not parent.weights_path or parent.weights_deleted_at:
                    raise StratalError(
                        f"{self.config.init_from}, the adapter to continue, has no weights now.",
                        suggested_action="Start from the base, or from another adapter.",
                    )
                self.parent_folder = self.run.data_dir / parent.weights_path

    def load_parent(self, unet: Any) -> None:
        """A4: the continued adapter's weights, every LoRA tensor of them, in fp32."""
        import torch
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        assert self.parent_folder is not None
        state = load_file(str(self.parent_folder / ADAPTER_FILE), device="cuda")
        state = {k: v.to(torch.float32) for k, v in state.items()}
        result = set_peft_model_state_dict(unet, state)
        missing = [k for k in result.missing_keys if "lora_" in k]
        if result.unexpected_keys or missing:
            raise StratalError(
                f"The adapter {self.config.init_from} does not fit this UNet: "
                f"{len(missing)} LoRA weights missing, {len(result.unexpected_keys)} unexpected.",
                suggested_action="Continue it with its own rank and target modules.",
            )

    def record_partial(self, history: list[dict[str, Any]]) -> None:
        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="partial",
                parent_version_id=self.config.init_from or self.base_id,
                dataset_version_id=self.config.split_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                adapter_of=self.base_model,
            )

    def register(
        self, unet: Any, history: list[dict[str, Any]], metrics: dict[str, MetricValue]
    ) -> str:
        """Write the adapter's files, then mark the version ``trained`` (REG-1.1, REG-1.3)."""
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file

        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            existing = store.run_version(session, self.ctx.job_id)
            version_id = existing.id if existing is not None else store.new_version_id()
            folder = self.run.data_dir / store.version_folder(self.lineage_id, version_id)
            partial = folder.with_name(folder.name + ".part")
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir(parents=True)
            tensors = {
                k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()
            }
            save_file(tensors, str(partial / ADAPTER_FILE))
            adapter_config = {
                "peft_type": "LORA",
                "r": self.config.rank,
                "lora_alpha": self.config.alpha,
                "target_modules": list(modules_for(self.config.target_modules)),
                "init_lora_weights": "gaussian",
                "base_model_name_or_path": self.base_model,
            }
            (partial / ADAPTER_CONFIG).write_text(
                json.dumps(adapter_config, indent=2), encoding="utf-8"
            )
            (partial / RUN_FILE).write_text(
                json.dumps(
                    {
                        "version_id": version_id,
                        "base_model": self.base_model,
                        "licence": LICENCE,
                        "config": self.config.model_dump(mode="json"),
                        "history": history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            shutil.rmtree(folder, ignore_errors=True)
            os.replace(partial, folder)
            size = sum(p.stat().st_size for p in folder.iterdir())
            metrics["adapter_bytes"] = size
            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="trained",
                parent_version_id=self.config.init_from or self.base_id,
                dataset_version_id=self.config.split_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                metrics=dict(metrics),
                version_id=version_id,
                weights_bytes=size,
                trained_at=utc_now(),
                adapter_of=self.base_model,
            )
        return version_id

    def already_registered(self) -> StageResult | None:
        with Session(self.run.engine) as session:
            version = store.run_version(session, self.ctx.job_id)
            if version is None or version.state != "trained" or version.weights_status != "present":
                return None
            metrics: dict[str, MetricValue] = {
                k: v for k, v in (version.metrics or {}).items() if isinstance(v, int | float | str)
            }
        self.remove_checkpoints()
        return StageResult(metrics=metrics)

    def remove_checkpoints(self) -> int:
        freed = ckpt.remove_all(self.folder)
        with Session(self.run.engine) as session, session.begin():
            store.drop_checkpoint(session, self.ctx.job_id)
        return freed

    def checkpoint(
        self, opened: Any, step: int, update: int, total: int, history: list[dict[str, Any]]
    ) -> None:
        started = time.perf_counter()
        meta = lora_checkpoint.save(
            self.folder,
            opened,
            step=step,
            update=update,
            history=history,
            extra={"config_hash": self.hash},
        )
        size = meta.stat().st_size + meta.with_suffix(".safetensors").stat().st_size
        with Session(self.run.engine) as session, session.begin():
            store.record_checkpoint(
                session,
                job_id=self.ctx.job_id,
                lineage_id=self.lineage_id,
                path=meta.relative_to(self.run.data_dir).as_posix(),
                size=size,
                global_step=step,
                epoch=0,
            )
        self.ctx.emit(
            stage=STAGE,
            substage="checkpoint",
            message=f"Step {step:,}/{total:,} · saving adapter ({size / MB:.1f} MB, "
            f"{1000 * (time.perf_counter() - started):.0f} ms)",
            metrics={"checkpoint_mb": round(size / MB, 2), "step": step},
        )

    # ------------------------------------------------------------------ the run
    def execute(self) -> StageResult:
        import torch

        from stratal.label.hf import TorchGpu
        from stratal.label.vram import VramManager

        config = self.config
        path = cache_path(
            self.run.data_dir,
            cache_key(config.split_version_id, self.base.name, self.base.revision, config.size),
        )
        if not path.is_file():
            raise StratalError(
                "The encoded images this run needs are missing (the encode stage's cache).",
                suggested_action="Retry the job: its encode stage makes them again.",
            )
        train, validation, _ = load_encoded(path)
        steps_per_epoch = train.rows // config.batch_size
        total = (steps_per_epoch * config.epochs // config.accumulate) * config.accumulate
        if total == 0:
            raise StratalError(
                f"{train.rows} train rows make no whole update of {config.accumulate} steps of "
                f"{config.batch_size}.",
                suggested_action="Lower accumulate or batch_size, or train on a larger split.",
            )
        prompts = [
            r.caption for r in split_rows(self.run, config.split_version_id).validation[:SAMPLES]
        ]
        self.attach_lineage()
        with gpu_lease(self.run.engine, holder=f"{self.ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            torch.cuda.reset_peak_memory_stats()
            cap_mb = torch.cuda.get_device_properties(0).total_memory * VRAM_FRACTION / MB
            manager = VramManager(TorchGpu(), sink=self.ctx, stage=STAGE)
            settings = LoraSettings(
                rank=config.rank,
                alpha=config.alpha,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                seed=config.seed,
                targets=modules_for(config.target_modules),
                vram_fraction=VRAM_FRACTION,
            )
            state = LoraTrainingState(self.model_dir, settings, batch_size=config.batch_size)
            name = f"base SD 1.5 + LoRA rank {config.rank} on {', '.join(config.target_modules)}"
            if config.init_from:
                name += f", continuing {config.init_from}"
            info = ModelInfo(self.base.name, self.base.revision, name, "fp16")

            def load() -> _Loaded:
                opened = state.open()
                if self.parent_folder is not None:
                    self.load_parent(opened.unet)
                return _Loaded(state, info)

            try:
                manager.load(load, name=name, estimate_mb=ESTIMATE_MB)
            except LoraOutOfMemory as exc:
                raise GpuOom(str(exc), suggested_action=exc.suggestion) from exc
            try:
                return self._train(state, train, validation, total, prompts, cap_mb)
            except LoraOutOfMemory as exc:
                raise GpuOom(str(exc), suggested_action=exc.suggestion) from exc
            finally:
                manager.unload()

    def _train(
        self,
        state: LoraTrainingState,
        train: Any,
        validation: Any,
        total: int,
        prompts: list[str],
        cap_mb: float,
    ) -> StageResult:
        import torch

        config = self.config
        opened = state.opened
        assert opened is not None
        updates_total = total // config.accumulate
        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message="Gradient checkpointing on · fp16 · 8-bit AdamW · "
            f"{opened.trainable_parameters / 1e6:.2f} M trainable parameters · "
            f"{config.epochs} epoch(s), {total:,} steps, {updates_total:,} updates",
            metrics={"trainable_parameters": opened.trainable_parameters, "total_steps": total},
        )
        step = update = 0
        history: list[dict[str, Any]] = []
        latest = lora_checkpoint.latest(self.folder)
        if latest is not None and json.loads(latest.read_text())["config_hash"] == self.hash:
            meta = lora_checkpoint.restore(latest, opened)
            step, update, history = int(meta["step"]), int(meta["update"]), list(meta["history"])
            self.ctx.emit(
                stage=STAGE,
                substage="resume",
                message=f"Resuming at step {step:,} of {total:,} from the checkpoint",
                metrics={"step": step},
            )
        if not history:
            opened.unet.disable_adapters()
            base_val = validation_loss(opened, validation, seed=config.seed)
            if config.sample_every_steps:
                # The base's samples, step 0: SCR-04's slider starts there (SCREENS v8 §3e).
                self._samples(opened, prompts, 0)
            opened.unet.enable_adapters()
            history.append({"step": 0, "val_loss": round(base_val, 6), "base": True})
            self.ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Validation loss of the base: {base_val:.4f} "
                f"({validation.rows} images × 4 timesteps)",
                metrics={"base_val_loss": round(base_val, 6)},
            )
            if config.init_from:  # RUN-1.10.AC4: where the continued adapter starts
                start_val = validation_loss(opened, validation, seed=config.seed)
                history[0]["start_val_loss"] = round(start_val, 6)
                self.ctx.emit(
                    stage=STAGE,
                    substage="validate",
                    message=f"Validation loss of {config.init_from}, the adapter it continues: "
                    f"{start_val:.4f}",
                    metrics={"start_val_loss": round(start_val, 6)},
                )
        base_val = float(history[0]["val_loss"])
        if 0 < step < total:
            # E-037: a pause stops before the work due at its step (the stop is checked
            # first, so it stays quick), so the resume does what that step missed.
            if step % config.validate_every_steps == 0 and history[-1]["step"] != step:
                self._validate(opened, validation, step, history, base_val)
            if (
                config.sample_every_steps
                and step % config.sample_every_steps == 0
                and not (self.samples_dir / f"step-{step:07d}" / "prompts.json").is_file()
            ):
                self._samples(opened, prompts, step)
        last_save = time.monotonic()
        window: list[float] = []
        shown = time.monotonic()

        def on_update(report: UpdateReport) -> None:
            nonlocal shown
            window.append(report.loss)
            now = time.monotonic()
            if now - shown < PROGRESS_EVERY_S and report.step + 1 < total:
                return
            shown = now
            anon = anon_mb()
            self.peak_anon_mb = max(self.peak_anon_mb, anon)
            self.ctx.emit(
                stage=STAGE,
                substage="train",
                message=f"Step {report.step + 1:,}/{total:,} · "
                f"loss {sum(window) / len(window):.4f}",
                step=report.step + 1,
                total=total,
                metrics={
                    "loss": round(sum(window) / len(window), 5),
                    "learning_rate": report.learning_rate,
                    "update_s": round(report.seconds, 3),
                    "vram_headroom_mb": round(cap_mb - torch.cuda.max_memory_reserved() / MB, 1),
                    "rss_anon_mb": round(anon, 1),
                },
            )
            window.clear()

        def lr_at(u: int) -> float:
            return config.learning_rate * lr_factor(
                u, total=updates_total, warmup=config.warmup_steps, schedule=config.schedule
            )

        every = [
            config.validate_every_steps,
            config.sample_every_steps,
            config.checkpoint_every_steps,
        ]
        while step < total:
            end = next_boundary(step, total, config.accumulate, every)
            done = train_lora_steps(
                opened, train, step, end,
                batch_size=config.batch_size, accumulate=config.accumulate, seed=config.seed,
                lr_at=lr_at, on_update=on_update, should_stop=self.ctx.should_stop,
            )  # fmt: skip
            step, update = done.next_step, update + done.updates
            request = self.ctx.stop_request() if done.stopped else None
            if request == "cancel":
                raise JobCancelled(self.ctx.job_id)
            if request == "pause":
                self.checkpoint(opened, step, update, total, history)
                self.record_partial(history)
                self.ctx.emit(
                    stage=STAGE,
                    substage="pause",
                    message=f"Paused at step {step:,} of {total:,}; the checkpoint is kept",
                    step=step,
                    total=total,
                )
                raise JobPaused(self.ctx.job_id)
            if step < total and step % config.validate_every_steps == 0:
                self._validate(opened, validation, step, history, base_val)
            if step < total and config.sample_every_steps and step % config.sample_every_steps == 0:
                self._samples(opened, prompts, step)
            if step < total and (
                step % config.checkpoint_every_steps == 0
                or time.monotonic() - last_save >= config.checkpoint_every_s
            ):
                self.checkpoint(opened, step, update, total, history)
                last_save = time.monotonic()
        final = self._validate(opened, validation, step, history, base_val)
        self._samples(opened, prompts, step)
        metrics: dict[str, MetricValue] = {
            "val_loss": round(final, 6),
            "base_val_loss": round(base_val, 6),
            "steps": total,
            "updates": update,
            "trainable_parameters": opened.trainable_parameters,
            "train_rows": train.rows,
            "validation_rows": validation.rows,
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
            "peak_anon_mb": round(max(self.peak_anon_mb, anon_mb()), 1),
        }
        if history and history[0].get("start_val_loss") is not None:
            metrics["start_val_loss"] = float(history[0]["start_val_loss"])
        version_id = self.register(opened.unet, history, metrics)
        freed = self.remove_checkpoints()
        self.ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Registered {version_id}: adapter "
            f"{int(metrics['adapter_bytes']) / MB:.1f} MB on "
            f"{self.base_model}; validation loss {final:.4f} against the base's {base_val:.4f}; "
            f"checkpoints removed ({freed / MB:.1f} MB)",
            metrics={**metrics, "model_version_id": version_id},
        )
        return StageResult(metrics={**metrics, "model_version_id": version_id})

    def _validate(
        self,
        opened: Any,
        validation: Any,
        step: int,
        history: list[dict[str, Any]],
        base_val: float,
    ) -> float:
        value = validation_loss(opened, validation, seed=self.config.seed)
        history.append({"step": step, "val_loss": round(value, 6)})
        self.ctx.emit(
            stage=STAGE,
            substage="validate",
            message=f"Validation loss {value:.4f} (base {base_val:.4f}) at step {step:,}",
            metrics={
                "val_loss": round(value, 6),
                "base_val_loss": round(base_val, 6),
                "step": step,
            },
        )
        return value

    def _samples(self, opened: Any, prompts: list[str], step: int) -> None:
        """Rule 16: the fixed prompts at this step, with the VAE and text encoder loaded for
        them and freed after, so training holds only the UNet and the LoRA."""
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        if not prompts:
            return
        folder = self.samples_dir / f"step-{step:07d}"
        folder.mkdir(parents=True, exist_ok=True)
        opened.unet.eval()
        pipe = StableDiffusionPipeline.from_pretrained(
            self.model_dir,
            unet=opened.unet,
            dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False,
            feature_extractor=None,
            local_files_only=True,
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.to("cuda")
        pipe.text_encoder.to("cuda")
        try:
            for i, prompt in enumerate(prompts):
                generator = torch.Generator("cuda").manual_seed(self.config.seed + i)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    image = pipe(
                        prompt, num_inference_steps=SAMPLE_STEPS, guidance_scale=7.5,
                        height=self.config.size, width=self.config.size, generator=generator,
                    ).images[0]  # fmt: skip
                image.save(folder / f"{i}.png")
        finally:
            pipe.vae = pipe.text_encoder = None
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
            opened.unet.train()
        (folder / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
        self.ctx.emit(
            stage=STAGE,
            substage="samples",
            message=f"Samples at step {step:,}: {len(prompts)} images",
            metrics={"sample_step": step},
        )


def run_lora(run: StageRun) -> StageResult:
    config = LoraStageConfig.model_validate(run.config)
    training = _LoraRun(run, config)
    finished = training.already_registered()
    if finished is not None:
        return finished
    import resource

    result = training.execute()
    result.metrics["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return result
