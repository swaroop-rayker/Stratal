# pyright: basic, reportMissingImports=false
# PyTorch, diffusers and PEFT are installed only in the GPU image.
"""The ``generate`` stage: one request's images with SD 1.5 (IMG-1.1, ADR-0026 rules 1 to 7).

It loads the fp16 pipeline offline (the allow-listed, pulled ``sd-1.5``; DPM-Solver++; no
safety checker), applies the adapter if the request names one, calls the owner's
:func:`~stratal.image.generate.generate_batches` once, and writes each image as a PNG in
``generated/<generation_id>/<n>.png``, recording them in the ``generations`` row. The
process exits after the stage, which gives the card back (ADR-0006 rule 1).
"""

import hashlib
import json
import os
import resource
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import StratalError, ValidationFailed
from stratal.db.models import Generation, ModelVersion
from stratal.image.config import GenerateStageConfig, vram_estimate_mb
from stratal.image.generate import GeneratedImage, GenerationSpec, generate_batches
from stratal.label.models import ModelInfo
from stratal.pretrained.catalog import get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun

STAGE = "generate"
VRAM_FRACTION = 0.85
MB = 2**20
GenerateFn = Callable[..., list[GeneratedImage]]


def generated_dir(data_dir: Path, generation_id: str) -> Path:
    return data_dir / "generated" / generation_id


@dataclass(frozen=True)
class Adapter:
    version_id: str
    folder: Path
    lineage_name: str | None


def check_adapter(session: Session, data_dir: Path, version_id: str, base: str) -> Adapter:
    """ADR-0015 Addendum B rule 5: a trained adapter, its weights present, on this exact base."""
    from stratal.db.models import ModelLineage

    model = get_model(base)
    wanted = f"{model.name}@{model.revision}"
    version = session.get(ModelVersion, version_id)
    problem: str | None = None
    if version is None:
        problem = f"There is no model version {version_id}."
    elif version.weights_kind != "adapter":
        problem = f"{version_id} is not an adapter (its weights are {version.weights_kind})."
    elif version.base_model != wanted:
        problem = (
            f"{version_id} was trained on {version.base_model}; this generation uses {wanted}."
        )
    elif version.state != "trained" or version.weights_status != "present":
        problem = (
            f"{version_id} has no trained weights ({version.state}, {version.weights_status})."
        )
    if problem is not None or version is None:
        raise ValidationFailed(
            problem or f"There is no model version {version_id}.",
            suggested_action="Choose a trained LoRA of SD 1.5 on its page (Models).",
            errors=[],
        )
    lineage = session.get(ModelLineage, version.lineage_id)
    return Adapter(
        version_id, data_dir / str(version.weights_path), lineage.name if lineage else None
    )


class _Pipeline:
    """The loaded pipeline as the VRAM manager's model: ``info`` and ``close``."""

    def __init__(self, pipe: Any, info: ModelInfo) -> None:
        self.pipe = pipe
        self._info = info

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        import gc

        import torch

        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_pipeline(model_dir: Path, adapter: Adapter | None) -> Any:
    """SD 1.5 in fp16 from its pulled folder, offline, with DPM-Solver++ (rules 2 and 4) and
    the adapter's LoRA on its UNet (rule 6)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir,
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
    if adapter is not None:
        load_adapter(pipe.unet, adapter.folder)
    return pipe.to("cuda")


def load_adapter(unet: Any, folder: Path) -> None:
    """PEFT's LoRA from ``adapter_config.json`` and ``adapter_model.safetensors``, read through
    the safetensors-only reader (NFR-8); a key that does not fit refuses the adapter."""
    import torch
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict

    from stratal.train.weights import read_tensors

    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    lora = LoraConfig(
        r=int(config["r"]),
        lora_alpha=int(config["lora_alpha"]),
        target_modules=list(config["target_modules"]),
        init_lora_weights=False,
    )
    unet.add_adapter(lora)
    tensors = read_tensors(
        folder / "adapter_model.safetensors",
        suggested_action="Train the LoRA again: its weights file cannot be read.",
    )
    result = set_peft_model_state_dict(unet, {k: v.to(torch.float16) for k, v in tensors.items()})
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise StratalError(
            f"The adapter in {folder.name} has {len(unexpected)} weights this UNet does not have "
            f"(first: {unexpected[0]}).",
            suggested_action="Use an adapter trained on SD 1.5 by Stratal.",
        )


def anon_mb() -> float:
    """This process's own memory (``RssAnon``), in MiB: not the weights' page cache, which
    the container's figure also counts (ADR-0014 Addendum B rule 19, ADR-0026 rule 32)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def atomic_write_bytes(path: Path, data: bytes) -> None:
    staging = path.with_name(f".{path.name}.part")
    with staging.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)


def save_images(folder: Path, images: list[GeneratedImage]) -> list[dict[str, Any]]:
    """Each image as a PNG, written atomically; its name, hash and size for the row."""
    import io

    folder.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for item in images:
        buffer = io.BytesIO()
        item.image.save(buffer, format="PNG")
        data = buffer.getvalue()
        path = folder / f"{item.index}.png"
        atomic_write_bytes(path, data)
        files.append(
            {
                "n": item.index,
                "path": f"generated/{folder.name}/{path.name}",
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "seed": item.seed,
            }
        )
    return files


def run_generate(run: StageRun, generate: GenerateFn = generate_batches) -> StageResult:
    """Run one ``generate`` stage. ``generate`` is the owner's unit; tests may pass a fake."""
    import torch

    from stratal.label.hf import TorchGpu
    from stratal.label.vram import VramManager

    config = GenerateStageConfig.model_validate(run.config)
    ctx = run.ctx
    base = get_model(config.base)
    model_dir = local_path(models_dir(run.data_dir), config.base)
    with Session(run.engine) as session:
        adapter = (
            check_adapter(session, run.data_dir, config.adapter_version_id, config.base)
            if config.adapter_version_id
            else None
        )
    spec = GenerationSpec(
        prompt=config.prompt,
        negative_prompt=config.negative_prompt,
        seed=config.seed,
        images=config.images,
        steps=config.steps,
        guidance=config.guidance,
        size=config.size,
    )
    name = base.display.split(" (")[0] + " (fp16)"
    if adapter is not None:
        name += f" + LoRA {adapter.lineage_name or adapter.version_id}"
    started = time.monotonic()
    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        manager = VramManager(TorchGpu(), sink=ctx, stage=STAGE)
        info = ModelInfo(base.name, base.revision, name, "fp16")
        loaded = manager.load(
            lambda: _Pipeline(load_pipeline(model_dir, adapter), info),
            name=name,
            estimate_mb=vram_estimate_mb(config.images),
        )
        load_s = time.monotonic() - started
        try:
            words = "1 image" if spec.images == 1 else f"{spec.images} images"

            def on_step(done: int, total: int) -> None:
                ctx.emit(
                    stage=STAGE,
                    substage="denoise",
                    message=f"{words} · step {done} of {total}",
                    step=done,
                    total=total,
                )

            images = generate(loaded.pipe, spec, on_step=on_step, should_stop=ctx.should_stop)
            if not images:
                ctx.raise_if_cancelled()
            peak_mb = torch.cuda.max_memory_reserved() / MB
            peak_anon = anon_mb()
        finally:
            manager.unload()
    files = save_images(generated_dir(run.data_dir, config.generation_id), images)
    seconds = time.monotonic() - started
    with Session(run.engine) as session, session.begin():
        row = session.get(Generation, config.generation_id)
        if row is not None:
            row.files = files
            row.seconds = round(seconds, 2)
            row.peak_vram_reserved_mb = round(peak_mb, 1)
            row.details = {
                **(row.details or {}),
                "load_s": round(load_s, 2),
                "cold_start": True,
                "adapter": adapter.lineage_name if adapter is not None else None,
            }
    ctx.emit(
        stage=STAGE,
        substage="saved",
        message=f"Saved {len(files)} image(s) in {seconds:.1f} s (load {load_s:.1f} s), "
        f"VRAM peak {peak_mb / 1024:.1f} GB",
        metrics={"images": len(files), "seconds": round(seconds, 2)},
    )
    return StageResult(
        metrics={
            "images": len(files),
            "seconds": round(seconds, 2),
            "load_s": round(load_s, 2),
            "peak_vram_reserved_mb": round(peak_mb, 1),
            "peak_anon_mb": round(max(peak_anon, anon_mb()), 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        }
    )
