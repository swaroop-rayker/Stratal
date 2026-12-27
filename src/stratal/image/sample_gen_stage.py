# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, transformers, and safetensors exist only in worker images.
"""Short GPU job for reproducible sampling from trained GAN/DiT/UNet models (IMG-1.5, ADR-0032 §4).

Process exit releases 100% of VRAM (RUN-1.4) and keeps the long-lived ``inference``
container inside its 1,800 MiB memory cap (NFR-2).
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.db.models import Generation, ModelVersion
from stratal.image.config import SEED_MAX
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun

STAGE = "sample_gen"
VRAM_FRACTION = 0.85
MB = 2**20
GenSampler = Literal["gan", "ddpm", "ddim", "euler", "heun"]


class SampleGenRequest(BaseModel):
    """``POST /models/{version_id}/sample`` request body (IMG-1.5)."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=4, ge=1, le=16)
    seed: int | None = Field(default=None, ge=0, le=SEED_MAX)
    sampler: GenSampler | None = Field(
        default=None,
        description="Defaults to 'gan' for GAN, 'euler' for flow, 'ddim' for epsilon/v.",
    )
    steps: int = Field(default=25, ge=1, le=200)
    guidance_scale: float = Field(default=3.5, ge=1.0, le=15.0)
    class_label: str | None = Field(default=None, max_length=256)
    prompt: str = Field(default="", max_length=1000)
    use_ema: bool = Field(default=True)
    session_id: str | None = Field(default=None)


class SampleGenStageConfig(BaseModel):
    """Resolved ``sample_gen`` stage config (all defaults & seed materialized, NFR-4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str
    model_version_id: str
    count: int
    seed: int
    sampler: GenSampler
    steps: int
    guidance_scale: float
    class_label: str | None = None
    prompt: str = ""
    use_ema: bool = True


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.part")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _encode_single_prompt(data_dir: Path, prompt: str, xdim: int, device: str) -> tuple[Any, Any]:
    """Encode prompt + empty uncond prompt with pulled CLIP text encoder, then unload it."""
    import torch
    from transformers import CLIPTextModel, CLIPTokenizerFast

    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.status import models_dir

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if xdim == 512:
        clip_dir = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")
        tok = CLIPTokenizerFast.from_pretrained(str(clip_dir), local_files_only=True)
        txt = CLIPTextModel.from_pretrained(
            str(clip_dir), torch_dtype=dtype, local_files_only=True
        ).to(device)
    else:
        sd_dir = local_path(models_dir(data_dir), "sd-1.5")
        tok = CLIPTokenizerFast.from_pretrained(str(sd_dir / "tokenizer"), local_files_only=True)
        txt = CLIPTextModel.from_pretrained(
            str(sd_dir / "text_encoder"),
            torch_dtype=dtype,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True,
        ).to(device)
    txt.eval()
    try:
        toks = tok(
            [prompt, ""], padding="max_length", truncation=True, max_length=77, return_tensors="pt"
        )
        with torch.no_grad():
            embs = txt(input_ids=toks["input_ids"].to(device)).last_hidden_state.float()
        return embs[0:1].cpu(), embs[1:2].cpu()
    finally:
        del txt, tok
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def sample_images_from_version(
    data_dir: Path,
    weights_folder: Path,
    *,
    count: int,
    seed: int,
    sampler: GenSampler,
    steps: int,
    guidance_scale: float,
    class_label: str | None = None,
    prompt: str = "",
    use_ema: bool = True,
    device: str | None = None,
    on_step: Any = None,
) -> list[tuple[int, Any]]:
    """Generate ``count`` deterministic RGB PIL images as ``[(item_seed, PIL.Image), ...]``."""
    import torch
    from safetensors.torch import load_file

    from stratal.build.arch_templates import spec_input_shapes
    from stratal.build.compile_v2 import (
        compile_gan_pair,
        compile_graph_v2,
        strip_frozen_vae_for_latent_training,
    )
    from stratal.build.spec_v2 import GraphSpecV2
    from stratal.train.diffusion import (
        NoiseSchedule,
        PredictionKind,
        ScheduleKind,
        sample_ddim,
        sample_ddpm,
        sample_flow_ode,
    )
    from stratal.train.gen_train import _decode_latents_with_vae, _tensor_to_pil_list

    meta = json.loads((weights_folder / "model.json").read_text(encoding="utf-8"))
    family = str(meta.get("gen_family", ""))
    gen_cfg = dict(meta.get("gen_config") or {})
    classes: list[str] = list(meta.get("classes") or [])
    spec = GraphSpecV2.model_validate(meta["spec"])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    ema_file = weights_folder / "ema.safetensors"
    model_file = weights_folder / "model.safetensors"
    use_ema_file = use_ema and ema_file.is_file()

    if family == "gan":
        nz = int(gen_cfg.get("nz", 128))
        cond = str(gen_cfg.get("cond", "none"))
        g_mod, _ = compile_gan_pair(spec, spec_input_shapes(spec))
        if use_ema_file:
            g_mod.load_state_dict(load_file(str(ema_file), device="cpu"))
        else:
            all_t = load_file(str(model_file), device="cpu")
            g_mod.load_state_dict({k[2:]: v for k, v in all_t.items() if k.startswith("g.")})
        g_mod = g_mod.to(dev).eval()
        zs = [
            torch.randn(1, nz, generator=torch.Generator().manual_seed(seed + i))
            for i in range(count)
        ]
        z_batch = torch.cat(zs, dim=0).to(dev)
        g_in: dict[str, torch.Tensor] = {"z": z_batch}
        if cond == "class":
            cls_idx = classes.index(class_label) if (class_label in classes) else 0
            g_in["label"] = torch.full((count, 1), cls_idx, dtype=torch.long, device=dev)
        with torch.no_grad():
            imgs = g_mod(g_in)["generated"].cpu()
        del g_mod
        if on_step is not None:
            on_step(1, 1)
        pils = _tensor_to_pil_list(imgs)
        return [(seed + i, im) for i, im in enumerate(pils)]

    if family in ("dit", "unet"):
        space = str(gen_cfg.get("space", "latent"))
        cond = str(gen_cfg.get("cond", "none"))
        xdim = int(gen_cfg.get("xdim", 512))
        pred: PredictionKind = str(gen_cfg.get("pred", "epsilon"))  # type: ignore[assignment]
        sched_kind: ScheduleKind = str(gen_cfg.get("schedule", "linear"))  # type: ignore[assignment]
        num_steps = int(gen_cfg.get("steps", 1000))
        num_classes = int(gen_cfg.get("classes", 10))
        has_null_class = False
        for n in spec.nodes:
            if n.layer is not None and getattr(n.layer, "type", None) == "class_embedding":
                num_classes = max(1, int(getattr(n.layer, "num_classes", num_classes)))
                has_null_class = bool(getattr(n.layer, "null_class", False))
                break
        null_class_id = num_classes

        # Encode prompt before loading denoiser so CLIP & denoiser never co-reside
        cond_txt: torch.Tensor | None = None
        uncond_txt: torch.Tensor | None = None
        if cond == "text":
            c_e, u_e = _encode_single_prompt(data_dir, prompt, xdim, dev)
            cond_txt = c_e.to(dev)
            uncond_txt = u_e.to(dev)

        train_spec = (
            strip_frozen_vae_for_latent_training(spec)
            if family == "dit" and space == "latent"
            else spec
        )
        in_shapes = spec_input_shapes(train_spec)
        x_key = "x" if "x" in train_spec.inputs else "image"
        net = compile_graph_v2(train_spec, in_shapes)
        w_file = ema_file if use_ema_file else model_file
        net.load_state_dict(load_file(str(w_file), device="cpu"))
        net = net.to(dev).eval()

        schedule = NoiseSchedule(num_steps=num_steps, kind=sched_kind)
        c_shape = in_shapes[x_key].dims
        out_tensors: list[torch.Tensor] = []

        lbl_t: torch.Tensor | None = None
        null_lbl: torch.Tensor | None = None
        if cond == "class":
            cls_idx = (classes.index(class_label) if (class_label in classes) else 0) % num_classes
            lbl_t = torch.full((1, 1), cls_idx, dtype=torch.long, device=dev)
            if has_null_class:
                null_lbl = torch.full((1, 1), null_class_id, dtype=torch.long, device=dev)

        def _make_fn(lbl_arg: torch.Tensor | None, txt_arg: torch.Tensor | None) -> Any:
            def _fn(xt: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
                inp: dict[str, torch.Tensor] = {x_key: xt, "timestep": t_in}
                if lbl_arg is not None:
                    inp["label"] = lbl_arg
                if txt_arg is not None:
                    inp["context"] = txt_arg
                return net(inp)["noise"]

            return _fn

        cond_fn = _make_fn(lbl_t, cond_txt)
        can_cfg = (cond == "text" and uncond_txt is not None) or (
            cond == "class" and null_lbl is not None
        )
        uncond_fn = _make_fn(null_lbl, uncond_txt) if can_cfg else None
        eff_cfg = guidance_scale if uncond_fn is not None else 1.0

        for i in range(count):
            gen = torch.Generator(device=dev).manual_seed(seed + i)

            def _prog(done: int, tot: int, _idx: int = i) -> None:
                if on_step is not None:
                    on_step(_idx * tot + done, count * tot)

            if sampler in ("euler", "heun") or pred == "flow":
                method: Literal["euler", "heun"] = "heun" if sampler == "heun" else "euler"
                sample_t = sample_flow_ode(
                    cond_fn,
                    (1, *c_shape),
                    steps=steps,
                    method=method,
                    guidance_scale=eff_cfg,
                    uncond_model_fn=uncond_fn,
                    generator=gen,
                    device=dev,
                    on_step=_prog,
                )
            elif sampler == "ddpm":
                sample_t = sample_ddpm(
                    cond_fn,
                    (1, *c_shape),
                    schedule=schedule,
                    pred=pred,
                    steps=steps,
                    guidance_scale=eff_cfg,
                    uncond_model_fn=uncond_fn,
                    generator=gen,
                    device=dev,
                    on_step=_prog,
                )
            else:
                sample_t = sample_ddim(
                    cond_fn,
                    (1, *c_shape),
                    schedule=schedule,
                    pred=pred,
                    steps=steps,
                    guidance_scale=eff_cfg,
                    uncond_model_fn=uncond_fn,
                    generator=gen,
                    device=dev,
                    on_step=_prog,
                )
            out_tensors.append(sample_t.cpu())

        # Unload denoiser BEFORE loading SD 1.5 VAE decoder (ADR-0032 rule 7)
        del net
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

        stacked = torch.cat(out_tensors, dim=0)
        if space == "latent":
            stacked = _decode_latents_with_vae(data_dir, stacked, dev)
        pils = _tensor_to_pil_list(stacked)
        return [(seed + i, im) for i, im in enumerate(pils)]

    raise StratalError(f"Model in {weights_folder} is not a generative model (family={family!r}).")


def run_sample_gen(run: StageRun) -> StageResult:
    """Execute one ``sample_gen`` stage and record PNGs in ``generations`` (IMG-1.5)."""
    import torch

    config = SampleGenStageConfig.model_validate(run.config)
    ctx = run.ctx

    with Session(run.engine) as session:
        ver = session.get(ModelVersion, config.model_version_id)
        if ver is None or ver.weights_status != "present" or not ver.weights_path:
            raise StratalError(
                f"Model version {config.model_version_id} has no weights on disk.",
                suggested_action="Choose a trained generative model with present weights.",
            )
        weights_folder = run.data_dir / str(ver.weights_path)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.monotonic()

    def _body() -> tuple[list[tuple[int, Any]], float]:
        if dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            torch.cuda.reset_peak_memory_stats()
        items = sample_images_from_version(
            run.data_dir,
            weights_folder,
            count=config.count,
            seed=config.seed,
            sampler=config.sampler,
            steps=config.steps,
            guidance_scale=config.guidance_scale,
            class_label=config.class_label,
            prompt=config.prompt,
            use_ema=config.use_ema,
            device=dev,
            on_step=lambda d, t: ctx.emit(
                stage=STAGE,
                substage="sample",
                message=f"Sampling {config.count} image(s) · step {d}/{t} ({config.sampler})",
                step=d,
                total=t,
            ),
        )
        peak = round(torch.cuda.max_memory_reserved() / MB, 1) if dev == "cuda" else 0.0
        return items, peak

    if dev == "cuda":
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            items, peak_mb = _body()
    else:
        items, peak_mb = _body()

    out_dir = run.data_dir / "generated" / config.generation_id
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for idx, (item_seed, im) in enumerate(items):
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        data = buf.getvalue()
        fpath = out_dir / f"{idx}.png"
        _atomic_write(fpath, data)
        files.append(
            {
                "n": idx,
                "path": f"generated/{config.generation_id}/{idx}.png",
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "seed": item_seed,
            }
        )

    seconds = round(time.monotonic() - started, 2)
    with Session(run.engine) as session, session.begin():
        row = session.get(Generation, config.generation_id)
        if row is not None:
            row.files = files
            row.seconds = seconds
            row.peak_vram_reserved_mb = peak_mb

    ctx.emit(
        stage=STAGE,
        substage="done",
        message=f"Generated {len(files)} image(s) in {seconds}s",
        metrics={"images": len(files), "seconds": seconds, "peak_vram_reserved_mb": peak_mb},
    )
    return StageResult(
        metrics={
            "generation_id": config.generation_id,
            "images": len(files),
            "seconds": seconds,
            "peak_vram_reserved_mb": peak_mb,
        }
    )
