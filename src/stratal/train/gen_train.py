# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, and safetensors exist in the worker images.
"""Generative training loops for GAN (RUN-1.17) and DiT/UNet (RUN-1.18, ADR-0032).

Handles:
- GAN alternating G/D training with non-saturating, hinge, and WGAN-GP losses,
  real spectral normalization, generator EMA, fixed-noise sample grids, and exact
  pause/resume checkpoints.
- DiT and UNet diffusion / flow-matching training (epsilon, v, flow) in latent space
  (via gen_encode cache) or pixel space, with class/text CFG dropout, bf16 autocast,
  EMA weights, timestep-quartile validation MSE, decoded preview grids, and exact
  pause/resume checkpoints.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from sqlalchemy.orm import Session
from torch import nn
from torch.utils.data import DataLoader, Dataset

from stratal.build.arch_templates import spec_input_shapes
from stratal.build.compile_v2 import (
    GanPairModule,
    compile_gan_pair,
    compile_graph_v2,
    is_generative_spec,
    strip_frozen_vae_for_latent_training,
)
from stratal.build.spec_v2 import GraphSpecV2
from stratal.core.errors import GpuOom, StratalError
from stratal.data import registry
from stratal.db.models import Dataset as DatasetRow
from stratal.db.models import Job as JobRow
from stratal.image.gen_encode_stage import (
    VAE_SCALE,
    gen_cache_key,
    gen_cache_path,
    load_gen_encoded,
)
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.context import JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED
from stratal.train import checkpoint as ckpt
from stratal.train import weights
from stratal.train.config import TrainConfig
from stratal.train.diffusion import (
    NoiseSchedule,
    PredictionKind,
    ScheduleKind,
    diffusion_training_loss,
    sample_ddim,
    sample_flow_ode,
)
from stratal.train.gan_losses import (
    GanLossKind,
    discriminator_loss,
    generator_loss,
    gradient_penalty,
)

STAGE = "train"
VRAM_FRACTION = 0.85
MB = 2**20
PROGRESS_EVERY_S = 2.0


# ------------------------------------------------------------------ Helpers


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "gpu":
        raise StratalError(
            "GPU training requested but CUDA is not available.",
            suggested_action="Run with device='cpu' or check GPU passthrough.",
        )
    return "cpu"


def _update_ema(ema_mod: nn.Module, src_mod: nn.Module, decay: float, step: int = 0) -> None:
    eff = min(decay, (1.0 + step) / (10.0 + step)) if step > 0 else decay
    with torch.no_grad():
        for p_ema, p_src in zip(ema_mod.parameters(), src_mod.parameters(), strict=True):
            p_ema.data.mul_(eff).add_(p_src.data, alpha=1.0 - eff)
        for b_ema, b_src in zip(ema_mod.buffers(), src_mod.buffers(), strict=True):
            b_ema.data.copy_(b_src.data)


def _tensor_to_pil_list(batch: torch.Tensor) -> list[Image.Image]:
    """Convert ``(N, 3, H, W)`` in ``[-1, 1]`` to RGB PIL images."""
    clean = torch.nan_to_num(batch.detach().float(), nan=0.0, posinf=1.0, neginf=-1.0)
    arr = ((clean.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    arr_np = arr.permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(arr_np[i], mode="RGB") for i in range(arr_np.shape[0])]


def _save_sample_grid(
    samples_dir: Path,
    step: int,
    images: list[Image.Image],
    prompts: list[str],
) -> None:
    """Write ``step-<step:07d>/0.png..k.png``, ``grid.png``, and ``prompts.json``."""
    folder = samples_dir / f"step-{step:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    for idx, im in enumerate(images[:4]):
        p = folder / f"{idx}.png"
        tmp = p.with_name(f".{p.name}.part")
        im.save(tmp, format="PNG")
        os.replace(tmp, p)

    # Assemble square grid (e.g. 4x4 or 2x2)
    n = len(images)
    cols = max(1, math.isqrt(n))
    rows = math.ceil(n / cols)
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    gp = folder / "grid.png"
    gtmp = gp.with_name(".grid.png.part")
    grid.save(gtmp, format="PNG")
    os.replace(gtmp, gp)

    meta_p = folder / "prompts.json"
    mtmp = meta_p.with_name(".prompts.json.part")
    mtmp.write_text(json.dumps(prompts[:4]), encoding="utf-8")
    os.replace(mtmp, meta_p)


def _resolve_input_version_id(run: StageRun) -> str:
    """Resolve the split dataset version ID even when chained after ``gen_encode``."""
    if run.input_version_id is not None:
        return run.input_version_id
    with Session(run.engine) as session:
        job = session.get(JobRow, run.ctx.job_id)
        if job is not None and job.input_version_id is not None:
            return job.input_version_id
    raise StratalError(
        f"Job {run.ctx.job_id} has no input dataset version for generative training.",
        suggested_action="Start training from a dataset split version.",
    )


def _class_embedding_info(spec: GraphSpecV2, default_classes: int) -> tuple[int, bool]:
    """Return ``(num_classes, has_null_class)`` from the spec's ``class_embedding`` node."""
    for n in spec.nodes:
        if n.layer is not None and getattr(n.layer, "type", None) == "class_embedding":
            nc = int(getattr(n.layer, "num_classes", default_classes))
            has_null = bool(getattr(n.layer, "null_class", False))
            return max(1, nc), has_null
    return max(1, default_classes), False


def _decode_latents_with_vae(data_dir: Path, latents: torch.Tensor, device: str) -> torch.Tensor:
    """Temporarily load frozen SD 1.5 VAE decoder, decode latents safely, and free it.

    Uses ``bfloat16`` on CUDA (same exponent range as fp32, avoiding SD 1.5 fp16 VAE NaN
    blackouts) or ``float32`` on CPU/older GPUs.
    """
    from diffusers import AutoencoderKL

    os.environ["HF_HUB_OFFLINE"] = "1"
    sd_dir = local_path(models_dir(data_dir), "sd-1.5")
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    vae = AutoencoderKL.from_pretrained(
        sd_dir / "vae",
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    ).to(device)
    vae.eval()
    try:
        safe_lat = torch.nan_to_num(latents.float(), nan=0.0, posinf=10.0, neginf=-10.0).clamp(
            -10.0, 10.0
        )
        with torch.no_grad():
            imgs = vae.decode(safe_lat.to(device=device, dtype=dtype) / VAE_SCALE).sample
        return torch.nan_to_num(imgs.float().cpu(), nan=0.0, posinf=1.0, neginf=-1.0)
    finally:
        del vae
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ Datasets


class _PixelImageDataset(Dataset):
    """Streams images from BlobStore resized to ``(size, size)`` in ``[-1, 1]``."""

    def __init__(
        self,
        items: list[tuple[Path, int]],
        size: int,
    ) -> None:
        self.items = items
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label_idx = self.items[idx]
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1), label_idx


class _LatentCacheDataset(Dataset):
    """Serves pre-encoded latents (and optional class / text conditioning) from ``gen_encode``."""

    def __init__(
        self,
        latents: torch.Tensor,
        labels: list[int] | None = None,
        text_embs: torch.Tensor | None = None,
    ) -> None:
        self.latents = latents
        self.labels = labels
        self.text_embs = text_embs

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        lat = self.latents[idx].float()
        lbl = self.labels[idx] if self.labels is not None else 0
        txt = (
            self.text_embs[idx].float()
            if self.text_embs is not None
            else torch.zeros(1, dtype=torch.float32)
        )
        return lat, lbl, txt


def _load_split_image_rows(
    run: StageRun, version_id: str
) -> tuple[int, str, list[tuple[Path, int]], list[tuple[Path, int]], list[str]]:
    with Session(run.engine) as session:
        version, _ = registry.manifest_for(session, run.data_dir, version_id)
        ds = session.get(DatasetRow, version.dataset_id)
        assert ds is not None
        rows = list(registry.load_version(session, run.data_dir, version_id))

    blobs = BlobStore(run.data_dir)
    accepted = [r for r in rows if r.get("status") == STATUS_ACCEPTED]
    classes = sorted({str(r["label"]) for r in accepted if r.get("label")})
    c2i = {c: i for i, c in enumerate(classes)}

    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []
    test_items: list[tuple[Path, int]] = []
    for r in sorted(accepted, key=lambda x: str(x["row_key"])):
        sha = str(r.get("derived_sha256") or r.get("sha256") or "")
        if not sha:
            continue
        lbl = c2i.get(str(r.get("label") or ""), 0)
        item = (blobs.path_for(sha), lbl)
        sp = r.get("split")
        if sp == "train":
            train_items.append(item)
        elif sp == "val":
            val_items.append(item)
        elif sp == "test":
            test_items.append(item)

    eval_items = val_items if val_items else test_items
    return ds.id, ds.slug, train_items, eval_items, classes


# ------------------------------------------------------------------ Checkpoints & Registration


def _save_gen_checkpoint(
    folder: Path,
    *,
    tensors: dict[str, torch.Tensor],
    state: dict[str, Any],
) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    w_path = folder / "gen_ckpt.safetensors"
    s_path = folder / "gen_ckpt.json"
    wt = w_path.with_name(".gen_ckpt.safetensors.part")
    st = s_path.with_name(".gen_ckpt.json.part")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(wt))
    os.replace(wt, w_path)
    st.write_text(json.dumps(state), encoding="utf-8")
    os.replace(st, s_path)
    return w_path.stat().st_size + s_path.stat().st_size


def _load_gen_checkpoint(folder: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]] | None:
    w_path = folder / "gen_ckpt.safetensors"
    s_path = folder / "gen_ckpt.json"
    if not (w_path.is_file() and s_path.is_file()):
        return None
    tensors = load_file(str(w_path), device="cpu")
    state = json.loads(s_path.read_text(encoding="utf-8"))
    return tensors, state


def _register_generative_version(
    run: StageRun,
    config: TrainConfig,
    *,
    dataset_version_id: str,
    dataset_id: int,
    dataset_slug: str,
    model: nn.Module,
    ema_model: nn.Module | None,
    gen_family: str,
    gen_config: dict[str, Any],
    classes: list[str],
    history: list[dict[str, Any]],
    metrics: dict[str, MetricValue],
) -> str:
    """Persist safetensors weights (+ optional ema.safetensors) and record trained version."""
    import hashlib

    config_json = config.model_dump(mode="json")
    cfg_hash = hashlib.sha256(
        json.dumps(config_json, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    params_total = sum(p.numel() for p in model.parameters())
    img_sz = int(gen_config.get("image", gen_config.get("size", 64)))
    in_shape = [3, img_sz, img_sz]

    with Session(run.engine) as session, session.begin():
        lineage = store.ensure_lineage(
            session,
            model_spec=config.model.identity(),
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            input_shape=in_shape,
            classes=classes,
            parameters=params_total,
            task="generation",
            name=config.model.display,
        )
        existing_base = store.base_of(session, lineage.id)
        if existing_base is None:
            base_id = store.new_version_id()
            base_folder = run.data_dir / store.version_folder(lineage.id, base_id)
            base_meta = {
                "version_id": base_id,
                "state": "base",
                "gen_family": gen_family,
                "gen_config": gen_config,
                "classes": classes,
                "spec": config.model.graph.model_dump(mode="json") if config.model.graph else None,
            }
            base_bytes = weights.write(base_folder, model, base_meta, None)
            store.add_base(
                session,
                lineage=lineage,
                version_id=base_id,
                job_id=run.ctx.job_id,
                dataset_version_id=dataset_version_id,
                config=config_json,
                config_hash=cfg_hash,
                weights_bytes=base_bytes,
            )
            parent_id = base_id
        else:
            parent_id = existing_base.id

        existing = store.run_version(session, run.ctx.job_id)
        version_id = existing.id if existing is not None else store.new_version_id()
        v_folder = run.data_dir / store.version_folder(lineage.id, version_id)
        meta = {
            "version_id": version_id,
            "state": "trained",
            "gen_family": gen_family,
            "gen_config": gen_config,
            "classes": classes,
            "has_ema": ema_model is not None,
            "spec": config.model.graph.model_dump(mode="json") if config.model.graph else None,
            "history": history,
        }
        size = weights.write(v_folder, model, meta, None)
        if ema_model is not None:
            ema_path = v_folder / "ema.safetensors"
            tmp = ema_path.with_name(".ema.safetensors.part")
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in ema_model.state_dict().items()},
                str(tmp),
            )
            os.replace(tmp, ema_path)
            size += ema_path.stat().st_size

        metrics["weights_bytes"] = size
        store.record_run(
            session,
            lineage_id=lineage.id,
            job_id=run.ctx.job_id,
            state="trained",
            parent_version_id=parent_id,
            dataset_version_id=dataset_version_id,
            config=config_json,
            config_hash=cfg_hash,
            history=history,
            metrics=dict(metrics),
            version_id=version_id,
            weights_bytes=size,
            trained_at=utc_now(),
        )
    return version_id


# ------------------------------------------------------------------ GAN loop (RUN-1.17)


def _eval_d_score(d_mod: Any, lbl_t: Any, x_in: Any) -> Any:
    inp_d: dict[str, Any] = {"image": x_in}
    if lbl_t is not None:
        inp_d["label"] = lbl_t
    return d_mod(inp_d)["score"]


def _train_gan(run: StageRun, config: TrainConfig, spec: GraphSpecV2) -> StageResult:
    version_id = _resolve_input_version_id(run)
    ctx = run.ctx
    t_cfg = dict((spec.template.params if spec.template else None) or {})
    size = int(t_cfg.get("size", 64))
    nz = int(t_cfg.get("nz", 128))
    cond = str(t_cfg.get("cond", "none"))
    loss_kind: GanLossKind = str(t_cfg.get("loss", "hinge"))  # type: ignore[assignment]
    dsteps = max(1, int(t_cfg.get("dsteps", 1)))
    classes_n = int(t_cfg.get("classes", 10))

    dataset_id, dataset_slug, train_items, _val_items, classes = _load_split_image_rows(
        run, version_id
    )
    if not train_items:
        raise StratalError(f"{version_id} has no accepted training images.")

    device = _select_device(config.device)
    _seed_everything(config.seed)
    g_mod, d_mod = compile_gan_pair(spec, spec_input_shapes(spec))
    g_mod = g_mod.to(device)
    d_mod = d_mod.to(device)
    g_ema: nn.Module | None = copy.deepcopy(g_mod).eval() if config.ema_decay > 0.0 else None

    default_b1 = 0.5 if loss_kind == "non-saturating" else 0.0
    default_b2 = 0.999 if loss_kind == "non-saturating" else 0.9
    b1 = config.gan_beta1 if config.gan_beta1 is not None else default_b1
    b2 = config.gan_beta2 if config.gan_beta2 is not None else default_b2
    lr_g = config.learning_rate
    lr_d = config.gan_lr_d if config.gan_lr_d is not None else config.learning_rate

    opt_g = torch.optim.Adam(g_mod.parameters(), lr=lr_g, betas=(b1, b2))
    opt_d = torch.optim.Adam(d_mod.parameters(), lr=lr_d, betas=(b1, b2))

    ds = _PixelImageDataset(train_items, size=size)
    steps_per_epoch = max(1, math.ceil(len(ds) / config.batch_size))
    total_steps = steps_per_epoch * config.epochs

    ckpt_dir = run.data_dir / "jobs" / ctx.job_id / "checkpoints"
    samples_dir = run.data_dir / "jobs" / ctx.job_id / "samples"
    n_preview = 16 if size <= 64 else 4

    z_gen = torch.Generator(device="cpu").manual_seed(config.seed + 999)
    z_fixed = torch.randn(n_preview, nz, generator=z_gen)
    lbl_fixed = (
        torch.arange(n_preview, dtype=torch.long) % max(1, len(classes) or classes_n)
        if cond == "class"
        else None
    )

    start_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    loaded = _load_gen_checkpoint(ckpt_dir)
    if loaded is not None:
        t_dict, s_dict = loaded
        g_mod.load_state_dict({k[2:]: v for k, v in t_dict.items() if k.startswith("g.")})
        d_mod.load_state_dict({k[2:]: v for k, v in t_dict.items() if k.startswith("d.")})
        if g_ema is not None and any(k.startswith("e.") for k in t_dict):
            g_ema.load_state_dict({k[2:]: v for k, v in t_dict.items() if k.startswith("e.")})
        if "z_fixed" in t_dict:
            z_fixed = t_dict["z_fixed"]
        start_epoch = int(s_dict.get("epoch", 0))
        global_step = int(s_dict.get("global_step", 0))
        history = list(s_dict.get("history", []))
        ctx.emit(
            stage=STAGE,
            substage="resume",
            message=f"Resumed GAN from epoch {start_epoch}, step {global_step}",
            step=global_step,
            total=total_steps,
        )

    def _run_body() -> StageResult:
        nonlocal global_step
        last_g = 0.0
        last_d = 0.0
        last_dr = 0.0
        last_df = 0.0
        last_gp = 0.0
        last_ckpt_t = time.monotonic()

        for epoch in range(start_epoch, config.epochs):
            ep_gen = torch.Generator().manual_seed(config.seed + epoch * 10_007)
            loader = DataLoader(
                ds,
                batch_size=config.batch_size,
                shuffle=True,
                generator=ep_gen,
                num_workers=0,
                drop_last=len(ds) >= config.batch_size,
            )
            g_mod.train()
            d_mod.train()
            win_start = time.monotonic()
            win_steps = 0
            win_samples = 0
            n_batches = max(1, len(loader))
            for batch_idx, (real_imgs, real_lbls) in enumerate(loader):
                real_imgs = real_imgs.to(device)
                bsz = real_imgs.shape[0]
                lbl_t = real_lbls.to(device).view(bsz, 1) if cond == "class" else None

                # Discriminator updates
                for _ in range(dsteps):
                    opt_d.zero_grad(set_to_none=True)
                    z = torch.randn(bsz, nz, device=device)
                    g_in: dict[str, torch.Tensor] = {"z": z}
                    if lbl_t is not None:
                        g_in["label"] = lbl_t
                    with torch.no_grad():
                        fake_imgs = g_mod(g_in)["generated"]

                    d_real_in: dict[str, torch.Tensor] = {"image": real_imgs}
                    d_fake_in: dict[str, torch.Tensor] = {"image": fake_imgs.detach()}
                    if lbl_t is not None:
                        d_real_in["label"] = lbl_t
                        d_fake_in["label"] = lbl_t
                    real_logits = d_mod(d_real_in)["score"]
                    fake_logits = d_mod(d_fake_in)["score"]
                    d_res = discriminator_loss(real_logits, fake_logits, kind=loss_kind)
                    d_total = d_res.loss
                    gp_val = 0.0
                    if loss_kind == "wgan-gp":
                        from functools import partial

                        gp_t = gradient_penalty(
                            partial(_eval_d_score, d_mod, lbl_t),
                            real_imgs,
                            fake_imgs.detach(),
                        )
                        d_total = d_total + gp_t
                        gp_val = float(gp_t.detach().item())
                    d_total.backward()
                    opt_d.step()
                    last_d = float(d_total.detach().item())
                    last_dr = d_res.d_real
                    last_df = d_res.d_fake
                    last_gp = gp_val

                # Generator update (freeze D params to save grad compute)
                for p in d_mod.parameters():
                    p.requires_grad_(False)
                opt_g.zero_grad(set_to_none=True)
                z = torch.randn(bsz, nz, device=device)
                g_in = {"z": z}
                if lbl_t is not None:
                    g_in["label"] = lbl_t
                fake_for_g = g_mod(g_in)["generated"]
                d_g_in: dict[str, torch.Tensor] = {"image": fake_for_g}
                if lbl_t is not None:
                    d_g_in["label"] = lbl_t
                g_loss = generator_loss(d_mod(d_g_in)["score"], kind=loss_kind)
                g_loss.backward()
                g_gn = float(torch.nn.utils.clip_grad_norm_(g_mod.parameters(), 1e9).item())
                opt_g.step()
                for p in d_mod.parameters():
                    p.requires_grad_(True)

                last_g = float(g_loss.detach().item())
                global_step += 1
                if g_ema is not None:
                    _update_ema(g_ema, g_mod, config.ema_decay, step=global_step)
                win_steps += 1
                win_samples += bsz
                now_t = time.monotonic()
                if now_t - win_start >= PROGRESS_EVERY_S or batch_idx + 1 == n_batches:
                    elapsed = max(now_t - win_start, 1e-9)
                    ctx.emit(
                        stage=STAGE,
                        substage="train",
                        message=(
                            f"Epoch {epoch + 1}/{config.epochs} · step {batch_idx + 1}/{n_batches}"
                            f" · G {last_g:.4f} · D {last_d:.4f} · lr {config.learning_rate:.1e}"
                        ),
                        step=global_step,
                        total=total_steps,
                        metrics={
                            "epoch": epoch + 1,
                            "loss": round(last_g, 5),
                            "loss_g": round(last_g, 5),
                            "loss_d": round(last_d, 5),
                            "d_real": round(last_dr, 5),
                            "d_fake": round(last_df, 5),
                            "gp": round(last_gp, 5),
                            "learning_rate": round(config.learning_rate, 8),
                            "grad_norm": round(g_gn, 5),
                            "step_ms": round(1000.0 * elapsed / win_steps, 2),
                            "samples_per_s": round(win_samples / elapsed, 1),
                        },
                    )
                    win_start, win_steps, win_samples = now_t, 0, 0
                if ctx.stop_request() == "cancel":
                    ctx.raise_if_cancelled()

                want_pause = ctx.stop_request() == "pause"
                if want_pause or (time.monotonic() - last_ckpt_t >= config.checkpoint_every_s):
                    tensors_out = {
                        **{f"g.{k}": v for k, v in g_mod.state_dict().items()},
                        **{f"d.{k}": v for k, v in d_mod.state_dict().items()},
                        "z_fixed": z_fixed,
                    }
                    if g_ema is not None:
                        tensors_out.update({f"e.{k}": v for k, v in g_ema.state_dict().items()})
                    _save_gen_checkpoint(
                        ckpt_dir,
                        tensors=tensors_out,
                        state={
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "history": history,
                        },
                    )
                    last_ckpt_t = time.monotonic()
                    if want_pause:
                        raise JobPaused(ctx.job_id)

            # End-of-epoch telemetry & fixed-noise sample grid
            row_hist: dict[str, Any] = {
                "epoch": epoch + 1,
                "step": global_step,
                "loss": round(last_g, 5),
                "loss_g": round(last_g, 5),
                "loss_d": round(last_d, 5),
                "d_real": round(last_dr, 5),
                "d_fake": round(last_df, 5),
                "gp": round(last_gp, 5),
            }
            history.append(row_hist)
            ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Epoch {epoch + 1}/{config.epochs}: G {last_g:.4f} · D {last_d:.4f}",
                metrics={
                    "epoch": epoch + 1,
                    "train_loss": round(last_g, 5),
                    "train_d_real": round(last_dr, 5),
                },
            )
            ctx.emit(
                stage=STAGE,
                substage="epoch",
                message=(
                    f"Epoch {epoch + 1}/{config.epochs} · G {last_g:.4f} · D {last_d:.4f} · "
                    f"D(real) {last_dr:.2f} · D(fake) {last_df:.2f}"
                ),
                step=global_step,
                total=total_steps,
                metrics={
                    "loss": round(last_g, 5),
                    "loss_g": round(last_g, 5),
                    "loss_d": round(last_d, 5),
                    "d_real": round(last_dr, 5),
                    "d_fake": round(last_df, 5),
                    "gp": round(last_gp, 5),
                },
            )
            # Sample fixed-noise grid
            eval_g = g_ema if g_ema is not None else g_mod
            eval_g.eval()
            with torch.no_grad():
                p_in: dict[str, torch.Tensor] = {"z": z_fixed.to(device)}
                if lbl_fixed is not None:
                    p_in["label"] = lbl_fixed.to(device).view(-1, 1)
                preview = eval_g(p_in)["generated"]
            pil_imgs = _tensor_to_pil_list(preview)
            _save_sample_grid(
                samples_dir,
                global_step,
                pil_imgs,
                [f"z_{i}" for i in range(len(pil_imgs))],
            )
            ctx.emit(
                stage=STAGE,
                substage="samples",
                message=f"GAN sample grid saved at step {global_step:,}",
                metrics={"sample_step": global_step},
            )

        pair = GanPairModule(g_mod, d_mod)
        final_metrics: dict[str, MetricValue] = {
            "loss": round(last_g, 5),
            "loss_g": round(last_g, 5),
            "loss_d": round(last_d, 5),
            "d_real": round(last_dr, 5),
            "d_fake": round(last_df, 5),
            "gp": round(last_gp, 5),
            "gen_family": "gan",
        }
        mv_id = _register_generative_version(
            run,
            config,
            dataset_version_id=version_id,
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            model=pair,
            ema_model=g_ema,
            gen_family="gan",
            gen_config=t_cfg,
            classes=classes,
            history=history,
            metrics=final_metrics,
        )
        ckpt.remove_all(ckpt_dir.parent)
        final_metrics["model_version_id"] = mv_id
        return StageResult(metrics=final_metrics)

    try:
        if device == "cuda":
            with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
                torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
                torch.cuda.reset_peak_memory_stats()
                return _run_body()
        return _run_body()
    except torch.cuda.OutOfMemoryError as exc:
        suggested = max(1, config.batch_size // 2)
        raise GpuOom(
            f"GAN training ran out of GPU memory at batch_size={config.batch_size}.",
            suggested_action=f"Reduce batch_size from {config.batch_size} → {suggested}.",
        ) from exc


# ------------------------------------------------------------------ DiT / UNet loop (RUN-1.18)


def _train_diffusion_or_flow(
    run: StageRun, config: TrainConfig, spec: GraphSpecV2, family: str
) -> StageResult:
    version_id = _resolve_input_version_id(run)
    ctx = run.ctx
    t_cfg = dict((spec.template.params if spec.template else None) or {})
    space = str(t_cfg.get("space", "latent"))
    image_size = int(t_cfg.get("image", 256 if space == "latent" else 32))
    cond = str(t_cfg.get("cond", "none"))
    xdim = int(t_cfg.get("xdim", 512))
    pred: PredictionKind = str(t_cfg.get("pred", "epsilon"))  # type: ignore[assignment]
    sched_kind: ScheduleKind = str(t_cfg.get("schedule", "linear"))  # type: ignore[assignment]
    num_steps = int(t_cfg.get("steps", 1000))
    num_classes = int(t_cfg.get("classes", 10))

    device = _select_device(config.device)
    _seed_everything(config.seed)

    # Prepare datasets (pre-encoded latent/text cache vs pixel images)
    uncond_text: torch.Tensor | None = None
    val_captions: list[str] = []
    if space == "latent" or cond == "text":
        sd_model = get_model("sd-1.5") if (space == "latent" or xdim == 768) else None
        clip_model = (
            get_model("clip-vit-b-32-laion2b") if (cond == "text" and xdim == 512) else None
        )
        vae_rev = sd_model.revision if sd_model and space == "latent" else "none"
        text_rev = (
            clip_model.revision
            if clip_model
            else (sd_model.revision if sd_model and cond == "text" else "none")
        )
        ckey = gen_cache_key(version_id, image_size, space, cond, xdim, vae_rev, text_rev)
        cpath = gen_cache_path(run.data_dir, ckey)
        if not cpath.is_file():
            raise StratalError(
                f"Pre-encoded cache {ckey} not found for {family} ({space}/{cond}).",
                suggested_action="Run the gen_encode stage before train.",
            )
        cached, meta = load_gen_encoded(cpath)
        classes = list(meta.get("classes", []))
        c2i = {c: i for i, c in enumerate(classes)}
        train_lbls = [c2i.get(lbl, 0) for lbl in meta.get("train_labels", [])]
        val_lbls = [c2i.get(lbl, 0) for lbl in meta.get("val_labels", [])]
        val_captions = list(meta.get("val_captions", []))
        uncond_text = cached.get("uncond_text")
        train_ds: Dataset = _LatentCacheDataset(
            cached["train_latents"], train_lbls, cached.get("train_text")
        )
        val_ds: Dataset = _LatentCacheDataset(
            cached["val_latents"], val_lbls, cached.get("val_text")
        )
        with Session(run.engine) as session:
            ver, _ = registry.manifest_for(session, run.data_dir, version_id)
            ds_row = session.get(DatasetRow, ver.dataset_id)
            assert ds_row is not None
            dataset_id, dataset_slug = ds_row.id, ds_row.slug
    else:
        dataset_id, dataset_slug, train_items, val_items, classes = _load_split_image_rows(
            run, version_id
        )
        if not train_items or not val_items:
            raise StratalError(f"{version_id} needs both train and val/test images.")
        train_ds = _PixelImageDataset(train_items, size=image_size)
        val_ds = _PixelImageDataset(val_items, size=image_size)

    train_spec = (
        strip_frozen_vae_for_latent_training(spec)
        if family == "dit" and space == "latent"
        else spec
    )
    input_shapes = spec_input_shapes(train_spec)
    x_input_name = "x" if "x" in train_spec.inputs else "image"
    model = compile_graph_v2(train_spec, input_shapes).to(device)
    ema_model: nn.Module | None = copy.deepcopy(model).eval() if config.ema_decay > 0.0 else None

    schedule = NoiseSchedule(num_steps=num_steps, kind=sched_kind)
    opt = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / config.batch_size))
    total_steps = steps_per_epoch * config.epochs
    use_bf16 = device == "cuda" and config.precision == "bf16" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    ckpt_dir = run.data_dir / "jobs" / ctx.job_id / "checkpoints"
    samples_dir = run.data_dir / "jobs" / ctx.job_id / "samples"
    sample_shape = (4, *input_shapes[x_input_name].dims)
    emb_num_classes, has_null_class = _class_embedding_info(train_spec, num_classes)
    null_class_id = emb_num_classes

    start_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    loaded = _load_gen_checkpoint(ckpt_dir)
    if loaded is not None:
        t_dict, s_dict = loaded
        model.load_state_dict({k[2:]: v for k, v in t_dict.items() if k.startswith("m.")})
        if ema_model is not None and any(k.startswith("e.") for k in t_dict):
            ema_model.load_state_dict({k[2:]: v for k, v in t_dict.items() if k.startswith("e.")})
        start_epoch = int(s_dict.get("epoch", 0))
        global_step = int(s_dict.get("global_step", 0))
        history = list(s_dict.get("history", []))

    def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if isinstance(train_ds, _LatentCacheDataset):
            x, lbl, txt = batch
            return (
                x.to(device),
                lbl.to(device).view(-1, 1) if cond == "class" else None,
                txt.to(device) if cond == "text" else None,
            )
        x, lbl = batch
        return x.to(device), lbl.to(device).view(-1, 1) if cond == "class" else None, None

    def _make_model_fn(
        net: nn.Module,
        lbl_t: torch.Tensor | None,
        txt_t: torch.Tensor | None,
        *,
        apply_cfg_drop: bool,
    ) -> Any:
        def _fn(xt: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            inp: dict[str, torch.Tensor] = {x_input_name: xt, "timestep": t_in}
            if cond == "class" and lbl_t is not None:
                lbl_use = lbl_t.clamp(0, emb_num_classes - 1)
                if apply_cfg_drop and has_null_class and config.cfg_drop_prob > 0.0:
                    drop = torch.rand(lbl_t.shape[0], 1, device=device) < config.cfg_drop_prob
                    lbl_use = torch.where(drop, torch.full_like(lbl_use, null_class_id), lbl_use)
                inp["label"] = lbl_use
            elif cond == "text" and txt_t is not None:
                txt_use = txt_t
                if apply_cfg_drop and config.cfg_drop_prob > 0.0 and uncond_text is not None:
                    drop = torch.rand(txt_t.shape[0], 1, 1, device=device) < config.cfg_drop_prob
                    u_exp = uncond_text.to(device=device, dtype=txt_t.dtype).expand_as(txt_t)
                    txt_use = torch.where(drop, u_exp, txt_t)
                inp["context"] = txt_use
            return net(inp)["noise"]

        return _fn

    def _eval_split(net: nn.Module) -> tuple[float, dict[str, float]]:
        net.eval()
        val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)
        losses: list[float] = []
        bucket_lists: dict[str, list[float]] = {f"q{i}": [] for i in range(1, 5)}
        eval_gen = torch.Generator(device=device).manual_seed(config.seed + 777)
        with torch.no_grad():
            for batch in val_loader:
                x0, lbl_t, txt_t = _unpack_batch(batch)
                with torch.amp.autocast(
                    device_type="cuda" if device == "cuda" else "cpu",
                    dtype=amp_dtype,
                    enabled=use_bf16,
                ):
                    loss, bkts = diffusion_training_loss(
                        _make_model_fn(net, lbl_t, txt_t, apply_cfg_drop=False),
                        x0,
                        pred=pred,
                        schedule=schedule,
                        generator=eval_gen,
                    )
                losses.append(float(loss.item()))
                for k, v in bkts.items():
                    bucket_lists[k].append(v)
        mean_loss = sum(losses) / max(len(losses), 1)
        mean_buckets = {k: round(sum(vs) / len(vs), 6) for k, vs in bucket_lists.items() if vs}
        return mean_loss, mean_buckets

    def _render_preview(step: int) -> None:
        net = ema_model if ema_model is not None else model
        net.eval()
        s_gen = torch.Generator(device=device).manual_seed(config.seed + 555)
        n_s = sample_shape[0]
        lbl_s = (
            (torch.arange(n_s, device=device) % emb_num_classes).view(n_s, 1)
            if cond == "class"
            else None
        )
        txt_s: torch.Tensor | None = None
        if (
            cond == "text"
            and isinstance(val_ds, _LatentCacheDataset)
            and val_ds.text_embs is not None
        ):
            t_slice = val_ds.text_embs[:n_s].float().to(device)
            if t_slice.shape[0] < n_s:
                t_slice = t_slice.repeat(math.ceil(n_s / t_slice.shape[0]), 1, 1)[:n_s]
            txt_s = t_slice

        uncond_fn = None
        if cond == "class" and has_null_class:
            null_lbl = torch.full((n_s, 1), null_class_id, device=device, dtype=torch.long)
            uncond_fn = _make_model_fn(net, null_lbl, None, apply_cfg_drop=False)
        elif cond == "text" and uncond_text is not None:
            u_txt = uncond_text.float().to(device).expand(n_s, -1, -1)
            uncond_fn = _make_model_fn(net, None, u_txt, apply_cfg_drop=False)

        cfg_scale = 3.5 if uncond_fn is not None else 1.0
        cond_fn = _make_model_fn(net, lbl_s, txt_s, apply_cfg_drop=False)
        if pred == "flow":
            raw_out = sample_flow_ode(
                cond_fn,
                sample_shape,
                steps=25,
                method="euler",
                guidance_scale=cfg_scale,
                uncond_model_fn=uncond_fn,
                generator=s_gen,
                device=device,
            )
        else:
            raw_out = sample_ddim(
                cond_fn,
                sample_shape,
                schedule=schedule,
                pred=pred,
                steps=25,
                guidance_scale=cfg_scale,
                uncond_model_fn=uncond_fn,
                generator=s_gen,
                device=device,
            )

        if space == "latent":
            imgs = _decode_latents_with_vae(run.data_dir, raw_out, device)
        else:
            imgs = raw_out.cpu()
        pil_imgs = _tensor_to_pil_list(imgs)
        prompts = val_captions[:n_s] if val_captions else [f"sample_{i}" for i in range(n_s)]
        _save_sample_grid(samples_dir, step, pil_imgs, prompts)
        ctx.emit(
            stage=STAGE,
            substage="samples",
            message=f"{family.upper()} preview grid saved at step {step:,}",
            metrics={"sample_step": step},
        )

    def _run_body() -> StageResult:
        nonlocal global_step
        last_train = 0.0
        last_val = 0.0
        last_ema_val = 0.0
        last_buckets: dict[str, float] = {}
        last_ckpt_t = time.monotonic()

        for epoch in range(start_epoch, config.epochs):
            ep_gen = torch.Generator().manual_seed(config.seed + epoch * 10_007)
            loader = DataLoader(
                train_ds,
                batch_size=config.batch_size,
                shuffle=True,
                generator=ep_gen,
                num_workers=0,
            )
            model.train()
            ep_losses: list[float] = []
            opt.zero_grad(set_to_none=True)
            win_start = time.monotonic()
            win_steps = 0
            win_samples = 0
            n_micro = max(1, len(loader))
            for micro_idx, batch in enumerate(loader):
                x0, lbl_t, txt_t = _unpack_batch(batch)
                with torch.amp.autocast(
                    device_type="cuda" if device == "cuda" else "cpu",
                    dtype=amp_dtype,
                    enabled=use_bf16,
                ):
                    loss, _ = diffusion_training_loss(
                        _make_model_fn(model, lbl_t, txt_t, apply_cfg_drop=True),
                        x0,
                        pred=pred,
                        schedule=schedule,
                    )
                    scaled = loss / max(1, config.grad_accum_steps)
                scaled.backward()
                step_loss = float(loss.detach().item())
                ep_losses.append(step_loss)
                win_samples += int(x0.shape[0])

                is_step = (micro_idx + 1) % max(1, config.grad_accum_steps) == 0 or (
                    micro_idx + 1 == n_micro
                )
                if is_step:
                    clip_max = config.grad_clip_norm if config.grad_clip_norm > 0 else 1e9
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max).item())
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    if ema_model is not None:
                        _update_ema(ema_model, model, config.ema_decay, step=global_step)
                    win_steps += 1
                    now_t = time.monotonic()
                    if now_t - win_start >= PROGRESS_EVERY_S or micro_idx + 1 == n_micro:
                        elapsed = max(now_t - win_start, 1e-9)
                        running_loss = sum(ep_losses) / len(ep_losses)
                        prec_tag = "bf16" if use_bf16 else "fp32"
                        ctx.emit(
                            stage=STAGE,
                            substage="train",
                            message=(
                                f"Epoch {epoch + 1}/{config.epochs} · step "
                                f"{micro_idx + 1}/{n_micro} · {family.upper()} · "
                                f"loss {running_loss:.4f} · bs={config.batch_size} · "
                                f"lr {config.learning_rate:.1e} · {prec_tag}"
                            ),
                            step=global_step,
                            total=total_steps,
                            metrics={
                                "epoch": epoch + 1,
                                "loss": round(running_loss, 6),
                                "rmse": round(math.sqrt(max(running_loss, 0.0)), 6),
                                "learning_rate": round(config.learning_rate, 8),
                                "grad_norm": round(gn, 5),
                                "step_ms": round(1000.0 * elapsed / win_steps, 2),
                                "samples_per_s": round(win_samples / elapsed, 1),
                            },
                        )
                        win_start, win_steps, win_samples = now_t, 0, 0

                    if (
                        config.sample_every_steps > 0
                        and global_step % config.sample_every_steps == 0
                    ):
                        _render_preview(global_step)
                        model.train()

                if ctx.stop_request() == "cancel":
                    ctx.raise_if_cancelled()
                want_pause = ctx.stop_request() == "pause"
                if want_pause or (time.monotonic() - last_ckpt_t >= config.checkpoint_every_s):
                    t_out = {f"m.{k}": v for k, v in model.state_dict().items()}
                    if ema_model is not None:
                        t_out.update({f"e.{k}": v for k, v in ema_model.state_dict().items()})
                    _save_gen_checkpoint(
                        ckpt_dir,
                        tensors=t_out,
                        state={
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "history": history,
                        },
                    )
                    last_ckpt_t = time.monotonic()
                    if want_pause:
                        raise JobPaused(ctx.job_id)

            last_train = sum(ep_losses) / max(len(ep_losses), 1)
            last_val, last_buckets = _eval_split(model)
            last_ema_val = _eval_split(ema_model)[0] if ema_model is not None else last_val
            row_hist: dict[str, Any] = {
                "epoch": epoch + 1,
                "step": global_step,
                "loss": round(last_train, 6),
                "val_loss": round(last_val, 6),
                "ema_val_loss": round(last_ema_val, 6),
                **{f"val_{k}": v for k, v in last_buckets.items()},
            }
            history.append(row_hist)
            ctx.emit(
                stage=STAGE,
                substage="validate",
                message=(
                    f"Epoch {epoch + 1}/{config.epochs}: train {last_train:.4f} · "
                    f"val {last_val:.4f}"
                ),
                metrics={
                    "epoch": epoch + 1,
                    "train_loss": round(last_train, 6),
                    "val_loss": round(last_val, 6),
                    "train_rmse": round(math.sqrt(max(last_train, 0.0)), 6),
                    "val_rmse": round(math.sqrt(max(last_val, 0.0)), 6),
                },
            )
            ctx.emit(
                stage=STAGE,
                substage="epoch",
                message=(
                    f"Epoch {epoch + 1}/{config.epochs} · train {last_train:.4f} · "
                    f"val {last_val:.4f} · EMA {last_ema_val:.4f}"
                ),
                step=global_step,
                total=total_steps,
                metrics={
                    "loss": round(last_train, 6),
                    "val_loss": round(last_val, 6),
                    "ema_val_loss": round(last_ema_val, 6),
                    **{f"val_{k}": v for k, v in last_buckets.items()},
                },
            )
            if config.sample_every_steps == 0 or epoch == config.epochs - 1:
                _render_preview(global_step)

        final_metrics: dict[str, MetricValue] = {
            "loss": round(last_train, 6),
            "val_loss": round(last_val, 6),
            "ema_val_loss": round(last_ema_val, 6),
            "gen_family": family,
            "pred": pred,
            "space": space,
        }
        mv_id = _register_generative_version(
            run,
            config,
            dataset_version_id=version_id,
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            model=model,
            ema_model=ema_model,
            gen_family=family,
            gen_config=t_cfg,
            classes=classes,
            history=history,
            metrics=final_metrics,
        )
        ckpt.remove_all(ckpt_dir.parent)
        final_metrics["model_version_id"] = mv_id
        return StageResult(metrics=final_metrics)

    try:
        if device == "cuda":
            with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
                torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
                torch.cuda.reset_peak_memory_stats()
                return _run_body()
        return _run_body()
    except torch.cuda.OutOfMemoryError as exc:
        suggested = max(1, config.batch_size // 2)
        raise GpuOom(
            f"{family.upper()} training ran out of GPU memory at batch_size={config.batch_size}.",
            suggested_action=f"Reduce batch_size from {config.batch_size} → {suggested}.",
        ) from exc


def run_generative_train(run: StageRun, config: TrainConfig) -> StageResult:
    """Entry point from ``train/stage.py`` for ``gan``, ``dit``, and ``unet`` v2 specs."""
    spec = config.model.graph
    if not isinstance(spec, GraphSpecV2):
        raise StratalError("Generative training requires a v2 GraphSpecV2.")
    family = is_generative_spec(spec)
    if family == "gan":
        return _train_gan(run, config, spec)
    if family in ("dit", "unet"):
        return _train_diffusion_or_flow(run, config, spec, family)
    raise StratalError(f"Spec {spec.label!r} is not a generative model.")
