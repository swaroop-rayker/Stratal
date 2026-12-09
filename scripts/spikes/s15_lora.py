# pyright: basic, reportMissingImports=false
"""Spike S-15: does a LoRA of SD 1.5 train on this laptop? (M14, IMG-1.2, K4, K5)

Each mode runs in a fresh ``worker-gpu`` container under its 2,650 MiB memory limit, so
``memory.peak`` is that mode's own, and process exit is the unload (ADR-0006 rule 1).

- ``encode --res R``: K4's cache. The VAE encodes coco1k's train images (centre square,
  resized to R) to latent means and standard deviations, and CLIP's text encoder its
  captions to hidden states, all fp16, into one safetensors file. Training then needs
  only the UNet and the LoRA on the card.
- ``train --res R --rank r --batch b --steps N``: K5. A LoRA (alpha = rank) on the UNet's
  attention projections (``to_q``, ``to_k``, ``to_v``, ``to_out.0``), the UNet frozen in
  fp16 with gradient checkpointing, LoRA weights in fp32, fp16 autocast with a GradScaler,
  bitsandbytes' 8-bit AdamW. Batches, latent samples, noise and timesteps all come from
  (seed, step), so a resume replays them. Step time, VRAM, host memory; a checkpoint of
  LoRA, optimizer and scaler (safetensors and JSON), its size and save time; and a resume
  from it that must give the same losses.
- ``train ... --sheet``: after training, 10 coco1k test prompts with the LoRA off and on,
  same seeds (K7's comparison, by eye), as a sheet.

Holds the GPU lease for its run, so ``inference`` and Ollama give the card back first.

    docker compose --profile gpu run --rm -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        -v ./docs/spikes:/out worker-gpu \
        python scripts/spikes/s15_lora.py train --res 512 --rank 8 --batch 1 --steps 40
"""

import argparse
import gc
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from safetensors.torch import load_file, save_file
from sqlalchemy.orm import Session

from stratal.core.settings import get_settings
from stratal.data.registry import manifest_for
from stratal.db.engine import get_engine
from stratal.label.hf import set_vram_cap
from stratal.runtime.gpu_lease import gpu_lease
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

MODEL = Path("/data/models/sd-1.5/451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
SPLIT = "ds_5eb29915668d"  # coco1k's split version (S-14's prompts come from its test split)
CACHE = Path("/data/tmp/s15")
OUT = Path("/out/S-15-results.jsonl")
PROMPTS = Path("/out/S-14-prompts.json")
TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
CONTEXT_MIB = 90.0
SCALE = 0.18215  # SD 1.5's VAE latent scaling factor (its vae/config.json)
SEED = 1234
LR = 1e-4


# ---- measurement (as S-12 and S-14) ----


def anon_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon"):
            return int(line.split()[1]) / 1024
    return float("nan")


class AnonPeak:
    def __init__(self) -> None:
        import threading

        self.peak = anon_mib()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, anon_mib())

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        return round(max(self.peak, anon_mib()), 1)


def cgroup_facts() -> dict[str, Any]:
    root = Path("/sys/fs/cgroup")
    events = dict(
        line.split() for line in (root / "memory.events").read_text().splitlines() if line
    )
    stat = dict(line.split() for line in (root / "memory.stat").read_text().splitlines() if line)
    return {
        "cgroup_peak_mib": round(int((root / "memory.peak").read_text()) / 2**20, 1),
        "cgroup_limit_hits": int(events.get("max", 0)),
        "cgroup_oom_kills": int(events.get("oom_kill", 0)),
        "cgroup_anon_now_mib": round(int(stat["anon"]) / 2**20, 1),
    }


def vram_peak() -> dict[str, float]:
    return {
        "allocated_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_peak_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "nfr1_mib": round(torch.cuda.max_memory_reserved() / 2**20 + CONTEXT_MIB, 1),
    }


def record(entry: dict[str, Any]) -> None:
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
    print(json.dumps(entry), flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


# ---- encode (K4) ----


def train_rows() -> list[tuple[str, str, str]]:
    """``(row_key, derived_sha256, caption)`` of coco1k's accepted train rows, by row key."""
    settings = get_settings()
    with Session(get_engine()) as session:
        _, manifest = manifest_for(session, settings.data_dir, SPLIT)
    columns = ["row_key", "status", "split", "derived_sha256", "caption"]
    rows = [
        (str(r["row_key"]), str(r["derived_sha256"]), str(r["caption"]))
        for r in iter_rows(manifest, columns=columns)
        if r["status"] == STATUS_ACCEPTED and r["split"] == "train" and r["caption"]
    ]
    return sorted(rows)


def square(path: Path, res: int) -> torch.Tensor:
    """The centre square, resized to ``res``, as a (3, res, res) tensor in [-1, 1]."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize(
            (res, res), Image.Resampling.BICUBIC
        )
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1)


def mode_encode(res: int) -> None:
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer

    rows = train_rows()
    blobs = BlobStore(get_settings().data_dir)
    with gpu_lease(get_engine(), holder="spike/S-15", wait_s=120):
        set_vram_cap(0.85)
        anon = AnonPeak()
        started = time.perf_counter()
        vae = AutoencoderKL.from_pretrained(
            MODEL / "vae", variant="fp16", torch_dtype=torch.float16
        ).to("cuda")
        text = CLIPTextModel.from_pretrained(
            MODEL / "text_encoder", variant="fp16", torch_dtype=torch.float16
        ).to("cuda")
        tokenizer = CLIPTokenizer.from_pretrained(MODEL / "tokenizer")
        means, stds, hidden, small = [], [], [], 0
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                chunk = rows[start : start + 8]
                pixels = torch.stack([square(blobs.path_for(sha), res) for _, sha, _ in chunk])
                dist = vae.encode(pixels.to("cuda", torch.float16)).latent_dist
                means.append(dist.mean.cpu())
                stds.append(dist.std.cpu())
                ids = tokenizer(
                    [c for _, _, c in chunk],
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids
                hidden.append(text(ids.to("cuda"))[0].cpu())
        for _, sha, _ in rows:
            from PIL import Image

            with Image.open(blobs.path_for(sha)) as image:
                small += min(image.size) < res
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"coco1k-{res}.safetensors"
        save_file(
            {
                "mean": torch.cat(means).contiguous(),
                "std": torch.cat(stds).contiguous(),
                "hidden": torch.cat(hidden).contiguous(),
            },
            str(path),
            metadata={"rows": json.dumps([k for k, _, _ in rows]), "res": str(res)},
        )
        record(
            {
                "mode": "encode",
                "res": res,
                "rows": len(rows),
                "upscaled": small,
                "seconds": round(time.perf_counter() - started, 1),
                "file_mb": round(path.stat().st_size / 1e6, 1),
                **vram_peak(),
                "anon_peak_mib": anon.stop(),
                **cgroup_facts(),
            }
        )


# ---- train (K5) ----


def flatten_optimizer(opt) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """As S-12: tensors to safetensors, the rest to JSON; bnb nests one dict deeper."""
    state = opt.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            tensors[prefix] = value.detach().contiguous().cpu()
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}/{key}", inner)
        else:
            scalars[prefix] = value

    for index, values in state["state"].items():
        walk(str(index), values)
    return tensors, {"param_groups": state["param_groups"], "scalars": scalars}


def unflatten_optimizer(tensors: dict[str, torch.Tensor], other: dict[str, Any]) -> dict[str, Any]:
    state: dict[int, dict[str, Any]] = {}
    for path, value in [*tensors.items(), *other["scalars"].items()]:
        index, *keys = path.split("/")
        node = state.setdefault(int(index), {})
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return {"state": state, "param_groups": other["param_groups"]}


class Run:
    """The UNet with its LoRA, optimizer, scaler and noise schedule."""

    def __init__(self, rank: int) -> None:
        import bitsandbytes as bnb
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig

        self.unet = UNet2DConditionModel.from_pretrained(
            MODEL / "unet", variant="fp16", torch_dtype=torch.float16
        ).to("cuda")
        self.unet.requires_grad_(False)
        self.unet.enable_gradient_checkpointing()
        torch.manual_seed(SEED)  # LoRA's A matrices start from the seed
        self.unet.add_adapter(
            LoraConfig(
                r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGETS
            )
        )
        self.params = [p for p in self.unet.parameters() if p.requires_grad]
        for p in self.params:
            p.data = p.data.float()  # K5: LoRA weights in fp32
        self.trainable = sum(p.numel() for p in self.params)
        self.opt = bnb.optim.AdamW8bit(self.params, lr=LR, weight_decay=1e-2)
        self.scaler = torch.amp.GradScaler("cuda")
        self.noise = DDPMScheduler.from_pretrained(MODEL / "scheduler")

    def lora_state(self) -> dict[str, torch.Tensor]:
        from peft.utils import get_peft_model_state_dict

        return {
            k: v.detach().contiguous().cpu()
            for k, v in get_peft_model_state_dict(self.unet).items()
        }

    def save(self, folder: Path, step: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        folder.mkdir(parents=True, exist_ok=True)
        save_file(self.lora_state(), str(folder / "adapter.safetensors"))
        tensors, other = flatten_optimizer(self.opt)
        save_file(tensors, str(folder / "optim.safetensors"))
        other["scaler"] = self.scaler.state_dict()
        other["step"] = step
        (folder / "state.json").write_text(json.dumps(other), encoding="utf-8")
        sizes = {p.name: p.stat().st_size for p in folder.iterdir()}
        return {
            "save_s": round(time.perf_counter() - t0, 2),
            "adapter_mb": round(sizes["adapter.safetensors"] / 1e6, 2),
            "optim_mb": round(sizes["optim.safetensors"] / 1e6, 2),
            "state_kb": round(sizes["state.json"] / 1e3, 1),
        }

    def load(self, folder: Path) -> int:
        from peft.utils import set_peft_model_state_dict

        set_peft_model_state_dict(self.unet, load_file(str(folder / "adapter.safetensors")))
        other = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        state = unflatten_optimizer(load_file(str(folder / "optim.safetensors")), other)
        self.opt.load_state_dict(state)
        self.scaler.load_state_dict(other["scaler"])
        return int(other["step"])


def batch_for(step: int, batch: int, rows: int) -> list[int]:
    """The rows of ``step``: each epoch a fresh order from (seed, epoch), so a resume at any
    step replays the same rows (K5)."""
    per_epoch = rows // batch
    epoch, within = divmod(step, per_epoch)
    order = list(range(rows))
    random.Random(f"s15:{SEED}:{epoch}").shuffle(order)
    return order[within * batch : (within + 1) * batch]


def train_step(run: Run, cache: dict[str, torch.Tensor], step: int, batch: int) -> float:
    index = torch.tensor(batch_for(step, batch, cache["mean"].shape[0]))
    gen = torch.Generator("cuda").manual_seed(SEED * 1_000_003 + step)
    mean = cache["mean"][index].to("cuda", torch.float32)
    std = cache["std"][index].to("cuda", torch.float32)
    hidden = cache["hidden"][index].to("cuda", torch.float16)
    latents = (mean + std * torch.randn(mean.shape, generator=gen, device="cuda")) * SCALE
    noise = torch.randn(latents.shape, generator=gen, device="cuda")
    steps = run.noise.config.num_train_timesteps
    t = torch.randint(0, steps, (latents.shape[0],), generator=gen, device="cuda")
    noisy = run.noise.add_noise(latents, noise, t)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = run.unet(noisy.half(), t, encoder_hidden_states=hidden).sample
    loss = torch.nn.functional.mse_loss(pred.float(), noise)  # SD 1.5 predicts the noise
    run.opt.zero_grad(set_to_none=True)
    run.scaler.scale(loss).backward()
    run.scaler.step(run.opt)
    run.scaler.update()
    return float(loss.item())


def sheet(run: Run, res: int, path: Path) -> float:
    """Base (LoRA off) above, LoRA on below, same prompt and seed per column."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from PIL import Image, ImageDraw

    prompts = [p["caption"] for p in json.loads(PROMPTS.read_text(encoding="utf-8"))["prompts"]]
    prompts = prompts[:10]
    t0 = time.perf_counter()
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL,
        unet=run.unet,
        torch_dtype=torch.float16,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
        local_files_only=True,
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    rows: list[list[Any]] = []
    for enabled in (False, True):
        if enabled:
            run.unet.enable_adapters()
        else:
            run.unet.disable_adapters()
        images = []
        for i, prompt in enumerate(prompts):
            gen = torch.Generator("cuda").manual_seed(4321 + i)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                images.append(
                    pipe(
                        prompt,
                        num_inference_steps=25,
                        guidance_scale=7.5,
                        height=res,
                        width=res,
                        generator=gen,
                    ).images[0]
                )
        rows.append(images)
    thumb = 200
    canvas = Image.new("RGB", (len(prompts) * thumb, 2 * thumb + 60), "white")
    draw = ImageDraw.Draw(canvas)
    for r, images in enumerate(rows):
        for c, image in enumerate(images):
            canvas.paste(image.resize((thumb, thumb)), (c * thumb, r * thumb))
    for c, prompt in enumerate(prompts):
        draw.text((c * thumb + 3, 2 * thumb + 4), prompt[:32], fill="black")
        draw.text((c * thumb + 3, 2 * thumb + 20), prompt[32:64], fill="black")
        draw.text((c * thumb + 3, 2 * thumb + 36), prompt[64:96], fill="black")
    canvas.save(path, quality=85)
    return round(time.perf_counter() - t0, 1)


def mode_train(res: int, rank: int, batch: int, steps: int, make_sheet: bool, label: str) -> None:
    cache = load_file(str(CACHE / f"coco1k-{res}.safetensors"))
    with gpu_lease(get_engine(), holder="spike/S-15", wait_s=120):
        set_vram_cap(0.85)
        anon = AnonPeak()
        t0 = time.perf_counter()
        run = Run(rank)
        setup_s = time.perf_counter() - t0
        base = {"mode": "train", "label": label, "res": res, "rank": rank, "batch": batch}
        losses: list[float] = []
        times: list[float] = []
        half = steps // 2
        try:
            for step in range(steps):
                torch.cuda.synchronize()
                s0 = time.perf_counter()
                losses.append(train_step(run, cache, step, batch))
                torch.cuda.synchronize()
                times.append(time.perf_counter() - s0)
                if step == half - 1:
                    shutil.rmtree(CACHE / "ckpt", ignore_errors=True)
                    saved = run.save(CACHE / "ckpt", half)
                if step % 50 == 0 or step == steps - 1:
                    print(f"step {step} loss {losses[-1]:.4f} {times[-1]:.2f}s", flush=True)
        except torch.OutOfMemoryError as error:
            record(
                {
                    **base,
                    "out_of_memory": str(error)[:300],
                    **vram_peak(),
                    "steps_done": len(losses),
                }
            )
            return
        save_file(run.lora_state(), str(CACHE / "final.safetensors"))  # for the sheet
        timed = times[3:] or times
        tail = losses[-min(50, len(losses)) :]
        record(
            {
                **base,
                "steps": steps,
                "setup_s": round(setup_s, 1),
                "trainable_parameters": run.trainable,
                "step_s": round(sum(timed) / len(timed), 3),
                "step_s_max": round(max(timed), 3),
                "images_per_s": round(batch * len(timed) / sum(timed), 2),
                "loss_first_10": round(sum(losses[:10]) / min(10, len(losses)), 4),
                "loss_last_50": round(sum(tail) / len(tail), 4),
                "scaler_scale": run.scaler.get_scale(),
                **vram_peak(),
                "anon_peak_mib": anon.peak,
                **cgroup_facts(),
                **saved,
            }
        )

        # Resume: a fresh LoRA, optimizer and scaler from the mid checkpoint, replaying the
        # second half's steps; the losses must match the uninterrupted run's.
        del run
        gc.collect()
        torch.cuda.empty_cache()
        resumed = Run(rank)
        start = resumed.load(CACHE / "ckpt")
        again = [train_step(resumed, cache, s, batch) for s in range(start, min(start + 10, steps))]
        first = losses[start : start + len(again)]
        record(
            {
                **base,
                "mode": "resume",
                "from_step": start,
                "uninterrupted": [round(x, 5) for x in first],
                "resumed": [round(x, 5) for x in again],
                "max_abs_diff": round(
                    max(abs(a - b) for a, b in zip(first, again, strict=True)), 6
                ),
            }
        )
        if make_sheet:
            # The sheet shows the first run's LoRA at its last step, saved above.
            del resumed
            gc.collect()
            torch.cuda.empty_cache()
            final = Run(rank)
            from peft.utils import set_peft_model_state_dict

            set_peft_model_state_dict(final.unet, load_file(str(CACHE / "final.safetensors")))
            del final.opt
            seconds = sheet(final, res, Path(f"/out/S-15-sheet-{label}.jpg"))
            record(
                {
                    **base,
                    "mode": "sheet",
                    "seconds": seconds,
                    "file": f"S-15-sheet-{label}.jpg",
                    **vram_peak(),
                    "anon_peak_mib": anon.stop(),
                    **cgroup_facts(),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["encode", "train"])
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sheet", action="store_true")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.mode == "encode":
        mode_encode(args.res)
    else:
        label = args.label or f"{args.res}-r{args.rank}-b{args.batch}"
        mode_train(args.res, args.rank, args.batch, args.steps, args.sheet, label)


if __name__ == "__main__":
    main()
