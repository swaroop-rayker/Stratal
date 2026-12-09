# pyright: basic, reportMissingImports=false
"""Spike S-14: does SD 1.5 generate at 512 px on this laptop? (M14, IMG-1.1, K3)

One run per fresh ``worker-gpu`` container, so ``memory.peak`` is that run's own peak
under the container's limit, and process exit is the unload (ADR-0006 rule 1). Run it
twice: under ``worker-gpu``'s 2,650 MiB, and under ``inference``'s 1,550 MiB (K3's
alternative, SD held in ``inference``) with a compose override.

What one run measures:

- the cold start: the fp16 pipeline from ``/data/models/sd-1.5`` to the card, offline;
- per batch size (1, then 4): seconds per image at 20, 25 and 30 steps with DPM-Solver++
  and guidance 7.5, the VRAM peak as NFR-1 counts it (reserved + 90 MiB of context);
- the same seed twice gives the same image (IMG-1.1.AC2's question);
- host memory: the process's anonymous peak, and the cgroup's peak, limit hits and kills;
- the card after ``del`` and ``empty_cache``, against before the load;
- with ``--sheet``: the 20 coco1k test prompts at 25 steps, one seed, as a contact sheet.

Holds the GPU lease for its run, so ``inference`` and Ollama give the card back first.

    docker compose --profile gpu run --rm -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        -v ./docs/spikes:/out worker-gpu \
        python scripts/spikes/s14_generate.py --label worker-gpu --sheet
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # IMG-1.1: generation needs no network

import torch

from stratal.db.engine import get_engine
from stratal.label.hf import set_vram_cap
from stratal.runtime.gpu_lease import gpu_lease

MODEL = Path("/data/models/sd-1.5/451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
PROMPTS = Path("/out/S-14-prompts.json")
OUT = Path("/out/S-14-results.jsonl")
CONTEXT_MIB = 90.0  # ADR-0006 rule 9: the CUDA context, which PyTorch does not count
GUIDANCE = 7.5
SIZE = 512


def cgroup_facts() -> dict[str, Any]:
    root = Path("/sys/fs/cgroup")
    events = dict(
        line.split() for line in (root / "memory.events").read_text().splitlines() if line
    )
    stat = dict(line.split() for line in (root / "memory.stat").read_text().splitlines() if line)
    return {
        "cgroup_limit_mib": round(int((root / "memory.max").read_text()) / 2**20, 1),
        "cgroup_peak_mib": round(int((root / "memory.peak").read_text()) / 2**20, 1),
        "cgroup_limit_hits": int(events.get("max", 0)),
        "cgroup_oom_kills": int(events.get("oom_kill", 0)),
        "cgroup_anon_now_mib": round(int(stat["anon"]) / 2**20, 1),
        "cgroup_file_now_mib": round(int(stat["file"]) / 2**20, 1),
    }


def anon_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon"):
            return int(line.split()[1]) / 1024
    return float("nan")


class AnonPeak:
    """The process's anonymous memory every 50 ms: what it holds itself, apart from the
    page cache the cgroup also counts (S-12's finding)."""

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


def nvml_used_mib() -> float:
    import pynvml

    pynvml.nvmlInit()
    return round(
        pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2**20, 1
    )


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


def load():
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
        local_files_only=True,
    )
    # K15: DPM-Solver++ (the multistep solver's default algorithm), from the model's own config.
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def generate(pipe, prompts: list[str], steps: int, seed: int) -> list[Any]:
    generators = [torch.Generator("cuda").manual_seed(seed + i) for i in range(len(prompts))]
    with torch.inference_mode():
        return pipe(
            prompts,
            num_inference_steps=steps,
            guidance_scale=GUIDANCE,
            height=SIZE,
            width=SIZE,
            generator=generators,
        ).images


def digest(image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()[:16]


def sheet(images: list[Any], captions: list[str], path: Path) -> None:
    from PIL import Image, ImageDraw

    thumb, cols = 256, 5
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + 36)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (image, caption) in enumerate(zip(images, captions, strict=True)):
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 36)
        canvas.paste(image.resize((thumb, thumb)), (x, y))
        draw.text((x + 4, y + thumb + 2), caption[:42], fill="black")
        draw.text((x + 4, y + thumb + 18), caption[42:84], fill="black")
    canvas.save(path, quality=85)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="where it ran, e.g. worker-gpu")
    parser.add_argument("--batches", default="1,4")
    parser.add_argument("--steps", default="20,25,30")
    parser.add_argument("--sheet", action="store_true")
    args = parser.parse_args()
    prompts = [p["caption"] for p in json.loads(PROMPTS.read_text(encoding="utf-8"))["prompts"]]

    with gpu_lease(get_engine(), holder="spike/S-14", wait_s=120):
        before = nvml_used_mib()
        set_vram_cap(0.85)
        anon = AnonPeak()
        started = time.perf_counter()
        pipe = load()
        torch.cuda.synchronize()
        cold = time.perf_counter() - started
        record(
            {
                "label": args.label,
                "mode": "load",
                "cold_start_s": round(cold, 1),
                "nvml_before_mib": before,
                "after_load": vram_peak(),
                "anon_peak_mib": anon.peak,
                **cgroup_facts(),
            }
        )

        for batch in [int(b) for b in args.batches.split(",")]:
            group = prompts[:batch]
            try:
                generate(pipe, group, 5, seed=1)  # warm-up: kernels and the allocator
                for steps in [int(s) for s in args.steps.split(",")]:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    generate(pipe, group, steps, seed=1)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - t0
                    record(
                        {
                            "label": args.label,
                            "mode": "generate",
                            "batch": batch,
                            "steps": steps,
                            "seconds": round(seconds, 2),
                            "s_per_image": round(seconds / batch, 2),
                            **vram_peak(),
                            "anon_peak_mib": anon.peak,
                            **cgroup_facts(),
                        }
                    )
            except torch.OutOfMemoryError as error:
                record(
                    {
                        "label": args.label,
                        "mode": "generate",
                        "batch": batch,
                        "out_of_memory": str(error)[:300],
                        **vram_peak(),
                    }
                )
                gc.collect()
                torch.cuda.empty_cache()

        a = generate(pipe, prompts[:1], 25, seed=7)[0]
        b = generate(pipe, prompts[:1], 25, seed=7)[0]
        c = generate(pipe, prompts[:1], 25, seed=8)[0]
        record(
            {
                "label": args.label,
                "mode": "same_seed",
                "seed_7": digest(a),
                "seed_7_again": digest(b),
                "seed_8": digest(c),
                "same": digest(a) == digest(b),
            }
        )

        if args.sheet:
            t0 = time.perf_counter()
            images = [generate(pipe, [p], 25, seed=1234)[0] for p in prompts]
            sheet(images, prompts, Path("/out/S-14-sheet.jpg"))
            record(
                {
                    "label": args.label,
                    "mode": "sheet",
                    "images": len(images),
                    "seconds": round(time.perf_counter() - t0, 1),
                    "file": "S-14-sheet.jpg",
                }
            )

        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        record(
            {
                "label": args.label,
                "mode": "unload",
                "nvml_before_mib": before,
                "nvml_after_unload_mib": nvml_used_mib(),
                "torch_reserved_after_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
                "anon_peak_mib": anon.stop(),
                **cgroup_facts(),
            }
        )


if __name__ == "__main__":
    main()
