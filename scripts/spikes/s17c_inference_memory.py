# pyright: basic, reportMissingImports=false
"""Spike S-17c: where ``inference``'s host memory goes (M15, ADR-0028 rule 8; the owner's
"Keep, investigate first", 2026-12-11).

Rebuilds the service's steps in one process and records, after each, the anonymous memory
(RssAnon), what is swapped out (VmSwap) and the cgroup's peak. Run in a one-off container
from the ``worker-gpu`` image with room and no swap, so nothing is pushed out:

    docker run --rm --gpus all -m 3000m --memory-swap 3000m --network stratal_default \
        -e ... -v stratal_stratal-data:/data -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        stratal-worker-gpu python scripts/spikes/s17c_inference_memory.py [--trim] [--label X]

``--trim`` calls glibc's ``malloc_trim(0)`` after each step, to see how much is free memory
glibc keeps rather than memory in use. ``MALLOC_ARENA_MAX`` and ``CUDA_MODULE_LOADING`` are
set from outside.
"""

import argparse
import ctypes
import gc
import json
import os
import time
from pathlib import Path

RESULTS = Path("/app/scripts/spikes/S-17c-results.jsonl")


def status() -> dict[str, float]:
    found = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("RssAnon", "RssFile", "VmSwap"):
            found[key] = round(int(value.split()[0]) / 1024, 1)
    found["cgroup_peak"] = round(int(Path("/sys/fs/cgroup/memory.peak").read_text()) / 2**20, 1)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trim", action="store_true")
    parser.add_argument("--label", default="default")
    parser.add_argument("--no-cudnn", action="store_true")
    args = parser.parse_args()
    libc = ctypes.CDLL("libc.so.6")
    steps: list[dict] = []

    def mark(name: str) -> None:
        gc.collect()
        if args.trim:
            libc.malloc_trim(0)
        steps.append({"step": name, **status()})
        print(json.dumps(steps[-1]), flush=True)

    mark("python")
    from PIL import Image

    import stratal.inference.__main__  # noqa: F401  (inference's imports)
    from stratal.core.settings import get_settings
    from stratal.db.engine import get_engine
    from stratal.inference.captions import MAX_NEW_TOKENS, TASK
    from stratal.inference.holder import CAPTIONER
    from stratal.inference.rag import Retriever
    from stratal.label.hf import load_captioner

    mark("imports")
    settings = get_settings()
    Retriever(engine=get_engine(), data_dir=settings.data_dir).embed_many(["warm up", "dogs"])
    mark("embedder (bge, CPU)")
    from stratal.inference.image_search import ImageSearch

    found = list(
        ImageSearch(engine=get_engine(), data_dir=settings.data_dir).search(
            "dogs at night", "ds_859d0861ae19", 10
        )
    )
    mark(f"image search (CLIP, CPU; {len(found)} events)")
    import torch

    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    torch.ones(1, device="cuda")
    torch.cuda.synchronize()
    mark("CUDA context")
    captioner = load_captioner(
        CAPTIONER,
        settings.data_dir / "models",
        dtype="fp16",
        task=TASK,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    mark("Florence-2 loaded")
    image = Image.open("/data/reports/34/grid.jpg").convert("RGB")
    started = time.time()
    captioner.caption([image])
    mark(f"first caption ({time.time() - started:.1f} s)")
    captioner.caption([image])
    mark("second caption")
    captioner.close()
    del captioner
    torch.cuda.empty_cache()
    mark("Florence-2 released")
    from stratal.translate.marian import MarianTranslator

    marian = MarianTranslator("opus-mt-en-hi", settings.data_dir / "models")
    mark("MarianMT loaded")
    marian.translate(["A black box in your car?", "Several states are not waiting."], 64)
    mark("translated")
    with RESULTS.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "label": args.label,
                    "trim": args.trim,
                    "cudnn": not args.no_cudnn,
                    "malloc_arena_max": os.environ.get("MALLOC_ARENA_MAX"),
                    "cuda_module_loading": os.environ.get("CUDA_MODULE_LOADING"),
                    "steps": steps,
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
