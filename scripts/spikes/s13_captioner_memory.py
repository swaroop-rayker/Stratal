# pyright: basic, reportMissingImports=false
"""Where the inference service's host memory goes when Florence-2 loads (NFR-2, ADR-0025
rule 23). Needs the GPU: run with inference stopped."""

import ctypes
import gc
from pathlib import Path

from PIL import Image

from stratal.label import hf


def anon_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon"):
            return int(line.split()[1]) / 1024
    return 0.0


def show(step: str) -> None:
    print(f"{step:34s} anon {anon_mib():7.0f} MiB", flush=True)


show("imports")
hf.set_vram_cap(0.85)
captioner = hf.load_captioner(
    "florence-2-base", Path("/data/models"), dtype="fp16", task="<DETAILED_CAPTION>"
)
show("loaded on the card")
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
show("after malloc_trim")
print(captioner.caption([Image.new("RGB", (640, 480), "red")])[0][:60])
show("after one caption")
ctypes.CDLL("libc.so.6").malloc_trim(0)
show("after malloc_trim")
captioner.close()
del captioner
gc.collect()
hf.torch.cuda.empty_cache()
show("unloaded")
ctypes.CDLL("libc.so.6").malloc_trim(0)
show("after malloc_trim")
