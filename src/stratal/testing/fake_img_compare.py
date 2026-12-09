# pyright: basic, reportMissingImports=false
"""Replaces the before/after report's CLIP with a fake, in the processes that import it.

Name this module in ``STRATAL_EXTRA_STAGES`` so a report runs without a pulled CLIP: images
are scored by their mean colour, captions by a hash. The statistics are the owner's real
:func:`~stratal.eval.img_compare.compare_generations` (IMG-1.3). SD itself still runs, so
the tests that use this need a GPU and a (tiny) SD 1.5.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageStat

from stratal.eval.img_compare import compare_generations
from stratal.eval.img_compare_config import ImgCompareConfig
from stratal.eval.img_compare_stage import make_img_compare_runner
from stratal.label.models import ClipEncoder, ModelInfo, Vector
from stratal.runtime.stages import StageDef, register


class ColourClip:
    def __init__(self) -> None:
        self._info = ModelInfo("fake-clip", "1" * 40, "Fake CLIP", "fp16")

    @property
    def info(self) -> ModelInfo:
        return self._info

    def encode_images(self, images: Sequence[Image.Image]) -> list[Vector]:
        return [[c / 255 + 0.1 for c in ImageStat.Stat(i.convert("RGB")).mean] for i in images]

    def encode_texts(self, texts: Sequence[str]) -> list[Vector]:
        return [[b / 255 + 0.1 for b in hashlib.sha256(t.encode()).digest()[:3]] for t in texts]

    def close(self) -> None:
        pass


def open_colour_clip(data_dir: Path) -> ClipEncoder:
    del data_dir
    return ColourClip()


register(
    StageDef(
        "img_compare",
        "gpu",
        ImgCompareConfig,
        make_img_compare_runner(compare_generations, open_colour_clip),
    )
)
