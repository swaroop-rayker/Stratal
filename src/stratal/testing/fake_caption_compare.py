"""Replaces the caption comparison's CLIP and owner unit with fakes, in the processes that
import it.

Name this module in ``STRATAL_EXTRA_STAGES`` to build a comparison without PyTorch and before
the owner's :func:`~stratal.eval.caption_compare.compare_captions` exists (LABEL-1.7). The
means are right, the interval is crude.
"""

from collections.abc import Sequence
from pathlib import Path

from stratal.eval.caption_report import CaptionCompareConfig, TextEncoder
from stratal.label.models import Vector
from stratal.runtime.stages import StageDef, make_caption_compare_runner, register
from stratal.testing.fake_models import FakeClipEncoder
from stratal.testing.fake_refine import means_only


class FakeClipText:
    version = "fake"

    def __init__(self) -> None:
        self.asked: list[str] = []

    def embed_many(self, texts: Sequence[str]) -> list[Vector]:
        self.asked += texts
        return FakeClipEncoder().encode_texts(texts)


def open_fake_text(data_dir: Path) -> TextEncoder:
    del data_dir
    return FakeClipText()


register(
    StageDef(
        "caption_compare",
        "cpu",
        CaptionCompareConfig,
        make_caption_compare_runner(means_only, open_fake_text),
    )
)
