"""Describing an attached image in chat (LLM-3.1's captioner route; ADR-0025 rules 8 and 9).

Florence-2 runs in the inference service, on the GPU, as its one GPU model: the model
holder loads it through the owner's VRAM manager after unloading the LLM or a ``/predict``
model, and gives the card back as it does for them. The answer waits in the LLM's queue, so
the LLM never loads while an image is being described (RUN-1.4).

The caption is made before the first event, so every refusal (a job holds the GPU, the
model is not pulled, out of VRAM) is still an error the router can report (rule 7).
"""

import time
from collections.abc import Iterator
from contextlib import AbstractContextManager
from typing import Any, Protocol

from PIL import Image

from stratal.core.errors import GpuOom
from stratal.label.models import CudaOutOfMemory, ModelInfo

Json = dict[str, Any]
TASK = "<DETAILED_CAPTION>"
"""A chat answer reads better than the label stage's one-line ``<CAPTION>``."""
MAX_NEW_TOKENS = 120
WORKING_MB = 1200.0
"""VRAM for one image beyond the weights; the label stage's 3,900 MB is for a batch of 16."""


class CaptionHolder(Protocol):
    """What this needs from :class:`stratal.inference.holder.ModelHolder`."""

    def caption(self, image: Image.Image) -> tuple[str, ModelInfo, float | None]:
        """The caption, the model that made it, and how long it took to load (``None`` when
        it was on the card already)."""
        ...


class AnswerSlot(Protocol):
    """What this needs from :class:`stratal.inference.llm.LlmAdapter`."""

    def holding_slot(self) -> AbstractContextManager[None]: ...


class ImageDescriber:
    def __init__(self, *, holder: CaptionHolder, llm: AnswerSlot) -> None:
        self._holder = holder
        self._llm = llm

    def start(self, image: Image.Image) -> Iterator[Json]:
        started = time.monotonic()
        with self._llm.holding_slot():
            try:
                text, info, load_ms = self._holder.caption(image)
            except CudaOutOfMemory as exc:
                raise GpuOom(
                    f"Describing the image ran out of VRAM ({exc.detail}).",
                    suggested_action="Something else is using the card: check SCR-13.",
                ) from None
        return self._events(text, info, load_ms, round(1000 * (time.monotonic() - started), 1))

    def _events(
        self, text: str, info: ModelInfo, load_ms: float | None, total_ms: float
    ) -> Iterator[Json]:
        yield {
            "event": "meta",
            "route": "captioner",
            "model": info.name,
            "revision": info.revision,
            "display": info.display,
            "device": "gpu",
            "cold_start": load_ms is not None,
            "load_ms": load_ms,
        }
        yield {"event": "token", "text": text}
        yield {
            "event": "done",
            "ttft_ms": total_ms,
            "total_ms": total_ms,
            "prompt_tokens": None,
            "output_tokens": None,
            "tokens_per_s": None,
        }
