"""Chat's *Translate* answer from ``inference``, the *Fast* engine (TRANS-1.1; ADR-0028 rules
7 and 33, Addendum A1).

The holder translates before the stream starts, so a refusal (``pair_unsupported``,
``text_too_long``, ``no_text``, ``gpu_busy``) is an ordinary problem document. The stream is
then three events:

* ``meta``: route ``translator``, engine ``fast``, the model and revision, the direction, whether
  the source was detected, and the cold start's ``load_ms`` when the model was loaded for it;
* ``answer``: the translation, and ``pairs`` (each source sentence with its translation, for the
  answer's hover), the model's display name and licence;
* ``done``: ``{total_ms, load_ms, translate_ms, sentences}`` (NFR-6).

*Better* (NLLB) is a GPU job that ``api`` follows (``stratal.api.chat_translate``); its events
have the same shape.
"""

import time
from collections.abc import Iterator
from typing import Any

from stratal.pretrained.catalog import get_model

Json = dict[str, Any]


def translation_events(result: Json, *, started: float) -> Iterator[Json]:
    """The events for one finished translation (``ModelHolder.translate``'s result)."""
    load_ms = result.get("load_ms")
    yield {
        "event": "meta",
        "route": "translator",
        "engine": "fast",
        "model": result["model"],
        "revision": result["revision"],
        "device": "gpu",
        "cold_start": load_ms is not None,
        "load_ms": load_ms,
        "source": result["source"],
        "target": result["target"],
        "detected": result["detected"],
        "adapter_version_id": result.get("adapter_version_id"),
    }
    yield {
        "event": "answer",
        "text": result["text"],
        "pairs": result.get("pairs") or [],
        "engine": "fast",
        "source": result["source"],
        "target": result["target"],
        "detected": result["detected"],
        "model": result["model"],
        "revision": result["revision"],
        "display": result.get("display") or result["model"],
        "licence": get_model(result["model"]).licence,
        "adapter_version_id": result.get("adapter_version_id"),
        "sentences": result["sentences"],
        "stopped": False,
    }
    yield {
        "event": "done",
        "total_ms": round(1000 * (time.monotonic() - started), 1),
        "load_ms": load_ms,
        "translate_ms": result.get("translate_ms"),
        "sentences": result["sentences"],
    }
