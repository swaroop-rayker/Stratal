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

In *Auto*, :func:`auto_translation` answers the ``translator`` route (ADR-0025 Addendum A): it
reads what to translate and into which language, translates with *Fast*, hands Hindi↔Kannada
to the NLLB job (``handoff`` ``{to: "translate", text, source, target, how}``; ADR-0028
Addendum A6), or asks back (``asked``, then the question as a ``token``).
"""

import time
from collections.abc import Callable, Iterator
from typing import Any

from stratal.pretrained.catalog import get_model
from stratal.translate.pairs import DIRECTIONS
from stratal.translate.request import AskBack, read_request

Json = dict[str, Any]
Translate = Callable[..., Json]
"""``ModelHolder.translate``: ``(text, *, target, source=None, adapter_version_id=None)``."""


def translation_events(result: Json, *, started: float, how: str | None = None) -> Iterator[Json]:
    """The events for one finished translation (``ModelHolder.translate``'s result). ``how``
    says how *Auto* chose the direction."""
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
        "how": how,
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
        "adapter_name": result.get("adapter_name"),
        "sentences": result["sentences"],
        "stopped": False,
        "how": how,
    }
    yield {
        "event": "done",
        "total_ms": round(1000 * (time.monotonic() - started), 1),
        "load_ms": load_ms,
        "translate_ms": result.get("translate_ms"),
        "sentences": result["sentences"],
    }


def auto_translation(question: str, translate: Translate) -> Iterator[Json]:
    """*Auto*'s ``translator`` route. Refusals (``gpu_busy``, ``text_too_long``…) are raised
    before the first event, so the router reports them (ADR-0025 rule 7)."""
    wanted = read_request(question)
    if isinstance(wanted, AskBack):
        return iter(
            [
                {
                    "event": "asked",
                    "question": wanted.question,
                    "text": wanted.text,
                    "target": wanted.target,
                },
                {"event": "token", "text": wanted.question},
                {"event": "done", "load_ms": None},
            ]
        )
    if (wanted.source, wanted.target) not in DIRECTIONS:
        return iter(
            [
                {
                    "event": "handoff",
                    "to": "translate",
                    "text": wanted.text,
                    "source": wanted.source,
                    "target": wanted.target,
                    "how": wanted.how(),
                }
            ]
        )
    started = time.monotonic()
    result = translate(wanted.text, target=wanted.target, source=wanted.source)
    return translation_events({**result, "detected": True}, started=started, how=wanted.how())
