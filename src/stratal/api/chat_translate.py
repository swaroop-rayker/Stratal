"""Chat's *Translate* answers (TRANS-1.1, UI-1.1; ADR-0028 rule 33 and Addendum A).

*Fast* (MarianMT) is answered by ``inference``'s ``/chat`` in mode ``translate``
(``stratal.inference.translation``). *Better* (NLLB-200) is a short GPU job: ``api`` makes the
``translate`` job, then follows it and streams, after the conversation's ``session``:

* ``meta``: route ``translator``, engine ``better``, model ``nllb-200-distilled-600m`` and its
  revision, the direction, ``detected``, ``cold_start`` true, and the job;
* ``progress`` while it runs: ``{step, total, activity}``, from the job's stage row
  ("Loading NLLB-200 distilled 600M (fp16)…", then "Sentence 3 of 5");
* ``answer``: as *Fast*'s, with ``engine`` ``better``;
* ``done``: ``{total_ms, load_ms, seconds, sentences, peak_vram_reserved_mb}``;
* or ``error``, a problem document, when the request is refused (``gpu_busy``,
  ``model_not_pulled``) or the job fails.

The client going away cancels the job (*Stop*). The stage then writes the sentences done so
far, which are stored with the answer, marked stopped. The job's ``translated/<job_id>.json``
is removed once read: the chat message is the record.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.api.chat_generate import FINISHED, POLL_S, cancel_job, ended_code, problem_of
from stratal.api.streams import sse
from stratal.core.bus import Bus
from stratal.core.errors import StratalError, ValidationFailed
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import Job, JobStage
from stratal.pretrained.catalog import get_model
from stratal.runtime import jobs as job_service
from stratal.translate.config import Engine, Language, read_translated, translated_path
from stratal.translate.languages import name
from stratal.translate.pairs import (
    DIRECTIONS,
    FAST_LANGUAGES,
    NLLB,
    check_text,
    detect_language,
)

Json = dict[str, Any]
Enqueue = Callable[[job_service.Enqueue], None]
STOPPED_WAIT_S = 5.0
"""How long a stopped answer waits for the stage to write the sentences done so far."""


class TranslateSample(BaseModel):
    """The dataset pair *Translate a sample* put in the box (SCREENS.md v9 §3f, SCR-12's
    region 17). The API reads the reference from the version itself."""

    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(pattern=r"^ds_[0-9a-f]{12}$")
    row_key: str = Field(min_length=1, max_length=500)


class TranslateSettings(BaseModel):
    """The row under SCR-12's box in *Translate* (SCREENS.md v9 §3f); the message is the text."""

    model_config = ConfigDict(extra="forbid")

    target: Language = Field(description="The language to translate into.")
    source: Language | None = Field(
        default=None, description="Null: found from the text's script (ADR-0028 rule 5)."
    )
    engine: Engine = Field(
        default="fast",
        description="fast: MarianMT in inference (four directions); better: NLLB-200 as a "
        "short GPU job (all six, Hindi and Kannada included; Addendum A1).",
    )
    adapter_version_id: str | None = Field(
        default=None,
        pattern=r"^mv_[0-9a-z]{12}$",
        description="Fast only: a fine-tuned MarianMT adapter for this direction (rule 6).",
    )
    sample: TranslateSample | None = Field(
        default=None,
        description="The text is this parallel-text pair's source: the answer is stored with "
        "the pair's own translation as its reference (SCR-03's Translate a sample).",
    )


def resolve(text: str, settings: TranslateSettings | None) -> tuple[TranslateSettings, bool]:
    """Refusals made before anything is stored: no settings, no text, over 2,000 characters,
    the target equal to the source, or an adapter with *Better*. Returns the settings with the
    source filled in, and whether it was detected."""
    if settings is None:
        raise ValidationFailed(
            "Translate needs a target language.",
            suggested_action="Choose English, Hindi or Kannada under the box.",
            errors=[{"loc": ["body", "translate", "target"], "msg": "required", "code": "missing"}],
        )
    text = check_text(text)
    detected = settings.source is None
    among = FAST_LANGUAGES if settings.engine == "fast" else None  # rule B3
    source = detect_language(text, among) if settings.source is None else settings.source
    if source == settings.target:
        raise ValidationFailed(
            f"The text is already in {name(source)}.",
            suggested_action="Choose another target, or set the source if it was found wrongly.",
            errors=[
                {"loc": ["body", "translate", "target"], "msg": "same as source", "code": "invalid"}
            ],
        )
    if settings.engine == "better" and settings.adapter_version_id is not None:
        raise ValidationFailed(
            "Adapters are MarianMT's: Better (NLLB) is not fine-tuned (ADR-0028 Addendum A7).",
            suggested_action="Choose Fast to use the adapter.",
            errors=[
                {
                    "loc": ["body", "translate", "adapter_version_id"],
                    "msg": "fast only",
                    "code": "invalid",
                }
            ],
        )
    return settings.model_copy(update={"source": source}), detected


def sample_details(sample: TranslateSample) -> dict[str, Any]:
    """The reference shown under the answer: the pair's target, its version, split and row.
    The version must be parallel text and hold the row (``not_found`` otherwise)."""
    from stratal.data import parallel_view, registry
    from stratal.data.records import PARALLEL_TEXT
    from stratal.db.models import Dataset

    with Session(get_engine()) as session:
        version, path = registry.manifest_for(session, get_settings().data_dir, sample.version_id)
        if version.dtype != PARALLEL_TEXT:
            raise ValidationFailed(
                f"{sample.version_id} is not parallel text: it has no reference translations.",
                errors=[
                    {
                        "loc": ["body", "translate", "sample", "version_id"],
                        "msg": "not parallel text",
                        "code": "invalid",
                    }
                ],
            )
        pair = parallel_view.pair_at(path, sample.row_key)
        dataset = session.get(Dataset, version.dataset_id)
        return {
            "version_id": sample.version_id,
            "dataset": dataset.slug if dataset is not None else "",
            "row_key": pair["row_key"],
            "row": pair["row"],
            "split": pair["split"],
            "reference": pair["target"],
        }


def fast_covers(settings: TranslateSettings) -> bool:
    return (settings.source, settings.target) in DIRECTIONS


def _create(
    text: str,
    settings: TranslateSettings,
    detected: bool,
    session_id: str,
    enqueue: Enqueue,
    bus: Bus,
) -> str:
    with Session(get_engine()) as session, session.begin():
        job, first, _ = job_service.create_translate_job(
            session,
            text,
            target=settings.target,
            source=settings.source,
            session_id=session_id,
            engine=get_engine(),
            detected=detected,
        )
        job_id = job.id
    enqueue(first)
    job_service.after_commit(bus, job_id)
    return job_id


def _poll(job_id: str) -> Json:
    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        stage = session.scalars(select(JobStage).where(JobStage.job_id == job_id)).first()
        return {
            "state": job.state if job is not None else "failed",
            "error": job.error if job is not None else None,
            "step": stage.step if stage is not None else None,
            "total": stage.total if stage is not None else None,
            "activity": stage.activity if stage is not None else None,
        }


def _take(job_id: str) -> Json | None:
    """The stage's result, removed once read."""
    data_dir = get_settings().data_dir
    result = read_translated(data_dir, job_id)
    if result is not None:
        translated_path(data_dir, job_id).unlink(missing_ok=True)
    return result


def _answer(result: Json) -> Json:
    model = get_model(NLLB)
    return {
        "text": result["text"],
        "pairs": result.get("pairs") or [],
        "engine": "better",
        "source": result["source"],
        "target": result["target"],
        "detected": result["detected"],
        "model": model.name,
        "revision": model.revision,
        "display": model.display,
        "licence": model.licence,
        "adapter_version_id": None,
        "sentences": result["sentences"],
        "stopped": bool(result.get("stopped")),
    }


async def _stopped(job_id: str, see: Callable[[str, Json], None]) -> None:
    """*Stop*: cancel, then keep the sentences the stage finished, if it writes them soon."""
    deadline = time.monotonic() + STOPPED_WAIT_S
    while time.monotonic() < deadline:
        result = await run_in_threadpool(_take, job_id)
        if result is not None:
            if result.get("done"):
                see("answer", _answer(result) | {"stopped": True})
            return
        state = (await run_in_threadpool(_poll, job_id))["state"]
        if state in FINISHED and state != "completed":
            return
        await asyncio.sleep(POLL_S)


async def follow(
    request: Request,
    see: Callable[[str, Json], None],
    text: str,
    settings: TranslateSettings,
    detected: bool,
    session_id: str,
    *,
    enqueue: Enqueue,
    bus: Bus,
    started: float,
    how: str | None = None,
) -> AsyncIterator[str]:
    """Create the job, then stream it until its translation exists or it ends (module
    docstring). ``see`` records each event in the turn that is stored."""
    try:
        job_id = await run_in_threadpool(
            _create, text, settings, detected, session_id, enqueue, bus
        )
    except StratalError as exc:
        problem = problem_of(exc)
        see("error", problem)
        yield sse("error", problem)
        return
    model = get_model(NLLB)
    meta = {
        "route": "translator",
        "engine": "better",
        "model": model.name,
        "revision": model.revision,
        "display": model.display,
        "device": "gpu",
        "cold_start": True,
        "source": settings.source,
        "target": settings.target,
        "detected": detected,
        "job_id": job_id,
        "how": how,
    }
    see("meta", meta)
    yield sse("meta", meta)
    shown: tuple[Any, Any, Any] = (None, None, None)
    while True:
        if await request.is_disconnected():
            await run_in_threadpool(cancel_job, job_id, bus)
            await _stopped(job_id, see)
            return
        now = await run_in_threadpool(_poll, job_id)
        if (now["step"], now["total"], now["activity"]) != shown and now["total"] is not None:
            shown = (now["step"], now["total"], now["activity"])
            yield sse(
                "progress",
                {"step": now["step"], "total": now["total"], "activity": now["activity"]},
            )
        if now["state"] == "completed":
            result = await run_in_threadpool(_take, job_id)
            if result is None:
                problem = {
                    "code": "internal_error",
                    "detail": f"The translation job {job_id} finished without a result.",
                    "suggested_action": "Try again.",
                    "job_id": job_id,
                }
                see("error", problem)
                yield sse("error", problem)
                return
            answer = _answer(result) | {"how": how}
            see("answer", answer)
            yield sse("answer", answer)
            done = {
                "total_ms": round((time.monotonic() - started) * 1000),
                "load_ms": round(float(result["load_s"]) * 1000),
                "seconds": result["seconds"],
                "sentences": result["sentences"],
                "peak_vram_reserved_mb": result["peak_vram_reserved_mb"],
            }
            see("done", done)
            yield sse("done", done)
            return
        if now["state"] in ("failed", "cancelled", "paused"):
            error: Json = dict(now["error"] or {})
            problem = {
                "code": error.get("code") or ended_code(now["state"]),
                "detail": error.get("reason") or f"The translation job {job_id} {now['state']}.",
                "suggested_action": error.get("suggested_action"),
                "job_id": job_id,
            }
            see("error", problem)
            yield sse("error", problem)
            return
        await asyncio.sleep(POLL_S)
