"""Chat's *Generate* answers, and *Auto*'s hand-off to them (IMG-1.1; ADR-0026 rules 28–31).

``api`` makes the ``generate`` job itself (the same ``create_generate_job`` as
``POST /generations``), then follows it and streams, after the conversation's ``session``:

* ``meta``: route ``image_gen``, model ``sd-1.5`` and its revision, the generation and job;
* ``progress`` while it runs: ``{step, total, images, activity}``, from the job's stage row;
* ``generated``: ``{generation_id, images: [{n, seed, url}], steps, guidance, scheduler,
  negative_prompt, adapter, seconds, peak_vram_reserved_mb}`` once the images exist, so a
  stored answer can show its settings and be made again;
* ``done``: ``{total_ms, load_ms, seconds, peak_vram_reserved_mb}``;
* or ``error``, a problem document, when the request is refused (``gpu_busy``,
  ``model_not_pulled``, ``validation_error``) or the job fails.

The client going away cancels the job (*Stop*); the answer is stored as stopped.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.api.streams import sse
from stratal.core.bus import Bus
from stratal.core.errors import StratalError, ValidationFailed
from stratal.db.engine import get_engine
from stratal.db.models import Generation, Job, JobStage
from stratal.image.config import BASE, GenerateRequest
from stratal.image.generate import MAX_IMAGES
from stratal.pretrained.catalog import get_model
from stratal.runtime import jobs as job_service

Json = dict[str, Any]
Enqueue = Callable[[job_service.Enqueue], None]
POLL_S = 0.5
FINISHED = ("completed", "failed", "cancelled")
ENDED = ("failed", "cancelled", "paused")
"""A paused generation is not resumed from chat: the answer ends there."""


class GenerateSettings(BaseModel):
    """What *Settings…* holds on SCR-12 (SCREENS.md v8); the message is the prompt."""

    model_config = ConfigDict(extra="forbid")

    negative_prompt: str = Field(default="", max_length=1000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    images: int = Field(default=1, ge=1, le=MAX_IMAGES)
    steps: int = Field(default=25, ge=10, le=50)
    guidance: float = Field(default=7.5, ge=1.0, le=15.0)
    adapter_version_id: str | None = None


def generate_request(prompt: str, settings: GenerateSettings | None, session_id: str) -> Any:
    """The request a chat message makes; a prompt over 1,000 characters is refused at
    ``message`` (rule 2)."""
    chosen = settings or GenerateSettings()
    try:
        return GenerateRequest(prompt=prompt, session_id=session_id, **chosen.model_dump())
    except ValidationError:
        raise ValidationFailed(
            f"A prompt for an image is at most 1,000 characters; this one has {len(prompt)}.",
            suggested_action="Shorten the message.",
            errors=[
                {"loc": ["body", "message"], "msg": "at most 1000 characters", "code": "invalid"}
            ],
        ) from None


def problem_of(error: StratalError) -> Json:
    return {
        "code": error.code,
        "status": error.http_status,
        "detail": error.detail,
        "suggested_action": error.suggested_action,
        "errors": [dict(e) for e in error.errors],
    }


def _create(request: Any, enqueue: Enqueue, bus: Bus) -> tuple[str, str]:
    with Session(get_engine()) as session, session.begin():
        job, first, row = job_service.create_generate_job(session, request, engine=get_engine())
        generation_id, job_id = row.id, job.id
    enqueue(first)
    job_service.after_commit(bus, job_id)
    return generation_id, job_id


def _poll(job_id: str, generation_id: str) -> Json:
    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        stage = session.scalars(select(JobStage).where(JobStage.job_id == job_id)).first()
        row = session.get(Generation, generation_id)
        return {
            "state": job.state if job is not None else "failed",
            "error": job.error if job is not None else None,
            "step": stage.step if stage is not None else None,
            "total": stage.total if stage is not None else None,
            "activity": stage.activity if stage is not None else None,
            "files": list(row.files or []) if row is not None else [],
            "settings": {
                "steps": row.steps,
                "guidance": row.guidance,
                "scheduler": row.scheduler,
                "negative_prompt": row.negative_prompt,
            }
            if row is not None
            else {},
            "details": dict(row.details or {}) if row is not None else {},
            "seconds": row.seconds if row is not None else None,
            "peak": row.peak_vram_reserved_mb if row is not None else None,
        }


def cancel_job(job_id: str, bus: Bus) -> None:
    """*Stop*: as ``POST /jobs/{id}/cancel`` does."""
    with Session(get_engine()) as session, session.begin():
        job = session.get(Job, job_id)
        if job is None or job.state in FINISHED:
            return
        job, running = job_service.request_cancel(session, job_id)
        targets = job_service.signal_targets(session, job, running=running)
    for target in targets:
        bus.set_control(target, "cancel")
    job_service.after_commit(bus, job_id)


def ended_code(state: str) -> str:
    return {"cancelled": "cancelled", "paused": "paused"}.get(state, "internal_error")


async def follow(
    request: Request,
    see: Callable[[str, Json], None],
    generate: Any,
    *,
    enqueue: Enqueue,
    bus: Bus,
    started: float,
) -> AsyncIterator[str]:
    """Create the job, then stream it until its images exist or it ends (module docstring).
    ``see`` records each event in the turn that is stored."""
    try:
        generation_id, job_id = await run_in_threadpool(_create, generate, enqueue, bus)
    except StratalError as exc:
        problem = problem_of(exc)
        see("error", problem)
        yield sse("error", problem)
        return
    base = get_model(BASE)
    meta = {
        "route": "image_gen",
        "model": base.name,
        "revision": base.revision,
        "device": "gpu",
        "cold_start": True,
        "generation_id": generation_id,
        "job_id": job_id,
        "images": generate.images,
    }
    see("meta", meta)
    yield sse("meta", meta)
    shown: tuple[Any, Any] = (None, None)
    while True:
        if await request.is_disconnected():
            await run_in_threadpool(cancel_job, job_id, bus)
            return
        now = await run_in_threadpool(_poll, job_id, generation_id)
        if (now["step"], now["total"]) != shown and now["step"] is not None:
            shown = (now["step"], now["total"])
            yield sse(
                "progress",
                {
                    "step": now["step"],
                    "total": now["total"],
                    "images": generate.images,
                    "activity": now["activity"],
                },
            )
        if now["state"] == "completed":
            images = [
                {
                    "n": int(f["n"]),
                    "seed": int(f["seed"]),
                    "url": f"/api/v1/generations/{generation_id}/images/{int(f['n'])}",
                }
                for f in now["files"]
            ]
            generated = {
                "generation_id": generation_id,
                "images": images,
                **now["settings"],
                "adapter": now["details"].get("adapter"),
                "seconds": now["seconds"],
                "peak_vram_reserved_mb": now["peak"],
            }
            see("generated", generated)
            yield sse("generated", generated)
            load_s = now["details"].get("load_s")
            done = {
                "total_ms": round((time.monotonic() - started) * 1000),
                "load_ms": None if load_s is None else round(float(load_s) * 1000),
                "seconds": now["seconds"],
                "peak_vram_reserved_mb": now["peak"],
            }
            see("done", done)
            yield sse("done", done)
            return
        if now["state"] in ENDED:
            error: Json = dict(now["error"] or {})
            problem = {
                "code": error.get("code") or ended_code(now["state"]),
                "detail": error.get("reason") or f"The generation job {job_id} {now['state']}.",
                "suggested_action": error.get("suggested_action"),
                "job_id": job_id,
            }
            see("error", problem)
            yield sse("error", problem)
            return
        await asyncio.sleep(POLL_S)
