"""Chat on SCR-12 (LLM-1.1; ADR-0021 rules 8 and 9; SCREENS.md v5).

``POST /chat`` stores the person's message, forwards the conversation to the
``inference`` service, and relays its answer as server-sent events:

* ``session`` first, with the conversation's ID (new or given) and the message's;
* in *Auto* mode, ``route`` (what the router chose) and ``fallback`` when the route failed
  and another answered (LLM-3.1, LLM-3.2, ADR-0025);
* then what ``inference`` streams: ``meta`` (route, model, device, cold start),
  ``token`` events, ``citations`` (RAG), ``done`` with the timings;
* or ``error``, a problem document (ADR-0011), when the request is refused or fails.

When the answer ends, stops (the client went away) or fails, the answer and one
``inference_requests`` row with its timings are stored (NFR-6). ``api`` keeps no ML
library and no HTTP client dependency: it uses the standard library's.

Context (open point 8b): *LLM* sends the conversation's last turns, up to about
1,000 tokens; *RAG* and *Images* send the message only. *Auto* sends both, and the route
it takes decides which is used. An attached image is sent on and not stored: the message
keeps a thumbnail (ADR-0025 rule 9).
"""

import base64
import binascii
import io
import json
import secrets
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from stratal.api.chat_generate import GenerateSettings, follow, generate_request
from stratal.api.chat_translate import TranslateSettings, fast_covers, resolve, sample_details
from stratal.api.chat_translate import follow as follow_translation
from stratal.api.jobs import Queue, Redis
from stratal.api.streams import sse
from stratal.core.bus import Bus
from stratal.core.errors import DependencyUnavailable, NotFound, ValidationFailed
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import (
    ChatMessage,
    ChatSession,
    Dataset,
    DatasetVersion,
    Generation,
    InferenceRequest,
)
from stratal.pretrained.status import states as pretrained_states
from stratal.translate.pairs import USE_BETTER, fast_lacks

router = APIRouter(tags=["chat"])
Json = dict[str, Any]

SYSTEM_PROMPT = (
    "You are Stratal's assistant, running locally. Answer briefly and plainly. "
    "If you do not know, say so."
)
HISTORY_CHARS = 4_000
"""About 1,000 tokens of earlier turns in *LLM* mode (open point 8b; ~4 characters a token)."""
REFUSALS = frozenset(
    {
        "gpu_busy",
        "llm_busy",
        "vram_insufficient",
        "cuda_unavailable",
        "no_image_embeddings",
        "route_unavailable",
        "image_required",
        "pair_unsupported",
        "text_too_long",
        "no_text",
    }
)
MAX_IMAGE_BYTES = 8 * 2**20
MAX_IMAGE_PIXELS = 16_000_000
"""Decoding is bounded too: a small file can hold a huge picture, and the API has 400 MiB."""
THUMBNAIL = 256
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")


# ---------------------------------------------------------------------------- to inference


class Upstream(Protocol):
    """The answer coming back from ``inference``: a problem, or a stream of events."""

    problem: Json | None

    def lines(self) -> Iterator[Json]: ...
    def close(self) -> None: ...


ChatForward = Callable[[Json], Upstream]


class _HttpUpstream:
    def __init__(self, body: Json) -> None:
        settings = get_settings()
        self.problem: Json | None = None
        self._response: Any = None
        request = urllib.request.Request(
            f"{settings.inference_url}/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            self._response = urllib.request.urlopen(request, timeout=settings.inference_timeout_s)
        except urllib.error.HTTPError as exc:
            try:
                self.problem = dict(json.loads(exc.read()))
            except ValueError:
                self.problem = {"code": "internal_error", "detail": f"HTTP {exc.code}"}
            self.problem.setdefault("status", exc.code)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DependencyUnavailable(
                f"The inference service at {settings.inference_url} did not answer ({exc}).",
                suggested_action="Start it with the GPU profile: docker compose --profile gpu "
                "up -d inference ollama",
            ) from None

    def lines(self) -> Iterator[Json]:
        if self._response is None:
            return
        for line in self._response:
            if line.strip():
                yield dict(json.loads(line))

    def close(self) -> None:
        if self._response is not None:
            self._response.close()


def get_chat_forward() -> ChatForward:
    """Dependency, so tests can call the inference app in process."""
    return _HttpUpstream


# ---------------------------------------------------------------------------- the request


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(
        default=None, pattern=r"^cs_[0-9a-f]{12}$", description="Continue this conversation."
    )
    mode: Literal["auto", "llm", "rag", "images", "generate", "translate", "caption"] = Field(
        description="Auto lets the router pick (LLM-3.1); LLM answers from the model alone; "
        "RAG from an index version, with citations; Images searches a labelled version; "
        "Generate makes images from the message with SD 1.5; Translate translates the message "
        "between English, Hindi and Kannada; Caption describes an attached image with "
        "Florence-2 alone (SCR-12, SCREENS.md v5, v7, v8, v9)."
    )
    message: str = Field(min_length=1, max_length=8_000)
    index_version_id: str | None = Field(default=None, pattern=r"^ds_[0-9a-f]{12}$")
    labelled_version_id: str | None = Field(default=None, pattern=r"^ds_[0-9a-f]{12}$")
    model: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9][a-z0-9.\-]{1,63}$",
        description="The LLM that answers (UI-1.1): a pulled allow-list model of role llm, "
        "as GET /chat/sources lists them; null for the default.",
    )
    image_b64: str | None = Field(
        default=None,
        max_length=12_000_000,
        description="In Auto, and required in Caption: an image to describe, a JPEG, PNG or "
        "WebP file of at most 8 MB, base64-encoded. It is not stored; the message keeps a "
        "thumbnail (ADR-0025 rule 9, ADR-0028 rule 34).",
    )
    generate: GenerateSettings | None = Field(
        default=None,
        description="Generate's settings (SCREENS.md v8, *Settings…*), also used when Auto "
        "hands a message to Generate; the defaults when left out (ADR-0026 rule 2).",
    )
    translate: TranslateSettings | None = Field(
        default=None,
        description="Translate's row under the box (SCREENS.md v9): the target, the source "
        "(found from the script when null), the engine and an adapter. Required in translate "
        "mode (ADR-0028 rule 33, Addendum A1).",
    )


@dataclass
class _Turn:
    """What one answer produced, stored when it ends however it ends."""

    session_id: str
    mode: str
    request_id: uuid.UUID = field(default_factory=uuid.uuid4)
    meta: Json = field(default_factory=lambda: Json())
    done: Json | None = None
    error: Json | None = None
    text: list[str] = field(default_factory=lambda: list[str]())
    citations: list[Any] | None = None
    details: Json = field(default_factory=lambda: Json())
    started: float = field(default_factory=time.monotonic)

    def see(self, name: str, data: Json) -> None:
        if name == "meta":
            self.meta = data
        elif name in ("route", "fallback"):
            self.details[name] = data
        elif name == "tool":
            self.details.setdefault("tools", []).append(data)
        elif name == "checked":
            self.details["unverified"] = list(data.get("unverified") or [])
        elif name == "token":
            self.text.append(str(data.get("text", "")))
        elif name == "citations":
            self.citations = list(data.get("citations") or [])
            self.details.update({k: v for k, v in data.items() if k != "citations"})
        elif name == "images":
            self.details.update(
                {
                    "images": list(data.get("images") or []),
                    "searched": data.get("searched"),
                    "version_id": data.get("version_id"),
                }
            )
        elif name == "generated":
            self.details["generation"] = data
        elif name == "asked":  # Auto could not tell what to translate (ADR-0025 A rule 2)
            self.details["asked"] = data
        elif name == "answer":  # Translate (ADR-0028 rule 33)
            self.text = [str(data.get("text", ""))]
            self.details["translation"] = {k: v for k, v in data.items() if k != "text"}
        elif name in ("alternative", "handoff", "sample"):
            self.details[name] = data
        elif name == "done":
            self.done = data
        elif name == "error":
            self.error = data

    @property
    def status(self) -> str:
        if self.error is not None:
            return "refused" if self.error.get("code") in REFUSALS else "failed"
        return "ok" if self.done is not None else "stopped"


def _new_session_id() -> str:
    return f"cs_{secrets.token_hex(6)}"


def _read_image(image_b64: str) -> Json:
    """What the message keeps of an attached image: its size and a thumbnail. Refuses what
    is not a picture, or too large a one, before anything is stored or sent on."""

    def refuse(msg: str, code: str) -> ValidationFailed:
        return ValidationFailed(
            f"The image cannot be used: {msg}.",
            suggested_action="Attach a JPEG, PNG or WebP image of at most 8 MB and 16 megapixels.",
            errors=[{"loc": ["body", "image_b64"], "msg": msg, "code": code}],
        )

    try:
        raw = base64.b64decode(image_b64, validate=True)
    except (binascii.Error, ValueError):
        raise refuse("it is not valid base64", "invalid") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise refuse(f"it is {len(raw) / 2**20:.1f} MB", "too_large")
    try:
        with Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS) as image:
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise refuse(f"it is {width} × {height} pixels", "too_large")
            image.thumbnail((THUMBNAIL, THUMBNAIL))
            small = image.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise refuse("it could not be decoded", "invalid") from None
    out = io.BytesIO()
    small.save(out, "JPEG", quality=80)
    return {
        "width": width,
        "height": height,
        "thumbnail": base64.b64encode(out.getvalue()).decode(),
    }


def _llm_turns(messages: list[tuple[ChatMessage, str | None]]) -> list[ChatMessage]:
    """The messages the LLM is shown, oldest first: those of *LLM* mode, and in *Auto* the
    answers the LLM route gave with the question before each. ``messages`` are oldest first,
    each with the route of the request behind it."""
    kept: list[ChatMessage] = []
    for index, (message, route) in enumerate(messages):
        if message.mode == "auto":
            if message.role == "user":
                after = messages[index + 1] if index + 1 < len(messages) else None
                route = after[1] if after is not None and after[0].role == "assistant" else None
            if route != "llm":
                continue
        elif message.mode != "llm":
            continue
        if message.content.strip():
            kept.append(message)
    return kept


def _prepare(body: ChatRequest, image: Json | None = None) -> tuple[str, int, list[Json]]:
    """Store the person's message; return the conversation, its ID and the messages
    ``inference`` gets."""
    with Session(get_engine()) as session, session.begin():
        if body.session_id is not None:
            chat = session.get(ChatSession, body.session_id)
            if chat is None:
                raise NotFound(
                    f"Conversation {body.session_id} was deleted or never existed.",
                    suggested_action="Start a new chat.",
                )
        else:
            chat = ChatSession(id=_new_session_id(), title=body.message.strip()[:80])
            session.add(chat)
            session.flush()
        history: list[Json] = []
        if body.mode in ("llm", "auto"):
            earlier = session.execute(
                select(ChatMessage, InferenceRequest.route)
                .outerjoin(InferenceRequest, InferenceRequest.id == ChatMessage.request_id)
                .where(ChatMessage.session_id == chat.id)
                .order_by(ChatMessage.id.desc())
                .limit(40)
            ).all()
            used = 0
            for message in reversed(_llm_turns([(m, r) for m, r in reversed(earlier)])):
                used += len(message.content)
                if used > HISTORY_CHARS:
                    break
                history.insert(0, {"role": message.role, "content": message.content})
        message = ChatMessage(
            session_id=chat.id,
            role="user",
            mode=body.mode,
            content=body.message,
            details=None if image is None else {"image": image},
        )
        session.add(message)
        chat.updated_at = func.now()  # type: ignore[assignment]
        session.flush()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": body.message},
        ]
        return chat.id, int(message.id), messages


def _store(turn: _Turn) -> None:
    # A stopped answer never gets inference's ``done``; its total is the API's own clock.
    timings = turn.done or {"total_ms": round((time.monotonic() - turn.started) * 1000)}
    error_code = None if turn.error is None else str(turn.error.get("code"))
    chosen: Json = turn.details.get("route") or {}
    fallback: Json = turn.details.get("fallback") or {}
    with Session(get_engine()) as session, session.begin():
        row = InferenceRequest(
            id=turn.request_id,
            kind=turn.mode,
            session_id=turn.session_id,
            route=str(turn.meta.get("route") or chosen.get("route") or turn.mode),
            model=turn.meta.get("model"),
            revision=turn.meta.get("revision"),
            device=turn.meta.get("device"),
            index_version_id=turn.meta.get("index_version_id")
            or turn.meta.get("labelled_version_id"),
            cold_start=bool(turn.meta.get("cold_start")),
            load_ms=turn.meta.get("load_ms") or timings.get("load_ms"),
            ttft_ms=timings.get("ttft_ms"),
            total_ms=timings.get("total_ms"),
            prompt_tokens=timings.get("prompt_tokens"),
            output_tokens=timings.get("output_tokens"),
            tokens_per_s=timings.get("tokens_per_s"),
            status=turn.status,
            error_code=error_code,
            routed_by=chosen.get("by"),
            fallback_from=fallback.get("from"),
            fallback_reason=fallback.get("code"),
        )
        session.add(row)
        session.flush()
        details = dict(turn.details)
        if turn.status == "stopped":
            details["stopped"] = True
        if turn.error is not None:
            details["error"] = turn.error
        session.add(
            ChatMessage(
                session_id=turn.session_id,
                role="assistant",
                mode=turn.mode,
                content="".join(turn.text),
                citations=turn.citations,
                details=details or None,
                request_id=row.id,
            )
        )
        chat = session.get(ChatSession, turn.session_id)
        if chat is not None:
            chat.updated_at = func.now()  # type: ignore[assignment]


def llm_choices(data_dir: Path) -> list[Json]:
    """The LLMs chat can answer with: allow-list models of role ``llm`` that are pulled
    (UI-1.1). The default is the one the inference service is configured with."""
    default = get_settings().llm_model
    return [
        {
            "name": state.model.name,
            "display": state.model.display,
            "revision": state.model.revision,
            "bytes": state.disk_bytes,
            "default": state.model.name == default,
        }
        for state in pretrained_states(data_dir)
        if state.model.role == "llm" and state.pulled
    ]


def _check(body: ChatRequest) -> None:
    """Refuse what ``inference`` would refuse later, while the answer can still be a
    problem document: an LLM not offered, a version that is gone (ADR-0024)."""
    if body.model is not None:
        names = [c["name"] for c in llm_choices(get_settings().data_dir)]
        if body.model not in names:
            raise ValidationFailed(
                f"{body.model!r} is not a pulled LLM on the allow-list.",
                suggested_action="Pick one of GET /chat/sources' llms.",
                errors=[{"loc": ["body", "model"], "msg": "not offered", "code": "invalid"}],
            )
    used = {"rag": [body.index_version_id], "images": [body.labelled_version_id]}
    used["auto"] = [body.index_version_id, body.labelled_version_id]
    with Session(get_engine()) as session:
        for wanted in used.get(body.mode, []):
            if wanted is not None and session.get(DatasetVersion, wanted) is None:
                raise NotFound(
                    f"Version {wanted} was deleted or never existed.",
                    suggested_action="Pick another version in the composer.",
                )


def _with_latest(body: ChatRequest) -> ChatRequest:
    """*Auto* with no version picked uses the latest of each, as the composer preselects
    (SCREENS.md v7); with none at all, the route that needs one falls back or refuses."""
    if body.mode != "auto" or (body.index_version_id and body.labelled_version_id):
        return body
    sources = chat_sources()

    def latest(kind: str) -> str | None:
        return next((str(c["version_id"]) for c in sources[kind]), None)

    return body.model_copy(
        update={
            "index_version_id": body.index_version_id or latest("indexes"),
            "labelled_version_id": body.labelled_version_id or latest("images"),
        }
    )


def _payload(body: ChatRequest, messages: list[Json], request_id: uuid.UUID) -> Json:
    """What ``inference`` is sent: the conversation for *LLM*, the question alone for *RAG*
    (open point 8b), so a RAG answer's sources are its own; and the LLM picked (UI-1.1)."""
    chosen: Json = {"model": body.model} if body.model is not None else {}
    if body.mode == "auto":
        return {
            "mode": "auto",
            "question": body.message,
            "messages": messages,
            "index_version_id": body.index_version_id,
            "labelled_version_id": body.labelled_version_id,
            "request_id": f"r_{request_id.hex[:8]}",
            **({"image_b64": body.image_b64} if body.image_b64 is not None else {}),
            **chosen,
        }
    if body.mode == "rag":
        return {
            "mode": "rag",
            "question": body.message,
            "index_version_id": body.index_version_id,
            **chosen,
        }
    if body.mode == "caption":
        return {"mode": "caption", "image_b64": body.image_b64}
    if body.mode == "translate":
        assert body.translate is not None
        return {
            "mode": "translate",
            "question": body.message,
            "target": body.translate.target,
            "source": body.translate.source,
            "adapter_version_id": body.translate.adapter_version_id,
        }
    if body.mode == "images":
        return {
            "mode": "images",
            "question": body.message,
            "labelled_version_id": body.labelled_version_id,
        }
    return {"mode": "llm", "messages": messages, **chosen}


def _alternative(event: Json) -> Json | None:
    """ADR-0026 rule 30: *Search images* and *Generate*, each other's runner-up, offer the
    other; ADR-0025 Addendum A rule 5: so do *Translate* and the LLM."""
    pair = {event.get("route"), event.get("runner_up")}
    if pair == {"images", "image_gen"}:
        return {"mode": "generate" if event.get("route") == "images" else "images"}
    if pair == {"translator", "llm"}:
        return {"mode": "llm" if event.get("route") == "translator" else "translate"}
    return None


async def _relay(
    request: Request,
    forward: ChatForward,
    body: ChatRequest,
    prepared: tuple[str, int, list[Json]],
    enqueue: Callable[[Any], None],
    bus: Bus,
    sample: Json | None = None,
) -> AsyncIterator[str]:
    session_id, message_id, messages = prepared
    turn = _Turn(session_id=session_id, mode=body.mode)
    upstream: Upstream | None = None
    try:
        yield sse("session", {"session_id": session_id, "message_id": message_id})
        if sample is not None:  # SCR-03's Translate a sample: the reference (SCREENS.md v9)
            turn.see("sample", sample)
            yield sse("sample", sample)
        try:
            upstream = await run_in_threadpool(forward, _payload(body, messages, turn.request_id))
        except DependencyUnavailable as exc:
            problem = {
                "code": exc.code,
                "detail": str(exc),
                "suggested_action": exc.suggested_action,
            }
            turn.see("error", problem)
            yield sse("error", problem)
            return
        if upstream.problem is not None:
            turn.see("error", upstream.problem)
            yield sse("error", upstream.problem)
            return
        events = upstream.lines()
        while True:
            if await request.is_disconnected():
                break
            event = await run_in_threadpool(next, events, None)
            if event is None:
                break
            name = str(event.pop("event", "token"))
            turn.see(name, event)
            yield sse(name, event)
            if name == "route":
                offer = _alternative(event)
                if offer is not None:
                    turn.see("alternative", offer)
                    yield sse("alternative", offer)
            if name == "handoff" and event.get("to") == "translate":  # ADR-0028 A6: NLLB
                upstream.close()
                upstream = None
                settings = TranslateSettings(
                    target=event["target"], source=event["source"], engine="better"
                )
                async for chunk in follow_translation(
                    request,
                    turn.see,
                    str(event.get("text") or body.message),
                    settings,
                    True,
                    session_id,
                    enqueue=enqueue,
                    bus=bus,
                    started=turn.started,
                    how=event.get("how"),
                ):
                    yield chunk
                break
            if name == "handoff":  # rule 29: the API makes the images
                upstream.close()
                upstream = None
                generate = generate_request(
                    str(event.get("prompt") or body.message), body.generate, session_id
                )
                async for chunk in follow(
                    request, turn.see, generate, enqueue=enqueue, bus=bus, started=turn.started
                ):
                    yield chunk
                break
    finally:
        if upstream is not None:
            upstream.close()
        _store(turn)  # the stream may have been cancelled: store without awaiting


async def _generate(
    request: Request,
    body: ChatRequest,
    prepared: tuple[str, int, list[Json]],
    enqueue: Callable[[Any], None],
    bus: Bus,
) -> AsyncIterator[str]:
    """*Generate* mode (rule 28): no ``inference`` call; the API makes and follows the job."""
    session_id, message_id, _ = prepared
    turn = _Turn(session_id=session_id, mode="generate")
    try:
        yield sse("session", {"session_id": session_id, "message_id": message_id})
        generate = generate_request(body.message, body.generate, session_id)
        async for chunk in follow(
            request, turn.see, generate, enqueue=enqueue, bus=bus, started=turn.started
        ):
            yield chunk
    finally:
        _store(turn)


async def _translate(
    request: Request,
    forward: ChatForward,
    body: ChatRequest,
    prepared: tuple[str, int, list[Json]],
    enqueue: Callable[[Any], None],
    bus: Bus,
    detected: bool,
    sample: Json | None = None,
) -> AsyncIterator[str]:
    """*Translate* (ADR-0028 rule 33, Addendum A1). *Fast* is ``inference``'s; a direction
    *Fast* lacks (Hindi and Kannada) is refused with *Better* offered; *Better* is the NLLB
    job, which the API makes and follows."""
    settings = body.translate
    assert settings is not None
    if settings.engine == "fast" and fast_covers(settings):
        # inference finds the source itself when it was detected, so its answer says so
        sent = settings if not detected else settings.model_copy(update={"source": None})
        async for chunk in _relay(
            request,
            forward,
            body.model_copy(update={"translate": sent}),
            prepared,
            enqueue,
            bus,
            sample,
        ):
            yield chunk
        return
    session_id, message_id, _ = prepared
    turn = _Turn(session_id=session_id, mode="translate")
    try:
        yield sse("session", {"session_id": session_id, "message_id": message_id})
        if sample is not None:
            turn.see("sample", sample)
            yield sse("sample", sample)
        if settings.engine == "fast":
            assert settings.source is not None
            problem = {
                "code": "pair_unsupported",
                "detail": fast_lacks(settings.source, settings.target),
                "suggested_action": USE_BETTER,
            }
            turn.see("error", problem)
            yield sse("error", problem)
            offer = {"mode": "translate", "engine": "better"}
            turn.see("alternative", offer)
            yield sse("alternative", offer)
            return
        async for chunk in follow_translation(
            request,
            turn.see,
            body.message,
            settings,
            detected,
            session_id,
            enqueue=enqueue,
            bus=bus,
            started=turn.started,
        ):
            yield chunk
    finally:
        _store(turn)


@router.post(
    "/chat",
    responses={200: {"content": {"text/event-stream": {}}, "description": "The answer as SSE"}},
)
async def chat(
    body: ChatRequest,
    request: Request,
    forward: Annotated[ChatForward, Depends(get_chat_forward)],
    enqueue: Queue,
    bus: Redis,
) -> StreamingResponse:
    """Ask the LLM (LLM-1.1), or generate (IMG-1.1). The answer streams as server-sent
    events: ``session``, ``meta``, ``token``…, ``done``; for *Generate*, ``meta``,
    ``progress``…, ``generated``, ``done``; or ``error`` with a problem document."""
    if body.mode == "generate":
        generate_request(body.message, body.generate, "cs_000000000000")  # refused early
        prepared = await run_in_threadpool(_prepare, body, None)
        return StreamingResponse(
            _generate(request, body, prepared, enqueue, bus),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    if body.mode == "translate":
        settings, detected = resolve(body.message, body.translate)  # refused early
        body = body.model_copy(update={"translate": settings})
        sample = (
            await run_in_threadpool(sample_details, settings.sample)
            if settings.sample is not None
            else None
        )
        prepared = await run_in_threadpool(_prepare, body, None)
        return StreamingResponse(
            _translate(request, forward, body, prepared, enqueue, bus, detected, sample),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    if body.mode == "images" and body.labelled_version_id is None:
        raise ValidationFailed(
            "Image search needs a labelled version to search; none was given.",
            suggested_action="Pick a version with CLIP vectors (one made by label or after it).",
            errors=[
                {
                    "loc": ["body", "labelled_version_id"],
                    "msg": "required for images",
                    "code": "missing",
                }
            ],
        )
    if body.mode == "rag" and body.index_version_id is None:
        raise ValidationFailed(
            "RAG answers from an index version; none was given.",
            suggested_action="Pick the corpus's index version.",
            errors=[
                {"loc": ["body", "index_version_id"], "msg": "required for rag", "code": "missing"}
            ],
        )
    image: Json | None = None
    if body.mode == "caption" and body.image_b64 is None:
        raise ValidationFailed(
            "Caption describes an attached image; none was attached.",
            suggested_action="Attach a JPEG, PNG or WebP image of at most 8 MB.",
            errors=[{"loc": ["body", "image_b64"], "msg": "required", "code": "missing"}],
        )
    if body.image_b64 is not None:
        if body.mode not in ("auto", "caption"):
            raise ValidationFailed(
                "Only Auto and Caption take an image: they give it to the captioner.",
                suggested_action="Send the message in Auto or Caption.",
                errors=[
                    {
                        "loc": ["body", "image_b64"],
                        "msg": "only in auto and caption modes",
                        "code": "invalid",
                    }
                ],
            )
        image = await run_in_threadpool(_read_image, body.image_b64)
    await run_in_threadpool(_check, body)
    body = await run_in_threadpool(_with_latest, body)
    prepared = await run_in_threadpool(_prepare, body, image)
    return StreamingResponse(
        _relay(request, forward, body, prepared, enqueue, bus),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------- what to ask


class IndexChoice(BaseModel):
    version_id: str
    dataset: str
    chunks: int
    chunk_tokens: int | None
    created_at: datetime


class ImageChoice(BaseModel):
    version_id: str
    dataset: str
    stage: str
    images: int
    created_at: datetime


class LlmChoice(BaseModel):
    name: str
    display: str
    revision: str
    bytes: int
    default: bool
    """The one answering when the request names none."""


class ChatSources(BaseModel):
    indexes: list[IndexChoice]
    images: list[ImageChoice]
    llms: list[LlmChoice]
    """The LLMs the composer offers (UI-1.1): pulled allow-list models of role llm."""


class TranslateLanguage(BaseModel):
    code: str
    """The code a request names: ISO 639-1 where there is one, else NLLB's."""
    name: str
    nllb: str
    script: str
    """NLLB's script tag (``Latn``, ``Deva``, ``Hans`` …)."""
    rtl: bool
    measured: bool
    """OC-24: en, hi and kn have test sets here; the rest are offered, not measured."""


class FastDirection(BaseModel):
    source: str
    target: str
    model: str
    score: str
    """The model card's Tatoeba BLEU, or this app's measurement (the menu's tooltip)."""


class TranslateLanguages(BaseModel):
    """Every language *Translate* offers (ADR-0028 Addendum B; SCREENS.md v10)."""

    languages: list[TranslateLanguage]
    """*Better*'s: NLLB-200's 202, A to Z by name."""
    fast: list[FastDirection]
    """*Fast*'s ten directions, each language with English."""
    script_defaults: dict[str, str]
    """A shared script's language when detection cannot tell (rule B3)."""
    script_names: dict[str, str]


class TranslateAdapterView(BaseModel):
    version_id: str
    name: str | None
    """The lineage's name, e.g. "MarianMT en→hi · LoRA · iitb50k"."""
    val_loss: float | None
    trained_at: str | None
    weights_bytes: int | None = None


class TranslateAdapters(BaseModel):
    items: list[TranslateAdapterView]


@router.get("/translate/adapters", response_model=TranslateAdapters)
def translate_adapters(
    source: Annotated[str, Query(min_length=2, max_length=8)],
    target: Annotated[str, Query(min_length=2, max_length=8)],
) -> Json:
    """*Fast*'s adapters for ``source`` → ``target``, newest first: SCR-12's *Adapter* menu
    (TRANS-1.2, ADR-0028 rule 6). Empty for a direction *Fast* lacks."""
    from stratal.translate.adapters import adapters_for

    with Session(get_engine()) as session:
        found = adapters_for(session, get_settings().data_dir, source, target)
    return {
        "items": [
            {
                "version_id": a.version_id,
                "name": a.lineage,
                "val_loss": a.val_loss,
                "trained_at": a.trained_at,
                "weights_bytes": a.weights_bytes,
            }
            for a in found
        ]
    }


@router.get("/translate/languages", response_model=TranslateLanguages)
def translate_languages() -> Json:
    """The languages of *Translate*'s two engines, for SCR-12's menus (TRANS-1.1, UI-1.1;
    ADR-0028 Addendum B). Fixed by the code and the allow-list: no model is loaded."""
    from stratal.translate import languages as table
    from stratal.translate.pairs import DIRECTIONS

    return {
        "languages": [
            {
                "code": lang.code,
                "name": lang.name,
                "nllb": lang.nllb,
                "script": lang.script,
                "rtl": lang.script in table.RTL_SCRIPTS,
                "measured": lang.code in table.MEASURED,
            }
            for lang in sorted(table.LANGUAGES, key=lambda lang: lang.name)
        ],
        "fast": [
            {"source": d.source, "target": d.target, "model": d.model, "score": d.score}
            for d in DIRECTIONS.values()
        ],
        "script_defaults": table.DEFAULTS,
        "script_names": table.SCRIPT_NAMES,
    }


IMAGE_STAGES = ("label", "filter", "refine", "split")
"""Versions of image–caption datasets the label stage has run on, so they have CLIP vectors."""


@router.get("/chat/sources", response_model=ChatSources)
def chat_sources() -> Json:
    """What SCR-12's composer offers: index versions for *RAG*, newest first, and labelled
    image versions for *Images* (SCREENS.md v5)."""
    with Session(get_engine()) as session:
        rows = session.execute(
            select(DatasetVersion, Dataset.slug)
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .where(
                (DatasetVersion.stage == "index")
                | (
                    (DatasetVersion.dtype == "image_caption")
                    & DatasetVersion.stage.in_(IMAGE_STAGES)
                )
            )
            .order_by(DatasetVersion.created_at.desc())
        ).all()
        parents = {
            v.version_id: dict(v.config)
            for v in session.scalars(
                select(DatasetVersion).where(
                    DatasetVersion.version_id.in_(
                        [
                            r.parent_version_id
                            for r, _ in rows
                            if r.stage == "index" and r.parent_version_id
                        ]
                    )
                )
            )
        }
    indexes: list[Json] = []
    images: list[Json] = []
    for version, slug in rows:
        accepted = int((version.counts or {}).get("accepted", 0))
        if version.stage == "index":
            config = parents.get(version.parent_version_id or "", {})
            indexes.append(
                {
                    "version_id": version.version_id,
                    "dataset": slug,
                    "chunks": accepted,
                    "chunk_tokens": config.get("chunk_tokens"),
                    "created_at": version.created_at,
                }
            )
        elif accepted:  # a version with no accepted image has nothing to search
            images.append(
                {
                    "version_id": version.version_id,
                    "dataset": slug,
                    "stage": version.stage,
                    "images": accepted,
                    "created_at": version.created_at,
                }
            )
    return {
        "indexes": indexes,
        "images": images,
        "llms": llm_choices(get_settings().data_dir),
    }


# ---------------------------------------------------------------------------- conversations


class SessionSummary(BaseModel):
    id: str
    title: str
    mode: str | None
    created_at: datetime
    updated_at: datetime


class SessionList(BaseModel):
    items: list[SessionSummary]


class RequestTimings(BaseModel):
    route: str
    model: str | None
    revision: str | None
    device: str | None
    index_version_id: str | None
    cold_start: bool
    load_ms: float | None
    ttft_ms: float | None
    total_ms: float | None
    prompt_tokens: int | None
    output_tokens: int | None
    tokens_per_s: float | None
    status: str
    error_code: str | None
    routed_by: str | None
    fallback_from: str | None
    fallback_reason: str | None


class MessageOut(BaseModel):
    id: int
    role: str
    mode: str
    content: str
    citations: list[Any] | None
    details: dict[str, Any] | None
    request: RequestTimings | None
    created_at: datetime


class SessionOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut]


@router.get("/chat/sessions", response_model=SessionList)
def list_sessions(limit: int = 100) -> Json:
    """Conversations, newest first, with the mode of their last message (SCR-12)."""
    last_mode = (
        select(ChatMessage.mode)
        .where(ChatMessage.session_id == ChatSession.id)
        .order_by(ChatMessage.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    with Session(get_engine()) as session:
        rows = session.execute(
            select(ChatSession, last_mode)
            .order_by(ChatSession.updated_at.desc())
            .limit(max(1, min(limit, 500)))
        ).all()
        items = [
            {
                "id": chat.id,
                "title": chat.title,
                "mode": mode,
                "created_at": chat.created_at,
                "updated_at": chat.updated_at,
            }
            for chat, mode in rows
        ]
    return {"items": items}


def _timings(row: InferenceRequest | None) -> Json | None:
    if row is None:
        return None
    names = RequestTimings.model_fields
    return {name: getattr(row, name) for name in names}


@router.get("/chat/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: str) -> Json:
    with Session(get_engine()) as session:
        chat = session.get(ChatSession, session_id)
        if chat is None:
            raise NotFound(f"Conversation {session_id} was deleted or never existed.")
        rows = session.execute(
            select(ChatMessage, InferenceRequest)
            .outerjoin(InferenceRequest, InferenceRequest.id == ChatMessage.request_id)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id)
        ).all()
        return {
            "id": chat.id,
            "title": chat.title,
            "created_at": chat.created_at,
            "updated_at": chat.updated_at,
            "messages": [
                {
                    "id": message.id,
                    "role": message.role,
                    "mode": message.mode,
                    "content": message.content,
                    "citations": message.citations,
                    "details": message.details,
                    "request": _timings(timing),
                    "created_at": message.created_at,
                }
                for message, timing in rows
            ],
        }


@router.delete("/chat/sessions/{session_id}", status_code=204)
def delete_session(session_id: str) -> Response:
    """Delete a conversation and its messages; its requests' timings stay (NFR-6)."""
    with Session(get_engine()) as session, session.begin():
        chat = session.get(ChatSession, session_id)
        if chat is None:
            raise NotFound(f"Conversation {session_id} was deleted or never existed.")
        folders = _generation_ids(session, [session_id])
        session.delete(chat)
    _remove_generated(folders)
    return Response(status_code=204)


def _generation_ids(session: Session, session_ids: list[str]) -> list[str]:
    """Their rows go with the conversation (cascade); their folders are removed after it
    (ADR-0026 rule 27)."""
    if not session_ids:
        return []
    query = select(Generation.id).where(Generation.session_id.in_(session_ids))
    return list(session.scalars(query))


def _remove_generated(generation_ids: list[str]) -> None:
    import shutil

    from stratal.image.generate_stage import generated_dir

    data_dir = get_settings().data_dir
    for generation_id in generation_ids:
        shutil.rmtree(generated_dir(data_dir, generation_id), ignore_errors=True)


class DeleteSessions(BaseModel):
    """Conversations to delete (LLM-1.2): by ID, or every one last updated in a range (a
    time period's group on SCR-12), or both."""

    model_config = ConfigDict(extra="forbid")

    ids: list[str] = Field(default_factory=lambda: list[str](), max_length=5_000)
    updated_from: datetime | None = None
    updated_to: datetime | None = None


class DeletedSessions(BaseModel):
    deleted: int
    ids: list[str]


@router.post("/chat/sessions/delete", response_model=DeletedSessions)
def delete_sessions(body: DeleteSessions) -> Json:
    """Delete several conversations at once, with their messages; their requests' timings
    stay (NFR-6, ADR-0024 rule 10). A range needs both ends."""
    ranged = body.updated_from is not None or body.updated_to is not None
    if ranged and (body.updated_from is None or body.updated_to is None):
        raise ValidationFailed(
            "A range needs both updated_from and updated_to.",
            errors=[{"loc": ["body", "updated_to"], "msg": "both ends", "code": "missing"}],
        )
    if not body.ids and not ranged:
        raise ValidationFailed("Name the conversations to delete, by ID or by a range.")
    with Session(get_engine()) as session, session.begin():
        chosen = set(session.scalars(select(ChatSession.id).where(ChatSession.id.in_(body.ids))))
        if body.updated_from is not None and body.updated_to is not None:
            chosen |= set(
                session.scalars(
                    select(ChatSession.id).where(
                        ChatSession.updated_at >= body.updated_from,
                        ChatSession.updated_at < body.updated_to,
                    )
                )
            )
        ids = sorted(chosen)
        folders = _generation_ids(session, ids)
        if ids:
            session.execute(delete(ChatSession).where(ChatSession.id.in_(ids)))
    _remove_generated(folders)
    return {"deleted": len(ids), "ids": ids}
