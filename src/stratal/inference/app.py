"""The inference service's HTTP side (REG-1.4, ADR-0016 rule 1).

Reachable only on the Compose network; clients go through the API's
``POST /api/v1/models/{version_id}/predict``, which forwards here. Errors are
the same RFC 9457 problem documents as the API's (ADR-0011), so the API can pass
them through unchanged.
"""

import json
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Sequence
from typing import Any, Literal, Protocol

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratal.api.problem import install_error_handlers
from stratal.core.errors import LlmUnavailable, RouteUnavailable, StratalError
from stratal.inference.auto import AutoRequest
from stratal.inference.translation import translation_events
from stratal.pretrained.catalog import get_model
from stratal.translate.config import Language  # Addendum B1: checked per engine


class Predictor(Protocol):
    """What the app needs from :class:`stratal.inference.holder.ModelHolder`."""

    def predict(self, version_id: str, image: Image.Image) -> dict[str, Any]: ...
    def check_input(self, version_id: str, given: str) -> None: ...
    def predict_values(
        self, version_id: str, *, record: dict[str, Any] | None = None, text: str | None = None
    ) -> dict[str, Any]: ...
    def generate(
        self,
        version_id: str,
        *,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        seed: int | None = None,
    ) -> dict[str, Any]: ...
    def translate(
        self,
        text: str,
        *,
        target: str,
        source: str | None = None,
        adapter_version_id: str | None = None,
    ) -> dict[str, Any]: ...
    def m19_predict(self, version_id: str, payload: dict[str, Any]) -> dict[str, Any]: ...
    def status(self) -> dict[str, Any]: ...


class Chatter(Protocol):
    """What the app needs from :class:`stratal.inference.llm.LlmAdapter` (ADR-0021)."""

    def start(
        self,
        messages: list[dict[str, Any]],
        *,
        route: str = "llm",
        extra: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Any: ...
    def status(self) -> dict[str, Any]: ...
    def release(self, name: str) -> bool: ...


class GenerateBody(BaseModel):
    """Autoregressive LM completion request forwarded from the API (LLM-6.1, ADR-0031 §3)."""

    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(pattern=r"^mv_[0-9a-f]{12}$")
    prompt: str = Field(min_length=1, max_length=8_000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)


class M19PredictBody(BaseModel):
    """Interactive inference request for M19 dense/multimodal versions (REG-1.4, ADR-0033)."""

    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(pattern=r"^mv_[0-9a-f]{12}$")
    image_b64: str | None = Field(default=None, max_length=16_000_000)
    blob: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    conf_threshold: float | None = Field(default=None, ge=0.001, le=0.99)
    nms_iou: float | None = Field(default=None, ge=0.05, le=0.95)
    mode: Literal["zero_shot", "retrieve"] | None = None
    candidate_labels: list[str] | None = Field(default=None, max_length=64)
    query: str | None = Field(default=None, max_length=1_000)
    prompt: str | None = Field(default=None, max_length=2_000)
    top_k: int | None = Field(default=None, ge=0, le=200)
    max_tokens: int | None = Field(default=None, ge=1, le=128)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    seed: int | None = Field(default=None, ge=0)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=60_000)


class ChatBody(BaseModel):
    """A conversation for the LLM, or a question for RAG, as the API builds it (ADR-0021
    rule 8, ADR-0022 rules 5 to 8)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["auto", "llm", "rag", "images", "translate", "caption"] = "llm"
    messages: list[ChatMessage] = Field(default_factory=lambda: list[ChatMessage](), max_length=64)
    question: str | None = Field(default=None, max_length=8_000)
    index_version_id: str | None = Field(default=None, pattern=r"^ds_[0-9a-f]{12}$")
    labelled_version_id: str | None = Field(default=None, pattern=r"^ds_[0-9a-f]{12}$")
    k: int | None = Field(default=None, ge=1, le=20)
    model: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.\-]{1,63}$")
    """The LLM that answers, by catalog name (UI-1.1); the current one when left out."""
    image_b64: str | None = Field(default=None, max_length=12_000_000)
    """An attached image, in *auto* and *caption* modes (ADR-0025 rule 9, ADR-0028 rule 34)."""
    target: Language | None = None
    """*Translate*: the language to translate into (ADR-0028 rule 33)."""
    source: Language | None = None
    """*Translate*: the source language; found from the script when left out (rule 5)."""
    adapter_version_id: str | None = Field(default=None, pattern=r"^mv_[0-9a-z]{12}$")
    request_id: str = Field(default="r_unknown", pattern=r"^r_[0-9a-z]{1,32}$")

    @model_validator(mode="after")
    def _complete(self) -> "ChatBody":
        if self.mode == "llm" and not self.messages:
            raise ValueError("llm mode needs messages")
        if self.mode == "auto" and (not self.question or not self.messages):
            raise ValueError("auto mode needs a question and messages")
        if self.mode == "rag" and (not self.question or not self.index_version_id):
            raise ValueError("rag mode needs a question and an index_version_id")
        if self.mode == "images" and (not self.question or not self.labelled_version_id):
            raise ValueError("images mode needs a question and a labelled_version_id")
        if self.mode == "translate" and (not self.question or not self.target):
            raise ValueError("translate mode needs a question and a target")
        if self.mode == "caption" and not self.image_b64:
            raise ValueError("caption mode needs an image_b64")
        return self


class Images(Protocol):
    """What the app needs from :class:`stratal.inference.image_search.ImageSearch`."""

    def search(self, text: str, version_id: str, k: int = 10) -> Iterator[dict[str, Any]]: ...
    def release(self) -> None: ...
    def forget(self, versions: Sequence[str]) -> None: ...


class Rag(Protocol):
    """What the app needs from :class:`stratal.inference.rag.RagService`."""

    def start(
        self,
        question: str,
        index_version_id: str,
        k: int | None = None,
        *,
        model: str | None = None,
    ) -> Iterator[dict[str, Any]]: ...


class Auto(Protocol):
    """What the app needs from :class:`stratal.inference.router.AutoRouter` (ADR-0025)."""

    def start(self, request: AutoRequest) -> Iterator[dict[str, Any]]: ...


class Cache(Protocol):
    """What ``/release`` needs from :class:`stratal.inference.rag.Retriever`."""

    def release(self) -> None: ...
    def forget(self, versions: Sequence[str]) -> None: ...


class ReleaseBody(BaseModel):
    """What a purge is about to delete (ADR-0024 rule 6): downloaded models by catalog
    name, and dataset versions whose cached data must go."""

    model_config = ConfigDict(extra="forbid")

    models: list[str] = Field(default_factory=lambda: list[str](), max_length=32)
    versions: list[str] = Field(default_factory=lambda: list[str](), max_length=100_000)


def _problem_event(exc: Exception) -> dict[str, Any]:
    error = exc if isinstance(exc, StratalError) else LlmUnavailable(f"The answer stopped: {exc}")
    return {
        "event": "error",
        "code": error.code,
        "title": error.title,
        "status": error.http_status,
        "detail": str(error),
        "suggested_action": error.suggested_action,
    }


def ndjson(events: Iterator[dict[str, Any]]) -> Generator[str]:
    """One JSON object per line; a failure after the first line becomes an ``error`` event,
    since the status line has been sent by then. Closing this closes ``events``."""
    try:
        for event in events:
            yield json.dumps(event) + "\n"
    except Exception as exc:
        yield json.dumps(_problem_event(exc)) + "\n"
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            close()


async def closing_stream(lines: Iterator[str]) -> AsyncGenerator[str]:
    """Stream a blocking iterator, and close it when the client goes away (LLM-1.1 Stop).

    Starlette runs a plain iterator in a worker thread and, on a disconnect, cancels the
    task without closing it, so its ``finally`` blocks never ran: Ollama kept generating
    and the LLM stayed claimed until the next request timed out. Here the cancellation
    reaches this generator, which closes ``lines`` (and through :func:`ndjson` the
    events), freeing the LLM at once."""
    try:
        while True:
            line = await run_in_threadpool(next, lines, None)
            if line is None:
                return
            yield line
    finally:
        # The worker thread has finished its ``next`` by now (a cancelled
        # ``run_in_threadpool`` waits for it), so closing cannot race it.
        close = getattr(lines, "close", None)
        if close is not None:
            close()


def _ndjson_response(events: Iterator[dict[str, Any]]) -> StreamingResponse:
    return StreamingResponse(closing_stream(ndjson(events)), media_type="application/x-ndjson")


ImageDecoder = Any
"""``(image_b64=, blob=) -> PIL image``; :func:`stratal.inference.holder.decode_image`."""


class TranslateBody(BaseModel):
    """``POST /translate`` (TRANS-1.1, ADR-0028 rule 7): MarianMT, the *Fast* engine."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, description="At most 2,000 characters (rule 4).")
    target: Language
    source: Language | None = Field(
        default=None, description="Null: found from the text's script (rule 5)."
    )
    adapter_version_id: str | None = Field(default=None, pattern=r"^mv_[0-9a-z]{12}$")


class PredictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(pattern=r"^mv_[0-9a-z]{12}$")
    image_b64: str | None = Field(default=None, description="An image file, base64-encoded.")
    blob: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="A file of the data folder's blob store, by its SHA-256.",
    )
    record: dict[str, Any] | None = Field(
        default=None,
        description="A table model's input: one value per feature column, by name; null to "
        "impute (ADR-0019 rule 21).",
    )
    text: str | None = Field(default=None, description="A text model's input.")

    @model_validator(mode="after")
    def _one_input(self) -> "PredictBody":
        given = [n for n in ("image", "record", "text") if self._given(n)]
        if len(given) != 1:
            raise ValueError("send exactly one input: image_b64 or blob, record, or text")
        return self

    def _given(self, name: str) -> bool:
        if name == "image":
            return self.image_b64 is not None or self.blob is not None
        return getattr(self, name) is not None


def create_inference_app(
    holder: Predictor,
    decode: ImageDecoder,
    llm: Chatter | None = None,
    rag: Rag | None = None,
    images: Images | None = None,
    retriever: Cache | None = None,
    auto: Auto | None = None,
    release_captioner: Callable[[], None] | None = None,
    describe: Callable[[Image.Image], Iterator[dict[str, Any]]] | None = None,
) -> FastAPI:
    app = FastAPI(title="Stratal inference", docs_url=None, redoc_url=None)
    install_error_handlers(app)

    @app.post("/predict")
    def predict(body: PredictBody) -> dict[str, Any]:
        if body.record is not None or body.text is not None:
            return holder.predict_values(body.version_id, record=body.record, text=body.text)
        holder.check_input(body.version_id, "image")  # before reading an image it would refuse
        image = decode(image_b64=body.image_b64, blob=body.blob)
        return holder.predict(body.version_id, image)

    @app.post("/generate")
    def generate(body: GenerateBody) -> dict[str, Any]:
        """Autoregressive completion from a from-scratch LM/MoE model (LLM-6.1, ADR-0031 §3)."""
        return holder.generate(
            body.version_id,
            prompt=body.prompt,
            max_new_tokens=body.max_new_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            repetition_penalty=body.repetition_penalty,
            seed=body.seed,
        )

    @app.post("/translate")
    def translate(body: TranslateBody) -> dict[str, Any]:
        """One translation with MarianMT on the card (TRANS-1.1, ADR-0028 rules 2 to 7)."""
        return holder.translate(
            body.text,
            target=body.target,
            source=body.source,
            adapter_version_id=body.adapter_version_id,
        )

    @app.post("/m19-predict")
    def m19_predict(body: M19PredictBody) -> dict[str, Any]:
        """Interactive dense prediction or multimodal inference (REG-1.4, ADR-0033 §4)."""
        return holder.m19_predict(
            body.version_id, body.model_dump(exclude={"version_id"}, exclude_none=True)
        )

    @app.get("/status")
    def status() -> dict[str, Any]:
        result = holder.status()
        if llm is not None:
            result["llm"] = llm.status()
        return result

    @app.post("/chat")
    def chat(body: ChatBody) -> StreamingResponse:
        """Stream one answer from the LLM (LLM-1.1). Queueing, the lease and the load happen
        before the response starts, so a refusal is an ordinary problem document. In *auto*
        mode the router's choice streams first, so a later refusal is an ``error`` event."""
        if body.mode == "auto":
            if auto is None:
                raise RouteUnavailable("This inference service runs without the router.")
            assert body.question is not None
            image = None if body.image_b64 is None else decode(image_b64=body.image_b64, blob=None)
            request = AutoRequest(
                question=body.question,
                messages=[m.model_dump() for m in body.messages],
                index_version_id=body.index_version_id,
                labelled_version_id=body.labelled_version_id,
                model=body.model,
                image=image,
                request_id=body.request_id,
            )
            return _ndjson_response(auto.start(request))
        if body.mode == "caption":  # ADR-0028 rule 34: Florence-2 alone, no LLM rewrite
            if describe is None:
                raise RouteUnavailable("This inference service runs without the captioner.")
            assert body.image_b64 is not None
            return _ndjson_response(describe(decode(image_b64=body.image_b64, blob=None)))
        if body.mode == "translate":  # *Fast* (ADR-0028 rule 33): refusals come first
            assert body.question is not None and body.target is not None
            started = time.monotonic()
            result = holder.translate(
                body.question,
                target=body.target,
                source=body.source,
                adapter_version_id=body.adapter_version_id,
            )
            return _ndjson_response(translation_events(result, started=started))
        if body.mode == "images":
            if images is None:
                raise LlmUnavailable("This inference service runs without image search.")
            assert body.question is not None and body.labelled_version_id is not None
            found = images.search(body.question, body.labelled_version_id, body.k or 10)
            return _ndjson_response(found)
        if body.mode == "rag":
            if rag is None:
                raise LlmUnavailable("This inference service runs without retrieval.")
            assert body.question is not None and body.index_version_id is not None
            events = rag.start(body.question, body.index_version_id, body.k, model=body.model)
            return _ndjson_response(events)
        if llm is None:
            raise LlmUnavailable("This inference service runs without the LLM.")
        generation = llm.start([m.model_dump() for m in body.messages], model=body.model)
        return _ndjson_response(generation.events())

    @app.post("/release")
    def release(body: ReleaseBody) -> dict[str, Any]:
        """Let go of what a purge deletes (ADR-0024 rule 6): unload a downloaded model and
        forget Ollama's copy, drop cached embedders and towers, and forget deleted versions'
        cached data. A model an answer is using right now is ``busy``: the purge refuses."""
        released: list[str] = []
        busy: list[str] = []
        from stratal.core.settings import get_settings

        mdir = get_settings().data_dir / "models"
        for name in body.models:
            role = get_model(name, models_dir=mdir).role
            if role == "llm":
                if llm is not None and not llm.release(name):
                    busy.append(name)
                    continue
            elif role == "embedding" and retriever is not None:
                retriever.release()
            elif role == "clip" and images is not None:
                images.release()
            elif role == "captioner" and release_captioner is not None:
                release_captioner()
            released.append(name)
        if body.versions:
            for cache in (retriever, images):
                if cache is not None:
                    cache.forget(body.versions)
        return {"released": released, "busy": busy}

    return app
