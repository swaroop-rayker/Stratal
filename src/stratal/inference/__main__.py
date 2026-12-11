"""``python -m stratal.inference``: the inference service (REG-1.4, ADR-0016).

Starts the model holder, its background check (idle release, waiting jobs), and
the HTTP app on ``inference_port``. It holds no model until the first request.
"""

import functools
import signal
import sys
import threading
from pathlib import Path
from types import FrameType
from typing import Any

import uvicorn

from stratal.core.bus import Bus
from stratal.core.errors import NoImageEmbeddings, NotFound, StratalError
from stratal.core.logging import configure_logging, get_logger
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.inference.app import create_inference_app
from stratal.inference.assistant import Assistant
from stratal.inference.auto import AutoRequest, Events
from stratal.inference.captions import MAX_NEW_TOKENS, TASK, ImageDescriber
from stratal.inference.classify import CentroidClassifier
from stratal.inference.holder import CAPTIONER, ModelHolder, decode_image
from stratal.inference.image_search import ImageSearch
from stratal.inference.llm import LlmAdapter, NvmlCard, OllamaHttp
from stratal.inference.rag import RagService, Retriever
from stratal.inference.router import AutoRouter, Handlers
from stratal.inference.tools import SuiteTools
from stratal.inference.translation import Translate, auto_translation
from stratal.label.hf import load_captioner
from stratal.mon.emitter import StreamEmitter
from stratal.mon.sink import StreamSink


def _prepare_llm(llm: LlmAdapter, log: Any) -> None:
    """Create Ollama's model from the verified file at start-up, so the first chat does not
    wait for the copy (ADR-0021 rule 2). A failure is retried by the first chat."""
    try:
        llm.ensure_model()
    except Exception as exc:
        log.warning("llm_prepare_failed", reason=str(exc))


def auto_handlers(
    llm: LlmAdapter,
    rag: RagService,
    images: ImageSearch,
    describer: ImageDescriber,
    assistant: Assistant,
    translator: Translate,
) -> Handlers:
    """How each route starts (ADR-0025 rule 2). A route left out is ``route_unavailable``."""

    def ask_llm(request: AutoRequest) -> Events:
        return llm.start(request.messages, model=request.model).events()

    def _index(request: AutoRequest) -> str:
        if request.index_version_id is None:
            raise NotFound(
                "There is no index version to answer from.",
                suggested_action="Ingest a corpus and run it to index (Datasets).",
            )
        return request.index_version_id

    def ask_rag(request: AutoRequest) -> Events:
        return rag.start(request.question, _index(request), model=request.model)

    def search_images(request: AutoRequest) -> Events:
        if request.labelled_version_id is None:
            raise NoImageEmbeddings(
                "There is no labelled version with CLIP vectors to search.",
                suggested_action="Run an image dataset's label stage first.",
            )
        return images.search(request.question, request.labelled_version_id)

    def sources_only(request: AutoRequest, error: StratalError) -> Events:
        return rag.sources_only(request.question, _index(request), error)

    def describe(request: AutoRequest) -> Events:
        return describer.start(request.image)

    def look_up(request: AutoRequest) -> Events:
        return assistant.start(request.question, model=request.model)

    def translate(request: AutoRequest) -> Events:
        """ADR-0025 Addendum A: Fast, a hand-off to Better, or asked back."""
        return auto_translation(request.question, translator)

    def hand_off(request: AutoRequest) -> Events:
        """ADR-0026 rule 29: the API makes the generation; the router only says so."""
        return iter([{"event": "handoff", "to": "generate", "prompt": request.question}])

    return Handlers(
        routes={
            "llm": ask_llm,
            "rag": ask_rag,
            "images": search_images,
            "captioner": describe,
            "assistant": look_up,
            "image_gen": hand_off,
            "translator": translate,
        },
        sources_only=sources_only,
    )


def _prepare_router(classifier: CentroidClassifier, log: Any) -> None:
    """Embed the router's examples at start-up, so the first *Auto* message does not wait. A
    failure is retried by that message."""
    try:
        classifier.prepare()
    except Exception as exc:
        log.warning("router_prepare_failed", reason=str(exc))


def _load_translator(models_dir: Path, name: str, prefix: str, adapter_dir: Path | None) -> Any:
    """MarianMT on the card (TRANS-1.1, ADR-0028 rule 2); imported here, as transformers is
    heavy and only this path needs it."""
    from stratal.translate.marian import MarianTranslator

    return MarianTranslator(name, models_dir, prefix=prefix, adapter_dir=adapter_dir)


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level, sys.stderr)
    log = get_logger("stratal.inference")
    bus = Bus(settings.redis_url, timeout_s=2.0)
    # Its loads and unloads reach the event log with no job, for SCR-13 (MON-3.3).
    events = StreamEmitter(
        redis_url=settings.redis_url, spool_path=None, maxlen=settings.event_stream_maxlen
    )
    holder = ModelHolder(
        engine=get_engine(),
        settings=settings,
        bus=bus,
        sink=StreamSink(events),
        load_captioner=functools.partial(
            load_captioner,
            CAPTIONER,
            settings.data_dir / "models",
            dtype="fp16",
            task=TASK,
            max_new_tokens=MAX_NEW_TOKENS,
        ),
        load_translator=functools.partial(_load_translator, settings.data_dir / "models"),
    )
    bus.set_inference_loaded(None)  # whatever a previous process held is gone with it
    llm = LlmAdapter(
        api=OllamaHttp(settings.ollama_url, settings.llm_timeout_s),
        owner=holder,
        settings=settings,
        card=NvmlCard(),
        sink=StreamSink(events),
    )
    holder.attach_llm(llm)
    retriever = Retriever(engine=get_engine(), data_dir=settings.data_dir)
    rag = RagService(
        retriever=retriever,
        llm=llm,
        engine=get_engine(),
        sink=StreamSink(events),
    )
    images = ImageSearch(engine=get_engine(), data_dir=settings.data_dir)
    assistant = Assistant(llm=llm, tools=SuiteTools(get_engine()))
    classifier = CentroidClassifier(retriever.embed_many)
    describer = ImageDescriber(holder=holder, llm=llm)
    auto = AutoRouter(
        classifier=classifier,
        handlers=auto_handlers(llm, rag, images, describer, assistant, holder.translate),
        sink=StreamSink(events),
    )
    threading.Thread(target=_prepare_llm, args=(llm, log), daemon=True).start()
    threading.Thread(target=_prepare_router, args=(classifier, log), daemon=True).start()
    stop = threading.Event()
    checks = threading.Thread(target=holder.run_checks, args=(stop,), daemon=True)
    checks.start()

    def _stop(signum: int, _frame: FrameType | None) -> None:
        log.info("inference_stopping", signal=signum)
        stop.set()
        holder.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    app = create_inference_app(
        holder,
        functools.partial(decode_image, data_dir=settings.data_dir),
        llm,
        rag,
        images,
        retriever,
        auto,
        holder.release_captioner,
        describer.start,
    )
    log.info("inference_started", port=settings.inference_port, status=holder.status())
    uvicorn.run(app, host="0.0.0.0", port=settings.inference_port, log_config=None)
    stop.set()
    holder.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
