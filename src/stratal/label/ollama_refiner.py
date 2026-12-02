"""The LLM as a job uses it: Ollama under the job's own GPU lease (LABEL-1.6; ADR-0025 rules
17 and 18).

The same adapter the inference service uses (the model built from the verified file, VRAM
checked before and after the load, the card back at its baseline after the unload), with two
differences. The lease is the job's, taken before this is opened. And Ollama is told to
unload by itself after :data:`KEEP_ALIVE` without a call: Ollama outlives a job that is
killed, and the card must not stay full with nobody holding the lease. ``inference`` clears
what is left if even that does not happen.
"""

from collections.abc import Generator
from contextlib import contextmanager

from stratal.core.settings import Settings
from stratal.inference.llm import Card, LlmAdapter, NvmlCard, OllamaApi, OllamaHttp
from stratal.label import refining
from stratal.label.refine_stage import PROMPT, STAGE, RefineConfig
from stratal.mon.sink import EventSink

KEEP_ALIVE = "30s"


class _LeaseHeld:
    """The job already holds the lease, so there is nothing to claim (ADR-0025 rule 17)."""

    def claim_gpu_for_llm(self) -> None: ...

    def note_gpu_use(self) -> None: ...


class OllamaRefiner:
    def __init__(self, adapter: LlmAdapter, config: RefineConfig) -> None:
        self._adapter = adapter
        self._config = config

    @property
    def display(self) -> str:
        return self._adapter.display

    def refine(self, caption: str) -> str:
        return self._adapter.complete(
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": caption}],
            schema=refining.output_schema(),
            max_tokens=self._config.max_tokens,
            temperature=0.0,
        )


@contextmanager
def open_ollama_refiner(
    settings: Settings,
    config: RefineConfig,
    sink: EventSink,
    *,
    api: OllamaApi | None = None,
    card: Card | None = None,
) -> Generator[OllamaRefiner]:
    """The LLM on the card for the block. The caller holds the GPU lease."""
    adapter = LlmAdapter(
        api=api or OllamaHttp(settings.ollama_url, settings.llm_timeout_s),
        owner=_LeaseHeld(),
        settings=settings.model_copy(update={"llm_model": config.model}),
        card=card or NvmlCard(),
        sink=sink,
        stage=STAGE,
        keep_alive=KEEP_ALIVE,
    )
    adapter.open()
    try:
        yield OllamaRefiner(adapter, config)
    finally:
        adapter.unload("refining ended")
