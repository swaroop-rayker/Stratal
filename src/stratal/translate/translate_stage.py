# pyright: basic, reportMissingImports=false
# PyTorch and transformers are installed only in the GPU image.
"""The ``translate`` stage: one chat request translated by NLLB-200 (ADR-0028 Addendum A).

It takes the GPU lease, loads NLLB-200-distilled-600M as fp16 under the 0.85 cap (A2), calls
the owner's :func:`~stratal.translate.batches.translate_batches` once, and writes the result
to ``translated/<job_id>.json``, which ``api`` reads, stores as the chat answer and removes.
A stopped job writes the sentences done so far, marked ``stopped``. The process exits after
the stage, which gives the card back (ADR-0006 rule 1).
"""

import resource
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from stratal.core.errors import GpuOom
from stratal.image.generate_stage import anon_mb
from stratal.label.models import ModelInfo
from stratal.pretrained.catalog import get_model
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun
from stratal.translate.batches import Translated, TranslateOutOfMemory, translate_batches
from stratal.translate.config import (
    VRAM_ESTIMATE_MB,
    TranslateStageConfig,
    translated_path,
    write_translated,
)
from stratal.translate.pairs import NLLB, join_sentences, split_sentences

STAGE = "translate"
VRAM_FRACTION = 0.85
MB = 2**20
TranslateFn = Callable[..., Translated]
LoadFn = Callable[[Path, str, str], Any]


def _load_nllb(folder: Path, source: str, target: str) -> Any:
    from stratal.translate.nllb import NllbTranslator

    return NllbTranslator(folder, source, target)


def run_translate(
    run: StageRun, translate: TranslateFn = translate_batches, load: LoadFn = _load_nllb
) -> StageResult:
    """Run one ``translate`` stage. ``translate`` is the owner's unit and ``load`` makes the
    model; tests may pass fakes."""
    import torch

    from stratal.label.hf import TorchGpu
    from stratal.label.vram import VramManager

    config = TranslateStageConfig.model_validate(run.config)
    ctx = run.ctx
    entry = get_model(NLLB)
    name = entry.display + " (fp16)"
    sentences, breaks = split_sentences(config.text)
    count = len(sentences)
    started = time.monotonic()
    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        ctx.emit(stage=STAGE, substage="load", message=f"Loading {name}…", step=0, total=count)
        manager = VramManager(TorchGpu(), sink=ctx, stage=STAGE)
        loaded = manager.load(
            lambda: load(models_dir(run.data_dir), config.source, config.target),
            name=name,
            estimate_mb=VRAM_ESTIMATE_MB,
        )
        load_s = time.monotonic() - started
        try:
            ctx.emit(
                stage=STAGE,
                substage="translate",
                message=f"Loaded in {load_s:.1f} s · sentence 0 of {count}",
                step=0,
                total=count,
            )

            def on_batch(done: int, total: int) -> None:
                ctx.emit(
                    stage=STAGE,
                    substage="translate",
                    message=f"Sentence {done} of {total}",
                    step=done,
                    total=total,
                )

            try:
                result = translate(
                    sentences, loaded, on_batch=on_batch, should_stop=ctx.should_stop
                )
            except TranslateOutOfMemory as error:
                raise GpuOom(
                    f"Out of GPU memory translating a sentence of {error.tokens} tokens.",
                    suggested_action="Split the sentence, or try again when the card is free.",
                ) from error
            peak_mb = torch.cuda.max_memory_reserved() / MB
            peak_anon = anon_mb()
        finally:
            manager.unload()
    seconds = time.monotonic() - started
    # Batches run longest first, so a stopped job's finished sentences are not a prefix:
    # keep each in its place and leave out the rest.
    finished = [
        (s, t, b) for s, t, b in zip(sentences, result.texts, breaks, strict=True) if t is not None
    ]
    done = len(finished)
    info: ModelInfo = loaded.info
    write_translated(
        translated_path(run.data_dir, ctx.job_id),
        {
            "text": join_sentences([t for _, t, _ in finished], [b for _, _, b in finished]),
            "pairs": [{"source": s, "text": t} for s, t, _ in finished],
            "sentences": count,
            "done": done,
            "stopped": result.stopped,
            "source": config.source,
            "target": config.target,
            "detected": config.detected,
            "model": info.name,
            "revision": info.revision,
            "display": info.display,
            "load_s": round(load_s, 2),
            "seconds": round(seconds, 2),
            "peak_vram_reserved_mb": round(peak_mb, 1),
        },
    )
    if result.stopped:
        ctx.raise_if_cancelled()
    ctx.emit(
        stage=STAGE,
        substage="saved",
        message=f"Translated {count} sentence(s) in {seconds:.1f} s (load {load_s:.1f} s), "
        f"VRAM peak {peak_mb / 1024:.1f} GB",
        metrics={"sentences": count, "seconds": round(seconds, 2)},
    )
    return StageResult(
        metrics={
            "sentences": count,
            "seconds": round(seconds, 2),
            "load_s": round(load_s, 2),
            "peak_vram_reserved_mb": round(peak_mb, 1),
            "peak_anon_mb": round(max(peak_anon, anon_mb()), 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        }
    )
