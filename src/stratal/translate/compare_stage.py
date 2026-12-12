# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and sacreBLEU are installed only in the worker images.
"""The ``translate_compare`` stage: the translation report (TRANS-1.2, EVAL-1.4; ADR-0028
rules 30 to 32).

The split's accepted test pairs (up to 3,000, by row key) are translated by the base and by
each adapter on it, one system at a time on the card (MarianMT in fp16, beam 4, rule 3), with
the owner's :func:`~stratal.translate.batches.translate_batches`. The owner's
:func:`~stratal.eval.translate_compare.compare_translations` scores them (sacreBLEU's BLEU and
chrF, the paired bootstrap, the sentence counts). The report is an ``eval_reports`` row of kind
``translate_compare`` on the split, with ``model_version_id`` the newest system; it stores 20
examples with every system's line, not the full outputs.
"""

import gc
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import GpuOom, StratalError
from stratal.db.models import EvalReport, ModelLineage, ModelVersion
from stratal.mon.events import MetricValue
from stratal.pretrained.catalog import get_model
from stratal.pretrained.status import models_dir
from stratal.runtime.context import JobCancelled
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.translate.compare_config import ESTIMATE_MB, TranslateCompareConfig

STAGE = "translate_compare"
VRAM_FRACTION = 0.85
MB = 2**20
BASE = "base"


def test_pairs(run: StageRun, split_version_id: str, limit: int) -> list[tuple[str, str, str]]:
    """(row key, source, reference) of the split's accepted test pairs, by row key."""
    from stratal.data import registry

    with Session(run.engine) as session:
        _, manifest = registry.manifest_for(session, run.data_dir, split_version_id)
    found: list[tuple[str, str, str]] = []
    for row in iter_rows(manifest, columns=["row_key", "status", "split", "record"]):
        if row["status"] != STATUS_ACCEPTED or row["split"] != "test":
            continue
        record = json.loads(str(row["record"]))
        found.append((str(row["row_key"]), str(record["source"]), str(record["target"])))
    found.sort()
    return found[:limit]


def _adapters(run: StageRun, config: TranslateCompareConfig) -> list[tuple[str, Path, str]]:
    """(version ID, adapter folder, label) of each system, checked: an adapter on this base."""
    base = get_model(config.base)
    wanted = f"{base.name}@{base.revision}"
    found: list[tuple[str, Path, str]] = []
    with Session(run.engine) as session:
        for version_id in config.systems:
            version = session.get(ModelVersion, version_id)
            if (
                version is None
                or version.weights_kind != "adapter"
                or version.base_model != wanted
                or version.weights_status != "present"
            ):
                raise StratalError(
                    f"{version_id} is not a trained adapter on {wanted} with its weights.",
                    suggested_action="Build the report from the adapter's page.",
                )
            lineage = session.get(ModelLineage, version.lineage_id)
            label = f"{lineage.name if lineage else 'LoRA'} · {version_id}"
            found.append((version_id, run.data_dir / str(version.weights_path), label))
    return found


Translate = Callable[[list[str], Path | None, Callable[[int, int], None]], list[str]]


def marian_translate(run: StageRun, config: TranslateCompareConfig) -> Translate:
    """One system's translations on the card: the base, or the base with an adapter merged."""

    def translate(
        sources: list[str], adapter: Path | None, progress: Callable[[int, int], None]
    ) -> list[str]:
        import torch

        from stratal.translate.batches import TranslateOutOfMemory, translate_batches
        from stratal.translate.marian import MarianTranslator

        translator = MarianTranslator(
            config.base, models_dir(run.data_dir), prefix=config.prefix, adapter_dir=adapter
        )
        try:
            done = translate_batches(
                sources, translator, on_batch=progress, should_stop=run.ctx.should_stop
            )
        except TranslateOutOfMemory as exc:
            raise GpuOom(
                f"Out of GPU memory translating a test sentence of {exc.tokens} tokens.",
                suggested_action="Build the report again when the card is free.",
            ) from exc
        finally:
            translator.close()
            del translator
            gc.collect()
            torch.cuda.empty_cache()
        if done.stopped:
            raise JobCancelled(run.ctx.job_id)
        return [t or "" for t in done.texts]

    return translate


def run_translate_compare(
    run: StageRun, *, compare: Callable[..., Any], translate: Translate | None = None
) -> StageResult:
    import torch

    config = TranslateCompareConfig.model_validate(run.config)
    ctx = run.ctx
    started = time.monotonic()
    pairs = test_pairs(run, config.split_version_id, config.max_pairs)
    if len(pairs) < 2:
        raise StratalError(
            f"The split {config.split_version_id} has {len(pairs)} accepted test pairs; the "
            "report needs at least 2.",
            suggested_action="Report on a split with a test set.",
        )
    sources = [s for _, s, _ in pairs]
    references = [r for _, _, r in pairs]
    adapters = _adapters(run, config)
    systems: list[tuple[str, Path | None, str]] = [
        (BASE, None, f"{get_model(config.base).display} (base)"),
        *adapters,
    ]
    work = translate or marian_translate(run, config)
    outputs: dict[str, list[str]] = {}
    peak_mb = 0.0
    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        for number, (name, folder, label) in enumerate(systems, start=1):
            ctx.emit(
                stage=STAGE,
                substage="translate",
                message=f"Translating {len(sources):,} test pairs · system {number} of "
                f"{len(systems)}: {label}",
                metrics={"system": number, "systems": len(systems), "estimate_mb": ESTIMATE_MB},
            )

            def progress(done: int, total: int, number: int = number) -> None:
                ctx.emit(
                    stage=STAGE,
                    substage="translate",
                    message=f"Scoring {total:,} pairs · system {number} of {len(systems)} · "
                    f"{done:,} of {total:,}",
                    step=(number - 1) * total + done,
                    total=len(systems) * total,
                )

            outputs[name] = work(sources, folder, progress)
        peak_mb = torch.cuda.max_memory_reserved() / MB
    ctx.emit(
        stage=STAGE, substage="score", message="Scoring: BLEU, chrF and 1,000 paired resamples"
    )
    result = compare(outputs, references, base=BASE)
    labels = {name: label for name, _, label in systems}
    newest = adapters[-1][0]

    def interval(found: Any) -> dict[str, Any] | None:
        if found is None:
            return None
        return {
            "difference": round(found.difference, 4),
            "low": round(found.low, 4),
            "high": round(found.high, 4),
            "verdict": found.verdict,
        }

    scores = [
        {
            "name": s.name,
            "label": labels[s.name],
            "version_id": None if s.name == BASE else s.name,
            "bleu": round(s.bleu, 4),
            "chrf": round(s.chrf, 4),
            "bleu_vs_base": interval(s.bleu_vs_base),
            "chrf_vs_base": interval(s.chrf_vs_base),
            "better": s.better,
            "same": s.same,
            "worse": s.worse,
        }
        for s in result.systems
    ]
    last = next(s for s in result.systems if s.name == newest)
    examples = [
        {
            "index": e.index,
            "row_key": pairs[e.index][0],
            "gain": round(e.gain, 3),
            "source": sources[e.index],
            "reference": references[e.index],
            "outputs": {name: outputs[name][e.index] for name in outputs},
        }
        for e in last.examples
    ]
    seconds = time.monotonic() - started
    report: dict[str, Any] = {
        "kind": "translate_compare",
        "split_version_id": config.split_version_id,
        "base": config.base,
        "base_revision": get_model(config.base).revision,
        "source_lang": config.source_lang,
        "target_lang": config.target_lang,
        "pairs": result.pairs,
        "decoding": f"beam {config.beams}, deterministic",
        "systems": scores,
        "bleu_signature": result.bleu_signature,
        "chrf_signature": result.chrf_signature,
        "examples": examples,
        "seconds": round(seconds, 1),
        "peak_vram_reserved_mb": round(peak_mb, 1),
    }
    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=config.split_version_id,
            kind="translate_compare",
            report=report,
            job_id=ctx.job_id,
            model_version_id=newest,
        )
        session.add(row)
        session.flush()
        report_id = row.id
    newest_score = next(s for s in scores if s["name"] == newest)
    diff = newest_score["bleu_vs_base"] or {
        "difference": 0.0,
        "low": 0.0,
        "high": 0.0,
        "verdict": "same",
    }
    base_score = scores[0]
    metrics: dict[str, MetricValue] = {
        "report_id": report_id,
        "pairs": result.pairs,
        "bleu_base": base_score["bleu"],
        "bleu_system": newest_score["bleu"],
        "bleu_difference": diff["difference"],
        "ci_low": diff["low"],
        "ci_high": diff["high"],
        "verdict": diff["verdict"],
        "seconds": round(seconds, 1),
        "peak_vram_reserved_mb": round(peak_mb, 1),
    }
    ctx.emit(
        stage=STAGE,
        substage="report",
        message=f"Stored translation report {report_id}: BLEU {base_score['bleu']:.2f} (base) → "
        f"{newest_score['bleu']:.2f}, difference {diff['difference']:+.2f} (95 % "
        f"{diff['low']:+.2f} to {diff['high']:+.2f}, {diff['verdict']}) over {result.pairs:,} "
        f"pairs; better {newest_score['better']}, same {newest_score['same']}, worse "
        f"{newest_score['worse']}",
        metrics=metrics,
    )
    return StageResult(output_version_id=config.split_version_id, metrics=metrics)
