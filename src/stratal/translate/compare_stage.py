# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and sacreBLEU are installed only in the worker images.
"""The ``translate_compare`` stage: the translation report (TRANS-1.2, EVAL-1.4; ADR-0028
rules 30 to 32).

The split's accepted test pairs (up to 3,000, by row key) are translated by the base and by
each other system, one at a time on the card: an adapter on the base (MarianMT in fp16, beam
4, rule 3, with the owner's :func:`~stratal.translate.batches.translate_batches`), or a model
from scratch with the base's tokenizer (fp32, greedy, rule 28). The owner's
:func:`~stratal.eval.translate_compare.compare_translations` scores them (sacreBLEU's BLEU and
chrF, the paired bootstrap, the sentence counts). The report is an ``eval_reports`` row of kind
``translate_compare`` on the split, with ``model_version_id`` the newest system; it stores 20
examples with every system's line, not the full outputs.
"""

import gc
import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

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
from stratal.translate.compare_config import ESTIMATE_MB, SCRATCH_BATCH, TranslateCompareConfig

STAGE = "translate_compare"
VRAM_FRACTION = 0.85
MB = 2**20
BASE = "base"
ADAPTER = "adapter"
SCRATCH = "scratch"
DECODING = {BASE: "beam 4", ADAPTER: "beam 4", SCRATCH: "greedy"}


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


System = tuple[str, Path | None, str, str]
"""(name, folder, label, kind): ``base``, or a version's ID with its folder."""


def system_kind(session: Session, version: ModelVersion, base: str) -> str | None:
    """``adapter`` for a trained adapter on ``base`` (``name@revision``), ``scratch`` for a
    trained model from scratch with its tokenizer (EVAL-1.4), with weights; else ``None``."""
    if version.state != "trained" or version.weights_status != "present":
        return None
    if version.weights_kind == "adapter":
        return ADAPTER if version.base_model == base else None
    lineage = session.get(ModelLineage, version.lineage_id)
    spec = lineage.model_spec if lineage is not None else {}
    if (
        version.weights_kind == "full"
        and spec.get("name") == "seq2seq-scratch"
        and f"{spec.get('tokenizer')}@{spec.get('revision')}" == base
    ):
        return SCRATCH
    return None


def _systems(run: StageRun, config: TranslateCompareConfig) -> list[System]:
    """Each system after the base, checked: an adapter on it or a scratch model with its
    tokenizer."""
    base = get_model(config.base)
    wanted = f"{base.name}@{base.revision}"
    found: list[System] = []
    with Session(run.engine) as session:
        for version_id in config.systems:
            version = session.get(ModelVersion, version_id)
            kind = system_kind(session, version, wanted) if version is not None else None
            if version is None or kind is None:
                raise StratalError(
                    f"{version_id} is not a trained adapter on {wanted}, nor a model from "
                    "scratch with its tokenizer, with its weights.",
                    suggested_action="Build the report from the model's page.",
                )
            lineage = session.get(ModelLineage, version.lineage_id)
            fallback = "from scratch" if kind == SCRATCH else "LoRA"
            label = f"{lineage.name if lineage else fallback} · {version_id}"
            found.append((version_id, run.data_dir / str(version.weights_path), label, kind))
    return found


Translate = Callable[
    [list[str], Path | None, Callable[[int, int], None]], tuple[list[str | None], bool]
]
"""Translates what it can: the texts, ``None`` where a stop request came first, and whether
it stopped. The stage saves them before it pauses (E-039)."""


def scratch_translate(run: StageRun, config: TranslateCompareConfig) -> Translate:
    """A model from scratch's translations (rule 28): fp32, greedy, up to 2 × the source's
    tokens + 16, in batches of similar length, with the base's tokenizer."""

    def translate(
        sources: list[str], folder: Path | None, progress: Callable[[int, int], None]
    ) -> tuple[list[str | None], bool]:
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from stratal.pretrained.catalog import local_path
        from stratal.translate.tiny import TinyConfig, TinySeq2Seq

        assert folder is not None
        saved = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(
            local_path(models_dir(run.data_dir), config.base), local_files_only=True
        )
        model = TinySeq2Seq(
            TinyConfig(
                vocab=int(saved["vocab"]),
                pad_id=int(saved["pad_id"]),
                layers=int(saved["layers"]),
                width=int(saved["width"]),
                heads=int(saved["heads"]),
                dropout=0.0,
            )
        )
        model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
        model = model.to("cuda").eval()
        eos = int(saved.get("eos_id", tokenizer.eos_token_id))
        limit = 256
        order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
        texts: list[str | None] = [None] * len(sources)
        stopped = False
        try:
            for start in range(0, len(order), SCRATCH_BATCH):
                if run.ctx.should_stop():
                    stopped = True
                    break
                chunk = order[start : start + SCRATCH_BATCH]
                enc = tokenizer(
                    [config.prefix + sources[i] for i in chunk],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=limit,
                )
                ids = enc["input_ids"].to("cuda")
                longest = int(enc["attention_mask"].sum(dim=1).max())
                out = model.greedy(ids, eos, min(2 * longest + 16, 2 * limit))
                for i, row in zip(chunk, out.tolist(), strict=True):
                    texts[i] = tokenizer.decode(row, skip_special_tokens=True).strip()
                progress(min(start + SCRATCH_BATCH, len(order)), len(order))
        except torch.OutOfMemoryError as exc:
            raise GpuOom(
                "Out of GPU memory translating with the model from scratch.",
                suggested_action="Build the report again when the card is free.",
            ) from exc
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        return texts, stopped

    return translate


def _kept(path: Path, name: str, digest: str) -> list[str | None] | None:
    """A system's translations saved before a pause, if they are for these test pairs;
    ``None`` where it had not reached."""
    if not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("name") != name or saved.get("sources") != digest:
        return None
    return [None if t is None else str(t) for t in saved["texts"]]


def _keep(path: Path, name: str, digest: str, texts: list[str | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"name": name, "sources": digest, "texts": texts}, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _stop(run: StageRun) -> NoReturn:
    """Stop at a safe point the way the job was asked to (E-039): a pause, the heat guard's
    included, raises :class:`JobPaused` so the report resumes; anything else cancels."""
    run.ctx.raise_if_cancelled()
    raise JobCancelled(run.ctx.job_id)


def marian_translate(run: StageRun, config: TranslateCompareConfig) -> Translate:
    """One system's translations on the card: the base, or the base with an adapter merged."""

    def translate(
        sources: list[str], adapter: Path | None, progress: Callable[[int, int], None]
    ) -> tuple[list[str | None], bool]:
        import torch

        from stratal.translate.batches import TranslateOutOfMemory, translate_batches
        from stratal.translate.marian import MarianTranslator
        from stratal.translate.nllb import NllbTranslator
        from stratal.translate.pairs import NLLB

        if config.base == NLLB:  # ADR-0028 Addendum D5: NLLB's own report, beam 4
            translator: Any = NllbTranslator(
                models_dir(run.data_dir), config.source_lang, config.target_lang, adapter
            )
        else:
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
        return list(done.texts), done.stopped

    return translate


def run_translate_compare(run: StageRun, *, compare: Callable[..., Any]) -> StageResult:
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
    others = _systems(run, config)
    systems: list[System] = [
        (BASE, None, f"{get_model(config.base).display} (base)", BASE),
        *others,
    ]
    marian = marian_translate(run, config)
    scratch = scratch_translate(run, config)
    outputs: dict[str, list[str]] = {}
    partial = run.data_dir / "jobs" / ctx.job_id / "report"
    """Each finished system's translations, so a paused report resumes at the next system
    (E-039): the heat guard tends to pause it at the same point each time."""
    digest = hashlib.sha256("\n".join(sources).encode()).hexdigest()
    peak_mb = 0.0
    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        for number, (name, folder, label, kind) in enumerate(systems, start=1):
            saved = _kept(partial / f"{number}.json", name, digest)
            kept: list[str | None] = saved if saved is not None else [None] * len(sources)
            todo = [i for i, t in enumerate(kept) if t is None]
            if not todo:
                outputs[name] = [t or "" for t in kept]
                ctx.emit(
                    stage=STAGE,
                    substage="translate",
                    message=f"Reusing system {number} of {len(systems)}: {label}, translated "
                    "before the pause",
                    step=number * len(sources),
                    total=len(systems) * len(sources),
                )
                continue
            ctx.emit(
                stage=STAGE,
                substage="translate",
                message=f"Translating {len(sources):,} test pairs · system {number} of "
                f"{len(systems)}: {label}"
                + (
                    f", from pair {len(sources) - len(todo) + 1:,}"
                    if len(todo) < len(sources)
                    else ""
                ),
                metrics={"system": number, "systems": len(systems), "estimate_mb": ESTIMATE_MB},
            )

            already = len(sources) - len(todo)

            def progress(
                done: int, total: int, number: int = number, already: int = already
            ) -> None:
                done, total = done + already, total + already
                ctx.emit(
                    stage=STAGE,
                    substage="translate",
                    message=f"Scoring {total:,} pairs · system {number} of {len(systems)} · "
                    f"{done:,} of {total:,}",
                    step=(number - 1) * total + done,
                    total=len(systems) * total,
                )

            got, stopped = (scratch if kind == SCRATCH else marian)(
                [sources[i] for i in todo], folder, progress
            )
            for i, text in zip(todo, got, strict=True):
                kept[i] = text
            _keep(partial / f"{number}.json", name, digest, kept)
            if stopped:
                _stop(run)
            outputs[name] = [t or "" for t in kept]
        peak_mb = torch.cuda.max_memory_reserved() / MB
    ctx.emit(
        stage=STAGE, substage="score", message="Scoring: BLEU, chrF and 1,000 paired resamples"
    )
    result = compare(outputs, references, base=BASE)
    labels = {name: label for name, _, label, _ in systems}
    kinds = {name: kind for name, _, _, kind in systems}
    newest = others[-1][0]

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
            "kind": kinds[s.name],
            "decoding": DECODING[kinds[s.name]],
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
        "decoding": f"beam {config.beams}, deterministic"
        + ("; from scratch greedy" if SCRATCH in kinds.values() else ""),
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
    shutil.rmtree(partial, ignore_errors=True)  # the report is stored: nothing to resume
    return StageResult(output_version_id=config.split_version_id, metrics=metrics)
