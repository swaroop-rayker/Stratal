"""Optional stage: refine captions into a structured schema with the LLM (LABEL-1.6;
ADR-0025 rules 13 to 18).

The shell around the owner's :func:`~stratal.label.refining.refine_items`. It takes the
accepted rows' captions, each distinct one once, drops those already in the derivation
cache, and for the rest takes the GPU lease (BUG6), opens the LLM, and lets the loop refine
and commit them in small groups, so a killed or paused stage resumes where it stopped.

Then a second pass writes the manifest: the four fields, the refined caption, the model and
its revision on every accepted row, or the reason a row has none. The raw ``caption`` is never
touched. No row changes its status. Nothing here imports PyTorch: Ollama runs the model.
"""

import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from stratal.core.errors import StratalError
from stratal.data.commit import VersionRecord, commit_version
from stratal.data.versioning import VersionDeriver
from stratal.label import refining
from stratal.label.refining import (
    CaptionFields,
    Commit,
    RefineItem,
    RefineOutcome,
    Refiner,
    RefineReport,
    caption_key,
)
from stratal.mon.events import MetricValue
from stratal.mon.sink import EventSink
from stratal.pretrained.catalog import get_model
from stratal.storage.derivations import KIND_REFINED_CAPTION, DerivationCache, params_hash
from stratal.storage.manifest import STATUS_ACCEPTED, Row, iter_rows, read_metadata

STAGE = "refine"
PARENT_STAGE = "filter"
PROMPT_VERSION = 1
"""Bump with every change of :data:`PROMPT`: it is in the version's config, so a version made
with another prompt is never reused by memoization."""
PROMPT = (
    "Rewrite the image caption as JSON. subject: the main thing. attributes: short phrases the "
    'caption says about it, without the subject. setting: where it is, or "". style: the kind '
    'of picture, only if the caption names it ("a black and white photo of..."), otherwise "". '
    "Never add anything the caption does not say. Example: "
    '"A brown dog running on a beach." -> {"subject": "dog", "attributes": ["brown", "running"], '
    '"setting": "beach", "style": ""}'
)
"""Measured on 60 of coco's captions (2026-12-01): 11 gained a word their caption does not have,
against 59 with S-11's prompt, which had a style for every caption."""
_LOOKUP_BATCH = 1000
_ROW_BATCH = 2000


class RefineConfig(BaseModel):
    """Settings for the refine stage. Every field is recorded in the version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal["qwen3-1.7b-q4km"] = Field(
        default="qwen3-1.7b-q4km", description="LLM from the allow-list that refines (LABEL-1.6)."
    )
    max_tokens: int = Field(
        default=200, ge=32, le=512, description="Most output tokens per caption."
    )
    commit_every: int = Field(
        default=16,
        ge=1,
        le=512,
        description="Captions refined between commits: what a stop can lose (LABEL-1.6).",
    )
    prompt_version: int = Field(default=PROMPT_VERSION, json_schema_extra={"readOnly": True})
    algorithm_version: int = Field(
        default=refining.ALGORITHM_VERSION, json_schema_extra={"readOnly": True}
    )


class RefineLoop(Protocol):
    def __call__(
        self,
        items: Sequence[RefineItem],
        *,
        refiner: Refiner,
        commit_every: int,
        commit: Commit,
        sink: EventSink,
        checkpoint: Callable[[], None],
        stage: str = STAGE,
    ) -> RefineReport: ...


OpenRefiner = Callable[[RefineConfig, EventSink], AbstractContextManager[Refiner]]
"""Loads the LLM for the block, and takes it off the card after it."""
LeaseFactory = Callable[[], AbstractContextManager[object]]


@dataclass(frozen=True)
class RefineResult:
    record: VersionRecord
    metrics: dict[str, MetricValue]
    seconds: float


def refine_params(config: RefineConfig) -> dict[str, Any]:
    """What can change a refined caption, besides the caption itself."""
    model = get_model(config.model)
    return {
        "kind": KIND_REFINED_CAPTION,
        "model": model.name,
        "revision": model.revision,
        "prompt": PROMPT,
        "schema": refining.output_schema(),
        "max_tokens": config.max_tokens,
        "algorithm": config.algorithm_version,
    }


def _stored(outcome: RefineOutcome) -> dict[str, Any]:
    if (outcome.fields is None) == (outcome.reason is None):
        raise StratalError(
            "refine_items gave an outcome with both fields and a reason, or neither.",
            suggested_action="Check the owner's refine_items (LABEL-1.6, rules 2 and 3).",
        )
    if outcome.fields is None:
        return {"reason": outcome.reason}
    return {"fields": outcome.fields.model_dump()}


class _Stage:
    def __init__(self, config: RefineConfig, cache: DerivationCache, sink: EventSink) -> None:
        self.config = config
        self.cache = cache
        self.sink = sink
        self.params = params_hash(refine_params(config))
        self.model = get_model(config.model)
        self.refined = 0
        self.not_refined = 0

    def lookup(self, keys: Sequence[str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for start in range(0, len(keys), _LOOKUP_BATCH):
            batch = keys[start : start + _LOOKUP_BATCH]
            found.update(self.cache.get_many(KIND_REFINED_CAPTION, self.params, batch))
        return found

    def commit(self, done: Mapping[str, RefineOutcome]) -> None:
        self.cache.put_many(
            KIND_REFINED_CAPTION, self.params, {key: _stored(o) for key, o in done.items()}
        )

    def rows(self, parent_rows: Iterator[Row]) -> Iterator[Row]:
        batch: list[Row] = []
        for row in parent_rows:
            batch.append(row)
            if len(batch) >= _ROW_BATCH:
                yield from self._fill(batch)
                batch = []
        yield from self._fill(batch)

    def _fill(self, batch: list[Row]) -> Iterator[Row]:
        keys = sorted(
            {caption_key(str(r["caption"])) for r in batch if r["status"] == STATUS_ACCEPTED}
        )
        found = self.lookup(keys)
        for row in batch:
            if row["status"] == STATUS_ACCEPTED:
                value = found.get(caption_key(str(row["caption"])))
                if value is None:
                    raise StratalError(
                        f"Row {row['row_key']!r} has no refined caption after refining.",
                        suggested_action="refine_items must commit every caption it is given "
                        "(LABEL-1.6). Retry; if it repeats, check the owner's refine_items.",
                    )
                self._mark(row, dict(value))
            yield row

    def _mark(self, row: Row, value: dict[str, Any]) -> None:
        row.update(refine_model=self.model.name, refine_model_revision=self.model.revision)
        if "fields" not in value:
            self.not_refined += 1
            row.update(refine_reason=str(value["reason"]))
            return
        fields = CaptionFields.model_validate(value["fields"])  # LABEL-1.6.AC1, on every row
        self.refined += 1
        row.update(
            refined_subject=fields.subject,
            refined_attributes=json.dumps(fields.attributes, ensure_ascii=False),
            refined_setting=fields.setting,
            refined_style=fields.style,
            refined_caption=fields.render(),
        )


def _captions(parent_manifest: Path) -> dict[str, str]:
    """Each distinct accepted caption by its key. Bounded by the distinct captions."""
    found: dict[str, str] = {}
    for row in iter_rows(parent_manifest, columns=["row_key", "status", "caption"]):
        if row["status"] != STATUS_ACCEPTED:
            continue
        if not row["caption"]:
            raise StratalError(
                f"Accepted row {row['row_key']!r} has no caption to refine.",
                suggested_action="Refine a version made by the filter stage.",
            )
        found[caption_key(str(row["caption"]))] = str(row["caption"])
    return found


def run_refine(
    *,
    parent_manifest: Path,
    parent_version_id: str,
    data_dir: Path,
    config: RefineConfig,
    derive: VersionDeriver,
    sink: EventSink,
    cache: DerivationCache,
    open_refiner: OpenRefiner,
    loop: RefineLoop = refining.refine_items,
    lease: LeaseFactory = nullcontext,
    checkpoint: Callable[[], None] = lambda: None,
) -> RefineResult:
    """Refine the parent's captions and commit the result as a ``refine`` version."""
    started = time.monotonic()
    made_by = read_metadata(parent_manifest).get("stratal.stage")
    if made_by != PARENT_STAGE:
        raise StratalError(
            f"refine runs on a version made by {PARENT_STAGE!r}; {parent_version_id} was made "
            f"by {made_by!r}.",
            suggested_action=f"Run the pipeline through the {PARENT_STAGE} stage first.",
        )
    stage = _Stage(config, cache, sink)
    captions = _captions(parent_manifest)
    keys = sorted(captions)
    cached = stage.lookup(keys)
    todo = [RefineItem(key, captions[key]) for key in keys if key not in cached]
    sink.emit(
        stage=STAGE,
        message=f"{len(keys):,} captions to refine: {len(todo):,} to do, "
        f"{len(cached):,} already refined",
        metrics={"captions": len(keys), "refine_cache_hits": len(cached)},
    )
    report: RefineReport | None = None
    if todo:
        with lease(), open_refiner(config, sink) as refiner:
            report = loop(
                todo,
                refiner=refiner,
                commit_every=config.commit_every,
                commit=stage.commit,
                sink=sink,
                checkpoint=checkpoint,
                stage=STAGE,
            )
    checkpoint()
    record = commit_version(
        data_dir=data_dir,
        stage=STAGE,
        parent_version_id=parent_version_id,
        rows=stage.rows(iter_rows(parent_manifest)),
        config=config.model_dump(mode="json"),
        derive=derive,
        sink=sink,
    )
    record = replace(
        record,
        counts={
            **record.counts,
            "refine": {
                "captions": len(keys),
                "rows_refined": stage.refined,
                "rows_not_refined": stage.not_refined,
            },
        },
    )
    seconds = round(time.monotonic() - started, 3)
    metrics: dict[str, MetricValue] = {
        "captions": len(keys),
        "captions_refined": report.refined if report else 0,
        "captions_failed": report.failed if report else 0,
        "retries": report.retries if report else 0,
        "refine_cache_hits": len(cached),
        "rows_refined": stage.refined,
        "rows_not_refined": stage.not_refined,
        "used_gpu": int(bool(todo)),
    }
    if report and seconds:
        metrics["captions_per_s"] = round((report.refined + report.failed) / seconds, 2)
    return RefineResult(record, metrics, seconds)
