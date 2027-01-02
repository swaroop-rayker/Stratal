"""The stages a job can run, and how each is called inside a child process.

A stage is registered once with its queue, its config model and a runner. The
runner receives a :class:`StageRun` and returns a :class:`StageResult`. More
stages register themselves here as their milestones arrive.
"""

import dataclasses
import importlib
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from stratal.bundles.config import BundleStageConfig, BundleV2StageConfig
from stratal.bundles.import_config import ImportStageConfig
from stratal.bundles.pack_stage import PackStageConfig
from stratal.core.errors import StratalError, ValidationFailed
from stratal.data import registry
from stratal.data.chunk_stage import run_chunk
from stratal.data.clean import OWNER_UNITS, CleanConfig, DedupeUnits, ExactGrouper, run_clean
from stratal.data.commit import VersionRecord
from stratal.data.corpus import ChunkConfig, IndexConfig
from stratal.data.ingest import LABELLED_IMAGES, IngestConfig, config_dtype, run_ingest
from stratal.data.preprocess import PreprocessConfig, run_preprocess
from stratal.data.record_clean import CleanTableConfig, CleanTextConfig, run_clean_records
from stratal.data.records import (
    BOXES_MASKS,
    INSTRUCTION_PAIRS,
    LABELLED_TEXT,
    PARALLEL_TEXT,
    TABULAR,
    TEXT_CORPUS,
    schema_hash,
    table_schema_of,
)
from stratal.data.split_stage import OWNER_UNITS as SPLIT_UNITS
from stratal.data.split_stage import PreviousSplit, SplitConfig, SplitUnits, run_split
from stratal.data.tokenize import TokenizeConfig, run_tokenize
from stratal.data.tokenizer_stage import TrainTokenizerConfig, run_train_tokenizer
from stratal.data.transform import TransformConfig
from stratal.data.transform_stage import run_transform
from stratal.data.versioning import derive_version_identity
from stratal.db.models import Dataset, Derivation, EvalReport
from stratal.eval.caption_compare import compare_captions
from stratal.eval.caption_report import (
    CaptionCompareConfig,
    Compare,
    ImageVectors,
    TextEncoder,
    assemble_caption_report,
)
from stratal.eval.img_compare_config import ImgCompareConfig
from stratal.eval.report import OWNER_STATS, EvaluateConfig, ReportStats, assemble_phase1_report
from stratal.image.config import GenerateStageConfig
from stratal.label import review as reviews
from stratal.label.filter_stage import FilterConfig, FilterRule, run_filter
from stratal.label.filtering import filter_decisions
from stratal.label.models import Vector
from stratal.label.refine_stage import OpenRefiner, RefineConfig, RefineLoop, run_refine
from stratal.label.refining import Refiner, refine_items
from stratal.label.semantic import unpack_vector
from stratal.label.stage import OWNER_UNITS as LABEL_UNITS
from stratal.label.stage import LabelConfig, LabelModels, LabelUnits, run_label
from stratal.ml.params import ClassicalConfig
from stratal.mon.events import MetricValue
from stratal.mon.sink import EventSink
from stratal.runtime.context import JobContext
from stratal.runtime.gpu_lease import gpu_lease
from stratal.storage.derivations import KIND_CLIP_IMAGE, PgDerivationCache
from stratal.train.config import (
    AdapterConfig,
    GenEncodeConfig,
    LoraStageConfig,
    QloraConfig,
    TrainConfig,
)
from stratal.translate.compare_config import TranslateCompareConfig
from stratal.translate.config import TranslateStageConfig
from stratal.translate.seq2seq_config import Seq2SeqStageConfig

Queue = Literal["cpu", "gpu"]

# Order of the phase-1 pipeline (ARCHITECTURE.md §3). Only registered stages run.
PIPELINE_ORDER = (
    "ingest",
    "clean",
    "preprocess",
    "label",
    "filter",
    "refine",  # only when the request configures it (LABEL-1.6, ADR-0025 rule 13)
    "split",
    "evaluate",
)

IMAGE_CAPTION = "image_caption"
PIPELINE_ORDERS: dict[str, tuple[str, ...]] = {
    IMAGE_CAPTION: PIPELINE_ORDER,
    # No captions or CLIP scores: the labels come from class folders (ADR-0014 rule 3).
    LABELLED_IMAGES: ("ingest", "clean", "preprocess", "split"),
    # DATA-5.7, ADR-0033: images with bounding boxes & optional semantic masks.
    BOXES_MASKS: ("ingest", "clean", "preprocess", "split"),
    # Records, not files (ADR-0019): their own clean stages; text is tokenized after the split,
    # so the vocabulary comes from train only.
    # transform runs only when the request gives it operations (ADR-0019 Addendum B rule 25).
    TABULAR: ("ingest", "transform", "clean_table", "split"),
    LABELLED_TEXT: ("ingest", "clean_text", "split", "tokenize"),
    # DATA-5.3, ADR-0022: a corpus is chunked/indexed for RAG, or split + tokenized for LM.
    TEXT_CORPUS: ("ingest", "clean_text", "chunk", "index"),
    INSTRUCTION_PAIRS: ("ingest", "clean_text", "split"),
    PARALLEL_TEXT: ("ingest", "clean_text", "split"),
}
TEXT_CORPUS_LM_ORDER: tuple[str, ...] = ("ingest", "clean_text", "split", "train_tokenizer")
"""Alternate ``text_corpus`` pipeline branch for from-scratch LM (DATA-4.9, ADR-0031)."""
"""Each dataset type's stages, in order (DATA-5.2)."""
TYPE_DEFAULTS: dict[str, dict[str, dict[str, Any]]] = {
    LABELLED_IMAGES: {
        "ingest": {"label_from": "folder"},
        # pHash on small images (CIFAR-10's 32 px) is coarse: at the COCO thresholds, 11 %
        # (clean, 8 bits) and 53 % (split, 12 bits) of matched pairs crossed classes, and the
        # split's groups chained into one of 8,814 rows. At 4 and 6 bits: 1.0 % and 2.8 %,
        # largest group 27 (measured on CIFAR-10; the owner's choice, 2026-11-18, OC-5).
        "clean": {"phash_max_distance": 4},
        # The class is the source folder; there is no CLIP score to stratify on.
        "split": {"stratum_keys": ["source_folder"], "leakage_distance": 6},
    },
    # Tables and texts are stratified by class (or target quintile) and grouped by text group,
    # not by image attributes or pHash (ADR-0019 rule 6).
    TABULAR: {"split": {"stratum_keys": [], "leakage_distance": 0}},
    LABELLED_TEXT: {
        "ingest": {"text": {}},
        "split": {"stratum_keys": [], "leakage_distance": 0},
    },
    # A whole document is one row, and its headings must reach chunk (ADR-0022 rule 1).
    # In the LM branch (DATA-4.9, ADR-0031), split groups by document with 90/5/5 ratios.
    TEXT_CORPUS: {
        "ingest": {"corpus": {}},
        "clean_text": {"max_chars": 1_000_000, "keep_line_breaks": True},
        "split": {
            "stratum_keys": [],
            "leakage_distance": 0,
            "train": 0.90,
            "val": 0.05,
            "test": 0.05,
        },
    },
    INSTRUCTION_PAIRS: {
        "ingest": {"pairs": {}},
        "clean_text": {"max_chars": 20_000},
        "split": {"stratum_keys": [], "leakage_distance": 0},
    },
    # DATA-5.4, ADR-0028 rules 9 and 10: the languages come with the request's ingest.
    PARALLEL_TEXT: {
        "ingest": {"pairs_text": {}},
        "clean_text": {"max_chars": 2_100, "pairs": {}},
        "split": {"stratum_keys": [], "leakage_distance": 0},
    },
    # DATA-5.7, ADR-0033: boxes & masks images resized to <= 512 px with nearest-neighbor masks.
    BOXES_MASKS: {
        "ingest": {"boxes": {}, "min_size": 32},
        "preprocess": {"max_side": 512},
        "split": {"stratum_keys": [], "leakage_distance": 12},
    },
}
"""Stage settings a dataset type changes from the stage's own defaults. A request overrides them."""


@dataclass(frozen=True)
class StageRun:
    ctx: JobContext
    spec: dict[str, Any]
    """The job's resolved request."""
    config: dict[str, Any]
    input_version_id: str | None
    data_dir: Path
    engine: Engine
    queue: str = "cpu"
    """The queue this stage was claimed from, so a stage can tell which worker it is on."""


@dataclass(frozen=True)
class StageResult:
    output_version_id: str | None = None
    cache_hit: bool = False
    metrics: dict[str, MetricValue] = field(default_factory=lambda: dict[str, MetricValue]())


@dataclass(frozen=True)
class StageDef:
    name: str
    queue: Queue
    config_model: type[BaseModel]
    run: Callable[[StageRun], StageResult]


_REGISTRY: dict[str, StageDef] = {}


def register(stage: StageDef) -> None:
    _REGISTRY[stage.name] = stage


def load_extra_stages() -> None:
    """Import the modules named in ``STRATAL_EXTRA_STAGES`` so they can register stages.

    Used by the test suite, whose synthetic stages must also exist in the child
    process.
    """
    for module in filter(None, os.environ.get("STRATAL_EXTRA_STAGES", "").split(",")):
        importlib.import_module(module.strip())


def get_stage(name: str) -> StageDef | None:
    load_extra_stages()
    return _REGISTRY.get(name)


def registered() -> dict[str, StageDef]:
    load_extra_stages()
    return dict(_REGISTRY)


MODALITIES: dict[str | None, str] = {
    TABULAR: "tabular",
    LABELLED_TEXT: "text",
    TEXT_CORPUS: "text corpus",
    INSTRUCTION_PAIRS: "instruction pairs",
    PARALLEL_TEXT: "parallel text",
}
"""A dataset's modality by type; anything else is images."""


def modality_of(dtype: str | None) -> str:
    return MODALITIES.get(dtype, "image")


def _run_ingest(run: StageRun) -> StageResult:
    source: dict[str, Any] = run.spec.get("source") or {}
    config = IngestConfig.model_validate(run.config)
    result = run_ingest(
        source=Path(str(source.get("path", ""))),
        data_dir=run.data_dir,
        config=config,
        derive=derive_version_identity,
        sink=run.ctx,
    )
    record = result.record
    run.ctx.set_version(record.version_id)
    with Session(run.engine) as session, session.begin():
        dataset = registry.ensure_dataset(
            session,
            slug=str(run.spec["dataset"]),
            modality=modality_of(config_dtype(config)),
            source_uri=str(source.get("path", "")),
        )
        registry.register_version(
            session,
            dataset=dataset,
            record=record,
            new_blob_bytes=result.new_blob_bytes,
            created_by_job_id=run.ctx.job_id,
        )
    counts = record.counts
    metrics: dict[str, MetricValue] = {
        "files": record.row_count,
        "files_per_s": round(record.row_count / max(result.seconds, 1e-9), 1),
        "accepted": int(counts.get("accepted", 0)),
        "rejected": int(counts.get("rejected", 0)),
        "new_blob_bytes": result.new_blob_bytes,
    }
    reasons: Any = counts.get("by_reason") or {}
    if isinstance(reasons, dict):
        for reason, count in reasons.items():  # pyright: ignore[reportUnknownVariableType]
            metrics[f"rejected_{reason}"] = int(count)  # pyright: ignore[reportUnknownArgumentType]
    return StageResult(output_version_id=record.version_id, metrics=metrics)


register(StageDef("ingest", "cpu", IngestConfig, _run_ingest))


@dataclass(frozen=True)
class DerivedInput:
    """What a stage that consumes a version is given by :func:`run_derived_stage`."""

    version_id: str
    manifest: Path
    config: dict[str, Any]
    """The stage's resolved config, as recorded in the version it makes."""


@dataclass(frozen=True)
class DerivedOutput:
    record: VersionRecord
    new_blob_bytes: int
    metrics: dict[str, MetricValue]


def run_derived_stage(
    run: StageRun,
    *,
    stage: str,
    config_model: type[BaseModel],
    body: Callable[[DerivedInput], DerivedOutput],
) -> StageResult:
    """The frame of every stage that turns one version into the next.

    Finds the input by version ID (BUG1), reuses an existing version made from
    the same input with the same config (stage memoization, ARCHITECTURE.md §3),
    otherwise runs ``body`` and registers its version under the parent's dataset.
    """
    if run.input_version_id is None:
        raise StratalError(
            f"Stage {stage} needs an input version and was given none.",
            suggested_action="Start the pipeline from a source folder or from an existing "
            "version (from_version).",
        )
    resolved: dict[str, Any] = config_model.model_validate(run.config).model_dump(mode="json")
    with Session(run.engine) as session:
        parent, manifest = registry.manifest_for(session, run.data_dir, run.input_version_id)
        dataset_id = parent.dataset_id
        memo = registry.find_memoized(
            session,
            run.data_dir,
            stage=stage,
            parent_version_id=parent.version_id,
            config=resolved,
            derive=derive_version_identity,
        )
        reused = (memo.version_id, dict(memo.counts)) if memo is not None else None
    if reused is not None:
        version_id, counts = reused
        run.ctx.set_version(version_id)
        run.ctx.emit(
            stage=stage,
            message=f"Reusing {version_id}: made earlier from {parent.version_id} "
            "with the same config",
            metrics={"version_id": version_id},
        )
        return StageResult(
            output_version_id=version_id,
            cache_hit=True,
            metrics={"accepted": int(counts.get("accepted", 0)), "reused": True},
        )

    output = body(DerivedInput(parent.version_id, manifest, resolved))
    record = output.record
    if record.dtype is None and parent.dtype is not None:
        # A stage that keeps the rows keeps the dataset type (DATA-5.2).
        record = dataclasses.replace(record, dtype=parent.dtype)
    run.ctx.set_version(record.version_id)
    with Session(run.engine) as session, session.begin():
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise StratalError(f"Dataset {dataset_id} of {parent.version_id} has disappeared.")
        registry.register_version(
            session,
            dataset=dataset,
            record=record,
            new_blob_bytes=output.new_blob_bytes,
            created_by_job_id=run.ctx.job_id,
        )
    return StageResult(output_version_id=record.version_id, metrics=output.metrics)


def make_clean_runner(units: DedupeUnits) -> Callable[[StageRun], StageResult]:
    """The clean stage's runner, calling ``units``. Tests register one built with fakes."""

    def _run_clean(run: StageRun) -> StageResult:
        def body(given: DerivedInput) -> DerivedOutput:
            result = run_clean(
                parent_manifest=given.manifest,
                parent_version_id=given.version_id,
                data_dir=run.data_dir,
                config=CleanConfig.model_validate(given.config),
                derive=derive_version_identity,
                sink=run.ctx,
                cache=PgDerivationCache(run.engine, job_id=run.ctx.job_id),
                units=units,
                checkpoint=run.ctx.raise_if_cancelled,
            )
            return DerivedOutput(result.record, 0, result.metrics)

        return run_derived_stage(run, stage="clean", config_model=CleanConfig, body=body)

    return _run_clean


def _run_preprocess(run: StageRun) -> StageResult:
    def body(given: DerivedInput) -> DerivedOutput:
        result = run_preprocess(
            parent_manifest=given.manifest,
            parent_version_id=given.version_id,
            data_dir=run.data_dir,
            config=PreprocessConfig.model_validate(given.config),
            derive=derive_version_identity,
            sink=run.ctx,
            cache=PgDerivationCache(run.engine, job_id=run.ctx.job_id),
            checkpoint=run.ctx.raise_if_cancelled,
        )
        return DerivedOutput(result.record, result.new_blob_bytes, result.metrics)

    return run_derived_stage(run, stage="preprocess", config_model=PreprocessConfig, body=body)


register(StageDef("clean", "cpu", CleanConfig, make_clean_runner(OWNER_UNITS)))
register(StageDef("preprocess", "cpu", PreprocessConfig, _run_preprocess))


def input_schema_hash(run: StageRun) -> str | None:
    """The hash of the input version's table schema, or ``None`` if it is not a table.

    ``clean_table`` and ``split`` record it in their config, so a table's schema is part
    of every version's identity (ADR-0019 Addendum B, as built; the owner's choice,
    2026-11-25): a transform that changes only the schema then gives new downstream
    versions instead of colliding with those made straight from raw.
    """
    if run.input_version_id is None:
        return None
    with Session(run.engine) as session:
        _, manifest = registry.manifest_for(session, run.data_dir, run.input_version_id)
    schema = table_schema_of(manifest)
    return schema_hash(schema) if schema is not None else None


def with_input_schema(run: StageRun, field: str = "input_schema") -> StageRun:
    """``run`` with its config's ``input_schema`` filled in by the stage."""
    found = input_schema_hash(run)
    asked = run.config.get(field)
    if asked is not None and asked != found:
        raise ValidationFailed(
            f"{field} is set by the stage; it would be {found!r}, not {asked!r}.",
            suggested_action=f"Leave {field} out of the stage's config.",
        )
    return dataclasses.replace(run, config={**run.config, field: found})


def make_record_clean_runner(
    stage: str, config_model: type[CleanTableConfig] | type[CleanTextConfig], exact: ExactGrouper
) -> Callable[[StageRun], StageResult]:
    """``clean_table`` or ``clean_text`` (DATA-2.4, ADR-0019). Tests pass a fake ``exact``."""

    def _run(run: StageRun) -> StageResult:
        def body(given: DerivedInput) -> DerivedOutput:
            result = run_clean_records(
                stage=stage,
                parent_manifest=given.manifest,
                parent_version_id=given.version_id,
                data_dir=run.data_dir,
                config=config_model.model_validate(given.config),
                derive=derive_version_identity,
                sink=run.ctx,
                exact=exact,
                checkpoint=run.ctx.raise_if_cancelled,
            )
            return DerivedOutput(result.record, 0, result.metrics)

        given_run = with_input_schema(run) if config_model is CleanTableConfig else run
        return run_derived_stage(given_run, stage=stage, config_model=config_model, body=body)

    return _run


def _run_tokenize(run: StageRun) -> StageResult:
    """Words to IDs for labelled text, the vocabulary from train only (ADR-0019 rules 8-11)."""

    def body(given: DerivedInput) -> DerivedOutput:
        result = run_tokenize(
            parent_manifest=given.manifest,
            parent_version_id=given.version_id,
            data_dir=run.data_dir,
            config=TokenizeConfig.model_validate(given.config),
            derive=derive_version_identity,
            sink=run.ctx,
            checkpoint=run.ctx.raise_if_cancelled,
        )
        return DerivedOutput(result.record, 0, result.metrics)

    return run_derived_stage(run, stage="tokenize", config_model=TokenizeConfig, body=body)


def _run_train_tokenizer(run: StageRun) -> StageResult:
    """Subword BPE/Unigram tokenizer + packed uint32 token streams (DATA-4.9, ADR-0031)."""

    def body(given: DerivedInput) -> DerivedOutput:
        result = run_train_tokenizer(
            parent_manifest=given.manifest,
            parent_version_id=given.version_id,
            data_dir=run.data_dir,
            config=TrainTokenizerConfig.model_validate(given.config),
            derive=derive_version_identity,
            sink=run.ctx,
            checkpoint=run.ctx.raise_if_cancelled,
        )
        return DerivedOutput(result.record, 0, result.metrics)

    return run_derived_stage(
        run, stage="train_tokenizer", config_model=TrainTokenizerConfig, body=body
    )


register(StageDef("train_tokenizer", "cpu", TrainTokenizerConfig, _run_train_tokenizer))


register(
    StageDef(
        "clean_table",
        "cpu",
        CleanTableConfig,
        make_record_clean_runner("clean_table", CleanTableConfig, OWNER_UNITS.exact),
    )
)
register(
    StageDef(
        "clean_text",
        "cpu",
        CleanTextConfig,
        make_record_clean_runner("clean_text", CleanTextConfig, OWNER_UNITS.exact),
    )
)
register(StageDef("tokenize", "cpu", TokenizeConfig, _run_tokenize))


def _run_chunk(run: StageRun) -> StageResult:
    """A corpus's documents into chunks (LLM-2.1, ADR-0022 rule 3)."""
    from stratal.data.rag_index import bge_token_counter  # the tokenizer is in the workers

    def body(given: DerivedInput) -> DerivedOutput:
        config = ChunkConfig.model_validate(given.config)
        result = run_chunk(
            parent_manifest=given.manifest,
            parent_version_id=given.version_id,
            data_dir=run.data_dir,
            config=config,
            derive=derive_version_identity,
            sink=run.ctx,
            count=bge_token_counter(run.data_dir / "models", config.tokenizer),
            checkpoint=run.ctx.raise_if_cancelled,
        )
        return DerivedOutput(result.record, 0, result.metrics)

    return run_derived_stage(run, stage="chunk", config_model=ChunkConfig, body=body)


def _run_index(run: StageRun) -> StageResult:
    """Embed every chunk and write one FAISS index (LLM-2.1, ADR-0022 rule 4)."""
    from stratal.data.rag_index import BgeEmbedder, run_index

    def body(given: DerivedInput) -> DerivedOutput:
        config = IndexConfig.model_validate(given.config)
        result = run_index(
            parent_manifest=given.manifest,
            parent_version_id=given.version_id,
            data_dir=run.data_dir,
            config=config,
            derive=derive_version_identity,
            sink=run.ctx,
            cache=PgDerivationCache(run.engine, job_id=run.ctx.job_id),
            embedder=BgeEmbedder(run.data_dir / "models", config.embedding_model),
            checkpoint=run.ctx.raise_if_cancelled,
        )
        return DerivedOutput(result.record, 0, result.metrics)

    return run_derived_stage(run, stage="index", config_model=IndexConfig, body=body)


register(StageDef("chunk", "cpu", ChunkConfig, _run_chunk))
register(StageDef("index", "cpu", IndexConfig, _run_index))


def _run_transform(run: StageRun) -> StageResult:
    """A table's raw version through its operations (DATA-7.1, ADR-0019 Addendum B)."""

    def body(given: DerivedInput) -> DerivedOutput:
        result = run_transform(
            parent_manifest=given.manifest,
            parent_version_id=given.version_id,
            data_dir=run.data_dir,
            config=TransformConfig.model_validate(given.config),
            derive=derive_version_identity,
            sink=run.ctx,
            checkpoint=run.ctx.raise_if_cancelled,
        )
        return DerivedOutput(result.record, 0, result.metrics)

    return run_derived_stage(run, stage="transform", config_model=TransformConfig, body=body)


register(StageDef("transform", "cpu", TransformConfig, _run_transform))
OPTIONAL_STAGES = frozenset({"transform", "refine"})
"""Stages a pipeline runs only when the request configures them (rule 25)."""


def _owner_unit_missing(stage: str, exc: NotImplementedError) -> StratalError:
    return StratalError(
        f"Stage {stage} needs an owner unit that is not written yet: {exc}",
        suggested_action='Stop the pipeline before it with "until_stage", or write the unit '
        "(ADR-0012; its tests are strict expected failures until then).",
    )


def real_label_models(data_dir: Path) -> LabelModels:
    """The real models, built in the GPU worker only: this is where PyTorch is imported."""
    from stratal.label import hf

    models_dir = data_dir / "models"
    return LabelModels(
        gpu=hf.TorchGpu,
        load_captioner=lambda c: hf.load_captioner(
            c.captioner,
            models_dir,
            dtype=c.dtype,
            task=c.caption_task,
            max_new_tokens=c.max_new_tokens,
            num_beams=c.num_beams,
        ),
        load_clip=lambda c: hf.load_clip(c.clip_model, models_dir, dtype=c.dtype),
        prepare=lambda c: hf.set_vram_cap(c.vram_fraction),
        library_versions=hf.library_versions(),
    )


def make_label_runner(
    models: Callable[[Path], LabelModels], units: LabelUnits
) -> Callable[[StageRun], StageResult]:
    """The label stage's runner. Tests register one built with fake models and units."""

    def _run_label(run: StageRun) -> StageResult:
        def body(given: DerivedInput) -> DerivedOutput:
            try:
                result = run_label(
                    parent_manifest=given.manifest,
                    parent_version_id=given.version_id,
                    data_dir=run.data_dir,
                    config=LabelConfig.model_validate(given.config),
                    derive=derive_version_identity,
                    sink=run.ctx,
                    cache=PgDerivationCache(run.engine, job_id=run.ctx.job_id),
                    models=models(run.data_dir),
                    units=units,
                    lease=lambda: gpu_lease(
                        run.engine, holder=f"{run.ctx.job_id}/label", wait_s=60
                    ),
                    checkpoint=run.ctx.raise_if_cancelled,
                )
            except NotImplementedError as exc:
                raise _owner_unit_missing("label", exc) from None
            return DerivedOutput(result.record, 0, result.metrics)

        return run_derived_stage(run, stage="label", config_model=LabelConfig, body=body)

    return _run_label


def make_filter_runner(rule: FilterRule) -> Callable[[StageRun], StageResult]:
    def _run_filter(run: StageRun) -> StageResult:
        def body(given: DerivedInput) -> DerivedOutput:
            try:
                result = run_filter(
                    parent_manifest=given.manifest,
                    parent_version_id=given.version_id,
                    data_dir=run.data_dir,
                    config=FilterConfig.model_validate(given.config),
                    derive=derive_version_identity,
                    sink=run.ctx,
                    rule=rule,
                )
            except NotImplementedError as exc:
                raise _owner_unit_missing("filter", exc) from None
            return DerivedOutput(result.record, 0, result.metrics)

        return run_derived_stage(run, stage="filter", config_model=FilterConfig, body=body)

    return _run_filter


register(StageDef("label", "gpu", LabelConfig, make_label_runner(real_label_models, LABEL_UNITS)))
register(StageDef("filter", "cpu", FilterConfig, make_filter_runner(filter_decisions)))


def real_refiner(config: RefineConfig, sink: EventSink) -> AbstractContextManager[Refiner]:
    """The LLM behind Ollama, in the GPU worker."""
    from stratal.core.settings import get_settings
    from stratal.label.ollama_refiner import open_ollama_refiner

    return open_ollama_refiner(get_settings(), config, sink)


def make_refine_runner(
    open_refiner: OpenRefiner, loop: RefineLoop
) -> Callable[[StageRun], StageResult]:
    """The refine stage's runner. Tests register one built with a fake LLM and loop."""

    def _run_refine(run: StageRun) -> StageResult:
        def body(given: DerivedInput) -> DerivedOutput:
            try:
                result = run_refine(
                    parent_manifest=given.manifest,
                    parent_version_id=given.version_id,
                    data_dir=run.data_dir,
                    config=RefineConfig.model_validate(given.config),
                    derive=derive_version_identity,
                    sink=run.ctx,
                    cache=PgDerivationCache(run.engine, job_id=run.ctx.job_id),
                    open_refiner=open_refiner,
                    loop=loop,
                    lease=lambda: gpu_lease(
                        run.engine, holder=f"{run.ctx.job_id}/refine", wait_s=60
                    ),
                    checkpoint=run.ctx.raise_if_cancelled,
                )
            except NotImplementedError as exc:
                raise _owner_unit_missing("refine", exc) from None
            return DerivedOutput(result.record, 0, result.metrics)

        return run_derived_stage(run, stage="refine", config_model=RefineConfig, body=body)

    return _run_refine


register(StageDef("refine", "gpu", RefineConfig, make_refine_runner(real_refiner, refine_items)))


def make_split_runner(units: SplitUnits) -> Callable[[StageRun], StageResult]:
    """The split stage's runner (DATA-4). Tests register one built with fakes.

    Before the usual frame, it decides which earlier split this one continues
    (DATA-4.5) and writes that into the config, so the choice is part of the
    version's identity and of its memo key (DATA-4.4).
    """

    def _run_split(run: StageRun) -> StageResult:
        if run.input_version_id is None:
            return run_derived_stage(run, stage="split", config_model=SplitConfig, body=_never)
        run = with_input_schema(run)
        assert run.input_version_id is not None
        asked = SplitConfig.model_validate(run.config)
        with Session(run.engine) as session:
            parent = registry.get_version(session, run.input_version_id)
            parent_dtype = parent.dtype
            found = registry.find_previous_split(
                session,
                dataset_id=parent.dataset_id,
                parent_version_id=parent.version_id,
                config=asked.model_dump(mode="json"),
            )
            previous = None
            if found is not None:
                _, manifest = registry.manifest_for(session, run.data_dir, found.version_id)
                previous = PreviousSplit(found.version_id, manifest)
        continues = previous.version_id if previous is not None else None
        if asked.continues_version_id is not None and asked.continues_version_id != continues:
            raise ValidationFailed(
                f"continues_version_id is set by the split stage; it would be {continues!r}, "
                f"not {asked.continues_version_id!r}.",
                suggested_action="Leave continues_version_id out of the split config.",
            )
        config = {**asked.model_dump(mode="json"), "continues_version_id": continues}

        def body(given: DerivedInput) -> DerivedOutput:
            try:
                result = run_split(
                    parent_manifest=given.manifest,
                    parent_version_id=given.version_id,
                    data_dir=run.data_dir,
                    config=SplitConfig.model_validate(given.config),
                    derive=derive_version_identity,
                    sink=run.ctx,
                    previous=previous,
                    dtype=parent_dtype,
                    units=units,
                    checkpoint=run.ctx.raise_if_cancelled,
                )
            except NotImplementedError as exc:
                raise _owner_unit_missing("split", exc) from None
            return DerivedOutput(result.record, 0, result.metrics)

        return run_derived_stage(
            dataclasses.replace(run, config=config),
            stage="split",
            config_model=SplitConfig,
            body=body,
        )

    return _run_split


def _never(_given: DerivedInput) -> DerivedOutput:
    raise AssertionError("run_derived_stage refuses a stage without an input first")


register(StageDef("split", "cpu", SplitConfig, make_split_runner(SPLIT_UNITS)))


def make_evaluate_runner(stats: ReportStats) -> Callable[[StageRun], StageResult]:
    """The evaluate stage's runner (EVAL-1.1). Tests register one built with fakes.

    It writes no dataset version: it stores a report in ``eval_reports`` and
    passes its input version on as its output, so a pipeline's output is still
    the version the report describes.
    """

    def _run_evaluate(run: StageRun) -> StageResult:
        if run.input_version_id is None:
            raise StratalError(
                "Stage evaluate needs a version to report on and was given none.",
                suggested_action="Report on an existing version (POST /versions/{id}/reports).",
            )
        config = EvaluateConfig.model_validate(run.config)
        with Session(run.engine) as session:
            version, manifest = registry.manifest_for(session, run.data_dir, run.input_version_id)
            version_id, stage = version.version_id, version.stage
            review = reviews.review_for_report(session, version_id, config.review_id)
        with_review = f" with review {review.review_id}" if review is not None else ""
        run.ctx.emit(
            stage="evaluate",
            message=f"Building the phase-1 report of {version_id}{with_review}",
            metrics={"version_id": version_id},
        )
        try:
            report = assemble_phase1_report(
                manifest=manifest,
                version_id=version_id,
                stage=stage,
                config=config,
                review=review,
                stats=stats,
            )
        except NotImplementedError as exc:
            raise _owner_unit_missing("evaluate", exc) from None
        with Session(run.engine) as session, session.begin():
            row = EvalReport(
                version_id=version_id,
                kind=config.kind,
                report=report,
                review_session_id=review.review_id if review is not None else None,
                job_id=run.ctx.job_id,
            )
            session.add(row)
            session.flush()
            report_id = row.id
        metrics: dict[str, MetricValue] = {
            "report_id": report_id,
            "rows": int(report["rows"]["total"]),
            "accepted": int(report["rows"]["accepted"]),
        }
        if report["filter_rate"] is not None:
            metrics["filter_rate"] = round(float(report["filter_rate"]), 4)
        if review is not None:
            metrics["review_id"] = review.review_id
        run.ctx.emit(
            stage="evaluate", message=f"Stored report {report_id} for {version_id}", metrics=metrics
        )
        return StageResult(output_version_id=version_id, metrics=metrics)

    return _run_evaluate


register(StageDef("evaluate", "cpu", EvaluateConfig, make_evaluate_runner(OWNER_STATS)))


def _run_retrieval_eval(run: StageRun) -> StageResult:
    """hit@k of an index version on the frozen question set (LLM-2.2, ADR-0022 rule 11).

    Like ``evaluate`` it writes no version: it stores a ``retrieval`` report and passes its
    input on. No model is asked, so it needs no GPU."""
    from stratal.eval.retrieval import (
        RetrievalEvalConfig,
        Retrieved,
        load_question_set,
        score,
    )
    from stratal.inference.rag import Retriever  # FAISS and the embedder are in the workers

    if run.input_version_id is None:
        raise StratalError(
            "Stage retrieval_eval needs an index version and was given none.",
            suggested_action="Build the report on an index version (POST /versions/{id}/reports).",
        )
    version_id = run.input_version_id
    config = RetrievalEvalConfig.model_validate(run.config)
    questions = load_question_set(config.question_set)
    retriever = Retriever(engine=run.engine, data_dir=run.data_dir)
    loaded = retriever.load(version_id)
    run.ctx.emit(
        stage="retrieval_eval",
        message=f"Scoring {version_id} on {questions.name}: {len(questions.questions)} questions, "
        f"k = {', '.join(str(k) for k in config.ks)}",
        metrics={"questions": len(questions.questions)},
    )
    retrieved: dict[str, list[Retrieved]] = {}
    for number, question in enumerate(questions.questions, start=1):
        run.ctx.raise_if_cancelled()
        _, hits = retriever.search(version_id, question.question, max(config.ks))
        retrieved[question.id] = [
            Retrieved(h.row_key, h.document, h.section, h.relevance) for h in hits
        ]
        if number % 10 == 0:
            run.ctx.emit(
                stage="retrieval_eval",
                message=f"Retrieved for {number} of {len(questions.questions)} questions",
                step=number,
                total=len(questions.questions),
            )
    report = score(questions, retrieved, config.ks)
    with Session(run.engine) as session, session.begin():
        index_version = registry.get_version(session, version_id)
        chunk_config: dict[str, Any] = {}
        if index_version.parent_version_id is not None:
            chunk_config = dict(
                registry.get_version(session, index_version.parent_version_id).config
            )
        report["index"] = {
            "version_id": version_id,
            "dataset_id": index_version.dataset_id,
            "chunk_tokens": chunk_config.get("chunk_tokens"),
            "overlap_tokens": chunk_config.get("overlap_tokens"),
            "chunks": int(loaded.description.get("count") or 0),
            "model": loaded.description.get("model"),
            "revision": loaded.description.get("revision"),
        }
        row = EvalReport(
            version_id=version_id, kind="retrieval", report=report, job_id=run.ctx.job_id
        )
        session.add(row)
        session.flush()
        report_id = row.id
    metrics: dict[str, MetricValue] = {"report_id": report_id}
    for name, value in report["hits"].items():
        metrics[name.replace("@", "_at_")] = value["share"]
    run.ctx.emit(
        stage="retrieval_eval",
        message=f"Stored retrieval report {report_id} for {version_id}: "
        + ", ".join(f"{k} {v['hits']}/{v['questions']}" for k, v in report["hits"].items()),
        metrics=metrics,
    )
    return StageResult(output_version_id=version_id, metrics=metrics)


def _retrieval_eval_config() -> type[BaseModel]:
    from stratal.eval.retrieval import RetrievalEvalConfig

    return RetrievalEvalConfig


register(StageDef("retrieval_eval", "cpu", _retrieval_eval_config(), _run_retrieval_eval))


def clip_text(data_dir: Path) -> TextEncoder:
    """CLIP's text tower on the CPU. PyTorch is in the worker images only."""
    from stratal.inference.image_search import ClipText

    return ClipText(data_dir / "models")


def _clip_image_vectors(engine: Engine) -> ImageVectors:
    """The ``label`` stage's stored vectors. An image labelled under several settings has
    several; the same one is always taken."""

    def read(shas: Sequence[str]) -> dict[str, Vector]:
        found: dict[str, Vector] = {}
        with Session(engine) as session:
            for sha, value in session.execute(
                select(Derivation.input_hash, Derivation.value)
                .where(Derivation.kind == KIND_CLIP_IMAGE, Derivation.input_hash.in_(shas))
                .order_by(Derivation.params_hash)
            ):
                found.setdefault(str(sha), unpack_vector(str(value)))
        return found

    return read


def make_caption_compare_runner(
    compare: Compare, open_encoder: Callable[[Path], TextEncoder]
) -> Callable[[StageRun], StageResult]:
    """The caption comparison's runner (LABEL-1.7). Like ``evaluate`` it writes no version:
    it stores a report and passes its input on."""

    def _run_caption_compare(run: StageRun) -> StageResult:
        if run.input_version_id is None:
            raise StratalError(
                "Stage caption_compare needs a refine version and was given none.",
                suggested_action="Build it on a refine version (POST /versions/{id}/reports).",
            )
        config = CaptionCompareConfig.model_validate(run.config)
        with Session(run.engine) as session:
            version, manifest = registry.manifest_for(session, run.data_dir, run.input_version_id)
            version_id = version.version_id
        try:
            report = assemble_caption_report(
                manifest=manifest,
                version_id=version_id,
                config=config,
                compare=compare,
                open_encoder=lambda: open_encoder(run.data_dir),
                image_vectors=_clip_image_vectors(run.engine),
                cache=PgDerivationCache(run.engine, job_id=run.ctx.job_id),
                sink=run.ctx,
                checkpoint=run.ctx.raise_if_cancelled,
            )
        except NotImplementedError as exc:
            raise _owner_unit_missing("caption_compare", exc) from None
        with Session(run.engine) as session, session.begin():
            row = EvalReport(
                version_id=version_id, kind=config.kind, report=report, job_id=run.ctx.job_id
            )
            session.add(row)
            session.flush()
            report_id = row.id
        difference = float(report["comparison"]["difference"]["estimate"])
        metrics: dict[str, MetricValue] = {
            "report_id": report_id,
            "rows_compared": int(report["rows"]["compared"]),
            "mean_raw": round(float(report["comparison"]["mean_raw"]), 4),
            "mean_refined": round(float(report["comparison"]["mean_refined"]), 4),
        }
        run.ctx.emit(
            stage="caption_compare",
            message=f"Stored caption comparison {report_id} for {version_id}: refined minus raw "
            f"{difference:+.4f} over {report['rows']['compared']:,} rows",
            metrics=metrics,
        )
        return StageResult(output_version_id=version_id, metrics=metrics)

    return _run_caption_compare


register(
    StageDef(
        "caption_compare",
        "cpu",
        CaptionCompareConfig,
        make_caption_compare_runner(compare_captions, clip_text),
    )
)


def _run_train(run: StageRun) -> StageResult:
    """The train stage (RUN-1.1, ADR-0014). PyTorch is imported only here, in the worker."""
    try:
        from stratal.train import stage as train_stage
    except ImportError as exc:
        raise StratalError(
            f"This worker cannot train: {exc}.",
            suggested_action="Train with device 'gpu' or 'auto', which run on the GPU worker; "
            "CPU training needs worker-cpu built with the ml-cpu extra (ADR-0014 rule 11).",
        ) from exc
    return train_stage.run_train(run)


register(StageDef("train", "gpu", TrainConfig, _run_train))


def _run_qlora(run: StageRun) -> StageResult:
    """QLoRA of the LLM (LLM-5.1, ADR-0014 Addendum B). PyTorch, PEFT and bitsandbytes load
    only here, in the GPU worker."""
    from stratal.train import qlora_stage

    return qlora_stage.run_qlora(run)


register(StageDef("qlora", "gpu", QloraConfig, _run_qlora))


def _run_adapter(run: StageRun) -> StageResult:
    """Unified pretrained transformer LoRA adapter stage (RUN-1.12, ADR-0034). PyTorch,
    transformers and PEFT load only here, in the GPU worker."""
    from stratal.train import adapter_stage

    return adapter_stage.run_adapter(run)


register(StageDef("adapter", "gpu", AdapterConfig, _run_adapter))


def _run_generate(run: StageRun) -> StageResult:
    """One generation request's images (IMG-1.1, ADR-0026). diffusers loads only here."""
    from stratal.image import generate_stage

    return generate_stage.run_generate(run)


register(StageDef("generate", "gpu", GenerateStageConfig, _run_generate))


def _run_translate(run: StageRun) -> StageResult:
    """One chat translation by NLLB-200 (TRANS-1.1, ADR-0028 Addendum A). transformers loads
    only here."""
    from stratal.translate import translate_stage

    return translate_stage.run_translate(run)


register(StageDef("translate", "gpu", TranslateStageConfig, _run_translate))


def _run_encode(run: StageRun) -> StageResult:
    """An image LoRA's cache of latents and caption states (IMG-1.2, ADR-0026 rule 11)."""
    from stratal.image import encode_stage

    return encode_stage.run_encode(run)


def _run_lora(run: StageRun) -> StageResult:
    """An image LoRA of SD 1.5 (IMG-1.2, ADR-0026 rules 12 to 21)."""
    from stratal.image import lora_stage

    return lora_stage.run_lora(run)


def _run_gen_encode(run: StageRun) -> StageResult:
    """Scratch DiT/UNet pre-encoded latent & text cache (RUN-1.18, ADR-0032 §1)."""
    from stratal.image import gen_encode_stage

    return gen_encode_stage.run_gen_encode(run)


register(StageDef("encode", "gpu", LoraStageConfig, _run_encode))
register(StageDef("lora", "gpu", LoraStageConfig, _run_lora))
register(StageDef("gen_encode", "gpu", GenEncodeConfig, _run_gen_encode))


def _run_seq2seq(run: StageRun) -> StageResult:
    """A translation fine-tune: a LoRA of MarianMT on parallel text (TRANS-1.2, ADR-0028
    rules 15 to 24)."""
    from stratal.translate import seq2seq_stage

    return seq2seq_stage.run_seq2seq(run)


register(StageDef("seq2seq", "gpu", Seq2SeqStageConfig, _run_seq2seq))


def _run_translate_compare(run: StageRun) -> StageResult:
    """The translation report: base against adapters, BLEU and chrF (TRANS-1.2, rule 30)."""
    from stratal.eval.translate_compare import compare_translations
    from stratal.translate.compare_stage import run_translate_compare

    return run_translate_compare(run, compare=compare_translations)


register(StageDef("translate_compare", "gpu", TranslateCompareConfig, _run_translate_compare))


def _run_bundle(run: StageRun) -> StageResult:
    """An image LoRA's remote-offload bundle (IMG-1.4, ADR-0027 rules 1-10)."""
    from stratal.bundles.export_stage import run_bundle

    return run_bundle(run)


register(StageDef("bundle", "cpu", BundleStageConfig, _run_bundle))


def _run_import(run: StageRun) -> StageResult:
    """A remote run's result checked, tried and registered (IMG-1.4, ADR-0027 rules 11-14)."""
    from stratal.bundles.import_stage import run_import

    return run_import(run)


register(StageDef("lora_import", "gpu", ImportStageConfig, _run_import))


def _run_img_compare(run: StageRun) -> StageResult:
    """An image LoRA's before/after report (IMG-1.3, ADR-0026 rules 22-25)."""
    from stratal.eval.img_compare import compare_generations
    from stratal.eval.img_compare_stage import open_clip, run_img_compare

    return run_img_compare(run, compare=compare_generations, open_clip_=open_clip)


run_img_compare_stage = _run_img_compare
"""The real runner, for tests that put it back after a fake."""
register(StageDef("img_compare", "gpu", ImgCompareConfig, _run_img_compare))


def _run_lm_eval(run: StageRun) -> StageResult:
    from stratal.eval.lm_eval import run_lm_eval

    return run_lm_eval(run)


from stratal.eval.dense_eval import DenseEvalConfig  # noqa: E402
from stratal.eval.gen_eval import GenEvalConfig  # noqa: E402
from stratal.eval.hybrid_eval import HybridEvalConfig  # noqa: E402
from stratal.eval.lm_eval import LmEvalConfig  # noqa: E402
from stratal.eval.multimodal_eval import MultimodalEvalConfig  # noqa: E402
from stratal.image.sample_gen_stage import SampleGenStageConfig  # noqa: E402


def _run_sample_gen(run: StageRun) -> StageResult:
    from stratal.image.sample_gen_stage import run_sample_gen

    return run_sample_gen(run)


def _run_gen_eval(run: StageRun) -> StageResult:
    from stratal.eval.gen_eval import run_gen_eval

    return run_gen_eval(run)


def _run_dense_eval(run: StageRun) -> StageResult:
    from stratal.eval.dense_eval import run_dense_eval

    return run_dense_eval(run)


def _run_multimodal_eval(run: StageRun) -> StageResult:
    from stratal.eval.multimodal_eval import run_multimodal_eval

    return run_multimodal_eval(run)


def _run_hybrid_eval(run: StageRun) -> StageResult:
    from stratal.eval.hybrid_eval import run_hybrid_eval

    return run_hybrid_eval(run)


register(StageDef("lm_eval", "gpu", LmEvalConfig, _run_lm_eval))
register(StageDef("sample_gen", "gpu", SampleGenStageConfig, _run_sample_gen))
register(StageDef("gen_eval", "gpu", GenEvalConfig, _run_gen_eval))
register(StageDef("dense_eval", "gpu", DenseEvalConfig, _run_dense_eval))
register(StageDef("multimodal_eval", "gpu", MultimodalEvalConfig, _run_multimodal_eval))
register(StageDef("hybrid_eval", "gpu", HybridEvalConfig, _run_hybrid_eval))


def _run_train_classical(run: StageRun) -> StageResult:
    """A classical model's run (ML-1.1, ADR-0019 part D). scikit-learn loads only here."""
    from stratal.ml import stage as classical_stage

    return classical_stage.run_train_classical(run)


register(StageDef("train_classical", "cpu", ClassicalConfig, _run_train_classical))


class StudyStageConfig(BaseModel):
    """The ``study`` stage's config: the study request as resolved, and its ``study_id``
    (HPO-1.2, ADR-0018 rule 1). The study's own row holds what the stage reads."""

    model_config = ConfigDict(extra="allow", frozen=True)

    study_id: str | None = None


def _run_study(run: StageRun) -> StageResult:
    """An HPO study (ADR-0018). Optuna and scikit-learn load only here, in the worker."""
    from stratal.hpo import runner

    return runner.run_study(run)


register(StageDef("study", "cpu", StudyStageConfig, _run_study))


class StudyTestConfig(BaseModel):
    """A deep-learning study's last stage: its best version on the test split, once
    (HPO-1.4, ADR-0018 rule 8)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_id: str | None = None
    model_version_id: str | None = None
    """Score on test (M11, EVAL-1.3, K8's exception): one version without test metrics."""


def _run_test_eval(run: StageRun) -> StageResult:
    from stratal.train import stage as train_stage

    return train_stage.run_test_eval(run)


register(StageDef("test_eval", "gpu", StudyTestConfig, _run_test_eval))


class RetentionConfig(BaseModel):
    """A retention run (REG-2.9, ADR-0015 rule 4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lineage_ids: list[str] | None = Field(
        default=None, description="The lineages to clean; null for every lineage."
    )
    dry_run: bool = Field(default=False, description="List what would go; change nothing.")
    confirmed: list[str] | None = Field(
        default=None,
        description="Delete only these versions: the plan the owner confirmed (REG-2.10).",
    )
    reason: str = Field(default="requested", description="Why the run was started.")


def _run_retention(run: StageRun) -> StageResult:
    """The retention stage (REG-2.2 to REG-2.9). Torch-free; runs on the CPU queue."""
    from stratal.core.bus import Bus
    from stratal.core.settings import get_settings
    from stratal.registry import retention

    config = RetentionConfig.model_validate(run.config)
    bus = Bus(get_settings().redis_url, timeout_s=2.0)

    def emit(**fields: Any) -> None:
        run.ctx.emit(stage="retention", **fields)

    try:
        metrics = retention.run(
            run.engine,
            run.data_dir,
            emit,
            job_id=run.ctx.job_id,
            lineage_ids=config.lineage_ids,
            dry_run=config.dry_run,
            confirmed=config.confirmed,
            read_loaded=bus.get_inference_loaded,
        )
    finally:
        bus.close()
    return StageResult(metrics=metrics)


register(StageDef("retention", "cpu", RetentionConfig, _run_retention))


class PurgeConfig(BaseModel):
    """A purge (ADR-0024): what to delete, and the token of the plan the owner confirmed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: dict[str, Any] = Field(description="A PurgeRequest: what to delete.")
    token: str = Field(min_length=8, max_length=64, description="The confirmed plan's token.")


def _run_purge(run: StageRun) -> StageResult:
    """The purge stage (DATA-3.6, RUN-1.11, REG-3.1, REG-1.5). Torch-free; CPU queue."""
    from functools import partial

    from stratal.core.bus import Bus
    from stratal.core.settings import get_settings
    from stratal.mon.events import utc_now
    from stratal.purge import run as purge
    from stratal.purge.plan import request_of
    from stratal.purge.release import release_http
    from stratal.registry import retention

    config = PurgeConfig.model_validate(run.config)
    settings = get_settings()
    bus = Bus(settings.redis_url, timeout_s=2.0)
    started = utc_now()

    def emit(**fields: Any) -> None:
        run.ctx.emit(stage="purge", **fields)

    def use(session: Any) -> retention.InUse:
        loaded, ok = retention.loaded_from(bus.get_inference_loaded)
        return retention.in_use(session, loaded, redis_ok=ok)

    try:
        metrics = purge.run(
            run.engine,
            run.data_dir,
            emit,
            request=request_of(config.request),
            token=config.token,
            use=use,
            release=partial(release_http, settings.inference_url, timeout_s=30.0),
            started=started,
        )
    finally:
        bus.close()
    return StageResult(metrics=metrics)


register(StageDef("purge", "cpu", PurgeConfig, _run_purge))


def _run_pack_export(run: StageRun) -> StageResult:
    from stratal.bundles.pack_stage import run_pack_export

    return run_pack_export(run)


register(StageDef("pack_export", "cpu", PackStageConfig, _run_pack_export))


def _run_bundle_v2(run: StageRun) -> StageResult:
    from stratal.bundles.export_v2_stage import run_bundle_v2

    return run_bundle_v2(run)


register(StageDef("bundle_v2", "cpu", BundleV2StageConfig, _run_bundle_v2))


def _run_remote_import(run: StageRun) -> StageResult:
    from stratal.bundles.import_v2_stage import run_remote_import

    return run_remote_import(run)


register(StageDef("remote_import", "gpu", ImportStageConfig, _run_remote_import))
