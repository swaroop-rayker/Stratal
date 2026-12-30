"""Jobs, events, telemetry and the host script's endpoints (docs/API.md §3.3, §3.4, §3.8)."""

import contextlib
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from stratal.api import schemas
from stratal.build.spec import Memory
from stratal.core.bus import LIVE_GLOBAL, Bus
from stratal.core.errors import NotFound, ValidationFailed
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.db.models import (
    Dataset,
    Job,
    ModelLineage,
    ProcessSample,
    ProcessSample1m,
    ResourceSample,
    ResourceSample1m,
)
from stratal.db.models import Event as EventRow
from stratal.hpo.config import StudyRequest
from stratal.mon.events import Event, Level
from stratal.mon.store import insert_events
from stratal.runtime import jobs as job_service
from stratal.runtime.jobs import Enqueue, PipelineRequest
from stratal.runtime.states import ACTIVE, TRANSITIONS
from stratal.train.config import LoraConfig, TrainRequest

router = APIRouter()

EnqueueFn = Callable[[Enqueue], None]
Json = dict[str, Any]


def get_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session


def get_enqueue() -> EnqueueFn:
    """Dependency, so tests can run stages themselves instead of through Celery."""
    from stratal.runtime.celery_app import enqueue_stage

    return enqueue_stage


def get_bus() -> Iterator[Bus]:
    bus = Bus(get_settings().redis_url, timeout_s=2.0)
    try:
        yield bus
    finally:
        bus.close()


Db = Annotated[Session, Depends(get_session)]
Queue = Annotated[EnqueueFn, Depends(get_enqueue)]
Redis = Annotated[Bus, Depends(get_bus)]
Limit = Annotated[int, Query(ge=1, le=500)]
JOB_STATES = frozenset(TRANSITIONS)


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def event_view(row: EventRow) -> Json:
    return {
        "id": row.id,
        "event_uid": str(row.event_uid),
        "ts": _iso(row.ts),
        "job_id": row.job_id,
        "stage": row.stage,
        "substage": row.substage,
        "version_id": row.version_id,
        "type": row.type,
        "level": row.level,
        "step": row.step,
        "total": row.total,
        "message": row.message,
        "metrics": row.metrics,
        "reason": row.reason,
        "suggested_action": row.suggested_action,
        "attempt": row.attempt,
        "caused_by": str(row.caused_by) if row.caused_by is not None else None,
    }


def _columns(row: Any) -> Json:
    values: Json = {}
    for column in row.__table__.columns:
        value = getattr(row, column.name)
        values[column.name] = _iso(value) if isinstance(value, datetime) else value
    return values


def events_after(
    session: Session,
    *,
    after: int,
    limit: int,
    job_id: str | None = None,
    level: str | None = None,
    stage: str | None = None,
    min_level: str | None = None,
    tail: bool = False,
) -> list[EventRow]:
    """Events after a cursor, oldest first. With ``tail``, the newest ``limit`` that match
    (still oldest first), so a log can open on its latest lines (SCR-04, MON-4.3)."""
    query = select(EventRow).where(EventRow.id > after)
    if job_id is not None:
        query = query.where(EventRow.job_id == job_id)
    if level is not None:
        query = query.where(EventRow.level == level)
    if min_level is not None:
        query = query.where(EventRow.level.in_(LEVELS[LEVELS.index(min_level) :]))
    if stage is not None:
        query = query.where(EventRow.stage == stage)
    if tail:
        newest = list(session.scalars(query.order_by(EventRow.id.desc()).limit(limit)))
        return newest[::-1]
    return list(session.scalars(query.order_by(EventRow.id).limit(limit)))


LEVELS = ["DEBUG", "INFO", "WARN", "ERROR"]


def _page(rows: list[EventRow], limit: int, *, tail: bool = False) -> Json:
    full = len(rows) == limit and not tail  # a tail is already the newest page
    return {
        "items": [event_view(row) for row in rows],
        "next_cursor": str(rows[-1].id) if full else None,
    }


# -- jobs ----------------------------------------------------------------------


JobRequest = Annotated[PipelineRequest | TrainRequest | StudyRequest, Field(discriminator="kind")]


@router.post("/jobs", status_code=202, tags=["jobs"], response_model=schemas.Job)
def create_job(request: JobRequest, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Start a job: ``kind: pipeline``, ``kind: train`` (M8, RUN-1.1) or ``kind: hpo_study``
    (M10, HPO-1.1 to HPO-1.4)."""
    with session.begin():
        if isinstance(request, TrainRequest):
            job, first = job_service.create_train_job(session, request)
        elif isinstance(request, StudyRequest):
            job, first = job_service.create_study_job(session, request)
        else:
            job, first = job_service.create_pipeline_job(session, request)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, view["id"])
    return view


class FineTuneCheck(BaseModel):
    """One compatibility rule between a fine-tune's parent and its split (ADR-0014
    Addendum A rule 4), with both values."""

    rule: str
    ok: bool
    parent: str
    here: str
    message: str
    code: str


class LineagePlace(BaseModel):
    id: str
    name: str
    joins: bool
    """True when the run joins an existing lineage; false when it founds one."""


class FreezeProblem(BaseModel):
    loc: list[str | int]
    msg: str
    code: str


class LoraVramView(BaseModel):
    unet_bytes: int
    """The UNet's fp16 weights, frozen."""
    lora_bytes: int
    """The LoRA in fp32, its gradients and 8-bit AdamW's states."""
    rest_bytes: int
    """Activations, the sample step's VAE and text encoder, the CUDA context."""
    total_bytes: int
    cap_bytes: int
    card_bytes: int
    fits: bool


class LoraEstimateView(BaseModel):
    """An image LoRA run before it starts (IMG-1.2; SCR-09's estimate). Timings are this
    laptop's, measured on earlier runs."""

    train_rows: int
    validation_rows: int
    steps: int
    updates: int
    trainable_parameters: int
    adapter_bytes: int
    cache_hit: bool
    """The encode cache for this split, base and size exists: the encode stage reuses it."""
    cache_bytes: int | None
    encode_seconds: float
    train_seconds: float
    seconds: float
    step_seconds: float
    vram: LoraVramView


class Seq2SeqEstimateView(BaseModel):
    """A translation fine-tune, or a model from scratch, before it starts (TRANS-1.2,
    EVAL-1.4; SCR-09's estimate card). The step time is S-17's (S-17b's from scratch) on this
    laptop at batch 16 and 128 tokens, scaled by the batch and the tokens."""

    method: Literal["lora", "scratch"] = "lora"
    base: str
    """The MarianMT base; from scratch, the model whose tokenizer it uses (rule 25)."""
    base_revision: str
    family: str
    source_lang: str
    target_lang: str
    train_rows: int
    validation_rows: int
    """The pairs validation uses: at most 500 (rule 20)."""
    test_rows: int
    steps: int
    trainable_parameters: int
    adapter_bytes: int
    step_seconds: float
    seconds: float
    vram_estimate_mb: float
    report_seconds: float
    """The translation report queued after the run: two systems over the test pairs (three
    after a scratch run, with the newest adapter on the split)."""
    vocab: int | None = None
    """From scratch: the tokenizer's vocabulary, the embedding's rows."""
    embedding_parameters: int | None = None
    """From scratch: the tied embedding's share of ``trainable_parameters``."""
    model_bytes: int | None = None
    """From scratch: the registered model's size, fp32."""


class QloraEstimateView(BaseModel):
    """A QLoRA run before it starts (LLM-5.1, RUN-1.12, ADR-0014 Addendum C Q6)."""

    base: str
    base_revision: str
    train_rows: int
    test_rows: int
    trainable_parameters: int
    adapter_bytes: int
    vram_estimate_mb: float
    cap_mb: float
    fits: bool
    suggestions: list[str] = Field(default_factory=list)
    steps: int
    updates: int
    step_seconds: float
    seconds: float


class AdapterEstimateView(BaseModel):
    """Pre-run check and VRAM estimate for an ``adapter`` job (RUN-1.12.AC2, SCR-09)."""

    base: str
    base_revision: str
    role: str
    family: str
    target_modules: list[str]
    modules_to_save: list[str]
    train_rows: int
    eval_rows: int
    num_labels: int
    trainable_parameters: int
    adapter_bytes: int
    base_mb: float
    activations_mb: float
    vram_estimate_mb: float
    cap_mb: float
    fits: bool
    suggestions: list[str] = Field(default_factory=list)
    steps: int
    updates: int


class ClassicalContinuationView(BaseModel):
    """Pre-run continuation check for classical ML (ML-1.6, SCR-09)."""

    estimator: str
    parent_version_id: str | None
    continuation_mode: Literal["fresh", "warm_start", "partial_fit", "refit"]
    continuation_reason: str
    parent_params: dict[str, Any] = Field(default_factory=dict)


class TrainValidation(BaseModel):
    """What ``POST /jobs`` would make of a network's run, or an image LoRA's, without making
    it (RUN-1.10, ADR-0014 Addendum A rule 12; IMG-1.2; RUN-1.12; ML-1.6)."""

    parent_version_id: str | None
    checks: list[FineTuneCheck]
    """Every compatibility rule for a fine-tune; empty for a run from fresh weights."""
    lineage: LineagePlace | None
    freeze_problems: list[FreezeProblem]
    trainable_parameters: int | None
    frozen_parameters: int
    memory: Memory | None
    """The builder's estimate (ADR-0017 rule 7), gradients and optimizer state counted for
    trainable parameters only; ``None`` for a reference model."""
    lora: LoraEstimateView | None = None
    """Set for an image LoRA: its rows, steps, encode cache, VRAM and time (IMG-1.2)."""
    seq2seq: Seq2SeqEstimateView | None = None
    """Set for a translation fine-tune: its pairs, steps, VRAM and time (TRANS-1.2)."""
    qlora: QloraEstimateView | None = None
    """Set for a QLoRA run: its trainable parameters, VRAM and rough time (LLM-5.1)."""
    adapter: AdapterEstimateView | None = None
    """Set for an encoder/vision/seq2seq adapter run: VRAM, targets, and fit (RUN-1.12)."""
    classical: ClassicalContinuationView | None = None
    """Set for a classical model run: warm_start / partial_fit / refit status (ML-1.6)."""


def _validate_lora(request: TrainRequest, session: Db) -> TrainValidation:
    from dataclasses import asdict

    from stratal.data import registry
    from stratal.image.lora_estimate import estimate
    from stratal.registry import store

    assert request.lora is not None
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[{"loc": ["dataset_version"], "msg": "unknown version", "code": "not_found"}],
        ) from exc
    job_service.check_lora(request.lora, version)
    config = LoraConfig.model_validate(job_service.lora_request(session, request.lora))
    found = estimate(session, get_settings().data_dir, config, version.version_id)
    dataset = session.get(Dataset, version.dataset_id)
    slug = dataset.slug if dataset is not None else "?"
    from stratal.pretrained.catalog import get_model

    base = get_model(request.lora.base)
    lineage_id, _ = store.lineage_key(
        model_spec={"name": "lora", "base": base.name, "revision": base.revision},
        dataset_slug=slug,
        input_shape=[],
        classes=[],
    )
    existing = session.get(ModelLineage, lineage_id)
    return TrainValidation(
        parent_version_id=config.init_from,
        checks=[],
        lineage=LineagePlace(
            id=lineage_id,
            name=existing.name if existing is not None else f"SD 1.5 · LoRA · {slug}",
            joins=existing is not None,
        ),
        freeze_problems=[],
        trainable_parameters=found.trainable_parameters,
        frozen_parameters=0,
        memory=None,
        lora=LoraEstimateView.model_validate(asdict(found)),
    )


def _validate_seq2seq(request: TrainRequest, session: Db) -> TrainValidation:
    """A translation fine-tune's checks and estimate (TRANS-1.2, rules 16, 18 and 22)."""
    import json as jsonlib

    from stratal.data import registry
    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.status import models_dir
    from stratal.registry import store
    from stratal.translate.seq2seq_config import (
        FAMILIES,
        SCRATCH_NAME,
        SCRATCH_STEP_SECONDS,
        SCRATCH_VRAM_ESTIMATE_MB,
        VALIDATION_PAIRS,
        lineage_spec,
        lora_parameters,
        lora_vram_mb,
        scratch_size,
        steps_for,
    )

    config = request.seq2seq
    assert config is not None
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[{"loc": ["dataset_version"], "msg": "unknown version", "code": "not_found"}],
        ) from exc
    plan = job_service.check_seq2seq(session, version, config.family)
    base = get_model(plan.base)
    model_config = jsonlib.loads(
        (local_path(models_dir(get_settings().data_dir), base.name) / "config.json").read_text()
    )
    width = int(model_config.get("d_model", 512))
    family = FAMILIES[plan.family]
    if config.init_from is not None:  # Addendum C3 and D7: the same checks as POST /jobs
        locked = job_service.continue_adapter(
            session,
            "scratch" if config.method == "scratch" else "seq2seq",
            config,
            base_model=f"{base.name}@{base.revision}",
            direction=(plan.source_lang, plan.target_lang),
        )
        config = type(config).model_validate(locked)
    scratch = config.method == "scratch"
    vocab = int(model_config.get("vocab_size", 0))
    size = scratch_size(vocab, config.layers, config.width)
    if scratch:
        trainable = size.parameters
        step_base, vram_mb = SCRATCH_STEP_SECONDS, SCRATCH_VRAM_ESTIMATE_MB
    else:
        trainable = lora_parameters(
            config.target_modules,
            rank=config.rank,
            width=width,
            feed_forward=int(model_config.get("encoder_ffn_dim", 4 * width)),
            encoder_layers=int(model_config.get("encoder_layers", 6)),
            decoder_layers=int(model_config.get("decoder_layers", 6)),
        )
        step_base, vram_mb = family.step_seconds, lora_vram_mb(trainable, family.name)
    steps = steps_for(plan.train_rows, config.batch_size, config.epochs)
    per = 16 if scratch else family.default_batch  # the batch the step time was measured at
    step_seconds = round(step_base * config.batch_size / per * config.max_tokens / 128, 4)
    validation = min(plan.validation_rows, VALIDATION_PAIRS)
    validations = steps // config.validate_every_steps + 2
    seconds = steps * step_seconds + validations * validation / 16 * 0.05 + 15
    dataset = session.get(Dataset, version.dataset_id)
    slug = dataset.slug if dataset is not None else "?"
    direction = f"{plan.source_lang}→{plan.target_lang}"
    lineage_id, _ = store.lineage_key(
        model_spec=lineage_spec(
            config.method,
            family.name,
            base.name,
            base.revision,
            plan.source_lang,
            plan.target_lang,
        ),
        dataset_slug=slug,
        input_shape=[],
        classes=[],
    )
    existing = session.get(ModelLineage, lineage_id)
    new_name = (
        f"{SCRATCH_NAME} · {slug}" if scratch else f"{family.display} {direction} · LoRA · {slug}"
    )
    systems = 3 if scratch else 2
    return TrainValidation(
        parent_version_id=config.init_from,
        checks=[],
        lineage=LineagePlace(
            id=lineage_id,
            name=existing.name if existing is not None else new_name,
            joins=existing is not None,
        ),
        freeze_problems=[],
        trainable_parameters=trainable,
        frozen_parameters=0,
        memory=None,
        seq2seq=Seq2SeqEstimateView(
            method=config.method,
            base=base.name,
            base_revision=base.revision,
            family=family.name,
            source_lang=plan.source_lang,
            target_lang=plan.target_lang,
            train_rows=plan.train_rows,
            validation_rows=validation,
            test_rows=plan.test_rows,
            steps=steps,
            trainable_parameters=trainable,
            adapter_bytes=0 if scratch else trainable * 4 + 4096,
            step_seconds=step_seconds,
            seconds=round(seconds, 1),
            vram_estimate_mb=vram_mb,
            report_seconds=round(15 + systems * min(plan.test_rows, 3000) / 48, 1),
            vocab=vocab if scratch else None,
            embedding_parameters=size.embedding if scratch else None,
            model_bytes=trainable * 4 + 8192 if scratch else None,
        ),
    )


QLORA_CAP_MB = 5.5 * 1024
"""NFR-1: 5.5 GB, counted as S-12 counts (the reserved peak plus the CUDA context)."""
QLORA_MEAN_PAIR_TOKENS = 140
QLORA_STEP_SECONDS = 0.39
"""S-12: a step of 512 tokens on this card."""


def _validate_qlora(request: TrainRequest, session: Db) -> TrainValidation:
    """A QLoRA run's checks and estimate (LLM-5.1, RUN-1.12, ADR-0014 Addendum C Q6)."""
    import math

    from stratal.data import registry
    from stratal.pretrained.catalog import get_model
    from stratal.pretrained.status import models_dir
    from stratal.train.config import QloraConfig, qlora_estimate_for_model

    config = request.qlora
    assert config is not None
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[{"loc": ["dataset_version"], "msg": "unknown version", "code": "not_found"}],
        ) from exc
    job_service.check_qlora(config, version)
    mdir = models_dir(get_settings().data_dir)
    base = get_model(config.base, models_dir=mdir)
    if config.init_from is not None:
        config = QloraConfig.model_validate(
            job_service.continue_adapter(
                session, "qlora", config, base_model=f"{base.name}@{base.revision}"
            )
        )

    def rows(name: str) -> int:
        split: dict[str, Any] = dict(version.counts.get("split") or {}) if version.counts else {}
        found: dict[str, Any] = dict(dict(split.get("splits") or {}).get(name) or {})
        return int(found.get("rows", 0))

    train_rows, test_rows = rows("train"), rows("test")
    est = qlora_estimate_for_model(config, mdir)
    steps = math.ceil(train_rows * QLORA_MEAN_PAIR_TOKENS / config.token_budget) * config.epochs
    step_seconds = round(QLORA_STEP_SECONDS * config.token_budget / 512, 3)
    return TrainValidation(
        parent_version_id=config.init_from,
        checks=[],
        lineage=None,
        freeze_problems=[],
        trainable_parameters=est.trainable_parameters,
        frozen_parameters=0,
        memory=None,
        qlora=QloraEstimateView(
            base=base.name,
            base_revision=base.revision,
            train_rows=train_rows,
            test_rows=test_rows,
            trainable_parameters=est.trainable_parameters,
            adapter_bytes=est.trainable_parameters * 4 + 4096,
            vram_estimate_mb=est.vram_mb,
            cap_mb=est.cap_mb,
            fits=est.fits_nfr1,
            suggestions=list(est.suggestions),
            steps=steps,
            updates=math.ceil(steps / config.accumulate),
            step_seconds=step_seconds,
            seconds=round(steps * step_seconds + 30, 1),
        ),
    )


def _validate_adapter(request: TrainRequest, session: Db) -> TrainValidation:
    """Pre-run validation and VRAM estimate for an ``adapter`` job (RUN-1.12.AC2)."""
    import json as jsonlib
    import math

    from stratal.data import registry
    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.families import family_for_model_type
    from stratal.pretrained.status import models_dir
    from stratal.train.config import AdapterConfig

    config = request.adapter
    assert config is not None
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[{"loc": ["dataset_version"], "msg": "unknown version", "code": "not_found"}],
        ) from exc
    model, est, num_labels = job_service.check_adapter(session, config, version, check_vram=False)
    if config.init_from is not None:
        config = AdapterConfig.model_validate(
            job_service.continue_adapter(
                session, "adapter", config, base_model=f"{model.name}@{model.revision}"
            )
        )
    mdir = models_dir(get_settings().data_dir)
    cfg_path = local_path(mdir, model.name) / "config.json"
    raw: dict[str, Any] = (
        jsonlib.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    )
    fam_key = str(raw.get("model_type") or model.family or "")
    fam = family_for_model_type(fam_key)
    targets = list(config.target_modules or (fam.default_targets if fam is not None else ()))
    save_mods = list(fam.modules_to_save) if fam is not None else []

    def _split_rows(name: str) -> int:
        split: dict[str, Any] = dict(version.counts.get("split") or {}) if version.counts else {}
        found: dict[str, Any] = dict(dict(split.get("splits") or {}).get(name) or {})
        return int(found.get("rows", 0))

    train_rows = _split_rows("train")
    eval_rows = _split_rows("test") or _split_rows("val")
    steps = math.ceil(max(1, train_rows) / config.batch_size) * config.epochs
    updates = math.ceil(steps / config.accumulate)
    return TrainValidation(
        parent_version_id=config.init_from,
        checks=[],
        lineage=None,
        freeze_problems=[],
        trainable_parameters=est.trainable_parameters,
        frozen_parameters=0,
        memory=None,
        adapter=AdapterEstimateView(
            base=model.name,
            base_revision=model.revision,
            role=model.role,
            family=fam_key,
            target_modules=targets,
            modules_to_save=save_mods,
            train_rows=train_rows,
            eval_rows=eval_rows,
            num_labels=num_labels,
            trainable_parameters=est.trainable_parameters,
            adapter_bytes=est.trainable_parameters * 4 + 4096,
            base_mb=est.base_mb,
            activations_mb=est.activations_mb,
            vram_estimate_mb=est.vram_mb,
            cap_mb=est.cap_mb,
            fits=est.fits_nfr1,
            suggestions=list(est.suggestions),
            steps=steps,
            updates=updates,
        ),
    )


def _validate_classical(request: TrainRequest, session: Db) -> TrainValidation:
    """Validate a classical run and report warm_start / partial_fit / refit mode (ML-1.6)."""
    from stratal.data import registry

    config = request.classical
    assert config is not None
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[{"loc": ["dataset_version"], "msg": "unknown version", "code": "not_found"}],
        ) from exc
    data = job_service._tabular_data(session, version)  # pyright: ignore[reportPrivateUsage]
    problems = job_service._classical_problems(config, data)  # pyright: ignore[reportPrivateUsage]
    if problems:
        raise ValidationFailed(
            "The classical model does not fit this dataset (ML-1.4).",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=problems,
        )
    if config.init_from is not None:
        mode, reason, parent_params = job_service.check_classical_continuation(
            session, config, version, data
        )
    else:
        mode, reason, parent_params = "fresh", "Training fresh classical model from scratch.", {}
    return TrainValidation(
        parent_version_id=config.init_from,
        checks=[],
        lineage=None,
        freeze_problems=[],
        trainable_parameters=None,
        frozen_parameters=0,
        memory=None,
        classical=ClassicalContinuationView(
            estimator=config.model.estimator,
            parent_version_id=config.init_from,
            continuation_mode=mode,  # type: ignore[arg-type]
            continuation_reason=reason,
            parent_params=parent_params,
        ),
    )


@router.post("/jobs/validate", tags=["jobs"], response_model=TrainValidation)
def validate_train(request: TrainRequest, session: Db) -> TrainValidation:
    """Check a network's run, or an image LoRA's, as ``POST /jobs`` would, and create nothing
    (RUN-1.10, IMG-1.2, RUN-1.12, ML-1.6). A fine-tune's mismatches come back in ``checks`` and
    ``freeze_problems``, all at once; an image LoRA's estimate in ``lora``; any other problem
    is the same ``422`` as ``POST /jobs``."""
    from stratal.build.io import graph_report, version_io
    from stratal.data import registry
    from stratal.registry import store
    from stratal.train import finetune

    if request.lora is not None:
        return _validate_lora(request, session)
    if request.seq2seq is not None:
        return _validate_seq2seq(request, session)
    if request.qlora is not None:
        return _validate_qlora(request, session)
    if request.adapter is not None:
        return _validate_adapter(request, session)
    if request.classical is not None:
        return _validate_classical(request, session)
    assert request.config is not None
    config = request.config
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[{"loc": ["dataset_version"], "msg": "unknown version", "code": "not_found"}],
        ) from exc
    fresh = config.model_copy(
        update={"init_from": None, "reset_head": False, "freeze": [], "lora": None}
    )
    job_service.check_network(session, version, fresh)
    engine, data_dir = get_engine(), get_settings().data_dir
    optimizer = (
        "adam" if config.optimizer == "adam" else "sgd_momentum" if config.momentum > 0 else "sgd"
    )
    from stratal.build.spec import GraphSpec

    report = (
        graph_report(engine, data_dir, config.model.graph, version.version_id, optimizer)
        if isinstance(config.model.graph, GraphSpec)
        else None
    )
    checks: list[FineTuneCheck] = []
    problems: list[FreezeProblem] = []
    if config.init_from is not None:
        fine = finetune.check(session, engine, data_dir, config=config, version=version)
        checks = [FineTuneCheck(**vars(c)) for c in fine.checks]
        if config.lora is not None:
            parent_params = int(fine.parent.lineage.parameters or 0)
            size_ok = parent_params > 1_000_000 and config.model.graph is not None
            checks.append(
                FineTuneCheck(
                    rule="Builder LoRA size",
                    ok=size_ok,
                    parent=f"{parent_params:,} params",
                    here="> 1,000,000 params required",
                    message=(
                        f"Builder LoRA enabled on {parent_params:,}-parameter model."
                        if size_ok
                        else f"Builder LoRA requires > 1,000,000 parameters; "
                        f"{fine.parent.version.id} has {parent_params:,}. "
                        "Use full fine-tuning (RUN-1.10)."
                    ),
                    code="builder_lora_too_small",
                )
            )
        lineage = LineagePlace(id=fine.lineage_id, name=fine.lineage_name, joins=fine.joins)
        problems = [FreezeProblem(**p) for p in finetune.freeze_problems(config, report)]
    else:
        io = version_io(engine, data_dir, version.version_id)
        dataset = session.get(Dataset, version.dataset_id)
        slug = dataset.slug if dataset is not None else "?"
        lineage_id, _ = store.lineage_key(
            model_spec=config.model.identity(),
            dataset_slug=slug,
            input_shape=io.input_shape.dims if io.input_shape is not None else (),
            classes=list(io.classes),
        )
        existing = session.get(ModelLineage, lineage_id)
        lineage = LineagePlace(
            id=lineage_id,
            name=existing.name if existing is not None else f"{config.model.display} · {slug}",
            joins=existing is not None,
        )
    frozen = (
        finetune.frozen_parameters(report, config.freeze)
        if report is not None and not problems
        else 0
    )
    total = report.total_parameters if report is not None else None
    memory = (
        finetune.trainable_memory(report.memory, total or 0, frozen)
        if report is not None and report.memory is not None
        else None
    )
    return TrainValidation(
        parent_version_id=config.init_from,
        checks=checks,
        lineage=lineage,
        freeze_problems=problems,
        trainable_parameters=total - frozen if total is not None else None,
        frozen_parameters=frozen,
        memory=memory,
    )


@router.get("/jobs", tags=["jobs"], response_model=schemas.JobList)
def list_jobs(
    session: Db,
    state: str | None = None,
    kind: str | None = None,
    dataset: str | None = None,
    q: str | None = None,
    limit: Limit = 50,
    cursor: str | None = None,
) -> Json:
    """Jobs, newest first. ``state`` takes a comma-separated list (``running,queued``);
    ``q`` keeps jobs whose ID contains it; ``counts`` gives jobs per state under the other
    filters (SCR-07, RUN-1.1 slice)."""
    states = [s.strip() for s in state.split(",") if s.strip()] if state else []
    unknown = sorted(set(states) - JOB_STATES)
    if unknown:
        raise ValidationFailed(
            f"Unknown job state {unknown[0]!r}.",
            suggested_action=f"Use one or more of: {', '.join(sorted(JOB_STATES))}.",
            errors=[{"loc": ["query", "state"], "msg": "unknown state", "code": "enum"}],
        )
    filters: list[Any] = []
    if kind is not None:
        filters.append(Job.kind == kind)
    if dataset is not None:
        filters.append(Job.spec["dataset"].astext == dataset)
    if q:
        filters.append(Job.id.contains(q.strip(), autoescape=True))
    query = select(Job).where(*filters)
    if states:
        query = query.where(Job.state.in_(states))
    if cursor is not None:
        query = query.where(Job.id < cursor)
    rows = list(session.scalars(query.order_by(Job.id.desc()).limit(limit)))
    counted = session.execute(
        select(Job.state, func.count()).where(*filters).group_by(Job.state)
    ).all()
    counts = {s: 0 for s in sorted(JOB_STATES)} | {s: int(n) for s, n in counted}
    return {
        "items": [job_service.job_view(session, job) for job in rows],
        "next_cursor": rows[-1].id if len(rows) == limit else None,
        "counts": counts,
    }


@router.get("/jobs/{job_id}", tags=["jobs"], response_model=schemas.Job)
def get_job(job_id: str, session: Db) -> Json:
    return job_service.job_view(session, job_service.get_job(session, job_id))


@router.post("/jobs/{job_id}/cancel", status_code=202, tags=["jobs"], response_model=schemas.Job)
def cancel_job(job_id: str, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Request cancellation. ``409`` if the job has already finished. Cancelling a paused
    training run also queues retention, which removes its checkpoint (REG-2.6)."""
    with session.begin():
        job, running = job_service.request_cancel(session, job_id)
        cleanup = None if running else job_service.retention_after_run(session, job)
        targets = job_service.signal_targets(session, job, running=running)
        view = job_service.job_view(session, job)
    for target in targets:  # fast path; jobs.desired_state is the durable copy
        bus.set_control(target, "cancel")
    job_service.after_commit(bus, job_id)
    if cleanup is not None:
        enqueue(cleanup)
        job_service.after_commit(bus, cleanup.job_id)
    return view


@router.post("/jobs/{job_id}/pause", status_code=202, tags=["jobs"], response_model=schemas.Job)
def pause_job(job_id: str, session: Db, bus: Redis) -> Json:
    """Ask a running job to pause at its next safe point (RUN-1.2). ``409`` if it is not
    running, or is being cancelled."""
    with session.begin():
        job = job_service.request_pause(session, job_id)
        targets = job_service.signal_targets(session, job, running=job.state == "running")
        view = job_service.job_view(session, job)
    for target in targets:  # fast path; jobs.desired_state is the durable copy
        bus.set_control(target, "pause")
    job_service.after_commit(bus, job_id)
    return view


@router.post("/jobs/{job_id}/resume", status_code=202, tags=["jobs"], response_model=schemas.Job)
def resume_job(job_id: str, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Requeue a paused job from the stage that paused (RUN-1.2). ``409`` if it is not
    paused."""
    with session.begin():
        job, resume = job_service.request_resume(session, job_id)
        view = job_service.job_view(session, job)
    bus.clear_control(job_id)
    enqueue(resume)
    job_service.after_commit(bus, job_id)
    return view


@router.post("/jobs/{job_id}/retry", status_code=202, tags=["jobs"], response_model=schemas.Job)
def retry_job(job_id: str, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Requeue a failed job. Finished stages are reused. ``409`` if it is not failed."""
    with session.begin():
        job, resume = job_service.request_retry(session, job_id)
        view = job_service.job_view(session, job)
    bus.clear_control(job_id)
    enqueue(resume)
    job_service.after_commit(bus, job_id)
    return view


@router.get("/jobs/{job_id}/events", tags=["jobs"], response_model=schemas.EventList)
def job_events(
    job_id: str,
    session: Db,
    level: Level | None = None,
    stage: str | None = None,
    after: int = 0,
    limit: Limit = 50,
    cursor: str | None = None,
    min_level: Annotated[Level | None, Query(description="This level and above.")] = None,
    tail: Annotated[bool, Query(description="The newest `limit` events, oldest first.")] = False,
) -> Json:
    job_service.get_job(session, job_id)
    start = int(cursor) if cursor and cursor.isdigit() else after
    rows = events_after(
        session,
        after=start,
        limit=limit,
        job_id=job_id,
        level=level,
        stage=stage,
        min_level=min_level,
        tail=tail,
    )
    return _page(rows, limit, tail=tail)


class SampleStep(BaseModel):
    step: int
    """0 is the base, before training, with the LoRA off."""
    prompts: list[str]
    """The prompts, in the order of the images ``0.png``, ``1.png``…"""


class SampleList(BaseModel):
    items: list[SampleStep]
    """Every sample step the run wrote so far, oldest first."""


def _samples_dir(session: Session, job_id: str) -> Any:
    if session.get(Job, job_id) is None:
        raise NotFound(f"No job {job_id!r}.", suggested_action="List jobs with GET /jobs.")
    return get_settings().data_dir / "jobs" / job_id / "samples"


@router.get("/jobs/{job_id}/samples", tags=["jobs"], response_model=SampleList)
def job_samples(job_id: str, session: Db) -> SampleList:
    """An image LoRA run's samples (MON-3.1, ADR-0026 rule 16): the 4 fixed prompts at each
    sample step, step 0 being the base. Empty for any other job."""
    import json

    folder = _samples_dir(session, job_id)
    items: list[SampleStep] = []
    for step_dir in sorted(folder.glob("step-*")) if folder.is_dir() else []:
        if not step_dir.name[5:].isdigit():
            continue
        prompts_file = step_dir / "prompts.json"
        if prompts_file.is_file():
            prompts = json.loads(prompts_file.read_text(encoding="utf-8"))
        elif (step_dir / "grid.png").is_file():
            prompts = ["Validation visual preview"]
        else:
            continue  # written last: a step without it is still being made
        items.append(SampleStep(step=int(step_dir.name[5:]), prompts=[str(p) for p in prompts]))
    return SampleList(items=items)


@router.get(
    "/jobs/{job_id}/samples/{step}/{index}.png",
    tags=["jobs"],
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}}},
)
def job_sample_image(job_id: str, step: int, index: int, session: Db) -> FileResponse:
    """One sample image (PNG), by its step and its prompt's index."""
    step_dir = _samples_dir(session, job_id) / f"step-{step:07d}"
    path = step_dir / f"{index}.png"
    if not path.is_file() and index == 0 and (step_dir / "grid.png").is_file():
        path = step_dir / "grid.png"
    if step < 0 or index < 0 or not path.is_file():
        raise NotFound(
            f"Job {job_id} has no sample {index} at step {step}.",
            suggested_action="List them with GET /jobs/{job_id}/samples.",
        )
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@router.get(
    "/jobs/{job_id}/smoke.png",
    tags=["jobs"],
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}}},
)
def job_smoke_image(job_id: str, session: Db) -> FileResponse:
    """An import job's smoke image (IMG-1.4, ADR-0027 rule 13), once the check has passed."""
    path = _samples_dir(session, job_id) / "smoke" / "0.png"
    if not path.is_file():
        raise NotFound(f"Job {job_id} has no smoke image.", suggested_action="Wait for its check.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@router.get("/jobs/{job_id}/telemetry", tags=["jobs"], response_model=schemas.Telemetry)
def job_telemetry(
    job_id: str,
    session: Db,
    stage: str | None = None,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: datetime | None = None,
    max_points: Annotated[int, Query(ge=10, le=5000)] = 600,
) -> Json:
    """Samples for charts, thinned evenly to at most ``max_points`` per series.

    Samples older than the raw retention come from the 1-minute averages (NFR-12),
    one point per minute, without the per-core list.
    """
    job_service.get_job(session, job_id)

    def rows(model: Any) -> list[Json]:
        query = select(model).where(model.job_id == job_id)
        if stage is not None:
            query = query.where(model.stage == stage)
        if from_ is not None:
            query = query.where(model.ts >= from_)
        if to is not None:
            query = query.where(model.ts <= to)
        return [_columns(row) for row in session.scalars(query.order_by(model.ts, model.id))]

    def averaged(model: Any, **missing: Any) -> list[Json]:
        out: list[Json] = []
        for row in rows(model):
            row.pop("samples")
            out.append({**row, **missing})
        return out

    def series(points: list[Json]) -> list[Json]:
        points.sort(key=lambda point: datetime.fromisoformat(str(point["ts"])))
        step = max(1, -(-len(points) // max_points))
        return points[::step]

    resource = averaged(ResourceSample1m, active_jobs=None, cpu_per_core=[]) + rows(ResourceSample)
    process = averaged(ProcessSample1m) + rows(ProcessSample)
    return {"resource": series(resource), "process": series(process)}


# -- activity log and telemetry ------------------------------------------------


@router.get("/events", tags=["monitoring"], response_model=schemas.EventList)
def all_events(
    session: Db,
    level: Level | None = None,
    stage: str | None = None,
    job_id: str | None = None,
    after: int = 0,
    limit: Limit = 50,
    cursor: str | None = None,
    min_level: Annotated[Level | None, Query(description="This level and above.")] = None,
    tail: Annotated[bool, Query(description="The newest `limit` events, oldest first.")] = False,
) -> Json:
    """Events across all jobs, oldest first (MON-4.3)."""
    start = int(cursor) if cursor and cursor.isdigit() else after
    rows = events_after(
        session,
        after=start,
        limit=limit,
        job_id=job_id,
        level=level,
        stage=stage,
        min_level=min_level,
        tail=tail,
    )
    return _page(rows, limit, tail=tail)


@router.get("/telemetry/latest", tags=["monitoring"], response_model=schemas.ResourceSample | None)
def latest_sample(session: Db, response: Response) -> Json | None:
    """The most recent resource sample; ``204`` if the sampler has not written one yet."""
    row = session.scalars(
        select(ResourceSample).order_by(ResourceSample.id.desc()).limit(1)
    ).first()
    if row is None:
        response.status_code = 204
        return None
    return _columns(row)


# -- host script ---------------------------------------------------------------


class PowerEvent(BaseModel):
    type: Literal["suspend", "resume"]
    at: datetime


@router.get("/host/keep-awake", tags=["host"])
def keep_awake(session: Db) -> Json:
    """Should Windows be kept awake right now? Polled by the host script (ADR-0008)."""
    active = list(session.scalars(select(Job.id).where(Job.state.in_(ACTIVE)).order_by(Job.id)))
    return {"keep_awake": bool(active), "active_jobs": active}


@router.post("/host/power-events", status_code=202, tags=["host"])
def power_event(body: PowerEvent, session: Db, bus: Redis) -> Json:
    """Record a suspend or resume reported by the host script, so a gap on a job's
    timeline is explained (BUG4)."""
    resumed = body.type == "resume"
    event = Event(
        ts=body.at,
        type="system",
        level="INFO" if resumed else "WARN",
        message="Windows resumed from sleep" if resumed else "Windows is going to sleep",
        reason=None if resumed else "The host reported a suspend.",
        suggested_action=None
        if resumed
        else "Running jobs pause with the machine and continue or are requeued on resume.",
        metrics={"source": "host_script", "power": body.type},
    )
    with session.begin():
        insert_events(session, [event])
    with contextlib.suppress(Exception):
        bus.publish(LIVE_GLOBAL, {"kind": "event", "job_id": None})
    return {"accepted": True}
