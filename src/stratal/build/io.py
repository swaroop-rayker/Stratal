"""A dataset version's two locked ends: the model's input shape and output size (BUILD-1.3).

Plain Python: the API uses it on every validation, and the train stage uses the
same function, so the builder and training never disagree about a shape
(ADR-0017 rule 5). Versions never change once written (INV-01), so the result
is cached per version.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from stratal.build.shapes import Shape
from stratal.build.spec import GraphSpec, Optimizer, SpecReport, validate_graph
from stratal.build.spec_v2 import AnyGraphSpec, GraphSpecV2, SpecReportV2, validate_graph_v2
from stratal.core.errors import FieldProblem, StratalError, ValidationFailed
from stratal.data import registry
from stratal.data.dataset_types import TYPE_INFO, TypeInfo
from stratal.data.records import (
    BOXES_MASKS,
    LABELLED_TEXT,
    TABULAR,
    TEXT_CORPUS,
    classes_of,
)
from stratal.storage.manifest import STATUS_ACCEPTED, Row

if TYPE_CHECKING:
    from stratal.train.table_prep import TablePrep

IMAGE_COLUMNS = ["status", "split", "label", "width", "height", "derived_width", "derived_height"]
TEXT_COLUMNS = ["status", "split", "label"]
TRAINS_ON: dict[str, str] = {
    "labelled_images": "split",
    BOXES_MASKS: "split",
    TABULAR: "split",
    LABELLED_TEXT: "tokenize",
    TEXT_CORPUS: "train_tokenizer",
}
"""The stage whose versions a network trains on, per type: texts need their tokens."""


@dataclass(frozen=True)
class VersionIo:
    version_id: str
    dataset_type: str
    info: TypeInfo
    input_shape: Shape | None
    output_size: int | None
    classes: tuple[str, ...]
    problem: str | None
    """Why this version cannot feed the builder, in words; ``None`` when it can."""


def image_shape(rows: Iterable[Mapping[str, Any]]) -> Shape:
    """The ``(3, H, W)`` input of a labelled-images split: every split row is one size."""
    sizes = {
        (int(r["derived_height"] or r["height"]), int(r["derived_width"] or r["width"]))
        for r in rows
        if r.get("status") == STATUS_ACCEPTED and r.get("split")
    }
    if len(sizes) != 1:
        raise StratalError(
            f"The images of this version come in {len(sizes)} sizes; training needs one.",
            suggested_action="Use a dataset whose images share one size; resizing for "
            "training is not built yet.",
        )
    height, width = sizes.pop()
    return Shape("image", (3, height, width))


def image_classes(rows: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """Class names in label order: sorted, as the train stage numbers them."""
    return tuple(
        sorted(
            {str(r["label"]) for r in rows if r.get("status") == STATUS_ACCEPTED and r.get("split")}
        )
    )


def version_io(engine: Engine, data_dir: Path, version_id: str) -> VersionIo:
    return _cached(engine, str(data_dir), version_id)


@lru_cache(maxsize=64)
def _cached(engine: Engine, data_dir: str, version_id: str) -> VersionIo:
    with Session(engine) as session:
        version = registry.get_version(session, version_id)
        dataset_type = version.dtype or "image_caption"
        info = TYPE_INFO.get(dataset_type)
        if info is None:
            raise StratalError(f"{version_id} has an unknown dataset type {dataset_type!r}.")

        def ends(problem: str) -> VersionIo:
            return VersionIo(version_id, dataset_type, info, None, None, (), problem)

        trains_on = TRAINS_ON.get(dataset_type)
        if trains_on is None:
            return ends(
                info.note if not info.trainable else f"{info.title} has no builder input yet."
            )
        if version.stage != trains_on:
            return ends(
                f"{version_id} is a {version.stage} version; {info.title.lower()} models train "
                f"on a {trains_on} version."
            )
        if dataset_type == TABULAR:
            _, manifest = registry.manifest_for(session, Path(data_dir), version_id)
            return _table_ends(version_id, dataset_type, info, manifest)
        if dataset_type == LABELLED_TEXT:
            _, manifest = registry.manifest_for(session, Path(data_dir), version_id)
            rows = list(
                registry.load_version(session, Path(data_dir), version_id, columns=TEXT_COLUMNS)
            )
            return _text_ends(version_id, dataset_type, info, manifest, rows)
        if dataset_type == TEXT_CORPUS:
            _, manifest = registry.manifest_for(session, Path(data_dir), version_id)
            return _corpus_tokenizer_ends(version_id, dataset_type, info, manifest)
        if dataset_type == BOXES_MASKS:
            _, manifest = registry.manifest_for(session, Path(data_dir), version_id)
            return _boxes_masks_ends(version_id, dataset_type, info, manifest)
        rows = list(
            registry.load_version(session, Path(data_dir), version_id, columns=IMAGE_COLUMNS)
        )
    try:
        shape = image_shape(rows)
    except StratalError as exc:
        return ends(exc.detail)
    classes = image_classes(rows)
    if len(classes) < 2:
        return ends(f"{version_id} has {len(classes)} class; a classifier needs two or more.")
    return VersionIo(version_id, dataset_type, info, shape, len(classes), classes, None)


def _table_ends(version_id: str, dataset_type: str, info: TypeInfo, manifest: Path) -> VersionIo:
    """A table's ends: the input block's width from the train split, and the classes or one
    output for regression (ADR-0017 rule 6, ADR-0019 rules 13 and 14)."""
    try:
        prep = table_shape(manifest)
    except StratalError as exc:
        return VersionIo(version_id, dataset_type, info, None, None, (), exc.detail)
    if prep.task == "classification" and len(prep.classes) < 2:
        return VersionIo(
            version_id,
            dataset_type,
            info,
            None,
            None,
            (),
            f"{version_id} has {len(prep.classes)} class; a classifier needs two or more.",
        )
    return VersionIo(
        version_id,
        dataset_type,
        info,
        Shape("vector", (prep.width,)),
        prep.outputs,
        prep.classes,
        None,
    )


def table_shape(manifest: Path) -> "TablePrep":
    """What ``fit(load_tabular(manifest))`` gives for the builder, without loading the
    table (NFR-2, E-025): the same column lists, the train split's categories and classes,
    streamed in one pass that keeps only the distinct values. The numeric statistics are
    left at identity values: the ends need widths, not scaling. Training still fits the
    real statistics; ``test_NFR_2_table_shape_equals_fit`` holds the two equal."""
    from stratal.ml.data import summarise_tabular
    from stratal.train.table_prep import (
        CategoricalColumn,
        EmbeddedColumn,
        NumericColumn,
        OrdinalColumn,
        TablePrep,
        default_embedding_dim,
    )

    summary = summarise_tabular(manifest)
    data = summary.columns

    def categories(name: str) -> tuple[str, ...]:
        return tuple(sorted({str(v) for v in summary.distinct[name]}))

    return TablePrep(
        tuple(NumericColumn(name, 0.0, 1.0, 0.0) for name in data.numeric),
        tuple(CategoricalColumn(name, categories(name)) for name in data.one_hot),
        "classification" if summary.task == "classification" else "regression",
        summary.classes,
        ordinal=tuple(
            OrdinalColumn(name, tuple(order), 0.0, 1.0, 0.0) for name, order in data.ordinal
        ),
        embedded=tuple(
            EmbeddedColumn(
                name, categories(name), default_embedding_dim(max(1, len(categories(name))))
            )
            for name in data.embedded
        ),
    )


def _text_ends(
    version_id: str,
    dataset_type: str,
    info: TypeInfo,
    manifest: Path,
    rows: list[Row],
) -> VersionIo:
    """A text's ends: L tokens from a vocabulary, both from the tokenize stage (ADR-0019
    rule 9), and its classes."""
    from stratal.data.tokenize import vocab_of

    vocab = vocab_of(manifest)
    if vocab is None:
        return VersionIo(
            version_id, dataset_type, info, None, None, (), f"{version_id} has no vocabulary."
        )
    classes = image_classes(rows)
    if len(classes) < 2:
        return VersionIo(
            version_id,
            dataset_type,
            info,
            None,
            None,
            (),
            f"{version_id} has {len(classes)} class; a classifier needs two or more.",
        )
    shape = Shape("tokens", (int(vocab["max_length"]),), vocab=int(vocab["size"]))
    return VersionIo(version_id, dataset_type, info, shape, len(classes), classes, None)


def _corpus_tokenizer_ends(
    version_id: str,
    dataset_type: str,
    info: TypeInfo,
    manifest: Path,
) -> VersionIo:
    """A ``text_corpus`` ``train_tokenizer`` version's locked ends (DATA-4.9, RUN-1.16)."""
    from stratal.data.tokenizer_stage import tokenizer_metadata

    meta = tokenizer_metadata(manifest)
    if meta is None:
        return VersionIo(
            version_id,
            dataset_type,
            info,
            None,
            None,
            (),
            f"{version_id} has no stratal.tokenizer metadata.",
        )
    vocab = int(meta["actual_vocab_size"])
    ctx = int(meta["max_length"])
    shape = Shape("tokens", (ctx,), vocab=vocab)
    return VersionIo(version_id, dataset_type, info, shape, vocab, (), None)


def _boxes_masks_ends(
    version_id: str,
    dataset_type: str,
    info: TypeInfo,
    manifest: Path,
) -> VersionIo:
    """A ``boxes_masks`` split version's locked ends (DATA-5.7, RUN-1.19, ADR-0033)."""
    classes = classes_of(manifest)
    if not classes:
        return VersionIo(
            version_id,
            dataset_type,
            info,
            None,
            None,
            (),
            f"{version_id} has no stratal.classes metadata.",
        )
    return VersionIo(
        version_id,
        dataset_type,
        info,
        Shape("image", (3, 512, 512)),
        len(classes),
        classes,
        None,
    )


def corpus_tokenizer_info(engine: Engine, data_dir: Path, version_id: str) -> dict[str, Any] | None:
    """Return ``stratal.tokenizer`` metadata for ``version_id``, or ``None``."""
    from stratal.data.tokenizer_stage import tokenizer_metadata

    try:
        with Session(engine) as session:
            _, manifest = registry.manifest_for(session, data_dir, version_id)
    except Exception:
        return None
    return tokenizer_metadata(manifest)


def graph_report(
    engine: Engine, data_dir: Path, graph: GraphSpec, version_id: str, optimizer: Optimizer
) -> SpecReport:
    """The builder's report on ``graph`` against this version's ends (ADR-0017 rule 4):
    problems, shapes, parameters and the memory estimate (rule 7)."""
    io = version_io(engine, data_dir, version_id)
    if io.input_shape is None or io.output_size is None:
        raise ValidationFailed(io.problem or f"{version_id} cannot feed the builder.")
    return validate_graph(
        graph,
        input_shape=io.input_shape,
        output_size=io.output_size,
        optimizer=optimizer,
        families=io.info.families,
    )


TRAIN_VRAM_FRACTION = 0.85
"""The share of the card a training process may allocate (the train stage's cap)."""
CONTEXT_MB = 256
"""What a CUDA context and the allocator's slack take beside a model."""
CARD_MB = 6141.0
"""The RTX 4050's memory, when no monitor sample says otherwise."""


IMAGE_CAPTION_DEFAULT_SIZE = 64
IMAGE_CAPTION_DEFAULT_MAX_LEN = 48
IMAGE_CAPTION_DEFAULT_VOCAB = 16_000
PARALLEL_TEXT_DEFAULT_MAX_LEN = 128
PARALLEL_TEXT_DEFAULT_VOCAB = 16_000


def marian_tokenizer_vocab(data_dir: Path, languages: tuple[str, str] | None) -> int | None:
    """Return pulled MarianMT vocab size for ``(source, target)`` if present locally."""
    import json

    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.status import models_dir
    from stratal.translate.pairs import DIRECTIONS

    if languages is None:
        return None
    found = DIRECTIONS.get(languages)
    if found is None:
        return None
    try:
        path = local_path(models_dir(data_dir), found.model)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return int(cfg.get("vocab_size", 61_950))
    except Exception:
        return None


def version_languages(engine: Engine, data_dir: Path, version_id: str) -> tuple[str, str] | None:
    """Return ``(source, target)`` language codes from a parallel-text manifest, or None."""
    from stratal.storage.manifest import read_metadata

    try:
        with Session(engine) as session:
            _, manifest = registry.manifest_for(session, data_dir, version_id)
        meta = read_metadata(manifest)
        raw = meta.get("stratal.languages")
        if isinstance(raw, str) and ">" in raw:
            src, tgt = raw.split(">", 1)
            return (src.strip(), tgt.strip())
    except Exception:
        return None
    return None


def _clip_tokenizer_vocab(data_dir: Path) -> int | None:
    """Return CLIP B/32 vocab size if already pulled locally; never downloads."""
    import json

    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.status import models_dir

    try:
        path = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return int(cfg.get("text_config", {}).get("vocab_size", 49408))
    except Exception:
        return None


def v2_input_shapes_for_version(
    engine: Engine, data_dir: Path, version_id: str, spec: GraphSpecV2
) -> dict[str, Shape]:
    """Derive named input shapes for a v2 spec from a dataset version (ADR-0029 rule 17)."""
    io = version_io(engine, data_dir, version_id)
    out: dict[str, Shape] = {}
    is_img_cap = io.dataset_type == "image_caption"
    is_parallel = io.dataset_type == "parallel_text"
    clip_vocab = _clip_tokenizer_vocab(data_dir) if is_img_cap else None
    marian_vocab = (
        marian_tokenizer_vocab(data_dir, version_languages(engine, data_dir, version_id))
        if is_parallel
        else None
    )
    for name, inp in spec.inputs.items():
        if inp.dims is not None:
            vocab = inp.vocab
            if inp.kind == "tokens" and vocab is None:
                vocab = (
                    (marian_vocab or PARALLEL_TEXT_DEFAULT_VOCAB)
                    if is_parallel
                    else (clip_vocab or IMAGE_CAPTION_DEFAULT_VOCAB)
                )
            out[name] = Shape(inp.kind, inp.dims, vocab=vocab)
        elif is_img_cap:
            if inp.kind == "image" or inp.source == "image":
                out[name] = Shape(
                    "image", (3, IMAGE_CAPTION_DEFAULT_SIZE, IMAGE_CAPTION_DEFAULT_SIZE)
                )
            elif inp.kind == "tokens" or inp.source == "caption":
                out[name] = Shape(
                    "tokens",
                    (IMAGE_CAPTION_DEFAULT_MAX_LEN,),
                    vocab=inp.vocab or clip_vocab or IMAGE_CAPTION_DEFAULT_VOCAB,
                )
        elif is_parallel:
            out[name] = Shape(
                "tokens",
                (PARALLEL_TEXT_DEFAULT_MAX_LEN,),
                vocab=inp.vocab or marian_vocab or PARALLEL_TEXT_DEFAULT_VOCAB,
            )
        elif io.input_shape is not None and (
            len(spec.inputs) == 1 or inp.kind == io.input_shape.kind
        ):
            out[name] = io.input_shape
    return out


def graph_report_v2(
    engine: Engine,
    data_dir: Path,
    graph: GraphSpecV2,
    version_id: str,
    optimizer: Optimizer,
    *,
    input_shapes: Mapping[str, Shape] | None = None,
) -> SpecReportV2:
    from stratal.pretrained import status as pretrained_status

    shapes = (
        dict(input_shapes)
        if input_shapes is not None
        else v2_input_shapes_for_version(engine, data_dir, version_id, graph)
    )
    pulled = [s.model.name for s in pretrained_status.states(data_dir) if s.pulled]
    return validate_graph_v2(graph, input_shapes=shapes, optimizer=optimizer, pulled_models=pulled)


def vram_problem(engine: Engine, data_dir: Path, config: Any, version_id: str) -> str | None:
    """Why a network's run would not fit on the GPU, or None (ADR-0017 rule 7, ADR-0018
    rule 2): the builder's estimate of one step at the run's batch size against the cap.
    A run on the CPU, or a reference model, is not estimated. ``config`` is a
    ``TrainConfig``."""
    from sqlalchemy import select

    from stratal.db.models import ResourceSample

    if config.device == "cpu" or config.model.graph is None:
        return None
    optimizer: Optimizer = (
        "adam" if config.optimizer == "adam" else "sgd_momentum" if config.momentum > 0 else "sgd"
    )
    if isinstance(config.model.graph, GraphSpecV2):
        report_v2 = graph_report_v2(engine, data_dir, config.model.graph, version_id, optimizer)
        if not report_v2.trainable and report_v2.train_problems:
            return report_v2.train_problems[0].message
        memory = report_v2.memory
        total_params = report_v2.trainable_parameters or 0
        report: SpecReport | None = None
    else:
        report = graph_report(engine, data_dir, config.model.graph, version_id, optimizer)
        memory = report.memory
        total_params = report.total_parameters or 0
    if memory is None:
        return None
    if config.freeze and report is not None:  # a fine-tune's frozen layers need no grad/opt state
        from stratal.train.finetune import frozen_parameters, trainable_memory

        frozen = frozen_parameters(report, config.freeze)
        memory = trainable_memory(memory, total_params, frozen)
    with Session(engine) as session:
        card = session.scalar(
            select(ResourceSample.vram_total_mb)
            .where(ResourceSample.vram_total_mb.is_not(None))
            .order_by(ResourceSample.ts.desc())
            .limit(1)
        )
    cap = float(card or CARD_MB) * TRAIN_VRAM_FRACTION
    batch = int(config.batch_size)
    need = (memory.total_bytes + memory.activation_bytes_per_sample * batch) / 2**20 + CONTEXT_MB
    if need <= cap:
        return None
    return f"one step at batch {batch} needs about {need:,.0f} MB; the GPU allows {cap:,.0f} MB"


def check_train_graph(
    engine: Engine, data_dir: Path, graph: AnyGraphSpec, version_id: str, optimizer: Optimizer
) -> None:
    """Refuse a training request whose graph has problems (ADR-0017 rule 4, BUILD-2.4.AC1),
    each as a field error under ``config.model.graph``."""
    if isinstance(graph, GraphSpecV2):
        report_v2 = graph_report_v2(engine, data_dir, graph, version_id, optimizer)
        if report_v2.valid and report_v2.trainable:
            return
        all_probs = [*report_v2.problems, *report_v2.train_problems]
        raise ValidationFailed(
            "The model spec has problems: " + "; ".join(p.message for p in all_probs),
            suggested_action="Fix them on SCR-08 (POST /model-specs/validate lists them).",
            errors=[
                FieldProblem(
                    loc=[
                        "config",
                        "model",
                        "graph",
                        *([p.node_id] if p.node_id else []),
                        *([p.field] if p.field else []),
                    ],
                    msg=p.message,
                    code=p.code,
                )
                for p in all_probs
            ],
        )
    report = graph_report(engine, data_dir, graph, version_id, optimizer)
    if report.valid:
        return
    raise ValidationFailed(
        "The model spec has problems: " + "; ".join(p.message for p in report.problems),
        suggested_action="Fix them on SCR-08 (POST /model-specs/validate lists them).",
        errors=[
            FieldProblem(
                loc=["config", "model", "graph", *([p.node_id] if p.node_id else [])],
                msg=p.message,
                code=p.code,
            )
            for p in report.problems
        ],
    )
