"""``GET /fine-tune/bases``: the models a fine-tune can start from, and what each allows
(ADR-0028 Addendum C, rules C2 and C4; SCREENS v11, SCR-09's step 1).

For each base on the allow-list that some fine-tune adapts: its family, the data it learns
from, each method (LoRA, QLoRA) allowed or refused with its reason in words, and the adapter
lineages trained on it here with their versions, newest first (RUN-1.10.AC4's starting
points). The rules live here, not in the page.
"""

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import select

from stratal.api.jobs import Db
from stratal.core.settings import get_settings
from stratal.db.models import ModelLineage, ModelVersion
from stratal.pretrained.catalog import PretrainedModel, all_models
from stratal.pretrained.families import family_for_model_type
from stratal.pretrained.status import models_dir, state_of
from stratal.train.adapter_parent import SHAPES
from stratal.train.config import QLORA_CONTEXT_MB, QLORA_MB_PER_TOKEN
from stratal.translate.pairs import DIRECTIONS, NLLB, NLLB_CODES

router = APIRouter()

Method = Literal["lora", "qlora", "full", "continue"]
NETWORKS = {"graph", "mlp", "small_cnn"}
"""The lineage spec names of builder networks, which RUN-1.10 continues (Addendum D7)."""
PULL = "docker compose run --rm dev python -m stratal.cli models pull"
CAP_GB = 5.1
"""NFR-1's cap as SCR-09 shows it (0.85 of the 6 GB card)."""


class MethodView(BaseModel):
    method: Method
    allowed: bool
    shape: Literal["seq2seq", "lora", "qlora", "scratch", "network", "adapter"] | None
    """The request field ``POST /jobs`` takes for it (C1); ``None`` when refused."""
    reason: str | None


class AdapterView(BaseModel):
    version_id: str
    created_at: str
    dataset_version_id: str | None
    rank: int | None
    epochs: int | None
    metric: str | None
    """``val_loss`` or ``held_out_loss``."""
    value: float | None
    parent_version_id: str | None


class LineageView(BaseModel):
    lineage_id: str
    name: str
    method: Method
    versions: list[AdapterView]


class BaseView(BaseModel):
    name: str
    display: str
    family: Literal[
        "marian", "qwen", "sd", "nllb", "network", "scratch", "encoder", "vision", "seq2seq"
    ]
    group: Literal["translation", "language", "images", "encoders", "vision", "trained"]
    pulled: bool
    pull_command: str
    weights_bytes: int
    data: str
    """The dataset type it learns from."""
    directions: list[list[str]]
    """A translator's language pairs, ``[source, target]``; empty for the others."""
    languages: list[str] = []
    """NLLB's languages, any pair of which it learns from (Addendum D2); empty otherwise."""
    note: str | None = None
    """What to know before choosing it, shown in step 1 (Addendum D6)."""
    task: str | None = None
    """A model trained here: its task (classification, regression, translation)."""
    role: str | None = None
    source_kind: str = "catalog"
    model_type: str | None = None
    default_targets: list[str] = []
    modules_to_save: list[str] = []
    methods: list[MethodView]
    lineages: list[LineageView]


class BasesView(BaseModel):
    items: list[BaseView]


def _family(model: PretrainedModel) -> str | None:
    if model.name == NLLB:
        return "nllb"
    if model.role == "translator":
        return "marian"
    if model.role == "llm_base":
        return "qwen"
    if model.role == "image_gen":
        return "sd"
    if model.role == "encoder_base":
        return "encoder"
    if model.role == "vision_base":
        return "vision"
    if model.role == "seq2seq_base":
        return "seq2seq"
    return None


def _lora_on_qwen_gb(model: PretrainedModel) -> float:
    """C4: an unquantised LoRA on Qwen at QLoRA's defaults (512 tokens a step): the bf16
    weights, the activations S-12 measured, the context."""
    return round(
        (model.weights_bytes / 2**20 + QLORA_MB_PER_TOKEN * 512 + QLORA_CONTEXT_MB) / 1024, 1
    )


def _methods(model: PretrainedModel, family: str, pulled: bool) -> list[MethodView]:
    def refused(method: Method, reason: str) -> MethodView:
        return MethodView(method=method, allowed=False, shape=None, reason=reason)

    def allowed(
        method: Method, shape: Literal["seq2seq", "lora", "qlora", "adapter"]
    ) -> MethodView:
        if not pulled:
            return refused(method, f"Download {model.display} first.")
        return MethodView(method=method, allowed=True, shape=shape, reason=None)

    if family in ("encoder", "vision", "seq2seq"):
        return [
            allowed("lora", "adapter"),
            refused(
                "qlora",
                "Base fits comfortably in bf16 LoRA on this 6 GB card; 4-bit QLoRA is unnecessary.",
            ),
        ]

    if family == "nllb":  # Addendum D1, D4
        return [
            allowed("lora", "seq2seq"),
            refused(
                "qlora",
                "S-17b: 4-bit saves 0.5 GB on the base but not at the peak, the output layer, "
                "and is 2.5 times slower.",
            ),
        ]
    if family == "marian":
        return [
            allowed("lora", "seq2seq"),
            refused(
                "qlora",
                "The base is 0.3 GB in fp32, so 4-bit saves almost nothing, and 4-bit layers "
                "are untested on MarianMT here.",
            ),
        ]
    if family == "qwen":
        gb = _lora_on_qwen_gb(model)
        return [
            refused(
                "lora",
                f"About {gb} GB at the defaults: the 16-bit weights alone are "
                f"{model.weights_bytes / 2**30:.1f} GB. Over the {CAP_GB} GB cap.",
            ),
            allowed("qlora", "qlora"),
        ]
    return [
        allowed("lora", "lora"),
        refused("qlora", "Not offered: the UNet is fp16 and already fits the card."),
    ]


NLLB_NOTE = (
    "On IITB, LoRA lowered NLLB's BLEU from 23.46 to 22.55 (S-17b). It may still help on "
    "other data; the report after the run will show."
)
METRICS = ("held_out_loss", "val_loss", "val_accuracy", "val_rmse")


def _versions(session: Db, lineage_id: str, kind: str) -> list[AdapterView]:
    rows = session.scalars(
        select(ModelVersion)
        .where(
            ModelVersion.lineage_id == lineage_id,
            ModelVersion.weights_kind == kind,
            ModelVersion.state == "trained",
            ModelVersion.weights_deleted_at.is_(None),
        )
        .order_by(ModelVersion.created_at.desc())
    ).all()
    found: list[AdapterView] = []
    for row in rows:
        config: dict[str, Any] = dict(row.config or {})
        metrics: dict[str, Any] = dict(row.metrics or {})
        metric = next((m for m in METRICS if isinstance(metrics.get(m), int | float)), None)
        value = metrics.get(metric) if metric else None
        found.append(
            AdapterView(
                version_id=row.id,
                created_at=row.created_at.isoformat(),
                dataset_version_id=row.dataset_version_id,
                rank=int(config["rank"]) if isinstance(config.get("rank"), int) else None,
                epochs=int(config["epochs"]) if isinstance(config.get("epochs"), int) else None,
                metric=metric,
                value=float(value) if isinstance(value, int | float) else None,
                parent_version_id=row.parent_version_id,
            )
        )
    return found


def _trained(session: Db) -> list[BaseView]:
    """Addendum D7: the models trained here from their own weights that a stage continues:
    builder networks (RUN-1.10, on the network page) and the seq2seq model from scratch."""
    items: list[BaseView] = []
    for lineage in session.scalars(select(ModelLineage).order_by(ModelLineage.created_at)).all():
        spec: dict[str, Any] = dict(lineage.model_spec or {})
        name = str(spec.get("name", ""))
        if name in NETWORKS:
            family, method, shape = "network", "full", "network"
        elif name == "seq2seq-scratch":
            family, method, shape = "scratch", "continue", "scratch"
        else:
            continue
        versions = _versions(session, lineage.id, "full")
        if not versions:
            continue
        direction = str(spec.get("direction", ""))
        pair = direction.split(">") if ">" in direction else []
        items.append(
            BaseView(
                name=lineage.id,
                display=lineage.name,
                family=family,  # type: ignore[arg-type]
                group="trained",
                pulled=True,
                pull_command="",
                weights_bytes=0,
                data="parallel_text" if family == "scratch" else "",
                directions=[pair] if pair else [],
                methods=[
                    MethodView(method=method, allowed=True, shape=shape, reason=None)  # type: ignore[arg-type]
                ],
                lineages=[
                    LineageView(
                        lineage_id=lineage.id,
                        name=lineage.name,
                        method=method,  # type: ignore[arg-type]
                        versions=versions,
                    )
                ],
                task=lineage.task,
            )
        )
    return items


def _lineages(session: Db, model: PretrainedModel) -> list[LineageView]:
    found: list[LineageView] = []
    lineages = session.scalars(select(ModelLineage).order_by(ModelLineage.created_at)).all()
    for lineage in lineages:
        spec: dict[str, Any] = dict(lineage.model_spec or {})
        shape = SHAPES.get(str(spec.get("name", "")))
        if shape is None or spec.get("base") != model.name:
            continue
        if spec.get("revision") != model.revision:
            continue
        rows = session.scalars(
            select(ModelVersion)
            .where(
                ModelVersion.lineage_id == lineage.id,
                ModelVersion.weights_kind == "adapter",
                ModelVersion.state == "trained",
                ModelVersion.weights_deleted_at.is_(None),
            )
            .order_by(ModelVersion.created_at.desc())
        ).all()
        versions: list[AdapterView] = []
        for row in rows:
            config: dict[str, Any] = dict(row.config or {})
            metrics: dict[str, Any] = dict(row.metrics or {})
            metric = "held_out_loss" if "held_out_loss" in metrics else "val_loss"
            value = metrics.get(metric)
            versions.append(
                AdapterView(
                    version_id=row.id,
                    created_at=row.created_at.isoformat(),
                    dataset_version_id=row.dataset_version_id,
                    rank=int(config["rank"]) if "rank" in config else None,
                    epochs=int(config["epochs"]) if "epochs" in config else None,
                    metric=metric if value is not None else None,
                    value=float(value) if isinstance(value, int | float) else None,
                    parent_version_id=row.parent_version_id,
                )
            )
        if versions:
            found.append(
                LineageView(
                    lineage_id=lineage.id,
                    name=lineage.name,
                    method="qlora" if shape == "qlora" else "lora",
                    versions=versions,
                )
            )
    return found


@router.get("/fine-tune/bases", tags=["models"], response_model=BasesView)
def fine_tune_bases(session: Db) -> BasesView:
    """Every base a fine-tune adapts (built-in allow-list + approved external models),
    pulled or not, with its methods and its adapters (ADR-0028 C2, RUN-1.12, REG-1.6)."""
    data_dir = get_settings().data_dir
    mdir = models_dir(data_dir)
    items: list[BaseView] = []
    for model in all_models(mdir).values():
        family = _family(model)
        if family is None:
            continue
        pulled = state_of(data_dir, model).pulled
        directions = [[d.source, d.target] for d in DIRECTIONS.values() if d.model == model.name]
        languages = sorted(NLLB_CODES) if family == "nllb" else []
        group: Literal["translation", "language", "images", "encoders", "vision"] = (
            "translation"
            if family in ("marian", "nllb", "seq2seq")
            else "language"
            if family == "qwen"
            else "encoders"
            if family == "encoder"
            else "vision"
            if family == "vision"
            else "images"
        )
        data = {
            "marian": "parallel_text",
            "nllb": "parallel_text",
            "seq2seq": "parallel_text",
            "qwen": "instruction_pairs",
            "encoder": "labelled_text",
            "vision": "labelled_images",
        }
        fam_info = family_for_model_type(model.family)
        items.append(
            BaseView(
                name=model.name,
                display=model.display,
                family=family,  # type: ignore[arg-type]
                group=group,
                pulled=pulled,
                pull_command=f"{PULL} {model.name}",
                weights_bytes=model.weights_bytes,
                data=data.get(family, "image_caption"),
                directions=directions,
                methods=_methods(model, family, pulled),
                lineages=_lineages(session, model),
                languages=languages,
                note=NLLB_NOTE if family == "nllb" else None,
                role=model.role,
                source_kind=model.source_kind,
                model_type=model.family or None,
                default_targets=list(fam_info.default_targets) if fam_info else [],
                modules_to_save=list(fam_info.modules_to_save) if fam_info else [],
            )
        )
    order = {"translation": 0, "language": 1, "encoders": 2, "vision": 3, "images": 4, "trained": 5}
    items.sort(key=lambda b: (order[b.group], b.name))
    return BasesView(items=[*items, *_trained(session)])
