"""Shared rules of the fine-tune flow (ADR-0028 Addendum C, rules C1 to C9; RUN-1.10.AC4).

A fine-tune may continue an adapter trained here (``init_from``) instead of starting from
the downloaded base (C3). This module finds that adapter, checks it can be continued by the
request, and fills the settings locked to it; each family's job creation calls it, and each
stage loads the adapter's weights before training.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy.orm import Session

from stratal.db.models import ModelLineage, ModelVersion

SHAPES: dict[str, str] = {
    "seq2seq-lora": "seq2seq",
    "lora": "lora",
    "qlora": "qlora",
    "seq2seq-scratch": "scratch",
    "adapter": "adapter",
}
"""A lineage's ``model_spec`` name → the request shape that trains its adapters (C1)."""
SHAPE_NAMES: dict[str, str] = {
    "seq2seq": "translation LoRA",
    "lora": "image LoRA",
    "qlora": "QLoRA",
    "scratch": "seq2seq model from scratch",
    "adapter": "pretrained adapter",
}
LOCKED: dict[str, tuple[str, ...]] = {
    "seq2seq": ("rank", "alpha", "target_modules"),
    "lora": ("rank", "alpha", "target_modules"),
    "qlora": ("rank", "alpha", "target_modules", "quant_type", "double_quant", "compute_dtype"),
    "scratch": ("layers", "width", "heads"),
    "adapter": ("rank", "alpha", "target_modules"),
}
"""C3, ADR-0014 Q4: the settings a continued adapter keeps; its weights need them."""


@dataclass(frozen=True)
class Problem:
    field: str
    """The request field the problem is at: ``init_from`` or a locked setting."""
    message: str
    code: str


@dataclass(frozen=True)
class Parent:
    version_id: str
    lineage_id: str
    base_model: str
    config: dict[str, Any]
    weights_path: str
    """Relative to the data folder."""
    dataset_version_id: str | None
    val_loss: float | None


class ParentRefused(Exception):
    def __init__(self, problem: Problem) -> None:
        super().__init__(problem.message)
        self.problem = problem


def find_parent(
    session: Session,
    version_id: str,
    *,
    shape: str,
    base_model: str,
    direction: tuple[str, str] | None = None,
) -> Parent:
    """The adapter to continue, or :class:`ParentRefused` naming why not (C3): it must be
    an adapter trained here, of the same request shape, on the same base and revision,
    with its weights kept; a translation adapter also in the same direction. A model from
    scratch (shape ``scratch``, Addendum D7) is a full version, its tokenizer the base."""

    def refuse(message: str, code: str = "invalid") -> ParentRefused:
        return ParentRefused(Problem("init_from", message, code))

    version = session.get(ModelVersion, version_id)
    if version is None:
        raise refuse(f"{version_id} is not a model version.", "not_found")
    lineage = session.get(ModelLineage, version.lineage_id)
    spec = lineage.model_spec if lineage is not None else {}
    found = SHAPES.get(str(spec.get("name", "")))
    full = shape == "scratch"
    if found is None or version.weights_kind != ("full" if full else "adapter"):
        what = "a seq2seq model from scratch" if full else "an adapter trained here"
        raise refuse(f"{version_id} is not {what}; only those continue here.")
    if found != shape:
        raise refuse(
            f"{version_id} is a {SHAPE_NAMES[found]} adapter; it continues only as a "
            f"{SHAPE_NAMES[found]}, not a {SHAPE_NAMES[shape]}."
        )
    if full:
        tokenizer = f"{spec.get('tokenizer')}@{spec.get('revision')}"
        if tokenizer != base_model:
            raise refuse(f"{version_id} uses {tokenizer}'s tokenizer, not {base_model}'s.")
    elif version.base_model != base_model:
        raise refuse(f"{version_id} was trained on {version.base_model}, not {base_model}.")
    if version.state != "trained" or version.weights_deleted_at is not None:
        raise refuse(f"{version_id} has no weights to continue: it is {version.state}.")
    if not version.weights_path:
        raise refuse(f"{version_id} has no weights to continue.")
    config = dict(version.config or {})
    if direction is not None:
        had = (str(config.get("source_lang")), str(config.get("target_lang")))
        if had != direction:
            raise refuse(
                f"{version_id} translates {had[0]}→{had[1]}, not {direction[0]}→{direction[1]}."
            )
    metrics = version.metrics or {}
    val = metrics.get("val_loss")
    return Parent(
        version_id=version.id,
        lineage_id=version.lineage_id,
        base_model=base_model,
        config=config,
        weights_path=version.weights_path,
        dataset_version_id=version.dataset_version_id,
        val_loss=float(val) if isinstance(val, int | float) else None,
    )


def lock(
    shape: str,
    request: Mapping[str, Any],
    set_fields: Iterable[str],
    parent: Parent,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """The request with the settings locked to the parent filled in (C3). A locked setting
    the request set to another value is refused; one it left out takes the parent's, or
    the default when the parent predates the field (its behaviour was the default then)."""
    resolved = dict(request)
    chosen = set(set_fields)
    for key in LOCKED[shape]:
        value = parent.config.get(key, defaults.get(key))
        if key in chosen and _same(request.get(key)) != _same(value):
            raise ParentRefused(
                Problem(
                    key,
                    f"{key} is {value!r}, as {parent.version_id} was trained; a continued "
                    "adapter keeps it.",
                    "locked",
                )
            )
        resolved[key] = value
    return resolved


def _same(value: Any) -> Any:
    if isinstance(value, list):
        return sorted(str(v) for v in cast(list[Any], value))
    return value
