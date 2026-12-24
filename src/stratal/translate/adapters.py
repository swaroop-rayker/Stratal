"""Translation adapters: which can be served for a direction, and the one a request names
(TRANS-1.2, REG-1.3; ADR-0028 rules 6 and 21; ADR-0015 Addendum B rule 5).

An adapter version records its run's settings, so its base, revision and direction are known
without opening its files. *Fast* serves one only on the exact base and direction it was
trained for; *Better* (NLLB) has none (Addendum A7).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.core.errors import FieldProblem, ValidationFailed
from stratal.db.models import ModelLineage, ModelVersion
from stratal.pretrained.catalog import get_model
from stratal.translate.pairs import DIRECTIONS


@dataclass(frozen=True)
class TranslationAdapter:
    version_id: str
    folder: Path
    lineage: str | None
    source_lang: str
    target_lang: str
    base: str
    val_loss: float | None
    trained_at: str | None
    weights_bytes: int | None = None


def _run(version: ModelVersion) -> dict[str, Any]:
    return dict(version.config or {})


def _wanted(source: str, target: str) -> str | None:
    way = DIRECTIONS.get((source, target))
    if way is None:
        return None
    base = get_model(way.model)
    return f"{base.name}@{base.revision}"


def check_adapter(
    session: Session, data_dir: Path, version_id: str, source: str, target: str
) -> TranslationAdapter:
    """The adapter a request names, on *Fast*'s base for ``source`` → ``target``, trained,
    its weights present; ``validation_error`` naming the field otherwise."""
    version = session.get(ModelVersion, version_id)
    wanted = _wanted(source, target)
    problem: str | None = None
    run = _run(version) if version is not None else {}
    if version is None:
        problem = f"There is no model version {version_id}."
    elif version.weights_kind != "adapter":
        problem = f"{version_id} is not an adapter (its weights are {version.weights_kind})."
    elif wanted is None or version.base_model != wanted:
        problem = f"{version_id} was trained on {version.base_model}; this direction uses {wanted}."
    elif (run.get("source_lang"), run.get("target_lang")) != (source, target):
        problem = (
            f"{version_id} translates {run.get('source_lang')} → {run.get('target_lang')}, "
            f"not {source} → {target}."
        )
    elif version.state != "trained" or version.weights_status != "present":
        problem = (
            f"{version_id} has no trained weights ({version.state}, {version.weights_status})."
        )
    if problem is not None or version is None:
        raise ValidationFailed(
            problem or f"There is no model version {version_id}.",
            suggested_action="Choose an adapter from the Adapter menu, or none.",
            errors=[
                FieldProblem(loc=["adapter_version_id"], msg="not a usable adapter", code="invalid")
            ],
        )
    lineage = session.get(ModelLineage, version.lineage_id)
    return TranslationAdapter(
        version_id=version_id,
        folder=data_dir / str(version.weights_path),
        lineage=lineage.name if lineage else None,
        source_lang=source,
        target_lang=target,
        base=str(version.base_model),
        val_loss=_number((version.metrics or {}).get("val_loss")),
        trained_at=version.trained_at.isoformat() if version.trained_at else None,
        weights_bytes=version.weights_bytes,
    )


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def adapters_for(
    session: Session, data_dir: Path, source: str, target: str
) -> list[TranslationAdapter]:
    """Every trained adapter with its weights for this direction, newest first (the menu)."""
    wanted = _wanted(source, target)
    if wanted is None:
        return []
    rows = session.scalars(
        select(ModelVersion)
        .where(
            ModelVersion.weights_kind == "adapter",
            ModelVersion.base_model == wanted,
            ModelVersion.state == "trained",
            ModelVersion.weights_status == "present",
        )
        .order_by(ModelVersion.trained_at.desc())
    )
    found: list[TranslationAdapter] = []
    for version in rows:
        run = _run(version)
        if (run.get("source_lang"), run.get("target_lang")) != (source, target):
            continue
        lineage = session.get(ModelLineage, version.lineage_id)
        found.append(
            TranslationAdapter(
                version_id=version.id,
                folder=data_dir / str(version.weights_path),
                lineage=lineage.name if lineage else None,
                source_lang=source,
                target_lang=target,
                base=wanted,
                val_loss=_number((version.metrics or {}).get("val_loss")),
                trained_at=version.trained_at.isoformat() if version.trained_at else None,
                weights_bytes=version.weights_bytes,
            )
        )
    return found
