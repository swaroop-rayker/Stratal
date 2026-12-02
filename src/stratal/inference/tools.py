"""What the suite assistant can look up (LLM-4.1; ADR-0025 rules 10 to 12).

Six fixed, read-only queries over the records: datasets, versions, models by metric, a run, a
config, studies. The model chooses a tool and its arguments; it never writes SQL. Each call is
one ``READ ONLY`` transaction with a short timeout, so nothing here can change anything, and
its result is bounded in rows and in size.

A name that does not settle a dataset gives the candidates instead of a guess (rule 12).
"""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from stratal.db.models import (
    Dataset,
    DatasetVersion,
    Job,
    JobStage,
    ModelLineage,
    ModelVersion,
    Study,
    StudyTrial,
)

Json = dict[str, Any]
MAX_ROWS = 20
MAX_CHARS = 6_000
"""About 1,500 tokens: what one result may take of the LLM's 4,096."""
TIMEOUT = "2s"

METRIC_NAMES = {
    "f1": "macro_f1",
    "f1 score": "macro_f1",
    "f1-score": "macro_f1",
    "macro f1": "macro_f1",
    "acc": "accuracy",
    "mean squared error": "mse",
    "mean absolute error": "mae",
    "r squared": "r2",
    "r^2": "r2",
}
LOWER_IS_BETTER = frozenset(
    {"loss", "log_loss", "mse", "rmse", "mae", "davies_bouldin", "perplexity"}
)
SPLITS = ("test", "val", "train")
LINK_ONLY = frozenset({"lineage"})
"""Columns the page needs to link a row, which the model is not shown."""


@dataclass(frozen=True)
class ToolResult:
    """What a look-up found: rows, or a note saying why there are none."""

    rows: list[Json]
    note: str | None = None
    found: int | None = None
    """How many there were before the row limit."""
    ask: str | None = None
    """What to ask the user instead of answering: the name did not settle a dataset (rule 12)."""

    @property
    def count(self) -> int:
        return len(self.rows) if self.found is None else self.found

    @property
    def columns(self) -> list[str]:
        """The rows' keys in the order the look-up gave them: JSONB does not keep it."""
        return list(dict.fromkeys(key for row in self.rows for key in row))

    def for_model(self) -> str:
        """The result as the model reads it: whole rows, as many as fit."""
        rows = [{k: v for k, v in row.items() if k not in LINK_ONLY} for row in self.rows]
        while True:
            body: Json = {"count": self.count, "rows": rows}
            if self.note:
                body["note"] = self.note
            if len(rows) < self.count:
                body["more_not_shown"] = True
            out = json.dumps(body, default=str, ensure_ascii=False)
            if len(out) <= MAX_CHARS or not rows:
                return out[:MAX_CHARS]
            rows.pop()


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, str]
    """Argument → what it is. Every argument is a string, and optional unless required."""
    required: tuple[str, ...] = ()

    def definition(self) -> Json:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        name: {"type": "string", "description": what}
                        for name, what in self.parameters.items()
                    },
                    "required": list(self.required),
                },
            },
        }


_DATASET = "the dataset's name, for example cifar10"
TOOLS = (
    Tool("list_datasets", "Every dataset, with its type and how many versions it has.", {}),
    Tool(
        "list_versions",
        "A dataset's versions with their rows, newest first; split versions are numbered v1, v2…",
        {"dataset": _DATASET},
        ("dataset",),
    ),
    Tool(
        "best_model",
        "The models trained on a dataset ranked by a metric, the best first. Use it for any "
        "question about the best or highest or lowest score.",
        {
            "dataset": _DATASET,
            "version": "a split version, as v3 or ds_…; leave out for all of them",
            "metric": "f1, accuracy, loss, mse, r2, … (f1 when left out)",
        },
    ),
    Tool(
        "get_run",
        "One job: what it is, its state, stages, duration, peak memory and error.",
        {"job": "the job's ID, for example job_0140"},
        ("job",),
    ),
    Tool(
        "get_config",
        "The settings a run or a model version used: learning rate, batch size, epochs, seed…",
        {"id": "a job's ID (job_…) or a model version's (mv_…)"},
        ("id",),
    ),
    Tool(
        "list_studies",
        "Hyperparameter studies, newest first, with their best trial.",
        {"dataset": _DATASET + "; leave out for all"},
    ),
)
NAMES = tuple(t.name for t in TOOLS)


def definitions() -> list[Json]:
    """The tools as Ollama takes them."""
    return [t.definition() for t in TOOLS]


def metric_key(name: str) -> str:
    """Map "F1" to ``macro_f1``; a split in front stays: "val accuracy" → ``val_accuracy``."""
    wanted = re.sub(r"[\s_-]+", " ", name.strip().lower())
    for split in SPLITS:
        if wanted.startswith(f"{split} "):
            return f"{split}_{metric_key(wanted[len(split) + 1 :])}"
    return METRIC_NAMES.get(wanted, wanted).replace(" ", "_").replace("-", "_")


def _plain(metric: str) -> str:
    for split in SPLITS:
        if metric.startswith(f"{split}_"):
            return metric[len(split) + 1 :]
    return metric


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


@dataclass
class _Named:
    """A dataset settled by name, or the note and candidates instead."""

    dataset: Dataset | None = None
    refusal: ToolResult | None = None
    candidates: list[str] = field(default_factory=lambda: list[str]())


class SuiteTools:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._calls: dict[str, Callable[[Session, Json], ToolResult]] = {
            "list_datasets": self._list_datasets,
            "list_versions": self._list_versions,
            "best_model": self._best_model,
            "get_run": self._get_run,
            "get_config": self._get_config,
            "list_studies": self._list_studies,
        }

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """One look-up. Never raises for what the model asked wrongly: it gets a note."""
        run = self._calls.get(name)
        if run is None:
            return ToolResult([], f"There is no tool {name!r}; use one of {', '.join(NAMES)}.")
        given = {k: str(v).strip() for k, v in arguments.items() if v not in (None, "")}
        with Session(self._engine) as session, session.begin():
            session.execute(text("SET TRANSACTION READ ONLY"))
            session.execute(text(f"SET LOCAL statement_timeout = '{TIMEOUT}'"))
            return run(session, given)

    # ------------------------------------------------------------------ names
    def _dataset(self, session: Session, name: str | None, *, versions: int = 0) -> _Named:
        """The dataset ``name`` names, or the datasets it could be (those with at least
        ``versions`` split versions, when a version number was given)."""
        datasets = list(session.scalars(select(Dataset).order_by(Dataset.slug)))
        if name:
            wanted = re.sub(r"[\s_]+", "-", name.lower())
            exact = [d for d in datasets if d.slug == wanted]
            near = exact or [d for d in datasets if wanted in d.slug]
            if len(near) == 1:
                return _Named(near[0])
            if near:
                names = [d.slug for d in near]
                return _Named(refusal=self._which(f"{name!r} could be", names), candidates=names)
            names = [d.slug for d in datasets][:MAX_ROWS]
            return _Named(
                refusal=self._which(f"there is no dataset {name!r}; there are", names),
                candidates=names,
            )
        if versions:
            numbered = [d for d in datasets if len(self._splits(session, d)) >= versions]
            names = [d.slug for d in numbered]
            return _Named(
                refusal=self._which(f"no dataset was named; with a v{versions} there are", names),
                candidates=names,
            )
        return _Named()

    @staticmethod
    def _which(what: str, names: list[str]) -> ToolResult:
        listed = ", ".join(names[:MAX_ROWS]) or "none"
        return ToolResult(
            [{"dataset": n} for n in names[:MAX_ROWS]],
            f"Not looked up: {what} {listed}. Ask the user which one.",
            found=len(names),
            ask=f"Which dataset? {what[0].upper()}{what[1:]} {listed}.",
        )

    @staticmethod
    def _splits(session: Session, dataset: Dataset) -> list[DatasetVersion]:
        """The dataset's split versions, oldest first: v1, v2, … (SPEC OC-16)."""
        return list(
            session.scalars(
                select(DatasetVersion)
                .where(DatasetVersion.dataset_id == dataset.id, DatasetVersion.stage == "split")
                .order_by(DatasetVersion.created_at, DatasetVersion.version_id)
            )
        )

    # ------------------------------------------------------------------ the six tools
    def _list_datasets(self, session: Session, given: Json) -> ToolResult:
        rows: list[Json] = []
        datasets = list(session.scalars(select(Dataset).order_by(Dataset.slug)))
        for dataset in datasets[:MAX_ROWS]:
            versions = list(
                session.scalars(
                    select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id)
                )
            )
            splits = sum(v.stage == "split" for v in versions)
            rows.append(
                {
                    "dataset": dataset.slug,
                    "type": dataset.modality,
                    "versions": len(versions),
                    "split_versions": splits,
                }
            )
        return ToolResult(rows, found=len(datasets))

    def _list_versions(self, session: Session, given: Json) -> ToolResult:
        named = self._dataset(session, given.get("dataset"))
        if named.dataset is None:
            return named.refusal or ToolResult([], "Name the dataset.")
        numbers = {
            v.version_id: f"v{n}" for n, v in enumerate(self._splits(session, named.dataset), 1)
        }
        versions = list(
            session.scalars(
                select(DatasetVersion)
                .where(DatasetVersion.dataset_id == named.dataset.id)
                .order_by(DatasetVersion.created_at.desc(), DatasetVersion.version_id)
            )
        )
        rows: list[Json] = [
            {
                "version": v.version_id,
                "number": numbers.get(v.version_id),
                "stage": v.stage,
                "rows": v.row_count,
                "accepted": (v.counts or {}).get("accepted"),
                "created": v.created_at.date().isoformat(),
            }
            for v in versions[:MAX_ROWS]
        ]
        return ToolResult(rows, found=len(versions))

    def _best_model(self, session: Session, given: Json) -> ToolResult:
        asked = given.get("version", "")
        if not asked and re.fullmatch(r"v\d{1,4}|ds_[0-9a-f]+", given.get("dataset", "").lower()):
            asked = given.pop("dataset")  # the model put the version where the dataset goes
        number = re.fullmatch(r"(?:v|version\s*)?(\d{1,4})", asked.lower())
        wanted = int(number.group(1)) if number else 0
        metric = metric_key(given.get("metric", "f1"))
        version: DatasetVersion | None = None
        dataset: Dataset | None = None
        if asked.startswith("ds_"):
            version = session.get(DatasetVersion, asked)
            if version is None:
                return ToolResult([], f"There is no version {asked}.")
        else:
            named = self._dataset(session, given.get("dataset"), versions=wanted)
            if named.dataset is None and (named.refusal is not None):
                return named.refusal
            dataset = named.dataset
            if dataset is not None and wanted:
                splits = self._splits(session, dataset)
                if not 1 <= wanted <= len(splits):
                    return ToolResult(
                        [], f"{dataset.slug} has {len(splits)} split versions, so no v{wanted}."
                    )
                version = splits[wanted - 1]
        query = (
            select(ModelVersion, ModelLineage.name, Dataset.slug)
            .join(ModelLineage, ModelLineage.id == ModelVersion.lineage_id)
            .join(DatasetVersion, DatasetVersion.version_id == ModelVersion.dataset_version_id)
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .where(ModelVersion.state == "trained", ModelVersion.metrics.is_not(None))
        )
        if version is not None:
            # A text is trained on the tokenized version made from its split (ADR-0019).
            tokenized = session.scalars(
                select(DatasetVersion.version_id).where(
                    DatasetVersion.parent_version_id == version.version_id,
                    DatasetVersion.stage == "tokenize",
                )
            )
            on = [version.version_id, *tokenized]
            query = query.where(ModelVersion.dataset_version_id.in_(on))
        elif dataset is not None:
            query = query.where(DatasetVersion.dataset_id == dataset.id)
        keys = [metric] if _plain(metric) != metric else [f"{s}_{metric}" for s in SPLITS[:2]]
        rows: list[Json] = []
        used = keys[0]
        for key in keys:  # the test split's figure, or the validation split's if none has it
            rows = [
                {
                    "model": name,
                    "model_version": model.id,
                    "lineage": model.lineage_id,
                    "dataset": slug,
                    "dataset_version": model.dataset_version_id,
                    key: round(value, 4),
                    "trained": (model.trained_at or model.created_at).date().isoformat(),
                }
                for model, name, slug in session.execute(query)
                if (value := _number((model.metrics or {}).get(key))) is not None
            ]
            used = key
            if rows:
                break
        if not rows:
            where = version.version_id if version else dataset.slug if dataset else "any dataset"
            return ToolResult([], f"No trained model on {where} has {metric}.", found=0)
        lower = _plain(used) in LOWER_IS_BETTER
        rows.sort(key=lambda r: (r[used] if lower else -r[used], r["model_version"]))
        note = f"Ranked by {used}, {'lowest' if lower else 'highest'} first."
        if version is not None and wanted:
            note += f" v{wanted} is {version.version_id}."
        return ToolResult(rows[:MAX_ROWS], note, found=len(rows))

    def _get_run(self, session: Session, given: Json) -> ToolResult:
        job = session.get(Job, given.get("job", ""))
        if job is None:
            return ToolResult([], f"There is no job {given.get('job', '')!r}.")
        stages = list(
            session.scalars(
                select(JobStage).where(JobStage.job_id == job.id).order_by(JobStage.idx)
            )
        )
        seconds = (
            round((job.finished_at - job.started_at).total_seconds(), 1)
            if job.finished_at and job.started_at
            else None
        )
        peaks = [s.peaks or {} for s in stages]

        def highest(key: str) -> float | None:
            values = [v for p in peaks if (v := _number(p.get(key))) is not None]
            return max(values, default=None)

        return ToolResult(
            [
                {
                    "job": job.id,
                    "kind": job.kind,
                    "state": job.state,
                    "stages": [f"{s.name}: {s.status}" for s in stages],
                    "seconds": seconds,
                    "peak_vram_mb": highest("vram_used_mb"),
                    "peak_ram_mb": highest("rss_mb"),
                    "output_version": job.output_version_id,
                    "error": (job.error or {}).get("code"),
                    "created": job.created_at.date().isoformat(),
                }
            ]
        )

    def _get_config(self, session: Session, given: Json) -> ToolResult:
        wanted = given.get("id", "")
        if wanted.startswith("mv_"):
            model = session.get(ModelVersion, wanted)
            if model is None:
                return ToolResult([], f"There is no model version {wanted}.")
            return ToolResult([{"id": wanted, "config": _short(model.config)}])
        stages = list(
            session.scalars(
                select(JobStage).where(JobStage.job_id == wanted).order_by(JobStage.idx)
            )
        )
        if not stages:
            return ToolResult([], f"There is no job or model version {wanted!r}.")
        return ToolResult([{"stage": s.name, "config": _short(s.config)} for s in stages])

    def _list_studies(self, session: Session, given: Json) -> ToolResult:
        query = (
            select(Study, Dataset.slug)
            .join(DatasetVersion, DatasetVersion.version_id == Study.dataset_version_id)
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .order_by(Study.created_at.desc())
        )
        if given.get("dataset"):
            named = self._dataset(session, given["dataset"])
            if named.dataset is None:
                return named.refusal or ToolResult([])
            query = query.where(DatasetVersion.dataset_id == named.dataset.id)
        found = session.execute(query).all()
        rows: list[Json] = []
        for study, slug in found[:MAX_ROWS]:
            trials = session.scalars(
                select(StudyTrial.number).where(StudyTrial.study_id == study.id)
            ).all()
            rows.append(
                {
                    "study": study.id,
                    "dataset": slug,
                    "kind": study.kind,
                    "state": study.state,
                    "objective": f"{study.direction} {study.objective}",
                    "best_value": study.best_value,
                    "best_params": _short(study.best_params or {}),
                    "trials": len(trials),
                }
            )
        return ToolResult(rows, found=len(found))


def _short(config: Mapping[str, Any]) -> Json:
    """A config without what is long and not a setting: a built model's whole graph."""
    out: Json = {}
    for key, value in config.items():
        if isinstance(value, dict | list) and len(json.dumps(value, default=str)) > 400:
            out[key] = "(long, left out)"
        else:
            out[key] = value
    return out
