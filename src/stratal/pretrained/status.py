"""The downloaded models as SCR-11 lists them (REG-1.5, ADR-0024 rule 12).

Read-only: what the catalog allows, whether each model is pulled and verified (its stamp
file, written last by a successful pull), the bytes its folder holds, and what in
Stratal uses it, so a removal can say what stops working until it is pulled again.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratal.pretrained.catalog import (
    STAMP,
    PretrainedModel,
    Role,
    all_models,
    model_dir,
)

USES: dict[Role, str] = {
    "captioner": "Captions images in the label stage (LABEL-1.1)",
    "clip": "Scores captions in the label stage and finds images in chat (LABEL-1.3, LLM-2.4)",
    "llm": "Answers in chat, with and without retrieval (LLM-1.1, LLM-2.1)",
    "embedding": "Builds RAG indexes and embeds chat questions (LLM-2.1)",
    "llm_base": "The base QLoRA fine-tunes in 4-bit; adapters are stored on it (LLM-5.1, RUN-1.12)",
    "image_gen": "Generates images, and the base image LoRAs train on (IMG-1.1, IMG-1.2)",
    "translator": "Fast in chat, and the base translation fine-tunes start from (TRANS-1.1, "
    "TRANS-1.2)",
    "encoder_base": "Text encoder fine-tuned with LoRA for classification or regression "
    "(RUN-1.12, REG-1.7)",
    "vision_base": "Vision encoder fine-tuned with LoRA for image classification or regression "
    "(RUN-1.12, REG-1.7)",
    "seq2seq_base": "Seq2seq transformer fine-tuned with LoRA and served via /predict "
    "(RUN-1.12, REG-1.7)",
}
"""What each role is used for, in Stratal's words."""
USES_BY_NAME: dict[str, str] = {
    "nllb-200-distilled-600m": "Better in chat, a GPU job; not fine-tuned (TRANS-1.1, ADR-0028 "
    "Addendum A7)",
}
"""A model whose use differs from its role's (NLLB: a translator that is not a fine-tune base)."""

STOPS: dict[Role, str] = {
    "captioner": "label stages that caption with it",
    "clip": "label stages, and image search in chat",
    "llm": "chat answers (LLM and RAG), and refining captions",
    "embedding": "building RAG indexes, and RAG questions in chat",
    "llm_base": "QLoRA fine-tuning of the LLM (LLM-5.1, RUN-1.12)",
    "image_gen": "image generation, and training image LoRAs (IMG-1.1, IMG-1.2)",
    "translator": "translation in chat and seq2seq fine-tuning (TRANS-1.1, TRANS-1.2)",
    "encoder_base": "text encoder LoRA training and /predict serving on its adapters "
    "(RUN-1.12, REG-1.7)",
    "vision_base": "vision encoder LoRA training and /predict serving on its adapters "
    "(RUN-1.12, REG-1.7)",
    "seq2seq_base": "seq2seq LoRA training and /predict serving on its adapters "
    "(RUN-1.12, REG-1.7)",
}
"""What stops working while a model's files are gone."""

ROLE_STAGES: dict[Role, tuple[str, ...]] = {
    "captioner": ("label",),
    "clip": ("label", "filter", "caption_compare"),
    "llm": ("refine",),
    "embedding": ("chunk", "index"),
    "llm_base": ("qlora", "adapter_eval"),  # ADR-0014 Addendum B rule 5; M20 EVAL-1.5
    "image_gen": ("generate", "encode", "lora", "img_compare"),  # ADR-0026; ADR-0015 B rule 4
    "translator": ("translate", "seq2seq", "adapter_eval"),  # ADR-0028; M20 REG-1.7/EVAL-1.5
    "encoder_base": ("adapter", "adapter_eval"),  # ADR-0034 §1 (E-034 guard)
    "vision_base": ("adapter", "adapter_eval"),  # ADR-0034 §1 (E-034 guard)
    "seq2seq_base": ("seq2seq", "adapter_eval"),  # ADR-0034 §1 (E-034 guard)
}
"""Pipeline stages that load a model of each role: an active job with one of them uses it."""


def models_dir(data_dir: Path) -> Path:
    return data_dir / "models"


def tree_bytes(path: Path) -> int:
    """Bytes of the files under ``path`` (0 if it does not exist)."""
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@dataclass(frozen=True)
class PulledState:
    model: PretrainedModel
    folder: Path
    pulled: bool
    """The stamp is there: every file was verified by its hash when it was pulled."""
    pulled_at: datetime | None
    disk_bytes: int

    def view(self, data_dir: Path) -> dict[str, Any]:
        model = self.model
        return {
            "name": model.name,
            "display": model.display,
            "role": model.role,
            "uses": USES_BY_NAME.get(model.name, USES[model.role]),
            "stops": STOPS[model.role],
            "repo_id": model.repo_id,
            "revision": model.revision,
            "licence": model.licence,
            "purpose": model.purpose,
            "catalog_bytes": model.total_bytes,
            "weights_bytes": model.weights_bytes,
            "files": len(model.files),
            "pulled": self.pulled,
            "pulled_at": self.pulled_at,
            "disk_bytes": self.disk_bytes,
            "folder": self.folder.relative_to(data_dir).as_posix(),
            "pull_command": f"docker compose run --rm dev python -m stratal.cli models pull "
            f"{model.name}",
            "source_kind": model.source_kind,
            "family": model.family,
            "external": model.source_kind != "catalog",
        }


def state_of(data_dir: Path, model: PretrainedModel) -> PulledState:
    folder = model_dir(models_dir(data_dir), model)
    stamp = folder / STAMP
    pulled = stamp.is_file()
    pulled_at: datetime | None = None
    if pulled:
        pulled_at = datetime.fromtimestamp(stamp.stat().st_mtime, tz=UTC)
        try:
            recorded: dict[str, Any] = dict(json.loads(stamp.read_text(encoding="utf-8")))
            when = recorded.get("pulled_at")
            if isinstance(when, str):
                pulled_at = datetime.fromisoformat(when)
        except (OSError, ValueError, TypeError):
            pass
    return PulledState(model, folder, pulled, pulled_at, tree_bytes(folder))


def states(data_dir: Path) -> Iterator[PulledState]:
    """Every catalog entry plus approved external models (REG-1.5, REG-1.6)."""
    for model in all_models(models_dir(data_dir)).values():
        yield state_of(data_dir, model)
