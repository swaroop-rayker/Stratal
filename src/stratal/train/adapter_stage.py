# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and Pillow are installed only in worker images.
"""The unified ``adapter`` stage: LoRA fine-tuning of ``encoder_base``, ``vision_base``,
and ``seq2seq_base`` pretrained transformers (RUN-1.12, REG-1.3, EVAL-1.5, ADR-0034).

One run, in one child process on the GPU queue (with CPU fallback when CUDA is absent in
unit/CI tests), under the GPU lease and 0.85 VRAM cap:

1. Reads accepted train/val/test rows from the split manifest:
   - ``encoder_base`` on ``labelled_text`` (text + class label) or ``tabular`` (text_column
     + classification/regression target).
   - ``vision_base`` on ``labelled_images`` (image blob + class label).
   - ``seq2seq_base`` on ``parallel_text`` or ``instruction_pairs`` (source -> target).
2. Loads the frozen base from ``local_path`` (offline, ``local_files_only=True``) and wraps
   it via :func:`~stratal.train.adapter_core.attach_pretrained_adapter` with family-specific
   ``target_modules`` and trainable ``modules_to_save`` task head.
3. Evaluates the base (adapter disabled) on the exact held-out ``test`` split before step 1.
4. Trains with AdamW + schedule, writing safetensors + JSON checkpoints at pause / epoch /
   interval boundaries (E-039). Resumes cleanly from the latest matching checkpoint.
5. Verifies frozen base weights are byte-identical (:func:`verify_base_weights_unchanged`),
   evaluates the adapter on the exact same held-out ``test`` split, persists an
   ``adapter_eval`` report (:mod:`stratal.eval.adapter_eval`, EVAL-1.5), and registers ONLY
   the adapter + head delta weights (``weights_kind="adapter"``, REG-1.3).
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import random
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from sqlalchemy.orm import Session

from stratal.core.errors import GpuOom, StratalError
from stratal.data import registry
from stratal.data.records import (
    LABELLED_TEXT,
    PARALLEL_TEXT,
    TABULAR,
    table_schema_of,
    table_task,
)
from stratal.db.models import Dataset, EvalReport, ModelVersion
from stratal.eval.adapter_eval import (
    AdapterComparison,
    compare_classification,
    compare_regression,
    compare_token_loss,
)
from stratal.label.models import ModelInfo
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import PretrainedModel, get_model, local_path
from stratal.pretrained.families import family_for_model_type
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.context import JobCancelled, JobContext, JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train import checkpoint as ckpt
from stratal.train.adapter_core import (
    AttachedAdapter,
    adapter_train_step,
    attach_pretrained_adapter,
    verify_base_weights_unchanged,
)
from stratal.train.config import AdapterConfig, adapter_estimate_for_model

STAGE = "adapter"
VRAM_FRACTION = 0.85
PROGRESS_EVERY_S = 1.0
MB = 2**20
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
MODEL_META_FILE = "model.json"
RUN_FILE = "run.json"
FORMAT = 1


def anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


@dataclass(frozen=True)
class TextItem:
    text: str
    target: str | float


@dataclass(frozen=True)
class ImageItem:
    sha256: str
    label: str


@dataclass(frozen=True)
class PairItem:
    source: str
    target: str


@dataclass
class SplitData:
    task: str  # "classification" | "regression" | "lm"
    input_kind: str  # "text" | "image" | "pair"
    classes: list[str] = field(default_factory=list)
    train: list[Any] = field(default_factory=list)
    val: list[Any] = field(default_factory=list)
    test: list[Any] = field(default_factory=list)


def _read_split_data(
    run: StageRun, version_id: str, role: str, config: AdapterConfig
) -> tuple[SplitData, str]:
    with Session(run.engine) as session:
        version, manifest = registry.manifest_for(session, run.data_dir, version_id)
        dtype = version.dtype or ""

    if role == "vision_base":
        train: list[ImageItem] = []
        val: list[ImageItem] = []
        test: list[ImageItem] = []
        labels: set[str] = set()
        for row in iter_rows(
            manifest, columns=["status", "split", "label", "sha256", "derived_sha256"]
        ):
            if row.get("status") != STATUS_ACCEPTED:
                continue
            sp = row.get("split")
            if sp not in ("train", "val", "test"):
                continue
            sha = str(row.get("derived_sha256") or row.get("sha256") or "")
            lbl = str(row.get("label") or "")
            if not sha or not lbl:
                continue
            labels.add(lbl)
            item = ImageItem(sha256=sha, label=lbl)
            (train if sp == "train" else val if sp == "val" else test).append(item)
        return (
            SplitData(
                task="classification",
                input_kind="image",
                classes=sorted(labels),
                train=train,
                val=val,
                test=test,
            ),
            dtype,
        )

    if role == "seq2seq_base":
        train_p: list[PairItem] = []
        val_p: list[PairItem] = []
        test_p: list[PairItem] = []
        for row in iter_rows(manifest, columns=["status", "split", "record"]):
            if row.get("status") != STATUS_ACCEPTED:
                continue
            sp = row.get("split")
            if sp not in ("train", "val", "test"):
                continue
            rec = json.loads(str(row["record"]))
            if dtype == PARALLEL_TEXT:
                src, tgt = str(rec.get("source", "")), str(rec.get("target", ""))
            else:
                src = str(rec.get("instruction") or rec.get("prompt") or "")
                if rec.get("input"):
                    src = f"{src}\n{rec['input']}"
                tgt = str(rec.get("output") or rec.get("response") or rec.get("answer") or "")
            if not src or not tgt:
                continue
            item_p = PairItem(source=src, target=tgt)
            (train_p if sp == "train" else val_p if sp == "val" else test_p).append(item_p)
        return (
            SplitData(
                task="lm",
                input_kind="pair",
                classes=[],
                train=train_p,
                val=val_p,
                test=test_p,
            ),
            dtype,
        )

    # encoder_base: labelled_text or tabular with text_column
    task = "classification"
    text_col = "text"
    if dtype == TABULAR:
        schema = table_schema_of(manifest)
        if schema is None:
            raise StratalError(f"Version {version_id} has no tabular schema metadata.")
        task = table_task(schema)
        text_col = str(config.text_column or "")
        if not text_col:
            raise StratalError("text_column is required when fine-tuning encoder_base on tabular.")
    elif dtype != LABELLED_TEXT:
        raise StratalError(f"encoder_base expects labelled_text or tabular, got {dtype!r}.")

    train_t: list[TextItem] = []
    val_t: list[TextItem] = []
    test_t: list[TextItem] = []
    class_set: set[str] = set()
    cols_to_read = (
        ["status", "split", "record", "label", "target_value"]
        if dtype == TABULAR
        else ["status", "split", "text", "label", "record"]
    )
    for row in iter_rows(manifest, columns=cols_to_read):
        if row.get("status") != STATUS_ACCEPTED:
            continue
        sp = row.get("split")
        if sp not in ("train", "val", "test"):
            continue
        if dtype == TABULAR:
            rec = json.loads(str(row["record"])) if row.get("record") else {}
            raw_text = rec.get(text_col)
            raw_target = row.get("target_value") if task == "regression" else row.get("label")
        else:
            raw_text = row.get("text")
            raw_target = row.get("label")
            if (raw_text is None or raw_target is None) and row.get("record"):
                rec = json.loads(str(row["record"]))
                raw_text = raw_text if raw_text is not None else rec.get("text")
                raw_target = raw_target if raw_target is not None else rec.get("label")
        if raw_text is None or raw_target is None:
            continue
        text_str = str(raw_text).strip()
        if not text_str:
            continue
        if task == "regression":
            try:
                tgt_val: str | float = float(raw_target)
            except (TypeError, ValueError):
                continue
        else:
            tgt_val = str(raw_target)
            class_set.add(tgt_val)
        item_t = TextItem(text=text_str, target=tgt_val)
        (train_t if sp == "train" else val_t if sp == "val" else test_t).append(item_t)
    return (
        SplitData(
            task=task,
            input_kind="text",
            classes=sorted(class_set) if task == "classification" else [],
            train=train_t,
            val=val_t,
            test=test_t,
        ),
        dtype,
    )


def _preprocess_pil_images(
    images: Sequence[Any], processor: Any | None, fallback_size: int = 224
) -> torch.Tensor:
    if processor is not None:
        encoded = processor(images=list(images), return_tensors="pt")
        return encoded["pixel_values"]
    import numpy as np

    tensors: list[torch.Tensor] = []
    for img in images:
        resized = img.convert("RGB").resize((fallback_size, fallback_size))
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors, dim=0)


@dataclass
class Position:
    epoch: int = 0
    batch_idx: int = 0
    updates: int = 0


def _flatten_optimizer(optimizer: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    state = optimizer.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if torch.is_tensor(value):
            tensors[f"optim/{prefix}"] = value.detach().cpu().contiguous()
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}/{key}", inner)
        else:
            scalars[prefix] = value

    for index, values in state["state"].items():
        walk(str(index), values)
    return tensors, {"param_groups": state["param_groups"], "scalars": scalars}


def _unflatten_optimizer(tensors: dict[str, torch.Tensor], meta: dict[str, Any]) -> dict[str, Any]:
    state: dict[int, dict[str, Any]] = {}
    entries = [(k.removeprefix("optim/"), v) for k, v in tensors.items() if k.startswith("optim/")]
    for path, value in [*entries, *meta["scalars"].items()]:
        index, *keys = path.split("/")
        node = state.setdefault(int(index), {})
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return {"state": state, "param_groups": meta["param_groups"]}


def _write(path: Path, write: Callable[[Path], object]) -> None:
    partial = path.with_name(path.name + ".part")
    write(partial)
    with partial.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _save_checkpoint(
    folder: Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    position: Position,
    config_hash_: str,
    history: list[dict[str, Any]],
    base_eval: dict[str, Any],
) -> Path:
    from peft.utils import get_peft_model_state_dict

    folder.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"adapter/{k}": v.detach().cpu().contiguous()
        for k, v in get_peft_model_state_dict(model).items()
    }
    optim_tensors, optim_meta = _flatten_optimizer(optimizer)
    tensors.update(optim_tensors)
    tensors["rng/torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        for index, rng in enumerate(torch.cuda.get_rng_state_all()):
            tensors[f"rng/cuda/{index}"] = rng
    version, internal, gauss = random.getstate()
    meta = {
        "format": FORMAT,
        "kind": STAGE,
        "config_hash": config_hash_,
        "position": position.__dict__,
        "history": history,
        "base_eval": base_eval,
        "optimizer": optim_meta,
        "scheduler": scheduler.state_dict(),
        "python_random": [version, list(internal), gauss],
    }
    stem = f"ckpt-{position.updates:09d}"
    _write(folder / f"{stem}.safetensors", lambda p: save_file(tensors, str(p)))
    _write(folder / f"{stem}.json", lambda p: p.write_text(json.dumps(meta), encoding="utf-8"))
    for old in folder.glob("ckpt-*"):
        if not old.name.startswith(stem):
            old.unlink(missing_ok=True)
    return folder / f"{stem}.json"


def _restore_checkpoint(
    meta_path: Path, *, model: Any, optimizer: Any, scheduler: Any
) -> dict[str, Any]:
    from peft.utils import set_peft_model_state_dict

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    tensors = load_file(str(meta_path.with_suffix(".safetensors")))
    adapter = {
        k.removeprefix("adapter/"): v for k, v in tensors.items() if k.startswith("adapter/")
    }
    result = set_peft_model_state_dict(model, adapter)
    if getattr(result, "unexpected_keys", None):
        raise StratalError(
            f"The checkpoint {meta_path.name} does not fit this adapter.",
            suggested_action="Cancel the run, which removes its checkpoint, and start again.",
        )
    optimizer.load_state_dict(_unflatten_optimizer(tensors, meta["optimizer"]))
    scheduler.load_state_dict(meta["scheduler"])
    torch.set_rng_state(tensors["rng/torch"])
    if torch.cuda.is_available():
        cuda = [tensors[k] for k in sorted(tensors) if k.startswith("rng/cuda/")]
        if cuda:
            torch.cuda.set_rng_state_all(cuda)
    version, internal, gauss = meta["python_random"]
    random.setstate((version, tuple(internal), gauss))
    return meta


def _schedule(optimizer: Any, config: AdapterConfig, total_updates: int) -> Any:
    warmup = min(config.warmup_steps, max(total_updates - 1, 0))

    def factor(update: int) -> float:
        if warmup and update < warmup:
            return (update + 1) / warmup
        if config.schedule == "constant":
            return 1.0
        span = max(total_updates - warmup, 1)
        done = min(update - warmup, span) / span
        if config.schedule == "linear":
            return 1.0 - done
        return 0.5 * (1.0 + math.cos(math.pi * done))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class _LoadedAdapter:
    def __init__(self, model: Any, info: ModelInfo) -> None:
        self.model = model
        self._info = info

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _AdapterRun:
    def __init__(self, run: StageRun, config: AdapterConfig) -> None:
        self.run = run
        self.ctx: JobContext = run.ctx
        self.config = config
        self.hash = config_hash(config.model_dump(mode="json"))
        self.folder = ckpt.checkpoint_dir(run.data_dir, run.ctx.job_id)
        self.mdir = models_dir(run.data_dir)
        self.base: PretrainedModel = get_model(config.base, models_dir=self.mdir)
        self.model_dir = local_path(self.mdir, config.base)
        self.base_model = f"{self.base.name}@{self.base.revision}"
        raw_cfg_path = self.model_dir / "config.json"
        self.hf_config: dict[str, Any] = (
            json.loads(raw_cfg_path.read_text(encoding="utf-8")) if raw_cfg_path.is_file() else {}
        )
        self.family_key = str(self.hf_config.get("model_type") or self.base.family or "").lower()
        self.family = family_for_model_type(self.family_key)
        self.targets = tuple(
            config.target_modules or (self.family.default_targets if self.family else ())
        )
        self.modules_to_save = self.family.modules_to_save if self.family else ()
        self.lineage_id = ""
        self.base_id = ""
        self.parent_folder: Path | None = None
        self.peak_anon_mb = anon_mb()
        self.blobs = BlobStore(run.data_dir)
        self.tokenizer: Any = None
        self.image_processor: Any = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def attach_lineage(self, data: SplitData) -> None:
        version_id = self.run.input_version_id
        assert version_id is not None
        with Session(self.run.engine) as session, session.begin():
            version = registry.get_version(session, version_id)
            dataset = session.get(Dataset, version.dataset_id)
            assert dataset is not None
            spec = {
                "name": "adapter",
                "base": self.base.name,
                "revision": self.base.revision,
                "role": self.base.role,
                "family": self.family_key,
            }
            lineage = store.ensure_lineage(
                session,
                model_spec=spec,
                dataset_id=dataset.id,
                dataset_slug=dataset.slug,
                input_shape=[],
                classes=data.classes,
                parameters=0,
                task=data.task,
                name=f"{self.base.display} · LoRA",
            )
            self.lineage_id = lineage.id
            base = store.base_of(session, lineage.id)
            if base is None:
                base = store.add_base(
                    session,
                    lineage=lineage,
                    version_id=store.new_version_id(),
                    job_id=self.ctx.job_id,
                    dataset_version_id=version_id,
                    config={"base": self.base.name, "revision": self.base.revision},
                    config_hash=self.base_model,
                    weights_bytes=self.base.weights_bytes,
                    note=f"The pulled {self.base.display}, referenced, not copied (REG-1.3)",
                    pulled=(
                        self.base_model,
                        self.model_dir.relative_to(self.run.data_dir).as_posix(),
                    ),
                )
            self.base_id = base.id
            if self.config.init_from:
                parent = session.get(ModelVersion, self.config.init_from)
                if parent is None or not parent.weights_path or parent.weights_deleted_at:
                    raise StratalError(
                        f"{self.config.init_from}, the adapter to continue, has no weights now.",
                        suggested_action="Start from the base, or choose another adapter.",
                    )
                self.parent_folder = self.run.data_dir / parent.weights_path

    def record_partial(self, history: list[dict[str, Any]]) -> None:
        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="partial",
                parent_version_id=self.config.init_from or self.base_id,
                dataset_version_id=self.run.input_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                adapter_of=self.base_model,
            )

    def register(
        self,
        model: Any,
        attached: AttachedAdapter,
        data: SplitData,
        history: list[dict[str, Any]],
        metrics: dict[str, MetricValue],
        comparison: AdapterComparison,
    ) -> str:
        from peft.utils import get_peft_model_state_dict

        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            existing = store.run_version(session, self.ctx.job_id)
            version_id = existing.id if existing is not None else store.new_version_id()
            folder = self.run.data_dir / store.version_folder(self.lineage_id, version_id)
            partial = folder.with_name(folder.name + ".part")
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir(parents=True)

            tensors = {
                k: v.detach().cpu().contiguous()
                for k, v in get_peft_model_state_dict(model).items()
            }
            save_file(tensors, str(partial / ADAPTER_FILE))
            adapter_cfg = {
                k: sorted(v) if isinstance(v, set) else v
                for k, v in model.peft_config["default"].to_dict().items()
            }
            adapter_cfg["base_model_name_or_path"] = self.base_model
            (partial / ADAPTER_CONFIG).write_text(
                json.dumps(adapter_cfg, indent=2, default=str), encoding="utf-8"
            )
            (partial / MODEL_META_FILE).write_text(
                json.dumps(
                    {
                        "kind": "pretrained_adapter",
                        "role": self.base.role,
                        "family": self.family_key,
                        "base_name": self.base.name,
                        "base_revision": self.base.revision,
                        "base_model": self.base_model,
                        "task": data.task,
                        "input_kind": data.input_kind,
                        "text_column": self.config.text_column,
                        "classes": data.classes,
                        "max_tokens": self.config.max_tokens,
                        "target_modules": list(attached.target_modules),
                        "modules_to_save": list(attached.modules_to_save),
                        "image_size": int(self.hf_config.get("image_size") or 224),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (partial / RUN_FILE).write_text(
                json.dumps(
                    {
                        "version_id": version_id,
                        "base_model": self.base_model,
                        "role": self.base.role,
                        "family": self.family_key,
                        "config": self.config.model_dump(mode="json"),
                        "history": history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            shutil.rmtree(folder, ignore_errors=True)
            os.replace(partial, folder)
            size = sum(p.stat().st_size for p in folder.iterdir())
            metrics["adapter_bytes"] = size

            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="trained",
                parent_version_id=self.config.init_from or self.base_id,
                dataset_version_id=self.run.input_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                metrics=dict(metrics),
                version_id=version_id,
                weights_bytes=size,
                trained_at=utc_now(),
                adapter_of=self.base_model,
            )
            if self.run.input_version_id is not None:
                session.add(
                    EvalReport(
                        version_id=self.run.input_version_id,
                        kind="adapter_eval",
                        report={
                            **comparison.to_report(),
                            "base_model": self.base_model,
                            "family": self.family_key,
                            "role": self.base.role,
                        },
                        job_id=self.ctx.job_id,
                        model_version_id=version_id,
                    )
                )
        return version_id

    def already_registered(self) -> StageResult | None:
        with Session(self.run.engine) as session:
            version = store.run_version(session, self.ctx.job_id)
            if version is None or version.state != "trained" or version.weights_status != "present":
                return None
            metrics: dict[str, MetricValue] = {
                k: v for k, v in (version.metrics or {}).items() if isinstance(v, int | float | str)
            }
        self.remove_checkpoints()
        return StageResult(metrics=metrics)

    def remove_checkpoints(self) -> int:
        freed = ckpt.remove_all(self.folder)
        with Session(self.run.engine) as session, session.begin():
            store.drop_checkpoint(session, self.ctx.job_id)
        return freed

    def _collate(self, items: Sequence[Any], data: SplitData) -> dict[str, Any]:
        if data.input_kind == "image":
            from PIL import Image

            imgs = [Image.open(self.blobs.path_for(it.sha256)).convert("RGB") for it in items]
            pixel_values = _preprocess_pil_images(
                imgs,
                self.image_processor,
                fallback_size=int(self.hf_config.get("image_size") or 224),
            )
            for im in imgs:
                im.close()
            label_idx = {c: i for i, c in enumerate(data.classes)}
            labels = torch.tensor([label_idx[it.label] for it in items], dtype=torch.long)
            return {
                "pixel_values": pixel_values.to(self.device),
                "labels": labels.to(self.device),
            }

        if data.input_kind == "pair":
            enc = self.tokenizer(
                [it.source for it in items],
                text_target=[it.target for it in items],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_tokens,
            )
            pad_id = self.tokenizer.pad_token_id
            if pad_id is not None:
                enc["labels"][enc["labels"] == pad_id] = -100
            return {k: v.to(self.device) for k, v in enc.items()}

        # text classification or regression
        enc = self.tokenizer(
            [it.text for it in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_tokens,
        )
        if data.task == "regression":
            labels = torch.tensor([float(it.target) for it in items], dtype=torch.float32)
        else:
            label_idx = {c: i for i, c in enumerate(data.classes)}
            labels = torch.tensor([label_idx[str(it.target)] for it in items], dtype=torch.long)
        return {**{k: v.to(self.device) for k, v in enc.items()}, "labels": labels.to(self.device)}

    def _predict_items(
        self, model: Any, items: Sequence[Any], data: SplitData
    ) -> tuple[list[Any], list[int]]:
        """Evaluate ``items`` deterministically; returns ``(preds_or_losses, token_counts)``."""
        model.eval()
        out: list[Any] = []
        counts: list[int] = []
        amp_dtype = (
            torch.bfloat16
            if self.config.precision == "bf16" and self.device.type == "cuda"
            else None
        )
        with torch.no_grad():
            for start in range(0, len(items), self.config.batch_size):
                chunk = items[start : start + self.config.batch_size]
                batch = self._collate(chunk, data)
                ctx = (
                    torch.autocast("cuda", dtype=amp_dtype)
                    if amp_dtype is not None
                    else contextlib.nullcontext()
                )
                with ctx:
                    if data.input_kind == "pair":
                        logits = model(**batch).logits
                        labels = batch["labels"]
                        for row_i in range(len(chunk)):
                            row_logits = logits[row_i].float()
                            row_labels = labels[row_i]
                            valid = int((row_labels != -100).sum())
                            loss_i = torch.nn.functional.cross_entropy(
                                row_logits, row_labels, ignore_index=-100
                            )
                            out.append(float(loss_i))
                            counts.append(max(1, valid))
                    else:
                        logits = model(**batch).logits
                        if data.task == "regression":
                            vals = logits.squeeze(-1).float().cpu().tolist()
                            if isinstance(vals, float):
                                vals = [vals]
                            out.extend(float(v) for v in vals)
                        else:
                            preds = logits.argmax(dim=-1).cpu().tolist()
                            out.extend(data.classes[int(p)] for p in preds)
        model.train()
        return out, counts

    def _load_base_model(self, data: SplitData) -> tuple[Any, bool]:
        """Load the frozen base + processor offline. Returns ``(model, head_untrained)``."""
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
            AutoModelForSeq2SeqLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        base_dtype = (
            torch.bfloat16
            if self.config.precision == "bf16" and self.device.type == "cuda"
            else torch.float32
        )
        head_untrained = False

        if self.base.role == "vision_base":
            try:
                self.image_processor = AutoImageProcessor.from_pretrained(
                    self.model_dir, local_files_only=True
                )
            except Exception:
                self.image_processor = None
            old_num = int(self.hf_config.get("num_labels") or 0)
            num_labels = max(1, len(data.classes))
            head_untrained = old_num != num_labels
            model = AutoModelForImageClassification.from_pretrained(
                self.model_dir,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
                dtype=base_dtype,
                local_files_only=True,
            ).to(self.device)
            return model, head_untrained

        if self.base.role == "seq2seq_base":
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_dir, dtype=base_dtype, local_files_only=True
            ).to(self.device)
            return model, False

        # encoder_base
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        num_labels = 1 if data.task == "regression" else max(1, len(data.classes))
        old_num = int(self.hf_config.get("num_labels") or 0)
        head_untrained = (
            old_num != num_labels
            or "classifier" not in str(self.hf_config.get("architectures") or "").lower()
        )
        problem_type = "regression" if data.task == "regression" else "single_label_classification"
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir,
            num_labels=num_labels,
            problem_type=problem_type,
            ignore_mismatched_sizes=True,
            dtype=base_dtype,
            local_files_only=True,
        ).to(self.device)
        return model, head_untrained

    def execute(self) -> StageResult:
        version_id = self.run.input_version_id
        if version_id is None:
            raise StratalError("The adapter stage was given no dataset version.")
        data, _ = _read_split_data(self.run, version_id, self.base.role, self.config)
        eval_rows = data.test if data.test else data.val
        if not data.train or not eval_rows:
            raise StratalError(
                f"{version_id} has {len(data.train)} train and {len(eval_rows)} eval rows; "
                "adapter training needs both.",
                suggested_action="Train on a split with both train and test/val rows.",
            )
        self.attach_lineage(data)
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        def _run_body() -> StageResult:
            if self.device.type == "cuda":
                torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
                torch.cuda.reset_peak_memory_stats()
                cap_mb = torch.cuda.get_device_properties(0).total_memory * VRAM_FRACTION / MB
            else:
                cap_mb = 5100.0

            base_model, head_untrained = self._load_base_model(data)
            if self.config.grad_checkpointing and hasattr(
                base_model, "gradient_checkpointing_enable"
            ):
                base_model.gradient_checkpointing_enable()
            attached = attach_pretrained_adapter(
                base_model,
                rank=self.config.rank,
                alpha=self.config.alpha,
                dropout=self.config.dropout,
                target_modules=self.targets,
                modules_to_save=self.modules_to_save,
            )
            model = attached.model.to(self.device)
            if self.parent_folder is not None:
                from peft.utils import set_peft_model_state_dict

                state = load_file(str(self.parent_folder / ADAPTER_FILE), device=str(self.device))
                res = set_peft_model_state_dict(model, state)
                missing = [k for k in res.missing_keys if "lora_" in k]
                if res.unexpected_keys or missing:
                    raise StratalError(
                        f"Adapter {self.config.init_from} does not fit this model: "
                        f"{len(missing)} missing, {len(res.unexpected_keys)} unexpected.",
                        suggested_action="Continue with the same rank, alpha and target_modules.",
                    )
            return self._train_loop(model, attached, data, eval_rows, head_untrained, cap_mb)

        if self.device.type == "cuda":
            from stratal.label.hf import TorchGpu
            from stratal.label.vram import VramManager

            est = adapter_estimate_for_model(
                self.config, self.mdir, num_labels=max(1, len(data.classes))
            )
            with gpu_lease(self.run.engine, holder=f"{self.ctx.job_id}/{STAGE}", wait_s=60):
                manager = VramManager(TorchGpu(), sink=self.ctx, stage=STAGE)
                info = ModelInfo(
                    self.base.name,
                    self.base.revision,
                    f"{self.base.display} + LoRA r={self.config.rank}",
                    self.config.precision,
                )
                try:
                    # Reserve through VramManager telemetry with lightweight sentinel
                    manager.load(
                        lambda: _LoadedAdapter(None, info),
                        name=info.display,
                        estimate_mb=int(est.vram_mb),
                    )
                    return _run_body()
                except torch.OutOfMemoryError as exc:
                    raise GpuOom(
                        f"Out of GPU memory running {self.base.name} LoRA at batch_size "
                        f"{self.config.batch_size}.",
                        suggested_action="Lower batch_size, enable grad_checkpointing, or lower "
                        "rank, then start the run again.",
                    ) from exc
                finally:
                    manager.unload()
                    gc.collect()
                    torch.cuda.empty_cache()
        return _run_body()

    def _train_loop(
        self,
        model: Any,
        attached: AttachedAdapter,
        data: SplitData,
        eval_rows: Sequence[Any],
        head_untrained: bool,
        cap_mb: float,
    ) -> StageResult:
        config = self.config
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=config.learning_rate, weight_decay=config.weight_decay
        )
        batches_per_epoch = math.ceil(len(data.train) / config.batch_size)
        total_updates = config.epochs * math.ceil(batches_per_epoch / config.accumulate)
        scheduler = _schedule(optimizer, config, total_updates)
        amp_dtype = (
            torch.bfloat16 if config.precision == "bf16" and self.device.type == "cuda" else None
        )

        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=(
                f"{self.base.display} · LoRA r={config.rank} · "
                f"{attached.trainable_parameters:,} trainable / "
                f"{attached.frozen_parameters:,} frozen · "
                f"{len(data.train):,} train, {len(eval_rows):,} eval · {config.epochs} epoch(s)"
            ),
            metrics={
                "trainable_parameters": attached.trainable_parameters,
                "frozen_parameters": attached.frozen_parameters,
                "total_updates": total_updates,
            },
        )

        position = Position()
        history: list[dict[str, Any]] = []
        base_eval: dict[str, Any] = {}
        latest = ckpt.latest(self.folder)
        if latest is not None and json.loads(latest.read_text())["config_hash"] == self.hash:
            meta = _restore_checkpoint(
                latest, model=model, optimizer=optimizer, scheduler=scheduler
            )
            position = Position(**meta["position"])
            history = list(meta["history"])
            base_eval = dict(meta["base_eval"])
            self.ctx.emit(
                stage=STAGE,
                substage="resume",
                message=f"Resuming at update {position.updates:,} of {total_updates:,} "
                f"(epoch {position.epoch + 1}, batch {position.batch_idx:,})",
                metrics={"update": position.updates},
            )

        if not base_eval:
            with model.disable_adapter():
                base_preds, base_counts = self._predict_items(model, eval_rows, data)
            base_eval = {
                "preds": base_preds,
                "counts": base_counts,
                "head_untrained": head_untrained,
            }
            # Epoch-0 baseline entry for SCR-04 chart reference
            if data.input_kind == "pair":
                base_val_metric = sum(base_preds) / max(1, len(base_preds))
                history.append({"epoch": 0, "base_held_out_loss": round(base_val_metric, 5)})
            elif data.task == "regression":
                truth_r = [float(it.target) for it in eval_rows]
                base_comp = compare_regression(
                    truth_r, base_preds, base_preds, resamples=1, base_head_untrained=head_untrained
                )
                history.append({"epoch": 0, "base_rmse": base_comp.base_metrics["rmse"]})
            else:
                truth_c = [
                    str(it.label if data.input_kind == "image" else it.target) for it in eval_rows
                ]
                base_comp = compare_classification(
                    truth_c,
                    base_preds,
                    base_preds,
                    labels=data.classes,
                    resamples=1,
                    base_head_untrained=head_untrained,
                )
                history.append(
                    {
                        "epoch": 0,
                        "base_macro_f1": base_comp.base_metrics["macro_f1"],
                        "base_accuracy": base_comp.base_metrics["accuracy"],
                    }
                )
            self.ctx.emit(
                stage=STAGE,
                substage="base_eval",
                message=f"Evaluated base model on {len(eval_rows):,} held-out rows",
                metrics={k: v for k, v in history[-1].items() if isinstance(v, int | float | str)},
            )

        def loss_fn(m: Any, b: dict[str, Any]) -> Any:
            return m(**b).loss

        model.train()
        last_save = last_progress = time.monotonic()
        window: list[float] = []

        for epoch in range(position.epoch, config.epochs):
            order = list(range(len(data.train)))
            random.Random(f"adapter:{config.seed}:{epoch}").shuffle(order)
            batches = [
                order[i : i + config.batch_size] for i in range(0, len(order), config.batch_size)
            ]
            start_b = position.batch_idx if epoch == position.epoch else 0
            pending = 0
            for b_idx in range(start_b, len(batches)):
                chunk = [data.train[i] for i in batches[b_idx]]
                batch = self._collate(chunk, data)
                pending += 1
                last_of_epoch = b_idx == len(batches) - 1
                is_update = pending >= config.accumulate or last_of_epoch
                loss_val, grad_norm = adapter_train_step(
                    model,
                    optimizer,
                    loss_fn,
                    batch,
                    amp_dtype=amp_dtype,
                    grad_clip=config.grad_clip,
                    accumulate=config.accumulate,
                    is_update_step=is_update,
                )
                window.append(loss_val)
                if not is_update:
                    continue
                scheduler.step()
                pending = 0
                position = Position(epoch, b_idx + 1, position.updates + 1)
                now = time.monotonic()
                if now - last_progress >= PROGRESS_EVERY_S or position.updates == total_updates:
                    mean_loss = sum(window) / max(1, len(window))
                    anon = anon_mb()
                    self.peak_anon_mb = max(self.peak_anon_mb, anon)
                    reserved = (
                        torch.cuda.max_memory_reserved() / MB if self.device.type == "cuda" else 0.0
                    )
                    self.ctx.emit(
                        stage=STAGE,
                        substage="train",
                        message=f"Update {position.updates:,}/{total_updates:,} · "
                        f"loss {mean_loss:.4f}",
                        step=position.updates,
                        total=total_updates,
                        metrics={
                            "loss": round(mean_loss, 5),
                            "grad_norm": round(grad_norm, 4),
                            "learning_rate": float(optimizer.param_groups[0]["lr"]),
                            "vram_headroom_mb": round(cap_mb - reserved, 1),
                            "rss_anon_mb": round(anon, 1),
                            "epoch": epoch + 1,
                        },
                    )
                    window.clear()
                    last_progress = now

                if last_of_epoch:
                    ep_loss = round(sum(window) / len(window), 5) if window else round(loss_val, 5)
                    history.append({"epoch": epoch + 1, "train_loss": ep_loss})
                    position = Position(epoch + 1, 0, position.updates)

                req = self.ctx.stop_request()
                if req == "cancel":
                    raise JobCancelled(self.ctx.job_id)
                if req == "pause" or last_of_epoch or now - last_save >= config.checkpoint_every_s:
                    meta_path = _save_checkpoint(
                        self.folder,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        position=position,
                        config_hash_=self.hash,
                        history=history,
                        base_eval=base_eval,
                    )
                    size = (
                        meta_path.stat().st_size
                        + meta_path.with_suffix(".safetensors").stat().st_size
                    )
                    with Session(self.run.engine) as session, session.begin():
                        store.record_checkpoint(
                            session,
                            job_id=self.ctx.job_id,
                            lineage_id=self.lineage_id,
                            path=meta_path.relative_to(self.run.data_dir).as_posix(),
                            size=size,
                            global_step=position.updates,
                            epoch=position.epoch,
                        )
                    last_save = time.monotonic()
                if req == "pause":
                    self.record_partial(history)
                    self.ctx.emit(
                        stage=STAGE,
                        substage="pause",
                        message=f"Paused at update {position.updates:,} of {total_updates:,}",
                        step=position.updates,
                        total=total_updates,
                    )
                    raise JobPaused(self.ctx.job_id)

        # Verify frozen base weights are byte-identical (RUN-1.12 / RUN-1.13 invariant)
        if not verify_base_weights_unchanged(
            model, attached.base_fingerprint, exclude_prefixes=attached.modules_to_save
        ):
            raise StratalError(
                "Frozen base model weights changed during adapter training.",
                suggested_action="Report this bug: base weights must remain untouched.",
            )

        # Evaluate adapter on the exact same held-out test split (EVAL-1.5)
        adapter_preds, adapter_counts = self._predict_items(model, eval_rows, data)
        if data.input_kind == "pair":
            comparison = compare_token_loss(
                base_eval["preds"],
                adapter_preds,
                token_counts=adapter_counts or base_eval.get("counts"),
            )
            primary_key = "held_out_loss"
            primary_val = float(comparison.adapter_metrics["held_out_loss"])
        elif data.task == "regression":
            truth_r = [float(it.target) for it in eval_rows]
            comparison = compare_regression(
                truth_r,
                base_eval["preds"],
                adapter_preds,
                base_head_untrained=bool(base_eval.get("head_untrained", False)),
            )
            primary_key = "test_rmse"
            primary_val = float(comparison.adapter_metrics["rmse"])
        else:
            truth_c = [
                str(it.label if data.input_kind == "image" else it.target) for it in eval_rows
            ]
            comparison = compare_classification(
                truth_c,
                base_eval["preds"],
                adapter_preds,
                labels=data.classes,
                base_head_untrained=bool(base_eval.get("head_untrained", False)),
            )
            primary_key = "test_macro_f1"
            primary_val = float(comparison.adapter_metrics["macro_f1"])

        metrics: dict[str, MetricValue] = {
            primary_key: round(primary_val, 6),
            "adapter_delta": comparison.delta,
            "adapter_improved": "true" if comparison.improved else "false",
            "trainable_parameters": attached.trainable_parameters,
            "frozen_parameters": attached.frozen_parameters,
            "updates": position.updates,
            "eval_rows": len(eval_rows),
            "peak_vram_reserved_mb": round(
                torch.cuda.max_memory_reserved() / MB if self.device.type == "cuda" else 0.0, 1
            ),
            "peak_anon_mb": round(max(self.peak_anon_mb, anon_mb()), 1),
        }
        if data.task == "classification":
            metrics["test_accuracy"] = float(comparison.adapter_metrics["accuracy"])

        version_id = self.register(model, attached, data, history, metrics, comparison)
        freed = self.remove_checkpoints()
        self.ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Registered {version_id}: adapter {int(metrics['adapter_bytes']) / MB:.2f} MB "
            f"on {self.base_model}; {comparison.primary_metric} delta {comparison.delta:+.4f}; "
            f"checkpoints removed ({freed / MB:.1f} MB)",
            metrics={**metrics, "model_version_id": version_id},
        )
        return StageResult(metrics={**metrics, "model_version_id": version_id})


def run_adapter(run: StageRun) -> StageResult:
    """Run one unified pretrained adapter fine-tune stage (RUN-1.12)."""
    config = AdapterConfig.model_validate(run.config)
    training = _AdapterRun(run, config)
    finished = training.already_registered()
    if finished is not None:
        return finished
    result = training.execute()
    try:
        import resource

        result.metrics["peak_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
    except ImportError:
        pass
    return result
