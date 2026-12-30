# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""The train stage: one training run, in one child process (RUN-1.1, ADR-0014).

It reads a labelled split version, builds a reference model, trains it on the
chosen device under the GPU lease and the VRAM cap, and reports live metrics at
most once a second (RUN-1.8). It writes a checkpoint after every epoch and
whenever ``checkpoint_every_s`` has passed (RUN-1.3). If the job's folder
already holds a checkpoint for the same config, as after a crash and a retry, it
resumes from there, replaying the rest of the epoch in the same order.

Every run belongs to a lineage (ADR-0015 rule 1). The first run of a lineage
saves its initial weights as the lineage's base before the first step; later
runs start from that base (REG-2.1). A pause records the run's version as
``partial``; at the end the trained weights go to ``registry/<lineage>/<version>/``,
the version becomes ``trained``, and only then are the checkpoints removed
(REG-1.1, REG-1.2, REG-2.6). A retry of a run that already registered its
weights returns that result without training again.

A table or a text is never loaded whole (NFR-2, ADR-0023): its preprocessing is fitted
in one streamed pass, its rows are written as compact files in the job's ``rows/``
folder and read a row at a time, and a table's one-hot columns are expanded per batch.
The files outlive a pause, a handoff or a wait, and are deleted when the run ends.
"""

import gc
import json
import math
import os
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
from sqlalchemy.orm import Session
from torch import nn
from torch.utils.data import DataLoader

from stratal.build.io import (
    IMAGE_CAPTION_DEFAULT_MAX_LEN,
    IMAGE_CAPTION_DEFAULT_SIZE,
    IMAGE_CAPTION_DEFAULT_VOCAB,
    TRAIN_VRAM_FRACTION,
    image_shape,
)
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import GraphSpecV2
from stratal.core.errors import CudaUnavailable, GpuOom, StratalError
from stratal.data import registry
from stratal.data.dataset_types import validate_image_caption, validate_labelled_images
from stratal.data.records import LABELLED_TEXT, TABULAR, schema_to_json
from stratal.db.models import Dataset
from stratal.eval import task_metrics
from stratal.label.models import ModelInfo
from stratal.mon.events import MetricValue, utc_now
from stratal.registry import store
from stratal.runtime.context import (
    JobCancelled,
    JobContext,
    JobPaused,
    StageHandoff,
    StageWaiting,
)
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.train import checkpoint as ckpt
from stratal.train import device, table_prep, table_stream, weights
from stratal.train.compact_rows import CompactRows, as_batch, expand_batch
from stratal.train.config import TrainConfig
from stratal.train.data import EpochOrder, LabelledImages, split_items
from stratal.train.memory import TrainingState, suggest_batch_size, training_oom_error
from stratal.train.reference import build_model, parameter_count
from stratal.train.table_input import graph_of, with_table_input

STAGE = "train"
PROGRESS_EVERY_S = 1.0
VRAM_FRACTION = TRAIN_VRAM_FRACTION
ROWS_DIR = "rows"
"""Beside ``checkpoints`` in the job's folder: the compact files (ADR-0023 rule 8)."""
ROWS_KEY = "rows.json"
"""What the compact files were made from; a resume reuses them only when it matches."""
TRIAL_RESULT = "result.json"
"""A finished trial's metrics and history, beside its weights (ADR-0018 rule 7)."""
"""The per-process cap (ADR-0006 rule 8)."""
MB = 2**20


@dataclass(frozen=True)
class TrainUnits:
    """The owner's units the stage calls (ADR-0012); tests pass fakes."""

    state: type[TrainingState] = TrainingState
    suggest: Callable[..., int | None] = suggest_batch_size
    oom_error: Callable[..., GpuOom] = training_oom_error


OWNER_UNITS = TrainUnits()


def _device(choice: str) -> str:
    if choice == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if choice == "gpu":
        raise CudaUnavailable(
            "The run asks for the GPU, but this worker has no CUDA device.",
            suggested_action="Start the GPU worker (docker compose --profile gpu up -d), "
            "or set device to cpu.",
        )
    return "cpu"


def _schedule(optimizer: torch.optim.Optimizer, config: TrainConfig, total_steps: int) -> Any:
    if config.schedule == "cosine":
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)),
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)


def _optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    """Over the trainable parameters only: frozen ones get no gradient, no weight decay and
    no optimizer state (ADR-0014 Addendum A rules 7 and 8)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    return torch.optim.Adam(params, lr=config.learning_rate, weight_decay=config.weight_decay)


def _head_prefix(model: nn.Module) -> str:
    """The state-dict prefix of the locked head: ``head.`` for a compiled graph (ADR-0017
    rule 8), the last ``Linear`` of a reference model's ``Sequential``."""
    if hasattr(model, "head"):
        return "head."
    last = [name for name, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    return last + "."


def _loader(
    dataset: Any,
    *,
    batch: int,
    sampler: Any,
    workers: int,
    cuda: bool,
    collate: Callable[[list[Any]], Any] | None = None,
) -> DataLoader:
    # Its own generator, so creating the loader never draws from the global random
    # state, which a checkpoint restores exactly (ADR-0014 rule 5).
    return DataLoader(
        dataset,
        batch_size=batch,
        sampler=sampler,
        num_workers=workers,
        pin_memory=cuda,
        generator=torch.Generator().manual_seed(0),
        collate_fn=collate,
    )


class _Run:
    """The state of one training run, between the setup and the loop."""

    def __init__(self, run: StageRun, config: TrainConfig, units: TrainUnits) -> None:
        self.run = run
        self.ctx: JobContext = run.ctx
        self.config = config
        self.units = units
        self.hash = config_hash(config.model_dump(mode="json"))
        self.folder = ckpt.checkpoint_dir(run.data_dir, run.ctx.job_id)
        self.rows_dir = self.folder.parent / ROWS_DIR
        """A table's or text's compact files (ADR-0023 rule 8): kept across a pause, a
        handoff or a wait, deleted when the run ends."""
        self.collate: Callable[[Any], Any] | None = None
        self.expand: Callable[[torch.Tensor], torch.Tensor] | None = None
        """A table's one-hot expansion (ADR-0023 rule 6), applied on the training device."""
        """A table's collate step, which expands one-hot columns; ``None`` otherwise."""
        self.trial: Any = None
        """For an ``hpo_trial`` job: its link to the study (ADR-0018 rules 5 to 7)."""
        self.parent: Any = None
        """For a fine-tune: the trained version it starts from (RUN-1.10, ADR-0014 Addendum A)."""
        self.parent_val_loss: float | None = None
        """The parent's val loss when this run validates on the parent's own split with its
        own head: what epoch 0 must equal (RUN-1.10.AC1)."""
        self.frozen: list[nn.Module] = []
        self.parent_id: str | None = None
        """The version this run's version names as parent: ``init_from``, else the base."""
        self.builder_attached: Any = None
        """For RUN-1.13 opt-in builder LoRA: the AttachedAdapter wrapping the parent model."""
        self.base_test_preds: tuple[list[Any], list[Any]] | None = None
        """For RUN-1.13 + EVAL-1.5: (truth, base_preds) captured before step 1 on test split."""
        self.v2_spec: GraphSpecV2 | None = (
            config.model.graph if isinstance(config.model.graph, GraphSpecV2) else None
        )
        self.v2_inputs: dict[str, Shape] | None = None
        self.caption_vocab: Any = None
        self.lm_tokenizer_meta: dict[str, Any] | None = None
        self.lm_ctx_len: int = 256
        if run.spec.get("kind") == "hpo_trial":
            from stratal.hpo.trial import TrialLink

            self.trial = TrialLink(run.engine, run.data_dir, run.ctx.job_id, run.spec)

    # ------------------------------------------------------------------ setup
    def prepare(self) -> None:
        version_id = self.run.input_version_id
        if version_id is None:
            raise StratalError("The train stage was given no dataset version.")
        self.prep: table_prep.TablePrep | None = None
        self.table_schema: Any = None
        self.task = "classification"
        self.noun = "images"
        with Session(self.run.engine) as session:
            version, manifest = registry.manifest_for(session, self.run.data_dir, version_id)
            if self.config.init_from is not None:
                self._check_parent(session, version)
            dataset = session.get(Dataset, version.dataset_id)
            assert dataset is not None
            self.dataset_id, self.dataset_slug = dataset.id, dataset.slug
            self.dtype = version.dtype
            if self.dtype not in (TABULAR, LABELLED_TEXT, "text_corpus"):
                rows = list(registry.load_version(session, self.run.data_dir, version_id))
        if self.dtype == TABULAR:
            self._prepare_table(manifest)
        elif self.dtype == LABELLED_TEXT:
            self._prepare_text(manifest)
        elif self.dtype == "text_corpus":
            self._prepare_lm_corpus(manifest)
        elif self.dtype == "image_caption":
            self._prepare_image_caption(rows)
        elif self.dtype == "parallel_text":
            self._prepare_parallel_text(rows, manifest)
        else:
            self._prepare_images(rows)
        if self.v2_spec is not None and self.v2_inputs is None:
            only = next(iter(self.v2_spec.inputs))
            self.v2_inputs = {only: self.input}
        if len(self.train) == 0 or len(self.val) == 0:
            raise StratalError(
                f"{version_id} has {len(self.train)} train and {len(self.val)} val rows; "
                "training needs both.",
                suggested_action="Train on a version with train and val rows.",
            )
        self.outputs = len(self.classes) if self.task == "classification" else 1
        self.device = _device(self.config.device)
        # A table's or text's row is a slice of a mapped file: no decoding to spread over
        # worker processes, unlike an image (ADR-0023 rule 5).
        compact = self.dtype in (TABULAR, LABELLED_TEXT, "text_corpus")
        default_workers = 0 if compact else 4 if self.device == "cuda" else 1
        self.workers = (
            self.config.loader_workers
            if self.config.loader_workers is not None
            else default_workers
        )
        self.steps_per_epoch = math.ceil(len(self.train) / self.config.batch_size)
        self.total_steps = self.steps_per_epoch * self.config.epochs

    def _check_parent(self, session: Session, version: Any) -> None:
        """The fine-tune's checks again, as the API ran them (ADR-0014 Addendum A rule 4):
        the parent may have lost its weights, or the request skipped the API."""
        from stratal.train import finetune

        fine = finetune.check(
            session, self.run.engine, self.run.data_dir, config=self.config, version=version
        )
        finetune.refuse(fine)
        self.parent = fine.parent.version
        metrics = fine.parent.version.metrics or {}
        same_split = fine.parent.version.dataset_version_id == version.version_id
        if same_split and not self.config.reset_head and "val_loss" in metrics:
            self.parent_val_loss = float(metrics["val_loss"])

    def _prepare_image_caption(self, rows: list[dict[str, Any]]) -> None:
        """Prepare an ``image_caption`` split for multi-input v2 training (BUILD-2.5.AC1)."""
        from stratal.storage.manifest import STATUS_ACCEPTED
        from stratal.train.multi_loss import (
            CaptionVocab,
            ClipCaptionTokenizer,
            ImageCaptionDataset,
        )

        version_id = self.run.input_version_id
        blobs = BlobStore(self.run.data_dir)
        report = validate_image_caption(rows, blobs.exists)
        if not report.is_valid:
            raise StratalError(
                f"{len(report.problems):,} rows of {version_id} fail the image-caption "
                f"schema: {report.by_reason()}.",
                suggested_action="Run the pipeline again from ingest; files may be missing.",
            )
        spec = self.v2_spec
        if spec is None:
            raise StratalError("Image-caption training requires a v2 graph spec.")

        image_key = next(
            (k for k, v in spec.inputs.items() if v.kind == "image" or v.source == "image"),
            "image",
        )
        caption_key = next(
            (k for k, v in spec.inputs.items() if v.kind == "tokens" or v.source == "caption"),
            "caption",
        )
        img_inp = spec.inputs.get(image_key)
        cap_inp = spec.inputs.get(caption_key)
        if img_inp is not None and img_inp.dims is not None and len(img_inp.dims) == 3:
            h, w = int(img_inp.dims[1]), int(img_inp.dims[2])
        else:
            h = w = IMAGE_CAPTION_DEFAULT_SIZE
        max_len = (
            int(cap_inp.dims[0])
            if cap_inp is not None and cap_inp.dims is not None and len(cap_inp.dims) >= 1
            else IMAGE_CAPTION_DEFAULT_MAX_LEN
        )
        vocab_limit = (
            int(cap_inp.vocab)
            if cap_inp is not None and cap_inp.vocab is not None
            else IMAGE_CAPTION_DEFAULT_VOCAB
        )

        accepted = sorted(
            (r for r in rows if r.get("status") == STATUS_ACCEPTED and r.get("split")),
            key=lambda r: str(r["row_key"]),
        )
        by_split: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
        for row in accepted:
            sha = str(row.get("derived_sha256") or row["sha256"])
            by_split.setdefault(str(row["split"]), []).append(
                (blobs.path_for(sha), str(row["caption"]))
            )

        tok: CaptionVocab | ClipCaptionTokenizer | None = None
        if cap_inp is None or cap_inp.vocab is None or cap_inp.vocab >= 49_408:
            tok = ClipCaptionTokenizer.try_load(self.run.data_dir, vocab_limit=vocab_limit)
        if tok is None:
            tok = CaptionVocab.fit((cap for _, cap in by_split["train"]), max_vocab=vocab_limit)
        self.caption_vocab = tok
        self.classes = []
        self.task = "multi_output"
        self.noun = "pairs"
        self.train = ImageCaptionDataset(
            by_split["train"],
            image_size=(h, w),
            max_len=max_len,
            vocab=tok,
            image_key=image_key,
            caption_key=caption_key,
        )
        self.val = ImageCaptionDataset(
            by_split["val"],
            image_size=(h, w),
            max_len=max_len,
            vocab=tok,
            image_key=image_key,
            caption_key=caption_key,
        )
        self.test = ImageCaptionDataset(
            by_split["test"],
            image_size=(h, w),
            max_len=max_len,
            vocab=tok,
            image_key=image_key,
            caption_key=caption_key,
        )
        self.shape = (3, h, w)
        self.input = Shape("image", self.shape)
        self.v2_inputs = {
            image_key: Shape("image", (3, h, w)),
            caption_key: Shape("tokens", (max_len,), vocab=tok.size),
        }

    def _prepare_parallel_text(self, rows: list[dict[str, Any]], manifest: Path) -> None:
        """Prepare a ``parallel_text`` split for v2 encdec / free-form training (ADR-0029 A)."""
        import json as _json

        from stratal.build.io import PARALLEL_TEXT_DEFAULT_MAX_LEN, PARALLEL_TEXT_DEFAULT_VOCAB
        from stratal.storage.manifest import STATUS_ACCEPTED, read_metadata
        from stratal.train.multi_loss import (
            CaptionVocab,
            MarianPairTokenizer,
            ParallelTextDataset,
        )

        spec = self.v2_spec
        if spec is None:
            raise StratalError("Parallel-text builder training requires a v2 graph spec.")

        keys = list(spec.inputs.keys())
        src_key = next(
            (
                k
                for k, v in spec.inputs.items()
                if v.source == "source" or "src" in k or "source" in k
            ),
            keys[0] if keys else "source",
        )
        tgt_key = next(
            (
                k
                for k, v in spec.inputs.items()
                if k != src_key and (v.source == "target" or "tgt" in k or "target" in k)
            ),
            keys[1] if len(keys) > 1 else "target",
        )
        src_inp = spec.inputs.get(src_key)
        tgt_inp = spec.inputs.get(tgt_key)
        src_max_len = (
            int(src_inp.dims[0])
            if src_inp is not None and src_inp.dims is not None and len(src_inp.dims) >= 1
            else PARALLEL_TEXT_DEFAULT_MAX_LEN
        )
        tgt_max_len = (
            int(tgt_inp.dims[0])
            if tgt_inp is not None and tgt_inp.dims is not None and len(tgt_inp.dims) >= 1
            else PARALLEL_TEXT_DEFAULT_MAX_LEN
        )
        vocab_limit = int(
            (tgt_inp.vocab if tgt_inp is not None and tgt_inp.vocab is not None else None)
            or (src_inp.vocab if src_inp is not None and src_inp.vocab is not None else None)
            or PARALLEL_TEXT_DEFAULT_VOCAB
        )

        accepted = sorted(
            (r for r in rows if r.get("status") == STATUS_ACCEPTED and r.get("split")),
            key=lambda r: str(r["row_key"]),
        )
        by_split: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
        for row in accepted:
            raw_rec = row.get("record")
            if isinstance(raw_rec, str):
                rec = _json.loads(raw_rec)
            elif isinstance(raw_rec, dict):
                rec = raw_rec
            else:
                continue
            src_s = str(rec.get("source", ""))
            tgt_s = str(rec.get("target", ""))
            by_split.setdefault(str(row["split"]), []).append((src_s, tgt_s))

        meta = read_metadata(manifest)
        raw_langs = meta.get("stratal.languages")
        langs: tuple[str, str] | None = None
        if isinstance(raw_langs, str) and ">" in raw_langs:
            s_code, t_code = raw_langs.split(">", 1)
            langs = (s_code.strip(), t_code.strip())

        tok: CaptionVocab | MarianPairTokenizer | None = MarianPairTokenizer.try_load(
            self.run.data_dir, langs, vocab_limit=vocab_limit
        )
        if tok is None:
            all_train_texts = [t for pair in by_split["train"] for t in pair]
            tok = CaptionVocab.fit(all_train_texts, max_vocab=vocab_limit)
        self.caption_vocab = tok
        self.classes = []
        self.task = "multi_output"
        self.noun = "pairs"
        self.train = ParallelTextDataset(
            by_split["train"],
            src_max_len=src_max_len,
            tgt_max_len=tgt_max_len,
            vocab=tok,
            src_key=src_key,
            tgt_key=tgt_key,
        )
        self.val = ParallelTextDataset(
            by_split["val"],
            src_max_len=src_max_len,
            tgt_max_len=tgt_max_len,
            vocab=tok,
            src_key=src_key,
            tgt_key=tgt_key,
        )
        self.test = ParallelTextDataset(
            by_split["test"],
            src_max_len=src_max_len,
            tgt_max_len=tgt_max_len,
            vocab=tok,
            src_key=src_key,
            tgt_key=tgt_key,
        )
        self.v2_inputs = {
            src_key: Shape("tokens", (src_max_len,), vocab=vocab_limit),
            tgt_key: Shape("tokens", (tgt_max_len,), vocab=vocab_limit),
        }
        self.input = Shape("tokens", (src_max_len,), vocab=vocab_limit)

    def _prepare_lm_corpus(self, manifest: Path) -> None:
        """Prepare packed uint32 token windows from a ``train_tokenizer`` version (RUN-1.16)."""
        from stratal.train.lm_data import load_lm_datasets

        spec = self.v2_spec
        if spec is None:
            raise StratalError("Language modeling training requires a v2 graph spec.")
        in_key = next(iter(spec.inputs))
        out_key = next(iter(spec.outputs))
        inp_def = spec.inputs[in_key]
        ctx_len = (
            int(inp_def.dims[0]) if inp_def.dims is not None and len(inp_def.dims) >= 1 else None
        )
        train_ds, val_ds, test_ds, tok_meta = load_lm_datasets(
            manifest,
            self.run.data_dir,
            ctx_len=ctx_len,
            input_name=in_key,
            output_name=out_key,
        )
        vocab = int(tok_meta["actual_vocab_size"])
        resolved_ctx = train_ds.ctx_len
        self.lm_tokenizer_meta = tok_meta
        self.lm_ctx_len = resolved_ctx
        self.classes = []
        self.task = "language_modeling"
        self.noun = "windows"
        self.train = train_ds
        self.val = val_ds
        self.test = test_ds
        shape = Shape("tokens", (resolved_ctx,), vocab=vocab)
        self.v2_inputs = {in_key: shape}
        self.input = shape

    def _prepare_images(self, rows: list[dict[str, Any]]) -> None:
        version_id = self.run.input_version_id
        blobs = BlobStore(self.run.data_dir)
        report = validate_labelled_images(rows, blobs.exists)
        if not report.is_valid:
            raise StratalError(
                f"{len(report.problems):,} rows of {version_id} fail the labelled-images "
                f"schema: {report.by_reason()}.",
                suggested_action="Run the pipeline again from ingest; the files may have "
                "been removed from the data folder.",
            )
        items = split_items(rows, blobs)
        self.classes = items.classes
        self.train = LabelledImages(items.by_split.get("train", []))
        self.val = LabelledImages(items.by_split.get("val", []))
        self.test = LabelledImages(items.by_split.get("test", []))
        self.shape = cast(tuple[int, int, int], image_shape(rows).dims)  # one rule with the builder
        self.input = Shape("image", self.shape)

    def _compact_files(
        self, key: dict[str, Any], write: Callable[[str], table_stream.CompactFile]
    ) -> dict[str, table_stream.CompactFile]:
        """The three splits' compact files: reused when a paused or handed-off run made
        them from the same input (``key``), else written (ADR-0023 rule 8)."""
        recorded = self.rows_dir / ROWS_KEY
        if recorded.is_file():
            kept = json.loads(recorded.read_text(encoding="utf-8"))
            kept_files = {
                split: table_stream.CompactFile(
                    Path(f["inputs"]),
                    Path(f["targets"]),
                    f["rows"],
                    f["width"],
                    f["input_type"],
                    f["target_type"],
                )
                for split, f in kept.get("files", {}).items()
            }
            if kept.get("key") == key and all(
                f.inputs.is_file() and f.targets.is_file() for f in kept_files.values()
            ):
                self.ctx.emit(
                    stage=STAGE,
                    substage="prepare",
                    message="Reusing the encoded rows from before the pause",
                    metrics={"encoded_rows": sum(f.rows for f in kept_files.values())},
                )
                return kept_files
        self.remove_rows()
        started = time.monotonic()
        self.ctx.emit(stage=STAGE, substage="prepare", message="Encoding rows")
        files: dict[str, table_stream.CompactFile] = {}
        for split in ("train", "val", "test"):
            files[split] = write(split)
        size = sum(f.inputs.stat().st_size + f.targets.stat().st_size for f in files.values())
        record = {
            "key": key,
            "files": {
                split: {
                    "inputs": str(f.inputs),
                    "targets": str(f.targets),
                    "rows": f.rows,
                    "width": f.width,
                    "input_type": f.input_type,
                    "target_type": f.target_type,
                }
                for split, f in files.items()
            },
        }
        partial_key = recorded.with_name(ROWS_KEY + ".part")
        partial_key.write_text(json.dumps(record), encoding="utf-8")
        os.replace(partial_key, recorded)
        self.ctx.emit(
            stage=STAGE,
            substage="prepare",
            message="Encoded rows: "
            + " · ".join(f"{split} {f.rows:,}" for split, f in files.items())
            + f" ({size / MB:.1f} MB, {time.monotonic() - started:.0f} s)",
            metrics={
                "encoded_rows": sum(f.rows for f in files.values()),
                "encoded_mb": round(size / MB, 1),
                "encode_s": round(time.monotonic() - started, 1),
            },
        )
        return files

    def remove_rows(self) -> None:
        """Delete the compact files (ADR-0023 rule 8)."""
        shutil.rmtree(self.rows_dir, ignore_errors=True)

    def _prepare_table(self, manifest: Any) -> None:
        """A table: the fitted encoding from train (ADR-0019 rules 12 to 14, ML-1.3), fitted
        in one streamed pass and written as compact files read a row at a time (NFR-2,
        ADR-0023): the table is never in memory."""
        from stratal.data.records import table_schema_of

        self.table_schema = table_schema_of(manifest)
        started = time.monotonic()
        self.ctx.emit(stage=STAGE, substage="prepare", message="Fitting the preprocessing")
        fitted = table_stream.fit_streamed(manifest)
        self.ctx.emit(
            stage=STAGE,
            substage="prepare",
            message=f"Fitted the preprocessing on the train split "
            f"({time.monotonic() - started:.0f} s)",
            metrics={"fit_s": round(time.monotonic() - started, 1)},
        )
        prep: table_prep.TablePrep = fitted
        if self.parent is not None:
            # The weights were learnt for the parent's scaling and encoding: keep them, a
            # deliberate exception to ML-1.3 (ADR-0014 Addendum A rule 5). Only a reset
            # head takes this split's classes and target scale.
            from stratal.train.finetune import parent_table_prep

            theirs = parent_table_prep(self.run.data_dir, self.parent)
            prep = (
                replace(
                    theirs,
                    classes=fitted.classes,
                    target_mean=fitted.target_mean,
                    target_std=fitted.target_std,
                )
                if self.config.reset_head
                else theirs
            )
        self.prep = prep
        self.task = prep.task
        self.classes = list(prep.classes)
        self.noun = "rows"
        key = {"version": self.run.input_version_id, "prep": prep.to_json()}
        files = self._compact_files(
            key, lambda split: table_stream.encode_compact(prep, manifest, split, self.rows_dir)
        )
        self.train, self.val, self.test = (CompactRows(files[s]) for s in ("train", "val", "test"))
        self.collate = as_batch
        self.expand = partial(expand_batch, prep)
        self.input = Shape("vector", (prep.width,))
        self.shape = self.input.dims

    def _prepare_text(self, manifest: Any) -> None:
        """Token IDs from the tokenize stage, L and the vocabulary from its metadata
        (ADR-0019 rules 9 and 12), written as compact files read a row at a time (NFR-2,
        ADR-0023 rule 7)."""
        from stratal.data.tokenize import vocab_of
        from stratal.storage.manifest import iter_rows

        vocab = vocab_of(manifest)
        if vocab is None:
            raise StratalError(
                f"{self.run.input_version_id} has no vocabulary; texts train on a tokenize "
                "version.",
                suggested_action="Run the labelled-text pipeline through its tokenize stage.",
            )
        length, size = int(vocab["max_length"]), int(vocab["size"])
        # The classes of every accepted row with a split, as before; one streamed pass.
        labels = {
            str(r["label"])
            for r in iter_rows(manifest, columns=["status", "split", "label"], batch_size=20_000)
            if r["status"] == "accepted" and r["split"]
        }
        self.classes = sorted(labels)
        self.noun = "texts"
        key = {"version": self.run.input_version_id, "length": length, "classes": self.classes}
        files = self._compact_files(
            key,
            lambda split: table_stream.encode_tokens_compact(
                manifest, split, self.rows_dir, length=length, classes=self.classes
            ),
        )
        self.train, self.val, self.test = (CompactRows(files[s]) for s in ("train", "val", "test"))
        self.collate = as_batch
        self.input = Shape("tokens", (length,), vocab=size)
        self.shape = self.input.dims

    # ------------------------------------------------------------------ the run
    def execute(self) -> StageResult:
        started = time.monotonic()
        config = self.config
        self.choice: device.DeviceChoice | None = None
        if config.device == "auto" and self.v2_spec is None:
            self._choose_device()
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        if config.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        model_input: Any = self.v2_inputs if self.v2_inputs is not None else self.input
        model = with_table_input(build_model(config.model, model_input, self.outputs), self.prep)
        self.parameters = parameter_count(model)
        if self.parent is not None:
            model = self._start_from_parent(model)
        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=f"Training {config.model.display} ({self.parameters / 1e6:.2f} M parameters) "
            f"on the {'GPU' if self.device == 'cuda' else 'CPU'} · {len(self.train):,} "
            f"{self.noun} · {self.task} · "
            f"{config.epochs} epochs · batch {config.batch_size}",
            metrics={
                "parameters": self.parameters,
                "device": "gpu" if self.device == "cuda" else "cpu",
                "train_rows": len(self.train),
                "val_rows": len(self.val),
                "classes": len(self.classes),
                "loader_workers": self.workers,
                "compact_rows": isinstance(self.train, CompactRows),
            },
        )
        self._attach_lineage(model)
        if self.device != "cuda":
            optimizer = _optimizer(model, config)
            return self._with_choice(self._train(model, optimizer, started))

        from stratal.label.hf import TorchGpu
        from stratal.label.vram import VramManager

        with gpu_lease(self.run.engine, holder=f"{self.ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            manager = VramManager(TorchGpu(), sink=self.ctx, stage=STAGE)
            estimate = self.parameters * 16 / MB + 256  # weights, grads, Adam's two; context
            info = ModelInfo(
                config.model.display,
                f"algorithm-{config.algorithm_version}",
                config.model.display,
                "fp32",
            )

            # The manager must hold the only reference, so close() can free it (RUN-1.4).
            holder = [model]
            del model

            def load() -> TrainingState:
                on_card = holder.pop().to("cuda")
                return self.units.state(on_card, _optimizer(on_card, config), info=info)

            state = manager.load(load, name=config.model.display, estimate_mb=estimate)
            result = self._with_choice(self._train(state.model, state.optimizer, started))
            del state  # the manager now holds the only reference (RUN-1.4)
            manager.unload()  # proves the card is back at its baseline, or warns (BUG5)
            return result

    def _train(
        self, model: nn.Module, optimizer: torch.optim.Optimizer, started: float
    ) -> StageResult:
        if self.v2_spec is not None:
            return self._train_v2(model, optimizer, started)
        config, ctx = self.config, self.ctx
        cuda = self.device == "cuda"
        scheduler = _schedule(optimizer, config, self.total_steps)
        state = ckpt.Checkpoint(ckpt.Position(0, 0, 0), self.hash)
        found = ckpt.latest(self.folder)
        if found is not None:
            loaded = ckpt.load(found)
            if loaded.checkpoint.config_hash == self.hash:
                ckpt.restore(loaded, model=model, optimizer=optimizer, scheduler=scheduler)
                state = loaded.checkpoint
                p = state.position
                ctx.emit(
                    stage=STAGE,
                    substage="resume",
                    message=f"Resuming from checkpoint: epoch {p.epoch + 1}/{config.epochs}, "
                    f"step {p.batches_done}/{self.steps_per_epoch}",
                    metrics={"resumed_at_step": p.global_step, "resumed_epoch": p.epoch + 1},
                )
            else:
                ctx.emit(
                    stage=STAGE,
                    level="WARN",
                    message=f"Ignoring checkpoint {found.stem}: it was made with another config",
                )
        regression = self.task == "regression"
        loss_fn: nn.Module = nn.MSELoss() if regression else nn.CrossEntropyLoss()
        if self.parent is not None and not state.history and state.position.global_step == 0:
            state = ckpt.Checkpoint(state.position, self.hash, [self._epoch_zero(model, loss_fn)])
        if (
            self.builder_attached is not None
            and len(self.test) > 0
            and self.base_test_preds is None
        ):
            with model.disable_adapter():
                self.base_test_preds = self._predict(model, self.test)
        self._train_mode(model)
        last_checkpoint = time.monotonic()
        checkpoint_bytes = 0
        position = state.position
        global_step = position.global_step

        for epoch in range(position.epoch, config.epochs):
            first = position.batches_done if epoch == position.epoch else 0
            sampler = EpochOrder(
                len(self.train), seed=config.seed, epoch=epoch, start=first * config.batch_size
            )
            loader = _loader(
                self.train,
                batch=config.batch_size,
                sampler=sampler,
                workers=self.workers,
                cuda=cuda,
                collate=self.collate,
            )
            window_start, window_steps, window_samples = time.monotonic(), 0, 0
            loss_sum = torch.zeros((), device=self.device)
            correct = torch.zeros((), device=self.device, dtype=torch.long)
            seen = 0
            grad_norm = torch.zeros((), device=self.device)
            for batch_index, (x, y) in enumerate(loader, start=first):
                self._stop_if_asked(model, optimizer, scheduler, state, position)
                x = self._on_device(x, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                out_of_memory = False
                try:
                    logits = model(x)
                    loss = loss_fn(logits.squeeze(1) if regression else logits, y)
                    loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
                    optimizer.step()  # Adam's state is allocated on the first step
                except torch.cuda.OutOfMemoryError:
                    out_of_memory = True
                if out_of_memory:
                    # Outside the except block, so the traceback no longer holds the failed
                    # step's tensors; dropping these frees the rest before _oom measures.
                    x = y = logits = loss = None
                    raise self._oom(optimizer) from None
                scheduler.step()
                global_step += 1
                loss_sum += loss.detach() * len(y)
                if not regression:
                    correct += (logits.detach().argmax(1) == y).sum()
                seen += len(y)
                window_steps += 1
                window_samples += len(y)
                position = ckpt.Position(epoch, batch_index + 1, global_step)
                now = time.monotonic()
                last_of_epoch = batch_index + 1 == self.steps_per_epoch
                if now - window_start >= PROGRESS_EVERY_S or last_of_epoch:
                    elapsed = max(now - window_start, 1e-9)
                    ctx.emit(
                        stage=STAGE,
                        substage="train",
                        message=f"Epoch {epoch + 1}/{config.epochs} · step "
                        f"{batch_index + 1}/{self.steps_per_epoch} · {config.model.display} · "
                        f"bs={config.batch_size} · lr {scheduler.get_last_lr()[0]:.1e} · fp32",
                        step=global_step,
                        total=self.total_steps,
                        metrics={
                            "epoch": epoch + 1,
                            "loss": round(float(loss_sum) / seen, 5),
                            **self._train_score(float(loss_sum) / seen, int(correct) / seen),
                            "learning_rate": round(scheduler.get_last_lr()[0], 8),
                            "grad_norm": round(float(grad_norm), 5),
                            "step_ms": round(1000 * elapsed / window_steps, 2),
                            "samples_per_s": round(window_samples / elapsed, 1),
                        },
                    )
                    window_start, window_steps, window_samples = now, 0, 0
                if not last_of_epoch and now - last_checkpoint >= config.checkpoint_every_s:
                    state = ckpt.Checkpoint(position, self.hash, state.history)
                    checkpoint_bytes = self._save(model, optimizer, scheduler, state)
                    last_checkpoint = time.monotonic()

            val_loss, val_score = self._evaluate(model, loss_fn)
            train_loss = float(loss_sum) / max(seen, 1)
            score_name = "rmse" if regression else "accuracy"
            train_score = self._rmse(train_loss) if regression else int(correct) / max(seen, 1)
            record = {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 5),
                f"train_{score_name}": round(train_score, 5),
                "val_loss": round(val_loss, 5),
                f"val_{score_name}": round(val_score, 5),
            }
            position = ckpt.Position(epoch + 1, 0, global_step)
            state = ckpt.Checkpoint(position, self.hash, [*state.history, record])
            ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Epoch {epoch + 1}/{config.epochs}: val loss {val_loss:.4f} · "
                + (
                    f"val RMSE {val_score:.4g}"
                    if regression
                    else f"val accuracy {100 * val_score:.1f}%"
                ),
                metrics=dict(record),
            )
            checkpoint_bytes = self._save(model, optimizer, scheduler, state)
            last_checkpoint = time.monotonic()
            if self.trial is not None:
                stop = self.trial.after_epoch(epoch + 1, record, last=epoch + 1 == config.epochs)
                if stop is not None:
                    return self._pruned(stop, record, epoch + 1, started)

        last = state.history[-1] if state.history else {}
        metrics: dict[str, MetricValue] = {
            "epochs": config.epochs,
            "steps": global_step,
            "parameters": self.parameters,
            "device": "gpu" if cuda else "cpu",
            "val_loss": last.get("val_loss", 0.0),
            "train_loss": last.get("train_loss", 0.0),
            "checkpoint_bytes": checkpoint_bytes,
            "seconds": round(time.monotonic() - started, 1),
        }
        if not regression:
            metrics["val_accuracy"] = last.get("val_accuracy", 0.0)
        # A trial never sees the test split (ADR-0018 rule 8): its study tests the best once.
        scores, detail = self._final_scores(model, ("val",) if self.trial else ("val", "test"))
        metrics.update(scores)
        if cuda:
            metrics["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / MB, 1)
            metrics["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / MB, 1)
        if self.builder_attached is not None:
            from stratal.train.adapter_core import verify_base_weights_unchanged

            if not verify_base_weights_unchanged(
                model,
                self.builder_attached.base_fingerprint,
                exclude_prefixes=self.builder_attached.modules_to_save,
            ):
                raise StratalError(
                    "Frozen parent base weights changed during builder LoRA training "
                    "(RUN-1.13.AC2).",
                    suggested_action="Report this bug: base weights must remain byte-identical.",
                )
            metrics["trainable_parameters"] = self.builder_attached.trainable_parameters
            metrics["frozen_parameters"] = self.builder_attached.frozen_parameters
        version_id = self._register(model, state.history, metrics, detail)
        freed = self._remove_checkpoints()
        if self.trial is not None:
            value = self.trial.complete(last)
            ctx.emit(
                stage=STAGE,
                substage="finish",
                message=f"Trial {self.trial.number} complete: {self.trial.objective} "
                f"{value:.4g}; its weights wait for the study's next step; checkpoints "
                f"removed ({freed / MB:.1f} MB)",
                metrics={"trial": self.trial.number, "value": value},
            )
            return StageResult(metrics=metrics)
        ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Run complete: registered {version_id}; checkpoints removed "
            f"({freed / MB:.1f} MB)",
            metrics={"model_version_id": version_id},
        )
        return StageResult(metrics=metrics)

    def _v2_batch_on_device(
        self, batch: Any, *, non_blocking: bool = False
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        assert self.v2_spec is not None
        raw_x, raw_y = batch
        if isinstance(raw_x, dict):
            x_dict = {k: v.to(self.device, non_blocking=non_blocking) for k, v in raw_x.items()}
            bsz = int(next(iter(x_dict.values())).shape[0])
        else:
            only = next(iter(self.v2_spec.inputs))
            t = self._on_device(raw_x, non_blocking=non_blocking)
            x_dict = {only: t}
            bsz = int(t.shape[0])
        if isinstance(raw_y, dict):
            y_dict = {k: v.to(self.device, non_blocking=non_blocking) for k, v in raw_y.items()}
        else:
            yt = raw_y.to(self.device, non_blocking=non_blocking)
            y_dict = {o.target: yt for o in self.v2_spec.outputs.values()}
        return x_dict, y_dict, bsz

    def _train_v2(
        self, model: nn.Module, optimizer: torch.optim.Optimizer, started: float
    ) -> StageResult:
        """Multi-input, multi-output weighted-loss training loop (BUILD-2.9, ADR-0029 §5)."""
        from stratal.train.multi_loss import compute_multi_loss

        assert self.v2_spec is not None
        spec = self.v2_spec
        config, ctx = self.config, self.ctx
        cuda = self.device == "cuda"
        is_lm = self.lm_tokenizer_meta is not None

        # Apply configured MoE aux_loss_weight to all TopKRouter layers (RUN-1.21)
        for mod in model.modules():
            if hasattr(mod, "aux_weight") and hasattr(mod, "last_expert_counts"):
                mod.aux_weight = config.aux_loss_weight

        accum = max(1, int(config.grad_accum_steps))
        opt_steps_total = max(1, math.ceil(self.total_steps / accum))
        if config.warmup_steps > 0:
            warmup = min(int(config.warmup_steps), opt_steps_total)

            def _lr_lambda(step: int) -> float:
                if step < warmup:
                    return float(step + 1) / float(max(1, warmup))
                if config.schedule == "constant":
                    return 1.0
                prog = float(step - warmup) / float(max(1, opt_steps_total - warmup))
                return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            scheduler: Any = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        else:
            scheduler = _schedule(optimizer, config, opt_steps_total)

        use_amp = cuda and config.precision in ("bf16", "fp16")
        if config.precision == "bf16" and cuda and not torch.cuda.is_bf16_supported():
            use_amp = False
        amp_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and config.precision == "fp16")

        state = ckpt.Checkpoint(ckpt.Position(0, 0, 0), self.hash)
        found = ckpt.latest(self.folder)
        if found is not None:
            loaded = ckpt.load(found)
            if loaded.checkpoint.config_hash == self.hash:
                ckpt.restore(loaded, model=model, optimizer=optimizer, scheduler=scheduler)
                state = loaded.checkpoint
                p = state.position
                ctx.emit(
                    stage=STAGE,
                    substage="resume",
                    message=f"Resuming from checkpoint: epoch {p.epoch + 1}/{config.epochs}, "
                    f"step {p.batches_done}/{self.steps_per_epoch}",
                    metrics={"resumed_at_step": p.global_step, "resumed_epoch": p.epoch + 1},
                )
        self._train_mode(model)
        last_checkpoint = time.monotonic()
        checkpoint_bytes = 0
        position = state.position
        global_step = position.global_step
        out_names = list(spec.outputs)
        sample_tok = self._load_lm_sample_tokenizer() if is_lm else None
        sample_prompt = self._resolve_sample_prompt(sample_tok) if sample_tok is not None else ""

        for epoch in range(position.epoch, config.epochs):
            first = position.batches_done if epoch == position.epoch else 0
            sampler = EpochOrder(
                len(self.train), seed=config.seed, epoch=epoch, start=first * config.batch_size
            )
            loader = _loader(
                self.train,
                batch=config.batch_size,
                sampler=sampler,
                workers=self.workers,
                cuda=cuda,
                collate=self.collate,
            )
            window_start, window_steps, window_samples = time.monotonic(), 0, 0
            loss_sum = 0.0
            per_out_sum: dict[str, float] = dict.fromkeys(out_names, 0.0)
            aux_sum = 0.0
            has_aux = False
            seen = 0
            grad_norm = torch.zeros((), device=self.device)
            optimizer.zero_grad(set_to_none=True)

            for batch_index, batch in enumerate(loader, start=first):
                at_accum_start = (batch_index - first) % accum == 0
                if at_accum_start:
                    self._stop_if_asked(model, optimizer, scheduler, state, position)
                x_dict, y_dict, bsz = self._v2_batch_on_device(batch, non_blocking=True)
                out_of_memory = False
                loss_res = None
                outputs = None
                last_of_epoch = batch_index + 1 == self.steps_per_epoch
                do_step = ((batch_index - first + 1) % accum == 0) or last_of_epoch
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        outputs = model(x_dict)
                        aux = getattr(model, "last_aux_loss", None)
                        loss_res = compute_multi_loss(spec, outputs, y_dict, aux_loss=aux)
                        scaled_loss = loss_res.total / accum
                    if scaler.is_enabled():
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    if do_step:
                        if scaler.is_enabled():
                            scaler.unscale_(optimizer)
                        clip_max = (
                            config.grad_clip_norm if config.grad_clip_norm > 0 else float("inf")
                        )
                        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip_max)
                        if scaler.is_enabled():
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                except torch.cuda.OutOfMemoryError:
                    out_of_memory = True
                if out_of_memory:
                    x_dict = y_dict = outputs = loss_res = None  # type: ignore[assignment]
                    raise self._oom(optimizer) from None
                assert loss_res is not None
                global_step += 1
                loss_sum += float(loss_res.total.detach()) * bsz
                for name in out_names:
                    per_out_sum[name] += float(loss_res.per_output[name].detach()) * bsz
                if loss_res.aux_loss is not None:
                    has_aux = True
                    aux_sum += float(loss_res.aux_loss.detach()) * bsz
                seen += bsz
                window_steps += 1
                window_samples += bsz
                position = ckpt.Position(epoch, batch_index + 1, global_step)
                now = time.monotonic()
                if now - window_start >= PROGRESS_EVERY_S or last_of_epoch:
                    elapsed = max(now - window_start, 1e-9)
                    mean_loss = loss_sum / seen
                    step_metrics: dict[str, MetricValue] = {
                        "epoch": epoch + 1,
                        "loss": round(mean_loss, 5),
                        **{f"loss_{n}": round(per_out_sum[n] / seen, 5) for n in out_names},
                        **({"loss_aux": round(aux_sum / seen, 5)} if has_aux else {}),
                        **{k: round(v, 5) for k, v in loss_res.metrics.items()},
                        "learning_rate": round(scheduler.get_last_lr()[0], 8),
                        "grad_norm": round(float(grad_norm), 5),
                        "step_ms": round(1000 * elapsed / window_steps, 2),
                        "samples_per_s": round(window_samples / elapsed, 1),
                    }
                    if is_lm:
                        step_metrics["perplexity"] = round(math.exp(min(mean_loss, 20.0)), 4)
                        step_metrics["tokens_per_s"] = round(
                            (window_samples * self.lm_ctx_len) / elapsed, 1
                        )
                    router_m = _collect_router_metrics(model)
                    if router_m:
                        step_metrics.update(router_m)
                    ctx.emit(
                        stage=STAGE,
                        substage="train",
                        message=f"Epoch {epoch + 1}/{config.epochs} · step "
                        f"{batch_index + 1}/{self.steps_per_epoch} · {config.model.display} · "
                        f"loss {mean_loss:.4f} · bs={config.batch_size}",
                        step=global_step,
                        total=self.total_steps,
                        metrics=step_metrics,
                    )
                    window_start, window_steps, window_samples = now, 0, 0
                if (
                    is_lm
                    and sample_tok is not None
                    and config.sample_every_steps > 0
                    and global_step % config.sample_every_steps == 0
                ):
                    self._emit_lm_sample(model, sample_tok, sample_prompt, global_step)
                if (
                    do_step
                    and not last_of_epoch
                    and now - last_checkpoint >= config.checkpoint_every_s
                ):
                    state = ckpt.Checkpoint(position, self.hash, state.history)
                    checkpoint_bytes = self._save(model, optimizer, scheduler, state)
                    last_checkpoint = time.monotonic()

            val_total, val_per_out, val_extra = self._evaluate_v2(model, self.val)
            train_total = loss_sum / max(seen, 1)
            record: dict[str, Any] = {
                "epoch": epoch + 1,
                "train_loss": round(train_total, 5),
                "val_loss": round(val_total, 5),
                **{f"train_loss_{n}": round(per_out_sum[n] / max(seen, 1), 5) for n in out_names},
                **{f"val_loss_{n}": round(val_per_out[n], 5) for n in out_names},
                **{f"val_{k}": round(v, 5) for k, v in val_extra.items()},
            }
            if is_lm:
                record.update(_lm_split_metrics(val_total, self.val, prefix="val_"))
            router_val = _collect_router_metrics(model)
            if router_val:
                record.update(router_val)
            position = ckpt.Position(epoch + 1, 0, global_step)
            state = ckpt.Checkpoint(position, self.hash, [*state.history, record])
            per_out_text = " · ".join(f"{n} {val_per_out[n]:.4f}" for n in out_names)
            ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Epoch {epoch + 1}/{config.epochs}: val loss {val_total:.4f} "
                f"({per_out_text})",
                metrics=dict(record),
            )
            checkpoint_bytes = self._save(model, optimizer, scheduler, state)
            last_checkpoint = time.monotonic()

        last = state.history[-1] if state.history else {}
        metrics: dict[str, MetricValue] = {
            "epochs": config.epochs,
            "steps": global_step,
            "parameters": self.parameters,
            "device": "gpu" if cuda else "cpu",
            "val_loss": last.get("val_loss", 0.0),
            "train_loss": last.get("train_loss", 0.0),
            **{f"val_loss_{n}": last.get(f"val_loss_{n}", 0.0) for n in out_names},
            "checkpoint_bytes": checkpoint_bytes,
            "seconds": round(time.monotonic() - started, 1),
        }
        if is_lm:
            if "val_perplexity" in last:
                metrics["val_perplexity"] = last["val_perplexity"]
            if "val_bpb" in last:
                metrics["val_bpb"] = last["val_bpb"]
        if len(self.test) > 0:
            test_total, test_per_out, test_extra = self._evaluate_v2(model, self.test)
            metrics["test_loss"] = round(test_total, 5)
            for n in out_names:
                metrics[f"test_loss_{n}"] = round(test_per_out[n], 5)
            for k, v in test_extra.items():
                metrics[f"test_{k}"] = round(v, 5)
            if is_lm:
                metrics.update(_lm_split_metrics(test_total, self.test, prefix="test_"))
        if cuda:
            metrics["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / MB, 1)
            metrics["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / MB, 1)
        extra_meta: dict[str, Any] = {"task": self.task}
        if is_lm and self.lm_tokenizer_meta is not None:
            extra_meta["tokenizer_sha256"] = self.lm_tokenizer_meta["sha256"]
            extra_meta["tokenizer_meta"] = self.lm_tokenizer_meta
            extra_meta["ctx_len"] = self.lm_ctx_len
        version_id = self._register(model, state.history, metrics, extra_meta)
        freed = self._remove_checkpoints()
        ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Run complete: registered {version_id}; checkpoints removed "
            f"({freed / MB:.1f} MB)",
            metrics={"model_version_id": version_id},
        )
        return StageResult(metrics=metrics)

    def _load_lm_sample_tokenizer(self) -> Any:
        if self.lm_tokenizer_meta is None:
            return None
        from stratal.data.tokenizer_stage import SampleTokenizer

        blob = BlobStore(self.run.data_dir).path_for(str(self.lm_tokenizer_meta["sha256"]))
        if not blob.is_file():
            return None
        return SampleTokenizer.from_json(blob.read_text(encoding="utf-8"))

    def _resolve_sample_prompt(self, tok: Any) -> str:
        if self.config.sample_prompt.strip():
            return self.config.sample_prompt.strip()
        if len(self.val) > 0:
            x_dict, _ = self.val[0]
            first_ids = next(iter(x_dict.values()))[:16].tolist()
            text = str(tok.decode(first_ids)).strip()
            if text:
                return text[:64]
        return "The"

    def _emit_lm_sample(self, model: nn.Module, tok: Any, prompt: str, step: int) -> None:
        from stratal.train.generate import generate_tokens

        ids = tok.encode_ids(prompt)
        if not ids:
            ids = [int(self.lm_tokenizer_meta.get("bos_id", 1)) if self.lm_tokenizer_meta else 1]
        eos_id = int(self.lm_tokenizer_meta["eos_id"]) if self.lm_tokenizer_meta else None
        res = generate_tokens(
            model,
            ids,
            max_new_tokens=48,
            eos_id=eos_id,
            ctx_len=self.lm_ctx_len,
            temperature=0.0,
        )
        completion = tok.decode(res.generated_tokens)
        self.ctx.emit(
            stage=STAGE,
            substage="sample",
            message=f"Sample at step {step}: {prompt}{completion}",
            step=step,
            total=self.total_steps,
            metrics={"sample_step": step, "sample_tokens": len(res.generated_tokens)},
        )

    def _evaluate_v2(
        self, model: nn.Module, dataset: Any
    ) -> tuple[float, dict[str, float], dict[str, float]]:
        from stratal.train.multi_loss import compute_multi_loss

        assert self.v2_spec is not None
        spec = self.v2_spec
        out_names = list(spec.outputs)
        model.eval()
        total_sum = 0.0
        per_out_sum: dict[str, float] = dict.fromkeys(out_names, 0.0)
        metric_sum: dict[str, float] = {}
        seen = 0
        loader = _loader(
            dataset,
            batch=min(self.config.batch_size, 128),
            sampler=None,
            workers=self.workers,
            cuda=self.device == "cuda",
            collate=self.collate,
        )
        with torch.no_grad():
            for batch in loader:
                if self.ctx.stop_request() == "cancel":
                    raise JobCancelled(self.ctx.job_id)
                x_dict, y_dict, bsz = self._v2_batch_on_device(batch)
                outputs = model(x_dict)
                aux = getattr(model, "last_aux_loss", None)
                res = compute_multi_loss(spec, outputs, y_dict, aux_loss=aux)
                total_sum += float(res.total) * bsz
                for n in out_names:
                    per_out_sum[n] += float(res.per_output[n]) * bsz
                for k, v in res.metrics.items():
                    metric_sum[k] = metric_sum.get(k, 0.0) + v * bsz
                seen += bsz
        self._train_mode(model)
        denom = max(seen, 1)
        return (
            total_sum / denom,
            {n: per_out_sum[n] / denom for n in out_names},
            {k: v / denom for k, v in metric_sum.items()},
        )

    def _pruned(
        self, reason: str, record: dict[str, Any], epoch: int, started: float
    ) -> StageResult:
        """A trial stopped by the median pruner or the study's time budget (HPO-1.3)."""
        assert self.trial is not None
        freed = self._remove_checkpoints()
        self.trial.pruned(reason, record)
        self.ctx.emit(
            stage=STAGE,
            substage="pruned",
            message=f"Trial {self.trial.number} pruned after epoch {epoch} · {reason}; "
            f"checkpoints removed ({freed / MB:.1f} MB)",
            metrics={"trial": self.trial.number, "pruned_at_step": epoch, "prune_reason": reason},
        )
        return StageResult(
            metrics={
                "trial": self.trial.number,
                "pruned_at_step": epoch,
                "prune_reason": reason,
                "seconds": round(time.monotonic() - started, 1),
            }
        )

    # ------------------------------------------------------------------ RUN-1.9
    def _choose_device(self) -> None:
        """For ``device: auto``: time both devices on a small model, and move to the CPU
        worker if it wins (ADR-0014 rule 8). Large models stay on the GPU untimed."""
        config = self.config
        probe = with_table_input(build_model(config.model, self.input, self.outputs), self.prep)
        small = parameter_count(probe) < device.MAX_PARAMETERS
        del probe
        if not small:
            return
        key = device.cache_key(config.model, self.input, config.batch_size, self.outputs)
        if self.run.queue == "cpu" or self.device != "cuda":
            # Moved here by an earlier benchmark (or no GPU): train on the CPU, and report
            # the timings that decided it.
            self._use_cpu()
            self.choice = device.cached(self.run.data_dir, key)
            return
        batches = self._sample_batches(device.WARMUP + device.TIMED)
        with gpu_lease(self.run.engine, holder=f"{self.ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            self.choice = device.choose(
                data_dir=self.run.data_dir,
                spec=config.model,
                shape=self.input,
                num_classes=self.outputs,
                batch=config.batch_size,
                batches=batches,
                wrap=lambda model: with_table_input(model, self.prep),
                on_start=lambda: self.ctx.emit(
                    stage=STAGE,
                    substage="device",
                    message=f"Benchmarking devices: {device.TIMED} steps on each",
                    metrics={"device_benchmark_steps": device.TIMED},
                ),
                on_measured=lambda which, ms: self.ctx.emit(
                    stage=STAGE,
                    substage="device",
                    message=f"Benchmarked the {'GPU' if which == 'cuda' else 'CPU'}: "
                    f"{ms:.1f} ms per step",
                    metrics={f"device_{'gpu' if which == 'cuda' else 'cpu'}_step_ms": round(ms, 2)},
                ),
            )
        choice = self.choice
        winner = "GPU" if choice.device == "cuda" else "CPU"
        how = "cached benchmark" if choice.cached else "benchmark"
        self.ctx.emit(
            stage=STAGE,
            substage="device",
            message=f"Device auto: the {winner} is faster for {config.model.display} at batch "
            f"{config.batch_size} ({how}: GPU {choice.gpu_step_ms:.1f} ms, "
            f"CPU {choice.cpu_step_ms:.1f} ms per step)",
            metrics=dict(choice.metrics()),
        )
        if choice.device == "cpu":
            raise StageHandoff(
                "cpu",
                f"the CPU trains {config.model.display} faster ({choice.cpu_step_ms:.1f} ms "
                f"against {choice.gpu_step_ms:.1f} ms per step)",
            )

    def _use_cpu(self) -> None:
        self.device = "cpu"
        if self.config.loader_workers is None:
            self.workers = 1

    def _sample_batches(self, count: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """``count`` batches of the run's own training data, repeating if it is small."""
        sampler = EpochOrder(len(self.train), seed=self.config.seed, epoch=0)
        loader = _loader(
            self.train,
            batch=self.config.batch_size,
            sampler=sampler,
            workers=0,
            cuda=False,
            collate=self.collate,
        )
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        while len(batches) < count:
            for x, y in loader:
                batches.append((self.expand(x) if self.expand else x, y))
                if len(batches) == count:
                    break
        return batches

    def _with_choice(self, result: StageResult) -> StageResult:
        if self.choice is not None:
            result.metrics.update(self.choice.metrics())
        return result

    # ------------------------------------------------------------------ helpers
    def _on_device(self, x: torch.Tensor, *, non_blocking: bool = False) -> torch.Tensor:
        """A batch's inputs on the training device, a table's one-hot columns expanded
        there: the compact batch is 8 numbers a row where the expanded one can be thousands,
        so the copy is small and the expansion runs on the GPU when there is one."""
        x = x.to(self.device, non_blocking=non_blocking)
        return self.expand(x) if self.expand is not None else x

    def _stop_if_asked(
        self,
        model: nn.Module,
        optimizer: Any,
        scheduler: Any,
        state: ckpt.Checkpoint,
        position: ckpt.Position,
    ) -> None:
        """At a safe point between steps: stop if cancelled; on a pause, checkpoint first
        (RUN-1.2, ADR-0014 rule 6), so the resume continues from this very step."""
        request = self.ctx.stop_request()
        if request == "cancel":
            raise JobCancelled(self.ctx.job_id)
        if request == "pause":
            self._save(
                model, optimizer, scheduler, ckpt.Checkpoint(position, self.hash, state.history)
            )
            self._record_partial(state.history)
            # A last progress report at the checkpoint's step: progress is otherwise reported
            # at most once a second, so the stage's step would lag the pause (SCR-07's toast).
            self.ctx.emit(
                stage=STAGE,
                substage="pause",
                message=f"Paused in epoch {position.epoch + 1}/{self.config.epochs}, after step "
                f"{position.batches_done}/{self.steps_per_epoch}; the checkpoint is kept",
                step=position.global_step,
                total=self.total_steps,
                metrics={"epoch": position.epoch + 1},
            )
            raise JobPaused(self.ctx.job_id)

    def _save(
        self, model: nn.Module, optimizer: Any, scheduler: Any, state: ckpt.Checkpoint
    ) -> int:
        started = time.perf_counter()
        meta = ckpt.save(
            self.folder, model=model, optimizer=optimizer, scheduler=scheduler, checkpoint=state
        )
        size = meta.stat().st_size + meta.with_suffix(".safetensors").stat().st_size
        p = state.position
        with Session(self.run.engine) as session, session.begin():
            store.record_checkpoint(
                session,
                job_id=self.ctx.job_id,
                # A trial's checkpoint belongs to its study, not to a lineage's retention.
                lineage_id=None if self.trial is not None else self.lineage_id,
                path=meta.relative_to(self.run.data_dir).as_posix(),
                size=size,
                global_step=p.global_step,
                epoch=p.epoch,
            )
        where = (
            f"at the end of epoch {p.epoch}"
            if p.batches_done == 0
            else f"in epoch {p.epoch + 1}, step {p.batches_done}"
        )
        self.ctx.emit(
            stage=STAGE,
            substage="checkpoint",
            message=f"Saving checkpoint {where} ({size / MB:.1f} MB, "
            f"{1000 * (time.perf_counter() - started):.0f} ms)",
            metrics={"checkpoint_step": p.global_step, "checkpoint_bytes": size},
        )
        return size

    def _evaluate(self, model: nn.Module, loss_fn: nn.Module) -> tuple[float, float]:
        """Validation loss, and accuracy (classification) or RMSE on the target's scale."""
        regression = self.task == "regression"
        model.eval()
        total_loss, correct, seen = 0.0, 0, 0
        loader = _loader(
            self.val,
            batch=512,
            sampler=None,
            workers=self.workers,
            cuda=self.device == "cuda",
            collate=self.collate,
        )
        with torch.no_grad():
            for x, y in loader:
                if self.ctx.stop_request() == "cancel":  # a pause waits for the epoch's end
                    raise JobCancelled(self.ctx.job_id)
                x, y = self._on_device(x), y.to(self.device)
                logits = model(x)
                out = logits.squeeze(1) if regression else logits
                total_loss += float(loss_fn(out, y)) * len(y)
                if not regression:
                    correct += int((logits.argmax(1) == y).sum())
                seen += len(y)
        self._train_mode(model)
        loss = total_loss / seen
        return loss, self._rmse(loss) if regression else correct / seen

    def _train_mode(self, model: nn.Module) -> None:
        """Train mode, except frozen layers, which stay in eval mode so their BatchNorm
        statistics and dropout do not change (ADR-0014 Addendum A rule 7)."""
        model.train()
        for module in self.frozen:
            module.eval()

    def _epoch_zero(self, model: nn.Module, loss_fn: nn.Module) -> dict[str, Any]:
        """One validation pass before step 1, recorded as epoch 0 (RUN-1.10.AC1, rule 9)."""
        val_loss, val_score = self._evaluate(model, loss_fn)
        score_name = "rmse" if self.task == "regression" else "accuracy"
        record: dict[str, Any] = {
            "epoch": 0,
            "val_loss": round(val_loss, 5),
            f"val_{score_name}": round(val_score, 5),
        }
        if self.parent_val_loss is not None:
            versus = f"the parent's on its own split: {self.parent_val_loss:.4f}"
        elif self.config.reset_head:
            versus = "no parent's value to compare: the head is new"
        else:
            versus = "no parent's value to compare: another split"
        extra = (
            {"parent_val_loss": self.parent_val_loss} if self.parent_val_loss is not None else {}
        )
        self.ctx.emit(
            stage=STAGE,
            substage="validate",
            message=f"Epoch 0, before training: val loss {val_loss:.4f} ({versus})",
            metrics={**record, **extra},
        )
        return record

    def _start_from_parent(self, model: nn.Module) -> nn.Module:
        """Load the parent's weights, all but the head when it is reset, then freeze the
        chosen nodes (ADR-0014 Addendum A rules 5 and 7) or attach opt-in builder LoRA
        (RUN-1.13). A reset head keeps its initialisation from the run's seed."""
        from stratal.registry.store import WEIGHTS_FILE

        assert self.parent is not None and self.parent.weights_path is not None
        path = self.run.data_dir / self.parent.weights_path / WEIGHTS_FILE
        tensors = weights.read_tensors(path, suggested_action="Re-train the parent (REG-2.7).")
        head = _head_prefix(model)
        if self.config.reset_head:
            tensors = {k: v for k, v in tensors.items() if not k.startswith(head)}
        missing, unexpected = model.load_state_dict(tensors, strict=False)
        wrong = [k for k in missing if not (self.config.reset_head and k.startswith(head))]
        if wrong or unexpected:
            raise StratalError(
                f"The weights of {self.parent.id} do not fit this model: missing "
                f"{wrong[:5]}, unexpected {list(unexpected)[:5]}.",
                suggested_action="Fine-tune with the parent's own model spec.",
            )
        if self.config.lora is not None:
            from stratal.train.adapter_core import attach_builder_lora

            lora_cfg = self.config.lora
            attached = attach_builder_lora(
                model,
                total_parameters=self.parameters,
                rank=lora_cfg.rank,
                alpha=lora_cfg.alpha,
                dropout=lora_cfg.dropout,
                target_kinds=lora_cfg.target_kinds,
                reset_head=self.config.reset_head,
            )
            self.builder_attached = attached
            self.ctx.emit(
                stage=STAGE,
                substage="setup",
                message=f"Attached builder LoRA (r={lora_cfg.rank}, alpha={lora_cfg.alpha}) "
                f"to {self.parent.id}: {attached.trainable_parameters:,} trainable / "
                f"{attached.frozen_parameters:,} frozen parameters across "
                f"{len(attached.target_modules)} layers",
                metrics={
                    "init_from": str(self.parent.id),
                    "trainable_parameters": attached.trainable_parameters,
                    "frozen_parameters": attached.frozen_parameters,
                },
            )
            return cast(nn.Module, attached.model)
        for node_id in self.config.freeze:
            graph = graph_of(model)
            module = graph.get_submodule("head" if node_id == "head" else f"nodes.{node_id}")
            for param in module.parameters():
                param.requires_grad_(False)
            self.frozen.append(module)
        frozen = sum(p.numel() for m in self.frozen for p in m.parameters())
        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=f"Starting from {self.parent.id}'s weights"
            + (", head reset" if self.config.reset_head else "")
            + (
                f", {len(self.frozen)} layers frozen ({frozen:,} parameters)" if self.frozen else ""
            ),
            metrics={"init_from": str(self.parent.id), "frozen_parameters": frozen},
        )
        return model

    def _rmse(self, standardised_mse: float) -> float:
        """An MSE on the standardised target, as an RMSE on the target's own scale."""
        std = self.prep.target_std if self.prep is not None else 1.0
        return math.sqrt(max(standardised_mse, 0.0)) * std

    def _train_score(self, loss: float, accuracy: float) -> dict[str, float]:
        if self.task == "regression":
            return {"rmse": round(self._rmse(loss), 5)}
        return {"accuracy": round(accuracy, 5)}

    def _predict(self, model: nn.Module, dataset: Any) -> tuple[list[Any], list[Any]]:
        """Predictions and truths over a split, as classes or on the target's scale."""
        model.eval()
        truth: list[Any] = []
        guess: list[Any] = []
        loader = _loader(
            dataset,
            batch=512,
            sampler=None,
            workers=self.workers,
            cuda=self.device == "cuda",
            collate=self.collate,
        )
        with torch.no_grad():
            for x, y in loader:
                logits = model(self._on_device(x)).float().cpu()
                if self.task == "regression":
                    assert self.prep is not None
                    guess += [self.prep.unscale(float(v)) for v in logits.squeeze(1)]
                    truth += [self.prep.unscale(float(v)) for v in y]
                else:
                    guess += [self.classes[int(i)] for i in logits.argmax(1)]
                    truth += [self.classes[int(i)] for i in y]
        self._train_mode(model)
        return truth, guess

    def _final_scores(
        self, model: nn.Module, splits: tuple[str, ...] = ("val", "test")
    ) -> tuple[dict[str, MetricValue], dict[str, Any]]:
        """EVAL-1.2's metric set on validation and test, once the run has finished."""
        scalars: dict[str, MetricValue] = {"task": self.task}
        detail: dict[str, Any] = {"task": self.task}
        for split, dataset in (("val", self.val), ("test", self.test)):
            if split not in splits or len(dataset) == 0:
                continue
            truth, guess = self._predict(model, dataset)
            if self.task == "regression":
                r = task_metrics.regression(truth, guess)
                scalars.update(
                    {
                        f"{split}_mse": round(r.mse, 6),
                        f"{split}_rmse": round(math.sqrt(r.mse), 6),
                        f"{split}_mae": round(r.mae, 6),
                        f"{split}_r2": round(r.r2, 6),
                    }
                )
                detail[split] = {"mse": r.mse, "mae": r.mae, "r2": r.r2, "rows": len(truth)}
            else:
                m = task_metrics.classification(truth, guess, labels=self.classes)
                scalars[f"{split}_accuracy"] = round(m.accuracy, 6)
                scalars[f"{split}_macro_f1"] = round(m.macro_f1, 6)
                detail[split] = {
                    "accuracy": m.accuracy,
                    "macro_f1": m.macro_f1,
                    "per_class_f1": {str(k): v for k, v in m.per_class_f1.items()},
                    "confusion_matrix": m.confusion_matrix,
                    "labels": [str(label) for label in m.labels],
                    "rows": len(truth),
                }
        self.ctx.emit(
            stage=STAGE,
            substage="score",
            message=f"Scored on {' and '.join({'val': 'validation'}.get(s, s) for s in splits)}: "
            + ", ".join(f"{k} {v}" for k, v in scalars.items() if k != "task"),
            metrics=dict(scalars),
        )
        return scalars, detail

    # ------------------------------------------------------------------ registry
    def _meta(self, version_id: str, state: str, history: list[dict[str, Any]]) -> dict[str, Any]:
        """``model.json`` beside the weights: enough to rebuild and trace the model."""
        return {
            "lineage_id": self.lineage_id,
            "version_id": version_id,
            "state": state,
            "parent_version_id": None if state == "base" else self.parent_id,
            "model": self.config.model.model_dump(mode="json"),
            "input_shape": list(self.input.dims),
            "input": self.input.as_json(),
            # A table's columns, so /predict can check a record (ADR-0019 rule 21).
            "table_schema": json.loads(schema_to_json(self.table_schema))
            if self.table_schema is not None
            else None,
            "task": self.task,
            "dataset_type": self.dtype,
            "classes": self.classes,
            "parameters": self.parameters,
            "dataset_version": self.run.input_version_id,
            "config": self.config.model_dump(mode="json"),
            "config_hash": self.hash,
            "history": history,
            **(
                {"trial": {"study_id": self.trial.study_id, "number": self.trial.number}}
                if self.trial is not None
                else {}
            ),
        }

    def _attach_lineage(self, model: nn.Module) -> None:
        """Find or create the run's lineage (ADR-0015 rule 1). A new lineage saves
        ``model``'s initial weights as its base; otherwise ``model`` is loaded with the
        base's weights, so every run of a lineage starts from the base (REG-2.1).

        The model is built from the seed either way, so the random state the run
        continues with does not depend on whether the lineage already existed.

        A fine-tune (ADR-0014 Addendum A rule 6) holds its parent's weights already: it
        never loads the base. Founding a lineage, it saves those starting weights as the
        base. Its version's parent is the version it started from, not the base."""
        config = self.config
        if self.trial is not None:
            self._attach_trial(model)
            return
        with Session(self.run.engine) as session, session.begin():
            lineage = store.ensure_lineage(
                session,
                model_spec=config.model.identity(),
                name=config.model.display,
                dataset_id=self.dataset_id,
                dataset_slug=self.dataset_slug,
                input_shape=self.input.dims,
                classes=self.classes,
                parameters=self.parameters,
                task=self.task,
            )
            self.lineage_id = lineage.id
            base = store.base_of(session, lineage.id)
            fine_tune = config.init_from is not None
            if base is None:
                self.base_id = store.new_version_id()
                size = weights.write(
                    self.run.data_dir / store.version_folder(lineage.id, self.base_id),
                    model,
                    self._meta(self.base_id, "base", []),
                    self._extra_files(),
                )
                store.add_base(
                    session,
                    lineage=lineage,
                    version_id=self.base_id,
                    job_id=self.ctx.job_id,
                    dataset_version_id=self.run.input_version_id,
                    config=config.model_dump(mode="json"),
                    config_hash=self.hash,
                    weights_bytes=size,
                    note=(
                        f"Starting weights of a fine-tune of {config.init_from}"
                        + (", head reset" if config.reset_head else "")
                        + f" (seed {config.seed}), saved before the first step"
                        if fine_tune
                        else f"Initial weights from seed {config.seed}, saved before the first step"
                    ),
                )
                message = (
                    f"New lineage {lineage.name}: base {self.base_id} saved before the first step"
                    + (
                        f" (the starting weights of a fine-tune of {config.init_from})"
                        if fine_tune
                        else ""
                    )
                )
            elif fine_tune:
                self.base_id = base.id
                message = f"Lineage {lineage.name}: fine-tuning {config.init_from}"
            else:
                if base.weights_path is None or base.weights_status != "present":
                    raise StratalError(
                        f"The base {base.id} of {lineage.name} has no weights on disk.",
                        suggested_action="Restore the data folder from a backup; base weights "
                        "are never deleted by retention (REG-2.1).",
                    )
                weights.load_into(model, self.run.data_dir / base.weights_path)
                self.base_id = base.id
                message = f"Lineage {lineage.name}: starting from base {base.id}"
        self.parent_id = config.init_from or self.base_id
        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=message,
            metrics={
                "lineage_id": self.lineage_id,
                "base_version_id": self.base_id,
                "parent_version_id": self.parent_id,
            },
        )

    def _attach_trial(self, model: nn.Module) -> None:
        """A trial touches no lineage (ADR-0018 rule 7): it starts from its lineage's base if
        one exists, as any run would; otherwise its own initial weights go to its folder, so
        the study can make them the base of a new lineage if this trial turns out best."""
        assert self.trial is not None
        config = self.config
        lineage_id, _ = store.lineage_key(
            model_spec=config.model.identity(),
            dataset_slug=self.dataset_slug,
            input_shape=self.input.dims,
            classes=self.classes,
        )
        with Session(self.run.engine) as session:
            base = store.base_of(session, lineage_id)
            path = (
                base.weights_path if base is not None and base.weights_status == "present" else None
            )
            base_id = base.id if base is not None and path is not None else None
        self.parent_id = config.init_from or base_id
        if config.init_from is not None and path is not None:
            # A fine-tuning trial holds its parent's weights already (Addendum A rule 13).
            self.lineage_id, self.base_id = lineage_id, base_id
            message = f"Trial {self.trial.number}: fine-tuning {config.init_from}"
        elif path is not None:
            weights.load_into(model, self.run.data_dir / path)
            self.lineage_id, self.base_id = lineage_id, base_id
            message = f"Trial {self.trial.number}: starting from base {base_id}"
        else:
            self.lineage_id, self.base_id = lineage_id, None  # the lineage it would found
            weights.write(
                self.trial.folder / "initial",
                model,
                self._meta("initial", "base", []),
                self._extra_files(),
            )
            message = (
                f"Trial {self.trial.number}: "
                + (
                    f"the starting weights of a fine-tune of {config.init_from}"
                    if config.init_from is not None
                    else f"initial weights from seed {config.seed}"
                )
                + " kept with the trial; the lineage is created only if it is the study's best"
            )
        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=message,
            metrics={"trial": self.trial.number, "study_id": self.trial.study_id},
        )

    def _record_partial(self, history: list[dict[str, Any]]) -> None:
        """At a pause: the run's version is ``partial``; its weights are the checkpoint."""
        if self.trial is not None:
            return  # a trial's progress is its checkpoint and its study's trial row
        with Session(self.run.engine) as session, session.begin():
            version_id = store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="partial",
                parent_version_id=self.parent_id,
                dataset_version_id=self.run.input_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
            ).id
        self.ctx.emit(
            stage=STAGE,
            substage="registry",
            message=f"Recorded {version_id} as partial",
            metrics={"model_version_id": version_id},
        )

    def _extra_files(self) -> dict[str, str]:
        """A table network's fitted preprocessing, beside its weights (ADR-0019 rule 13)."""
        if self.prep is None:
            return {}
        return {table_prep.PREPROCESS_FILE: self.prep.to_json()}

    def _register(
        self,
        model: nn.Module,
        history: list[dict[str, Any]],
        metrics: dict[str, MetricValue],
        detail: dict[str, Any] | None = None,
    ) -> str:
        """Write the trained weights, then mark the version ``trained`` (REG-1.1). The
        row is committed only once the files are in place; checkpoints go after."""
        if self.trial is not None:  # to the trial's folder; the study registers the best
            size = weights.write(
                self.trial.folder / "trained",
                model,
                self._meta("trained", "trained", history),
                self._extra_files(),
            )
            metrics["weights_bytes"] = size
            result = {"metrics": dict(metrics), "detail": detail, "history": history}
            partial = self.trial.folder / (TRIAL_RESULT + ".part")
            partial.write_text(json.dumps(result), encoding="utf-8")
            os.replace(partial, self.trial.folder / TRIAL_RESULT)
            return f"trial {self.trial.number}"
        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            existing = store.run_version(session, self.ctx.job_id)
            version_id = existing.id if existing is not None else store.new_version_id()
            folder = self.run.data_dir / store.version_folder(self.lineage_id, version_id)
            adapter_of: str | None = None
            if self.builder_attached is not None and self.parent is not None:
                from peft.utils import get_peft_model_state_dict
                from safetensors.torch import save_file

                adapter_of = f"version:{self.parent.id}"
                partial = folder.with_name(folder.name + ".part")
                shutil.rmtree(partial, ignore_errors=True)
                partial.mkdir(parents=True)
                tensors = {
                    k: v.detach().cpu().contiguous()
                    for k, v in get_peft_model_state_dict(model).items()
                }
                save_file(tensors, str(partial / "adapter_model.safetensors"))
                acfg = {
                    k: sorted(v) if isinstance(v, set) else v
                    for k, v in model.peft_config["default"].to_dict().items()
                }
                acfg["base_model_name_or_path"] = adapter_of
                (partial / "adapter_config.json").write_text(
                    json.dumps(acfg, indent=2, default=str), encoding="utf-8"
                )
                meta = {
                    **self._meta(version_id, "trained", history),
                    "kind": "builder_adapter",
                    "base_model": adapter_of,
                    "target_modules": list(self.builder_attached.target_modules),
                    "modules_to_save": list(self.builder_attached.modules_to_save),
                }
                (partial / store.META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
                for extra_name, extra_body in self._extra_files().items():
                    (partial / extra_name).write_text(extra_body, encoding="utf-8")
                shutil.rmtree(folder, ignore_errors=True)
                os.replace(partial, folder)
                size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
                metrics["adapter_bytes"] = size
            else:
                size = weights.write(
                    folder,
                    model,
                    self._meta(version_id, "trained", history),
                    self._extra_files(),
                )
            metrics["weights_bytes"] = size
            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="trained",
                parent_version_id=self.parent_id,
                dataset_version_id=self.run.input_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                metrics={**metrics, "detail": detail} if detail is not None else dict(metrics),
                version_id=version_id,
                weights_bytes=size,
                trained_at=utc_now(),
                adapter_of=adapter_of,
            )
            if (
                self.builder_attached is not None
                and self.base_test_preds is not None
                and self.run.input_version_id is not None
                and len(self.test) > 0
            ):
                from stratal.db.models import EvalReport
                from stratal.eval.adapter_eval import compare_classification, compare_regression

                truth, base_guess = self.base_test_preds
                _, adapter_guess = self._predict(model, self.test)
                if self.task == "regression":
                    comp = compare_regression(
                        truth,
                        base_guess,
                        adapter_guess,
                        base_head_untrained=self.config.reset_head,
                    )
                else:
                    comp = compare_classification(
                        truth,
                        base_guess,
                        adapter_guess,
                        labels=self.classes,
                        base_head_untrained=self.config.reset_head,
                    )
                session.add(
                    EvalReport(
                        version_id=self.run.input_version_id,
                        kind="adapter_eval",
                        report={
                            **comp.to_report(),
                            "base_model": adapter_of,
                            "family": "builder",
                            "role": "builder_lora",
                        },
                        job_id=self.ctx.job_id,
                        model_version_id=version_id,
                    )
                )
        return version_id

    def _remove_checkpoints(self) -> int:
        freed = ckpt.remove_all(self.folder)
        with Session(self.run.engine) as session, session.begin():
            store.drop_checkpoint(session, self.ctx.job_id)
        return freed

    def already_registered(self) -> StageResult | None:
        """On a retry of a run that registered its weights before the process died:
        finish the cleanup and return the recorded result, training nothing."""
        if self.trial is not None:
            found = self.trial.folder / TRIAL_RESULT
            if not found.is_file():
                return None
            result = json.loads(found.read_text(encoding="utf-8"))
            self._remove_checkpoints()
            self.trial.complete(result["history"][-1])
            scalars = {
                k: v for k, v in result["metrics"].items() if isinstance(v, int | float | str)
            }
            return StageResult(metrics=scalars)
        with Session(self.run.engine) as session:
            version = store.run_version(session, self.ctx.job_id)
            if version is None or version.state != "trained" or version.weights_status != "present":
                return None
            version_id = version.id
            # Scalars only: the version's metrics also hold EVAL-1.2's detail (a dict).
            metrics: dict[str, MetricValue] = {
                k: v for k, v in (version.metrics or {}).items() if isinstance(v, int | float | str)
            }
        freed = self._remove_checkpoints()
        self.ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Run already registered as {version_id}; checkpoints removed "
            f"({freed / MB:.1f} MB)",
            metrics={"model_version_id": version_id},
        )
        return StageResult(metrics=metrics)

    def _oom(self, optimizer: Any) -> StratalError:
        """The suggested batch (RUN-1.5): what stays allocated once the step's tensors and
        gradients are gone is fixed; the rest of the step's peak is per sample."""
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        peak = torch.cuda.max_memory_allocated() / MB
        total = torch.cuda.get_device_properties(0).total_memory / MB
        cap = total * VRAM_FRACTION
        fixed = torch.cuda.memory_allocated() / MB
        torch.cuda.empty_cache()
        batch = self.config.batch_size
        per_sample = max(peak - fixed, 0.0) / batch
        suggested = self.units.suggest(
            failed_batch=batch, fixed_mb=fixed, per_sample_mb=per_sample, cap_mb=cap
        )
        return self.units.oom_error(
            failed_batch=batch, suggested=suggested, peak_mb=peak, cap_mb=cap
        )


def _test_scores(
    run: StageRun, training: _Run, config: TrainConfig, weights_path: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A registered version's scores on its split's test rows; the encoded rows are
    deleted afterwards, whatever happens (ADR-0023 rule 8)."""
    try:
        training.prepare()
        model = with_table_input(
            build_model(config.model, training.input, training.outputs), training.prep
        )
        weights.load_into(model, run.data_dir / weights_path)
        if training.device != "cuda":
            return training._final_scores(model, ("test",))
        with gpu_lease(run.engine, holder=f"{run.ctx.job_id}/test_eval", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            scores = training._final_scores(model.to("cuda"), ("test",))
            del model
            torch.cuda.empty_cache()
            return scores
    finally:
        training.remove_rows()


def run_test_eval(run: StageRun, units: TrainUnits = OWNER_UNITS) -> StageResult:
    """A deep-learning study's ``test_eval`` stage: the registered best version scored on
    the test split, once (HPO-1.4, ADR-0018 rule 8). A retry after the write returns
    what was written; the database refuses a second write either way."""
    from stratal.db.models import ModelVersion
    from stratal.hpo import store as hpo_store

    if run.config.get("model_version_id"):
        return _score_version(run, str(run.config["model_version_id"]), units)
    study_id = str(run.config["study_id"])
    with Session(run.engine) as session:
        study = hpo_store.get_study(session, study_id)
        kept, best = study.test_metrics, study.best_version_id
        version = session.get(ModelVersion, best) if best is not None else None
        found = (
            (dict(version.config), version.weights_path, version.dataset_version_id)
            if version is not None and version.weights_path is not None
            else None
        )
    if kept is not None:
        return StageResult(metrics={k: v for k, v in kept.items() if isinstance(v, int | float)})
    if found is None:
        hpo_store.update_study(run.engine, study_id, state="completed", finished_at=utc_now())
        run.ctx.emit(stage="test_eval", message="No best version to test: no trial completed")
        return StageResult(metrics={"tested": 0})
    config_json, weights_path, dataset_version = found
    config = TrainConfig.model_validate(config_json)
    training = _Run(replace(run, input_version_id=dataset_version), config, units)
    scalars, detail = _test_scores(run, training, config, weights_path)
    test = {k: v for k, v in scalars.items() if k.startswith("test_")}
    wrote = hpo_store.record_test_once(run.engine, study_id, {**test, "detail": detail.get("test")})
    if wrote:
        with Session(run.engine) as session, session.begin():
            row = session.get(ModelVersion, best)
            assert row is not None
            metrics = dict(row.metrics or {})
            row.metrics = {
                **metrics,
                **test,
                "detail": {**dict(metrics.get("detail") or {}), "test": detail.get("test")},
            }
    hpo_store.update_study(run.engine, study_id, state="completed", finished_at=utc_now())
    run.ctx.emit(
        stage="test_eval",
        message=f"Best version {best} tested once: "
        + ", ".join(f"{k} {v}" for k, v in test.items()),
        metrics={"model_version_id": str(best), **test},
    )
    return StageResult(metrics={**test, "model_version_id": str(best)})


def _score_version(run: StageRun, version_id: str, units: TrainUnits) -> StageResult:
    """Score on test (M11, EVAL-1.3): one version without test metrics, scored once on its
    own split's test rows. The write is conditional, so a retry or a second job never
    scores it twice."""
    from stratal.db.models import ModelVersion
    from stratal.registry.compare import test_metrics

    with Session(run.engine) as session:
        version = session.get(ModelVersion, version_id)
        if version is None or version.weights_path is None or version.dataset_version_id is None:
            raise StratalError(
                f"{version_id} has no weights to score.",
                suggested_action="Re-train it (REG-2.7).",
            )
        if test_metrics(version):
            kept = {f"test_{k}": v for k, v in test_metrics(version).items()}
            return StageResult(metrics={**kept, "model_version_id": version_id})
        config_json = dict(version.config)
        weights_path, dataset_version = version.weights_path, version.dataset_version_id
    # The weights hold everything; the parent of a fine-tune is not read again.
    config = TrainConfig.model_validate(config_json).model_copy(
        update={"init_from": None, "reset_head": False, "freeze": []}
    )
    training = _Run(replace(run, input_version_id=dataset_version), config, units)
    scalars, detail = _test_scores(run, training, config, weights_path)
    test = {k: v for k, v in scalars.items() if k.startswith("test_")}
    with Session(run.engine) as session, session.begin():
        row = session.get(ModelVersion, version_id, with_for_update=True)
        assert row is not None
        if not test_metrics(row):
            metrics = dict(row.metrics or {})
            row.metrics = {
                **metrics,
                **test,
                "task": scalars.get("task", metrics.get("task")),
                "detail": {**dict(metrics.get("detail") or {}), "test": detail.get("test")},
            }
    run.ctx.emit(
        stage="test_eval",
        message=f"{version_id} scored on test once: "
        + ", ".join(f"{k} {v}" for k, v in test.items()),
        metrics={"model_version_id": version_id, **test},
    )
    return StageResult(metrics={**test, "model_version_id": version_id})


def _collect_router_metrics(model: nn.Module) -> dict[str, MetricValue]:
    """Collect MoE router-health metrics across all ``TopKRouter`` layers (RUN-1.21)."""
    from stratal.eval.lm_metrics import compute_router_health

    per_layer: list[list[float]] = []
    for mod in model.modules():
        counts = getattr(mod, "last_expert_counts", None)
        if counts is not None and not hasattr(mod, "router"):
            per_layer.append([float(x) for x in counts.detach().cpu().tolist()])
    if not per_layer:
        return {}
    health = compute_router_health(per_layer)
    out: dict[str, MetricValue] = {
        "router_entropy": round(health.expert_entropy, 5),
        "max_expert_load": round(health.max_expert_load, 5),
        "dead_experts": health.dead_experts,
    }
    for idx, load in enumerate(health.expert_loads):
        out[f"expert_load_{idx}"] = round(load, 5)
    return out


def _lm_split_metrics(mean_loss: float, dataset: Any, *, prefix: str) -> dict[str, MetricValue]:
    """Compute perplexity and exact BPB for a ``PackedTokenDataset`` split (RUN-1.16, EVAL-1.7)."""
    from stratal.eval.lm_metrics import compute_lm_metrics

    ctx_len = int(getattr(dataset, "ctx_len", 0))
    n_tokens = len(dataset) * ctx_len
    utf8_bytes = int(getattr(dataset, "utf8_bytes", 0))
    total_nll = max(0.0, mean_loss) * n_tokens
    lm = compute_lm_metrics(total_nll=total_nll, token_count=n_tokens, utf8_bytes=utf8_bytes)
    return {
        f"{prefix}perplexity": round(lm.perplexity, 4),
        f"{prefix}bpb": round(lm.bpb, 5),
    }


def run_train(run: StageRun, units: TrainUnits = OWNER_UNITS) -> StageResult:
    """Run one training stage (RUN-1.1). ``units`` are the owner's; tests pass fakes."""
    config = TrainConfig.model_validate(run.config)
    if config.secondary_dataset_version is not None or config.hybrid_mode is not None:
        from stratal.train.hybrid_train import run_hybrid_vlm_train

        return run_hybrid_vlm_train(run, config)
    if isinstance(config.model.graph, GraphSpecV2):
        from stratal.build.compile_v2 import is_generative_spec
        from stratal.train.dense_runtime import is_dense_spec, is_multimodal_spec

        if is_generative_spec(config.model.graph) is not None:
            from stratal.train.gen_train import run_generative_train

            return run_generative_train(run, config)
        if is_dense_spec(config.model.graph) is not None:
            from stratal.train.dense_train import run_dense_train

            return run_dense_train(run, config)
        if is_multimodal_spec(config.model.graph) == "hybrid":
            from stratal.train.hybrid_train import run_hybrid_vlm_train

            return run_hybrid_vlm_train(run, config)
        if is_multimodal_spec(config.model.graph) is not None:
            from stratal.train.multimodal_train import run_multimodal_train

            return run_multimodal_train(run, config)
    training = _Run(run, config, units)
    finished = training.already_registered()
    if finished is not None:
        training.remove_rows()
        return finished
    try:
        training.prepare()
        result = training.execute()
    except (JobPaused, StageHandoff, StageWaiting):
        raise  # the run comes back: its encoded rows are reused (ADR-0023 rule 8)
    except BaseException:
        training.remove_rows()  # failed or cancelled: nothing will read them again
        raise
    training.remove_rows()
    # The job's own process (ADR-0003): its peak is this run's (NFR-2.AC3).
    import resource

    result.metrics["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return result
