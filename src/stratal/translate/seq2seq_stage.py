# pyright: basic, reportMissingImports=false
# PyTorch, transformers and PEFT are installed only in the worker images.
"""The ``seq2seq`` stage: a LoRA of a pulled MarianMT base on a split of parallel text
(TRANS-1.2, REG-1.3; ADR-0028 rules 15 to 24), or a small Transformer from scratch with the
base's tokenizer (EVAL-1.4, rules 25 to 29).

It loads the base in fp32 with LoRA on every attention projection (the family table's), measures
the base's validation loss, then trains with the owner's
:func:`~stratal.translate.seq2seq_train.train_seq2seq_lora_steps` in chunks that end at the
next validation or checkpoint boundary. A pause writes a checkpoint and stops; a resume or a
retry after a kill continues from it, replaying the missed steps exactly (rule 19). At the end:
the validation loss and an ``adapter`` version on the base, holding only the adapter's files
(about 4.5 MB). A completed run queues its translation report (rule 24, the supervisor).

From scratch, the same loop trains :class:`~stratal.translate.tiny.TinySeq2Seq` with a
label-smoothed loss and a cosine rate; there is no base to measure first, and the registered
version is the whole model (``model.safetensors`` and ``config.json``, about 89 MB) in a
lineage of its own, "Seq2seq from scratch" (rule 25).
"""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import GpuOom, StratalError
from stratal.data import registry
from stratal.db.models import Dataset, ModelVersion
from stratal.image import lora_checkpoint
from stratal.image.lora_plan import next_boundary
from stratal.label.models import ModelInfo
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import PretrainedModel, get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.context import JobCancelled, JobContext, JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train import checkpoint as ckpt
from stratal.translate.seq2seq_config import (
    FAMILIES,
    SCRATCH_ARCHITECTURE,
    SCRATCH_NAME,
    SCRATCH_VRAM_ESTIMATE_MB,
    VALIDATION_PAIRS,
    VRAM_ESTIMATE_MB,
    Family,
    Seq2SeqStageConfig,
    lineage_spec,
    lr_at,
    modules_for,
    steps_for,
)
from stratal.translate.seq2seq_train import Seq2SeqOutOfMemory, StepReport, train_seq2seq_lora_steps

STAGE = "seq2seq"
VRAM_FRACTION = 0.85
MB = 2**20
PROGRESS_EVERY_S = 1.0
EVAL_BATCH = 16


def eval_batch(family: Family) -> int:
    """Pairs per validation batch (E-040): NLLB's 256,206-token logits overflow the card at
    16 pairs, so a family validates at most at its largest training batch, known to fit."""
    return min(EVAL_BATCH, family.max_batch)


ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
MODEL_FILE = "model.safetensors"
MODEL_CONFIG = "config.json"
RUN_FILE = "run.json"
SCRATCH_OOM_ADVICE = "Train with batch_size 8, max_tokens 96, or a smaller width."
LICENCE = "CC BY 4.0 (the MarianMT base's, Helsinki-NLP OPUS-MT)"
OOM_ADVICE = "Train with batch_size 8, or max_tokens 96."


def anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


Pair = tuple[str, str]


def split_pairs(run: StageRun, split_version_id: str) -> tuple[list[Pair], list[Pair]]:
    """The split's accepted train and validation pairs, in row-key order (rule 19's order is
    over this list). Validation is the first 500 by row key (rule 20)."""
    with Session(run.engine) as session:
        _, manifest = registry.manifest_for(session, run.data_dir, split_version_id)
    train: list[tuple[str, Pair]] = []
    validation: list[tuple[str, Pair]] = []
    for row in iter_rows(manifest, columns=["row_key", "status", "split", "record"]):
        if row["status"] != STATUS_ACCEPTED or row["split"] not in ("train", "val"):
            continue
        record = json.loads(str(row["record"]))
        pair = (str(record["source"]), str(record["target"]))
        (train if row["split"] == "train" else validation).append((str(row["row_key"]), pair))
    train.sort()
    validation.sort()
    return [p for _, p in train], [p for _, p in validation[:VALIDATION_PAIRS]]


class _Opened:
    """The model and optimizer in the shape the LoRA checkpoint saves (``unet`` is any PEFT
    model; there is no loss scaler in fp32)."""

    class _NoScaler:
        def state_dict(self) -> dict[str, Any]:
            return {}

        def load_state_dict(self, state: dict[str, Any]) -> None:
            del state

    def __init__(self, model: Any, optimizer: Any) -> None:
        self.unet = model
        self.optimizer = optimizer
        self.scaler = self._NoScaler()


class _Loaded:
    def __init__(self, model: Any, info: ModelInfo) -> None:
        self.model = model
        self._info = info

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        self.model = None


class _Seq2SeqRun:
    def __init__(self, run: StageRun, config: Seq2SeqStageConfig) -> None:
        self.run = run
        self.ctx: JobContext = run.ctx
        self.config = config
        self.hash = config_hash(config.model_dump(mode="json"))
        self.folder = ckpt.checkpoint_dir(run.data_dir, run.ctx.job_id)
        self.base: PretrainedModel = get_model(config.base, models_dir=models_dir(run.data_dir))
        self.family = FAMILIES[config.family]
        self.model_dir = local_path(models_dir(run.data_dir), config.base)
        self.base_model = f"{self.base.name}@{self.base.revision}"
        self.direction = f"{config.source_lang}→{config.target_lang}"
        self.lineage_id = ""
        self.base_id = ""
        self.peak_anon_mb = anon_mb()
        self.truncated = 0
        self.tokenizer: Any = None
        self.scratch = config.method == "scratch"
        self.pad_id = 0
        self.vocab = 0
        self.parameters = 0
        self.parent_folder: Path | None = None
        """Addendum C3: the adapter this run continues, when ``init_from`` is set."""

    # ------------------------------------------------------------------ registry
    def attach_lineage(self) -> None:
        with Session(self.run.engine) as session, session.begin():
            version = registry.get_version(session, self.config.split_version_id)
            dataset = session.get(Dataset, version.dataset_id)
            assert dataset is not None
            c = self.config
            spec = lineage_spec(
                c.method, c.family, self.base.name, self.base.revision, c.source_lang, c.target_lang
            )
            lineage = store.ensure_lineage(
                session,
                model_spec=spec,
                dataset_id=dataset.id,
                dataset_slug=dataset.slug,
                input_shape=[],
                classes=[],
                parameters=self.parameters,
                task="translation",
                name=SCRATCH_NAME  # rule 25
                if self.scratch
                else f"{self.family.display} {self.direction} · LoRA",  # rule 21
            )
            self.lineage_id = lineage.id
            if self.config.init_from:  # Addendum C3 and D7: checked when the job was made
                parent = session.get(ModelVersion, self.config.init_from)
                if parent is None or not parent.weights_path or parent.weights_deleted_at:
                    raise StratalError(
                        f"{self.config.init_from}, the adapter to continue, has no weights now.",
                        suggested_action="Start from the base, or from another adapter.",
                    )
                self.parent_folder = self.run.data_dir / parent.weights_path
            if self.scratch:  # no base version: the model is all its own
                return
            base = store.base_of(session, lineage.id)
            if base is None:
                base = store.add_base(
                    session,
                    lineage=lineage,
                    version_id=store.new_version_id(),
                    job_id=self.ctx.job_id,
                    dataset_version_id=self.config.split_version_id,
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

    def record_partial(self, history: list[dict[str, Any]]) -> None:
        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="partial",
                parent_version_id=self.config.init_from or self.base_id or None,
                dataset_version_id=self.config.split_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                adapter_of=None if self.scratch else self.base_model,
            )

    def register(
        self, model: Any, history: list[dict[str, Any]], metrics: dict[str, MetricValue]
    ) -> str:
        """Write the adapter's files, or the scratch model's (rule 25), then mark the version
        ``trained`` (rule 21, REG-1.3)."""
        with Session(self.run.engine) as session, session.begin():
            store.lock_lineage(session, self.lineage_id)
            existing = store.run_version(session, self.ctx.job_id)
            version_id = existing.id if existing is not None else store.new_version_id()
            folder = self.run.data_dir / store.version_folder(self.lineage_id, version_id)
            partial = folder.with_name(folder.name + ".part")
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir(parents=True)
            if self.scratch:
                self.save_scratch(model, partial)
            else:
                model.save_pretrained(str(partial), safe_serialization=True)
                config_path = partial / ADAPTER_CONFIG
                adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
                adapter_config["base_model_name_or_path"] = self.base_model
                config_path.write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")
                for extra in partial.iterdir():  # README.md and the like: only the adapter
                    if extra.name not in (ADAPTER_FILE, ADAPTER_CONFIG):
                        extra.unlink()
            (partial / RUN_FILE).write_text(
                json.dumps(
                    {
                        "version_id": version_id,
                        "method": self.config.method,
                        "base_model": self.base_model,
                        "family": self.family.name,
                        "source_lang": self.config.source_lang,
                        "target_lang": self.config.target_lang,
                        "prefix": self.config.prefix,
                        "licence": LICENCE,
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
            metrics["model_bytes" if self.scratch else "adapter_bytes"] = size
            store.record_run(
                session,
                lineage_id=self.lineage_id,
                job_id=self.ctx.job_id,
                state="trained",
                parent_version_id=self.config.init_from or self.base_id or None,
                dataset_version_id=self.config.split_version_id,
                config=self.config.model_dump(mode="json"),
                config_hash=self.hash,
                history=history,
                metrics=dict(metrics),
                version_id=version_id,
                weights_bytes=size,
                trained_at=utc_now(),
                adapter_of=None if self.scratch else self.base_model,
            )
        return version_id

    def save_scratch(self, model: Any, folder: Path) -> None:
        """Rule 25: the whole model in safetensors, and what rebuilds it: the architecture,
        and the tokenizer's model and revision."""
        from safetensors.torch import save_file

        tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(tensors, str(folder / MODEL_FILE))
        c = model.config
        (folder / MODEL_CONFIG).write_text(
            json.dumps(
                {
                    "architecture": SCRATCH_ARCHITECTURE,
                    "vocab": c.vocab,
                    "pad_id": c.pad_id,
                    "eos_id": int(self.tokenizer.eos_token_id),
                    "layers": c.layers,
                    "width": c.width,
                    "heads": c.heads,
                    "dropout": c.dropout,
                    "parameters": self.parameters,
                    "tokenizer": self.base.name,
                    "tokenizer_revision": self.base.revision,
                    "source_lang": self.config.source_lang,
                    "target_lang": self.config.target_lang,
                    "prefix": self.config.prefix,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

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

    def checkpoint(
        self, opened: _Opened, step: int, total: int, history: list[dict[str, Any]]
    ) -> None:
        started = time.perf_counter()
        meta = lora_checkpoint.save(
            self.folder,
            opened,
            step=step,
            update=step,
            history=history,
            extra={"kind": STAGE, "config_hash": self.hash, "truncated": self.truncated},
            weights_of=(lambda m: m.state_dict()) if self.scratch else None,
        )
        size = meta.stat().st_size + meta.with_suffix(".safetensors").stat().st_size
        with Session(self.run.engine) as session, session.begin():
            store.record_checkpoint(
                session,
                job_id=self.ctx.job_id,
                lineage_id=self.lineage_id,
                path=meta.relative_to(self.run.data_dir).as_posix(),
                size=size,
                global_step=step,
                epoch=0,
            )
        self.ctx.emit(
            stage=STAGE,
            substage="checkpoint",
            message=f"Step {step:,}/{total:,} · checkpoint saved ({size / MB:.1f} MB, "
            f"{1000 * (time.perf_counter() - started):.0f} ms)",
            metrics={"checkpoint_mb": round(size / MB, 2), "step": step},
        )

    # ------------------------------------------------------------------ batches
    def encode(self, pairs: list[Pair]) -> dict[str, Any]:
        """A batch's tensors on the card: sources with the base's target tag, ``labels`` with
        padding as ``-100``; a side cut at ``max_tokens`` is counted (rule 18)."""
        limit = self.config.max_tokens
        enc = self.tokenizer(
            [self.config.prefix + s for s, _ in pairs],
            text_target=[t for _, t in pairs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=limit,
        )
        pad = self.tokenizer.pad_token_id
        source_full = enc["attention_mask"].sum(dim=1) >= limit
        target_full = (enc["labels"] != pad).sum(dim=1) >= limit
        self.truncated += int((source_full | target_full).sum())
        enc["labels"][enc["labels"] == pad] = -100
        if self.scratch:  # the decoder's input: the labels one to the right after the start
            import torch

            shifted = enc["labels"][:, :-1].masked_fill(enc["labels"][:, :-1] == -100, pad)
            start = torch.full((shifted.shape[0], 1), pad, dtype=shifted.dtype)
            enc["target_in"] = torch.cat([start, shifted], dim=1)
        return {k: v.to("cuda") for k, v in enc.items()}

    def amp(self) -> Any:
        """Addendum D1: NLLB's frozen base is bf16, so its forward passes run under bf16
        autocast, as spike S-17b trained it; MarianMT and the scratch model run in fp32."""
        import contextlib

        import torch

        if self.family.weights == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def load_parent(self, model: Any, folder: Path) -> None:
        """Addendum C3: the continued adapter's weights, every LoRA tensor of them."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        state = load_file(str(folder / ADAPTER_FILE), device="cuda")
        result = set_peft_model_state_dict(model, state)
        missing = [k for k in result.missing_keys if "lora_" in k]
        if result.unexpected_keys or missing:
            raise StratalError(
                f"The adapter {self.config.init_from} does not fit this model: "
                f"{len(missing)} LoRA weights missing, {len(result.unexpected_keys)} unexpected.",
                suggested_action="Continue it with its own rank and target modules.",
            )

    def own_loss(self) -> Any:
        """The model's own loss from its labels, under the family's autocast (D1)."""

        def loss_of(model: Any, batch: Any) -> Any:
            with self.amp():
                return model(**batch).loss

        return loss_of

    def lora_loss(self, smoothing: float) -> Any:
        """Addendum C10: MarianMT's token loss with label smoothing, padding ignored."""
        import torch

        def loss_of(model: Any, batch: Any) -> Any:
            with self.amp():
                logits = model(**batch).logits
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch["labels"].reshape(-1),
                ignore_index=-100,
                label_smoothing=smoothing,
            )

        return loss_of

    def scratch_loss(self, smoothing: float) -> Any:
        """The scratch model's token loss: cross-entropy over the labels, padding ignored."""
        import torch

        def loss_of(model: Any, batch: Any) -> Any:
            logits = model(batch["input_ids"], batch["target_in"])
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch["labels"].reshape(-1),
                ignore_index=-100,
                label_smoothing=smoothing,
            )

        return loss_of

    def validation_loss(self, model: Any, pairs: list[Pair]) -> float:
        """Rule 20: the mean token loss over the validation pairs, in eval mode."""
        import torch

        model.eval()
        total = 0.0
        tokens = 0
        before = self.truncated
        plain = self.scratch_loss(0.0)  # rule 20: no smoothing, so runs compare
        with torch.no_grad():
            size = eval_batch(self.family)
            for start in range(0, len(pairs), size):
                batch = self.encode(pairs[start : start + size])
                count = int((batch["labels"] != -100).sum())
                with self.amp():
                    loss = plain(model, batch) if self.scratch else model(**batch).loss
                total += float(loss) * count
                tokens += count
        self.truncated = before  # only training pairs are counted
        model.train()
        return total / max(1, tokens)

    # ------------------------------------------------------------------ the run
    def execute(self) -> StageResult:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer, MarianMTModel

        from stratal.label.hf import TorchGpu
        from stratal.label.vram import VramManager

        config = self.config
        train, validation = split_pairs(self.run, config.split_version_id)
        total = steps_for(len(train), config.batch_size, config.epochs)
        if total == 0 or not validation:
            raise StratalError(
                f"{len(train)} train pairs and {len(validation)} validation pairs make no run "
                f"at batches of {config.batch_size}.",
                suggested_action="Train on a split with validation pairs and more train pairs.",
            )
        if self.scratch:
            from stratal.translate.seq2seq_config import scratch_size

            model_config = json.loads((self.model_dir / MODEL_CONFIG).read_text(encoding="utf-8"))
            self.vocab = int(model_config["vocab_size"])
            self.pad_id = int(model_config["pad_token_id"])
            size = scratch_size(self.vocab, config.layers, config.width)
            self.parameters = size.parameters
            name = (
                f"a {size.parameters / 1e6:.1f} M-parameter Transformer from random weights "
                f"({config.layers} + {config.layers} layers, width {config.width}; "
                f"{size.embedding / 1e6:.1f} M of it the embedding; {self.base.name}'s tokenizer)"
            )
            self.ctx.emit(stage=STAGE, substage="setup", message=f"Building {name}")
        else:
            name = (
                f"{self.family.display} {self.direction} ({self.family.weights}) "
                f"+ LoRA rank {config.rank}"
            )
            name += f" on {', '.join(config.target_modules)}"
            if config.init_from:
                name += f", continuing {config.init_from}"
            self.ctx.emit(stage=STAGE, substage="setup", message=f"Loading {name}")
        self.attach_lineage()
        with gpu_lease(self.run.engine, holder=f"{self.ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            torch.cuda.reset_peak_memory_stats()
            cap_mb = torch.cuda.get_device_properties(0).total_memory * VRAM_FRACTION / MB
            manager = VramManager(TorchGpu(), sink=self.ctx, stage=STAGE)
            info = ModelInfo(self.base.name, self.base.revision, name, self.family.weights)

            def build() -> _Loaded:
                from stratal.translate.tiny import TinyConfig, TinySeq2Seq

                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_dir, local_files_only=True
                )
                torch.manual_seed(config.seed)  # OC-27: the random weights come from the seed
                tiny = TinyConfig(
                    vocab=self.vocab,
                    pad_id=self.pad_id,
                    layers=config.layers,
                    width=config.width,
                    heads=config.heads,
                    dropout=config.dropout,
                )
                model = TinySeq2Seq(tiny).to("cuda")
                counted = sum(p.numel() for p in model.parameters())
                if counted != self.parameters:  # the estimate's count is the model's
                    raise StratalError(
                        f"Built {counted:,} parameters, expected {self.parameters:,}."
                    )
                if self.parent_folder is not None:  # D7: continue its own trained weights
                    from safetensors.torch import load_file

                    state = load_file(str(self.parent_folder / MODEL_FILE), device="cuda")
                    model.load_state_dict(state, strict=True)
                return _Loaded(model, info)

            def load() -> _Loaded:
                if self.family.name == "nllb":  # D1, D2: bf16, with the pair's NLLB codes
                    from transformers import AutoModelForSeq2SeqLM

                    from stratal.translate.pairs import NLLB_CODES

                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.model_dir,
                        src_lang=NLLB_CODES[config.source_lang],
                        tgt_lang=NLLB_CODES[config.target_lang],
                        local_files_only=True,
                    )
                    base_model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_dir, dtype=torch.bfloat16, local_files_only=True
                    ).to("cuda")
                elif self.family.name in ("t5", "bart"):
                    from transformers import AutoModelForSeq2SeqLM

                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.model_dir, local_files_only=True
                    )
                    base_model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_dir, dtype=torch.bfloat16, local_files_only=True
                    ).to("cuda")
                else:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.model_dir, local_files_only=True
                    )
                    base_model = None
                model = (
                    base_model
                    if base_model is not None
                    else MarianMTModel.from_pretrained(
                        self.model_dir, dtype=torch.float32, local_files_only=True
                    ).to("cuda")
                )
                # Rule 19, OC-27: LoRA's initial weights are random too; from the seed, so two
                # runs with the same seed start alike (and a resume restores them anyway).
                torch.manual_seed(config.seed)
                lora = LoraConfig(
                    r=config.rank,
                    lora_alpha=config.alpha,
                    lora_dropout=config.dropout,
                    target_modules=modules_for(self.family, config.target_modules),
                )
                peft_model = get_peft_model(model, lora)
                if self.parent_folder is not None:
                    self.load_parent(peft_model, self.parent_folder)
                return _Loaded(peft_model, info)

            advice = SCRATCH_OOM_ADVICE if self.scratch else OOM_ADVICE
            try:
                loaded = manager.load(
                    build if self.scratch else load,
                    name=name,
                    estimate_mb=SCRATCH_VRAM_ESTIMATE_MB if self.scratch else VRAM_ESTIMATE_MB,
                )
                return self._train(loaded.model, train, validation, total, cap_mb)
            except Seq2SeqOutOfMemory as exc:
                raise GpuOom(str(exc), suggested_action=advice) from exc
            except torch.OutOfMemoryError as exc:
                raise GpuOom(
                    "Out of GPU memory loading or validating the model.",
                    suggested_action=advice,
                ) from exc
            finally:
                manager.unload()

    def _train(
        self, model: Any, train: list[Pair], validation: list[Pair], total: int, cap_mb: float
    ) -> StageResult:
        import torch

        config = self.config
        trainable = [p for p in model.parameters() if p.requires_grad]
        trainable_parameters = sum(p.numel() for p in trainable)
        if self.scratch:  # rule 29, as S-17b: AdamW (0.9, 0.98)
            optimizer = torch.optim.AdamW(
                trainable,
                lr=config.learning_rate,
                betas=(0.9, 0.98),
                weight_decay=config.weight_decay,
            )
        else:
            optimizer = torch.optim.AdamW(
                trainable, lr=config.learning_rate, weight_decay=config.weight_decay
            )
        opened = _Opened(model, optimizer)

        def load_weights(m: Any, state: dict[str, Any]) -> None:
            m.load_state_dict({k: v.to("cuda") for k, v in state.items()}, strict=True)

        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=f"Batch {config.batch_size} · {config.max_tokens} tokens · {total:,} steps · "
            f"{trainable_parameters / 1e6:.2f} M trainable parameters · "
            f"{len(train):,} train pairs",
            metrics={"trainable_parameters": trainable_parameters, "total_steps": total},
        )
        step = 0
        history: list[dict[str, Any]] = []
        latest = lora_checkpoint.latest(self.folder)
        if latest is not None and json.loads(latest.read_text())["config_hash"] == self.hash:
            meta = lora_checkpoint.restore(latest, opened, load_weights if self.scratch else None)
            step, history = int(meta["step"]), list(meta["history"])
            self.truncated = int(meta.get("truncated", 0))
            self.ctx.emit(
                stage=STAGE,
                substage="resume",
                message=f"Resuming at step {step:,} of {total:,} from the checkpoint",
                metrics={"step": step},
            )
        if not history and self.scratch and config.init_from:  # D7, RUN-1.10.AC4
            start_val = self.validation_loss(model, validation)
            history.append({"step": 0, "val_loss": round(start_val, 6), "start": True})
            self.ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Validation loss of {config.init_from}, the model it continues: "
                f"{start_val:.4f}",
                metrics={"start_val_loss": round(start_val, 6)},
            )
        if not history and not self.scratch:
            with model.disable_adapter():
                base_val = self.validation_loss(model, validation)
            history.append({"step": 0, "val_loss": round(base_val, 6), "base": True})
            self.ctx.emit(
                stage=STAGE,
                substage="validate",
                message=f"Validation loss of the base: {base_val:.4f} ({len(validation)} pairs)",
                metrics={"base_val_loss": round(base_val, 6)},
            )
            if config.init_from:  # RUN-1.10.AC4: where the continued adapter starts
                start_val = self.validation_loss(model, validation)
                history[0]["start_val_loss"] = round(start_val, 6)
                self.ctx.emit(
                    stage=STAGE,
                    substage="validate",
                    message=f"Validation loss of {config.init_from}, the adapter it continues: "
                    f"{start_val:.4f}",
                    metrics={"start_val_loss": round(start_val, 6)},
                )
        # From scratch there is no base to measure: a random model's loss is about ln(vocab).
        base_val = float(history[0]["val_loss"]) if history and history[0].get("base") else None
        if (
            0 < step < total
            and step % config.validate_every_steps == 0
            and (not history or history[-1]["step"] != step)
        ):
            self._validate(model, validation, step, history, base_val)  # E-037, as the image run
        last_save = time.monotonic()
        window: list[float] = []
        shown = time.monotonic()

        def on_step(report: StepReport) -> None:
            nonlocal shown
            window.append(report.loss)
            now = time.monotonic()
            if now - shown < PROGRESS_EVERY_S and report.step + 1 < total:
                return
            shown = now
            anon = anon_mb()
            self.peak_anon_mb = max(self.peak_anon_mb, anon)
            self.ctx.emit(
                stage=STAGE,
                substage="train",
                message=f"Step {report.step + 1:,}/{total:,} · "
                f"loss {sum(window) / len(window):.4f}",
                step=report.step + 1,
                total=total,
                metrics={
                    "loss": round(sum(window) / len(window), 5),
                    "learning_rate": report.learning_rate,
                    "step_s": round(report.seconds, 4),
                    "grad_norm": round(report.grad_norm, 4),
                    "vram_headroom_mb": round(cap_mb - torch.cuda.max_memory_reserved() / MB, 1),
                    "rss_anon_mb": round(anon, 1),
                    "truncated": self.truncated,
                },
            )
            window.clear()

        def batch_of(indices: list[int]) -> dict[str, Any]:
            return self.encode([train[i] for i in indices])

        def rate(s: int) -> float:
            return lr_at(
                s,
                learning_rate=config.learning_rate,
                warmup_steps=config.warmup_steps,
                schedule=config.schedule,
                total=total,
            )

        loss_of: Any = None  # the model's own loss, as before Addendum C
        if self.scratch:
            loss_of = self.scratch_loss(config.label_smoothing)
        elif config.label_smoothing > 0:
            loss_of = self.lora_loss(config.label_smoothing)
        elif self.family.weights == "bf16":  # D1: NLLB's own loss, under bf16 autocast
            loss_of = self.own_loss()

        every = [config.validate_every_steps, config.checkpoint_every_steps]
        while step < total:
            end = next_boundary(step, total, config.accumulate, every)
            done = train_seq2seq_lora_steps(
                model, optimizer, batch_of, step, end,
                rows=len(train), batch_size=config.batch_size, seed=config.seed,
                lr_at=rate, loss_of=loss_of, on_step=on_step, should_stop=self.ctx.should_stop,
                accumulate=config.accumulate, total=total, clip_norm=config.grad_clip,
            )  # fmt: skip
            step = done.next_step
            request = self.ctx.stop_request() if done.stopped else None
            if request == "cancel":
                raise JobCancelled(self.ctx.job_id)
            if request == "pause":
                self.checkpoint(opened, step, total, history)
                self.record_partial(history)
                self.ctx.emit(
                    stage=STAGE,
                    substage="pause",
                    message=f"Paused at step {step:,} of {total:,}; the checkpoint is kept",
                    step=step,
                    total=total,
                )
                raise JobPaused(self.ctx.job_id)
            if step < total and step % config.validate_every_steps == 0:
                self._validate(model, validation, step, history, base_val)
            if step < total and (
                step % config.checkpoint_every_steps == 0
                or time.monotonic() - last_save >= config.checkpoint_every_s
            ):
                self.checkpoint(opened, step, total, history)
                last_save = time.monotonic()
        final = self._validate(model, validation, step, history, base_val)
        self.ctx.emit(
            stage=STAGE,
            substage="save",
            message="Saving the model" if self.scratch else "Saving adapter",
        )
        metrics: dict[str, MetricValue] = {
            "val_loss": round(final, 6),
            "steps": total,
            "trainable_parameters": trainable_parameters,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "truncated": self.truncated,
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
            "peak_anon_mb": round(max(self.peak_anon_mb, anon_mb()), 1),
        }
        if base_val is not None:
            metrics["base_val_loss"] = round(base_val, 6)
        if history and history[0].get("start_val_loss") is not None:
            metrics["start_val_loss"] = float(history[0]["start_val_loss"])
        if history and history[0].get("start"):
            metrics["start_val_loss"] = float(history[0]["val_loss"])
        version_id = self.register(model, history, metrics)
        freed = self.remove_checkpoints()
        if self.scratch:
            what = (
                f"the model {int(metrics['model_bytes']) / MB:.1f} MB "
                f"({self.parameters / 1e6:.1f} M parameters, {self.base.name}'s tokenizer); "
                f"validation loss {final:.4f}"
            )
        else:
            what = (
                f"adapter {int(metrics['adapter_bytes']) / MB:.1f} MB on {self.base_model}; "
                f"validation loss {final:.4f} against the base's {base_val:.4f}"
            )
        self.ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Registered {version_id}: {what}; {self.truncated:,} pairs cut at "
            f"{config.max_tokens} tokens; checkpoints removed ({freed / MB:.1f} MB)",
            metrics={**metrics, "model_version_id": version_id},
        )
        return StageResult(metrics={**metrics, "model_version_id": version_id})

    def _validate(
        self,
        model: Any,
        validation: list[Pair],
        step: int,
        history: list[dict[str, Any]],
        base_val: float | None,
    ) -> float:
        value = self.validation_loss(model, validation)
        history.append({"step": step, "val_loss": round(value, 6)})
        metrics: dict[str, MetricValue] = {"val_loss": round(value, 6), "step": step}
        against = ""
        if base_val is not None:
            metrics["base_val_loss"] = round(base_val, 6)
            against = f" (base {base_val:.4f})"
        self.ctx.emit(
            stage=STAGE,
            substage="validate",
            message=f"Validation loss {value:.4f} at step {step:,}{against}",
            metrics=metrics,
        )
        return value


def run_seq2seq(run: StageRun) -> StageResult:
    config = Seq2SeqStageConfig.model_validate(run.config)
    training = _Seq2SeqRun(run, config)
    finished = training.already_registered()
    if finished is not None:
        return finished
    import resource

    result = training.execute()
    result.metrics["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return result
