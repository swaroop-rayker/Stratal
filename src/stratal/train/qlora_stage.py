# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and bitsandbytes exist only in the GPU image.
"""The ``qlora`` stage: QLoRA of the LLM on a split of instruction pairs (LLM-5.1, ADR-0014
Addendum B).

One run, in one child process on the GPU queue, under the lease and the 0.85 cap:

1. Every accepted train and test pair is rendered with the base's own chat template,
   thinking off, and tokenized; the labels are the answer and its closing ``<|im_end|>``
   (rules 3, 4). A pair longer than ``max_tokens`` is left out, never cut (rule 2).
2. The base loads in 4-bit with LoRA through :class:`~stratal.train.qlora_state.QloraState`,
   under the VRAM manager, so load and unload show VRAM before and after (MON-3.3).
3. The base's held-out loss (the adapter disabled) is measured before step 1 (rule 14).
4. Each epoch's batches come from ``token_batches`` (rule 8); ``accumulate`` batches make
   one optimizer update. Checkpoints hold the adapter, the 8-bit optimizer state, the
   schedule and the random states, every ``checkpoint_every_s`` and at each epoch's end,
   only ever between updates (rule 10). A pause checkpoints and exits; a resume continues
   at the saved update.
5. The adapter's held-out loss is measured, the adapter is registered as an ``adapter``
   version of a lineage whose base is the pulled model (rules 12, 14), and the checkpoints
   go.

The owner's units come in :class:`QloraUnits`; tests pass fakes.
"""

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
from stratal.data.corpus import chat_messages
from stratal.db.models import Dataset, EvalReport, ModelVersion
from stratal.eval.adapter_eval import compare_token_loss
from stratal.label.models import ModelInfo
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import PretrainedModel, get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.context import JobCancelled, JobContext, JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.manifest import STATUS_ACCEPTED
from stratal.train import checkpoint as ckpt
from stratal.train.config import QloraConfig
from stratal.train.qlora_eval import IGNORE, AnswerBatch, HeldOutLoss, held_out_loss
from stratal.train.qlora_state import QloraState, qlora_oom_error, token_batches

STAGE = "qlora"
VRAM_FRACTION = 0.85
"""The per-process cap (ADR-0006 rule 8)."""
PROGRESS_EVERY_S = 1.0
MB = 2**20
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
RUN_FILE = "run.json"
FORMAT = 1


@dataclass(frozen=True)
class QloraUnits:
    """The owner's units the stage calls (ADR-0012); tests pass fakes."""

    state: type[QloraState] = QloraState
    batches: Callable[..., list[list[int]]] = token_batches
    held_out: Callable[..., HeldOutLoss] = held_out_loss
    oom_error: Callable[..., GpuOom] = qlora_oom_error


OWNER_UNITS = QloraUnits()


# ---------------------------------------------------------------------------- the pairs


@dataclass(frozen=True)
class Pair:
    ids: list[int]
    answer_from: int
    """The index of the answer's first token: labels before it are ``IGNORE``."""


@dataclass
class Pairs:
    train: list[Pair] = field(default_factory=lambda: list[Pair]())
    test: list[Pair] = field(default_factory=lambda: list[Pair]())
    left_out: dict[str, int] = field(default_factory=lambda: {"train": 0, "test": 0})


def render_pair(tokenizer: Any, record: dict[str, Any]) -> Pair:
    """A pair as the model is trained on it (rules 3 and 4): the prompt is the template's,
    thinking off, up to the start of the answer; the answer is followed by ``<|im_end|>``.

    The two parts are tokenized apart and joined, so the boundary is exact; the joined
    text is checked against the template's rendering of the whole exchange."""
    messages = chat_messages(record)
    prompt = tokenizer.apply_chat_template(
        messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    whole = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    answer = messages[1]["content"] + "<|im_end|>"
    if not whole.startswith(prompt + answer):
        raise StratalError(
            "The base's chat template does not render an answer after the prompt as "
            "expected; the answer's labels cannot be placed (ADR-0014 Addendum B rule 4).",
            suggested_action="Check the pulled tokenizer's chat template.",
        )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return Pair(ids=[*prompt_ids, *answer_ids], answer_from=len(prompt_ids))


def read_pairs(
    run: StageRun, version_id: str, tokenizer: Any, max_tokens: int, ctx: JobContext
) -> Pairs:
    pairs = Pairs()
    with Session(run.engine) as session:
        rows = registry.load_version(
            session, run.data_dir, version_id, columns=["status", "split", "record"]
        )
        for row in rows:
            split = row.get("split")
            if row.get("status") != STATUS_ACCEPTED or split not in ("train", "test"):
                continue
            pair = render_pair(tokenizer, json.loads(str(row["record"])))
            if len(pair.ids) > max_tokens:
                pairs.left_out[split] += 1
                continue
            (pairs.train if split == "train" else pairs.test).append(pair)
    ctx.emit(
        stage=STAGE,
        substage="setup",
        message=f"{len(pairs.train):,} train and {len(pairs.test):,} test pairs; left out "
        f"{pairs.left_out['train']:,} train and {pairs.left_out['test']:,} test pairs over "
        f"{max_tokens} tokens",
        metrics={
            "train_pairs": len(pairs.train),
            "test_pairs": len(pairs.test),
            "left_out_train": pairs.left_out["train"],
            "left_out_test": pairs.left_out["test"],
        },
    )
    return pairs


def make_batch(pairs: Sequence[Pair], indices: Sequence[int], pad_id: int) -> AnswerBatch:
    """Padded on the right; labels ``IGNORE`` outside each answer."""
    chosen = [pairs[i] for i in indices]
    width = max(len(p.ids) for p in chosen)
    ids = torch.full((len(chosen), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(chosen), width), dtype=torch.long)
    labels = torch.full((len(chosen), width), IGNORE, dtype=torch.long)
    for row, pair in enumerate(chosen):
        n = len(pair.ids)
        ids[row, :n] = torch.tensor(pair.ids)
        mask[row, :n] = 1
        labels[row, pair.answer_from : n] = ids[row, pair.answer_from : n]
    return AnswerBatch(input_ids=ids, attention_mask=mask, labels=labels, pairs=len(chosen))


def _on_card(batch: AnswerBatch) -> AnswerBatch:
    return AnswerBatch(
        input_ids=batch.input_ids.cuda(),
        attention_mask=batch.attention_mask.cuda(),
        labels=batch.labels.cuda(),
        pairs=batch.pairs,
    )


# ---------------------------------------------------------------------------- checkpoints


@dataclass
class Position:
    """Where training stands: ``batches_done`` batches of ``epoch`` (0-based) are trained,
    and ``updates`` optimizer updates are made in all. Always at an update boundary."""

    epoch: int = 0
    batches_done: int = 0
    updates: int = 0


def _flatten_optimizer(optimizer: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """bnb nests its quantised state one dict deeper (S-12): keys are paths joined by "/"."""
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


def save_checkpoint(
    folder: Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    position: Position,
    config_hash_: str,
    history: list[dict[str, Any]],
    base_loss: dict[str, Any],
    scaler: Any = None,
) -> Path:
    """Adapter, optimizer, schedule and random states (rule 10); nothing is pickled (NFR-8).
    Written through temporary names; older checkpoints are removed after."""
    from peft.utils import get_peft_model_state_dict

    folder.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"adapter/{k}": v.detach().cpu().contiguous()
        for k, v in get_peft_model_state_dict(model).items()
    }
    optim_tensors, optim_meta = _flatten_optimizer(optimizer)
    tensors.update(optim_tensors)
    tensors["rng/torch"] = torch.get_rng_state()
    for index, rng in enumerate(torch.cuda.get_rng_state_all()):
        tensors[f"rng/cuda/{index}"] = rng
    version, internal, gauss = random.getstate()
    meta = {
        "format": FORMAT,
        "kind": "qlora",
        "config_hash": config_hash_,
        "position": position.__dict__,
        "history": history,
        "base_held_out": base_loss,
        "optimizer": optim_meta,
        "scheduler": scheduler.state_dict(),
        "python_random": [version, list(internal), gauss],
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    stem = f"ckpt-{position.updates:09d}"
    _write(folder / f"{stem}.safetensors", lambda p: save_file(tensors, str(p)))
    _write(folder / f"{stem}.json", lambda p: p.write_text(json.dumps(meta), encoding="utf-8"))
    for old in folder.glob("ckpt-*"):
        if not old.name.startswith(stem):
            old.unlink(missing_ok=True)
    return folder / f"{stem}.json"


def restore_checkpoint(
    meta_path: Path, *, model: Any, optimizer: Any, scheduler: Any, scaler: Any = None
) -> dict:
    from peft.utils import set_peft_model_state_dict

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tensors = load_file(str(meta_path.with_suffix(".safetensors")))
    adapter = {
        k.removeprefix("adapter/"): v for k, v in tensors.items() if k.startswith("adapter/")
    }
    result = set_peft_model_state_dict(model, adapter)
    if getattr(result, "unexpected_keys", None):
        raise StratalError(
            f"The checkpoint {meta_path.name} does not fit this adapter.",
            suggested_action="Cancel the run, which removes its checkpoint, and start it again.",
        )
    optimizer.load_state_dict(_unflatten_optimizer(tensors, meta["optimizer"]))
    scheduler.load_state_dict(meta["scheduler"])
    if scaler is not None and meta.get("scaler"):
        scaler.load_state_dict(meta["scaler"])
    torch.set_rng_state(tensors["rng/torch"])
    cuda = [tensors[k] for k in sorted(tensors) if k.startswith("rng/cuda/")]
    if cuda:
        torch.cuda.set_rng_state_all(cuda)
    version, internal, gauss = meta["python_random"]
    random.setstate((version, tuple(internal), gauss))
    return meta


# ---------------------------------------------------------------------------- the run


def anon_mb() -> float:
    """This process's anonymous memory (``RssAnon``), in MiB. Its RSS and the cgroup's
    peak also count the weights file's mapped pages and page cache, which the kernel
    reclaims at the container's limit (ADR-0014 Addendum B rule 19)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class _Loaded:
    """A :class:`QloraState` as the VRAM manager's model: ``info`` and ``close``."""

    def __init__(self, state: QloraState, info: ModelInfo) -> None:
        self.state = state
        self._info = info

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        self.state.close()


def _schedule(optimizer: Any, config: QloraConfig, total_updates: int) -> Any:
    warmup = min(config.warmup_steps, max(total_updates - 1, 0))

    def factor(update: int) -> float:
        if warmup and update < warmup:
            return (update + 1) / warmup
        if config.schedule == "constant":
            return 1.0
        span = max(total_updates - warmup, 1)
        done = min(update - warmup, span) / span
        if config.schedule == "linear":  # Addendum C Q1
            return 1.0 - done
        return 0.5 * (1 + math.cos(math.pi * done))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class _QloraRun:
    def __init__(self, run: StageRun, config: QloraConfig, units: QloraUnits) -> None:
        self.run = run
        self.ctx: JobContext = run.ctx
        self.config = config
        self.units = units
        self.hash = config_hash(config.model_dump(mode="json"))
        self.folder = ckpt.checkpoint_dir(run.data_dir, run.ctx.job_id)
        self.base: PretrainedModel = get_model(config.base, models_dir=models_dir(run.data_dir))
        self.model_dir = local_path(models_dir(run.data_dir), config.base)
        self.base_model = f"{self.base.name}@{self.base.revision}"
        self.lineage_id = ""
        self.base_id = ""
        self.parent_folder: Path | None = None
        """Addendum C3: the adapter this run continues, when ``init_from`` is set."""
        self.pad_id = 0
        self.peak_anon_mb = anon_mb()

    # ------------------------------------------------------------------ registry
    def attach_lineage(self) -> None:
        version_id = self.run.input_version_id
        assert version_id is not None
        with Session(self.run.engine) as session, session.begin():
            version = registry.get_version(session, version_id)
            dataset = session.get(Dataset, version.dataset_id)
            assert dataset is not None
            spec = {"name": "qlora", "base": self.base.name, "revision": self.base.revision}
            lineage = store.ensure_lineage(
                session,
                model_spec=spec,
                dataset_id=dataset.id,
                dataset_slug=dataset.slug,
                input_shape=[],
                classes=[],
                parameters=0,
                task="lm",
                name=f"{self.base.display.split(' (')[0]} · QLoRA",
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
            if self.config.init_from:  # Addendum C3: checked when the job was made
                parent = session.get(ModelVersion, self.config.init_from)
                if parent is None or not parent.weights_path or parent.weights_deleted_at:
                    raise StratalError(
                        f"{self.config.init_from}, the adapter to continue, has no weights now.",
                        suggested_action="Start from the base, or from another adapter.",
                    )
                self.parent_folder = self.run.data_dir / parent.weights_path

    def load_parent(self, model: Any) -> None:
        """Addendum C3: the continued adapter's weights, every LoRA tensor of them."""
        from peft.utils import set_peft_model_state_dict

        assert self.parent_folder is not None
        state = load_file(str(self.parent_folder / ADAPTER_FILE), device="cuda")
        result = set_peft_model_state_dict(model, state)
        missing = [k for k in result.missing_keys if "lora_" in k]
        if result.unexpected_keys or missing:
            raise StratalError(
                f"The adapter {self.config.init_from} does not fit this model: "
                f"{len(missing)} LoRA weights missing, {len(result.unexpected_keys)} unexpected.",
                suggested_action="Continue it with its own rank, targets and quantisation.",
            )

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
        self, model: Any, history: list[dict[str, Any]], metrics: dict[str, MetricValue]
    ) -> str:
        """Write the adapter, then mark the version ``trained`` (REG-1.1, REG-1.3)."""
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
            adapter_config = model.peft_config["default"].to_dict()
            adapter_config["base_model_name_or_path"] = self.base_model
            (partial / ADAPTER_CONFIG).write_text(
                json.dumps(adapter_config, indent=2, default=str), encoding="utf-8"
            )
            (partial / RUN_FILE).write_text(
                json.dumps(
                    {
                        "version_id": version_id,
                        "base_model": self.base_model,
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

    def checkpoint(
        self,
        opened: Any,
        scheduler: Any,
        position: Position,
        history: list[dict[str, Any]],
        base_loss: dict[str, Any],
    ) -> None:
        started = time.perf_counter()
        meta = save_checkpoint(
            self.folder,
            model=opened.model,
            optimizer=opened.optimizer,
            scheduler=scheduler,
            position=position,
            config_hash_=self.hash,
            history=history,
            base_loss=base_loss,
            scaler=getattr(opened, "scaler", None),
        )
        size = meta.stat().st_size + meta.with_suffix(".safetensors").stat().st_size
        with Session(self.run.engine) as session, session.begin():
            store.record_checkpoint(
                session,
                job_id=self.ctx.job_id,
                lineage_id=self.lineage_id,
                path=meta.relative_to(self.run.data_dir).as_posix(),
                size=size,
                global_step=position.updates,
                epoch=position.epoch,
            )
        self.ctx.emit(
            stage=STAGE,
            substage="checkpoint",
            message=f"Update {position.updates:,} · saving adapter ({size / MB:.1f} MB, "
            f"{1000 * (time.perf_counter() - started):.0f} ms)",
            metrics={"checkpoint_mb": round(size / MB, 2), "update": position.updates},
        )

    # ------------------------------------------------------------------ training
    def execute(self) -> StageResult:
        from transformers import AutoTokenizer

        from stratal.label.hf import TorchGpu
        from stratal.label.vram import VramManager

        config = self.config
        version_id = self.run.input_version_id
        if version_id is None:
            raise StratalError("The qlora stage was given no dataset version.")
        tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.pad_id = int(pad_id)
        pairs = read_pairs(self.run, version_id, tokenizer, config.max_tokens, self.ctx)
        if not pairs.train or not pairs.test:
            raise StratalError(
                f"{version_id} has {len(pairs.train)} train and {len(pairs.test)} test pairs "
                f"within {config.max_tokens} tokens; QLoRA needs both.",
                suggested_action="Train on a split with train and test rows, or raise max_tokens.",
            )
        train_lengths = [len(p.ids) for p in pairs.train]
        epochs_batches = [
            len(self.units.batches(train_lengths, config.token_budget, seed=config.seed, epoch=e))
            for e in range(config.epochs)
        ]
        total_updates = sum(math.ceil(n / config.accumulate) for n in epochs_batches)
        test_batches = [
            make_batch(pairs.test, indices, pad_id)
            for indices in self.units.batches(
                [len(p.ids) for p in pairs.test], config.token_budget, seed=0, epoch=0
            )
        ]
        self.attach_lineage()
        random.seed(config.seed)

        with gpu_lease(self.run.engine, holder=f"{self.ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            cap_mb = torch.cuda.get_device_properties(0).total_memory * VRAM_FRACTION / MB
            manager = VramManager(TorchGpu(), sink=self.ctx, stage=STAGE)
            name = (
                f"{self.base.display.split(' (')[0]} in 4-bit {config.quant_type} "
                f"({config.compute_dtype} compute) + LoRA rank {config.rank}"
            )
            if config.init_from:
                name += f", continuing {config.init_from}"
            info = ModelInfo(self.base.name, self.base.revision, name, config.quant_type)
            state = self.units.state(model_dir=self.model_dir, config=config)

            def load() -> _Loaded:
                opened = state.open()
                if self.parent_folder is not None:
                    self.load_parent(opened.model)
                return _Loaded(state, info)

            try:
                manager.load(load, name=name, estimate_mb=1600)
            except torch.OutOfMemoryError as exc:
                raise self.units.oom_error(
                    token_budget=config.token_budget,
                    max_tokens=config.max_tokens,
                    peak_mb=torch.cuda.max_memory_allocated() / MB,
                    cap_mb=cap_mb,
                ) from exc
            try:
                result = self._train(state, pairs, test_batches, total_updates, cap_mb)
            finally:
                manager.unload()
        return result

    def _train(
        self,
        state: QloraState,
        pairs: Pairs,
        test_batches: list[AnswerBatch],
        total_updates: int,
        cap_mb: float,
    ) -> StageResult:
        config = self.config
        opened = state.opened
        assert opened is not None
        model, optimizer = opened.model, opened.optimizer
        scaler = getattr(opened, "scaler", None)  # fp16 compute only (Addendum C Q3)
        scheduler = _schedule(optimizer, config, total_updates)
        self.ctx.emit(
            stage=STAGE,
            substage="setup",
            message=f"Gradient checkpointing on · {opened.trainable_parameters / 1e6:.1f} M "
            f"trainable parameters · {', '.join(config.target_modules)} · "
            f"{config.epochs} epoch(s), {total_updates:,} updates of {config.accumulate} "
            f"steps of ≤ {config.token_budget} tokens",
            metrics={
                "trainable_parameters": opened.trainable_parameters,
                "footprint_mb": round(opened.footprint_mb, 1),
                "total_updates": total_updates,
            },
        )
        position = Position()
        history: list[dict[str, Any]] = []
        base_loss: dict[str, Any] = {}
        latest = ckpt.latest(self.folder)
        if latest is not None and json.loads(latest.read_text())["config_hash"] == self.hash:
            meta = restore_checkpoint(
                latest, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler
            )
            position = Position(**meta["position"])
            history, base_loss = list(meta["history"]), dict(meta["base_held_out"])
            self.ctx.emit(
                stage=STAGE,
                substage="resume",
                message=f"Resuming at update {position.updates:,} of {total_updates:,} "
                f"(epoch {position.epoch + 1}, batch {position.batches_done:,})",
                metrics={"update": position.updates},
            )
        if not base_loss:
            with model.disable_adapter():
                measured = self.units.held_out(model, (_on_card(b) for b in test_batches))
            base_loss = measured.__dict__
            history.append({"epoch": 0, "held_out_loss": round(measured.loss, 5)})
            self.ctx.emit(
                stage=STAGE,
                substage="held_out",
                message=f"Held-out loss of the base: {measured.loss:.4f} ({measured.pairs:,} "
                f"pairs, {measured.tokens:,} tokens)",
                metrics={"base_held_out_loss": round(measured.loss, 5)},
            )
            if config.init_from:  # RUN-1.10.AC4: where the continued adapter starts
                started = self.units.held_out(model, (_on_card(b) for b in test_batches))
                base_loss["start_loss"] = started.loss
                self.ctx.emit(
                    stage=STAGE,
                    substage="held_out",
                    message=f"Held-out loss of {config.init_from}, the adapter it continues: "
                    f"{started.loss:.4f}",
                    metrics={"start_held_out_loss": round(started.loss, 5)},
                )
        model.train()
        last_save = last_progress = time.monotonic()
        started = time.monotonic()
        window: list[float] = []
        tokens_seen = 0
        for epoch in range(position.epoch, config.epochs):
            lengths = [len(p.ids) for p in pairs.train]
            batches = self.units.batches(
                lengths, config.token_budget, seed=config.seed, epoch=epoch
            )
            start = position.batches_done if epoch == position.epoch else 0
            pending = 0
            step_started = time.perf_counter()
            for index in range(start, len(batches)):
                batch = _on_card(make_batch(pairs.train, batches[index], self.pad_id))
                try:
                    loss = model(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        labels=batch.labels,
                    ).loss
                    scaled = loss / config.accumulate
                    (scaler.scale(scaled) if scaler is not None else scaled).backward()
                except torch.OutOfMemoryError as exc:
                    optimizer.zero_grad(set_to_none=True)
                    raise self.units.oom_error(
                        token_budget=config.token_budget,
                        max_tokens=config.max_tokens,
                        peak_mb=torch.cuda.max_memory_allocated() / MB,
                        cap_mb=cap_mb,
                    ) from exc
                window.append(float(loss.detach()))
                tokens_seen += int(batch.attention_mask.sum())
                pending += 1
                last_of_epoch = index == len(batches) - 1
                if pending < config.accumulate and not last_of_epoch:
                    continue
                if scaler is not None:  # fp16: unscale, skip a step with inf, adjust the scale
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                position = Position(epoch, index + 1, position.updates + 1)
                now = time.monotonic()
                if now - last_progress >= PROGRESS_EVERY_S or position.updates == total_updates:
                    self._progress(
                        position,
                        total_updates,
                        window,
                        tokens_seen,
                        now - started,
                        step_started,
                        cap_mb,
                        optimizer,
                    )
                    window, last_progress = [], now
                step_started = time.perf_counter()
                if last_of_epoch:
                    position = Position(epoch + 1, 0, position.updates)
                request = self.ctx.stop_request()
                if request == "cancel":
                    raise JobCancelled(self.ctx.job_id)
                if (
                    request == "pause"
                    or last_of_epoch
                    or now - last_save >= config.checkpoint_every_s
                ):
                    self.checkpoint(opened, scheduler, position, history, base_loss)
                    last_save = time.monotonic()
                if request == "pause":
                    self.record_partial(history)
                    self.ctx.emit(
                        stage=STAGE,
                        substage="pause",
                        message=f"Paused at update {position.updates:,} of {total_updates:,}; "
                        "the checkpoint is kept",
                        step=position.updates,
                        total=total_updates,
                    )
                    raise JobPaused(self.ctx.job_id)
        measured = self.units.held_out(model, (_on_card(b) for b in test_batches))
        history.append({"epoch": config.epochs, "held_out_loss": round(measured.loss, 5)})
        improved = measured.loss < base_loss["loss"]
        self.ctx.emit(
            stage=STAGE,
            substage="held_out",
            message=f"Held-out loss with the adapter: {measured.loss:.4f}, against the base's "
            f"{base_loss['loss']:.4f} ({'better' if improved else 'not better'})",
            metrics={"held_out_loss": round(measured.loss, 5)},
        )
        metrics: dict[str, MetricValue] = {
            "held_out_loss": round(measured.loss, 5),
            "base_held_out_loss": round(float(base_loss["loss"]), 5),
            "held_out_tokens": measured.tokens,
            "held_out_pairs": measured.pairs,
            "train_pairs": len(pairs.train),
            "left_out_train": pairs.left_out["train"],
            "left_out_test": pairs.left_out["test"],
            "trainable_parameters": opened.trainable_parameters,
            "updates": position.updates,
            **(
                {"start_held_out_loss": round(float(base_loss["start_loss"]), 5)}
                if base_loss.get("start_loss") is not None
                else {}
            ),
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
            "peak_anon_mb": round(max(self.peak_anon_mb, anon_mb()), 1),
        }
        version_id = self.register(model, history, metrics)
        if self.run.input_version_id is not None:
            comp = compare_token_loss(
                [float(base_loss["loss"])],
                [float(measured.loss)],
                token_counts=[max(1, int(measured.tokens))],
            )
            with Session(self.run.engine) as session, session.begin():
                session.add(
                    EvalReport(
                        version_id=self.run.input_version_id,
                        kind="adapter_eval",
                        report={
                            **comp.to_report(),
                            "base_model": self.base_model,
                            "family": self.base.family or "qwen3",
                            "role": self.base.role,
                            "pairs": measured.pairs,
                        },
                        job_id=self.ctx.job_id,
                        model_version_id=version_id,
                    )
                )
        freed = self.remove_checkpoints()
        self.ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Registered {version_id}: adapter {int(metrics['adapter_bytes']) / MB:.1f} MB "
            f"on {self.base_model}; checkpoints removed ({freed / MB:.1f} MB); peak anonymous "
            f"memory {float(metrics['peak_anon_mb']) / 1024:.2f} GB (the container's own peak "
            "also counts the weights file's page cache, reclaimed at its limit)",
            metrics={**metrics, "model_version_id": version_id},
        )
        return StageResult(metrics={**metrics, "model_version_id": version_id})

    def _progress(
        self,
        position: Position,
        total: int,
        window: list[float],
        tokens: int,
        elapsed: float,
        step_started: float,
        cap_mb: float,
        optimizer: Any,
    ) -> None:
        loss = sum(window) / len(window) if window else float("nan")
        reserved = torch.cuda.max_memory_reserved() / MB
        anon = anon_mb()
        self.peak_anon_mb = max(self.peak_anon_mb, anon)
        self.ctx.emit(
            stage=STAGE,
            substage="train",
            message=f"Update {position.updates:,}/{total:,} · loss {loss:.4f}",
            step=position.updates,
            total=total,
            metrics={
                "loss": round(loss, 5),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "update_s": round(time.perf_counter() - step_started, 3),
                "tokens_per_s": round(tokens / elapsed, 1) if elapsed > 0 else 0.0,
                "vram_headroom_mb": round(cap_mb - reserved, 1),
                "rss_anon_mb": round(anon, 1),
                "epoch": position.epoch + 1,
            },
        )


def run_qlora(run: StageRun, units: QloraUnits = OWNER_UNITS) -> StageResult:
    """Run one QLoRA stage (LLM-5.1). ``units`` are the owner's; tests pass fakes."""
    config = QloraConfig.model_validate(run.config)
    training = _QloraRun(run, config, units)
    finished = training.already_registered()
    if finished is not None:
        return finished
    import resource

    result = training.execute()
    result.metrics["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return result
