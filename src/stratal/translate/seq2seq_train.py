# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""The seq2seq training steps (TRANS-1.2, EVAL-1.4; ADR-0028 rules 18 to 20 and 29).

Owner units (ADR-0012, ADR-0028 rule 41): :func:`step_pairs` and
:func:`train_seq2seq_lora_steps`. Handed to the agent at the owner's request on 2026-12-11
("You write them"), to the contracts below.

One loop trains both kinds of seq2seq run: a LoRA on a MarianMT base (the model computes
its own loss from ``labels``) and the scratch model (the stage passes a loss with label
smoothing). The stage owns the model, optimizer, checkpoints and events; this module owns
which pairs each step sees and what one step does.

What spike S-17 found and the contracts build on: batch 16 at 128 tokens fits the card
under the 0.85 cap and batch 32 spills past it; gradient clipping at 1.0 keeps the scratch
model stable; every random choice from the seed and the step makes a resume replay the
steps it missed.

Tests: ``tests/unit/test_TRANS_1_2_seq2seq_train.py`` (dev for :func:`step_pairs`; PyTorch
for the loop, a tiny model on the CPU).
"""

import math
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

STEP_SEED_FACTOR = 1_000_003
"""A step's dropout is seeded ``seed * STEP_SEED_FACTOR + step``."""
CLIP_NORM = 1.0


class Seq2SeqOutOfMemory(Exception):
    """The device ran out of memory at a step; the stage reports ``gpu_oom``."""

    def __init__(self, step: int, batch_size: int) -> None:
        super().__init__(f"Out of GPU memory at step {step} with batches of {batch_size} pairs.")
        self.step, self.batch_size = step, batch_size


@dataclass(frozen=True)
class StepReport:
    step: int
    loss: float
    learning_rate: float
    grad_norm: float
    seconds: float


@dataclass(frozen=True)
class StepsDone:
    next_step: int
    """The first step not done: where the run continues."""
    stopped: bool
    """``should_stop`` ended the call before ``stop``."""
    losses: list[float] = field(default_factory=list)


def step_pairs(step: int, *, batch_size: int, rows: int, seed: int) -> list[int]:
    """The training pairs of step ``step`` (rule 19).

    Must satisfy:

    1. An epoch is ``rows // batch_size`` steps; pairs left over at an epoch's end are not
       used in it. ``epoch, within = divmod(step, rows // batch_size)``.
    2. Each epoch's order is ``list(range(rows))`` shuffled by
       ``random.Random(f"seq2seq:{seed}:{epoch}")``; the step takes
       ``order[within * batch_size : (within + 1) * batch_size]``.
    3. Raises ``ValueError`` when ``batch_size < 1``, ``rows < batch_size`` or ``step < 0``.
    """
    if step < 0 or batch_size < 1 or rows < batch_size:
        raise ValueError(f"No pairs for step {step} with batch_size {batch_size} of {rows} rows.")
    epoch, within = divmod(step, rows // batch_size)
    order = list(range(rows))
    random.Random(f"seq2seq:{seed}:{epoch}").shuffle(order)
    return order[within * batch_size : (within + 1) * batch_size]


def train_seq2seq_lora_steps(
    model: Any,
    optimizer: Any,
    batch_of: Callable[[list[int]], Mapping[str, Any]],
    start: int,
    stop: int,
    *,
    rows: int,
    batch_size: int,
    seed: int,
    lr_at: Callable[[int], float],
    loss_of: Callable[[Any, Mapping[str, Any]], Any] | None = None,
    on_step: Callable[[StepReport], None],
    should_stop: Callable[[], bool],
    accumulate: int = 1,
    total: int | None = None,
    clip_norm: float = CLIP_NORM,
) -> StepsDone:
    """Train steps ``start`` to ``stop - 1`` (rules 18 to 20, 29).

    ``batch_of(indices)`` returns the step's tensors on the model's device: at least
    ``input_ids``, ``attention_mask`` and ``labels`` (padding in ``labels`` already
    ``-100``).

    Must satisfy:

    1. ``0 <= start <= stop``, else ``ValueError``.
    2. Step *s* uses :func:`step_pairs` (*s*) and seeds PyTorch with
       ``seed * STEP_SEED_FACTOR + s`` before its forward pass, so dropout repeats.
    3. The loss is ``loss_of(model, batch)`` when given, else ``model(**batch).loss``.
    4. Each step: the learning rate is set to ``lr_at(s)``; ``zero_grad(set_to_none=True)``;
       backward; the gradients of the parameters that require them are clipped to a total
       norm of ``clip_norm`` (``CLIP_NORM`` by default; 0 measures the norm and does not
       clip); ``optimizer.step()``; then ``on_step`` with the step's report (the loss as a
       float, the norm before clipping).
    4a. With ``accumulate`` > 1 (Addendum C10) an optimizer update spans ``accumulate``
       steps: ``zero_grad`` at a step that is a multiple of it; each step backpropagates
       ``loss / accumulate``; the clip, the rate (``lr_at`` of the update's last step) and
       ``optimizer.step()`` happen at the step after which ``(s + 1) % accumulate == 0``,
       or at step ``total - 1``, which closes a shorter last update. Between updates the
       report's norm is the last update's (0 before any). With ``accumulate`` 1 this is
       rule 4 exactly.
    5. A loss that is not finite raises ``FloatingPointError`` naming the step, before
       the optimizer steps.
    6. ``should_stop()`` is checked after each update only; when true the call returns with
       ``stopped=True`` and ``next_step`` the step after it.
    7. ``torch.OutOfMemoryError`` becomes :class:`Seq2SeqOutOfMemory` with the step.
    8. The model is in train mode during the call.
    9. Two calls on fresh copies of the same model and optimizer with the same batches
       and seed give the same losses within 1e-6 on the CPU.
    """
    import torch

    if start < 0 or start > stop:
        raise ValueError(f"Steps {start} to {stop} are not a range.")
    if accumulate < 1:
        raise ValueError(f"accumulate must be at least 1, not {accumulate}.")
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.train()
    losses: list[float] = []
    norm = 0.0
    learning_rate = lr_at(start)
    for step in range(start, stop):
        began = time.perf_counter()
        update = (step + 1) % accumulate == 0 or (total is not None and step + 1 >= total)
        try:
            batch = batch_of(step_pairs(step, batch_size=batch_size, rows=rows, seed=seed))
            torch.manual_seed(seed * STEP_SEED_FACTOR + step)
            if step % accumulate == 0:
                optimizer.zero_grad(set_to_none=True)
            loss = loss_of(model, batch) if loss_of is not None else model(**batch).loss
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"The loss at step {step} is {value}.")
            (loss / accumulate if accumulate > 1 else loss).backward()
            if update:
                learning_rate = lr_at(step)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                limit = clip_norm if clip_norm > 0 else float("inf")
                norm = float(torch.nn.utils.clip_grad_norm_(trainable, limit))
                optimizer.step()
        except torch.OutOfMemoryError as error:
            raise Seq2SeqOutOfMemory(step, batch_size) from error
        losses.append(value)
        on_step(StepReport(step, value, learning_rate, norm, time.perf_counter() - began))
        if update and should_stop():
            return StepsDone(step + 1, True, losses)
    return StepsDone(stop, False, losses)
