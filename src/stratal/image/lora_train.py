# pyright: basic, reportMissingImports=false
# PyTorch and diffusers are installed only in the GPU image.
"""The LoRA's training steps and its validation loss (IMG-1.2, ADR-0026 rules 13 to 15).

Owner units (ADR-0012, ADR-0026 rule 33): :func:`step_rows`, :func:`train_lora_steps` and
:func:`validation_loss`. Handed to the agent on 2026-12-04 ("You write them"); the stubs,
contracts and tests come first.

**Self-contained (ADR-0027 rule 4):** this module imports nothing from Stratal, so a
bundle copies it unchanged. PyTorch is imported inside the functions, so the pure
:func:`step_rows` can be tested without it.

What spike S-15 found and these contracts build on: every random choice from the seed
and the step makes a resume replay the steps it missed (losses within 1e-5); a step's
training loss depends mostly on its timestep, so progress is read from a fixed
validation loss instead.

Tests: ``tests/unit/test_IMG_1_2_step_rows.py`` (dev), ``tests/gpu/test_IMG_1_2_lora_state.py``
(the card, a tiny UNet).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

LATENT_SCALE = 0.18215
"""SD 1.5's VAE scaling factor (its ``vae/config.json``)."""
STEP_SEED_FACTOR = 1_000_003
"""A step's generator is seeded ``seed * STEP_SEED_FACTOR + step``."""
VALIDATION_SEED_OFFSET = 7_777_777
"""The validation generator is seeded ``seed + VALIDATION_SEED_OFFSET``."""
VALIDATION_TIMESTEPS = 4
"""Rule 15: four timesteps per validation row, spread evenly."""


@dataclass(frozen=True)
class EncodedSet:
    """``encode``'s output for one split (ADR-0026 rule 11), on the CPU, fp16."""

    mean: Any
    """[rows, 4, size/8, size/8]: the VAE latent distribution's mean."""
    std: Any
    """Same shape: its standard deviation."""
    hidden: Any
    """[rows, 77, 768]: CLIP's last hidden state for each caption."""

    @property
    def rows(self) -> int:
        return int(self.mean.shape[0])


@dataclass(frozen=True)
class UpdateReport:
    update: int
    """0-based count of optimizer updates since step 0 of the run."""
    step: int
    """The last micro-step of this update."""
    loss: float
    """The mean of this update's micro-step losses."""
    learning_rate: float
    grad_scale: float
    seconds: float


@dataclass(frozen=True)
class StepsDone:
    next_step: int
    """Where the run continues: the first step not done."""
    updates: int
    """Updates made by this call."""
    stopped: bool
    """``should_stop`` ended the call before ``stop``."""
    losses: list[float] = field(default_factory=list)
    """One per update, as reported."""


def step_rows(step: int, *, batch_size: int, rows: int, seed: int) -> list[int]:
    """The encoded rows of micro-step ``step`` (rule 13).

    Must satisfy:

    1. An epoch is ``rows // batch_size`` steps; rows left over at an epoch's end are not
       used in it. ``epoch, within = divmod(step, rows // batch_size)``.
    2. Each epoch's order is ``list(range(rows))`` shuffled by
       ``random.Random(f"lora:{seed}:{epoch}")``; the step takes
       ``order[within * batch_size : (within + 1) * batch_size]``.
    3. Raises ``ValueError`` when ``batch_size < 1``, ``rows < batch_size`` or
       ``step < 0``.
    """
    raise NotImplementedError("IMG-1.2: step_rows is the owner's")


def train_lora_steps(
    opened: Any,
    train: EncodedSet,
    start: int,
    stop: int,
    *,
    batch_size: int,
    accumulate: int,
    seed: int,
    lr_at: Callable[[int], float],
    on_update: Callable[[UpdateReport], None],
    should_stop: Callable[[], bool],
) -> StepsDone:
    """Train micro-steps ``start`` to ``stop - 1`` (rules 13, 14 and 17).

    ``opened`` is a :class:`~stratal.image.lora_state.LoraOpened`.

    Must satisfy:

    1. ``start`` and ``stop`` are multiples of ``accumulate`` and ``start <= stop``, else
       ``ValueError``: a call never begins or ends inside an accumulation.
    2. Micro-step *s* uses :func:`step_rows` (*s*) and a CUDA generator seeded
       ``seed * STEP_SEED_FACTOR + s``, drawing in this order: ε for the latent sample
       (the mean's shape), the noise (the same shape), then the timesteps
       (``randint(0, num_train_timesteps)``, one per row).
    3. ``latents = (mean + std * ε) * LATENT_SCALE`` in float32; ``noisy =
       noise_schedule.add_noise(latents, noise, timesteps)``; the UNet is called on
       ``noisy`` in fp16 under ``torch.autocast("cuda", dtype=torch.float16)`` with the
       captions' hidden states; the loss is the float32 mean-squared error between its
       ``sample`` and the noise (SD 1.5 predicts ε).
    4. Each micro-step's loss is divided by ``accumulate`` before ``scaler.scale(...)
       .backward()``. After every ``accumulate`` micro-steps (counted from step 0): the
       learning rate is set to ``lr_at(update)``, then ``scaler.step``, ``scaler.update``
       and ``zero_grad(set_to_none=True)``; then ``on_update`` with that update's report.
    5. ``should_stop()`` is checked after each update only; when true the call returns
       with ``stopped=True`` and ``next_step`` the step after that update.
    6. ``torch.OutOfMemoryError`` becomes
       :class:`~stratal.image.lora_state.LoraOutOfMemory` with ``stage="training"``.
    7. The UNet is in train mode during the call.
    8. Two calls on freshly opened states with the same settings, rows and seed give the
       same losses within 1e-4 (S-15: GPU kernels are not bit-for-bit deterministic).
    """
    raise NotImplementedError("IMG-1.2: train_lora_steps is the owner's")


def validation_loss(opened: Any, validation: EncodedSet, *, seed: int) -> float:
    """The fixed validation loss (rule 15): comparable within a run and between runs.

    Must satisfy:

    1. Timesteps ``int((k + 0.5) * T / VALIDATION_TIMESTEPS)`` for ``k`` in
       ``range(VALIDATION_TIMESTEPS)``, where ``T`` is the schedule's
       ``num_train_timesteps`` (125, 375, 625, 875 for SD 1.5).
    2. One CUDA generator seeded ``seed + VALIDATION_SEED_OFFSET``, drawing for each row in
       order, and for each of its timesteps in order: ε for the latent sample, then the
       noise. The result does not depend on how rows are batched for the UNet.
    3. Latents, noising and the fp16 UNet call as in :func:`train_lora_steps` (3).
    4. Returns the mean of the per-element squared error over every row and timestep, as
       a Python float.
    5. Runs in eval mode without gradients; afterwards the UNet is in the mode it was in.
    6. Raises ``ValueError`` when the set has no rows.
    """
    raise NotImplementedError("IMG-1.2: validation_loss is the owner's")
