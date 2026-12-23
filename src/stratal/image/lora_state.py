# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and bitsandbytes are installed only in the GPU image.
"""SD 1.5's UNet with a LoRA on the card, and giving the card back (IMG-1.2, RUN-1.4).

Owner unit (ADR-0012, ADR-0026 rule 33): :meth:`LoraTrainingState.open` and
:meth:`LoraTrainingState.close`, the VRAM handling. Written by the agent at the owner's
request on 2026-12-04 ("You write them"), to the contracts below.

**Self-contained (ADR-0027 rule 4):** this module imports nothing from Stratal, only the
standard library, PyTorch, diffusers, PEFT and bitsandbytes, so a bundle can copy it
unchanged. Its out-of-memory error is its own (:class:`LoraOutOfMemory`); the ``lora``
stage turns it into ``gpu_oom``.

What spike S-15 measured (512 px, rank 8, batch 1): NFR-1 peak 2,142 MiB, of which the
fp16 UNet is 1.64 GB; 0.30 s a step; 1,594,368 trainable parameters.

Tests: ``tests/gpu/test_IMG_1_2_lora_state.py`` (the card, a tiny UNet built from a
config, no download).
"""

import gc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
"""ADR-0026 rule 12: the UNet's attention projections; nothing on the text encoder."""
TARGET_GROUPS: dict[str, tuple[str, ...]] = {
    "attention": TARGETS,
    "feed_forward": ("ff.net.0.proj", "ff.net.2"),
    "resnet_convs": ("conv1", "conv2"),
}
"""ADR-0026 Addendum A1: the target groups and their module names, as PEFT matches them."""


def modules_for(groups: "Sequence[str]") -> tuple[str, ...]:
    """The UNet modules LoRA wraps for the chosen groups (A1); a bundle's ``run.py`` gets
    the resulting names in its manifest, not the groups."""
    return tuple(name for group in groups for name in TARGET_GROUPS[group])


@dataclass(frozen=True)
class LoraSettings:
    """What :meth:`LoraTrainingState.open` needs, made by the stage from ``LoraConfig``
    (or by a bundle's ``run.py`` from its manifest)."""

    rank: int = 8
    alpha: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    seed: int = 0
    targets: tuple[str, ...] = TARGETS
    """A1: the module names LoRA wraps; the attention projections by default."""
    vram_fraction: float = 0.85
    """ADR-0006 rule 8: ``open`` caps PyTorch's allocator at this share of the card before
    loading anything (0 or less: no cap), so a bundle's ``run.py`` gets the same cap."""


@dataclass
class LoraOpened:
    """Everything a training step needs, on the card."""

    unet: Any
    """``UNet2DConditionModel``: fp16, frozen, gradient checkpointing on, the LoRA in fp32."""
    optimizer: Any
    """``bitsandbytes.optim.AdamW8bit`` over the LoRA's parameters only."""
    scaler: Any
    """``torch.amp.GradScaler("cuda")``."""
    noise: Any
    """``DDPMScheduler`` from the base's ``scheduler`` folder."""
    trainable_parameters: int
    baseline_mb: float
    """``torch.cuda.memory_allocated()`` before ``open``, in MiB."""
    loaded_mb: float
    """``torch.cuda.memory_allocated()`` after ``open``, in MiB."""


class LoraOutOfMemory(RuntimeError):
    """The card ran out while opening or stepping (ADR-0026 rule 19)."""

    def __init__(self, *, stage: str, peak_mb: float, cap_mb: float, rank: int, batch_size: int):
        self.stage = stage
        self.peak_mb = peak_mb
        self.cap_mb = cap_mb
        self.rank = rank
        self.batch_size = batch_size
        super().__init__(
            f"Out of GPU memory while {stage}: peak {peak_mb:.0f} of {cap_mb:.0f} MiB "
            f"(rank {rank}, batch {batch_size})."
        )

    @property
    def suggestion(self) -> str:
        """A smaller batch first, then a smaller rank; never changed by training itself."""
        if self.batch_size > 1:
            return f"Train with batch_size 1 (it was {self.batch_size})."
        if self.rank > 4:
            return f"Train with rank 4 (it was {self.rank})."
        return "Stop other work on the GPU, or train remotely with a bundle (IMG-1.4)."


class LoraTrainingState:
    """Opens the UNet with its LoRA under the cap, and closes it back to the baseline."""

    def __init__(self, base_dir: Path, settings: LoraSettings, *, batch_size: int = 1) -> None:
        self.base_dir = base_dir
        """SD 1.5's diffusers folder: ``unet/``, ``scheduler/`` (the fp16 variant files)."""
        self.settings = settings
        self.batch_size = batch_size
        """Only to name it in :class:`LoraOutOfMemory`."""
        self.opened: LoraOpened | None = None

    def open(self) -> LoraOpened:
        """Load and prepare everything a step needs (ADR-0026 rule 12).

        Must satisfy:

        1. Records ``baseline_mb`` before loading anything, and sets the cap
           (``settings.vram_fraction``). Raises ``RuntimeError`` if already open.
        2. Loads ``UNet2DConditionModel`` from ``base_dir / "unet"`` with
           ``variant="fp16"`` and fp16 weights, onto CUDA; freezes it
           (``requires_grad_(False)``); turns gradient checkpointing on.
        3. Seeds PyTorch with ``settings.seed``, then adds the LoRA with PEFT's
           ``LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian",
           target_modules=TARGETS)`` through ``unet.add_adapter``. So the same seed gives
           the same starting LoRA.
        4. Only the LoRA's parameters are trainable, and they are float32;
           ``trainable_parameters`` is their count.
        5. The optimizer is ``bitsandbytes.optim.AdamW8bit`` over exactly those parameters,
           with ``settings.learning_rate`` and ``settings.weight_decay``; the scaler is
           ``torch.amp.GradScaler("cuda")``; the noise schedule is ``DDPMScheduler`` from
           ``base_dir / "scheduler"``.
        6. ``torch.OutOfMemoryError`` while opening frees what was loaded (as ``close``
           does) and raises :class:`LoraOutOfMemory` with ``stage="opening"``, the peak and
           the cap in MiB.
        7. Stores and returns the :class:`LoraOpened`.
        """
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig

        if self.opened is not None:
            raise RuntimeError("This LoRA state is already open.")
        settings = self.settings
        baseline = torch.cuda.memory_allocated() / 2**20
        if settings.vram_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(settings.vram_fraction)
        unet: Any = None
        try:
            unet = UNet2DConditionModel.from_pretrained(
                self.base_dir / "unet", variant="fp16", dtype=torch.float16
            ).to("cuda")
            unet.requires_grad_(False)
            unet.enable_gradient_checkpointing()
            torch.manual_seed(settings.seed)
            unet.add_adapter(
                LoraConfig(
                    r=settings.rank,
                    lora_alpha=settings.alpha,
                    init_lora_weights="gaussian",
                    target_modules=list(settings.targets),
                )
            )
            trainable = [p for p in unet.parameters() if p.requires_grad]
            for parameter in trainable:
                parameter.data = parameter.data.float()
            optimizer = _adam_8bit(trainable, settings)
            self.opened = LoraOpened(
                unet=unet,
                optimizer=optimizer,
                scaler=torch.amp.GradScaler("cuda"),
                noise=DDPMScheduler.from_pretrained(self.base_dir / "scheduler"),
                trainable_parameters=sum(p.numel() for p in trainable),
                baseline_mb=baseline,
                loaded_mb=torch.cuda.memory_allocated() / 2**20,
            )
        except torch.OutOfMemoryError as error:
            peak = torch.cuda.max_memory_reserved() / 2**20
            unet = None
            _free()
            total = torch.cuda.get_device_properties(0).total_memory / 2**20
            fraction = settings.vram_fraction if settings.vram_fraction > 0 else 1.0
            raise LoraOutOfMemory(
                stage="opening",
                peak_mb=peak,
                cap_mb=total * fraction,
                rank=settings.rank,
                batch_size=self.batch_size,
            ) from error
        return self.opened

    def close(self) -> None:
        """Give the card back (RUN-1.4).

        Must satisfy:

        1. Drops every reference this object holds to the UNet, optimizer, scaler and
           schedule, and clears those fields of the :class:`LoraOpened` it returned, so a
           caller still holding that object does not keep the card; then collects garbage
           and empties PyTorch's CUDA cache.
        2. Afterwards ``torch.cuda.memory_allocated()`` is within 1 MiB of ``baseline_mb``.
        3. Closing twice, or without opening, does nothing.
        """
        opened = self.opened
        if opened is None:
            return
        self.opened = None
        opened.unet = None
        opened.optimizer = None
        opened.scaler = None
        opened.noise = None
        del opened
        _free()


def _adam_8bit(parameters: list[Any], settings: LoraSettings) -> Any:
    import bitsandbytes as bnb

    return bnb.optim.AdamW8bit(
        parameters, lr=settings.learning_rate, weight_decay=settings.weight_decay
    )


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
