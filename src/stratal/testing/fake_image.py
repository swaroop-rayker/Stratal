# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and PIL are installed only in the worker images.
"""Simple stand-ins for M14's owner units (IMG-1.1 to IMG-1.3, ADR-0026 rule 33), and a
recording stand-in for diffusers' pipeline.

The stages call these until the real units are written (ADR-0012). They are deliberately
simple, and each says how it falls short of its contract:

- :func:`fake_generate_batches` calls the pipeline once per image (no batch), reports no
  progress, ignores *Stop* and lets out-of-memory errors through unchanged.
- :class:`FakeLoraTrainingState` keeps the LoRA in the UNet's fp16, uses plain
  ``torch.optim.AdamW`` (not 8-bit), no gradient checkpointing; ``close`` only drops its
  references.
- :func:`fake_step_rows` takes the rows in order, no shuffle: a resume replays it, but every
  epoch is the same.
- :func:`fake_train_lora_steps` draws from PyTorch's global generator (a resume does not
  replay it) and updates after every micro-step, ignoring ``accumulate``.
- :func:`fake_validation_loss` uses one timestep (500) instead of four.
- :func:`plain_compare_generations` gives means and signs only: no interval, no threshold.
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from stratal.eval.img_compare import GenerationComparison, MeasureComparison, PairScore
from stratal.image.generate import GeneratedImage, GenerationSpec
from stratal.image.lora_state import LoraOpened, LoraTrainingState
from stratal.image.lora_train import EncodedSet, StepsDone, UpdateReport


@dataclass
class RecordingPipe:
    """Stands in for ``StableDiffusionPipeline`` in tests: records each call, runs its
    step callback, honours ``_interrupt``, and makes each image's colour from its generator,
    so a seed shows in the pixels. ``fail_with`` raises that exception on call."""

    device: str = "cpu"
    calls: list[dict[str, Any]] = field(default_factory=list)
    fail_with: BaseException | None = None
    _interrupt: bool = False

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        import torch
        from PIL import Image

        self.calls.append(kwargs)
        if self.fail_with is not None:
            raise self.fail_with
        callback = kwargs.get("callback_on_step_end")
        for step in range(int(kwargs["num_inference_steps"])):
            if callback is not None:
                returned = callback(self, step, 999 - step, {"latents": None})
                assert returned == {"latents": None}, "the callback must return its kwargs"
            if self._interrupt:
                break
        prompts = kwargs["prompt"]
        generators = kwargs["generator"]
        size = int(kwargs["height"])
        images = []
        for generator in generators[: len(prompts)]:
            rgb = tuple(int(v) for v in torch.randint(0, 256, (3,), generator=generator))
            images.append(Image.new("RGB", (size, size), rgb))
        return SimpleNamespace(images=images)


def fake_generate_batches(
    pipe: Any,
    spec: GenerationSpec,
    *,
    on_step: Callable[[int, int], None],
    should_stop: Callable[[], bool],
) -> list[GeneratedImage]:
    import torch

    del on_step, should_stop
    images = []
    for index in range(spec.images):
        generator = torch.Generator(pipe.device).manual_seed(spec.seed + index)
        result = pipe(
            prompt=[spec.prompt],
            negative_prompt=[spec.negative_prompt] if spec.negative_prompt else None,
            num_inference_steps=spec.steps,
            guidance_scale=spec.guidance,
            height=spec.size,
            width=spec.size,
            generator=[generator],
        )
        images.append(GeneratedImage(index, spec.seed + index, result.images[0]))
    return images


class FakeLoraTrainingState(LoraTrainingState):
    def open(self) -> LoraOpened:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig

        device = "cuda" if torch.cuda.is_available() else "cpu"
        baseline = torch.cuda.memory_allocated() / 2**20 if device == "cuda" else 0.0
        unet = UNet2DConditionModel.from_pretrained(
            self.base_dir / "unet", variant="fp16", dtype=torch.float16
        ).to(device)
        unet.requires_grad_(False)
        torch.manual_seed(self.settings.seed)
        unet.add_adapter(
            LoraConfig(
                r=self.settings.rank,
                lora_alpha=self.settings.alpha,
                init_lora_weights="gaussian",
                target_modules=list(self.settings.targets),
            )
        )
        params = [p for p in unet.parameters() if p.requires_grad]
        self.opened = LoraOpened(
            unet=unet,
            optimizer=torch.optim.AdamW(params, lr=self.settings.learning_rate),
            scaler=torch.amp.GradScaler(device, enabled=device == "cuda"),
            noise=DDPMScheduler.from_pretrained(self.base_dir / "scheduler"),
            trainable_parameters=sum(p.numel() for p in params),
            baseline_mb=baseline,
            loaded_mb=torch.cuda.memory_allocated() / 2**20 if device == "cuda" else 0.0,
        )
        return self.opened

    def close(self) -> None:
        self.opened = None


def fake_step_rows(step: int, *, batch_size: int, rows: int, seed: int) -> list[int]:
    del seed
    per_epoch = rows // batch_size
    within = step % per_epoch
    return list(range(within * batch_size, (within + 1) * batch_size))


def _noise_loss(opened: LoraOpened, mean: Any, std: Any, hidden: Any, t: Any, gen: Any) -> Any:
    import torch

    device = next(opened.unet.parameters()).device
    mean, std = mean.to(device, torch.float32), std.to(device, torch.float32)
    latents = (mean + std * torch.randn(mean.shape, generator=gen, device=device)) * 0.18215
    noise = torch.randn(latents.shape, generator=gen, device=device)
    noisy = opened.noise.add_noise(latents, noise, t.to(device))
    pred = opened.unet(noisy.half(), t.to(device), encoder_hidden_states=hidden.to(device)).sample
    return torch.nn.functional.mse_loss(pred.float(), noise)


def fake_train_lora_steps(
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
    import torch

    del accumulate, seed
    opened.unet.train()
    losses: list[float] = []
    for step in range(start, stop):
        began = time.perf_counter()
        index = torch.tensor(fake_step_rows(step, batch_size=batch_size, rows=train.rows, seed=0))
        t = torch.randint(0, opened.noise.config.num_train_timesteps, (len(index),))
        for group in opened.optimizer.param_groups:
            group["lr"] = lr_at(step)
        loss = _noise_loss(
            opened, train.mean[index], train.std[index], train.hidden[index], t, None
        )
        opened.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        opened.optimizer.step()
        losses.append(float(loss.item()))
        on_update(
            UpdateReport(step, step, losses[-1], lr_at(step), 1.0, time.perf_counter() - began)
        )
        if should_stop():
            return StepsDone(step + 1, len(losses), True, losses)
    return StepsDone(stop, len(losses), False, losses)


def fake_validation_loss(opened: Any, validation: EncodedSet, *, seed: int) -> float:
    import torch

    if validation.rows == 0:
        raise ValueError("no validation rows")
    device = next(opened.unet.parameters()).device
    gen = torch.Generator(device).manual_seed(seed)
    was_training = opened.unet.training
    opened.unet.eval()
    with torch.no_grad():
        t = torch.full((validation.rows,), 500, dtype=torch.long)
        loss = _noise_loss(opened, validation.mean, validation.std, validation.hidden, t, gen)
    opened.unet.train(was_training)
    return float(loss.item())


def _plain(pairs: Sequence[PairScore]) -> MeasureComparison:
    n = len(pairs)
    d = [p.lora - p.base for p in pairs]
    mean = sum(d) / n if n else math.nan
    return MeasureComparison(
        pairs=n,
        base_mean=sum(p.base for p in pairs) / n if n else math.nan,
        lora_mean=sum(p.lora for p in pairs) / n if n else math.nan,
        mean_difference=mean,
        ci_low=mean,
        ci_high=mean,
        better=sum(x > 0 for x in d),
        same=sum(x == 0 for x in d),
        worse=sum(x < 0 for x in d),
    )


def plain_compare_generations(
    to_prompt: Sequence[PairScore],
    to_photo: Sequence[PairScore] | None = None,
    *,
    same_within: float = 0.0,
    z: float = 0.0,
) -> GenerationComparison:
    del same_within, z
    return GenerationComparison(_plain(to_prompt), _plain(to_photo) if to_photo else None)
