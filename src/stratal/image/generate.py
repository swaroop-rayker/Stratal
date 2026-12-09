# pyright: basic, reportMissingImports=false
# PyTorch and diffusers are installed only in the GPU image.
"""Generating a request's images with SD 1.5 (IMG-1.1, ADR-0026 rules 2 to 5).

Owner unit (ADR-0012, ADR-0026 rule 33): :func:`generate_batches`. Written by the agent at
the owner's request on 2026-12-04 ("You write them"), to the contract below.

The ``generate`` stage loads the pipeline (fp16, DPM-Solver++, offline, the adapter if
any), then calls :func:`generate_batches` once. What spike S-14 measured: batch 1 peaks at
3,326 MiB (NFR-1 counting), batch 4 at 4,252 MiB; 3.05 s an image at 25 steps; the same
seed gives the same pixels.

PyTorch is imported inside the function; the pipeline and images are typed ``Any``.

Tests: ``tests/unit/test_IMG_1_1_generate_batches.py`` (marker ``torch``, a recording
stand-in for the pipeline).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from stratal.core.errors import GpuOom

MAX_IMAGES = 4
"""K15: up to four images a request, in one batch (rule 5)."""


@dataclass(frozen=True)
class GenerationSpec:
    """What one request asks for, validated by the API (rule 2)."""

    prompt: str
    negative_prompt: str
    """Empty for none."""
    seed: int
    images: int
    """1 to ``MAX_IMAGES``."""
    steps: int
    guidance: float
    size: int
    """Width and height in pixels (512 in M14)."""


@dataclass(frozen=True)
class GeneratedImage:
    index: int
    """0-based position in the request."""
    seed: int
    """``spec.seed + index``: what makes this image again on its own (rule 3)."""
    image: Any
    """A ``PIL.Image.Image``, RGB, ``size`` × ``size``."""


def generate_batches(
    pipe: Any,
    spec: GenerationSpec,
    *,
    on_step: Callable[[int, int], None],
    should_stop: Callable[[], bool],
) -> list[GeneratedImage]:
    """Make ``spec.images`` images in one call of ``pipe`` (rules 3 and 5).

    ``pipe`` is a loaded diffusers ``StableDiffusionPipeline`` (or anything with the same
    call signature, ``device`` and ``_interrupt``).

    Must satisfy:

    1. **One call.** ``pipe`` is called once, with ``prompt`` repeated ``spec.images``
       times, ``negative_prompt`` the same number of times or ``None`` when it is empty,
       ``num_inference_steps=spec.steps``, ``guidance_scale=spec.guidance``,
       ``height=width=spec.size``, and ``generator`` a list with one generator per image.
       Raises ``ValueError`` before calling when ``spec.images`` is not 1 to
       ``MAX_IMAGES``.
    2. **Seeds.** Image *i*'s generator is a ``torch.Generator`` on ``pipe.device`` seeded
       ``spec.seed + i``. So image *i* is the same whether it was made alone or with others.
    3. **Progress.** Through diffusers' ``callback_on_step_end``: after each denoising step
       ``on_step(done, spec.steps)`` with ``done`` from 1 to ``spec.steps``; the callback
       returns the ``callback_kwargs`` it was given, unchanged.
    4. **Stop.** In the same callback, if ``should_stop()`` is true, it sets
       ``pipe._interrupt = True`` (diffusers then stops after that step) and the function
       returns ``[]``: a stopped batch has no finished image.
    5. **Out of memory.** ``torch.OutOfMemoryError`` is caught; the CUDA cache is emptied;
       :class:`~stratal.core.errors.GpuOom` is raised naming the images and size tried,
       with the suggestion to ask for one image when ``spec.images > 1``, and to free the
       GPU otherwise.
    6. **Result.** The images in request order, each a :class:`GeneratedImage` with its
       index and seed. Runs under ``torch.inference_mode()``.
    """
    import torch

    count = spec.images
    if not 1 <= count <= MAX_IMAGES:
        raise ValueError(f"A request makes 1 to {MAX_IMAGES} images, not {count}.")
    generators = [
        torch.Generator(device=pipe.device).manual_seed(spec.seed + i) for i in range(count)
    ]
    stopped = False

    def after_step(p: Any, step: int, timestep: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        nonlocal stopped
        del timestep
        on_step(step + 1, spec.steps)
        if should_stop():
            p._interrupt = True
            stopped = True
        return kwargs

    try:
        with torch.inference_mode():
            result = pipe(
                prompt=[spec.prompt] * count,
                negative_prompt=[spec.negative_prompt] * count if spec.negative_prompt else None,
                num_inference_steps=spec.steps,
                guidance_scale=spec.guidance,
                height=spec.size,
                width=spec.size,
                generator=generators,
                callback_on_step_end=after_step,
            )
    except torch.OutOfMemoryError as error:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        images = f"{count} image" if count == 1 else f"{count} images"
        action = (
            f"Ask for 1 image instead of {count}."
            if count > 1
            else "Free the GPU (stop other work using it) and try again."
        )
        raise GpuOom(
            f"Out of GPU memory generating {images} at {spec.size} × {spec.size} px.",
            suggested_action=action,
        ) from error
    if stopped:
        return []
    return [GeneratedImage(i, spec.seed + i, image) for i, image in enumerate(result.images)]
