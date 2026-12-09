# pyright: basic, reportMissingImports=false
# PyTorch and PIL are installed only in the worker images.
"""IMG-1.1 (ADR-0026 rules 3 to 5): one call per request, one generator per image seeded
``seed + i``, progress and *Stop* through the step callback, out of memory as ``gpu_oom``.
Checked on :class:`~stratal.testing.fake_image.RecordingPipe`, no model.

Marker ``torch``: these run in ``worker-gpu`` (``check.ps1``'s torch step).

👤 ``generate_batches`` is an owner unit, written by the agent at the owner's request on 2026-12-04
("You write them", ADR-0012).
"""

import pytest

torch = pytest.importorskip("torch")

from stratal.core.errors import GpuOom  # noqa: E402
from stratal.image.generate import GenerationSpec, generate_batches  # noqa: E402
from stratal.testing.fake_image import RecordingPipe  # noqa: E402

pytestmark = pytest.mark.torch


def _spec(images: int = 3, negative: str = "", steps: int = 5) -> GenerationSpec:
    return GenerationSpec("a red bus", negative, 41, images, steps, 7.5, 64)


def _run(pipe: RecordingPipe, spec: GenerationSpec, stop_at: int | None = None) -> tuple:
    progress: list[tuple[int, int]] = []

    def stop() -> bool:
        return stop_at is not None and len(progress) >= stop_at

    images = generate_batches(
        pipe, spec, on_step=lambda d, n: progress.append((d, n)), should_stop=stop
    )
    return images, progress


def test_IMG_1_1_one_call_with_the_requests_settings() -> None:
    pipe = RecordingPipe()
    images, _ = _run(pipe, _spec())
    assert len(pipe.calls) == 1
    call = pipe.calls[0]
    assert call["prompt"] == ["a red bus"] * 3
    assert call["negative_prompt"] is None
    assert (call["num_inference_steps"], call["guidance_scale"]) == (5, 7.5)
    assert (call["height"], call["width"]) == (64, 64)
    assert [g.initial_seed() for g in call["generator"]] == [41, 42, 43]
    assert [(i.index, i.seed) for i in images] == [(0, 41), (1, 42), (2, 43)]
    assert all(i.image.size == (64, 64) for i in images)


def test_IMG_1_1_a_negative_prompt_is_repeated_per_image() -> None:
    pipe = RecordingPipe()
    _run(pipe, _spec(images=2, negative="blurry"))
    assert pipe.calls[0]["negative_prompt"] == ["blurry", "blurry"]


def test_IMG_1_1_image_i_is_the_same_alone_or_in_a_batch() -> None:
    batch, _ = _run(RecordingPipe(), _spec(images=3))
    alone = GenerationSpec("a red bus", "", 43, 1, 5, 7.5, 64)
    single, _ = _run(RecordingPipe(), alone)
    assert batch[2].image.tobytes() == single[0].image.tobytes()


def test_IMG_1_1_progress_is_reported_after_every_step() -> None:
    _, progress = _run(RecordingPipe(), _spec(steps=4))
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_IMG_1_1_stop_interrupts_the_pipeline_and_keeps_nothing() -> None:
    pipe = RecordingPipe()
    images, progress = _run(pipe, _spec(steps=10), stop_at=3)
    assert images == []
    assert pipe._interrupt is True
    assert len(progress) == 3


@pytest.mark.parametrize(("images", "words"), [(3, "1 image"), (1, "free the GPU")])
def test_IMG_1_1_out_of_memory_is_gpu_oom_with_a_suggestion(images: int, words: str) -> None:
    pipe = RecordingPipe(fail_with=torch.OutOfMemoryError("CUDA out of memory"))
    with pytest.raises(GpuOom) as caught:
        _run(pipe, _spec(images=images))
    text = f"{caught.value} {caught.value.suggested_action}".lower()
    assert str(images) in str(caught.value) and "64" in str(caught.value)
    assert words.lower() in text


@pytest.mark.parametrize("images", [0, 5])
def test_IMG_1_1_refuses_a_number_of_images_outside_1_to_4(images: int) -> None:
    pipe = RecordingPipe()
    with pytest.raises(ValueError):
        _run(pipe, _spec(images=images))
    assert pipe.calls == []
