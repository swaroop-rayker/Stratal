# pyright: basic, reportMissingImports=false
# PyTorch, diffusers, PEFT and bitsandbytes are installed only in the GPU image.
"""IMG-1.2 (ADR-0026 rules 12 to 15, RUN-1.4): the UNet with its LoRA on the card, the
training steps and the validation loss. A tiny UNet built from a config and saved as SD
1.5's folders would be (an ``fp16`` variant), so nothing is downloaded.

Run in the GPU image:

    docker compose run --rm --no-deps worker-gpu pytest -q -m gpu tests/gpu

👤 ``LoraTrainingState``, ``train_lora_steps`` and ``validation_loss`` are the owner's
(handed to the agent on 2026-12-04); strict expected failures until they are written. The
fakes at the end are checked to run, not to meet the contracts.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from stratal.image.lora_state import LoraSettings, LoraTrainingState  # noqa: E402
from stratal.image.lora_train import (  # noqa: E402
    EncodedSet,
    StepsDone,
    UpdateReport,
    train_lora_steps,
    validation_loss,
)
from stratal.testing.fake_image import (  # noqa: E402
    FakeLoraTrainingState,
    fake_train_lora_steps,
    fake_validation_loss,
)

pytestmark = pytest.mark.gpu
OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0026 r33")


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from diffusers import DDPMScheduler, UNet2DConditionModel

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    folder = tmp_path_factory.mktemp("tiny-sd")
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        block_out_channels=(32, 64),
        layers_per_block=1,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )
    unet.to(torch.float16).save_pretrained(folder / "unet", variant="fp16")
    DDPMScheduler(
        num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear"
    ).save_pretrained(folder / "scheduler")
    return folder


def _encoded(rows: int, seed: int) -> EncodedSet:
    g = torch.Generator().manual_seed(seed)
    return EncodedSet(
        mean=torch.randn(rows, 4, 8, 8, generator=g).half(),
        std=(torch.rand(rows, 4, 8, 8, generator=g) * 0.1).half(),
        hidden=torch.randn(rows, 77, 32, generator=g).half(),
    )


def _lora(unet: Any) -> dict[str, Any]:
    return {n: p.detach().clone() for n, p in unet.named_parameters() if "lora" in n}


def _train(
    state_cls: type[LoraTrainingState],
    base_dir: Path,
    steps: int,
    accumulate: int,
    *,
    steps_fn: Callable[..., StepsDone] = train_lora_steps,
    should_stop: Callable[[], bool] = lambda: False,
) -> tuple[StepsDone, list[UpdateReport], dict[str, Any]]:
    state = state_cls(base_dir, LoraSettings(seed=5))
    opened = state.open()
    reports: list[UpdateReport] = []
    try:
        done = steps_fn(
            opened,
            _encoded(6, 1),
            0,
            steps,
            batch_size=2,
            accumulate=accumulate,
            seed=5,
            lr_at=lambda u: 1e-3,
            on_update=reports.append,
            should_stop=should_stop,
        )
        return done, reports, _lora(opened.unet)
    finally:
        state.close()


@OWNER
def test_IMG_1_2_open_trains_only_an_fp32_lora_with_8bit_adam(base_dir: Path) -> None:
    state = LoraTrainingState(base_dir, LoraSettings(rank=4, alpha=4, seed=1))
    opened = state.open()
    try:
        trainable = [(n, p) for n, p in opened.unet.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n for n, _ in trainable)
        assert all(p.dtype == torch.float32 for _, p in trainable)
        frozen = [p for n, p in opened.unet.named_parameters() if "lora" not in n]
        assert all(p.dtype == torch.float16 and not p.requires_grad for p in frozen)
        assert opened.trainable_parameters == sum(p.numel() for _, p in trainable)
        assert type(opened.optimizer).__name__ == "AdamW8bit"
        assert opened.unet.is_gradient_checkpointing
        assert type(opened.noise).__name__ == "DDPMScheduler"
        assert opened.loaded_mb > opened.baseline_mb
    finally:
        state.close()


@OWNER
def test_IMG_1_2_the_same_seed_gives_the_same_starting_lora(base_dir: Path) -> None:
    first = LoraTrainingState(base_dir, LoraSettings(seed=9))
    a = _lora(first.open().unet)
    first.close()
    second = LoraTrainingState(base_dir, LoraSettings(seed=9))
    b = _lora(second.open().unet)
    second.close()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@OWNER
def test_IMG_1_2_close_returns_the_card_to_its_baseline(base_dir: Path) -> None:
    state = LoraTrainingState(base_dir, LoraSettings())
    opened = state.open()
    baseline = opened.baseline_mb
    state.close()
    assert torch.cuda.memory_allocated() / 2**20 == pytest.approx(baseline, abs=1.0)
    state.close()  # twice: nothing happens
    LoraTrainingState(base_dir, LoraSettings()).close()  # never opened: nothing happens


@OWNER
def test_IMG_1_2_training_updates_at_accumulation_boundaries_and_repeats(base_dir: Path) -> None:
    done, reports, after = _train(LoraTrainingState, base_dir, steps=6, accumulate=3)
    assert (done.next_step, done.updates, done.stopped) == (6, 2, False)
    assert [(r.update, r.step) for r in reports] == [(0, 2), (1, 5)]
    again, _, after_again = _train(LoraTrainingState, base_dir, steps=6, accumulate=3)
    assert again.losses == pytest.approx(done.losses, abs=1e-4)  # rule 13, S-15
    assert all(torch.allclose(after[k], after_again[k], atol=1e-4) for k in after)


@OWNER
def test_IMG_1_2_stop_is_honoured_after_an_update_only(base_dir: Path) -> None:
    done, reports, _ = _train(
        LoraTrainingState, base_dir, steps=8, accumulate=2, should_stop=lambda: True
    )
    assert (done.next_step, done.updates, done.stopped) == (2, 1, True)
    assert len(reports) == 1


@OWNER
def test_IMG_1_2_a_call_cannot_start_or_end_inside_an_accumulation(base_dir: Path) -> None:
    state = LoraTrainingState(base_dir, LoraSettings())
    opened = state.open()
    try:
        for start, stop in [(1, 4), (0, 5)]:
            with pytest.raises(ValueError):
                train_lora_steps(
                    opened,
                    _encoded(6, 1),
                    start,
                    stop,
                    batch_size=1,
                    accumulate=2,
                    seed=0,
                    lr_at=lambda u: 1e-4,
                    on_update=lambda r: None,
                    should_stop=lambda: False,
                )
    finally:
        state.close()


@OWNER
def test_IMG_1_2_validation_loss_is_fixed_and_leaves_the_mode_alone(base_dir: Path) -> None:
    state = LoraTrainingState(base_dir, LoraSettings())
    opened = state.open()
    try:
        opened.unet.train()
        validation = _encoded(5, 2)
        first = validation_loss(opened, validation, seed=3)
        assert opened.unet.training
        assert validation_loss(opened, validation, seed=3) == pytest.approx(first, abs=1e-5)
        assert validation_loss(opened, validation, seed=4) != pytest.approx(first, abs=1e-6)
        with pytest.raises(ValueError):
            validation_loss(opened, _encoded(0, 2), seed=3)
    finally:
        state.close()


def test_IMG_1_2_the_fakes_train_and_validate(base_dir: Path) -> None:
    done, reports, _ = _train(
        FakeLoraTrainingState, base_dir, steps=4, accumulate=1, steps_fn=fake_train_lora_steps
    )
    assert done.updates == 4 and len(reports) == 4
    state = FakeLoraTrainingState(base_dir, LoraSettings())
    opened = state.open()
    assert opened.trainable_parameters > 0
    assert fake_validation_loss(opened, _encoded(3, 2), seed=0) > 0
    state.close()
