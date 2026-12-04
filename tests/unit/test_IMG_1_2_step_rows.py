"""IMG-1.2 (ADR-0026 rule 13): each step's rows come from the seed and the epoch, so a
resume replays them. Expected orders worked out once with ``random.Random("lora:3:<epoch>")``:
epoch 0 → 0, 2, 3, 4, 1; epoch 1 → 3, 0, 2, 4, 1.

👤 ``step_rows`` is the owner's (handed to the agent on 2026-12-04); strict expected
failures until it is written.
"""

import pytest

from stratal.image.lora_train import step_rows

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0026 r33")


@OWNER
def test_IMG_1_2_steps_follow_each_epochs_seeded_order() -> None:
    # 5 rows, batches of 2: two steps an epoch, the fifth row of each order unused.
    steps = [step_rows(s, batch_size=2, rows=5, seed=3) for s in range(4)]
    assert steps == [[0, 2], [3, 4], [3, 0], [2, 4]]


@OWNER
def test_IMG_1_2_step_rows_is_the_same_on_every_call() -> None:
    assert step_rows(7, batch_size=1, rows=5, seed=3) == step_rows(7, batch_size=1, rows=5, seed=3)
    assert step_rows(0, batch_size=5, rows=5, seed=3) == [0, 2, 3, 4, 1]


@OWNER
def test_IMG_1_2_another_seed_gives_another_order() -> None:
    orders = {tuple(step_rows(0, batch_size=50, rows=50, seed=s)) for s in range(5)}
    assert len(orders) == 5


@OWNER
@pytest.mark.parametrize(
    ("step", "batch_size", "rows"),
    [(-1, 1, 5), (0, 0, 5), (0, 6, 5)],
    ids=["step", "batch", "rows"],
)
def test_IMG_1_2_step_rows_refuses_impossible_arguments(
    step: int, batch_size: int, rows: int
) -> None:
    with pytest.raises(ValueError):
        step_rows(step, batch_size=batch_size, rows=rows, seed=0)
