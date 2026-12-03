"""LLM-5.1 (ADR-0014 Addendum B rule 8): QLoRA's batches are cut by a token budget.

👤 ``token_batches`` is the owner's; these are strict expected failures until it is
written (ADR-0012).
"""

import itertools
import random

import pytest

from stratal.train.qlora_state import token_batches

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0014 B")


def _lengths(count: int, seed: int = 5) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(20, 512) for _ in range(count)]


def _cost(batch: list[int], lengths: list[int]) -> int:
    return max(lengths[i] for i in batch) * len(batch)


@OWNER
def test_LLM_5_1_every_pair_once_and_no_batch_over_the_budget() -> None:
    lengths = _lengths(300)
    batches = token_batches(lengths, 512, seed=1, epoch=0)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(300))
    assert all(batch and _cost(batch, lengths) <= 512 for batch in batches)


@OWNER
def test_LLM_5_1_batches_are_cut_greedily_in_order() -> None:
    lengths = _lengths(300)
    batches = token_batches(lengths, 512, seed=1, epoch=0)
    for batch, after in itertools.pairwise(batches):
        assert _cost([*batch, after[0]], lengths) > 512, "a batch stopped before it was full"


@OWNER
def test_LLM_5_1_same_arguments_same_batches_and_epochs_differ() -> None:
    lengths = _lengths(200)
    first = token_batches(lengths, 512, seed=7, epoch=3)
    assert token_batches(list(lengths), 512, seed=7, epoch=3) == first
    other_epoch = [i for b in token_batches(lengths, 512, seed=7, epoch=4) for i in b]
    assert other_epoch != [i for b in first for i in b]
    other_seed = [i for b in token_batches(lengths, 512, seed=8, epoch=3) for i in b]
    assert other_seed != [i for b in first for i in b]


@OWNER
def test_LLM_5_1_short_pairs_share_a_step() -> None:
    batches = token_batches([100] * 10, 512, seed=0, epoch=0)
    assert [len(b) for b in batches] == [5, 5]


@OWNER
def test_LLM_5_1_empty_gives_no_batches() -> None:
    assert token_batches([], 512, seed=0, epoch=0) == []


@OWNER
@pytest.mark.parametrize(
    ("lengths", "budget"),
    [([10, 600], 512), ([10, 0], 512), ([10, 20], 0)],
    ids=["pair-over-budget", "zero-length", "zero-budget"],
)
def test_LLM_5_1_bad_arguments_are_refused(lengths: list[int], budget: int) -> None:
    with pytest.raises(ValueError):
        token_batches(lengths, budget, seed=0, epoch=0)
