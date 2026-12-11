"""TRANS-1.1: translate_batches batches by length, keeps the order, and handles memory.

An owner unit (ADR-0028 rule 41), tested on a fake backend: a word is a token, and a
translation is the sentence upper-cased.
"""

import pytest

from stratal.translate.batches import (
    BackendOutOfMemory,
    TranslateOutOfMemory,
    translate_batches,
)

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True)


class Fake:
    def __init__(self, oom_over: int | None = None, wrong_count: bool = False) -> None:
        self.calls: list[tuple[list[str], int]] = []
        self.oom_over = oom_over
        self.wrong_count = wrong_count

    def token_count(self, text: str) -> int:
        return len(text.split())

    def translate(self, texts: list[str], max_new_tokens: int) -> list[str]:
        if self.oom_over is not None and len(texts) * max(map(self.token_count, texts)) > (
            self.oom_over
        ):
            raise BackendOutOfMemory()
        self.calls.append((list(texts), max_new_tokens))
        out = [t.upper() for t in texts]
        return out[:-1] if self.wrong_count else out


def _words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def test_TRANS_1_1_order_kept_and_longest_first() -> None:
    sentences = [_words(2, "a"), _words(5, "b"), _words(3, "c"), _words(5, "d")]
    fake = Fake()
    done = translate_batches(sentences, fake, max_batch=2)
    assert done.texts == [s.upper() for s in sentences]
    assert [c[0] for c in fake.calls] == [
        [sentences[1], sentences[3]],
        [sentences[2], sentences[0]],
    ]
    assert done.batches == 2 and done.splits == 0 and not done.stopped


def test_TRANS_1_1_token_budget_and_new_tokens() -> None:
    sentences = [_words(10), _words(10), _words(10), _words(3)]
    fake = Fake()
    translate_batches(sentences, fake, max_batch=16, token_budget=25)
    sizes = [len(c[0]) for c in fake.calls]
    assert sizes == [2, 2]  # 2 x 10 <= 25 and a third would make 30; then 10 with the 3
    assert [c[1] for c in fake.calls] == [36, 36]  # 2 * longest + 16


def test_TRANS_1_1_new_tokens_capped_and_long_sentence_alone() -> None:
    fake = Fake()
    translate_batches([_words(200), _words(4)], fake, token_budget=50, new_tokens_cap=256)
    assert [len(c[0]) for c in fake.calls] == [1, 1]
    assert fake.calls[0][1] == 256


def test_TRANS_1_1_out_of_memory_halves_then_succeeds() -> None:
    sentences = [_words(4, str(i)) for i in range(4)]
    fake = Fake(oom_over=8)  # a batch fits only up to 2 sentences of 4 tokens
    done = translate_batches(sentences, fake, max_batch=4)
    assert done.texts == [s.upper() for s in sentences]
    assert done.splits == 1 and [len(c[0]) for c in fake.calls] == [2, 2]


def test_TRANS_1_1_one_sentence_that_never_fits() -> None:
    fake = Fake(oom_over=3)
    with pytest.raises(TranslateOutOfMemory) as caught:
        translate_batches([_words(2), _words(6)], fake)
    assert caught.value.index == 1 and caught.value.tokens == 6


def test_TRANS_1_1_progress_and_stop() -> None:
    sentences = [_words(3, str(i)) for i in range(5)]
    seen: list[tuple[int, int]] = []
    checks = iter([False, False, True])
    done = translate_batches(
        sentences,
        Fake(),
        max_batch=2,
        on_batch=lambda d, t: seen.append((d, t)),
        should_stop=lambda: next(checks),
    )
    assert seen == [(2, 5), (4, 5)]
    assert done.stopped and done.texts.count(None) == 1


def test_TRANS_1_1_bad_input_refused() -> None:
    with pytest.raises(ValueError):
        translate_batches(["fine", "  "], Fake())
    with pytest.raises(ValueError):
        translate_batches(["fine"], Fake(), max_batch=0)
    with pytest.raises(ValueError):
        translate_batches(["a b", "c"], Fake(wrong_count=True))
    assert translate_batches([], Fake()).texts == []
