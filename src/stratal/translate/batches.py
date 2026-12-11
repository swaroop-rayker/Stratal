"""Batching and decoding sentences for translation (TRANS-1.1, ADR-0028 rules 3 and 4).

Owner unit (ADR-0012, ADR-0028 rule 41): :func:`translate_batches`. Handed to the agent at
the owner's request on 2026-12-11 ("You write them"), to the contract below.

The model sits behind :class:`Backend`, so this module imports nothing heavy and is
tested with a fake: MarianMT in ``inference`` and NLLB in its GPU job each wrap their
``generate`` call in a backend that counts tokens and turns PyTorch's out-of-memory error
into :class:`BackendOutOfMemory`.

What spike S-17 found and the contract builds on: batching sentences of similar length
keeps padding small (48 sentences a second at batch 16 against 6 one by one); beam search
is deterministic; a long batch is the one that runs out of memory.

Tests: ``tests/unit/test_TRANS_1_1_translate_batches.py`` (dev).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

MAX_BATCH = 16
"""Sentences per ``generate`` call (S-17: batch 16 at 352 MiB of VRAM for MarianMT)."""
TOKEN_BUDGET = 16 * 128
"""A batch's sentences times its longest sentence's tokens stays within this."""
NEW_TOKENS_CAP = 256
"""Rule 3: at most this many new tokens per sentence."""


class BackendOutOfMemory(Exception):
    """Raised by a backend when the device ran out of memory for a batch."""


class TranslateOutOfMemory(Exception):
    """One sentence alone does not fit: the request cannot be translated here."""

    def __init__(self, index: int, tokens: int) -> None:
        super().__init__(f"Sentence {index + 1} ({tokens} tokens) does not fit in memory alone.")
        self.index, self.tokens = index, tokens


class Backend(Protocol):
    """One model and direction, ready to translate."""

    def token_count(self, text: str) -> int:
        """Tokens of ``text`` as the model's tokenizer counts them, special tokens included."""
        ...

    def translate(self, texts: list[str], max_new_tokens: int) -> list[str]:
        """One translation per text, in order; raises :class:`BackendOutOfMemory`."""
        ...


@dataclass(frozen=True)
class Translated:
    texts: list[str | None]
    """One per sentence, in the order given; ``None`` for a sentence not reached."""
    batches: int
    """``translate`` calls that succeeded."""
    splits: int
    """Batches halved after running out of memory."""
    stopped: bool
    """``should_stop`` ended the work before every sentence was done."""


def translate_batches(
    sentences: Sequence[str],
    backend: Backend,
    *,
    max_batch: int = MAX_BATCH,
    token_budget: int = TOKEN_BUDGET,
    new_tokens_cap: int = NEW_TOKENS_CAP,
    on_batch: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Translated:
    """Translate ``sentences`` in batches of similar length (TRANS-1.1, rules 3 and 4).

    Must satisfy:

    1. Raises ``ValueError`` for an empty or blank sentence, ``max_batch < 1`` or
       ``token_budget < 1``. No sentences gives an empty result and no backend call.
    2. Sentences are taken longest first by ``backend.token_count``, ties in input order.
    3. A batch is consecutive in that order, holds at most ``max_batch`` sentences, and its
       size times its longest sentence's tokens is at most ``token_budget``; a sentence
       longer than the budget alone forms a batch of one.
    4. Each batch is translated with ``max_new_tokens = min(new_tokens_cap, 2 * longest +
       16)``, ``longest`` being that batch's longest sentence in tokens.
    5. The translations come back in the input order. A backend that returns a different
       number of texts than it was given raises ``ValueError``.
    6. On :class:`BackendOutOfMemory` the batch is halved (the first half, rounded up,
       first) and each half is tried again the same way. A single sentence that runs out
       of memory raises :class:`TranslateOutOfMemory` with its input index and tokens.
       Each halving counts in ``splits``.
    7. ``on_batch(done, total)`` is called after each successful batch with the number of
       sentences done so far and the total.
    8. ``should_stop()`` is checked before each batch; when true the work ends with
       ``stopped=True`` and the sentences not reached left ``None``.
    """
    if max_batch < 1 or token_budget < 1:
        raise ValueError(f"max_batch {max_batch} and token_budget {token_budget} must be >= 1.")
    for i, sentence in enumerate(sentences):
        if not sentence.strip():
            raise ValueError(f"Sentence {i + 1} is empty.")
    tokens = [backend.token_count(s) for s in sentences]
    order = sorted(range(len(sentences)), key=lambda i: (-tokens[i], i))
    texts: list[str | None] = [None] * len(sentences)
    done = batches = splits = 0

    def run(batch: list[int]) -> None:
        nonlocal batches, splits
        longest = max(tokens[i] for i in batch)
        try:
            out = backend.translate(
                [sentences[i] for i in batch], min(new_tokens_cap, 2 * longest + 16)
            )
        except BackendOutOfMemory:
            if len(batch) == 1:
                raise TranslateOutOfMemory(batch[0], tokens[batch[0]]) from None
            splits += 1
            half = (len(batch) + 1) // 2
            run(batch[:half])
            run(batch[half:])
            return
        if len(out) != len(batch):
            raise ValueError(f"The backend returned {len(out)} texts for {len(batch)}.")
        for i, text in zip(batch, out, strict=True):
            texts[i] = text
        batches += 1

    for batch in _plan(order, tokens, max_batch, token_budget):
        if should_stop is not None and should_stop():
            return Translated(texts, batches, splits, stopped=True)
        run(batch)
        done += len(batch)
        if on_batch is not None:
            on_batch(done, len(sentences))
    return Translated(texts, batches, splits, stopped=False)


def _plan(order: list[int], tokens: list[int], max_batch: int, budget: int) -> list[list[int]]:
    """Consecutive runs of ``order``: at most ``max_batch`` long, size × longest ≤ ``budget``.

    ``order`` is longest first, so a batch's first sentence is its longest.
    """
    plan: list[list[int]] = []
    for i in order:
        current = plan[-1] if plan else None
        if (
            current
            and len(current) < max_batch
            and (len(current) + 1) * tokens[current[0]] <= (budget)
        ):
            current.append(i)
        else:
            plan.append([i])
    return plan
