"""Refining captions with the LLM (LABEL-1.6, ADR-0025 rules 13 to 16).

The schema, its parsing and its rendering are the agent's. 👤 :func:`refine_items`, the
loop that refines, retries and commits, is the owner's (ADR-0012, ADR-0025): the same kind
of unit as :func:`stratal.label.captioning.caption_items` (LABEL-1.2). Written by the agent at
the owner's request on 2026-12-02 ("do all of it yourself").

The stage around it (``stratal.label.refine_stage``) finds the accepted rows' captions, drops the
ones the cache already has, takes the GPU lease, loads the LLM, and passes the rest here.

Tests: ``tests/unit/test_LABEL_1_6_refine_items.py``. Fakes: ``stratal.testing.fake_refine``.
"""

import contextlib
import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from stratal.mon.sink import EventSink

ALGORITHM_VERSION = 2
"""Bump when a change here can change a refined caption; it is part of the cache key.

1 covered the stand-in loops (no retries; a check run on 2026-12-01 also marked some captions
failed on purpose), 2 the first real ``refine_items`` (2026-12-02): nothing refined under 1
is reused."""
INVALID_OUTPUT = "invalid_output"

Subject = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Attribute = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
Phrase = Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)]


class CaptionFields(BaseModel):
    """LABEL-1.6's schema (ADR-0025 rule 14)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    subject: Subject
    attributes: Annotated[list[Attribute], Field(max_length=8)]
    setting: Phrase
    style: Phrase

    def render(self) -> str:
        """The refined caption: the fields joined by a fixed template, empty ones left out."""
        parts = [self.subject, *self.attributes, self.setting, self.style]
        return ", ".join(part for part in parts if part)


def parse_fields(raw: str) -> CaptionFields:
    """The LLM's output as checked fields, or ``ValueError`` saying what is wrong."""
    try:
        return CaptionFields.model_validate_json(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "output"
        raise ValueError(f"{where}: {first['msg']}") from None


def caption_key(caption: str) -> str:
    """The cache key of a raw caption. A text hash, not a file's (ADR-0025 rule 16)."""
    return hashlib.sha256(caption.encode()).hexdigest()


def output_schema() -> dict[str, Any]:
    """The JSON schema Ollama's output is constrained to."""
    return CaptionFields.model_json_schema()


@dataclass(frozen=True)
class RefineItem:
    key: str
    """:func:`caption_key` of the caption: what ``commit`` is keyed by."""
    caption: str


@dataclass(frozen=True)
class RefineOutcome:
    """What one caption became: exactly one of the two is set."""

    fields: CaptionFields | None
    reason: str | None
    """Why there are no fields: ``invalid_output: <the last error>``."""


@dataclass(frozen=True)
class RefineReport:
    refined: int
    """Captions refined and committed by this call."""
    failed: int
    """Captions whose output was invalid twice, committed with a reason."""
    retries: int
    """Second attempts, whether or not they worked."""
    commits: int


class Refiner(Protocol):
    """The LLM as this loop sees it (Ollama behind the adapter, or a fake)."""

    @property
    def display(self) -> str:
        """For messages, e.g. ``Qwen3-1.7B (Q4_K_M)``."""
        ...

    def refine(self, caption: str) -> str:
        """The raw JSON text the LLM gives for ``caption``. Raises a ``StratalError`` when
        the service fails."""
        ...


Commit = Callable[[Mapping[str, RefineOutcome]], None]


def refine_items(
    items: Sequence[RefineItem],
    *,
    refiner: Refiner,
    commit_every: int,
    commit: Commit,
    sink: EventSink,
    checkpoint: Callable[[], None],
    stage: str = "refine",
) -> RefineReport:  # 👤 owner
    """Refine every caption, one at a time, committing as it goes (LABEL-1.6).

    Must satisfy:

    1. Every item is refined, in the order given, by ``refiner.refine(item.caption)``.
       ``checkpoint()`` is called before each item. It raises when the job must stop
       (cancel, pause, or a test's kill); let that propagate untouched.
    2. The output is read with :func:`parse_fields`. When that raises ``ValueError``, the
       same caption is refined **once** more. When the second output is invalid too, the
       outcome has no fields and the reason ``"invalid_output: <the second error>"``.
       Nothing is skipped, and nothing is refined a third time.
    3. ``commit`` is called with ``{item.key: outcome}`` each time ``commit_every`` outcomes
       are ready, in order, before the next item starts, and once more at the end for what
       remains. No outcome is committed twice; ``commit`` is never called with nothing.
    4. An exception from ``refine`` (the LLM is down) propagates untouched: it is not an
       invalid output and is not retried here. So a stop or a failure loses at most
       ``commit_every - 1`` finished outcomes.
    5. After each commit an INFO event is emitted with ``step`` (items done) and ``total``,
       and a message of the form ``"Refining captions 32/985 · Qwen3-1.7B (Q4_K_M)"``
       (MON-1.2, MON-3.1), with metrics ``captions_per_s``, ``refined`` and ``failed``.
    6. A caption that failed twice emits a WARN whose ``reason`` holds the error and whose
       ``suggested_action`` says the raw caption is kept.
    7. ``commit_every`` below 1 is a ``ValueError``. Empty ``items`` returns a report of
       zeros and calls nothing.

    Left to you: whether outcomes that are finished but not yet committed are committed
    before an exception propagates.

    How: one pass. Finished outcomes wait in ``pending`` until there are ``commit_every`` of
    them. **When anything raises** (a stop, a pause, the LLM down), what is pending is
    committed first, then the exception goes on unchanged: a finished caption costs an LLM
    call, and nothing about it is wrong. If that last commit fails too, the original exception
    is the one that propagates, since it says why the job stopped.
    """
    if commit_every < 1:
        raise ValueError(f"commit_every must be at least 1, not {commit_every}")
    refined = failed = retries = commits = 0
    if not items:
        return RefineReport(0, 0, 0, 0)
    started = time.monotonic()
    pending: dict[str, RefineOutcome] = {}
    done = 0

    def flush() -> None:
        nonlocal commits, pending
        if not pending:
            return
        commit(pending)
        commits += 1
        pending = {}
        seconds = time.monotonic() - started
        sink.emit(
            stage=stage,
            message=f"Refining captions {done}/{len(items)} · {refiner.display}",
            step=done,
            total=len(items),
            metrics={
                "captions_per_s": round(done / seconds, 2) if seconds > 0 else 0.0,
                "refined": refined,
                "failed": failed,
            },
        )

    try:
        for item in items:
            checkpoint()
            try:
                fields: CaptionFields | None = parse_fields(refiner.refine(item.caption))
                reason = None
            except ValueError:
                retries += 1
                try:
                    fields = parse_fields(refiner.refine(item.caption))
                    reason = None
                except ValueError as second:
                    fields, reason = None, f"{INVALID_OUTPUT}: {second}"
            if fields is None:
                failed += 1
                sink.emit(
                    stage=stage,
                    level="WARN",
                    message=f"Caption not refined after two tries: {item.caption[:60]!r}",
                    reason=f"The LLM's output was invalid twice: {reason}",
                    suggested_action="Nothing to do: the raw caption is kept and the row stays "
                    "accepted, with this reason in refine_reason.",
                )
            else:
                refined += 1
            pending[item.key] = RefineOutcome(fields, reason)
            done += 1
            if len(pending) >= commit_every:
                flush()
        flush()
    except BaseException:
        with contextlib.suppress(Exception):  # the original exception says why the job stopped
            flush()
        raise
    return RefineReport(refined=refined, failed=failed, retries=retries, commits=commits)
