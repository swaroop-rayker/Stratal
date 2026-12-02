"""LABEL-1.6 (ADR-0025 rules 13 to 16): the schema, and 👤 the owner's refining loop.

``refine_items`` is the owner's unit, written by the agent at the owner's request (2026-12-02).
The schema's tests are the agent's.
"""

import json
from collections.abc import Mapping

import pytest

from stratal.core.errors import LlmUnavailable
from stratal.label.refining import (
    CaptionFields,
    RefineItem,
    RefineOutcome,
    RefineReport,
    caption_key,
    parse_fields,
    refine_items,
)
from stratal.testing.fake_refine import FakeRefiner
from stratal.testing.fakes import ListSink

CAPTIONS = ["a red bus", "two dogs", "a cat on a sofa", "snowy street", "bowl of fruit"]


class Stop(Exception):
    pass


class Run:
    """One call of the loop, with everything it did recorded."""

    def __init__(
        self,
        captions: list[str],
        refiner: FakeRefiner,
        *,
        every: int = 2,
        stop_at: int | None = None,
    ) -> None:
        self.refiner, self.sink = refiner, ListSink()
        self.commits: list[dict[str, RefineOutcome]] = []
        self.checkpoints = 0
        self.stop_at = stop_at
        self.items = [RefineItem(caption_key(c), c) for c in captions]
        self.every = every

    def _commit(self, done: Mapping[str, RefineOutcome]) -> None:
        self.commits.append(dict(done))

    def _checkpoint(self) -> None:
        self.checkpoints += 1
        if self.checkpoints == self.stop_at:
            raise Stop

    def go(self) -> RefineReport:
        return refine_items(
            self.items,
            refiner=self.refiner,
            commit_every=self.every,
            commit=self._commit,
            sink=self.sink,
            checkpoint=self._checkpoint,
        )

    @property
    def committed(self) -> list[str]:
        return [key for batch in self.commits for key in batch]


# ------------------------------------------------------------------ the schema (agent)


def test_LABEL_1_6_the_schema_accepts_and_renders_fields() -> None:
    fields = parse_fields(
        '{"subject": " plane ", "attributes": ["small", "flying"], "setting": "sky", "style": ""}'
    )
    assert fields.subject == "plane"
    assert fields.render() == "plane, small, flying, sky"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "{}",
        '{"subject": "", "attributes": [], "setting": "", "style": ""}',
        '{"subject": "a", "attributes": "red", "setting": "", "style": ""}',
        '{"subject": "a", "attributes": [], "setting": "", "style": "", "mood": "calm"}',
        json.dumps({"subject": "a" * 81, "attributes": [], "setting": "", "style": ""}),
        json.dumps({"subject": "a", "attributes": ["x"] * 9, "setting": "", "style": ""}),
        json.dumps({"subject": "a", "attributes": ["x" * 41], "setting": "", "style": ""}),
    ],
)
def test_LABEL_1_6_the_schema_refuses_with_a_reason(bad: str) -> None:
    with pytest.raises(ValueError, match=":"):
        parse_fields(bad)


# ------------------------------------------------------------------ 👤 the loop (owner)


def test_LABEL_1_6_every_caption_is_refined_once_in_order() -> None:
    run = Run(CAPTIONS, FakeRefiner())
    report = run.go()
    assert run.refiner.asked == CAPTIONS
    assert run.committed == [caption_key(c) for c in CAPTIONS]
    assert run.checkpoints == len(CAPTIONS)
    assert report == RefineReport(refined=5, failed=0, retries=0, commits=3)
    outcome = run.commits[0][caption_key("a red bus")]
    assert outcome.reason is None
    assert outcome.fields == CaptionFields(
        subject="bus", attributes=["a", "red"], setting="", style=""
    )


@pytest.mark.parametrize(("every", "sizes"), [(1, [1] * 5), (2, [2, 2, 1]), (5, [5]), (99, [5])])
def test_LABEL_1_6_commits_as_soon_as_enough_are_ready(every: int, sizes: list[int]) -> None:
    run = Run(CAPTIONS, FakeRefiner(), every=every)
    run.go()
    assert [len(c) for c in run.commits] == sizes


def test_LABEL_1_6_an_invalid_output_is_tried_once_more() -> None:
    run = Run(CAPTIONS, FakeRefiner(bad={"two dogs": 1}))
    report = run.go()
    assert run.refiner.asked.count("two dogs") == 2
    assert (report.refined, report.failed, report.retries) == (5, 0, 1)
    assert all(o.fields is not None for batch in run.commits for o in batch.values())
    assert not [e for e in run.sink.events if e["level"] == "WARN"]


def test_LABEL_1_6_invalid_twice_is_kept_with_a_reason() -> None:
    run = Run(CAPTIONS, FakeRefiner(bad={"two dogs": 9}))
    report = run.go()
    assert run.refiner.asked.count("two dogs") == 2, "never a third time"
    assert (report.refined, report.failed, report.retries) == (4, 1, 1)
    key = caption_key("two dogs")
    [outcome] = [batch[key] for batch in run.commits if key in batch]
    assert outcome.fields is None
    assert outcome.reason is not None and outcome.reason.startswith("invalid_output: subject")
    [warning] = [e for e in run.sink.events if e["level"] == "WARN"]
    assert "subject" in warning["reason"] and warning["suggested_action"]


def test_LABEL_1_6_AC1_every_committed_outcome_validates() -> None:
    run = Run(CAPTIONS, FakeRefiner(bad={"a red bus": 1, "snowy street": 5}))
    run.go()
    for outcome in (o for batch in run.commits for o in batch.values()):
        assert (outcome.fields is None) != (outcome.reason is None), "exactly one is set"
        if outcome.fields is not None:
            assert parse_fields(outcome.fields.model_dump_json()) == outcome.fields


def test_LABEL_1_6_a_stop_loses_less_than_one_commit_and_a_resume_redoes_no_committed() -> None:
    first = Run(CAPTIONS, FakeRefiner(), stop_at=4)  # before the fourth caption
    with pytest.raises(Stop):
        first.go()
    assert first.refiner.asked == CAPTIONS[:3]
    done = set(first.committed)
    assert len(done) == len(first.committed) == 3, "what was finished is committed on a stop"
    left = [c for c in CAPTIONS if caption_key(c) not in done]
    second = Run(left, FakeRefiner())
    second.go()
    assert done | set(second.committed) == {caption_key(c) for c in CAPTIONS}
    assert not done & set(second.committed)


def test_LABEL_1_6_a_service_failure_is_not_an_invalid_output() -> None:
    run = Run(CAPTIONS, FakeRefiner(fail_on="snowy street"), every=2)
    with pytest.raises(LlmUnavailable):
        run.go()
    assert run.refiner.asked == CAPTIONS[:4], "asked once, not retried here"
    keys = [caption_key(c) for c in CAPTIONS]
    # The third caption was finished but not committed: it is committed before the failure goes on.
    assert run.committed == keys[:3]


def test_MON_3_1_refining_reports_progress() -> None:
    run = Run(CAPTIONS, FakeRefiner(display="Qwen3-1.7B (Q4_K_M)"))
    run.go()
    steps = [e for e in run.sink.events if e["step"] is not None]
    assert [(e["step"], e["total"]) for e in steps] == [(2, 5), (4, 5), (5, 5)]
    assert steps[0]["message"] == "Refining captions 2/5 · Qwen3-1.7B (Q4_K_M)"
    assert {"captions_per_s", "refined", "failed"} <= set(steps[0]["metrics"])


def test_LABEL_1_6_a_failing_last_commit_does_not_hide_why_the_job_stopped() -> None:
    run = Run(CAPTIONS, FakeRefiner(), stop_at=2)

    def broken(done: Mapping[str, RefineOutcome]) -> None:
        raise OSError("database away")

    with pytest.raises(Stop):
        refine_items(
            run.items,
            refiner=run.refiner,
            commit_every=5,
            commit=broken,
            sink=run.sink,
            checkpoint=run._checkpoint,  # pyright: ignore[reportPrivateUsage]
        )


def test_LABEL_1_6_the_edges() -> None:
    empty = Run([], FakeRefiner())
    assert empty.go() == RefineReport(0, 0, 0, 0)
    assert empty.commits == [] and empty.checkpoints == 0
    with pytest.raises(ValueError, match="commit_every"):
        Run(CAPTIONS, FakeRefiner(), every=0).go()
