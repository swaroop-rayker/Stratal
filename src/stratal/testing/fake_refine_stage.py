"""Replaces the refine stage's LLM and owner unit with fakes, on the CPU queue.

Name this module in ``STRATAL_EXTRA_STAGES`` to run whole pipelines through refinement on a
machine without a GPU, and before the owner's :func:`~stratal.label.refining.refine_items`
exists. The stage then refines with :class:`FakeRefiner` and commits everything at once.
"""

from collections.abc import Generator
from contextlib import contextmanager

from stratal.label.refine_stage import RefineConfig
from stratal.mon.sink import EventSink
from stratal.runtime.stages import StageDef, make_refine_runner, register
from stratal.testing.fake_refine import FakeRefiner, refine_without_retry


@contextmanager
def open_fake_refiner(config: RefineConfig, sink: EventSink) -> Generator[FakeRefiner]:
    del config, sink
    yield FakeRefiner()


register(
    StageDef(
        "refine", "cpu", RefineConfig, make_refine_runner(open_fake_refiner, refine_without_retry)
    )
)
