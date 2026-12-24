"""E-042: the test harness's ``collect`` returns while a job keeps sending samples."""

import time

from stratal.testing import harness


class _Stream:
    """Stands in for the collector: batches of the given sizes, then ``then`` for ever."""

    def __init__(self, sizes: list[int], then: int) -> None:
        self.sizes = sizes
        self.then = then
        self.calls = 0

    def run_once(self, *, block_ms: int = 1000, count: int = 200) -> int:
        self.calls += 1
        if self.calls > 1000:
            raise AssertionError("collect never returned")
        time.sleep(0.005)
        return self.sizes.pop(0) if self.sizes else self.then


def _collect(stream: _Stream) -> int:
    runner = object.__new__(harness.Runner)
    runner.collector = stream  # pyright: ignore[reportAttributeAccessIssue]
    return runner.collect()


def test_E042_collect_returns_while_samples_keep_arriving() -> None:
    started = time.monotonic()

    assert _collect(_Stream([], then=1)) > 0

    assert time.monotonic() - started < harness.COLLECT_S + 1.0


def test_E042_collect_stores_a_whole_backlog_however_long_it_takes() -> None:
    full = harness.COLLECT_BATCH
    batches = 150  # 0.75 s at least: past the deadline

    assert _collect(_Stream([full] * batches, then=0)) == full * batches
