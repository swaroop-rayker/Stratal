# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""NFR-2.AC4 and AC2 (ADR-0023 rules 5 and 6): batches from the compact files equal
today's, in every epoch and after a resume; memory does not grow with the rows.

Marker ``torch``: these run in ``worker-gpu`` (``check.ps1``'s torch step).

👤 ``CompactRows`` and ``expand_batch`` are the owner's, with ``encode_compact`` and
``fit_streamed``; the tests are strict expected failures until they are implemented.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from stratal.data.tokenize import decode_tokens  # noqa: E402
from stratal.ml.data import load_tabular  # noqa: E402
from stratal.storage.manifest import iter_rows  # noqa: E402
from stratal.testing.synthetic_tables import table_split, token_split  # noqa: E402
from stratal.train.compact_rows import CompactRows, as_batch, expand_batch  # noqa: E402
from stratal.train.data import EpochOrder, TensorRows  # noqa: E402
from stratal.train.table_prep import fit  # noqa: E402
from stratal.train.table_stream import (  # noqa: E402
    encode_compact,
    encode_tokens_compact,
    fit_streamed,
)

pytestmark = pytest.mark.torch
OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0023")
BATCH = 16


def _batches(dataset, *, epoch: int, start: int = 0):
    order = EpochOrder(len(dataset), seed=3, epoch=epoch, start=start)
    collate = as_batch if isinstance(dataset, CompactRows) else None
    return list(DataLoader(dataset, batch_size=BATCH, sampler=order, collate_fn=collate))


def _assert_same(compact, memory, expand) -> None:
    assert len(compact) == len(memory)
    for (xc, yc), (xm, ym) in zip(compact, memory, strict=True):
        assert torch.equal(expand(xc), xm)
        assert torch.equal(yc, ym)


@pytest.mark.parametrize("regression", [False, True], ids=["classification", "regression"])
def test_NFR_2_AC4_table_batches_equal_the_in_memory_path(tmp_path: Path, regression: bool) -> None:
    path = table_split(tmp_path / "t.parquet", regression=regression, rows=600)
    data = load_tabular(path)
    prep = fit(data)
    target = torch.float32 if regression else torch.long

    for split in ("train", "val"):
        part = data.splits[split]
        memory = TensorRows(
            torch.tensor(
                prep.encode({n: part.column(n) for n in prep.names}), dtype=torch.float32
            ).reshape(len(part), prep.raw_width),
            torch.tensor(prep.target(part.target), dtype=target),
        )
        compact = CompactRows(encode_compact(prep, path, split, tmp_path / "c"))

        def expand(x):
            return expand_batch(prep, x)

        for epoch in (0, 1):
            _assert_same(_batches(compact, epoch=epoch), _batches(memory, epoch=epoch), expand)
        resumed = 2 * BATCH  # a run paused after two batches of epoch 1 (RUN-1.2)
        _assert_same(
            _batches(compact, epoch=1, start=resumed),
            _batches(memory, epoch=1, start=resumed),
            expand,
        )


def test_NFR_2_AC4_token_batches_equal_the_in_memory_path(tmp_path: Path) -> None:
    path = token_split(tmp_path / "tok.parquet", rows=400, length=8)
    accepted = sorted(
        (r for r in iter_rows(path) if r["status"] == "accepted" and r["split"]),
        key=lambda r: str(r["row_key"]),
    )
    classes = sorted({str(r["label"]) for r in accepted})

    for split in ("train", "test"):
        part = [r for r in accepted if r["split"] == split]
        memory = TensorRows(
            torch.tensor([decode_tokens(str(r["tokens"])) for r in part], dtype=torch.long),
            torch.tensor([classes.index(str(r["label"])) for r in part], dtype=torch.long),
        )
        file = encode_tokens_compact(path, split, tmp_path / "c", length=8, classes=classes)
        compact = CompactRows(file)

        for epoch in (0, 1):
            _assert_same(_batches(compact, epoch=epoch), _batches(memory, epoch=epoch), lambda x: x)


_CHILD = """
import json, resource, sys
from pathlib import Path
from torch.utils.data import DataLoader
from stratal.train.compact_rows import CompactRows, as_batch, expand_batch
from stratal.train.data import EpochOrder
from stratal.train.table_stream import encode_compact, fit_streamed

path, out = Path(sys.argv[1]), Path(sys.argv[2])
prep = fit_streamed(path)
rows = CompactRows(encode_compact(prep, path, "train", out))
order = EpochOrder(len(rows), seed=3, epoch=0)
for x, _y in DataLoader(rows, batch_size=256, sampler=order, collate_fn=as_batch):
    expand_batch(prep, x)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
print(json.dumps({"peak": peak, "numeric": len(prep.numeric) + len(prep.ordinal)}))
"""


def _peak(path: Path, out: Path) -> dict[str, int]:
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    if "NotImplementedError" in done.stderr:
        raise NotImplementedError("NFR-2.AC2: owner units not written yet")
    assert done.returncode == 0, done.stderr[-2000:]
    return dict(json.loads(done.stdout.strip().splitlines()[-1]))


def test_NFR_2_AC2_training_memory_does_not_grow_with_the_rows(tmp_path: Path) -> None:
    fit_streamed(
        table_split(tmp_path / "probe.parquet", regression=False)
    )  # fails fast until written
    small = _peak(
        table_split(tmp_path / "s.parquet", regression=False, rows=100_000), tmp_path / "s"
    )
    large = _peak(
        table_split(tmp_path / "l.parquet", regression=False, rows=2_000_000), tmp_path / "l"
    )

    allowance = (2_000_000 - 100_000) * large["numeric"] * 8 + 64 * 2**20
    mib = 2**20
    print(
        f"NFR-2.AC2: peak {small['peak'] / mib:.0f} MiB at 100,000 rows, "
        f"{large['peak'] / mib:.0f} MiB at 2,000,000; allowance {allowance / mib:.0f} MiB"
    )
    assert large["peak"] - small["peak"] <= allowance, (small, large)


def test_NFR_2_AC4_a_batch_read_at_once_equals_the_rows_one_by_one(tmp_path: Path) -> None:
    """The loader reads a batch in one go (``__getitems__``); the rows, their order and
    their types are those of ``rows[i]`` stacked, for a table and for a text."""
    path = table_split(tmp_path / "t.parquet", regression=False, rows=300)
    prep = fit(load_tabular(path))
    table = CompactRows(encode_compact(prep, path, "train", tmp_path / "c"))
    tokens = token_split(tmp_path / "tok.parquet", rows=200, length=8)
    accepted = [r for r in iter_rows(tokens) if r["status"] == "accepted" and r["split"]]
    classes = sorted({str(r["label"]) for r in accepted})
    text = CompactRows(
        encode_tokens_compact(tokens, "train", tmp_path / "t", length=8, classes=classes)
    )
    for rows in (table, text):
        order = list(EpochOrder(len(rows), seed=5, epoch=2))[:37]
        x, y = rows.__getitems__(order)
        xs, ys = zip(*(rows[i] for i in order), strict=True)
        assert torch.equal(x, torch.stack(xs))
        assert torch.equal(y, torch.stack(ys))
        assert x.dtype == xs[0].dtype and y.dtype == ys[0].dtype
    with pytest.raises(IndexError):
        table.__getitems__([0, len(table)])


@pytest.mark.gpu
def test_NFR_2_AC4_expanding_on_the_gpu_equals_the_cpu(tmp_path: Path) -> None:
    """Training expands one-hot columns after the batch reaches the card; same numbers."""
    path = table_split(tmp_path / "t.parquet", regression=False, rows=300)
    prep = fit(load_tabular(path))
    rows = CompactRows(encode_compact(prep, path, "train", tmp_path / "c"))
    x, _y = rows.__getitems__(list(range(64)))
    assert torch.equal(expand_batch(prep, x.cuda()).cpu(), expand_batch(prep, x))
