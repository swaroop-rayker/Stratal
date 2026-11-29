# pyright: basic, reportMissingImports=false
# scikit-learn, NumPy and SciPy are installed only in the worker images.
"""ML-1.3, ADR-0019 rule 36: Gaussian naive Bayes on a sparse matrix, a chunk at a time.

``ChunkedGaussianNB`` must be the same model as ``GaussianNB`` fitted on the dense matrix,
whatever the chunking, and must never hold the dense matrix whole. Marker ``ml``: run in
``worker-cpu``, whose memory limit (1,900 MiB) the last test relies on.
"""

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from scipy import sparse  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402

from stratal.data.dataset_types import Column, TableSchema  # noqa: E402
from stratal.ml import persist  # noqa: E402
from stratal.ml import pipeline as P  # noqa: E402
from stratal.ml.chunked import ChunkedGaussianNB  # noqa: E402
from stratal.ml.data import SplitTable, TabularData  # noqa: E402
from stratal.ml.params import SklearnSpec  # noqa: E402

pytestmark = pytest.mark.ml
RTOL = 1e-9
"""Variances and epsilon: summed in chunks, so the last bits may differ; means are exact."""


def _matrix(rows: int = 1000, categories: int = 60, seed: int = 0) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    cats = rng.integers(0, categories, rows)
    numbers = rng.normal(size=(rows, 2))
    one_hot = sparse.csr_matrix((np.ones(rows), (np.arange(rows), cats)), shape=(rows, categories))
    X = sparse.hstack([sparse.csr_matrix(numbers), one_hot]).tocsr()
    y = np.array(["a", "b", "c"])[(cats + (numbers[:, 0] > 0)) % 3]
    return X, y


def _same_model(chunked: Any, whole: Any) -> None:
    assert list(chunked.classes_) == list(whole.classes_)
    # counts are exact; weighted counts are sums of floats, so the last bit may differ
    np.testing.assert_allclose(chunked.class_count_, whole.class_count_, rtol=1e-12)
    np.testing.assert_allclose(chunked.class_prior_, whole.class_prior_, rtol=0, atol=1e-15)
    np.testing.assert_allclose(chunked.theta_, whole.theta_, rtol=RTOL, atol=1e-15)
    np.testing.assert_allclose(chunked.var_, whole.var_, rtol=RTOL)
    assert chunked.epsilon_ == pytest.approx(whole.epsilon_, rel=RTOL)


@pytest.mark.parametrize("chunk", [1, 7, 250, 1000, 5000], ids=lambda c: f"chunk{c}")
def test_ML_1_3_chunked_naive_bayes_is_the_whole_matrix_model(chunk: int) -> None:
    """Chunks of one row, uneven, an exact divisor, the whole table, larger than it."""
    X, y = _matrix()
    whole = GaussianNB().fit(X.toarray(), y)
    chunked = ChunkedGaussianNB(chunk_rows=chunk).fit(X, y)

    _same_model(chunked, whole)
    assert (chunked.predict(X) == whole.predict(X.toarray())).all()
    np.testing.assert_allclose(
        chunked.predict_proba(X), whole.predict_proba(X.toarray()), atol=1e-9
    )
    np.testing.assert_allclose(
        chunked.predict_log_proba(X), whole.predict_log_proba(X.toarray()), rtol=1e-9, atol=1e-9
    )


def test_ML_1_3_dense_input_is_plain_gaussian_nb() -> None:
    X, y = _matrix()
    dense = X.toarray()
    a, b = ChunkedGaussianNB().fit(dense, y), GaussianNB().fit(dense, y)

    np.testing.assert_array_equal(a.var_, b.var_)  # the very same code path: bit for bit
    np.testing.assert_array_equal(a.theta_, b.theta_)
    assert a.epsilon_ == b.epsilon_
    np.testing.assert_array_equal(a.predict_proba(dense), b.predict_proba(dense))


def test_ML_1_3_chunked_naive_bayes_edge_inputs() -> None:
    X, y = _matrix(rows=300)
    model = ChunkedGaussianNB(chunk_rows=64).fit(X, y)

    # no rows: refused exactly as GaussianNB refuses them (score() skips empty splits)
    empty = sparse.csr_matrix((0, X.shape[1]))
    plain = GaussianNB().fit(X.toarray(), y)
    for method in ("predict", "predict_proba"):
        with pytest.raises(ValueError, match="0 sample") as ours:
            getattr(model, method)(empty)
        with pytest.raises(ValueError, match="0 sample") as theirs:
            getattr(plain, method)(empty.toarray())
        assert str(ours.value).replace("ChunkedGaussianNB", "GaussianNB") == str(theirs.value)
    # one class only
    single = ChunkedGaussianNB(chunk_rows=64).fit(X, np.array(["a"] * X.shape[0]))
    assert set(single.predict(X)) == {"a"}
    # sample weights cut across chunks
    weights = np.random.default_rng(1).uniform(0.1, 3.0, X.shape[0])
    weighted = ChunkedGaussianNB(chunk_rows=64).fit(X, y, sample_weight=weights)
    _same_model(weighted, GaussianNB().fit(X.toarray(), y, sample_weight=weights))
    # a column that is all zeros, and one that is constant
    extra = sparse.hstack(
        [X, sparse.csr_matrix((X.shape[0], 1)), sparse.csr_matrix(np.ones((X.shape[0], 1)))]
    )
    _same_model(
        ChunkedGaussianNB(chunk_rows=64).fit(extra.tocsr(), y), GaussianNB().fit(extra.toarray(), y)
    )
    # a second fit starts afresh, as fit does, and clone keeps the chunk size
    twice = ChunkedGaussianNB(chunk_rows=64).fit(X[:100], y[:100]).fit(X, y)
    _same_model(twice, model)
    assert clone(model).get_params()["chunk_rows"] == 64


def _table(rows: int, categories: int, seed: int = 0) -> TabularData:
    rng = random.Random(seed)
    schema = TableSchema(
        (Column("a", "numeric"), Column("c", "categorical"), Column("y", "categorical", "target"))
    )
    splits: dict[str, SplitTable] = {}
    for name, count in (("train", rows), ("val", max(rows // 5, 1)), ("test", 0)):
        part = SplitTable({"a": [], "c": []})
        for _ in range(count):
            k = rng.randrange(categories + (5 if name == "val" else 0))  # val has unseen ones
            a = rng.gauss(0, 1)
            part.columns["a"].append(a if rng.random() > 0.05 else None)
            part.columns["c"].append(f"k{k}" if rng.random() > 0.05 else None)
            part.target.append(("lo", "mid", "hi")[(k + int(a > 0)) % 3])
            part.groups.append(str(len(part.groups)))
        splits[name] = part
    return TabularData(schema, cast(Any, "classification"), splits)


def test_ML_1_3_naive_bayes_runs_sparse_through_the_pipeline_and_saves(tmp_path: Path) -> None:
    """Missing values, categories unseen in train, a score, and a skops round trip."""
    data = _table(rows=600, categories=40)
    spec = SklearnSpec(kind="sklearn", estimator=cast(Any, "naive_bayes"), params={})
    pipeline = P.build_pipeline(spec, data, 0)

    assert "naive_bayes" not in P.DENSE_ONLY
    assert isinstance(pipeline.named_steps["model"], ChunkedGaussianNB)
    assert sparse.issparse(pipeline.named_steps["preprocess"].fit_transform(data.arrow("train")))
    P.fit(pipeline, data, spec)
    scores = P.score(pipeline, data, spec, ("val",))
    assert 0.0 <= float(scores.scalars["val_accuracy"]) <= 1.0

    persist.save(pipeline, tmp_path)
    assert persist.untrusted_types(tmp_path / persist.MODEL_FILE) == []
    loaded = persist.load(tmp_path / persist.MODEL_FILE)
    assert list(loaded.predict(data.arrow("val"))) == list(pipeline.predict(data.arrow("val")))


_CHILD = """
import json, resource, sys
sys.path.insert(0, sys.argv[1])
from test_ML_1_3_chunked_nb import _table
from stratal.ml import pipeline as P
from stratal.ml.params import SklearnSpec

data = _table(rows=200_000, categories=1500)
spec = SklearnSpec(kind="sklearn", estimator="naive_bayes", params={})
pipeline = P.fit(P.build_pipeline(spec, data, 0), data, spec)
accuracy = P.score(pipeline, data, spec, ("val",)).scalars["val_accuracy"]
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
print(json.dumps({"peak_mib": peak, "accuracy": accuracy}))
"""


def test_ML_1_3_naive_bayes_on_a_wide_table_never_holds_it_dense() -> None:
    """200,000 rows × about 1,500 one-hot columns: 2.4 GB dense, more than worker-cpu has."""
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(Path(__file__).parent)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    print(f"ML-1.3 chunked naive Bayes, 200,000 × 1,500: peak {result['peak_mib']} MiB")
    assert result["peak_mib"] < 900, result
