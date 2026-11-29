# pyright: basic, reportMissingImports=false
# scikit-learn and SciPy are installed only in the worker images.
"""ML-1.3, ADR-0019 rule 35: one-hot columns reach scikit-learn sparse, and nothing changes.

A sparse matrix holds the same numbers as the dense one without its zeros. These tests fit
every estimator both ways on a table whose categorical column has 40 categories (so the
encoded matrix is about 93 % zeros) and require the same model: the same predictions for
trees, forests, nearest neighbours and the clusterers; for the models that solve or iterate
numerically, predictions equal to within the tolerance below, because summing without the
zeros adds in another order. They also keep ``DENSE_ONLY`` true: every estimator outside it
really gets a sparse matrix, and every one inside really refuses one.

Marker ``ml``: scikit-learn runs in ``worker-cpu`` (CLAUDE.md, "Tests that need
scikit-learn").
"""

import random
from typing import Any, cast

import pytest

sklearn = pytest.importorskip("sklearn")

from scipy import sparse as sp  # noqa: E402

from stratal.data.dataset_types import Column, TableSchema  # noqa: E402
from stratal.ml import pipeline as P  # noqa: E402
from stratal.ml.data import SplitTable, TabularData  # noqa: E402
from stratal.ml.params import ESTIMATORS, SklearnSpec, task_for  # noqa: E402

pytestmark = pytest.mark.ml

EXACT = {"decision_tree", "knn", "dbscan", "hdbscan", "kmeans"}
"""The same splits, distances and labels: equal results, not merely close."""
TOLERANCE = 1e-5
"""For the others' numbers (linear, ridge, lasso, SVM and random forest regression; PCA's
explained variance): sums taken without the zeros round differently in the last digits. The
largest relative difference measured on 2026-11-29 was 2e-6 (linear regression); Ridge's,
8e-4 until its iterative solver's ``tol`` was tightened."""
FOREST_TOLERANCE = 0.02
"""A random forest built from sparse input is another forest from the same algorithm, not the
same one: well inside the 12 % that a different seed moves it."""


def _data(task: str, seed: int = 0) -> TabularData:
    rng = random.Random(seed)
    kind = "categorical" if task == "classification" else "numeric"
    schema = TableSchema(
        (
            Column("a", "numeric"),
            Column("b", "numeric"),
            Column("c", "categorical"),
            Column("y", kind, "target"),
        )
    )
    splits: dict[str, SplitTable] = {}
    for name, rows in (("train", 400), ("val", 120), ("test", 120)):
        part = SplitTable({"a": [], "b": [], "c": []})
        for _ in range(rows):
            a, b, k = rng.gauss(0, 1), rng.gauss(0, 2), rng.randrange(40)
            part.columns["a"].append(a if rng.random() > 0.05 else None)
            part.columns["b"].append(b)
            part.columns["c"].append(f"k{k}" if rng.random() > 0.05 else None)
            signal = a + 0.5 * b + (k % 7) / 3
            part.target.append(
                ("lo", "mid", "hi")[int(signal > 0) + int(signal > 1.5)]
                if task == "classification"
                else signal + rng.gauss(0, 0.1)
            )
            part.groups.append(str(len(part.groups)))
        splits[name] = part
    return TabularData(schema, cast(Any, task), splits)


def _cases() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name, estimator in ESTIMATORS.items():
        tasks = [t for t in ("classification", "regression") if t in estimator.tasks]
        out += [(name, t) for t in tasks] or [(name, "classification")]
    return out


def _pipeline(spec: SklearnSpec, data: TabularData, *, sparse: bool) -> Any:
    task = task_for(spec.estimator, data.task)
    return sklearn.pipeline.Pipeline(
        [
            (
                "preprocess",
                P.preprocessor(data.numeric, data.categorical, data.ordinal, sparse=sparse),
            ),
            ("model", P.build_estimator(spec, task, 0)),
        ]
    )


def _outputs(pipeline: Any, data: TabularData, spec: SklearnSpec) -> list[Any]:
    task = task_for(spec.estimator, data.task)
    if task in ("classification", "regression"):
        return list(pipeline.predict(data.arrow("val")))
    model = pipeline.named_steps["model"]
    if task == "projection":
        return [float(v) for v in model.explained_variance_ratio_]
    return [int(v) for v in model.labels_]


@pytest.mark.parametrize(("name", "task"), _cases())
def test_ML_1_3_each_estimator_gets_the_input_it_accepts(name: str, task: str) -> None:
    data = _data(task)
    spec = SklearnSpec(kind="sklearn", estimator=cast(Any, name), params={})
    pipeline = P.build_pipeline(spec, data, 0)
    encoded = pipeline.named_steps["preprocess"].fit_transform(data.arrow("train"))

    assert sp.issparse(encoded) == (name not in P.DENSE_ONLY), name
    P.fit(pipeline, data, spec)  # and it fits, and scores
    P.score(pipeline, data, spec, ("val",))
    if name in P.DENSE_ONLY:  # and the set is not larger than it must be
        with pytest.raises(TypeError, match=r"[Ss]parse"):
            P.fit(_pipeline(spec, data, sparse=True), data, spec)


@pytest.mark.parametrize(("name", "task"), [c for c in _cases() if c[0] not in P.DENSE_ONLY])
def test_ML_1_3_sparse_and_dense_give_the_same_model(name: str, task: str) -> None:
    data = _data(task)
    spec = SklearnSpec(kind="sklearn", estimator=cast(Any, name), params={})
    real = task_for(name, data.task)
    dense = _outputs(P.fit(_pipeline(spec, data, sparse=False), data, spec), data, spec)
    sparse = _outputs(P.fit(_pipeline(spec, data, sparse=True), data, spec), data, spec)

    if name in EXACT or real == "classification":
        assert sparse == dense, name
        return
    scale = max(abs(float(v)) for v in dense) or 1.0
    worst = max(abs(float(s) - float(d)) for s, d in zip(sparse, dense, strict=True)) / scale
    print(f"ML-1.3 sparse vs dense: {name} {real} largest relative difference {worst:.2e}")
    if name == "random_forest":
        # Another, equally valid forest: scikit-learn's sparse splitter draws its random
        # features differently. Measured 2026-11-29: 0.5 % from the dense forest, against
        # 11.5-12.4 % between seeds of the dense one, and the same validation error.
        truth = [float(v) for v in data.splits["val"].target]

        def mse(predicted: list[Any]) -> float:
            pairs = zip(predicted, truth, strict=True)
            return sum((float(p) - t) ** 2 for p, t in pairs) / len(truth)

        assert worst <= FOREST_TOLERANCE, (name, worst)
        assert abs(mse(sparse) - mse(dense)) <= 0.01 * mse(dense)
        return
    assert worst <= TOLERANCE, (name, worst)
