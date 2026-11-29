# pyright: basic, reportMissingImports=false
# scikit-learn and NumPy are installed only in the worker images.
"""ML-1.3, ADR-0019 rule 37: gradient boosting keeps one-hot columns while they fit, and uses
its native categorical splits only when the dense one-hot matrix would not (the owner's
choice, 2026-11-29). Marker ``ml``: run in ``worker-cpu``, whose memory limit (1,900 MiB) the
last test relies on.
"""

import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pytest

np = pytest.importorskip("numpy")
sklearn = pytest.importorskip("sklearn")

from stratal.core.errors import WeightsUnreadable  # noqa: E402
from stratal.data.dataset_types import Column, TableSchema  # noqa: E402
from stratal.ml import persist  # noqa: E402
from stratal.ml import pipeline as P  # noqa: E402
from stratal.ml.data import SplitTable, TabularData  # noqa: E402
from stratal.ml.params import SklearnSpec, task_for  # noqa: E402

pytestmark = pytest.mark.ml
SPEC = SklearnSpec(
    kind="sklearn", estimator=cast(Any, "gradient_boosting"), params={"max_iter": 20}
)


def _table(
    rows: int, categories: int, task: str = "regression", *, ordinal: bool = True, seed: int = 0
) -> TabularData:
    """``c`` has ``categories`` categories with a skewed frequency, ``d`` has 50."""
    rng = random.Random(seed)
    columns = [Column("a", "numeric"), Column("c", "categorical"), Column("d", "categorical")]
    if ordinal:
        columns.append(Column("q", "categorical", encoding="ordinal", order=("lo", "mid", "hi")))
    kind = "categorical" if task == "classification" else "numeric"
    schema = TableSchema((*columns, Column("y", kind, "target")))
    weights = [1 / (i + 1) for i in range(categories)]
    splits: dict[str, SplitTable] = {}
    for name, count in (("train", rows), ("val", max(rows // 5, 1)), ("test", 0)):
        part = SplitTable({c.name: [] for c in columns})
        for _ in range(count):
            k = rng.choices(range(categories), weights)[0]
            if name == "val" and rng.random() < 0.05:
                k = categories + 7  # never seen in train
            a = rng.gauss(0, 1)
            part.columns["a"].append(a)
            part.columns["c"].append(f"c{k}" if rng.random() > 0.03 else None)
            part.columns["d"].append(f"d{rng.randrange(50)}")
            if ordinal:
                part.columns["q"].append(rng.choice(["lo", "mid", "hi", None]))
            signal = a + (k % 5) / 2
            part.target.append(
                ("lo", "hi")[int(signal > 1)] if task == "classification" else signal
            )
            part.groups.append(str(len(part.groups)))
        splits[name] = part
    return TabularData(schema, cast(Any, task), splits)


def _encoder(pipeline: Any) -> Any:
    return (
        pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["encode"]
    )


def test_ML_1_3_boosting_on_a_table_that_fits_is_exactly_as_before() -> None:
    data = _table(rows=500, categories=30)
    pipeline = P.fit(P.build_pipeline(SPEC, data, 0), data, SPEC)
    task = task_for(SPEC.estimator, data.task)
    old = sklearn.pipeline.Pipeline(
        [
            ("preprocess", P.preprocessor(data.numeric, data.categorical, data.ordinal)),
            ("model", P.build_estimator(SPEC, task, 0)),
        ]
    )
    P.fit(old, data, SPEC)

    assert not P.boosts_natively(SPEC, data)
    assert P.dense_matrix_mb(data) < P.DENSE_BUDGET_MB
    assert type(_encoder(pipeline)).__name__ == "OneHotEncoder"
    assert (
        pipeline.named_steps["model"].categorical_features
        == old.named_steps["model"].categorical_features
    )
    assert list(pipeline.predict(data.arrow("val"))) == list(old.predict(data.arrow("val")))


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_ML_1_3_boosting_over_the_budget_uses_native_categories(
    monkeypatch: pytest.MonkeyPatch, task: str
) -> None:
    monkeypatch.setattr(P, "DENSE_BUDGET_MB", 0.01)  # this small table counts as too big
    data = _table(rows=4000, categories=300, task=task)
    pipeline = P.fit(P.build_pipeline(SPEC, data, 0), data, SPEC)
    encoded = pipeline.named_steps["preprocess"].transform(data.arrow("train"))
    model = pipeline.named_steps["model"]

    assert P.boosts_natively(SPEC, data)
    assert type(_encoder(pipeline)).__name__ == "OrdinalEncoder"
    # a, then c and d as one code column each, then the ordinal q, as a scaled number
    assert encoded.shape[1] == 4
    assert list(model.categorical_features) == [1, 2]
    c, d = encoded[:, 1], encoded[:, 2]
    assert len(np.unique(c)) == P.NATIVE_CATEGORIES  # 300 categories + "missing" → 255
    assert np.nanmax(c) <= P.NATIVE_CATEGORIES - 1 and np.nanmin(c) >= 0
    assert len(np.unique(d)) == 50  # under the limit: every category keeps its own code
    # the most frequent categories keep their own codes; only the rarest are merged
    counts = Counter(v for v in data.splits["train"].column("c") if v is not None)
    kept = {str(v) for v in _encoder(pipeline).categories_[0]}
    rare = {str(v) for v in _encoder(pipeline).infrequent_categories_[0]}
    assert {name for name, _ in counts.most_common(200)} <= kept - rare
    assert len(rare) == len(kept) - (P.NATIVE_CATEGORIES - 1)
    # unseen categories (in val) become missing, and predicting works
    val = pipeline.named_steps["preprocess"].transform(data.arrow("val"))
    assert np.isnan(val[:, 1]).any()
    assert len(pipeline.predict(data.arrow("val"))) == len(data.splits["val"])
    P.score(pipeline, data, SPEC, ("val",))


def test_ML_1_3_native_boosting_is_deterministic_and_saves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(P, "DENSE_BUDGET_MB", 0.01)
    data = _table(rows=3000, categories=300)
    first = P.fit(P.build_pipeline(SPEC, data, 0), data, SPEC)
    second = P.fit(P.build_pipeline(SPEC, data, 0), data, SPEC)
    predicted = list(first.predict(data.arrow("val")))

    assert predicted == list(second.predict(data.arrow("val")))
    persist.save(first, tmp_path)
    assert persist.untrusted_types(tmp_path / persist.MODEL_FILE) == []
    loaded = persist.load(tmp_path / persist.MODEL_FILE)
    assert list(loaded.predict(data.arrow("val"))) == predicted


@pytest.mark.parametrize("planted", ["os.getcwd", "builtins.eval", "numpy.exp"])
def test_NFR_8_a_function_transformer_with_another_function_is_refused(
    tmp_path: Path, planted: str
) -> None:
    """Trusting FunctionTransformer and partial for rule 37 admits check_array only: a saved
    model whose FunctionTransformer holds any other function is still refused (NFR-8)."""
    import functools
    import importlib

    from sklearn.preprocessing import FunctionTransformer
    from sklearn.utils.validation import check_array

    module, name = planted.rsplit(".", 1)
    function = getattr(importlib.import_module(module), name)
    for func in (function, functools.partial(function)):
        folder = tmp_path / f"{name}-{type(func).__name__}"
        persist.save(FunctionTransformer(func=func), folder)
        with pytest.raises(WeightsUnreadable, match="cannot be loaded safely"):
            persist.load(folder / persist.MODEL_FILE)
    allowed = tmp_path / "allowed"
    persist.save(
        FunctionTransformer(func=functools.partial(check_array, ensure_all_finite=False)), allowed
    )
    assert persist.untrusted_types(allowed / persist.MODEL_FILE) == []
    persist.load(allowed / persist.MODEL_FILE)


def test_ML_1_3_native_boosting_needs_category_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over the budget with no categorical columns, there is nothing to encode natively;
    and other estimators never switch."""
    monkeypatch.setattr(P, "DENSE_BUDGET_MB", 0.0)
    numbers_only = _table(rows=200, categories=3)
    numbers_only = TabularData(
        TableSchema(tuple(c for c in numbers_only.schema.columns if c.name in ("a", "y"))),
        numbers_only.task,
        numbers_only.splits,
    )
    assert not P.boosts_natively(SPEC, numbers_only)
    lasso = SklearnSpec(kind="sklearn", estimator=cast(Any, "lasso"), params={})
    assert not P.boosts_natively(lasso, _table(rows=200, categories=300))


_CHILD = """
import json, resource, sys
sys.path.insert(0, sys.argv[1])
from test_ML_1_3_boosting_native import SPEC, _table
from stratal.ml import pipeline as P

data = _table(rows=200_000, categories=1500, ordinal=False)
pipeline = P.fit(P.build_pipeline(SPEC, data, 0), data, SPEC)
r2 = P.score(pipeline, data, SPEC, ("val",)).scalars["val_r2"]
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
print(json.dumps({"peak_mib": peak, "dense_mb": P.dense_matrix_mb(data),
                  "native": P.boosts_natively(SPEC, data), "r2": r2}))
"""


def test_ML_1_3_boosting_on_a_wide_table_switches_by_itself_and_fits() -> None:
    """200,000 rows × about 1,550 one-hot columns: 2.3 GB dense, more than worker-cpu has."""
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(Path(__file__).parent)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    print(
        f"ML-1.3 native boosting, 200,000 × 1,500: dense would be {result['dense_mb']:.0f} MB; "
        f"peak {result['peak_mib']} MiB; val R² {result['r2']}"
    )
    assert result["native"] and result["dense_mb"] > P.DENSE_BUDGET_MB
    assert result["peak_mib"] < 900, result
