"""Unit tests for ML-1.6 classical continuation config & capability logic."""

from __future__ import annotations

from stratal.ml.params import ClassicalConfig, SklearnSpec, continuation_capability


def test_ML_1_6_classical_config_omits_init_from_when_none() -> None:
    fresh = ClassicalConfig(
        model=SklearnSpec(estimator="random_forest", params={"n_estimators": 20})
    )
    dumped = fresh.model_dump(mode="json")
    assert "init_from" not in dumped

    cont = ClassicalConfig(
        model=SklearnSpec(estimator="random_forest", params={"n_estimators": 40}),
        init_from="mv_000000000001",
    )
    assert cont.model_dump(mode="json")["init_from"] == "mv_000000000001"


def test_ML_1_6_continuation_capability_rules() -> None:
    # Random forest: warm_start only when n_estimators increases
    rf_parent = SklearnSpec(estimator="random_forest", params={"n_estimators": 20})
    rf_more = SklearnSpec(estimator="random_forest", params={"n_estimators": 40})
    rf_same = SklearnSpec(estimator="random_forest", params={"n_estimators": 20})
    mode, reason = continuation_capability(rf_more, rf_parent)
    assert mode == "warm_start" and "20" in reason and "40" in reason
    mode_s, reason_s = continuation_capability(rf_same, rf_parent)
    assert mode_s == "refit" and "exceed" in reason_s

    # HistGradientBoosting: warm_start only when max_iter increases
    gb_parent = SklearnSpec(estimator="gradient_boosting", params={"max_iter": 25})
    gb_more = SklearnSpec(estimator="gradient_boosting", params={"max_iter": 50})
    gb_less = SklearnSpec(estimator="gradient_boosting", params={"max_iter": 15})
    assert continuation_capability(gb_more, gb_parent)[0] == "warm_start"
    assert continuation_capability(gb_less, gb_parent)[0] == "refit"

    # Logistic regression: warm_start with lbfgs/saga/newton-cg, refit on liblinear or change
    lr_parent = SklearnSpec(
        estimator="logistic_regression", params={"solver": "lbfgs", "max_iter": 100}
    )
    lr_cont = SklearnSpec(
        estimator="logistic_regression", params={"solver": "lbfgs", "max_iter": 200}
    )
    lr_lib = SklearnSpec(estimator="logistic_regression", params={"solver": "liblinear"})
    assert continuation_capability(lr_cont, lr_parent)[0] == "warm_start"
    assert continuation_capability(lr_lib, lr_parent)[0] == "refit"

    # Naive Bayes: partial_fit
    nb = SklearnSpec(estimator="naive_bayes")
    assert continuation_capability(nb, nb)[0] == "partial_fit"

    # Decision tree / SVM / KNN: explicit refit fallback
    for est in ("decision_tree", "svm", "knn", "kmeans", "pca"):
        s = SklearnSpec(estimator=est)
        m, r = continuation_capability(s, s)
        assert m == "refit" and est in r
