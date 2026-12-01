"""The added estimators: lda, logistic, svm, gradient_boosting and mahalanobis.

Each predictor must hand sklearn exactly the declared parameters, the model
seed where the model draws random numbers, and the task's class weight, and
refuse what it cannot honor: a class weight LDA has no way to apply, a
random-forest-only weighting, and parameter values sklearn would reject. The
mahalanobis scorer must build the pooled within-subject covariance and the
negative Mahalanobis distance exactly as written in its documentation, checked
here against a straightforward numpy computation, and refuse a fold whose
covariance cannot be inverted. Every component also runs end to end on the
synthetic adapter.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from conftest import synthetic_spec
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.errors import CapabilityError, SpecError
from eegbench.estimators.gradient_boosting import GradientBoostingEstimator
from eegbench.estimators.lda import LdaEstimator
from eegbench.estimators.logistic import LogisticEstimator
from eegbench.estimators.mahalanobis import MahalanobisScorer
from eegbench.estimators.svm import SvmEstimator
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec

NEW_PREDICTORS = ("lda", "logistic", "svm", "gradient_boosting")


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _meta(n_rows: int, class_weight: Any = None) -> FoldMeta:
    return FoldMeta(
        fold_id="f", train_rows=np.arange(n_rows), test_rows=np.arange(0), class_weight=class_weight, n_jobs=1
    )


def _classes(n_rows: int = 90, n_features: int = 5, n_classes: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n_rows) % n_classes
    x = rng.normal(size=(n_rows, n_features)) + 0.8 * y[:, None] * np.linspace(1.0, 0.2, n_features)
    return x, y


def _model_spec(model: dict[str, Any], **sections: Any) -> dict[str, Any]:
    return synthetic_spec(model=model, seeds={"model": [3]}, **sections)


def _verification_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 6, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 3, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject"},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3], "training_subjects": [4, 5, 6]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "mahalanobis"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


# Registration


@pytest.mark.parametrize("estimator_id", NEW_PREDICTORS)
def test_each_new_predictor_is_a_design_reading_predictor_without_an_inner_split(estimator_id: str) -> None:
    estimator = REGISTRY.build("estimator", estimator_id, {})
    assert estimator.id == estimator_id
    assert estimator.family == "predictor"
    assert estimator.input_kind == "design"
    assert estimator.needs_inner_split is False


def test_mahalanobis_is_a_deterministic_scorer_that_learns_from_training_subjects() -> None:
    scorer = REGISTRY.build("estimator", "mahalanobis", {})
    assert scorer.family == "scorer" and scorer.input_kind == "design"
    assert scorer.is_stochastic is False and scorer.needs_inner_split is False
    assert scorer.needs_training_subjects is True


@pytest.mark.parametrize(
    ("estimator_id", "params", "stochastic", "scores"),
    [
        pytest.param("lda", {}, False, True, id="lda"),
        pytest.param("logistic", {}, False, True, id="logistic"),
        pytest.param("svm", {}, False, False, id="svm"),
        pytest.param("svm", {"probability": True}, True, True, id="svm-probability"),
        pytest.param("gradient_boosting", {}, True, True, id="gradient_boosting"),
    ],
)
def test_stochasticity_and_class_scores_are_declared_per_parameter_set(
    estimator_id: str, params: dict[str, Any], stochastic: bool, scores: bool
) -> None:
    estimator = REGISTRY.build("estimator", estimator_id, params)
    assert estimator.is_stochastic is stochastic
    assert estimator.provides_scores is scores


def test_the_resolved_defaults_are_the_documented_ones() -> None:
    assert REGISTRY.resolve_params("estimator", "lda", {}) == {"solver": "svd", "shrinkage": None, "tol": 1e-4}
    assert REGISTRY.resolve_params("estimator", "logistic", {}) == {"C": 1.0, "max_iter": 1000, "tol": 1e-4}
    assert REGISTRY.resolve_params("estimator", "svm", {}) == {
        "kernel": "rbf", "C": 1.0, "gamma": "scale", "degree": 3, "probability": False,
    }
    assert REGISTRY.resolve_params("estimator", "gradient_boosting", {}) == {
        "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "max_depth": None,
        "min_samples_leaf": 20, "l2_regularization": 0.0, "max_bins": 255,
    }
    assert REGISTRY.resolve_params("estimator", "mahalanobis", {}) == {"shrinkage": "ledoit_wolf"}


# lda


def test_lda_gives_sklearns_probabilities_for_the_declared_parameters() -> None:
    x, y = _classes()
    fitted = LdaEstimator(solver="lsqr", shrinkage=0.3, tol=1e-4).fit(x, y, _meta(len(x)), seed=0)
    reference = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3, tol=1e-4).fit(x, y)
    assert np.array_equal(fitted.decision_scores(x), reference.predict_proba(x))
    assert np.array_equal(fitted.predict(x), reference.predict(x))
    assert fitted.classes.tolist() == [0, 1, 2]


def test_lda_probabilities_are_the_softmax_of_the_linear_discriminants() -> None:
    x, y = _classes(n_features=4)
    fitted = LdaEstimator(solver="lsqr").fit(x, y, _meta(len(x)), seed=0)
    classes = np.unique(y)
    priors = np.array([np.mean(y == c) for c in classes])
    means = np.array([x[y == c].mean(axis=0) for c in classes])
    within = sum(p * np.cov(x[y == c].T, bias=True) for p, c in zip(priors, classes))
    precision = np.linalg.inv(within)
    discriminants = x @ precision @ means.T - 0.5 * np.einsum("kj,jl,kl->k", means, precision, means) + np.log(priors)
    expected = np.exp(discriminants - discriminants.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(fitted.decision_scores(x), expected, atol=1e-10)


def test_lda_is_deterministic_across_seeds() -> None:
    x, y = _classes()
    first = LdaEstimator().fit(x, y, _meta(len(x)), seed=1).decision_scores(x)
    second = LdaEstimator().fit(x, y, _meta(len(x)), seed=2).decision_scores(x)
    assert np.array_equal(first, second)


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        pytest.param({"shrinkage": "auto"}, "svd", id="shrinkage-with-svd"),
        pytest.param({"shrinkage": 0.5}, "svd", id="float-shrinkage-with-svd"),
        pytest.param({"solver": "lsqr", "shrinkage": 1.5}, "shrinkage", id="shrinkage-above-one"),
        pytest.param({"solver": "lsqr", "shrinkage": -0.1}, "shrinkage", id="negative-shrinkage"),
        pytest.param({"solver": "eigen", "shrinkage": "oas"}, "shrinkage", id="unknown-shrinkage-word"),
        pytest.param({"solver": "cholesky"}, "solver", id="unknown-solver"),
        pytest.param({"tol": -1.0}, "tol", id="negative-tol"),
    ],
)
def test_lda_parameter_mistakes_are_refused_at_resolve(params: dict[str, Any], fragment: str) -> None:
    with pytest.raises(SpecError, match=fragment):
        resolve_spec(_model_spec({"id": "lda", **params}))


def test_lda_accepts_the_shrinking_solvers() -> None:
    for solver in ("lsqr", "eigen"):
        for shrinkage in ("auto", 0.0, 1):
            resolve_spec(_model_spec({"id": "lda", "solver": solver, "shrinkage": shrinkage}))


@pytest.mark.parametrize(
    "class_weight",
    [
        pytest.param("balanced", id="balanced"),
        pytest.param("balanced_subsample", id="balanced_subsample"),
        pytest.param({0: 1.0, 1: 2.0, 2: 1.0}, id="unequal-mapping"),
    ],
)
def test_lda_refuses_a_non_uniform_class_weight_at_fit(class_weight: Any) -> None:
    x, y = _classes()
    with pytest.raises(CapabilityError, match="class_weight"):
        LdaEstimator().fit(x, y, _meta(len(x), class_weight), seed=0)


def test_lda_accepts_a_class_weight_that_weights_every_class_equally() -> None:
    x, y = _classes()
    equal = LdaEstimator().fit(x, y, _meta(len(x), {0: 2.0, 1: 2.0, 2: 2.0}), seed=0).decision_scores(x)
    unweighted = LdaEstimator().fit(x, y, _meta(len(x)), seed=0).decision_scores(x)
    assert np.array_equal(equal, unweighted)


def test_lda_eigen_on_a_singular_within_class_covariance_is_a_refusal_not_a_crash() -> None:
    x, y = _classes(n_rows=10, n_features=30)
    with pytest.raises(CapabilityError, match="shrinkage"):
        LdaEstimator(solver="eigen").fit(x, y, _meta(len(x)), seed=0)


def test_lda_class_weight_is_refused_in_a_real_run() -> None:
    spec = _model_spec({"id": "lda"}, task={"id": "classification", "class_weight": "balanced"})
    with pytest.raises(CapabilityError, match="lda has no class weight"):
        run(resolve_spec(spec))


# logistic


def test_logistic_gives_sklearns_lbfgs_probabilities_with_the_task_class_weight() -> None:
    x, y = _classes()
    weight = {0: 1.0, 1: 3.0, 2: 0.5}
    fitted = LogisticEstimator(C=0.5, max_iter=500, tol=1e-6).fit(x, y, _meta(len(x), weight), seed=0)
    reference = LogisticRegression(C=0.5, max_iter=500, tol=1e-6, solver="lbfgs", class_weight=weight).fit(x, y)
    assert np.array_equal(fitted.decision_scores(x), reference.predict_proba(x))
    params = fitted.effective_params()
    assert params["id"] == "logistic" and params["solver"] == "lbfgs" and params["penalty"] == "l2"
    assert params["class_weight"] == weight and params["converged"] is True


def test_logistic_solution_is_a_stationary_point_of_the_weighted_l2_objective() -> None:
    x, y = _classes()
    weight = {0: 1.0, 1: 3.0, 2: 0.5}
    c = 0.7
    model = LogisticEstimator(C=c, max_iter=10000, tol=1e-12).fit(x, y, _meta(len(x), weight), seed=0).model
    probabilities = model.predict_proba(x)
    onehot = np.eye(3)[y]
    row_weight = np.array([weight[int(label)] for label in y])
    residual = (probabilities - onehot) * row_weight[:, None]
    gradient = x.T @ residual + model.coef_.T / c
    assert np.max(np.abs(gradient)) < 1e-5
    assert np.max(np.abs(residual.sum(axis=0))) < 1e-5


def test_logistic_records_and_reemits_a_convergence_warning() -> None:
    x, y = _classes()
    with pytest.warns(ConvergenceWarning):
        fitted = LogisticEstimator(max_iter=1).fit(x, y, _meta(len(x)), seed=0)
    params = fitted.effective_params()
    assert params["converged"] is False
    assert params["n_iter"] == 1
    assert len(params["convergence_warnings"]) == 1 and "iteration" in params["convergence_warnings"][0]


def test_logistic_without_a_warning_records_an_empty_list() -> None:
    x, y = _classes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        params = LogisticEstimator().fit(x, y, _meta(len(x)), seed=0).effective_params()
    assert params["convergence_warnings"] == [] and params["converged"] is True


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        pytest.param({"C": 0.0}, "C", id="zero-C"),
        pytest.param({"max_iter": -1}, "max_iter", id="negative-max_iter"),
        pytest.param({"tol": -1e-3}, "tol", id="negative-tol"),
    ],
)
def test_logistic_parameter_mistakes_are_refused_at_resolve(params: dict[str, Any], fragment: str) -> None:
    with pytest.raises(SpecError, match=fragment):
        resolve_spec(_model_spec({"id": "logistic", **params}))


# svm


def test_svm_without_probability_scores_with_the_decision_function() -> None:
    x, y = _classes(n_classes=2)
    fitted = SvmEstimator(kernel="rbf", C=2.0, gamma="scale").fit(x, y, _meta(len(x), "balanced"), seed=5)
    reference = SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced").fit(x, y)
    decision = reference.decision_function(x)
    assert np.array_equal(fitted.decision_scores(x), np.column_stack([-decision, decision]))
    assert np.array_equal(fitted.predict(x), reference.predict(x))
    params = fitted.effective_params()
    assert params["probability"] is False and params["random_state"] is None and params["class_weight"] == "balanced"


def test_svm_multiclass_decision_scores_are_one_versus_rest_columns() -> None:
    x, y = _classes()
    fitted = SvmEstimator(kernel="linear").fit(x, y, _meta(len(x)), seed=0)
    reference = SVC(kernel="linear").fit(x, y)
    assert fitted.decision_scores(x).shape == (len(x), 3)
    assert np.array_equal(fitted.decision_scores(x), reference.decision_function(x))


def test_svm_rbf_decision_is_the_kernel_expansion_with_the_scale_gamma() -> None:
    x, y = _classes(n_classes=2)
    model = SvmEstimator().fit(x, y, _meta(len(x)), seed=0).model
    gamma = 1.0 / (x.shape[1] * x.var())
    kernel = np.exp(-gamma * ((x[:, None, :] - model.support_vectors_[None, :, :]) ** 2).sum(axis=2))
    expected = kernel @ model.dual_coef_[0] + model.intercept_[0]
    assert np.allclose(model.decision_function(x), expected, atol=1e-10)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_svm_with_probability_is_seeded_by_the_model_seed() -> None:
    x, y = _classes(n_classes=2)
    estimator = SvmEstimator(probability=True)
    fitted = estimator.fit(x, y, _meta(len(x)), seed=11)
    reference = SVC(probability=True, random_state=11).fit(x, y)
    assert np.array_equal(fitted.decision_scores(x), reference.predict_proba(x))
    assert np.array_equal(fitted.decision_scores(x), estimator.fit(x, y, _meta(len(x)), seed=11).decision_scores(x))
    assert not np.array_equal(fitted.decision_scores(x), estimator.fit(x, y, _meta(len(x)), seed=12).decision_scores(x))
    params = fitted.effective_params()
    assert params["probability"] is True and params["random_state"] == 11


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        pytest.param({"gamma": 0.0}, "gamma", id="zero-gamma"),
        pytest.param({"gamma": -1.0}, "gamma", id="negative-gamma"),
        pytest.param({"gamma": "large"}, "gamma", id="unknown-gamma-word"),
        pytest.param({"kernel": "precomputed"}, "kernel", id="unoffered-kernel"),
        pytest.param({"C": -1.0}, "C", id="negative-C"),
        pytest.param({"degree": -1}, "degree", id="negative-degree"),
    ],
)
def test_svm_parameter_mistakes_are_refused_at_resolve(params: dict[str, Any], fragment: str) -> None:
    with pytest.raises(SpecError, match=fragment):
        resolve_spec(_model_spec({"id": "svm", **params}))


def test_svm_probability_vote_needs_probability_true_before_loading(no_loading: None) -> None:
    unit = {"kind": "trial_mean", "vote": "probability"}
    spec = resolve_spec(_model_spec({"id": "svm"}, task={"id": "classification", "scored_unit": unit}))
    with pytest.raises(CapabilityError, match="does not declare provides_scores"):
        plan(spec)
    probabilistic = _model_spec({"id": "svm", "probability": True}, task={"id": "classification", "scored_unit": unit})
    plan(resolve_spec(probabilistic))


# gradient_boosting


def test_gradient_boosting_gives_sklearns_probabilities_without_early_stopping() -> None:
    x, y = _classes()
    params = {"learning_rate": 0.2, "max_iter": 15, "max_leaf_nodes": 7, "max_depth": 3, "min_samples_leaf": 5,
              "l2_regularization": 0.5, "max_bins": 32}
    fitted = GradientBoostingEstimator(**params).fit(x, y, _meta(len(x), "balanced"), seed=4)
    # The estimator runs on execution.n_jobs OpenMP threads (1 in _meta), so the reference does too.
    with threadpool_limits(limits=1, user_api="openmp"):
        reference = HistGradientBoostingClassifier(
            early_stopping=False, random_state=4, class_weight="balanced", **params
        ).fit(x, y)
        expected = reference.predict_proba(x)
    assert np.array_equal(fitted.decision_scores(x), expected)
    recorded = fitted.effective_params()
    assert recorded["early_stopping"] is False and recorded["random_state"] == 4
    assert recorded["n_iter"] == 15 and recorded["id"] == "gradient_boosting"


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        pytest.param({"learning_rate": 0.0}, "learning_rate", id="zero-learning-rate"),
        pytest.param({"max_iter": 0}, "max_iter", id="zero-max_iter"),
        pytest.param({"max_leaf_nodes": 1}, "max_leaf_nodes", id="one-leaf"),
        pytest.param({"max_depth": 0}, "max_depth", id="zero-depth"),
        pytest.param({"min_samples_leaf": 0}, "min_samples_leaf", id="zero-leaf-size"),
        pytest.param({"l2_regularization": -1.0}, "l2_regularization", id="negative-l2"),
        pytest.param({"max_bins": 256}, "max_bins", id="too-many-bins"),
    ],
)
def test_gradient_boosting_parameter_mistakes_are_refused_at_resolve(params: dict[str, Any], fragment: str) -> None:
    with pytest.raises(SpecError, match=fragment):
        resolve_spec(_model_spec({"id": "gradient_boosting", **params}))


# class weight handed on by the task


@pytest.mark.parametrize(
    "estimator",
    [
        pytest.param(LogisticEstimator(), id="logistic"),
        pytest.param(SvmEstimator(), id="svm"),
        pytest.param(GradientBoostingEstimator(max_iter=5), id="gradient_boosting"),
    ],
)
def test_the_random_forest_only_weighting_is_refused_by_the_other_predictors(estimator: Any) -> None:
    x, y = _classes()
    with pytest.raises(CapabilityError, match="balanced_subsample"):
        estimator.fit(x, y, _meta(len(x), "balanced_subsample"), seed=0)


def test_each_predictor_declares_the_task_class_weights_it_takes() -> None:
    expected = {
        "random_forest": "any", "logistic": "no_subsample", "svm": "no_subsample",
        "gradient_boosting": "no_subsample", "lda": "uniform_only",
    }
    for estimator_id, support in expected.items():
        assert REGISTRY.build("estimator", estimator_id, {}).class_weight_support == support


UNEQUAL = {"class0": 1.0, "class1": 2.0, "class2": 1.0}
EQUAL = {"class0": 2.0, "class1": 2.0, "class2": 2.0}


@pytest.mark.parametrize(
    ("model", "class_weight", "fragment"),
    [
        pytest.param({"id": "lda"}, "balanced", "lda has no class weight", id="lda-balanced"),
        pytest.param({"id": "lda"}, "balanced_subsample", "lda has no class weight", id="lda-subsample"),
        pytest.param({"id": "lda"}, UNEQUAL, "lda has no class weight", id="lda-unequal-mapping"),
        pytest.param({"id": "logistic"}, "balanced_subsample", "logistic takes class_weight", id="logistic"),
        pytest.param({"id": "svm"}, "balanced_subsample", "svm takes class_weight", id="svm"),
        pytest.param(
            {"id": "gradient_boosting"}, "balanced_subsample", "gradient_boosting takes class_weight", id="boosting"
        ),
    ],
)
def test_a_class_weight_the_estimator_cannot_take_is_refused_before_loading(
    model: dict[str, Any], class_weight: Any, fragment: str, no_loading: None
) -> None:
    spec = resolve_spec(_model_spec(model, task={"id": "classification", "class_weight": class_weight}))
    with pytest.raises(CapabilityError, match=fragment):
        plan(spec)


@pytest.mark.parametrize(
    ("model", "class_weight"),
    [
        pytest.param({"id": "lda"}, None, id="lda-none"),
        pytest.param({"id": "lda"}, EQUAL, id="lda-equal-mapping"),
        pytest.param({"id": "logistic"}, "balanced", id="logistic-balanced"),
        pytest.param({"id": "svm"}, UNEQUAL, id="svm-mapping"),
        pytest.param({"id": "gradient_boosting"}, "balanced", id="boosting-balanced"),
        pytest.param({"id": "random_forest", "n_estimators": 5}, "balanced_subsample", id="forest-subsample"),
    ],
)
def test_a_class_weight_the_estimator_takes_plans(model: dict[str, Any], class_weight: Any, no_loading: None) -> None:
    spec = resolve_spec(_model_spec(model, task={"id": "classification", "class_weight": class_weight}))
    assert plan(spec).estimator.id == model["id"]


def test_an_undeclared_class_weight_support_is_refused_and_a_missing_one_takes_any() -> None:
    task = REGISTRY.build("task", "classification", {"class_weight": "balanced_subsample"})
    capabilities = SyntheticAdapter().capabilities(None)
    protocol = REGISTRY.build("protocol", "within_subject_cross_session", {})

    class Declares:
        id = "declares"
        family = "predictor"
        class_weight_support = "sometimes"

    class Silent:
        id = "silent"
        family = "predictor"

    assert any("class_weight_support" in p for p in task.check_capabilities(capabilities, protocol, Declares()))
    assert not any("class_weight" in p for p in task.check_capabilities(capabilities, protocol, Silent()))


# mahalanobis


def _subjects_design(
    n_subjects: int = 4, per_subject: int = 15, n_features: int = 5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    subjects = np.repeat(np.arange(1, n_subjects + 1), per_subject)
    mixing = rng.normal(size=(n_features, n_features))
    offsets = 3.0 * rng.normal(size=(n_subjects, n_features))
    x = rng.normal(size=(len(subjects), n_features)) @ mixing + offsets[subjects - 1]
    return x, subjects


def _pooled_within_subject_covariance(x: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    total = np.zeros((x.shape[1], x.shape[1]))
    for row, subject in zip(x, subjects):
        deviation = row - x[subjects == subject].mean(axis=0)
        total += np.outer(deviation, deviation)
    return total / len(x)


def _negative_distances(probes: np.ndarray, templates: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    precision = np.linalg.inv(covariance)
    out = np.empty((len(probes), len(templates)))
    for i, probe in enumerate(probes):
        for j, template in enumerate(templates):
            difference = probe - template
            out[i, j] = -np.sqrt(difference @ precision @ difference)
    return out


def test_mahalanobis_with_a_fixed_shrinkage_matches_the_numpy_formula() -> None:
    x, subjects = _subjects_design()
    shrinkage = 0.25
    fitted = MahalanobisScorer(shrinkage=shrinkage).fit(x, subjects, _meta(len(x)), seed=0)
    pooled = _pooled_within_subject_covariance(x, subjects)
    p = x.shape[1]
    covariance = (1 - shrinkage) * pooled + shrinkage * (np.trace(pooled) / p) * np.eye(p)
    rng = np.random.default_rng(1)
    enrollment = [rng.normal(size=(6, p)) for _ in range(3)]
    templates = np.vstack([fitted.enrol(rows) for rows in enrollment])
    assert np.allclose(templates, np.vstack([rows.mean(axis=0) for rows in enrollment]))
    probes = rng.normal(size=(7, p))
    scores = fitted.score(templates, probes)
    assert scores.shape == (7, 3)
    assert np.allclose(scores, _negative_distances(probes, templates, covariance), rtol=1e-10, atol=1e-10)


def test_mahalanobis_with_interleaved_subject_rows_matches_the_numpy_formula() -> None:
    x, subjects = _subjects_design()
    order = np.random.default_rng(5).permutation(len(x))
    assert np.any(np.diff(subjects[order]) < 0), "the rows must interleave the subjects"
    shrinkage = 0.25
    fitted = MahalanobisScorer(shrinkage=shrinkage).fit(x[order], subjects[order], _meta(len(x)), seed=0)
    pooled = _pooled_within_subject_covariance(x[order], subjects[order])
    p = x.shape[1]
    covariance = (1 - shrinkage) * pooled + shrinkage * (np.trace(pooled) / p) * np.eye(p)
    probes = np.random.default_rng(6).normal(size=(5, p))
    templates = np.vstack([fitted.enrol(x[subjects == s]) for s in (1, 2, 3)])
    scores = fitted.score(templates, probes)
    assert np.allclose(scores, _negative_distances(probes, templates, covariance), rtol=1e-10, atol=1e-10)
    contiguous = MahalanobisScorer(shrinkage=shrinkage).fit(x, subjects, _meta(len(x)), seed=0)
    assert np.allclose(scores, contiguous.score(templates, probes), rtol=1e-12, atol=1e-12)


def test_a_covariance_singular_at_full_shrinkage_is_blamed_on_zero_variance_not_on_the_shrinkage() -> None:
    x = np.ones((5, 3))
    with pytest.raises(CapabilityError, match="zero variance") as refused:
        MahalanobisScorer(shrinkage=1.0).fit(x, np.array([1, 1, 2, 2, 2]), _meta(len(x)), seed=0)
    assert "shrinkage above 0" not in str(refused.value)
    with pytest.raises(CapabilityError, match="shrinkage above 0"):
        MahalanobisScorer(shrinkage=0.0).fit(
            np.random.default_rng(0).normal(size=(4, 6)), np.array([1, 1, 2, 2]), _meta(4), seed=0
        )


def test_mahalanobis_ledoit_wolf_uses_sklearns_coefficient_on_the_centred_rows() -> None:
    x, subjects = _subjects_design(n_subjects=3, per_subject=6, n_features=8)
    fitted = MahalanobisScorer().fit(x, subjects, _meta(len(x)), seed=0)
    centered = x - np.array([x[subjects == s].mean(axis=0) for s in subjects])
    coefficient = LedoitWolf(assume_centered=True).fit(centered).shrinkage_
    assert 0.0 < coefficient < 1.0
    recorded = fitted.effective_params()
    assert recorded["shrinkage"] == "ledoit_wolf" and recorded["shrinkage_fitted"] == pytest.approx(coefficient)
    assert recorded["n_training_rows"] == 18 and recorded["n_training_subjects"] == 3
    fixed = MahalanobisScorer(shrinkage=float(coefficient)).fit(x, subjects, _meta(len(x)), seed=0)
    probes = np.random.default_rng(2).normal(size=(4, 8))
    templates = fitted.enrol(probes[:2])
    assert np.allclose(fitted.score(templates, probes), fixed.score(templates, probes), rtol=1e-10, atol=1e-10)


def test_mahalanobis_scores_higher_for_the_closer_template() -> None:
    x, subjects = _subjects_design()
    fitted = MahalanobisScorer(shrinkage=0.1).fit(x, subjects, _meta(len(x)), seed=0)
    template = fitted.enrol(x[:3])
    scores = fitted.score(np.vstack([template, template + 5.0]), template)
    assert scores[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert scores[0, 0] > scores[0, 1]


@pytest.mark.parametrize(
    ("x", "subjects", "shrinkage", "fragment"),
    [
        pytest.param(np.ones((1, 3)), np.array([1]), "ledoit_wolf", "at least two", id="one-row"),
        pytest.param(np.empty((0, 3)), np.array([], dtype=int), 0.5, "at least two", id="no-rows"),
        pytest.param(
            np.random.default_rng(0).normal(size=(4, 6)), np.array([1, 1, 2, 2]), 0.0, "singular",
            id="fewer-rows-than-columns",
        ),
        pytest.param(np.arange(6.0).reshape(3, 2), np.array([1, 2, 3]), 0.5, "singular", id="one-row-per-subject"),
    ],
)
def test_mahalanobis_refuses_a_covariance_it_cannot_invert(
    x: np.ndarray, subjects: np.ndarray, shrinkage: Any, fragment: str
) -> None:
    with pytest.raises(CapabilityError, match=fragment):
        MahalanobisScorer(shrinkage=shrinkage).fit(x, subjects, _meta(len(x)), seed=0)


@pytest.mark.parametrize(
    "shrinkage",
    [pytest.param(-0.1, id="negative"), pytest.param(1.5, id="above-one"), pytest.param("oas", id="unknown-word")],
)
def test_mahalanobis_shrinkage_mistakes_are_refused_at_resolve(shrinkage: Any) -> None:
    with pytest.raises(SpecError, match="shrinkage"):
        resolve_spec(_verification_spec(model={"id": "mahalanobis", "shrinkage": shrinkage}))


def test_mahalanobis_on_a_gallery_without_training_subjects_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_verification_spec(protocol={"id": "verification_gallery", "gallery_subjects": [1, 2, 3]}))
    with pytest.raises(CapabilityError, match="learns from training subjects"):
        plan(spec)


# End to end


@pytest.mark.parametrize(
    "model",
    [
        pytest.param({"id": "lda"}, id="lda"),
        pytest.param({"id": "lda", "solver": "lsqr", "shrinkage": "auto"}, id="lda-shrinkage"),
        pytest.param({"id": "logistic"}, id="logistic"),
        pytest.param({"id": "svm"}, id="svm"),
        pytest.param({"id": "gradient_boosting", "max_iter": 10}, id="gradient_boosting"),
    ],
)
def test_each_new_predictor_runs_end_to_end_on_the_synthetic_adapter(model: dict[str, Any]) -> None:
    record = run(resolve_spec(_model_spec(model, task={"id": "classification", "class_weight": None})))
    assert 0.0 <= record.summary["value"] <= 1.0
    assert record.folds and all(fold.effective_params["id"] == model["id"] for fold in record.folds)


def test_mahalanobis_runs_a_verification_end_to_end() -> None:
    record = run(resolve_spec(_verification_spec()))
    assert record.summary["metric"] == "eer"
    assert 0.0 <= record.summary["value"] <= 1.0
    params = record.folds[0].effective_params
    assert params["id"] == "mahalanobis" and params["n_training_subjects"] == 3
