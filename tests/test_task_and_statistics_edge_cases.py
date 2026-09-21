"""Edge cases the fourth audit round found in tasks, estimators and statistics.

Each test pins one confirmed finding: a verification headline that pooled
every run's pairs, a z baseline that accepted a negative eps and let NaN into
the design matrix, a coverage rule whose run and plan disagreed on a hop that
is not a whole number of seconds, scorer and predictor outputs that were not
checked, class weight names that went unchecked when a dataset does not list
its labels, a monotonic constraint checked against the wrong width, a fold id
that was joined into a string and split again, and a chance level that did not
follow the balanced accuracy's class definition.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.record import FoldMeta
from eegbench.registry import Registry
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.statistics import UnitTable
from eegbench.tasks.classification import PER_FOLD_MEAN_NOTE, ClassificationTask, _aligned_scores

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _verification_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject", "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4], "training_subjects": [5]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


# Verification


def test_the_verification_headline_is_the_mean_of_the_per_run_eers() -> None:
    spec = _verification_spec(
        controls={"clip_order_permutation": {"enabled": True, "calibration_trial": 1}},
        seeds={"model": [0], "control": [1, 2, 3]},
        baseline={"id": "causal_running_mean", "reset": "per_session"},
    )
    summary = run(resolve_spec(spec)).summary
    assert summary["n_runs"] == 3
    assert len(set(summary["per_run"].values())) > 1
    assert summary["value"] == pytest.approx(np.mean(list(summary["per_run"].values())))
    assert summary["per_seed"]["0"] == pytest.approx(summary["value"])
    assert "mean of the per-run EERs" in summary["aggregation_note"]


class _Fitted:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def enrol(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float).reshape(len(x), -1).mean(axis=0, keepdims=True)

    def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        scores = np.asarray(probes, dtype=float).reshape(len(probes), -1) @ np.asarray(templates, dtype=float).T
        if self.mode == "transposed":
            return scores.T
        return np.full(scores.shape, np.nan)

    def effective_params(self) -> dict[str, Any]:
        return {"id": "scripted_scorer", "mode": self.mode}


class ScriptedScorer:
    """A scorer whose score matrix is wrong in a chosen way."""

    id = "scripted_scorer"
    family = "scorer"
    input_kind = "design"
    is_stochastic = False
    needs_inner_split = False

    def __init__(self, mode: str = "transposed") -> None:
        self.mode = mode

    def fit(self, x: np.ndarray, subject_ids: np.ndarray, meta: FoldMeta, seed: int) -> _Fitted:
        return _Fitted(self.mode)


@pytest.mark.parametrize("mode, match", [("transposed", "expected \\(probes, templates\\)"), ("nan", "not all finite")])
def test_a_scorer_whose_score_matrix_the_task_cannot_use_is_refused(local_registry: Registry, mode: str, match: str) -> None:
    local_registry.register(
        "estimator", "scripted_scorer", ScriptedScorer, defaults={"mode": "transposed"},
        choices={"mode": ("transposed", "nan")},
    )
    spec = resolve_spec(_verification_spec(model={"id": "scripted_scorer", "mode": mode}), registry=local_registry)
    with pytest.raises(CapabilityError, match=match):
        run(spec, registry=local_registry)


# Representation


@pytest.mark.parametrize("baseline", [{"id": "causal_running_z", "eps": -1e-12}, {"id": "whole_session_z", "eps": -1e-12}])
def test_a_z_baseline_with_a_negative_eps_is_refused_at_resolve(baseline: dict[str, Any]) -> None:
    with pytest.raises(SpecError, match="eps must not be negative"):
        resolve_spec(_small(baseline=baseline))


class NanBaseline:
    """A baseline that writes one NaN into the features."""

    id = "nan_baseline"
    causal = True
    fold_safe = True
    state_scope = "none"

    def apply(self, features: Any, layout: Any) -> Any:
        values = np.array(features.x, dtype=float)
        values[0, 0, 0] = np.nan
        return features.with_values(values)


def test_a_design_matrix_with_non_finite_values_is_refused(local_registry: Registry) -> None:
    local_registry.register("baseline", "nan_baseline", NanBaseline, causal=True, fold_safe=True)
    spec = resolve_spec(_small(baseline={"id": "nan_baseline"}), registry=local_registry)
    with pytest.raises(CapabilityError, match="holds non-finite values"):
        run(spec, registry=local_registry)


def test_coverage_counts_epochs_the_way_the_plan_does_when_the_hop_is_not_whole_seconds() -> None:
    spec = _small(
        dataset={"epoch_sec": 0.3, "epochs_per_trial": 5},
        features={"id": "de_stft", "win_sec": 0.3, "hop_sec": 0.3},
        assembly={"id": "flatten"},
        task={"id": "classification", "scored_unit": {"kind": "template", "k": 2},
              "coverage": {"skip_after_boundary_sec": 0.9, "applies_to": ["score"]}},
    )
    record = run(resolve_spec(spec))
    assert record.derived["coverage_fraction"] == pytest.approx(0.4)
    assert record.summary["value"] is not None


# Predictor outputs and class weights


def test_score_columns_for_classes_declared_twice_are_refused() -> None:
    with pytest.raises(CapabilityError, match="more than once"):
        _aligned_scores(np.full((2, 3), 1 / 3), np.array([0, 0, 2]), 3, 2, "scripted")


def test_score_columns_for_classes_that_are_not_whole_codes_are_refused() -> None:
    with pytest.raises(CapabilityError, match="not whole label codes"):
        _aligned_scores(np.full((2, 3), 1 / 3), np.array([0.5, 1.5, 2.5]), 3, 2, "scripted")


def test_class_weight_names_are_checked_when_the_dataset_does_not_list_its_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    declared = SyntheticAdapter.capabilities
    monkeypatch.setattr(SyntheticAdapter, "capabilities", lambda self, root=None: replace(declared(self, root), label_names=()))
    spec = resolve_spec(_small(task={"id": "classification", "class_weight": {"klass0": 1.0, "class1": 1.0, "class2": 1.0}}))
    with pytest.raises(CapabilityError, match="class_weight must name every task label"):
        run(spec)


def test_a_monotonic_constraint_is_refused_when_a_preprocessing_step_changes_the_width() -> None:
    constraints = {"monotonic_cst": [0] * 72}
    binary = {"n_classes": 2}
    accepted = resolve_spec(_small(dataset=binary, model={**SMALL_MODEL, **constraints}))
    assert plan(accepted).expected_width == 72
    reduced = resolve_spec(
        _small(dataset=binary, model={**SMALL_MODEL, **constraints}, preprocessing=[{"id": "pca", "n_components": 3}])
    )
    with pytest.raises(CapabilityError, match="monotonic_cst"):
        plan(reduced)


# Unit tables and chance


def test_a_fold_id_containing_a_separator_keeps_each_fold_with_its_own_subject() -> None:
    record = run(resolve_spec(_small()))
    renamed = [replace(fold, fold_id=f"part|{position}") for position, fold in enumerate(record.folds)]
    task = ClassificationTask()
    task.adopt_record_context(record.derived)
    table = task.unit_table(renamed)
    assert np.array_equal(table.subjects[table.fold_subject[table.fold]], table.subject)


def test_the_per_fold_mean_note_says_what_it_averages() -> None:
    assert "(fold, test subject) cells" in PER_FOLD_MEAN_NOTE


def test_chance_for_balanced_accuracy_over_present_classes_follows_the_classes_present() -> None:
    table = UnitTable(
        run=np.zeros(4, dtype=np.int64), fold=np.array([0, 0, 1, 1]), subject=np.array([1, 1, 2, 2]),
        group=np.array([0, 1, 2, 3]), cell=np.array([0, 0, 1, 1]), y_true=np.array([0, 1, 0, 1]),
        y_pred=np.array([0, 1, 0, 0]), n_classes=3, subjects=np.array([1, 2]), fold_subject=np.array([0, 1]),
        extras={"run_labels": ["model=0"], "n_runs": 1, "n_folds": 2},
    )
    balanced = ClassificationTask(metric="balanced_accuracy")
    balanced.label_level = LabelLevel.TRIAL
    plain = ClassificationTask(metric="accuracy")
    assert balanced.chance_level(table) == pytest.approx(0.5)
    assert plain.chance_level(table) == pytest.approx(1 / 3)
