"""The task layer, the estimator layer, and the fold record between them.

The split matters because a verification task does not fit and predict, and a
classification task does not enrol templates. What they share is the record
they emit, and that record stores per-epoch predictions rather than a fold
accuracy, because the statistics layer resamples subjects on that table.
"""
import numpy as np
import pytest

from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.record import FoldMeta, FoldRecord
from eegbench.tasks.classification import ClassificationTask


def _index(n_subjects: int = 2, per_trial: int = 10) -> EpochIndex:
    subject, session, trial, onset, label = [], [], [], [], []
    for s in range(1, n_subjects + 1):
        for e in (1, 2):
            for t in (1, 2, 3):
                for k in range(per_trial):
                    subject.append(s)
                    session.append(e)
                    trial.append(t)
                    onset.append(float(k))
                    label.append(t - 1)
    return EpochIndex(
        subject_id=np.array(subject),
        session_id=np.array(session),
        trial_id=np.array(trial),
        label=np.array(label),
        onset_sec=np.array(onset),
        label_level=LabelLevel.TRIAL,
        fs=200.0,
        label_names=("negative", "neutral", "positive"),
    )


def test_coverage_skips_the_first_seconds_after_a_clip_boundary() -> None:
    index = _index()
    task = ClassificationTask(coverage={"skip_after_boundary_sec": 4})
    rows = np.arange(index.n_epochs)
    kept = task.scored_rows(index, rows)
    assert set(index.onset_sec[kept].tolist()) == {4.0, 5.0, 6.0, 7.0, 8.0, 9.0}


def test_coverage_applies_to_training_as_well_by_default() -> None:
    """The reference filters the training rows too, not only the scored ones."""
    index = _index()
    task = ClassificationTask(coverage={"skip_after_boundary_sec": 4})
    rows = np.arange(index.n_epochs)
    assert len(task.training_rows(index, rows)) == len(task.scored_rows(index, rows))


def test_coverage_can_be_declared_to_apply_to_scoring_only() -> None:
    index = _index()
    task = ClassificationTask(
        coverage={"skip_after_boundary_sec": 4, "applies_to": ["score"]}
    )
    rows = np.arange(index.n_epochs)
    assert len(task.training_rows(index, rows)) == index.n_epochs
    assert len(task.scored_rows(index, rows)) < index.n_epochs


def test_coverage_fraction_is_recorded_not_left_to_be_worked_out_later() -> None:
    index = _index()
    task = ClassificationTask(coverage={"skip_after_boundary_sec": 4})
    rows = np.arange(index.n_epochs)
    assert task.coverage_fraction(index, rows) == pytest.approx(0.6)


def test_pooled_accuracy_pools_every_scored_epoch_across_folds() -> None:
    index = _index()
    task = ClassificationTask(metric="accuracy", aggregation="pooled")
    records = [
        _record("f1", index, rows=np.arange(0, 30), correct=20),
        _record("f2", index, rows=np.arange(30, 60), correct=10),
    ]
    summary = task.summarise(records)
    assert summary["metric"] == "accuracy"
    assert summary["aggregation"] == "pooled"
    assert summary["value"] == pytest.approx(30 / 60)


def test_per_fold_mean_is_a_different_number_and_says_so() -> None:
    index = _index()
    pooled = ClassificationTask(metric="accuracy", aggregation="pooled")
    per_fold = ClassificationTask(metric="accuracy", aggregation="per_fold_mean")
    records = [
        _record("f1", index, rows=np.arange(0, 40), correct=40),
        _record("f2", index, rows=np.arange(40, 60), correct=0),
    ]
    assert pooled.summarise(records)["value"] == pytest.approx(40 / 60)
    assert per_fold.summarise(records)["value"] == pytest.approx(0.5)


def test_balanced_accuracy_weights_the_classes_not_the_epochs() -> None:
    index = _index()
    task = ClassificationTask(metric="balanced_accuracy", aggregation="pooled")
    rows = np.arange(60)
    y_true = index.label[rows]
    y_pred = y_true.copy()
    wrong = np.flatnonzero(y_true == 0)
    y_pred[wrong] = 1
    record = FoldRecord(
        fold_id="f1",
        train={"n": 0, "subjects": []},
        test={"n": len(rows), "subjects": [1]},
        rows={
            "subject_id": index.subject_id[rows],
            "session_id": index.session_id[rows],
            "trial_id": index.trial_id[rows],
            "onset_sec": index.onset_sec[rows],
            "y_true": y_true,
            "y_pred": y_pred,
            "score": None,
            "scored": np.ones(len(rows), dtype=bool),
        },
        effective_params={},
        fit_seconds=0.0,
        seed=42,
    )
    summary = task.summarise([record])
    assert summary["value"] == pytest.approx(2 / 3)


def test_an_unknown_scored_unit_is_refused_with_the_known_kinds() -> None:
    with pytest.raises(ValueError, match="template"):
        ClassificationTask(scored_unit={"kind": "window"})


def test_random_forest_declares_that_it_moves_with_its_seed() -> None:
    estimator = RandomForestEstimator()
    assert estimator.is_stochastic is True
    assert estimator.needs_inner_split is False


def test_random_forest_effective_params_show_what_actually_ran() -> None:
    estimator = RandomForestEstimator(n_estimators=200, max_features="sqrt")
    x = np.random.default_rng(0).normal(size=(40, 4))
    y = np.array([0, 1] * 20)
    fitted = estimator.fit(x, y, _meta(), seed=42)
    params = fitted.effective_params()
    assert params["n_estimators"] == 200
    assert params["max_features"] == "sqrt"
    assert params["random_state"] == 42
    assert params["id"] == "random_forest"


def test_random_forest_seed_moves_the_fit() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 6))
    y = (x[:, 0] + rng.normal(scale=3.0, size=120) > 0).astype(int)
    estimator = RandomForestEstimator(n_estimators=5)
    a = estimator.fit(x, y, _meta(), seed=1).predict(x)
    b = estimator.fit(x, y, _meta(), seed=2).predict(x)
    assert not np.array_equal(a, b)


def test_fold_record_keeps_per_epoch_predictions_not_a_fold_accuracy() -> None:
    index = _index()
    record = _record("f1", index, rows=np.arange(0, 10), correct=7)
    payload = record.to_json()
    assert len(payload["rows"]["y_true"]) == 10
    assert "accuracy" not in payload
    assert payload["test"]["n"] == 10


def test_fold_record_round_trips_through_json() -> None:
    import json

    index = _index()
    record = _record("f1", index, rows=np.arange(0, 10), correct=7)
    restored = json.loads(json.dumps(record.to_json()))
    assert restored["fold_id"] == "f1"
    assert restored["rows"]["subject_id"][0] == 1


def _meta() -> FoldMeta:
    return FoldMeta(
        fold_id="f1",
        train_rows=np.arange(0),
        test_rows=np.arange(0),
        class_weight=None,
        label_names=("a", "b"),
        n_jobs=1,
        inner_split=None,
    )


def _record(fold_id: str, index: EpochIndex, rows: np.ndarray, correct: int) -> FoldRecord:
    y_true = index.label[rows]
    y_pred = y_true.copy()
    y_pred[correct:] = (y_pred[correct:] + 1) % 3
    return FoldRecord(
        fold_id=fold_id,
        train={"n": 0, "subjects": []},
        test={"n": len(rows), "subjects": np.unique(index.subject_id[rows]).tolist()},
        rows={
            "subject_id": index.subject_id[rows],
            "session_id": index.session_id[rows],
            "trial_id": index.trial_id[rows],
            "onset_sec": index.onset_sec[rows],
            "y_true": y_true,
            "y_pred": y_pred,
            "score": None,
            "scored": np.ones(len(rows), dtype=bool),
        },
        effective_params={},
        fit_seconds=0.0,
        seed=42,
    )
