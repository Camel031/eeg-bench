"""The statistics layer and the task layer, pinned per label level.

What this file pins down:

- a permutation group is what the label is constant within: a trial for a
  trial-level label scored by template or trial mean; an epoch-level label
  has no exchangeable group (neighbouring epochs are correlated), so a cell
  null on it is refused at plan; a unit table whose group carries two labels
  is a defect and permutation_null raises a plain ValueError rather than a
  refusal;
- subject_flip runs on a binary label space and is refused at plan otherwise;
- declared statistics over an undefined headline value are recorded as not
  computed and surface as a warning;
- with several model and control seeds the summary keeps one confusion matrix
  per run, means per control seed, and a seed spread over model seeds;
- per_fold_mean and balanced_accuracy summaries carry their notes;
- unit keys are stable across reruns and move with the scored units;
- paired_bootstrap, FoldRecord.scored_mask, verification probe keys, and
  adopt_record_context rebuilding a saved record's unit table.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, EegBenchRefusal, SpecError
from eegbench.record import FoldRecord, ResultRecord
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.statistics import UnitTable, paired_bootstrap, permutation_null
from eegbench.tasks.classification import ClassificationTask
from eegbench.tasks.verification import VerificationTask

SMALL: dict[str, Any] = {"n_subjects": 3, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 8, "n_channels": 4}
MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}
NULL_N = 50


def _epoch_level_spec(effect_size: float, statistics: dict[str, Any] | None = None) -> dict[str, Any]:
    return synthetic_spec(
        dataset={**SMALL, "label_level": "epoch", "effect_size": effect_size},
        model=MODEL,
        protocol={"id": "within_subject_cross_session"},
        statistics=statistics or {},
    )


def _trial_level_null_spec(effect_size: float) -> dict[str, Any]:
    return synthetic_spec(
        dataset={**SMALL, "effect_size": effect_size},
        model=MODEL,
        protocol={"id": "within_subject_cross_session"},
        task={"id": "classification", "scored_unit": "trial_mean"},
        statistics={"label_permutation_null": {"n": NULL_N, "seed": 1, "unit": "cell"}},
    )


def _classification_table(record: ResultRecord) -> tuple[ClassificationTask, UnitTable]:
    params = {key: value for key, value in record.spec["task"].items() if key != "id"}
    task = ClassificationTask(**params)
    task.adopt_record_context(record.derived)
    return task, task.unit_table(record.folds)


def _key_parts(key: str) -> tuple[str, str, str, str]:
    """subject, session, trial, position from a classification unit key."""
    _, subject, session, trial, position = key.rsplit("|", 4)
    return subject, session, trial, position


def _verification_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject",
                    "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4], "training_subjects": [5]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


def _hand_table(subjects: list[int]) -> UnitTable:
    return UnitTable(
        run=np.zeros(4, dtype=np.int64),
        fold=np.array([0, 0, 1, 1]),
        subject=np.array([subjects[0], subjects[0], subjects[1], subjects[1]]),
        group=np.array([0, 1, 2, 3]),
        cell=np.array([0, 0, 1, 1]),
        y_true=np.array([0, 1, 0, 1]),
        y_pred=np.array([0, 1, 0, 0]),
        n_classes=2,
        subjects=np.array(subjects),
        fold_subject=np.array([0, 1]),
        extras={"run_labels": ["model=0"], "n_runs": 1, "n_folds": 2},
    )


@pytest.fixture(scope="module")
def epoch_record() -> ResultRecord:
    return run(resolve_spec(_epoch_level_spec(effect_size=0.0)))


@pytest.fixture(scope="module")
def strong_trial_null_record() -> ResultRecord:
    return run(resolve_spec(_trial_level_null_spec(effect_size=0.8)))


@pytest.fixture(scope="module")
def flat_trial_null_record() -> ResultRecord:
    return run(resolve_spec(_trial_level_null_spec(effect_size=0.0)))


@pytest.fixture(scope="module")
def multi_seed_record() -> ResultRecord:
    spec = synthetic_spec(
        dataset=SMALL,
        model=MODEL,
        controls={"clip_order_permutation": {"enabled": True}},
        seeds={"model": [1, 2], "control": [1, 2]},
    )
    return run(resolve_spec(spec))


@pytest.fixture(scope="module")
def verification_record() -> ResultRecord:
    return run(resolve_spec(_verification_spec()))


# Epoch-level labels


def test_an_epoch_level_cell_permutation_null_is_refused_at_plan() -> None:
    spec = _epoch_level_spec(0.0, {"label_permutation_null": {"n": NULL_N, "seed": 1, "unit": "cell"}})
    with pytest.raises(CapabilityError, match="not exchangeable"):
        plan(resolve_spec(spec))


def test_an_epoch_level_run_records_its_label_level(epoch_record: ResultRecord) -> None:
    assert epoch_record.derived["label_level"] == "epoch"


def test_every_permutation_group_of_an_epoch_level_table_carries_one_label(epoch_record: ResultRecord) -> None:
    _, table = _classification_table(epoch_record)
    labels_per_group = [len(np.unique(table.y_true[table.group == g])) for g in np.unique(table.group)]
    assert set(labels_per_group) == {1}


def test_group_labels_rebuilt_without_permuting_equal_y_true_at_epoch_level(epoch_record: ResultRecord) -> None:
    _, table = _classification_table(epoch_record)
    groups, first = np.unique(table.group, return_index=True)
    rebuilt = table.y_true[first][np.searchsorted(groups, table.group)]
    assert np.array_equal(rebuilt, table.y_true)


def test_the_p_value_is_not_below_its_stated_floor(strong_trial_null_record: ResultRecord) -> None:
    null = strong_trial_null_record.statistics["label_permutation_null"]
    assert null["p_floor"] == pytest.approx(1 / (NULL_N + 1))
    assert null["p_value"] >= null["p_floor"]


def test_without_signal_the_p_value_stays_above_its_floor(flat_trial_null_record: ResultRecord) -> None:
    null = flat_trial_null_record.statistics["label_permutation_null"]
    assert null["p_value"] > null["p_floor"]


# A defective unit table


def test_permutation_null_raises_a_plain_value_error_for_a_group_with_two_labels() -> None:
    table = UnitTable(
        run=np.zeros(4, dtype=np.int64),
        fold=np.zeros(4, dtype=np.int64),
        subject=np.array([1, 1, 2, 2]),
        group=np.array([0, 0, 1, 1]),
        cell=np.array([0, 0, 1, 1]),
        y_true=np.array([0, 1, 0, 0]),
        y_pred=np.array([0, 1, 0, 1]),
        n_classes=2,
        subjects=np.array([1, 2]),
        fold_subject=np.array([0]),
        extras={"run_labels": ["model=0"], "n_runs": 1, "n_folds": 1},
    )
    with pytest.raises(ValueError, match="more than one label") as caught:
        permutation_null(table, ClassificationTask(), 0.5, n=5, seed=0, unit="cell")
    assert not isinstance(caught.value, EegBenchRefusal)


# Trial-level labels scored by template or trial mean


@pytest.mark.parametrize("scored_unit", [{"kind": "template", "k": 3}, "trial_mean"])
def test_units_of_a_trial_level_label_are_grouped_by_trial(scored_unit: str | dict[str, Any]) -> None:
    spec = synthetic_spec(dataset=SMALL, model=MODEL, task={"id": "classification", "scored_unit": scored_unit})
    _, table = _classification_table(run(resolve_spec(spec)))
    trials = np.array(["|".join(_key_parts(key)[:3]) for key in table.extras["unit_keys"]])
    for group in np.unique(table.group):
        assert len(np.unique(trials[table.group == group])) == 1
    assert len(np.unique(table.group)) == len(np.unique(trials))


@pytest.mark.parametrize("scored_unit", [{"kind": "template", "k": 3}, "trial_mean"])
def test_a_trial_level_permutation_null_runs_with_template_or_trial_mean_units(
    scored_unit: str | dict[str, Any],
) -> None:
    spec = synthetic_spec(
        dataset=SMALL,
        model=MODEL,
        task={"id": "classification", "scored_unit": scored_unit},
        statistics={"label_permutation_null": {"n": 20, "seed": 1, "unit": "cell"}},
    )
    null = run(resolve_spec(spec)).statistics["label_permutation_null"]
    assert null["p_value"] >= null["p_floor"]


# subject_flip


def test_subject_flip_runs_on_a_binary_label_space() -> None:
    spec = synthetic_spec(
        dataset=SMALL,
        model=MODEL,
        task={"id": "classification", "label_space": {"zero": ["class0"], "other": ["class1", "class2"]}},
        statistics={"label_permutation_null": {"n": 20, "seed": 3, "unit": "subject_flip"}},
    )
    null = run(resolve_spec(spec)).statistics["label_permutation_null"]
    assert null["unit"] == "subject_flip"
    assert null["p_value"] >= null["p_floor"]


def test_subject_flip_on_three_classes_is_refused_at_plan() -> None:
    spec = synthetic_spec(
        dataset=SMALL, model=MODEL, statistics={"label_permutation_null": {"n": 10, "unit": "subject_flip"}}
    )
    with pytest.raises(CapabilityError, match="two classes"):
        plan(resolve_spec(spec))


# Statistics over an undefined headline value


def _unscored_record(monkeypatch: pytest.MonkeyPatch) -> ResultRecord:
    from dataclasses import replace

    from eegbench.datasets.synthetic import SyntheticAdapter

    # A dataset that does not declare its trial lengths, so the plan cannot see that scoring keeps nothing.
    declared = SyntheticAdapter.capabilities
    monkeypatch.setattr(
        SyntheticAdapter, "capabilities", lambda self, root=None: replace(declared(self, root), max_epochs_per_trial=None)
    )
    spec = synthetic_spec(
        dataset=SMALL,
        model=MODEL,
        task={"id": "classification", "coverage": {"skip_after_boundary_sec": 100, "applies_to": ["score"]}},
        statistics={"subject_bootstrap": {"n": 10, "seed": 0}},
    )
    return run(resolve_spec(spec))


def test_declared_statistics_over_an_undefined_headline_are_recorded_as_not_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _unscored_record(monkeypatch)
    assert record.summary["value"] is None
    assert "subject_bootstrap" in record.statistics["not_computed"]


def test_the_not_computed_reason_is_also_a_run_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _unscored_record(monkeypatch)
    assert record.statistics["not_computed"] in record.warnings


# Several model and control seeds


def test_every_run_confusion_matrix_counts_exactly_the_scored_units(multi_seed_record: ResultRecord) -> None:
    summary = multi_seed_record.summary
    totals = {label: int(np.sum(matrix)) for label, matrix in summary["confusion_per_run"].items()}
    assert len(totals) == 4
    assert set(totals.values()) == {summary["n_scored"]}


def test_per_control_seed_is_the_mean_of_the_runs_with_that_control_seed(multi_seed_record: ResultRecord) -> None:
    summary = multi_seed_record.summary
    per_run = summary["per_run"]
    expected = {
        seed: float(np.mean([value for label, value in per_run.items() if label.startswith(f"control={seed},")]))
        for seed in ("1", "2")
    }
    assert summary["per_control_seed"] == pytest.approx(expected)


def test_control_seed_spread_is_taken_over_control_seed_means(multi_seed_record: ResultRecord) -> None:
    summary = multi_seed_record.summary
    means = np.array(list(summary["per_control_seed"].values()))
    assert summary["control_seed_spread"]["std"] == pytest.approx(float(means.std(ddof=1)))


def test_seed_spread_is_taken_over_model_seed_means(multi_seed_record: ResultRecord) -> None:
    summary = multi_seed_record.summary
    means = np.array(list(summary["per_seed"].values()))
    assert set(summary["per_seed"]) == {"1", "2"}
    assert summary["seed_spread"]["std"] == pytest.approx(float(means.std(ddof=1)))
    assert summary["seed_spread"]["min"] == pytest.approx(float(means.min()))


# Summary notes


def test_a_per_fold_mean_summary_carries_an_aggregation_note() -> None:
    spec = synthetic_spec(dataset=SMALL, model=MODEL, task={"id": "classification", "aggregation": "per_fold_mean"})
    assert "not independent" in run(resolve_spec(spec)).summary["aggregation_note"]


def test_a_balanced_accuracy_summary_names_its_class_definition() -> None:
    spec = synthetic_spec(dataset=SMALL, model=MODEL, task={"id": "classification", "metric": "balanced_accuracy"})
    assert run(resolve_spec(spec)).summary["balanced_accuracy_classes"] == "present"


# Unit keys


def test_the_same_spec_run_twice_gives_the_same_unit_keys() -> None:
    spec = synthetic_spec(dataset=SMALL, model=MODEL)
    _, first = _classification_table(run(resolve_spec(spec)))
    _, second = _classification_table(run(resolve_spec(spec)))
    assert np.array_equal(first.extras["unit_keys"], second.extras["unit_keys"])


def test_different_exclude_trials_give_different_unit_key_sets() -> None:
    kept = synthetic_spec(dataset=SMALL, model=MODEL, protocol={"id": "within_subject_cross_session",
                                                                "exclude_trials": [2]})
    other = synthetic_spec(dataset=SMALL, model=MODEL, protocol={"id": "within_subject_cross_session",
                                                                 "exclude_trials": [3]})
    _, left = _classification_table(run(resolve_spec(kept)))
    _, right = _classification_table(run(resolve_spec(other)))
    assert set(left.extras["unit_keys"]) != set(right.extras["unit_keys"])


# paired_bootstrap


def test_paired_bootstrap_of_a_table_against_itself_is_exactly_zero() -> None:
    task = ClassificationTask()
    table = _hand_table([1, 2])
    result = paired_bootstrap((task, table), (task, table), n=50, seed=0, confidence=0.9)
    assert result["difference"] == 0.0
    assert result["interval"] == [0.0, 0.0]


def test_paired_bootstrap_over_different_subjects_is_refused() -> None:
    task = ClassificationTask()
    with pytest.raises(SpecError, match="same subjects"):
        paired_bootstrap((task, _hand_table([1, 2])), (task, _hand_table([1, 3])), n=5, seed=0, confidence=0.9)


# FoldRecord.scored_mask


def _fold(rows: dict[str, Any]) -> FoldRecord:
    return FoldRecord(fold_id="f", train={}, test={}, rows=rows, effective_params={}, fit_seconds=0.0, seed=0)


def test_scored_mask_is_all_true_when_rows_have_no_scored_column() -> None:
    mask = _fold({"subject_id": np.array([1, 2, 3]), "y_true": np.array([0, 1, 0])}).scored_mask()
    assert mask.dtype == bool
    assert mask.tolist() == [True, True, True]


def test_scored_mask_works_when_the_first_row_column_is_none() -> None:
    mask = _fold({"score": None, "subject_id": np.array([1, 2, 3])}).scored_mask()
    assert mask.tolist() == [True, True, True]


# Verification


def test_verification_rows_carry_a_probe_index(verification_record: ResultRecord) -> None:
    rows = verification_record.folds[0].rows
    assert "probe_index" in rows
    assert len(rows["probe_index"]) == len(rows["score"])
    assert len(np.unique(rows["probe_index"])) > len(np.unique(rows["trial_id"]))


def test_verification_unit_keys_are_unique_per_pair(verification_record: ResultRecord) -> None:
    keys = VerificationTask(probe_k=5).unit_table(verification_record.folds).extras["unit_keys"]
    assert len(keys) == len(verification_record.folds[0].rows["score"])
    assert len(set(keys)) == len(keys)


def test_verification_unit_keys_stay_unique_across_control_seeds() -> None:
    spec = _verification_spec(
        controls={"clip_order_permutation": {"enabled": True, "calibration_trial": 1}},
        seeds={"model": [0], "control": [1, 2]},
    )
    record = run(resolve_spec(spec))
    keys = VerificationTask(probe_k=5).unit_table(record.folds).extras["unit_keys"]
    assert len(set(keys)) == len(keys)


# adopt_record_context


def test_a_saved_record_rebuilds_the_same_classification_unit_table(
    epoch_record: ResultRecord, tmp_path: Path
) -> None:
    reference = ClassificationTask()
    reference.label_level = LabelLevel.EPOCH
    reference.label_names = ("class0", "class1", "class2")
    original = reference.unit_table(epoch_record.folds)
    loaded = ResultRecord.load(epoch_record.save(tmp_path / "record.json"))
    task = ClassificationTask()
    task.adopt_record_context(loaded.derived)
    rebuilt = task.unit_table(loaded.folds)
    for name in ("run", "fold", "subject", "group", "cell", "y_true", "y_pred", "subjects", "fold_subject"):
        assert np.array_equal(getattr(rebuilt, name), getattr(original, name)), name
    assert rebuilt.n_classes == original.n_classes
    assert np.array_equal(rebuilt.extras["unit_keys"], original.extras["unit_keys"])
