"""The recording-id leak diagnostic: how well the assembled features name the recording they came from.

The source probe (the source pipeline norm_diagnostic.py, band_ref.py, bandpair.py)
labelled every row with its recording, sorted by (subject, session), kept every
sixth row and ran an unshuffled three-fold cross_val_score of a sqrt-feature
random forest with random_state 42; norm_diagnostic also reported the ratio of
between-recording to within-recording variance. grouping none reproduces that
probe exactly. grouping trial, the default, holds out contiguous blocks of
trial ids, so no trial is on both sides of a fold. The diagnostic touches no
main number, is refused before loading when it cannot run, and its numbers are
checked exactly by verify.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from conftest import synthetic_spec
from eegbench.controls.recording_id_leak import RecordingIdLeak, trial_block_folds
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import DesignMatrix, EpochIndex, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.record import ResultRecord
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.spec.compare import compare
from eegbench.verify import verify_record


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _index(sizes: dict[tuple[int, int], int] | None = None, trials: int = 6) -> EpochIndex:
    """Recordings in (subject, session) order, each with its trials in order and equal epochs per trial."""
    sizes = sizes or {(1, 1): 60, (1, 2): 60, (2, 1): 60, (2, 2): 60}
    subject, session, trial, onset = [], [], [], []
    for (s, e), n in sizes.items():
        per_trial = n // trials
        for t in range(1, trials + 1):
            for k in range(per_trial):
                subject.append(s)
                session.append(e)
                trial.append(t)
                onset.append(float(k))
    n = len(subject)
    return EpochIndex(
        subject_id=np.array(subject), session_id=np.array(session), trial_id=np.array(trial),
        label=np.zeros(n, dtype=np.int64), onset_sec=np.array(onset), label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a",), hop_sec=1.0,
    )


def _design(index: EpochIndex, seed: int = 0) -> DesignMatrix:
    rng = np.random.default_rng(seed)
    recording = index.recording_key()
    x = rng.normal(size=(index.n_epochs, 5)) + 0.8 * recording[:, None] * np.linspace(0.2, 1.0, 5)[None, :]
    return DesignMatrix(index=index, x=x, column_names=tuple(f"c{i}" for i in range(5)))


def _old_var_ratio(z: np.ndarray, key: np.ndarray) -> float:
    """norm_diagnostic.py lines 81-84, transcribed."""
    skeys = np.unique(key)
    between = np.array([z[key == k].mean(0) for k in skeys]).var(0)
    within = np.array([z[key == k].var(0) for k in skeys]).mean(0)
    return float(np.mean(between / np.where(within < 1e-12, np.nan, within)))


# The numbers


def test_grouping_none_reproduces_the_source_cross_val_score_exactly() -> None:
    index = _index()
    design = _design(index)
    control = RecordingIdLeak(enabled=True, grouping="none", cv=3, stride=2)
    result = control.diagnose(design, index, n_jobs=1)
    key = index.subject_id * 10 + index.session_id
    rec = np.searchsorted(np.unique(key), key)
    expected = cross_val_score(
        RandomForestClassifier(120, max_features="sqrt", n_jobs=1, random_state=42),
        design.x[::2], rec[::2], cv=3, n_jobs=1,
    )
    assert result["cv_accuracies"] == [float(a) for a in expected]
    assert result["accuracy"] == float(expected.mean())
    assert result["n_rows"] == 120
    assert result["rows_per_recording"] == {"s01_e1": 30, "s01_e2": 30, "s02_e1": 30, "s02_e2": 30}


def test_the_forest_size_and_seed_follow_the_parameters() -> None:
    index = _index()
    design = _design(index, seed=3)
    result = RecordingIdLeak(enabled=True, grouping="none", stride=3, n_estimators=200, random_state=7).diagnose(
        design, index, n_jobs=1
    )
    rec = index.recording_key()
    expected = cross_val_score(
        RandomForestClassifier(200, max_features="sqrt", random_state=7), design.x[::3], rec[::3], cv=3
    )
    assert result["cv_accuracies"] == [float(a) for a in expected]


def test_the_variance_ratio_is_the_source_formula_on_every_row() -> None:
    index = _index()
    design = _design(index, seed=1)
    result = RecordingIdLeak(enabled=True, grouping="none", stride=2).diagnose(design, index, n_jobs=1)
    key = index.subject_id * 10 + index.session_id
    assert result["var_ratio"] == pytest.approx(_old_var_ratio(design.x, key), rel=0, abs=0)


def test_the_variance_ratio_is_null_when_a_column_is_constant_within_every_recording() -> None:
    index = _index()
    design = _design(index)
    x = design.x.copy()
    x[:, 0] = index.recording_key()
    result = RecordingIdLeak(enabled=True, grouping="none", stride=2).diagnose(
        DesignMatrix(index=index, x=x, column_names=design.column_names), index, n_jobs=1
    )
    assert result["var_ratio"] is None


def test_trial_blocks_are_contiguous_sorted_trial_ids_and_never_split_a_trial() -> None:
    trials = np.array([3, 1, 2, 6, 5, 4, 1, 2, 3, 4, 5, 6, 7])
    folds = trial_block_folds(trials, 3)
    blocks = [sorted(set(trials[folds == k].tolist())) for k in range(3)]
    assert blocks == [[1, 2, 3], [4, 5], [6, 7]]
    for k in range(3):
        assert not set(trials[folds == k]) & set(trials[folds != k])


def test_grouping_trial_holds_out_trial_blocks_across_every_recording() -> None:
    index = _index()
    design = _design(index, seed=2)
    result = RecordingIdLeak(enabled=True, grouping="trial", cv=3, stride=2).diagnose(design, index, n_jobs=1)
    rows = np.arange(0, index.n_epochs, 2)
    x, y, trials = design.x[rows], index.recording_key()[rows], index.trial_id[rows]
    folds = trial_block_folds(trials, 3)
    expected = []
    for k in range(3):
        forest = RandomForestClassifier(120, max_features="sqrt", random_state=42).fit(x[folds != k], y[folds != k])
        expected.append(float(forest.score(x[folds == k], y[folds == k])))
    assert result["cv_accuracies"] == expected


def test_the_shared_fields_name_the_forest_the_grouping_and_the_chance_level() -> None:
    index = _index()
    fields = RecordingIdLeak(enabled=True, grouping="trial", cv=4, stride=5, n_estimators=120,
                             random_state=42).diagnostic_fields(index)
    assert fields == {
        "grouping": "trial",
        "cv": 4,
        "stride": 5,
        "estimator": {"id": "random_forest", "n_estimators": 120, "max_features": "sqrt", "random_state": 42},
        "n_recordings": 4,
        "chance": 0.25,
    }


# Refusals


def test_the_defaults_resolve_and_the_seed_parameter_is_named_random_state() -> None:
    params = REGISTRY.resolve_params("control", "recording_id_leak", {})
    assert params == {"enabled": False, "grouping": "trial", "cv": 3, "stride": 6, "n_estimators": 120,
                      "random_state": 42}
    assert REGISTRY.get("control", "recording_id_leak").uses_seed is False
    resolved = resolve_spec(synthetic_spec(controls={"recording_id_leak": {"enabled": True}}))
    assert resolved.section("seeds")["control"] is None


@pytest.mark.parametrize(
    ("params", "message"),
    [({"cv": 1}, "cv"), ({"stride": 0}, "stride"), ({"n_estimators": 0}, "n_estimators"),
     ({"random_state": -1}, "random_state")],
)
def test_invalid_parameters_are_refused_at_resolve(params: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        resolve_spec(synthetic_spec(controls={"recording_id_leak": {"enabled": True, **params}}))


def test_a_single_recording_is_refused_at_plan(no_loading: None) -> None:
    spec = synthetic_spec(
        dataset={"n_subjects": 1, "n_sessions": 1},
        protocol={"id": "within_session"},
        controls={"recording_id_leak": {"enabled": True}},
    )
    with pytest.raises(CapabilityError, match="recording_id_leak needs at least 2 recordings"):
        plan(resolve_spec(spec))


def test_grouping_trial_with_fewer_trial_ids_than_folds_is_refused_at_plan(no_loading: None) -> None:
    spec = synthetic_spec(controls={"recording_id_leak": {"enabled": True, "cv": 7}})
    with pytest.raises(CapabilityError, match="6 trial id"):
        plan(resolve_spec(spec))


def test_fewer_strided_rows_per_recording_than_folds_is_refused_at_plan(no_loading: None) -> None:
    spec = synthetic_spec(controls={"recording_id_leak": {"enabled": True, "grouping": "none", "stride": 40}})
    with pytest.raises(CapabilityError, match="at most 2 row"):
        plan(resolve_spec(spec))


def test_the_real_index_is_checked_again_before_any_fit() -> None:
    control = RecordingIdLeak(enabled=True, grouping="none", cv=3, stride=4)
    short = _index({(1, 1): 60, (1, 2): 6, (2, 1): 60}, trials=6)
    problems = control.check_index(short)
    assert len(problems) == 1 and "s01_e2" in problems[0]
    assert control.check_index(_index()) == []
    assert RecordingIdLeak(enabled=True, grouping="trial", cv=7, stride=1).check_index(_index())
    assert RecordingIdLeak(enabled=True).check_index(_index({(1, 1): 60}))


# End to end


@pytest.fixture(scope="module")
def leak_record() -> ResultRecord:
    return run(resolve_spec(synthetic_spec(controls={"recording_id_leak": {"enabled": True}})))


def test_a_synthetic_run_records_the_diagnostic_and_leaves_the_main_numbers_alone(leak_record: ResultRecord) -> None:
    plain = run(resolve_spec(synthetic_spec()))
    assert leak_record.summary == plain.summary
    assert [fold.to_json()["rows"] for fold in leak_record.folds] == [fold.to_json()["rows"] for fold in plain.folds]
    block = leak_record.controls["recording_id_leak"]
    assert block["application_point"] == "diagnostic"
    assert block["grouping"] == "trial" and block["cv"] == 3 and block["stride"] == 6
    assert block["n_recordings"] == 6 and block["chance"] == pytest.approx(1 / 6)
    entry = block["per_control_seed"]["None"]
    assert len(entry["cv_accuracies"]) == 3
    assert 0.0 <= entry["accuracy"] <= 1.0
    assert entry["n_rows"] == len(range(0, leak_record.derived["n_epochs"], 6))
    assert sum(entry["rows_per_recording"].values()) == entry["n_rows"]
    assert leak_record.derived["control_points"] == {"recording_id_leak": "diagnostic"}


def test_the_diagnostic_round_trips_and_verifies_exactly(leak_record: ResultRecord, tmp_path: Path) -> None:
    loaded = ResultRecord.load(leak_record.save(tmp_path / "r.json"))
    assert loaded.controls == leak_record.controls
    assert verify_record(loaded).reproduced
    tampered = copy.deepcopy(loaded)
    tampered.controls["recording_id_leak"]["per_control_seed"]["None"]["accuracy"] += 0.001
    report = verify_record(tampered)
    assert not report.reproduced
    assert "recording_id_leak" in report.explain()


def test_enabling_the_diagnostic_changes_common_ground_unless_the_control_is_moved() -> None:
    off = resolve_spec(synthetic_spec())
    on = resolve_spec(synthetic_spec(controls={"recording_id_leak": {"enabled": True}}))
    assert not compare(on, off).comparable
    tiers = {"tiers": {"controls.recording_id_leak": 2}}
    moved_on = resolve_spec(synthetic_spec(controls={"recording_id_leak": {"enabled": True}}, comparability=tiers))
    moved_off = resolve_spec(synthetic_spec(comparability=tiers))
    result = compare(moved_on, moved_off)
    assert result.comparable, result.explain()
    assert any(path.startswith("controls.recording_id_leak") for path in result.axis_differences)
