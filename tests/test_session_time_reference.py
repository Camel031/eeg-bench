"""A time-only reference arm and a label-time trend warning, for data whose label drifts with time on task.

The guarantees pinned here. A dataset declares what its session_onset_sec
holds (capabilities.session_onset: exact, cumulative or None), and the
adapters that know when an epoch starts in its session say so. The
session_time features put that value, and nothing else, into the design: one
column, equal to the index column, planned as one column. Without the
declaration, or with a step that would transform the time (band contrasts, a
baseline, smoother or lag that carries state), the plan refuses before any
recording is read; an epoch whose session time is unknown after all is refused
when the run executes, naming its recording. session_onset_sec never enters the
record rows, and a session_time record says it is a reference arm
(derived.non_eeg_reference). The run warns when, within recordings, a binary
label follows session time (median absolute Spearman correlation at least 0.3,
on ranks), the replayed-stimulus warning names session_time and says that
reordering the stream does not break it, and a layout control that no stateful
step can see is warned about as repeating the same numbers.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from conftest import synthetic_spec
from eegbench.capabilities import SESSION_ONSETS, Capabilities
from eegbench.compare_records import compare_records
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError, MissingDataError
from eegbench.protocols.base import Fold
from eegbench.registry import REGISTRY
from eegbench.representation.features import SessionTime
from eegbench.runner import execute, plan, run
from eegbench.shortcuts import TIME_TREND_MIN_ROWS, TIME_TREND_THRESHOLD, shortcut_report, time_trend_warnings
from eegbench.spec import resolve_spec

REFERENCE_ARM = {
    "features": {"id": "session_time"},
    "smoother": {"id": "none"},
    "baseline": {"id": "none"},
    "assembly": {"id": "flatten"},
}
SMALL = {"n_subjects": 2, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 4, "n_channels": 2, "n_classes": 2}
SMALL_MODEL = {"id": "random_forest", "n_estimators": 3}
ROW_COLUMNS = {"onset_sec", "score", "scored", "session_id", "subject_id", "trial_id", "y_pred", "y_true"}


def _reference_spec(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    return synthetic_spec(dataset={**SMALL, **(dataset or {})}, **{"model": SMALL_MODEL, **REFERENCE_ARM, **sections})


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _declare_session_onset(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    original = SyntheticAdapter.capabilities

    def capabilities(self: SyntheticAdapter, root: Any = None) -> Capabilities:
        return replace(original(self, root), session_onset=value)

    monkeypatch.setattr(SyntheticAdapter, "capabilities", capabilities)


def _index(
    labels: list[list[int]],
    times: list[list[float]],
    *,
    label_level: LabelLevel = LabelLevel.EPOCH,
    label_names: tuple[str, ...] = ("alert", "drowsy"),
) -> EpochIndex:
    """One recording per entry: subject k+1, session 1, one trial, the given labels and session times."""
    subject = np.concatenate([np.full(len(row), k + 1) for k, row in enumerate(labels)])
    n = len(subject)
    return EpochIndex(
        subject_id=subject,
        session_id=np.ones(n, dtype=np.int64),
        trial_id=np.ones(n, dtype=np.int64),
        label=np.concatenate([np.asarray(row) for row in labels]),
        onset_sec=np.zeros(n),
        label_level=label_level,
        fs=100.0,
        label_names=label_names,
        session_onset_sec=np.concatenate([np.asarray(row, dtype=float) for row in times]),
    )


def _trending(n_recordings: int = 3, n: int = 40) -> tuple[list[list[int]], list[list[float]]]:
    """Alert in the first half of each recording, drowsy in the second."""
    times = [list(np.arange(n, dtype=float) * 2.0) for _ in range(n_recordings)]
    labels = [[0] * (n // 2) + [1] * (n - n // 2) for _ in range(n_recordings)]
    return labels, times


# The declaration


def test_capabilities_declare_no_session_time_unless_the_adapter_says_so() -> None:
    capabilities = Capabilities(
        dataset_id="d", n_subjects=1, sessions_per_subject={1: 1}, session_ids=(1,), label_level=LabelLevel.TRIAL,
        cross_day=False, ch_names=("C1",), fs=100.0,
    )
    assert capabilities.session_onset is None
    assert SESSION_ONSETS == ("exact", "cumulative")
    for value in SESSION_ONSETS:
        assert replace(capabilities, session_onset=value).session_onset == value
    with pytest.raises(ValueError, match="session_onset"):
        replace(capabilities, session_onset="wall_clock")


def test_the_synthetic_adapter_declares_cumulative_session_time_and_lays_its_trials_end_to_end() -> None:
    adapter = SyntheticAdapter(n_subjects=1, n_sessions=1, n_trials=3, epochs_per_trial=4, epoch_sec=2.0)
    assert adapter.capabilities().session_onset == "cumulative"
    index = next(adapter.iter_recordings()).index
    expected = ((index.trial_id - 1) * 4 + index.onset_sec / 2.0) * 2.0
    assert np.array_equal(index.session_onset_sec, expected)
    assert index.session_onset_sec.tolist() == [2.0 * k for k in range(12)]


def test_the_sadt_adapter_declares_exact_session_time(tmp_path: Path) -> None:
    from test_dataset_sadt import ALERT_THEN_DROWSY, _adapter, _tree

    root = _tree(tmp_path, {"s01_051017m.set": ALERT_THEN_DROWSY})
    assert _adapter().capabilities(root).session_onset == "exact"


def test_the_ds004902_adapter_declares_exact_session_time(tmp_path: Path) -> None:
    from test_dataset_ds004902 import ORDERS, _adapter, _write_participants, _write_recording

    root = tmp_path / "ds004902"
    root.mkdir()
    _write_participants(root, ORDERS)
    for subject in ORDERS:
        for session in (1, 2):
            _write_recording(root, subject, session)
    assert _adapter().capabilities(root).session_onset == "exact"


def test_the_dortmund_adapter_declares_that_it_does_not_know_session_time(tmp_path: Path) -> None:
    from test_dataset_dortmund import _adapter, _tree

    root, _ = _tree(tmp_path)
    assert _adapter().capabilities(root).session_onset is None


def test_a_sadt_recording_whose_lane_departures_are_not_in_time_order_is_refused(tmp_path: Path) -> None:
    from test_dataset_sadt import ALERT_THEN_DROWSY, FS, _adapter, _events, _write_sadt

    root = tmp_path / "sadt_raw"
    root.mkdir()
    events = _events(ALERT_THEN_DROWSY, FS, 20.0, 10.0)
    events = events[3:6] + events[:3] + events[6:]
    _write_sadt(root / "s01_051017m.set", ALERT_THEN_DROWSY, events=events)
    with pytest.raises(MissingDataError, match=r"s01_051017m\.set.*not in time order"):
        _adapter().capabilities(root)


# The session_time features


def test_session_time_is_the_index_column_as_one_channel_and_one_band() -> None:
    epochs = next(SyntheticAdapter(n_subjects=1, n_sessions=1, n_trials=2, epochs_per_trial=3).iter_recordings())
    features = SessionTime().extract(epochs)
    assert features.x.shape == (6, 1, 1)
    assert np.array_equal(features.x[:, 0, 0], epochs.index.session_onset_sec)
    assert features.ch_names == ("session_time",) and features.band_names == ("seconds",)
    assert features.channel_kind == "electrode"
    assert features.index is epochs.index


def test_session_time_declares_one_column_and_no_state() -> None:
    extractor = REGISTRY.build("features", "session_time", {})
    capabilities = SyntheticAdapter().capabilities()
    assert extractor.n_bands(capabilities) == 1
    assert extractor.n_channels_out(8) == 1
    assert extractor.channel_names_out(("A", "B")) == ("session_time",)
    assert extractor.state_scope == "none" and extractor.causal and extractor.fold_safe
    assert extractor.positional and extractor.non_eeg_reference
    resolved = resolve_spec(_reference_spec())
    assert resolved.is_causal and resolved.is_fold_safe
    assert extractor.problems(capabilities) == []


def test_session_time_refuses_a_dataset_that_does_not_declare_session_time() -> None:
    capabilities = replace(SyntheticAdapter().capabilities(), session_onset=None)
    (problem,) = SessionTime().problems(capabilities)
    assert "session_onset" in problem and "synthetic" in problem


def test_an_epoch_whose_session_time_is_unknown_is_refused_at_extraction_naming_its_recording() -> None:
    epochs = next(SyntheticAdapter(n_subjects=1, n_sessions=1, n_trials=2, epochs_per_trial=3).iter_recordings())
    onsets = epochs.index.session_onset_sec.copy()
    onsets[[1, 4]] = np.nan
    broken = replace(epochs, index=replace(epochs.index, session_onset_sec=onsets))
    with pytest.raises(CapabilityError, match=r"2 of 6 epoch.*subject 1 session 1"):
        SessionTime().extract(broken)


def test_the_plan_refuses_session_time_on_a_dataset_without_session_time(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    _declare_session_onset(monkeypatch, None)
    with pytest.raises(CapabilityError, match="session_onset"):
        plan(resolve_spec(_reference_spec()))


@pytest.mark.parametrize(
    ("sections", "named"),
    [
        pytest.param(
            {
                "contrasts": {"id": "band_contrasts"},
                "representation": {"order": ["features", "contrasts", "smoother", "baseline", "assembly"]},
            },
            "band contrasts", id="contrasts-step",
        ),
        pytest.param(
            {"assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0]}},
            "band contrasts", id="assembly-band-contrasts",
        ),
        pytest.param({"baseline": {"id": "causal_running_mean"}}, "baseline 'causal_running_mean'", id="baseline"),
        pytest.param(
            {"smoother": {"id": "kalman_local_level", "reset": "per_trial"}}, "smoother 'kalman_local_level'",
            id="per-trial-smoother",
        ),
        pytest.param(
            {"assembly": {"id": "contrast_lag", "band_contrasts": [], "lags_sec": [0, 1]}}, "assembly 'contrast_lag'",
            id="lagged-assembly",
        ),
    ],
)
def test_the_plan_refuses_a_step_that_would_transform_the_session_time(
    sections: dict[str, Any], named: str, no_loading: None
) -> None:
    with pytest.raises(CapabilityError, match="time-only reference arm") as refused:
        plan(resolve_spec(_reference_spec(**sections)))
    assert named in str(refused.value)


def test_the_plan_refuses_an_estimator_that_would_read_the_waveform_instead_of_the_time(no_loading: None) -> None:
    # Resolving an eegnet spec needs the torch extra; without it the spec is refused earlier, for another reason.
    pytest.importorskip("torch")
    with pytest.raises(CapabilityError, match="time-only reference arm") as refused:
        plan(resolve_spec(_reference_spec(model={"id": "eegnet"})))
    assert "estimator 'eegnet' reads the waveform" in str(refused.value)


def test_the_planned_width_is_the_built_width_and_the_rows_keep_their_columns() -> None:
    planned = plan(resolve_spec(_reference_spec()))
    assert planned.expected_width == 1
    assert any("time-only reference arm" in warning for warning in planned.warnings)
    record = execute(planned)
    assert record.derived["design_columns"] == 1
    assert record.derived["design_columns_expected"] == 1
    assert set().union(*(fold.rows.keys() for fold in record.folds)) == ROW_COLUMNS


def test_an_unknown_session_time_under_a_declaration_is_refused_when_the_run_executes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = SyntheticAdapter._recording

    def recording(self: SyntheticAdapter, subject: int, session: int) -> Any:
        epochs = original(self, subject, session)
        if (subject, session) != (2, 1):
            return epochs
        unknown = np.full(epochs.index.n_epochs, np.nan)
        return replace(epochs, index=replace(epochs.index, session_onset_sec=unknown))

    monkeypatch.setattr(SyntheticAdapter, "_recording", recording)
    planned = plan(resolve_spec(_reference_spec()))
    with pytest.raises(CapabilityError, match=r"subject 2 session 1.*session_onset declaration"):
        execute(planned)


def test_a_session_time_record_is_marked_as_a_reference_arm_and_pairs_with_an_eeg_record() -> None:
    eeg = run(resolve_spec(synthetic_spec(
        dataset=SMALL, model=SMALL_MODEL, smoother={"id": "none"}, baseline={"id": "none"},
        assembly={"id": "flatten"},
    )))
    reference = run(resolve_spec(_reference_spec()))
    assert reference.derived["non_eeg_reference"] is True
    assert "non_eeg_reference" not in eeg.derived
    (pair,) = compare_records([eeg, reference], names=["eeg", "reference"], paired_n=50).pairs
    assert pair.comparable, pair.explanation
    assert pair.paired is not None, pair.paired_reason


def test_the_replayed_stimulus_warning_names_session_time_and_that_reordering_the_stream_does_not_break_it() -> None:
    replayed = {"repeated_stimuli": True}
    protocol = {"id": "within_subject_cross_session"}
    plain = run(resolve_spec(_reference_spec(dataset=replayed, protocol=protocol)))
    (replay,) = [warning for warning in plain.warnings if "replays the same stimuli" in warning]
    assert "features 'session_time' encode each epoch's time in its session" in replay
    assert "no control that reorders the stream breaks it" in replay
    reordered = run(resolve_spec(_reference_spec(
        dataset=replayed, protocol=protocol, controls={"clip_order_permutation": {"enabled": True, "variant": "uniform"}},
        seeds={"model": [42], "control": [11]},
    )))
    (replay,) = [warning for warning in reordered.warnings if "replays the same stimuli" in warning]
    assert "features 'session_time'" in replay
    assert "clip_order_permutation permutes the streaming order, which does not change it" in replay
    assert "breaks the positional correlate" not in replay


def test_a_session_time_run_on_a_miniature_sadt_tree_completes(tmp_path: Path) -> None:
    from test_dataset_sadt import ALERT_THEN_DROWSY, MIXED, _spec, _tree

    root = _tree(tmp_path, {
        "s01_051017m.set": ALERT_THEN_DROWSY,
        "s01_060227n.set": MIXED,
        "s02_050921m.set": MIXED,
        "s02_051115m.set": ALERT_THEN_DROWSY,
    })
    record = run(resolve_spec(_spec(root, **REFERENCE_ARM)))
    assert record.derived["design_columns"] == 1
    assert record.folds


# The label-time trend warning


def test_a_label_that_follows_session_time_within_recordings_is_warned_about() -> None:
    labels, times = _trending()
    (warning,) = time_trend_warnings(_index(labels, times))
    assert "Spearman" in warning and "session_time" in warning and "cross-day" in warning
    assert "3 recording(s)" in warning and "'drowsy' tends to come later" in warning


def test_the_reported_median_is_the_median_absolute_spearman_correlation_per_recording() -> None:
    rng = np.random.default_rng(3)
    times = [list(np.sort(rng.uniform(0, 600, size=30))) for _ in range(5)]
    labels = [list((np.asarray(t) + rng.normal(scale=150, size=30) > 300).astype(int)) for t in times]
    expected = float(np.median([abs(spearmanr(l, t)[0]) for l, t in zip(labels, times)]))
    assert expected >= TIME_TREND_THRESHOLD
    (warning,) = time_trend_warnings(_index(labels, times))
    assert f"is {expected:.2f}" in warning


def test_the_trend_warning_fires_at_the_threshold_and_not_just_under_it() -> None:
    labels = [[0] * 10 + [1] for _ in range(3)]
    times = [[float(k) for k in range(11)] for _ in range(3)]
    assert all(spearmanr(l, t)[0] == pytest.approx(0.5, abs=1e-12) for l, t in zip(labels, times))
    index = _index(labels, times)
    assert len(time_trend_warnings(index, threshold=0.5)) == 1
    assert time_trend_warnings(index, threshold=float(np.nextafter(0.5, 1.0))) == []
    assert TIME_TREND_THRESHOLD == 0.3


def test_the_trend_uses_ranks_so_a_monotone_change_of_the_time_scale_changes_nothing() -> None:
    rng = np.random.default_rng(3)
    times = [np.sort(rng.uniform(0, 600, size=30)) for _ in range(5)]
    labels = [list((t + rng.normal(scale=150, size=30) > 300).astype(int)) for t in times]
    stretched = [np.exp(t / 100.0) for t in times]
    (warning,) = time_trend_warnings(_index(labels, [list(t) for t in times]))
    assert time_trend_warnings(_index(labels, [list(t) for t in stretched])) == [warning]
    pearson = float(np.median([abs(np.corrcoef(l, t)[0, 1]) for l, t in zip(labels, stretched)]))
    assert f"is {pearson:.2f}" not in warning


def test_shuffled_labels_give_no_trend_warning() -> None:
    labels, times = _trending(n=200)
    rng = np.random.default_rng(0)
    shuffled = [list(rng.permutation(row)) for row in labels]
    assert float(np.median([abs(spearmanr(l, t)[0]) for l, t in zip(shuffled, times)])) < TIME_TREND_THRESHOLD
    assert time_trend_warnings(_index(shuffled, times)) == []


def test_rows_without_a_session_time_are_left_out_of_the_trend() -> None:
    labels, times = _trending()
    unknown = [[np.nan] * len(row) for row in times]
    assert time_trend_warnings(_index(labels, unknown)) == []
    contrary = [row + [1] * 10 for row in labels]
    padded = [row + [np.nan] * 10 for row in times]
    (warning,) = time_trend_warnings(_index(contrary, padded))
    assert "3 recording(s)" in warning


def test_more_than_two_classes_or_a_label_constant_within_each_recording_give_no_trend_warning() -> None:
    labels, times = _trending()
    three = [row[:-5] + [2] * 5 for row in labels]
    assert time_trend_warnings(_index(three, times, label_names=("a", "b", "c"))) == []
    constant = [[k % 2] * len(row) for k, row in enumerate(labels)]
    assert time_trend_warnings(_index(constant, times, label_level=LabelLevel.SESSION)) == []


def test_the_shortcut_report_carries_the_trend_warning_for_predictors_only() -> None:
    labels, times = _trending(n_recordings=2)
    index = _index(labels, times)
    rows = np.arange(index.n_epochs)
    folds = [Fold(fold_id="f1", train=rows[index.subject_id == 1], test=rows[index.subject_id == 2])]
    predictor = shortcut_report(index, folds)
    assert any("Spearman" in warning for warning in predictor.warnings)
    scorer = shortcut_report(index, folds, task_family="scorer")
    assert not any("Spearman" in warning for warning in scorer.warnings)


def test_recordings_that_trend_in_opposite_directions_are_said_to_differ_rather_than_naming_a_class() -> None:
    labels, times = _trending(n_recordings=2)
    opposite = [labels[0], [1 - value for value in labels[1]]]
    correlations = [spearmanr(l, t)[0] for l, t in zip(opposite, times)]
    assert np.median(correlations) == 0.0 and np.median(np.abs(correlations)) >= TIME_TREND_THRESHOLD
    (warning,) = time_trend_warnings(_index(opposite, times))
    assert "the direction differs across recordings" in warning
    assert "tends to come later" not in warning


def test_the_trend_reads_only_the_rows_some_fold_uses() -> None:
    # Each recording: 20 used rows alternating between the classes, then 20 rows no fold uses (an excluded
    # trial), all drowsy and later in the session, which alone make the label follow session time.
    n_used = 20
    labels = [[k % 2 for k in range(n_used)] + [1] * 20 for _ in range(3)]
    times = [list(np.arange(40, dtype=float)) for _ in range(3)]
    index = _index(labels, times)
    used = np.flatnonzero(np.tile(np.arange(40) < n_used, 3))
    assert len(time_trend_warnings(index)) == 1
    assert time_trend_warnings(index, rows=used) == []
    subject_one = used[index.subject_id[used] == 1]
    folds = [Fold(fold_id="f1", train=used[index.subject_id[used] != 1], test=subject_one)]
    assert not any("Spearman" in warning for warning in shortcut_report(index, folds).warnings)


def test_recordings_with_fewer_than_ten_rows_are_left_out_of_the_trend() -> None:
    assert TIME_TREND_MIN_ROWS == 10
    short_labels, short_times = _trending(n=TIME_TREND_MIN_ROWS - 1)
    assert time_trend_warnings(_index(short_labels, short_times)) == []
    labels, times = _trending(n=TIME_TREND_MIN_ROWS)
    assert len(time_trend_warnings(_index(labels, times))) == 1
    long_labels, long_times = _trending(n_recordings=2)
    (warning,) = time_trend_warnings(_index(long_labels + short_labels, long_times + short_times))
    assert "2 recording(s)" in warning


def test_a_synthetic_run_whose_binary_label_follows_trial_order_records_the_trend_warning() -> None:
    record = run(resolve_spec(_reference_spec(
        dataset={"n_trials": 2, "epochs_per_trial": 5}, protocol={"id": "within_subject_cross_session"},
    )))
    assert any("Spearman" in warning for warning in record.warnings)
    three = run(resolve_spec(_reference_spec(
        dataset={"n_trials": 3, "n_classes": 3}, protocol={"id": "within_subject_cross_session"},
    )))
    assert not any("Spearman" in warning for warning in three.warnings)


# A layout control nothing can see


def test_a_layout_control_on_a_chain_without_stream_state_is_warned_to_repeat_the_same_numbers() -> None:
    controls = {"clip_order_permutation": {"enabled": True, "variant": "uniform"}}
    seeds = {"model": [42], "control": [11, 12]}
    stateless = plan(resolve_spec(_reference_spec(controls=controls, seeds=seeds)))
    assert any("repeats the same numbers" in warning for warning in stateless.warnings)
    stateful = plan(resolve_spec(synthetic_spec(
        dataset=SMALL, model=SMALL_MODEL, controls=controls, seeds=seeds,
        baseline={"id": "causal_running_mean", "reset": "per_session"},
    )))
    assert not any("repeats the same numbers" in warning for warning in stateful.warnings)


def test_the_fixed_order_variant_keeps_its_own_warning_and_gets_no_second_one() -> None:
    controls = {"clip_order_permutation": {"enabled": True, "variant": "calibration_first_fixed"}}
    planned = plan(resolve_spec(_reference_spec(controls=controls, seeds={"model": [42], "control": [11]})))
    assert not any("repeats the same numbers" in warning for warning in planned.warnings)
    assert any("calibration_first_fixed" in warning for warning in planned.warnings)
