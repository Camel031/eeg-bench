"""Splitting, and the check that a split actually cuts the shortcut.

The 45-fold mask this protocol produces was copy-pasted into thirty-two files
in the source pipeline, each free to add its own extra condition. Here it is
one object whose exclusions are spec parameters.
"""
import numpy as np
import pytest

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.protocols.within_subject_cross_session import WithinSubjectCrossSession
from eegbench.shortcuts import shortcut_report


def _index(
    n_subjects: int = 3,
    n_sessions: int = 3,
    n_trials: int = 4,
    per_trial: int = 5,
    label_level: LabelLevel = LabelLevel.TRIAL,
) -> EpochIndex:
    subject, session, trial, onset, label = [], [], [], [], []
    for s in range(1, n_subjects + 1):
        for e in range(1, n_sessions + 1):
            for t in range(1, n_trials + 1):
                for k in range(per_trial):
                    subject.append(s)
                    session.append(e)
                    trial.append(t)
                    onset.append(float(k))
                    if label_level is LabelLevel.SUBJECT:
                        label.append(s % 2)
                    elif label_level is LabelLevel.SESSION:
                        label.append(e % 2)
                    else:
                        label.append(t % 2)
    return EpochIndex(
        subject_id=np.array(subject),
        session_id=np.array(session),
        trial_id=np.array(trial),
        label=np.array(label),
        onset_sec=np.array(onset),
        label_level=label_level,
        fs=200.0,
        label_names=("a", "b"),
    )


def test_one_fold_per_subject_and_session() -> None:
    folds = WithinSubjectCrossSession().split(_index())
    assert len(folds) == 9
    assert folds[0].fold_id == "s01_e1"


def test_training_pool_is_the_subjects_other_sessions() -> None:
    index = _index()
    fold = WithinSubjectCrossSession().split(index)[0]
    assert set(np.unique(index.subject_id[fold.train])) == {1}
    assert set(np.unique(index.session_id[fold.train])) == {2, 3}
    assert set(np.unique(index.session_id[fold.test])) == {1}


def test_train_and_test_never_share_a_row() -> None:
    index = _index()
    for fold in WithinSubjectCrossSession().split(index):
        assert len(np.intersect1d(fold.train, fold.test)) == 0


def test_excluded_trials_leave_both_sides_of_every_fold() -> None:
    index = _index()
    folds = WithinSubjectCrossSession(exclude_trials=[2]).split(index)
    for fold in folds:
        assert 2 not in set(np.unique(index.trial_id[fold.train]).tolist())
        assert 2 not in set(np.unique(index.trial_id[fold.test]).tolist())


def test_excluded_trials_are_still_present_in_the_index_for_the_baseline() -> None:
    """A calibration clip can seed a running baseline while never being scored."""
    index = _index()
    folds = WithinSubjectCrossSession(exclude_trials=[2]).split(index)
    scored_rows = np.unique(np.concatenate([f.test for f in folds]))
    assert len(scored_rows) < index.n_epochs


def test_session_subset_can_be_restricted() -> None:
    folds = WithinSubjectCrossSession(test_sessions=[1, 2]).split(_index())
    assert len(folds) == 6


def test_capability_requirement_names_the_sessions_that_exist() -> None:
    capabilities = Capabilities(
        dataset_id="toy",
        n_subjects=3,
        sessions_per_subject={1: 1, 2: 1, 3: 1},
        session_ids=(1,),
        label_level=LabelLevel.TRIAL,
        cross_day=False,
        ch_names=("CH0",),
        fs=200.0,
    )
    problems = WithinSubjectCrossSession().check_capabilities(capabilities)
    assert problems
    assert "session" in problems[0]
    assert "1" in problems[0]


def test_capability_check_passes_on_a_multi_session_dataset() -> None:
    capabilities = Capabilities(
        dataset_id="toy",
        n_subjects=3,
        sessions_per_subject={1: 3, 2: 3, 3: 3},
        session_ids=(1, 2, 3),
        label_level=LabelLevel.TRIAL,
        cross_day=True,
        ch_names=("CH0",),
        fs=200.0,
    )
    assert WithinSubjectCrossSession().check_capabilities(capabilities) == []


def test_subject_level_label_with_a_within_subject_split_is_blocked() -> None:
    """If the label is a property of the person, keeping the person is recognising them."""
    index = _index(label_level=LabelLevel.SUBJECT)
    folds = WithinSubjectCrossSession().split(index)
    report = shortcut_report(index, folds)
    assert report.blocking
    assert "subject" in report.problems[0]


def test_trial_level_label_shared_across_folds_is_reported_as_a_warning() -> None:
    """The same clip in train and test is the position leak, worth about 3pp."""
    index = _index(label_level=LabelLevel.TRIAL)
    folds = WithinSubjectCrossSession().split(index)
    report = shortcut_report(index, folds, stream_steps=["baseline 'causal_running_mean'"], repeated_stimuli=True)
    assert not report.blocking
    assert any("trial" in warning for warning in report.warnings)
    assert any("clip_order_permutation" in warning for warning in report.warnings)


def test_with_the_control_enabled_the_warning_says_stimulus_identity_is_still_shared() -> None:
    index = _index(label_level=LabelLevel.TRIAL)
    folds = WithinSubjectCrossSession().split(index)
    report = shortcut_report(
        index, folds, positional_controls=["clip_order_permutation"],
        stream_steps=["baseline 'causal_running_mean'"], repeated_stimuli=True,
    )
    assert any("breaks the positional correlate but not stimulus identity" in warning for warning in report.warnings)
    assert not any("is not enabled" in warning for warning in report.warnings)


def test_without_a_stateful_step_the_warning_says_position_is_not_encoded() -> None:
    index = _index(label_level=LabelLevel.TRIAL)
    folds = WithinSubjectCrossSession().split(index)
    report = shortcut_report(index, folds, repeated_stimuli=True)
    assert any("does not encode trial position" in warning for warning in report.warnings)


def test_session_level_label_split_by_session_is_blocked_as_collinear() -> None:
    index = _index(label_level=LabelLevel.SESSION)
    folds = WithinSubjectCrossSession().split(index)
    report = shortcut_report(index, folds)
    assert report.blocking
    assert any("session" in problem for problem in report.problems)


def test_a_fold_whose_test_side_holds_one_class_is_reported() -> None:
    index = _index(n_trials=1, label_level=LabelLevel.TRIAL)
    folds = WithinSubjectCrossSession().split(index)
    report = shortcut_report(index, folds)
    assert any("class" in warning for warning in report.warnings)


def test_split_is_deterministic() -> None:
    index = _index()
    first = WithinSubjectCrossSession(exclude_trials=[2]).split(index)
    second = WithinSubjectCrossSession(exclude_trials=[2]).split(index)
    for a, b in zip(first, second):
        assert np.array_equal(a.train, b.train)
        assert np.array_equal(a.test, b.test)


def test_a_protocol_with_nothing_to_split_says_so() -> None:
    index = _index(n_sessions=1)
    with pytest.raises(ValueError, match="session"):
        WithinSubjectCrossSession().split(index)
