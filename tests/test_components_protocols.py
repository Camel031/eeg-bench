"""cross_subject_cross_day, and a minimum number of epochs per (subject, session) cell.

cross_subject_cross_day holds out one subject's recording of one session and
trains on every other subject's recordings of the other sessions, so neither
the person nor the day tested is ever seen in training. min_epochs_per_cell
refuses (or, under short_subjects: skip, leaves out) a subject whose cell holds
too few eligible epochs: before loading when the declared epochs per trial make
every cell short, and on the loaded index otherwise, never on the planning
skeleton, whose rows stand for trials rather than epochs.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError, ShortcutBlocked, SpecError
from eegbench.controls.clip_order import ClipOrderPermutation
from eegbench.protocols.base import SplitProtocol, in_planning_skeleton, planning_skeleton
from eegbench.protocols.cross_subject import CrossSubject
from eegbench.protocols.cross_subject_cross_day import CrossSubjectCrossDay
from eegbench.protocols.within_session import WithinSession
from eegbench.protocols.within_subject_cross_session import WithinSubjectCrossSession
from eegbench.registry import REGISTRY
from eegbench.runner import _skeleton, plan, run
from eegbench.spec import legacy_for_path, resolve_spec

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}
TRIAL_SCOPED_STEPS: dict[str, Any] = {
    "smoother": {"id": "kalman_local_level", "reset": "per_trial"},
    "baseline": {"id": "causal_running_mean", "reset": "per_trial"},
    "assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0]},
}
CELL_PROTOCOLS = ("within_subject_cross_session", "within_session", "cross_subject", "cross_subject_cross_day")


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    for adapter in (SyntheticAdapter, SeedAdapter):
        monkeypatch.setattr(adapter, "iter_recordings", must_not_load)
        monkeypatch.setattr(adapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)
    monkeypatch.setattr(SeedAdapter, "_load_recording", must_not_load)


def _index(
    n_subjects: int = 3,
    n_sessions: int = 3,
    n_trials: int = 4,
    per_trial: int = 5,
    *,
    missing: tuple[tuple[int, int], ...] = (),
    per_trial_in: dict[tuple[int, int], int] | None = None,
) -> EpochIndex:
    """Every (subject, session) recording but the missing ones; per_trial_in gives some recordings other lengths."""
    rows = []
    for subject in range(1, n_subjects + 1):
        for session in range(1, n_sessions + 1):
            if (subject, session) in missing:
                continue
            epochs = (per_trial_in or {}).get((subject, session), per_trial)
            for trial in range(1, n_trials + 1):
                for k in range(epochs):
                    rows.append((subject, session, trial, (trial - 1) % 2, k))
    columns = np.array(rows, dtype=np.int64)
    return EpochIndex(
        subject_id=columns[:, 0], session_id=columns[:, 1], trial_id=columns[:, 2], label=columns[:, 3],
        onset_sec=columns[:, 4].astype(float), label_level=LabelLevel.TRIAL, fs=200.0, label_names=("a", "b"),
        hop_sec=1.0,
    )


def _capabilities(**overrides: Any) -> Capabilities:
    fields: dict[str, Any] = {
        "dataset_id": "toy",
        "n_subjects": 3,
        "sessions_per_subject": {1: 3, 2: 3, 3: 3},
        "session_ids": (1, 2, 3),
        "label_level": LabelLevel.TRIAL,
        "cross_day": True,
        "ch_names": ("CH0",),
        "fs": 200.0,
        "trial_ids": (1, 2, 3, 4),
        "min_epochs_per_trial": 5,
        "max_epochs_per_trial": 5,
        "recordings": tuple((s, e) for s in (1, 2, 3) for e in (1, 2, 3)),
    }
    fields.update(overrides)
    return Capabilities(**fields)


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _cell_spec(protocol_id: str, **params: Any) -> dict[str, Any]:
    """A synthetic spec for one of the protocols with min_epochs_per_cell: 5 trials of 12 epochs per cell."""
    protocol = {"id": protocol_id, "exclude_trials": [2], **params}
    if protocol_id == "within_session":
        return _small(protocol={**protocol, "test_trials": [5, 6]}, **TRIAL_SCOPED_STEPS)
    return _small(protocol=protocol)


# cross_subject_cross_day: the folds


def test_cross_subject_cross_day_makes_one_fold_per_subject_and_test_session() -> None:
    result = CrossSubjectCrossDay().split(_index())
    assert [fold.fold_id for fold in result] == [f"s{s:02d}_e{e}" for s in (1, 2, 3) for e in (1, 2, 3)]
    assert result.notes == ()


def test_cross_subject_cross_day_trains_on_every_other_subjects_other_sessions() -> None:
    """Checked against a row-by-row reading of the definition."""
    index = _index()
    for fold in CrossSubjectCrossDay(exclude_trials=[2]).split(index):
        subject, session = fold.meta["test_subject"], fold.meta["test_session"]
        expected_test = [
            row for row in range(index.n_epochs)
            if index.subject_id[row] == subject and index.session_id[row] == session and index.trial_id[row] != 2
        ]
        expected_train = [
            row for row in range(index.n_epochs)
            if index.subject_id[row] != subject and index.session_id[row] != session and index.trial_id[row] != 2
        ]
        assert fold.test.tolist() == expected_test
        assert fold.train.tolist() == expected_train


def test_neither_the_held_out_subject_nor_the_test_session_reaches_training() -> None:
    index = _index()
    for fold in CrossSubjectCrossDay().split(index):
        assert fold.meta["test_subject"] not in set(index.subject_id[fold.train].tolist())
        assert fold.meta["test_session"] not in set(index.session_id[fold.train].tolist())
        assert set(index.subject_id[fold.test].tolist()) == {fold.meta["test_subject"]}
        assert set(index.session_id[fold.test].tolist()) == {fold.meta["test_session"]}
        assert fold.meta["train_subjects"] == sorted(set(index.subject_id[fold.train].tolist()))
        assert fold.meta["train_sessions"] == sorted(set(index.session_id[fold.train].tolist()))


def test_test_sessions_and_subjects_restrict_the_folds_and_the_training_pool() -> None:
    index = _index()
    result = CrossSubjectCrossDay(subjects=[1, 2], test_sessions=[2]).split(index)
    assert [fold.fold_id for fold in result] == ["s01_e2", "s02_e2"]
    for fold in result:
        assert set(index.subject_id[fold.train].tolist()) == {1, 2} - {fold.meta["test_subject"]}
        assert set(index.session_id[fold.train].tolist()) == {1, 3}


def test_train_stride_thins_the_training_rows_and_not_the_test_rows() -> None:
    index = _index()
    full = CrossSubjectCrossDay().split(index)
    strided = CrossSubjectCrossDay(train_stride=2).split(index)
    for a, b in zip(full, strided):
        assert np.array_equal(b.train, a.train[::2])
        assert np.array_equal(b.test, a.test)


def test_a_subject_lacking_a_test_session_is_refused_or_skipped_with_a_note() -> None:
    index = _index(missing=((2, 3),))
    with pytest.raises(CapabilityError, match="subject 2 has no session 3"):
        CrossSubjectCrossDay().split(index)
    result = CrossSubjectCrossDay(short_subjects="skip").split(index)
    assert "s02_e3" not in [fold.fold_id for fold in result]
    assert len(result) == 8
    assert any("subject 2 has no session 3" in note for note in result.notes)


def test_a_split_that_makes_no_fold_is_refused() -> None:
    index = _index(n_subjects=2, missing=((1, 2), (1, 3), (2, 2), (2, 3)))
    with pytest.raises(CapabilityError, match="no fold"):
        CrossSubjectCrossDay(test_sessions=[2], short_subjects="skip").split(index)


def test_cross_subject_cross_day_declares_what_the_plan_reasons_from() -> None:
    protocol = REGISTRY.build("protocol", "cross_subject_cross_day", {})
    assert isinstance(protocol, SplitProtocol)
    assert protocol.task_family == "predictor"
    assert protocol.grouping_level() is LabelLevel.SUBJECT
    assert protocol.test_group_level is LabelLevel.SESSION
    assert protocol.supports_inner_split
    assert protocol.training_trial_ids(_capabilities()) == [1, 2, 3, 4]
    assert CrossSubjectCrossDay(exclude_trials=[2]).training_trial_ids(_capabilities()) == [1, 3, 4]


def test_cross_subject_cross_day_inner_split_holds_out_whole_training_subjects() -> None:
    index = _index(n_subjects=4)
    fold = CrossSubjectCrossDay().split(index)[0]
    fit_rows, validation_rows = CrossSubjectCrossDay().inner_split(index, fold.train, seed=4)
    held = set(index.subject_id[validation_rows].tolist())
    assert len(held) == 1
    assert held.isdisjoint(index.subject_id[fit_rows].tolist())
    assert np.array_equal(np.sort(np.concatenate([fit_rows, validation_rows])), fold.train)
    again = CrossSubjectCrossDay().inner_split(index, fold.train, seed=4)
    assert np.array_equal(again[1], validation_rows)
    assert CrossSubjectCrossDay(inner_validation_subjects=2).inner_split_problems(_capabilities())
    assert CrossSubjectCrossDay().inner_split_problems(_capabilities()) == []


# cross_subject_cross_day: what the capabilities decide


def test_cross_subject_cross_day_accepts_a_cross_day_dataset() -> None:
    assert CrossSubjectCrossDay().check_capabilities(_capabilities()) == []


@pytest.mark.parametrize(
    ("overrides", "params", "fragment"),
    [
        pytest.param({"cross_day": False}, {}, "not recorded on different days", id="same_day"),
        pytest.param(
            {"session_ids": (1,), "sessions_per_subject": {1: 1, 2: 1, 3: 1},
             "recordings": ((1, 1), (2, 1), (3, 1))},
            {}, "at least two session", id="one_session",
        ),
        pytest.param({"n_subjects": 1, "sessions_per_subject": {1: 3}, "recordings": ((1, 1), (1, 2), (1, 3))},
                     {}, "at least two subjects", id="one_subject"),
        pytest.param({}, {"test_sessions": [7]}, "test_sessions names session(s) [7]", id="unknown_test_session"),
        pytest.param({}, {"subjects": [1, 9]}, "not in the dataset selection", id="unknown_subject"),
        pytest.param({}, {"exclude_trials": [99]}, "exclude_trials names trial(s) [99]", id="unknown_trial"),
        pytest.param(
            {"recordings": tuple((s, e) for s in (1, 2, 3) for e in (1, 2, 3) if (s, e) != (2, 3))},
            {}, "subject 2 session 3", id="lacking_test_session",
        ),
    ],
)
def test_cross_subject_cross_day_refuses_what_the_capabilities_rule_out(
    overrides: dict[str, Any], params: dict[str, Any], fragment: str
) -> None:
    problems = CrossSubjectCrossDay(**params).check_capabilities(_capabilities(**overrides))
    assert any(fragment in problem for problem in problems), problems


def test_a_lacking_test_session_is_not_refused_under_skip() -> None:
    recordings = tuple((s, e) for s in (1, 2, 3) for e in (1, 2, 3) if (s, e) != (2, 3))
    assert CrossSubjectCrossDay(short_subjects="skip").check_capabilities(_capabilities(recordings=recordings)) == []


def test_recordings_that_allow_no_fold_are_refused() -> None:
    """Subjects 1 and 2 were recorded on one day only, so no fold has a training session."""
    capabilities = _capabilities(recordings=((1, 1), (2, 1), (3, 1), (3, 2)), sessions_per_subject={1: 1, 2: 1, 3: 2})
    problems = CrossSubjectCrossDay(subjects=[1, 2], short_subjects="skip").check_capabilities(capabilities)
    assert any("no fold" in problem for problem in problems), problems


def test_a_test_session_no_other_subject_can_train_against_is_refused_before_loading() -> None:
    """Subjects 2 and 3 were recorded on day 1 only, so subject 1's day-1 fold would train on nothing."""
    recordings = ((1, 1), (1, 2), (2, 1), (3, 1))
    capabilities = _capabilities(recordings=recordings, sessions_per_subject={1: 2, 2: 1, 3: 1}, session_ids=(1, 2))
    problems = CrossSubjectCrossDay(short_subjects="skip").check_capabilities(capabilities)
    assert len(problems) == 1 and "subject 1 session 1" in problems[0] and "no training row" in problems[0], problems
    assert CrossSubjectCrossDay(short_subjects="skip", test_sessions=[2]).check_capabilities(capabilities) == []


def test_a_fold_without_a_training_row_is_refused_when_the_loaded_data_is_split() -> None:
    index = _index(n_sessions=2, missing=((2, 2), (3, 2)))
    with pytest.raises(CapabilityError, match=r"s01_e1 .*no training row"):
        CrossSubjectCrossDay(short_subjects="skip").split(index)
    assert [fold.fold_id for fold in CrossSubjectCrossDay(short_subjects="skip", test_sessions=[2]).split(index)] == [
        "s01_e2"
    ]


def test_a_fold_without_a_training_row_is_refused_by_the_protocol_at_plan(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    declared = SyntheticAdapter.capabilities
    monkeypatch.setattr(
        SyntheticAdapter, "capabilities",
        lambda self, root=None: replace(declared(self, root), recordings=((1, 1), (1, 2), (2, 1), (3, 1))),
    )
    resolved = resolve_spec(_small(protocol={"id": "cross_subject_cross_day", "short_subjects": "skip"}))
    with pytest.raises(CapabilityError, match="subject 1 session 1"):
        plan(resolved)


def test_the_synthetic_adapter_is_accepted_although_its_sessions_share_a_day() -> None:
    assert CrossSubjectCrossDay().check_capabilities(_capabilities(cross_day=False, extras={"synthetic": True})) == []


def test_a_session_level_label_is_refused_before_loading(no_loading: None) -> None:
    resolved = resolve_spec(_small(dataset={"label_level": "session"}, protocol={"id": "cross_subject_cross_day"}))
    with pytest.raises(ShortcutBlocked, match="tests one session per fold"):
        plan(resolved)


def test_cross_subject_cross_day_runs_end_to_end_on_the_synthetic_dataset() -> None:
    record = run(resolve_spec(_small(protocol={"id": "cross_subject_cross_day", "exclude_trials": [2]})))
    assert record.summary["n_folds"] == 6
    assert sorted(fold.fold_id for fold in record.folds) == [f"s{s:02d}_e{e}" for s in (1, 2, 3) for e in (1, 2)]
    for fold in record.folds:
        assert len(fold.test["subjects"]) == 1 and len(fold.test["sessions"]) == 1
        assert fold.test["subjects"][0] not in fold.train["subjects"]
        assert fold.test["sessions"][0] not in fold.train["sessions"]
    assert record.summary["value"] is not None


# min_epochs_per_cell: parameters and legacy


@pytest.mark.parametrize("protocol_id", CELL_PROTOCOLS)
def test_min_epochs_per_cell_defaults_to_no_minimum(protocol_id: str) -> None:
    assert resolve_spec(_cell_spec(protocol_id)).section("protocol")["min_epochs_per_cell"] == 0


@pytest.mark.parametrize("protocol_id", ["within_subject_cross_session", "within_session", "cross_subject"])
def test_records_from_before_min_epochs_per_cell_had_no_minimum(protocol_id: str) -> None:
    assert legacy_for_path("protocol.min_epochs_per_cell", {"protocol.id": protocol_id}) == 0


@pytest.mark.parametrize("protocol_id", CELL_PROTOCOLS)
@pytest.mark.parametrize("value", [-1, 2.5, None])
def test_a_negative_fractional_or_null_minimum_is_refused_at_resolve(protocol_id: str, value: Any) -> None:
    with pytest.raises(SpecError, match="min_epochs_per_cell"):
        resolve_spec(_cell_spec(protocol_id, min_epochs_per_cell=value))


def test_a_zero_minimum_leaves_every_split_unchanged() -> None:
    index = _index(per_trial_in={(2, 3): 1})
    for without, with_zero in (
        (WithinSubjectCrossSession(), WithinSubjectCrossSession(min_epochs_per_cell=0)),
        (WithinSession(test_trials=[4]), WithinSession(test_trials=[4], min_epochs_per_cell=0)),
        (CrossSubject(), CrossSubject(min_epochs_per_cell=0)),
    ):
        for a, b in zip(without.split(index), with_zero.split(index), strict=True):
            assert a.fold_id == b.fold_id
            assert np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)


# min_epochs_per_cell: at split time, on the loaded index


def test_a_short_cell_refuses_the_split_naming_the_cell() -> None:
    """Subject 2 session 3 holds 4 trials of 2 epochs, 8 in all; the others hold 20."""
    index = _index(per_trial_in={(2, 3): 2})
    for protocol in (
        WithinSubjectCrossSession(min_epochs_per_cell=10),
        WithinSession(test_trials=[4], min_epochs_per_cell=10),
        CrossSubject(min_epochs_per_cell=10),
        CrossSubjectCrossDay(min_epochs_per_cell=10),
    ):
        with pytest.raises(CapabilityError, match=re.escape("subject 2 session 3 has 8")):
            protocol.split(index)


def test_the_minimum_counts_only_eligible_epochs() -> None:
    index = _index()
    WithinSubjectCrossSession(min_epochs_per_cell=15).split(index)
    with pytest.raises(CapabilityError, match="has 15"):
        WithinSubjectCrossSession(exclude_trials=[1], min_epochs_per_cell=16).split(index)


def test_a_cell_exactly_at_the_minimum_is_kept() -> None:
    index = _index(per_trial_in={(2, 3): 2})
    assert len(WithinSubjectCrossSession(min_epochs_per_cell=8).split(index)) == 9


def test_cells_outside_the_protocols_sessions_are_not_counted() -> None:
    index = _index(per_trial_in={(2, 3): 2})
    assert len(CrossSubject(sessions=[1, 2], min_epochs_per_cell=10).split(index)) == 3
    assert len(WithinSession(test_trials=[4], sessions=[1, 2], min_epochs_per_cell=10).split(index)) == 6


def test_under_skip_a_short_cell_leaves_its_whole_subject_out_with_a_note() -> None:
    index = _index(per_trial_in={(2, 3): 2})
    result = WithinSubjectCrossSession(short_subjects="skip", min_epochs_per_cell=10).split(index)
    assert [fold.fold_id for fold in result] == [f"s{s:02d}_e{e}" for s in (1, 3) for e in (1, 2, 3)]
    assert any("subject 2" in note and "session 3 has 8" in note for note in result.notes)


def test_cross_subject_cross_day_under_skip_drops_the_subject_from_training_too() -> None:
    index = _index(per_trial_in={(2, 3): 2})
    result = CrossSubjectCrossDay(short_subjects="skip", min_epochs_per_cell=10).split(index)
    assert [fold.fold_id for fold in result] == [f"s{s:02d}_e{e}" for s in (1, 3) for e in (1, 2, 3)]
    for fold in result:
        assert 2 not in set(index.subject_id[fold.train].tolist())
    assert any("subject 2" in note for note in result.notes)


def test_skipping_every_subject_is_refused() -> None:
    index = _index(per_trial_in={(1, 1): 2, (2, 1): 2, (3, 1): 2})
    for protocol in (
        WithinSubjectCrossSession(short_subjects="skip", min_epochs_per_cell=10),
        CrossSubjectCrossDay(short_subjects="skip", min_epochs_per_cell=10),
    ):
        with pytest.raises(CapabilityError, match="no fold"):
            protocol.split(index)


# min_epochs_per_cell: before loading, from the declared epochs per trial


@pytest.mark.parametrize("protocol_id", CELL_PROTOCOLS)
def test_a_minimum_no_cell_can_reach_is_refused_before_loading(protocol_id: str, no_loading: None) -> None:
    """Five eligible trials of twelve epochs give every cell exactly 60 epochs."""
    resolved = resolve_spec(_cell_spec(protocol_id, min_epochs_per_cell=61))
    with pytest.raises(CapabilityError, match=r"at most 60 eligible epochs.*subject 1 session 1"):
        plan(resolved)


def test_under_skip_a_minimum_no_cell_can_reach_is_refused_too(no_loading: None) -> None:
    resolved = resolve_spec(_cell_spec("within_subject_cross_session", short_subjects="skip", min_epochs_per_cell=61))
    with pytest.raises(CapabilityError, match="at most 60 eligible epochs"):
        plan(resolved)


@pytest.mark.parametrize("protocol_id", CELL_PROTOCOLS)
def test_the_planning_skeleton_does_not_count_its_rows_as_epochs(protocol_id: str, no_loading: None) -> None:
    """The skeleton has five rows per cell; a minimum of 60 must still plan."""
    planned = plan(resolve_spec(_cell_spec(protocol_id, min_epochs_per_cell=60)))
    assert planned.min_training_rows is not None


def test_a_minimum_the_declared_counts_cannot_decide_is_checked_on_the_loaded_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declared = SyntheticAdapter.capabilities
    monkeypatch.setattr(
        SyntheticAdapter, "capabilities",
        lambda self, root=None: replace(declared(self, root), max_epochs_per_trial=None),
    )
    resolved = resolve_spec(_cell_spec("cross_subject_cross_day", min_epochs_per_cell=61))
    plan(resolved)
    with pytest.raises(CapabilityError, match=re.escape("subject 1 session 1 has 60")):
        run(resolved)


def test_an_index_shaped_like_the_planning_skeleton_is_still_counted_when_split() -> None:
    """One epoch per trial at onset 0 and a single label is the skeleton's shape; outside the plan it is data."""
    loaded = _index(per_trial=1)
    index = replace(loaded, label=np.zeros(loaded.n_epochs, dtype=np.int64))
    assert not index.onset_sec.any() and not index.label.any()
    for protocol in (
        WithinSubjectCrossSession(min_epochs_per_cell=5),
        WithinSession(test_trials=[4], min_epochs_per_cell=5),
        CrossSubject(min_epochs_per_cell=5),
        CrossSubjectCrossDay(min_epochs_per_cell=5),
    ):
        with pytest.raises(CapabilityError, match=re.escape("subject 1 session 1 has 4")):
            protocol.split(index)
        with planning_skeleton():
            assert len(protocol.split(index)) > 0


def test_the_skeleton_mark_is_set_only_inside_its_block_and_survives_an_error() -> None:
    assert not in_planning_skeleton()
    with planning_skeleton():
        assert in_planning_skeleton()
    assert not in_planning_skeleton()
    with pytest.raises(RuntimeError):
        with planning_skeleton():
            raise RuntimeError("inside")
    assert not in_planning_skeleton()


def test_the_plan_marks_the_skeleton_it_splits_and_lays_out(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[bool]] = {"split": [], "layout": []}
    split, layout = CrossSubject.split, ClipOrderPermutation.layout

    def marked_split(self: CrossSubject, index: EpochIndex) -> Any:
        seen["split"].append(in_planning_skeleton())
        return split(self, index)

    def marked_layout(self: ClipOrderPermutation, index: EpochIndex, seed: int) -> Any:
        seen["layout"].append(in_planning_skeleton())
        return layout(self, index, seed)

    monkeypatch.setattr(CrossSubject, "split", marked_split)
    monkeypatch.setattr(ClipOrderPermutation, "layout", marked_layout)
    plan(resolve_spec(_small(
        protocol={"id": "cross_subject"},
        controls={"clip_order_permutation": {"enabled": True}},
        seeds={"model": [42], "control": [1, 2]},
    )))
    assert seen == {"split": [True], "layout": [True, True]}
    assert not in_planning_skeleton()
    assert _skeleton(_capabilities()) is not None
