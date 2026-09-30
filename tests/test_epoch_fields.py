"""Stimulus ids and session onsets travel with every epoch, and nothing else moves because of them.

stimulus_id says which stimulus an epoch belongs to (by default its trial id),
so the replayed-stimulus warning compares stimuli rather than trial numbers.
session_onset_sec says when the epoch starts within its session recording,
NaN where the adapter cannot know it. Both are index columns: they survive
selection, concatenation and the feature cache, and they change neither the
record rows nor the numbers of the adapters that do not set them.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.cache import FeatureCache
from eegbench.controls.clip_order import ClipOrderPermutation
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel, concat_indexes
from eegbench.protocols.base import Fold
from eegbench.runner import run
from eegbench.shortcuts import shortcut_report, split_ordering_controls
from eegbench.spec import resolve_spec

STEPS = ["baseline 'causal_running_mean'"]


def _index(
    trial_id: list[int],
    *,
    session_id: list[int] | None = None,
    stimulus_id: list[str] | None = None,
    session_onset_sec: list[float] | None = None,
) -> EpochIndex:
    n = len(trial_id)
    return EpochIndex(
        subject_id=np.ones(n, dtype=np.int64),
        session_id=np.asarray(session_id if session_id is not None else [1] * n),
        trial_id=np.asarray(trial_id),
        label=np.zeros(n, dtype=np.int64),
        onset_sec=np.zeros(n),
        label_level=LabelLevel.TRIAL,
        fs=100.0,
        label_names=("a", "b"),
        stimulus_id=None if stimulus_id is None else np.asarray(stimulus_id),
        session_onset_sec=None if session_onset_sec is None else np.asarray(session_onset_sec, dtype=float),
    )


def test_stimulus_id_defaults_to_the_trial_id_written_as_text() -> None:
    index = _index([3, 3, 12])
    assert index.stimulus_id.dtype.kind == "U"
    assert index.stimulus_id.tolist() == ["3", "3", "12"]


def test_integer_stimulus_ids_are_kept_as_text() -> None:
    index = _index([1, 2], stimulus_id=np.array([7, 8]))
    assert index.stimulus_id.tolist() == ["7", "8"]


def test_session_onset_defaults_to_unknown_as_nan() -> None:
    index = _index([1, 1])
    assert index.session_onset_sec.dtype == np.float64
    assert np.isnan(index.session_onset_sec).all()


def test_selection_keeps_the_stimulus_and_session_onset_columns() -> None:
    index = _index([1, 2, 3], stimulus_id=["x", "y", "z"], session_onset_sec=[0.0, 4.0, np.nan])
    sub = index.select(np.array([2, 0]))
    assert sub.stimulus_id.tolist() == ["z", "x"]
    assert np.array_equal(sub.session_onset_sec, [np.nan, 0.0], equal_nan=True)


def test_concatenation_keeps_the_stimulus_and_session_onset_columns() -> None:
    first = _index([1, 2], stimulus_id=["EyesClosed_pre", "EyesOpen_pre"], session_onset_sec=[0.0, 8.0])
    second = _index([1], session_id=[2])
    joined = concat_indexes([first, second])
    assert joined.stimulus_id.tolist() == ["EyesClosed_pre", "EyesOpen_pre", "1"]
    assert np.array_equal(joined.session_onset_sec, [0.0, 8.0, np.nan], equal_nan=True)


def test_a_dataclass_replace_keeps_the_new_columns() -> None:
    index = _index([1, 2], stimulus_id=["x", "y"], session_onset_sec=[1.0, 2.0])
    relabelled = replace(index, label=np.array([1, 0]))
    assert relabelled.stimulus_id.tolist() == ["x", "y"]
    assert relabelled.session_onset_sec.tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"stimulus_id": ["x"]}, "stimulus_id has length 1", id="stimulus-length"),
        pytest.param({"session_onset_sec": [0.0]}, "session_onset_sec has length 1", id="onset-length"),
        pytest.param({"stimulus_id": ["x", ""]}, "empty stimulus id", id="empty-stimulus"),
        pytest.param({"stimulus_id": [1.5, 2.5]}, "stimulus_id must hold text or integers", id="float-stimulus"),
        pytest.param({"session_onset_sec": [0.0, -1.0]}, "session_onset_sec", id="negative-onset"),
        pytest.param({"session_onset_sec": [0.0, np.inf]}, "session_onset_sec", id="infinite-onset"),
    ],
)
def test_malformed_stimulus_or_session_onset_columns_are_refused(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _index([1, 2], **kwargs)


def test_the_feature_cache_stores_and_restores_the_new_columns(tmp_path: Path) -> None:
    index = _index([1, 2, 2], stimulus_id=["clip_a", "clip_b", "clip_b"], session_onset_sec=[0.0, np.nan, 12.5])
    features = FeatureSet(index=index, x=np.arange(6.0).reshape(3, 2, 1), ch_names=("C1", "C2"), band_names=("b",))
    cache = FeatureCache(tmp_path)
    cache.save("entry", features, {"montage": {}})
    loaded, extras = cache.load("entry")
    assert loaded.index.stimulus_id.tolist() == ["clip_a", "clip_b", "clip_b"]
    assert np.array_equal(loaded.index.session_onset_sec, [0.0, np.nan, 12.5], equal_nan=True)
    assert np.array_equal(loaded.x, features.x)
    assert extras == {"montage": {}}


def test_a_cache_entry_written_without_the_new_columns_is_computed_again(tmp_path: Path) -> None:
    index = _index([1, 2])
    features = FeatureSet(index=index, x=np.zeros((2, 1, 1)), ch_names=("C1",), band_names=("b",))
    cache = FeatureCache(tmp_path)
    cache.save("entry", features, {"montage": {}})
    arrays = tmp_path / "features" / "entry.npz"
    with np.load(arrays) as stored:
        old = {name: stored[name] for name in stored.files if name not in ("stimulus_id", "session_onset_sec")}
    np.savez(arrays, **old)
    assert cache.load("entry") is None


def test_the_cache_key_names_the_entry_format(monkeypatch: pytest.MonkeyPatch) -> None:
    import eegbench.cache as cache_module

    sections = {"dataset": {"id": "d"}, "montage": {"id": "m"}, "features": {"id": "f"}}
    current = FeatureCache(None).key(sections, "manifest", {})
    assert cache_module.FEATURE_CACHE_FORMAT == 3
    monkeypatch.setattr(cache_module, "FEATURE_CACHE_FORMAT", 2)
    assert FeatureCache(None).key(sections, "manifest", {}) != current


def _two_session_folds(n_per_session: int) -> list[Fold]:
    rows = np.arange(2 * n_per_session)
    return [Fold(fold_id="f1", train=rows[:n_per_session], test=rows[n_per_session:])]


def test_trial_ids_repeating_with_different_stimuli_give_no_replay_warning() -> None:
    index = _index(
        [1, 2, 1, 2], session_id=[1, 1, 2, 2], stimulus_id=["s1_a", "s1_b", "s2_a", "s2_b"],
    )
    report = shortcut_report(index, _two_session_folds(2), stream_steps=STEPS, repeated_stimuli=True)
    assert not any("replays the same stimuli" in warning for warning in report.warnings)


def test_different_trial_ids_replaying_one_stimulus_give_the_replay_warning() -> None:
    index = _index([1, 2, 3, 4], session_id=[1, 1, 2, 2], stimulus_id=["a", "b", "a", "b"])
    report = shortcut_report(index, _two_session_folds(2), stream_steps=STEPS, repeated_stimuli=True)
    assert any("same stimulus ids appear in train and test" in warning for warning in report.warnings)


def test_by_default_the_replay_warning_follows_the_trial_ids_as_before() -> None:
    shared = _index([1, 2, 1, 2], session_id=[1, 1, 2, 2])
    disjoint = _index([1, 2, 3, 4], session_id=[1, 1, 2, 2])

    def warned(index: EpochIndex) -> bool:
        report = shortcut_report(index, _two_session_folds(2), stream_steps=STEPS, repeated_stimuli=True)
        return any("replays the same stimuli" in warning for warning in report.warnings)

    assert warned(shared)
    assert not warned(disjoint)


def test_an_enabled_control_whose_variant_keeps_the_order_is_reported_as_enabled() -> None:
    index = _index([1, 2, 1, 2], session_id=[1, 1, 2, 2])
    report = shortcut_report(
        index, _two_session_folds(2), stream_steps=STEPS, repeated_stimuli=True,
        order_keeping_controls=["clip_order_permutation"],
    )
    text = " ".join(report.warnings)
    assert "clip_order_permutation is enabled but its variant keeps the positional order" in text
    assert "is not enabled" not in text


def test_without_any_ordering_control_the_warning_still_says_it_is_not_enabled() -> None:
    index = _index([1, 2, 1, 2], session_id=[1, 1, 2, 2])
    report = shortcut_report(
        index, _two_session_folds(2), stream_steps=STEPS, repeated_stimuli=True, order_keeping_controls=[],
    )
    assert any("control exists to break it and is not enabled" in warning for warning in report.warnings)


def test_a_caller_that_does_not_name_order_keeping_controls_gets_wording_true_either_way() -> None:
    """Without the list the report cannot tell a disabled control from a fixed-order variant, so it claims neither."""
    index = _index([1, 2, 1, 2], session_id=[1, 1, 2, 2])
    report = shortcut_report(index, _two_session_folds(2), stream_steps=STEPS, repeated_stimuli=True)
    text = " ".join(report.warnings)
    assert "no enabled control breaks it" in text
    assert "any variant but calibration_first_fixed" in text
    assert "is not enabled" not in text


def test_the_enabled_ordering_controls_are_split_by_whether_their_variant_breaks_the_order() -> None:
    def split(**params: Any) -> tuple[list[str], list[str]]:
        return split_ordering_controls({"clip_order_permutation": ClipOrderPermutation(**params)})

    assert split(enabled=True, variant="calibration_first_fixed") == ([], ["clip_order_permutation"])
    assert split(enabled=True, variant="calibration_first") == (["clip_order_permutation"], [])
    assert split(enabled=True, variant="uniform") == (["clip_order_permutation"], [])
    assert split(enabled=False, variant="uniform") == ([], [])
    assert split_ordering_controls({"unrelated": object()}) == ([], [])


def test_the_split_controls_give_the_order_keeping_wording_when_passed_on() -> None:
    breaking, keeping = split_ordering_controls(
        {"clip_order_permutation": ClipOrderPermutation(enabled=True, variant="calibration_first_fixed")}
    )
    index = _index([1, 2, 1, 2], session_id=[1, 1, 2, 2])
    report = shortcut_report(
        index, _two_session_folds(2), positional_controls=breaking, order_keeping_controls=keeping,
        stream_steps=STEPS, repeated_stimuli=True,
    )
    text = " ".join(report.warnings)
    assert "clip_order_permutation is enabled but its variant keeps the positional order" in text


def test_a_run_with_the_fixed_order_variant_does_not_record_the_control_as_disabled() -> None:
    record = run(resolve_spec(synthetic_spec(
        dataset={"n_subjects": 2, "n_trials": 4, "epochs_per_trial": 6, "n_channels": 2, "repeated_stimuli": True},
        model={"id": "random_forest", "n_estimators": 3},
        protocol={"id": "within_subject_cross_session"},
        controls={
            "clip_order_permutation": {"enabled": True, "variant": "calibration_first_fixed", "calibration_trial": 1}
        },
        seeds={"model": [42], "control": [11]},
    )))
    replay = [warning for warning in record.warnings if "replays the same stimuli" in warning]
    assert len(replay) == 1
    assert "carry state along the stream" in replay[0]
    assert "clip_order_permutation is enabled but its variant keeps the positional order" in replay[0]
    assert "is not enabled" not in replay[0]


def test_a_run_without_an_ordering_control_records_that_the_control_is_not_enabled() -> None:
    record = run(resolve_spec(synthetic_spec(
        dataset={"n_subjects": 2, "n_trials": 4, "epochs_per_trial": 6, "n_channels": 2, "repeated_stimuli": True},
        model={"id": "random_forest", "n_estimators": 3},
        protocol={"id": "within_subject_cross_session"},
    )))
    replay = [warning for warning in record.warnings if "replays the same stimuli" in warning]
    assert len(replay) == 1
    assert "the clip_order_permutation control exists to break it and is not enabled" in replay[0]


def test_record_rows_keep_their_columns_when_the_adapter_sets_no_new_field() -> None:
    record = run(resolve_spec(synthetic_spec(
        dataset={"n_subjects": 2, "n_trials": 3, "epochs_per_trial": 4, "n_channels": 2},
        model={"id": "random_forest", "n_estimators": 3},
    )))
    columns = set().union(*(fold.rows.keys() for fold in record.folds))
    assert columns == {"onset_sec", "score", "scored", "session_id", "subject_id", "trial_id", "y_pred", "y_true"}
