"""Streaming order and reset segments.

A causal step is defined relative to an order, and that order is not always
the order the rows sit in: the clip-order control reorders whole trials inside
a recording, and every causal step downstream has to follow that stream. The
old code carried this as a per-script `STREAM[k]` dict; here it is one object
that the transforms ask for segments.
"""
import numpy as np
import pytest

from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.stream import StreamLayout


def _index(n_trials: int = 3, per_trial: int = 4, n_sessions: int = 2) -> EpochIndex:
    subject, session, trial, onset, label = [], [], [], [], []
    for s in range(1, n_sessions + 1):
        for t in range(1, n_trials + 1):
            for k in range(per_trial):
                subject.append(1)
                session.append(s)
                trial.append(t)
                onset.append(float(k))
                label.append(t % 2)
    return EpochIndex(
        subject_id=np.array(subject),
        session_id=np.array(session),
        trial_id=np.array(trial),
        label=np.array(label),
        onset_sec=np.array(onset),
        label_level=LabelLevel.TRIAL,
        fs=200.0,
        label_names=("a", "b"),
    )


def test_natural_order_streams_each_recording_in_time_order() -> None:
    index = _index()
    layout = StreamLayout.natural(index)
    rows = layout.stream_rows(0)
    assert np.array_equal(index.session_id[rows], np.ones(12, dtype=np.int64))
    assert np.array_equal(index.trial_id[rows], np.repeat([1, 2, 3], 4))
    assert np.array_equal(index.onset_sec[rows], np.tile([0.0, 1.0, 2.0, 3.0], 3))


def test_recordings_are_split_by_subject_and_session() -> None:
    layout = StreamLayout.natural(_index())
    assert layout.n_recordings == 2
    assert sum(len(layout.stream_rows(r)) for r in layout.recordings) == 24


def test_per_session_reset_gives_one_segment_per_recording() -> None:
    layout = StreamLayout.natural(_index())
    segments = layout.segments("per_session")
    assert len(segments) == 2
    assert all(len(segment) == 12 for segment in segments)


def test_per_trial_reset_gives_one_segment_per_trial() -> None:
    layout = StreamLayout.natural(_index())
    segments = layout.segments("per_trial")
    assert len(segments) == 6
    assert all(len(segment) == 4 for segment in segments)


def test_per_trial_segments_follow_the_permuted_stream_not_the_row_order() -> None:
    """Reordering trials must not silently splice two trials into one segment."""
    index = _index(n_trials=3, per_trial=4, n_sessions=1)
    order = np.concatenate([np.arange(8, 12), np.arange(0, 4), np.arange(4, 8)])
    layout = StreamLayout.from_order(index, order)
    segments = layout.segments("per_trial")
    assert [int(index.trial_id[segment[0]]) for segment in segments] == [3, 1, 2]
    assert all(len(np.unique(index.trial_id[segment])) == 1 for segment in segments)


def test_unknown_reset_policy_is_refused() -> None:
    layout = StreamLayout.natural(_index())
    with pytest.raises(ValueError, match="per_trial"):
        layout.segments("per_clip")


def test_order_must_be_a_permutation_of_every_row() -> None:
    index = _index()
    with pytest.raises(ValueError, match="permutation"):
        StreamLayout.from_order(index, np.arange(10))


def test_order_may_not_move_rows_between_recordings() -> None:
    """A stream is a recording; interleaving two recordings is not a stream."""
    index = _index(n_trials=2, per_trial=2, n_sessions=2)
    order = np.array([0, 4, 1, 5, 2, 6, 3, 7])
    with pytest.raises(ValueError, match="recording"):
        StreamLayout.from_order(index, order)
