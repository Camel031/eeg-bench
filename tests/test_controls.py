"""Controls, starting with the clip-order permutation.

The source pipeline had three seed conventions for this one control (subject
number, fixed 7, fixed 11) and two variants (permute all fifteen clips, or pin
the calibration clip first and permute the other fourteen), spread across
fifteen files. Here the variant and the draw scope are parameters, the seed
comes from the seed list, and the legacy draw sequence is kept available so a
historical number can be reproduced exactly.
"""
import numpy as np

from eegbench.controls.clip_order import ClipOrderPermutation
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.stream import StreamLayout


def _index(n_subjects: int = 2, n_sessions: int = 2, n_trials: int = 5,
           per_trial: int = 3) -> EpochIndex:
    subject, session, trial, onset, label = [], [], [], [], []
    for s in range(1, n_subjects + 1):
        for e in range(1, n_sessions + 1):
            for t in range(1, n_trials + 1):
                for k in range(per_trial):
                    subject.append(s)
                    session.append(e)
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
        hop_sec=1.0,
    )


def _trial_order(index: EpochIndex, layout: StreamLayout, subject: int, session: int) -> list[int]:
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        if index.subject_id[rows[0]] == subject and index.session_id[rows[0]] == session:
            return list(dict.fromkeys(index.trial_id[rows].tolist()))
    raise AssertionError("recording not found")


def test_calibration_first_variant_streams_the_calibration_clip_first() -> None:
    index = _index()
    layout = ClipOrderPermutation(
        enabled=True, variant="calibration_first", calibration_trial=2
    ).layout(index, seed=11)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        assert index.trial_id[rows[0]] == 2


def test_uniform_variant_may_put_any_clip_first() -> None:
    index = _index(n_subjects=8, n_sessions=1)
    layout = ClipOrderPermutation(enabled=True, variant="uniform").layout(index, seed=11)
    firsts = {int(index.trial_id[layout.stream_rows(int(r))[0]]) for r in layout.recordings}
    assert len(firsts) > 1


def test_epochs_inside_a_clip_keep_their_time_order() -> None:
    index = _index()
    layout = ClipOrderPermutation(enabled=True).layout(index, seed=11)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        for trial in np.unique(index.trial_id[rows]):
            onsets = index.onset_sec[rows][index.trial_id[rows] == trial]
            assert np.array_equal(onsets, np.sort(onsets))


def test_the_same_seed_gives_the_same_order() -> None:
    index = _index()
    control = ClipOrderPermutation(enabled=True)
    assert np.array_equal(control.layout(index, seed=11).order, control.layout(index, seed=11).order)


def test_a_different_seed_gives_a_different_order() -> None:
    index = _index(n_trials=8)
    control = ClipOrderPermutation(enabled=True)
    assert not np.array_equal(control.layout(index, seed=11).order, control.layout(index, seed=7).order)


def test_per_recording_orders_do_not_depend_on_which_other_recordings_were_loaded() -> None:
    """Rerunning one subject alone must give that subject the order it had in the full run."""
    full = _index(n_subjects=3, n_sessions=1, n_trials=6)
    subset = full.select(np.flatnonzero(full.subject_id != 1))
    control = ClipOrderPermutation(enabled=True, rng_scope="per_recording")
    assert _trial_order(full, control.layout(full, seed=11), 2, 1) == _trial_order(
        subset, control.layout(subset, seed=11), 2, 1
    )


def test_global_walk_orders_do_depend_on_the_walk() -> None:
    """Which is why the runner warns when the legacy walk is used on a subset."""
    full = _index(n_subjects=3, n_sessions=1, n_trials=6)
    subset = full.select(np.flatnonzero(full.subject_id != 1))
    control = ClipOrderPermutation(enabled=True, rng_scope="global_walk")
    assert _trial_order(full, control.layout(full, seed=11), 2, 1) != _trial_order(
        subset, control.layout(subset, seed=11), 2, 1
    )


def test_one_generator_is_drawn_across_recordings_in_the_global_walk() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=6)
    layout = ClipOrderPermutation(enabled=True, rng_scope="global_walk").layout(index, seed=11)
    orders = [
        tuple(dict.fromkeys(index.trial_id[layout.stream_rows(int(r))].tolist()))
        for r in layout.recordings
    ]
    assert len(set(orders)) > 1


def test_the_global_walk_matches_the_reference_draw_sequence() -> None:
    """Pinned against the legacy generator the source pipeline uses."""
    index = _index(n_subjects=1, n_sessions=2, n_trials=5)
    layout = ClipOrderPermutation(
        enabled=True, variant="calibration_first", calibration_trial=2, rng_scope="global_walk"
    ).layout(index, seed=11)
    rng = np.random.RandomState(11)
    expected = [[2] + list(rng.permutation([t for t in range(1, 6) if t != 2])) for _ in range(2)]
    seen = [
        list(dict.fromkeys(index.trial_id[layout.stream_rows(int(r))].tolist()))
        for r in layout.recordings
    ]
    assert seen == expected


def test_a_disabled_control_leaves_the_natural_order() -> None:
    index = _index()
    layout = ClipOrderPermutation(enabled=False).layout(index, seed=11)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        assert np.array_equal(index.trial_id[rows], np.sort(index.trial_id[rows]))
