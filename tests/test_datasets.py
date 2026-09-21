"""Dataset adapters.

The SEED adapter is exercised against a miniature tree in the real layout
rather than against the real recordings, which are not on this machine. That
covers the parts of the adapter that are actually adapter logic: session index
from recording dates, the fixed label table, trial lengths taken from the
shipped features, and the epoching. It does not cover the real data's quirks,
and the adapter says so when the data is missing.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from eegbench.capabilities import Capabilities
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import LabelLevel

FS = 200
TRIALS = 3
SECONDS = 4


@pytest.fixture()
def seed_root(tmp_path: Path) -> Path:
    """Two subjects, two recording dates each, in SEED's own layout."""
    root = tmp_path / "SEED_EEG"
    raw = root / "Preprocessed_EEG"
    feat = root / "ExtractedFeatures_1s"
    raw.mkdir(parents=True)
    feat.mkdir(parents=True)
    (tmp_path / "channel_62_pos.locs").write_text(
        "\n".join(f"{i + 1}\t0.0\t0.0\tCH{i}" for i in range(4)) + "\n", encoding="utf-8"
    )
    rng = np.random.default_rng(0)
    for subject in (1, 2):
        for date in ("20131027", "20131030"):
            raw_payload = {
                f"xx_eeg{t}": rng.normal(size=(4, SECONDS * FS)) for t in range(1, TRIALS + 1)
            }
            savemat(raw / f"{subject}_{date}.mat", raw_payload)
            feat_payload = {
                f"de_LDS{t}": rng.normal(size=(4, SECONDS, 5)) for t in range(1, TRIALS + 1)
            }
            savemat(feat / f"{subject}_{date}.mat", feat_payload)
    return root


def test_seed_capabilities_are_read_from_the_file_tree(seed_root: Path) -> None:
    adapter = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2)
    capabilities = adapter.capabilities(seed_root)
    assert isinstance(capabilities, Capabilities)
    assert capabilities.n_subjects == 2
    assert capabilities.session_ids == (1, 2)
    assert capabilities.label_level is LabelLevel.TRIAL
    assert capabilities.cross_day is True


def test_seed_session_index_follows_recording_date_not_file_order(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).load(seed_root)
    first_session = epochs.index.session_id == 1
    dates = {
        row["date"]
        for row in epochs.dataset_meta["recordings"]
        if row["session_id"] == 1
    }
    assert dates == {"20131027"}
    assert first_session.sum() == 2 * TRIALS * SECONDS


def test_seed_uses_the_shipped_feature_length_as_the_trial_length(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).load(seed_root)
    per_trial = np.bincount(epochs.index.trial_id)[1:]
    assert set(per_trial.tolist()) == {2 * 2 * SECONDS}


def test_seed_epochs_are_one_second_of_waveform(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).load(seed_root)
    assert epochs.n_samples == FS
    assert epochs.index.fs == FS
    assert epochs.n_channels == 4
    assert epochs.ch_names == ("CH0", "CH1", "CH2", "CH3")


def test_seed_onset_is_seconds_since_the_clip_started(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).load(seed_root)
    first_trial = np.flatnonzero(
        (epochs.index.subject_id == 1)
        & (epochs.index.session_id == 1)
        & (epochs.index.trial_id == 1)
    )
    assert np.array_equal(epochs.index.onset_sec[first_trial], np.arange(SECONDS, dtype=float))


def test_seed_label_table_is_the_published_one() -> None:
    adapter = SeedAdapter()
    assert adapter.label_names == ("negative", "neutral", "positive")
    assert adapter.trial_labels[:5] == (2, 1, 0, 0, 1)
    assert len(adapter.trial_labels) == 15


def test_seed_labels_are_constant_within_a_trial(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).load(seed_root)
    for trial in np.unique(epochs.index.trial_id):
        rows = epochs.index.trial_id == trial
        assert len(np.unique(epochs.index.label[rows])) == 1


def test_seed_subject_and_session_subsets_are_honoured(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2, subjects=[2], sessions=[2]).load(seed_root)
    assert set(np.unique(epochs.index.subject_id).tolist()) == {2}
    assert set(np.unique(epochs.index.session_id).tolist()) == {2}


def test_seed_says_what_is_missing_when_the_data_is_not_there(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        SeedAdapter().load(tmp_path / "nowhere")
    message = str(excinfo.value)
    assert "Preprocessed_EEG" in message
    assert "nowhere" in message


def test_seed_records_a_checksum_of_every_file_it_read(seed_root: Path) -> None:
    epochs = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).load(seed_root)
    recordings = epochs.dataset_meta["recordings"]
    assert len(recordings) == 4
    assert all(len(row["sha256"]) == 64 for row in recordings)


def test_synthetic_adapter_produces_the_declared_shape() -> None:
    epochs = SyntheticAdapter(
        n_subjects=3, n_sessions=2, n_trials=4, epochs_per_trial=6, n_channels=5
    ).load(None)
    assert epochs.index.n_epochs == 3 * 2 * 4 * 6
    assert epochs.n_channels == 5
    assert epochs.n_samples == 200


def test_synthetic_adapter_is_deterministic_given_its_seed() -> None:
    a = SyntheticAdapter(seed=7).load(None)
    b = SyntheticAdapter(seed=7).load(None)
    assert np.array_equal(a.x, b.x)


def test_synthetic_adapter_carries_a_label_signal_worth_detecting() -> None:
    """A synthetic run has to be able to beat chance, or it proves nothing."""
    epochs = SyntheticAdapter(n_subjects=2, n_trials=6, effect_size=1.0).load(None)
    power = (epochs.x ** 2).mean(axis=(1, 2))
    by_class = [power[epochs.index.label == c].mean() for c in np.unique(epochs.index.label)]
    assert max(by_class) > min(by_class)


def test_synthetic_adapter_can_place_the_label_at_a_declared_level() -> None:
    epochs = SyntheticAdapter(label_level="subject", n_subjects=4).load(None)
    assert epochs.index.label_level is LabelLevel.SUBJECT
    for subject in np.unique(epochs.index.subject_id):
        rows = epochs.index.subject_id == subject
        assert len(np.unique(epochs.index.label[rows])) == 1


def test_synthetic_capabilities_match_what_it_generates() -> None:
    adapter = SyntheticAdapter(n_subjects=4, n_sessions=3)
    capabilities = adapter.capabilities(None)
    assert capabilities.n_subjects == 4
    assert capabilities.session_ids == (1, 2, 3)
    assert set(capabilities.sessions_per_subject.values()) == {3}
    assert capabilities.recordings == tuple(
        (subject, session) for subject in range(1, 5) for session in range(1, 4)
    )
