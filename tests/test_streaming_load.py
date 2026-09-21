"""Recordings are loaded one at a time, because all of SEED does not fit.

At SEED's size the waveform for every recording at once is about 15 GB in
float64, while the features are about 0.3 GB. So the adapter yields one
recording at a time and the feature stage runs per recording; only features
are kept. The seam has to exist now, because adding it later would mean
changing the adapter interface every dataset is written against.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from eegbench.datasets.base import concat_epoch_sets
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import concat_feature_sets
from eegbench.representation.features import DeStft

FS = 200
TRIALS = 3
SECONDS = 4


@pytest.fixture()
def seed_root(tmp_path: Path) -> Path:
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
            savemat(raw / f"{subject}_{date}.mat",
                    {f"xx_eeg{t}": rng.normal(size=(4, SECONDS * FS))
                     for t in range(1, TRIALS + 1)})
            savemat(feat / f"{subject}_{date}.mat",
                    {f"de_LDS{t}": rng.normal(size=(4, SECONDS, 5))
                     for t in range(1, TRIALS + 1)})
    return root


def test_seed_yields_one_epoch_set_per_recording(seed_root: Path) -> None:
    parts = list(SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2).iter_recordings(seed_root))
    assert len(parts) == 4
    for part in parts:
        assert len(np.unique(part.index.subject_id)) == 1
        assert len(np.unique(part.index.session_id)) == 1


def test_concatenating_the_recordings_equals_loading_them_all(seed_root: Path) -> None:
    adapter = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2)
    streamed = concat_epoch_sets(list(adapter.iter_recordings(seed_root)))
    whole = adapter.load(seed_root)
    assert np.array_equal(streamed.x, whole.x)
    assert np.array_equal(streamed.index.subject_id, whole.index.subject_id)
    assert np.array_equal(streamed.index.label, whole.index.label)
    assert streamed.ch_names == whole.ch_names


def test_synthetic_streams_the_same_data_it_loads() -> None:
    adapter = SyntheticAdapter(n_subjects=2, n_sessions=2, n_trials=3, epochs_per_trial=4)
    streamed = concat_epoch_sets(list(adapter.iter_recordings(None)))
    whole = adapter.load(None)
    assert np.array_equal(streamed.x, whole.x)


def test_features_extracted_per_recording_equal_features_extracted_in_one_go() -> None:
    """Per-recording extraction is a memory decision, not a numerical one."""
    adapter = SyntheticAdapter(n_subjects=2, n_sessions=2, n_trials=3, epochs_per_trial=5)
    extractor = DeStft()
    streamed = concat_feature_sets(
        [extractor.extract(part) for part in adapter.iter_recordings(None)]
    )
    whole = extractor.extract(adapter.load(None))
    assert np.array_equal(streamed.x, whole.x)
    assert streamed.band_names == whole.band_names


def test_recording_metadata_survives_the_concatenation(seed_root: Path) -> None:
    adapter = SeedAdapter(n_trials=TRIALS, expected_sessions_per_subject=2)
    streamed = concat_epoch_sets(list(adapter.iter_recordings(seed_root)))
    assert len(streamed.dataset_meta["recordings"]) == 4
