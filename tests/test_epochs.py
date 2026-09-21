"""The unified epoch representation is the waist of the whole chain.

Everything an adapter produces and everything downstream consumes goes
through these containers, so the invariants they enforce are the ones the
system can rely on without re-checking.
"""
import numpy as np
import pytest

from eegbench.epochs import DesignMatrix, EpochIndex, EpochSet, FeatureSet, LabelLevel


def _index(n_epochs: int = 6, label_level: LabelLevel = LabelLevel.TRIAL) -> EpochIndex:
    return EpochIndex(
        subject_id=np.repeat([1, 2], n_epochs // 2),
        session_id=np.ones(n_epochs, dtype=np.int64),
        trial_id=np.tile([1, 1, 2], n_epochs // 3),
        label=np.tile([0, 0, 1], n_epochs // 3),
        onset_sec=np.arange(n_epochs, dtype=np.float64),
        label_level=label_level,
        fs=200.0,
        label_names=("negative", "neutral"),
    )


def test_index_rejects_mismatched_column_lengths() -> None:
    with pytest.raises(ValueError, match="session_id"):
        EpochIndex(
            subject_id=np.array([1, 1, 2]),
            session_id=np.array([1, 1]),
            trial_id=np.array([1, 2, 1]),
            label=np.array([0, 1, 0]),
            onset_sec=np.array([0.0, 1.0, 2.0]),
            label_level=LabelLevel.TRIAL,
            fs=200.0,
            label_names=("a", "b"),
        )


def test_index_rejects_label_outside_label_names() -> None:
    with pytest.raises(ValueError, match="label_names"):
        EpochIndex(
            subject_id=np.array([1, 1]),
            session_id=np.array([1, 1]),
            trial_id=np.array([1, 2]),
            label=np.array([0, 5]),
            onset_sec=np.array([0.0, 1.0]),
            label_level=LabelLevel.TRIAL,
            fs=200.0,
            label_names=("a", "b"),
        )


def test_trial_level_label_must_be_constant_within_a_trial() -> None:
    """A declared label level is a promise about where the label lives.

    If the label moves inside a trial while claiming to be trial level, the
    shortcut checks downstream are reasoning about the wrong grouping.
    """
    with pytest.raises(ValueError, match="label_level=trial"):
        EpochIndex(
            subject_id=np.array([1, 1, 1]),
            session_id=np.array([1, 1, 1]),
            trial_id=np.array([1, 1, 1]),
            label=np.array([0, 1, 0]),
            onset_sec=np.array([0.0, 1.0, 2.0]),
            label_level=LabelLevel.TRIAL,
            fs=200.0,
            label_names=("a", "b"),
        )


def test_subject_level_label_must_be_constant_within_a_subject() -> None:
    with pytest.raises(ValueError, match="label_level=subject"):
        EpochIndex(
            subject_id=np.array([1, 1, 2]),
            session_id=np.array([1, 2, 1]),
            trial_id=np.array([1, 1, 1]),
            label=np.array([0, 1, 1]),
            onset_sec=np.array([0.0, 1.0, 2.0]),
            label_level=LabelLevel.SUBJECT,
            fs=200.0,
            label_names=("a", "b"),
        )


def test_epoch_level_label_may_vary_anywhere() -> None:
    index = EpochIndex(
        subject_id=np.array([1, 1, 1]),
        session_id=np.array([1, 1, 1]),
        trial_id=np.array([1, 1, 1]),
        label=np.array([0, 1, 0]),
        onset_sec=np.array([0.0, 1.0, 2.0]),
        label_level=LabelLevel.EPOCH,
        fs=200.0,
        label_names=("a", "b"),
    )
    assert index.n_epochs == 3


def test_epoch_set_rejects_channel_count_that_disagrees_with_names() -> None:
    index = _index()
    with pytest.raises(ValueError, match="ch_names"):
        EpochSet(index=index, x=np.zeros((6, 3, 200)), ch_names=("FP1", "FP2"))


def test_epoch_set_rejects_epoch_count_that_disagrees_with_index() -> None:
    index = _index()
    with pytest.raises(ValueError, match="n_epochs"):
        EpochSet(index=index, x=np.zeros((5, 2, 200)), ch_names=("FP1", "FP2"))


def test_feature_set_carries_band_names_and_shape() -> None:
    index = _index()
    features = FeatureSet(
        index=index,
        x=np.zeros((6, 2, 5)),
        ch_names=("FP1", "FP2"),
        band_names=("delta", "theta", "alpha", "beta", "gamma"),
    )
    assert features.n_channels == 2
    assert features.n_bands == 5


def test_design_matrix_column_names_must_match_width() -> None:
    index = _index()
    with pytest.raises(ValueError, match="column_names"):
        DesignMatrix(index=index, x=np.zeros((6, 4)), column_names=("a", "b"))


def test_index_select_keeps_columns_aligned() -> None:
    index = _index()
    keep = np.array([0, 2, 4])
    sub = index.select(keep)
    assert sub.n_epochs == 3
    assert np.array_equal(sub.subject_id, index.subject_id[keep])
    assert np.array_equal(sub.trial_id, index.trial_id[keep])
    assert sub.label_names == index.label_names


def test_epoch_set_select_slices_data_and_index_together() -> None:
    index = _index()
    epochs = EpochSet(index=index, x=np.arange(6 * 2 * 4).reshape(6, 2, 4).astype(float),
                      ch_names=("FP1", "FP2"))
    keep = np.array([1, 3])
    sub = epochs.select(keep)
    assert sub.x.shape == (2, 2, 4)
    assert np.array_equal(sub.x, epochs.x[keep])
    assert np.array_equal(sub.index.onset_sec, index.onset_sec[keep])
