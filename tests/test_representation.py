"""The six cells of the representation layer.

The numerically load-bearing ones are the smoother and the baseline, because
those are the two the old code copied by hand into eighteen and thirty-two
files respectively. The tests below pin them against a straightforward
transcription of the reference recursion, so a rewrite that is faster but not
identical fails here rather than in a headline number.
"""
import numpy as np
import pytest

from eegbench.epochs import EpochIndex, EpochSet, FeatureSet, LabelLevel
from eegbench.registry import REGISTRY
from eegbench.representation.assembly import ContrastLagAssembly, FlattenAssembly
from eegbench.representation.baseline import (
    CausalRunningMean,
    NoBaseline,
    WholeSessionZ,
)
from eegbench.representation.features import DeStft
from eegbench.representation.montage import Montage
from eegbench.representation.smoother import KalmanLocalLevel, NoSmoother
from eegbench.stream import StreamLayout


def reference_kalman(z: np.ndarray, a: float) -> np.ndarray:
    """The recursion as it appears in the source pipeline, transcribed as-is."""
    q = a * a / (1.0 - a)
    out = np.empty_like(z)
    x = z[0].copy()
    p = np.ones_like(z[0])
    for t in range(len(z)):
        if t > 0:
            p = p + q
        k = p / (p + 1.0)
        x = x + k * (z[t] - x)
        p = (1 - k) * p
        out[t] = x
    return out


def _index(n_trials: int = 3, per_trial: int = 5, n_sessions: int = 1) -> EpochIndex:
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


def _features(index: EpochIndex, n_channels: int = 2, n_bands: int = 5) -> FeatureSet:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(index.n_epochs, n_channels, n_bands))
    return FeatureSet(
        index=index,
        x=x,
        ch_names=tuple(f"CH{i}" for i in range(n_channels)),
        band_names=("delta", "theta", "alpha", "beta", "gamma")[:n_bands],
    )


def test_kalman_matches_the_reference_recursion_exactly() -> None:
    index = _index(n_trials=1, per_trial=40)
    features = _features(index)
    layout = StreamLayout.natural(index)
    smoothed = KalmanLocalLevel(alpha=0.05, reset="per_session").apply(features, layout)

    expected = np.empty_like(features.x)
    for channel in range(features.n_channels):
        for band in range(features.n_bands):
            expected[:, channel, band] = reference_kalman(features.x[:, channel, band], 0.05)
    assert np.array_equal(smoothed.x, expected)


def test_kalman_first_output_of_a_segment_equals_its_first_input() -> None:
    """P0 = 1 makes the first gain 0.5 against an estimate seeded at z[0]."""
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    smoothed = KalmanLocalLevel(alpha=0.05, reset="per_trial").apply(features, layout)
    for segment in layout.segments("per_trial"):
        assert np.allclose(smoothed.x[segment[0]], features.x[segment[0]])


def test_kalman_per_trial_reset_differs_from_continuous_after_a_boundary() -> None:
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    reset = KalmanLocalLevel(alpha=0.05, reset="per_trial").apply(features, layout)
    continuous = KalmanLocalLevel(alpha=0.05, reset="per_session").apply(features, layout)
    first_of_second_trial = np.flatnonzero(index.trial_id == 2)[0]
    assert not np.allclose(reset.x[first_of_second_trial], continuous.x[first_of_second_trial])


def test_kalman_follows_the_stream_order_not_the_row_order() -> None:
    index = _index(n_trials=2, per_trial=4)
    features = _features(index)
    order = np.concatenate([np.arange(4, 8), np.arange(0, 4)])
    layout = StreamLayout.from_order(index, order)
    smoothed = KalmanLocalLevel(alpha=0.05, reset="per_session").apply(features, layout)

    expected_stream = np.empty((8, features.n_channels, features.n_bands))
    streamed = features.x[order]
    for channel in range(features.n_channels):
        for band in range(features.n_bands):
            expected_stream[:, channel, band] = reference_kalman(streamed[:, channel, band], 0.05)
    assert np.array_equal(smoothed.x[order], expected_stream)


def test_no_smoother_is_the_identity() -> None:
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    assert np.array_equal(NoSmoother().apply(features, layout).x, features.x)


def test_causal_running_mean_subtracts_the_mean_of_everything_seen_so_far() -> None:
    index = _index(n_trials=1, per_trial=6)
    features = _features(index)
    layout = StreamLayout.natural(index)
    out = CausalRunningMean(reset="per_session").apply(features, layout)
    n = np.arange(1, index.n_epochs + 1).reshape(-1, 1, 1)
    expected = features.x - np.cumsum(features.x, axis=0) / n
    assert np.allclose(out.x, expected)
    assert np.allclose(out.x[0], 0.0)


def test_causal_running_mean_does_not_reset_at_trial_boundaries_by_default() -> None:
    """The reference resets the filter per trial but keeps accumulating the mean."""
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    out = CausalRunningMean().apply(features, layout)
    first_of_second_trial = np.flatnonzero(index.trial_id == 2)[0]
    assert not np.allclose(out.x[first_of_second_trial], 0.0)


def test_whole_session_z_standardises_within_a_recording() -> None:
    index = _index(n_sessions=2)
    features = _features(index)
    layout = StreamLayout.natural(index)
    out = WholeSessionZ().apply(features, layout)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        assert np.allclose(out.x[rows].mean(axis=0), 0.0, atol=1e-12)
        assert np.allclose(out.x[rows].std(axis=0), 1.0, atol=1e-12)


def test_no_baseline_is_the_identity() -> None:
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    assert np.array_equal(NoBaseline().apply(features, layout).x, features.x)


def test_registered_flags_separate_causal_from_fold_safe() -> None:
    whole_session = REGISTRY.get("baseline", "whole_session_z")
    running = REGISTRY.get("baseline", "causal_running_mean")
    assert whole_session.causal is False
    assert whole_session.fold_safe is True
    assert running.causal is True
    assert running.fold_safe is True


def test_flatten_assembly_names_every_column() -> None:
    index = _index(n_trials=1, per_trial=3)
    features = _features(index, n_channels=2, n_bands=5)
    layout = StreamLayout.natural(index)
    design = FlattenAssembly().assemble(features, layout)
    assert design.x.shape == (3, 10)
    assert design.column_names[0] == "CH0.delta"
    assert design.column_names[-1] == "CH1.gamma"


def test_contrast_lag_assembly_width_follows_the_declared_parameters() -> None:
    """62 channels, 5 bands, 4 adjacent contrasts, lags [0, 15] gives 1116."""
    index = _index(n_trials=1, per_trial=20)
    features = _features(index, n_channels=62, n_bands=5)
    layout = StreamLayout.natural(index)
    design = ContrastLagAssembly(
        band_contrasts="adjacent_4", lags_sec=[0, 15], lag_mode="difference"
    ).assemble(features, layout)
    assert design.x.shape == (20, 1116)
    assert design.n_columns == len(design.column_names)


def test_contrast_lag_assembly_builds_adjacent_band_differences() -> None:
    index = _index(n_trials=1, per_trial=4)
    features = _features(index, n_channels=1, n_bands=5)
    layout = StreamLayout.natural(index)
    design = ContrastLagAssembly(
        band_contrasts="adjacent_4", lags_sec=[0], lag_mode="difference"
    ).assemble(features, layout)
    assert design.x.shape == (4, 9)
    assert np.allclose(design.x[:, 5], features.x[:, 0, 0] - features.x[:, 0, 1])
    assert design.column_names[5] == "CH0.delta-theta"


def test_lag_difference_clips_at_the_start_of_the_stream() -> None:
    index = _index(n_trials=1, per_trial=6)
    features = _features(index, n_channels=1, n_bands=2)
    layout = StreamLayout.natural(index)
    design = ContrastLagAssembly(
        band_contrasts="none", lags_sec=[0, 3], lag_mode="difference"
    ).assemble(features, layout)
    base = features.x.reshape(6, 2)
    lagged_rows = np.maximum(np.arange(6) - 3, 0)
    assert np.allclose(design.x[:, :2], base)
    assert np.allclose(design.x[:, 2:], base[lagged_rows] - base)


def test_lag_is_measured_within_a_recording_not_across_recordings() -> None:
    index = _index(n_trials=1, per_trial=4, n_sessions=2)
    features = _features(index, n_channels=1, n_bands=1)
    layout = StreamLayout.natural(index)
    design = ContrastLagAssembly(
        band_contrasts="none", lags_sec=[0, 2], lag_mode="difference"
    ).assemble(features, layout)
    second_recording = layout.stream_rows(1)
    base = features.x.reshape(8, 1)
    expected_first_row = base[second_recording[0]] - base[second_recording[0]]
    assert np.allclose(design.x[second_recording[0], 1:], expected_first_row)


def test_lag_mode_raw_keeps_the_lagged_value_instead_of_the_difference() -> None:
    index = _index(n_trials=1, per_trial=5)
    features = _features(index, n_channels=1, n_bands=1)
    layout = StreamLayout.natural(index)
    design = ContrastLagAssembly(
        band_contrasts="none", lags_sec=[0, 2], lag_mode="raw"
    ).assemble(features, layout)
    base = features.x.reshape(5, 1)
    assert np.allclose(design.x[:, 1:], base[np.maximum(np.arange(5) - 2, 0)])


def test_montage_selects_channels_in_the_declared_order() -> None:
    index = _index(n_trials=1, per_trial=2)
    epochs = EpochSet(
        index=index,
        x=np.arange(2 * 4 * 3).reshape(2, 4, 3).astype(float),
        ch_names=("FP1", "T7", "TP7", "F8"),
    )
    montage = Montage(channels=["T7", "F8"], on_missing="error")
    out = montage.select(epochs)
    assert out.ch_names == ("T7", "F8")
    assert np.array_equal(out.x[:, 0], epochs.x[:, 1])
    assert np.array_equal(out.x[:, 1], epochs.x[:, 3])


def test_montage_names_the_channel_the_recording_does_not_have() -> None:
    index = _index(n_trials=1, per_trial=2)
    epochs = EpochSet(index=index, x=np.zeros((2, 2, 3)), ch_names=("FP1", "T7"))
    with pytest.raises(ValueError, match="FT9"):
        Montage(channels=["T7", "FT9"], on_missing="error").select(epochs)


def test_the_two_glasses_montages_are_not_the_same_four_electrodes() -> None:
    """One electrode apart, and picking the wrong one is not the frozen set."""
    glasses4 = REGISTRY.build("montage", "glasses4")
    glasses4_t7 = REGISTRY.build("montage", "glasses4_t7")
    assert set(glasses4.channels) != set(glasses4_t7.channels)


def test_de_stft_puts_the_power_of_an_alpha_sine_in_the_alpha_band() -> None:
    fs = 200
    t = np.arange(fs) / fs
    signal = np.sin(2 * np.pi * 10.0 * t)
    index = EpochIndex(
        subject_id=np.array([1]), session_id=np.array([1]), trial_id=np.array([1]),
        label=np.array([0]), onset_sec=np.array([0.0]), label_level=LabelLevel.TRIAL,
        fs=float(fs), label_names=("a",),
    )
    epochs = EpochSet(index=index, x=signal.reshape(1, 1, fs), ch_names=("CH0",))
    features = DeStft(win_sec=1.0, hop_sec=1.0, bands="five_standard").extract(epochs)
    assert features.band_names == ("delta", "theta", "alpha", "beta", "gamma")
    assert int(np.argmax(features.x[0, 0])) == 2


def test_de_stft_reproduces_the_reference_recipe_on_a_known_window() -> None:
    """Same scipy call, same band edges, same log constant as the source pipeline."""
    from scipy.signal import stft

    fs = 200
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(1, 1, fs))
    index = EpochIndex(
        subject_id=np.array([1]), session_id=np.array([1]), trial_id=np.array([1]),
        label=np.array([0]), onset_sec=np.array([0.0]), label_level=LabelLevel.TRIAL,
        fs=float(fs), label_names=("a",),
    )
    epochs = EpochSet(index=index, x=signal, ch_names=("CH0",))
    features = DeStft().extract(epochs)

    f, _, z = stft(signal[0], fs=fs, window="hann", nperseg=fs, noverlap=0,
                   boundary=None, padded=False)
    power = np.abs(z) ** 2
    edges = [(1, 4), (4, 8), (8, 14), (14, 31), (31, 51)]
    expected = np.empty(5)
    for j, (lo, hi) in enumerate(edges):
        sel = (f >= lo) & (f <= hi)
        expected[j] = 0.5 * np.log(2 * np.pi * np.e * power[:, sel, :1].mean(axis=1) + 1e-12)[0, 0]
    assert np.allclose(features.x[0, 0], expected)


def test_smoothing_then_baselining_is_not_the_same_as_the_reverse() -> None:
    """A time-varying filter and a running mean do not commute.

    This is why the order of the representation steps is a spec field. The
    design document draws baseline before smoother; the pipeline being
    reproduced smooths first.
    """
    index = _index(n_trials=2, per_trial=30)
    features = _features(index)
    layout = StreamLayout.natural(index)
    smoother = KalmanLocalLevel(alpha=0.05, reset="per_trial")
    baseline = CausalRunningMean(reset="per_session")

    smooth_first = baseline.apply(smoother.apply(features, layout), layout)
    baseline_first = smoother.apply(baseline.apply(features, layout), layout)
    assert not np.allclose(smooth_first.x, baseline_first.x)


def test_band_contrasts_commute_with_the_running_mean_baseline() -> None:
    """Which is why the reference's contrast-then-baseline order is reproducible here.

    The reference forms the band contrasts before removing the baseline, this
    implementation removes the baseline first. Both are linear per column, so
    the design matrix is the same either way.
    """
    index = _index(n_trials=2, per_trial=20)
    features = _features(index, n_channels=3, n_bands=5)
    layout = StreamLayout.natural(index)
    assembler = ContrastLagAssembly(
        band_contrasts="adjacent_4", lags_sec=[0], lag_mode="difference"
    )
    baseline = CausalRunningMean(reset="per_session")

    ours = assembler.assemble(baseline.apply(features, layout), layout)

    pairs = assembler.contrast_pairs(features.n_bands)
    contrasts = np.stack([features.x[:, :, a] - features.x[:, :, b] for a, b in pairs], axis=2)
    widened = features.with_values(
        np.concatenate([features.x, contrasts], axis=2),
        band_names=features.band_names + tuple(f"c{i}" for i in range(len(pairs))),
    )
    reference = ContrastLagAssembly(
        band_contrasts="none", lags_sec=[0], lag_mode="difference"
    ).assemble(baseline.apply(widened, layout), layout)
    assert np.allclose(ours.x, reference.x)


def test_de_stft_can_round_its_output_the_way_a_float32_cache_did() -> None:
    """The reference read its features back out of a float32 cache before smoothing."""
    fs = 200
    rng = np.random.default_rng(5)
    index = EpochIndex(
        subject_id=np.array([1, 1]), session_id=np.array([1, 1]), trial_id=np.array([1, 1]),
        label=np.array([0, 0]), onset_sec=np.array([0.0, 1.0]), label_level=LabelLevel.TRIAL,
        fs=float(fs), label_names=("a",),
    )
    epochs = EpochSet(index=index, x=rng.normal(size=(2, 3, fs)), ch_names=("A", "B", "C"))
    exact = DeStft().extract(epochs)
    rounded = DeStft(store_dtype="float32").extract(epochs)
    assert np.allclose(exact.x, rounded.x, rtol=1e-6)
    assert not np.array_equal(exact.x, rounded.x)
