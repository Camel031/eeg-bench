"""The five baselines of component batch 1, pinned against the old scripts.

causal_warmup_z and ewma_z must equal a transcription of the old loops bit for
bit in float64 (the source pipeline exp01 realtime_norm.py `_causal`, exp05
ewma_sweep.py `ewma`). calibration_reference must equal the old calib60 and
neutral-baseline schemes. feature_car and reference_channel must equal the old
car, diff_ref and ratio_ref formulas, with the reference channel fixed. A
later row must never change an earlier output of a causal step. Every data
mismatch is refused before loading when the dataset declares enough to tell,
and otherwise when the step is applied.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY
from eegbench.representation.baseline import (
    CalibrationReference,
    CausalWarmupZ,
    EwmaZ,
    FeatureCar,
    ReferenceChannel,
)
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout

WARM = 20


def old_causal(block: np.ndarray, warm: int = WARM, floor: float = 1e-6) -> np.ndarray:
    """the source pipeline exp01 realtime_norm.py `_causal`, transcribed as-is; floor is its 1e-6 made a parameter."""
    n = np.arange(1, len(block) + 1)[:, None, None]
    cs = np.cumsum(block, 0)
    mu = cs / n
    var = np.cumsum(block ** 2, 0) / n - mu ** 2
    sd = np.sqrt(np.maximum(var, 0))
    out = (block - mu) / np.where(sd < floor, 1.0, sd)
    out[:warm] = 0.0
    return out


def old_ewma(b: np.ndarray, half: float, warm: int = WARM, floor: float = 1e-6) -> np.ndarray:
    """the source pipeline exp05 ewma_sweep.py `ewma`, transcribed as-is; the half life is in rows, floor is its 1e-6."""
    a = 1.0 - 2.0 ** (-1.0 / half)
    m = b[0].copy()
    v = np.zeros_like(m)
    out = np.empty_like(b)
    for t in range(len(b)):
        diff = b[t] - m
        m = m + a * diff
        v = (1 - a) * (v + a * diff * diff)
        sd = np.sqrt(v)
        out[t] = (b[t] - m) / np.where(sd < floor, 1.0, sd)
    out[:warm] = 0.0
    return out


def old_calib(block: np.ndarray, n: int = 60, floor: float = 1e-8) -> np.ndarray:
    """the source pipeline exp01 realtime_norm.py `_calib`, transcribed as-is; floor is its 1e-8 made a parameter."""
    mu, sd = block[:n].mean(0), block[:n].std(0)
    return (block - mu) / np.where(sd < floor, 1.0, sd)


def old_trial_base(trials: list[int], use_sd: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """the source pipeline exp08 neutral_baseline.py `trial_base`, transcribed as-is."""

    def fn(b: np.ndarray, t: np.ndarray) -> np.ndarray:
        m = np.isin(t, trials)
        mu = b[m].mean(0)
        if not use_sd:
            return b - mu
        sd = b[m].std(0)
        return (b - mu) / np.where(sd < 1e-8, 1.0, sd)

    return fn


def _index(
    n_sessions: int = 1,
    n_trials: int = 3,
    per_trial: int = 30,
    hop: float = 1.0,
    missing: tuple[tuple[int, int], ...] = (),
) -> EpochIndex:
    """One subject, rows in natural order; `missing` lists (session, trial) pairs left out."""
    rows = [
        (session, trial, k)
        for session in range(1, n_sessions + 1)
        for trial in range(1, n_trials + 1)
        if (session, trial) not in missing
        for k in range(per_trial)
    ]
    columns = np.array(rows, dtype=np.int64)
    return EpochIndex(
        subject_id=np.ones(len(rows), dtype=np.int64),
        session_id=columns[:, 0],
        trial_id=columns[:, 1],
        label=columns[:, 1] % 2,
        onset_sec=columns[:, 2] * hop,
        label_level=LabelLevel.TRIAL,
        fs=200.0,
        label_names=("a", "b"),
        hop_sec=hop,
    )


def _features(index: EpochIndex, n_channels: int = 3, n_bands: int = 5, seed: int = 0) -> FeatureSet:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=2.0, scale=1.5, size=(index.n_epochs, n_channels, n_bands))
    x += np.linspace(0.0, 3.0, index.n_epochs).reshape(-1, 1, 1)
    if n_channels > 1:
        x[:, 0, 0] = 3.7  # a constant feature exercises the deviation floor
    return FeatureSet(
        index=index,
        x=x,
        ch_names=tuple(f"CH{i}" for i in range(n_channels)),
        band_names=tuple(f"b{i}" for i in range(n_bands)),
    )


def _trial_order(index: EpochIndex, trials: list[int]) -> StreamLayout:
    """Every recording streamed with its trials in the given order, time order kept inside a trial."""
    key = index.recording_key()
    order = [
        row
        for recording in np.unique(key)
        for trial in trials
        for row in np.flatnonzero((key == recording) & (index.trial_id == trial))
    ]
    return StreamLayout.from_order(index, order)


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


# causal_warmup_z


def test_causal_warmup_z_equals_the_old_causal_loop_bit_for_bit() -> None:
    index = _index(n_sessions=2)
    features = _features(index)
    layout = StreamLayout.natural(index)
    out = CausalWarmupZ().apply(features, layout)
    expected = np.empty_like(features.x)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        expected[rows] = old_causal(features.x[rows])
    assert np.array_equal(out.x, expected)


def test_causal_warmup_z_runs_in_stream_order_and_writes_back_to_the_original_rows() -> None:
    """The old scripts computed on X3[new] and wrote Z[new]; the step must match that."""
    index = _index(n_sessions=2)
    features = _features(index)
    layout = _trial_order(index, [3, 1, 2])
    out = CausalWarmupZ().apply(features, layout)
    expected = np.empty_like(features.x)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        expected[rows] = old_causal(features.x[rows])
    assert np.array_equal(out.x, expected)
    assert not np.array_equal(out.x, CausalWarmupZ().apply(features, StreamLayout.natural(index)).x)


def test_causal_warmup_z_per_trial_restarts_the_statistics_and_the_warmup_at_every_trial() -> None:
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    out = CausalWarmupZ(reset="per_trial", warmup_sec=5.0).apply(features, layout)
    segments = layout.segments("per_trial")
    assert len(segments) == 3
    for segment in segments:
        assert np.array_equal(out.x[segment], old_causal(features.x[segment], warm=5))
        assert np.all(out.x[segment[:5]] == 0.0)


def test_causal_warmup_z_counts_the_warmup_in_epochs_of_the_dataset_hop() -> None:
    index = _index(n_trials=1, per_trial=30, hop=0.5)
    features = _features(index)
    out = CausalWarmupZ(warmup_sec=2.0).apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, old_causal(features.x, warm=4))
    assert np.all(out.x[:4] == 0.0)
    assert np.any(out.x[4] != 0.0)


def test_a_zero_warmup_keeps_every_row() -> None:
    index = _index(n_trials=1)
    features = _features(index)
    out = CausalWarmupZ(warmup_sec=0.0).apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, old_causal(features.x, warm=0))


@pytest.mark.parametrize("step", [CausalWarmupZ(warmup_sec=2.5), EwmaZ(warmup_sec=2.5)], ids=["causal", "ewma"])
def test_a_warmup_that_is_not_a_whole_number_of_hops_is_refused_when_applied(step: Any) -> None:
    index = _index(n_trials=1)
    with pytest.raises(CapabilityError, match="warmup_sec 2.5 s is not a whole number of epochs"):
        step.apply(_features(index), StreamLayout.natural(index))


@pytest.mark.parametrize("baseline", ["causal_warmup_z", "ewma_z"])
def test_a_warmup_that_is_not_a_whole_number_of_hops_is_refused_at_plan(baseline: str, no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": baseline, "warmup_sec": 2.5}))
    with pytest.raises(CapabilityError, match="warmup_sec 2.5 s is not a whole number of epochs"):
        plan(resolved)


@pytest.mark.parametrize(
    ("baseline", "match"),
    [
        pytest.param({"id": "causal_warmup_z", "warmup_sec": -1.0}, "warmup_sec", id="causal-negative-warmup"),
        pytest.param({"id": "causal_warmup_z", "sd_floor": -1.0}, "sd_floor", id="causal-negative-floor"),
        pytest.param({"id": "causal_warmup_z", "reset": "per_block"}, "reset", id="causal-reset"),
        pytest.param({"id": "ewma_z", "half_life_sec": 0.0}, "half_life_sec", id="ewma-zero-half-life"),
        pytest.param({"id": "ewma_z", "warmup_sec": -1.0}, "warmup_sec", id="ewma-negative-warmup"),
        pytest.param({"id": "ewma_z", "sd_floor": -1.0}, "sd_floor", id="ewma-negative-floor"),
        pytest.param({"id": "ewma_z", "reset": "per_block"}, "reset", id="ewma-reset"),
    ],
)
def test_invalid_running_baseline_parameters_are_refused_at_resolve(baseline: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(synthetic_spec(baseline=baseline))


# ewma_z


@pytest.mark.parametrize("half_life", [5.0, 30.0, 60.0, 150.0])
def test_ewma_z_equals_the_old_ewma_sweep_loop_bit_for_bit(half_life: float) -> None:
    index = _index(n_sessions=2)
    features = _features(index)
    layout = _trial_order(index, [2, 3, 1])
    out = EwmaZ(half_life_sec=half_life).apply(features, layout)
    expected = np.empty_like(features.x)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        expected[rows] = old_ewma(features.x[rows], half_life)
    assert np.array_equal(out.x, expected)


def test_ewma_z_turns_the_half_life_in_seconds_into_epochs_of_the_dataset_hop() -> None:
    """At a 0.5 s hop a 10 s half life is 20 epochs, and a 3 s warmup is 6 epochs."""
    index = _index(n_trials=1, per_trial=40, hop=0.5)
    features = _features(index)
    out = EwmaZ(half_life_sec=10.0, warmup_sec=3.0).apply(features, StreamLayout.natural(index))
    assert np.allclose(out.x, old_ewma(features.x, 20.0, warm=6), rtol=1e-12, atol=1e-12)
    assert np.all(out.x[:6] == 0.0)


def test_ewma_z_per_trial_restarts_the_average_at_every_trial() -> None:
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    reset = EwmaZ(half_life_sec=4.0, reset="per_trial", warmup_sec=0.0).apply(features, layout)
    for segment in layout.segments("per_trial"):
        assert np.array_equal(reset.x[segment], old_ewma(features.x[segment], 4.0, warm=0))
    continuous = EwmaZ(half_life_sec=4.0, warmup_sec=0.0).apply(features, layout)
    first_of_second_trial = np.flatnonzero(index.trial_id == 2)[0]
    assert np.all(reset.x[first_of_second_trial] == 0.0)
    assert np.any(continuous.x[first_of_second_trial] != 0.0)


# A raised deviation floor


def test_causal_warmup_z_only_centres_where_the_running_deviation_is_below_a_raised_floor() -> None:
    index = _index(n_trials=1)
    features = _features(index)
    layout = StreamLayout.natural(index)
    floored = CausalWarmupZ(warmup_sec=0.0, sd_floor=2.0).apply(features, layout)
    assert np.array_equal(floored.x, old_causal(features.x, warm=0, floor=2.0))
    assert not np.array_equal(floored.x, CausalWarmupZ(warmup_sec=0.0).apply(features, layout).x)


def test_ewma_z_only_centres_where_the_weighted_deviation_is_below_a_raised_floor() -> None:
    index = _index(n_trials=1)
    features = _features(index)
    layout = StreamLayout.natural(index)
    floored = EwmaZ(half_life_sec=5.0, warmup_sec=0.0, sd_floor=2.0).apply(features, layout)
    assert np.array_equal(floored.x, old_ewma(features.x, 5.0, warm=0, floor=2.0))
    assert not np.array_equal(floored.x, EwmaZ(half_life_sec=5.0, warmup_sec=0.0).apply(features, layout).x)


def test_calibration_reference_only_centres_where_the_calibration_deviation_is_below_a_raised_floor() -> None:
    index = _index(n_trials=3)
    features = _features(index)
    layout = StreamLayout.natural(index)
    floored = CalibrationReference(sd_floor=5.0).apply(features, layout)
    assert np.array_equal(floored.x, old_calib(features.x, floor=5.0))
    assert np.array_equal(floored.x, features.x - features.x[:60].mean(0))
    assert not np.array_equal(floored.x, CalibrationReference().apply(features, layout).x)


# Causality and scopes


CAUSAL_STEPS = [
    pytest.param(CausalWarmupZ(warmup_sec=3.0), id="causal_warmup_z"),
    pytest.param(CausalWarmupZ(warmup_sec=3.0, reset="per_trial"), id="causal_warmup_z-per-trial"),
    pytest.param(EwmaZ(half_life_sec=4.0, warmup_sec=3.0), id="ewma_z"),
    pytest.param(FeatureCar(), id="feature_car"),
    pytest.param(ReferenceChannel(channel="CH1"), id="reference_channel-subtract"),
    pytest.param(ReferenceChannel(channel=["CH1", "CH2", "CH0", "CH1", "CH2"], mode="divide"), id="reference-divide"),
]


@pytest.mark.parametrize("step", CAUSAL_STEPS)
def test_changing_later_rows_of_the_stream_leaves_earlier_outputs_unchanged(step: Any) -> None:
    index = _index(n_sessions=2)
    features = _features(index)
    layout = _trial_order(index, [3, 1, 2])
    cut = 45
    later = np.concatenate([layout.stream_rows(int(r))[cut:] for r in layout.recordings])
    earlier = np.concatenate([layout.stream_rows(int(r))[:cut] for r in layout.recordings])
    changed = features.x.copy()
    changed[later] = np.random.default_rng(9).normal(loc=5.0, size=changed[later].shape)
    before = step.apply(features, layout).x
    after = step.apply(features.with_values(changed), layout).x
    assert np.array_equal(before[earlier], after[earlier])
    assert not np.array_equal(before[later], after[later])
    assert REGISTRY.get("baseline", step.id).causal is True


def test_calibration_reference_is_registered_as_reading_the_future_of_its_recording() -> None:
    component = REGISTRY.get("baseline", "calibration_reference")
    assert component.causal is False
    assert component.fold_safe is True
    step = CalibrationReference()
    assert step.estimation_scope == "recording"
    assert step.state_scope == "recording"


def test_the_running_baselines_scope_their_state_by_reset_and_the_stateless_ones_carry_none() -> None:
    for cls in (CausalWarmupZ, EwmaZ):
        assert cls().state_scope == "recording"
        assert cls(reset="per_trial").state_scope == "trial"
    assert FeatureCar().state_scope == "none"
    assert ReferenceChannel(channel="CH0").state_scope == "none"


def test_a_calibration_reference_under_a_within_session_split_is_refused(no_loading: None) -> None:
    spec = synthetic_spec(
        baseline={"id": "calibration_reference", "source": "trials", "trials": [1]},
        protocol={"id": "within_session", "test_trials": [5, 6]},
    )
    with pytest.raises(CapabilityError, match="whole recording"):
        plan(resolve_spec(spec))


# calibration_reference


def test_calib60_equals_the_old_first_sixty_rows_z_in_natural_order_whatever_the_stream() -> None:
    index = _index(n_sessions=2)
    features = _features(index)
    natural = StreamLayout.natural(index)
    out = CalibrationReference().apply(features, _trial_order(index, [3, 2, 1]))
    expected = np.empty_like(features.x)
    for recording in natural.recordings:
        rows = natural.stream_rows(int(recording))
        expected[rows] = old_calib(features.x[rows])
    assert np.array_equal(out.x, expected)


def test_first_seconds_in_subtract_mode_removes_the_mean_of_the_first_rows() -> None:
    index = _index(hop=0.5)
    features = _features(index)
    out = CalibrationReference(first_sec=10.0, mode="subtract").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, features.x - features.x[:20].mean(0))


@pytest.mark.parametrize(
    ("trials", "mode"),
    [([2], "subtract"), ([2], "zscore"), ([1, 3], "subtract"), ([1, 3], "zscore")],
)
def test_trial_calibration_equals_the_old_neutral_baseline_trial_base(trials: list[int], mode: str) -> None:
    index = _index(n_sessions=2)
    features = _features(index)
    natural = StreamLayout.natural(index)
    out = CalibrationReference(source="trials", trials=trials, mode=mode).apply(
        features, _trial_order(index, [2, 3, 1])
    )
    fn = old_trial_base(trials, use_sd=mode == "zscore")
    expected = np.empty_like(features.x)
    for recording in natural.recordings:
        rows = natural.stream_rows(int(recording))
        expected[rows] = fn(features.x[rows], index.trial_id[rows])
    assert np.array_equal(out.x, expected)


def test_calibration_pooled_over_channels_uses_one_mean_and_deviation_per_band() -> None:
    index = _index()
    features = _features(index)
    out = CalibrationReference(source="trials", trials=[2], per_channel=False).apply(
        features, StreamLayout.natural(index)
    )
    calibration = features.x[index.trial_id == 2]
    expected = np.empty_like(features.x)
    for band in range(features.n_bands):
        values = calibration[:, :, band].ravel()
        mean = values.mean()
        sd = np.sqrt(np.mean((values - mean) ** 2))
        expected[:, :, band] = (features.x[:, :, band] - mean) / sd
    assert np.allclose(out.x, expected, rtol=1e-12, atol=1e-12)


def test_a_calibration_deviation_below_the_floor_leaves_the_feature_only_centred() -> None:
    index = _index(n_trials=1)
    features = _features(index)
    out = CalibrationReference(first_sec=10.0).apply(features, StreamLayout.natural(index))
    assert np.allclose(out.x[:, 0, 0], 0.0)


def test_calibration_trials_the_dataset_does_not_declare_are_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": "calibration_reference", "source": "trials", "trials": [9]}))
    with pytest.raises(CapabilityError, match=r"parameter 'trials' names trial\(s\) \[9\]"):
        plan(resolved)


def test_first_seconds_that_are_not_a_whole_number_of_hops_are_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": "calibration_reference", "first_sec": 2.5}))
    with pytest.raises(CapabilityError, match="first_sec 2.5 s is not a whole number of epochs"):
        plan(resolved)


def test_a_recording_without_the_calibration_trials_is_refused_when_applied() -> None:
    index = _index(n_sessions=2, missing=((2, 2),))
    step = CalibrationReference(source="trials", trials=[2])
    with pytest.raises(CapabilityError, match="subject 1 session 2 has no row of calibration trial"):
        step.apply(_features(index), StreamLayout.natural(index))


def test_a_recording_shorter_than_the_calibration_seconds_is_refused_when_applied() -> None:
    index = _index(n_sessions=2, missing=((2, 3),))
    step = CalibrationReference(first_sec=70.0)
    with pytest.raises(CapabilityError, match="subject 1 session 2 has 60 epoch"):
        step.apply(_features(index), StreamLayout.natural(index))


@pytest.mark.parametrize(
    ("baseline", "match"),
    [
        pytest.param({"source": "clip"}, "source", id="source"),
        pytest.param({"mode": "divide"}, "mode", id="mode"),
        pytest.param({"first_sec": 0.0}, "first_sec", id="first-sec"),
        pytest.param({"sd_floor": -1.0}, "sd_floor", id="floor"),
        pytest.param({"source": "trials", "trials": []}, "trials", id="empty-trials"),
        pytest.param({"trials": [2, 2]}, "more than once", id="repeated-trials"),
        pytest.param({"trials": [1.5]}, "whole numbers", id="fractional-trial"),
    ],
)
def test_invalid_calibration_parameters_are_refused_at_resolve(baseline: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(synthetic_spec(baseline={"id": "calibration_reference", **baseline}))


def test_calibration_trials_resolve_as_a_sorted_list() -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": "calibration_reference", "trials": [5, 2]}))
    assert resolved.section("baseline")["trials"] == [2, 5]


# feature_car


def test_feature_car_subtracts_the_mean_over_channels_per_epoch_and_band() -> None:
    index = _index()
    features = _features(index, n_channels=4)
    out = FeatureCar().apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, features.x - features.x.mean(1, keepdims=True))
    expected = np.empty_like(features.x)
    for row in range(index.n_epochs):
        for band in range(features.n_bands):
            expected[row, :, band] = features.x[row, :, band] - np.mean(features.x[row, :, band])
    assert np.allclose(out.x, expected, rtol=1e-12, atol=1e-12)


def test_feature_car_on_a_single_channel_dataset_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(dataset={"n_channels": 1}, baseline={"id": "feature_car"}))
    with pytest.raises(CapabilityError, match="'feature_car' needs at least two channels"):
        plan(resolved)


def test_feature_car_after_a_montage_that_keeps_one_channel_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        montage={"id": "custom", "channels": ["CH2"]}, baseline={"id": "feature_car"}
    ))
    with pytest.raises(CapabilityError, match=r"'feature_car' needs at least two channels.*keeps one \(CH2\)"):
        plan(resolved)
    two = resolve_spec(synthetic_spec(montage={"id": "custom", "channels": ["CH2", "CH3"]}, baseline={"id": "feature_car"}))
    assert plan(two).expected_width is not None


def test_feature_car_on_single_channel_features_is_refused_when_applied() -> None:
    index = _index()
    with pytest.raises(CapabilityError, match="'feature_car' needs at least two channels"):
        FeatureCar().apply(_features(index, n_channels=1), StreamLayout.natural(index))


# reference_channel


def test_reference_channel_subtracts_one_channel_from_every_channel() -> None:
    index = _index()
    features = _features(index)
    out = ReferenceChannel(channel="ch1").apply(features, StreamLayout.natural(index))
    expected = np.empty_like(features.x)
    for channel in range(features.n_channels):
        expected[:, channel, :] = features.x[:, channel, :] - features.x[:, 1, :]
    assert np.array_equal(out.x, expected)
    assert np.all(out.x[:, 1, :] == 0.0)


def test_reference_channel_divides_by_a_reference_per_band_as_the_old_ratio_ref() -> None:
    index = _index()
    features = _features(index)
    names = ["CH2", "CH0", "CH1", "CH2", "CH1"]
    out = ReferenceChannel(channel=names, mode="divide").apply(features, StreamLayout.natural(index))
    ref = np.array([2, 0, 1, 2, 1])
    x3 = features.x
    assert np.array_equal(out.x, x3 / x3[:, ref, np.arange(5)][:, None, :])
    for band, channel in enumerate(ref):
        assert np.all(out.x[:, channel, band] == 1.0)


def test_a_reference_channel_is_matched_and_recorded_in_upper_case() -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": "reference_channel", "channel": ["ch0", "Ch1"]}))
    assert resolved.section("baseline")["channel"] == ["CH0", "CH1"]
    assert resolve_spec(synthetic_spec(baseline={"id": "reference_channel", "channel": "ch2"})).section(
        "baseline"
    )["channel"] == "CH2"


@pytest.mark.parametrize(
    ("baseline", "match"),
    [
        pytest.param({}, "reference_channel needs channel", id="no-channel"),
        pytest.param({"channel": []}, "channel", id="empty-list"),
        pytest.param({"channel": [1]}, "channel", id="non-string"),
        pytest.param({"channel": "CH0", "mode": "ratio"}, "mode", id="mode"),
    ],
)
def test_invalid_reference_channel_parameters_are_refused_at_resolve(baseline: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(synthetic_spec(baseline={"id": "reference_channel", **baseline}))


def test_a_reference_channel_the_dataset_does_not_list_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": "reference_channel", "channel": "CZ"}))
    with pytest.raises(CapabilityError, match="reference channel\\(s\\) CZ"):
        plan(resolved)


def test_a_reference_channel_the_montage_drops_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        montage={"id": "custom", "channels": ["CH0", "CH1"]}, baseline={"id": "reference_channel", "channel": "CH2"}
    ))
    with pytest.raises(CapabilityError, match=r"reference channel\(s\) CH2 that the montage does not keep"):
        plan(resolved)


def test_a_per_band_reference_list_of_the_wrong_length_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(baseline={"id": "reference_channel", "channel": ["CH0", "CH1", "CH2"]}))
    with pytest.raises(CapabilityError, match="3 reference channels for the 5 bands it receives"):
        plan(resolved)


def test_the_per_band_reference_list_is_counted_against_the_bands_after_an_earlier_contrasts_step(
    no_loading: None
) -> None:
    """adjacent_4 before the baseline turns five bands into nine, which is what the baseline receives."""
    order = {"order": ["features", "smoother", "contrasts", "baseline", "assembly"]}
    contrasts = {"id": "band_contrasts", "band_contrasts": "adjacent_4"}
    assembly = {"id": "flatten"}
    five = resolve_spec(synthetic_spec(
        baseline={"id": "reference_channel", "channel": ["CH0"] * 5}, contrasts=contrasts, assembly=assembly,
        representation=order,
    ))
    with pytest.raises(CapabilityError, match="5 reference channels for the 9 bands it receives"):
        plan(five)
    nine = resolve_spec(synthetic_spec(
        baseline={"id": "reference_channel", "channel": ["CH0"] * 9}, contrasts=contrasts, assembly=assembly,
        representation=order,
    ))
    assert plan(nine).expected_width == 4 * 9


def test_a_reference_channel_missing_from_the_features_is_refused_when_applied() -> None:
    index = _index()
    with pytest.raises(CapabilityError, match="CH7"):
        ReferenceChannel(channel="CH7").apply(_features(index), StreamLayout.natural(index))


def test_a_per_band_reference_list_of_the_wrong_length_is_refused_when_applied() -> None:
    index = _index()
    with pytest.raises(CapabilityError, match="3 reference channels for 5 bands"):
        ReferenceChannel(channel=["CH0", "CH1", "CH2"]).apply(_features(index), StreamLayout.natural(index))


# End to end


@pytest.mark.parametrize(
    ("baseline", "causal"),
    [
        pytest.param({"id": "causal_warmup_z"}, True, id="causal_warmup_z"),
        pytest.param({"id": "ewma_z"}, True, id="ewma_z"),
        pytest.param({"id": "calibration_reference"}, False, id="calibration_reference"),
        pytest.param({"id": "feature_car"}, True, id="feature_car"),
        pytest.param({"id": "reference_channel", "channel": "CH0", "mode": "subtract"}, True, id="reference_channel"),
    ],
)
def test_each_new_baseline_runs_end_to_end_on_the_synthetic_dataset(baseline: dict[str, Any], causal: bool) -> None:
    spec = synthetic_spec(
        dataset={"n_subjects": 2},
        baseline=baseline,
        model={"id": "random_forest", "n_estimators": 5},
    )
    record = run(resolve_spec(spec))
    assert record.summary["value"] is not None
    assert record.derived["causal"] is causal
