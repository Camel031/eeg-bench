"""The added features compute what their documentation says, and refuse what they cannot compute.

band_power is the mean STFT bin power de_stft already takes, optionally logged,
so it is checked against the same scipy call and against 2*DE - ln(2*pi*e).
hjorth and kurtosis are checked against straightforward per-channel numpy
loops (and scipy.stats.kurtosis), including the values chosen for flat
signals. Every extractor works on one epoch at a time, so changing a later
epoch never changes an earlier row. The low12 band set is the twelve 1 Hz
bands of the the earlier probe code Dortmund probes, and every feature that takes bands
accepts it. Each feature also runs end to end on the synthetic dataset, and
the refusals it can make before loading happen before any recording is read.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy.signal import stft
from scipy.stats import kurtosis as scipy_kurtosis

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY
from eegbench.representation.features import BandPower, DeStft, Hjorth, Kurtosis, canonical_bands
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec

LOW12_EDGES = [[f"b{low:02d}_{low + 1:02d}", float(low), float(low + 1)] for low in range(1, 13)]
FIVE_STANDARD = [(1, 4), (4, 8), (8, 14), (14, 31), (31, 51)]
SMALL_SECTIONS: dict[str, Any] = {
    "smoother": {"id": "none"},
    "baseline": {"id": "none"},
    "assembly": {"id": "flatten"},
    "model": {"id": "random_forest", "n_estimators": 5},
}


def _epochs(x: np.ndarray, fs: float = 200.0) -> EpochSet:
    n = x.shape[0]
    index = EpochIndex(
        subject_id=np.ones(n, dtype=int), session_id=np.ones(n, dtype=int), trial_id=np.ones(n, dtype=int),
        label=np.zeros(n, dtype=int), onset_sec=np.arange(n, dtype=float), label_level=LabelLevel.TRIAL,
        fs=fs, label_names=("a",),
    )
    return EpochSet(index=index, x=x, ch_names=tuple(f"CH{i}" for i in range(x.shape[1])))


def _random_epochs(n_epochs: int = 4, n_channels: int = 3, n_samples: int = 200, seed: int = 0) -> EpochSet:
    rng = np.random.default_rng(seed)
    return _epochs(rng.normal(scale=20.0, size=(n_epochs, n_channels, n_samples)))


def _capabilities(**fields: Any) -> Capabilities:
    return replace(SyntheticAdapter().capabilities(None), **fields)


def _small(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    return synthetic_spec(
        dataset={"n_subjects": 3, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 6, "n_channels": 2,
                 **(dataset or {})},
        **{**SMALL_SECTIONS, **sections},
    )


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _reference_band_power(signal: np.ndarray, fs: float, edges: list[tuple[float, float]]) -> np.ndarray:
    """Mean |Z|^2 over the bins with low <= f <= high, per epoch and channel, from the reference scipy call."""
    n_epochs, n_channels, n_samples = signal.shape
    out = np.empty((n_epochs, n_channels, len(edges)))
    for e in range(n_epochs):
        for c in range(n_channels):
            f, _, z = stft(signal[e, c], fs=fs, window="hann", nperseg=n_samples, noverlap=0,
                           boundary=None, padded=False)
            power = np.abs(z[:, 0]) ** 2
            for j, (low, high) in enumerate(edges):
                out[e, c, j] = power[(f >= low) & (f <= high)].mean()
    return out


def _reference_hjorth(signal: np.ndarray) -> np.ndarray:
    """Activity, mobility and complexity per epoch and channel, one channel at a time."""
    n_epochs, n_channels, _ = signal.shape
    out = np.empty((n_epochs, n_channels, 3))
    for e in range(n_epochs):
        for c in range(n_channels):
            x = signal[e, c]
            dx = np.diff(x)
            ddx = np.diff(dx)
            mobility = np.sqrt(np.var(dx) / np.var(x))
            mobility_dx = np.sqrt(np.var(ddx) / np.var(dx))
            out[e, c] = [np.var(x), mobility, mobility_dx / mobility]
    return out


def _reference_band_signal(x: np.ndarray, fs: float, low: float, high: float, closed: bool) -> np.ndarray:
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    keep = (freqs >= low) & ((freqs <= high) if closed else (freqs < high))
    return np.fft.irfft(np.where(keep, spectrum, 0.0), n=len(x))


# low12


def test_low12_is_twelve_one_hertz_bands_from_1_to_13_hz() -> None:
    assert canonical_bands("low12") == {"name": "low12", "edges": LOW12_EDGES}


@pytest.mark.parametrize("feature", ["de_stft", "band_power", "kurtosis"])
def test_every_feature_that_takes_bands_accepts_low12(feature: str) -> None:
    params = REGISTRY.resolve_params("features", feature, {"bands": "low12"})
    assert params["bands"] == {"name": "low12", "edges": LOW12_EDGES}
    extractor = REGISTRY.build("features", feature, {"bands": "low12"})
    assert extractor.n_bands(_capabilities()) == 12
    out = extractor.extract(_random_epochs(n_epochs=2, n_channels=1))
    assert out.band_names == tuple(edge[0] for edge in LOW12_EDGES)


def test_a_custom_table_that_calls_itself_low12_with_other_edges_is_refused() -> None:
    with pytest.raises(SpecError, match="low12"):
        REGISTRY.resolve_params("features", "de_stft", {"bands": {"name": "low12", "edges": [["a", 1, 2]]}})


# band_power


def test_band_power_is_the_mean_stft_bin_power_inside_each_band() -> None:
    epochs = _random_epochs()
    expected = _reference_band_power(epochs.x, 200.0, FIVE_STANDARD)
    out = BandPower().extract(epochs)
    assert out.band_names == ("delta", "theta", "alpha", "beta", "gamma")
    assert np.allclose(out.x, expected, rtol=1e-12, atol=0.0)


def test_log_eps_has_no_effect_when_log_is_false() -> None:
    epochs = _random_epochs(seed=4)
    plain = BandPower(log=False).extract(epochs).x
    for log_eps in (0.0, 1e-3, 5.0):
        assert np.array_equal(BandPower(log=False, log_eps=log_eps).extract(epochs).x, plain)
    assert np.allclose(plain, _reference_band_power(epochs.x, 200.0, FIVE_STANDARD), rtol=1e-12, atol=0.0)


def test_log_band_power_is_the_log_of_the_power_plus_log_eps() -> None:
    epochs = _random_epochs(seed=1)
    expected = np.log(_reference_band_power(epochs.x, 200.0, FIVE_STANDARD) + 1e-3)
    out = BandPower(log=True, log_eps=1e-3).extract(epochs)
    assert np.allclose(out.x, expected, rtol=1e-12, atol=1e-12)


def test_log_band_power_equals_twice_de_minus_the_gaussian_constant() -> None:
    epochs = _random_epochs(seed=2)
    log_power = BandPower(log=True, log_eps=0.0).extract(epochs).x
    de = DeStft(log_eps=0.0).extract(epochs).x
    assert np.allclose(log_power, 2 * de - np.log(2 * np.pi * np.e), rtol=0.0, atol=1e-10)


def test_band_power_follows_the_edge_rule_and_the_float32_cache_option() -> None:
    epochs = _random_epochs(seed=3)
    closed = BandPower(edge_rule="closed").extract(epochs).x
    half_open = BandPower(edge_rule="half_open").extract(epochs).x
    assert not np.allclose(closed, half_open)
    rounded = BandPower(store_dtype="float32").extract(epochs).x
    assert np.array_equal(rounded, closed.astype(np.float32).astype(np.float64))


def test_band_power_keeps_de_stft_constraints() -> None:
    with pytest.raises(SpecError, match="band_power computes one window per epoch"):
        resolve_spec(_small(features={"id": "band_power", "hop_sec": 2.0}))
    for bad, fragment in (({"log_eps": -1.0}, "log_eps"), ({"win_sec": 0.0, "hop_sec": 0.0}, "win_sec"),
                          ({"window": "no_such_window"}, "window"), ({"log": 1}, "log"), ({"log": None}, "log")):
        with pytest.raises(SpecError, match=fragment):
            resolve_spec(_small(features={"id": "band_power", **bad}))
    problems = BandPower().problems(_capabilities(epoch_sec=2.0))
    assert problems and "band_power computes one window of win_sec=1.0 s per epoch" in problems[0]
    narrow = BandPower(bands={"name": "narrow", "edges": [["e", 10.2, 10.8]]})
    assert "band e (10.2 to 10.8 Hz) contains no STFT bin" in narrow.problems(_capabilities())[0]
    with pytest.raises(ValueError, match="band_power with win_sec=1.0 needs epochs of 200 samples"):
        BandPower().extract(_random_epochs(n_samples=100))


def test_band_power_is_registered_causal_fold_safe_and_stateless() -> None:
    component = REGISTRY.get("features", "band_power")
    assert component.causal is True and component.fold_safe is True
    extractor = REGISTRY.build("features", "band_power")
    assert extractor.state_scope == "none"
    assert extractor.n_bands(_capabilities()) == 5
    assert REGISTRY.resolve_params("features", "band_power", {})["log"] is False


def test_de_stft_resolves_to_exactly_the_same_spec_as_before() -> None:
    assert REGISTRY.resolve_params("features", "de_stft", {}) == {
        "win_sec": 1.0,
        "hop_sec": 1.0,
        "bands": {"name": "five_standard", "edges": [["delta", 1.0, 4.0], ["theta", 4.0, 8.0], ["alpha", 8.0, 14.0],
                                                      ["beta", 14.0, 31.0], ["gamma", 31.0, 51.0]]},
        "window": "hann",
        "edge_rule": "closed",
        "log_eps": 1e-12,
        "store_dtype": "float64",
    }


def _in_order_band_power(signal: np.ndarray, fs: float, edges: list[tuple[float, float]]) -> np.ndarray:
    """Mean |Z|^2 over the band's bins added one bin at a time, in frequency order, from the reference scipy call.

    The extractor averages along the bin axis of a (rows, bins, frames) array,
    which numpy adds in order; np.mean of a one-dimensional array adds pairwise
    and can differ in the last bit, so a bit-for-bit reference adds in order.
    """
    n_epochs, n_channels, n_samples = signal.shape
    out = np.empty((n_epochs, n_channels, len(edges)))
    for e in range(n_epochs):
        for c in range(n_channels):
            f, _, z = stft(signal[e, c], fs=fs, window="hann", nperseg=n_samples, noverlap=0,
                           boundary=None, padded=False)
            power = np.abs(z[:, 0]) ** 2
            for j, (low, high) in enumerate(edges):
                selected = power[(f >= low) & (f <= high)]
                total = 0.0
                for value in selected:
                    total += value
                out[e, c, j] = total / len(selected)
    return out


def test_de_stft_still_computes_the_reference_differential_entropy_bit_for_bit() -> None:
    for seed in (4, 7):
        epochs = _random_epochs(seed=seed)
        power = _in_order_band_power(epochs.x, 200.0, FIVE_STANDARD)
        out = DeStft().extract(epochs)
        assert np.array_equal(out.x, 0.5 * np.log(2 * np.pi * np.e * power + 1e-12))


# hjorth


def test_hjorth_matches_a_per_channel_loop() -> None:
    epochs = _random_epochs(seed=5)
    out = Hjorth().extract(epochs)
    assert out.band_names == ("activity", "mobility", "complexity")
    assert np.allclose(out.x, _reference_hjorth(epochs.x), rtol=1e-12, atol=0.0)


def test_hjorth_can_log_the_activity_and_leaves_the_ratios_alone() -> None:
    epochs = _random_epochs(seed=6)
    plain = Hjorth().extract(epochs).x
    logged = Hjorth(log_activity=True, eps=1e-3).extract(epochs).x
    assert np.allclose(logged[:, :, 0], np.log(plain[:, :, 0] + 1e-3), rtol=1e-12, atol=0.0)
    assert np.array_equal(logged[:, :, 1:], plain[:, :, 1:])


def test_hjorth_of_a_flat_or_linear_channel_has_zero_mobility_and_complexity() -> None:
    n = 200
    x = np.stack([np.full(n, 3.7), np.arange(n) * 0.25, np.sin(np.arange(n) * 0.3)])[None]
    with np.errstate(all="raise"):
        out = Hjorth().extract(_epochs(x)).x
    assert out[0, 0, 1] == 0.0 and out[0, 0, 2] == 0.0
    assert out[0, 1, 1] == 0.0 and out[0, 1, 2] == 0.0
    assert out[0, 1, 0] > 0.0
    assert np.all(out[0, 2] > 0.0)


def test_hjorth_of_a_ramp_whose_step_rounds_still_has_zero_mobility_and_complexity() -> None:
    # A step of 0.1 is not exact in binary, so var(dx) comes out near 1e-30 instead of 0.
    n = 200
    ramps = [np.arange(n) * 0.1 + 7.0, np.arange(n) * 0.3, np.linspace(0.0, 1.0, n), np.arange(n) * 1e-6]
    x = np.stack(ramps)[None]
    assert np.all(np.diff(x, axis=-1).var(axis=-1) > 0.0)
    with np.errstate(all="raise"):
        out = Hjorth().extract(_epochs(x)).x
    assert np.all(out[0, :, 1] == 0.0) and np.all(out[0, :, 2] == 0.0)
    assert np.array_equal(out[0, :, 0], x[0].var(axis=-1))


def test_hjorth_refuses_epochs_too_short_for_a_second_difference() -> None:
    with pytest.raises(ValueError, match="at least 3 samples"):
        Hjorth().extract(_random_epochs(n_samples=2))
    problems = Hjorth().problems(_capabilities(epoch_sec=0.01, hop_sec=0.01))
    assert problems and "2 samples" in problems[0]
    assert Hjorth().problems(_capabilities()) == []
    assert Hjorth().problems(_capabilities(epoch_sec=None)) == []


def test_hjorth_refuses_a_negative_eps_and_a_non_boolean_switch() -> None:
    with pytest.raises(SpecError, match="eps"):
        resolve_spec(_small(features={"id": "hjorth", "log_activity": True, "eps": -1.0}))
    with pytest.raises(SpecError, match="log_activity"):
        resolve_spec(_small(features={"id": "hjorth", "log_activity": None}))


def test_hjorth_is_registered_causal_fold_safe_and_stateless() -> None:
    component = REGISTRY.get("features", "hjorth")
    assert component.causal is True and component.fold_safe is True
    extractor = REGISTRY.build("features", "hjorth")
    assert extractor.state_scope == "none"
    assert extractor.n_bands(_capabilities()) == 3


# kurtosis


def test_broadband_kurtosis_is_the_bias_uncorrected_excess_kurtosis() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_t(df=5, size=(3, 2, 200))
    out = Kurtosis().extract(_epochs(x))
    assert out.band_names == ("broadband",)
    d = x - x.mean(axis=-1, keepdims=True)
    straightforward = (d**4).mean(axis=-1) / (d**2).mean(axis=-1) ** 2 - 3.0
    assert np.allclose(out.x[:, :, 0], straightforward, rtol=1e-12, atol=1e-12)
    assert np.allclose(out.x[:, :, 0], scipy_kurtosis(x, axis=-1, fisher=True, bias=True), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("edge_rule", ["closed", "half_open"])
def test_band_kurtosis_is_the_kurtosis_of_the_fft_masked_epoch(edge_rule: str) -> None:
    epochs = _random_epochs(n_epochs=2, n_channels=2, seed=8)
    out = Kurtosis(bands="five_standard", edge_rule=edge_rule).extract(epochs)
    assert out.band_names == ("delta", "theta", "alpha", "beta", "gamma")
    for e in range(2):
        for c in range(2):
            for j, (low, high) in enumerate(FIVE_STANDARD):
                band = _reference_band_signal(epochs.x[e, c], 200.0, low, high, edge_rule == "closed")
                expected = scipy_kurtosis(band, fisher=True, bias=True)
                assert np.isclose(out.x[e, c, j], expected, rtol=1e-10, atol=1e-10)


def test_the_edge_rule_changes_band_kurtosis() -> None:
    epochs = _random_epochs(seed=9)
    closed = Kurtosis(bands="five_standard", edge_rule="closed").extract(epochs).x
    half_open = Kurtosis(bands="five_standard", edge_rule="half_open").extract(epochs).x
    assert not np.allclose(closed, half_open)


@pytest.mark.parametrize("value", [0.0, 3.7, -12.345, 1e5])
def test_kurtosis_of_a_flat_channel_is_zero_broadband_and_in_every_band(value: float) -> None:
    x = np.full((1, 1, 200), value)
    with np.errstate(all="raise"):
        broadband = Kurtosis().extract(_epochs(x)).x
        banded = Kurtosis(bands="low12").extract(_epochs(x)).x
        five = Kurtosis(bands={"name": "with_dc", "edges": [["dc", 0, 3], ["alpha", 8, 14]]}).extract(_epochs(x)).x
    assert np.array_equal(broadband, np.zeros((1, 1, 1)))
    assert np.array_equal(banded, np.zeros((1, 1, 12)))
    assert np.array_equal(five, np.zeros((1, 1, 2)))


def test_kurtosis_refuses_a_band_without_an_fft_bin() -> None:
    narrow = Kurtosis(bands={"name": "narrow", "edges": [["a", 8, 14], ["e", 10.2, 10.8]]})
    problems = narrow.problems(_capabilities())
    assert len(problems) == 1 and "band e (10.2 to 10.8 Hz) contains no FFT bin" in problems[0]
    assert Kurtosis().problems(_capabilities()) == []
    assert narrow.problems(_capabilities(epoch_sec=None)) == []
    with pytest.raises(ValueError, match="band e"):
        narrow.extract(_random_epochs())


def test_kurtosis_band_check_does_not_allocate_an_impossible_frequency_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_allocate(*args: object, **kwargs: object) -> None:
        raise AssertionError("the FFT frequency grid was computed")

    monkeypatch.setattr(np.fft, "rfftfreq", must_not_allocate)
    problems = Kurtosis(bands="five_standard").problems(_capabilities(epoch_sec=100_000.0))
    assert problems and "more than 10000000" in problems[0]


def test_kurtosis_resolves_broadband_by_default_and_expands_a_named_band_set() -> None:
    assert REGISTRY.resolve_params("features", "kurtosis", {}) == {"bands": None, "edge_rule": "closed"}
    resolved = REGISTRY.resolve_params("features", "kurtosis", {"bands": "five_standard"})
    assert resolved["bands"]["edges"][0] == ["delta", 1.0, 4.0]
    assert REGISTRY.build("features", "kurtosis").n_bands(_capabilities()) == 1
    assert REGISTRY.build("features", "kurtosis", {"bands": "five_standard"}).n_bands(_capabilities()) == 5
    with pytest.raises(SpecError, match="edge_rule"):
        REGISTRY.resolve_params("features", "kurtosis", {"edge_rule": "open"})


def test_kurtosis_is_registered_causal_fold_safe_and_stateless() -> None:
    component = REGISTRY.get("features", "kurtosis")
    assert component.causal is True and component.fold_safe is True
    assert REGISTRY.build("features", "kurtosis").state_scope == "none"


# Shared guarantees


@pytest.mark.parametrize(
    "feature",
    [
        pytest.param(BandPower(log=True), id="band_power"),
        pytest.param(Hjorth(), id="hjorth"),
        pytest.param(Kurtosis(bands="five_standard"), id="kurtosis"),
    ],
)
def test_changing_a_later_epoch_leaves_earlier_rows_unchanged(feature: Any) -> None:
    epochs = _random_epochs(n_epochs=6, seed=10)
    changed = epochs.x.copy()
    changed[3:] = np.random.default_rng(11).normal(scale=50.0, size=changed[3:].shape)
    before = feature.extract(epochs).x
    after = feature.extract(replace(epochs, x=changed)).x
    assert np.array_equal(before[:3], after[:3])
    assert not np.allclose(before[3:], after[3:])


@pytest.mark.parametrize(
    ("features", "width"),
    [
        pytest.param({"id": "band_power", "log": True, "bands": "low12"}, 2 * 12, id="band_power"),
        pytest.param({"id": "hjorth", "log_activity": True}, 2 * 3, id="hjorth"),
        pytest.param({"id": "kurtosis", "bands": "five_standard"}, 2 * 5, id="kurtosis"),
    ],
)
def test_each_feature_runs_end_to_end_on_the_synthetic_dataset(features: dict[str, Any], width: int) -> None:
    spec = resolve_spec(_small(features=features))
    assert plan(spec).expected_width == width
    result = run(spec)
    assert np.isfinite(result.summary["value"])


def test_a_hjorth_epoch_of_two_samples_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_small(dataset={"epoch_sec": 0.01}, features={"id": "hjorth"}))
    with pytest.raises(CapabilityError, match="second difference"):
        plan(spec)


def test_a_kurtosis_band_without_an_fft_bin_is_refused_before_loading(no_loading: None) -> None:
    bands = {"name": "narrow", "edges": [["a", 8, 14], ["e", 10.2, 10.8]]}
    spec = resolve_spec(_small(features={"id": "kurtosis", "bands": bands}))
    with pytest.raises(CapabilityError, match="band e .* contains no FFT bin"):
        plan(spec)


def test_a_band_power_window_that_differs_from_the_epoch_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_small(features={"id": "band_power", "win_sec": 2.0, "hop_sec": 2.0}))
    with pytest.raises(CapabilityError, match="band_power computes one window of win_sec=2.0 s per epoch"):
        plan(spec)
