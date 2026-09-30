"""The smoothers: per-band gains, the adaptive and fixed-lag Kalman filters and the LDS smoother.

Each recursion that has a source loop is pinned bit for bit against a
transcription of that loop (ramp.py's EWMA, smooth_opt.py's adaptive and
fixed-lag Kalman filter). Each smoother is also checked against an independent
closed form, the Gaussian posterior mean of the local-level model solved as one
linear system. Causal components must not change an earlier output when a later
row changes; the non-causal ones must read exactly as far ahead as they claim
and never past a reset.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY
from eegbench.representation.smoother import Ewma, KalmanAdaptive, KalmanFixedLag, KalmanLocalLevel, Lds
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout

PER_BAND = [0.01, 0.01, 0.01, 0.05, 0.05]


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _index(n_trials: int = 1, per_trial: int = 40, hop: float | None = 1.0) -> EpochIndex:
    trial = np.repeat(np.arange(1, n_trials + 1), per_trial)
    n = len(trial)
    return EpochIndex(
        subject_id=np.ones(n, dtype=int), session_id=np.ones(n, dtype=int), trial_id=trial,
        label=np.zeros(n, dtype=int), onset_sec=np.tile(np.arange(per_trial) * (hop or 1.0), n_trials),
        label_level=LabelLevel.TRIAL, fs=200.0, label_names=("a",), hop_sec=hop,
    )


def _features(index: EpochIndex, n_bands: int = 5, seed: int = 0, shift: float = 0.0) -> FeatureSet:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(index.n_epochs, 3, n_bands))
    x[index.n_epochs // 2:] += shift
    return FeatureSet(index=index, x=x, ch_names=("A", "B", "C"), band_names=tuple(f"b{i}" for i in range(n_bands)))


def _later_rows_changed(features: FeatureSet, after: int) -> FeatureSet:
    x = features.x.copy()
    x[after + 1:] += 3.0
    return features.with_values(x)


def ramp_ewma(z: np.ndarray, a: float) -> np.ndarray:
    """ramp.py:48-53 as written: x starts at z[0] and the full alpha applies from the first sample."""
    out = np.empty_like(z)
    x = z[0].copy()
    for t in range(len(z)):
        x = x + a * (z[t] - x)
        out[t] = x
    return out


def smooth_opt_kalman(z: np.ndarray, a: float, adapt: float | None = None, lag: int = 0, p0: float = 1.0) -> np.ndarray:
    """smooth_opt.py:39-67 as written; p0 replaces the source's 1.0 in both places it appears."""
    q = a * a / (1.0 - a)
    T = len(z)
    xf = np.empty_like(z)
    Pf = np.empty_like(z)
    x = z[0].copy()
    P = np.full_like(z[0], p0)
    for t in range(T):
        if t > 0:
            P = P + q
        S = P + 1.0
        if adapt is not None:
            big = np.abs(z[t] - x) > adapt * np.sqrt(S)
            P = np.where(big, p0, P)
            S = P + 1.0
        K = P / S
        x = x + K * (z[t] - x)
        P = (1 - K) * P
        xf[t], Pf[t] = x, P
    if lag <= 0:
        return xf
    out = xf.copy()
    for t in range(T):
        end = min(T - 1, t + lag)
        xs = xf[end].copy()
        for u in range(end - 1, t - 1, -1):
            C = Pf[u] / (Pf[u] + q)
            xs = xf[u] + C * (xs - xf[u])
        out[t] = xs
    return out


def per_band(x: np.ndarray, function: Any, values: list[float], **kwargs: Any) -> np.ndarray:
    """Apply a (time, channel) recursion band by band, as smooth_opt.py's build() does."""
    out = np.empty_like(x)
    for band, value in enumerate(values):
        out[:, :, band] = function(x[:, :, band], value, **kwargs)
    return out


def posterior_mean(z: np.ndarray, prior_mean: float, prior_var: float, q: float, r: float) -> np.ndarray:
    """E[x | z] for x_0 ~ N(m, V0), x_t = x_(t-1) + N(0, q), z_t = x_t + N(0, r), as one linear solve."""
    t = np.arange(len(z))
    cov = prior_var + q * np.minimum.outer(t, t)
    return prior_mean + cov @ np.linalg.solve(cov + r * np.eye(len(z)), z - prior_mean)


# ewma: alpha given directly, per-band gains


def test_ewma_resolves_to_its_old_defaults_plus_a_null_alpha_declared_legacy() -> None:
    assert REGISTRY.resolve_params("smoother", "ewma", {}) == {
        "half_life_sec": 8.0, "alpha": None, "reset": "per_trial", "initial_state": "first_observation",
    }
    legacy = REGISTRY.get("smoother", "ewma").legacy
    assert "alpha" in legacy and legacy["alpha"] is None


def test_ewma_with_alpha_equals_the_ramp_loop_bit_for_bit() -> None:
    index = _index(per_trial=60)
    features = _features(index)
    out = Ewma(half_life_sec=None, alpha=0.05, reset="per_session").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, per_band(features.x, ramp_ewma, [0.05] * 5))


def test_ewma_by_half_life_keeps_its_gain_formula_bit_for_bit() -> None:
    index = _index(per_trial=30, hop=0.5)
    features = _features(index)
    out = Ewma(half_life_sec=4.0, reset="per_session").apply(features, StreamLayout.natural(index))
    gain = 1.0 - 0.5 ** (0.5 / 4.0)
    assert np.array_equal(out.x, per_band(features.x, ramp_ewma, [gain] * 5))


def test_ewma_per_band_alpha_gives_each_band_its_own_gain() -> None:
    index = _index(per_trial=50)
    features = _features(index)
    out = Ewma(half_life_sec=None, alpha=PER_BAND, reset="per_session").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, per_band(features.x, ramp_ewma, PER_BAND))


def test_ewma_per_band_half_life_turns_each_half_life_into_its_own_gain() -> None:
    index = _index(per_trial=50)
    features = _features(index)
    half_lives = [2.0, 4.0, 8.0, 16.0, 32.0]
    out = Ewma(half_life_sec=half_lives, reset="per_session").apply(features, StreamLayout.natural(index))
    gains = [1.0 - 0.5 ** (1.0 / h) for h in half_lives]
    assert np.array_equal(out.x, per_band(features.x, ramp_ewma, gains))


def test_ewma_with_alpha_does_not_need_the_epoch_spacing() -> None:
    index = EpochIndex(
        subject_id=np.ones(4, dtype=int), session_id=np.ones(4, dtype=int), trial_id=np.array([1, 1, 1, 1]),
        label=np.zeros(4, dtype=int), onset_sec=np.array([0.0, 1.0, 3.0, 7.0]), label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a",),
    )
    features = _features(index)
    with pytest.raises(ValueError, match="unevenly spaced"):
        index.require_hop_sec()
    out = Ewma(half_life_sec=None, alpha=0.5, reset="per_trial").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, per_band(features.x, ramp_ewma, [0.5] * 5))


def test_ewma_with_alpha_is_causal_and_restarts_at_each_trial() -> None:
    index = _index(n_trials=3, per_trial=10)
    features = _features(index)
    layout = StreamLayout.natural(index)
    step = Ewma(half_life_sec=None, alpha=PER_BAND, reset="per_trial")
    out = step.apply(features, layout)
    later = step.apply(_later_rows_changed(features, 14), layout)
    assert np.array_equal(out.x[:15], later.x[:15])
    for segment in layout.segments("per_trial"):
        assert np.array_equal(out.x[segment[0]], features.x[segment[0]])


def test_ewma_list_values_are_recorded_as_numbers() -> None:
    spec = resolve_spec(synthetic_spec(smoother={"id": "ewma", "half_life_sec": [2, 4, 8, 16, 32]}))
    assert spec.section("smoother")["half_life_sec"] == [2.0, 4.0, 8.0, 16.0, 32.0]
    assert all(isinstance(value, float) for value in spec.section("smoother")["half_life_sec"])
    spec = resolve_spec(synthetic_spec(smoother={"id": "ewma", "half_life_sec": None, "alpha": 0.05}))
    assert spec.section("smoother")["alpha"] == 0.05 and spec.section("smoother")["half_life_sec"] is None


@pytest.mark.parametrize(
    ("smoother", "message"),
    [
        pytest.param({"id": "ewma", "alpha": 0.05}, "half_life_sec: null", id="alpha-with-half-life"),
        pytest.param({"id": "ewma", "half_life_sec": None}, "half_life_sec or alpha", id="neither"),
        pytest.param(
            {"id": "ewma", "half_life_sec": None, "alpha": 1.5}, r"alpha must be in \(0, 1\)", id="alpha-range"
        ),
        pytest.param({"id": "ewma", "half_life_sec": None, "alpha": []}, "non-empty", id="empty-list"),
        pytest.param({"id": "ewma", "half_life_sec": None, "alpha": [0.1, True]}, "number", id="bool-in-list"),
        pytest.param({"id": "ewma", "half_life_sec": None, "alpha": [0.1, "x"]}, "number", id="string-in-list"),
        pytest.param({"id": "ewma", "half_life_sec": [4.0, -1.0]}, "half_life_sec must be positive", id="half-life"),
        pytest.param({"id": "ewma", "half_life_sec": {"a": 1.0}}, "half_life_sec", id="mapping"),
    ],
)
def test_an_invalid_ewma_gain_is_refused_at_resolve(smoother: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        resolve_spec(synthetic_spec(smoother=smoother))


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(Ewma(half_life_sec=None, alpha=[0.1, 0.2, 0.3]), id="ewma-alpha"),
        pytest.param(Ewma(half_life_sec=[1.0, 2.0]), id="ewma-half-life"),
        pytest.param(KalmanLocalLevel(alpha=[0.1, 0.2, 0.3]), id="kalman"),
        pytest.param(KalmanAdaptive(alpha=[0.1, 0.2, 0.3]), id="adaptive"),
        pytest.param(KalmanFixedLag(alpha=[0.1, 0.2, 0.3]), id="fixed-lag"),
    ],
)
def test_a_per_band_list_whose_length_is_not_the_band_count_is_refused_at_apply(step: Any) -> None:
    index = _index(per_trial=10)
    with pytest.raises(CapabilityError, match="one value per band"):
        step.apply(_features(index), StreamLayout.natural(index))
    assert issubclass(CapabilityError, ValueError)


@pytest.mark.parametrize(
    ("smoother", "name"),
    [
        pytest.param({"id": "ewma", "half_life_sec": None, "alpha": [0.1, 0.2, 0.3]}, "alpha", id="ewma-alpha"),
        pytest.param({"id": "ewma", "half_life_sec": [1.0, 2.0]}, "half_life_sec", id="ewma-half-life"),
        pytest.param({"id": "kalman_local_level", "alpha": [0.1, 0.2, 0.3]}, "alpha", id="kalman"),
        pytest.param({"id": "kalman_adaptive", "alpha": [0.1, 0.2, 0.3]}, "alpha", id="adaptive"),
        pytest.param({"id": "kalman_fixed_lag", "alpha": [0.1, 0.2, 0.3]}, "alpha", id="fixed-lag"),
    ],
)
def test_a_per_band_list_whose_length_is_not_the_band_count_is_refused_at_plan(
    smoother: dict[str, Any], name: str, no_loading: None
) -> None:
    resolved = resolve_spec(synthetic_spec(smoother=smoother))
    with pytest.raises(CapabilityError, match=rf"smoother '{smoother['id']}' {name} lists .* 5 band\(s\)"):
        plan(resolved)


def test_the_per_band_list_is_counted_against_the_bands_after_an_earlier_contrasts_step(no_loading: None) -> None:
    """adjacent_4 before the smoother turns five bands into nine, which is what the smoother receives."""
    sections: dict[str, Any] = {
        "contrasts": {"id": "band_contrasts", "band_contrasts": "adjacent_4"},
        "assembly": {"id": "flatten"},
        "representation": {"order": ["features", "contrasts", "smoother", "baseline", "assembly"]},
    }
    with pytest.raises(CapabilityError, match=r"lists 5 value\(s\).* 9 band\(s\)"):
        plan(resolve_spec(synthetic_spec(smoother={"id": "kalman_local_level", "alpha": [0.1] * 5}, **sections)))
    assert plan(resolve_spec(synthetic_spec(smoother={"id": "kalman_local_level", "alpha": [0.1] * 9}, **sections)))


# kalman_local_level: per-band alpha


def test_kalman_local_level_resolves_to_exactly_its_old_parameters() -> None:
    assert REGISTRY.resolve_params("smoother", "kalman_local_level", {}) == {
        "alpha": 0.05, "initial_gain": 0.5, "reset": "per_trial", "initial_state": "first_observation",
    }


def test_kalman_local_level_per_band_alpha_equals_the_source_filter_band_by_band() -> None:
    index = _index(per_trial=60)
    features = _features(index)
    out = KalmanLocalLevel(alpha=PER_BAND, reset="per_session").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, per_band(features.x, smooth_opt_kalman, PER_BAND))


def test_kalman_local_level_per_band_alpha_is_causal() -> None:
    index = _index(n_trials=2, per_trial=20)
    features = _features(index)
    layout = StreamLayout.natural(index)
    step = KalmanLocalLevel(alpha=PER_BAND, reset="per_session")
    later = step.apply(_later_rows_changed(features, 24), layout)
    assert np.array_equal(step.apply(features, layout).x[:25], later.x[:25])


def test_a_gain_ramp_with_a_per_band_alpha_is_refused_as_ambiguous() -> None:
    with pytest.raises(SpecError, match="gain_ramp"):
        resolve_spec(synthetic_spec(smoother={"id": "kalman_local_level", "alpha": PER_BAND, "gain_ramp": [0.5, 0.05]}))


def test_the_gain_ramp_alias_still_sets_the_initial_gain() -> None:
    spec = resolve_spec(synthetic_spec(smoother={"id": "kalman_local_level", "alpha": 0.05, "gain_ramp": [0.4, 0.05]}))
    assert spec.section("smoother")["initial_gain"] == 0.4
    assert "gain_ramp" not in spec.section("smoother")


@pytest.mark.parametrize("alpha", [[0.1, 1.0], [0.0], [0.2, False]])
def test_a_per_band_alpha_outside_the_open_unit_interval_is_refused(alpha: list[Any]) -> None:
    with pytest.raises(SpecError, match="alpha"):
        resolve_spec(synthetic_spec(smoother={"id": "kalman_local_level", "alpha": alpha}))


# kalman_adaptive


def test_kalman_adaptive_equals_the_smooth_opt_loop_bit_for_bit() -> None:
    index = _index(per_trial=80)
    features = _features(index, shift=6.0)
    step = KalmanAdaptive(alpha=PER_BAND, threshold=3.0, reset="per_session")
    out = step.apply(features, StreamLayout.natural(index))
    expected = per_band(features.x, smooth_opt_kalman, PER_BAND, adapt=3.0)
    assert np.array_equal(out.x, expected)
    plain = per_band(features.x, smooth_opt_kalman, PER_BAND)
    assert not np.array_equal(out.x, plain), "the level shift should have reset the variance somewhere"


def test_kalman_adaptive_resets_the_variance_to_the_initial_variance_of_its_initial_gain() -> None:
    index = _index(per_trial=80)
    features = _features(index, shift=6.0)
    step = KalmanAdaptive(alpha=0.02, threshold=2.0, initial_gain=0.8, reset="per_session")
    out = step.apply(features, StreamLayout.natural(index))
    expected = per_band(features.x, smooth_opt_kalman, [0.02] * 5, adapt=2.0, p0=0.8 / (1.0 - 0.8))
    assert np.array_equal(out.x, expected)


def test_kalman_adaptive_defaults_follow_the_source_experiment() -> None:
    assert REGISTRY.resolve_params("smoother", "kalman_adaptive", {}) == {
        "alpha": 0.02, "threshold": 3.0, "initial_gain": 0.5, "reset": "per_trial",
        "initial_state": "first_observation",
    }


def test_kalman_adaptive_is_causal_and_restarts_at_each_trial() -> None:
    index = _index(n_trials=3, per_trial=15)
    features = _features(index, shift=5.0)
    layout = StreamLayout.natural(index)
    step = KalmanAdaptive(reset="per_trial")
    out = step.apply(features, layout)
    assert np.array_equal(out.x[:20], step.apply(_later_rows_changed(features, 19), layout).x[:20])
    for segment in layout.segments("per_trial"):
        assert np.array_equal(out.x[segment[0]], features.x[segment[0]])
    earlier = features.x.copy()
    earlier[:15] -= 2.0
    assert np.array_equal(out.x[15:], step.apply(features.with_values(earlier), layout).x[15:])
    assert step.state_scope == "trial"
    assert KalmanAdaptive(reset="per_session").state_scope == "recording"


@pytest.mark.parametrize("threshold", [0.0, -1.0])
def test_a_non_positive_innovation_threshold_is_refused(threshold: float) -> None:
    with pytest.raises(SpecError, match="threshold"):
        resolve_spec(synthetic_spec(smoother={"id": "kalman_adaptive", "threshold": threshold}))


# kalman_fixed_lag


def test_kalman_fixed_lag_equals_the_smooth_opt_loop_bit_for_bit() -> None:
    index = _index(per_trial=60)
    features = _features(index)
    out = KalmanFixedLag(alpha=PER_BAND, lag_sec=5.0, reset="per_session").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, per_band(features.x, smooth_opt_kalman, PER_BAND, lag=5))


def test_kalman_fixed_lag_is_the_posterior_mean_given_the_data_up_to_the_lag() -> None:
    index = _index(per_trial=25)
    features = _features(index)
    alpha, gain, lag = 0.1, 0.5, 4
    out = KalmanFixedLag(alpha=alpha, initial_gain=gain, lag_sec=float(lag), reset="per_session").apply(
        features, StreamLayout.natural(index)
    )
    q, p0 = alpha * alpha / (1.0 - alpha), gain / (1.0 - gain)
    z = features.x[:, 1, 2]
    for t in range(len(z)):
        end = min(len(z) - 1, t + lag)
        assert math.isclose(out.x[t, 1, 2], posterior_mean(z[: end + 1], z[0], p0, q, 1.0)[t], abs_tol=1e-10)


def test_kalman_fixed_lag_reads_exactly_lag_rows_ahead() -> None:
    index = _index(per_trial=30, hop=0.5)
    features = _features(index)
    layout = StreamLayout.natural(index)
    step = KalmanFixedLag(lag_sec=2.0, reset="per_session")
    out = step.apply(features, layout)
    assert np.array_equal(out.x, per_band(features.x, smooth_opt_kalman, [0.05] * 5, lag=4))
    t = 10
    assert np.array_equal(out.x[: t + 1], step.apply(_later_rows_changed(features, t + 4), layout).x[: t + 1])
    assert not np.allclose(out.x[t], step.apply(_later_rows_changed(features, t + 3), layout).x[t])


def test_kalman_fixed_lag_never_reads_across_a_reset() -> None:
    index = _index(n_trials=2, per_trial=12)
    features = _features(index)
    layout = StreamLayout.natural(index)
    step = KalmanFixedLag(lag_sec=5.0, reset="per_trial")
    out = step.apply(features, layout)
    assert np.array_equal(out.x[:12], step.apply(_later_rows_changed(features, 11), layout).x[:12])
    assert np.array_equal(out.x[:12], per_band(features.x[:12], smooth_opt_kalman, [0.05] * 5, lag=5))
    assert step.state_scope == "trial" and step.estimation_scope is None


def test_kalman_fixed_lag_is_registered_non_causal_and_whole_recording_when_it_does_not_reset() -> None:
    component = REGISTRY.get("smoother", "kalman_fixed_lag")
    assert component.causal is False and component.fold_safe is True
    step = KalmanFixedLag(reset="per_session")
    assert step.state_scope == "recording" and step.estimation_scope == "recording"
    assert REGISTRY.resolve_params("smoother", "kalman_fixed_lag", {}) == {
        "alpha": 0.05, "initial_gain": 0.5, "lag_sec": 5.0, "reset": "per_trial", "initial_state": "first_observation",
    }


@pytest.mark.parametrize("lag", [0.0, -1.0])
def test_a_fixed_lag_that_is_not_positive_is_refused_at_resolve(lag: float) -> None:
    with pytest.raises(SpecError, match="lag_sec"):
        resolve_spec(synthetic_spec(smoother={"id": "kalman_fixed_lag", "lag_sec": lag}))


def test_a_fixed_lag_that_is_not_a_whole_number_of_epochs_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(synthetic_spec(smoother={"id": "kalman_fixed_lag", "lag_sec": 2.5}))
    with pytest.raises(CapabilityError, match="whole number of epochs"):
        plan(spec)


def test_a_fixed_lag_on_a_dataset_that_does_not_declare_its_hop_is_checked_with_the_hop_of_the_features() -> None:
    """As the baselines do: no refusal before loading, and the lag checked against the hop read off the onsets."""
    capabilities = SyntheticAdapter().capabilities(None)
    undeclared = replace(capabilities, hop_sec=None)
    assert KalmanFixedLag(lag_sec=2.0).problems(capabilities) == []
    assert KalmanFixedLag(lag_sec=2.5).problems(undeclared) == []
    assert KalmanFixedLag(lag_sec=2.5).problems(capabilities) != []
    index = _index(per_trial=12, hop=None)
    features = _features(index)
    assert index.hop_sec is None and index.require_hop_sec() == 1.0
    with pytest.raises(CapabilityError, match="lag_sec 2.5 s is not a whole number of epochs"):
        KalmanFixedLag(lag_sec=2.5).apply(features, StreamLayout.natural(index))
    out = KalmanFixedLag(lag_sec=2.0, reset="per_session").apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, per_band(features.x, smooth_opt_kalman, [0.05] * 5, lag=2))


def test_a_fixed_lag_that_is_not_a_whole_number_of_epochs_is_refused_at_apply() -> None:
    index = _index(per_trial=10, hop=1.0)
    with pytest.raises(CapabilityError, match="whole number of epochs"):
        KalmanFixedLag(lag_sec=2.5).apply(_features(index), StreamLayout.natural(index))


def test_a_smoother_that_reads_ahead_across_trials_is_refused_under_a_within_session_split(no_loading: None) -> None:
    spec = resolve_spec(synthetic_spec(
        smoother={"id": "kalman_fixed_lag", "reset": "per_session"},
        protocol={"id": "within_session", "test_trials": [5, 6]},
    ))
    with pytest.raises(CapabilityError, match="whole recording"):
        plan(spec)


# lds


def test_lds_with_rts_is_the_posterior_mean_under_a_segment_mean_prior() -> None:
    index = _index(per_trial=30)
    features = _features(index)
    out = Lds(reset="per_session").apply(features, StreamLayout.natural(index))
    for channel in range(3):
        for band in range(5):
            z = features.x[:, channel, band]
            expected = posterior_mean(z, float(z.mean()), 0.01, 0.0001, 1.0)
            assert np.allclose(out.x[:, channel, band], expected, rtol=0.0, atol=1e-10)


def test_lds_without_rts_is_the_forward_filter() -> None:
    index = _index(per_trial=20)
    features = _features(index)
    out = Lds(reset="per_session", rts=False, prior_variance=0.5, process_noise=0.01, observation_noise=2.0).apply(
        features, StreamLayout.natural(index)
    )
    z = features.x[:, 0, 4]
    prior = float(z.mean())
    for t in range(len(z)):
        assert math.isclose(out.x[t, 0, 4], posterior_mean(z[: t + 1], prior, 0.5, 0.01, 2.0)[t], abs_tol=1e-10)


def test_lds_is_non_causal_and_restarts_at_each_trial() -> None:
    index = _index(n_trials=2, per_trial=15)
    features = _features(index)
    layout = StreamLayout.natural(index)
    for rts in (True, False):
        step = Lds(reset="per_trial", rts=rts)
        out = step.apply(features, layout)
        future = _later_rows_changed(features, 9)
        assert not np.allclose(out.x[:10], step.apply(future, layout).x[:10])
        assert np.array_equal(out.x[:15], step.apply(_later_rows_changed(features, 14), layout).x[:15])
    component = REGISTRY.get("smoother", "lds")
    assert component.causal is False and component.fold_safe is True
    assert Lds().state_scope == "trial" and Lds().estimation_scope is None
    assert Lds(reset="per_session").state_scope == "recording"
    assert Lds(reset="per_session").estimation_scope == "recording"


def test_lds_defaults_are_the_seed_style_values() -> None:
    assert REGISTRY.resolve_params("smoother", "lds", {}) == {
        "reset": "per_trial", "prior_variance": 0.01, "process_noise": 0.0001, "observation_noise": 1.0, "rts": True,
    }


@pytest.mark.parametrize("name", ["prior_variance", "process_noise", "observation_noise"])
def test_a_non_positive_lds_variance_is_refused(name: str) -> None:
    with pytest.raises(SpecError, match=name):
        resolve_spec(synthetic_spec(smoother={"id": "lds", name: 0.0}))


# end to end


@pytest.mark.parametrize(
    ("smoother", "causal"),
    [
        pytest.param({"id": "ewma", "half_life_sec": None, "alpha": PER_BAND, "reset": "per_session"}, True, id="ewma"),
        pytest.param({"id": "kalman_local_level", "alpha": PER_BAND}, True, id="kalman"),
        pytest.param({"id": "kalman_adaptive"}, True, id="adaptive"),
        pytest.param({"id": "kalman_fixed_lag", "lag_sec": 2.0}, False, id="fixed-lag"),
        pytest.param({"id": "lds"}, False, id="lds"),
    ],
)
def test_each_smoother_runs_end_to_end_on_the_synthetic_dataset(smoother: dict[str, Any], causal: bool) -> None:
    record = run(resolve_spec(synthetic_spec(smoother=smoother)))
    assert record.derived["causal"] is causal
    assert 0.0 <= record.summary["value"] <= 1.0
