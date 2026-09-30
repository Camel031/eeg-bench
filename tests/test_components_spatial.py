"""covariance and log_euclidean_tangent compute the reference arithmetic, and refuse what they cannot compute.

Each filter stream (broadband first, then each band through a Butterworth
sosfiltfilt) gives a channel covariance with ddof 0 plus ridge times the
identity. covariance returns its diagonal and then its strict upper triangle
row by row, raw; the tangent returns the same entries of the matrix logarithm
(eigenvalues floored at eig_floor), off-diagonals times sqrt(2). Both are
checked against an independent numpy computation, the tangent against a
transcription of the the earlier probe code probe path (probe_dortmund.py:170 with ridge
1e-5). Each epoch is computed on its own. The plan refuses bands the sampling
rate or the epoch cannot carry, contrasts on raw covariances, and electrode
names holding the pair separator, before any recording is read, and warns
where the numbers would be dominated by filter transients or a rank-deficient
covariance.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY
from eegbench.representation.assembly import FlattenAssembly
from eegbench.representation.base import PlanContext
from eegbench.representation.features import BAND_SETS
from eegbench.representation.spatial import Covariance, LogEuclideanTangent
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout

FS = 200.0
RIDGE = 1e-5
LOW12 = [(low, high) for _, low, high in BAND_SETS["low12"]]
SMALL: dict[str, Any] = {"n_subjects": 2, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 4, "n_channels": 3}
STATELESS: dict[str, Any] = {
    "smoother": {"id": "none"},
    "baseline": {"id": "none"},
    "assembly": {"id": "flatten"},
    "model": {"id": "random_forest", "n_estimators": 3},
}


def _epochs(x: np.ndarray, ch_names: tuple[str, ...] | None = None) -> EpochSet:
    n = x.shape[0]
    index = EpochIndex(
        subject_id=np.ones(n, dtype=int), session_id=np.ones(n, dtype=int), trial_id=np.ones(n, dtype=int),
        label=np.zeros(n, dtype=int), onset_sec=np.arange(n, dtype=float), label_level=LabelLevel.TRIAL,
        fs=FS, label_names=("a",), hop_sec=1.0,
    )
    names = ch_names or tuple(f"CH{i}" for i in range(x.shape[1]))
    return EpochSet(index=index, x=x, ch_names=names)


def _random(n_epochs: int = 3, n_channels: int = 4, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=10.0, size=(n_epochs, n_channels, int(FS)))


def _capabilities(**fields: Any) -> Capabilities:
    return replace(SyntheticAdapter(n_channels=3).capabilities(None), **fields)


def _spec(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    return synthetic_spec(dataset={**SMALL, **(dataset or {})}, **{**STATELESS, **sections})


def _streams(x: np.ndarray, bands: list[tuple[float, float]], order: int = 4) -> list[np.ndarray]:
    """The broadband epoch, then each band's zero-phase Butterworth copy, as in probe_dortmund.py:164-169."""
    out = [x]
    for band in bands:
        sos = butter(order, list(band), btype="band", fs=FS, output="sos")
        out.append(sosfiltfilt(sos, x, axis=-1))
    return out


# Transcribed from the earlier probe code: probe_tangent_map.py:48-50, stage_identity_cov_tstr.py:55-57,
# probe_repr_rawcosine.py:118-124.
def _sample_cov(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=-1, keepdims=True)
    return np.einsum("nct,ndt->ncd", xc, xc) / x.shape[-1]


def _logm(cov: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(cov)
    return np.einsum("nck,nk,ndk->ncd", v, np.log(np.clip(w, 1e-8, None)), v)


def _vec(covs: np.ndarray) -> np.ndarray:
    s = _logm(covs)
    c = s.shape[1]
    di = np.arange(c)
    iu = np.triu_indices(c, k=1)
    return np.concatenate([s[:, di, di], s[:, iu[0], iu[1]] * np.sqrt(2.0)], axis=1)


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


# Arithmetic


def test_covariance_is_the_population_covariance_of_each_filter_stream_plus_the_ridge() -> None:
    x = _random()
    features = Covariance().extract(_epochs(x))
    streams = _streams(x, LOW12)
    iu = np.triu_indices(4, k=1)
    for e in range(x.shape[0]):
        for s, stream in enumerate(streams):
            expected = np.cov(stream[e], bias=True) + RIDGE * np.eye(4)
            entries = np.concatenate([np.diag(expected), expected[iu]])
            np.testing.assert_allclose(features.x[e, :, s], entries, rtol=1e-10, atol=1e-12)


def test_the_tangent_equals_the_transcribed_probe_path_with_ridge_1e_5() -> None:
    x = _random(seed=1)
    features = LogEuclideanTangent().extract(_epochs(x))
    eye = np.eye(4)[None]
    for s, stream in enumerate(_streams(x, LOW12)):
        reference = _vec(_sample_cov(stream) + RIDGE * eye)
        np.testing.assert_allclose(features.x[:, :, s], reference, rtol=1e-12, atol=0)


def test_band_major_flattening_is_the_probes_stream_by_stream_concatenation() -> None:
    x = _random(seed=2)
    features = LogEuclideanTangent().extract(_epochs(x))
    design = FlattenAssembly(order="band_major").assemble(features, StreamLayout.natural(features.index))
    eye = np.eye(4)[None]
    reference = np.concatenate([_vec(_sample_cov(stream) + RIDGE * eye) for stream in _streams(x, LOW12)], axis=1)
    np.testing.assert_allclose(design.x, reference, rtol=1e-12, atol=0)


def test_the_tangent_vector_distance_is_the_frobenius_distance_of_the_matrix_logarithms() -> None:
    x = _random(n_epochs=2, seed=3)
    features = LogEuclideanTangent(bands=None).extract(_epochs(x))
    logs = _logm(_sample_cov(x) + RIDGE * np.eye(4)[None])
    assert np.isclose(np.linalg.norm(features.x[0, :, 0] - features.x[1, :, 0]), np.linalg.norm(logs[0] - logs[1]))


def test_pairs_are_named_and_ordered_diagonal_first_then_the_upper_triangle_by_row() -> None:
    features = Covariance(bands=None).extract(_epochs(_random(n_channels=3), ch_names=("F8", "FT8", "T7")))
    assert features.ch_names == ("F8~F8", "FT8~FT8", "T7~T7", "F8~FT8", "F8~T7", "FT8~T7")
    assert features.channel_kind == "pair"
    assert features.band_names == ("broadband",)
    assert Covariance().channel_names_out(("F8", "FT8", "T7")) == features.ch_names
    assert Covariance().channel_names_out(None) is None
    assert Covariance().n_channels_out(3) == 6 and LogEuclideanTangent().n_channels_out(62) == 1953


def test_stream_names_put_broadband_first_and_follow_the_band_set() -> None:
    names = LogEuclideanTangent().extract(_epochs(_random(n_epochs=1))).band_names
    assert names == ("broadband",) + tuple(label for label, _, _ in BAND_SETS["low12"])
    no_broadband = Covariance(bands="five_standard", broadband=False).extract(_epochs(_random(n_epochs=1)))
    assert no_broadband.band_names == ("delta", "theta", "alpha", "beta", "gamma")


def test_the_filter_order_and_the_ridge_are_the_ones_given() -> None:
    x = _random(seed=4)
    features = Covariance(bands="five_standard", broadband=False, filter_order=2, ridge=0.5).extract(_epochs(x))
    stream = _streams(x, [(1, 4)], order=2)[1]
    expected = np.cov(stream[0], bias=True) + 0.5 * np.eye(4)
    np.testing.assert_allclose(features.x[0, :4, 0], np.diag(expected), rtol=1e-10)


def test_a_rank_deficient_epoch_gives_finite_values() -> None:
    x = _random(n_epochs=2, seed=5)
    x[0] = 0.0
    x[1, 1] = x[1, 0]
    for extractor in (Covariance(), LogEuclideanTangent()):
        assert np.isfinite(extractor.extract(_epochs(x)).x).all()
    flat = LogEuclideanTangent(bands=None).extract(_epochs(x)).x[0, :, 0]
    np.testing.assert_allclose(flat[:4], np.log(RIDGE))
    np.testing.assert_allclose(flat[4:], 0.0, atol=1e-12)


def test_the_eigenvalue_floor_applies_below_the_ridge() -> None:
    x = np.zeros((1, 3, int(FS)))
    floored = LogEuclideanTangent(bands=None, ridge=0.0, eig_floor=1e-3).extract(_epochs(x)).x[0, :3, 0]
    np.testing.assert_allclose(floored, np.log(1e-3))


@pytest.mark.parametrize("extractor", [Covariance(), LogEuclideanTangent()], ids=["covariance", "tangent"])
def test_changing_one_epoch_leaves_every_other_epoch_unchanged(extractor: Any) -> None:
    x = _random(n_epochs=5, seed=6)
    changed = x.copy()
    changed[2] = np.random.default_rng(7).normal(scale=30.0, size=changed[2].shape)
    before = extractor.extract(_epochs(x)).x
    after = extractor.extract(_epochs(changed)).x
    keep = [0, 1, 3, 4]
    assert np.array_equal(before[keep], after[keep])
    assert not np.allclose(before[2], after[2])


def test_an_electrode_name_holding_the_pair_separator_is_refused_at_extraction() -> None:
    with pytest.raises(CapabilityError, match="'~'"):
        Covariance(bands=None).extract(_epochs(_random(n_channels=2), ch_names=("A~B", "C")))


# Registration and construction


@pytest.mark.parametrize("component_id", ["covariance", "log_euclidean_tangent"])
def test_the_spatial_features_are_registered_causal_fold_safe_stateless_and_pair_shaped(component_id: str) -> None:
    component = REGISTRY.get("features", component_id)
    assert component.causal is True and component.fold_safe is True
    extractor = REGISTRY.build("features", component_id)
    assert extractor.state_scope == "none"
    assert extractor.channel_kind == "pair"
    assert extractor.band_contrasts_ok is (component_id == "log_euclidean_tangent")


def test_the_defaults_resolve_to_low12_plus_broadband_with_an_absolute_ridge() -> None:
    spec = resolve_spec(_spec(features={"id": "log_euclidean_tangent"}))
    section = spec.section("features")
    assert section["bands"]["name"] == "low12" and len(section["bands"]["edges"]) == 12
    assert (section["broadband"], section["filter_order"], section["ridge"], section["eig_floor"]) == (
        True, 4, 1e-5, 1e-8,
    )
    covariance = resolve_spec(_spec(features={"id": "covariance", "bands": None})).section("features")
    assert covariance["bands"] is None and "eig_floor" not in covariance


@pytest.mark.parametrize(
    ("params", "message"),
    [
        pytest.param({"bands": None, "broadband": False}, "no stream", id="no_stream"),
        pytest.param({"ridge": -1e-5}, "ridge must not be negative", id="negative_ridge"),
        pytest.param({"filter_order": 0}, "filter_order must be at least 1", id="zero_order"),
        pytest.param({"eig_floor": 0.0}, "eig_floor must be positive", id="zero_floor"),
    ],
)
def test_impossible_parameters_are_refused_when_the_spec_is_resolved(params: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        resolve_spec(_spec(features={"id": "log_euclidean_tangent", **params}))


# Plan refusals and warnings


def test_a_band_at_or_above_nyquist_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_spec(dataset={"fs": 24.0, "epoch_sec": 2.0}, features={"id": "covariance"}))
    with pytest.raises(CapabilityError, match="band b12_13 .* reaches the Nyquist frequency 12.0 Hz"):
        plan(spec)


def test_a_band_starting_at_0_hz_is_refused_before_loading(no_loading: None) -> None:
    bands = {"name": "dc", "edges": [["dc", 0, 2]]}
    spec = resolve_spec(_spec(features={"id": "covariance", "bands": bands}))
    with pytest.raises(CapabilityError, match="band dc starts at 0.0 Hz"):
        plan(spec)


def test_epochs_too_short_for_the_zero_phase_filter_are_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_spec(dataset={"epoch_sec": 0.1}, features={"id": "covariance"}))
    with pytest.raises(CapabilityError, match="epochs of 20 samples are too short"):
        plan(spec)


@pytest.mark.parametrize(
    ("contrasts", "assembly"),
    [
        pytest.param({"id": "bandrel"}, {"id": "flatten"}, id="bandrel"),
        pytest.param({"id": "band_contrasts", "band_contrasts": [[0, 1]]}, {"id": "flatten"}, id="band_contrasts"),
        pytest.param({"id": "none"}, {"id": "contrast_lag", "band_contrasts": [[0, 1]]}, id="assembly_pairs"),
    ],
)
def test_contrasts_on_raw_covariances_are_refused_before_loading(
    contrasts: dict[str, Any], assembly: dict[str, Any], no_loading: None
) -> None:
    with_step = {"order": ["features", "contrasts", "smoother", "baseline", "assembly"]}
    order = with_step if contrasts["id"] != "none" else {}
    spec = resolve_spec(
        _spec(features={"id": "covariance"}, contrasts=contrasts, assembly=assembly, representation=order)
    )
    with pytest.raises(CapabilityError, match="features 'covariance' does not take band contrasts"):
        plan(spec)


def test_contrasts_on_tangent_streams_are_accepted(no_loading: None) -> None:
    spec = resolve_spec(_spec(
        features={"id": "log_euclidean_tangent"},
        contrasts={"id": "band_contrasts", "band_contrasts": [[0, 1]]},
        representation={"order": ["features", "contrasts", "smoother", "baseline", "assembly"]},
    ))
    assert plan(spec).expected_width == 6 * 14


def test_an_electrode_name_holding_the_separator_is_refused_in_the_plan_context() -> None:
    capabilities = _capabilities(ch_names=("A~B", "C"))
    context = PlanContext(
        capabilities=capabilities, channels=("A~B", "C"), n_bands=None, features_id="covariance",
        reads_waveform=True,
    )
    problems = Covariance().plan_problems(context)
    assert len(problems) == 1 and "A~B" in problems[0]


def test_a_band_with_fewer_than_three_cycles_per_epoch_is_warned_about(no_loading: None) -> None:
    warnings = plan(resolve_spec(_spec(features={"id": "log_euclidean_tangent"}))).warnings
    cycles = [warning for warning in warnings if "cycles" in warning]
    assert len(cycles) == 1 and "b01_02" in cycles[0] and "1 s" in cycles[0]
    assert not any("cycles" in warning for warning in plan(resolve_spec(
        _spec(features={"id": "log_euclidean_tangent", "bands": "five_standard"}, dataset={"epoch_sec": 3.0})
    )).warnings)


def test_a_common_average_reference_under_these_features_is_warned_about(no_loading: None) -> None:
    montage = {"id": "custom", "channels": ["CH0", "CH1", "CH2"], "rereference": "average"}
    warnings = plan(resolve_spec(_spec(features={"id": "covariance", "bands": None}, montage=montage))).warnings
    assert any("rank" in warning and "log(ridge)" in warning for warning in warnings)


def test_an_unknown_epoch_length_or_channel_list_skips_the_check_with_a_warning() -> None:
    montage = REGISTRY.build("montage", "all_channels")
    unknown = Covariance().plan_warnings(_capabilities(epoch_sec=None, ch_names=()), montage)
    assert any("epoch length" in warning for warning in unknown)
    assert any("channel names" in warning for warning in unknown)
    assert Covariance().problems(_capabilities(epoch_sec=None)) == []


# End to end


@pytest.mark.parametrize("component_id", ["covariance", "log_euclidean_tangent"])
def test_each_spatial_feature_runs_end_to_end_on_three_electrodes(component_id: str) -> None:
    spec = resolve_spec(_spec(features={"id": component_id}))
    assert plan(spec).expected_width == 6 * 13
    result = run(spec)
    assert np.isfinite(result.summary["value"])
    assert result.derived["design_columns"] == 78
    assert result.derived["feature_channel_kind"] == "pair"
