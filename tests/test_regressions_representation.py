"""Regression tests for the representation steps: montage, features, baselines, fitted baselines and assembly.

Each test pins one guarantee that was once broken: the pair features
hold one filtered stream at a time and name a band edge past Nyquist as
such; the plan warns when a linked-mastoid reference leaves the kept
channels rank deficient; the montage refuses a non-finite sample in any
channel it reads; a band set may not repeat a label, nor name a band
broadband beside the broadband stream; a warm-up that covers a whole
segment is refused rather than zeroing it; a fitted baseline writes the
parameters it ignores as null; a pool recording that lacks the calibration
trial is named as such; a fold's touched recording that lacks it is found
from the index alone; lags that become the same number of epochs are
refused, with one whole-epoch rule for every step; the fitted baselines name
a recording the way the record does; a declared calibration trial is checked
by the protocols' own helper; and every feature extractor declares whether
it takes band contrasts, hjorth declaring that it does not.
"""
from __future__ import annotations

import tracemalloc
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, EpochSet, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.fitting import RepresentationFit
from eegbench.protocols.base import Fold
from eegbench.registry import REGISTRY
from eegbench.representation.assembly import ContrastLagAssembly
from eegbench.representation.baseline import CalibrationReference, CausalWarmupZ, EwmaZ, _checked_reset
from eegbench.representation.features import BAND_SETS, canonical_bands
from eegbench.representation.fitted import PredictedSessionBaseline, SeededRunningMean
from eegbench.representation.montage import Montage
from eegbench.representation.smoother import Ewma, KalmanAdaptive, KalmanFixedLag, KalmanLocalLevel, Lds
from eegbench.representation.spatial import Covariance, LogEuclideanTangent
from eegbench.runner import plan
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout

STATELESS: dict[str, Any] = {
    "smoother": {"id": "none"},
    "baseline": {"id": "none"},
    "assembly": {"id": "flatten"},
    "model": {"id": "random_forest", "n_estimators": 3},
}
SMALL: dict[str, Any] = {"n_subjects": 2, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 4}


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _spec(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    return synthetic_spec(dataset={**SMALL, **(dataset or {})}, **{**STATELESS, **sections})


def _waveform(
    x: np.ndarray, fs: float = 200.0, ch_names: tuple[str, ...] | None = None, subject: int = 1, session: int = 1
) -> EpochSet:
    n = x.shape[0]
    index = EpochIndex(
        subject_id=np.full(n, subject), session_id=np.full(n, session), trial_id=np.ones(n, dtype=int),
        label=np.zeros(n, dtype=int), onset_sec=np.arange(n, dtype=float), label_level=LabelLevel.TRIAL,
        fs=fs, label_names=("a",), hop_sec=1.0,
    )
    names = ch_names or tuple(f"CH{i}" for i in range(x.shape[1]))
    return EpochSet(index=index, x=x, ch_names=names)


def _features(recordings: list[tuple[int, int]], n_trials: int, per_trial: int, missing: tuple = ()) -> FeatureSet:
    """Features of the given recordings, trial by trial at a 1 s hop, leaving out each (subject, session, trial)
    of missing."""
    rows = [
        (s, e, t, o)
        for s, e in recordings
        for t in range(1, n_trials + 1)
        if (s, e, t) not in missing
        for o in range(per_trial)
    ]
    columns = np.array(rows)
    index = EpochIndex(
        subject_id=columns[:, 0], session_id=columns[:, 1], trial_id=columns[:, 2],
        label=(columns[:, 2] - 1) % 2, onset_sec=np.arange(len(rows), dtype=float),
        label_level=LabelLevel.TRIAL, fs=100.0, label_names=("a", "b"), hop_sec=1.0,
    )
    x = np.random.default_rng(0).normal(size=(index.n_epochs, 2, 3))
    return FeatureSet(index=index, x=x, ch_names=("C0", "C1"), band_names=("b0", "b1", "b2"))


def _capabilities(hop: float = 1.0) -> Capabilities:
    return replace(SyntheticAdapter(n_channels=3).capabilities(None), hop_sec=hop, trial_ids=(1, 2, 3))


def _declaring_trials(monkeypatch: pytest.MonkeyPatch, lacking: dict[tuple[int, int], int]) -> None:
    """Make the synthetic adapter declare, per recording, its trials, the given recordings lacking one trial."""
    original = SyntheticAdapter.capabilities

    def capabilities(self: SyntheticAdapter, root: Any = None) -> Capabilities:
        declared = original(self, root)
        by_recording = {
            pair: tuple(trial for trial in declared.trial_ids if lacking.get(pair) != trial)
            for pair in declared.recordings
        }
        return replace(declared, trial_ids_by_recording=by_recording)

    monkeypatch.setattr(SyntheticAdapter, "capabilities", capabilities)


# spatial: one stream at a time, and the Nyquist message


def test_the_pair_features_hold_one_filtered_stream_at_a_time_and_give_the_same_numbers() -> None:
    x = np.random.default_rng(1).normal(scale=10.0, size=(200, 16, 200))
    epochs = _waveform(x)
    step = Covariance()
    tracemalloc.start()
    try:
        out = step.extract(epochs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * x.nbytes, f"peak {peak / x.nbytes:.1f} times the recording: every stream was held at once"
    streams = [x] + [
        sosfiltfilt(butter(4, [low, high], btype="band", fs=200.0, output="sos"), x, axis=-1)
        for _, low, high in BAND_SETS["low12"]
    ]
    rows, columns = np.triu_indices(16, k=1)
    for s, stream in enumerate(streams):
        centered = stream - stream.mean(axis=-1, keepdims=True)
        covariances = np.einsum("nct,ndt->ncd", centered, centered) / 200 + 1e-5 * np.eye(16)[None]
        expected = np.concatenate(
            [covariances[:, np.arange(16), np.arange(16)], covariances[:, rows, columns]], axis=1
        )
        assert np.array_equal(out.x[:, :, s], expected)


@pytest.mark.parametrize("extractor", [Covariance, LogEuclideanTangent])
def test_a_band_edge_past_nyquist_at_extraction_is_named_as_such_not_as_a_short_epoch(extractor: type) -> None:
    epochs = _waveform(np.random.default_rng(2).normal(size=(3, 3, 200)), fs=20.0)
    with pytest.raises(CapabilityError, match="Nyquist frequency 10.0 Hz") as caught:
        extractor().extract(epochs)
    assert "too short" not in str(caught.value)


# spatial: the linked-mastoid rank warning


def _rank_warnings(montage: dict[str, Any]) -> list[str]:
    spec = _spec(features={"id": "log_euclidean_tangent", "bands": None}, montage=montage)
    return [warning for warning in plan(resolve_spec(spec)).warnings if "linked-mastoid" in warning]


def test_pair_features_warn_when_the_selection_keeps_every_linked_mastoid(no_loading: None) -> None:
    kept = _rank_warnings({"id": "all_channels", "rereference": "linked_mastoid", "mastoids": ["CH0", "CH1"]})
    assert len(kept) == 1 and "rank C-1" in kept[0] and "log(ridge)" in kept[0]
    one = _rank_warnings({"id": "all_channels", "rereference": "linked_mastoid", "mastoids": ["CH0"]})
    assert len(one) == 1 and "CH0" in one[0] and "zero" in one[0]


def test_pair_features_do_not_warn_when_the_selection_drops_a_linked_mastoid(no_loading: None) -> None:
    montage = {"id": "custom", "channels": ["CH1", "CH2", "CH3"], "rereference": "linked_mastoid",
               "mastoids": ["CH0", "CH1"]}
    assert _rank_warnings(montage) == []


# montage: non-finite samples


def test_a_non_finite_sample_in_a_channel_the_common_average_reads_is_refused_naming_it() -> None:
    x = np.random.default_rng(3).normal(size=(2, 4, 7))
    x[0, 2, 5] = np.nan
    epochs = _waveform(x, ch_names=("A", "B", "C", "D"), subject=3, session=2)
    kept = Montage(channels=["A", "B"]).select(epochs)
    assert np.isfinite(kept.x).all()
    with pytest.raises(CapabilityError, match=r"subject 3 session 2 .*channel\(s\) C\b"):
        Montage(channels=["A", "B"], rereference="average").select(epochs)


def test_a_non_finite_sample_in_a_kept_channel_or_a_mastoid_is_refused() -> None:
    x = np.random.default_rng(4).normal(size=(2, 4, 7))
    x[1, 0, 3] = np.inf
    epochs = _waveform(x, ch_names=("A", "B", "TP9", "TP10"))
    with pytest.raises(CapabilityError, match=r"channel\(s\) A\b"):
        Montage(channels=["A", "B"]).select(epochs)
    y = np.random.default_rng(5).normal(size=(2, 4, 7))
    y[0, 3, 0] = np.nan
    mastoid = _waveform(y, ch_names=("A", "B", "TP9", "TP10"))
    with pytest.raises(CapabilityError, match=r"channel\(s\) TP10\b"):
        Montage(channels=["A", "B"], rereference="linked_mastoid").select(mastoid)


# features: band labels


def test_a_band_set_that_repeats_a_label_is_refused() -> None:
    bands = {"name": "twice", "edges": [["a", 1, 4], ["a", 4, 8], ["b", 8, 14]]}
    with pytest.raises(ValueError, match=r"\['a'\] more than once"):
        canonical_bands(bands)
    for features in ({"id": "de_stft", "bands": bands}, {"id": "kurtosis", "bands": bands},
                     {"id": "covariance", "bands": bands}):
        with pytest.raises(SpecError, match="more than once"):
            resolve_spec(_spec(features=features))


def test_pair_features_refuse_a_band_labelled_broadband_beside_the_broadband_stream() -> None:
    bands = {"name": "x", "edges": [["broadband", 8, 12]]}
    with pytest.raises(SpecError, match="broadband"):
        resolve_spec(_spec(features={"id": "covariance", "bands": bands}))
    assert LogEuclideanTangent(bands=bands, broadband=False).band_names == ("broadband",)


# baselines: a warm-up covering a whole segment


@pytest.mark.parametrize("step", [CausalWarmupZ(reset="per_trial"), EwmaZ(reset="per_trial")], ids=["warmup_z", "ewma"])
def test_a_warmup_that_covers_a_whole_segment_is_refused_rather_than_zeroing_it(step: Any) -> None:
    features = _features([(1, 1), (1, 2)], n_trials=4, per_trial=6)
    with pytest.raises(CapabilityError, match=r"subject 1 session 1 trial 1 has 6 epoch\(s\)"):
        step.apply(features, StreamLayout.natural(features.index))
    per_session = type(step)(reset="per_session")
    out = per_session.apply(features, StreamLayout.natural(features.index))
    assert np.count_nonzero(out.x.reshape(len(out.x), -1).any(axis=1)) == 2 * (24 - 20)


@pytest.mark.parametrize("baseline", ["causal_warmup_z", "ewma_z"])
def test_the_plan_refuses_a_per_trial_warmup_as_long_as_the_shortest_trial(baseline: str, no_loading: None) -> None:
    spec = _spec(dataset={"epochs_per_trial": 12}, baseline={"id": baseline, "reset": "per_trial"})
    with pytest.raises(CapabilityError, match="shortest trial"):
        plan(resolve_spec(spec))
    plan(resolve_spec(_spec(dataset={"epochs_per_trial": 21}, baseline={"id": baseline, "reset": "per_trial"})))


# fitted: ignored parameters are null


def _keys(baseline: dict[str, Any]) -> tuple[dict[str, Any], str]:
    spec = resolve_spec(synthetic_spec(baseline=baseline))
    again = resolve_spec(spec.as_dict())
    assert again.fingerprint.run == spec.fingerprint.run, "the canonical form is stable"
    return spec.sections["baseline"], spec.fingerprint.run


@pytest.mark.parametrize(
    ("fixed", "ignored"),
    [
        pytest.param({"id": "seeded_running_mean", "correction": "none"}, {"calibration_trial": [2, 5]}, id="seeded"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "global"},
                     {"calibration_trials": [[2], [3]], "ridge_alpha": [1.0, 3.0], "mlp_hidden": [[32, 16], [4]],
                      "mlp_max_iter": [1200, 5], "mlp_n_iter_no_change": [25, 3], "random_state": [42, 7]},
                     id="global"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "const"},
                     {"ridge_alpha": [1.0, 3.0], "mlp_hidden": [[32, 16], [4]], "random_state": [42, 7]},
                     id="const"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "ridge"},
                     {"mlp_hidden": [[32, 16], [4]], "mlp_max_iter": [1200, 5], "random_state": [42, 7]}, id="ridge"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "mlp"}, {"ridge_alpha": [1.0, 3.0]}, id="mlp"),
    ],
)
def test_parameters_a_fitted_baseline_ignores_are_written_null_so_runs_that_differ_only_in_them_share_keys(
    fixed: dict[str, Any], ignored: dict[str, list[Any]]
) -> None:
    for name, values in ignored.items():
        sections, runs = zip(*(_keys({**fixed, name: value}) for value in values))
        assert all(section[name] is None for section in sections), name
        assert len(set(runs)) == 1, name


@pytest.mark.parametrize(
    ("baseline", "match"),
    [
        pytest.param({"id": "seeded_running_mean", "calibration_trial": None}, "calibration_trial", id="seeded"),
        pytest.param({"id": "predicted_session_baseline", "calibration_trials": None}, "calibration_trials",
                     id="const-trials"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "ridge", "ridge_alpha": None}, "ridge_alpha",
                     id="ridge-alpha"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "mlp", "mlp_hidden": None}, "mlp_hidden",
                     id="mlp-hidden"),
        pytest.param({"id": "predicted_session_baseline", "predictor": "mlp", "random_state": None}, "random_state",
                     id="mlp-seed"),
    ],
)
def test_a_null_for_a_parameter_the_step_uses_is_refused(baseline: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(synthetic_spec(baseline=baseline))


def test_a_value_that_is_never_valid_is_refused_even_where_the_step_ignores_it() -> None:
    for params, match in (({"ridge_alpha": -1.0}, "ridge_alpha"), ({"mlp_hidden": [0]}, "mlp_hidden"),
                          ({"mlp_max_iter": 0}, "mlp_max_iter")):
        with pytest.raises(SpecError, match=match):
            resolve_spec(synthetic_spec(baseline={"id": "predicted_session_baseline", "predictor": "global", **params}))


# fitted: why a recording lacks the calibration trial


def test_a_pool_recording_that_does_not_hold_the_calibration_trial_is_named_as_such(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    _declaring_trials(monkeypatch, {(1, 2): 2})
    for baseline in ({"id": "predicted_session_baseline"}, {"id": "seeded_running_mean"}):
        spec = _spec(dataset={"n_sessions": 3, "n_trials": 4}, baseline=baseline)
        with pytest.raises(CapabilityError, match="s01_e2 that hold no row of it") as caught:
            plan(resolve_spec(spec))
        assert "exclude_trials" not in str(caught.value)


def test_a_pool_that_leaves_out_the_calibration_trial_names_the_protocol_exclusion(no_loading: None) -> None:
    spec = _spec(
        dataset={"n_sessions": 3, "n_trials": 4},
        baseline={"id": "seeded_running_mean", "fit_scope": "training_rows"},
        protocol={"id": "within_subject_cross_session", "exclude_trials": [2]},
    )
    message = r"s01_e2.*the protocol takes it out of the training rows \(exclude_trials"
    with pytest.raises(CapabilityError, match=message):
        plan(resolve_spec(spec))


def test_a_touched_recording_without_the_calibration_trial_is_found_from_the_index_alone() -> None:
    features = _features([(2, 1), (2, 2), (2, 3)], n_trials=3, per_trial=2, missing=((2, 3, 2),))
    index = features.index
    step = PredictedSessionBaseline()
    touched = np.arange(index.n_epochs)
    problems = step.touched_problems(index, touched, "s02_e3")
    assert len(problems) == 1 and "s02_e3" in problems[0] and "fold s02_e3" in problems[0]
    assert PredictedSessionBaseline(predictor="global").touched_problems(index, touched, "s02_e3") == []
    held = np.flatnonzero(index.session_id != 3)
    assert step.touched_problems(index, held, "s02_e1") == []


# fitted: the record's spelling of a recording


def test_the_fitted_baselines_name_a_recording_the_way_the_record_does() -> None:
    features = _features([(1, 1), (1, 2), (2, 1)], n_trials=3, per_trial=2, missing=((1, 2, 2),))
    index = features.index
    fold = Fold("s02_e1", train=np.flatnonzero(index.subject_id == 1), test=np.flatnonzero(index.subject_id == 2))
    fit = RepresentationFit(fold, features, StreamLayout.natural(index))
    with pytest.raises(CapabilityError, match="pool recording s01_e2 has no row"):
        SeededRunningMean().fit(fit)
    with pytest.raises(CapabilityError, match="recording s01_e2 has no row"):
        PredictedSessionBaseline().fit(fit)


# fitted and baseline: undeclared calibration trials


def test_undeclared_calibration_trials_are_refused_in_the_protocols_own_words() -> None:
    capabilities = _capabilities()
    steps = (
        (CalibrationReference(source="trials", trials=[2, 7]), "trials"),
        (SeededRunningMean(calibration_trial=7), "calibration_trial"),
        (PredictedSessionBaseline(calibration_trials=[2, 7]), "calibration_trials"),
    )
    for step, parameter in steps:
        assert step.problems(capabilities) == [
            f"baseline '{step.id}' parameter '{parameter}' names trial(s) [7] that the dataset selection does not "
            f"have; its trials are {list(capabilities.trial_ids)}"
        ]


# assembly and smoother: one whole-epoch rule


def test_lags_that_become_the_same_number_of_epochs_are_refused() -> None:
    capabilities = _capabilities()
    nearly = ContrastLagAssembly(lags_sec=[0, 5, 5.0000000001])
    problems = nearly.problems(capabilities, 5)
    assert problems and "5 and 5.0000000001 s both become 5 epoch(s)" in problems[0]
    features = _features([(1, 1)], n_trials=2, per_trial=8)
    with pytest.raises(CapabilityError, match="both become 5 epoch"):
        nearly.assemble(features, StreamLayout.natural(features.index))
    assert ContrastLagAssembly(lags_sec=[0, 5, 6]).problems(capabilities, 5) == []


def test_every_step_takes_a_duration_to_whole_epochs_by_the_same_rule() -> None:
    capabilities = _capabilities()
    off = 5.00001
    assert ContrastLagAssembly(lags_sec=[0, off]).problems(capabilities, 5)
    assert KalmanFixedLag(lag_sec=off).problems(capabilities)
    assert CausalWarmupZ(warmup_sec=off).problems(capabilities)
    close = 5.0 + 1e-12
    assert ContrastLagAssembly(lags_sec=[0, close]).problems(capabilities, 5) == []
    assert KalmanFixedLag(lag_sec=close).problems(capabilities) == []
    assert CausalWarmupZ(warmup_sec=close).problems(capabilities) == []


def test_every_smoother_refuses_an_unknown_reset_in_the_baselines_words() -> None:
    with pytest.raises(ValueError) as expected:
        _checked_reset("per_block")
    for smoother in (KalmanLocalLevel, Ewma, KalmanAdaptive, KalmanFixedLag, Lds):
        with pytest.raises(ValueError) as caught:
            smoother(reset="per_block")
        assert str(caught.value) == str(expected.value)


# features: band contrasts are declared, not assumed


def test_every_registered_feature_extractor_declares_whether_it_takes_band_contrasts() -> None:
    for component_id in REGISTRY.available("features"):
        factory = REGISTRY.get("features", component_id).factory
        declared = any("band_contrasts_ok" in vars(klass) for klass in getattr(factory, "__mro__", ()))
        assert declared, f"features '{component_id}' leaves band_contrasts_ok to the runner's default"
    assert REGISTRY.build("features", "hjorth").band_contrasts_ok is False
    assert REGISTRY.build("features", "de_stft").band_contrasts_ok is True


@pytest.mark.parametrize(
    ("contrasts", "assembly"),
    [
        pytest.param({"id": "bandrel"}, {"id": "flatten"}, id="bandrel"),
        pytest.param({"id": "band_contrasts", "band_contrasts": [[0, 1], [1, 2]]}, {"id": "flatten"}, id="pairs"),
        pytest.param({"id": "none"}, {"id": "contrast_lag", "band_contrasts": [[0, 1]]}, id="assembly_pairs"),
    ],
)
def test_band_contrasts_of_hjorth_parameters_are_refused_before_loading(
    contrasts: dict[str, Any], assembly: dict[str, Any], no_loading: None
) -> None:
    with_step = {"order": ["features", "contrasts", "smoother", "baseline", "assembly"]}
    order = with_step if contrasts["id"] != "none" else {}
    spec = _spec(features={"id": "hjorth"}, contrasts=contrasts, assembly=assembly, representation=order)
    with pytest.raises(CapabilityError, match="features 'hjorth' does not take band contrasts"):
        plan(resolve_spec(spec))
