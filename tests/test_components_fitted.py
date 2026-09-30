"""The fold-fitted baselines: seeded_running_mean, fitted_reference_channel, predicted_session_baseline, train_deploy.

Each must reproduce the source script it transcribes when fitted on the pool
that script used (the other subjects): seeded_running_mean the delta_bar
running mean of exp08 neutral_seeded_causal.py, fitted_reference_channel the
reference pick of exp01 realtime_norm.py, predicted_session_baseline the four
predictors of exp08 baseline_net.py. Each old loop is transcribed here and
compared bit for bit. seeded_running_mean without a hold must be causal and
with one must be refused where a protocol splits recordings; train_deploy
must give the training recordings the train baseline and every other
recording the deploy baseline, resolve its nested baselines through the
registry, and take its causal verdict from the deploy side. Each step must
refuse, before loading, what it cannot fit.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from conftest import synthetic_spec
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.fitting import RepresentationFit
from eegbench.protocols.base import Fold
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.spec import legacy_for_path, resolve_spec
from eegbench.spec.resolve import MISSING
from eegbench.stream import StreamLayout

CAL = 2
N_SUBJECTS, N_SESSIONS, N_TRIALS, PER_TRIAL = 4, 3, 5, 6
N_CHANNELS, N_BANDS = 4, 3


def _data(seed: int = 0) -> tuple[FeatureSet, StreamLayout]:
    """Features in the source's row order (subject, session, trial, time), streamed calibration trial first."""
    rows = [
        (s, e, t, o)
        for s in range(1, N_SUBJECTS + 1)
        for e in range(1, N_SESSIONS + 1)
        for t in range(1, N_TRIALS + 1)
        for o in range(PER_TRIAL)
    ]
    columns = np.array(rows)
    index = EpochIndex(
        subject_id=columns[:, 0], session_id=columns[:, 1], trial_id=columns[:, 2],
        label=(columns[:, 2] - 1) % 2, onset_sec=columns[:, 3].astype(float),
        label_level=LabelLevel.TRIAL, fs=100.0, label_names=("a", "b"), hop_sec=1.0,
    )
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(index.n_epochs, N_CHANNELS, N_BANDS)) + rng.normal(size=(1, N_CHANNELS, N_BANDS)) * 3
    x += (index.subject_id * 0.3 + index.session_id * 0.1)[:, None, None]
    features = FeatureSet(
        index=index, x=x, ch_names=tuple(f"C{i}" for i in range(N_CHANNELS)),
        band_names=tuple(f"b{i}" for i in range(N_BANDS)),
    )
    order = []
    keys = index.recording_key()
    for key in np.unique(keys):
        for trial in [CAL] + [t for t in range(1, N_TRIALS + 1) if t != CAL]:
            order.extend(np.flatnonzero((keys == key) & (index.trial_id == trial)))
    return features, StreamLayout.from_order(index, np.array(order))


def _fold(features: FeatureSet, subject: int, session: int = 1) -> Fold:
    index = features.index
    mine = index.subject_id == subject
    return Fold(
        f"s{subject:02d}_e{session}",
        train=np.flatnonzero(mine & (index.session_id != session)),
        test=np.flatnonzero(mine & (index.session_id == session)),
    )


def _apply_to_subject(step: Any, features: FeatureSet, layout: StreamLayout, subject: int) -> np.ndarray:
    fit = RepresentationFit(_fold(features, subject), features, layout)
    fitted = step.fit(fit)
    rows = np.flatnonzero(features.index.subject_id == subject)
    return fitted.apply(features.select(rows), layout.restrict(rows)).x


def _flat(features: FeatureSet) -> tuple[np.ndarray, ...]:
    index = features.index
    return (
        features.x.reshape(index.n_epochs, -1), index.subject_id, index.session_id, index.trial_id,
    )


# seeded_running_mean against exp08 neutral_seeded_causal.py (stream_baseline, correct=True)


def _old_seeded(features: FeatureSet, warm: int) -> np.ndarray:
    """Transcribed from neutral_seeded_causal.py:46-79 with sub/ses/tri/X from the features."""
    X, sub, ses, tri = _flat(features)
    key = sub * 10 + ses
    SKEYS = np.unique(key)
    rec_sub = np.array([sub[key == k][0] for k in SKEYS])
    MU = np.array([X[key == k].mean(0) for k in SKEYS])
    CM = np.array([X[(key == k) & (tri == CAL)].mean(0) for k in SKEYS])
    DEL = CM - MU
    DBAR = np.zeros_like(MU)
    for s in np.unique(rec_sub):
        te = np.where(rec_sub == s)[0]
        DBAR[te] = DEL[np.where(rec_sub != s)[0]].mean(0)
    B = np.zeros_like(X)
    for i, k in enumerate(SKEYS):
        rest = [t for t in range(1, N_TRIALS + 1) if t != CAL]
        order = [CAL] + rest
        idx = np.concatenate([np.where((key == k) & (tri == t))[0] for t in order])
        b = X[idx]
        n = np.arange(1, len(b) + 1)[:, None]
        mu = np.cumsum(b, 0) / n
        ncal = int((tri[idx] == CAL).sum())
        share = np.minimum(np.arange(1, len(b) + 1), ncal)[:, None] / n
        mu = mu - DBAR[i] * share
        if warm:
            mu[:warm] = mu[warm]
        B[idx] = mu
    return X - B


@pytest.mark.parametrize("hold", [0.0, 20.0])
def test_seeded_running_mean_reproduces_the_source_delta_bar_stream_bit_for_bit(hold: float) -> None:
    features, layout = _data()
    step = REGISTRY.build(
        "baseline", "seeded_running_mean", {"fit_scope": "other_subjects", "warmup_hold_sec": hold}
    )
    old = _old_seeded(features, int(hold))
    for subject in range(1, N_SUBJECTS + 1):
        rows = features.index.subject_id == subject
        got = _apply_to_subject(step, features, layout, subject).reshape(int(rows.sum()), -1)
        assert np.array_equal(got, old[rows])


def test_seeded_running_mean_without_a_hold_is_causal() -> None:
    features, layout = _data()
    step = REGISTRY.build("baseline", "seeded_running_mean", {"fit_scope": "other_subjects"})
    fitted = step.fit(RepresentationFit(_fold(features, 1), features, layout))
    rows = np.flatnonzero(features.index.subject_id == 1)
    part, local = features.select(rows), layout.restrict(rows)
    before = fitted.apply(part, local).x
    stream = local.stream_rows(0)
    changed = part.x.copy()
    changed[stream[20:]] += 100.0
    after = fitted.apply(part.with_values(changed), local).x
    assert np.array_equal(before[stream[:20]], after[stream[:20]])
    assert not np.array_equal(before[stream[20:]], after[stream[20:]])


def test_seeded_running_mean_without_correction_is_the_causal_running_mean_and_not_fitted() -> None:
    features, layout = _data()
    spec = resolve_spec(synthetic_spec(baseline={"id": "seeded_running_mean", "correction": "none"}))
    assert spec.is_fold_safe is True
    step = REGISTRY.build("baseline", "seeded_running_mean", {"correction": "none"})
    reference = REGISTRY.build("baseline", "causal_running_mean", {})
    assert not step.fold_fitted
    assert np.array_equal(step.apply(features, layout).x, reference.apply(features, layout).x)


def test_seeded_running_mean_without_correction_writes_its_ignored_fit_scope_null_so_both_spellings_share_keys(
) -> None:
    specs = [
        resolve_spec(synthetic_spec(baseline={"id": "seeded_running_mean", "correction": "none", "fit_scope": scope}))
        for scope in ("training_recordings", "other_subjects", None)
    ]
    assert all(spec.sections["baseline"]["fit_scope"] is None for spec in specs)
    assert len({spec.fingerprint.run for spec in specs}) == 1
    params = REGISTRY.resolve_params(
        "baseline", "seeded_running_mean", {"correction": "none", "fit_scope": "training_rows"}
    )
    assert params == REGISTRY.resolve_params("baseline", "seeded_running_mean", params), "the canonical form is stable"
    again = resolve_spec(specs[0].as_dict())
    assert again.sections["baseline"] == specs[0].sections["baseline"]
    assert again.fingerprint.run == specs[0].fingerprint.run
    fitted = REGISTRY.resolve_params("baseline", "seeded_running_mean", {"fit_scope": "other_subjects"})
    assert fitted["fit_scope"] == "other_subjects"
    with pytest.raises(SpecError, match="fit_scope"):
        resolve_spec(synthetic_spec(baseline={"id": "seeded_running_mean", "fit_scope": None}))


def test_seeded_running_mean_flags_follow_the_hold_and_the_correction() -> None:
    held = REGISTRY.build("baseline", "seeded_running_mean", {"warmup_hold_sec": 20.0})
    assert held.estimation_scope == "recording" and held.fold_fitted and held.reads_trial_ids
    spec = resolve_spec(synthetic_spec(baseline={"id": "seeded_running_mean", "warmup_hold_sec": 20.0}))
    assert spec.is_causal is False
    assert resolve_spec(synthetic_spec(baseline={"id": "seeded_running_mean"})).is_causal is not False


def _small_spec(**sections: Any) -> dict[str, Any]:
    spec = synthetic_spec(
        {"n_subjects": 3, "n_sessions": 3, "n_trials": 4, "epochs_per_trial": 25, "n_channels": 3},
        smoother={"id": "none"}, assembly={"id": "flatten"}, task={"id": "classification"},
        model={"id": "random_forest", "n_estimators": 5},
    )
    spec.update(copy.deepcopy(sections))
    return spec


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def test_a_seeded_hold_is_refused_under_a_protocol_that_splits_recordings(no_loading: None) -> None:
    spec = _small_spec(
        baseline={"id": "seeded_running_mean", "warmup_hold_sec": 20.0, "fit_scope": "training_rows"},
        protocol={"id": "within_session", "test_trials": [4]},
    )
    with pytest.raises(CapabilityError, match="whole recording"):
        plan(resolve_spec(spec))


def test_a_pool_without_the_calibration_trial_is_refused_before_loading(no_loading: None) -> None:
    spec = _small_spec(
        baseline={"id": "seeded_running_mean", "fit_scope": "training_rows"},
        protocol={"id": "within_subject_cross_session", "exclude_trials": [2]},
    )
    with pytest.raises(CapabilityError, match="calibration trial 2"):
        plan(resolve_spec(spec))


def test_an_undeclared_calibration_trial_is_refused_before_loading(no_loading: None) -> None:
    spec = _small_spec(baseline={"id": "seeded_running_mean", "calibration_trial": 9})
    with pytest.raises(CapabilityError, match="9"):
        plan(resolve_spec(spec))


def test_a_seeded_run_end_to_end_records_delta_bar_per_fold() -> None:
    spec = _small_spec(
        baseline={"id": "seeded_running_mean"},
        protocol={"id": "within_subject_cross_session", "exclude_trials": [2]},
    )
    record = run(resolve_spec(spec))
    assert len(record.folds) == 9
    entry = record.folds[0].representation["baseline"]
    assert entry["fit_scope"] == "training_recordings" and entry["pool"]["recordings"] == ["s01_e2", "s01_e3"]
    assert entry["values"]["calibration_trial"] == 2
    assert record.derived["fold_safe"] is True


# fitted_reference_channel against exp01 realtime_norm.py (pick_reference, _diff_ref, _ratio_ref)


def _old_reference(features: FeatureSet, train_subjects: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """Transcribed from realtime_norm.py:56-79."""
    X3 = features.x
    sub, ses = features.index.subject_id, features.index.session_id
    key = sub * 10 + ses
    SKEYS = np.unique(key)
    NB = X3.shape[2]
    ks = [k for k in SKEYS if (k // 10) in train_subjects]
    sm = np.array([X3[key == k].mean(0) for k in ks])
    sd = sm.std(0)
    ref = sd.argmin(0)
    return X3 - X3[:, ref, np.arange(NB)][:, None, :], X3 / X3[:, ref, np.arange(NB)][:, None, :]


@pytest.mark.parametrize("mode", ["subtract", "divide"])
def test_fitted_reference_channel_reproduces_the_source_pick_bit_for_bit(mode: str) -> None:
    features, layout = _data(seed=4)
    step = REGISTRY.build("baseline", "fitted_reference_channel", {"mode": mode, "fit_scope": "other_subjects"})
    for subject in range(1, N_SUBJECTS + 1):
        diff, ratio = _old_reference(features, set(range(1, N_SUBJECTS + 1)) - {subject})
        rows = features.index.subject_id == subject
        expected = diff if mode == "subtract" else ratio
        assert np.array_equal(_apply_to_subject(step, features, layout, subject), expected[rows])


def test_fitted_reference_channel_breaks_ties_at_the_lowest_channel_index() -> None:
    features, layout = _data()
    x = features.x.copy()
    x[:, 3, :] = x[:, 1, :]  # channels 1 and 3 have identical across-recording deviations
    x[:, [0, 2], :] *= 10.0
    step = REGISTRY.build("baseline", "fitted_reference_channel", {"fit_scope": "other_subjects"})
    fitted = step.fit(RepresentationFit(_fold(features, 1), features.with_values(x), layout))
    assert fitted.fitted_values()["reference"] == {name: "C1" for name in features.band_names}


def test_fitted_reference_channel_refuses_a_pool_of_one_recording(no_loading: None) -> None:
    spec = _small_spec(
        baseline={"id": "fitted_reference_channel"}, dataset={**_small_spec()["dataset"], "n_sessions": 2},
        protocol={"id": "within_subject_cross_session"},
    )
    with pytest.raises(CapabilityError, match="two recordings"):
        plan(resolve_spec(spec))


# predicted_session_baseline against exp08 baseline_net.py (predict_mu)


def _old_predicted(features: FeatureSet, kind: str, test_subject: int) -> np.ndarray:
    """Transcribed from baseline_net.py:40-85 and the end-to-end Z = X - MUHAT[REC], one test subject."""
    X, sub, ses, tri = _flat(features)
    NF = X.shape[1]
    C, NBANDS = features.n_channels, features.n_bands
    key = sub * 10 + ses
    SKEYS = np.unique(key)
    REC = np.searchsorted(SKEYS, key)
    rec_sub = np.array([sub[key == k][0] for k in SKEYS])
    MU = np.array([X[key == k].mean(0) for k in SKEYS])
    CM = np.array([X[(key == k) & np.isin(tri, [CAL])].mean(0) for k in SKEYS])
    CS = np.array([X[(key == k) & np.isin(tri, [CAL])].std(0) for k in SKEYS])
    BAND_ID = np.tile(np.arange(NBANDS), C)

    def feats(idx: np.ndarray) -> np.ndarray:
        m, s = CM[idx], CS[idx]
        rowmean = m.reshape(len(idx), C, NBANDS).mean(2, keepdims=True)
        rowmean = np.repeat(rowmean, NBANDS, 2).reshape(len(idx), NF)
        oh = np.eye(NBANDS)[BAND_ID][None].repeat(len(idx), 0)
        Z = np.concatenate([m[:, :, None], s[:, :, None], (m - rowmean)[:, :, None], oh], 2)
        return Z.reshape(-1, Z.shape[2])

    def predict_mu(train_recs: np.ndarray, test_recs: np.ndarray) -> np.ndarray:
        if kind == "global":
            return np.repeat(MU[train_recs].mean(0)[None], len(test_recs), 0)
        if kind == "const":
            return CM[test_recs] + (MU[train_recs] - CM[train_recs]).mean(0)
        Xtr, ytr = feats(train_recs), MU[train_recs].ravel()
        Xte = feats(test_recs)
        sc = StandardScaler().fit(Xtr)
        if kind == "ridge":
            mdl = Ridge(alpha=1.0)
        else:
            # The source passed (32, 16) positionally, its sklearn's hidden_layer_sizes; 1.9 puts loss first.
            mdl = MLPRegressor(
                hidden_layer_sizes=(32, 16), max_iter=1200, random_state=42, early_stopping=True,
                n_iter_no_change=25,
            )
        mdl.fit(sc.transform(Xtr), ytr)
        return mdl.predict(sc.transform(Xte)).reshape(len(test_recs), NF)

    MUHAT = np.zeros_like(MU)
    te = np.where(rec_sub == test_subject)[0]
    tr = np.where(rec_sub != test_subject)[0]
    MUHAT[te] = predict_mu(tr, te)
    return (X - MUHAT[REC])[sub == test_subject]


@pytest.mark.parametrize("predictor", ["global", "const", "ridge", "mlp"])
def test_predicted_session_baseline_reproduces_the_source_predictor_bit_for_bit(predictor: str) -> None:
    features, layout = _data(seed=7)
    step = REGISTRY.build(
        "baseline", "predicted_session_baseline", {"predictor": predictor, "fit_scope": "other_subjects"}
    )
    for subject in (1, 3):
        rows = features.index.subject_id == subject
        got = _apply_to_subject(step, features, layout, subject).reshape(int(rows.sum()), -1)
        assert np.array_equal(got, _old_predicted(features, predictor, subject))


def test_an_mlp_predictor_that_stops_before_converging_keeps_the_warning_in_its_fit_and_reissues_it() -> None:
    features, layout = _data(seed=7)
    stopped = REGISTRY.build(
        "baseline", "predicted_session_baseline", {"predictor": "mlp", "mlp_max_iter": 1, "fit_scope": "other_subjects"}
    )
    with pytest.warns(ConvergenceWarning):
        fitted = stopped.fit(RepresentationFit(_fold(features, 1), features, layout))
    (message,) = fitted.fitted_values()["convergence_warnings"]
    assert "Maximum iterations (1)" in message
    ridge = REGISTRY.build(
        "baseline", "predicted_session_baseline", {"predictor": "ridge", "fit_scope": "other_subjects"}
    )
    fitted_ridge = ridge.fit(RepresentationFit(_fold(features, 1), features, layout))
    assert "convergence_warnings" not in fitted_ridge.fitted_values()


def test_the_fold_record_of_an_mlp_predictor_run_lists_its_convergence_warnings() -> None:
    spec = _small_spec(baseline={"id": "predicted_session_baseline", "predictor": "mlp", "mlp_max_iter": 1})
    with pytest.warns(ConvergenceWarning):
        record = run(resolve_spec(spec))
    for fold in record.folds:
        warnings = fold.representation["baseline"]["values"]["convergence_warnings"]
        assert warnings and all(isinstance(warning, str) and "Maximum iterations" in warning for warning in warnings)


def test_predicted_session_baseline_flags_follow_the_predictor() -> None:
    fixed = REGISTRY.build("baseline", "predicted_session_baseline", {"predictor": "global"})
    assert fixed.state_scope == "none" and fixed.estimation_scope is None and not fixed.reads_trial_ids
    const = REGISTRY.build("baseline", "predicted_session_baseline", {})
    assert const.state_scope == "recording" and const.estimation_scope == "recording" and const.reads_trial_ids
    assert resolve_spec(synthetic_spec(baseline={"id": "predicted_session_baseline", "predictor": "global"})).is_causal
    assert resolve_spec(synthetic_spec(baseline={"id": "predicted_session_baseline"})).is_causal is False


def test_predicted_session_baseline_refuses_bad_parameters() -> None:
    with pytest.raises(SpecError, match="calibration_trials"):
        resolve_spec(synthetic_spec(baseline={"id": "predicted_session_baseline", "calibration_trials": []}))
    with pytest.raises(SpecError, match="mlp_hidden"):
        resolve_spec(synthetic_spec(baseline={"id": "predicted_session_baseline", "mlp_hidden": [0]}))
    with pytest.raises(SpecError, match="ridge_alpha"):
        resolve_spec(synthetic_spec(baseline={"id": "predicted_session_baseline", "ridge_alpha": -1.0}))


def test_the_replayed_stimulus_warning_names_a_step_that_reads_trial_ids_on_other_subjects() -> None:
    spec = _small_spec(
        dataset={**_small_spec()["dataset"], "repeated_stimuli": True},
        baseline={"id": "predicted_session_baseline", "fit_scope": "other_subjects"},
    )
    warnings = plan(resolve_spec(spec)).warnings
    assert any("trial ids" in w and "predicted_session_baseline" in w for w in warnings)
    spec["baseline"] = {"id": "fitted_reference_channel", "fit_scope": "other_subjects"}
    assert not any("trial ids" in w for w in plan(resolve_spec(spec)).warnings)


# train_deploy


def test_train_deploy_resolves_its_nested_baselines_with_their_defaults() -> None:
    spec = resolve_spec(synthetic_spec(baseline={"id": "train_deploy"}))
    section = spec.section("baseline")
    assert section["train"] == {"id": "whole_session_mean"}
    assert section["deploy"]["id"] == "calibration_reference"
    assert section["deploy"]["source"] == "trials" and section["deploy"]["mode"] == "subtract"
    assert section["deploy"]["sd_floor"] == 1e-8
    assert spec.fingerprint.tiers["baseline.deploy.trials"] == 2
    again = resolve_spec(spec.as_dict())
    assert again.fingerprint.run == spec.fingerprint.run


def test_train_deploy_takes_an_id_alone_and_refuses_an_unknown_parameter() -> None:
    spec = resolve_spec(synthetic_spec(baseline={"id": "train_deploy", "deploy": "causal_running_mean"}))
    assert spec.section("baseline")["deploy"] == {"id": "causal_running_mean", "reset": "per_session"}
    with pytest.raises(SpecError, match="deploy"):
        resolve_spec(synthetic_spec(baseline={"id": "train_deploy", "deploy": {"id": "none", "bogus": 1}}))
    with pytest.raises(SpecError, match="train_deploy"):
        resolve_spec(synthetic_spec(baseline={"id": "train_deploy", "train": {"id": "train_deploy"}}))


class LocalMean:
    """Subtract each recording's mean (a baseline registered from outside eegbench, for the source digest)."""

    id = "local_mean"
    causal = False
    fold_safe = True
    state_scope = "recording"
    estimation_scope = "recording"

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return REGISTRY.build("baseline", "whole_session_mean", {}).apply(features, layout)


def test_a_nested_baseline_registered_outside_eegbench_is_recorded_with_its_source_digest() -> None:
    registry = REGISTRY.copy()
    registry.register("baseline", "local_mean", LocalMean, causal=False, fold_safe=True)
    spec = resolve_spec(synthetic_spec(baseline={"id": "train_deploy", "train": "local_mean"}), registry=registry)
    fields = spec.fingerprint.fields
    assert fields["environment.components.baseline.train"] not in (None, "eegbench", "unlocated")
    assert "environment.components.baseline.deploy" not in fields


def test_train_deploy_takes_its_causal_verdict_from_the_deploy_side() -> None:
    causal_deploy = synthetic_spec(baseline={"id": "train_deploy", "deploy": {"id": "causal_running_mean"}})
    assert resolve_spec(causal_deploy).is_causal is True
    assert resolve_spec(synthetic_spec(baseline={"id": "train_deploy"})).is_causal is False


def test_legacy_values_of_a_nested_baseline_come_from_that_baseline() -> None:
    registry = REGISTRY.copy()
    registry.register(
        "baseline", "local_mean", LocalMean, defaults={"width": 3}, legacy={"width": 7}, causal=False, fold_safe=True,
    )
    fields = {"baseline.id": "train_deploy", "baseline.train.id": "local_mean", "baseline.deploy.id": "none"}
    assert legacy_for_path("baseline.train.width", fields, registry) == 7
    assert legacy_for_path("baseline.deploy.width", fields, registry) is MISSING
    assert legacy_for_path("baseline.train.id", fields, registry) is MISSING
    assert legacy_for_path("baseline.train.width", {"baseline.id": "train_deploy"}, registry) is MISSING
    assert legacy_for_path("baseline.width", {"baseline.id": "local_mean"}, registry) == 7


def test_train_deploy_gives_training_recordings_the_train_baseline_and_the_rest_the_deploy_one() -> None:
    features, layout = _data()
    step = REGISTRY.build("baseline", "train_deploy", {})
    fold = _fold(features, 2, session=3)
    fitted = step.fit(RepresentationFit(fold, features, layout))
    rows = np.flatnonzero(features.index.subject_id == 2)
    out = fitted.apply(features.select(rows), layout.restrict(rows)).x
    oracle = REGISTRY.build("baseline", "whole_session_mean", {}).apply(features, layout).x[rows]
    neutral = REGISTRY.build(
        "baseline", "calibration_reference", {"source": "trials", "trials": [2], "mode": "subtract"}
    ).apply(features, layout).x[rows]
    test_side = features.index.session_id[rows] == 3
    assert np.array_equal(out[~test_side], oracle[~test_side])
    assert np.array_equal(out[test_side], neutral[test_side])
    assert fitted.fitted_values()["train_recordings"] == ["s02_e1", "s02_e2"]


def test_train_deploy_fits_a_nested_fold_fitted_baseline_on_its_pool() -> None:
    features, layout = _data(seed=7)
    step = REGISTRY.build("baseline", "train_deploy", {
        "deploy": {"id": "predicted_session_baseline", "predictor": "const", "fit_scope": "other_subjects"},
    })
    assert step.fit_scopes == ("other_subjects",)
    fold = _fold(features, 3, session=1)
    fitted = step.fit(RepresentationFit(fold, features, layout))
    rows = np.flatnonzero(features.index.subject_id == 3)
    out = fitted.apply(features.select(rows), layout.restrict(rows)).x.reshape(len(rows), -1)
    test_side = features.index.session_id[rows] == 1
    assert np.array_equal(out[test_side], _old_predicted(features, "const", 3)[test_side])
    assert "deploy.offset" in fitted.fitted_arrays()


SEEN: list[tuple[str, str, np.ndarray, np.ndarray]] = []


class _FittedRecorder:
    classes = np.array([0, 1])

    def __init__(self, fold_id: str, test_rows: np.ndarray) -> None:
        self.fold_id, self.test_rows = fold_id, test_rows

    def predict(self, x: np.ndarray) -> np.ndarray:
        SEEN.append(("test", self.fold_id, self.test_rows, np.array(x)))
        return np.zeros(len(x), dtype=np.int64)

    def decision_scores(self, x: np.ndarray) -> None:
        return None

    def effective_params(self) -> dict[str, Any]:
        return {}


class Recorder:
    """A test estimator that keeps the design rows it was fitted and scored on."""

    id = "recorder"
    family = "predictor"
    input_kind = "design"
    is_stochastic = False
    provides_scores = False

    def fit(self, x: np.ndarray, y: np.ndarray, meta: Any, seed: int) -> _FittedRecorder:
        SEEN.append(("train", meta.fold_id, np.asarray(meta.train_rows), np.array(x)))
        return _FittedRecorder(meta.fold_id, np.asarray(meta.test_rows))


def _recorded(spec: dict[str, Any], registry: Any) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    SEEN.clear()
    run(resolve_spec(spec, registry=registry), registry=registry)
    return list(SEEN)


def _whole_design(seen: list[tuple[str, str, np.ndarray, np.ndarray]]) -> np.ndarray:
    tested = [(rows, x) for side, _, rows, x in seen if side == "test"]
    design = np.full((max(int(rows.max()) for rows, _ in tested) + 1, tested[0][1].shape[1]), np.nan)
    for rows, x in tested:
        design[rows] = x
    assert not np.isnan(design).any()
    return design


def test_the_estimator_trains_on_the_train_baseline_and_is_scored_on_the_deploy_baseline() -> None:
    registry = REGISTRY.copy()
    registry.register("estimator", "recorder", Recorder)
    base = _small_spec(model={"id": "recorder"}, protocol={"id": "within_subject_cross_session"})
    oracle = _whole_design(_recorded({**base, "baseline": {"id": "whole_session_mean"}}, registry))
    neutral = _whole_design(_recorded(
        {**base, "baseline": {"id": "calibration_reference", "source": "trials", "trials": [2], "mode": "subtract"}},
        registry,
    ))
    seen = _recorded({**base, "baseline": {"id": "train_deploy"}}, registry)
    assert len(seen) == 18
    for side, _, rows, x in seen:
        assert np.array_equal(x, (oracle if side == "train" else neutral)[rows])


def test_train_deploy_is_refused_under_a_protocol_that_splits_recordings(no_loading: None) -> None:
    spec = _small_spec(
        baseline={"id": "train_deploy", "train": {"id": "none"}, "deploy": {"id": "none"}},
        protocol={"id": "within_session", "test_trials": [4]},
    )
    with pytest.raises(CapabilityError, match="training or test as a whole"):
        plan(resolve_spec(spec))


def test_a_train_deploy_run_end_to_end_records_its_sides_and_the_train_side_verdict() -> None:
    spec = _small_spec(baseline={"id": "train_deploy"}, protocol={"id": "within_subject_cross_session"})
    record = run(resolve_spec(spec))
    assert record.derived["train_side_causal"] == {"baseline": False}
    assert record.derived["fit_scopes"] == {"baseline": []}
    assert record.derived["fold_safe"] is True
    entry = record.folds[0].representation["baseline"]
    assert entry["values"]["train_recordings"] == ["s01_e2", "s01_e3"]
    assert entry["values"]["deploy"]["id"] == "calibration_reference"
