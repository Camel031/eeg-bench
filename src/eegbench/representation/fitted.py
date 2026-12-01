"""Baselines fitted inside each fold, on the pool of rows the fold allows (eegbench.fitting).

Each is a transcription of a source script whose statistic came from other
recordings than the one it normalized, so it could not be a plain
representation step, which is estimated before any fold exists:

- seeded_running_mean: exp08 neutral_seeded_causal.py. A running mean along
  the stream, corrected at the start by delta_bar, the calibration trial's
  mean offset from its recording's mean, averaged over the pool recordings.
- fitted_reference_channel: exp01 realtime_norm.py pick_reference. Per band,
  the channel whose recording means vary least across the pool recordings,
  removed as reference_channel removes a named one.
- predicted_session_baseline: exp08 baseline_net.py predict_mu. Each
  recording's session mean predicted from its calibration trial (or, for
  global, the pool's average session mean) and subtracted from every row.
- train_deploy: exp08 neutral_offset_async.py. One baseline on the recordings
  the fold trains on, another on every other recording.

Every fit_scope defaults to training_recordings, inside the fold's training
data; the source scripts fitted on the other subjects, which fit_scope
other_subjects reproduces at the cost of a run that is not fold safe. The
source then cast to float32 before its forest; these steps stay in float64.
"""
from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex, FeatureSet
from eegbench.errors import CapabilityError
from eegbench.fitting import (
    FIT_SCOPE_CHOICE_DOCS,
    FIT_SCOPE_DOC,
    FIT_SCOPES,
    RepresentationFit,
    fit_scopes_of,
    recording_label,
    recordings_of,
)
from eegbench.protocols.base import unknown_trials
from eegbench.registry import register
from eegbench.representation.base import PlanContext
from eegbench.representation.baseline import REFERENCE_MODES, ReferenceChannel, _epochs, _epochs_problem
from eegbench.stream import StreamLayout
from eegbench.values import NoneType, whole_numbers

SCOPE_RANK = {"none": 0, "trial": 1, "recording": 2}


def _recordings(features: FeatureSet) -> list[tuple[tuple[int, int], np.ndarray]]:
    """Each recording, in (subject, session) order, with its rows in row order."""
    index = features.index
    keys = index.recording_key()
    out = []
    for key in np.unique(keys):
        rows = np.flatnonzero(keys == key)
        out.append(((int(index.subject_id[rows[0]]), int(index.session_id[rows[0]])), rows))
    return out


def _where(recording: tuple[int, int]) -> str:
    """A recording as the record names it (stream_orders, a fold's pool), so a refusal can be matched against it."""
    return f"recording {recording_label(recording)}"


def _calibration_pool_problems(
    component: str, trials: Sequence[int], scope: str, index: EpochIndex, rows: np.ndarray, fold_id: str
) -> list[str]:
    """Pool recordings holding no row of the calibration trials, which the fit needs from every one of them.

    A recording can lack them for two reasons, told apart by the rest of the
    index: it holds no row of them at all, or it holds some that the pool
    leaves out, as a training_rows pool does with trials the protocol keeps
    out of the training rows.
    """
    wanted = list(trials)
    lacking, left_out = [], []
    for recording in recordings_of(index, rows):
        in_recording = (index.subject_id == recording[0]) & (index.session_id == recording[1])
        mine = rows[in_recording[rows]]
        if np.isin(index.trial_id[mine], wanted).any():
            continue
        held = np.isin(index.trial_id[in_recording], wanted).any()
        (left_out if held else lacking).append(recording_label(recording))
    named = "calibration trial " + ", ".join(str(t) for t in trials)
    need = (
        f"baseline '{component}' needs {named} in every recording of its pool, and the {scope} pool of fold "
        f"{fold_id}"
    )
    problems = []
    if lacking:
        problems.append(
            f"{need} has recording(s) {', '.join(lacking[:4])} that hold no row of it; use a calibration trial every "
            "recording holds, or leave those recordings out of the dataset selection"
        )
    if left_out:
        problems.append(
            f"{need} leaves it out of recording(s) {', '.join(left_out[:4])}: the protocol takes it out of the "
            "training rows (exclude_trials, or test_trials that make it a test trial), so use fit_scope "
            "training_recordings, or stream the calibration trial"
        )
    return problems


def _not_fitted(component: str) -> CapabilityError:
    return CapabilityError(
        f"baseline '{component}' is fitted inside each fold; the runner applies what its fit returns, never the "
        "step itself"
    )


# seeded_running_mean

SEEDED_CORRECTIONS = ("delta_bar", "none")

SEEDED_RUNNING_MEAN_DOCS: dict[str, str] = {
    "correction": (
        "How the running mean of each recording's stream is corrected for the calibration trial it starts on."
    ),
    "calibration_trial": (
        "Trial id of the calibration trial. Its rows give each pool recording's calibration mean, and the count "
        "of its rows streamed so far, c_t of t rows, scales the correction. Stream it first "
        "(clip_order_permutation calibration_first) to reproduce the source. Ignored under correction none, "
        "where the resolved spec writes it null."
    ),
    "warmup_hold_sec": (
        "Seconds at the start of each recording's stream whose running mean is held at the value it reaches "
        "just after them, as the source's 20 s. 0 holds nothing and keeps the step causal; above 0 the first "
        "rows read later ones, so the step is not causal and a protocol that splits recordings is refused."
    ),
    "fit_scope": FIT_SCOPE_DOC + " Ignored under correction none, where the resolved spec writes it null.",
}

SEEDED_RUNNING_MEAN_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "correction": {
        "delta_bar": (
            "Subtract delta_bar times c_t / t, delta_bar being the pool's mean of calibration mean minus recording "
            "mean, fitted in each fold."
        ),
        "none": "The plain running mean with the hold; nothing is fitted and the step is fold safe.",
    },
    "fit_scope": FIT_SCOPE_CHOICE_DOCS,
}


def _seeded_output(
    features: FeatureSet, layout: StreamLayout, delta_bar: np.ndarray | None, calibration_trial: int, hold_sec: float,
    component: str,
) -> FeatureSet:
    """x - B along each recording's stream, B_t = cumsum(x)/t - delta_bar c_t/t, B held over the first rows.

    Written expression for expression as neutral_seeded_causal.py
    stream_baseline, so it reproduces it bit for bit where the calibration
    trial streams first (then c_t equals the source's min(t, n_cal)). A
    recording no longer than the hold holds its last value.
    """
    hold = 0 if hold_sec == 0.0 else _epochs(
        f"baseline '{component}' warmup_hold_sec", hold_sec, features.index.require_hop_sec()
    )
    out = np.empty_like(features.x)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        b = features.x[rows]
        n = np.arange(1, len(b) + 1).reshape(-1, 1, 1)
        mu = np.cumsum(b, 0) / n
        if delta_bar is not None:
            streamed = np.cumsum(features.index.trial_id[rows] == calibration_trial).reshape(-1, 1, 1)
            share = streamed / n
            mu = mu - delta_bar * share
        if hold:
            mu[:hold] = mu[min(hold, len(b) - 1)]
        out[rows] = b - mu
    return features.with_values(out)


def _seeded_canonical(params: dict[str, Any]) -> dict[str, Any]:
    """Under correction none nothing is fitted, and fit_scope and calibration_trial are ignored, so both are
    written null: two specs that differ only in them run the same and share their keys. Null stays null when
    resolved again."""
    if params["correction"] == "none":
        return {**params, "fit_scope": None, "calibration_trial": None}
    return params


class _FittedSeeded:
    def __init__(self, step: "SeededRunningMean", delta_bar: np.ndarray, n_recordings: int) -> None:
        self.step = step
        self.delta_bar = delta_bar
        self.n_recordings = n_recordings

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        step = self.step
        return _seeded_output(
            features, layout, self.delta_bar, step.calibration_trial, step.warmup_hold_sec, step.id
        )

    def fitted_values(self) -> dict[str, Any]:
        return {"calibration_trial": self.step.calibration_trial, "n_pool_recordings": self.n_recordings}

    def fitted_arrays(self) -> dict[str, np.ndarray]:
        return {"delta_bar": self.delta_bar}


@register(
    "baseline",
    "seeded_running_mean",
    defaults={
        "correction": "delta_bar", "calibration_trial": 2, "warmup_hold_sec": 0.0, "fit_scope": "training_recordings",
    },
    choices={"correction": SEEDED_CORRECTIONS, "fit_scope": FIT_SCOPES},
    causal=lambda params: params["warmup_hold_sec"] == 0,
    fold_safe=lambda params: params["correction"] == "none",
    fold_fitted=lambda params: params["correction"] == "delta_bar",
    canonical=_seeded_canonical,
    docs=SEEDED_RUNNING_MEAN_DOCS,
    choice_docs=SEEDED_RUNNING_MEAN_CHOICE_DOCS,
)
class SeededRunningMean:
    """Running mean of each recording's stream, corrected at the start by a calibration offset fitted per fold.

    exp08 neutral_seeded_causal.py: B_t = cumsum(x)/t - delta_bar c_t/t, with
    c_t the calibration rows among the first t streamed and delta_bar the mean,
    over the pool recordings, of the calibration trial's mean minus the
    recording's mean; the output is x - B. The source wrote min(t, n_cal)/t,
    the same when the calibration trial streams first; c_t/t generalizes it.
    Its condition E is warmup_hold_sec 20 with fit_scope other_subjects, and
    its leak control F is correction none with a shuffled calibration-first
    stream (control seed 7). correction none is the running mean with a hold,
    fold safe and not fitted.
    """

    id = "seeded_running_mean"
    state_scope = "recording"
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        correction: str = "delta_bar",
        calibration_trial: int | None = 2,
        warmup_hold_sec: float = 0.0,
        fit_scope: str | None = "training_recordings",
    ) -> None:
        if correction not in SEEDED_CORRECTIONS:
            raise ValueError(f"unknown correction '{correction}'; use one of {', '.join(SEEDED_CORRECTIONS)}")
        if warmup_hold_sec < 0:
            raise ValueError(f"warmup_hold_sec must not be negative, got {warmup_hold_sec}")
        # Correction none fits nothing, so its fit_scope and calibration_trial are ignored and resolve to null
        # (_seeded_canonical).
        if fit_scope not in FIT_SCOPES and not (fit_scope is None and correction == "none"):
            raise ValueError(f"unknown fit_scope '{fit_scope}'; use one of {', '.join(FIT_SCOPES)}")
        if calibration_trial is None and correction != "none":
            raise ValueError(f"calibration_trial is null, but correction {correction} reads the calibration trial")
        self.correction = correction
        self.calibration_trial = None if calibration_trial is None else int(calibration_trial)
        self.warmup_hold_sec = float(warmup_hold_sec)
        self.fit_scope = fit_scope

    @property
    def causal(self) -> bool:
        return self.warmup_hold_sec == 0

    @property
    def fold_safe(self) -> bool:
        return self.correction == "none"

    @property
    def fold_fitted(self) -> bool:
        return self.correction == "delta_bar"

    @property
    def estimation_scope(self) -> str | None:
        """A hold makes the first rows read a later one, so the state flows back within the recording."""
        return "recording" if self.warmup_hold_sec > 0 else None

    @property
    def reads_trial_ids(self) -> bool:
        return self.fold_fitted

    def problems(self, capabilities: Capabilities) -> list[str]:
        problems = []
        if self.fold_fitted:
            label = f"baseline '{self.id}' parameter 'calibration_trial'"
            problems += unknown_trials(label, [self.calibration_trial], capabilities)
        if self.warmup_hold_sec and capabilities.hop_sec:
            label = f"baseline '{self.id}' warmup_hold_sec"
            problem = _epochs_problem(label, self.warmup_hold_sec, capabilities.hop_sec)
            problems += [problem] if problem else []
        return problems

    def pool_problems(self, scope: str, index: EpochIndex, rows: np.ndarray, fold_id: str) -> list[str]:
        if not self.fold_fitted:
            return []
        return _calibration_pool_problems(self.id, [self.calibration_trial], scope, index, rows, fold_id)

    def fit(self, fit: RepresentationFit) -> _FittedSeeded:
        pool = fit.pool(self.fit_scope)
        x, trials = pool.features.x, pool.features.index.trial_id
        deltas = []
        for recording, rows in _recordings(pool.features):
            block = x[rows]
            calibration = block[trials[rows] == self.calibration_trial]
            if len(calibration) == 0:
                raise CapabilityError(
                    f"baseline '{self.id}': fold {fit.fold_id}'s pool {_where(recording)} has no row of "
                    f"calibration trial {self.calibration_trial}"
                )
            deltas.append(calibration.mean(0) - block.mean(0))
        return _FittedSeeded(self, np.array(deltas).mean(0), len(deltas))

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        if self.fold_fitted:
            raise _not_fitted(self.id)
        return _seeded_output(features, layout, None, self.calibration_trial, self.warmup_hold_sec, self.id)


# fitted_reference_channel

FITTED_REFERENCE_CHANNEL_DOCS: dict[str, str] = {
    "mode": (
        "How the fitted reference is removed, band by band, as reference_channel removes a named one. The "
        "reference channel stays in the output, where it becomes 0 (subtract) or 1 (divide)."
    ),
    "fit_scope": FIT_SCOPE_DOC,
}

FITTED_REFERENCE_CHANNEL_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "mode": {
        "subtract": "Subtract the reference channel's value from every channel: the source's diff_ref.",
        "divide": "Divide every channel by the reference channel's value with no zero guard: the source's ratio_ref.",
    },
    "fit_scope": FIT_SCOPE_CHOICE_DOCS,
}


class _FittedReference:
    def __init__(self, names: list[str], bands: tuple[str, ...], deviation: np.ndarray, mode: str) -> None:
        self.reference = ReferenceChannel(channel=names, mode=mode)
        self.names = names
        self.bands = bands
        self.deviation = deviation

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return self.reference.apply(features, layout)

    def fitted_values(self) -> dict[str, Any]:
        return {"reference": dict(zip(self.bands, self.names))}

    def fitted_arrays(self) -> dict[str, np.ndarray]:
        return {"across_recording_sd": self.deviation}


@register(
    "baseline",
    "fitted_reference_channel",
    defaults={"mode": "subtract", "fit_scope": "training_recordings"},
    choices={"mode": REFERENCE_MODES, "fit_scope": FIT_SCOPES},
    causal=True,
    fold_safe=False,
    fold_fitted=True,
    docs=FITTED_REFERENCE_CHANNEL_DOCS,
    choice_docs=FITTED_REFERENCE_CHANNEL_CHOICE_DOCS,
)
class FittedReferenceChannel:
    """Per band, the channel whose recording means vary least across the pool, removed as a reference.

    exp01 realtime_norm.py pick_reference: m_k[c, b] is pool recording k's
    mean, sd[c, b] its standard deviation across the pool recordings (ddof 0),
    and the reference of band b is argmin over c of sd[c, b], the lowest
    channel index on a tie. The pick is applied as reference_channel with a
    per-band channel list, so each epoch uses only its own values.
    """

    id = "fitted_reference_channel"
    causal = True
    fold_safe = False
    fold_fitted = True
    state_scope = "none"
    channel_kinds = ("electrode",)

    def __init__(self, mode: str = "subtract", fit_scope: str = "training_recordings") -> None:
        if mode not in REFERENCE_MODES:
            raise ValueError(f"unknown mode '{mode}'; supported modes are: {', '.join(REFERENCE_MODES)}")
        if fit_scope not in FIT_SCOPES:
            raise ValueError(f"unknown fit_scope '{fit_scope}'; use one of {', '.join(FIT_SCOPES)}")
        self.mode = mode
        self.fit_scope = fit_scope

    def pool_problems(self, scope: str, index: EpochIndex, rows: np.ndarray, fold_id: str) -> list[str]:
        if len(recordings_of(index, rows)) >= 2:
            return []
        return [
            f"baseline '{self.id}' picks the channel whose recording means vary least across its pool, which needs "
            f"at least two recordings, and the {scope} pool of fold {fold_id} has one; use fit_scope other_subjects "
            "or a dataset with more sessions"
        ]

    def fit(self, fit: RepresentationFit) -> _FittedReference:
        pool = fit.pool(self.fit_scope)
        means = np.array([pool.features.x[rows].mean(0) for _, rows in _recordings(pool.features)])
        deviation = means.std(0)
        picks = deviation.argmin(0)
        names = [pool.features.ch_names[int(i)] for i in picks]
        return _FittedReference(names, pool.features.band_names, deviation, self.mode)


# predicted_session_baseline

PREDICTORS = ("global", "const", "ridge", "mlp")


def _predicted_uses(predictor: str) -> dict[str, bool]:
    """Which parameters each predictor reads; the others are ignored and written null."""
    return {
        "calibration_trials": predictor != "global",
        "ridge_alpha": predictor == "ridge",
        "mlp_hidden": predictor == "mlp",
        "mlp_max_iter": predictor == "mlp",
        "mlp_n_iter_no_change": predictor == "mlp",
        "random_state": predictor == "mlp",
    }


def _predicted_canonical(params: dict[str, Any]) -> dict[str, Any]:
    """Each value checked, then the parameters the predictor ignores written null, so specs that differ only in
    them share their keys. A value that is never valid is refused even where it would be ignored."""
    label = "baseline 'predicted_session_baseline' parameter"
    out = dict(params)
    if params["calibration_trials"] is not None:
        trials = whole_numbers(f"{label} 'calibration_trials'", params["calibration_trials"])
        if not trials:
            raise ValueError("calibration_trials must list at least one trial id")
        repeated = sorted({trial for trial in trials if trials.count(trial) > 1})
        if repeated:
            raise ValueError(f"calibration_trials lists {repeated} more than once")
        out["calibration_trials"] = sorted(trials)
    if params["mlp_hidden"] is not None:
        hidden = whole_numbers(f"{label} 'mlp_hidden'", params["mlp_hidden"])
        if not hidden or min(hidden) < 1:
            raise ValueError(f"mlp_hidden must list at least one layer size, each at least 1, got {hidden}")
        out["mlp_hidden"] = hidden
    if params["ridge_alpha"] is not None and params["ridge_alpha"] < 0:
        raise ValueError(f"ridge_alpha must not be negative, got {params['ridge_alpha']}")
    for name in ("mlp_max_iter", "mlp_n_iter_no_change"):
        if params[name] is not None and params[name] < 1:
            raise ValueError(f"{name} must be at least 1, got {params[name]}")
    for name, used in _predicted_uses(params["predictor"]).items():
        if not used:
            out[name] = None
        elif out[name] is None:
            raise ValueError(f"{name} is null, but predictor {params['predictor']} reads it")
    return out


PREDICTED_SESSION_BASELINE_DOCS: dict[str, str] = {
    "predictor": "How each recording's session mean is predicted; the prediction is subtracted from every row.",
    "calibration_trials": (
        "Trial ids whose rows form each recording's calibration part, pooled row by row: their mean and standard "
        "deviation (ddof 0) are what const, ridge and mlp read. Recorded sorted, each once. Unused by global, "
        "where the resolved spec writes it null."
    ),
    "ridge_alpha": (
        "Regularization strength of the ridge predictor (sklearn Ridge alpha). Must not be negative. Unused by the "
        "other predictors, where the resolved spec writes it null."
    ),
    "mlp_hidden": (
        "Hidden layer sizes of the mlp predictor (sklearn MLPRegressor), each at least 1. Unused by the other "
        "predictors, where the resolved spec writes it null."
    ),
    "mlp_max_iter": (
        "Most training epochs of the mlp predictor. Must be at least 1. Unused by the other predictors, where the "
        "resolved spec writes it null."
    ),
    "mlp_n_iter_no_change": (
        "Epochs without improvement on the mlp's internal validation split (early stopping on) before it stops. "
        "Must be at least 1. Unused by the other predictors, where the resolved spec writes it null."
    ),
    "random_state": (
        "Seed of the mlp predictor's initial weights and validation split; the source used 42. It is a parameter "
        "of this step, not a model seed, so a deterministic estimator still runs one model seed. Unused by the "
        "other predictors, where the resolved spec writes it null."
    ),
    "fit_scope": FIT_SCOPE_DOC,
}

PREDICTED_SESSION_BASELINE_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "predictor": {
        "global": "The pool's average session mean for every recording; reads nothing of the recording, so causal.",
        "const": "The recording's calibration mean plus the pool's mean of session mean minus calibration mean.",
        "ridge": (
            "A ridge regression of the session mean on calibration mean, deviation, band-centered mean and band, "
            "one row per feature."
        ),
        "mlp": "The ridge predictor's inputs through a small neural network with early stopping.",
    },
    "fit_scope": FIT_SCOPE_CHOICE_DOCS,
}


def _calibration_stats(
    features: FeatureSet, trials: Sequence[int], component: str
) -> tuple[list[tuple[int, int]], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Per recording: its rows, session mean, calibration mean and calibration deviation (ddof 0)."""
    recordings, rows_of, means, cal_means, cal_sds = [], [], [], [], []
    for recording, rows in _recordings(features):
        block = features.x[rows]
        calibration = block[np.isin(features.index.trial_id[rows], list(trials))]
        if len(calibration) == 0:
            raise CapabilityError(
                f"baseline '{component}': {_where(recording)} has no row of calibration trial(s) {list(trials)}"
            )
        recordings.append(recording)
        rows_of.append(rows)
        means.append(block.mean(0))
        cal_means.append(calibration.mean(0))
        cal_sds.append(calibration.std(0))
    return recordings, rows_of, np.array(means), np.array(cal_means), np.array(cal_sds)


def _predictor_inputs(cal_means: np.ndarray, cal_sds: np.ndarray) -> np.ndarray:
    """baseline_net.py feats: a row per (recording, channel, band): mean, sd, mean minus band average, band one-hot."""
    n, channels, bands = cal_means.shape
    width = channels * bands
    m, s = cal_means.reshape(n, width), cal_sds.reshape(n, width)
    rowmean = m.reshape(n, channels, bands).mean(2, keepdims=True)
    rowmean = np.repeat(rowmean, bands, 2).reshape(n, width)
    onehot = np.eye(bands)[np.tile(np.arange(bands), channels)][None].repeat(n, 0)
    z = np.concatenate([m[:, :, None], s[:, :, None], (m - rowmean)[:, :, None], onehot], 2)
    return z.reshape(-1, z.shape[2])


class _FittedPredicted:
    def __init__(self, step: "PredictedSessionBaseline", arrays: dict[str, np.ndarray], model: Any = None,
                 scaler: Any = None, n_recordings: int = 0, convergence_warnings: list[str] | None = None) -> None:
        self.step = step
        self.arrays = arrays
        self.model = model
        self.scaler = scaler
        self.n_recordings = n_recordings
        self.convergence_warnings = convergence_warnings

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        step = self.step
        out = np.empty_like(features.x)
        if step.predictor == "global":
            return features.with_values(features.x - self.arrays["session_mean"])
        _, rows_of, _, cal_means, cal_sds = _calibration_stats(features, step.calibration_trials, step.id)
        if step.predictor == "const":
            predicted = cal_means + self.arrays["offset"]
        else:
            # All recordings in one call, in (subject, session) order, as the source predicted its test recordings.
            flat = self.model.predict(self.scaler.transform(_predictor_inputs(cal_means, cal_sds)))
            predicted = flat.reshape(cal_means.shape)
        for rows, mean in zip(rows_of, predicted):
            out[rows] = features.x[rows] - mean
        return features.with_values(out)

    def fitted_values(self) -> dict[str, Any]:
        """The predictor and the pool size; for mlp also the text of every ConvergenceWarning its fit raised."""
        values: dict[str, Any] = {"predictor": self.step.predictor, "n_pool_recordings": self.n_recordings}
        if self.convergence_warnings is not None:
            values["convergence_warnings"] = list(self.convergence_warnings)
        return values

    def fitted_arrays(self) -> dict[str, np.ndarray]:
        return dict(self.arrays)


@register(
    "baseline",
    "predicted_session_baseline",
    defaults={
        "predictor": "const",
        "calibration_trials": [2],
        "ridge_alpha": 1.0,
        "mlp_hidden": [32, 16],
        "mlp_max_iter": 1200,
        "mlp_n_iter_no_change": 25,
        "random_state": 42,
        "fit_scope": "training_recordings",
    },
    types={"calibration_trials": (list, NoneType), "mlp_hidden": (list, NoneType)},
    choices={"predictor": PREDICTORS, "fit_scope": FIT_SCOPES},
    canonical=_predicted_canonical,
    causal=lambda params: params["predictor"] == "global",
    fold_safe=False,
    fold_fitted=True,
    docs=PREDICTED_SESSION_BASELINE_DOCS,
    choice_docs=PREDICTED_SESSION_BASELINE_CHOICE_DOCS,
)
class PredictedSessionBaseline:
    """Subtract each recording's session mean as predicted from its calibration trial by a predictor fitted per fold.

    exp08 baseline_net.py predict_mu. global: the pool's average session
    mean. const: the recording's calibration mean plus the pool's average of
    session mean minus calibration mean (the source's delta_bar, applied to
    every recording). ridge and mlp: a regression, fitted on the pool, of each
    session-mean entry on its calibration mean, deviation, band-centered mean
    and band one-hot, after a StandardScaler, as the source's feats. Every
    predictor but global reads the recording's calibration rows and applies
    the result to rows before them, so it is not causal.
    """

    id = "predicted_session_baseline"
    fold_safe = False
    fold_fitted = True
    channel_kinds = ("electrode", "pair")
    order_independent = True
    """Recording means and calibration-trial statistics: the same whatever order the epochs stream in."""

    def __init__(
        self,
        predictor: str = "const",
        calibration_trials: Sequence[int] | None = (2,),
        ridge_alpha: float | None = 1.0,
        mlp_hidden: Sequence[int] | None = (32, 16),
        mlp_max_iter: int | None = 1200,
        mlp_n_iter_no_change: int | None = 25,
        random_state: int | None = 42,
        fit_scope: str = "training_recordings",
    ) -> None:
        if predictor not in PREDICTORS:
            raise ValueError(f"unknown predictor '{predictor}'; use one of {', '.join(PREDICTORS)}")
        if ridge_alpha is not None and ridge_alpha < 0:
            raise ValueError(f"ridge_alpha must not be negative, got {ridge_alpha}")
        for name, value in (("mlp_max_iter", mlp_max_iter), ("mlp_n_iter_no_change", mlp_n_iter_no_change)):
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if fit_scope not in FIT_SCOPES:
            raise ValueError(f"unknown fit_scope '{fit_scope}'; use one of {', '.join(FIT_SCOPES)}")
        given = {
            "calibration_trials": calibration_trials, "ridge_alpha": ridge_alpha, "mlp_hidden": mlp_hidden,
            "mlp_max_iter": mlp_max_iter, "mlp_n_iter_no_change": mlp_n_iter_no_change, "random_state": random_state,
        }
        # A parameter the predictor ignores may be null, as the resolved spec writes it (_predicted_canonical).
        for name, used in _predicted_uses(predictor).items():
            if used and given[name] is None:
                raise ValueError(f"{name} is null, but predictor {predictor} reads it")
        if calibration_trials is not None and not calibration_trials and predictor != "global":
            raise ValueError("calibration_trials must list at least one trial id")
        self.predictor = predictor
        self.calibration_trials = tuple(int(trial) for trial in calibration_trials or ())
        self.ridge_alpha = None if ridge_alpha is None else float(ridge_alpha)
        self.mlp_hidden = None if mlp_hidden is None else tuple(int(size) for size in mlp_hidden)
        self.mlp_max_iter = None if mlp_max_iter is None else int(mlp_max_iter)
        self.mlp_n_iter_no_change = None if mlp_n_iter_no_change is None else int(mlp_n_iter_no_change)
        self.random_state = None if random_state is None else int(random_state)
        self.fit_scope = fit_scope

    @property
    def causal(self) -> bool:
        return self.predictor == "global"

    @property
    def state_scope(self) -> str:
        return "none" if self.predictor == "global" else "recording"

    @property
    def estimation_scope(self) -> str | None:
        return None if self.predictor == "global" else "recording"

    @property
    def reads_trial_ids(self) -> bool:
        return self.predictor != "global"

    def problems(self, capabilities: Capabilities) -> list[str]:
        if self.predictor == "global":
            return []
        return unknown_trials(f"baseline '{self.id}' parameter 'calibration_trials'", self.calibration_trials,
                              capabilities)

    def pool_problems(self, scope: str, index: EpochIndex, rows: np.ndarray, fold_id: str) -> list[str]:
        if self.predictor == "global":
            return []
        return _calibration_pool_problems(self.id, self.calibration_trials, scope, index, rows, fold_id)

    def touched_problems(self, index: EpochIndex, rows: np.ndarray, fold_id: str) -> list[str]:
        """Recordings the fold touches (fitting.touched_rows) that hold no calibration row, which apply needs.

        Every predictor but global reads each touched recording's calibration
        rows when it is applied, the recordings the fold tests included, which
        pool_problems does not see because no pool holds them.
        """
        if self.predictor == "global":
            return []
        wanted = list(self.calibration_trials)
        lacking = []
        for recording in recordings_of(index, rows):
            mine = rows[(index.subject_id[rows] == recording[0]) & (index.session_id[rows] == recording[1])]
            if not np.isin(index.trial_id[mine], wanted).any():
                lacking.append(recording_label(recording))
        if not lacking:
            return []
        return [
            f"baseline '{self.id}' predicts each recording's session mean from its calibration trial(s) {wanted}, "
            f"and fold {fold_id} touches recording(s) {', '.join(lacking[:4])} that hold no row of them; use "
            "calibration trials every recording holds, or leave those recordings out of the dataset selection"
        ]

    def fit(self, fit: RepresentationFit) -> _FittedPredicted:
        pool = fit.pool(self.fit_scope)
        if self.predictor == "global":
            means = np.array([pool.features.x[rows].mean(0) for _, rows in _recordings(pool.features)])
            return _FittedPredicted(self, {"session_mean": means.mean(0)}, n_recordings=len(means))
        recordings, _, means, cal_means, cal_sds = _calibration_stats(pool.features, self.calibration_trials, self.id)
        if self.predictor == "const":
            return _FittedPredicted(self, {"offset": (means - cal_means).mean(0)}, n_recordings=len(recordings))
        inputs, target = _predictor_inputs(cal_means, cal_sds), means.reshape(len(means), -1).ravel()
        scaler = StandardScaler().fit(inputs)
        if self.predictor == "ridge":
            model: Any = Ridge(alpha=self.ridge_alpha)
        else:
            model = MLPRegressor(
                hidden_layer_sizes=self.mlp_hidden, max_iter=self.mlp_max_iter, random_state=self.random_state,
                early_stopping=True, n_iter_no_change=self.mlp_n_iter_no_change,
            )
        # Every warning of the fit is re-issued; the text of a ConvergenceWarning is also kept in the fold
        # record's representation entry (fitted_values), so a predictor that stopped early shows there.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(scaler.transform(inputs), target)
        for warning in caught:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
        convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        arrays = {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_}
        if self.predictor == "ridge":
            arrays.update(coef=model.coef_, intercept=np.atleast_1d(model.intercept_))
        else:
            for layer, (weights, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
                arrays[f"coef_{layer}"], arrays[f"intercept_{layer}"] = weights, bias
        return _FittedPredicted(
            self, arrays, model=model, scaler=scaler, n_recordings=len(recordings),
            convergence_warnings=convergence if self.predictor == "mlp" else None,
        )

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        raise _not_fitted(self.id)


# train_deploy

TRAIN_DEPLOY_DOCS: dict[str, str] = {
    "train": (
        "The baseline of every recording holding a training row of the fold, written as a baseline section "
        "({id: ..., parameters}) or an id. The default is the whole-session mean, the offline oracle."
    ),
    "deploy": (
        "The baseline of every other recording, the ones the fold tests (a verification gallery's enrollment and "
        "probes alike). The default is the calibration trial's mean (trials [2], subtract). The run's causal "
        "verdict is this side's."
    ),
}


class _FittedTrainDeploy:
    def __init__(self, step: "TrainDeploy", train: Any, deploy: Any, training: tuple[tuple[int, int], ...]) -> None:
        self.step = step
        self.sides = {"train": train, "deploy": deploy}
        self.training = training

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        training = set(self.training)
        trained = np.zeros(features.index.n_epochs, dtype=bool)
        for recording, rows in _recordings(features):
            trained[rows] = recording in training
        out = np.empty_like(features.x)
        for side, mask in (("train", trained), ("deploy", ~trained)):
            rows = np.flatnonzero(mask)
            if len(rows):
                out[rows] = self.sides[side].apply(features.select(rows), layout.restrict(rows)).x
        return features.with_values(out)

    def fitted_values(self) -> dict[str, Any]:
        values: dict[str, Any] = {"train_recordings": [recording_label(pair) for pair in self.training]}
        for side, applied in self.sides.items():
            values[side] = {"id": getattr(self.step.nested[side], "id", type(applied).__name__)}
            if callable(getattr(applied, "fitted_values", None)):
                values[side]["values"] = dict(applied.fitted_values())
        return values

    def fitted_arrays(self) -> dict[str, np.ndarray]:
        arrays = {}
        for side, applied in self.sides.items():
            if callable(getattr(applied, "fitted_arrays", None)):
                arrays.update({f"{side}.{name}": value for name, value in applied.fitted_arrays().items()})
        return arrays


@register(
    "baseline",
    "train_deploy",
    defaults={
        "train": {"id": "whole_session_mean"},
        "deploy": {"id": "calibration_reference", "source": "trials", "trials": [2], "mode": "subtract"},
    },
    types={"train": (dict, str), "deploy": (dict, str)},
    nested={"train": "baseline", "deploy": "baseline"},
    causal=lambda params, nested: nested["deploy"]["causal"],
    fold_safe=False,
    fold_fitted=True,
    docs=TRAIN_DEPLOY_DOCS,
)
class TrainDeploy:
    """One baseline on the recordings a fold trains on and another on the rest: train offline, deploy online.

    exp08 neutral_offset_async.py and neutral_seeded_causal.py conditions B
    and C: the model is trained on features normalized the offline way (the
    whole-session mean) and scored on features normalized the way a live
    system can (a calibration trial), so an offset present on the test side
    only cannot cancel. A recording is train side when it holds a training
    row of the fold. Either side may itself be fold-fitted, fitted on its own
    fit_scope when the fold is. The run's causal verdict is the deploy
    side's, the train side's is recorded in derived.train_side_causal.
    """

    id = "train_deploy"
    fold_safe = False
    fold_fitted = True
    reads_sides = True
    side_by_recording = True

    def __init__(self, train: Any, deploy: Any) -> None:
        for side, step in (("train", train), ("deploy", deploy)):
            if getattr(step, "reads_sides", False):
                raise ValueError(f"train_deploy {side} may not itself split recordings by side, got '{step.id}'")
            if getattr(step, "fold_fitted", False) and not callable(getattr(step, "fit", None)):
                raise ValueError(f"train_deploy {side} '{step.id}' declares fold_fitted but has no fit method")
        self.nested = {"train": train, "deploy": deploy}

    def _fitted_sides(self) -> dict[str, Any]:
        return {side: step for side, step in self.nested.items() if getattr(step, "fold_fitted", False)}

    @property
    def fit_scopes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(scope for step in self._fitted_sides().values() for scope in fit_scopes_of(step)))

    @property
    def state_scope(self) -> str:
        scopes = [getattr(step, "state_scope", "recording") for step in self.nested.values()]
        return max(scopes, key=lambda scope: SCOPE_RANK.get(scope, 2))

    @property
    def estimation_scope(self) -> str | None:
        scoped = any(getattr(step, "estimation_scope", None) == "recording" for step in self.nested.values())
        return "recording" if scoped else None

    @property
    def order_independent(self) -> bool:
        """Whether neither side's output depends on the stream order (a stateless side does not)."""
        return all(
            getattr(step, "order_independent", False) or getattr(step, "state_scope", "recording") == "none"
            for step in self.nested.values()
        )

    @property
    def channel_kinds(self) -> tuple[str, ...]:
        accepted = [set(getattr(step, "channel_kinds", ("electrode",))) for step in self.nested.values()]
        return tuple(kind for kind in ("electrode", "pair") if all(kind in kinds for kinds in accepted))

    @property
    def reads_trial_ids(self) -> bool:
        return any(getattr(step, "reads_trial_ids", False) for step in self.nested.values())

    def problems(self, capabilities: Capabilities) -> list[str]:
        problems = []
        for step in self.nested.values():
            method = getattr(step, "problems", None)
            problems += list(method(capabilities)) if callable(method) else []
        return problems

    def plan_problems(self, context: PlanContext) -> list[str]:
        problems = []
        for step in self.nested.values():
            method = getattr(step, "plan_problems", None)
            problems += list(method(context)) if callable(method) else []
        return problems

    def pool_problems(self, scope: str, index: EpochIndex, rows: np.ndarray, fold_id: str) -> list[str]:
        problems = []
        for step in self._fitted_sides().values():
            method = getattr(step, "pool_problems", None)
            if scope in fit_scopes_of(step) and callable(method):
                problems += list(method(scope, index, rows, fold_id))
        return problems

    def fit(self, fit: RepresentationFit) -> _FittedTrainDeploy:
        fitted = {
            side: (step.fit(fit) if getattr(step, "fold_fitted", False) else step) for side, step in self.nested.items()
        }
        return _FittedTrainDeploy(self, fitted["train"], fitted["deploy"], fit.training_recordings)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        raise _not_fitted(self.id)
