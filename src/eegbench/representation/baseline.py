"""Baseline removal.

Each option declares its own causal and fold_safe flags. The whole-session
options are the ones the source pipeline calls illegal for a live system: they
are fold safe, because they never look outside one recording, but they are not
causal, because the first second is corrected using the last one.

causal_warmup_z and ewma_z are the source pipeline's two running normalisers
(exp01 `_causal`, exp05 ewma_sweep), transcribed expression for expression so
they reproduce its numbers bit for bit. calibration_reference is its frozen
calibration baselines (calib60, the single-clip and five-clip neutral
baselines). feature_car and reference_channel are its car and diff_ref /
ratio_ref schemes, with the reference channel named in the spec rather than
chosen from other subjects.

Every element-wise option also takes electrode pairs (channel_kinds).
feature_car and reference_channel act across electrodes and take electrodes
only; calibration_reference takes pairs only per channel.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import FeatureSet
from eegbench.errors import CapabilityError
from eegbench.protocols.base import unknown_trials
from eegbench.registry import register
from eegbench.representation.base import PlanContext
from eegbench.stream import RESET_POLICIES, StreamLayout
from eegbench.values import NoneType, whole_numbers

EPOCH_TOLERANCE = 1e-9
"""How far, in epochs, a duration in seconds may sit from a whole number of epochs at the hop."""


def _checked_reset(reset: str) -> str:
    if reset not in RESET_POLICIES:
        raise ValueError(f"unknown reset policy '{reset}'; supported policies are: {', '.join(RESET_POLICIES)}")
    return str(reset)


def _epochs_problem(label: str, seconds: float, hop: float) -> str | None:
    """A duration that is not a whole number of epochs at the hop, as a refusal message."""
    rows = seconds / hop
    if abs(rows - round(rows)) > EPOCH_TOLERANCE:
        return f"{label} {seconds} s is not a whole number of epochs at the dataset's hop of {hop} s"
    return None


def _epochs(label: str, seconds: float, hop: float) -> int:
    problem = _epochs_problem(label, seconds, hop)
    if problem:
        raise CapabilityError(problem)
    return int(round(seconds / hop))


def _warmup_problems(component: str, warmup_sec: float, reset: str, capabilities: Capabilities) -> list[str]:
    """A warm-up that is not a whole number of epochs, or that covers the shortest trial under reset per_trial."""
    if warmup_sec == 0.0 or not capabilities.hop_sec:
        return []
    problem = _epochs_problem(f"baseline '{component}' warmup_sec", warmup_sec, capabilities.hop_sec)
    if problem:
        return [problem]
    rows = int(round(warmup_sec / capabilities.hop_sec))
    shortest = capabilities.min_epochs_per_trial
    if reset == "per_trial" and shortest is not None and shortest <= rows:
        return [
            f"baseline '{component}' with reset per_trial sets the first {rows} epoch(s) of every trial to 0 "
            f"(warmup_sec {warmup_sec} s at the dataset's hop of {capabilities.hop_sec} s), and the dataset's "
            f"shortest trial has {shortest}, so every feature of it would be 0; lower warmup_sec, or use reset "
            "per_session"
        ]
    return []


def _warmup_rows(component: str, warmup_sec: float, features: FeatureSet) -> int:
    """Epochs zeroed at the start of each segment; the hop is read the way the ewma smoother reads it."""
    if warmup_sec == 0.0:
        return 0
    return _epochs(f"baseline '{component}' warmup_sec", warmup_sec, features.index.require_hop_sec())


def _check_warmup_segment(
    component: str, features: FeatureSet, segment: np.ndarray, warmup: int, warmup_sec: float, reset: str
) -> None:
    """Refuse a segment the warm-up covers whole, whose every feature it would set to 0."""
    if warmup == 0 or len(segment) > warmup:
        return
    where = _where(features, segment)
    if reset == "per_trial":
        where += f" trial {int(features.index.trial_id[segment[0]])}"
    advice = "lower warmup_sec, or use reset per_session" if reset == "per_trial" else "lower warmup_sec"
    raise CapabilityError(
        f"baseline '{component}': {where} has {len(segment)} epoch(s), no more than the {warmup} that warmup_sec "
        f"{warmup_sec} s sets to 0, so every feature of it would be 0; {advice}"
    )


def _where(features: FeatureSet, rows: np.ndarray) -> str:
    return f"subject {int(features.index.subject_id[rows[0]])} session {int(features.index.session_id[rows[0]])}"


@register("baseline", "none", causal=True, fold_safe=True)
class NoBaseline:
    """Leave the features as they are."""

    id = "none"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return features


CAUSAL_RUNNING_MEAN_DOCS: dict[str, str] = {
    "reset": (
        "Where the running mean restarts. Each epoch has subtracted from it the mean of all "
        "epochs so far in its segment, itself included, in streaming order, so the reset sets "
        "how much past the mean accumulates."
    ),
}

CAUSAL_RUNNING_MEAN_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "The mean accumulates over a recording's whole stream and never restarts at trial "
            "boundaries."
        ),
        "per_trial": (
            "The mean restarts wherever the trial id changes in streaming order, so each trial is "
            "centred on its own past only."
        ),
    },
}


@register(
    "baseline",
    "causal_running_mean",
    defaults={"reset": "per_session"},
    choices={"reset": RESET_POLICIES},
    causal=True,
    fold_safe=True,
    docs=CAUSAL_RUNNING_MEAN_DOCS,
    choice_docs=CAUSAL_RUNNING_MEAN_CHOICE_DOCS,
)
class CausalRunningMean:
    """Subtract the mean of everything seen so far in the stream.

    The default reset is per_session rather than per_trial because that is
    what the reference pipeline does: it resets the smoother at every clip
    boundary while letting the baseline keep accumulating across them.
    """

    id = "causal_running_mean"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(self, reset: str = "per_session") -> None:
        self.reset = _checked_reset(reset)

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            block = features.x[segment]
            counts = np.arange(1, len(block) + 1).reshape(-1, 1, 1)
            out[segment] = block - np.cumsum(block, axis=0) / counts
        return features.with_values(out)


CAUSAL_RUNNING_Z_DOCS: dict[str, str] = {
    "reset": (
        "Where the running mean and running variance restart. Each epoch is centred on the "
        "running mean of its segment, itself included, and divided by the running standard "
        "deviation, in streaming order."
    ),
    "eps": (
        "Constant added to the running variance before the square root, so the divisor is "
        "sqrt(variance + eps). With eps above 0 the divisor stays nonzero where the variance "
        "is 0, as at a segment's first epoch. Must not be negative."
    ),
}

CAUSAL_RUNNING_Z_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "Mean and variance accumulate over a recording's whole stream and never restart at "
            "trial boundaries."
        ),
        "per_trial": (
            "Mean and variance restart wherever the trial id changes in streaming order, so each "
            "trial is standardised on its own past only."
        ),
    },
}


@register(
    "baseline",
    "causal_running_z",
    defaults={"reset": "per_session", "eps": 1e-12},
    choices={"reset": RESET_POLICIES},
    causal=True,
    fold_safe=True,
    docs=CAUSAL_RUNNING_Z_DOCS,
    choice_docs=CAUSAL_RUNNING_Z_CHOICE_DOCS,
)
class CausalRunningZ:
    """Subtract the running mean and divide by the running standard deviation."""

    id = "causal_running_z"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(self, reset: str = "per_session", eps: float = 1e-12) -> None:
        if eps < 0:
            raise ValueError(f"eps must not be negative, got {eps}")
        self.reset = _checked_reset(reset)
        self.eps = float(eps)

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            block = features.x[segment]
            counts = np.arange(1, len(block) + 1).reshape(-1, 1, 1)
            mean = np.cumsum(block, axis=0) / counts
            mean_square = np.cumsum(block ** 2, axis=0) / counts
            variance = np.maximum(mean_square - mean ** 2, 0.0)
            out[segment] = (block - mean) / np.sqrt(variance + self.eps)
        return features.with_values(out)


@register("baseline", "whole_session_mean", causal=False, fold_safe=True)
class WholeSessionMean:
    """Subtract the recording's own mean; reads the future, never another subject."""

    id = "whole_session_mean"
    estimation_scope = "recording"
    state_scope = "recording"
    order_independent = True
    causal = False
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        out = np.empty_like(features.x)
        for recording in layout.recordings:
            rows = layout.stream_rows(int(recording))
            block = features.x[rows]
            out[rows] = block - block.mean(axis=0, keepdims=True)
        return features.with_values(out)


WHOLE_SESSION_Z_DOCS: dict[str, str] = {
    "eps": (
        "Floor on each feature's standard deviation over the whole recording (one subject and "
        "session): where the deviation is below eps the feature is only centred (divided by 1) "
        "instead of scaled. Must not be negative."
    ),
}


@register("baseline", "whole_session_z", defaults={"eps": 1e-12}, causal=False, fold_safe=True, docs=WHOLE_SESSION_Z_DOCS)
class WholeSessionZ:
    """Standardise within the recording; reads the future, never another subject."""

    id = "whole_session_z"
    estimation_scope = "recording"
    state_scope = "recording"
    order_independent = True
    causal = False
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(self, eps: float = 1e-12) -> None:
        if eps < 0:
            raise ValueError(f"eps must not be negative, got {eps}")
        self.eps = float(eps)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        out = np.empty_like(features.x)
        for recording in layout.recordings:
            rows = layout.stream_rows(int(recording))
            block = features.x[rows]
            scale = block.std(axis=0, keepdims=True)
            scale = np.where(scale < self.eps, 1.0, scale)
            out[rows] = (block - block.mean(axis=0, keepdims=True)) / scale
        return features.with_values(out)


WARMUP_SEC_DOC = (
    "Seconds at the start of each segment whose output is set to 0; those epochs still enter "
    "the running statistics. It is round(warmup_sec / hop) streamed epochs at the dataset's hop, not "
    "session seconds (sadt streams windows far apart), refused unless a whole number or when a segment is "
    "no longer. 0 keeps every epoch. Must not be negative."
)

CAUSAL_WARMUP_Z_DOCS: dict[str, str] = {
    "reset": (
        "Where the running mean, the running variance and the warm-up restart. Each epoch is "
        "centred on the running mean of its segment, itself included, and divided by the running "
        "standard deviation, in streaming order."
    ),
    "warmup_sec": WARMUP_SEC_DOC,
    "sd_floor": (
        "Floor on the running standard deviation (population, ddof 0): where it is below sd_floor "
        "the epoch is only centred (divided by 1) instead of scaled. Nothing is added inside the "
        "square root. Must not be negative."
    ),
}

CAUSAL_WARMUP_Z_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "Mean, variance and warm-up run over a recording's whole stream and never restart at "
            "trial boundaries, as in the source pipeline."
        ),
        "per_trial": (
            "Mean, variance and warm-up restart wherever the trial id changes in streaming order, so "
            "every trial starts with its own warm-up."
        ),
    },
}


@register(
    "baseline",
    "causal_warmup_z",
    defaults={"reset": "per_session", "warmup_sec": 20.0, "sd_floor": 1e-6},
    choices={"reset": RESET_POLICIES},
    causal=True,
    fold_safe=True,
    docs=CAUSAL_WARMUP_Z_DOCS,
    choice_docs=CAUSAL_WARMUP_Z_CHOICE_DOCS,
)
class CausalWarmupZ:
    """Running z-score with a floored deviation and zeroed warm-up epochs, as the source's causal normaliser.

    It differs from causal_running_z in the two ways the source numbers depend
    on: a deviation below sd_floor divides by 1 instead of eps being added
    inside the root, and the first warmup_sec of each segment are set to 0
    while still entering the statistics. Transcribed from exp01
    realtime_norm.py `_causal` expression for expression, so with the defaults
    it equals that function bit for bit in float64. A segment no longer than
    the warm-up is refused (the plan refuses it from the shortest trial under
    reset per_trial), since every feature of it would be 0.
    """

    id = "causal_warmup_z"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(self, reset: str = "per_session", warmup_sec: float = 20.0, sd_floor: float = 1e-6) -> None:
        if warmup_sec < 0:
            raise ValueError(f"warmup_sec must not be negative, got {warmup_sec}")
        if sd_floor < 0:
            raise ValueError(f"sd_floor must not be negative, got {sd_floor}")
        self.reset = _checked_reset(reset)
        self.warmup_sec = float(warmup_sec)
        self.sd_floor = float(sd_floor)

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    def problems(self, capabilities: Capabilities) -> list[str]:
        return _warmup_problems(self.id, self.warmup_sec, self.reset, capabilities)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        warmup = _warmup_rows(self.id, self.warmup_sec, features)
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            _check_warmup_segment(self.id, features, segment, warmup, self.warmup_sec, self.reset)
            block = features.x[segment]
            counts = np.arange(1, len(block) + 1).reshape(-1, 1, 1)
            mean = np.cumsum(block, axis=0) / counts
            variance = np.cumsum(block ** 2, axis=0) / counts - mean ** 2
            deviation = np.sqrt(np.maximum(variance, 0.0))
            z = (block - mean) / np.where(deviation < self.sd_floor, 1.0, deviation)
            z[:warmup] = 0.0
            out[segment] = z
        return features.with_values(out)


EWMA_Z_DOCS: dict[str, str] = {
    "half_life_sec": (
        "Half life in seconds of the exponentially weighted mean and variance; the per-epoch gain "
        "is 1 - 0.5^(hop/half_life_sec), with the hop the dataset's declared epoch spacing or read "
        "off the onsets, so it counts streamed epochs, not session time (sadt streams windows far "
        "apart in the drive). Larger values adapt more slowly. Must be positive."
    ),
    "reset": (
        "Where the weighted mean, the weighted variance and the warm-up restart; at each restart "
        "the mean goes back to that segment's first epoch and the variance to 0."
    ),
    "warmup_sec": WARMUP_SEC_DOC,
    "sd_floor": (
        "Floor on the weighted standard deviation: where it is below sd_floor the epoch is only "
        "centred (divided by 1) instead of scaled, as at a segment's first epoch, where the "
        "variance is 0. Must not be negative."
    ),
}

EWMA_Z_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "Mean, variance and warm-up run over a recording's whole stream and never restart at "
            "trial boundaries, as in the source pipeline."
        ),
        "per_trial": (
            "Mean, variance and warm-up restart wherever the trial id changes in streaming order, so "
            "every trial starts with its own warm-up."
        ),
    },
}


@register(
    "baseline",
    "ewma_z",
    defaults={"half_life_sec": 60.0, "reset": "per_session", "warmup_sec": 20.0, "sd_floor": 1e-6},
    choices={"reset": RESET_POLICIES},
    causal=True,
    fold_safe=True,
    docs=EWMA_Z_DOCS,
    choice_docs=EWMA_Z_CHOICE_DOCS,
)
class EwmaZ:
    """Exponentially weighted running z-score set by a half life, with a floored deviation and zeroed warm-up.

    Transcribed from exp05 ewma_sweep.py expression for expression: the mean
    starts at the segment's first epoch and the variance at 0, both are
    updated before the epoch is standardised, and the first warmup_sec are
    then set to 0. At a 1 s hop the gain equals the source's 1 - 2^(-1/h) bit
    for bit, so the output does too. The ewma smoother averages the level;
    this step standardises. A segment no longer than the warm-up is refused,
    as in causal_warmup_z.
    """

    id = "ewma_z"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        half_life_sec: float = 60.0,
        reset: str = "per_session",
        warmup_sec: float = 20.0,
        sd_floor: float = 1e-6,
    ) -> None:
        if half_life_sec <= 0:
            raise ValueError(f"half_life_sec must be positive, got {half_life_sec}")
        if warmup_sec < 0:
            raise ValueError(f"warmup_sec must not be negative, got {warmup_sec}")
        if sd_floor < 0:
            raise ValueError(f"sd_floor must not be negative, got {sd_floor}")
        self.half_life_sec = float(half_life_sec)
        self.reset = _checked_reset(reset)
        self.warmup_sec = float(warmup_sec)
        self.sd_floor = float(sd_floor)

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    def problems(self, capabilities: Capabilities) -> list[str]:
        return _warmup_problems(self.id, self.warmup_sec, self.reset, capabilities)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        hop = features.index.require_hop_sec()
        alpha = 1.0 - 0.5 ** (hop / self.half_life_sec)
        warmup = _warmup_rows(self.id, self.warmup_sec, features)
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            _check_warmup_segment(self.id, features, segment, warmup, self.warmup_sec, self.reset)
            z = _ewma_z(features.x[segment], alpha, self.sd_floor)
            z[:warmup] = 0.0
            out[segment] = z
        return features.with_values(out)


def _ewma_z(b: np.ndarray, a: float, sd_floor: float) -> np.ndarray:
    """Transcribed from the source loop, expression for expression (a * diff * diff, not a * diff**2)."""
    m = b[0].copy()
    v = np.zeros_like(m)
    out = np.empty_like(b)
    for t in range(len(b)):
        diff = b[t] - m
        m = m + a * diff
        v = (1 - a) * (v + a * diff * diff)
        sd = np.sqrt(v)
        out[t] = (b[t] - m) / np.where(sd < sd_floor, 1.0, sd)
    return out


CALIBRATION_SOURCES = ("first_seconds", "trials")
CALIBRATION_MODES = ("subtract", "zscore")


def _calibration_canonical(params: dict[str, Any]) -> dict[str, Any]:
    trials = whole_numbers("baseline 'calibration_reference' parameter 'trials'", params["trials"])
    repeated = sorted({trial for trial in trials if trials.count(trial) > 1})
    if repeated:
        raise ValueError(f"trials lists {repeated} more than once")
    return {**params, "trials": sorted(trials)}


CALIBRATION_REFERENCE_DOCS: dict[str, str] = {
    "source": (
        "Which rows of each recording give the calibration statistics. They are estimated once per "
        "recording and applied, frozen, to every row of it, rows before the calibration part "
        "included, so the step reads ahead within the recording and is not causal."
    ),
    "first_sec": (
        "Length in seconds of the calibration part under source first_seconds: the first "
        "round(first_sec / hop) epochs of the recording in natural order (trial id, then onset), "
        "whatever the stream order. Must be positive and a whole number of epochs; a shorter "
        "recording is refused. Ignored under source trials."
    ),
    "trials": (
        "Trial ids whose rows form the calibration part under source trials, pooled row by row, so "
        "a longer trial weighs more. Recorded sorted, each id once. The dataset must declare them, "
        "and a recording holding none of their rows is refused. Ignored under source first_seconds."
    ),
    "mode": "How the calibration statistics are removed from every row of the recording.",
    "sd_floor": (
        "Floor on the calibration standard deviation (population, ddof 0) under mode zscore: where "
        "it is below sd_floor the feature is only centred (divided by 1) instead of scaled. Ignored "
        "under mode subtract. Must not be negative."
    ),
    "per_channel": (
        "True estimates one mean and one deviation per channel and band. False pools the "
        "calibration rows of all channels into one mean and one deviation per band."
    ),
}

CALIBRATION_REFERENCE_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "source": {
        "first_seconds": (
            "The first first_sec seconds of the recording in natural order; first_sec 60 with mode "
            "zscore and sd_floor 1e-8 is the source pipeline's calib60."
        ),
        "trials": (
            "The rows of the listed trials; trials [2] with mode subtract is the frozen single-clip "
            "baseline, trials [2, 5, 8, 11, 13] the source's neutral five-clip baseline."
        ),
    },
    "mode": {
        "subtract": "Subtract the calibration mean from every row.",
        "zscore": "Subtract the calibration mean and divide by the calibration standard deviation.",
    },
}


@register(
    "baseline",
    "calibration_reference",
    defaults={
        "source": "first_seconds",
        "first_sec": 60.0,
        "trials": [2],
        "mode": "zscore",
        "sd_floor": 1e-8,
        "per_channel": True,
    },
    types={"trials": (list,)},
    choices={"source": CALIBRATION_SOURCES, "mode": CALIBRATION_MODES},
    canonical=_calibration_canonical,
    causal=False,
    fold_safe=True,
    docs=CALIBRATION_REFERENCE_DOCS,
    choice_docs=CALIBRATION_REFERENCE_CHOICE_DOCS,
)
class CalibrationReference:
    """Remove statistics taken once from a calibration part of each recording and frozen for all its rows.

    The design's frozen single-clip baseline is source trials, trials [the
    calibration trial], mode subtract. calib60 is source first_seconds,
    first_sec 60, mode zscore, sd_floor 1e-8 (exp01 realtime_norm.py
    `_calib`). The neutral five-clip baseline is source trials, trials [2, 5,
    8, 11, 13] (exp08 neutral_baseline.py `trial_base`, mode subtract for its
    mean variant, zscore for its z variant). The statistics are applied to
    rows that come before the calibration part too, so the step is not
    causal; it never reads outside the recording, so it is fold safe.
    """

    id = "calibration_reference"
    causal = False
    fold_safe = True
    estimation_scope = "recording"
    state_scope = "recording"

    def __init__(
        self,
        source: str = "first_seconds",
        first_sec: float = 60.0,
        trials: Sequence[int] = (2,),
        mode: str = "zscore",
        sd_floor: float = 1e-8,
        per_channel: bool = True,
    ) -> None:
        if source not in CALIBRATION_SOURCES:
            raise ValueError(f"unknown source '{source}'; supported sources are: {', '.join(CALIBRATION_SOURCES)}")
        if mode not in CALIBRATION_MODES:
            raise ValueError(f"unknown mode '{mode}'; supported modes are: {', '.join(CALIBRATION_MODES)}")
        if first_sec <= 0:
            raise ValueError(f"first_sec must be positive, got {first_sec}")
        if sd_floor < 0:
            raise ValueError(f"sd_floor must not be negative, got {sd_floor}")
        if source == "trials" and not trials:
            raise ValueError("source trials needs at least one trial id in trials")
        self.source = source
        self.first_sec = float(first_sec)
        self.trials = tuple(int(trial) for trial in trials)
        self.mode = mode
        self.sd_floor = float(sd_floor)
        self.per_channel = bool(per_channel)

    @property
    def channel_kinds(self) -> tuple[str, ...]:
        """Per channel it takes electrode pairs too; pooling over channels only makes sense for electrodes."""
        return ("electrode", "pair") if self.per_channel else ("electrode",)

    @property
    def order_independent(self) -> bool:
        """Named trials give the same rows in any order; the first seconds are a time window along the rows."""
        return self.source == "trials"

    def problems(self, capabilities: Capabilities) -> list[str]:
        if self.source == "trials":
            if not capabilities.trial_ids:
                return [
                    f"baseline '{self.id}' with source trials needs the dataset to declare its trial ids, so "
                    "the calibration trials can be checked before loading"
                ]
            return unknown_trials(f"baseline '{self.id}' parameter 'trials'", self.trials, capabilities)
        if not capabilities.hop_sec:
            return []
        problem = _epochs_problem(f"baseline '{self.id}' first_sec", self.first_sec, capabilities.hop_sec)
        return [problem] if problem else []

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        # Natural order (trial id, then onset), not the stream order: "the first 60 s" and the
        # pooling order of the source are both the recording's own row order.
        natural = StreamLayout.natural(features.index)
        if self.source == "first_seconds":
            hop = features.index.require_hop_sec()
            n_rows = _epochs(f"baseline '{self.id}' first_sec", self.first_sec, hop)
        axis: int | tuple[int, int] = 0 if self.per_channel else (0, 1)
        out = np.empty_like(features.x)
        for recording in natural.recordings:
            rows = natural.stream_rows(int(recording))
            block = features.x[rows]
            if self.source == "first_seconds":
                if len(block) < n_rows:
                    raise CapabilityError(
                        f"baseline '{self.id}': {_where(features, rows)} has {len(block)} epoch(s), fewer than "
                        f"the {n_rows} that first_sec {self.first_sec} s takes at the hop of {hop} s"
                    )
                calibration = block[:n_rows]
            else:
                calibration = block[np.isin(features.index.trial_id[rows], self.trials)]
                if len(calibration) == 0:
                    raise CapabilityError(
                        f"baseline '{self.id}': {_where(features, rows)} has no row of calibration "
                        f"trial(s) {list(self.trials)}"
                    )
            mean = calibration.mean(axis)
            if self.mode == "subtract":
                out[rows] = block - mean
                continue
            deviation = calibration.std(axis)
            out[rows] = (block - mean) / np.where(deviation < self.sd_floor, 1.0, deviation)
        return features.with_values(out)


@register("baseline", "feature_car", causal=True, fold_safe=True)
class FeatureCar:
    """Subtract, per epoch and band, the mean over channels: a common average reference on the features.

    The source pipeline's car scheme (exp01 realtime_norm.py). Each epoch uses
    only its own values, so the step is causal and carries no state. It works
    on the features, not the waveform, so it is not the same step as a
    montage re-reference.
    """

    id = "feature_car"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode",)

    def plan_problems(self, context: PlanContext) -> list[str]:
        """A single kept channel, or a single listed channel when the montage cannot say what it keeps."""
        kept = context.channels if context.channels is not None else context.capabilities.ch_names
        if len(kept) == 1:
            return [
                f"baseline '{self.id}' needs at least two channels, and the montage keeps one ({kept[0]}), so "
                "every feature would become 0"
            ]
        return []

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        if features.n_channels < 2:
            raise CapabilityError(
                f"baseline '{self.id}' needs at least two channels, and the features carry "
                f"{features.n_channels}, so every feature would become 0"
            )
        return features.with_values(features.x - features.x.mean(1, keepdims=True))


REFERENCE_MODES = ("subtract", "divide")


def _reference_canonical(params: dict[str, Any]) -> dict[str, Any]:
    return {**params, "channel": _reference_names(params["channel"])}


def _reference_names(channel: Any) -> str | list[str]:
    """Upper-cased reference channel names, so a spelling in another case is the same experiment."""
    if channel is None:
        raise ValueError(
            "reference_channel needs channel: name the reference channel, or list one channel per band"
        )
    if isinstance(channel, str):
        if not channel:
            raise ValueError("channel must not be an empty name")
        return channel.upper()
    if not channel or not all(isinstance(name, str) and name for name in channel):
        raise ValueError(f"channel must be a channel name or a non-empty list of channel names, got {channel!r}")
    return [name.upper() for name in channel]


REFERENCE_CHANNEL_DOCS: dict[str, str] = {
    "channel": (
        "Reference channel, fixed in the spec: one name used for every band, or a list with one name "
        "per band of the features this step receives. Names are upper-cased and must be among the "
        "channels the montage keeps. Required; the null default is refused."
    ),
    "mode": (
        "How the reference is removed, band by band. The reference channel stays in the output, "
        "where it becomes 0 (subtract) or 1 (divide)."
    ),
}

REFERENCE_CHANNEL_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "mode": {
        "subtract": "Subtract the reference channel's value from every channel: the design's diff-ref.",
        "divide": (
            "Divide every channel by the reference channel's value with no zero guard, as the source "
            "ratio_ref; a zero reference is refused as a non-finite design value."
        ),
    },
}


@register(
    "baseline",
    "reference_channel",
    defaults={"channel": None, "mode": "subtract"},
    types={"channel": (str, list, NoneType)},
    choices={"mode": REFERENCE_MODES},
    canonical=_reference_canonical,
    causal=True,
    fold_safe=True,
    docs=REFERENCE_CHANNEL_DOCS,
    choice_docs=REFERENCE_CHANNEL_CHOICE_DOCS,
)
class ReferenceChannel:
    """Subtract or divide by a fixed reference channel, per band: the design's diff-ref, and ratio_ref.

    The source pipeline chose the reference per band as the channel whose
    session means varied least across other subjects' recordings (the argmin
    of their across-recording standard deviation). That choice is fitted on
    training subjects and needs fold fitting, which the representation steps
    do not have, so it is not provided: here the reference is named in the
    spec. Each epoch uses only its own values, so the step is causal and
    carries no state.
    """

    id = "reference_channel"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode",)

    def __init__(self, channel: str | list[str] | None = None, mode: str = "subtract") -> None:
        names = _reference_names(channel)
        if mode not in REFERENCE_MODES:
            raise ValueError(f"unknown mode '{mode}'; supported modes are: {', '.join(REFERENCE_MODES)}")
        self.per_band = isinstance(names, list)
        self.channels: tuple[str, ...] = tuple(names) if isinstance(names, list) else (names,)
        self.mode = mode

    def plan_problems(self, context: PlanContext) -> list[str]:
        """Reference channels the montage does not keep, and a per-band list of the wrong length.

        On features whose channels are not electrodes (electrode pairs) the
        runner's channel-kind refusal names the problem, and the names the
        step would compare with are pair names, so nothing is added here.
        """
        if context.channel_kind not in self.channel_kinds:
            return []
        problems = []
        if context.channels is not None:
            kept, where = set(context.channels), "the montage does not keep"
        else:
            kept, where = {name.upper() for name in context.capabilities.ch_names}, "the dataset does not list"
        absent = [name for name in dict.fromkeys(self.channels) if name not in kept]
        if kept and absent:
            problems.append(f"baseline '{self.id}' uses reference channel(s) {', '.join(absent)} that {where}")
        if self.per_band and context.n_bands is not None and len(self.channels) != context.n_bands:
            problems.append(
                f"baseline '{self.id}' lists {len(self.channels)} reference channels for the {context.n_bands} "
                "bands it receives; give one per band, or a single channel name for all of them"
            )
        return problems

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        available = {name.upper(): i for i, name in enumerate(features.ch_names)}
        absent = [name for name in dict.fromkeys(self.channels) if name not in available]
        if absent:
            raise CapabilityError(
                f"baseline '{self.id}' uses reference channel(s) {', '.join(absent)} that the features do "
                f"not carry; they have: {', '.join(features.ch_names)}"
            )
        names = self.channels if self.per_band else self.channels * features.n_bands
        if len(names) != features.n_bands:
            raise CapabilityError(
                f"baseline '{self.id}' lists {len(names)} reference channels for {features.n_bands} bands; "
                "give one per band, or a single channel name for all of them"
            )
        picks = np.array([available[name] for name in names], dtype=np.int64)
        reference = features.x[:, picks, np.arange(features.n_bands)][:, None, :]
        if self.mode == "subtract":
            return features.with_values(features.x - reference)
        with np.errstate(divide="ignore", invalid="ignore"):
            return features.with_values(features.x / reference)
