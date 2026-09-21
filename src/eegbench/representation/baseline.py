"""Baseline removal.

Each option declares its own causal and fold_safe flags. The whole-session
options are the ones the source pipeline calls illegal for a live system: they
are fold safe, because they never look outside one recording, but they are not
causal, because the first second is corrected using the last one.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from eegbench.epochs import FeatureSet
from eegbench.registry import register
from eegbench.stream import RESET_POLICIES, StreamLayout


def _checked_reset(reset: str) -> str:
    if reset not in RESET_POLICIES:
        raise ValueError(f"unknown reset policy '{reset}'; supported policies are: {', '.join(RESET_POLICIES)}")
    return str(reset)


@register("baseline", "none", causal=True, fold_safe=True)
class NoBaseline:
    """Leave the features as they are."""

    id = "none"
    causal = True
    fold_safe = True
    state_scope = "none"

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
    causal = False
    fold_safe = True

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
    causal = False
    fold_safe = True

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
