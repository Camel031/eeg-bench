"""Smoothers.

The local-level Kalman here is a single copy of a recursion that the source
pipeline carried, character for character, in eighteen files, with two alpha
values in circulation and the reset policy decided by how long a slice the
caller happened to pass in. Here alpha, the initial gain and the reset policy
are all spec parameters.

The design document writes the gain curve as `gain_ramp: [0.50, 0.05]`. For a
local-level filter the curve is not a free schedule: the steady-state gain is
alpha, and the first gain is set by the initial state variance. So the ramp is
accepted as a spelling of those two numbers and refused if its steady state
disagrees with alpha.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from eegbench.epochs import FeatureSet
from eegbench.registry import register
from eegbench.stream import RESET_POLICIES, StreamLayout

INITIAL_STATES = ("first_observation",)
"""Where a segment's level starts: at its first input, as the source pipeline does.

The only choice implemented, declared anyway so the start is a spec field
rather than a line of code.
"""


def _kalman_aliases(given: dict[str, Any]) -> dict[str, Any]:
    ramp = given.pop("gain_ramp", None)
    if ramp is None:
        return given
    if not isinstance(ramp, (list, tuple)) or len(ramp) != 2:
        raise ValueError("gain_ramp must be [initial_gain, steady_state_gain]")
    start, steady = float(ramp[0]), float(ramp[1])
    alpha = float(given.get("alpha", 0.05))
    if not math.isclose(steady, alpha, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"gain_ramp ends at {steady} but alpha is {alpha}; the steady-state gain of a "
            "local-level filter is alpha, so the two must agree"
        )
    if "initial_gain" in given and not math.isclose(float(given["initial_gain"]), start):
        raise ValueError("gain_ramp and initial_gain disagree; give one of them")
    given["initial_gain"] = start
    return given


@register("smoother", "none", causal=True, fold_safe=True)
class NoSmoother:
    """No smoothing at all."""

    id = "none"
    causal = True
    fold_safe = True
    state_scope = "none"

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return features


KALMAN_LOCAL_LEVEL_DOCS: dict[str, str] = {
    "alpha": (
        "Steady-state gain of the local-level Kalman filter (observation noise 1, process "
        "noise alpha^2/(1-alpha)); smaller values smooth more. Must be in (0, 1)."
    ),
    "initial_gain": (
        "Filter gain at a segment's first epoch, set through the initial state variance P0 = "
        "g/(1-g). The level starts at that epoch's value, so it acts through the later gains, "
        "which move toward alpha. Must be in (0, 1); gain_ramp [g, alpha] is another spelling."
    ),
    "reset": (
        "Where the filter restarts; at each restart the level goes back to that segment's "
        "first epoch and the variance back to P0."
    ),
    "initial_state": (
        "Where the filtered level starts in each segment. Only first_observation is "
        "implemented."
    ),
}

KALMAN_LOCAL_LEVEL_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "The filter runs over a recording's whole stream without restarting at trial "
            "boundaries."
        ),
        "per_trial": "The filter restarts wherever the trial id changes in streaming order.",
    },
    "initial_state": {
        "first_observation": "The level starts at the segment's first epoch, so the first output equals that input.",
    },
}


@register(
    "smoother",
    "kalman_local_level",
    defaults={"alpha": 0.05, "initial_gain": 0.5, "reset": "per_trial", "initial_state": "first_observation"},
    choices={"reset": RESET_POLICIES, "initial_state": INITIAL_STATES},
    aliases=_kalman_aliases,
    legacy={"initial_state": "first_observation"},
    causal=True,
    fold_safe=True,
    docs=KALMAN_LOCAL_LEVEL_DOCS,
    choice_docs=KALMAN_LOCAL_LEVEL_CHOICE_DOCS,
)
class KalmanLocalLevel:
    """Local-level Kalman filter, R = 1 and Q/R chosen for steady-state gain alpha.

    initial_gain sets the initial state variance P0 = g / (1 - g). The default
    0.5 gives P0 = 1, which is the source pipeline's value; the gain then decays
    towards alpha. The level starts at each segment's first input.
    """

    id = "kalman_local_level"
    causal = True
    fold_safe = True

    def __init__(
        self,
        alpha: float = 0.05,
        initial_gain: float = 0.5,
        reset: str = "per_trial",
        initial_state: str = "first_observation",
    ) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not 0.0 < initial_gain < 1.0:
            raise ValueError(f"initial_gain must be in (0, 1), got {initial_gain}")
        if reset not in RESET_POLICIES:
            raise ValueError(
                f"unknown reset policy '{reset}'; supported policies are: "
                f"{', '.join(RESET_POLICIES)}"
            )
        self.alpha = float(alpha)
        self.initial_gain = float(initial_gain)
        self.reset = str(reset)
        self.initial_state = initial_state

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    @property
    def initial_variance(self) -> float:
        return self.initial_gain / (1.0 - self.initial_gain)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _kalman(features.x[segment], self.alpha, self.initial_variance)
        return features.with_values(out)


EWMA_DOCS: dict[str, str] = {
    "half_life_sec": (
        "Half life of the exponential moving average in seconds; the per-epoch gain is 1 - "
        "0.5^(hop/half_life_sec), so larger values smooth more. The hop is the dataset's "
        "declared epoch spacing or is read off the onsets. Must be positive."
    ),
    "reset": (
        "Where the moving average restarts; at each restart the level is set back to that "
        "segment's first epoch."
    ),
    "initial_state": (
        "Where the smoothed level starts in each segment. Only first_observation is "
        "implemented."
    ),
}

EWMA_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "The average runs over a recording's whole stream without restarting at trial "
            "boundaries."
        ),
        "per_trial": "The average restarts wherever the trial id changes in streaming order.",
    },
    "initial_state": {
        "first_observation": "The level starts at the segment's first epoch, so the first output equals that input.",
    },
}


@register(
    "smoother",
    "ewma",
    defaults={"half_life_sec": 8.0, "reset": "per_trial", "initial_state": "first_observation"},
    choices={"reset": RESET_POLICIES, "initial_state": INITIAL_STATES},
    legacy={"initial_state": "first_observation"},
    causal=True,
    fold_safe=True,
    docs=EWMA_DOCS,
    choice_docs=EWMA_CHOICE_DOCS,
)
class Ewma:
    """Fixed-gain exponential moving average of the level, parameterised by half life.

    This smooths; it does not standardise. The source pipeline's half-life
    z-scoring EWMA is a normaliser, which would be a baseline; it is not
    implemented yet (docs/backlog.md).
    """

    id = "ewma"
    causal = True
    fold_safe = True

    def __init__(
        self, half_life_sec: float = 8.0, reset: str = "per_trial", initial_state: str = "first_observation"
    ) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}")
        if half_life_sec <= 0:
            raise ValueError(f"half_life_sec must be positive, got {half_life_sec}")
        if reset not in RESET_POLICIES:
            raise ValueError(
                f"unknown reset policy '{reset}'; supported policies are: "
                f"{', '.join(RESET_POLICIES)}"
            )
        self.half_life_sec = float(half_life_sec)
        self.reset = str(reset)
        self.initial_state = initial_state

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        hop = features.index.require_hop_sec()
        alpha = 1.0 - 0.5 ** (hop / self.half_life_sec)
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _ewma(features.x[segment], alpha)
        return features.with_values(out)


def _kalman(z: np.ndarray, a: float, p0: float = 1.0) -> np.ndarray:
    """Transcribed from the reference recursion, expression for expression.

    The arithmetic is written the way the source writes it (x + K * (z - x),
    not (1 - K) * x + K * z) so that it stays bit-for-bit comparable with the
    numbers this system is asked to reproduce.
    """
    q = a * a / (1.0 - a)
    out = np.empty_like(z)
    x = z[0].copy()
    p = np.full_like(z[0], p0)
    for t in range(len(z)):
        if t > 0:
            p = p + q
        k = p / (p + 1.0)
        x = x + k * (z[t] - x)
        p = (1 - k) * p
        out[t] = x
    return out


def _ewma(z: np.ndarray, a: float) -> np.ndarray:
    out = np.empty_like(z)
    x = z[0].copy()
    for t in range(len(z)):
        x = x + a * (z[t] - x)
        out[t] = x
    return out
