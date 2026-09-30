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

The source pipeline's smoothing sweeps also gave the low and the high bands
different gains. So a gain (alpha, or ewma's half life) may be a list with one
value per band. The plan checks the list against the band count reaching the
smoother (plan_problems) when the features declare their band count, and the
step checks it again against the bands it receives when it runs.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.representation.base import PlanContext
from eegbench.representation.baseline import _checked_reset, _epochs_problem
from eegbench.stream import RESET_POLICIES, StreamLayout
from eegbench.values import NoneType

INITIAL_STATES = ("first_observation",)
"""Where a segment's level starts: at its first input, as the source pipeline does.

The only choice implemented, declared anyway so the start is a spec field
rather than a line of code.
"""

PER_BAND_TYPES = (float, list)
"""A gain given once for every band, or as a list with one value per band."""


def _per_band_canonical(*names: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Whole numbers in a per-band list recorded as floats, as a single number already is."""

    def canonical(params: dict[str, Any]) -> dict[str, Any]:
        for name in names:
            value = params.get(name)
            if isinstance(value, list):
                params[name] = [
                    float(item) if isinstance(item, int) and not isinstance(item, bool) else item for item in value
                ]
        return params

    return canonical


def _per_band_value(name: str, value: Any, valid: Callable[[float], bool], rule: str) -> float | list[float]:
    """A number, or a non-empty list with one number per band; every number must satisfy the rule."""
    many = isinstance(value, (list, tuple))
    if many and not value:
        raise ValueError(f"{name} must be a number or a non-empty list with one number per band")
    items = list(value) if many else [value]
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{name} must be a number or a list of numbers, one per band; got {item!r}")
        if not valid(float(item)):
            raise ValueError(f"{name} must be {rule}, got {item}")
    return [float(item) for item in items] if many else float(value)


def _check_band_count(name: str, values: list[float], features: FeatureSet) -> None:
    if len(values) != features.n_bands:
        raise CapabilityError(
            f"{name} lists {len(values)} value(s), but the features reaching the smoother have "
            f"{features.n_bands} band(s) ({', '.join(features.band_names)}); give one value per band, "
            "or a single number for every band"
        )


def _band_count_problems(component: str, name: str, value: Any, context: PlanContext) -> list[str]:
    """A per-band list whose length is not the band count the plan knows will reach the smoother."""
    if not isinstance(value, list) or context.n_bands is None or len(value) == context.n_bands:
        return []
    return [
        f"smoother '{component}' {name} lists {len(value)} value(s), but the features reaching the smoother "
        f"have {context.n_bands} band(s); give one value per band, or a single number for every band"
    ]


def _per_band(name: str, value: float | list[float], features: FeatureSet) -> float | np.ndarray:
    """A single number as it is; a list as one value per band, broadcast along the band axis."""
    if not isinstance(value, list):
        return value
    _check_band_count(name, value, features)
    return np.asarray(value, dtype=np.float64)


def _kalman_aliases(given: dict[str, Any]) -> dict[str, Any]:
    ramp = given.pop("gain_ramp", None)
    if ramp is None:
        return given
    if not isinstance(ramp, (list, tuple)) or len(ramp) != 2:
        raise ValueError("gain_ramp must be [initial_gain, steady_state_gain]")
    if isinstance(given.get("alpha"), (list, tuple)):
        raise ValueError(
            "gain_ramp names one steady-state gain, but alpha lists one gain per band, so the ramp is "
            "ambiguous; give initial_gain instead of gain_ramp"
        )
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
    channel_kinds = ("electrode", "pair")

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return features


KALMAN_LOCAL_LEVEL_DOCS: dict[str, str] = {
    "alpha": (
        "Steady-state gain of the local-level Kalman filter (observation noise 1, process "
        "noise alpha^2/(1-alpha)); smaller values smooth more. A number, or a list with one "
        "value per band of the features the smoother receives. Each value must be in (0, 1)."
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
    types={"alpha": PER_BAND_TYPES},
    choices={"reset": RESET_POLICIES, "initial_state": INITIAL_STATES},
    aliases=_kalman_aliases,
    canonical=_per_band_canonical("alpha"),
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
    towards alpha. The level starts at each segment's first input. A per-band
    alpha runs the same recursion with each band's own alpha.
    """

    id = "kalman_local_level"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        alpha: float | list[float] = 0.05,
        initial_gain: float = 0.5,
        reset: str = "per_trial",
        initial_state: str = "first_observation",
    ) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}")
        self.alpha = _per_band_value("alpha", alpha, lambda a: 0.0 < a < 1.0, "in (0, 1)")
        if not 0.0 < initial_gain < 1.0:
            raise ValueError(f"initial_gain must be in (0, 1), got {initial_gain}")
        _checked_reset(reset)
        self.initial_gain = float(initial_gain)
        self.reset = str(reset)
        self.initial_state = initial_state

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    @property
    def initial_variance(self) -> float:
        return self.initial_gain / (1.0 - self.initial_gain)

    def plan_problems(self, context: PlanContext) -> list[str]:
        return _band_count_problems(self.id, "alpha", self.alpha, context)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        alpha = _per_band("alpha", self.alpha, features)
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _kalman(features.x[segment], alpha, self.initial_variance)
        return features.with_values(out)


EWMA_DOCS: dict[str, str] = {
    "half_life_sec": (
        "Half life of the exponential moving average in seconds; the per-epoch gain is 1 - "
        "0.5^(hop/half_life_sec), so larger values smooth more. The hop is the dataset's "
        "declared epoch spacing or is read off the onsets. A number or a list with one value "
        "per band, each positive; null when alpha gives the gain."
    ),
    "alpha": (
        "Per-epoch gain given directly, as the source pipeline's ramp comparison did: the level "
        "starts at a segment's first epoch and moves by alpha times the gap to each new epoch. A "
        "number or a list with one value per band, each in (0, 1). Null means the gain comes "
        "from half_life_sec, which must be null when alpha is given."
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
    defaults={"half_life_sec": 8.0, "alpha": None, "reset": "per_trial", "initial_state": "first_observation"},
    types={"half_life_sec": (*PER_BAND_TYPES, NoneType), "alpha": (*PER_BAND_TYPES, NoneType)},
    choices={"reset": RESET_POLICIES, "initial_state": INITIAL_STATES},
    canonical=_per_band_canonical("half_life_sec", "alpha"),
    legacy={"initial_state": "first_observation", "alpha": None},
    causal=True,
    fold_safe=True,
    docs=EWMA_DOCS,
    choice_docs=EWMA_CHOICE_DOCS,
)
class Ewma:
    """Fixed-gain exponential moving average of the level, parameterised by half life or by alpha.

    This smooths; it does not standardise. The source pipeline's half-life
    z-scoring EWMA is a normaliser: use the baseline ewma_z (baseline: {id:
    ewma_z}) for it.

    A half life turns into a gain through the hop, and a gain given as alpha
    cannot always be written back as a half life exactly (0.05 comes back as
    0.050000000000000044), so the source pipeline's alpha = 0.05 needs alpha.
    Giving both is refused rather than letting one silently win.
    """

    id = "ewma"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        half_life_sec: float | list[float] | None = 8.0,
        alpha: float | list[float] | None = None,
        reset: str = "per_trial",
        initial_state: str = "first_observation",
    ) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}")
        if alpha is not None and half_life_sec is not None:
            raise ValueError(
                "ewma takes its gain from half_life_sec or from alpha, not both; to give alpha, "
                "write half_life_sec: null"
            )
        if alpha is None and half_life_sec is None:
            raise ValueError("ewma needs half_life_sec or alpha, and both are null")
        self.half_life_sec = (
            None if half_life_sec is None
            else _per_band_value("half_life_sec", half_life_sec, lambda h: h > 0, "positive")
        )
        self.alpha = None if alpha is None else _per_band_value("alpha", alpha, lambda a: 0.0 < a < 1.0, "in (0, 1)")
        _checked_reset(reset)
        self.reset = str(reset)
        self.initial_state = initial_state

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    def plan_problems(self, context: PlanContext) -> list[str]:
        return _band_count_problems(self.id, "alpha", self.alpha, context) + _band_count_problems(
            self.id, "half_life_sec", self.half_life_sec, context
        )

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        alpha = self._gain(features)
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _ewma(features.x[segment], alpha)
        return features.with_values(out)

    def _gain(self, features: FeatureSet) -> float | np.ndarray:
        if self.alpha is not None:
            return _per_band("alpha", self.alpha, features)
        if isinstance(self.half_life_sec, list):
            _check_band_count("half_life_sec", self.half_life_sec, features)
            hop = features.index.require_hop_sec()
            return np.array([1.0 - 0.5 ** (hop / half_life) for half_life in self.half_life_sec])
        hop = features.index.require_hop_sec()
        return 1.0 - 0.5 ** (hop / self.half_life_sec)


KALMAN_ADAPTIVE_DOCS: dict[str, str] = {
    "alpha": (
        "Steady-state gain of the underlying local-level Kalman filter (observation noise 1, "
        "process noise alpha^2/(1-alpha)), as in kalman_local_level. A number, or a list with one "
        "value per band of the features the smoother receives. Each value must be in (0, 1)."
    ),
    "threshold": (
        "Innovation threshold in standard deviations: after the prediction step, wherever |z - x| "
        "exceeds threshold * sqrt(P + 1), the state variance P goes back to P0, so the gain jumps "
        "up and the filter re-warms. Must be positive."
    ),
    "initial_gain": (
        "Filter gain at a segment's first epoch, set through the initial state variance P0 = "
        "g/(1-g); P0 is also the variance a detected jump resets to. The default 0.5 gives P0 = 1, "
        "the source experiment's value. Must be in (0, 1)."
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


@register(
    "smoother",
    "kalman_adaptive",
    defaults={
        "alpha": 0.02, "threshold": 3.0, "initial_gain": 0.5, "reset": "per_trial",
        "initial_state": "first_observation",
    },
    types={"alpha": PER_BAND_TYPES},
    choices={"reset": RESET_POLICIES, "initial_state": INITIAL_STATES},
    canonical=_per_band_canonical("alpha"),
    causal=True,
    fold_safe=True,
    docs=KALMAN_ADAPTIVE_DOCS,
    choice_docs=KALMAN_LOCAL_LEVEL_CHOICE_DOCS,
)
class KalmanAdaptive:
    """Local-level Kalman filter that re-inflates its variance where the innovation jumps.

    The source experiment's adaptive filter (smooth_opt.py): after the predict
    step, an innovation larger than threshold standard deviations of its own
    predicted spread means the level has moved, so the state variance goes back
    to its initial value P0 and the gain rises again. No change-point rule and
    no hard reset. With initial_gain 0.5 (P0 = 1) this is the source recursion
    bit for bit; defaults alpha 0.02 and threshold 3 are the source's values.
    """

    id = "kalman_adaptive"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        alpha: float | list[float] = 0.02,
        threshold: float = 3.0,
        initial_gain: float = 0.5,
        reset: str = "per_trial",
        initial_state: str = "first_observation",
    ) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}")
        self.alpha = _per_band_value("alpha", alpha, lambda a: 0.0 < a < 1.0, "in (0, 1)")
        if not threshold > 0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        if not 0.0 < initial_gain < 1.0:
            raise ValueError(f"initial_gain must be in (0, 1), got {initial_gain}")
        _checked_reset(reset)
        self.threshold = float(threshold)
        self.initial_gain = float(initial_gain)
        self.reset = str(reset)
        self.initial_state = initial_state

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    @property
    def initial_variance(self) -> float:
        return self.initial_gain / (1.0 - self.initial_gain)

    def plan_problems(self, context: PlanContext) -> list[str]:
        return _band_count_problems(self.id, "alpha", self.alpha, context)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        alpha = _per_band("alpha", self.alpha, features)
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _kalman_adaptive(features.x[segment], alpha, self.initial_variance, self.threshold)
        return features.with_values(out)


KALMAN_FIXED_LAG_DOCS: dict[str, str] = {
    "alpha": KALMAN_ADAPTIVE_DOCS["alpha"],
    "initial_gain": (
        "Filter gain at a segment's first epoch, set through the initial state variance P0 = "
        "g/(1-g), as in kalman_local_level. Must be in (0, 1)."
    ),
    "lag_sec": (
        "How far ahead, in seconds, the estimate for an epoch may read: after the forward filter, a "
        "Rauch-Tung-Striebel pass runs back to it from the epoch lag_sec later, or from the "
        "segment's last epoch. Must be positive and a whole number of epochs at the dataset's hop."
    ),
    "reset": (
        "Where the filter restarts; the backward pass never reads past a restart. At each restart "
        "the level goes back to that segment's first epoch and the variance back to P0."
    ),
    "initial_state": (
        "Where the filtered level starts in each segment. Only first_observation is "
        "implemented."
    ),
}


@register(
    "smoother",
    "kalman_fixed_lag",
    defaults={
        "alpha": 0.05, "initial_gain": 0.5, "lag_sec": 5.0, "reset": "per_trial",
        "initial_state": "first_observation",
    },
    types={"alpha": PER_BAND_TYPES},
    choices={"reset": RESET_POLICIES, "initial_state": INITIAL_STATES},
    canonical=_per_band_canonical("alpha"),
    causal=False,
    fold_safe=True,
    docs=KALMAN_FIXED_LAG_DOCS,
    choice_docs=KALMAN_LOCAL_LEVEL_CHOICE_DOCS,
)
class KalmanFixedLag:
    """Fixed-lag Kalman smoother: the local-level filter, then lag_sec of backward smoothing.

    The source experiment's fixed-lag smoother (smooth_opt.py): run
    kalman_local_level forward, then for each epoch t start at the filtered
    level of epoch t + L (or of the segment's last epoch, if that comes first)
    and step back to t with the Rauch-Tung-Striebel gain Pf / (Pf + q), where
    L = lag_sec / hop epochs and Pf is the filtered variance. The output for t
    reads L epochs ahead, so the step is not causal; it pays L epochs of
    latency. The window never reads past a reset. Without a per-trial reset it
    reads across trial boundaries, so it declares a whole-recording estimation
    scope and a protocol that splits one recording's trials refuses it.
    """

    id = "kalman_fixed_lag"
    causal = False
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        alpha: float | list[float] = 0.05,
        initial_gain: float = 0.5,
        lag_sec: float = 5.0,
        reset: str = "per_trial",
        initial_state: str = "first_observation",
    ) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}")
        self.alpha = _per_band_value("alpha", alpha, lambda a: 0.0 < a < 1.0, "in (0, 1)")
        if not 0.0 < initial_gain < 1.0:
            raise ValueError(f"initial_gain must be in (0, 1), got {initial_gain}")
        if not lag_sec > 0:
            raise ValueError(f"lag_sec must be positive, got {lag_sec}; a lag of 0 is kalman_local_level")
        _checked_reset(reset)
        self.initial_gain = float(initial_gain)
        self.lag_sec = float(lag_sec)
        self.reset = str(reset)
        self.initial_state = initial_state

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    @property
    def estimation_scope(self) -> str | None:
        """Reading ahead without a per-trial restart reads later trials of the same recording."""
        return "recording" if self.reset == "per_session" else None

    @property
    def initial_variance(self) -> float:
        return self.initial_gain / (1.0 - self.initial_gain)

    def problems(self, capabilities: Capabilities) -> list[str]:
        """The lag, checked against the dataset's declared epoch spacing before loading.

        A dataset that does not declare hop_sec is checked when the step runs,
        with the hop read off the feature index, as the baselines do.
        """
        if not capabilities.hop_sec:
            return []
        problem = _lag_problem(self.lag_sec, capabilities.hop_sec)
        return [problem] if problem else []

    def plan_problems(self, context: PlanContext) -> list[str]:
        return _band_count_problems(self.id, "alpha", self.alpha, context)

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        alpha = _per_band("alpha", self.alpha, features)
        hop = features.index.require_hop_sec()
        problem = _lag_problem(self.lag_sec, hop)
        if problem:
            raise CapabilityError(problem)
        lag = int(round(self.lag_sec / hop))
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _kalman_fixed_lag(features.x[segment], alpha, self.initial_variance, lag)
        return features.with_values(out)


LDS_DOCS: dict[str, str] = {
    "reset": (
        "Where the smoother restarts; each segment gets its own prior mean (the segment's mean) and "
        "its own forward and backward pass, and nothing is read across a restart."
    ),
    "prior_variance": (
        "Variance V0 of the prior on a segment's first state, whose mean is the mean of the "
        "segment. Must be positive."
    ),
    "process_noise": (
        "Variance q of the random-walk step between consecutive epochs (transition A = 1). Must be "
        "positive."
    ),
    "observation_noise": (
        "Variance r of the noise on each observed epoch (observation C = 1). Must be positive."
    ),
    "rts": (
        "Run the Rauch-Tung-Striebel backward pass after the forward Kalman filter. False returns "
        "the forward filter, which still reads the whole segment through its prior mean."
    ),
}

LDS_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "reset": {
        "per_session": (
            "One segment per recording: the prior mean is the recording's mean and every epoch "
            "reads the whole recording."
        ),
        "per_trial": "The smoother restarts wherever the trial id changes in streaming order.",
    },
}


@register(
    "smoother",
    "lds",
    defaults={
        "reset": "per_trial", "prior_variance": 0.01, "process_noise": 0.0001, "observation_noise": 1.0,
        "rts": True,
    },
    choices={"reset": RESET_POLICIES},
    causal=False,
    fold_safe=True,
    docs=LDS_DOCS,
    choice_docs=LDS_CHOICE_DOCS,
)
class Lds:
    """Linear dynamical system smoother of the kind used for SEED's de_LDS features (not causal).

    Per segment and per (channel, band): a random-walk state (A = 1, process
    noise q) observed with noise r (C = 1), whose first state has prior mean
    equal to the segment's mean and prior variance V0. A forward Kalman filter
    runs over the segment, then, with rts, a Rauch-Tung-Striebel backward pass.
    The prior mean alone already reads the whole segment, so the step is not
    causal even without rts. Without a per-trial restart it reads the whole
    recording, so it declares a whole-recording estimation scope.

    Limitation: the parameter values (V0 0.01, q 0.0001, r 1) follow the LDS
    widely used for SEED DE features, but the output has not been checked
    against SEED's shipped de_LDS files, which are not on this machine.
    """

    id = "lds"
    causal = False
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        reset: str = "per_trial",
        prior_variance: float = 0.01,
        process_noise: float = 0.0001,
        observation_noise: float = 1.0,
        rts: bool = True,
    ) -> None:
        _checked_reset(reset)
        for name, value in (
            ("prior_variance", prior_variance), ("process_noise", process_noise),
            ("observation_noise", observation_noise),
        ):
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        self.reset = str(reset)
        self.prior_variance = float(prior_variance)
        self.process_noise = float(process_noise)
        self.observation_noise = float(observation_noise)
        self.rts = bool(rts)

    @property
    def state_scope(self) -> str:
        return "recording" if self.reset == "per_session" else "trial"

    @property
    def estimation_scope(self) -> str | None:
        """Without a per-trial restart the prior mean and the backward pass cover the whole recording."""
        return "recording" if self.reset == "per_session" else None

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        out = np.empty_like(features.x)
        for segment in layout.segments(self.reset):
            out[segment] = _lds(
                features.x[segment], self.prior_variance, self.process_noise, self.observation_noise, self.rts
            )
        return features.with_values(out)


def _kalman(z: np.ndarray, a: float | np.ndarray, p0: float = 1.0) -> np.ndarray:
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


def _ewma(z: np.ndarray, a: float | np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    x = z[0].copy()
    for t in range(len(z)):
        x = x + a * (z[t] - x)
        out[t] = x
    return out


def _kalman_adaptive(z: np.ndarray, a: float | np.ndarray, p0: float, threshold: float) -> np.ndarray:
    """smooth_opt.py's adaptive filter, expression for expression; the source's P0 = 1 is p0 here."""
    q = a * a / (1.0 - a)
    out = np.empty_like(z)
    x = z[0].copy()
    p = np.full_like(z[0], p0)
    for t in range(len(z)):
        if t > 0:
            p = p + q
        s = p + 1.0
        big = np.abs(z[t] - x) > threshold * np.sqrt(s)
        p = np.where(big, p0, p)
        s = p + 1.0
        k = p / s
        x = x + k * (z[t] - x)
        p = (1 - k) * p
        out[t] = x
    return out


def _kalman_fixed_lag(z: np.ndarray, a: float | np.ndarray, p0: float, lag: int) -> np.ndarray:
    """smooth_opt.py's fixed-lag smoother, expression for expression, over one segment."""
    q = a * a / (1.0 - a)
    n = len(z)
    xf = np.empty_like(z)
    pf = np.empty_like(z)
    x = z[0].copy()
    p = np.full_like(z[0], p0)
    for t in range(n):
        if t > 0:
            p = p + q
        k = p / (p + 1.0)
        x = x + k * (z[t] - x)
        p = (1 - k) * p
        xf[t] = x
        pf[t] = p
    out = np.empty_like(z)
    for t in range(n):
        end = min(n - 1, t + lag)
        xs = xf[end].copy()
        for u in range(end - 1, t - 1, -1):
            c = pf[u] / (pf[u] + q)
            xs = xf[u] + c * (xs - xf[u])
        out[t] = xs
    return out


def _lds(z: np.ndarray, v0: float, q: float, r: float, rts: bool) -> np.ndarray:
    """Forward Kalman filter from a segment-mean prior, then optionally the RTS backward pass.

    The variances do not depend on the data, so they are one number per epoch
    shared by every (channel, band).
    """
    prior = z.mean(axis=0)
    n = len(z)
    filtered = np.empty_like(z)
    variance = np.empty(n)
    predicted = np.empty(n)
    k = v0 / (v0 + r)
    filtered[0] = prior + k * (z[0] - prior)
    variance[0] = (1.0 - k) * v0
    for t in range(1, n):
        predicted[t - 1] = variance[t - 1] + q
        k = predicted[t - 1] / (predicted[t - 1] + r)
        filtered[t] = filtered[t - 1] + k * (z[t] - filtered[t - 1])
        variance[t] = (1.0 - k) * predicted[t - 1]
    if not rts:
        return filtered
    out = np.empty_like(z)
    out[n - 1] = filtered[n - 1]
    for t in range(n - 2, -1, -1):
        j = variance[t] / predicted[t]
        out[t] = filtered[t] + j * (out[t + 1] - filtered[t])
    return out


def _lag_problem(lag_sec: float, hop: float) -> str | None:
    problem = _epochs_problem("kalman_fixed_lag lag_sec", lag_sec, hop)
    if problem:
        return problem
    if round(lag_sec / hop) < 1:
        return f"kalman_fixed_lag lag_sec {lag_sec} s is shorter than one epoch at the dataset's hop of {hop} s"
    return None
