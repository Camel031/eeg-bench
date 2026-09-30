"""Feature extraction.

de_stft is the recomputed differential entropy the source pipeline uses when
it needs an unsmoothed feature, since the dataset itself ships only smoothed
ones. The scipy call, the band edges, the edge rule and the log constant match
that implementation, including the closed band edges that let 4 Hz count in
both delta and theta. All of them are spec parameters, and a named band set is
expanded into its edges in the resolved spec, so editing the table behind a
name moves the fingerprint.

band_power takes the same one-window STFT and returns the band power itself,
optionally logged. The two share that code, so the STFT recipe cannot drift
apart between them. hjorth and kurtosis are statistics of each channel's
waveform over the epoch; kurtosis can also be taken per band, on the epoch
with its FFT bins outside the band zeroed. Every extractor here reads one epoch
at a time and carries no state.

session_time is not EEG: its one feature is the epoch's start time in its
session, for a time-only reference arm that says what session time alone
predicts about a label that drifts with time on task.

Every extractor declares band_contrasts_ok, whether differences between the
entries of its band axis are features: true where the axis holds one
quantity per frequency band, false for hjorth, whose three entries are
different quantities, and for session_time. The plan refuses band contrasts
after an extractor that declares false. A band set may not repeat a label,
since the labels name the columns.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import get_window, stft

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochSet, FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.values import NoneType

BAND_SETS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "five_standard": (
        ("delta", 1, 4),
        ("theta", 4, 8),
        ("alpha", 8, 14),
        ("beta", 14, 31),
        ("gamma", 31, 51),
    ),
    # The twelve 1 Hz bands of the the earlier probe code Dortmund probes (scripts/probe_dortmund.py),
    # which ran them as a Butterworth filter bank rather than as STFT bins.
    "low12": tuple((f"b{low:02d}_{low + 1:02d}", low, low + 1) for low in range(1, 13)),
}

EDGE_RULES = ("closed", "half_open")
MAX_WINDOW_SAMPLES = 10_000_000
STORE_DTYPES = ("float64", "float32")
HJORTH_BANDS = ("activity", "mobility", "complexity")
HJORTH_MIN_SAMPLES = 3


def canonical_bands(bands: Any) -> dict[str, Any]:
    """A band set as {name, edges}, whichever way the spec wrote it."""
    if isinstance(bands, str):
        if bands not in BAND_SETS:
            raise ValueError(
                f"unknown band set '{bands}'; known sets are: {', '.join(sorted(BAND_SETS))}, "
                "or give {name, edges} explicitly"
            )
        return {"name": bands, "edges": [[label, float(low), float(high)] for label, low, high in BAND_SETS[bands]]}
    if not isinstance(bands, dict) or "edges" not in bands:
        raise ValueError("bands must be a named set or a mapping with name and edges")
    unknown = sorted(str(key) for key in set(bands) - {"name", "edges"})
    if unknown:
        raise ValueError(f"bands does not take {', '.join(unknown)}; it takes name and edges")
    name = str(bands.get("name", "custom"))
    if not isinstance(bands["edges"], list) or not bands["edges"]:
        raise ValueError("bands edges must be a non-empty list of [name, low_hz, high_hz]")
    edges = []
    for edge in bands["edges"]:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError(f"each band edge must be [name, low_hz, high_hz], got {edge!r}")
        label, low, high = str(edge[0]), edge[1], edge[2]
        for bound in (low, high):
            if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                raise ValueError(f"band {label} edges must be numbers in Hz, got {bound!r}")
        if low < 0:
            raise ValueError(f"band {label} starts below 0 Hz ({low})")
        if not low < high:
            raise ValueError(f"band {label} has low {low} not below high {high}")
        edges.append([label, float(low), float(high)])
    labels = [edge[0] for edge in edges]
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise ValueError(
            f"bands lists label(s) {repeated} more than once; each band's label names its features, so two "
            "bands sharing one would give columns the same name"
        )
    if name in BAND_SETS and edges != [[label, float(low), float(high)] for label, low, high in BAND_SETS[name]]:
        raise ValueError(
            f"band set named '{name}' lists edges that differ from the registered '{name}'; "
            "rename it so the name does not claim a table it does not match"
        )
    return {"name": name, "edges": edges}


def _de_stft_canonical(params: dict[str, Any]) -> dict[str, Any]:
    return {**params, "bands": canonical_bands(params["bands"])}


def _band_mask(freqs: np.ndarray, low: float, high: float, edge_rule: str) -> np.ndarray:
    """The frequency bins a band keeps; the upper edge is included only under the closed rule."""
    upper = freqs <= high if edge_rule == "closed" else freqs < high
    return (freqs >= low) & upper


DE_STFT_DOCS: dict[str, str] = {
    "win_sec": (
        "Length in seconds of the one STFT window taken per epoch; must be positive and equal "
        "the dataset's epoch length, or the spec is refused. Bins are fs/round(win_sec*fs) Hz "
        "apart, about 1/win_sec Hz."
    ),
    "hop_sec": (
        "Step between windows in seconds. One window is computed per epoch, so hop_sec must "
        "equal win_sec; any other value is refused."
    ),
    "bands": (
        "Frequency bands, one feature per band per channel: five_standard (delta 1-4, theta "
        "4-8, alpha 8-14, beta 14-31, gamma 31-51 Hz), low12 (twelve 1 Hz bands b01_02 to "
        "b12_13 covering 1-13 Hz) or {name, edges: [[label, low_hz, high_hz], ...]} with "
        "0 <= low < high. Each band needs at least one STFT bin."
    ),
    "window": (
        "Taper scipy.signal.stft applies to each epoch, given as a scipy.signal.get_window "
        "name string such as hann. Names scipy does not know, and windows that need extra "
        "parameters such as gaussian, are refused."
    ),
    "edge_rule": (
        "Whether a band's upper edge frequency is included when averaging STFT bin power; the "
        "lower edge is always included. With closed, five_standard and win_sec 1, the 4 Hz bin "
        "counts in both delta and theta."
    ),
    "log_eps": (
        "Constant added inside the log in 0.5*log(2*pi*e*mean_power + log_eps). A positive "
        "value keeps zero band power finite; 0 lets it become -inf. Must not be negative."
    ),
    "store_dtype": (
        "Numeric precision of the output features. float32 rounds the values through float32 "
        "and back, to match a reference pipeline that cached them in float32 before smoothing."
    ),
}

DE_STFT_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "edge_rule": {
        "closed": (
            "Selects bins with low <= f <= high, so a shared edge frequency counts in both "
            "adjacent bands."
        ),
        "half_open": (
            "Selects bins with low <= f < high, so each bin belongs to at most one of two adjacent "
            "bands."
        ),
    },
    "store_dtype": {
        "float64": "Features keep full float64 precision.",
        "float32": (
            "Features are rounded through float32 and returned as float64, matching a float32 "
            "feature cache."
        ),
    },
}


class _OneWindowStft:
    """Band power from one STFT window per epoch, shared by de_stft and band_power.

    Subclasses set id and turn the mean bin power of one band into the feature
    value, so the scipy call, the band selection and every check stay common.
    """

    id = ""
    causal = True
    fold_safe = True
    state_scope = "none"
    band_contrasts_ok = True
    """The band axis holds one quantity per frequency band, so differences between bands are features."""

    def __init__(
        self,
        win_sec: float,
        hop_sec: float,
        bands: str | dict[str, Any],
        window: str,
        edge_rule: str,
        log_eps: float,
        store_dtype: str,
    ) -> None:
        if win_sec <= 0:
            raise ValueError(f"win_sec must be positive, got {win_sec}")
        if not np.isclose(hop_sec, win_sec):
            raise ValueError(
                f"{self.id} computes one window per epoch, so hop_sec must equal win_sec; "
                f"got hop_sec={hop_sec}, win_sec={win_sec}"
            )
        if edge_rule not in EDGE_RULES:
            raise ValueError(f"unknown edge_rule '{edge_rule}'; use one of {', '.join(EDGE_RULES)}")
        if store_dtype not in STORE_DTYPES:
            raise ValueError(
                f"unknown store_dtype '{store_dtype}'; use 'float64', or 'float32' to match a "
                "pipeline that rounded its features into a cache before smoothing"
            )
        if log_eps < 0:
            raise ValueError(f"log_eps must not be negative, got {log_eps}")
        try:
            get_window(window, 8)
        except (ValueError, TypeError) as error:
            raise ValueError(f"window {window!r} is not a window scipy knows: {error}") from None
        self.win_sec = float(win_sec)
        self.hop_sec = float(hop_sec)
        self.bands = canonical_bands(bands)
        self.window = str(window)
        self.edge_rule = edge_rule
        self.log_eps = float(log_eps)
        self.store_dtype = store_dtype

    def n_bands(self, capabilities: Capabilities) -> int:
        return len(self.bands["edges"])

    def problems(self, capabilities: Capabilities) -> list[str]:
        """The window against the dataset's epoch length, and every band against the STFT bins."""
        problems = []
        if capabilities.epoch_sec is not None and not np.isclose(capabilities.epoch_sec, self.win_sec):
            problems.append(
                f"{self.id} computes one window of win_sec={self.win_sec} s per epoch, but the dataset's epochs are "
                f"{capabilities.epoch_sec} s long; epoch length is a dataset parameter"
            )
        if capabilities.fs and not problems:
            nperseg = int(round(self.win_sec * capabilities.fs))
            if nperseg > MAX_WINDOW_SAMPLES:
                return [f"{self.id} win_sec={self.win_sec} at fs={capabilities.fs} is {nperseg} samples, more than {MAX_WINDOW_SAMPLES}"]
            freqs = np.fft.rfftfreq(nperseg, d=1.0 / capabilities.fs)
            for name, low, high in self.bands["edges"]:
                if not _band_mask(freqs, low, high, self.edge_rule).any():
                    problems.append(
                        f"band {name} ({low} to {high} Hz) contains no STFT bin at fs={capabilities.fs} and "
                        f"win_sec={self.win_sec}"
                    )
        return problems

    @property
    def band_names(self) -> tuple[str, ...]:
        return tuple(edge[0] for edge in self.bands["edges"])

    @property
    def band_edges(self) -> tuple[tuple[float, float], ...]:
        return tuple((edge[1], edge[2]) for edge in self.bands["edges"])

    def _from_power(self, mean_power: np.ndarray) -> np.ndarray:
        """The feature value of one band from its mean STFT bin power, one entry per epoch and channel."""
        raise NotImplementedError

    def extract(self, epochs: EpochSet) -> FeatureSet:
        fs = epochs.index.fs
        nperseg = int(round(self.win_sec * fs))
        if epochs.n_samples != nperseg:
            raise ValueError(
                f"{self.id} with win_sec={self.win_sec} needs epochs of {nperseg} samples, "
                f"but the adapter produced epochs of {epochs.n_samples} samples; "
                "epoch length is a dataset parameter, so change it there"
            )
        flat = epochs.x.reshape(-1, epochs.n_samples)
        freqs, _, z = stft(
            flat, fs=fs, window=self.window, nperseg=nperseg, noverlap=0,
            boundary=None, padded=False, axis=-1,
        )
        power = np.abs(z) ** 2
        out = np.empty((flat.shape[0], len(self.band_edges)))
        for j, (low, high) in enumerate(self.band_edges):
            selected = _band_mask(freqs, low, high, self.edge_rule)
            if not selected.any():
                raise ValueError(
                    f"band {self.band_names[j]} ({low} to {high} Hz) contains no STFT bin at "
                    f"fs={fs} and win_sec={self.win_sec}"
                )
            mean_power = power[:, selected, :1].mean(axis=1)[:, 0]
            out[:, j] = self._from_power(mean_power)
        values = out.reshape(epochs.index.n_epochs, epochs.n_channels, len(self.band_edges))
        if self.store_dtype == "float32":
            # The reference wrote these features into a float32 cache and read them
            # back before smoothing, so its smoother saw rounded values.
            values = values.astype(np.float32).astype(np.float64)
        return FeatureSet(
            index=epochs.index,
            x=values,
            ch_names=epochs.ch_names,
            band_names=self.band_names,
        )


@register(
    "features",
    "de_stft",
    defaults={
        "win_sec": 1.0,
        "hop_sec": 1.0,
        "bands": "five_standard",
        "window": "hann",
        "edge_rule": "closed",
        "log_eps": 1e-12,
        "store_dtype": "float64",
    },
    types={"bands": (str, dict)},
    choices={"edge_rule": EDGE_RULES, "store_dtype": STORE_DTYPES},
    canonical=_de_stft_canonical,
    causal=True,
    fold_safe=True,
    docs=DE_STFT_DOCS,
    choice_docs=DE_STFT_CHOICE_DOCS,
)
class DeStft(_OneWindowStft):
    """Differential entropy of band power from a one-window STFT."""

    id = "de_stft"

    def __init__(
        self,
        win_sec: float = 1.0,
        hop_sec: float = 1.0,
        bands: str | dict[str, Any] = "five_standard",
        window: str = "hann",
        edge_rule: str = "closed",
        log_eps: float = 1e-12,
        store_dtype: str = "float64",
    ) -> None:
        super().__init__(win_sec, hop_sec, bands, window, edge_rule, log_eps, store_dtype)

    def _from_power(self, mean_power: np.ndarray) -> np.ndarray:
        return 0.5 * np.log(2 * np.pi * np.e * mean_power + self.log_eps)


BAND_POWER_DOCS: dict[str, str] = {
    **{name: DE_STFT_DOCS[name] for name in ("win_sec", "hop_sec", "bands", "window", "edge_rule")},
    "log": (
        "Whether each value is ln(mean_power + log_eps) instead of the mean STFT bin power itself. "
        "Log band power equals 2*DE - ln(2*pi*e) of de_stft, up to where log_eps enters."
    ),
    "log_eps": (
        "Constant added inside the log in ln(mean_power + log_eps) when log is true; ignored when "
        "log is false. A positive value keeps zero band power finite; 0 lets it become -inf. Must "
        "not be negative."
    ),
    "store_dtype": DE_STFT_DOCS["store_dtype"],
}


@register(
    "features",
    "band_power",
    defaults={
        "win_sec": 1.0,
        "hop_sec": 1.0,
        "bands": "five_standard",
        "window": "hann",
        "edge_rule": "closed",
        "log": False,
        "log_eps": 1e-12,
        "store_dtype": "float64",
    },
    types={"bands": (str, dict), "log": (bool,)},
    choices={"edge_rule": EDGE_RULES, "store_dtype": STORE_DTYPES},
    canonical=_de_stft_canonical,
    causal=True,
    fold_safe=True,
    docs=BAND_POWER_DOCS,
    choice_docs=DE_STFT_CHOICE_DOCS,
)
class BandPower(_OneWindowStft):
    """Band power from a one-window STFT, optionally logged.

    The same scipy call, scaling, window, band selection and checks as de_stft:
    per epoch, channel and band, the mean of |Z|**2 over the STFT bins inside
    the band, and with log true ln(mean_power + log_eps). Log band power equals
    2*DE - ln(2*pi*e) up to log_eps placement, since de_stft adds log_eps to
    2*pi*e*mean_power and this adds it to mean_power. store_dtype rounds the
    final value, after the log.
    """

    id = "band_power"

    def __init__(
        self,
        win_sec: float = 1.0,
        hop_sec: float = 1.0,
        bands: str | dict[str, Any] = "five_standard",
        window: str = "hann",
        edge_rule: str = "closed",
        log: bool = False,
        log_eps: float = 1e-12,
        store_dtype: str = "float64",
    ) -> None:
        if not isinstance(log, bool):
            raise TypeError(f"log must be true or false, got {log!r}")
        super().__init__(win_sec, hop_sec, bands, window, edge_rule, log_eps, store_dtype)
        self.log = log

    def _from_power(self, mean_power: np.ndarray) -> np.ndarray:
        return np.log(mean_power + self.log_eps) if self.log else mean_power


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """numerator / denominator, defined as 0 where the denominator is 0."""
    out = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


HJORTH_DOCS: dict[str, str] = {
    "log_activity": (
        "Whether the activity entry is ln(activity + eps) instead of the variance itself. Mobility "
        "and complexity are ratios and are never logged."
    ),
    "eps": (
        "Constant added inside the log in ln(activity + eps) when log_activity is true; ignored "
        "otherwise. A positive value keeps a flat channel finite; 0 lets it become -inf. Must not "
        "be negative."
    ),
}


@register(
    "features",
    "hjorth",
    defaults={"log_activity": False, "eps": 1e-12},
    types={"log_activity": (bool,)},
    causal=True,
    fold_safe=True,
    docs=HJORTH_DOCS,
)
class Hjorth:
    """Hjorth activity, mobility and complexity of each channel over the epoch waveform.

    With dx and ddx the first and second differences along the samples and var
    the population variance (ddof 0): activity = var(x), mobility =
    sqrt(var(dx)/var(x)) and complexity = mobility(dx)/mobility(x), where
    mobility(dx) = sqrt(var(ddx)/var(dx)). The three values take the band axis,
    named activity, mobility and complexity. In the ratios, var(x) and var(dx)
    count as 0 when they are at most (n*eps*rms)**2, with n the samples per
    epoch, eps the float64 machine epsilon and rms the root mean square of the
    channel's epoch, the rule kurtosis uses for a constant signal; rounding in
    x leaves differences of order eps*rms. A ratio whose denominator counts as
    0 is defined as 0, so a flat channel has mobility and complexity 0, and so
    does a linear ramp, whose first difference is constant up to float64
    rounding. activity stays the variance itself. The second difference needs
    at least 3 samples per epoch. The three entries are different quantities,
    not frequency bands, so band contrasts of them are refused
    (band_contrasts_ok false).
    """

    id = "hjorth"
    causal = True
    fold_safe = True
    state_scope = "none"
    band_contrasts_ok = False

    def __init__(self, log_activity: bool = False, eps: float = 1e-12) -> None:
        if not isinstance(log_activity, bool):
            raise TypeError(f"log_activity must be true or false, got {log_activity!r}")
        if eps < 0:
            raise ValueError(f"eps must not be negative, got {eps}")
        self.log_activity = log_activity
        self.eps = float(eps)

    def n_bands(self, capabilities: Capabilities) -> int:
        return len(HJORTH_BANDS)

    def problems(self, capabilities: Capabilities) -> list[str]:
        """Epochs too short for a second difference, when the dataset declares their length."""
        if capabilities.epoch_sec is None or not capabilities.fs:
            return []
        n_samples = int(round(capabilities.epoch_sec * capabilities.fs))
        if n_samples < HJORTH_MIN_SAMPLES:
            return [
                f"hjorth takes a second difference along each epoch, which needs at least {HJORTH_MIN_SAMPLES} "
                f"samples, but the dataset's epochs of {capabilities.epoch_sec} s at fs={capabilities.fs} are "
                f"{n_samples} samples; epoch length is a dataset parameter"
            ]
        return []

    def extract(self, epochs: EpochSet) -> FeatureSet:
        if epochs.n_samples < HJORTH_MIN_SAMPLES:
            raise ValueError(
                f"hjorth takes a second difference along each epoch, which needs at least {HJORTH_MIN_SAMPLES} "
                f"samples, but the adapter produced epochs of {epochs.n_samples} samples; epoch length is a "
                "dataset parameter, so change it there"
            )
        x = np.asarray(epochs.x, dtype=np.float64)
        dx = np.diff(x, axis=-1)
        ddx = np.diff(dx, axis=-1)
        var_x = x.var(axis=-1)
        var_dx = dx.var(axis=-1)
        # A ramp such as arange(n) * 0.1 has var(dx) near 1e-30 from rounding, not 0.
        floor = (epochs.n_samples * np.finfo(np.float64).eps) ** 2 * np.mean(x * x, axis=-1)
        ratio_var_x = np.where(var_x > floor, var_x, 0.0)
        ratio_var_dx = np.where(var_dx > floor, var_dx, 0.0)
        mobility = np.sqrt(_ratio(ratio_var_dx, ratio_var_x))
        complexity = _ratio(np.sqrt(_ratio(ddx.var(axis=-1), ratio_var_dx)), mobility)
        activity = np.log(var_x + self.eps) if self.log_activity else var_x
        return FeatureSet(
            index=epochs.index,
            x=np.stack([activity, mobility, complexity], axis=-1),
            ch_names=epochs.ch_names,
            band_names=HJORTH_BANDS,
        )


def _excess_kurtosis(signal: np.ndarray, tolerance: np.ndarray) -> np.ndarray:
    """m4 / m2**2 - 3 over the last axis, and 0 where the standard deviation is at most tolerance."""
    deviation = signal - signal.mean(axis=-1, keepdims=True)
    m2 = np.mean(deviation**2, axis=-1)
    m4 = np.mean(deviation**4, axis=-1)
    varies = m2 > tolerance**2
    ratio = np.zeros_like(m2)
    np.divide(m4, m2**2, out=ratio, where=varies)
    return np.where(varies, ratio - 3.0, 0.0)


def _kurtosis_canonical(params: dict[str, Any]) -> dict[str, Any]:
    if params["bands"] is None:
        return params
    return {**params, "bands": canonical_bands(params["bands"])}


KURTOSIS_DOCS: dict[str, str] = {
    "bands": (
        "null for one broadband value per channel, named broadband, or a band set as in de_stft: "
        "five_standard, low12 or {name, edges: [[label, low_hz, high_hz], ...]}. A band's signal is "
        "the epoch with its FFT bins outside the band zeroed; each band needs at least one bin."
    ),
    "edge_rule": (
        "Whether a band's upper edge frequency is kept when the FFT bins outside the band are "
        "zeroed; the lower edge is always kept. Bins are 1/epoch length apart. Ignored when bands "
        "is null."
    ),
}

KURTOSIS_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "edge_rule": {
        "closed": (
            "Keeps bins with low <= f <= high, so a shared edge frequency counts in both adjacent "
            "bands."
        ),
        "half_open": (
            "Keeps bins with low <= f < high, so each bin belongs to at most one of two adjacent "
            "bands."
        ),
    },
}


@register(
    "features",
    "kurtosis",
    defaults={"bands": None, "edge_rule": "closed"},
    types={"bands": (NoneType, str, dict)},
    choices={"edge_rule": EDGE_RULES},
    canonical=_kurtosis_canonical,
    causal=True,
    fold_safe=True,
    docs=KURTOSIS_DOCS,
    choice_docs=KURTOSIS_CHOICE_DOCS,
)
class Kurtosis:
    """Excess kurtosis of each channel over the epoch waveform, broadband or per band.

    Fisher's definition without bias correction, m4 / m2**2 - 3 with the
    central moments taken over the epoch's samples, as scipy.stats.kurtosis
    with fisher=True and bias=True, computed in numpy. With bands, a band's
    signal is the epoch with the rfft bins outside the band set to zero and
    transformed back with irfft, a zero-phase filter, and the edge rule decides
    the upper edge as in de_stft. A signal that is constant up to rounding has
    kurtosis defined as 0: one whose standard deviation is at most n*eps*rms,
    with n the samples per epoch, eps the float64 machine epsilon and rms the
    root mean square of the unfiltered epoch. That covers flat channels and the
    rounding noise the FFT leaves in a band of a flat channel.
    """

    id = "kurtosis"
    causal = True
    fold_safe = True
    state_scope = "none"
    band_contrasts_ok = True

    def __init__(self, bands: str | dict[str, Any] | None = None, edge_rule: str = "closed") -> None:
        if edge_rule not in EDGE_RULES:
            raise ValueError(f"unknown edge_rule '{edge_rule}'; use one of {', '.join(EDGE_RULES)}")
        self.bands = None if bands is None else canonical_bands(bands)
        self.edge_rule = edge_rule

    @property
    def band_names(self) -> tuple[str, ...]:
        if self.bands is None:
            return ("broadband",)
        return tuple(edge[0] for edge in self.bands["edges"])

    def n_bands(self, capabilities: Capabilities) -> int:
        return len(self.band_names)

    def problems(self, capabilities: Capabilities) -> list[str]:
        """Every band against the FFT bins of one epoch, when the dataset declares the epoch length."""
        if self.bands is None or capabilities.epoch_sec is None or not capabilities.fs:
            return []
        n_samples = int(round(capabilities.epoch_sec * capabilities.fs))
        if n_samples > MAX_WINDOW_SAMPLES:
            return [
                f"kurtosis bands on epochs of {capabilities.epoch_sec} s at fs={capabilities.fs} take an FFT of "
                f"{n_samples} samples, more than {MAX_WINDOW_SAMPLES}"
            ]
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / capabilities.fs)
        return [
            f"band {name} ({low} to {high} Hz) contains no FFT bin for epochs of {n_samples} samples at "
            f"fs={capabilities.fs}"
            for name, low, high in self.bands["edges"]
            if not _band_mask(freqs, low, high, self.edge_rule).any()
        ]

    def extract(self, epochs: EpochSet) -> FeatureSet:
        x = np.asarray(epochs.x, dtype=np.float64)
        n_samples = epochs.n_samples
        tolerance = n_samples * np.finfo(np.float64).eps * np.sqrt(np.mean(x * x, axis=-1))
        if self.bands is None:
            values = _excess_kurtosis(x, tolerance)[:, :, None]
        else:
            fs = epochs.index.fs
            freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
            spectrum = np.fft.rfft(x, axis=-1)
            values = np.empty((epochs.index.n_epochs, epochs.n_channels, len(self.bands["edges"])))
            for j, (name, low, high) in enumerate(self.bands["edges"]):
                keep = _band_mask(freqs, low, high, self.edge_rule)
                if not keep.any():
                    raise ValueError(
                        f"band {name} ({low} to {high} Hz) contains no FFT bin for epochs of {n_samples} "
                        f"samples at fs={fs}"
                    )
                band = np.fft.irfft(np.where(keep, spectrum, 0.0), n=n_samples, axis=-1)
                values[:, :, j] = _excess_kurtosis(band, tolerance)
        return FeatureSet(
            index=epochs.index,
            x=values,
            ch_names=epochs.ch_names,
            band_names=self.band_names,
        )


PRECOMPUTED_DOCS: dict[str, str] = {
    "key": (
        "Name of the feature array the dataset ships, used in place of computing features; "
        "SEED carries de_LDS and de_movingAve. The spec is refused unless the dataset "
        "selection lists it in dataset.precomputed."
    ),
    "causal": (
        "Declares whether the shipped feature uses only past samples. False sets "
        "derived.causal to False for the whole spec, and a value that contradicts the "
        "dataset's own declaration fails at loading; SEED declares False."
    ),
}


@register(
    "features",
    "precomputed",
    defaults={"key": "de_LDS", "causal": False},
    types={"causal": (bool,)},
    causal=lambda params: bool(params["causal"]),
    fold_safe=True,
    docs=PRECOMPUTED_DOCS,
)
class Precomputed:
    """Features the adapter already carries, for datasets that ship their own.

    The chain-level causal verdict cannot be read off the component, because
    whether a shipped feature reads the future depends on how the dataset
    computed it. SEED's de_LDS is a per-trial non-causal smoother, so the
    default is False, and the adapter's own declaration is checked against it.
    It never reads the waveform (reads_waveform False), so a montage
    re-reference cannot reach it and is refused before loading.
    """

    id = "precomputed"
    causal = None
    fold_safe = True
    state_scope = "trial"
    reads_waveform = False
    band_contrasts_ok = True

    def __init__(self, key: str = "de_LDS", causal: bool = False) -> None:
        self.key = str(key)
        self.declared_causal = bool(causal)

    def n_bands(self, capabilities: Capabilities) -> int | None:
        names = (capabilities.extras.get("precomputed") or {}).get(self.key)
        return len(names) if names else None

    def problems(self, capabilities: Capabilities) -> list[str]:
        carried = capabilities.extras.get("precomputed") or {}
        if self.key not in carried:
            return [
                f"features 'precomputed' reads '{self.key}', which the dataset selection does not carry "
                f"(it carries: {', '.join(sorted(carried)) or 'none'}); list it in dataset.precomputed"
            ]
        return []

    def extract(self, epochs: EpochSet) -> FeatureSet:
        table = (epochs.dataset_meta or {}).get("precomputed_features", {})
        if self.key not in table:
            available = ", ".join(sorted(table)) or "none"
            raise CapabilityError(
                f"dataset carries no precomputed feature '{self.key}'; available: {available}"
            )
        payload = table[self.key]
        adapter_causal = payload.get("causal")
        if adapter_causal is not None and bool(adapter_causal) != self.declared_causal:
            raise CapabilityError(
                f"features.causal is {self.declared_causal} but the dataset declares "
                f"'{self.key}' causal={adapter_causal}"
            )
        channel_positions = [payload["ch_names"].index(name) for name in epochs.ch_names]
        return FeatureSet(
            index=epochs.index,
            x=np.asarray(payload["x"])[:, channel_positions, :],
            ch_names=epochs.ch_names,
            band_names=tuple(payload["band_names"]),
        )


SESSION_TIME_CHANNEL = "session_time"
SESSION_TIME_BAND = "seconds"


@register("features", "session_time", causal=True, fold_safe=True)
class SessionTime:
    """The epoch's start time in its session as the only feature, for a time-only reference arm.

    The value is the index's session_onset_sec, in seconds, as one channel
    named session_time with one band named seconds; the waveform is not used.
    A run with it is a reference, not a chance level: its number is what
    session time alone predicts, to set beside an EEG run on the same folds.
    The dataset must declare session_onset (capabilities.session_onset), and an
    epoch whose time is still unknown (NaN) is refused, naming its recording.
    The plan refuses band contrasts after it, and a baseline, smoother or
    assembly that carries state (state_scope trial or recording), because they
    would transform the time, and an estimator that reads the waveform, which
    would fit the EEG instead; the arm is written with contrasts none,
    stateless steps and assembly flatten. positional marks that the feature
    encodes where an epoch sits in its session, and non_eeg_reference that it
    is no EEG.
    """

    id = "session_time"
    causal = True
    fold_safe = True
    state_scope = "none"
    positional = True
    non_eeg_reference = True
    band_contrasts_ok = False

    def n_bands(self, capabilities: Capabilities) -> int:
        return 1

    def n_channels_out(self, n_channels: int) -> int:
        return 1

    def channel_names_out(self, names: Any) -> tuple[str, ...]:
        return (SESSION_TIME_CHANNEL,)

    def problems(self, capabilities: Capabilities) -> list[str]:
        """A dataset that does not declare when its epochs start in their session."""
        if capabilities.session_onset is not None:
            return []
        return [
            f"features 'session_time' reads each epoch's start time in its session, and dataset "
            f"'{capabilities.dataset_id}' does not declare one (capabilities.session_onset is None), so every value "
            "would be unknown; use a dataset whose adapter records session time"
        ]

    def plan_warnings(self, capabilities: Capabilities, montage: Any = None) -> list[str]:
        warning = (
            "features 'session_time' makes this run a time-only reference arm: its one feature is each epoch's start "
            "time in its session, so its number is what session time alone predicts about the label, to compare "
            "with an EEG run on the same folds rather than to read as chance; under a cross-subject protocol it "
            "learns the population's time course"
        )
        if capabilities.session_onset == "cumulative":
            warning += (
                "; this dataset counts session time cumulatively (its trials laid end to end without the gaps "
                "between them), so the feature is time on task rather than clock time"
            )
        return [warning]

    def extract(self, epochs: EpochSet) -> FeatureSet:
        onsets = np.asarray(epochs.index.session_onset_sec, dtype=np.float64)
        unknown = np.isnan(onsets)
        if unknown.any():
            index = epochs.index
            keys = sorted({(int(s), int(e)) for s, e in zip(index.subject_id[unknown], index.session_id[unknown])})
            where = ", ".join(f"subject {s} session {e}" for s, e in keys[:5])
            more = f" and {len(keys) - 5} more recording(s)" if len(keys) > 5 else ""
            raise CapabilityError(
                f"features 'session_time': {int(unknown.sum())} of {len(onsets)} epoch(s) have no session time "
                f"(session_onset_sec is NaN) in {where}{more}, although the dataset declares one; the adapter's "
                "session_onset declaration does not match its epochs"
            )
        return FeatureSet(
            index=epochs.index,
            x=onsets.reshape(-1, 1, 1),
            ch_names=(SESSION_TIME_CHANNEL,),
            band_names=(SESSION_TIME_BAND,),
        )
