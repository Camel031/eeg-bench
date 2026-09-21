"""Feature extraction.

de_stft is the recomputed differential entropy the source pipeline uses when
it needs an unsmoothed feature, since the dataset itself ships only smoothed
ones. The scipy call, the band edges, the edge rule and the log constant match
that implementation, including the closed band edges that let 4 Hz count in
both delta and theta. All of them are spec parameters, and a named band set is
expanded into its edges in the resolved spec, so editing the table behind a
name moves the fingerprint.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import get_window, stft

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochSet, FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register

BAND_SETS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "five_standard": (
        ("delta", 1, 4),
        ("theta", 4, 8),
        ("alpha", 8, 14),
        ("beta", 14, 31),
        ("gamma", 31, 51),
    ),
}

EDGE_RULES = ("closed", "half_open")
MAX_WINDOW_SAMPLES = 10_000_000
STORE_DTYPES = ("float64", "float32")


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
    if name in BAND_SETS and edges != [[label, float(low), float(high)] for label, low, high in BAND_SETS[name]]:
        raise ValueError(
            f"band set named '{name}' lists edges that differ from the registered '{name}'; "
            "rename it so the name does not claim a table it does not match"
        )
    return {"name": name, "edges": edges}


def _de_stft_canonical(params: dict[str, Any]) -> dict[str, Any]:
    return {**params, "bands": canonical_bands(params["bands"])}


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
        "4-8, alpha 8-14, beta 14-31, gamma 31-51 Hz) or {name, edges: [[label, low_hz, "
        "high_hz], ...]} with 0 <= low < high. Each band needs at least one STFT bin."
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
class DeStft:
    """Differential entropy of band power from a one-window STFT."""

    id = "de_stft"
    causal = True
    fold_safe = True
    state_scope = "none"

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
        if win_sec <= 0:
            raise ValueError(f"win_sec must be positive, got {win_sec}")
        if not np.isclose(hop_sec, win_sec):
            raise ValueError(
                "de_stft computes one window per epoch, so hop_sec must equal win_sec; "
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
                f"de_stft computes one window of win_sec={self.win_sec} s per epoch, but the dataset's epochs are "
                f"{capabilities.epoch_sec} s long; epoch length is a dataset parameter"
            )
        if capabilities.fs and not problems:
            nperseg = int(round(self.win_sec * capabilities.fs))
            if nperseg > MAX_WINDOW_SAMPLES:
                return [f"de_stft win_sec={self.win_sec} at fs={capabilities.fs} is {nperseg} samples, more than {MAX_WINDOW_SAMPLES}"]
            freqs = np.fft.rfftfreq(nperseg, d=1.0 / capabilities.fs)
            for name, low, high in self.bands["edges"]:
                upper = freqs <= high if self.edge_rule == "closed" else freqs < high
                if not ((freqs >= low) & upper).any():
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

    def extract(self, epochs: EpochSet) -> FeatureSet:
        fs = epochs.index.fs
        nperseg = int(round(self.win_sec * fs))
        if epochs.n_samples != nperseg:
            raise ValueError(
                f"de_stft with win_sec={self.win_sec} needs epochs of {nperseg} samples, "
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
            if self.edge_rule == "closed":
                selected = (freqs >= low) & (freqs <= high)
            else:
                selected = (freqs >= low) & (freqs < high)
            if not selected.any():
                raise ValueError(
                    f"band {self.band_names[j]} ({low} to {high} Hz) contains no STFT bin at "
                    f"fs={fs} and win_sec={self.win_sec}"
                )
            mean_power = power[:, selected, :1].mean(axis=1)[:, 0]
            out[:, j] = 0.5 * np.log(2 * np.pi * np.e * mean_power + self.log_eps)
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
    """

    id = "precomputed"
    causal = None
    fold_safe = True
    state_scope = "trial"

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
