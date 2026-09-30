"""Features indexed by electrode pairs: the channel covariance and its log-Euclidean tangent vector.

Both follow the the earlier probe code probes (scripts/probe_dortmund.py:84-96 and
164-170). Each epoch is split into filter streams: the unfiltered epoch
(broadband) first, then each band of a band set through a Butterworth
band-pass filter (scipy butter, output sos) run forwards and backwards with
sosfiltfilt. Per epoch and stream, C = Xc Xc^T / T + ridge*I, with Xc the
epoch centred per channel over its T samples (ddof 0, probe_tangent_map.py:48-50)
and ridge an absolute value (1e-5 in the probes). covariance returns C's
diagonal and then its strict upper triangle row by row, raw. The tangent
returns the same entries of log(C) = V diag(log(max(w, eig_floor))) V^T
(eigh, stage_identity_cov_tstr.py:55-57), the off-diagonal ones times sqrt(2)
(probe_repr_rawcosine.py:118-124), so the Euclidean distance between two
vectors is the Frobenius distance between the matrix logarithms. The
reference point is the identity; re-centring in the log domain is left to a
baseline such as whole_session_mean.

The FeatureSet keeps its (epoch, channel, band) shape: the channel axis holds
the electrode pairs, named 'A~B' ('A~A' on the diagonal), and declares
channel_kind pair; the band axis holds the streams, broadband at index 0.
Everything is float64; the probes filtered in float32, so their numbers differ
by about 1e-6 relative. The zero-phase filter reads the whole epoch, and only
the epoch, so the step is declared causal, as de_stft and kurtosis are.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.signal import butter, sosfiltfilt

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochSet, FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.representation.base import PlanContext
from eegbench.representation.features import MAX_WINDOW_SAMPLES, canonical_bands
from eegbench.values import NoneType

PAIR_SEPARATOR = "~"
BROADBAND = "broadband"
MIN_CYCLES = 3
"""Below this many cycles of a band per epoch the plan warns that filter transients dominate the band."""


def pair_names(ch_names: Sequence[str]) -> tuple[str, ...]:
    """'A~A' for every electrode, then 'A~B' for every pair above the diagonal, row by row."""
    names = tuple(ch_names)
    rows, columns = np.triu_indices(len(names), k=1)
    return tuple(f"{name}{PAIR_SEPARATOR}{name}" for name in names) + tuple(
        f"{names[i]}{PAIR_SEPARATOR}{names[j]}" for i, j in zip(rows, columns)
    )


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    if params["bands"] is None:
        return params
    return {**params, "bands": canonical_bands(params["bands"])}


class _PairFeatures:
    """The filter streams and the covariance shared by covariance and log_euclidean_tangent.

    Subclasses set id and turn a batch of covariance matrices into the pair
    vector, so the filter bank, the covariance and every check stay common.
    """

    id = ""
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kind = "pair"
    band_contrasts_ok = True

    def __init__(self, bands: str | dict[str, Any] | None, broadband: bool, filter_order: int, ridge: float) -> None:
        if not isinstance(broadband, bool):
            raise TypeError(f"broadband must be true or false, got {broadband!r}")
        if isinstance(filter_order, bool) or not isinstance(filter_order, int):
            raise TypeError(f"filter_order must be a whole number, got {filter_order!r}")
        if filter_order < 1:
            raise ValueError(f"filter_order must be at least 1, got {filter_order}")
        if ridge < 0:
            raise ValueError(f"ridge must not be negative, got {ridge}")
        self.bands = None if bands is None else canonical_bands(bands)
        if self.bands is None and not broadband:
            raise ValueError(
                "bands is null and broadband is false, so there is no stream to compute; give bands or keep "
                "the broadband stream"
            )
        if broadband and self.bands and any(edge[0] == BROADBAND for edge in self.bands["edges"]):
            raise ValueError(
                f"bands labels a band '{BROADBAND}', the name of the unfiltered stream that broadband true puts "
                "first, so two streams would share one name; rename the band"
            )
        self.broadband = broadband
        self.filter_order = int(filter_order)
        self.ridge = float(ridge)

    @property
    def band_edges(self) -> tuple[tuple[str, float, float], ...]:
        return tuple((str(e[0]), float(e[1]), float(e[2])) for e in self.bands["edges"]) if self.bands else ()

    @property
    def band_names(self) -> tuple[str, ...]:
        return ((BROADBAND,) if self.broadband else ()) + tuple(name for name, _, _ in self.band_edges)

    def n_bands(self, capabilities: Capabilities) -> int:
        return len(self.band_names)

    def n_channels_out(self, n_channels: int) -> int:
        return n_channels * (n_channels + 1) // 2

    def channel_names_out(self, names: Sequence[str] | None) -> tuple[str, ...] | None:
        return None if names is None else pair_names(names)

    def _edge_problems(self, fs: float) -> list[str]:
        """Bands a Butterworth band-pass cannot take at fs: a lower edge at 0 Hz, an upper one at Nyquist or above."""
        problems = []
        nyquist = fs / 2
        for name, low, high in self.band_edges:
            if low <= 0:
                problems.append(
                    f"band {name} starts at {low} Hz; features '{self.id}' filters each band with a Butterworth "
                    "band-pass, which needs a lower edge above 0 Hz"
                )
            elif high >= nyquist:
                problems.append(
                    f"band {name} ({low} to {high} Hz) reaches the Nyquist frequency {nyquist} Hz at "
                    f"fs={fs}; features '{self.id}' needs every band's upper edge below it"
                )
        return problems

    def problems(self, capabilities: Capabilities) -> list[str]:
        """Band edges against the Nyquist frequency, and the declared epoch length against the filter."""
        problems = self._edge_problems(capabilities.fs)
        nyquist = capabilities.fs / 2
        filterable = [(low, high) for _, low, high in self.band_edges if 0 < low and high < nyquist]
        if capabilities.epoch_sec is None or not filterable:
            return problems
        n_samples = int(round(capabilities.epoch_sec * capabilities.fs))
        if n_samples > MAX_WINDOW_SAMPLES:
            return problems + [
                f"features '{self.id}' on epochs of {capabilities.epoch_sec} s at fs={capabilities.fs} filters "
                f"{n_samples} samples per epoch, more than {MAX_WINDOW_SAMPLES}"
            ]
        # Every band's filter has the same number of sections and so the same padding; one is enough.
        try:
            sosfiltfilt(self._sos(*filterable[0], capabilities.fs), np.zeros((1, n_samples)), axis=-1)
        except ValueError as error:
            problems.append(self._too_short(n_samples, error))
        return problems

    def plan_problems(self, context: PlanContext) -> list[str]:
        """Electrode names holding the pair separator, which would make the pair names ambiguous."""
        names = context.channels
        if names is None:
            names = tuple(name.upper() for name in context.capabilities.ch_names)
        clashing = [name for name in names if PAIR_SEPARATOR in name]
        if clashing:
            return [self._separator_problem(clashing)]
        return []

    def plan_warnings(self, capabilities: Capabilities, montage: Any) -> list[str]:
        """Checks skipped for want of a declaration, bands too slow for the epoch, and a rank-deficient reference."""
        warnings = []
        if capabilities.epoch_sec is None:
            warnings.append(
                f"features '{self.id}': the dataset does not declare its epoch length, so whether an epoch is "
                "long enough for the forwards-backwards band-pass filters is known only after loading"
            )
        elif self.band_edges:
            slow = [(name, low * capabilities.epoch_sec) for name, low, _ in self.band_edges
                    if low * capabilities.epoch_sec < MIN_CYCLES]
            if slow:
                lowest = min(slow, key=lambda item: item[1])
                warnings.append(
                    f"features '{self.id}': an epoch of {capabilities.epoch_sec:g} s holds fewer than {MIN_CYCLES} "
                    f"cycles of band(s) {', '.join(name for name, _ in slow)} ({lowest[0]} holds {lowest[1]:g}), "
                    "so their filtered values are dominated by the filter's transient at the epoch edges rather "
                    "than by the band's oscillation"
                )
        kept = montage.kept_channels(capabilities) if callable(getattr(montage, "kept_channels", None)) else None
        if kept is None and not capabilities.ch_names:
            warnings.append(
                f"features '{self.id}': the dataset does not list its channel names before loading, so the check "
                f"that no electrode name contains the pair separator '{PAIR_SEPARATOR}' runs at extraction"
            )
        if getattr(montage, "rereference", "none") == "average":
            warnings.append(
                f"features '{self.id}' after the montage's common average reference: when the montage keeps every "
                "channel the average was taken over, each covariance has rank C-1, so one eigenvalue is the ridge "
                "alone and one direction of the tangent vector stays at log(ridge)"
            )
        if getattr(montage, "rereference", "none") == "linked_mastoid":
            warnings += self._mastoid_warnings(tuple(getattr(montage, "mastoids", ())), kept)
        return warnings

    def _mastoid_warnings(self, mastoids: tuple[str, ...], kept: tuple[str, ...] | None) -> list[str]:
        """The rank lost when the selection keeps every mastoid the linked-mastoid reference was taken from.

        After subtracting the mastoids' mean, the re-referenced mastoids sum
        to zero in every sample, so keeping all of them costs one rank; a
        single mastoid kept is zero outright. Keeping only some of them loses
        nothing.
        """
        if not mastoids or (kept is not None and not all(name in kept for name in mastoids)):
            return []
        names = ", ".join(mastoids)
        if len(mastoids) == 1:
            what = f"the only mastoid {names}, which the reference makes zero in every sample"
        else:
            what = f"every mastoid ({names}), whose re-referenced values sum to zero in every sample"
        when = "the montage keeps"
        if kept is None:
            when = "the dataset does not list its channels, and if the montage keeps"
        return [
            f"features '{self.id}' after the montage's linked-mastoid reference: {when} {what}, so each "
            "covariance has rank C-1, one eigenvalue is the ridge alone and one direction of the tangent vector "
            "stays at log(ridge); leave a mastoid out of the selection to keep full rank"
        ]

    def _sos(self, low: float, high: float, fs: float) -> np.ndarray:
        return butter(self.filter_order, [low, high], btype="band", fs=fs, output="sos")

    def _too_short(self, n_samples: int, error: Exception) -> str:
        return (
            f"features '{self.id}': epochs of {n_samples} samples are too short for the order-{self.filter_order} "
            f"Butterworth band-pass run forwards and backwards (sosfiltfilt: {error}); epoch length is a dataset "
            "parameter"
        )

    def _separator_problem(self, clashing: Sequence[str]) -> str:
        return (
            f"features '{self.id}' names electrode pairs 'A{PAIR_SEPARATOR}B', so an electrode name must not "
            f"contain '{PAIR_SEPARATOR}', and {', '.join(clashing)} does"
        )

    def _vectors(self, covariances: np.ndarray) -> np.ndarray:
        """(epochs, pairs) from (epochs, channels, channels)."""
        raise NotImplementedError

    def _stream_vectors(self, stream: np.ndarray, ridge: np.ndarray) -> np.ndarray:
        """(epochs, pairs) of one filter stream: its ridged covariance per epoch, turned into the pair vector."""
        # The probes' own expression: a BLAS product rounds differently, and near the ridge the
        # logarithm turns that into a relative difference of about 1e-11.
        centred = stream - stream.mean(axis=-1, keepdims=True)
        covariances = np.einsum("nct,ndt->ncd", centred, centred) / stream.shape[-1] + ridge
        return self._vectors(covariances)

    def extract(self, epochs: EpochSet) -> FeatureSet:
        clashing = [name for name in epochs.ch_names if PAIR_SEPARATOR in name]
        if clashing:
            raise CapabilityError(self._separator_problem(clashing))
        x = np.asarray(epochs.x, dtype=np.float64)
        fs = epochs.index.fs
        edges = self._edge_problems(fs)
        if edges:
            raise CapabilityError(edges[0])
        n_epochs, n_channels = x.shape[:2]
        ridge = self.ridge * np.eye(n_channels)[None]
        out = np.empty((n_epochs, self.n_channels_out(n_channels), len(self.band_names)))
        position = 0
        if self.broadband:
            out[:, :, 0] = self._stream_vectors(x, ridge)
            position = 1
        # One filtered stream at a time: its covariance is taken before the next band is filtered, so the
        # recording is held about once rather than once per stream.
        for _, low, high in self.band_edges:
            sos = self._sos(low, high, fs)
            try:
                stream = sosfiltfilt(sos, x, axis=-1)
            except ValueError as error:
                raise CapabilityError(self._too_short(epochs.n_samples, error)) from None
            out[:, :, position] = self._stream_vectors(stream, ridge)
            position += 1
            del stream
        return FeatureSet(
            index=epochs.index,
            x=out,
            ch_names=pair_names(epochs.ch_names),
            band_names=self.band_names,
            channel_kind="pair",
        )


def _upper(matrices: np.ndarray, off_diagonal_weight: float) -> np.ndarray:
    """The diagonal, then the strict upper triangle row by row times the weight."""
    n = matrices.shape[1]
    diagonal = np.arange(n)
    rows, columns = np.triu_indices(n, k=1)
    return np.concatenate(
        [matrices[:, diagonal, diagonal], matrices[:, rows, columns] * off_diagonal_weight], axis=1
    )


SPATIAL_DOCS: dict[str, str] = {
    "bands": (
        "Band-pass streams after the broadband one: low12 (twelve 1 Hz bands, 1-13 Hz), five_standard, "
        "{name, edges: [[label, low_hz, high_hz], ...]}, or null for the broadband stream alone. Edges must "
        "lie strictly between 0 Hz and fs/2."
    ),
    "broadband": (
        "Whether the unfiltered epoch is the first stream, named broadband, at stream index 0, which contrast "
        "pair indices count. False with bands null is refused."
    ),
    "filter_order": (
        "Order of each Butterworth band-pass (scipy butter, output sos), run forwards and backwards within the "
        "epoch with sosfiltfilt. Must be at least 1."
    ),
    "ridge": (
        "Absolute value added to every covariance's diagonal, ridge*I, in the data's squared units; 1e-5 is the "
        "reference value, which would swamp data stored in volts. Must not be negative."
    ),
}

TANGENT_DOCS: dict[str, str] = {
    **SPATIAL_DOCS,
    "eig_floor": (
        "Floor on each covariance eigenvalue before its logarithm, log(max(w, eig_floor)), which keeps a "
        "rank-deficient covariance finite when ridge is 0. Must be positive."
    ),
}

SPATIAL_DEFAULTS: dict[str, Any] = {"bands": "low12", "broadband": True, "filter_order": 4, "ridge": 1e-5}
SPATIAL_TYPES: dict[str, tuple[type, ...]] = {
    "bands": (NoneType, str, dict),
    "broadband": (bool,),
    "filter_order": (int,),
}


@register(
    "features",
    "covariance",
    defaults=SPATIAL_DEFAULTS,
    types=SPATIAL_TYPES,
    canonical=_canonical,
    causal=True,
    fold_safe=True,
    docs=SPATIAL_DOCS,
)
class Covariance(_PairFeatures):
    """Channel covariance of each filter stream per epoch, one raw value per electrode pair.

    The values are the entries of C themselves, the off-diagonal ones with
    weight 1. Differences between streams of raw covariances are not log
    ratios, so band contrasts on them are refused (band_contrasts_ok false);
    take log_euclidean_tangent for contrasts.
    """

    id = "covariance"
    band_contrasts_ok = False

    def __init__(
        self,
        bands: str | dict[str, Any] | None = "low12",
        broadband: bool = True,
        filter_order: int = 4,
        ridge: float = 1e-5,
    ) -> None:
        super().__init__(bands, broadband, filter_order, ridge)

    def _vectors(self, covariances: np.ndarray) -> np.ndarray:
        return _upper(covariances, 1.0)


@register(
    "features",
    "log_euclidean_tangent",
    defaults={**SPATIAL_DEFAULTS, "eig_floor": 1e-8},
    types=SPATIAL_TYPES,
    canonical=_canonical,
    causal=True,
    fold_safe=True,
    docs=TANGENT_DOCS,
)
class LogEuclideanTangent(_PairFeatures):
    """Log-Euclidean tangent vector of each filter stream's channel covariance per epoch, at the identity.

    log(C) from eigh with eigenvalues floored at eig_floor; its diagonal and
    its upper triangle times sqrt(2), so vector distances are Frobenius
    distances of the logarithms. Differences between streams are log ratios,
    so band contrasts are allowed.
    """

    id = "log_euclidean_tangent"

    def __init__(
        self,
        bands: str | dict[str, Any] | None = "low12",
        broadband: bool = True,
        filter_order: int = 4,
        ridge: float = 1e-5,
        eig_floor: float = 1e-8,
    ) -> None:
        if eig_floor <= 0:
            raise ValueError(f"eig_floor must be positive, got {eig_floor}")
        super().__init__(bands, broadband, filter_order, ridge)
        self.eig_floor = float(eig_floor)

    def _vectors(self, covariances: np.ndarray) -> np.ndarray:
        eigenvalues, eigenvectors = np.linalg.eigh(covariances)
        logs = np.einsum(
            "nck,nk,ndk->ncd", eigenvectors, np.log(np.maximum(eigenvalues, self.eig_floor)), eigenvectors
        )
        return _upper(logs, np.sqrt(2.0))
