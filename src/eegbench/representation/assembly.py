"""Feature assembly: band contrasts, lags, and the flatten order.

A named contrast set is expanded into its explicit pairs and its band count in
the resolved spec, however it was written, and a set written for five bands
refuses to run on a different number, so it cannot silently compute a subset
on seven. The output width follows from the declared parameters: the plan
computes it before loading, and the run checks the matrix it built against it.

Lags are declared in seconds. The plan refuses a lag that is not a whole
number of epochs at the dataset's hop (within 1e-9 of an epoch, the rule the
baselines and smoothers use for their durations), a lag shorter than one
epoch, and two lags that become the same number of epochs, before anything
is loaded.

Contrasts computed here come after the baseline. When the reference order
matters bit for bit (contrasts before a running-mean baseline), use the
contrasts step instead and leave band_contrasts at none here.

The flatten order is channel_major unless asked otherwise: the columns vary
fastest over the bands (then the contrasts) within a channel, which is the
layout this module produced before the order became a parameter. band_major
puts every channel of band 0 first. With several lags the lag blocks stay
outermost and the order applies inside each block.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import DesignMatrix, FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.representation.baseline import _epochs_problem
from eegbench.stream import StreamLayout

CONTRAST_SETS: dict[str, tuple[tuple[int, int], ...]] = {
    "none": (),
    "adjacent_4": ((0, 1), (1, 2), (2, 3), (3, 4)),
    "all_10": tuple((a, b) for a in range(5) for b in range(a + 1, 5)),
}
CONTRAST_ALIASES = {"all_pairs": "all_10"}
CONTRAST_BAND_COUNT = {"adjacent_4": 5, "all_10": 5}
CONTRAST_KEYS = ("name", "pairs", "n_bands")

LAG_MODES = ("difference", "raw")
LAG_PADS = ("clip_to_first",)
FLATTEN_ORDERS = ("channel_major", "band_major")


def canonical_contrasts(value: Any) -> dict[str, Any]:
    """{name, pairs, n_bands} for a named set, a list of pairs, or a mapping."""
    if isinstance(value, str):
        name = CONTRAST_ALIASES.get(value, value)
        if name not in CONTRAST_SETS:
            known = sorted(set(CONTRAST_SETS) | set(CONTRAST_ALIASES))
            raise ValueError(
                f"unknown band_contrasts '{value}'; known sets are: {', '.join(known)}, "
                "or give an explicit list of [band_a, band_b] index pairs"
            )
        return {
            "name": name,
            "pairs": [list(pair) for pair in CONTRAST_SETS[name]],
            "n_bands": CONTRAST_BAND_COUNT.get(name),
        }
    if isinstance(value, dict):
        unknown = sorted(set(value) - set(CONTRAST_KEYS))
        if unknown:
            raise ValueError(f"band_contrasts does not take {', '.join(unknown)}; it takes {', '.join(CONTRAST_KEYS)}")
        name = str(value.get("name", "custom"))
        name = CONTRAST_ALIASES.get(name, name)
        n_bands = value.get("n_bands")
        if "pairs" in value:
            pairs = value["pairs"]
        elif name in CONTRAST_SETS:
            pairs = [list(pair) for pair in CONTRAST_SETS[name]]
        else:
            raise ValueError("band_contrasts written as a mapping needs pairs, unless it names a registered set")
    elif isinstance(value, list):
        pairs, name, n_bands = value, "custom", None
    else:
        raise ValueError("band_contrasts must be a named set, a list of pairs, or {name, pairs, n_bands}")
    if not isinstance(pairs, (list, tuple)):
        raise ValueError(f"band_contrasts pairs must be a list of [band_a, band_b] pairs, got {pairs!r}")
    checked = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"a band contrast must be a pair of band indices, got {pair!r}")
        a, b = _band_index(pair[0], pair), _band_index(pair[1], pair)
        if a == b or min(a, b) < 0:
            raise ValueError(f"a band contrast must be two different non-negative band indices, got {pair}")
        checked.append([a, b])
    if len({tuple(pair) for pair in checked}) != len(checked):
        raise ValueError(f"band_contrasts lists a pair more than once: {checked}")
    if name in CONTRAST_SETS:
        if checked != [list(p) for p in CONTRAST_SETS[name]]:
            raise ValueError(f"contrast set named '{name}' lists pairs that differ from the registered one")
        registered = CONTRAST_BAND_COUNT.get(name)
        if n_bands is not None and registered is not None and _band_index(n_bands, n_bands) != registered:
            raise ValueError(f"contrast set '{name}' is defined for {registered} bands, not {n_bands}")
        n_bands = registered
    elif n_bands is not None:
        n_bands = _band_index(n_bands, n_bands)
        if checked and max(max(pair) for pair in checked) >= n_bands:
            raise ValueError(f"band_contrasts {checked} reach past the declared n_bands={n_bands}")
    return {"name": name, "pairs": checked, "n_bands": n_bands}


def checked_pairs(band_contrasts: dict[str, Any], n_bands: int) -> tuple[tuple[int, int], ...]:
    """The contrast pairs of a canonical set, refused when they do not fit the features' band count."""
    expected = band_contrasts["n_bands"]
    if expected is not None and expected != n_bands:
        raise CapabilityError(
            f"band_contrasts '{band_contrasts['name']}' is defined for {expected} "
            f"bands but the features have {n_bands}; give explicit pairs instead"
        )
    pairs = tuple((a, b) for a, b in band_contrasts["pairs"])
    for a, b in pairs:
        if a >= n_bands or b >= n_bands:
            raise CapabilityError(f"band contrast ({a}, {b}) is out of range for {n_bands} band(s)")
    return pairs


def contrasted_values(
    features: FeatureSet, pairs: Sequence[tuple[int, int]], keep_raw: bool = True
) -> tuple[np.ndarray, list[str]]:
    """The bands followed by their contrasts along the band axis (the contrasts alone
    when keep_raw is false), with the contrasts' names."""
    names = [f"{features.band_names[a]}-{features.band_names[b]}" for a, b in pairs]
    if not pairs:
        if not keep_raw:
            raise ValueError("keeping only the band contrasts needs at least one pair")
        return features.x, []
    contrasts = np.stack([features.x[:, :, a] - features.x[:, :, b] for a, b in pairs], axis=2)
    if not keep_raw:
        return contrasts, names
    return np.concatenate([features.x, contrasts], axis=2), names


def checked_flatten_order(order: Any) -> str:
    if order not in FLATTEN_ORDERS:
        raise ValueError(f"unknown flatten order {order!r}; supported orders are: {', '.join(FLATTEN_ORDERS)}")
    return str(order)


def checked_keep_raw(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be true or false, got {value!r}")
    return value


def flattened(
    values: np.ndarray, ch_names: Sequence[str], band_names: Sequence[str], order: str
) -> tuple[np.ndarray, list[str]]:
    """(epoch, channel, band) values as one row per epoch, with the column names, in the given order."""
    if order == "channel_major":
        return values.reshape(values.shape[0], -1), [f"{ch}.{band}" for ch in ch_names for band in band_names]
    rows = values.transpose(0, 2, 1).reshape(values.shape[0], -1)
    return rows, [f"{ch}.{band}" for band in band_names for ch in ch_names]


def _band_index(value: Any, context: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
        raise ValueError(f"band indices and band counts must be whole numbers, got {context!r}")
    return int(value)


def _contrast_lag_canonical(params: dict[str, Any]) -> dict[str, Any]:
    lags = []
    for lag in params["lags_sec"]:
        if isinstance(lag, bool) or not isinstance(lag, (int, float)) or not np.isfinite(lag):
            raise ValueError(f"lags_sec must list finite numbers of seconds, got {lag!r}")
        lags.append(float(lag))
    return {**params, "band_contrasts": canonical_contrasts(params["band_contrasts"]), "lags_sec": lags}


FLATTEN_DOCS: dict[str, str] = {
    "order": (
        "How each epoch's (channel, band) grid is laid out as columns. Column names stay channel.band "
        "either way; only their order changes."
    ),
}

FLATTEN_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "order": {
        "channel_major": (
            "Every band of the first channel, then every band of the next channel: the layout used before "
            "the order was a parameter."
        ),
        "band_major": "Every channel of the first band, then every channel of the next band.",
    },
}


@register(
    "assembly",
    "flatten",
    defaults={"order": "channel_major"},
    choices={"order": FLATTEN_ORDERS},
    legacy={"order": "channel_major"},
    causal=True,
    fold_safe=True,
    docs=FLATTEN_DOCS,
    choice_docs=FLATTEN_CHOICE_DOCS,
)
class FlattenAssembly:
    """Flatten each epoch's channels and bands into one row, with no contrasts and no lags."""

    id = "flatten"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def __init__(self, order: str = "channel_major") -> None:
        self.order = checked_flatten_order(order)

    def problems(self, capabilities: Capabilities, n_bands: int | None) -> list[str]:
        return []

    def output_width(self, n_channels: int, n_bands: int) -> int:
        return n_channels * n_bands

    def assemble(self, features: FeatureSet, layout: StreamLayout) -> DesignMatrix:
        return ContrastLagAssembly(band_contrasts="none", lags_sec=[0], flatten_order=self.order).assemble(
            features, layout
        )


CONTRAST_LAG_DOCS: dict[str, str] = {
    "band_contrasts": (
        "Within-channel band differences (band a minus band b) added after each channel's "
        "bands: a set name (none; adjacent_4 or all_10, alias all_pairs, both needing exactly "
        "5 bands), a list of [a, b] band index pairs, or a mapping {name, pairs, n_bands}. "
        "Computed after the baseline."
    ),
    "lags_sec": (
        "Lags in seconds; each lag adds one copy of the feature block, so the width multiplies "
        "by the number of lags. Must include 0 (the frame itself), with no negatives or "
        "repeats; each nonzero lag must be a whole number of epochs, at least one, at the "
        "dataset's hop."
    ),
    "lag_mode": (
        "What each nonzero lag contributes: the lagged frame minus the current frame, or the "
        "lagged frame's values themselves. Lag 0 always contributes the current frame."
    ),
    "lag_pad": (
        "How a frame with less history than the lag is filled. Lags are taken along the "
        "recording's stream, across trial boundaries. Only clip_to_first is implemented."
    ),
    "flatten_order": (
        "How each lag block's (channel, band) grid is laid out as columns, where the band axis is the "
        "bands followed by the contrasts. The lag blocks stay outermost either way, and column names "
        "stay channel.band."
    ),
    "keep_raw_bands": (
        "Keep each channel's bands in front of its band contrasts (true), or drop them and keep only "
        "the contrast columns (false, which needs at least one pair). The width is channels times "
        "(bands if kept, plus pairs) times lags."
    ),
}

CONTRAST_LAG_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "lag_mode": {
        "difference": "Each nonzero lag adds the lagged frame minus the current frame (columns named dlag).",
        "raw": "Each nonzero lag adds the lagged frame's values unchanged (columns named lag).",
    },
    "lag_pad": {
        "clip_to_first": "A frame with less history than the lag uses the first frame of its recording's stream.",
    },
    "flatten_order": {
        "channel_major": (
            "Within each lag block, every band and contrast of the first channel, then the next channel: "
            "the layout used before the order was a parameter."
        ),
        "band_major": "Within each lag block, every channel of the first band, then the next band, contrasts last.",
    },
}


@register(
    "assembly",
    "contrast_lag",
    defaults={
        "band_contrasts": "none",
        "lags_sec": [0],
        "lag_mode": "difference",
        "lag_pad": "clip_to_first",
        "flatten_order": "channel_major",
        "keep_raw_bands": True,
    },
    types={"band_contrasts": (str, list, dict), "keep_raw_bands": (bool,)},
    choices={"lag_mode": LAG_MODES, "lag_pad": LAG_PADS, "flatten_order": FLATTEN_ORDERS},
    canonical=_contrast_lag_canonical,
    causal=True,
    fold_safe=True,
    legacy={"flatten_order": "channel_major", "keep_raw_bands": True},
    docs=CONTRAST_LAG_DOCS,
    choice_docs=CONTRAST_LAG_CHOICE_DOCS,
)
class ContrastLagAssembly:
    """Within-channel band contrasts, then lagged copies or lagged differences.

    A lag of 0 means the frame itself, so `lags_sec: [0, 15]` is the current
    frame plus its difference against the frame fifteen seconds earlier.
    With lag_pad clip_to_first, a frame with less history than the lag uses
    the first frame of its recording, which is what the source pipeline does.
    A nonzero lag reaches back across trial boundaries, so the step carries
    state along a whole recording's stream.

    Each lag block is one flattened copy of the band axis (the bands, unless
    keep_raw_bands is false, then the contrasts), laid out by flatten_order;
    the blocks follow each other in the order of lags_sec.
    """

    id = "contrast_lag"
    causal = True
    fold_safe = True
    channel_kinds = ("electrode", "pair")

    def __init__(
        self,
        band_contrasts: str | list[list[int]] | dict[str, Any] = "none",
        lags_sec: Sequence[float] = (0,),
        lag_mode: str = "difference",
        lag_pad: str = "clip_to_first",
        flatten_order: str = "channel_major",
        keep_raw_bands: bool = True,
    ) -> None:
        self.band_contrasts = canonical_contrasts(band_contrasts)
        self.flatten_order = checked_flatten_order(flatten_order)
        self.keep_raw_bands = checked_keep_raw("keep_raw_bands", keep_raw_bands)
        if not self.keep_raw_bands and not self.band_contrasts["pairs"]:
            raise ValueError(
                "keep_raw_bands false keeps only the band contrasts, but band_contrasts lists no pair; "
                "give pairs or keep the raw bands"
            )
        self.lags_sec = tuple(float(lag) for lag in lags_sec)
        if lag_mode not in LAG_MODES:
            raise ValueError(f"unknown lag_mode '{lag_mode}'; supported modes are: {', '.join(LAG_MODES)}")
        if lag_pad not in LAG_PADS:
            raise ValueError(f"unknown lag_pad '{lag_pad}'; supported: {', '.join(LAG_PADS)}")
        if 0.0 not in self.lags_sec:
            raise ValueError(f"lags_sec must contain 0, the frame itself; got {list(self.lags_sec)}")
        if any(lag < 0 for lag in self.lags_sec):
            raise ValueError(f"lags_sec must not be negative; got {list(self.lags_sec)}")
        if len(set(self.lags_sec)) != len(self.lags_sec):
            raise ValueError(f"lags_sec lists a lag more than once; got {list(self.lags_sec)}")
        self.lag_mode = lag_mode
        self.lag_pad = lag_pad

    @property
    def state_scope(self) -> str:
        return "recording" if any(lag != 0.0 for lag in self.lags_sec) else "none"

    def problems(self, capabilities: Capabilities, n_bands: int | None) -> list[str]:
        """The band count and the lags, checked against the dataset before loading."""
        problems = []
        if n_bands is not None:
            try:
                self.contrast_pairs(n_bands)
            except CapabilityError as error:
                problems.append(str(error))
        if any(lag != 0.0 for lag in self.lags_sec):
            hop = capabilities.hop_sec
            if not hop:
                problems.append("lags other than 0 need the dataset to declare the spacing of its epochs (hop_sec)")
            else:
                lag_problems = [problem for lag in self.lags_sec if (problem := _lag_problem(lag, hop))]
                same = None if lag_problems else _same_rows_problem(self.lags_sec, hop)
                problems += lag_problems + ([same] if same else [])
        return problems

    def contrast_pairs(self, n_bands: int) -> tuple[tuple[int, int], ...]:
        return checked_pairs(self.band_contrasts, n_bands)

    def output_width(self, n_channels: int, n_bands: int) -> int:
        kept = n_bands if self.keep_raw_bands else 0
        return n_channels * (kept + len(self.contrast_pairs(n_bands))) * len(self.lags_sec)

    def assemble(self, features: FeatureSet, layout: StreamLayout) -> DesignMatrix:
        pairs = self.contrast_pairs(features.n_bands)
        values, contrast_names = contrasted_values(features, pairs, keep_raw=self.keep_raw_bands)
        band_names = (list(features.band_names) if self.keep_raw_bands else []) + contrast_names
        base, names = flattened(values, features.ch_names, band_names, self.flatten_order)

        columns: list[np.ndarray] = []
        column_names: list[str] = []
        needs_hop = any(lag != 0.0 for lag in self.lags_sec)
        hop = features.index.require_hop_sec() if needs_hop else 1.0
        for problem in [_lag_problem(lag, hop) for lag in self.lags_sec] + [_same_rows_problem(self.lags_sec, hop)]:
            if problem:
                raise CapabilityError(problem)
        for lag in self.lags_sec:
            if lag == 0.0:
                columns.append(base)
                column_names.extend(names)
                continue
            lagged = _lagged(base, layout, int(round(lag / hop)))
            if self.lag_mode == "difference":
                columns.append(lagged - base)
                column_names.extend(f"{name}|dlag{_label(lag)}s" for name in names)
            else:
                columns.append(lagged)
                column_names.extend(f"{name}|lag{_label(lag)}s" for name in names)
        return DesignMatrix(
            index=features.index,
            x=np.concatenate(columns, axis=1),
            column_names=tuple(column_names),
        )


def _lag_problem(lag: float, hop: float) -> str | None:
    """A nonzero lag that is not a whole number of epochs, by the rule every step uses, or is under one epoch."""
    if lag == 0.0:
        return None
    problem = _epochs_problem("lag", lag, hop)
    if problem:
        return problem
    if round(lag / hop) < 1:
        return f"lag {lag} s is shorter than one epoch at the dataset's hop of {hop} s"
    return None


def _same_rows_problem(lags: Sequence[float], hop: float) -> str | None:
    """Two lags that become the same number of epochs, whose columns would be identical under two names."""
    seen: dict[int, float] = {}
    for lag in lags:
        rows = int(round(lag / hop))
        if rows in seen:
            return (
                f"lags_sec {_label(seen[rows])} and {_label(lag)} s both become {rows} epoch(s) at the dataset's hop "
                f"of {hop} s, so their columns would be identical; give each lag a different number of epochs"
            )
        seen[rows] = lag
    return None


def _lagged(base: np.ndarray, layout: StreamLayout, lag_rows: int) -> np.ndarray:
    """Rows shifted back inside each recording's stream, clipped at its first row."""
    out = np.empty_like(base)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        positions = np.maximum(np.arange(len(rows)) - lag_rows, 0)
        out[rows] = base[rows[positions]]
    return out


def _label(lag: float) -> str:
    return str(int(lag)) if float(lag).is_integer() else str(lag)
