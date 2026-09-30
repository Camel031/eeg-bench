"""Band contrasts as a representation step of their own.

contrast_lag computes band contrasts inside the assembly, after the baseline.
For a running-mean baseline that is the same number as contrasting first, but
not bit for bit: subtracting the running mean and then contrasting rounds
differently from contrasting and then subtracting, and once the design matrix
is rounded to float32 (as the random forest does) a few cells differ. A split
threshold that lands on one of them moves a tree. The reference pipeline
contrasts first, so this step appends the contrasts to the band axis wherever
representation.order places it, and the assembly then only lags.

bandrel is the other within-channel transform the old code used: it
subtracts each channel's mean over the bands from its bands, per epoch.
"""
from __future__ import annotations

from typing import Any

from eegbench.capabilities import Capabilities
from eegbench.epochs import FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.representation.assembly import (
    canonical_contrasts,
    checked_keep_raw,
    checked_pairs,
    contrasted_values,
)
from eegbench.stream import StreamLayout


@register("contrasts", "none", causal=True, fold_safe=True)
class NoContrasts:
    """No contrast step; contrasts, if any, are computed in the assembly."""

    id = "none"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def problems(self, capabilities: Capabilities, n_bands: int | None) -> list[str]:
        return []

    def n_bands_out(self, n_bands: int) -> int:
        return n_bands

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return features


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    return {**params, "band_contrasts": canonical_contrasts(params["band_contrasts"])}


BAND_CONTRASTS_DOCS: dict[str, str] = {
    "band_contrasts": (
        "Pairs of 0-based band indices whose per-channel difference (band a minus band b) is "
        "appended to the band axis. Give adjacent_4 or all_10 (alias all_pairs), both for 5 "
        "bands, a list of [a, b] pairs, or {name, pairs, n_bands}. Pairs must fit the band "
        "count; an empty set is refused."
    ),
    "keep_raw": (
        "Keep the original bands in front of the appended contrasts (true), or replace the band axis "
        "by the contrasts alone (false). Either way the step needs at least one pair."
    ),
}


@register(
    "contrasts",
    "band_contrasts",
    defaults={"band_contrasts": "adjacent_4", "keep_raw": True},
    types={"band_contrasts": (str, list, dict), "keep_raw": (bool,)},
    canonical=_canonical,
    causal=True,
    fold_safe=True,
    legacy={"keep_raw": True},
    docs=BAND_CONTRASTS_DOCS,
)
class BandContrasts:
    """Append within-channel band differences to the band axis."""

    id = "band_contrasts"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def __init__(
        self, band_contrasts: str | list[list[int]] | dict[str, Any] = "adjacent_4", keep_raw: bool = True
    ) -> None:
        self.band_contrasts = canonical_contrasts(band_contrasts)
        if not self.band_contrasts["pairs"]:
            raise ValueError("the band_contrasts step lists no pair; use contrasts: none instead")
        self.keep_raw = checked_keep_raw("keep_raw", keep_raw)

    def problems(self, capabilities: Capabilities, n_bands: int | None) -> list[str]:
        if n_bands is None:
            return []
        try:
            checked_pairs(self.band_contrasts, n_bands)
        except CapabilityError as error:
            return [str(error)]
        return []

    def n_bands_out(self, n_bands: int) -> int:
        kept = n_bands if self.keep_raw else 0
        return kept + len(checked_pairs(self.band_contrasts, n_bands))

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        pairs = checked_pairs(self.band_contrasts, features.n_bands)
        values, names = contrasted_values(features, pairs, keep_raw=self.keep_raw)
        kept = tuple(features.band_names) if self.keep_raw else ()
        return features.with_values(values, band_names=kept + tuple(names))


def _single_band_problem(n_bands: int) -> str | None:
    if n_bands < 2:
        return (
            f"bandrel needs at least 2 bands, but the features have {n_bands}; with one band every value "
            "is 0 after subtracting the mean over bands"
        )
    return None


@register("contrasts", "bandrel", causal=True, fold_safe=True)
class Bandrel:
    """Subtract each channel's mean over its bands from every band of that channel.

    This is the old bandrel.py, x'[ch, band] = x[ch, band] - mean over bands
    of x[ch, :], computed per epoch with the same numpy expression as its line
    36 (the tests check it bit for bit on five bands). It removes an offset a
    channel shares across all its bands at no latency and with no state, and
    discards each channel's overall level. It replaces the bands rather than
    appending to them; the band names become '<band>-bandmean'. Band
    differences taken after it equal those of the raw bands up to rounding.
    """

    id = "bandrel"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def problems(self, capabilities: Capabilities, n_bands: int | None) -> list[str]:
        problem = None if n_bands is None else _single_band_problem(n_bands)
        return [problem] if problem else []

    def n_bands_out(self, n_bands: int) -> int:
        return n_bands

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        problem = _single_band_problem(features.n_bands)
        if problem:
            raise CapabilityError(problem)
        values = features.x - features.x.mean(axis=2, keepdims=True)
        return features.with_values(values, band_names=tuple(f"{band}-bandmean" for band in features.band_names))
