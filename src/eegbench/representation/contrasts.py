"""Band contrasts as a representation step of their own.

contrast_lag computes band contrasts inside the assembly, after the baseline.
For a running-mean baseline that is the same number as contrasting first, but
not bit for bit: subtracting the running mean and then contrasting rounds
differently from contrasting and then subtracting, and once the design matrix
is rounded to float32 (as the random forest does) a few cells differ. A split
threshold that lands on one of them moves a tree. The reference pipeline
contrasts first, so this step appends the contrasts to the band axis wherever
representation.order places it, and the assembly then only lags.
"""
from __future__ import annotations

from typing import Any

from eegbench.capabilities import Capabilities
from eegbench.epochs import FeatureSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.representation.assembly import canonical_contrasts, checked_pairs, contrasted_values
from eegbench.stream import StreamLayout


@register("contrasts", "none", causal=True, fold_safe=True)
class NoContrasts:
    """No contrast step; contrasts, if any, are computed in the assembly."""

    id = "none"
    causal = True
    fold_safe = True
    state_scope = "none"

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
}


@register(
    "contrasts",
    "band_contrasts",
    defaults={"band_contrasts": "adjacent_4"},
    types={"band_contrasts": (str, list, dict)},
    canonical=_canonical,
    causal=True,
    fold_safe=True,
    docs=BAND_CONTRASTS_DOCS,
)
class BandContrasts:
    """Append within-channel band differences to the band axis."""

    id = "band_contrasts"
    causal = True
    fold_safe = True
    state_scope = "none"

    def __init__(self, band_contrasts: str | list[list[int]] | dict[str, Any] = "adjacent_4") -> None:
        self.band_contrasts = canonical_contrasts(band_contrasts)
        if not self.band_contrasts["pairs"]:
            raise ValueError("the band_contrasts step lists no pair; use contrasts: none instead")

    def problems(self, capabilities: Capabilities, n_bands: int | None) -> list[str]:
        if n_bands is None:
            return []
        try:
            checked_pairs(self.band_contrasts, n_bands)
        except CapabilityError as error:
            return [str(error)]
        return []

    def n_bands_out(self, n_bands: int) -> int:
        return n_bands + len(checked_pairs(self.band_contrasts, n_bands))

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        pairs = checked_pairs(self.band_contrasts, features.n_bands)
        values, names = contrasted_values(features, pairs)
        return features.with_values(values, band_names=tuple(features.band_names) + tuple(names))
