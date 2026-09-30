"""Signal helpers the dataset adapters share: resampling and channel names.

Resampling (design 10.1 "resample rate"). An adapter takes a target fs,
defaulting to the native rate of its files, and resamples each continuous
recording (or each pre-cut epoch, when that is all the files hold) with
scipy.signal.resample_poly, using the reduced ratio target/native as up/down
and resample_poly's default Kaiser window. The rates are read as the decimal
numbers they are written as (250.5 Hz is 501/2), so the ratio is exact; a
rate that is not finite, or not positive, is refused. A
ratio whose reduced up or down factor exceeds MAX_RESAMPLE_FACTOR is refused:
the polyphase filter grows with the factors, and a rate that needs more is
almost always a typo. The native rate and the ratio go into dataset_meta
under "resample" (resample_record), so a result says what was done to the
signal. Resampling works in float64; equal rates return the samples
unchanged, as float64.

Channel names. Older recordings use the 10-20 labels T3, T4, T5 and T6 for
the electrodes the 10-10 system calls T7, T8, P7 and P8. Montages are written
with the modern names, so adapters offer a dataset parameter channel_names:
modern (the default) renames those four labels, matched case-insensitively
and ignoring surrounding spaces, and leaves every other label as recorded;
as_recorded keeps the file's labels. A rename that would give two channels
the same name is refused rather than resolved.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
import scipy.signal

from eegbench.errors import CapabilityError

MAX_RESAMPLE_FACTOR = 1000
"""Largest reduced up or down factor resample_poly is asked to apply."""

CHANNEL_NAMINGS = ("modern", "as_recorded")
OLD_TO_MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
"""The 10-20 temporal labels and the 10-10 names of the same electrodes."""

CHANNEL_NAMES_DOC = (
    "How channel labels are reported: modern renames the old 10-20 labels T3, T4, T5 and T6 (any case) to "
    "T7, T8, P7 and P8 so montages written with modern names match; as_recorded keeps the labels as the files "
    "store them."
)
CHANNEL_NAMES_CHOICE_DOCS: dict[str, str] = {
    "modern": (
        "Renames T3, T4, T5 and T6 to T7, T8, P7 and P8, matched case-insensitively; every other label is "
        "kept as recorded."
    ),
    "as_recorded": "Keeps every channel label exactly as the files store it.",
}
"""Shared parameter docs, so every adapter describes channel_names the same way."""


def _rate(value: float) -> Fraction:
    if not math.isfinite(float(value)):
        # Fraction('inf') and Fraction('nan') raise a bare ValueError, which is a crash, not a refusal.
        raise CapabilityError(f"sampling rates must be finite, got {value} Hz")
    rate = Fraction(repr(float(value)))
    if rate <= 0:
        raise CapabilityError(f"sampling rates must be positive, got {value} Hz")
    return rate


def resample_ratio(native_fs: float, target_fs: float) -> tuple[int, int]:
    """(up, down): the reduced ratio target_fs / native_fs that resample_poly applies."""
    ratio = _rate(target_fs) / _rate(native_fs)
    up, down = ratio.numerator, ratio.denominator
    if up > MAX_RESAMPLE_FACTOR or down > MAX_RESAMPLE_FACTOR:
        raise CapabilityError(
            f"resampling from {float(native_fs)} Hz to {float(target_fs)} Hz needs the ratio {up}/{down}, and "
            f"the up and down factors are limited to {MAX_RESAMPLE_FACTOR}; choose a target fs that is a "
            f"simpler fraction of {float(native_fs)} Hz"
        )
    return up, down


def resample(x: np.ndarray, native_fs: float, target_fs: float, axis: int = -1) -> np.ndarray:
    """x resampled along axis from native_fs to target_fs, in float64."""
    up, down = resample_ratio(native_fs, target_fs)
    samples = np.asarray(x, dtype=np.float64)
    if up == down:
        return samples
    return scipy.signal.resample_poly(samples, up, down, axis=axis)


def resample_record(native_fs: float, target_fs: float) -> dict[str, Any]:
    """What an adapter stores in dataset_meta["resample"]: the native rate, the target rate and the ratio."""
    up, down = resample_ratio(native_fs, target_fs)
    return {"native_fs": float(native_fs), "fs": float(target_fs), "up": up, "down": down}


def checked_channel_naming(naming: str) -> str:
    """The channel_names parameter value, refused unless it is one of CHANNEL_NAMINGS."""
    if naming not in CHANNEL_NAMINGS:
        raise ValueError(
            f"unknown channel_names '{naming}'; supported values are: {', '.join(CHANNEL_NAMINGS)}"
        )
    return naming


def channel_names(names: Sequence[str], naming: str) -> tuple[str, ...]:
    """The recorded labels under the chosen naming (see the module docstring)."""
    checked_channel_naming(naming)
    recorded = tuple(str(name) for name in names)
    if naming == "as_recorded":
        return recorded
    renamed = tuple(OLD_TO_MODERN.get(name.strip().upper(), name) for name in recorded)
    seen: dict[str, tuple[str, bool]] = {}
    for before, after in zip(recorded, renamed):
        key = after.strip().upper()
        if key in seen and (before != after or seen[key][1]):
            raise CapabilityError(
                f"channel_names modern renames the recorded channels {seen[key][0]!r} and {before!r} to the "
                f"same name {after!r}; use channel_names: as_recorded to keep the labels as the files store them"
            )
        seen.setdefault(key, (before, before != after))
    return renamed
