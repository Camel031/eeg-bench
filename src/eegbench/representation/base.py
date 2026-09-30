"""What every representation step has to declare.

Two flags, kept apart on purpose. `causal` says whether the step could run on
a live stream; that is a deployment question. `fold_safe` says whether
estimating the step outside a fold leaks test data into training; that is an
evaluation question. Whole-session z-scoring is fold safe and not causal. A
scaler fitted across subjects is causal and not fold safe.

Anything that is not fold safe does not live here at all: it lives in the
preprocessing section, fitted inside each fold on that fold's training rows.

A step also declares `state_scope`: how far along the stream its output
depends on earlier rows. "none" means each epoch on its own, "trial" means
state that restarts at every trial, "recording" means state carried across a
whole recording. Under a protocol that puts trials of one recording on both
sides of a fold, a step that carries state across trials lets a test trial
that streams first shape a later training trial's features, and the run is
refused. A step that does not declare its scope is treated as "recording".
A step with state whose output does not depend on the order its recording's
epochs stream in (a statistic of the whole recording or of named trials, such
as whole_session_z) may declare `order_independent = True`, so the plan does
not warn about it on a dataset of pre-cut epochs, whose stream order is not
time.

Any step may also declare plan_problems(context) -> list[str], called by the
plan before loading with a PlanContext: what the step can know about its
input from the dataset and the steps before it. Its problems are refused
together with every other plan problem.

A FeatureSet's channel axis holds electrodes or electrode pairs (its
channel_kind). A features step that puts pairs there declares channel_kind =
"pair", n_channels_out(n) and channel_names_out(names), so the plan can count
and name its output channels. Every contrasts, baseline, smoother and
assembly step, and a features-input estimator, declares channel_kinds, the
kinds it accepts; one that does not accepts electrodes only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from eegbench.capabilities import Capabilities
from eegbench.epochs import DesignMatrix, EpochSet, FeatureSet
from eegbench.stream import StreamLayout


@dataclass(frozen=True)
class PlanContext:
    """What a representation step can know about its input before loading, for plan_problems.

    channels: the channel names entering the step, in order, or None when that
    cannot be known before loading. For the montage and the features these are
    the upper-cased electrodes the montage will keep; for every step after the
    features they are the features' output channels, which differ from the
    electrodes when the features put electrode pairs on the channel axis.
    n_bands: the band count entering the step (None for the montage and the
    features, and when unknown); a contrasts step placed before a smoother or
    baseline in representation.order changes the count they receive.
    features_id: the resolved features id. reads_waveform: False when the
    features are shipped precomputed features rather than computed from the
    waveform. channel_kind: what channels names, electrode or pair (electrode
    for the montage and the features, which read electrodes).
    """

    capabilities: Capabilities
    channels: tuple[str, ...] | None
    n_bands: int | None
    features_id: str
    reads_waveform: bool
    channel_kind: str = "electrode"


@runtime_checkable
class FeatureExtractor(Protocol):
    """Waveform epochs to feature epochs."""

    id: str
    causal: bool
    fold_safe: bool
    state_scope: str

    def extract(self, epochs: EpochSet) -> FeatureSet: ...


@runtime_checkable
class FeatureTransform(Protocol):
    """Feature epochs to feature epochs, along a declared stream."""

    id: str
    causal: bool
    fold_safe: bool
    state_scope: str

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet: ...


@runtime_checkable
class Assembler(Protocol):
    """Feature epochs to a flat design matrix with named columns."""

    id: str
    causal: bool
    fold_safe: bool
    state_scope: str

    def assemble(self, features: FeatureSet, layout: StreamLayout) -> DesignMatrix: ...
