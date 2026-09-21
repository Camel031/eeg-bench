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
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from eegbench.epochs import DesignMatrix, EpochSet, FeatureSet
from eegbench.stream import StreamLayout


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
