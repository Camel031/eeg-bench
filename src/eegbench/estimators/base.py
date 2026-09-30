"""The estimator families: predictors, scorers, and regressors.

A predictor fits on labelled rows and predicts labels. A scorer builds a
comparison from (optionally) training subjects, turns a set of enrolment inputs
into a template, and scores probes against templates. Forcing one interface
onto both produces something neither side wants to use; what they share is the
fold record the task writes.

A regressor (family regressor: ridge, random_forest_regressor) has the
predictor's interface, fit(x, y, meta, seed) and predict, but y is the
continuous target and predict returns one float per row; it declares no
classes and gives no decision_scores. Only the regression task accepts it.

Every estimator declares what the runner acts on without anyone having to
remember it:

- family: which task family it can serve, checked during negotiation.
- input_kind: design (the flat matrix), features (epoch, channel, band), or
  waveform (epoch, channel, sample), which the runner reads lazily.
- is_stochastic: whether the model seed moves the result, which decides
  whether a seed sweep is needed at all. Under seeds.policy daily or paper, a
  spec that lists no model seeds gets one seed for a deterministic estimator.
- seed_budget (optional, stochastic estimators): a mapping from daily or paper
  to how many model seeds that policy gives this estimator, instead of the
  defaults 5 and 20. A malformed one is refused when such a policy reads it.
- needs_inner_split: whether the fit needs a validation split. The protocol
  provides it, subject to the same shortcut check as the outer split, and a
  protocol that cannot provide one is refused before loading. The run warns
  when an estimator declares the need and never asks for the split.
- provides_scores (predictors): whether the fitted model's decision_scores
  returns class probabilities. A scored unit that votes by probability is
  refused before loading for an estimator that does not declare it.
- needs_training_subjects (scorers, optional): whether the fit learns from
  training subjects, so a gallery protocol without any is refused before
  loading.
- class_weight_support (predictors, optional): which of the task's class
  weights the fit can honour, one of CLASS_WEIGHT_SUPPORT. The classification
  task refuses any other before loading; an estimator that does not declare it
  is treated as "any", and its fit decides what to do with the weight.
- problems(capabilities, width, n_classes) (optional): parameter checks that
  need the planned design width or class count, run before loading.
- execution_problems(execution) (optional): checks against the resolved
  execution section (device, n_jobs, num_workers), run before loading; the
  torch estimators refuse a device this machine does not have there.

A fitted predictor that gives scores returns a (rows, classes) array whose
columns follow its `classes` attribute; the task aligns the columns to the
label space and refuses any other shape.

A fitted scorer may also offer score_pairs(templates, probes) (optional),
one score per row, templates[i] against probes[i], equal to the matching
entries of score up to rounding. The verification task scores sampled pairs
with it; a scorer without it is scored pair by pair through score.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from eegbench.record import FoldMeta

CLASS_WEIGHT_SUPPORT = ("any", "no_subsample", "uniform_only")
"""What a predictor does with the task's class_weight.

any takes every value the task offers; no_subsample takes null, balanced and
a mapping, but not balanced_subsample, which reweights a random forest's
bootstrap samples; uniform_only takes only null or a mapping that weights
every class the same.
"""


@runtime_checkable
class Fitted(Protocol):
    classes: np.ndarray | None

    def predict(self, x: np.ndarray) -> np.ndarray: ...

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None: ...

    def effective_params(self) -> dict[str, Any]: ...


@runtime_checkable
class Estimator(Protocol):
    """Produces a fitted predictor from one fold's training data."""

    id: str
    family: str
    input_kind: str
    provides_scores: bool
    is_stochastic: bool
    needs_inner_split: bool

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> Fitted: ...


@runtime_checkable
class FittedScorer(Protocol):
    def enrol(self, x: np.ndarray) -> np.ndarray: ...

    def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray: ...

    def effective_params(self) -> dict[str, Any]: ...


@runtime_checkable
class Scorer(Protocol):
    """Produces a fitted comparison; the training rows may be empty."""

    id: str
    family: str
    input_kind: str
    is_stochastic: bool
    needs_inner_split: bool

    def fit(self, x: np.ndarray, subject_ids: np.ndarray, meta: FoldMeta, seed: int) -> FittedScorer: ...
