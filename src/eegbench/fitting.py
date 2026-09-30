"""Fitting a representation step inside each fold, on a pool of rows the fold allows.

A contrasts, smoother or baseline step may declare fold_fitted. The runner
then fits it once per fold, before the fold's estimator, on the rows of the
pool its fit_scope names, and applies the fitted step to the recordings the
fold touches (those holding a training or a test row):

- training_rows: the rows the task trains on (task.training_rows of the
  fold's training rows, after coverage), or the fold's training rows when
  the task does not say.
- training_recordings: every row of each recording that holds a training row
  and no test row, trials the protocol excludes (a calibration trial)
  included. This is the default: it keeps the fit inside the fold's training
  data, as the design asks of any step that is not fold safe.
- other_subjects: every row of each subject without a test row, taken from
  the loaded selection (not from the protocol's subjects). The source scripts
  fitted this way; it is not inside the fold's training data, so a run using
  it is not fold safe (derived.fold_safe false).

The pool's labels are set to 0, and its regression target removed, before
the step sees them. A step's fit reads
the pool through a RepresentationFit and returns an object with
apply(features, layout), fitted_values() (a small JSON mapping written to the
fold record) and fitted_arrays() (arrays summarised there by fitted_digest).
Folds with the same pool share one fit, so a fit must depend on the pool
alone; a step that also reads the fold's sides (which recordings train)
declares reads_sides, and folds share its fit only when their training
recordings agree too.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from eegbench.epochs import EpochIndex, FeatureSet
from eegbench.errors import CapabilityError, ShortcutBlocked
from eegbench.stream import StreamLayout

FIT_SCOPES = ("training_rows", "training_recordings", "other_subjects")
TRAINING_SCOPES = ("training_rows", "training_recordings")
"""The scopes that stay inside a fold's training data; only they leave a run fold safe."""
DIGEST_LENGTH = 24

FIT_SCOPE_DOC = (
    "Which rows each fold fits the step on. training_recordings, the default, stays inside the fold's "
    "training data. other_subjects reproduces the source scripts, which fitted on the other subjects, and "
    "makes the run not fold safe (derived.fold_safe false)."
)
FIT_SCOPE_CHOICE_DOCS: dict[Any, str] = {
    "training_rows": "The rows the task trains on in the fold, after coverage; excluded trials are left out.",
    "training_recordings": (
        "Every row of each recording holding a training row and no test row, excluded trials included."
    ),
    "other_subjects": (
        "Every recording of each loaded subject without a test row in the fold; not inside the fold's "
        "training data."
    ),
}


def recordings_of(index: EpochIndex, rows: np.ndarray) -> tuple[tuple[int, int], ...]:
    """The sorted (subject, session) pairs the given rows belong to."""
    rows = np.asarray(rows, dtype=np.int64)
    pairs = np.unique(np.stack([index.subject_id[rows], index.session_id[rows]], axis=1), axis=0)
    return tuple((int(s), int(e)) for s, e in pairs)


def recording_label(recording: tuple[int, int]) -> str:
    """The label a record uses for a recording, as in stream_orders."""
    return f"s{recording[0]:02d}_e{recording[1]}"


def _rows_of_recordings(index: EpochIndex, keys: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isin(index.recording_key(), keys))


def touched_rows(index: EpochIndex, fold: Any) -> np.ndarray:
    """Every row of each recording that holds a training or a test row of the fold, sorted."""
    rows = np.concatenate([np.asarray(fold.train, dtype=np.int64), np.asarray(fold.test, dtype=np.int64)])
    return _rows_of_recordings(index, np.unique(index.recording_key()[rows]))


def training_recordings(index: EpochIndex, fold: Any) -> tuple[tuple[int, int], ...]:
    """The recordings holding a training row of the fold."""
    return recordings_of(index, np.asarray(fold.train, dtype=np.int64))


def pool_rows(scope: str, index: EpochIndex, fold: Any, task: Any = None, *, skeleton: bool = False) -> np.ndarray:
    """The sorted rows a fold may fit a step on under scope; see the module docstring.

    On the plan's skeleton (one row per trial) training_rows takes the fold's
    training rows as they are, because a coverage rule counts epochs the
    skeleton does not have. A pool that holds a test row, or, beyond
    training_rows, a recording with a test row or a test subject, is a bug
    and is blocked.
    """
    if scope not in FIT_SCOPES:
        raise CapabilityError(f"unknown fit_scope '{scope}'; the scopes are: {', '.join(FIT_SCOPES)}")
    train = np.asarray(fold.train, dtype=np.int64)
    test = np.asarray(fold.test, dtype=np.int64)
    keys = index.recording_key()
    if scope == "training_rows":
        chosen = getattr(task, "training_rows", None)
        rows = np.asarray(chosen(index, train) if callable(chosen) and not skeleton else train, dtype=np.int64)
        rows = np.unique(rows)
    elif scope == "training_recordings":
        rows = _rows_of_recordings(index, np.setdiff1d(np.unique(keys[train]), np.unique(keys[test])))
    else:
        rows = np.flatnonzero(~np.isin(index.subject_id, np.unique(index.subject_id[test])))
    if len(np.intersect1d(rows, test)):
        raise ShortcutBlocked(
            f"fold {fold.fold_id}: the {scope} pool holds a test row, so fitting on it would read test data"
        )
    if scope != "training_rows" and len(rows) and np.isin(keys[rows], keys[test]).any():
        raise ShortcutBlocked(f"fold {fold.fold_id}: the {scope} pool holds a recording with a test row")
    if scope == "other_subjects" and np.isin(index.subject_id[rows], index.subject_id[test]).any():
        raise ShortcutBlocked(f"fold {fold.fold_id}: the other_subjects pool holds a test subject")
    return rows


def empty_pool_message(fold_id: str, scope: str) -> str:
    """Why a fold cannot be fitted under scope: its pool is empty."""
    hint = {
        "training_rows": "the fold has no training row",
        "training_recordings": (
            "every recording with a training row also holds a test row, as under a protocol that splits "
            "recordings; use fit_scope training_rows"
        ),
        "other_subjects": "every loaded subject has a test row in the fold",
    }[scope]
    return f"fold {fold_id} has an empty {scope} pool to fit the fold-fitted step on: {hint}"


@dataclass(frozen=True)
class PoolData:
    """The rows a step is fitted on: their features (labels 0, no target), their stream, their recordings."""

    scope: str
    rows: np.ndarray
    features: FeatureSet
    layout: StreamLayout
    recordings: tuple[tuple[int, int], ...]


class RepresentationFit:
    """What a fold-fitted step may read while it is fitted for one fold.

    fold_id names the fold (for messages; a fit is shared by folds with the
    same pool). training_recordings are the recordings holding a training row,
    test_subjects the subjects holding a test row, and seed the control seed
    the representation runs under (None without one). pool(scope) gives the
    PoolData of a scope, built on first use; the features are those entering
    the step, over every loaded row. When scopes is given (the runner gives
    the step's declared fit scopes), reading any other pool is refused, so a
    fit shared by folds with the same declared pools cannot depend on another.
    """

    def __init__(
        self, fold: Any, features: FeatureSet, layout: StreamLayout, *, task: Any = None, seed: int | None = None,
        scopes: Sequence[str] | None = None,
    ) -> None:
        self.fold = fold
        self.fold_id = str(fold.fold_id)
        self.seed = seed
        self._scopes = None if scopes is None else tuple(scopes)
        self._features = features
        self._layout = layout
        self._task = task
        index = features.index
        self.training_recordings = training_recordings(index, fold)
        self.test_subjects = tuple(int(s) for s in np.unique(index.subject_id[np.asarray(fold.test, dtype=np.int64)]))
        self._rows: dict[str, np.ndarray] = {}
        self._pools: dict[str, PoolData] = {}
        self.used: list[str] = []
        """The scopes the step read, in the order it first read them."""

    def pool_rows(self, scope: str) -> np.ndarray:
        if scope not in self._rows:
            self._rows[scope] = pool_rows(scope, self._features.index, self.fold, self._task)
        return self._rows[scope]

    def pool(self, scope: str) -> PoolData:
        if self._scopes is not None and scope not in self._scopes:
            declared = ", ".join(self._scopes) or "none"
            raise CapabilityError(
                f"fold {self.fold_id}: the step read the {scope} pool, but its declared fit scope(s) are {declared}; "
                "a fold-fitted step reads only the pools its fit_scope (or fit_scopes) names"
            )
        if scope not in self._pools:
            rows = self.pool_rows(scope)
            if len(rows) == 0:
                raise CapabilityError(empty_pool_message(self.fold_id, scope))
            layout = self._layout.restrict(rows)
            # Every EpochIndex built is validated again, so when the layout streams the features' own index
            # the pool reuses the index the restricted layout already selected rather than selecting it anew.
            selected = layout.index if self._layout.index is self._features.index else self._features.index.select(rows)
            index = replace(selected, label=np.zeros(len(rows), dtype=np.int64), target=None, target_name=None)
            self._pools[scope] = PoolData(
                scope=scope, rows=rows, features=replace(self._features, index=index, x=self._features.x[rows]),
                layout=layout, recordings=recordings_of(self._features.index, rows),
            )
        if scope not in self.used:
            self.used.append(scope)
        return self._pools[scope]


def fit_scopes_of(step: Any) -> tuple[str, ...]:
    """The scopes a fold-fitted step reads: its fit_scopes, or its one fit_scope."""
    declared = getattr(step, "fit_scopes", None)
    if declared is not None:
        return tuple(declared)
    scope = getattr(step, "fit_scope", None)
    return (str(scope),) if scope is not None else ()


def fit_key(step: Any, fit: RepresentationFit) -> tuple[Any, ...]:
    """What a fit depends on: the rows of each pool the step reads, and the sides when it reads them."""
    pools = tuple(
        (scope, hashlib.sha256(np.ascontiguousarray(fit.pool_rows(scope), dtype="<i8").tobytes()).hexdigest())
        for scope in fit_scopes_of(step)
    )
    sides = fit.training_recordings if getattr(step, "reads_sides", False) else None
    return (pools, sides)


def fitted_digest(arrays: Mapping[str, Any]) -> str:
    """sha256, first 24 hex characters, of the arrays in name order: each name, shape and float64 LE bytes."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        values = np.ascontiguousarray(np.asarray(arrays[name], dtype="<f8"))
        digest.update(str(name).encode("utf-8"))
        digest.update(repr(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()[:DIGEST_LENGTH]
