"""Folds, split results, and what a protocol has to be able to say about itself.

A protocol declares what the rest of the system reasons from:

- grouping_level: the finest label level whose groups it guarantees never
  straddle train and test. A cross-session protocol holds out whole sessions,
  so session, trial and epoch groups are cut, and subject groups are not.
- test_group_level: the level one fold's test side is made of, when it is
  always exactly one group of that level (a cross-session protocol tests one
  session per fold). A session-level label on such a protocol tests a single
  class in every fold, which is refused before loading.
- task_family: the task family its folds are for, predictor or scorer.
- check_capabilities: what it needs from the dataset, asked before loading.
- training_trial_ids: the trial ids that end up on the training side, when the
  capabilities alone say so; the task uses it to refuse a training side with a
  single class before loading.
- inner_split and inner_split_problems: how it carves a validation split out
  of one fold's training rows, disjoint at the same grouping, for estimators
  that need one, and what stops it from doing so on a dataset. The estimator
  only declares the need; the protocol is responsible for the split. Each
  built-in protocol that makes one names its rule in its inner_split
  parameter, so the rule is part of the fingerprint.

split returns the folds together with notes about anything it skipped, so a
fold that silently disappears is no longer possible.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import SpecError
from eegbench.values import whole_numbers

LEVEL_RANK = {
    LabelLevel.SUBJECT: 0,
    LabelLevel.SESSION: 1,
    LabelLevel.TRIAL: 2,
    LabelLevel.EPOCH: 3,
}


def level_is_cut(label_level: LabelLevel, grouping_level: LabelLevel) -> bool:
    """True when a protocol grouped at grouping_level keeps label groups on one side."""
    return LEVEL_RANK[label_level] >= LEVEL_RANK[grouping_level]


@dataclass(frozen=True)
class Fold:
    """Row indices for one fit, plus whatever the protocol wants recorded."""

    fold_id: str
    train: np.ndarray
    test: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "train", np.asarray(self.train, dtype=np.int64))
        object.__setattr__(self, "test", np.asarray(self.test, dtype=np.int64))
        overlap = np.intersect1d(self.train, self.test)
        if len(overlap):
            raise ValueError(
                f"fold {self.fold_id} puts {len(overlap)} row(s) in both train and test"
            )


@dataclass(frozen=True)
class SplitResult:
    """The folds a protocol produced and notes about anything it left out."""

    folds: tuple[Fold, ...]
    notes: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[Fold]:
        return iter(self.folds)

    def __len__(self) -> int:
        return len(self.folds)

    def __getitem__(self, position: int) -> Fold:
        return self.folds[position]


@runtime_checkable
class SplitProtocol(Protocol):
    """A splitter plus the declarations the plan checks before running."""

    id: str
    task_family: str
    supports_inner_split: bool
    test_group_level: LabelLevel | None

    def grouping_level(self) -> LabelLevel: ...

    def check_capabilities(self, capabilities: Capabilities) -> list[str]: ...

    def training_trial_ids(self, capabilities: Capabilities) -> list[int] | None: ...

    def split(self, index: EpochIndex) -> SplitResult: ...

    def inner_split(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def inner_split_problems(self, capabilities: Capabilities) -> list[str]: ...


def canonical_ids(params: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """Subject, session and trial lists as sorted whole numbers, each once: protocols use them as sets."""
    out = dict(params)
    for key in keys:
        if out.get(key) is None:
            continue
        ids = whole_numbers(f"protocol.{key}", out[key])
        repeated = sorted({value for value in ids if ids.count(value) > 1})
        if repeated:
            raise SpecError(f"protocol.{key} lists {repeated} more than once")
        out[key] = sorted(ids)
    return out


def eligible_rows(index: EpochIndex, exclude_trials: tuple[int, ...]) -> np.ndarray:
    eligible = np.ones(index.n_epochs, dtype=bool)
    if exclude_trials:
        eligible &= ~np.isin(index.trial_id, exclude_trials)
    return eligible


def missing_subjects(requested: tuple[int, ...] | None, capabilities: Capabilities) -> list[str]:
    if not requested:
        return []
    available = set(capabilities.sessions_per_subject)
    unknown = sorted(set(requested) - available)
    if unknown:
        return [
            f"protocol subjects {unknown} are not in the dataset selection; available "
            f"subjects are {sorted(available)}"
        ]
    return []


def unknown_trials(label: str, trials: Sequence[int], capabilities: Capabilities) -> list[str]:
    """A trial list naming trials the dataset selection does not have, which would otherwise do nothing."""
    if not trials or not capabilities.trial_ids:
        return []
    unknown = sorted(set(trials) - set(capabilities.trial_ids))
    if unknown:
        return [
            f"{label} names trial(s) {unknown} that the dataset selection does not have; "
            f"its trials are {list(capabilities.trial_ids)}"
        ]
    return []


def exclusion_problems(label: str, trials: Sequence[int], capabilities: Capabilities) -> list[str]:
    """Unknown trials, and an exclusion that leaves no trial at all."""
    problems = unknown_trials(label, trials, capabilities)
    if trials and capabilities.trial_ids and set(capabilities.trial_ids) <= set(trials):
        problems.append(f"{label} {sorted(set(trials))} removes every trial the dataset selection has")
    return problems


def remaining_trials(capabilities: Capabilities, removed: Sequence[int]) -> list[int] | None:
    """The selection's trial ids minus the removed ones, or None when the dataset does not declare them."""
    if not capabilities.trial_ids:
        return None
    gone = set(removed)
    return [trial for trial in capabilities.trial_ids if trial not in gone]


def checked_minimum(value: Any) -> int:
    """min_epochs_per_cell as a whole number of at least 0."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"min_epochs_per_cell must be a whole number, got {value!r}")
    if value < 0:
        raise ValueError(f"min_epochs_per_cell must be at least 0 (0 sets no minimum), got {value}")
    return int(value)


def short_cell_problems(
    protocol_id: str,
    minimum: int,
    capabilities: Capabilities,
    exclude_trials: Sequence[int],
    cells: Sequence[tuple[int, int]],
) -> list[str]:
    """A min_epochs_per_cell no (subject, session) cell can reach, judged from the declared epochs per trial.

    No cell holds more eligible epochs than the trials left after exclude_trials
    times the longest trial, so when that falls short every cell is short, and
    skipping the short subjects would leave none: the plan refuses whatever the
    protocol's short-subject policy. A minimum between that bound and the one
    the shortest trial gives cannot be decided here and is checked by split on
    the loaded index. cells names the (subject, session) cells the protocol uses.
    """
    if minimum <= 0 or capabilities.max_epochs_per_trial is None:
        return []
    trials = remaining_trials(capabilities, exclude_trials)
    if not trials:
        return []
    most = capabilities.max_epochs_per_trial * len(trials)
    if most >= minimum:
        return []
    named = ", ".join(f"subject {s} session {e}" for s, e in cells[:4]) or "every cell"
    if len(cells) > 4:
        named += f" and {len(cells) - 4} more"
    return [
        f"{protocol_id} min_epochs_per_cell is {minimum}, but a (subject, session) cell holds at most {most} "
        f"eligible epochs ({len(trials)} trial(s) after exclude_trials, at most {capabilities.max_epochs_per_trial} "
        f"epochs each), so every cell is short ({named}); lower min_epochs_per_cell or exclude fewer trials"
    ]


_PLANNING_SKELETON: ContextVar[bool] = ContextVar("planning_skeleton", default=False)


@contextmanager
def planning_skeleton() -> Iterator[None]:
    """Mark the code inside as working on the plan's skeleton, the index of one row per trial.

    The runner enters it around splitting and laying out the skeleton before
    loading. Its rows stand for trials, not epochs, so a count of epochs cannot
    be taken from it; the plan checks such counts against the declared epochs
    per trial instead (short_cell_problems).
    """
    token = _PLANNING_SKELETON.set(True)
    try:
        yield
    finally:
        _PLANNING_SKELETON.reset(token)


def in_planning_skeleton() -> bool:
    """True inside planning_skeleton(): the index being split or laid out is the plan's skeleton."""
    return _PLANNING_SKELETON.get()


def short_cells(
    index: EpochIndex, counted: np.ndarray, in_scope: np.ndarray, minimum: int
) -> dict[int, list[tuple[int, int]]]:
    """Per subject, the (session, eligible epochs) of every cell holding fewer than minimum eligible epochs.

    A cell is a (subject, session) with a row in in_scope, which must depend on
    the subject and session alone, and counted marks the rows that count toward
    it. Nothing is checked when minimum is 0 or inside planning_skeleton().
    """
    if minimum <= 0 or in_planning_skeleton():
        return {}
    keys = np.stack([index.subject_id[in_scope], index.session_id[in_scope]], axis=1)
    cells, cell_of = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(cell_of.reshape(-1), weights=counted[in_scope].astype(np.float64), minlength=len(cells))
    short: dict[int, list[tuple[int, int]]] = {}
    for (subject, session), n in zip(cells, counts):
        if n < minimum:
            short.setdefault(int(subject), []).append((int(session), int(n)))
    return short


def short_cells_message(protocol_id: str, minimum: int, short: dict[int, list[tuple[int, int]]]) -> str:
    """The refusal naming the cells below min_epochs_per_cell."""
    cells = [f"subject {s} session {e} has {n}" for s in sorted(short) for e, n in short[s]]
    named = "; ".join(cells[:4]) + (f"; and {len(cells) - 4} more cell(s)" if len(cells) > 4 else "")
    return (
        f"{protocol_id} min_epochs_per_cell is {minimum}, and {len(cells)} (subject, session) cell(s) hold fewer "
        f"eligible epochs: {named}"
    )


def short_cell_notes(minimum: int, short: dict[int, list[tuple[int, int]]]) -> list[str]:
    """One note per subject left out for a cell below min_epochs_per_cell."""
    return [
        f"subject {s} was skipped: "
        + "; ".join(f"session {e} has {n} eligible epoch(s)" for e, n in short[s])
        + f", fewer than min_epochs_per_cell {minimum}"
        for s in sorted(short)
    ]
