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
  only declares the need; the protocol is responsible for the split.

split returns the folds together with notes about anything it skipped, so a
fold that silently disappears is no longer possible.
"""
from __future__ import annotations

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
