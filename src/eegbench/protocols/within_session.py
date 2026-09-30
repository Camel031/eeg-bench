"""Train and test inside one recording, split by trial.

The source pipeline's causal_trials.py trains on trials 1 to 9 and tests on
10 to 15 of the same session. That is the split where trial-level labels leak
most easily into position, which is exactly why it has to exist here with its
grouping declared: the protocol cuts trial groups, not session groups, so a
session-level label is refused on it.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.protocols.base import (
    Fold,
    SplitResult,
    canonical_ids,
    checked_minimum,
    eligible_rows,
    exclusion_problems,
    missing_subjects,
    short_cell_problems,
    short_cells,
    short_cells_message,
    unknown_trials,
)
from eegbench.registry import register
from eegbench.values import NoneType

INNER_SPLITS = ("last_trials",)
"""Rules for the inner split; the one offered is the rule this protocol used before the rule was a parameter."""

WITHIN_SESSION_DOCS: dict[str, str] = {
    "test_trials": (
        "Trial ids that form the test side of each subject and session fold; the remaining "
        "non-excluded trials of that recording train. Must not be empty or overlap "
        "exclude_trials; unknown ids are refused when the dataset declares trial ids. A "
        "recording lacking train or test trials is skipped with a note."
    ),
    "exclude_trials": (
        "Trial ids removed from both training and test epochs in every fold. An empty list "
        "removes nothing. When the dataset declares its trial ids, unknown ids, a list "
        "removing every trial, or one leaving no training trial beside test_trials are refused."
    ),
    "subjects": (
        "Subject ids that get folds. Null (or an empty list) uses every subject in the loaded "
        "data. Ids missing from the dataset selection are refused."
    ),
    "sessions": (
        "Session ids that get one fold per subject. Null (or an empty list) uses each "
        "subject's own sessions. Ids not in the selection are refused; a subject with no "
        "eligible epochs in a named session is skipped with a note."
    ),
    "inner_validation_trials": (
        "Number of training trials held out as validation when the estimator needs an inner "
        "split; the highest-numbered training trial ids are taken, so later trials validate "
        "earlier ones. Must be at least 1, and more training trials than this must remain."
    ),
    "min_epochs_per_cell": (
        "Fewest eligible epochs (those left after exclude_trials, train and test trials together) "
        "that each (subject, session) cell given a fold must hold; 0 sets no minimum. A short cell "
        "refuses the run: before loading when the declared epochs per trial leave every cell "
        "short, otherwise when the loaded data is split."
    ),
    "inner_split": (
        "Rule that carves a validation split out of a fold's training rows when the estimator needs an "
        "inner split. One rule is offered, the one this protocol has always used; naming it puts the rule "
        "in the fingerprint."
    ),
}

WITHIN_SESSION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "inner_split": {
        "last_trials": (
            "Holds out the inner_validation_trials highest-numbered training trials, so later trials "
            "validate earlier ones."
        ),
    },
}


@register(
    "protocol",
    "within_session",
    defaults={
        "test_trials": [10, 11, 12, 13, 14, 15],
        "exclude_trials": [],
        "subjects": None,
        "sessions": None,
        "inner_validation_trials": 2,
        "min_epochs_per_cell": 0,
        "inner_split": "last_trials",
    },
    types={"subjects": (list, NoneType), "sessions": (list, NoneType)},
    choices={"inner_split": INNER_SPLITS},
    canonical=lambda params: canonical_ids(params, ('test_trials', 'exclude_trials', 'subjects', 'sessions')),
    legacy={"min_epochs_per_cell": 0, "inner_split": "last_trials"},
    docs=WITHIN_SESSION_DOCS,
    choice_docs=WITHIN_SESSION_CHOICE_DOCS,
)
class WithinSession:
    """One fold per (subject, session): the declared test trials against the rest."""

    id = "within_session"
    task_family = "predictor"
    test_group_level = None
    supports_inner_split = True

    def __init__(
        self,
        test_trials: Sequence[int] = (10, 11, 12, 13, 14, 15),
        exclude_trials: Sequence[int] = (),
        subjects: Sequence[int] | None = None,
        sessions: Sequence[int] | None = None,
        inner_validation_trials: int = 2,
        min_epochs_per_cell: int = 0,
        inner_split: str = "last_trials",
    ) -> None:
        if inner_split not in INNER_SPLITS:
            raise ValueError(f"inner_split must be one of {INNER_SPLITS}, got {inner_split!r}")
        self.inner_split_rule = inner_split
        self.test_trials = tuple(int(t) for t in test_trials)
        if not self.test_trials:
            raise ValueError("test_trials must not be empty")
        self.exclude_trials = tuple(int(t) for t in exclude_trials or ())
        overlap = sorted(set(self.test_trials) & set(self.exclude_trials))
        if overlap:
            raise ValueError(f"trial(s) {overlap} are both test trials and excluded")
        self.subjects = tuple(int(s) for s in subjects) if subjects else None
        self.sessions = tuple(int(s) for s in sessions) if sessions else None
        if inner_validation_trials < 1:
            raise ValueError("inner_validation_trials must be at least 1")
        self.inner_validation_trials = int(inner_validation_trials)
        self.min_epochs_per_cell = checked_minimum(min_epochs_per_cell)

    def grouping_level(self) -> LabelLevel:
        return LabelLevel.TRIAL

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        problems = missing_subjects(self.subjects, capabilities)
        problems += unknown_trials("test_trials", self.test_trials, capabilities)
        problems += exclusion_problems("exclude_trials", self.exclude_trials, capabilities)
        if capabilities.trial_ids and not self._training_trials(capabilities):
            problems.append("test and excluded trials leave no training trial")
        if self.sessions:
            unknown = sorted(set(self.sessions) - set(capabilities.session_ids))
            if unknown:
                problems.append(f"sessions {unknown} are not in this selection")
        cells = [
            (s, e)
            for s, e in capabilities.recordings
            if (self.subjects is None or s in self.subjects) and (self.sessions is None or e in self.sessions)
        ]
        problems += short_cell_problems(self.id, self.min_epochs_per_cell, capabilities, self.exclude_trials, cells)
        return problems

    def training_trial_ids(self, capabilities: Capabilities) -> list[int] | None:
        return self._training_trials(capabilities) if capabilities.trial_ids else None

    def _training_trials(self, capabilities: Capabilities) -> list[int]:
        excluded = set(self.test_trials) | set(self.exclude_trials)
        return [t for t in capabilities.trial_ids if t not in excluded]

    def split(self, index: EpochIndex) -> SplitResult:
        eligible = eligible_rows(index, self.exclude_trials)
        is_test_trial = np.isin(index.trial_id, self.test_trials)
        subjects = self.subjects or tuple(int(s) for s in np.unique(index.subject_id))
        in_scope = np.isin(index.subject_id, subjects)
        if self.sessions:
            in_scope &= np.isin(index.session_id, self.sessions)
        short = short_cells(index, eligible, in_scope, self.min_epochs_per_cell)
        if short:
            raise CapabilityError(
                f"{short_cells_message(self.id, self.min_epochs_per_cell, short)}; lower min_epochs_per_cell"
            )
        folds: list[Fold] = []
        notes: list[str] = []
        for subject in subjects:
            is_subject = index.subject_id == subject
            sessions = self.sessions or tuple(int(s) for s in np.unique(index.session_id[is_subject]))
            for session in sessions:
                cell = is_subject & (index.session_id == session) & eligible
                if not cell.any():
                    notes.append(f"subject {subject} session {session} has no eligible epoch")
                    continue
                train = np.flatnonzero(cell & ~is_test_trial)
                test = np.flatnonzero(cell & is_test_trial)
                if len(train) == 0 or len(test) == 0:
                    notes.append(
                        f"subject {subject} session {session} lacks train or test trials; skipped"
                    )
                    continue
                folds.append(
                    Fold(
                        fold_id=f"s{subject:02d}_e{session}",
                        train=train,
                        test=test,
                        meta={
                            "subject": subject,
                            "session": session,
                            "test_trials": list(self.test_trials),
                            "excluded_trials": list(self.exclude_trials),
                        },
                    )
                )
        if not folds:
            raise CapabilityError(
                "within_session produced no fold: no selected subject and session has both training and test "
                f"trials ({'; '.join(notes[:3])})"
            )
        return SplitResult(folds=tuple(folds), notes=tuple(notes))

    def inner_split(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The validation split the inner_split rule makes out of one fold's training rows."""
        rules = {"last_trials": self._last_trials}
        return rules[self.inner_split_rule](index, np.asarray(train_rows))

    def _last_trials(self, index: EpochIndex, train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hold out the last training trials; later trials validate earlier ones."""
        trials = np.unique(index.trial_id[train_rows])
        if len(trials) <= self.inner_validation_trials:
            raise ValueError(
                f"an inner split needs more than {self.inner_validation_trials} training trials"
            )
        held = trials[-self.inner_validation_trials:]
        is_held = np.isin(index.trial_id[train_rows], held)
        return train_rows[~is_held], train_rows[is_held]

    def inner_split_problems(self, capabilities: Capabilities) -> list[str]:
        """What the inner_split rule needs of the dataset, checked before loading; dispatched as inner_split is."""
        rules = {"last_trials": self._last_trials_problems}
        return rules[self.inner_split_rule](capabilities)

    def _last_trials_problems(self, capabilities: Capabilities) -> list[str]:
        if not capabilities.trial_ids:
            return ["an inner split holds out training trials, and the dataset does not declare its trial ids"]
        n_train = len(self._training_trials(capabilities))
        if n_train <= self.inner_validation_trials:
            return [
                f"an inner split holds out {self.inner_validation_trials} training trial(s) but "
                f"only {n_train} remain"
            ]
        return []
