"""Leave one subject out.

The protocol that subject-level labels require: when the label is a property
of the person, the only honest split is one where the test person was never
seen. The source pipeline's rf_experiments.py and rf_csub_nonorm.py subsample
the training pool every second row; train_stride keeps that reproducible.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.protocols.base import (
    Fold,
    SplitResult,
    canonical_ids,
    eligible_rows,
    exclusion_problems,
    missing_subjects,
    remaining_trials,
)
from eegbench.registry import register
from eegbench.values import NoneType

CROSS_SUBJECT_DOCS: dict[str, str] = {
    "subjects": (
        "Subject ids that take part: each one gets its own fold as the held-out test subject, "
        "and the others train. Null (or an empty list) uses every subject in the loaded data. "
        "At least two subjects are required, and ids missing from the dataset selection are "
        "refused."
    ),
    "sessions": (
        "Session ids whose epochs are used on both the training and test side of every fold; "
        "epochs from other sessions are dropped. Null (or an empty list) keeps all sessions. "
        "Ids not in the dataset selection are refused."
    ),
    "exclude_trials": (
        "Trial ids removed from both training and test epochs in every fold. An empty list "
        "removes nothing. When the dataset declares its trial ids, unknown ids or a list that "
        "removes every trial are refused."
    ),
    "train_stride": (
        "Keeps every n-th training epoch row of each fold (1 keeps all, 2 keeps every second "
        "row), thinning the training pool; test epochs are not thinned. Must be at least 1."
    ),
    "inner_validation_subjects": (
        "Number of training subjects held out whole as validation, picked at random from the "
        "model seed, when the estimator needs an inner split. Must be at least 1; the inner "
        "split then needs this many plus two selected subjects in total."
    ),
}


@register(
    "protocol",
    "cross_subject",
    defaults={
        "subjects": None,
        "sessions": None,
        "exclude_trials": [],
        "train_stride": 1,
        "inner_validation_subjects": 1,
    },
    types={"subjects": (list, NoneType), "sessions": (list, NoneType)},
    canonical=lambda params: canonical_ids(params, ('subjects', 'sessions', 'exclude_trials')),
    docs=CROSS_SUBJECT_DOCS,
)
class CrossSubject:
    """One fold per held-out subject; every other selected subject trains."""

    id = "cross_subject"
    task_family = "predictor"
    test_group_level = LabelLevel.SUBJECT
    supports_inner_split = True

    def __init__(
        self,
        subjects: Sequence[int] | None = None,
        sessions: Sequence[int] | None = None,
        exclude_trials: Sequence[int] = (),
        train_stride: int = 1,
        inner_validation_subjects: int = 1,
    ) -> None:
        if train_stride < 1:
            raise ValueError("train_stride must be at least 1")
        if inner_validation_subjects < 1:
            raise ValueError("inner_validation_subjects must be at least 1")
        self.subjects = tuple(int(s) for s in subjects) if subjects else None
        self.sessions = tuple(int(s) for s in sessions) if sessions else None
        self.exclude_trials = tuple(int(t) for t in exclude_trials or ())
        self.train_stride = int(train_stride)
        self.inner_validation_subjects = int(inner_validation_subjects)

    def grouping_level(self) -> LabelLevel:
        return LabelLevel.SUBJECT

    def _in_use(self, capabilities: Capabilities) -> list[int]:
        return sorted(
            s for s in capabilities.sessions_per_subject if self.subjects is None or s in self.subjects
        )

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        problems = missing_subjects(self.subjects, capabilities)
        if len(self._in_use(capabilities)) < 2:
            problems.append("cross_subject needs at least two subjects")
        if self.sessions:
            unknown = sorted(set(self.sessions) - set(capabilities.session_ids))
            if unknown:
                problems.append(f"sessions {unknown} are not in this selection")
        problems += exclusion_problems("exclude_trials", self.exclude_trials, capabilities)
        return problems

    def training_trial_ids(self, capabilities: Capabilities) -> list[int] | None:
        return remaining_trials(capabilities, self.exclude_trials)

    def split(self, index: EpochIndex) -> SplitResult:
        eligible = eligible_rows(index, self.exclude_trials)
        if self.sessions:
            eligible &= np.isin(index.session_id, self.sessions)
        subjects = self.subjects or tuple(int(s) for s in np.unique(index.subject_id))
        in_pool = np.isin(index.subject_id, subjects)
        folds: list[Fold] = []
        for subject in subjects:
            test = np.flatnonzero((index.subject_id == subject) & eligible)
            train = np.flatnonzero((index.subject_id != subject) & in_pool & eligible)
            train = train[:: self.train_stride]
            folds.append(
                Fold(
                    fold_id=f"s{subject:02d}",
                    train=train,
                    test=test,
                    meta={
                        "test_subject": subject,
                        "train_subjects": [s for s in subjects if s != subject],
                        "train_stride": self.train_stride,
                        "excluded_trials": list(self.exclude_trials),
                    },
                )
            )
        return SplitResult(folds=tuple(folds))

    def inner_split(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hold out whole training subjects, chosen by the seed."""
        train_rows = np.asarray(train_rows)
        subjects = np.unique(index.subject_id[train_rows])
        if len(subjects) <= self.inner_validation_subjects:
            raise ValueError("an inner split needs more training subjects than it holds out")
        held = np.random.RandomState(int(seed)).choice(
            subjects, size=self.inner_validation_subjects, replace=False
        )
        is_held = np.isin(index.subject_id[train_rows], held)
        return train_rows[~is_held], train_rows[is_held]

    def inner_split_problems(self, capabilities: Capabilities) -> list[str]:
        if len(self._in_use(capabilities)) < self.inner_validation_subjects + 2:
            return [
                "an inner split holds out whole training subjects, which needs at least "
                f"{self.inner_validation_subjects + 2} subjects in total"
            ]
        return []
