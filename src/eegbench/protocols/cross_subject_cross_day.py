"""Hold out one subject and one day together.

The design names cross_subject_cross_day without defining it; this is the
definition chosen. One fold per (held-out subject s, test session e): the test
side is subject s's recording of session e, and the training side is every
other selected subject's recordings of every session other than e. Neither the
person nor the session index tested appears in training, so a model can lean
neither on recognising the person (as within-subject splits allow) nor on
whatever the test day shares across people (as cross_subject allows, since it
trains on other subjects' recordings of the same session).

A session index stands for a day only when the dataset says its sessions were
recorded on different days, so a dataset declaring cross_day false is refused;
the synthetic adapter is let through, as it is elsewhere, because its numbers
say nothing about EEG either way. The test side is always one session group,
so a session-level label (every fold would test one class and train on the
other) is refused before loading. A fold whose training side would be empty,
because no other selected subject was recorded in another session, is refused
under either short_subjects policy: before loading when the dataset declares
its recordings, and otherwise when the loaded data is split.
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
    remaining_trials,
    short_cell_notes,
    short_cell_problems,
    short_cells,
    short_cells_message,
)
from eegbench.protocols.within_subject_cross_session import SHORT_SUBJECT_POLICIES
from eegbench.registry import register
from eegbench.values import NoneType

INNER_SPLITS = ("subjects_by_seed",)
"""Rules for the inner split; the one offered is the rule of cross_subject, which this protocol mirrors."""

CROSS_SUBJECT_CROSS_DAY_DOCS: dict[str, str] = {
    "subjects": (
        "Subject ids that take part: each is held out in turn as the test subject, and the "
        "others train. Null (or an empty list) uses every subject in the loaded data. At least "
        "two subjects are required, and ids missing from the dataset selection are refused."
    ),
    "test_sessions": (
        "Session ids held out as the test day, one fold per subject and session; training uses "
        "the other subjects' recordings of every other session. Null (or an empty list) tests "
        "each session in turn. Unknown ids are refused."
    ),
    "exclude_trials": (
        "Trial ids removed from both training and test epochs in every fold. An empty list "
        "removes nothing. When the dataset declares its trial ids, unknown ids or a list that "
        "removes every trial are refused."
    ),
    "short_subjects": (
        "What happens to a selected subject lacking one of the test sessions, or with a cell "
        "below min_epochs_per_cell. If no fold is left the run is refused either way."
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
    "min_epochs_per_cell": (
        "Fewest eligible epochs (those left after exclude_trials) that each (subject, session) "
        "cell of a selected subject must hold; 0 sets no minimum. A short cell is handled by "
        "short_subjects. Refused before loading when the declared epochs per trial leave every "
        "cell short, otherwise checked when the loaded data is split."
    ),
    "inner_split": (
        "Rule that carves a validation split out of a fold's training rows when the estimator needs an "
        "inner split. One rule is offered, the one this protocol has always used; naming it puts the rule "
        "in the fingerprint."
    ),
}

CROSS_SUBJECT_CROSS_DAY_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "short_subjects": {
        "refuse": (
            "The run is refused before loading when the capabilities show it, and split raises an "
            "error, when a selected subject lacks a test session or has a cell below "
            "min_epochs_per_cell."
        ),
        "skip": (
            "A missing (subject, test session) fold is not made, and a subject with a cell below "
            "min_epochs_per_cell is left out of testing and training; a note records each."
        ),
    },
    "inner_split": {
        "subjects_by_seed": (
            "Holds out inner_validation_subjects whole training subjects, picked at random from the model "
            "seed."
        ),
    },
}


@register(
    "protocol",
    "cross_subject_cross_day",
    defaults={
        "subjects": None,
        "test_sessions": None,
        "exclude_trials": [],
        "short_subjects": "refuse",
        "train_stride": 1,
        "inner_validation_subjects": 1,
        "min_epochs_per_cell": 0,
        "inner_split": "subjects_by_seed",
    },
    types={"subjects": (list, NoneType), "test_sessions": (list, NoneType)},
    choices={"short_subjects": SHORT_SUBJECT_POLICIES, "inner_split": INNER_SPLITS},
    canonical=lambda params: canonical_ids(params, ('subjects', 'test_sessions', 'exclude_trials')),
    legacy={"inner_split": "subjects_by_seed"},
    docs=CROSS_SUBJECT_CROSS_DAY_DOCS,
    choice_docs=CROSS_SUBJECT_CROSS_DAY_CHOICE_DOCS,
)
class CrossSubjectCrossDay:
    """One fold per (held-out subject, test session); other subjects' other sessions train.

    short_subjects decides what happens to a subject lacking a test session,
    or with a (subject, session) cell holding fewer eligible epochs than
    min_epochs_per_cell: refuse the run, or skip and say so.
    """

    id = "cross_subject_cross_day"
    task_family = "predictor"
    test_group_level = LabelLevel.SESSION
    supports_inner_split = True

    def __init__(
        self,
        subjects: Sequence[int] | None = None,
        test_sessions: Sequence[int] | None = None,
        exclude_trials: Sequence[int] = (),
        short_subjects: str = "refuse",
        train_stride: int = 1,
        inner_validation_subjects: int = 1,
        min_epochs_per_cell: int = 0,
        inner_split: str = "subjects_by_seed",
    ) -> None:
        if short_subjects not in SHORT_SUBJECT_POLICIES:
            raise ValueError(f"short_subjects must be one of {SHORT_SUBJECT_POLICIES}")
        if inner_split not in INNER_SPLITS:
            raise ValueError(f"inner_split must be one of {INNER_SPLITS}, got {inner_split!r}")
        self.inner_split_rule = inner_split
        if train_stride < 1:
            raise ValueError("train_stride must be at least 1")
        if inner_validation_subjects < 1:
            raise ValueError("inner_validation_subjects must be at least 1")
        self.subjects = tuple(int(s) for s in subjects) if subjects else None
        self.test_sessions = tuple(int(s) for s in test_sessions) if test_sessions else None
        self.exclude_trials = tuple(int(t) for t in exclude_trials or ())
        self.short_subjects = short_subjects
        self.train_stride = int(train_stride)
        self.inner_validation_subjects = int(inner_validation_subjects)
        self.min_epochs_per_cell = checked_minimum(min_epochs_per_cell)

    def grouping_level(self) -> LabelLevel:
        return LabelLevel.SUBJECT

    def _in_use(self, capabilities: Capabilities) -> list[int]:
        return sorted(
            s for s in capabilities.sessions_per_subject if self.subjects is None or s in self.subjects
        )

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        problems = missing_subjects(self.subjects, capabilities)
        in_use = self._in_use(capabilities)
        if len(in_use) < 2:
            problems.append("cross_subject_cross_day needs at least two subjects")
        if len(capabilities.session_ids) < 2:
            problems.append(
                f"cross_subject_cross_day needs at least two session ids; this selection has "
                f"{list(capabilities.session_ids)}. Use cross_subject."
            )
        if not capabilities.cross_day and not capabilities.extras.get("synthetic"):
            problems.append(
                f"cross_subject_cross_day holds out a day, and dataset '{capabilities.dataset_id}' declares that "
                "its sessions were not recorded on different days; use cross_subject"
            )
        if self.test_sessions:
            unknown = sorted(set(self.test_sessions) - set(capabilities.session_ids))
            if unknown:
                problems.append(
                    f"test_sessions names session(s) {unknown} that this selection does not "
                    f"have; available session ids are {list(capabilities.session_ids)}"
                )
        problems += exclusion_problems("exclude_trials", self.exclude_trials, capabilities)
        if capabilities.recordings and len(in_use) >= 2:
            problems += self._recording_problems(capabilities, in_use)
        cells = [(s, e) for s, e in capabilities.recordings if s in in_use]
        problems += short_cell_problems(self.id, self.min_epochs_per_cell, capabilities, self.exclude_trials, cells)
        return problems

    def _recording_problems(self, capabilities: Capabilities, in_use: list[int]) -> list[str]:
        """Test sessions a subject lacks, and recordings that leave no fold with a training side."""
        recorded = {(s, e) for s, e in capabilities.recordings if s in in_use}
        tests = [e for e in self.test_sessions or capabilities.session_ids if e in capabilities.session_ids]
        problems = []
        lacking = [(s, e) for s in in_use for e in tests if (s, e) not in recorded]
        if lacking and self.short_subjects == "refuse":
            named = ", ".join(f"subject {s} session {e}" for s, e in lacking[:4])
            more = f" and {len(lacking) - 4} more" if len(lacking) > 4 else ""
            problems.append(
                f"cross_subject_cross_day tests every selected subject on every test session, and "
                f"{named}{more} were not recorded. Set protocol.short_subjects: skip to leave those folds "
                "out explicitly."
            )
        folds = [(s, e) for s, e in sorted(recorded) if e in tests]
        untrained = [(s, e) for s, e in folds if not any(o != s and f != e for o, f in recorded)]
        if len(untrained) == len(folds):
            problems.append(
                "cross_subject_cross_day can make no fold: no selected subject has a test session while "
                "another selected subject has a different session to train on"
            )
        elif untrained:
            named = ", ".join(f"subject {s} session {e}" for s, e in untrained[:4])
            more = f" and {len(untrained) - 4} more" if len(untrained) > 4 else ""
            problems.append(
                f"cross_subject_cross_day has no training row for the fold of {named}{more}: no other selected "
                "subject was recorded in a session other than the test session. Leave that session out of "
                "protocol.test_sessions, or select subjects recorded on other days."
            )
        return problems

    def training_trial_ids(self, capabilities: Capabilities) -> list[int] | None:
        return remaining_trials(capabilities, self.exclude_trials)

    def fit_pool_warnings(self, scope: str) -> list[str]:
        """A fold-fitted step on other_subjects sees the test session this protocol keeps out of training."""
        if scope != "other_subjects":
            return []
        return [
            "fit_scope other_subjects fits the fold-fitted step on every recording of the other subjects, their "
            "recording of the test session included, which this protocol keeps out of training; use "
            "fit_scope training_recordings to keep the test session out of the fit too"
        ]

    def split(self, index: EpochIndex) -> SplitResult:
        eligible = eligible_rows(index, self.exclude_trials)
        subjects = self.subjects or tuple(int(s) for s in np.unique(index.subject_id))
        notes: list[str] = []
        short = short_cells(index, eligible, np.isin(index.subject_id, subjects), self.min_epochs_per_cell)
        if short:
            if self.short_subjects == "refuse":
                raise CapabilityError(
                    f"{short_cells_message(self.id, self.min_epochs_per_cell, short)}. Set "
                    "protocol.short_subjects: skip to leave such subjects out explicitly, or lower "
                    "min_epochs_per_cell."
                )
            notes += short_cell_notes(self.min_epochs_per_cell, short)
            subjects = tuple(s for s in subjects if s not in short)
        in_pool = np.isin(index.subject_id, subjects)
        sessions = self.test_sessions or tuple(int(e) for e in np.unique(index.session_id[in_pool]))
        folds: list[Fold] = []
        for subject in subjects:
            is_subject = index.subject_id == subject
            own = [int(e) for e in np.unique(index.session_id[is_subject])]
            for session in sessions:
                if session not in own:
                    if self.short_subjects == "skip":
                        notes.append(f"subject {subject} has no session {session}; that fold was not made")
                        continue
                    raise CapabilityError(
                        f"subject {subject} has no session {session} (its sessions are {own}); "
                        "cross_subject_cross_day tests every selected subject on every test session. Set "
                        "protocol.short_subjects: skip to leave such folds out explicitly."
                    )
                is_session = index.session_id == session
                test = np.flatnonzero(is_subject & is_session & eligible)
                train = np.flatnonzero(~is_subject & in_pool & ~is_session & eligible)
                if len(train) == 0:
                    raise CapabilityError(
                        f"cross_subject_cross_day fold s{subject:02d}_e{session} has no training row: no other "
                        f"selected subject has an eligible epoch in a session other than {session}. Leave that "
                        "session out of protocol.test_sessions, or select subjects recorded on other days."
                    )
                folds.append(
                    Fold(
                        fold_id=f"s{subject:02d}_e{session}",
                        train=train[:: self.train_stride],
                        test=test,
                        meta={
                            "test_subject": subject,
                            "test_session": session,
                            "train_subjects": [int(s) for s in np.unique(index.subject_id[train])],
                            "train_sessions": [int(e) for e in np.unique(index.session_id[train])],
                            "train_stride": self.train_stride,
                            "excluded_trials": list(self.exclude_trials),
                        },
                    )
                )
        if not folds:
            raise CapabilityError(
                f"cross_subject_cross_day produced no fold ({'; '.join(notes[:3]) or 'no subject to split'})"
            )
        return SplitResult(folds=tuple(folds), notes=tuple(notes))

    def inner_split(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The validation split the inner_split rule makes out of one fold's training rows."""
        rules = {"subjects_by_seed": self._subjects_by_seed}
        return rules[self.inner_split_rule](index, np.asarray(train_rows), seed)

    def _subjects_by_seed(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hold out whole training subjects, chosen by the seed."""
        subjects = np.unique(index.subject_id[train_rows])
        if len(subjects) <= self.inner_validation_subjects:
            raise ValueError("an inner split needs more training subjects than it holds out")
        held = np.random.RandomState(int(seed)).choice(
            subjects, size=self.inner_validation_subjects, replace=False
        )
        is_held = np.isin(index.subject_id[train_rows], held)
        return train_rows[~is_held], train_rows[is_held]

    def inner_split_problems(self, capabilities: Capabilities) -> list[str]:
        """What the inner_split rule needs of the dataset, checked before loading; dispatched as inner_split is."""
        rules = {"subjects_by_seed": self._subjects_by_seed_problems}
        return rules[self.inner_split_rule](capabilities)

    def _subjects_by_seed_problems(self, capabilities: Capabilities) -> list[str]:
        if len(self._in_use(capabilities)) < self.inner_validation_subjects + 2:
            return [
                "an inner split holds out whole training subjects, which needs at least "
                f"{self.inner_validation_subjects + 2} subjects in total"
            ]
        return []
