"""Train on a subject's other sessions, test on the held-out one.

This is the default because it is what the source pipeline measures, and the
45 folds it produces for a fifteen-subject three-session dataset are the same
45 folds that were hand-written into thirty-two scripts. The exclusions each of
those scripts added privately are parameters here, and anything the split
skips is reported rather than silently dropped.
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
    eligible_rows,
    exclusion_problems,
    missing_subjects,
    remaining_trials,
)
from eegbench.registry import register
from eegbench.values import NoneType

SHORT_SUBJECT_POLICIES = ("refuse", "skip")

WITHIN_SUBJECT_CROSS_SESSION_DOCS: dict[str, str] = {
    "exclude_trials": (
        "Trial ids removed from both training and test epochs in every fold. An empty list "
        "removes nothing. When the dataset declares its trial ids, unknown ids or a list that "
        "removes every trial are refused."
    ),
    "test_sessions": (
        "Session ids held out as the test side, one fold per subject and session; that "
        "subject's other sessions train. Null (or an empty list) holds out each of the "
        "subject's sessions in turn. Unknown ids are refused; a subject lacking a named "
        "session gets no fold for it and a note."
    ),
    "subjects": (
        "Subject ids that get folds. Null (or an empty list) uses every subject in the loaded "
        "data. Ids missing from the dataset selection are refused."
    ),
    "short_subjects": (
        "What happens to a selected subject with fewer than two sessions, which cannot be "
        "split across sessions. If no selected subject has two sessions the run is refused "
        "either way."
    ),
}

WITHIN_SUBJECT_CROSS_SESSION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "short_subjects": {
        "refuse": (
            "The run is refused before loading, and split raises an error, when any selected "
            "subject has fewer than two sessions."
        ),
        "skip": (
            "Subjects with fewer than two sessions are left out of the folds and a note records "
            "each one."
        ),
    },
}


@register(
    "protocol",
    "within_subject_cross_session",
    defaults={
        "exclude_trials": [],
        "test_sessions": None,
        "subjects": None,
        "short_subjects": "refuse",
    },
    types={"test_sessions": (list, NoneType), "subjects": (list, NoneType)},
    choices={"short_subjects": SHORT_SUBJECT_POLICIES},
    canonical=lambda params: canonical_ids(params, ('exclude_trials', 'test_sessions', 'subjects')),
    docs=WITHIN_SUBJECT_CROSS_SESSION_DOCS,
    choice_docs=WITHIN_SUBJECT_CROSS_SESSION_CHOICE_DOCS,
)
class WithinSubjectCrossSession:
    """One fold per (subject, held-out session).

    short_subjects decides what happens to a subject with fewer than two
    sessions: refuse the run, or skip the subject and say so.
    """

    id = "within_subject_cross_session"
    task_family = "predictor"
    test_group_level = LabelLevel.SESSION
    supports_inner_split = True

    def __init__(
        self,
        exclude_trials: Sequence[int] = (),
        test_sessions: Sequence[int] | None = None,
        subjects: Sequence[int] | None = None,
        short_subjects: str = "refuse",
    ) -> None:
        if short_subjects not in SHORT_SUBJECT_POLICIES:
            raise ValueError(f"short_subjects must be one of {SHORT_SUBJECT_POLICIES}")
        self.exclude_trials = tuple(int(t) for t in exclude_trials or ())
        self.test_sessions = tuple(int(s) for s in test_sessions) if test_sessions else None
        self.subjects = tuple(int(s) for s in subjects) if subjects else None
        self.short_subjects = short_subjects

    def grouping_level(self) -> LabelLevel:
        return LabelLevel.SESSION

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        problems = missing_subjects(self.subjects, capabilities)
        in_use = {
            s: n
            for s, n in capabilities.sessions_per_subject.items()
            if self.subjects is None or s in self.subjects
        }
        short = sorted(s for s, n in in_use.items() if n < 2)
        if short and self.short_subjects == "refuse":
            problems.append(
                f"within_subject_cross_session needs at least two sessions per subject; "
                f"subject(s) {short} have fewer (session ids in this selection: "
                f"{list(capabilities.session_ids)}). Set protocol.short_subjects: skip to leave "
                "them out explicitly."
            )
        if in_use and len(short) == len(in_use):
            problems.append("no selected subject has two sessions, so there is nothing to split")
        if self.test_sessions:
            unknown = sorted(set(self.test_sessions) - set(capabilities.session_ids))
            if unknown:
                problems.append(
                    f"test_sessions names session(s) {unknown} that this selection does not "
                    f"have; available session ids are {list(capabilities.session_ids)}"
                )
        problems += exclusion_problems("exclude_trials", self.exclude_trials, capabilities)
        return problems

    def training_trial_ids(self, capabilities: Capabilities) -> list[int] | None:
        return remaining_trials(capabilities, self.exclude_trials)

    def split(self, index: EpochIndex) -> SplitResult:
        eligible = eligible_rows(index, self.exclude_trials)
        subjects = self.subjects or tuple(int(s) for s in np.unique(index.subject_id))
        folds: list[Fold] = []
        notes: list[str] = []
        for subject in subjects:
            is_subject = index.subject_id == subject
            sessions = tuple(int(s) for s in np.unique(index.session_id[is_subject]))
            if len(sessions) < 2:
                if self.short_subjects == "skip":
                    notes.append(
                        f"subject {subject} has {len(sessions)} session(s) and was skipped"
                    )
                    continue
                raise CapabilityError(
                    f"subject {subject} has {len(sessions)} session(s) ({list(sessions)}); "
                    "within_subject_cross_session needs at least two"
                )
            for session in self.test_sessions or sessions:
                if session not in sessions:
                    notes.append(
                        f"subject {subject} has no session {session}; that fold was not made"
                    )
                    continue
                train = np.flatnonzero(is_subject & (index.session_id != session) & eligible)
                test = np.flatnonzero(is_subject & (index.session_id == session) & eligible)
                folds.append(
                    Fold(
                        fold_id=f"s{subject:02d}_e{session}",
                        train=train,
                        test=test,
                        meta={
                            "subject": subject,
                            "test_session": session,
                            "train_sessions": [s for s in sessions if s != session],
                            "excluded_trials": list(self.exclude_trials),
                        },
                    )
                )
        if not folds:
            raise CapabilityError(
                f"within_subject_cross_session produced no fold ({'; '.join(notes[:3]) or 'no subject to split'})"
            )
        return SplitResult(folds=tuple(folds), notes=tuple(notes))

    def inner_split(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hold out one of the training sessions, chosen by the seed."""
        train_rows = np.asarray(train_rows)
        sessions = np.unique(index.session_id[train_rows])
        if len(sessions) < 2:
            raise ValueError(
                "an inner split needs at least two training sessions, so the subject needs at "
                "least three sessions in total"
            )
        held = int(np.random.RandomState(int(seed)).choice(sessions))
        is_held = index.session_id[train_rows] == held
        return train_rows[~is_held], train_rows[is_held]

    def inner_split_problems(self, capabilities: Capabilities) -> list[str]:
        in_use = {
            s: n
            for s, n in capabilities.sessions_per_subject.items()
            if self.subjects is None or s in self.subjects
        }
        short = sorted(s for s, n in in_use.items() if n < 3)
        if short:
            return [
                f"the estimator needs an inner split, which this protocol makes by holding out a "
                f"training session; subject(s) {short} have fewer than three sessions"
            ]
        return []
