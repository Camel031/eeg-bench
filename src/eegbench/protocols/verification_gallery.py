"""The split a verification task needs: a gallery, and optionally trainers.

A verification fold has no training rows in the classification sense. Its test
side is the gallery, the subjects whose enrollment and probe sessions the task
compares. Its training side is only used by learned comparisons, and those
must be trained on subjects disjoint from the gallery, which the shortcut
check enforces for the scorer family.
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

VERIFICATION_GALLERY_DOCS: dict[str, str] = {
    "gallery_subjects": (
        "Subject ids placed on the test side, the gallery whose sessions the verification task "
        "compares. Null (or an empty list) uses every subject not listed in training_subjects. "
        "At least two gallery subjects are required; named ids must be in the dataset "
        "selection and must not overlap training_subjects."
    ),
    "training_subjects": (
        "Subject ids on the training side of the single fold, where preprocessing steps and "
        "learned scorers (such as cosine with center training_mean) are fitted. They must be "
        "in the dataset selection and not overlap gallery_subjects. An empty list gives no "
        "training epochs, which such a run refuses."
    ),
    "exclude_trials": (
        "Trial ids removed from both the gallery and the training epochs. An empty list "
        "removes nothing. When the dataset declares its trial ids, unknown ids or a list that "
        "removes every trial are refused."
    ),
}


@register(
    "protocol",
    "verification_gallery",
    defaults={"gallery_subjects": None, "training_subjects": [], "exclude_trials": []},
    types={"gallery_subjects": (list, NoneType)},
    canonical=lambda params: canonical_ids(params, ('gallery_subjects', 'training_subjects', 'exclude_trials')),
    docs=VERIFICATION_GALLERY_DOCS,
)
class VerificationGallery:
    """One fold: the gallery on the test side, disjoint trainers on the other."""

    id = "verification_gallery"
    task_family = "scorer"
    test_group_level = None
    supports_inner_split = False

    def __init__(
        self,
        gallery_subjects: Sequence[int] | None = None,
        training_subjects: Sequence[int] = (),
        exclude_trials: Sequence[int] = (),
    ) -> None:
        self.gallery_subjects = tuple(int(s) for s in gallery_subjects) if gallery_subjects else None
        self.training_subjects = tuple(int(s) for s in training_subjects or ())
        self.exclude_trials = tuple(int(t) for t in exclude_trials or ())
        if self.gallery_subjects and set(self.gallery_subjects) & set(self.training_subjects):
            raise ValueError("gallery_subjects and training_subjects must be disjoint")

    def grouping_level(self) -> LabelLevel:
        return LabelLevel.SUBJECT

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        problems = missing_subjects(self.gallery_subjects, capabilities)
        problems += missing_subjects(self.training_subjects or None, capabilities)
        gallery = self.gallery(capabilities)
        if len(gallery) < 2:
            problems.append("verification needs at least two gallery subjects")
        problems += exclusion_problems("exclude_trials", self.exclude_trials, capabilities)
        return problems

    def training_trial_ids(self, capabilities: Capabilities) -> list[int] | None:
        return remaining_trials(capabilities, self.exclude_trials)

    def gallery(self, capabilities: Capabilities) -> list[int]:
        """The subjects the task verifies: the named gallery, or every subject not used for training."""
        subjects = sorted(capabilities.sessions_per_subject)
        if self.gallery_subjects:
            return [s for s in self.gallery_subjects]
        return [s for s in subjects if s not in self.training_subjects]

    def split(self, index: EpochIndex) -> SplitResult:
        eligible = eligible_rows(index, self.exclude_trials)
        all_subjects = [int(s) for s in np.unique(index.subject_id)]
        gallery = list(self.gallery_subjects) if self.gallery_subjects else [
            s for s in all_subjects if s not in self.training_subjects
        ]
        test = np.flatnonzero(np.isin(index.subject_id, gallery) & eligible)
        train = np.flatnonzero(np.isin(index.subject_id, self.training_subjects) & eligible)
        fold = Fold(
            fold_id="gallery",
            train=train,
            test=test,
            meta={"gallery_subjects": gallery, "training_subjects": list(self.training_subjects)},
        )
        return SplitResult(folds=(fold,))

    def inner_split(
        self, index: EpochIndex, train_rows: np.ndarray, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        raise ValueError("verification_gallery does not provide an inner split")

    def inner_split_problems(self, capabilities: Capabilities) -> list[str]:
        return ["verification_gallery does not provide an inner split"]
