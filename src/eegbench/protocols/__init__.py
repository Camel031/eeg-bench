"""Evaluation protocols: how rows are split into folds."""
from eegbench.protocols import (
    cross_subject,
    cross_subject_cross_day,
    verification_gallery,
    within_session,
    within_subject_cross_session,
)
from eegbench.protocols.base import Fold, SplitProtocol, SplitResult, level_is_cut

__all__ = [
    "Fold",
    "SplitProtocol",
    "SplitResult",
    "cross_subject",
    "cross_subject_cross_day",
    "level_is_cut",
    "verification_gallery",
    "within_session",
    "within_subject_cross_session",
]
