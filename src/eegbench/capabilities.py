"""What an adapter can offer, and what a protocol, task or estimator needs.

Negotiated before any data is loaded. Capabilities describe the subset a spec
actually selects, not the whole dataset on disk: which recordings and trial ids
exist, how long the shortest and the longest trial are, and, when the label is
a fixed property of the trial, which label each trial carries. That is what
lets an exclusion, a calibration clip, a template length, a coverage window or
a training side with a single class be refused here, rather than after every
recording was read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError

__all__ = ["Capabilities", "CapabilityError", "require"]


@dataclass(frozen=True)
class Capabilities:
    """Everything a protocol, task or estimator is allowed to ask about a dataset.

    recordings lists the (subject, session) pairs of the selection. trial_labels
    maps a trial id to its label index into label_names, when the label is fixed
    per trial id in every recording; it is empty otherwise.
    """

    dataset_id: str
    n_subjects: int
    sessions_per_subject: Mapping[int, int]
    session_ids: tuple[int, ...]
    label_level: LabelLevel
    cross_day: bool
    ch_names: tuple[str, ...]
    fs: float
    label_names: tuple[str, ...] = ()
    hop_sec: float | None = None
    epoch_sec: float | None = None
    n_trials_per_session: int | None = None
    trial_ids: tuple[int, ...] = ()
    min_epochs_per_trial: int | None = None
    max_epochs_per_trial: int | None = None
    trial_labels: Mapping[int, int] = field(default_factory=dict)
    recordings: tuple[tuple[int, int], ...] = ()
    repeated_stimuli: bool = False
    subjects: tuple[int, ...] = ()
    extras: Mapping[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        return (
            f"{self.dataset_id}: {self.n_subjects} subject(s), session ids {list(self.session_ids)}, "
            f"{len(self.ch_names)} channel(s) at {self.fs} Hz, labels {list(self.label_names)} at the "
            f"{self.label_level.value} level"
        )


def require(problems: list[str], context: str) -> None:
    if problems:
        joined = "\n  ".join(problems)
        raise CapabilityError(f"{context} cannot run on this dataset:\n  {joined}")
