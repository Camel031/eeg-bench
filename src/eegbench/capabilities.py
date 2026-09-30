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

__all__ = ["SESSION_ONSETS", "Capabilities", "CapabilityError", "require"]

SESSION_ONSETS = ("exact", "cumulative")
"""What an adapter may declare its epochs' session_onset_sec to hold; None declares it unknown (NaN)."""


@dataclass(frozen=True)
class Capabilities:
    """Everything a protocol, task or estimator is allowed to ask about a dataset.

    recordings lists the (subject, session) pairs of the selection. trial_ids is
    every trial id of the selection; trial_ids_by_recording, when an adapter
    knows it before loading, maps a (subject, session) of recordings to the
    trial ids that recording holds, and the planning skeleton then holds exactly
    those trials. A recording it does not list, and every recording when it is
    empty, is taken to hold every id in trial_ids. trial_labels maps a trial id
    to its label index into label_names, when the label is fixed per trial id in
    every recording; it is empty otherwise. repeated_stimuli declares that one
    stimulus recurs in several recordings; the epochs carry which stimulus they
    belong to as the index's stimulus_id, and false (the default) is the
    declaration that stimuli are not replayed, so the replayed-stimulus warning
    is not raised. session_onset declares what the index's session_onset_sec
    holds: exact, seconds since the recording's first sample, read from each
    epoch's position in the file, so a pause the file does not record (a
    recorder restart) is not counted; cumulative, the trials' own durations laid
    end to end in trial order, because the gaps between them are not known;
    None (the default), that the time is unknown and the column is NaN. The
    session_time features are refused on a dataset that declares None.
    target_name names the continuous target the epochs carry in the index's
    target column, for the regression task, and target_level the level it is
    constant within, which may differ from label_level (a reaction time per
    trial beside a session-level label); both are None when the dataset offers
    no target, and one without the other is refused.

    Keys of extras the plan reads: synthetic; incomplete_subjects, warned about
    as an incomplete dataset, either a mapping from each incomplete subject to
    what it lacks (SEED and Dortmund give one) or a collection of subject ids;
    warnings, a list of plan warnings copied into the plan and the record;
    precut_epochs, epochs shipped already cut, whose stream order is not time;
    and stream_gaps, a stream of windows cut out of
    each recording, time ordered but apart in session time, so stream seconds
    are not session seconds across trials. Components read others
    (complete_walk, precomputed).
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
    trial_ids_by_recording: Mapping[tuple[int, int], tuple[int, ...]] = field(default_factory=dict)
    session_onset: str | None = None
    target_name: str | None = None
    target_level: LabelLevel | None = None

    def __post_init__(self) -> None:
        if self.session_onset is not None and self.session_onset not in SESSION_ONSETS:
            raise ValueError(
                f"session_onset {self.session_onset!r} is not one of {', '.join(SESSION_ONSETS)} or None"
            )
        if (self.target_name is None) != (self.target_level is None):
            missing = "target_level" if self.target_level is None else "target_name"
            raise ValueError(
                f"a dataset that declares a target declares both target_name and target_level; {missing} is missing"
            )
        if self.target_level is not None:
            object.__setattr__(self, "target_level", LabelLevel(self.target_level))

    def describe(self) -> str:
        target = (
            f", target {self.target_name} at the {self.target_level.value} level"
            if self.target_name is not None and self.target_level is not None
            else ""
        )
        return (
            f"{self.dataset_id}: {self.n_subjects} subject(s), session ids {list(self.session_ids)}, "
            f"{len(self.ch_names)} channel(s) at {self.fs} Hz, labels {list(self.label_names)} at the "
            f"{self.label_level.value} level{target}"
        )


def require(problems: list[str], context: str) -> None:
    if problems:
        joined = "\n  ".join(problems)
        raise CapabilityError(f"{context} cannot run on this dataset:\n  {joined}")
