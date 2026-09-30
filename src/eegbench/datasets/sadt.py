"""SADT: Cao 2019 sustained-attention driving, lane-departure trials labelled alert or drowsy.

The release (figshare 6427334) is one EEGLAB .set per drive, samples embedded,
recorded at 500 Hz, named s<subject>_<yymmdd>[_<part>]<m|n>.set. The grouping
mirrors the earlier probe code's prep_sadt.py. A recording is a date, not a file: each
subject's dates are numbered 1, 2, ... in date order over every date on disk,
and of the files sharing a date only the first in (part, suffix, name) order is
read (s01_060926_1n.set, not _2n); the others are named in the manifest row's
same_date_files and never opened, so a within-day pair is never counted as two
sessions. prep_sadt.py tries the next file of a date when the first fails its
per-state balance quota, and numbers only the sessions it kept; this adapter
has no quota, always takes the first file and numbers every date. The meaning
of the m/n suffix is unknown, and the suffix plays no other part. A .set whose
name does not parse is refused rather than skipped. s05 is left out unless
listed: s05_051120m.set holds the same EEG as s04_051130m.set. Every manifest
row carries same_eeg_files, the other released files known to hold its EEG
(the two names for those two files, empty for the rest), so a record whose
selection listed s05 shows the duplicate in its recordings.

Trials follow prep_sadt.py exactly. A trial is a deviation (event 251 or 252)
immediately followed by a response (253) in the event list; code 255, an
uncorrected duplicate of 254, is neither and is never used. RT = (response -
deviation) / native rate; RT < rt_min_sec is invalid. The label is the Cui 2021
rule of label_trials: alert-RT is the alert_percentile percentile (numpy's
linear method) of the session's valid RTs; a trial's global RT is the mean
valid RT of the trials whose deviation onset lies within global_window_sec
before its own, itself included, so the first trials of a drive use the
shorter history they have; alert (0) when RT and global RT are both below
alert_factor x alert-RT, drowsy (1) when both are above drowsy_factor x
alert-RT, and every other trial is left out. A session with fewer than two
valid RTs has no label at all. Trial ids number every deviation-response pair
of the file from 1 in event order, before labelling, so a trial keeps its id
whatever the label parameters. Event order is time order: a file whose
deviation onsets do not increase along its event list is refused, as one with
two deviations at the same sample is, so trial ids, and the natural stream
order they give, follow time. Every trial is its own stimulus (stimulus_id
<file stem>/<trial id>); nothing is replayed.

A trial contributes the trial_window_sec that ends at its deviation onset, the
samples [onset - window, onset) at the target rate, cut into consecutive
epoch_sec epochs; onset_sec is the epoch's start within that window and
session_onset_sec its start in the recording, so capabilities.session_onset
is exact. The onset is the latency minus
one (EEGLAB latencies are 1-based; every released latency is a whole sample),
mapped to floor(onset x up / down) at the target rate. A window that would
start before the recording or end after it drops its trial after labelling, so
it still counts towards alert-RT and the global RTs, as in prep_sadt.py. A
recording left without any labelled trial is left out with a warning.

The stream is those windows back to back, in trial order, so it is time
ordered but not contiguous: consecutive windows are seconds to minutes apart
in the drive (on s01's first drive the gaps run from 6.6 s to 537 s, median
26.8 s). A time scale along the stream (warmup_sec, half_life_sec, lags_sec,
first_sec, a smoother's gain per epoch) counts streamed epochs at the hop, not
drive seconds, so capabilities.extras["stream_gaps"] is declared and the plan
names every step that carries state across trials.

Channels: the 32 electrodes, including the mastoids A1 and A2 so a
linked-mastoid montage can use them, keep their recorded labels (upper case)
with the old 10-20 names T3, T4, T5 and T6 renamed to T7, T8, P7 and P8 under
channel_names modern; the non-EEG channel "vehicle position" is dropped.
Another target fs resamples each whole recording with resample_poly before the
windows are cut (datasets/signal.py); dataset_meta["resample"] records the
native rate and the ratio.

Planning reads headers and events, never samples, but a .set embeds its
samples in the one MAT struct, so reading its header parses the whole file:
0.3 to 1.2 s and about twice the file's size in memory per file on this
machine, 48 s for all 62 files. Each adapter reads a file's header once (the
facts are kept against path, size and modification time), and when the plan's
hash cache is persistent (execution.hash_cache) the facts capabilities needs
(rate, length, labels, events) are kept in sadt_header_facts.json beside it,
keyed by the file's sha256, so a later plan reads no header at all; an entry
there that does not parse is logged and read from the header again. Loading
always reads the file itself, once, hashes those bytes outside the hash cache
and parses the samples from the same bytes, so the row a recording carries
describes the samples it yields, and a file changed after planning no longer
matches its manifest row and is refused.

Capabilities: trial ids differ between recordings, so capabilities.trial_ids is
their union and capabilities.trial_ids_by_recording lists each recording's own
labelled trials, read from the headers and events, so the planning skeleton
holds exactly the trials each recording will yield rather than every trial id
in every recording. trial_labels is empty (a trial id carries no fixed
label across recordings) and each recording's labels are in
extras["trial_labels_by_recording"], keyed by (subject, session). Warnings
meant for the plan (s05 listed, a recording left out) are logged and listed in
extras["warnings"], which the plan copies into its warnings and the record's;
same_eeg_files keeps the s05 duplicate visible in the recordings as well.

A regression target: target reaction_time puts each trial's own RT, in
seconds, (response - deviation) / native rate as the label rule computes it,
on every epoch of the trial (EpochIndex.target, declared at the trial level).
The trials are the labelled ones either way, the alert and drowsy trials the
Cui rule keeps, so the target covers the two ends of the RT range and not the
trials in between; a regression on it is not a regression over every valid
trial. The default, none, carries no target and reads as before.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from eegbench.cache import HashCache, atomic_write_bytes
from eegbench.capabilities import Capabilities
from eegbench.datasets.base import concat_epoch_sets, file_sha256, missing_data
from eegbench.datasets.eeglab import SetHeader, read_set_data, read_set_header
from eegbench.datasets.signal import (
    CHANNEL_NAMES_CHOICE_DOCS,
    CHANNEL_NAMES_DOC,
    CHANNEL_NAMINGS,
    channel_names,
    checked_channel_naming,
    resample,
    resample_ratio,
    resample_record,
)
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.errors import CapabilityError, MissingDataError
from eegbench.logs import get_logger
from eegbench.registry import register
from eegbench.values import NoneType, whole_numbers

log = get_logger("datasets.sadt")

FILE_RE = re.compile(r"^s(\d+)_(\d{6})(?:_(\d+))?([a-z])\.set$")
"""prep_sadt.py:68: subject digits, yymmdd, optional part, m/n suffix."""
NATIVE_FS = 500.0
DUPLICATE_SUBJECT = 5
SAME_EEG_PAIR = ("s04_051130m.set", "s05_051120m.set")
"""prep_sadt.py:44-52: the two released files that hold the same EEG under two subject ids."""
DUPLICATE_NOTE = f"{SAME_EEG_PAIR[1]} holds the same EEG as {SAME_EEG_PAIR[0]}"
DEVIATION_EVENTS = ("251", "252")
RESPONSE_EVENT = "253"
NON_EEG_CHANNELS = ("VEHICLE POSITION",)
LABEL_NAMES = ("alert", "drowsy")
TARGETS = ("none", "reaction_time")
"""What the epochs may carry as a regression target."""
FACTS_FILE = "sadt_header_facts.json"
FACTS_FORMAT = 1


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    for key in ("subjects", "sessions"):
        if out[key] is not None:
            values = sorted(set(whole_numbers(f"dataset.{key}", out[key])))
            if not values:
                raise ValueError(f"dataset.{key} must not be an empty list; use null for all")
            out[key] = values
    return out


SADT_DOCS: dict[str, str] = {
    "subjects": (
        "SADT subject numbers to read (s01 is 1); null reads every subject on disk except 5, because "
        "s05_051120m.set holds the same EEG as s04_051130m.set under another id. Listing 5 reads it anyway with a "
        "warning, and the two files' manifest rows name each other. An empty list is rejected, and a subject not "
        "on disk stops planning."
    ),
    "sessions": (
        "Session numbers to read; each subject's recording dates are numbered from 1 in date order, and one file "
        "is read per date, the first by part, then m/n suffix, then name. null reads all sessions. An empty list "
        "is rejected, and a session number no selected subject has stops planning."
    ),
    "fs": (
        "Sampling rate in Hz of the epochs. The SADT files are recorded at 500 Hz; another rate resamples each "
        "whole recording with scipy.signal.resample_poly by the reduced ratio fs/500, whose up and down factors "
        "must not exceed 1000. trial_window_sec and epoch_sec must be whole numbers of samples at this rate."
    ),
    "epoch_sec": (
        "Length of each epoch in seconds; every trial window is cut into consecutive non-overlapping epochs of "
        "this length, so it must divide trial_window_sec and be a whole number of samples at fs."
    ),
    "trial_window_sec": (
        "Seconds of signal a lane-departure trial contributes: the window that ends at its deviation onset "
        "(event 251 or 252). A trial whose window would start before the recording or end after it is dropped "
        "after labelling. Must be a whole number of samples at fs."
    ),
    "rt_min_sec": (
        "Shortest valid reaction time in seconds. RT runs from the deviation onset to the response onset (event "
        "253); a trial with a shorter RT gets no label and is left out of the alert-RT percentile and of every "
        "global RT."
    ),
    "alert_percentile": (
        "Percentile, from 0 to 100 with numpy's linear method, of the session's valid RTs that sets its alert-RT, "
        "the reference both label thresholds scale."
    ),
    "global_window_sec": (
        "Seconds of history in a trial's global RT: the mean valid RT of the trials whose deviation onset lies "
        "at most this many seconds before the trial's own onset, the trial included. The first trials of a "
        "drive use the shorter history they have."
    ),
    "alert_factor": (
        "A trial is alert (label 0) when its RT and its global RT are both below alert_factor times the "
        "session's alert-RT. Must be positive and at most drowsy_factor."
    ),
    "drowsy_factor": (
        "A trial is drowsy (label 1) when its RT and its global RT are both above drowsy_factor times the "
        "session's alert-RT; a trial that is neither alert nor drowsy is left out. Must be at least alert_factor."
    ),
    "channel_names": CHANNEL_NAMES_DOC,
    "target": (
        "Continuous target the epochs carry for the regression task. The trials stay the labelled alert and "
        "drowsy ones either way, so a reaction_time target spans the two ends of the RT range, not the trials "
        "between them."
    ),
}

SADT_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "channel_names": CHANNEL_NAMES_CHOICE_DOCS,
    "target": {
        "none": "The epochs carry no regression target; the regression task refuses the dataset.",
        "reaction_time": (
            "Every epoch carries its trial's RT in seconds, (response - deviation) / native rate, a target "
            "declared at the trial level."
        ),
    },
}


@dataclass(frozen=True)
class _Recording:
    """One subject's date: the file read for it, and the other files of that date, which are not read."""

    subject: int
    session: int
    date: str
    file: str
    same_date: tuple[str, ...]


@dataclass(frozen=True)
class _Facts:
    """What a header says that labels and plans need: rate, length, channel labels and events."""

    srate: float
    pnts: int
    labels: tuple[str, ...]
    events: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class _Trials:
    """The labelled trials of a recording whose window fits, in event order."""

    trial_ids: np.ndarray
    labels: np.ndarray
    starts: np.ndarray
    alert_rt_sec: float | None
    rt_sec: np.ndarray


def lane_departures(events: Sequence[tuple[str, float]]) -> list[tuple[float, float]]:
    """(deviation latency, response latency) of every deviation immediately followed by a response."""
    return [
        (latency, events[i + 1][1])
        for i, (kind, latency) in enumerate(events[:-1])
        if kind in DEVIATION_EVENTS and events[i + 1][0] == RESPONSE_EVENT
    ]


def label_trials(
    onset: np.ndarray,
    rt: np.ndarray,
    fs: float,
    *,
    min_rt: float,
    alert_percentile: float,
    alert_factor: float,
    drowsy_factor: float,
    global_window_sec: float,
) -> tuple[np.ndarray, float | None]:
    """Per-trial label (0 alert, 1 drowsy, -1 left out) and the alert-RT: prep_sadt.py label_trials.

    onset is the 0-based deviation onset in samples at fs, rt in seconds.
    """
    rt = np.asarray(rt, dtype=np.float64)
    valid = rt >= min_rt
    labels = np.full(len(rt), -1, dtype=np.int64)
    if valid.sum() < 2:
        return labels, None
    alert_rt = float(np.percentile(rt[valid], alert_percentile))
    on_sec = np.asarray(onset, dtype=np.float64) / fs
    for i in np.flatnonzero(valid):
        window = valid & (on_sec >= on_sec[i] - global_window_sec) & (on_sec <= on_sec[i])
        global_rt = float(rt[window].mean())
        if rt[i] < alert_factor * alert_rt and global_rt < alert_factor * alert_rt:
            labels[i] = 0
        elif rt[i] > drowsy_factor * alert_rt and global_rt > drowsy_factor * alert_rt:
            labels[i] = 1
    return labels, alert_rt


@register(
    "dataset",
    "sadt",
    defaults={
        "subjects": None,
        "sessions": None,
        "fs": NATIVE_FS,
        "epoch_sec": 4.0,
        "trial_window_sec": 4.0,
        "rt_min_sec": 0.3,
        "alert_percentile": 5.0,
        "global_window_sec": 90.0,
        "alert_factor": 1.5,
        "drowsy_factor": 2.5,
        "channel_names": "modern",
        "target": "none",
    },
    types={"subjects": (list, NoneType), "sessions": (list, NoneType)},
    choices={"channel_names": CHANNEL_NAMINGS, "target": TARGETS},
    legacy={"target": "none"},
    canonical=_canonical,
    docs=SADT_DOCS,
    choice_docs=SADT_CHOICE_DOCS,
)
class SadtAdapter:
    """The SADT driving dataset: lane-departure trials labelled alert or drowsy from reaction times."""

    id = "sadt"
    identity_fields = ("sha256",)
    label_names = LABEL_NAMES

    def __init__(
        self,
        subjects: list[int] | None = None,
        sessions: list[int] | None = None,
        fs: float = NATIVE_FS,
        epoch_sec: float = 4.0,
        trial_window_sec: float = 4.0,
        rt_min_sec: float = 0.3,
        alert_percentile: float = 5.0,
        global_window_sec: float = 90.0,
        alert_factor: float = 1.5,
        drowsy_factor: float = 2.5,
        channel_names: str = "modern",
        target: str = "none",
    ) -> None:
        if target not in TARGETS:
            raise ValueError(f"target must be one of {', '.join(TARGETS)}, got {target!r}")
        self.target = str(target)
        self.fs = float(fs)
        if not self.fs > 0:
            raise ValueError(f"fs must be positive, got {fs}")
        try:
            resample_ratio(NATIVE_FS, self.fs)
        except CapabilityError as error:
            raise ValueError(str(error)) from None
        self.epoch_sec = float(epoch_sec)
        self.trial_window_sec = float(trial_window_sec)
        for name, seconds in (("trial_window_sec", self.trial_window_sec), ("epoch_sec", self.epoch_sec)):
            if not seconds > 0:
                raise ValueError(f"{name} must be positive, got {seconds}")
            # rtol=0: a relative tolerance at kHz rates would accept 2000.01 samples as 2000.
            if not np.isclose(seconds * self.fs, round(seconds * self.fs), rtol=0.0, atol=1e-6):
                raise ValueError(f"{name}={seconds} must be a whole number of samples at fs={self.fs} Hz")
        self.window_samples = int(round(self.trial_window_sec * self.fs))
        self.epoch_samples = int(round(self.epoch_sec * self.fs))
        if self.window_samples % self.epoch_samples:
            raise ValueError(
                f"epoch_sec={epoch_sec} must divide trial_window_sec={trial_window_sec}, so the window is cut into "
                "whole epochs"
            )
        self.epochs_per_trial = self.window_samples // self.epoch_samples
        self.rt_min_sec = float(rt_min_sec)
        if self.rt_min_sec < 0:
            raise ValueError(f"rt_min_sec must be at least 0, got {rt_min_sec}")
        self.alert_percentile = float(alert_percentile)
        if not 0 <= self.alert_percentile <= 100:
            raise ValueError(f"alert_percentile must be from 0 to 100, got {alert_percentile}")
        self.global_window_sec = float(global_window_sec)
        if self.global_window_sec < 0:
            raise ValueError(f"global_window_sec must be at least 0, got {global_window_sec}")
        self.alert_factor = float(alert_factor)
        self.drowsy_factor = float(drowsy_factor)
        if not self.alert_factor > 0:
            raise ValueError(f"alert_factor must be positive, got {alert_factor}")
        if self.alert_factor > self.drowsy_factor:
            raise ValueError(
                f"alert_factor={alert_factor} is above drowsy_factor={drowsy_factor}, so a trial could be both "
                "alert and drowsy; alert_factor must be at most drowsy_factor"
            )
        self.channel_names = checked_channel_naming(channel_names)
        self.subjects = None if subjects is None else tuple(int(s) for s in subjects)
        self.sessions = None if sessions is None else tuple(int(s) for s in sessions)
        for name, chosen in (("subjects", self.subjects), ("sessions", self.sessions)):
            if chosen == ():
                raise ValueError(f"{name} must not be an empty list; use None for all")
        self.hash_cache: HashCache = HashCache(None)
        self._memo: dict[tuple[str, int, int], _Facts] = {}
        self._store_path: Path | None = None
        self._store: dict[str, Any] = {}
        self._store_dirty = False

    def capabilities(self, root: Path | None) -> Capabilities:
        kept, warnings, ch_names = self._resolved(root)
        for warning in warnings:
            log.warning(warning)
        sessions_per_subject: dict[int, int] = {}
        for recording, _ in kept:
            sessions_per_subject[recording.subject] = sessions_per_subject.get(recording.subject, 0) + 1
        by_recording = {
            (recording.subject, recording.session): dict(zip(trials.trial_ids.tolist(), trials.labels.tolist()))
            for recording, trials in kept
        }
        return Capabilities(
            dataset_id=self.id,
            n_subjects=len(sessions_per_subject),
            sessions_per_subject=sessions_per_subject,
            session_ids=tuple(sorted({recording.session for recording, _ in kept})),
            label_level=LabelLevel.TRIAL,
            cross_day=True,
            ch_names=ch_names,
            fs=self.fs,
            label_names=LABEL_NAMES,
            hop_sec=self.epoch_sec,
            epoch_sec=self.epoch_sec,
            trial_ids=tuple(sorted(set().union(*(labels.keys() for labels in by_recording.values())))),
            min_epochs_per_trial=self.epochs_per_trial,
            max_epochs_per_trial=self.epochs_per_trial,
            recordings=tuple((recording.subject, recording.session) for recording, _ in kept),
            subjects=tuple(sorted(sessions_per_subject)),
            extras={"warnings": warnings, "trial_labels_by_recording": by_recording, "stream_gaps": True},
            trial_ids_by_recording={key: tuple(sorted(labels)) for key, labels in by_recording.items()},
            session_onset="exact",
            target_name=None if self.target == "none" else self.target,
            target_level=None if self.target == "none" else LabelLevel.TRIAL,
        )

    def manifest(self, root: Path | None) -> list[dict[str, Any]]:
        kept, _, _ = self._resolved(root)
        return [
            self._row(recording, file_sha256(Path(root) / recording.file, self.hash_cache))
            for recording, _ in kept
        ]

    def iter_recordings(
        self,
        root: Path | None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]:
        """One recording at a time; a file is 170 to 470 MB and parsing it takes about twice that in memory."""
        chosen, _ = self._selection(root)
        only_subjects = set(subjects) if subjects is not None else None
        only_sessions = set(sessions) if sessions is not None else None
        yielded = 0
        for recording in chosen:
            if only_subjects is not None and recording.subject not in only_subjects:
                continue
            if only_sessions is not None and recording.session not in only_sessions:
                continue
            epochs = self._load_recording(Path(root), recording)
            if epochs is not None:
                yield epochs
                yielded += 1
        if yielded == 0:
            raise CapabilityError(
                "the requested subject and session selection matches no SADT recording with a labelled trial"
            )

    def load(self, root: Path | None) -> EpochSet:
        return concat_epoch_sets(list(self.iter_recordings(root)))

    def _scan(self, root: Path | None) -> list[_Recording]:
        """Every subject's dates on disk, numbered from 1 in date order, with the file read for each."""
        expected = "SADT .set files (s<subject>_<yymmdd>[_<part>]<suffix>.set)"
        if root is None or not Path(root).is_dir():
            raise missing_data(root, expected, self.id)
        names = sorted(p.name for p in Path(root).iterdir() if p.suffix.lower() == ".set" and p.is_file())
        if not names:
            raise missing_data(root, expected, self.id)
        unparsed = [name for name in names if FILE_RE.match(name) is None]
        if unparsed:
            raise MissingDataError(
                f"{len(unparsed)} .set file(s) under {root} do not parse as s<subject>_<yymmdd>[_<part>]<suffix>.set: "
                f"{unparsed}; a file the adapter cannot place is refused rather than skipped"
            )
        dates: dict[int, dict[str, list[tuple[int, str, str]]]] = {}
        written: dict[int, str] = {}
        for name in names:
            digits, date, part, suffix = FILE_RE.match(name).groups()  # type: ignore[union-attr]
            subject = int(digits)
            if written.setdefault(subject, digits) != digits:
                raise MissingDataError(
                    f"{name} writes subject {digits} and another file writes it {written[subject]}; both would be "
                    f"read as subject {subject}"
                )
            dates.setdefault(subject, {}).setdefault(date, []).append((-1 if part is None else int(part), suffix, name))
        recordings: list[_Recording] = []
        for subject in sorted(dates):
            for session, date in enumerate(sorted(dates[subject]), start=1):
                files = [name for _, _, name in sorted(dates[subject][date])]
                recordings.append(_Recording(subject, session, date, files[0], tuple(files[1:])))
        return recordings

    def _selection(self, root: Path | None) -> tuple[list[_Recording], list[str]]:
        everything = self._scan(root)
        on_disk = sorted({recording.subject for recording in everything})
        warnings: list[str] = []
        if self.subjects is None:
            wanted = set(on_disk) - {DUPLICATE_SUBJECT}
        else:
            unknown = sorted(set(self.subjects) - set(on_disk))
            if unknown:
                raise CapabilityError(
                    f"dataset.subjects names subject(s) {unknown} that are not under {root}; present subjects are "
                    f"{on_disk}"
                )
            wanted = set(self.subjects)
            if DUPLICATE_SUBJECT in wanted:
                warnings.append(
                    f"dataset.subjects lists subject {DUPLICATE_SUBJECT} (s05), which is left out by default: "
                    f"{DUPLICATE_NOTE}, so the same drive enters under two subject ids; the manifest rows of the "
                    "two files name each other in same_eeg_files"
                )
        chosen = [recording for recording in everything if recording.subject in wanted]
        if self.sessions is not None:
            present = {recording.session for recording in chosen}
            unknown = sorted(set(self.sessions) - present)
            if unknown:
                raise CapabilityError(
                    f"dataset.sessions names session(s) {unknown}; the selected subjects have sessions "
                    f"{sorted(present)}"
                )
            chosen = [recording for recording in chosen if recording.session in self.sessions]
        return chosen, warnings

    def _resolved(self, root: Path | None) -> tuple[list[tuple[_Recording, _Trials]], list[str], tuple[str, ...]]:
        """The selected recordings that have a labelled trial, the plan warnings, and the channel names."""
        chosen, warnings = self._selection(root)
        kept: list[tuple[_Recording, _Trials]] = []
        empty: list[str] = []
        channels: dict[tuple[str, ...], str] = {}
        for recording in chosen:
            facts = self._facts(Path(root) / recording.file)
            trials = self._trials(facts, recording.file)
            if not len(trials.trial_ids):
                empty.append(recording.file)
                continue
            kept.append((recording, trials))
            channels.setdefault(self._channels(facts.labels)[1], recording.file)
        if empty:
            warnings.append(
                f"{len(empty)} selected SADT recording(s) have no labelled trial whose window fits and are left "
                f"out: {', '.join(empty)}"
            )
        if not kept:
            raise CapabilityError("no selected SADT recording has a labelled trial whose window fits in the recording")
        if len(channels) > 1:
            listed = "; ".join(f"{file}: {list(names)}" for names, file in channels.items())
            raise MissingDataError(f"the selected SADT recordings disagree on their channels: {listed}")
        self._flush_store()
        return kept, warnings, next(iter(channels))

    def _channels(self, labels: tuple[str, ...]) -> tuple[list[int], tuple[str, ...]]:
        """Rows of the EEG channels (every label but the non-EEG ones) and their names under channel_names."""
        rows = [i for i, name in enumerate(labels) if name.strip().upper() not in NON_EEG_CHANNELS]
        return rows, channel_names([labels[i] for i in rows], self.channel_names)

    def _trials(self, facts: _Facts, file: str) -> _Trials:
        pairs = np.asarray(lane_departures(facts.events), dtype=np.float64).reshape(-1, 2)
        onset = pairs[:, 0] - 1.0
        rt = (pairs[:, 1] - pairs[:, 0]) / facts.srate
        values, counts = np.unique(onset, return_counts=True)
        if (counts > 1).any():
            raise MissingDataError(
                f"{file}: duplicate deviation onset sample(s) {[int(v) for v in values[counts > 1]]}; the same window "
                "would enter twice as two trials"
            )
        backwards = np.flatnonzero(np.diff(onset) < 0)
        if len(backwards):
            first = int(backwards[0])
            raise MissingDataError(
                f"{file}: lane departures are not in time order in the event list (deviation {first + 2} starts at "
                f"sample {int(onset[first + 1])}, before deviation {first + 1} at sample {int(onset[first])}); trial "
                "ids number the events in list order, so they would not follow time"
            )
        labels, alert_rt = label_trials(
            onset, rt, facts.srate, min_rt=self.rt_min_sec, alert_percentile=self.alert_percentile,
            alert_factor=self.alert_factor, drowsy_factor=self.drowsy_factor,
            global_window_sec=self.global_window_sec,
        )
        up, down = resample_ratio(facts.srate, self.fs)
        ends = (onset.astype(np.int64) * up) // down
        starts = ends - self.window_samples
        length = -(-facts.pnts * up // down)
        keep = (labels >= 0) & (starts >= 0) & (ends <= length)
        return _Trials(np.flatnonzero(keep) + 1, labels[keep], starts[keep], alert_rt, rt[keep])

    def _facts(self, path: Path) -> _Facts:
        """A file's header facts: from this adapter's memory, the persistent store, or the header itself."""
        key = _stat_key(path)
        facts = self._memo.get(key)
        if facts is not None:
            return facts
        store = self._persistent_store()
        checksum = self.hash_cache.sha256(path) if store is not None else None
        if store is not None:
            entry = store.get(checksum)
            facts = _facts_from_json(entry)
            if facts is None and entry is not None:
                log.warning(
                    "SADT header facts %s hold a malformed entry for %s; its header is read again and the entry "
                    "rewritten", self._store_path, path.name,
                )
        if facts is None:
            facts = _facts_from_header(read_set_header(path))
            if store is not None:
                store[checksum] = _facts_to_json(facts)
                self._store_dirty = True
        self._memo[key] = facts
        return facts

    def _persistent_store(self) -> dict[str, Any] | None:
        """The header facts kept beside a persistent hash cache, or None when the hash cache is in memory."""
        hashes = getattr(self.hash_cache, "path", None)
        if hashes is None:
            return None
        target = Path(hashes).with_name(FACTS_FILE)
        if target != self._store_path:
            self._store_path, self._store, self._store_dirty = target, _read_store(target), False
        return self._store

    def _flush_store(self) -> None:
        if self._store_path is None or not self._store_dirty:
            return
        payload = json.dumps({"format": FACTS_FORMAT, "entries": self._store}).encode("utf-8")
        try:
            atomic_write_bytes(self._store_path, payload)
        except OSError as error:
            log.warning("SADT header facts %s cannot be written (%s); they stay in memory", self._store_path, error)
        self._store_dirty = False

    def _row(self, recording: _Recording, checksum: str) -> dict[str, Any]:
        return {
            "subject_id": recording.subject,
            "session_id": recording.session,
            "date": f"20{recording.date}",
            "file": recording.file,
            "sha256": checksum,
            "same_date_files": list(recording.same_date),
            "same_eeg_files": _same_eeg_files(recording.file),
        }

    def _load_recording(self, root: Path, recording: _Recording) -> EpochSet | None:
        path = root / recording.file
        # The key is taken before the read, so a file changed during it is keyed by a stat it no longer has.
        key = _stat_key(path)
        known = self._memo.get(key)
        if known is not None and not len(self._trials(known, recording.file).trial_ids):
            return None
        # One read: the checksum the row carries and the samples come from the same bytes. The bytes are let go
        # once parsed, so the peak stays at about twice the file (the parsed samples and their C-ordered copy).
        payload = _read_bytes(path)
        checksum = hashlib.sha256(payload).hexdigest()
        header = read_set_header(path, payload=payload)
        del payload
        facts = _facts_from_header(header)
        self._memo[key] = facts
        trials = self._trials(facts, recording.file)
        if not len(trials.trial_ids):
            return None
        rows, ch_names = self._channels(facts.labels)
        samples = read_set_data(header, release=True)
        up, down = resample_ratio(facts.srate, self.fs)
        if up != down:
            samples = resample(samples[rows], facts.srate, self.fs, axis=1)
            rows = list(range(len(rows)))
        positions = trials.starts[:, None] + np.arange(self.window_samples)
        windows = np.transpose(samples[:, positions], (1, 0, 2))[:, rows].astype(np.float64)
        n_trials, n_channels, n = len(trials.trial_ids), len(rows), self.epochs_per_trial
        x = windows.reshape(n_trials, n_channels, n, self.epoch_samples).transpose(0, 2, 1, 3)
        x = x.reshape(n_trials * n, n_channels, self.epoch_samples)
        trial_ids = np.repeat(trials.trial_ids, n)
        stem = Path(recording.file).stem
        index = EpochIndex(
            subject_id=np.full(len(x), recording.subject),
            session_id=np.full(len(x), recording.session),
            trial_id=trial_ids,
            label=np.repeat(trials.labels, n),
            onset_sec=np.tile(np.arange(n) * self.epoch_sec, n_trials),
            label_level=LabelLevel.TRIAL,
            fs=self.fs,
            label_names=LABEL_NAMES,
            hop_sec=self.epoch_sec,
            stimulus_id=np.array([f"{stem}/{trial}" for trial in trial_ids.tolist()], dtype=str),
            session_onset_sec=(
                np.repeat(trials.starts, n) + np.tile(np.arange(n) * self.epoch_samples, n_trials)
            ) / self.fs,
            target=None if self.target == "none" else np.repeat(trials.rt_sec, n),
            target_name=None if self.target == "none" else self.target,
        )
        meta = {
            "dataset_id": self.id,
            "recordings": [self._row(recording, checksum)],
            "resample": resample_record(facts.srate, self.fs),
            "alert_rt_sec": trials.alert_rt_sec,
        }
        return EpochSet(index=index, x=x, ch_names=ch_names, dataset_meta=meta)


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error


def _stat_key(path: Path) -> tuple[str, int, int]:
    """What a file's remembered header facts are kept against: its resolved path, size and modification time."""
    try:
        stat = path.stat()
    except OSError as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def _same_eeg_files(file: str) -> list[str]:
    """The other released files known to hold the same EEG as this one (prep_sadt.py:44-52)."""
    if file not in SAME_EEG_PAIR:
        return []
    return [name for name in SAME_EEG_PAIR if name != file]


def _facts_from_header(header: SetHeader) -> _Facts:
    return _Facts(srate=header.srate, pnts=header.pnts, labels=header.labels, events=header.events)


def _facts_to_json(facts: _Facts) -> dict[str, Any]:
    return {
        "srate": facts.srate, "pnts": facts.pnts, "labels": list(facts.labels),
        "events": [[kind, latency] for kind, latency in facts.events],
    }


def _facts_from_json(entry: Any) -> _Facts | None:
    """Stored facts, or None for a missing or malformed entry (which is then read from the header again).

    The caller logs a malformed entry, one that is present but does not parse.
    """
    try:
        return _Facts(
            srate=float(entry["srate"]), pnts=int(entry["pnts"]),
            labels=tuple(str(name) for name in entry["labels"]),
            events=tuple((str(kind), float(latency)) for kind, latency in entry["events"]),
        )
    except (TypeError, KeyError, ValueError):
        return None


def _read_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        log.warning("SADT header facts %s are unreadable (%s) and will be rebuilt", path, error)
        return {}
    if not isinstance(payload, dict) or payload.get("format") != FACTS_FORMAT or not isinstance(
        payload.get("entries"), dict
    ):
        log.warning("SADT header facts %s are not in format %s and will be rebuilt", path, FACTS_FORMAT)
        return {}
    return dict(payload["entries"])
