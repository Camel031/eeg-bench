"""M3CV: 95 subjects, thirteen tasks, released as pre-cut four-second epochs.

The M3CV biometrics release ships no continuous recording. Every epoch is its
own file, <EpochID>.mat, holding epoch_data: 65 rows by 1000 samples in single
precision, 64 EEG channels and a stimulus marker, four seconds at 250 Hz. The
rate is not stored in the files; 250 Hz is the distributed rate (1000 Hz is
the acquisition rate, which is not what is shipped). A label table beside each
folder, <Part>_Info.csv, gives every epoch's EpochID, SubjectID, Session, Task
and Usage. Three folders carry epochs: Enrollment (95 subjects, session 1),
Calibration (20 of them, session 2) and Testing (session 2 of all 95), and the
parts parameter picks which are read. Testing rows whose SubjectID is None are
the competition's hidden labels and are never read.

A recording is one subject's session, the Session column, pooled over the
chosen parts: with Testing chosen, a Calibration subject's session 2 holds its
Calibration and its Testing epochs. A trial is one task id within that
session, and its epochs are the shipped epochs of that task in EpochID order
(the ids are zero-padded, so text order is numeric order), each cut into
4.0 / epoch_sec consecutive epochs. The shipped epochs are not contiguous in
time, and EpochID order is not known to be recording order (a subject's tasks
interleave in it), so onset_sec is a position, not a time: piece k of the
trial's p-th shipped epoch starts at p * 4.0 + k * epoch_sec. The capabilities
declare extras["precut_epochs"] so that is visible before loading, and the plan
warns when a step whose output depends on the stream order or on a time window
along it (a smoother, a running baseline, a nonzero lag, a warmup, a
first-seconds calibration part) runs on them, but not for a whole-recording
statistic that ignores the order; session_onset_sec is unknown (NaN).
Every task is the same paradigm in every recording, so stimuli are declared
repeated and the stimulus id is the task id (the trial id as text). Not every
recording holds every task (with Testing chosen, some session-2 recordings
lack tasks), so capabilities.trial_ids_by_recording lists each recording's own
tasks from the label tables and the planning skeleton holds only those, and
n_trials_per_session is the task count every recording shares, or None when
they differ.

Labels: identity (the default) labels every epoch with its subject, at the
subject level, for verification and identification; task labels it with its
task id, at the trial level. Which paradigm each task id is has not been
published, so the classes are task numbers only. Classification on the
identity label is blocked by the shortcut check wherever a subject is on both
sides of the split, and on cross_subject every test subject is a class the
model never saw, so its accuracy is 0 (the run warns that each fold tests a
single class).

Channel names are not in the files. The 64 EEG names below, in row order,
are the list the earlier probe code's probe_stack.py restates from the competition's data
page; where that list came from has not been verified, so a montage that picks
channels by name relies on it. The 65th row, the marker, is dropped.

Resampling: a target fs other than 250 Hz resamples each shipped epoch with
resample_poly (datasets/signal.py), so four seconds must be a whole number of
samples at the target rate; dataset_meta["resample"] records the native rate
and the ratio.

The sessions are declared cross-day: the database description (Huang et al.,
NeuroImage 2022) has the 95 subjects repeat the experiment on a different day,
6 to 139 days after the first session (20 on average). The label tables only
number the sessions, so that is taken from the description, not from the files.

Checksums: a recording's manifest row carries one digest over its epoch
files, sorted by name, each entry the part, file name, size and sha256 taken
through the adapter's hash cache, and one digest over its rows of the label
tables. Loading reads each file once, outside that cache, hashes exactly those
bytes and parses them, so the row a recording carries describes the bytes that
were read, and a file changed after planning is refused. Negotiation reads only
the label tables and the folder listings, never an epoch file.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import struct
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, NamedTuple

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from eegbench.cache import HashCache
from eegbench.capabilities import Capabilities
from eegbench.datasets.base import concat_epoch_sets, file_sha256, missing_data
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
from eegbench.registry import register
from eegbench.spec.fingerprint import digest
from eegbench.values import NoneType, whole_numbers

PARTS = ("Enrollment", "Calibration", "Testing")
DEFAULT_PARTS = ("Enrollment", "Calibration")
LABELS = ("identity", "task")
NATIVE_FS = 250.0
SHIPPED_EPOCH_SEC = 4.0
SHIPPED_SAMPLES = 1000
TASK_IDS = tuple(range(1, 14))
TASK_NAMES = tuple(f"task{task}" for task in TASK_IDS)
INFO_COLUMNS = ("EpochID", "SubjectID", "Session", "Task", "Usage")
HIDDEN_SUBJECT = "None"
SUBJECT_RE = re.compile(r"^sub(\d+)$")
EPOCH_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
M3CV_CHANNELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "FC1",
    "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "FT9", "FT10", "TP9",
    "TP10", "F1", "F2", "C1", "C2", "P1", "P2", "AF3", "AF4", "FC3",
    "FC4", "CP3", "CP4", "PO3", "PO4", "F5", "F6", "C5", "C6", "P5",
    "P6", "AF7", "AF8", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "Fpz",
    "CPz", "POz", "Oz", "FCz", "Marker",
)
"""The rows of epoch_data, from the earlier probe code scripts/probe_stack.py:48-56 (provenance unverified)."""
EEG_CHANNELS = M3CV_CHANNELS[:64]
_MAT_ERRORS = (
    MatReadError, OSError, ValueError, TypeError, KeyError, IndexError, EOFError, NotImplementedError,
    struct.error, zlib.error,
)
"""What scipy raises on a file that is not a readable .mat; a truncated header raises IndexError."""


class _Entry(NamedTuple):
    """One labelled row of a label table: which file, whose, which session and which task."""

    part: str
    epoch_id: str
    subject: int
    subject_name: str
    session: int
    task: int
    usage: str

    @property
    def file(self) -> str:
        return f"{self.epoch_id}.mat"


def _checked_parts(parts: Iterable[Any]) -> tuple[str, ...]:
    """The chosen release folders in release order; unknown names and an empty list are refused."""
    given = list(parts)
    if not given:
        raise ValueError(f"dataset.parts must not be an empty list; name at least one of {', '.join(PARTS)}")
    unknown = [part for part in given if part not in PARTS]
    if unknown:
        raise ValueError(f"dataset.parts names {unknown}; the M3CV release has the parts {', '.join(PARTS)}")
    return tuple(part for part in PARTS if part in given)


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    if out["subjects"] is not None:
        values = sorted(set(whole_numbers("dataset.subjects", out["subjects"])))
        if not values:
            raise ValueError("dataset.subjects must not be an empty list; use null for all")
        out["subjects"] = values
    out["parts"] = list(_checked_parts(out["parts"]))
    return out


M3CV_DOCS: dict[str, str] = {
    "subjects": (
        "M3CV subject numbers to read, the number in the SubjectID (sub001 is 1); null reads every subject "
        "with labelled epochs in the chosen parts. An empty list is rejected, and a subject with no epoch in "
        "the chosen parts stops planning with an error."
    ),
    "parts": (
        "Release folders to read, any of Enrollment (95 subjects, session 1), Calibration (20 of them, "
        "session 2) and Testing (session 2 of all 95). Testing rows whose SubjectID is None, the hidden "
        "competition labels, are never read. Order and repeats do not matter; an empty list is rejected."
    ),
    "label": "What each epoch is labelled with: its subject, or the task id of its trial.",
    "epoch_sec": (
        "Length of each epoch in seconds. The release ships 4 s epochs, so this must divide 4.0 into a whole "
        "number of epochs (4.0, 2.0, 1.0 and so on); each shipped epoch is cut into consecutive epochs of "
        "this length, which must be a whole number of samples at fs."
    ),
    "fs": (
        "Sampling rate in Hz of the epochs. The files hold 250 Hz; another rate resamples each shipped 4 s "
        "epoch with resample_poly by the reduced ratio fs/250, whose up and down factors may not exceed 1000, "
        "and 4 s must be a whole number of samples at that rate."
    ),
    "channel_names": CHANNEL_NAMES_DOC,
}

M3CV_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "label": {
        "identity": (
            "The subject, at the subject level, named sub001 and so on for the selected subjects; meant for "
            "verification and identification tasks."
        ),
        "task": (
            "The task id 1 to 13, at the trial level, named task1 to task13; which paradigm each id is has "
            "not been published."
        ),
    },
    "channel_names": CHANNEL_NAMES_CHOICE_DOCS,
}


@register(
    "dataset",
    "m3cv",
    defaults={
        "subjects": None,
        "parts": list(DEFAULT_PARTS),
        "label": "identity",
        "epoch_sec": SHIPPED_EPOCH_SEC,
        "fs": NATIVE_FS,
        "channel_names": "modern",
    },
    types={"subjects": (list, NoneType), "parts": (list,)},
    choices={"label": LABELS, "channel_names": CHANNEL_NAMINGS},
    canonical=_canonical,
    docs=M3CV_DOCS,
    choice_docs=M3CV_CHOICE_DOCS,
)
class M3cvAdapter:
    """The M3CV biometrics release, read from its pre-cut four-second epoch files."""

    id = "m3cv"
    identity_fields = ("sha256", "info_sha256")

    def __init__(
        self,
        subjects: list[int] | None = None,
        parts: list[str] | tuple[str, ...] = DEFAULT_PARTS,
        label: str = "identity",
        epoch_sec: float = SHIPPED_EPOCH_SEC,
        fs: float = NATIVE_FS,
        channel_names: str = "modern",
    ) -> None:
        if label not in LABELS:
            raise ValueError(f"unknown label '{label}'; supported labels are: {', '.join(LABELS)}")
        self.subjects = None if subjects is None else tuple(int(s) for s in subjects)
        if self.subjects == ():
            raise ValueError("dataset.subjects must not be an empty list; use null for all")
        self.parts = _checked_parts(parts)
        self.label = label
        self.epoch_sec = float(epoch_sec)
        self.fs = float(fs)
        if self.epoch_sec <= 0:
            raise ValueError(f"epoch_sec must be positive, got {epoch_sec}")
        pieces = SHIPPED_EPOCH_SEC / self.epoch_sec
        if pieces < 1 or not np.isclose(pieces, round(pieces), rtol=0.0, atol=1e-9):
            raise ValueError(
                f"epoch_sec={epoch_sec} must divide the shipped {SHIPPED_EPOCH_SEC} s epochs into a whole number "
                "of epochs, such as 4.0, 2.0 or 1.0"
            )
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {fs}")
        try:
            resample_ratio(NATIVE_FS, self.fs)
        except CapabilityError as error:
            raise ValueError(str(error)) from None
        for what, seconds in (("a shipped 4.0 s epoch", SHIPPED_EPOCH_SEC), (f"epoch_sec={epoch_sec}", self.epoch_sec)):
            samples = seconds * self.fs
            if not np.isclose(samples, round(samples), rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"{what} is {samples:g} samples at fs={fs}; it must be a whole number of samples"
                )
        self.channel_names = checked_channel_naming(channel_names)
        self.hash_cache: HashCache = HashCache(None)

    @property
    def pieces(self) -> int:
        """Epochs cut from each shipped epoch."""
        return int(round(SHIPPED_EPOCH_SEC / self.epoch_sec))

    @property
    def samples_per_epoch(self) -> int:
        return int(round(self.epoch_sec * self.fs))

    @property
    def label_level(self) -> LabelLevel:
        return LabelLevel.SUBJECT if self.label == "identity" else LabelLevel.TRIAL

    @property
    def ch_names(self) -> tuple[str, ...]:
        return channel_names(EEG_CHANNELS, self.channel_names)

    def capabilities(self, root: Path | None) -> Capabilities:
        chosen = self._chosen(root)
        _check_files(Path(root), chosen)
        recordings = _by_recording(chosen)
        sessions_per_subject = Counter(subject for subject, _ in recordings)
        per_trial = [n * self.pieces for n in Counter((e.subject, e.session, e.task) for e in chosen).values()]
        trial_ids = tuple(sorted({entry.task for entry in chosen}))
        by_recording = {key: tuple(sorted({entry.task for entry in rows})) for key, rows in recordings.items()}
        counts = {len(tasks) for tasks in by_recording.values()}
        return Capabilities(
            dataset_id=self.id,
            n_subjects=len(sessions_per_subject),
            sessions_per_subject=dict(sorted(sessions_per_subject.items())),
            session_ids=tuple(sorted({session for _, session in recordings})),
            label_level=self.label_level,
            cross_day=True,
            ch_names=self.ch_names,
            fs=self.fs,
            label_names=_label_names(self.label, chosen),
            hop_sec=self.epoch_sec,
            epoch_sec=self.epoch_sec,
            n_trials_per_session=counts.pop() if len(counts) == 1 else None,
            trial_ids=trial_ids,
            min_epochs_per_trial=min(per_trial),
            max_epochs_per_trial=max(per_trial),
            trial_labels={task: task - 1 for task in trial_ids} if self.label == "task" else {},
            recordings=tuple(recordings),
            repeated_stimuli=True,
            subjects=tuple(sorted(sessions_per_subject)),
            # The walk over the whole release covers every subject of every part; a subset of the parts leaves
            # out recordings and trials it draws positions for, so it is not complete (the default parts included).
            extras={"precut_epochs": True, "complete_walk": self.subjects is None and self.parts == PARTS},
            trial_ids_by_recording=by_recording,
        )

    def manifest(self, root: Path | None) -> list[dict[str, Any]]:
        rows = []
        for (subject, session), entries in _by_recording(self._chosen(root)).items():
            files = []
            for entry in entries:
                path = Path(root) / entry.part / entry.file
                try:
                    files.append((entry, path.stat().st_size, file_sha256(path, self.hash_cache)))
                except OSError as error:
                    raise MissingDataError(f"{path} cannot be read: {error}") from error
            rows.append(_row(subject, session, files))
        return rows

    def iter_recordings(
        self,
        root: Path | None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]:
        """One recording at a time; a session of about 640 shipped epochs is about 0.33 GB in float64."""
        chosen = self._chosen(root)
        names = _label_names(self.label, chosen)
        only_subjects = set(subjects) if subjects is not None else None
        only_sessions = set(sessions) if sessions is not None else None
        yielded = 0
        for (subject, session), entries in _by_recording(chosen).items():
            if only_subjects is not None and subject not in only_subjects:
                continue
            if only_sessions is not None and session not in only_sessions:
                continue
            yield self._load_recording(Path(root), subject, session, entries, names)
            yielded += 1
        if yielded == 0:
            raise CapabilityError("the requested subject and session selection matches no recording")

    def load(self, root: Path | None) -> EpochSet:
        return concat_epoch_sets(list(self.iter_recordings(root)))

    def _chosen(self, root: Path | None) -> list[_Entry]:
        """The labelled rows of the chosen parts for the selected subjects, read from the label tables."""
        if root is None:
            raise missing_data(root, f"{self.parts[0]}_Info.csv", self.id)
        entries: list[_Entry] = []
        listed_in: dict[str, str] = {}
        written: dict[int, str] = {}
        for part in self.parts:
            info = Path(root) / f"{part}_Info.csv"
            if not info.is_file():
                raise missing_data(root, info.name, self.id)
            if not (Path(root) / part).is_dir():
                raise missing_data(root, f"{part}/", self.id)
            for entry in _read_info(info, part):
                if entry.epoch_id in listed_in:
                    raise MissingDataError(
                        f"EpochID {entry.epoch_id} is listed in {listed_in[entry.epoch_id]} and again in "
                        f"{info.name}; every epoch has one file"
                    )
                listed_in[entry.epoch_id] = info.name
                if written.setdefault(entry.subject, entry.subject_name) != entry.subject_name:
                    raise MissingDataError(
                        f"subject {entry.subject} is written both {written[entry.subject]!r} and "
                        f"{entry.subject_name!r} in the label tables, so the two cannot be told apart"
                    )
                entries.append(entry)
        if not entries:
            raise MissingDataError(f"the label tables of {', '.join(self.parts)} under {root} list no labelled epoch")
        if self.subjects is not None:
            unknown = sorted(set(self.subjects) - set(written))
            if unknown:
                raise CapabilityError(
                    f"dataset.subjects names subject(s) {unknown} that have no labelled epoch in "
                    f"{', '.join(self.parts)}; present subjects are {sorted(written)}"
                )
            entries = [entry for entry in entries if entry.subject in self.subjects]
        return entries

    def _load_recording(
        self, root: Path, subject: int, session: int, entries: list[_Entry], names: tuple[str, ...]
    ) -> EpochSet:
        shipped = np.empty((len(entries), len(EEG_CHANNELS), SHIPPED_SAMPLES), dtype=np.float64)
        files = []
        for row, entry in enumerate(entries):
            path = root / entry.part / entry.file
            payload = _read_bytes(path)
            shipped[row] = _epoch_data(payload, path)[: len(EEG_CHANNELS)]
            files.append((entry, len(payload), hashlib.sha256(payload).hexdigest()))
        waveform = resample(shipped, NATIVE_FS, self.fs, axis=-1)
        pieces = self.pieces
        x = (
            waveform.reshape(len(entries), len(EEG_CHANNELS), pieces, self.samples_per_epoch)
            .transpose(0, 2, 1, 3)
            .reshape(len(entries) * pieces, len(EEG_CHANNELS), self.samples_per_epoch)
        )
        tasks = np.array([entry.task for entry in entries], dtype=np.int64)
        first_of_task = {int(task): row for row, task in reversed(list(enumerate(tasks)))}
        positions = np.array([row - first_of_task[int(task)] for row, task in enumerate(tasks)], dtype=np.float64)
        trial = np.repeat(tasks, pieces)
        piece = np.tile(np.arange(pieces), len(entries))
        onset = np.repeat(positions, pieces) * SHIPPED_EPOCH_SEC + piece * self.epoch_sec
        if self.label == "task":
            label = trial - 1
        else:
            label = np.full(len(trial), names.index(entries[0].subject_name), dtype=np.int64)
        index = EpochIndex(
            subject_id=np.full(len(trial), subject),
            session_id=np.full(len(trial), session),
            trial_id=trial,
            label=label,
            onset_sec=onset,
            label_level=self.label_level,
            fs=self.fs,
            label_names=names,
            hop_sec=self.epoch_sec,
        )
        meta: dict[str, Any] = {
            "dataset_id": self.id,
            "recordings": [_row(subject, session, files)],
            "resample": resample_record(NATIVE_FS, self.fs),
        }
        return EpochSet(index=index, x=x, ch_names=self.ch_names, dataset_meta=meta)


def _read_info(path: Path, part: str) -> list[_Entry]:
    """The labelled rows of one label table; rows whose SubjectID is None are skipped."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise MissingDataError(f"{path} cannot be read as an M3CV label table: {error}") from error
    missing = [column for column in INFO_COLUMNS if column not in columns]
    if missing:
        raise MissingDataError(
            f"{path.name} lacks the column(s) {', '.join(missing)}; the M3CV label tables have "
            f"{', '.join(INFO_COLUMNS)}"
        )
    entries = []
    for line, row in enumerate(rows, start=2):
        subject_name = (row["SubjectID"] or "").strip()
        if subject_name == HIDDEN_SUBJECT:
            continue
        epoch_id = (row["EpochID"] or "").strip()
        match = SUBJECT_RE.match(subject_name)
        if match is None:
            raise MissingDataError(
                f"{path.name} line {line}: SubjectID {subject_name!r} is neither 'sub' followed by a number nor "
                f"{HIDDEN_SUBJECT} (a hidden label)"
            )
        if not EPOCH_ID_RE.match(epoch_id):
            raise MissingDataError(f"{path.name} line {line}: EpochID {epoch_id!r} is not a file name")
        try:
            session = int(row["Session"])
            task = int(row["Task"])
        except (TypeError, ValueError):
            raise MissingDataError(
                f"{path.name} line {line}: Session {row['Session']!r} and Task {row['Task']!r} must be whole numbers"
            ) from None
        if task not in TASK_IDS:
            raise MissingDataError(f"{path.name} line {line}: Task {task}; M3CV numbers its tasks 1 to 13")
        entries.append(
            _Entry(part, epoch_id, int(match.group(1)), subject_name, session, task, (row["Usage"] or "").strip())
        )
    return entries


def _by_recording(entries: list[_Entry]) -> dict[tuple[int, int], list[_Entry]]:
    """Each (subject, session)'s rows, trial by trial, each trial in EpochID order; recordings ascending."""
    grouped: dict[tuple[int, int], list[_Entry]] = {}
    for entry in entries:
        grouped.setdefault((entry.subject, entry.session), []).append(entry)
    return {
        key: sorted(grouped[key], key=lambda entry: (entry.task, entry.epoch_id)) for key in sorted(grouped)
    }


def _label_names(label: str, entries: list[_Entry]) -> tuple[str, ...]:
    if label == "task":
        return TASK_NAMES
    return tuple(name for _, name in sorted({(entry.subject, entry.subject_name) for entry in entries}))


def _check_files(root: Path, entries: list[_Entry]) -> None:
    """Refuse a listed epoch file that is not on disk, from one directory listing per part."""
    for part in PARTS:
        wanted = [entry.file for entry in entries if entry.part == part]
        if not wanted:
            continue
        folder = root / part
        try:
            with os.scandir(folder) as listing:
                present = {item.name for item in listing}
        except OSError as error:
            raise MissingDataError(f"{folder} cannot be listed: {error}") from error
        missing = [name for name in wanted if name not in present]
        if missing:
            more = " ..." if len(missing) > 5 else ""
            raise MissingDataError(
                f"{len(missing)} epoch file(s) that {part}_Info.csv lists are not in {folder}: "
                f"{', '.join(missing[:5])}{more}"
            )


def _row(subject: int, session: int, files: list[tuple[_Entry, int, str]]) -> dict[str, Any]:
    """A recording's manifest row: digests over its epoch files and over its label-table rows."""
    ordered = sorted(files, key=lambda item: item[0].epoch_id)
    entries = [entry for entry, _, _ in ordered]
    return {
        "subject_id": subject,
        "session_id": session,
        "subject": entries[0].subject_name,
        "parts": [part for part in PARTS if any(entry.part == part for entry in entries)],
        "n_files": len(entries),
        "tasks": sorted({entry.task for entry in entries}),
        "sha256": digest([[entry.part, entry.file, size, sha] for entry, size, sha in ordered], length=64),
        "info_sha256": digest(
            [[e.part, e.epoch_id, e.subject_name, e.session, e.task, e.usage] for e in entries], length=64
        ),
    }


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error


def _epoch_data(payload: bytes, path: Path) -> np.ndarray:
    """The (65, 1000) epoch_data array of one epoch file."""
    try:
        contents = loadmat(io.BytesIO(payload), variable_names=["epoch_data"])
    except _MAT_ERRORS as error:
        raise MissingDataError(f"{path} is not a readable .mat file: {error}") from error
    if "epoch_data" not in contents:
        raise MissingDataError(f"{path} holds no epoch_data variable")
    data = np.asarray(contents["epoch_data"])
    if data.shape != (len(M3CV_CHANNELS), SHIPPED_SAMPLES):
        raise MissingDataError(
            f"{path} holds epoch_data of shape {data.shape}; M3CV epochs are ({len(M3CV_CHANNELS)}, "
            f"{SHIPPED_SAMPLES}): 64 channels and a marker, four seconds at {NATIVE_FS:g} Hz"
        )
    return data
