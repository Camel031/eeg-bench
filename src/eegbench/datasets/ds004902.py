"""ds004902: resting EEG after a night of normal sleep and after a night of sleep deprivation.

The OpenNeuro release (Xiang et al. 2024, BIDS 1.8.0) holds 71 subjects, each
recorded eyes open on two days: ses-1 after normal sleep, ses-2 after sleep
deprivation. Only the eyes-open task is read. A recording is one (subject,
session) pair and holds a single trial, trial id 1, that covers the whole
resting recording; it is cut from its first sample into non-overlapping epochs
of epoch_sec, and the samples of a last partial epoch are dropped. The label is
the session's sleep state (NormalSleep 0 for ses-1, SleepDeprived 1 for ses-2)
at the session level, so within a subject the state is the session: a split has
to hold out whole subjects to measure it, and the plan refuses one that tests
single sessions. Each epoch's stimulus id is the state name; a resting
recording has no stimulus, so the condition stands in for one, and the same id
recurs in every subject's recording of that session.

Within a subject the state is also perfectly confounded with the visit, and the
visits were counterbalanced across subjects: participants.tsv says in
SessionOrder whether the normal-sleep visit came first (NS->SD) or second
(SD->NS). Each manifest row carries that chronological visit number (1 or 2)
as "visit", and capabilities.extras["visits"] maps each selected (subject,
session) to it, so a control that needs the time order can read it; a subject
whose SessionOrder cell is neither (n/a, empty, or no row) gets None. The file
is read as utf-8-sig, which drops a byte-order mark when there is one and reads
a file without one unchanged, and the csv reader takes CRLF line ends as it
takes LF, so the copy on this machine (CRLF, no BOM) and a copy with a BOM read
the same.

Files are EEGLAB .set headers with the samples in a .fdt beside them, read with
the scipy-only EEGLAB reader. Most run at 500 Hz, the rate the sidecars
declare, which is the default fs; a few ses-2 files run at 5000 Hz. Every file
is resampled from its own rate to fs with resample_poly by the reduced ratio
(5000 Hz to 500 Hz is 1:10, as the reference preparation did), before
epoching, and dataset_meta["resample"] records the file's rate and the ratio.
The release stores its 61 channels (modern 10-10 names, online reference FCz,
which is not a channel) in one of two orders; every recording is put into the
order of CHANNELS, and a file whose labels are not exactly those 61 is refused.
channel_names is accepted for uniformity with the other adapters: the names
are modern already, so modern renames nothing here.

In the release as downloaded, the ses-2 .fdt files of subjects 1, 28 and 44
are shorter than their headers declare (checked on disk: 27805326 of 36600000,
29409500 of 36600000 and 288986576 of 366000000 bytes). The capabilities
compare each selected .fdt's size with nbchan * pnts * 4 from the header, so a
truncated file is refused before loading, naming it; the default subject list
leaves those three subjects out, and the refusal suggests doing the same.

Some files carry EEGLAB boundary events. Two mark a restart of the recorder
inside the recording (sub-51 ses-2 at sample 8481, sub-52 ses-2 at 2111).
Epochs are cut across them regardless, as the reference preparation did, so
each of those recordings holds one epoch that joins two segments.

session_onset_sec equals onset_sec, the epoch's start in seconds from the
file's first sample, and capabilities.session_onset is exact, which counts
recorded time only. In the two recordings with a restart, the time after it
therefore runs on without the pause, which the file does not record, so there
it trails clock time by the unknown length of that pause.

A header that declares epoched data (trials > 1) is refused while planning,
naming the file, even when its .fdt holds exactly those trials.

Checksums: the manifest hashes each .set and .fdt through the adapter's hash
cache. It takes each .fdt's name from what capabilities read of the same
unchanged .set (kept against its path, size and modification time), so a plan
parses each header once. Loading reads each file outside that cache and
hashes the bytes it read; the samples are parsed from those same .fdt bytes
(the small .set is parsed from a second read), so the manifest row a
recording carries describes the data it yields and a file changed after
planning is refused.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from eegbench.cache import HashCache
from eegbench.capabilities import Capabilities
from eegbench.datasets.base import concat_epoch_sets, file_sha256, missing_data
from eegbench.datasets.eeglab import (
    SetHeader,
    expected_fdt_bytes,
    fdt_path,
    fdt_size_problem,
    read_set_data,
    read_set_header,
)
from eegbench.datasets.sadt import _stat_key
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
from eegbench.values import NoneType, whole_numbers

TASK = "eyesopen"
PARTICIPANTS = "participants.tsv"
SESSIONS = (1, 2)
STATE_NAMES = ("NormalSleep", "SleepDeprived")
"""Label names, indexed by session - 1: ses-1 is the normal-sleep visit, ses-2 the sleep-deprived one."""
NATIVE_FS = 500.0
TRIAL_ID = 1
TRUNCATED_SUBJECTS = (1, 28, 44)
"""Subjects whose ses-2 .fdt is shorter than its header declares in the release."""
RELEASE_SUBJECTS = tuple(range(1, 72))
DEFAULT_SUBJECTS = tuple(s for s in RELEASE_SUBJECTS if s not in TRUNCATED_SUBJECTS)
CHANNELS = (
    "Fp1", "AF3", "AF7", "Fz", "F1", "F3", "F5", "F7", "FC1", "FC3", "FC5", "FT7", "Cz", "C1", "C3", "C5",
    "T7", "CP1", "CP3", "CP5", "TP7", "TP9", "Pz", "P1", "P3", "P5", "P7", "PO3", "PO7", "Oz", "O1", "Fpz",
    "Fp2", "AF4", "AF8", "F2", "F4", "F6", "F8", "FC2", "FC4", "FC6", "FT8", "C2", "C4", "C6", "T8", "CPz",
    "CP2", "CP4", "CP6", "TP8", "TP10", "P2", "P4", "P6", "P8", "POz", "PO4", "PO8", "O2",
)
"""The 61 channels in the order most of the release's files store them; every recording is put in this order."""
SUBJECT_DIR_RE = re.compile(r"^sub-(\d+)$")


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    for key in ("subjects", "sessions"):
        if out[key] is not None:
            values = sorted(set(whole_numbers(f"dataset.{key}", out[key])))
            if not values:
                raise ValueError(f"dataset.{key} must not be an empty list; use null for all")
            out[key] = values
    return out


DS004902_DOCS: dict[str, str] = {
    "subjects": (
        "Subject numbers to read (sub-01 is 1). The default is all 71 of the release except 1, 28 and 44, "
        "whose ses-2 .fdt files are truncated, which stops planning when selected. null reads every subject "
        "on disk. An empty list is rejected, and a subject not on disk stops planning."
    ),
    "sessions": (
        "Sessions to read: 1 is the normal-sleep visit (label NormalSleep), 2 the sleep-deprived visit "
        "(label SleepDeprived). null reads both. An empty list, or any number other than 1 or 2, is rejected."
    ),
    "epoch_sec": (
        "Length of each epoch in seconds; each recording is one trial cut from its first sample into "
        "non-overlapping epochs of this length, and a last partial epoch is dropped. Must be positive and a "
        "whole number of samples at fs."
    ),
    "fs": (
        "Sampling rate in Hz the epochs are delivered at. Each file is resampled from its own rate (500 Hz for "
        "most, 5000 Hz for a few) with resample_poly by the reduced ratio fs / rate, whose up and down factors "
        "may not exceed 1000. Must be positive."
    ),
    "channel_names": CHANNEL_NAMES_DOC,
}

DS004902_CHOICE_DOCS: dict[str, dict[Any, str]] = {"channel_names": CHANNEL_NAMES_CHOICE_DOCS}


@register(
    "dataset",
    "ds004902",
    defaults={
        "subjects": list(DEFAULT_SUBJECTS),
        "sessions": None,
        "epoch_sec": 4.0,
        "fs": NATIVE_FS,
        "channel_names": "modern",
    },
    types={
        "subjects": (list, NoneType),
        "sessions": (list, NoneType),
    },
    choices={"channel_names": CHANNEL_NAMINGS},
    canonical=_canonical,
    docs=DS004902_DOCS,
    choice_docs=DS004902_CHOICE_DOCS,
)
class Ds004902Adapter:
    """ds004902 resting EEG, one trial per session, labelled normal sleep or sleep deprived."""

    id = "ds004902"
    label_names = STATE_NAMES
    identity_fields = ("sha256",)

    def __init__(
        self,
        subjects: list[int] | tuple[int, ...] | None = DEFAULT_SUBJECTS,
        sessions: list[int] | None = None,
        epoch_sec: float = 4.0,
        fs: float = NATIVE_FS,
        channel_names: str = "modern",
    ) -> None:
        self.subjects = tuple(int(s) for s in subjects) if subjects is not None else None
        self.sessions = tuple(int(s) for s in sessions) if sessions is not None else None
        if self.subjects is not None and (not self.subjects or min(self.subjects) < 1):
            raise ValueError(f"dataset.subjects must list subject numbers from 1, got {list(self.subjects)}")
        if self.sessions is not None and (not self.sessions or not set(self.sessions) <= set(SESSIONS)):
            raise ValueError(
                f"dataset.sessions must list 1 (normal sleep) and/or 2 (sleep deprived), got {list(self.sessions)}"
            )
        self.fs = float(fs)
        if not (math.isfinite(self.fs) and self.fs > 0):
            raise ValueError(f"fs must be a positive sampling rate in Hz, got {fs}")
        self.epoch_sec = float(epoch_sec)
        # rtol=0: a relative tolerance at kHz rates would accept 1000.005 samples as 1000.
        if self.epoch_sec <= 0 or not np.isclose(
            self.epoch_sec * self.fs, round(self.epoch_sec * self.fs), rtol=0.0, atol=1e-6
        ):
            raise ValueError(f"epoch_sec={epoch_sec} must be a positive whole number of samples at {self.fs} Hz")
        self.channel_names = checked_channel_naming(channel_names)
        self.hash_cache: HashCache = HashCache(None)
        self._fdts: dict[tuple[str, int, int], Path | None] = {}
        """The .fdt each .set header named when capabilities read it, kept against the .set's path, size and
        modification time, so the manifest of the same plan does not parse the header again."""

    @property
    def samples_per_epoch(self) -> int:
        return int(round(self.epoch_sec * self.fs))

    def capabilities(self, root: Path | None) -> Capabilities:
        chosen, visits = self._selection(root)
        truncated: list[str] = []
        truncated_subjects: set[int] = set()
        lengths: list[int] = []
        for subject, session, path in chosen:
            # The key is taken before the read, so a file changed during it is keyed by a stat it no longer has.
            key = _stat_key(path)
            header = read_set_header(path, require_events=False)
            self._channel_order(header)
            n_epochs = self._epochs_in(header)
            problem = fdt_size_problem(header)
            if problem is not None:
                truncated.append(problem)
                truncated_subjects.add(subject)
            else:
                self._fdts[key] = fdt_path(header)
            lengths.append(n_epochs)
        if truncated:
            details = "\n  ".join(truncated)
            raise CapabilityError(
                f"dataset ds004902: {len(truncated)} selected .fdt file(s) are truncated (their size is not the one "
                f"their header declares), so those recordings cannot be read in full:\n  {details}\n"
                f"Leave subject(s) {sorted(truncated_subjects)} out of dataset.subjects (the default list does), "
                "or select only complete sessions with dataset.sessions"
            )
        sessions_per_subject: dict[int, int] = {}
        for subject, _, _ in chosen:
            sessions_per_subject[subject] = sessions_per_subject.get(subject, 0) + 1
        return Capabilities(
            dataset_id=self.id,
            n_subjects=len(sessions_per_subject),
            sessions_per_subject=sessions_per_subject,
            session_ids=tuple(sorted({session for _, session, _ in chosen})),
            label_level=LabelLevel.SESSION,
            cross_day=True,
            ch_names=self._ch_names,
            fs=self.fs,
            label_names=STATE_NAMES,
            hop_sec=self.epoch_sec,
            epoch_sec=self.epoch_sec,
            n_trials_per_session=1,
            trial_ids=(TRIAL_ID,),
            min_epochs_per_trial=min(lengths),
            max_epochs_per_trial=max(lengths),
            recordings=tuple((subject, session) for subject, session, _ in chosen),
            repeated_stimuli=True,
            subjects=tuple(sorted(sessions_per_subject)),
            extras={"visits": {(subject, session): visits[(subject, session)] for subject, session, _ in chosen}},
            trial_ids_by_recording={(subject, session): (TRIAL_ID,) for subject, session, _ in chosen},
            session_onset="exact",
        )

    def manifest(self, root: Path | None) -> list[dict[str, Any]]:
        chosen, visits = self._selection(root)
        rows = []
        for subject, session, path in chosen:
            key = _stat_key(path)
            fdt = self._fdts.get(key)
            if key not in self._fdts or (fdt is not None and not fdt.is_file()):
                # Not read by capabilities, or its .fdt is gone since: the header says where to look, and why not.
                fdt = fdt_path(read_set_header(path, require_events=False))
            rows.append(self._row(
                subject, session, visits[(subject, session)], path, fdt,
                file_sha256(path, self.hash_cache),
                file_sha256(fdt, self.hash_cache) if fdt is not None else None,
            ))
        return rows

    def iter_recordings(
        self,
        root: Path | None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]:
        """One recording at a time; a 5000 Hz file holds about 0.37 GB of float32 samples before resampling."""
        chosen, visits = self._selection(root)
        only_subjects = set(subjects) if subjects is not None else None
        only_sessions = set(sessions) if sessions is not None else None
        yielded = 0
        for subject, session, path in chosen:
            if only_subjects is not None and subject not in only_subjects:
                continue
            if only_sessions is not None and session not in only_sessions:
                continue
            yield self._load_recording(subject, session, visits[(subject, session)], path)
            yielded += 1
        if yielded == 0:
            raise CapabilityError("the requested subject and session selection matches no recording")

    def load(self, root: Path | None) -> EpochSet:
        return concat_epoch_sets(list(self.iter_recordings(root)))

    @property
    def _ch_names(self) -> tuple[str, ...]:
        return channel_names(CHANNELS, self.channel_names)

    def _selection(
        self, root: Path | None
    ) -> tuple[list[tuple[int, int, Path]], dict[tuple[int, int], int | None]]:
        """The selected (subject, session, .set path) in ascending order, and each recording's visit number."""
        on_disk = self._recordings(root)
        present = {subject for subject, _, _ in on_disk}
        if self.subjects is not None:
            unknown = sorted(set(self.subjects) - present)
            if unknown:
                raise CapabilityError(
                    f"dataset.subjects names subject(s) {unknown} that are not under {root}; present subjects are "
                    f"{sorted(present)}"
                )
        chosen = [
            (subject, session, path)
            for subject, session, path in on_disk
            if (self.subjects is None or subject in self.subjects)
            and (self.sessions is None or session in self.sessions)
        ]
        if self.sessions is not None:
            found = {session for _, session, _ in chosen}
            missing = sorted(set(self.sessions) - found)
            if missing:
                raise CapabilityError(
                    f"dataset.sessions names session(s) {missing}, which no selected subject has on disk"
                )
        if not chosen:
            raise CapabilityError("the dataset.subjects and dataset.sessions selection matches no recording")
        orders = _session_orders(Path(root) / PARTICIPANTS)
        visits = {
            (subject, session): _visit(orders.get(subject), session) for subject, session, _ in chosen
        }
        return chosen, visits

    def _recordings(self, root: Path | None) -> list[tuple[int, int, Path]]:
        expected = f"{PARTICIPANTS} and sub-<NN>/ses-<1|2>/eeg/*_task-{TASK}_eeg.set"
        if root is None or not Path(root).is_dir():
            raise missing_data(root, expected, self.id)
        if not (Path(root) / PARTICIPANTS).is_file():
            raise missing_data(root, PARTICIPANTS, self.id)
        folders: dict[int, str] = {}
        out: list[tuple[int, int, Path]] = []
        for folder in sorted(Path(root).iterdir()):
            match = SUBJECT_DIR_RE.match(folder.name)
            if not match or not folder.is_dir():
                continue
            subject = int(match.group(1))
            if subject in folders:
                raise MissingDataError(
                    f"{folder.name} and {folders[subject]} under {root} both read as subject {subject}"
                )
            folders[subject] = folder.name
            for session in SESSIONS:
                path = folder / f"ses-{session}" / "eeg" / f"{folder.name}_ses-{session}_task-{TASK}_eeg.set"
                if path.is_file():
                    out.append((subject, session, path))
        if not out:
            raise missing_data(root, expected, self.id)
        return sorted(out)

    def _channel_order(self, header: SetHeader) -> list[int]:
        """Positions of CHANNELS in the file, after channel_names; MissingDataError unless the labels are those 61."""
        labels = channel_names(header.labels, self.channel_names)
        wanted = self._ch_names
        if len(set(labels)) != len(labels) or set(labels) != set(wanted):
            extra = sorted(set(labels) - set(wanted))
            absent = sorted(set(wanted) - set(labels))
            raise MissingDataError(
                f"{header.path}: the channels are not the {len(wanted)} of ds004902; extra {extra}, missing "
                f"{absent}, {len(labels)} labels for {len(set(labels))} names"
            )
        return [labels.index(name) for name in wanted]

    def _epochs_in(self, header: SetHeader) -> int:
        """Whole epochs the recording holds at fs, from pnts and srate alone; epoched data is refused.

        _samples reads the .fdt itself rather than through read_set_data, so
        the reader's trials > 1 refusal is repeated here, where planning and
        loading both pass, before any sample is read.
        """
        if header.trials > 1:
            raise MissingDataError(f"{header.path}: epoched data (trials={header.trials}) is not supported")
        up, down = resample_ratio(header.srate, self.fs)
        samples = -(-header.pnts * up // down)
        n_epochs = samples // self.samples_per_epoch
        if n_epochs < 1:
            raise CapabilityError(
                f"{header.path.name} holds {header.pnts / header.srate:g} s, shorter than one epoch of "
                f"{self.epoch_sec} s"
            )
        return n_epochs

    def _row(
        self,
        subject: int,
        session: int,
        visit: int | None,
        path: Path,
        fdt: Path | None,
        sha: str,
        fdt_sha: str | None,
    ) -> dict[str, Any]:
        return {
            "subject_id": subject,
            "session_id": session,
            "state": STATE_NAMES[session - 1],
            "visit": visit,
            "file": path.name,
            "sha256": sha,
            "fdt_file": fdt.name if fdt is not None else None,
            "fdt_sha256": fdt_sha,
        }

    def _load_recording(self, subject: int, session: int, visit: int | None, path: Path) -> EpochSet:
        set_bytes = _read_bytes(path)
        header = read_set_header(path, require_events=False)
        order = self._channel_order(header)
        n_epochs = self._epochs_in(header)
        samples, fdt, fdt_sha = _samples(header)
        x = resample(samples, header.srate, self.fs, axis=-1)[order]
        del samples
        width = self.samples_per_epoch
        x = np.ascontiguousarray(
            x[:, : n_epochs * width].reshape(len(order), n_epochs, width).transpose(1, 0, 2)
        )
        onsets = np.arange(n_epochs) * self.epoch_sec
        index = EpochIndex(
            subject_id=np.full(n_epochs, subject),
            session_id=np.full(n_epochs, session),
            trial_id=np.full(n_epochs, TRIAL_ID),
            label=np.full(n_epochs, session - 1),
            onset_sec=onsets,
            label_level=LabelLevel.SESSION,
            fs=self.fs,
            label_names=STATE_NAMES,
            hop_sec=self.epoch_sec,
            stimulus_id=np.full(n_epochs, STATE_NAMES[session - 1]),
            session_onset_sec=onsets,
        )
        row = self._row(subject, session, visit, path, fdt, hashlib.sha256(set_bytes).hexdigest(), fdt_sha)
        meta = {
            "dataset_id": self.id,
            "recordings": [row],
            "resample": resample_record(header.srate, self.fs),
        }
        return EpochSet(index=index, x=x, ch_names=self._ch_names, dataset_meta=meta)


def _samples(header: SetHeader) -> tuple[np.ndarray, Path | None, str | None]:
    """(nbchan, pnts) samples, the .fdt they came from and its checksum, reading the .fdt once."""
    fdt = fdt_path(header)
    if fdt is None:
        return read_set_data(header, release=True), None, None
    problem = fdt_size_problem(header)
    if problem is not None:
        raise MissingDataError(problem)
    payload = _read_bytes(fdt)
    if len(payload) != expected_fdt_bytes(header):
        raise MissingDataError(
            f"{header.path}: {fdt} has {len(payload)} bytes, header implies {expected_fdt_bytes(header)}"
        )
    # EEGLAB writes the .fdt sample-major, as the reader's read_set_data does.
    samples = np.frombuffer(payload, dtype="<f4").reshape(header.pnts, header.nbchan).T
    return samples, fdt, hashlib.sha256(payload).hexdigest()


def _session_orders(path: Path) -> dict[int, str]:
    """SessionOrder per subject number from participants.tsv."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t")
    columns = list(reader.fieldnames or [])
    if "participant_id" not in columns or "SessionOrder" not in columns:
        raise MissingDataError(f"{path}: expected columns participant_id and SessionOrder, found {columns}")
    orders: dict[int, str] = {}
    for row in reader:
        match = SUBJECT_DIR_RE.match(str(row.get("participant_id") or "").strip())
        if match:
            orders[int(match.group(1))] = str(row.get("SessionOrder") or "")
    return orders


def _visit(order: str | None, session: int) -> int | None:
    """Chronological visit (1 or 2) of a session from its SessionOrder cell, or None when the cell says neither."""
    text = (order or "").strip().upper()
    if text.startswith("NS"):
        return session
    if text.startswith("SD"):
        return 3 - session
    return None


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error
