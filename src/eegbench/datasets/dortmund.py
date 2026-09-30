"""The Dortmund Vital Study (OpenNeuro ds005385): resting EEG in two sessions about five years apart.

Recordings. The release is laid out like BIDS: <root>/sub-XXX/ses-N/eeg/ holds
one EDF file per resting block, sub-XXX_ses-N_task-<EyesClosed|EyesOpen>_acq-
<pre|post>_eeg.edf, beside sidecars this adapter does not read. A recording is
one (subject, session); the subject number is the one in the folder name
(sub-001 is 1) and the session number the one in ses-N, so a missing session
renumbers nothing. Only subject folders on disk are listed; participants.tsv
rows without a folder are ignored and counted in dataset_meta["participants"].
The copy this adapter was written against holds 358 of the 608 participants:
208 with both sessions and all three blocks in each, 150 with only the first
session's eyes-closed pre block.

Trials. Each requested block is one trial with a fixed id whatever the tasks
parameter lists (EyesClosed_pre 1, EyesOpen_pre 2, EyesClosed_post 3), and its
stimulus id is the block name. The same blocks recur in every session in the
same trial order, so repeated_stimuli is declared. Pre and post are before and
after a battery of neurocognitive tests of about two hours; the order of the
two pre blocks within a session is not documented, so trial ids claim no time
order. A session lacking a requested block keeps its other blocks and the
missing trial is dropped; a session holding none of them is not a recording.
Every selected subject lacking a selected session or block is listed in
capabilities.extras["incomplete_subjects"], which the plan reports as a
warning. A subject left with one session is then handled by the protocol's
short_subjects policy; a recording short of blocks has fewer epochs, which a
protocol's min_epochs_per_cell catches when the loaded data is split.
capabilities.trial_ids_by_recording lists the blocks each recording holds, so
the planning skeleton holds only those, and n_trials_per_session is the block
count every recording shares, or None when they differ (as for M3CV). A
recording's blocks are separate files streamed back to back in trial id
order, which is not a time order, and the post block comes about two hours
after the pre blocks; whenever a selected recording holds more than one block,
capabilities.extras["stream_gaps"] is declared, so the plan names every step
that carries state across trials (as for SADT).

Labels. eye_state (EyesClosed 0, EyesOpen 1) is a property of the block, so
the label level is trial: a block is a trial. sex (F 0, M 1), age (classes
from age_bins) and identity (class k is the k-th selected subject, named by
its folder) are properties of the subject, so the label level is subject.
sex and age are read from participants.tsv, whose checksum then enters every
manifest row; a selected subject without a row, a sex other than F or M, an age
that is not a number, or age_bins that leave a class without subjects is
refused while planning, and so is a participants.tsv that does not parse (no
participant_id column, a participant listed twice, text the csv module
refuses). eye_state and identity do not read it: for them it is parsed only
for the row counts in dataset_meta["participants"], and a file that does not
parse is a plan warning (capabilities.extras["warnings"]) with those counts
null, not a refusal, logged once per adapter rather than once per recording.
identity is meant for the verification and identification tasks, which
compare subjects and ignore the label. Under
classification the shortcut check refuses any protocol that keeps a subject on
both sides of a split, and a cross-subject protocol never trains the class of
the subject it tests, so every fold tests a single unseen class and the
accuracy is 0.

Samples. Every file holds 64 EEG channels at 1000 Hz and a 65th signal,
Status, a trigger track that is not EEG and is never read. Channels are read
by label into the fixed order CHANNELS, because the stored order is not the
same in every file (sub-075 session 1 stores Fp2 before Fp1); a file lacking
one of them is refused while planning, and so is an EDF+D (discontinuous)
file, a file whose EEG channels differ in unit or rate, and a selection whose
blocks store their EEG in different units (samples keep each file's unit; all
1398 local files are plain EDF in uV). Each block is resampled whole to fs
with resample_poly, trim_sec is dropped at both ends, and the rest is cut into
non-overlapping epochs of epoch_sec from its start; a last partial epoch is
dropped. onset_sec counts from the start of the kept part, so the first epoch
of every block is at 0 and its time in the file is trim_sec + onset_sec.
session_onset_sec is NaN: the files do not say when a block started within the
session (all 1398 local files carry the EDF start date 22.05.24, both sessions
included, so the start time records the conversion), and only the onset within
the block is known. capabilities.session_onset is None accordingly, so the
session_time features are refused on this dataset.

Capabilities read file names and EDF headers only; the header's record count
gives each block's length. Checksums: the manifest goes through the adapter's
hash cache; loading a recording reads each file once, outside that cache,
hashes those bytes and parses the header and samples from them, so the row a
recording carries describes the bytes it was read from, and a file changed
after planning is refused by the runner. A loading pass reads, hashes and
counts participants.tsv once, not once per recording.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from eegbench.cache import HashCache
from eegbench.capabilities import Capabilities
from eegbench.datasets.base import concat_epoch_sets, file_sha256, missing_data
from eegbench.datasets.edf import EdfHeader, read_edf_data, read_edf_header
from eegbench.datasets.signal import (
    CHANNEL_NAMES_CHOICE_DOCS,
    CHANNEL_NAMES_DOC,
    CHANNEL_NAMINGS,
    checked_channel_naming,
    resample,
    resample_ratio,
    resample_record,
)
from eegbench.datasets.signal import channel_names as named_channels
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.errors import CapabilityError, MissingDataError
from eegbench.logs import get_logger
from eegbench.registry import register
from eegbench.values import NoneType, whole_numbers

log = get_logger("datasets.dortmund")

NATIVE_FS = 1000.0
"""The sampling rate of every file in the release; each file's own header rate is what gets resampled."""
TASKS = ("EyesClosed_pre", "EyesOpen_pre", "EyesClosed_post")
TRIAL_IDS = {"EyesClosed_pre": 1, "EyesOpen_pre": 2, "EyesClosed_post": 3}
FILE_ENTITIES = {
    "EyesClosed_pre": ("EyesClosed", "pre"),
    "EyesOpen_pre": ("EyesOpen", "pre"),
    "EyesClosed_post": ("EyesClosed", "post"),
}
"""The BIDS task and acq entities of each block's file name."""
EYE_STATE_NAMES = ("EyesClosed", "EyesOpen")
EYE_STATES = {"EyesClosed_pre": 0, "EyesOpen_pre": 1, "EyesClosed_post": 0}
SEX_NAMES = ("F", "M")
LABELS = ("eye_state", "sex", "age", "identity")
PARTICIPANT_LABELS = ("sex", "age")
PARTICIPANTS_NAME = "participants.tsv"
CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8",
    "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10",
    "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6", "FT9", "FT7", "FC3", "FC4", "FT8", "FT10", "C5", "C1",
    "C2", "C6", "TP7", "CP3", "CPz", "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
)
"""The 64 EEG channels (actiCAP 64, reference FCz, ground AFz) in the order most files store them."""
SUBJECT_RE = re.compile(r"^sub-(\d+)$")
SESSION_RE = re.compile(r"^ses-(\d+)$")


def _checked_tasks(tasks: Sequence[Any]) -> list[str]:
    """The requested blocks without repeats, in trial id order; unknown names and an empty list are refused."""
    unknown = [task for task in tasks if task not in TASKS]
    if unknown:
        raise ValueError(f"dataset.tasks names {unknown}; the blocks are {', '.join(TASKS)}")
    if not tasks:
        raise ValueError(f"dataset.tasks must list at least one of {', '.join(TASKS)}")
    return sorted(set(tasks), key=TRIAL_IDS.__getitem__)


def _age_edges(values: Sequence[Any]) -> list[int | float]:
    """Strictly increasing finite age edges, whole numbers written as integers."""
    edges: list[int | float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"dataset.age_bins must list ages in years as numbers, got {value!r}")
        edges.append(int(value) if float(value).is_integer() else float(value))
    if not edges:
        raise ValueError("dataset.age_bins must list at least one age edge, which makes two classes")
    if any(later <= earlier for earlier, later in zip(edges, edges[1:])):
        raise ValueError(f"dataset.age_bins must be strictly increasing, got {edges}")
    return edges


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    for key in ("subjects", "sessions"):
        if out[key] is not None:
            values = sorted(set(whole_numbers(f"dataset.{key}", out[key])))
            if not values:
                raise ValueError(f"dataset.{key} must not be an empty list; use null for all")
            out[key] = values
    out["tasks"] = _checked_tasks(out["tasks"])
    out["age_bins"] = _age_edges(out["age_bins"])
    return out


def age_class_names(edges: Sequence[int | float]) -> tuple[str, ...]:
    """age<e1, e1<=age<e2, ..., age>=ek for the edges e1 < ... < ek."""
    written = [f"{edge:g}" for edge in edges]
    middle = [f"{low}<=age<{high}" for low, high in zip(written, written[1:])]
    return (f"age<{written[0]}", *middle, f"age>={written[-1]}")


DORTMUND_DOCS: dict[str, str] = {
    "subjects": (
        "Subject numbers to read (sub-001 is 1); null reads every subject folder under the data "
        "root. An empty list is rejected, and a subject without a folder stops planning with an "
        "error. Rows of participants.tsv without a folder are ignored."
    ),
    "sessions": (
        "Session numbers to read (ses-1 is 1; ses-2, about five years later, is 2); null reads every "
        "session found. An empty list is rejected, and a session no subject has stops planning with "
        "an error. A selected subject lacking a selected session is named in the plan warnings."
    ),
    "tasks": (
        "Resting blocks read from each session, each one trial with a fixed id and its name as "
        "stimulus id: EyesClosed_pre (trial 1), EyesOpen_pre (2), EyesClosed_post (3); pre and post "
        "are before and after about two hours of tests. A session lacking a block keeps the others, "
        "and the plan warns."
    ),
    "label": (
        "What each epoch is labelled with: the eye state of its block, or the subject's sex, age "
        "class or identity. sex and age come from participants.tsv, whose checksum then enters the "
        "data manifest."
    ),
    "age_bins": (
        "Age edges in years for label age, strictly increasing: the classes are age<e1, "
        "e1<=age<e2, ..., age>=ek, so [40] gives age<40 and age>=40. Planning stops when a class has "
        "no selected subject. Ignored by the other labels."
    ),
    "epoch_sec": (
        "Length in seconds of each non-overlapping epoch, cut from the start of each block after "
        "trimming; a last partial epoch is dropped. Must be positive and a whole number of samples "
        "at fs."
    ),
    "trim_sec": (
        "Seconds dropped at both the start and the end of each block, after resampling and before "
        "epoching; 0 keeps the whole block. Must be a whole number of samples at fs, and a block "
        "left shorter than one epoch stops planning with an error."
    ),
    "fs": (
        "Sampling rate in Hz of the epochs. The files are 1000 Hz; another rate resamples each whole "
        "block with resample_poly by the reduced ratio fs/1000 (250 is 1:4), refused when the "
        "reduced up or down factor exceeds 1000."
    ),
    "channel_names": CHANNEL_NAMES_DOC,
}

DORTMUND_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "label": {
        "eye_state": (
            "EyesClosed 0 and EyesOpen 1 from the block's task, constant within a block, so the "
            "label level is trial (a block is a trial)."
        ),
        "sex": (
            "F 0 and M 1 from participants.tsv, constant within a subject; any other value in the "
            "selection stops planning."
        ),
        "age": "The class of the subject's age in participants.tsv under age_bins, constant within a subject.",
        "identity": (
            "The subject (class k is the k-th selected subject), for verification and identification; "
            "classification refuses it within subject, and across subjects never trains the tested class."
        ),
    },
    "channel_names": CHANNEL_NAMES_CHOICE_DOCS,
}


@register(
    "dataset",
    "dortmund",
    defaults={
        "subjects": None,
        "sessions": None,
        "tasks": ["EyesClosed_pre", "EyesOpen_pre"],
        "label": "eye_state",
        "age_bins": [40],
        "epoch_sec": 4.0,
        "trim_sec": 0.0,
        "fs": NATIVE_FS,
        "channel_names": "modern",
    },
    types={
        "subjects": (list, NoneType),
        "sessions": (list, NoneType),
        "tasks": (list,),
        "age_bins": (list,),
    },
    choices={"label": LABELS, "channel_names": CHANNEL_NAMINGS},
    canonical=_canonical,
    docs=DORTMUND_DOCS,
    choice_docs=DORTMUND_CHOICE_DOCS,
)
class DortmundAdapter:
    """The Dortmund Vital Study resting EEG (ds005385), read from its EDF files."""

    id = "dortmund"

    def __init__(
        self,
        subjects: list[int] | None = None,
        sessions: list[int] | None = None,
        tasks: Sequence[str] = ("EyesClosed_pre", "EyesOpen_pre"),
        label: str = "eye_state",
        age_bins: Sequence[int | float] = (40,),
        epoch_sec: float = 4.0,
        trim_sec: float = 0.0,
        fs: float = NATIVE_FS,
        channel_names: str = "modern",
    ) -> None:
        if label not in LABELS:
            raise ValueError(f"unknown label '{label}'; supported labels are: {', '.join(LABELS)}")
        self.label = label
        self.tasks = tuple(_checked_tasks(list(tasks)))
        self.age_bins = tuple(_age_edges(list(age_bins)))
        self.subjects = tuple(int(s) for s in subjects) if subjects else None
        self.sessions = tuple(int(s) for s in sessions) if sessions else None
        self.fs = float(fs)
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {fs}")
        resample_ratio(NATIVE_FS, self.fs)
        self.epoch_sec = float(epoch_sec)
        self.trim_sec = float(trim_sec)
        if self.epoch_sec <= 0:
            raise ValueError(f"epoch_sec must be positive, got {epoch_sec}")
        if self.trim_sec < 0:
            raise ValueError(f"trim_sec must be 0 or more, got {trim_sec}")
        for name, seconds in (("epoch_sec", self.epoch_sec), ("trim_sec", self.trim_sec)):
            # rtol=0: a relative tolerance at kHz rates would accept 2000.004 samples as 2000.
            if not np.isclose(seconds * self.fs, round(seconds * self.fs), rtol=0.0, atol=1e-6):
                raise ValueError(f"{name}={seconds} must be a whole number of samples at {self.fs} Hz")
        self.channel_names = checked_channel_naming(channel_names)
        self.hash_cache: HashCache = HashCache(None)
        self._participants_logged = False

    @property
    def identity_fields(self) -> tuple[str, ...]:
        return ("sha256", "participants_sha256") if self.label in PARTICIPANT_LABELS else ("sha256",)

    @property
    def label_level(self) -> LabelLevel:
        return LabelLevel.TRIAL if self.label == "eye_state" else LabelLevel.SUBJECT

    @property
    def ch_names(self) -> tuple[str, ...]:
        return named_channels(CHANNELS, self.channel_names)

    @property
    def samples_per_epoch(self) -> int:
        return int(round(self.epoch_sec * self.fs))

    @property
    def trim_samples(self) -> int:
        return int(round(self.trim_sec * self.fs))

    def capabilities(self, root: Path | None) -> Capabilities:
        recordings, incomplete = self._selection(root)
        subjects = _subjects_of(recordings)
        lengths: list[int] = []
        units: dict[str, list[str]] = {}
        for _, _, _, blocks in recordings:
            for task, (header, _, count) in self._block_headers(blocks).items():
                lengths.append(count)
                units.setdefault(header.signal(CHANNELS[0])[1].physical_dimension, []).append(blocks[task].name)
        if len(units) > 1:
            # Samples are returned in each file's own unit, so blocks in mV and uV would be pooled unscaled.
            listed = "; ".join(
                f"{unit!r} in {len(names)} block(s), first {names[0]}" for unit, names in sorted(units.items())
            )
            raise MissingDataError(
                f"the selected blocks store their EEG in different units ({listed}); the adapter does not convert "
                "units, so leave the odd blocks' subjects out with dataset.subjects"
            )
        table, _, participants_problem = self._participants_for_label(Path(root))
        subject_labels = self._subject_labels(Path(root), subjects, table)
        label_names = self._label_names(subjects)
        if self.label == "age":
            counts = Counter(subject_labels.values())
            empty = [name for position, name in enumerate(label_names) if not counts[position]]
            if empty:
                found = {name: counts[position] for position, name in enumerate(label_names)}
                raise CapabilityError(
                    f"dataset.age_bins {list(self.age_bins)} leave class(es) {', '.join(empty)} without a subject "
                    f"among the {len(subjects)} selected (subjects per class: {found}); choose other age_bins or "
                    "subjects"
                )
        sessions_per_subject = Counter(subject for subject, _, _, _ in recordings)
        extras: dict[str, Any] = {}
        if incomplete:
            extras["incomplete_subjects"] = incomplete
        if participants_problem is not None:
            self._log_participants_problem(participants_problem)
            extras["warnings"] = [participants_problem]
        if any(len(blocks) > 1 for _, _, _, blocks in recordings):
            # Separate block files streamed back to back: the post block is about two hours after the pre blocks,
            # and the pre blocks' order is not documented, so state carried across trials crosses those gaps.
            extras["stream_gaps"] = True
        # As M3CV defines it: the block count every recording shares, None when recordings hold different counts.
        counts = {len(blocks) for _, _, _, blocks in recordings}
        return Capabilities(
            dataset_id=self.id,
            n_subjects=len(subjects),
            sessions_per_subject=dict(sessions_per_subject),
            session_ids=tuple(sorted({session for _, _, session, _ in recordings})),
            label_level=self.label_level,
            cross_day=True,
            ch_names=self.ch_names,
            fs=self.fs,
            label_names=label_names,
            hop_sec=self.epoch_sec,
            epoch_sec=self.epoch_sec,
            n_trials_per_session=counts.pop() if len(counts) == 1 else None,
            trial_ids=tuple(TRIAL_IDS[task] for task in self.tasks),
            min_epochs_per_trial=min(lengths),
            max_epochs_per_trial=max(lengths),
            trial_labels=(
                {TRIAL_IDS[task]: EYE_STATES[task] for task in self.tasks} if self.label == "eye_state" else {}
            ),
            recordings=tuple((subject, session) for subject, _, session, _ in recordings),
            repeated_stimuli=True,
            subjects=tuple(subject for subject, _ in subjects),
            extras=extras,
            trial_ids_by_recording={
                (subject, session): tuple(sorted(TRIAL_IDS[task] for task in blocks))
                for subject, _, session, blocks in recordings
            },
            session_onset=None,
        )

    def manifest(self, root: Path | None) -> list[dict[str, Any]]:
        recordings, _ = self._selection(root)
        participants_sha = None
        if self.label in PARTICIPANT_LABELS:
            path = Path(root) / PARTICIPANTS_NAME
            if not path.is_file():
                raise missing_data(root, PARTICIPANTS_NAME, self.id)
            participants_sha = file_sha256(path, self.hash_cache)
        return [
            self._row(
                subject, folder, session, blocks,
                {task: file_sha256(path, self.hash_cache) for task, path in blocks.items()},
                participants_sha,
            )
            for subject, folder, session, blocks in recordings
        ]

    def iter_recordings(
        self,
        root: Path | None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]:
        """One recording at a time: about 0.3 GB of float64 per recording of three blocks at 1000 Hz."""
        recordings, _ = self._selection(root)
        selected = _subjects_of(recordings)
        only_subjects = set(subjects) if subjects is not None else None
        only_sessions = set(sessions) if sessions is not None else None
        participants: tuple[dict[str, dict[str, str]] | None, str | None, dict[str, int] | None] | None = None
        yielded = 0
        for subject, folder, session, blocks in recordings:
            if only_subjects is not None and subject not in only_subjects:
                continue
            if only_sessions is not None and session not in only_sessions:
                continue
            if participants is None:
                # Read, hashed and counted once per pass, before the first recording, not once per recording.
                participants = self._participants_for_pass(Path(root))
            yield self._load_recording(Path(root), subject, folder, session, blocks, selected, *participants)
            yielded += 1
        if yielded == 0:
            raise CapabilityError("the requested subject and session selection matches no recording")

    def load(self, root: Path | None) -> EpochSet:
        return concat_epoch_sets(list(self.iter_recordings(root)))

    def _disk(self, root: Path | None) -> dict[int, tuple[str, dict[int, dict[str, Path]]]]:
        """subject -> (folder name, session -> requested block -> EDF path) for every subject folder on disk."""
        expected = "sub-<number>/ses-<number>/eeg/ EDF files"
        if root is None or not Path(root).is_dir():
            raise missing_data(root, expected, self.id)
        found: dict[int, tuple[str, dict[int, dict[str, Path]]]] = {}
        for folder in sorted(Path(root).iterdir()):
            match = SUBJECT_RE.match(folder.name)
            if not match or not folder.is_dir():
                continue
            subject = int(match.group(1))
            if subject in found:
                raise MissingDataError(
                    f"{folder.name} and {found[subject][0]} under {root} both name subject {subject}"
                )
            sessions: dict[int, dict[str, Path]] = {}
            names: dict[int, str] = {}
            for session_folder in sorted(folder.iterdir()):
                session_match = SESSION_RE.match(session_folder.name)
                if not session_match or not session_folder.is_dir():
                    continue
                session = int(session_match.group(1))
                if session in names:
                    raise MissingDataError(
                        f"{folder.name}: {session_folder.name} and {names[session]} both name session {session}"
                    )
                names[session] = session_folder.name
                blocks: dict[str, Path] = {}
                for task in self.tasks:
                    path = session_folder / "eeg" / _file_name(folder.name, session_folder.name, task)
                    if path.is_file():
                        blocks[task] = path
                sessions[session] = blocks
            found[subject] = (folder.name, sessions)
        if not found:
            raise missing_data(root, expected, self.id)
        return found

    def _selection(
        self, root: Path | None
    ) -> tuple[list[tuple[int, str, int, dict[str, Path]]], dict[str, list[str]]]:
        """The selected recordings as (subject, folder, session, blocks), and what selected subjects lack."""
        disk = self._disk(root)
        if self.subjects:
            unknown = sorted(set(self.subjects) - set(disk))
            if unknown:
                raise CapabilityError(
                    f"dataset.subjects names subject(s) {unknown} that have no folder under {root}; "
                    f"{len(disk)} subject folders are present, numbered {min(disk)} to {max(disk)}"
                )
        present = sorted({session for _, sessions in disk.values() for session in sessions})
        if self.sessions:
            unknown = sorted(set(self.sessions) - set(present))
            if unknown:
                raise CapabilityError(f"dataset.sessions names session(s) {unknown}; sessions present are {present}")
        recordings: list[tuple[int, str, int, dict[str, Path]]] = []
        incomplete: dict[str, list[str]] = {}
        for subject, (folder, sessions) in sorted(disk.items()):
            if self.subjects and subject not in self.subjects:
                continue
            missing: list[str] = []
            for session in self.sessions or present:
                blocks = sessions.get(session, {})
                if not blocks:
                    missing.append(f"ses-{session}")
                    continue
                missing += [f"ses-{session}/{task}" for task in self.tasks if task not in blocks]
                recordings.append((subject, folder, session, blocks))
            if missing:
                incomplete[str(subject)] = missing
        if not recordings:
            raise CapabilityError(
                f"no selected session under {root} holds any of the blocks {', '.join(self.tasks)}; "
                "choose other subjects, sessions or tasks"
            )
        return recordings, incomplete

    def _block_headers(self, blocks: dict[str, Path]) -> dict[str, tuple[EdfHeader, float, int]]:
        """Header, native rate and epoch count of each block, read from the EDF headers alone."""
        out = {task: self._block_header(path) for task, path in blocks.items()}
        rates = {native for _, native, _ in out.values()}
        if len(rates) > 1:
            listed = ", ".join(f"{path.name} {out[task][1]:g} Hz" for task, path in blocks.items())
            raise MissingDataError(f"the blocks of one recording disagree on their sampling rate: {listed}")
        return out

    def _block_header(self, path: Path, payload: bytes | None = None) -> tuple[EdfHeader, float, int]:
        """Header, native rate and epoch count of one block; payload is its bytes when loading has read them.

        Everything read_edf_data would refuse, and everything that would read
        wrongly, is refused here from the header, so planning refuses it
        before any block is loaded.
        """
        header = read_edf_header(path, payload=payload)
        if header.discontinuous:
            raise MissingDataError(
                f"{path.name} is EDF+D (discontinuous), so a sample index is not a time; such files are not read"
            )
        present = set(header.labels)
        missing = [channel for channel in CHANNELS if channel not in present]
        if missing:
            raise MissingDataError(
                f"{path.name} lacks the EEG channel(s) {', '.join(missing)}; every file must hold the 64 channels "
                "the adapter reads"
            )
        per_record = {header.signal(channel)[1].samples_per_record for channel in CHANNELS}
        if len(per_record) > 1:
            raise MissingDataError(f"{path.name}: the EEG channels are stored at different sampling rates")
        units = {header.signal(channel)[1].physical_dimension for channel in CHANNELS}
        if len(units) > 1:
            raise MissingDataError(
                f"{path.name}: the EEG channels are stored in different units ({', '.join(sorted(units))}); the "
                "adapter does not convert units"
            )
        native = header.fs(CHANNELS[0])
        up, down = resample_ratio(native, self.fs)
        return header, native, self._epoch_count(-(-header.n_samples(CHANNELS[0]) * up // down), path)

    def _epoch_count(self, samples: int, path: Path) -> int:
        """Whole epochs in a block of samples at fs after trimming; a block without one is refused."""
        count = (samples - 2 * self.trim_samples) // self.samples_per_epoch
        if count < 1:
            raise MissingDataError(
                f"{path.name} holds {samples / self.fs:g} s at {self.fs:g} Hz, shorter than one epoch of "
                f"{self.epoch_sec:g} s after trimming {self.trim_sec:g} s at both ends; lower trim_sec or "
                "epoch_sec, or leave this subject out"
            )
        return count

    def _participants(self, root: Path) -> tuple[dict[str, dict[str, str]] | None, bytes | None]:
        """participants.tsv by participant id, and its bytes; (None, None) when the file is absent."""
        path = root / PARTICIPANTS_NAME
        if not path.is_file():
            return None, None
        payload = _read_bytes(path)
        return _participant_table(payload, path), payload

    def _participants_for_label(
        self, root: Path
    ) -> tuple[dict[str, dict[str, str]] | None, bytes | None, str | None]:
        """participants.tsv as the label needs it, and why it could not be used when that is not a refusal.

        sex and age read it, so a file that does not parse is refused. eye_state
        and identity only count its rows for dataset_meta, so such a file gives
        (None, None, the reason) and the run goes on.
        """
        if self.label in PARTICIPANT_LABELS:
            table, payload = self._participants(root)
            return table, payload, None
        try:
            table, payload = self._participants(root)
        except MissingDataError as error:
            return None, None, (
                f"{PARTICIPANTS_NAME} cannot be used ({error}); label {self.label} does not read it, so the run goes "
                "on and dataset_meta['participants'] is null"
            )
        return table, payload, None

    def _participants_for_pass(
        self, root: Path
    ) -> tuple[dict[str, dict[str, str]] | None, str | None, dict[str, int] | None]:
        """participants.tsv for one loading pass: the table, its checksum when the label reads it, and the counts.

        The file is read and parsed once, and the subject folders counted
        once, for every recording the pass yields.
        """
        table, payload, problem = self._participants_for_label(root)
        if problem is not None:
            self._log_participants_problem(problem)
        checksum = None
        if self.label in PARTICIPANT_LABELS:
            if payload is None:
                raise missing_data(root, PARTICIPANTS_NAME, self.id)
            checksum = hashlib.sha256(payload).hexdigest()
        return table, checksum, _participant_counts(table, root)

    def _log_participants_problem(self, problem: str) -> None:
        """Log why participants.tsv is not used once per adapter, not once per recording; the plan and the
        record carry it once through capabilities.extras["warnings"]."""
        if not self._participants_logged:
            log.warning(problem)
            self._participants_logged = True

    def _subject_labels(
        self, root: Path, subjects: Sequence[tuple[int, str]], table: dict[str, dict[str, str]] | None
    ) -> dict[int, int]:
        """Label index of each subject: its position for identity, its sex or age class from participants.tsv."""
        if self.label == "identity":
            return {subject: position for position, (subject, _) in enumerate(subjects)}
        if self.label not in PARTICIPANT_LABELS:
            return {}
        if table is None:
            raise missing_data(root, PARTICIPANTS_NAME, self.id)
        labels: dict[int, int] = {}
        problems: list[str] = []
        for subject, folder in subjects:
            row = table.get(folder)
            if row is None:
                problems.append(f"{folder} has no row")
                continue
            value = (row.get(self.label) or "").strip()
            if self.label == "sex":
                if value not in SEX_NAMES:
                    problems.append(f"{folder} has sex {value!r}")
                    continue
                labels[subject] = SEX_NAMES.index(value)
                continue
            try:
                age = float(value)
            except ValueError:
                age = float("nan")
            if not math.isfinite(age):
                problems.append(f"{folder} has age {value!r}")
                continue
            labels[subject] = int(np.searchsorted(self.age_bins, age, side="right"))
        if problems:
            more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
            allowed = "F or M" if self.label == "sex" else "a number of years"
            raise CapabilityError(
                f"label {self.label} reads each subject's {self.label} from {PARTICIPANTS_NAME}, which must be "
                f"{allowed}: {'; '.join(problems[:5])}{more}; leave those subjects out with dataset.subjects, or "
                "use another label"
            )
        return labels

    def _label_names(self, subjects: Sequence[tuple[int, str]]) -> tuple[str, ...]:
        if self.label == "eye_state":
            return EYE_STATE_NAMES
        if self.label == "sex":
            return SEX_NAMES
        if self.label == "age":
            return age_class_names(self.age_bins)
        return tuple(folder for _, folder in subjects)

    def _row(
        self,
        subject: int,
        folder: str,
        session: int,
        blocks: dict[str, Path],
        sha256: dict[str, str],
        participants_sha: str | None,
    ) -> dict[str, Any]:
        return {
            "subject_id": subject,
            "session_id": session,
            "subject": folder,
            "files": {task: path.name for task, path in blocks.items()},
            "sha256": sha256,
            "trials": [TRIAL_IDS[task] for task in blocks],
            "participants_sha256": participants_sha,
        }

    def _load_recording(
        self,
        root: Path,
        subject: int,
        folder: str,
        session: int,
        blocks: dict[str, Path],
        selected: Sequence[tuple[int, str]],
        table: dict[str, dict[str, str]] | None,
        participants_sha: str | None,
        participant_counts: dict[str, int] | None,
    ) -> EpochSet:
        subject_label = self._subject_labels(root, [(subject, folder)] if self.label != "identity" else selected, table)
        spe = self.samples_per_epoch
        shas: dict[str, str] = {}
        natives: set[float] = set()
        epochs: list[np.ndarray] = []
        columns: dict[str, list[np.ndarray]] = {k: [] for k in ("trial", "label", "onset", "stimulus")}
        for task, path in blocks.items():
            # One read, outside the hash cache: the checksum the row carries and the samples come from these bytes.
            payload = _read_bytes(path)
            shas[task] = hashlib.sha256(payload).hexdigest()
            header, native, _ = self._block_header(path, payload)
            natives.add(native)
            signal = resample(read_edf_data(header, CHANNELS, payload=payload), native, self.fs)
            del payload
            count = self._epoch_count(signal.shape[1], path)
            kept = signal[:, self.trim_samples:self.trim_samples + count * spe]
            epochs.append(np.transpose(kept.reshape(len(CHANNELS), count, spe), (1, 0, 2)))
            label = EYE_STATES[task] if self.label == "eye_state" else subject_label[subject]
            columns["trial"].append(np.full(count, TRIAL_IDS[task]))
            columns["label"].append(np.full(count, label))
            columns["onset"].append(np.arange(count) * self.epoch_sec)
            columns["stimulus"].append(np.full(count, task))
        if len(natives) > 1:
            raise MissingDataError(
                f"the blocks of {folder} session {session} disagree on their sampling rate: {sorted(natives)}"
            )
        n_epochs = sum(len(block) for block in epochs)
        index = EpochIndex(
            subject_id=np.full(n_epochs, subject),
            session_id=np.full(n_epochs, session),
            trial_id=np.concatenate(columns["trial"]),
            label=np.concatenate(columns["label"]),
            onset_sec=np.concatenate(columns["onset"]),
            label_level=self.label_level,
            fs=self.fs,
            label_names=self._label_names(selected),
            hop_sec=self.epoch_sec,
            stimulus_id=np.concatenate(columns["stimulus"]),
        )
        meta: dict[str, Any] = {
            "dataset_id": self.id,
            "recordings": [self._row(subject, folder, session, blocks, shas, participants_sha)],
            "resample": resample_record(natives.pop(), self.fs),
            "epoching": {"epoch_sec": self.epoch_sec, "hop_sec": self.epoch_sec, "trim_sec": self.trim_sec},
            "participants": None if participant_counts is None else dict(participant_counts),
        }
        return EpochSet(index=index, x=np.concatenate(epochs), ch_names=self.ch_names, dataset_meta=meta)


def _file_name(subject_folder: str, session_folder: str, task: str) -> str:
    name, acq = FILE_ENTITIES[task]
    return f"{subject_folder}_{session_folder}_task-{name}_acq-{acq}_eeg.edf"


def _subjects_of(recordings: Sequence[tuple[int, str, int, dict[str, Path]]]) -> list[tuple[int, str]]:
    """(subject, folder) of every subject with a selected recording, in subject order."""
    return sorted({(subject, folder) for subject, folder, _, _ in recordings})


def _participant_table(payload: bytes, path: Path) -> dict[str, dict[str, str]]:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise MissingDataError(f"{path} is not UTF-8 text: {error}") from error
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    table: dict[str, dict[str, str]] = {}
    try:
        if "participant_id" not in (reader.fieldnames or []):
            raise MissingDataError(f"{path} has no participant_id column; its columns are {reader.fieldnames}")
        for row in reader:
            participant = (row.get("participant_id") or "").strip()
            if participant in table:
                raise MissingDataError(f"{path} lists {participant} more than once")
            table[participant] = row
    except csv.Error as error:
        # A file the csv module cannot parse is malformed like the cases above, not a failure of the run.
        raise MissingDataError(f"{path} cannot be parsed as tab-separated text: {error}") from error
    return table


def _participant_counts(table: dict[str, dict[str, str]] | None, root: Path) -> dict[str, int] | None:
    """How many participants.tsv rows have a subject folder on disk; None when the file is absent."""
    if table is None:
        return None
    on_disk = {folder.name for folder in root.iterdir() if SUBJECT_RE.match(folder.name) and folder.is_dir()}
    with_files = sum(1 for participant in table if participant in on_disk)
    return {"rows": len(table), "with_files": with_files, "without_files": len(table) - with_files}


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error
