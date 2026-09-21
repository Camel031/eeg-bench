"""SEED: fifteen subjects, three recording days each, fifteen film clips a day.

Two things about this dataset drive everything downstream. The label is a
property of the clip, so a split that keeps a clip on both sides leaves a
shortcut open. And the same fifteen clips run in the same order every session,
so clip position correlates with the label across sessions too; the adapter
declares the replay, and the clip-order control exists to break it.

Session numbers come from the recording dates. That makes a missing file
dangerous: without it, every later date of that subject would be renumbered.
So the adapter knows SEED has three sessions per subject and refuses an
incomplete subject unless the spec says allow_incomplete, in which case the
gap is recorded.

Trial lengths and channel counts are read from the .mat file headers (scipy's
whosmat lists variable names and shapes without loading an array), so the
shortest and longest trial, and a channel list that disagrees with the
recordings, are known during negotiation. By default the trial length is taken
from the shipped feature file, so the epoch table lines up row for row with the
published features, and those features, de_LDS and de_movingAve, can be carried
along for the precomputed feature component. The shipped features hold one row
per second, so whenever the trial length or the precomputed features come from
them, epochs must be one second long. With trial_length_from: waveform a trial
yields floor(samples / samples_per_epoch) epochs; the samples of a last partial
epoch are dropped, as they are when the shipped features set the length, and
no warning is given.

Checksums: the manifest the plan computes goes through the adapter's own hash
cache, which lives as long as the adapter, one plan and its run. Loading a
recording reads each file once, outside that cache, hashes exactly those bytes and
parses them, so the manifest row a recording carries describes the bytes that
were read, and a file changed after planning is refused.
"""
from __future__ import annotations

import hashlib
import io
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.io.matlab import MatReadError

from eegbench.cache import HashCache
from eegbench.capabilities import Capabilities
from eegbench.datasets.base import concat_epoch_sets, file_sha256, missing_data
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.errors import CapabilityError, MissingDataError
from eegbench.registry import register
from eegbench.values import NoneType, whole_numbers

RAW_DIRNAME = "Preprocessed_EEG"
FEATURE_DIRNAME = "ExtractedFeatures_1s"
LOCS_NAME = "channel_62_pos.locs"

PUBLISHED_TRIAL_LABELS = (1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1)
LABEL_NAMES = ("negative", "neutral", "positive")
RECORDING_RE = re.compile(r"^(\d+)_(\d+)$")
TRIAL_KEY_RE = re.compile(r"(\d+)$")
PRECOMPUTED_KEYS = ("de_LDS", "de_movingAve")
SHIPPED_BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma")
SHIPPED_ROW_SEC = 1.0
SESSIONS_PER_SUBJECT = 3
SUBJECTS = tuple(range(1, 16))
_MAT_ERRORS = (
    MatReadError, OSError, ValueError, TypeError, KeyError, IndexError, EOFError, NotImplementedError,
    struct.error, zlib.error,
)
"""What scipy raises on a file that is not a readable .mat; a truncated header raises IndexError."""


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    for key in ("subjects", "sessions", "trials"):
        if out[key] is not None:
            values = sorted(set(whole_numbers(f"dataset.{key}", out[key])))
            if not values:
                raise ValueError(f"dataset.{key} must not be an empty list; use null for all")
            out[key] = values
    unknown = sorted(set(out["precomputed"]) - set(PRECOMPUTED_KEYS))
    if unknown:
        raise ValueError(
            f"precomputed names {unknown}; SEED ships {', '.join(PRECOMPUTED_KEYS)}"
        )
    out["precomputed"] = sorted(set(out["precomputed"]))
    return out


SEED_DOCS: dict[str, str] = {
    "subjects": (
        "SEED subject numbers to read; null reads every subject found under Preprocessed_EEG. "
        "An empty list is rejected, and a subject that is not on disk stops planning with an "
        "error."
    ),
    "sessions": (
        "Session numbers to read; each subject's recordings are numbered from 1 in sorted "
        "order of the date in their file names. null reads all sessions. An empty list is "
        "rejected, and a session number present for no subject stops planning with an error."
    ),
    "trials": (
        "Film-clip trial numbers to keep in each session, each between 1 and n_trials; null "
        "keeps trials 1 to n_trials. An empty list is rejected."
    ),
    "n_trials": (
        "How many of the 15 published clips per session are treated as trials, taken in order "
        "from clip 1, with their published labels. Must be between 1 and 15, and each "
        "recording must hold at least this many trial variables."
    ),
    "epoch_sec": (
        "Length of each epoch in seconds; trials are cut into non-overlapping epochs of this "
        "length. Must be positive and a whole number of samples at 200 Hz, and must be 1.0 "
        "when the trial length or precomputed features come from the shipped feature file."
    ),
    "fs": (
        "Sampling rate in Hz declared for the SEED waveform. Resampling is not implemented, so "
        "any value other than 200 is rejected."
    ),
    "trial_length_from": (
        "Where the number of epochs per trial comes from: the shipped one-second feature file, "
        "so epochs line up row for row with the published features, or the waveform length "
        "itself."
    ),
    "expected_sessions_per_subject": (
        "Number of recordings every subject found on disk must have, whether selected or not; "
        "a subject with a different count stops planning unless allow_incomplete is true. null "
        "skips this check, so no gap is recorded."
    ),
    "allow_incomplete": (
        "When true, subjects whose recording count differs from expected_sessions_per_subject "
        "are still read and the gap is reported as a run warning in the result. When false, "
        "such a subject stops planning, since a missing file would renumber later sessions. No "
        "effect when expected_sessions_per_subject is null."
    ),
    "precomputed": (
        "Shipped feature arrays to carry along with the epochs for the precomputed feature "
        "component: de_LDS, de_movingAve, or both, each with 5 bands. A non-empty list "
        "requires the ExtractedFeatures_1s files and epoch_sec 1.0."
    ),
}

SEED_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "trial_length_from": {
        "extracted_features": (
            "Epochs per trial equal the seconds in the shipped de_LDS feature; needs "
            "ExtractedFeatures_1s files and epoch_sec 1.0."
        ),
        "waveform": (
            "Epochs per trial are floor(samples / samples per epoch) from the raw clip; the last "
            "partial epoch is dropped."
        ),
    },
}


@register(
    "dataset",
    "seed",
    defaults={
        "subjects": None,
        "sessions": None,
        "trials": None,
        "n_trials": 15,
        "epoch_sec": 1.0,
        "fs": 200.0,
        "trial_length_from": "extracted_features",
        "expected_sessions_per_subject": SESSIONS_PER_SUBJECT,
        "allow_incomplete": False,
        "precomputed": [],
    },
    types={
        "subjects": (list, NoneType),
        "sessions": (list, NoneType),
        "trials": (list, NoneType),
        "expected_sessions_per_subject": (int, NoneType),
        "precomputed": (list,),
    },
    choices={"trial_length_from": ("extracted_features", "waveform")},
    canonical=_canonical,
    docs=SEED_DOCS,
    choice_docs=SEED_CHOICE_DOCS,
)
class SeedAdapter:
    """The SEED emotion dataset, read into waveform epochs."""

    id = "seed"
    label_names = LABEL_NAMES

    def __init__(
        self,
        subjects: list[int] | None = None,
        sessions: list[int] | None = None,
        trials: list[int] | None = None,
        n_trials: int = 15,
        epoch_sec: float = 1.0,
        fs: float = 200.0,
        trial_length_from: str = "extracted_features",
        expected_sessions_per_subject: int | None = SESSIONS_PER_SUBJECT,
        allow_incomplete: bool = False,
        precomputed: list[str] | tuple[str, ...] = (),
    ) -> None:
        if trial_length_from not in ("extracted_features", "waveform"):
            raise ValueError(
                f"unknown trial_length_from '{trial_length_from}'; use 'extracted_features' "
                "to match the published feature rows, or 'waveform' to use the whole clip"
            )
        if not 1 <= int(n_trials) <= len(PUBLISHED_TRIAL_LABELS):
            raise ValueError(f"n_trials must be between 1 and {len(PUBLISHED_TRIAL_LABELS)}")
        self.subjects = tuple(int(s) for s in subjects) if subjects else None
        self.sessions = tuple(int(s) for s in sessions) if sessions else None
        self.trials = tuple(int(t) for t in trials) if trials else None
        self.n_trials = int(n_trials)
        if self.trials and (min(self.trials) < 1 or max(self.trials) > self.n_trials):
            raise ValueError(f"trials {list(self.trials)} must lie between 1 and n_trials={self.n_trials}")
        self.epoch_sec = float(epoch_sec)
        self.fs = float(fs)
        if self.fs != 200.0:
            raise ValueError(
                "SEED recordings are sampled at 200 Hz and resampling is not implemented, "
                f"so fs must be 200; got {fs}"
            )
        if self.epoch_sec <= 0 or not np.isclose(self.epoch_sec * self.fs, round(self.epoch_sec * self.fs)):
            raise ValueError(f"epoch_sec={epoch_sec} must be a positive whole number of samples at {self.fs} Hz")
        self.trial_length_from = trial_length_from
        self.expected_sessions_per_subject = expected_sessions_per_subject
        self.allow_incomplete = bool(allow_incomplete)
        self.precomputed = tuple(precomputed)
        if self.uses_feature_file and self.epoch_sec != SHIPPED_ROW_SEC:
            raise ValueError(
                f"{FEATURE_DIRNAME} holds one row per second, so epoch_sec must be {SHIPPED_ROW_SEC} when the "
                f"trial length or precomputed features come from it; got epoch_sec={epoch_sec}. For another "
                "epoch length use trial_length_from: waveform and no precomputed features"
            )
        self.hash_cache: HashCache = HashCache(None)

    @property
    def uses_feature_file(self) -> bool:
        return self.trial_length_from == "extracted_features" or bool(self.precomputed)

    @property
    def identity_fields(self) -> tuple[str, ...]:
        return ("sha256", "feature_sha256") if self.uses_feature_file else ("sha256",)

    @property
    def samples_per_epoch(self) -> int:
        return int(round(self.epoch_sec * self.fs))

    @property
    def trial_labels(self) -> tuple[int, ...]:
        """Published per-trial labels, remapped to indices into label_names."""
        return tuple(value + 1 for value in PUBLISHED_TRIAL_LABELS[: self.n_trials])

    @property
    def selected_trials(self) -> tuple[int, ...]:
        return self.trials or tuple(range(1, self.n_trials + 1))

    def capabilities(self, root: Path | None) -> Capabilities:
        everything, incomplete = self._recordings(root)
        on_disk = {subject for subject, _, _ in everything}
        if self.subjects:
            unknown = sorted(set(self.subjects) - on_disk)
            if unknown:
                raise CapabilityError(
                    f"dataset.subjects names subject(s) {unknown} that are not under {root}; "
                    f"present subjects are {sorted(on_disk)}"
                )
        chosen = self._selected(everything)
        if self.sessions:
            present = {session for _, _, session in everything}
            unknown = sorted(set(self.sessions) - present)
            if unknown:
                raise CapabilityError(
                    f"dataset.sessions names session(s) {unknown}; sessions present are {sorted(present)}"
                )
        sessions_per_subject: dict[int, int] = {}
        for subject, _, _ in chosen:
            sessions_per_subject[subject] = sessions_per_subject.get(subject, 0) + 1
        lengths: list[int] = []
        channel_counts: set[int] = set()
        for subject, date, _ in chosen:
            trial_lengths, channels = self._recording_headers(Path(root), subject, date)
            lengths.extend(trial_lengths.values())
            channel_counts.add(channels)
        if len(channel_counts) > 1:
            raise MissingDataError(f"the SEED recordings disagree on their channel count: {sorted(channel_counts)}")
        complete = (
            not incomplete
            and on_disk == set(SUBJECTS)
            and self.subjects is None
            and self.sessions is None
            and self.trials is None
            and self.n_trials == len(PUBLISHED_TRIAL_LABELS)
            and all(count == SESSIONS_PER_SUBJECT for count in sessions_per_subject.values())
        )
        return Capabilities(
            dataset_id=self.id,
            n_subjects=len(sessions_per_subject),
            sessions_per_subject=sessions_per_subject,
            session_ids=tuple(sorted({session for _, _, session in chosen})),
            label_level=LabelLevel.TRIAL,
            cross_day=True,
            ch_names=self._channel_names(root, expected=next(iter(channel_counts)) if channel_counts else None),
            fs=self.fs,
            label_names=LABEL_NAMES,
            hop_sec=self.epoch_sec,
            epoch_sec=self.epoch_sec,
            n_trials_per_session=len(self.selected_trials),
            trial_ids=tuple(self.selected_trials),
            min_epochs_per_trial=min(lengths) if lengths else None,
            max_epochs_per_trial=max(lengths) if lengths else None,
            trial_labels={trial: self.trial_labels[trial - 1] for trial in self.selected_trials},
            recordings=tuple((subject, session) for subject, _, session in chosen),
            repeated_stimuli=True,
            subjects=tuple(sorted(sessions_per_subject)),
            extras={
                "incomplete_subjects": incomplete,
                "precomputed": {key: list(SHIPPED_BAND_NAMES) for key in self.precomputed},
                "complete_walk": complete,
            },
        )

    def manifest(self, root: Path | None) -> list[dict[str, Any]]:
        everything, _ = self._recordings(root)
        rows = []
        locs = self._locs_path(root)
        locs_sha = file_sha256(locs, self.hash_cache) if locs else None
        for subject, date, session in self._selected(everything):
            raw_path = Path(root) / RAW_DIRNAME / f"{subject}_{date}.mat"
            feature_path = Path(root) / FEATURE_DIRNAME / f"{subject}_{date}.mat"
            if self.uses_feature_file and not feature_path.is_file():
                raise missing_data(root, f"{FEATURE_DIRNAME}/{subject}_{date}.mat", self.id)
            rows.append(self._row(
                subject, session, date, raw_path, feature_path,
                file_sha256(raw_path, self.hash_cache),
                file_sha256(feature_path, self.hash_cache) if self.uses_feature_file else None,
                locs_sha,
            ))
        first_with: dict[str, str] = {}
        for row in rows:
            if row["sha256"] in first_with:
                raise MissingDataError(
                    f"{row['file']} and {first_with[row['sha256']]} have identical content; two sessions "
                    "cannot be the same recording"
                )
            first_with[row["sha256"]] = row["file"]
        return rows

    def iter_recordings(
        self,
        root: Path | None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]:
        """One recording at a time; all of SEED's waveform at once is about 15 GB (45 recordings of about 0.34 GB)."""
        everything, _ = self._recordings(root)
        only_subjects = set(subjects) if subjects is not None else None
        only_sessions = set(sessions) if sessions is not None else None
        yielded = 0
        for subject, date, session in self._selected(everything):
            if only_subjects is not None and subject not in only_subjects:
                continue
            if only_sessions is not None and session not in only_sessions:
                continue
            yield self._load_recording(Path(root), subject, date, session)
            yielded += 1
        if yielded == 0:
            raise CapabilityError(
                "the requested subject and session selection matches no recording"
            )

    def load(self, root: Path | None) -> EpochSet:
        return concat_epoch_sets(list(self.iter_recordings(root)))

    def _selected(self, everything: list[tuple[int, str, int]]) -> list[tuple[int, str, int]]:
        return [
            (subject, date, session)
            for subject, date, session in everything
            if (self.subjects is None or subject in self.subjects)
            and (self.sessions is None or session in self.sessions)
        ]

    def _recordings(self, root: Path | None) -> tuple[list[tuple[int, str, int]], dict[str, list[str]]]:
        if root is None:
            raise missing_data(root, RAW_DIRNAME, self.id)
        raw_dir = Path(root) / RAW_DIRNAME
        if not raw_dir.is_dir():
            raise missing_data(root, f"{RAW_DIRNAME}/", self.id)
        by_subject: dict[int, list[str]] = {}
        for path in sorted(raw_dir.glob("*.mat")):
            match = RECORDING_RE.match(path.stem)
            if match:
                written = match.group(1)
                if written != str(int(written)):
                    raise MissingDataError(
                        f"{path.name} writes subject {written} with a leading zero; SEED names its files "
                        f"<subject>_<date>.mat without one, and this file would be read as subject "
                        f"{int(written)} next to {int(written)}_<date>.mat"
                    )
                by_subject.setdefault(int(written), []).append(match.group(2))
        if not by_subject:
            raise missing_data(root, f"{RAW_DIRNAME}/<subject>_<date>.mat", self.id)
        incomplete: dict[str, list[str]] = {}
        expected = self.expected_sessions_per_subject
        if expected is not None:
            for subject, dates in sorted(by_subject.items()):
                if len(dates) != expected:
                    incomplete[str(subject)] = sorted(dates)
            if incomplete and not self.allow_incomplete:
                details = "; ".join(
                    f"subject {s} has {len(d)} ({', '.join(d)})" for s, d in incomplete.items()
                )
                raise MissingDataError(
                    f"SEED has {expected} recordings per subject but {details}. Session numbers "
                    "follow recording dates, so a missing file would renumber every later session "
                    "of that subject. Restore the file, or set dataset.allow_incomplete: true to "
                    "run on what is there; the gap is then recorded with the result."
                )
        recordings = []
        for subject, dates in sorted(by_subject.items()):
            for session, date in enumerate(sorted(dates), start=1):
                recordings.append((subject, date, session))
        return recordings, incomplete

    def _recording_headers(self, root: Path, subject: int, date: str) -> tuple[dict[int, int], int]:
        raw_path = root / RAW_DIRNAME / f"{subject}_{date}.mat"
        feature_path = root / FEATURE_DIRNAME / f"{subject}_{date}.mat"
        shipped: dict[str, tuple[int, ...]] = {}
        if self.uses_feature_file:
            if not feature_path.is_file():
                raise missing_data(root, f"{FEATURE_DIRNAME}/{subject}_{date}.mat", self.id)
            shipped = _shapes(feature_path, feature_path.name)
        return self._lengths(_shapes(raw_path, raw_path.name), shipped, raw_path.name, feature_path.name)

    def _lengths(
        self,
        raw: dict[str, tuple[int, ...]],
        shipped: dict[str, tuple[int, ...]],
        raw_name: str,
        feature_name: str,
    ) -> tuple[dict[int, int], int]:
        """Epochs per selected trial and the channel count, from variable shapes alone."""
        keys = _trial_keys(raw)
        if len(keys) < self.n_trials:
            raise MissingDataError(f"{raw_name} holds {len(keys)} trial(s) but n_trials is {self.n_trials}")
        lengths: dict[int, int] = {}
        channels: set[int] = set()
        for trial in self.selected_trials:
            shape = raw[keys[trial - 1]]
            if len(shape) != 2:
                raise MissingDataError(f"{raw_name} trial {trial} has shape {shape}; expected (channels, samples)")
            channels.add(int(shape[0]))
            samples = int(shape[1])
            if self.trial_length_from == "waveform":
                n_epochs = samples // self.samples_per_epoch
            else:
                feature_shape = shipped.get(f"de_LDS{trial}")
                if feature_shape is None or len(feature_shape) != 3:
                    raise MissingDataError(
                        f"{feature_name} has no 'de_LDS{trial}' of shape (channels, seconds, bands)"
                    )
                if int(feature_shape[0]) != int(shape[0]) or int(feature_shape[2]) != len(SHIPPED_BAND_NAMES):
                    raise MissingDataError(
                        f"{feature_name} de_LDS{trial} has shape {feature_shape}; expected ({shape[0]} channels, "
                        f"seconds, {len(SHIPPED_BAND_NAMES)} bands) to match {raw_name}"
                    )
                n_epochs = int(feature_shape[1])
                if samples < n_epochs * self.samples_per_epoch:
                    raise MissingDataError(
                        f"{raw_name} trial {trial} holds {samples} samples but the feature file declares "
                        f"{n_epochs} epoch(s) of {self.samples_per_epoch} samples"
                    )
            for key in self.precomputed:
                carried = shipped.get(f"{key}{trial}")
                if carried is None:
                    raise MissingDataError(f"{feature_name} has no '{key}{trial}'")
                expected_shape = (int(shape[0]), n_epochs, len(SHIPPED_BAND_NAMES))
                if len(carried) != 3 or tuple(int(n) for n in carried) != expected_shape:
                    raise MissingDataError(f"{feature_name} {key}{trial} has shape {carried}, expected {expected_shape}")
            if n_epochs < 1:
                raise MissingDataError(f"{raw_name} trial {trial} is shorter than one epoch")
            lengths[trial] = n_epochs
        if len(channels) != 1:
            raise MissingDataError(f"{raw_name} trials disagree on their channel count: {sorted(channels)}")
        return lengths, channels.pop()

    def _row(
        self,
        subject: int,
        session: int,
        date: str,
        raw_path: Path,
        feature_path: Path,
        raw_sha: str,
        feature_sha: str | None,
        locs_sha: str | None,
    ) -> dict[str, Any]:
        return {
            "subject_id": subject,
            "session_id": session,
            "date": date,
            "file": raw_path.name,
            "sha256": raw_sha,
            "feature_file": feature_path.name if self.uses_feature_file else None,
            "feature_sha256": feature_sha,
            "locs_sha256": locs_sha,
            "trials": list(self.selected_trials),
        }

    def _load_recording(self, root: Path, subject: int, date: str, session: int) -> EpochSet:
        samples_per_epoch = self.samples_per_epoch
        raw_path = root / RAW_DIRNAME / f"{subject}_{date}.mat"
        feature_path = root / FEATURE_DIRNAME / f"{subject}_{date}.mat"
        raw_bytes = _read_bytes(raw_path)
        feature_bytes = None
        if self.uses_feature_file:
            if not feature_path.is_file():
                raise missing_data(root, f"{FEATURE_DIRNAME}/{subject}_{date}.mat", self.id)
            feature_bytes = _read_bytes(feature_path)
        locs = self._locs_path(root)
        if locs is None:
            raise missing_data(root, LOCS_NAME, self.id)
        locs_bytes = _read_bytes(locs)

        shipped_shapes = _shapes(io.BytesIO(feature_bytes), feature_path.name) if feature_bytes is not None else {}
        lengths, n_channels = self._lengths(
            _shapes(io.BytesIO(raw_bytes), raw_path.name), shipped_shapes, raw_path.name, feature_path.name
        )
        ch_names = _locs_names(locs_bytes, locs.name, expected=n_channels)
        raw = _parse(io.BytesIO(raw_bytes), raw_path.name)
        keys = _trial_keys(raw)
        shipped = _parse(io.BytesIO(feature_bytes), feature_path.name) if self.precomputed and feature_bytes else None

        blocks: list[np.ndarray] = []
        columns: dict[str, list[np.ndarray]] = {k: [] for k in ("subject", "session", "trial", "label", "onset")}
        carried: dict[str, list[np.ndarray]] = {key: [] for key in self.precomputed}
        for trial_number in self.selected_trials:
            signal = np.asarray(raw[keys[trial_number - 1]], dtype=np.float64)
            n_epochs = lengths[trial_number]
            usable = n_epochs * samples_per_epoch
            if signal.shape[1] < usable:
                raise MissingDataError(
                    f"{raw_path.name} trial {trial_number} holds {signal.shape[1]} samples but "
                    f"{n_epochs} epoch(s) of {samples_per_epoch} samples were declared"
                )
            block = signal[:, :usable].reshape(signal.shape[0], n_epochs, samples_per_epoch)
            blocks.append(np.transpose(block, (1, 0, 2)))
            columns["subject"].append(np.full(n_epochs, subject))
            columns["session"].append(np.full(n_epochs, session))
            columns["trial"].append(np.full(n_epochs, trial_number))
            columns["label"].append(np.full(n_epochs, self.trial_labels[trial_number - 1]))
            columns["onset"].append(np.arange(n_epochs) * self.epoch_sec)
            for key in self.precomputed:
                values = np.transpose(np.asarray(shipped[f"{key}{trial_number}"], dtype=np.float64), (1, 0, 2))
                carried[key].append(values)

        index = EpochIndex(
            subject_id=np.concatenate(columns["subject"]),
            session_id=np.concatenate(columns["session"]),
            trial_id=np.concatenate(columns["trial"]),
            label=np.concatenate(columns["label"]),
            onset_sec=np.concatenate(columns["onset"]),
            label_level=LabelLevel.TRIAL,
            fs=self.fs,
            label_names=LABEL_NAMES,
            hop_sec=self.epoch_sec,
        )
        row = self._row(
            subject, session, date, raw_path, feature_path,
            hashlib.sha256(raw_bytes).hexdigest(),
            hashlib.sha256(feature_bytes).hexdigest() if feature_bytes is not None else None,
            hashlib.sha256(locs_bytes).hexdigest(),
        )
        meta: dict[str, Any] = {
            "dataset_id": self.id,
            "recordings": [row],
            "trial_labels": list(self.trial_labels),
        }
        if self.precomputed:
            meta["precomputed_features"] = {
                key: {
                    "x": np.concatenate(carried[key]),
                    "band_names": list(SHIPPED_BAND_NAMES),
                    "ch_names": list(ch_names),
                    "causal": False,
                }
                for key in self.precomputed
            }
        return EpochSet(index=index, x=np.concatenate(blocks), ch_names=ch_names, dataset_meta=meta)

    def _locs_path(self, root: Path | None) -> Path | None:
        if root is None:
            return None
        for path in (Path(root) / LOCS_NAME, Path(root).parent / LOCS_NAME, Path(root).parent.parent / LOCS_NAME):
            if path.is_file():
                return path
        return None

    def _channel_names(self, root: Path | None, expected: int | None) -> tuple[str, ...]:
        path = self._locs_path(root)
        if path is None:
            if expected is None:
                return ()
            raise missing_data(root, LOCS_NAME, self.id)
        return _locs_names(_read_bytes(path), path.name, expected=expected)


def _locs_names(payload: bytes, name: str, expected: int | None) -> tuple[str, ...]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise MissingDataError(f"{name} is not a readable channel list: {error}") from error
    names = [
        parts[3].upper()
        for parts in (line.split() for line in text.splitlines())
        if len(parts) == 4
    ]
    if expected is not None and len(names) != expected:
        raise MissingDataError(
            f"{name} lists {len(names)} channel(s) but the recordings have {expected}; "
            "the montage cannot be trusted"
        )
    return tuple(names)


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise MissingDataError(f"{path} cannot be read: {error}") from error


def _shapes(source: Path | io.BytesIO, name: str) -> dict[str, tuple[int, ...]]:
    """Variable names and shapes of a .mat file, without loading its arrays."""
    try:
        return {variable: tuple(int(n) for n in shape) for variable, shape, _ in whosmat(source)}
    except _MAT_ERRORS as error:
        raise MissingDataError(f"{name} is not a readable .mat file: {error}") from error


def _parse(source: io.BytesIO, name: str) -> dict[str, Any]:
    try:
        return loadmat(source)
    except _MAT_ERRORS as error:
        raise MissingDataError(f"{name} is not a readable .mat file: {error}") from error


def _trial_keys(names: Iterable[str]) -> list[str]:
    """A raw file's trial variables, ordered by the number their names end in."""
    numbered = []
    for name in names:
        match = TRIAL_KEY_RE.search(name)
        if not name.startswith("__") and match:
            numbered.append((int(match.group(1)), name))
    return [name for _, name in sorted(numbered)]
