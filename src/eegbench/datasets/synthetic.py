"""A synthetic dataset, for exercising the chain when real data is elsewhere.

It is deliberately honest about what it is: a number produced from this
adapter says the pipeline runs end to end and the split does what it claims,
and says nothing at all about EEG. Every result record built from it carries
that note.

The generator puts a weak class signal in a band, a per-recording offset for
the causal baseline to remove, and optionally a per-subject spatial gain
pattern that is stable across sessions, which is what a verification task can
recognize. Each recording draws from its own generator seeded by
(seed, subject, session), so re-reading one recording alone gives exactly the
data the full pass saw. Its manifest row is the generator's parameters, which
is what identifies the data. A session's trials are laid end to end in trial
order, so an epoch's session_onset_sec is its position in the session times
epoch_sec, and the capabilities declare that session time as cumulative.

For the regression task, target: label gives every epoch its label code as a
float target named label, declared at the label's level; it exists to
exercise the regression path, like everything else here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from eegbench.cache import HashCache
from eegbench.capabilities import Capabilities
from eegbench.datasets.base import concat_epoch_sets
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.registry import register

CLASS_FREQUENCIES = (3.0, 10.0, 22.0, 40.0)
MAX_RECORDINGS = 100_000
MAX_CHANNELS = 4_096
MAX_TRIALS = 100_000
MAX_EPOCHS = 10_000_000
MAX_SAMPLES_PER_EPOCH = 1_000_000
"""Upper bounds on what the synthetic adapter generates, so a typo cannot exhaust memory while planning."""
_SIGNATURE_STREAM = 99991
TARGETS = ("none", "label")
"""What the synthetic epochs may carry as a regression target."""


SYNTHETIC_DOCS: dict[str, str] = {
    "n_subjects": (
        "Number of fake subjects to generate, numbered from 1. Must be at least 1, with "
        "n_subjects * n_sessions at most 100000 recordings and the total epoch count at most "
        "10000000."
    ),
    "n_sessions": (
        "Number of sessions generated per subject, numbered from 1. Must be at least 1, with "
        "n_subjects * n_sessions at most 100000 recordings and the total epoch count at most "
        "10000000."
    ),
    "n_trials": (
        "Number of trials generated per session. Must be between 1 and 100000, and the total "
        "epoch count across all recordings must stay at most 10000000."
    ),
    "epochs_per_trial": (
        "Number of epochs generated in every trial, so every trial has the same length. Must "
        "be at least 1, and the total epoch count across all recordings must stay at most "
        "10000000."
    ),
    "n_channels": "Number of generated channels, named CH0, CH1, and so on. Must be between 1 and 4096.",
    "n_classes": (
        "Number of label classes, named class0, class1, and so on; class0 to class3 carry a "
        "sine at 3, 10, 22 and 40 Hz. Must be between 2 and 4."
    ),
    "fs": (
        "Sampling rate in Hz of the generated signal; each epoch has round(epoch_sec * fs) "
        "samples. Must be positive, and samples per epoch must be at most 1000000."
    ),
    "epoch_sec": (
        "Length of each generated epoch in seconds; epochs within a trial are contiguous, with "
        "onsets spaced by this value. Must be positive, and round(epoch_sec * fs) must be at "
        "most 1000000 samples."
    ),
    "effect_size": (
        "Amplitude of the class sine added to the Gaussian noise in every epoch, before the "
        "subject gain is applied, so relative to noise it sets how strongly the label shows in "
        "the signal. 0 removes the class signal."
    ),
    "drift": (
        "Standard deviation of a constant offset drawn once per recording and per channel and "
        "added to every sample, standing in for a session offset the causal baseline should "
        "remove. 0 adds no offset."
    ),
    "noise": (
        "Standard deviation of the independent Gaussian noise drawn for every sample of every "
        "epoch and channel, before the subject gain is applied."
    ),
    "subject_signature": (
        "Scale of a per-subject channel gain that is the same in all of that subject's "
        "sessions and multiplies noise and class signal: gain = max(1 + subject_signature * "
        "N(0,1), 0.1) per channel. 0 gives every channel gain 1, so subjects carry no spatial "
        "signature."
    ),
    "label_level": (
        "The level the label is constant within and inherited from; it sets how labels are "
        "generated and which group (subject, session or trial) the shortcut check refuses to "
        "see on both sides of a split."
    ),
    "repeated_stimuli": (
        "Declares that trials replay the same stimuli across sessions; it does not change the "
        "generated data. When true with trial-level labels, the shortcut check warns if the "
        "same trial ids appear in train and test."
    ),
    "seed": (
        "Random seed; each recording draws from a generator seeded by (seed, subject, "
        "session), so the same seed reproduces identical data. Must be an integer from 0 to "
        "4294967295."
    ),
    "target": (
        "Continuous target the epochs carry for the regression task: none, or label, each epoch's label code "
        "as a float. It does not change the generated signal."
    ),
}

SYNTHETIC_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "label_level": {
        "subject": (
            "Every epoch of subject s gets label (s - 1) mod n_classes, so the label is constant "
            "within a subject."
        ),
        "session": (
            "Every epoch of session k gets label (k - 1) mod n_classes, so the label is constant "
            "within a session."
        ),
        "trial": (
            "Every epoch of trial t gets label (t - 1) mod n_classes, so the label is constant "
            "within a trial."
        ),
        "epoch": (
            "Each epoch gets a label drawn uniformly at random from 0 to n_classes - 1, so the "
            "label can change between epochs of one trial."
        ),
    },
    "target": {
        "none": "The epochs carry no regression target; the regression task refuses the dataset.",
        "label": "Each epoch carries its label code as a float target named label, at the label's level.",
    },
}


@register(
    "dataset",
    "synthetic",
    defaults={
        "n_subjects": 4,
        "n_sessions": 3,
        "n_trials": 6,
        "epochs_per_trial": 20,
        "n_channels": 8,
        "n_classes": 3,
        "fs": 200.0,
        "epoch_sec": 1.0,
        "effect_size": 0.6,
        "drift": 0.4,
        "noise": 1.0,
        "subject_signature": 0.0,
        "label_level": "trial",
        "repeated_stimuli": False,
        "seed": 0,
        "target": "none",
    },
    choices={"label_level": ("subject", "session", "trial", "epoch"), "target": TARGETS},
    legacy={"target": "none"},
    docs=SYNTHETIC_DOCS,
    choice_docs=SYNTHETIC_CHOICE_DOCS,
)
class SyntheticAdapter:
    """Deterministic fake recordings with a declared label level."""

    id = "synthetic"
    identity_fields = ("generator",)

    def __init__(
        self,
        n_subjects: int = 4,
        n_sessions: int = 3,
        n_trials: int = 6,
        epochs_per_trial: int = 20,
        n_channels: int = 8,
        n_classes: int = 3,
        fs: float = 200.0,
        epoch_sec: float = 1.0,
        effect_size: float = 0.6,
        drift: float = 0.4,
        noise: float = 1.0,
        subject_signature: float = 0.0,
        label_level: str = "trial",
        repeated_stimuli: bool = False,
        seed: int = 0,
        target: str = "none",
    ) -> None:
        for name, value in (("n_subjects", n_subjects), ("n_sessions", n_sessions),
                            ("n_trials", n_trials), ("epochs_per_trial", epochs_per_trial),
                            ("n_channels", n_channels)):
            if int(value) < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if not 2 <= int(n_classes) <= len(CLASS_FREQUENCIES):
            raise ValueError(f"n_classes must be between 2 and {len(CLASS_FREQUENCIES)}")
        if fs <= 0 or epoch_sec <= 0:
            raise ValueError("fs and epoch_sec must be positive")
        if not 0 <= int(seed) <= 2**32 - 1:
            raise ValueError(f"seed must be from 0 to {2**32 - 1}, got {seed}")
        if target not in TARGETS:
            raise ValueError(f"target must be one of {', '.join(TARGETS)}, got {target!r}")
        recordings = int(n_subjects) * int(n_sessions)
        for name, value, limit in (
            ("n_subjects * n_sessions (recordings)", recordings, MAX_RECORDINGS),
            ("n_channels", int(n_channels), MAX_CHANNELS),
            ("n_trials", int(n_trials), MAX_TRIALS),
            ("n_subjects * n_sessions * n_trials * epochs_per_trial (epochs)",
             recordings * int(n_trials) * int(epochs_per_trial), MAX_EPOCHS),
            ("epoch_sec * fs (samples per epoch)", int(round(float(epoch_sec) * float(fs))), MAX_SAMPLES_PER_EPOCH),
        ):
            if value > limit:
                raise ValueError(
                    f"the synthetic adapter generates at most {limit} for {name}, got {value}; it exists to "
                    "exercise the pipeline, and more would exhaust memory while planning or loading"
                )
        self.n_subjects = int(n_subjects)
        self.n_sessions = int(n_sessions)
        self.n_trials = int(n_trials)
        self.epochs_per_trial = int(epochs_per_trial)
        self.n_channels = int(n_channels)
        self.n_classes = int(n_classes)
        self.fs = float(fs)
        self.epoch_sec = float(epoch_sec)
        self.effect_size = float(effect_size)
        self.drift = float(drift)
        self.noise = float(noise)
        self.subject_signature = float(subject_signature)
        self.label_level = LabelLevel(label_level)
        self.repeated_stimuli = bool(repeated_stimuli)
        self.seed = int(seed)
        self.target = str(target)
        self.hash_cache: HashCache = HashCache(None)

    @property
    def label_names(self) -> tuple[str, ...]:
        return tuple(f"class{i}" for i in range(self.n_classes))

    @property
    def ch_names(self) -> tuple[str, ...]:
        return tuple(f"CH{i}" for i in range(self.n_channels))

    def generator_params(self) -> dict[str, Any]:
        return {
            "n_subjects": self.n_subjects, "n_sessions": self.n_sessions, "n_trials": self.n_trials,
            "epochs_per_trial": self.epochs_per_trial, "n_channels": self.n_channels,
            "n_classes": self.n_classes, "fs": self.fs, "epoch_sec": self.epoch_sec,
            "effect_size": self.effect_size, "drift": self.drift, "noise": self.noise,
            "subject_signature": self.subject_signature, "label_level": self.label_level.value,
            "seed": self.seed,
        }

    def capabilities(self, root: Path | None = None) -> Capabilities:
        trials = tuple(range(1, self.n_trials + 1))
        trial_labels = {}
        if self.label_level is LabelLevel.TRIAL:
            trial_labels = {trial: (trial - 1) % self.n_classes for trial in trials}
        return Capabilities(
            dataset_id=self.id,
            n_subjects=self.n_subjects,
            sessions_per_subject={s: self.n_sessions for s in range(1, self.n_subjects + 1)},
            session_ids=tuple(range(1, self.n_sessions + 1)),
            label_level=self.label_level,
            cross_day=False,
            ch_names=self.ch_names,
            fs=self.fs,
            label_names=self.label_names,
            hop_sec=self.epoch_sec,
            epoch_sec=self.epoch_sec,
            n_trials_per_session=self.n_trials,
            trial_ids=trials,
            min_epochs_per_trial=self.epochs_per_trial,
            max_epochs_per_trial=self.epochs_per_trial,
            trial_labels=trial_labels,
            recordings=tuple(
                (subject, session)
                for subject in range(1, self.n_subjects + 1)
                for session in range(1, self.n_sessions + 1)
            ),
            repeated_stimuli=self.repeated_stimuli,
            subjects=tuple(range(1, self.n_subjects + 1)),
            extras={"synthetic": True, "complete_walk": True},
            session_onset="cumulative",
            target_name=None if self.target == "none" else "label",
            target_level=None if self.target == "none" else self.label_level,
        )

    def manifest(self, root: Path | None = None) -> list[dict[str, Any]]:
        return [
            self._manifest_row(subject, session)
            for subject in range(1, self.n_subjects + 1)
            for session in range(1, self.n_sessions + 1)
        ]

    def _manifest_row(self, subject: int, session: int) -> dict[str, Any]:
        return {"subject_id": subject, "session_id": session, "generator": self.generator_params()}

    def iter_recordings(
        self,
        root: Path | None = None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]:
        only_subjects = set(subjects) if subjects is not None else None
        only_sessions = set(sessions) if sessions is not None else None
        for subject in range(1, self.n_subjects + 1):
            if only_subjects is not None and subject not in only_subjects:
                continue
            for session in range(1, self.n_sessions + 1):
                if only_sessions is not None and session not in only_sessions:
                    continue
                yield self._recording(subject, session)

    def load(self, root: Path | None = None) -> EpochSet:
        return concat_epoch_sets(list(self.iter_recordings(root)))

    def _recording(self, subject: int, session: int) -> EpochSet:
        rng = np.random.default_rng([self.seed, subject, session])
        pattern = np.random.default_rng([self.seed, subject, _SIGNATURE_STREAM]).normal(size=self.n_channels)
        gain = np.clip(1.0 + self.subject_signature * pattern, 0.1, None).reshape(1, -1, 1)
        samples = int(round(self.epoch_sec * self.fs))
        time = np.arange(samples) / self.fs
        frequencies = np.asarray(CLASS_FREQUENCIES[: self.n_classes])
        offset = rng.normal(scale=self.drift, size=(1, self.n_channels, 1))

        blocks: list[np.ndarray] = []
        columns: dict[str, list[np.ndarray]] = {
            k: [] for k in ("subject", "session", "trial", "label", "onset", "session_onset")
        }
        for trial in range(1, self.n_trials + 1):
            labels = self._labels(subject, session, trial, rng)
            noise = rng.normal(scale=self.noise, size=(self.epochs_per_trial, self.n_channels, samples))
            wave = self.effect_size * np.sin(
                2 * np.pi * frequencies[labels].reshape(-1, 1, 1) * time.reshape(1, 1, -1)
            )
            blocks.append((noise + wave) * gain + offset)
            columns["subject"].append(np.full(self.epochs_per_trial, subject))
            columns["session"].append(np.full(self.epochs_per_trial, session))
            columns["trial"].append(np.full(self.epochs_per_trial, trial))
            columns["label"].append(labels)
            columns["onset"].append(np.arange(self.epochs_per_trial) * self.epoch_sec)
            columns["session_onset"].append(
                ((trial - 1) * self.epochs_per_trial + np.arange(self.epochs_per_trial)) * self.epoch_sec
            )

        labels = np.concatenate(columns["label"])
        index = EpochIndex(
            subject_id=np.concatenate(columns["subject"]),
            session_id=np.concatenate(columns["session"]),
            trial_id=np.concatenate(columns["trial"]),
            label=labels,
            onset_sec=np.concatenate(columns["onset"]),
            label_level=self.label_level,
            fs=self.fs,
            label_names=self.label_names,
            hop_sec=self.epoch_sec,
            session_onset_sec=np.concatenate(columns["session_onset"]),
            target=None if self.target == "none" else labels.astype(np.float64),
            target_name=None if self.target == "none" else "label",
        )
        return EpochSet(
            index=index,
            x=np.concatenate(blocks),
            ch_names=self.ch_names,
            dataset_meta={
                "dataset_id": self.id,
                "synthetic": True,
                "note": (
                    "synthetic recordings: a number from this adapter says the pipeline "
                    "runs, not that anything is true of EEG"
                ),
                "recordings": [self._manifest_row(subject, session)],
            },
        )

    def _labels(self, subject: int, session: int, trial: int, rng: np.random.Generator) -> np.ndarray:
        if self.label_level is LabelLevel.EPOCH:
            return rng.integers(0, self.n_classes, size=self.epochs_per_trial)
        if self.label_level is LabelLevel.SUBJECT:
            value = (subject - 1) % self.n_classes
        elif self.label_level is LabelLevel.SESSION:
            value = (session - 1) % self.n_classes
        else:
            value = (trial - 1) % self.n_classes
        return np.full(self.epochs_per_trial, value, dtype=np.int64)
