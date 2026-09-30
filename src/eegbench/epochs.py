"""The unified epoch representation shared by every layer.

Every dataset adapter produces an EpochSet and every downstream layer accepts
one, so the invariants enforced here are the ones nothing else has to
re-check. The important one is the label level: an adapter declares the height
a label is inherited from, and this module refuses to build an index whose
labels move below that height. A protocol compares its grouping level against
this declaration to decide whether a split cuts the shortcut.

The design document speaks of labels at the trial or block level. A block is a
trial here: a dataset whose label changes per block (Dortmund's eyes-open and
eyes-closed blocks) writes each block as a trial_id, and `LabelLevel("block")`
is accepted as the trial level.

Two optional index columns describe an epoch beyond its trial. stimulus_id
names the stimulus the epoch belongs to, as text; an adapter that does not set
it gets its trial id written as text, which is right whenever a trial id names
the same stimulus in every recording (SEED's clips). The replayed-stimulus
warning compares these ids, so a dataset whose trial numbers repeat but whose
stimuli do not (every lane departure of a drive) is not flagged. session_onset_sec
is the epoch's start in seconds since the start of its session recording,
and NaN wherever the adapter cannot know it; NaN is the one representation of
unknown, per row, so recordings with and without the information concatenate.
Neither column is a spec field, and neither enters the record rows.

A continuous target for the regression task (a reaction time, a sleepiness
score) is a column of its own, target, float64 and finite on every epoch,
named by target_name; both are None when the dataset offers none. It never
goes through label, which stays an integer code, because casting a float
label to int64 would truncate it without a word. The adapter's capabilities
declare the level the target is constant within (target_level), which may
differ from the label's; the regression task checks it once the epochs are
loaded.

A FeatureSet declares what its channel axis holds: electrodes (every feature
of the earlier batches), or electrode pairs, as a covariance or its tangent
vector puts there, named 'A~B'. The band axis then holds filter streams.
Steps declare which kinds they accept, and the plan checks the two.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Mapping

import numpy as np

_INDEX_COLUMNS = ("subject_id", "session_id", "trial_id", "label")
CHANNEL_KINDS = ("electrode", "pair")
"""What a FeatureSet's channel axis may hold: single electrodes, or electrode pairs."""


class LabelLevel(str, Enum):
    """The height a label is inherited from."""

    SUBJECT = "subject"
    SESSION = "session"
    TRIAL = "trial"
    EPOCH = "epoch"

    @classmethod
    def _missing_(cls, value: object) -> "LabelLevel | None":
        if value == "block":
            return cls.TRIAL
        return None

    @property
    def grouping_columns(self) -> tuple[str, ...]:
        """Columns whose combination the label is constant within."""
        if self is LabelLevel.SUBJECT:
            return ("subject_id",)
        if self is LabelLevel.SESSION:
            return ("subject_id", "session_id")
        if self is LabelLevel.TRIAL:
            return ("subject_id", "session_id", "trial_id")
        return ()


@dataclass(frozen=True)
class EpochIndex:
    """Per-epoch bookkeeping: who, when, which trial, which label."""

    subject_id: np.ndarray
    session_id: np.ndarray
    trial_id: np.ndarray
    label: np.ndarray
    onset_sec: np.ndarray
    label_level: LabelLevel
    fs: float
    label_names: tuple[str, ...]
    hop_sec: float | None = None
    stimulus_id: np.ndarray | None = None
    session_onset_sec: np.ndarray | None = None
    target: np.ndarray | None = None
    target_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "label_names", tuple(self.label_names))
        self._check_target()
        if self.hop_sec is not None:
            object.__setattr__(self, "hop_sec", float(self.hop_sec))
            if self.hop_sec <= 0:
                raise ValueError(f"hop_sec must be positive, got {self.hop_sec}")
        object.__setattr__(self, "fs", float(self.fs))
        object.__setattr__(self, "label_level", LabelLevel(self.label_level))
        for name in _INDEX_COLUMNS:
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        object.__setattr__(self, "onset_sec", np.asarray(self.onset_sec, dtype=np.float64))
        object.__setattr__(self, "stimulus_id", _stimulus_ids(self.stimulus_id, self.trial_id))
        if self.session_onset_sec is None:
            object.__setattr__(self, "session_onset_sec", np.full(len(self.subject_id), np.nan))
        else:
            object.__setattr__(self, "session_onset_sec", np.asarray(self.session_onset_sec, dtype=np.float64))

        n = len(self.subject_id)
        optional = ("target",) if self.target is not None else ()
        for name in _INDEX_COLUMNS[1:] + ("onset_sec", "stimulus_id", "session_onset_sec") + optional:
            column = getattr(self, name)
            if column.ndim != 1 or len(column) != n:
                raise ValueError(
                    f"{name} has length {len(column)} but subject_id has length {n}; all index columns must be "
                    "one row per epoch"
                )
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        if n and (self.stimulus_id == "").any():
            raise ValueError("stimulus_id holds an empty stimulus id; every epoch needs a non-empty one")
        known = self.session_onset_sec[~np.isnan(self.session_onset_sec)]
        if len(known) and (not np.isfinite(known).all() or known.min() < 0):
            raise ValueError(
                "session_onset_sec must be seconds since the session recording started (at least 0), or NaN "
                f"where unknown; got values from {known.min()} to {known.max()}"
            )
        if len(self.label_names) == 0:
            raise ValueError("label_names must not be empty")
        if n and (self.label.min() < 0 or self.label.max() >= len(self.label_names)):
            raise ValueError(
                f"label values must index label_names (0..{len(self.label_names) - 1}), got range "
                f"{self.label.min()}..{self.label.max()}"
            )
        self._check_label_level()

    def _check_target(self) -> None:
        """The target as a float64 column with its name, or neither; a value that is not finite is refused."""
        if self.target is None:
            if self.target_name is not None:
                raise ValueError(f"target_name {self.target_name!r} is given without target values")
            return
        if not isinstance(self.target_name, str) or not self.target_name:
            raise ValueError("a target needs a non-empty target_name saying what it measures")
        try:
            target = np.asarray(self.target, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"target must hold numbers, got {error}") from None
        if target.ndim != 1:
            raise ValueError(f"target must be one value per epoch, got shape {target.shape}")
        if not np.isfinite(target).all():
            raise ValueError(
                f"target '{self.target_name}' holds {int((~np.isfinite(target)).sum())} value(s) that are not "
                "finite; every epoch of a dataset with a target needs a finite value"
            )
        object.__setattr__(self, "target", target)

    def _check_label_level(self) -> None:
        columns = self.label_level.grouping_columns
        if not columns or self.n_epochs == 0:
            return
        keys = np.stack([getattr(self, name) for name in columns], axis=1)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        for group in np.unique(inverse):
            labels = np.unique(self.label[inverse == group])
            if len(labels) > 1:
                offending = keys[inverse == group][0]
                where = ", ".join(f"{c}={v}" for c, v in zip(columns, offending))
                raise ValueError(
                    f"label_level={self.label_level.value} declares the label is constant within "
                    f"({', '.join(columns)}), but {where} carries labels {labels.tolist()}"
                )

    @property
    def n_epochs(self) -> int:
        return int(len(self.subject_id))

    def require_hop_sec(self) -> float:
        """Seconds between consecutive epochs of a trial, declared or read off the onsets."""
        if self.hop_sec is not None:
            return self.hop_sec
        keys = np.stack([self.subject_id, self.session_id, self.trial_id], axis=1)
        order = np.lexsort((self.onset_sec, keys[:, 2], keys[:, 1], keys[:, 0]))
        same_trial = np.all(keys[order][1:] == keys[order][:-1], axis=1)
        steps = np.diff(self.onset_sec[order])[same_trial]
        steps = steps[steps > 0]
        if len(steps) == 0:
            raise ValueError(
                "the epoch spacing cannot be read off the onsets because no trial has two epochs; the adapter "
                "must declare hop_sec"
            )
        if not np.allclose(steps, steps[0]):
            raise ValueError(
                f"epochs within trials are unevenly spaced ({steps.min()} to {steps.max()} s); the adapter must "
                "declare hop_sec"
            )
        return float(steps[0])

    def select(self, rows: np.ndarray) -> "EpochIndex":
        rows = np.asarray(rows)
        return replace(
            self,
            subject_id=self.subject_id[rows],
            session_id=self.session_id[rows],
            trial_id=self.trial_id[rows],
            label=self.label[rows],
            onset_sec=self.onset_sec[rows],
            stimulus_id=self.stimulus_id[rows],
            session_onset_sec=self.session_onset_sec[rows],
            target=None if self.target is None else self.target[rows],
        )

    def recording_key(self) -> np.ndarray:
        """One integer per (subject, session), computed once per index."""
        cached = self.__dict__.get("_recording_key")
        if cached is None:
            keys = np.stack([self.subject_id, self.session_id], axis=1)
            _, inverse = np.unique(keys, axis=0, return_inverse=True)
            cached = inverse.reshape(-1).astype(np.int64)
            self.__dict__["_recording_key"] = cached
        return cached


@dataclass(frozen=True)
class EpochSet:
    """Waveform-level epochs: (epochs, channels, samples)."""

    index: EpochIndex
    x: np.ndarray
    ch_names: tuple[str, ...]
    dataset_meta: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ch_names", tuple(self.ch_names))
        object.__setattr__(self, "x", np.asarray(self.x))
        object.__setattr__(self, "dataset_meta", dict(self.dataset_meta or {}))
        if self.x.ndim != 3:
            raise ValueError(f"x must be (epochs, channels, samples), got shape {self.x.shape}")
        if self.x.shape[0] != self.index.n_epochs:
            raise ValueError(f"x has {self.x.shape[0]} epochs but the index has n_epochs={self.index.n_epochs}")
        if self.x.shape[1] != len(self.ch_names):
            raise ValueError(f"x has {self.x.shape[1]} channels but ch_names has {len(self.ch_names)} entries")

    @property
    def n_channels(self) -> int:
        return int(self.x.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[2])

    def select(self, rows: np.ndarray) -> "EpochSet":
        rows = np.asarray(rows)
        return replace(self, index=self.index.select(rows), x=self.x[rows])


@dataclass(frozen=True)
class FeatureSet:
    """Feature-level epochs: (epochs, channels, bands).

    channel_kind names what the channel axis holds, one of CHANNEL_KINDS:
    electrode, or pair for features indexed by electrode pairs.
    """

    index: EpochIndex
    x: np.ndarray
    ch_names: tuple[str, ...]
    band_names: tuple[str, ...]
    channel_kind: str = "electrode"

    def __post_init__(self) -> None:
        if self.channel_kind not in CHANNEL_KINDS:
            raise ValueError(
                f"channel_kind {self.channel_kind!r} is not one of {', '.join(CHANNEL_KINDS)}"
            )
        object.__setattr__(self, "ch_names", tuple(self.ch_names))
        object.__setattr__(self, "band_names", tuple(self.band_names))
        object.__setattr__(self, "x", np.asarray(self.x, dtype=np.float64))
        if self.x.ndim != 3:
            raise ValueError(f"x must be (epochs, channels, bands), got shape {self.x.shape}")
        if self.x.shape[0] != self.index.n_epochs:
            raise ValueError(f"x has {self.x.shape[0]} epochs but the index has n_epochs={self.index.n_epochs}")
        if self.x.shape[1] != len(self.ch_names):
            raise ValueError(f"x has {self.x.shape[1]} channels but ch_names has {len(self.ch_names)} entries")
        if self.x.shape[2] != len(self.band_names):
            raise ValueError(f"x has {self.x.shape[2]} bands but band_names has {len(self.band_names)} entries")

    @property
    def n_channels(self) -> int:
        return int(self.x.shape[1])

    @property
    def n_bands(self) -> int:
        return int(self.x.shape[2])

    def with_values(self, x: np.ndarray, band_names: tuple[str, ...] | None = None) -> "FeatureSet":
        return replace(self, x=x, band_names=band_names or self.band_names)

    def select(self, rows: np.ndarray) -> "FeatureSet":
        """The given rows, in the given order, with their index rows; names and channel kind are kept."""
        rows = np.asarray(rows, dtype=np.int64)
        return replace(self, index=self.index.select(rows), x=self.x[rows])


@dataclass(frozen=True)
class DesignMatrix:
    """Assembled, flattened features: (epochs, columns)."""

    index: EpochIndex
    x: np.ndarray
    column_names: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "column_names", tuple(self.column_names))
        object.__setattr__(self, "x", np.asarray(self.x, dtype=np.float64))
        if self.x.ndim != 2:
            raise ValueError(f"x must be (epochs, columns), got shape {self.x.shape}")
        if self.x.shape[0] != self.index.n_epochs:
            raise ValueError(f"x has {self.x.shape[0]} epochs but the index has n_epochs={self.index.n_epochs}")
        if self.x.shape[1] != len(self.column_names):
            raise ValueError(f"x has {self.x.shape[1]} columns but column_names has {len(self.column_names)} entries")

    @property
    def n_columns(self) -> int:
        return int(self.x.shape[1])


def concat_indexes(parts: "list[EpochIndex]") -> EpochIndex:
    """Stack per-recording indexes into one, checking they agree on the basics."""
    if not parts:
        raise ValueError("nothing to concatenate")
    first = parts[0]
    for part in parts[1:]:
        if part.fs != first.fs:
            raise ValueError(f"sampling rates differ: {first.fs} and {part.fs}")
        if part.label_names != first.label_names:
            raise ValueError(f"label spaces differ: {first.label_names} and {part.label_names}")
        if part.label_level is not first.label_level:
            raise ValueError(f"label levels differ: {first.label_level} and {part.label_level}")
        if part.hop_sec != first.hop_sec:
            raise ValueError(f"epoch spacings differ: {first.hop_sec} and {part.hop_sec}")
        if (part.target is None) != (first.target is None) or part.target_name != first.target_name:
            raise ValueError(
                f"recordings disagree on the target: {first.target_name!r} and {part.target_name!r}, each with or "
                "without values"
            )
    return EpochIndex(
        hop_sec=first.hop_sec,
        subject_id=np.concatenate([p.subject_id for p in parts]),
        session_id=np.concatenate([p.session_id for p in parts]),
        trial_id=np.concatenate([p.trial_id for p in parts]),
        label=np.concatenate([p.label for p in parts]),
        onset_sec=np.concatenate([p.onset_sec for p in parts]),
        label_level=first.label_level,
        fs=first.fs,
        label_names=first.label_names,
        stimulus_id=np.concatenate([p.stimulus_id for p in parts]),
        session_onset_sec=np.concatenate([p.session_onset_sec for p in parts]),
        target=None if first.target is None else np.concatenate([p.target for p in parts]),
        target_name=first.target_name,
    )


def _stimulus_ids(given: Any, trial_id: np.ndarray) -> np.ndarray:
    """Stimulus ids as a text column: the given text or integers, or the trial ids written as text."""
    if given is None:
        values, inverse = np.unique(trial_id, return_inverse=True)
        return np.array([str(value) for value in values], dtype=str)[inverse.reshape(-1)]
    column = np.asarray(given)
    if column.dtype.kind == "U":
        return column
    if column.dtype.kind in "iu" or (column.dtype.kind == "O" and all(isinstance(v, str) for v in column.ravel())):
        return column.astype(str)
    raise ValueError(f"stimulus_id must hold text or integers, got an array of dtype {column.dtype}")


def concat_feature_sets(parts: "list[FeatureSet]") -> FeatureSet:
    """Stack per-recording feature sets; this is where streaming rejoins."""
    if not parts:
        raise ValueError("nothing to concatenate")
    first = parts[0]
    for part in parts[1:]:
        if part.channel_kind != first.channel_kind:
            raise ValueError(
                f"recordings disagree on channel kinds: {first.channel_kind} and {part.channel_kind}"
            )
        if part.ch_names != first.ch_names:
            raise ValueError("recordings disagree on channel names")
        if part.band_names != first.band_names:
            raise ValueError("recordings disagree on band names")
    return FeatureSet(
        index=concat_indexes([p.index for p in parts]),
        x=np.concatenate([p.x for p in parts]),
        ch_names=first.ch_names,
        band_names=first.band_names,
        channel_kind=first.channel_kind,
    )
