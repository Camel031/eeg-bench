"""Recording-id leak diagnostic.

How much recording identity do the assembled features still carry? Every row
of the design matrix is labelled with its recording's number, recordings
sorted by (subject, session); every stride-th row of the whole matrix is kept
(one global stride, as in Z[::6]); and an internal random forest (sqrt
features, a fixed random_state) is cross-validated on those rows. The mean
fold accuracy against chance, one over the number of recordings, says how far
the features name the recording. The source probe is the source pipeline's
norm_diagnostic.py (with its make_rf forest of 200 trees) and band_ref.py and
bandpair.py (120 trees); the default follows the latter.

grouping none cross-validates with an explicitly built, unshuffled
StratifiedKFold, which is what cross_val_score(cv=k) does, so it reproduces the
source numbers exactly. grouping trial, the default, splits the sorted
distinct trial ids of the kept rows into cv contiguous blocks and holds each
block out in turn (a PredefinedSplit), so no trial is on both sides of a fold
and neighbouring epochs of one trial cannot carry the answer. The blocks are
cut from the trial ids of all recordings together, so a recording whose kept
rows all fall in one block (a session that holds one trial, or only trials
of one block) has no training row in the fold that holds that block out, and
its rows there would count as misses however well the features name it. Such
a recording is refused: before loading when the dataset declares that it
holds a single trial (trial_ids_by_recording), and on the real index after
the split, before any fit.

The diagnostic also reports var_ratio, norm_diagnostic's between-recording
variance of the per-recording means over the mean within-recording variance,
averaged over columns and computed on every row; it is null when a column is
constant within every recording, as the source's mean of a ratio with a NaN
denominator is.

It runs once per control seed on the design matrix before any fold
preprocessing (a three-dimensional design would be flattened to rows first),
and changes no main number. Its random_state is not a control seed: it is
named so that nobody reads it as one, and it does not move into seeds.control.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import PredefinedSplit, StratifiedKFold

from eegbench.capabilities import Capabilities
from eegbench.epochs import DesignMatrix, EpochIndex
from eegbench.registry import register
from eegbench.spec.schema import SEED_MAX

GROUPINGS = ("trial", "none")
VARIANCE_FLOOR = 1e-12
"""A column whose mean within-recording variance is below this has no defined ratio (norm_diagnostic.py:84)."""

RECORDING_ID_LEAK_DOCS: dict[str, str] = {
    "enabled": (
        "When true, a random forest is cross-validated on every stride-th row of the assembled design "
        "matrix to predict which recording each row came from, once per control seed; the main numbers "
        "do not change."
    ),
    "grouping": (
        "How the rows are split into folds: contiguous blocks of sorted trial ids held out in turn, or an "
        "unshuffled stratified k-fold over rows that reproduces the source cross_val_score exactly."
    ),
    "cv": "Number of cross-validation folds; at least 2.",
    "stride": (
        "Keep every stride-th row of the whole design matrix, counted across recordings, before cross-validating; "
        "the source probe kept every sixth row."
    ),
    "n_estimators": (
        "Number of trees of the internal random forest. The source band_ref.py and bandpair.py used 120; "
        "norm_diagnostic.py used 200 through its shared make_rf."
    ),
    "random_state": (
        "Seed of the internal random forest, 0 to 2**32 - 1. It is not a control seed and does not move "
        "into seeds.control; the source probe used 42."
    ),
}

RECORDING_ID_LEAK_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "grouping": {
        "trial": (
            "Sorted trial ids are cut into cv contiguous blocks and each block is held out, so no trial spans a fold; "
            "a recording whose rows fall in one block is refused."
        ),
        "none": "An unshuffled StratifiedKFold over the kept rows, reproducing the source cross_val_score(cv=k).",
    },
}


@register(
    "control",
    "recording_id_leak",
    defaults={"enabled": False, "grouping": "trial", "cv": 3, "stride": 6, "n_estimators": 120, "random_state": 42},
    choices={"grouping": GROUPINGS},
    docs=RECORDING_ID_LEAK_DOCS,
    choice_docs=RECORDING_ID_LEAK_CHOICE_DOCS,
)
class RecordingIdLeak:
    """Cross-validate a random forest that names each row's recording from the assembled design matrix."""

    id = "recording_id_leak"
    application_point = "diagnostic"

    def __init__(
        self,
        enabled: bool = False,
        grouping: str = "trial",
        cv: int = 3,
        stride: int = 6,
        n_estimators: int = 120,
        random_state: int = 42,
    ) -> None:
        if grouping not in GROUPINGS:
            raise ValueError(f"unknown grouping '{grouping}'; supported groupings are: {', '.join(GROUPINGS)}")
        if int(cv) < 2:
            raise ValueError(f"cv must be at least 2, got {cv}")
        if int(stride) < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be at least 1, got {n_estimators}")
        if not 0 <= int(random_state) <= SEED_MAX:
            raise ValueError(f"random_state must be from 0 to {SEED_MAX}, got {random_state}")
        self.enabled = bool(enabled)
        self.grouping = grouping
        self.cv = int(cv)
        self.stride = int(stride)
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)

    def check_capabilities(self, capabilities: Capabilities, control_seeds: Sequence[int] = ()) -> list[str]:
        """What the declared recordings, trial ids and trial lengths rule out, asked before loading."""
        if not self.enabled:
            return []
        problems = []
        recordings = list(capabilities.recordings)
        if recordings and len(recordings) < 2:
            problems.append(
                f"recording_id_leak needs at least 2 recordings to tell apart, and the selection has {len(recordings)}"
            )
        if self.grouping == "trial" and capabilities.trial_ids and len(capabilities.trial_ids) < self.cv:
            problems.append(
                f"recording_id_leak grouping trial holds out blocks of trial ids, and the selection declares "
                f"{len(capabilities.trial_ids)} trial id(s), fewer than cv {self.cv}; lower cv or use grouping none"
            )
        by_recording = capabilities.trial_ids_by_recording or {}
        if self.grouping == "trial" and recordings and by_recording:
            # A recording holding one trial keeps all its rows in the block of that trial, whatever the other
            # recordings hold, so the fold holding that block out trains on none of its rows.
            lone = [key for key in recordings if key in by_recording and len(by_recording[key]) == 1]
            if lone:
                named = ", ".join(f"subject {subject} session {session}" for subject, session in lone[:4])
                more = f" and {len(lone) - 4} more" if len(lone) > 4 else ""
                problems.append(
                    f"recording_id_leak grouping trial holds out blocks of trial ids, and {named}{more} "
                    "declare(s) a single trial, so the fold that holds that trial out trains on none of the "
                    "recording's rows and counts every one of them as a miss; use grouping none, or select "
                    "recordings that hold more than one trial"
                )
        longest = capabilities.max_epochs_per_trial
        if recordings and capabilities.trial_ids and longest:
            for subject, session in recordings:
                trials = by_recording.get((subject, session), capabilities.trial_ids)
                most = -(-len(trials) * int(longest) // self.stride)
                if most < self.cv:
                    problems.append(
                        f"recording_id_leak keeps every {self.stride}th row, which leaves subject {subject} session "
                        f"{session} at most {most} row(s), fewer than cv {self.cv}; lower stride or cv"
                    )
                    break
        return problems

    def check_index(self, index: EpochIndex) -> list[str]:
        """The same limits on the real index, asked after the split and before any fit."""
        if not self.enabled:
            return []
        rows = _kept_rows(index.n_epochs, self.stride)
        recording = index.recording_key()
        n_recordings = int(len(np.unique(recording)))
        if n_recordings < 2:
            return [f"recording_id_leak needs at least 2 recordings to tell apart, and the data has {n_recordings}"]
        problems = []
        counts = _rows_per_recording(index, rows)
        short = {name: count for name, count in counts.items() if count < self.cv}
        missing = n_recordings - len(counts)
        if short or missing:
            named = dict(list(short.items())[:4])
            problems.append(
                f"recording_id_leak keeps every {self.stride}th row, which leaves recording(s) {named}"
                f"{f' and {missing} with none' if missing else ''} with fewer rows than cv {self.cv}; lower "
                "stride or cv"
            )
        if self.grouping == "trial":
            distinct = len(np.unique(index.trial_id[rows]))
            if distinct < self.cv:
                problems.append(
                    f"recording_id_leak grouping trial holds out blocks of trial ids, and the kept rows hold "
                    f"{distinct} trial id(s), fewer than cv {self.cv}; lower cv or use grouping none"
                )
            else:
                lone = _single_block_recordings(index, rows, self.cv)
                if lone:
                    problems.append(
                        f"recording_id_leak grouping trial holds out blocks of trial ids, and the kept rows of "
                        f"recording(s) {', '.join(lone[:4])}{f' and {len(lone) - 4} more' if len(lone) > 4 else ''} "
                        "all fall in one block, so the fold that holds that block out trains on none of their rows "
                        "and counts every one of them as a miss; use grouping none, or select recordings whose "
                        "trials span more than one block"
                    )
        return problems

    def diagnostic_fields(self, index: EpochIndex) -> dict[str, Any]:
        """The fields every control seed shares."""
        n_recordings = int(len(np.unique(index.recording_key())))
        return {
            "grouping": self.grouping,
            "cv": self.cv,
            "stride": self.stride,
            "estimator": {
                "id": "random_forest",
                "n_estimators": self.n_estimators,
                "max_features": "sqrt",
                "random_state": self.random_state,
            },
            "n_recordings": n_recordings,
            "chance": 1.0 / n_recordings if n_recordings else None,
        }

    def diagnose(self, design: DesignMatrix, index: EpochIndex, n_jobs: int = 1) -> dict[str, Any]:
        """The cross-validated recording-id accuracy on one control seed's design matrix."""
        x = np.asarray(design.x, dtype=np.float64).reshape(design.x.shape[0], -1)
        recording = index.recording_key()
        rows = _kept_rows(len(x), self.stride)
        x_kept, y_kept = x[rows], recording[rows]
        if self.grouping == "none":
            splits = StratifiedKFold(n_splits=self.cv).split(x_kept, y_kept)
        else:
            splits = PredefinedSplit(trial_block_folds(index.trial_id[rows], self.cv)).split()
        accuracies = []
        for train, test in splits:
            forest = RandomForestClassifier(
                n_estimators=self.n_estimators, max_features="sqrt", random_state=self.random_state,
                n_jobs=int(n_jobs),
            )
            forest.fit(x_kept[train], y_kept[train])
            accuracies.append(float(forest.score(x_kept[test], y_kept[test])))
        ratio = _variance_ratio(x, recording)
        return {
            "accuracy": float(np.mean(accuracies)),
            "cv_accuracies": accuracies,
            "n_rows": int(len(rows)),
            "rows_per_recording": _rows_per_recording(index, rows),
            "var_ratio": ratio if np.isfinite(ratio) else None,
        }


def trial_block_folds(trial_ids: np.ndarray, cv: int) -> np.ndarray:
    """The test fold of every row: the sorted distinct trial ids cut into cv contiguous blocks."""
    trial_ids = np.asarray(trial_ids)
    folds = np.empty(len(trial_ids), dtype=np.int64)
    for fold, block in enumerate(np.array_split(np.unique(trial_ids), cv)):
        folds[np.isin(trial_ids, block)] = fold
    return folds


def _single_block_recordings(index: EpochIndex, rows: np.ndarray, cv: int) -> list[str]:
    """The recordings, named as the record names them (s01_e1), whose kept rows all fall in one trial block."""
    folds = trial_block_folds(index.trial_id[rows], cv)
    pairs = np.stack([index.subject_id[rows], index.session_id[rows]], axis=1)
    if not len(pairs):
        return []
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    return [
        f"s{int(subject):02d}_e{int(session)}"
        for position, (subject, session) in enumerate(unique)
        if len(np.unique(folds[inverse == position])) < 2
    ]


def _kept_rows(n_rows: int, stride: int) -> np.ndarray:
    return np.arange(0, n_rows, stride)


def _rows_per_recording(index: EpochIndex, rows: np.ndarray) -> dict[str, int]:
    """Kept rows per recording, named as the record names recordings (s01_e1), in (subject, session) order."""
    pairs = np.stack([index.subject_id[rows], index.session_id[rows]], axis=1)
    if not len(pairs):
        return {}
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    return {f"s{int(s):02d}_e{int(e)}": int(n) for (s, e), n in zip(unique, counts)}


def _variance_ratio(x: np.ndarray, recording: np.ndarray) -> float:
    """norm_diagnostic.py:81-84: mean over columns of between-recording over mean within-recording variance."""
    keys = np.unique(recording)
    between = np.array([x[recording == key].mean(0) for key in keys]).var(0)
    within = np.array([x[recording == key].var(0) for key in keys]).mean(0)
    return float(np.mean(between / np.where(within < VARIANCE_FLOOR, np.nan, within)))
