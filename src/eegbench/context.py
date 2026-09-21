"""Everything one fold could need, prepared by the runner and handed to a task.

The design matrix is always there. The unflattened features are always there.
The waveform is there only as a lazy source, used only when the estimator
declares it wants waveforms: it re-reads the recordings a fold touches, one at
a time, keeps a few in memory, and checks every re-read against the index and
against the data manifest the run was planned with. The rows a fold asks for
are still returned as one array, so a fold's training waveforms are in memory
together (for SEED's cross-subject protocol, 42 training recordings at about
0.34 GB each, about 14 GB); an estimator that needs less has to ask for fewer
rows at a time.

Fold-scoped preprocessing (a scaler, a PCA) is fitted here on the fold's
training rows and applied to its test rows, which is the only place a step
that is not fold safe is allowed to live.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from eegbench.epochs import DesignMatrix, EpochIndex, FeatureSet
from eegbench.errors import CapabilityError, ShortcutBlocked
from eegbench.record import FoldMeta
from eegbench.shortcuts import check_inner_split
from eegbench.spec.fingerprint import values_equal

INPUT_KINDS = ("design", "features", "waveform")


class WaveformSource:
    """Waveforms re-read on demand, one recording at a time, with a small cache."""

    def __init__(
        self,
        dataset: Any,
        montage: Any,
        root: Path | None,
        index: EpochIndex,
        planned_rows: Sequence[Mapping[str, Any]] | None = None,
        cache_size: int = 3,
    ) -> None:
        self.dataset = dataset
        self.montage = montage
        self.root = root
        self.index = index
        self.cache_size = cache_size
        self.planned = {
            (int(row["subject_id"]), int(row["session_id"])): row for row in (planned_rows or [])
        }
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        keys = np.stack([index.subject_id, index.session_id], axis=1)
        self._recording_rows: dict[tuple[int, int], np.ndarray] = {}
        for subject, session in sorted({tuple(int(v) for v in row) for row in keys}):
            self._recording_rows[(subject, session)] = np.flatnonzero(
                (index.subject_id == subject) & (index.session_id == session)
            )

    def rows(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) == 0:
            first = next(iter(self._recording_rows))
            return np.empty((0,) + self._load(first).shape[1:])
        out: np.ndarray | None = None
        for key in sorted({(int(self.index.subject_id[r]), int(self.index.session_id[r])) for r in rows}):
            recording = self._load(key)
            belongs = (self.index.subject_id[rows] == key[0]) & (self.index.session_id[rows] == key[1])
            local = np.searchsorted(self._recording_rows[key], rows[belongs])
            if out is None:
                out = np.empty((len(rows),) + recording.shape[1:], dtype=recording.dtype)
            out[belongs] = recording[local]
        return out

    def _load(self, key: tuple[int, int]) -> np.ndarray:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        parts = list(self.dataset.iter_recordings(self.root, subjects=[key[0]], sessions=[key[1]]))
        if len(parts) != 1:
            raise CapabilityError(f"re-reading subject {key[0]} session {key[1]} gave {len(parts)} recordings")
        planned = self.planned.get(key)
        carried = list((parts[0].dataset_meta or {}).get("recordings", []))
        if self.planned and (planned is None or len(carried) != 1 or not values_equal(carried[0], planned)):
            raise CapabilityError(
                f"re-reading subject {key[0]} session {key[1]} does not match the data manifest the run was planned "
                "with; the data changed while the run was going"
            )
        epochs = self.montage.select(parts[0])
        rows = self._recording_rows[key]
        expected = (self.index.trial_id[rows], self.index.onset_sec[rows])
        if not (
            len(epochs.index.trial_id) == len(rows)
            and np.array_equal(epochs.index.trial_id, expected[0])
            and np.allclose(epochs.index.onset_sec, expected[1])
        ):
            raise CapabilityError(
                f"re-reading subject {key[0]} session {key[1]} does not reproduce the epochs the "
                "features were built from; the adapter's filtering changed what a recording contains"
            )
        self._cache[key] = epochs.x
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return epochs.x


class FittedPipeline:
    """Fold-scoped preprocessing steps followed by a fitted model."""

    def __init__(self, steps: Sequence[Any], model: Any) -> None:
        self.steps = list(steps)
        self.model = model

    def _transform(self, x: np.ndarray) -> np.ndarray:
        for step in self.steps:
            x = step.transform(x)
        return x

    @property
    def classes(self) -> np.ndarray | None:
        return getattr(self.model, "classes", None)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(self._transform(x))

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        return self.model.decision_scores(self._transform(x))

    def effective_params(self) -> dict[str, Any]:
        params = dict(self.model.effective_params())
        if self.steps:
            params["preprocessing"] = [step.effective_params() for step in self.steps]
        return params

    def enrol(self, x: np.ndarray) -> np.ndarray:
        return self.model.enrol(self._transform(x))

    def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        return self.model.score(templates, self._transform(probes))


@dataclass
class FoldContext:
    """One fold, everything it may use, and the helpers that keep it honest."""

    fold: Any
    index: EpochIndex
    design: DesignMatrix
    features: FeatureSet
    estimator: Any
    protocol: Any
    model_seed: int
    control_seed: int | None = None
    waveforms: WaveformSource | None = None
    preprocessing: Sequence[Any] = field(default_factory=list)
    n_jobs: int = -1
    device: str = "cpu"
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def input_kind(self) -> str:
        kind = getattr(self.estimator, "input_kind", "design")
        if kind not in INPUT_KINDS:
            raise CapabilityError(f"estimator '{self.estimator.id}' declares unknown input_kind {kind!r}")
        return kind

    def inputs(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        kind = self.input_kind
        if kind == "design":
            return self.design.x[rows]
        if kind == "features":
            return self.features.x[rows]
        if self.waveforms is None:
            raise CapabilityError("the estimator wants waveforms but no waveform source was prepared")
        return self.waveforms.rows(rows)

    def inner_split(self, train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fit_rows, validation_rows = self.protocol.inner_split(self.index, np.asarray(train_rows), self.model_seed)
        problems = check_inner_split(self.index, self.fold.fold_id, fit_rows, validation_rows)
        if problems:
            raise ShortcutBlocked("; ".join(problems))
        return fit_rows, validation_rows

    def fold_meta(self, train_rows: np.ndarray, test_rows: np.ndarray, class_weight: Any = None) -> FoldMeta:
        train_rows = np.asarray(train_rows, dtype=np.int64)
        inner: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None
        if getattr(self.estimator, "needs_inner_split", False):
            def inner() -> tuple[np.ndarray, np.ndarray]:
                self.usage["inner_split"] = self.usage.get("inner_split", 0) + 1
                return self.inner_split(train_rows)
        return FoldMeta(
            fold_id=self.fold.fold_id,
            train_rows=train_rows,
            test_rows=np.asarray(test_rows, dtype=np.int64),
            class_weight=class_weight,
            label_names=self.index.label_names,
            n_jobs=self.n_jobs,
            device=self.device,
            inner_split=inner,
            groups={
                "subject_id": self.index.subject_id[train_rows],
                "session_id": self.index.session_id[train_rows],
                "trial_id": self.index.trial_id[train_rows],
            },
            input_kind=self.input_kind,
            ch_names=self.features.ch_names,
            band_names=self.features.band_names,
            column_names=self.design.column_names,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, meta: FoldMeta) -> tuple[FittedPipeline, float]:
        started = time.perf_counter()
        if self.preprocessing and len(x_train) == 0:
            raise CapabilityError(
                f"fold {self.fold.fold_id} has no training row to fit its preprocessing steps on"
            )
        steps = []
        for step in self.preprocessing:
            fitted = step.fit(x_train)
            x_train = fitted.transform(x_train)
            steps.append(fitted)
        model = self.estimator.fit(x_train, y_train, meta, seed=self.model_seed)
        return FittedPipeline(steps, model), time.perf_counter() - started
