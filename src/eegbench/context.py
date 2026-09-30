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
that is not fold safe is allowed to live. A step is fitted as fit(x) unless it
declares fit_needs, a list of names from FIT_NEEDS; it is then fitted as
fit(x, inputs), where inputs is a StepFitInputs holding only the fields it
named, each aligned with the training rows. planning_step_inputs gives the
same inputs, as far as they are known, for the plan's skeleton folds, and
planning_fold_problems collects what the steps refuse on those folds.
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
FIT_NEEDS = ("labels", "groups", "columns", "seed", "test_subjects")
"""What a fold step may ask for, besides its training rows, by naming it in fit_needs."""


@dataclass(frozen=True)
class StepFitInputs:
    """The inputs a fold step asked for in fit_needs; a field it did not name is None.

    labels is the record's label code of each training row, from the fold's
    index (the classification target, not the subject a verification scorer
    is trained on). groups maps subject_id, session_id and trial_id to their
    value on each training row. Both follow the order of the rows the step is
    fitted on. columns is the design's column names, given only to the first
    step, because the steps after it receive another step's output. seed is
    the model seed of the fit, and test_subjects the sorted subject ids with a
    test row in the fold.
    """

    labels: np.ndarray | None = None
    groups: Mapping[str, np.ndarray] | None = None
    columns: tuple[str, ...] | None = None
    seed: int | None = None
    test_subjects: np.ndarray | None = None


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

    def score_pairs(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        """One score per row, templates[i] against probes[i]: the model's score_pairs, or its score pair by pair."""
        probes = self._transform(probes)
        pairwise = getattr(self.model, "score_pairs", None)
        if callable(pairwise):
            return np.asarray(pairwise(templates, probes), dtype=float)
        out = np.empty(len(probes))
        for row in range(len(probes)):
            score = np.asarray(self.model.score(templates[row:row + 1], probes[row:row + 1]), dtype=float)
            if score.shape != (1, 1):
                raise CapabilityError(
                    f"the scorer returned scores of shape {score.shape} for one template and one probe; "
                    "expected (1, 1)"
                )
            out[row] = score[0, 0]
        return out


@dataclass
class FoldContext:
    """One fold, everything it may use, and the helpers that keep it honest.

    Task code names rows globally, as rows of index (fold.train, fold.test),
    and reads the estimator's input at those rows only through inputs(rows).
    design and features are not indexed by global rows: under a fold-fitted
    representation step they hold only the rows local_rows lists (row i of
    design.x is index row local_rows[i]), so design.x[fold.test] would read
    other epochs or fail. Read their column, channel and band names from them,
    not their values.
    """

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
    num_workers: int = 0
    local_rows: np.ndarray | None = None
    """The index rows the design and features hold, sorted, when they hold only some (a fold-fitted
    representation covers the recordings its fold touches); None when they hold every row. inputs(rows)
    translates global rows through it; nothing else does."""
    pair_seed: int | None = None
    """The seeds.pair value a task that samples verification pairs draws them with; None for every other task."""

    @property
    def input_kind(self) -> str:
        kind = getattr(self.estimator, "input_kind", "design")
        if kind not in INPUT_KINDS:
            raise CapabilityError(f"estimator '{self.estimator.id}' declares unknown input_kind {kind!r}")
        return kind

    def inputs(self, rows: np.ndarray) -> np.ndarray:
        """The estimator's input at the given index rows, which task code always names globally."""
        rows = np.asarray(rows, dtype=np.int64)
        kind = self.input_kind
        if kind != "waveform" and self.local_rows is not None:
            rows = self._local_positions(rows)
        if kind == "design":
            return self.design.x[rows]
        if kind == "features":
            return self.features.x[rows]
        if self.waveforms is None:
            raise CapabilityError("the estimator wants waveforms but no waveform source was prepared")
        return self.waveforms.rows(rows)

    def _local_positions(self, rows: np.ndarray) -> np.ndarray:
        local = np.asarray(self.local_rows, dtype=np.int64)
        positions = np.searchsorted(local, rows)
        inside = positions < len(local)
        found = np.zeros(len(rows), dtype=bool)
        found[inside] = local[positions[inside]] == rows[inside]
        if not found.all():
            raise CapabilityError(
                f"fold {self.fold.fold_id} asked for {int((~found).sum())} row(s) its representation does not hold "
                f"(first: row {int(rows[~found][0])}); a fold-fitted representation covers only the recordings the "
                "fold touches, so rows outside them are not represented"
            )
        return positions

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
            num_workers=self.num_workers,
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
            channel_kind=self.features.channel_kind,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, meta: FoldMeta) -> tuple[FittedPipeline, float]:
        started = time.perf_counter()
        if self.preprocessing and len(x_train) == 0:
            raise CapabilityError(
                f"fold {self.fold.fold_id} has no training row to fit its preprocessing steps on"
            )
        needs = [_fit_needs(step) for step in self.preprocessing]
        steps = []
        for position, (step, declared) in enumerate(zip(self.preprocessing, needs)):
            if declared:
                fitted = step.fit(x_train, self._step_inputs(declared, meta, len(x_train), first=position == 0))
            else:
                fitted = step.fit(x_train)
            x_train = fitted.transform(x_train)
            steps.append(fitted)
        model = self.estimator.fit(x_train, y_train, meta, seed=self.model_seed)
        return FittedPipeline(steps, model), time.perf_counter() - started

    def _step_inputs(
        self, declared: tuple[str, ...], meta: FoldMeta, n_rows: int, first: bool
    ) -> StepFitInputs:
        """The inputs a step named, read from the index at the fold meta's training rows."""
        rows = np.asarray(meta.train_rows, dtype=np.int64)
        if len(rows) != n_rows:
            raise CapabilityError(
                f"fold {self.fold.fold_id} fits its preprocessing on {n_rows} rows but its fold meta lists "
                f"{len(rows)} training rows, so the inputs a fold step asks for cannot be aligned with them"
            )
        return _inputs_from_index(
            declared, self.index, rows, meta.test_rows,
            labels="labels" in declared,
            columns=tuple(meta.column_names) if "columns" in declared and first else None,
            seed=int(self.model_seed) if "seed" in declared else None,
        )


def planning_step_inputs(
    step: Any, index: EpochIndex, train_rows: np.ndarray, test_rows: np.ndarray
) -> StepFitInputs:
    """The inputs a fold step asked for, as far as the plan's skeleton of one row per trial knows them.

    groups and test_subjects are filled when the step names them; labels,
    columns and seed stay None, because the skeleton has no labels, no design
    and no model seed. An unknown fit_needs name raises CapabilityError. A
    train_stride thins trials in the skeleton but epochs in the loaded data,
    so a strided skeleton fold can miss a value the loaded rows hold.
    """
    return _inputs_from_index(_fit_needs(step), index, train_rows, test_rows, labels=False, columns=None, seed=None)


def planning_fold_problems(
    preprocessing: Sequence[Any], index: EpochIndex, folds: Sequence[Any], train_stride: int = 1
) -> list[str]:
    """What the fold steps refuse on the plan's skeleton folds, before loading.

    An unknown fit_needs name is a problem. A step that offers
    fold_problems(inputs_by_fold) receives, for each skeleton fold with
    training rows, the inputs planning_step_inputs builds. With a train_stride
    above 1 that call is skipped and the fit is left to refuse: striding thins
    trials in the skeleton but epochs in the loaded data, so a strided skeleton
    fold can miss a value the loaded rows hold.
    """
    problems: list[str] = []
    stride = max(1, int(train_stride or 1))
    for step in preprocessing:
        try:
            _fit_needs(step)
        except CapabilityError as error:
            problems.append(str(error))
            continue
        hook = getattr(step, "fold_problems", None)
        if stride != 1 or not callable(hook):
            continue
        problems += list(hook({
            fold.fold_id: planning_step_inputs(step, index, fold.train, fold.test) for fold in folds if len(fold.train)
        }))
    return problems


def _inputs_from_index(
    declared: tuple[str, ...],
    index: EpochIndex,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    labels: bool,
    columns: tuple[str, ...] | None,
    seed: int | None,
) -> StepFitInputs:
    """The index-derived inputs a step named (groups, test_subjects, and labels when asked), at the given rows."""
    rows = np.asarray(train_rows, dtype=np.int64)
    groups = None
    if "groups" in declared:
        groups = {name: getattr(index, name)[rows] for name in ("subject_id", "session_id", "trial_id")}
    return StepFitInputs(
        labels=index.label[rows] if labels else None,
        groups=groups,
        columns=columns,
        seed=seed,
        test_subjects=(
            np.unique(index.subject_id[np.asarray(test_rows, dtype=np.int64)])
            if "test_subjects" in declared else None
        ),
    )


def _fit_needs(step: Any) -> tuple[str, ...]:
    """The names a fold step declares in fit_needs; an empty or missing declaration means fit(x)."""
    name = getattr(step, "id", type(step).__name__)
    declared = getattr(step, "fit_needs", None)
    if declared is None:
        return ()
    if isinstance(declared, str):
        return _fit_needs_known(name, (declared,))
    try:
        if callable(declared):
            raise TypeError
        names = tuple(declared)
    except TypeError:
        raise CapabilityError(
            f"fold step '{name}' declares fit_needs as a {type(declared).__name__}; it must be a list of names "
            f"(an attribute or a property, not a method), from: {', '.join(FIT_NEEDS)}"
        ) from None
    return _fit_needs_known(name, names)


def _fit_needs_known(name: str, declared: tuple[Any, ...]) -> tuple[str, ...]:
    unknown = [need for need in declared if not isinstance(need, str) or need not in FIT_NEEDS]
    if unknown:
        raise CapabilityError(
            f"fold step '{name}' declares unknown fit_needs "
            f"{', '.join(repr(need) for need in unknown)}; a fold step can ask for: {', '.join(FIT_NEEDS)}"
        )
    return declared
