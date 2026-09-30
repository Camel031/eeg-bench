"""The regression task: a continuous target, a regressor, and MAE or Pearson r.

The target is the index's own float column (EpochIndex.target), never the
integer label, and the dataset declares its name and the level it is constant
within (capabilities target_name and target_level), which may differ from the
label's. The task uses no class label (uses_class_labels false), so the
shortcut checks, the permutation null and the unit groups all read the
target's level. A dataset without a target is refused before loading, as are
an estimator that is not a regressor (estimators declare family regressor)
and a protocol whose folds are not for a predictor task.

A fold fits the regressor on the training rows' targets, after the coverage
rule, which reads exactly as in classification. Every prediction must be a
finite number, one per test row. The fold record's rows hold float y_true and
y_pred, and meta.constant_prediction is the median target of the fold's
training rows, the prediction of the constant model chance is measured by.

scored_unit is epoch, template (k consecutive epochs of one trial), trial_mean
or session_mean, as in classification, but a unit's prediction is the mean of
its epochs' predictions: there is no vote, so the tie rule of classification
never applies. A unit takes the target of its first epoch; the target is
constant within the unit because a unit coarser than the target level is
refused. Changing it never refits.

Metrics: mae, the mean absolute error (lower is better), and pearson, the
Pearson correlation of targets and predictions (higher is better), undefined
when either side is constant. Under subject weights (the subject bootstrap) a
unit weighs what its (fold, test subject) cell weighs: pooled takes the
weighted MAE, or the weighted correlation, over all units of a run;
per_fold_mean takes the metric in each cell and the weighted mean of the cells
where it is defined, the simple mean of r rather than a Fisher z average, as
classification averages its cells. A pooled r over several test subjects also
rewards predicting each subject's mean target (a shift between subjects
correlates on its own); per_fold_mean does not.

Chance is the constant model's MAE: each unit predicted as its fold's
median training target, aggregated as the metric is; for pearson it is 0.
The label permutation null permutes whole target groups within subject-session
cells (unit cell) for a target declared at the trial level; subject_flip has
no meaning for a continuous target, and an epoch-level target waits for the
block permutation that docs/backlog.md leaves open.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.context import FoldContext
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.protocols.base import LEVEL_RANK
from eegbench.record import FoldRecord
from eegbench.registry import register
from eegbench.statistics import UnitTable
from eegbench.tasks.base import run_label
from eegbench.tasks.classification import (
    PER_FOLD_MEAN_NOTE,
    ClassificationTask,
    _mean_by,
    _spread,
    canonical_coverage,
)

METRICS = ("mae", "pearson")
AGGREGATIONS = ("pooled", "per_fold_mean")
UNIT_KINDS = ("epoch", "template", "trial_mean", "session_mean")
PERMUTATION_UNITS = ("cell", "subject_flip")
REGRESSOR = "regressor"
POOLED_PEARSON_NOTE = (
    "pooled Pearson r over several test subjects also rewards predicting each subject's mean target, since a "
    "shift between subjects correlates on its own; per_fold_mean takes r within each (fold, test subject) cell"
)


def canonical_regression_unit(scored_unit: str | Mapping[str, Any]) -> dict[str, Any]:
    """{kind} or {kind: template, k}; a regression unit averages its epochs' predictions, so it takes no vote."""
    unit = {"kind": scored_unit} if isinstance(scored_unit, str) else dict(scored_unit)
    kind = str(unit.pop("kind", ""))
    if kind not in UNIT_KINDS:
        raise ValueError(f"scored_unit kind must be one of {', '.join(UNIT_KINDS)}; got {kind!r}")
    out: dict[str, Any] = {"kind": kind}
    if kind == "template":
        k = unit.pop("k", None)
        if isinstance(k, bool) or not isinstance(k, (int, float)) or int(k) != k or int(k) < 2:
            raise ValueError("scored_unit 'template' needs an integer k of at least 2")
        out["k"] = int(k)
    if unit:
        raise ValueError(
            f"scored_unit '{kind}' does not take {', '.join(sorted(unit))}; a regression unit's prediction is the "
            "mean of its epochs' predictions, so there is no vote"
        )
    return out


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    return {
        **params,
        "scored_unit": canonical_regression_unit(params["scored_unit"]),
        "coverage": canonical_coverage(params["coverage"]),
    }


REGRESSION_DOCS: dict[str, str] = {
    "metric": "Metric computed on the scored units' targets and predictions; mae is lower-is-better, pearson higher.",
    "aggregation": (
        "How folds combine into one value per run: pooled takes the metric over all units of a run, "
        "per_fold_mean averages it over (fold, test subject) cells. The reported value is then the mean over "
        "model seeds."
    ),
    "scored_unit": (
        "Unit that is scored: epoch, template (a mapping with an integer k of at least 2: k consecutive epochs "
        "of one trial, leftover epochs dropped), trial_mean or session_mean. A unit's prediction is the mean of "
        "its epochs' predictions; a unit coarser than the target level is refused. Changing it never refits."
    ),
    "coverage": (
        "Mapping with skip_after_boundary_sec (non-negative seconds, default 0) and applies_to (non-empty "
        "subset of train and score, default both). Epochs that start less than that many seconds after their "
        "trial's start are left out of the sides named in applies_to, as in classification."
    ),
}

REGRESSION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "metric": {
        "mae": "Mean absolute error in the target's units; chance is the error of each fold's median training target.",
        "pearson": (
            "Pearson correlation of targets and predictions, undefined where either is constant; chance is 0."
        ),
    },
    "aggregation": {
        "pooled": (
            "The metric over all units of a run at once; a pooled r across subjects also rewards predicting "
            "each subject's mean target."
        ),
        "per_fold_mean": (
            "The metric per (fold, test subject) cell, averaged over the cells where it is defined; r is "
            "averaged as it is, not through Fisher z."
        ),
    },
}


@register(
    "task",
    "regression",
    defaults={"metric": "mae", "aggregation": "pooled", "scored_unit": "epoch", "coverage": {}},
    types={"scored_unit": (str, dict), "coverage": (dict,)},
    choices={"metric": METRICS, "aggregation": AGGREGATIONS},
    canonical=_canonical,
    docs=REGRESSION_DOCS,
    choice_docs=REGRESSION_CHOICE_DOCS,
)
class RegressionTask:
    """Fit a regressor per fold on the dataset's continuous target, score the units by MAE or Pearson r."""

    id = "regression"
    family = "predictor"
    uses_class_labels = False

    def __init__(
        self,
        metric: str = "mae",
        aggregation: str = "pooled",
        scored_unit: str | Mapping[str, Any] = "epoch",
        coverage: Mapping[str, Any] | None = None,
    ) -> None:
        if metric not in METRICS:
            raise ValueError(f"unknown metric '{metric}'; supported metrics are: {', '.join(METRICS)}")
        if aggregation not in AGGREGATIONS:
            raise ValueError(
                f"unknown aggregation '{aggregation}'; supported aggregations are: {', '.join(AGGREGATIONS)}"
            )
        self.metric = metric
        self.aggregation = aggregation
        self.unit = canonical_regression_unit(scored_unit)
        self.coverage = canonical_coverage(coverage)
        self.higher_is_better = metric == "pearson"
        self.target_name: str | None = None
        self.target_level: LabelLevel | None = None
        self.label_level: LabelLevel | None = None

    # The coverage rule reads exactly as in classification.
    skip_after_boundary_sec = ClassificationTask.skip_after_boundary_sec
    training_rows = ClassificationTask.training_rows
    scored_rows = ClassificationTask.scored_rows
    coverage_fraction = ClassificationTask.coverage_fraction
    training_epochs_per_trial = ClassificationTask.training_epochs_per_trial
    _apply_coverage = ClassificationTask._apply_coverage
    _skipped_epochs = ClassificationTask._skipped_epochs

    @property
    def scored_unit(self) -> str:
        return str(self.unit["kind"])

    @property
    def n_classes(self) -> None:
        """A regression has no classes; an estimator's plan check receives None."""
        return None

    def adopt_record_context(self, derived: Mapping[str, Any]) -> None:
        """The target name and level a saved record was produced with."""
        self.target_name = derived.get("target_name")
        level = derived.get("target_level")
        self.target_level = LabelLevel(level) if level else None
        label_level = derived.get("label_level")
        self.label_level = LabelLevel(label_level) if label_level else None

    def check_capabilities(self, capabilities: Capabilities, protocol: Any, estimator: Any) -> list[str]:
        problems: list[str] = []
        self.label_level = capabilities.label_level
        self.target_name = capabilities.target_name
        self.target_level = capabilities.target_level
        if capabilities.target_name is None or capabilities.target_level is None:
            problems.append(
                f"regression fits a continuous target, and dataset '{capabilities.dataset_id}' declares none "
                "(target_name); choose one with the dataset's target parameter where it has one"
            )
        estimator_id = getattr(estimator, "id", type(estimator).__name__)
        family = getattr(estimator, "family", "predictor")
        if family != REGRESSOR:
            problems.append(f"regression needs a regressor; estimator '{estimator_id}' is a {family}")
        protocol_family = getattr(protocol, "task_family", "predictor")
        if protocol_family != "predictor":
            problems.append(
                f"protocol '{getattr(protocol, 'id', protocol)}' makes folds for a {protocol_family} task, not for "
                "regression, which needs predictor folds"
            )
        level = capabilities.target_level
        kind = self.scored_unit
        if level is not None:
            if kind in ("template", "trial_mean") and level is LabelLevel.EPOCH:
                problems.append(
                    f"scored_unit '{kind}' averages epochs of one trial, but the target changes between epochs"
                )
            if kind == "session_mean" and level in (LabelLevel.TRIAL, LabelLevel.EPOCH):
                problems.append(
                    "scored_unit 'session_mean' averages a whole session, but the target changes within a session"
                )
            problems += self._single_value_problems(level, capabilities, protocol)
        problems += self._coverage_problems(capabilities)
        return problems

    def _single_value_problems(self, level: LabelLevel, capabilities: Capabilities, protocol: Any) -> list[str]:
        """per_fold_mean Pearson where every fold's test side can hold only one target value."""
        if self.metric != "pearson" or self.aggregation != "per_fold_mean":
            return []
        test_level = getattr(protocol, "test_group_level", None)
        if test_level is None:
            return []
        one_session = bool(capabilities.sessions_per_subject) and max(capabilities.sessions_per_subject.values()) == 1
        single = LEVEL_RANK[level] <= LEVEL_RANK[test_level] or (
            level is LabelLevel.SESSION and test_level is LabelLevel.SUBJECT and one_session
        )
        if not single:
            return []
        return [
            f"every fold of protocol '{getattr(protocol, 'id', protocol)}' tests one {test_level.value}, within "
            f"which the {level.value}-level target holds one target value, so a per-fold Pearson correlation is "
            "undefined in every fold; use aggregation pooled or metric mae"
        ]

    def _coverage_problems(self, capabilities: Capabilities) -> list[str]:
        problems: list[str] = []
        hop = capabilities.hop_sec
        if self.scored_unit == "template":
            if capabilities.min_epochs_per_trial is None or not hop:
                problems.append(
                    "scored_unit template needs the dataset to declare min_epochs_per_trial and hop_sec, so that "
                    "k can be checked before anything is loaded"
                )
            else:
                skipped = self._skipped_epochs(hop) if "score" in self.coverage["applies_to"] else 0
                left = capabilities.min_epochs_per_trial - skipped
                if left < self.unit["k"]:
                    problems.append(
                        f"scored_unit template k={self.unit['k']} needs that many scored epochs per trial; "
                        f"after coverage the shortest trial has {left}"
                    )
        longest = capabilities.max_epochs_per_trial
        if longest is not None and hop and self._skipped_epochs(hop) >= longest:
            for side, what in (("train", "training"), ("score", "scoring")):
                if side in self.coverage["applies_to"]:
                    problems.append(
                        f"coverage.skip_after_boundary_sec={self.skip_after_boundary_sec} removes every epoch of "
                        f"even the longest trial ({longest} epochs) from {what}"
                    )
        return problems

    def prepare_index(self, index: EpochIndex) -> EpochIndex:
        """Check the loaded target against the declaration: present, the declared name, constant within its level."""
        self.label_level = index.label_level
        if index.target is None:
            raise CapabilityError(
                "regression fits a continuous target, but the loaded epochs carry none although the dataset "
                "declared one; the adapter must fill EpochIndex.target"
            )
        if self.target_name is not None and index.target_name != self.target_name:
            raise CapabilityError(
                f"the dataset declared the target '{self.target_name}' but its epochs carry '{index.target_name}'"
            )
        self.target_name = index.target_name
        columns = self.target_level.grouping_columns if self.target_level is not None else ()
        if columns and index.n_epochs:
            keys = np.stack([getattr(index, column) for column in columns], axis=1)
            _, group = np.unique(keys, axis=0, return_inverse=True)
            group = group.reshape(-1)
            low = np.full(int(group.max()) + 1, np.inf)
            high = np.full(int(group.max()) + 1, -np.inf)
            np.minimum.at(low, group, index.target)
            np.maximum.at(high, group, index.target)
            varying = np.flatnonzero(high > low)
            if len(varying):
                example = keys[np.flatnonzero(group == varying[0])[0]]
                where = ", ".join(f"{c}={v}" for c, v in zip(columns, example))
                raise CapabilityError(
                    f"the dataset declares target '{index.target_name}' constant within ({', '.join(columns)}) "
                    f"(target_level {self.target_level.value}), but {where} carries values from "
                    f"{low[varying[0]]} to {high[varying[0]]}"
                )
        return index

    def permutation_problems(
        self, unit: str, label_level: LabelLevel | None = None, *, subject: str = "label_permutation_null",
        remedy: str | None = None,
    ) -> list[str]:
        """Which permutation null the target allows; label_level, when given, is the target's level.

        subject names what permutes the targets in the messages, and remedy,
        when given, replaces the advice a message ends with.
        """
        level = label_level or self.target_level
        problems = []
        if unit not in PERMUTATION_UNITS:
            problems.append(f"{subject}.unit must be one of {', '.join(PERMUTATION_UNITS)}")
        if unit == "subject_flip":
            problems.append(
                f"{subject} unit 'subject_flip' flips a binary label for whole subjects, and a continuous "
                f"regression target has nothing to flip; {remedy or 'use unit cell on a trial-level target'}"
            )
        if unit == "cell" and (self.scored_unit == "session_mean" or level in (LabelLevel.SESSION, LabelLevel.SUBJECT)):
            problems.append(
                f"{subject} unit 'cell' permutes targets among the target groups inside a "
                "subject-session cell, which cannot move a target inherited at the session or subject level"
                + (f"; {remedy}" if remedy else "")
            )
        if unit == "cell" and level is LabelLevel.EPOCH:
            problems.append(
                f"{subject} unit 'cell' would permute epoch targets one epoch at a time, but "
                "neighbouring epochs are correlated in time and not exchangeable, which makes the null too narrow; "
                "a block permutation is not implemented (docs/backlog.md), so "
                f"{remedy or 'declare no null for an epoch-level target'}"
            )
        return problems

    def run_fold(self, context: FoldContext) -> FoldRecord:
        index = context.index
        estimator_id = getattr(context.estimator, "id", type(context.estimator).__name__)
        if index.target is None:
            raise CapabilityError(f"fold {context.fold.fold_id} has no target to fit; the index carries none")
        train_rows = np.asarray(self.training_rows(index, context.fold.train), dtype=np.int64)
        test_rows = np.asarray(context.fold.test, dtype=np.int64)
        if len(train_rows) == 0:
            raise CapabilityError(
                f"fold {context.fold.fold_id} has no training row left after coverage; lower "
                "coverage.skip_after_boundary_sec or let coverage apply to scoring only"
            )
        y_train = index.target[train_rows]
        meta = context.fold_meta(train_rows, test_rows)
        fitted, seconds = context.fit(context.inputs(train_rows), y_train, meta)
        raw = np.asarray(fitted.predict(context.inputs(test_rows)))
        if raw.shape != (len(test_rows),) or raw.dtype.kind not in "iuf":
            raise CapabilityError(
                f"estimator '{estimator_id}' returned predictions of shape {raw.shape} and dtype {raw.dtype} for "
                f"{len(test_rows)} rows in fold {context.fold.fold_id}; a regressor gives one number per row"
            )
        predictions = raw.astype(np.float64)
        if not np.isfinite(predictions).all():
            raise CapabilityError(
                f"estimator '{estimator_id}' returned {int((~np.isfinite(predictions)).sum())} prediction(s) that "
                f"are not finite in fold {context.fold.fold_id}"
            )
        scored = np.isin(test_rows, self.scored_rows(index, test_rows))
        return FoldRecord(
            fold_id=context.fold.fold_id,
            train={
                "n": int(len(train_rows)),
                "subjects": np.unique(index.subject_id[train_rows]).tolist(),
                "sessions": np.unique(index.session_id[train_rows]).tolist(),
            },
            test={
                "n": int(len(test_rows)),
                "subjects": np.unique(index.subject_id[test_rows]).tolist(),
                "sessions": np.unique(index.session_id[test_rows]).tolist(),
            },
            rows={
                "subject_id": index.subject_id[test_rows],
                "session_id": index.session_id[test_rows],
                "trial_id": index.trial_id[test_rows],
                "onset_sec": index.onset_sec[test_rows],
                "y_true": index.target[test_rows],
                "y_pred": predictions,
                "scored": scored,
            },
            effective_params=fitted.effective_params(),
            fit_seconds=float(seconds),
            seed=int(context.model_seed),
            control_seed=context.control_seed,
            meta={**dict(context.fold.meta), "constant_prediction": float(np.median(y_train))},
            kind="regression",
        )

    def units(self, record: FoldRecord) -> dict[str, np.ndarray]:
        """The scored units of one fold record: its scored epochs, or their means per template, trial or session.

        `position` tells units of one trial apart as in classification, and
        `constant` is the fold's constant prediction on every unit.
        """
        mask = record.scored_mask()
        rows = {key: np.asarray(value)[mask] for key, value in record.rows.items() if value is not None}
        constant = float(record.meta.get("constant_prediction", math.nan))
        y_true = rows["y_true"].astype(np.float64)
        y_pred = rows["y_pred"].astype(np.float64)
        if self.scored_unit == "epoch":
            return {
                "subject_id": rows["subject_id"], "session_id": rows["session_id"], "trial_id": rows["trial_id"],
                "position": rows["onset_sec"].astype(float), "y_true": y_true, "y_pred": y_pred,
                "constant": np.full(len(y_true), constant),
            }
        order = np.lexsort((rows["onset_sec"], rows["trial_id"], rows["session_id"], rows["subject_id"]))
        rows = {key: value[order] for key, value in rows.items()}
        y_true, y_pred = y_true[order], y_pred[order]
        if self.scored_unit == "session_mean":
            keys = np.stack([rows["subject_id"], rows["session_id"]], axis=1)
        else:
            keys = np.stack([rows["subject_id"], rows["session_id"], rows["trial_id"]], axis=1)
        _, group = np.unique(keys, axis=0, return_inverse=True)
        group = group.reshape(-1)
        position = np.zeros(len(group), dtype=float)
        if self.scored_unit == "template":
            k = self.unit["k"]
            ordinal = np.zeros(len(group), dtype=np.int64)
            complete = np.zeros(len(group), dtype=bool)
            for g in np.unique(group):
                members = np.flatnonzero(group == g)
                ordinal[members] = np.arange(len(members))
                complete[members] = ordinal[members] < (len(members) // k) * k
            chunk = ordinal // k
            chunk_keys = np.stack([group[complete], chunk[complete]], axis=1)
            rows = {key: value[complete] for key, value in rows.items()}
            y_true, y_pred = y_true[complete], y_pred[complete]
            position = chunk[complete].astype(float)
            _, group = np.unique(chunk_keys, axis=0, return_inverse=True)
            group = group.reshape(-1)
        n_units = int(group.max()) + 1 if len(group) else 0
        first = np.full(n_units, len(group), dtype=np.int64)
        np.minimum.at(first, group, np.arange(len(group)))
        counts = np.bincount(group, minlength=n_units).astype(float)
        prediction = np.bincount(group, weights=y_pred, minlength=n_units) / np.where(counts > 0, counts, 1.0)
        trial = rows["trial_id"][first]
        if self.scored_unit == "session_mean":
            trial = np.full(n_units, -1, dtype=np.int64)
        return {
            "subject_id": rows["subject_id"][first], "session_id": rows["session_id"][first],
            "trial_id": trial, "position": position[first], "y_true": y_true[first], "y_pred": prediction,
            "constant": np.full(n_units, constant),
        }

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable:
        """The scored units of every record, with float targets and predictions; n_classes is 0."""
        run_keys = sorted({(r.control_seed if r.control_seed is not None else -1, int(r.seed)) for r in records})
        run_code = {key: position for position, key in enumerate(run_keys)}
        labels = [run_label(None if c == -1 else c, m) for c, m in run_keys]
        names = ("run", "fold", "subject", "session", "trial", "position", "y_true", "y_pred", "constant", "key")
        parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
        for record in records:
            units = self.units(record)
            count = len(units["y_true"])
            code = run_code[(record.control_seed if record.control_seed is not None else -1, int(record.seed))]
            parts["run"].append(np.full(count, code))
            parts["fold"].append(np.full(count, str(record.fold_id), dtype=object))
            parts["subject"].append(units["subject_id"])
            parts["session"].append(units["session_id"])
            parts["trial"].append(units["trial_id"])
            parts["position"].append(units["position"])
            parts["y_true"].append(units["y_true"])
            parts["y_pred"].append(units["y_pred"])
            parts["constant"].append(units["constant"])
            parts["key"].append(np.array([
                f"{labels[code]}|{record.fold_id}|{s}|{e}|{t}|{float(p):.6f}"
                for s, e, t, p in zip(units["subject_id"], units["session_id"], units["trial_id"], units["position"])
            ], dtype=object))
        arrays = {k: (np.concatenate(v) if v else np.array([], dtype=np.int64)) for k, v in parts.items()}
        subject = arrays["subject"].astype(np.int64)
        session = arrays["session"].astype(np.int64)
        trial = arrays["trial"].astype(np.int64)
        position = arrays["position"].astype(float)
        subjects = np.unique(subject).astype(np.int64)
        fold_ids = arrays["fold"].astype(str).tolist()
        fold_cells = sorted(set(zip(fold_ids, subject.tolist())))
        fold_code = {cell: code for code, cell in enumerate(fold_cells)}
        fold = np.array([fold_code[cell] for cell in zip(fold_ids, subject.tolist())], dtype=np.int64)
        fold_subject = np.array([np.searchsorted(subjects, cell[1]) for cell in fold_cells], dtype=np.int64)
        _, cell = np.unique(np.stack([subject, session], axis=1), axis=0, return_inverse=True)
        level = self.target_level or LabelLevel.TRIAL
        if level is LabelLevel.EPOCH:
            group_columns = [subject, session, trial, position]
        elif level is LabelLevel.SUBJECT:
            group_columns = [subject]
        elif level is LabelLevel.SESSION or self.scored_unit == "session_mean":
            group_columns = [subject, session]
        else:
            group_columns = [subject, session, trial]
        _, group = np.unique(np.stack(group_columns, axis=1).astype(float), axis=0, return_inverse=True)
        return UnitTable(
            run=arrays["run"].astype(np.int64),
            fold=fold.reshape(-1).astype(np.int64),
            subject=subject,
            group=group.reshape(-1).astype(np.int64),
            cell=cell.reshape(-1).astype(np.int64),
            y_true=arrays["y_true"].astype(np.float64),
            y_pred=arrays["y_pred"].astype(np.float64),
            n_classes=0,
            subjects=subjects,
            fold_subject=fold_subject,
            extras={
                "run_labels": labels,
                "run_model_seed": np.array([m for _, m in run_keys], dtype=np.int64),
                "run_control_seed": np.array([c for c, _ in run_keys], dtype=np.int64),
                "n_runs": len(run_keys),
                "n_folds": len(fold_cells),
                "unit_keys": arrays["key"].astype(str),
                "constant": arrays["constant"].astype(np.float64),
            },
        )

    def metric_under_weights(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray | None = None
    ) -> float:
        values = self._run_values(table, subject_weights, table.y_true if y_true is None else y_true, table.y_pred)
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if len(finite) else float("nan")

    def _run_values(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> np.ndarray:
        """The metric of each run under subject weights; NaN where it is undefined."""
        n_runs, n_folds = int(table.extras["n_runs"]), int(table.extras["n_folds"])
        fold_weight = np.asarray(subject_weights, dtype=float)[table.fold_subject]
        y_true = np.asarray(y_true, dtype=np.float64)
        if self.aggregation == "pooled":
            weight = fold_weight[table.fold] if len(table.fold) else np.zeros(0)
            return _grouped_metric(self.metric, table.run, y_true, y_pred, weight, n_runs)
        cells = table.run * n_folds + table.fold
        per_cell = _grouped_metric(
            self.metric, cells, y_true, y_pred, np.ones(len(cells)), n_runs * n_folds
        ).reshape(n_runs, n_folds)
        defined = np.isfinite(per_cell) & (fold_weight[None, :] > 0)
        weighted = np.where(defined, per_cell * fold_weight[None, :], 0.0).sum(axis=1)
        weight = np.where(defined, fold_weight[None, :], 0.0).sum(axis=1)
        return np.where(weight > 0, weighted / np.where(weight > 0, weight, 1.0), np.nan)

    def _run_value(self, table: UnitTable, run: int) -> float:
        return float(self._run_values(table, np.ones(len(table.subjects)), table.y_true, table.y_pred)[run])

    def chance_level(self, table: UnitTable) -> float:
        """The constant model's MAE (each unit predicted as its fold's median training target); 0 for pearson."""
        if self.metric == "pearson":
            return 0.0
        values = self._run_values(table, np.ones(len(table.subjects)), table.y_true, table.extras["constant"])
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if len(finite) else float("nan")

    def summarise(self, records: Sequence[FoldRecord]) -> dict[str, Any]:
        """One value per run, means per model seed and per control seed, the spreads; anything left out is named."""
        table = self.unit_table(records)
        runs = table.extras["run_labels"]
        values = {label: self._run_value(table, r) for r, label in enumerate(runs)}
        per_seed = _mean_by(values, runs, table.extras["run_model_seed"])
        finite_seeds = np.array([v for v in per_seed.values() if v is not None], dtype=float)
        warnings: list[str] = []
        unscored = sorted({r.fold_id for r in records if not r.scored_mask().any()})
        if unscored:
            warnings.append(
                f"{len(unscored)} fold(s) had no scored unit after coverage and contribute nothing: "
                f"{', '.join(unscored[:6])}{'...' if len(unscored) > 6 else ''}"
            )
        dropped = [seed for seed, value in per_seed.items() if value is None]
        if dropped:
            warnings.append(f"model seed(s) {dropped} produced no defined metric and are left out of the mean")
        n_folds = len({r.fold_id for r in records})
        summary: dict[str, Any] = {
            "metric": self.metric,
            "aggregation": self.aggregation,
            "scored_unit": dict(self.unit),
            "target_name": self.target_name,
            "value": float(finite_seeds.mean()) if len(finite_seeds) else None,
            "per_seed": per_seed,
            "per_run": {label: (float(v) if np.isfinite(v) else None) for label, v in values.items()},
            "n_seeds": len(per_seed),
            "n_seeds_scored": int(len(finite_seeds)),
            "n_runs": len(runs),
            "n_folds": n_folds,
            "n_folds_scored": n_folds - len(unscored),
            "unscored_folds": unscored,
            "n_scored": int(np.sum(table.run == 0)) if len(runs) else 0,
            "n_scored_epochs": int(sum(int(r.scored_mask().sum()) for r in records) // max(len(runs), 1)),
            "warnings": warnings,
        }
        spread = _spread(per_seed)
        if spread is not None:
            summary["seed_spread"] = spread
        control_seeds = table.extras["run_control_seed"]
        if len(control_seeds) and (control_seeds >= 0).all():
            per_control = _mean_by(values, runs, control_seeds)
            summary["per_control_seed"] = per_control
            control_spread = _spread(per_control)
            if control_spread is not None:
                summary["control_seed_spread"] = control_spread
        if self.aggregation == "per_fold_mean":
            summary["aggregation_note"] = PER_FOLD_MEAN_NOTE
        elif self.metric == "pearson" and len(table.subjects) > 1:
            summary["aggregation_note"] = POOLED_PEARSON_NOTE
        return summary

    def fold_values(self, records: Sequence[FoldRecord]) -> list[dict[str, Any]]:
        """The metric on each fold record's own scored units, unweighted, with the run it belongs to."""
        values: list[dict[str, Any]] = []
        for record in records:
            units = self.units(record)
            n = len(units["y_true"])
            value = float(_grouped_metric(
                self.metric, np.zeros(n, dtype=np.int64), units["y_true"], units["y_pred"], np.ones(n), 1
            )[0])
            values.append({
                "run": run_label(record.control_seed, int(record.seed)),
                "fold_id": record.fold_id,
                "value": value if np.isfinite(value) else None,
                "n_units": int(n),
            })
        return values


def _grouped_metric(
    metric: str, group: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray, n_groups: int
) -> np.ndarray:
    """MAE or Pearson r of each group's units under non-negative weights; NaN where undefined.

    A group is undefined when its weights sum to 0, and for pearson also when
    its targets or its predictions (among units of positive weight) are all
    equal.
    """
    group = np.asarray(group, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    total = np.bincount(group, weights=weight, minlength=n_groups)
    safe = np.where(total > 0, total, 1.0)
    if metric == "mae":
        error = np.bincount(group, weights=weight * np.abs(y_true - y_pred), minlength=n_groups)
        return np.where(total > 0, error / safe, np.nan)
    mean_true = np.bincount(group, weights=weight * y_true, minlength=n_groups) / safe
    mean_pred = np.bincount(group, weights=weight * y_pred, minlength=n_groups) / safe
    dt = y_true - mean_true[group]
    dp = y_pred - mean_pred[group]
    s_tt = np.bincount(group, weights=weight * dt * dt, minlength=n_groups)
    s_pp = np.bincount(group, weights=weight * dp * dp, minlength=n_groups)
    s_tp = np.bincount(group, weights=weight * dt * dp, minlength=n_groups)
    varying = _varies(group, y_true, weight, n_groups) & _varies(group, y_pred, weight, n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = s_tp / np.sqrt(s_tt * s_pp)
    return np.where((total > 0) & varying & (s_tt > 0) & (s_pp > 0), np.clip(r, -1.0, 1.0), np.nan)


def _varies(group: np.ndarray, values: np.ndarray, weight: np.ndarray, n_groups: int) -> np.ndarray:
    """Whether each group's values differ among its units of positive weight."""
    present = weight > 0
    low = np.full(n_groups, np.inf)
    high = np.full(n_groups, -np.inf)
    np.minimum.at(low, group[present], values[present])
    np.maximum.at(high, group[present], values[present])
    return high > low
