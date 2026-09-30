"""The classification task.

The task owns what the estimator has no business owning: the label space, the
scored unit, which units count at all, the metric, and class weight, because
how much each class counts while fitting is part of the question being asked
rather than a property of one model.

label_space maps task labels onto dataset labels, so `{positive: [positive],
not_positive: [negative, neutral]}` asks the source pipeline's one-vs-rest
question. Every dataset label must land in exactly one task label. The order
the task labels are written in becomes their integer code, so the canonical
form is an ordered list of [task label, sorted dataset labels] pairs and that
order is part of the fingerprint. class_weight written as a mapping names task
labels, and every task label must be named.

scored_unit is decided when summarising, from per-epoch predictions and class
probabilities stored in the fold record: epoch, a template of k consecutive
epochs, a trial average, or a session average. Changing it never refits. A
vote that ties, by majority or by summed probability, goes to the lowest
label code.

What can be checked against the dataset's capabilities is checked in
check_capabilities, before anything is loaded: the label space, the class
weight names, the class weight against the estimator's class_weight_support,
the scored unit against the label level and the trial lengths,
coverage against the longest trial, and, when the dataset declares the label
of every trial, whether the training side of the folds holds two classes.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.context import FoldContext
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.estimators.base import CLASS_WEIGHT_SUPPORT
from eegbench.record import FoldRecord
from eegbench.registry import register
from eegbench.statistics import UnitTable
from eegbench.tasks.base import run_label
from eegbench.values import NoneType

METRICS = ("accuracy", "balanced_accuracy")
AGGREGATIONS = ("pooled", "per_fold_mean")
COVERAGE_TARGETS = ("train", "score")
UNIT_KINDS = ("epoch", "template", "trial_mean", "session_mean")
VOTES = ("probability", "majority")
PERMUTATION_UNITS = ("cell", "subject_flip")
CLASS_WEIGHT_WORDS = ("balanced", "balanced_subsample")
BALANCED_ACCURACY_CLASSES = ("present",)
"""Balanced accuracy averages the recall of the classes present among the scored units.

It is the only definition implemented. It is a declared field anyway, so that
a second definition (counting an absent class as zero recall, say) would move
the fingerprint instead of moving the number.
"""
PER_FOLD_MEAN_NOTE = (
    "per_fold_mean averages (fold, test subject) cells, which is the mean over folds when every fold tests "
    "one subject, as the built-in protocols do; the cells share subjects, so they are not independent "
    "measurements; intervals come from the subject bootstrap, which resamples subjects, not folds"
)


def canonical_scored_unit(scored_unit: str | Mapping[str, Any]) -> dict[str, Any]:
    unit = {"kind": scored_unit} if isinstance(scored_unit, str) else dict(scored_unit)
    kind = str(unit.pop("kind", ""))
    if kind not in UNIT_KINDS:
        raise ValueError(f"scored_unit kind must be one of {', '.join(UNIT_KINDS)}; got {kind!r}")
    if kind == "epoch":
        if unit:
            raise ValueError(f"scored_unit 'epoch' takes no further keys, got {', '.join(sorted(unit))}")
        return {"kind": "epoch"}
    vote = str(unit.pop("vote", "probability"))
    if vote not in VOTES:
        raise ValueError(f"scored_unit.vote must be one of {', '.join(VOTES)}")
    out: dict[str, Any] = {"kind": kind, "vote": vote}
    if kind == "template":
        k = unit.pop("k", None)
        if isinstance(k, bool) or not isinstance(k, (int, float)) or int(k) != k or int(k) < 2:
            raise ValueError("scored_unit 'template' needs an integer k of at least 2")
        out["k"] = int(k)
    if unit:
        raise ValueError(f"scored_unit '{kind}' does not take {', '.join(sorted(unit))}")
    return out


def canonical_coverage(coverage: Mapping[str, Any] | None) -> dict[str, Any]:
    resolved: dict[str, Any] = {"skip_after_boundary_sec": 0.0, "applies_to": list(COVERAGE_TARGETS)}
    for key, value in (coverage or {}).items():
        if key not in resolved:
            raise ValueError(f"unknown coverage key '{key}'; known keys are: {', '.join(sorted(resolved))}")
        resolved[key] = value
    targets = [str(t) for t in resolved["applies_to"]]
    unknown = sorted(set(targets) - set(COVERAGE_TARGETS))
    if unknown or not targets:
        raise ValueError(
            f"coverage.applies_to must be a non-empty subset of {', '.join(COVERAGE_TARGETS)}; got {targets}"
        )
    skip = resolved["skip_after_boundary_sec"]
    if isinstance(skip, bool) or not isinstance(skip, (int, float)) or not math.isfinite(skip) or skip < 0:
        raise ValueError(f"coverage.skip_after_boundary_sec must be a non-negative number, got {skip!r}")
    resolved["applies_to"] = [t for t in COVERAGE_TARGETS if t in targets]
    resolved["skip_after_boundary_sec"] = float(skip)
    return resolved


def canonical_label_space(label_space: Any) -> list[list[Any]] | None:
    """[[task label, sorted dataset labels], ...] in the order the task labels were written."""
    if label_space is None:
        return None
    if isinstance(label_space, Mapping):
        pairs = list(label_space.items())
    elif isinstance(label_space, (list, tuple)):
        pairs = []
        for entry in label_space:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("label_space written as a list must hold [task label, dataset labels] pairs")
            pairs.append((entry[0], entry[1]))
    else:
        raise ValueError("label_space must map task labels to dataset labels")
    if not pairs:
        raise ValueError("label_space must be a non-empty mapping of task label to dataset labels")
    out: list[list[Any]] = []
    targets: set[str] = set()
    seen: dict[str, str] = {}
    for target, sources in pairs:
        target = str(target)
        if target in targets:
            raise ValueError(f"task label '{target}' is defined twice in label_space")
        targets.add(target)
        names = [sources] if isinstance(sources, str) else list(sources)
        if not names:
            raise ValueError(f"label_space.{target} lists no dataset label")
        for name in names:
            if str(name) in seen:
                raise ValueError(f"dataset label '{name}' is mapped to both '{seen[str(name)]}' and '{target}'")
            seen[str(name)] = target
        out.append([target, sorted(str(name) for name in names)])
    if len(out) < 2:
        raise ValueError("label_space must define at least two task labels")
    return out


def canonical_class_weight(class_weight: Any) -> str | dict[str, float] | None:
    """None, a sklearn keyword, or {task label: positive weight} sorted by label."""
    if class_weight is None:
        return None
    if isinstance(class_weight, str):
        if class_weight not in CLASS_WEIGHT_WORDS:
            raise ValueError(
                f"class_weight must be one of {', '.join(CLASS_WEIGHT_WORDS)}, a mapping from task label to "
                f"weight, or null; got {class_weight!r}"
            )
        return class_weight
    if not isinstance(class_weight, Mapping) or not class_weight:
        raise ValueError("class_weight as a mapping must name every task label with its weight")
    weights: dict[str, float] = {}
    for name, weight in class_weight.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 < weight <= 1e12:
            raise ValueError(
                f"class_weight for '{name}' must be a positive number no larger than 1e12, so the per-row weights "
                f"cannot overflow; got {weight!r}"
            )
        weights[str(name)] = float(weight)
    return dict(sorted(weights.items()))


def _canonical(params: dict[str, Any]) -> dict[str, Any]:
    return {
        **params,
        "scored_unit": canonical_scored_unit(params["scored_unit"]),
        "coverage": canonical_coverage(params["coverage"]),
        "label_space": canonical_label_space(params["label_space"]),
        "class_weight": canonical_class_weight(params["class_weight"]),
    }


CLASSIFICATION_DOCS: dict[str, str] = {
    "scored_unit": (
        "Unit that is scored: epoch, template (written as a mapping with an integer k of at "
        "least 2: k consecutive epochs within one trial, leftover epochs dropped), trial_mean "
        "or session_mean. Non-epoch units vote by summed class probabilities (default) or "
        "majority, ties going to the lowest label code. Changing it never refits."
    ),
    "coverage": (
        "Mapping with skip_after_boundary_sec (non-negative seconds, default 0) and applies_to "
        "(non-empty subset of train and score, default both). Epochs that start less than that "
        "many seconds after their trial's start are left out of the sides named in applies_to. "
        "An empty mapping keeps every epoch."
    ),
    "metric": (
        "Metric computed on the scored units' true and predicted labels; higher is better. Any "
        "other value is rejected."
    ),
    "aggregation": (
        "How folds combine into one value per run: pooled counts all folds together, "
        "per_fold_mean averages the metric over (fold, test subject) cells. The reported value "
        "is then the mean over model seeds."
    ),
    "class_weight": (
        "Class weight handed to the estimator at fit time: balanced, balanced_subsample, or a "
        "mapping naming every task label with a positive weight no larger than 1e12. null "
        "weights every class equally. random_forest, logistic, svm and gradient_boosting pass it "
        "to sklearn, balanced_subsample only random_forest; lda refuses unequal weights."
    ),
    "label_space": (
        "Maps task labels to dataset labels, e.g. positive: [positive], not_positive: "
        "[negative, neutral]. Every dataset label must land in exactly one task label, at "
        "least two task labels are needed, and their written order sets the label codes. null "
        "keeps the dataset's own labels."
    ),
    "balanced_accuracy_classes": (
        "Which classes balanced accuracy averages recall over; present is the only implemented "
        "definition. It is recorded in the summary and sets the chance level only when metric "
        "is balanced_accuracy."
    ),
}

CLASSIFICATION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "metric": {
        "accuracy": (
            "Fraction of scored units whose predicted label equals the true label; chance is 1 "
            "over the number of classes."
        ),
        "balanced_accuracy": (
            "Mean recall over the classes present among the scored units; chance is 1 over the "
            "number of present classes."
        ),
    },
    "aggregation": {
        "pooled": "Adds correct and total counts over all folds, then computes the metric once per run.",
        "per_fold_mean": (
            "Computes the metric per (fold, test subject) cell and averages the cells where it is "
            "defined."
        ),
    },
    "balanced_accuracy_classes": {
        "present": (
            "Averages recall over the classes that appear among the scored units, leaving absent "
            "classes out."
        ),
    },
}


@register(
    "task",
    "classification",
    defaults={
        "scored_unit": "epoch",
        "coverage": {},
        "metric": "accuracy",
        "aggregation": "pooled",
        "class_weight": None,
        "label_space": None,
        "balanced_accuracy_classes": "present",
    },
    types={
        "scored_unit": (str, dict),
        "coverage": (dict,),
        "class_weight": (str, dict, NoneType),
        "label_space": (dict, list, NoneType),
    },
    choices={
        "metric": METRICS,
        "aggregation": AGGREGATIONS,
        "balanced_accuracy_classes": BALANCED_ACCURACY_CLASSES,
    },
    canonical=_canonical,
    legacy={"balanced_accuracy_classes": "present"},
    docs=CLASSIFICATION_DOCS,
    choice_docs=CLASSIFICATION_CHOICE_DOCS,
)
class ClassificationTask:
    """Fit a predictor per fold, score the units the coverage rule keeps."""

    id = "classification"
    family = "predictor"
    higher_is_better = True

    def __init__(
        self,
        scored_unit: str | Mapping[str, Any] = "epoch",
        coverage: Mapping[str, Any] | None = None,
        metric: str = "accuracy",
        aggregation: str = "pooled",
        class_weight: str | Mapping[str, float] | None = None,
        label_space: Mapping[str, Any] | list[list[Any]] | None = None,
        balanced_accuracy_classes: str = "present",
    ) -> None:
        self.unit = canonical_scored_unit(scored_unit)
        self.coverage = canonical_coverage(coverage)
        if metric not in METRICS:
            raise ValueError(f"unknown metric '{metric}'; supported metrics are: {', '.join(METRICS)}")
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"unknown aggregation '{aggregation}'; supported aggregations are: {', '.join(AGGREGATIONS)}")
        if balanced_accuracy_classes not in BALANCED_ACCURACY_CLASSES:
            raise ValueError(f"balanced_accuracy_classes must be one of {', '.join(BALANCED_ACCURACY_CLASSES)}")
        self.metric = metric
        self.aggregation = aggregation
        self.class_weight = canonical_class_weight(class_weight)
        self.label_space = canonical_label_space(label_space)
        self.balanced_accuracy_classes = balanced_accuracy_classes
        self.label_names: tuple[str, ...] | None = None
        self.label_level: LabelLevel | None = None

    @property
    def scored_unit(self) -> str:
        return str(self.unit["kind"])

    @property
    def skip_after_boundary_sec(self) -> float:
        return float(self.coverage["skip_after_boundary_sec"])

    @property
    def n_classes(self) -> int | None:
        return None if self.label_names is None else len(self.label_names)

    def prepare_index(self, index: EpochIndex) -> EpochIndex:
        """Apply the label space; remember the task's label names and the label level."""
        self.label_level = index.label_level
        if self.label_space is None:
            self.label_names = tuple(index.label_names)
            self._refuse_class_weight_names()
            return index
        problems = self.label_space_problems(index.label_names)
        if problems:
            raise CapabilityError("; ".join(problems))
        source_to_target = {
            source: position for position, (_, sources) in enumerate(self.label_space) for source in sources
        }
        lookup = np.array([source_to_target[name] for name in index.label_names], dtype=np.int64)
        self.label_names = tuple(target for target, _ in self.label_space)
        self._refuse_class_weight_names()
        return replace(index, label=lookup[index.label], label_names=self.label_names)

    def _class_weight_problems(self) -> list[str]:
        if not isinstance(self.class_weight, Mapping):
            return []
        unknown = sorted(set(self.class_weight) - set(self.label_names or ()))
        unnamed = [name for name in self.label_names or () if name not in self.class_weight]
        if unknown or unnamed:
            return [
                f"class_weight must name every task label ({', '.join(self.label_names or ())}); "
                f"unknown: {unknown or 'none'}, missing: {unnamed or 'none'}"
            ]
        return []

    def _refuse_class_weight_names(self) -> None:
        """The class weight names checked again once the labels are known, for datasets that do not declare them."""
        problems = self._class_weight_problems()
        if problems:
            raise CapabilityError("; ".join(problems))

    def adopt_record_context(self, derived: Mapping[str, Any]) -> None:
        """The label names and label level a saved record was produced with."""
        names = derived.get("label_names")
        self.label_names = tuple(names) if names else None
        level = derived.get("label_level")
        self.label_level = LabelLevel(level) if level else None

    def label_space_problems(self, dataset_labels: Sequence[str]) -> list[str]:
        if self.label_space is None or not dataset_labels:
            return []
        mapped = {source for _, sources in self.label_space for source in sources}
        problems = []
        unknown = sorted(mapped - set(dataset_labels))
        if unknown:
            problems.append(
                f"label_space names dataset label(s) {', '.join(unknown)} that the dataset does not have; "
                f"its labels are {', '.join(dataset_labels)}"
            )
        unmapped = [name for name in dataset_labels if name not in mapped]
        if unmapped:
            problems.append(
                f"label_space leaves dataset label(s) {', '.join(unmapped)} unmapped; every dataset label "
                "must land in exactly one task label"
            )
        return problems

    def check_capabilities(self, capabilities: Capabilities, protocol: Any, estimator: Any) -> list[str]:
        problems = self.label_space_problems(capabilities.label_names)
        labels_known = bool(capabilities.label_names) and not problems
        if labels_known:
            self.label_names = (
                tuple(target for target, _ in self.label_space)
                if self.label_space
                else tuple(capabilities.label_names)
            )
        self.label_level = capabilities.label_level
        estimator_id = getattr(estimator, "id", type(estimator).__name__)
        family = getattr(estimator, "family", "predictor")
        if family != "predictor":
            problems.append(f"classification needs a predictor; estimator '{estimator_id}' is a {family}")
        protocol_family = getattr(protocol, "task_family", "predictor")
        if protocol_family != "predictor":
            problems.append(
                f"protocol '{getattr(protocol, 'id', protocol)}' makes folds for a {protocol_family} task, not for "
                "classification"
            )
        if labels_known:
            problems += self._class_weight_problems()
        problems += self._class_weight_support_problems(estimator, estimator_id)
        kind = self.scored_unit
        level = capabilities.label_level
        if kind in ("template", "trial_mean") and level is LabelLevel.EPOCH:
            problems.append(
                f"scored_unit '{kind}' averages epochs of one trial, but the label changes between epochs"
            )
        if kind == "session_mean" and level in (LabelLevel.TRIAL, LabelLevel.EPOCH):
            problems.append(
                "scored_unit 'session_mean' averages a whole session, but the label changes within a session"
            )
        if kind != "epoch" and self.unit["vote"] == "probability" and not getattr(estimator, "provides_scores", False):
            problems.append(
                f"scored_unit '{kind}' votes by probability, but estimator '{estimator_id}' does not declare "
                "provides_scores; set scored_unit.vote: majority, or declare provides_scores on the estimator"
            )
        hop = capabilities.hop_sec
        if kind == "template":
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
        if "train" in self.coverage["applies_to"] and capabilities.max_epochs_per_trial is not None and hop:
            if self._skipped_epochs(hop) >= capabilities.max_epochs_per_trial:
                problems.append(
                    f"coverage.skip_after_boundary_sec={self.skip_after_boundary_sec} removes every epoch of even "
                    f"the longest trial ({capabilities.max_epochs_per_trial} epochs) from training; lower it, or let "
                    "coverage apply to scoring only"
                )
        if "score" in self.coverage["applies_to"] and capabilities.max_epochs_per_trial is not None and hop:
            if self._skipped_epochs(hop) >= capabilities.max_epochs_per_trial:
                problems.append(
                    f"coverage.skip_after_boundary_sec={self.skip_after_boundary_sec} removes every epoch of even the "
                    f"longest trial ({capabilities.max_epochs_per_trial} epochs) from scoring, so no unit would be scored"
                )
        if labels_known:
            problems += self._training_class_problems(capabilities, protocol)
        return problems

    def _class_weight_support_problems(self, estimator: Any, estimator_id: str) -> list[str]:
        """A class weight the estimator declares it cannot honour; undeclared support counts as any."""
        support = getattr(estimator, "class_weight_support", "any")
        if support not in CLASS_WEIGHT_SUPPORT:
            return [
                f"estimator '{estimator_id}' declares class_weight_support {support!r}; use one of "
                f"{', '.join(CLASS_WEIGHT_SUPPORT)}"
            ]
        weight = self.class_weight
        if support == "uniform_only":
            uniform = weight is None or (isinstance(weight, Mapping) and len(set(weight.values())) <= 1)
            if not uniform:
                return [
                    f"{estimator_id} has no class weight, and the task asks for class_weight {weight!r}; set "
                    "task.class_weight to null, or use an estimator that takes one"
                ]
        if support == "no_subsample" and weight == "balanced_subsample":
            return [
                f"{estimator_id} takes class_weight balanced or a mapping; balanced_subsample reweights a random "
                "forest's bootstrap samples and has no meaning here; use balanced"
            ]
        return []

    def training_epochs_per_trial(self, capabilities: Capabilities) -> int | None:
        """The fewest training epochs any trial contributes after coverage, when the dataset says."""
        if capabilities.min_epochs_per_trial is None:
            return None
        if "train" not in self.coverage["applies_to"] or not capabilities.hop_sec:
            return capabilities.min_epochs_per_trial
        return max(0, capabilities.min_epochs_per_trial - self._skipped_epochs(capabilities.hop_sec))

    def _skipped_epochs(self, hop_sec: float) -> int:
        return int(math.ceil(self.skip_after_boundary_sec / hop_sec - 1e-9))

    def _training_class_problems(self, capabilities: Capabilities, protocol: Any) -> list[str]:
        training_trials = getattr(protocol, "training_trial_ids", None)
        if not capabilities.trial_labels or not callable(training_trials):
            return []
        trials = training_trials(capabilities)
        if not trials:
            return []
        codes = {
            self._task_code(capabilities.label_names[capabilities.trial_labels[trial]])
            for trial in trials
            if trial in capabilities.trial_labels
        }
        if len(codes) < 2:
            return [
                f"the training trials {sorted(trials)} all carry the same task label, so no fold can train a "
                "classifier"
            ]
        return []

    def _task_code(self, dataset_label: str) -> int:
        if self.label_space is None:
            return (self.label_names or ()).index(dataset_label)
        return next(position for position, (_, sources) in enumerate(self.label_space) if dataset_label in sources)

    def permutation_problems(
        self, unit: str, label_level: LabelLevel | None = None, *, subject: str = "label_permutation_null",
        remedy: str | None = None,
    ) -> list[str]:
        """Why the labels cannot be permuted with unit, in messages about subject, ending with remedy if given."""
        level = label_level or self.label_level
        problems = []
        if unit not in PERMUTATION_UNITS:
            problems.append(f"{subject}.unit must be one of {', '.join(PERMUTATION_UNITS)}")
        if unit == "cell" and (self.scored_unit == "session_mean" or level in (LabelLevel.SESSION, LabelLevel.SUBJECT)):
            problems.append(
                f"{subject} unit 'cell' permutes labels among the label groups inside a "
                "subject-session cell, which cannot move a label inherited at the session or subject level; "
                f"{remedy or 'use subject_flip'}"
            )
        if unit == "cell" and level is LabelLevel.EPOCH:
            problems.append(
                f"{subject} unit 'cell' would permute epoch labels one epoch at a time, but "
                "neighbouring epochs are correlated in time and not exchangeable, which makes the null too narrow; "
                "a block permutation is not implemented (docs/backlog.md), so "
                f"{remedy or 'use subject_flip on a binary label space or declare no null'}"
            )
        if unit == "subject_flip" and self.n_classes not in (None, 2):
            problems.append(f"{subject} unit 'subject_flip' is defined for two classes")
        return problems

    def training_rows(self, index: EpochIndex, rows: np.ndarray) -> np.ndarray:
        if "train" not in self.coverage["applies_to"]:
            return np.asarray(rows)
        return self._apply_coverage(index, rows)

    def scored_rows(self, index: EpochIndex, rows: np.ndarray) -> np.ndarray:
        if "score" not in self.coverage["applies_to"]:
            return np.asarray(rows)
        return self._apply_coverage(index, rows)

    def coverage_fraction(self, index: EpochIndex, rows: np.ndarray) -> float:
        rows = np.asarray(rows)
        if len(rows) == 0:
            return float("nan")
        return float(len(self.scored_rows(index, rows)) / len(rows))

    def _apply_coverage(self, index: EpochIndex, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows)
        skip = self.skip_after_boundary_sec
        if skip <= 0:
            return rows
        if index.hop_sec:
            # Count epochs the way the plan does, so a hop that is not a whole number of seconds cannot make
            # the run drop one more epoch per trial than the plan checked.
            return rows[np.rint(index.onset_sec[rows] / index.hop_sec) >= self._skipped_epochs(index.hop_sec)]
        return rows[index.onset_sec[rows] >= skip]

    def run_fold(self, context: FoldContext) -> FoldRecord:
        index = context.index
        estimator_id = getattr(context.estimator, "id", type(context.estimator).__name__)
        train_rows = self.training_rows(index, context.fold.train)
        test_rows = np.asarray(context.fold.test, dtype=np.int64)
        if len(train_rows) == 0:
            raise CapabilityError(
                f"fold {context.fold.fold_id} has no training row left after coverage; lower "
                "coverage.skip_after_boundary_sec or let coverage apply to scoring only"
            )
        train_labels = index.label[train_rows]
        if len(np.unique(train_labels)) < 2:
            raise CapabilityError(f"fold {context.fold.fold_id} trains on a single class")
        class_weight = self._fold_class_weight(index.label_names, train_labels)
        meta = context.fold_meta(train_rows, test_rows, class_weight=class_weight)
        fitted, seconds = context.fit(context.inputs(train_rows), train_labels, meta)
        x_test = context.inputs(test_rows)
        n_classes = len(index.label_names)
        predictions = np.asarray(fitted.predict(x_test))
        if predictions.shape != (len(test_rows),):
            raise CapabilityError(
                f"estimator '{estimator_id}' returned predictions of shape {predictions.shape} for "
                f"{len(test_rows)} rows in fold {context.fold.fold_id}"
            )
        if len(predictions) and (not np.all(np.isin(predictions, np.arange(n_classes)))):
            raise CapabilityError(
                f"estimator '{estimator_id}' predicted values outside the label codes 0..{n_classes - 1} in fold "
                f"{context.fold.fold_id}"
            )
        scores = fitted.decision_scores(x_test)
        if scores is None:
            if self.scored_unit != "epoch" and self.unit["vote"] == "probability":
                raise CapabilityError(
                    f"estimator '{estimator_id}' declares provides_scores but gave no class probabilities in fold "
                    f"{context.fold.fold_id}; scored_unit '{self.scored_unit}' votes by probability"
                )
        else:
            scores = _aligned_scores(
                np.asarray(scores, dtype=float), getattr(fitted, "classes", None), n_classes, len(test_rows),
                estimator_id,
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
                "y_true": index.label[test_rows],
                "y_pred": predictions.astype(np.int64),
                "score": scores,
                "scored": scored,
            },
            effective_params=fitted.effective_params(),
            fit_seconds=float(seconds),
            seed=int(context.model_seed),
            control_seed=context.control_seed,
            meta=dict(context.fold.meta),
            kind="classification",
        )

    def _fold_class_weight(self, label_names: Sequence[str], train_labels: np.ndarray) -> Any:
        """The class weight in the integer codes the estimator sees, for the classes this fold trains on."""
        if not isinstance(self.class_weight, Mapping):
            return self.class_weight
        present = {int(code) for code in np.unique(train_labels)}
        return {
            position: self.class_weight[name]
            for position, name in enumerate(label_names)
            if position in present and name in self.class_weight
        }

    def units(self, record: FoldRecord) -> dict[str, np.ndarray]:
        """The scored units of one fold record, aggregated from its scored epochs.

        `position` tells units of one trial apart: the onset for an epoch, the
        chunk number for a template, and 0 for a trial or session average.
        """
        mask = record.scored_mask()
        rows = {key: np.asarray(value)[mask] for key, value in record.rows.items() if value is not None}
        if self.scored_unit == "epoch":
            return {
                "subject_id": rows["subject_id"], "session_id": rows["session_id"],
                "trial_id": rows["trial_id"], "position": rows["onset_sec"].astype(float),
                "y_true": rows["y_true"], "y_pred": rows["y_pred"],
            }
        if self.unit["vote"] == "probability" and "score" not in rows:
            raise CapabilityError(
                f"scored_unit '{self.scored_unit}' votes by probability but the estimator gave no class "
                "probabilities; set scored_unit.vote: majority"
            )
        order = np.lexsort((rows["onset_sec"], rows["trial_id"], rows["session_id"], rows["subject_id"]))
        rows = {key: value[order] for key, value in rows.items()}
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
            keys = np.stack([group[complete], chunk[complete]], axis=1)
            rows = {key: value[complete] for key, value in rows.items()}
            position = chunk[complete].astype(float)
            _, group = np.unique(keys, axis=0, return_inverse=True)
            group = group.reshape(-1)
        n_units = int(group.max()) + 1 if len(group) else 0
        first = np.zeros(n_units, dtype=np.int64)
        seen = np.zeros(n_units, dtype=bool)
        for row, g in enumerate(group):
            if not seen[g]:
                first[g] = row
                seen[g] = True
        n_classes = int(max(rows["y_true"].max(initial=0), rows["y_pred"].max(initial=0)) + 1)
        if "score" in rows and self.unit["vote"] == "probability":
            n_classes = max(n_classes, rows["score"].shape[1])
            summed = np.zeros((n_units, n_classes))
            np.add.at(summed, group, rows["score"][:, :n_classes])
            prediction = summed.argmax(axis=1)
        else:
            votes = np.zeros((n_units, n_classes))
            np.add.at(votes, (group, rows["y_pred"]), 1.0)
            prediction = votes.argmax(axis=1)
        trial = rows["trial_id"][first]
        if self.scored_unit == "session_mean":
            trial = np.full(n_units, -1, dtype=np.int64)
        return {
            "subject_id": rows["subject_id"][first], "session_id": rows["session_id"][first],
            "trial_id": trial, "position": position[first],
            "y_true": rows["y_true"][first], "y_pred": prediction,
        }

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
        if self.n_classes:
            absent = sorted(set(range(self.n_classes)) - set(table.y_true.tolist()))
            if absent:
                names = [self.label_names[c] for c in absent] if self.label_names else absent
                warnings.append(f"class(es) {names} never appear among the scored units")

        n_folds = len({r.fold_id for r in records})
        summary: dict[str, Any] = {
            "metric": self.metric,
            "aggregation": self.aggregation,
            "scored_unit": dict(self.unit),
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
            "scored_classes": sorted(set(table.y_true.tolist())),
            "confusion_per_run": {label: self._confusion(table, r) for r, label in enumerate(runs)},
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
        if self.metric == "balanced_accuracy":
            summary["balanced_accuracy_classes"] = self.balanced_accuracy_classes
        if self.aggregation == "per_fold_mean":
            summary["aggregation_note"] = PER_FOLD_MEAN_NOTE
        return summary

    def _confusion(self, table: UnitTable, run: int) -> list[list[int]]:
        n = table.n_classes
        matrix = np.zeros((n, n), dtype=np.int64)
        mask = table.run == run
        np.add.at(matrix, (table.y_true[mask], table.y_pred[mask]), 1)
        return matrix.tolist()

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable:
        run_keys = sorted({(r.control_seed if r.control_seed is not None else -1, int(r.seed)) for r in records})
        run_code = {key: position for position, key in enumerate(run_keys)}
        labels = [run_label(None if c == -1 else c, m) for c, m in run_keys]
        names = ("run", "fold", "subject", "session", "trial", "position", "y_true", "y_pred", "key")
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
        # A fold is a (fold id, test subject) cell; the two are kept apart, not joined into one string.
        fold_ids = arrays["fold"].astype(str).tolist()
        fold_cells = sorted(set(zip(fold_ids, subject.tolist())))
        fold_code = {cell: position for position, cell in enumerate(fold_cells)}
        fold = np.array([fold_code[cell] for cell in zip(fold_ids, subject.tolist())], dtype=np.int64)
        fold_subject = np.array([np.searchsorted(subjects, cell[1]) for cell in fold_cells], dtype=np.int64)
        _, cell = np.unique(np.stack([subject, session], axis=1), axis=0, return_inverse=True)
        level = self.label_level
        if level is LabelLevel.EPOCH:
            group_columns = [subject, session, trial, position]
        elif level is LabelLevel.SUBJECT:
            group_columns = [subject]
        elif level is LabelLevel.SESSION or self.scored_unit == "session_mean":
            group_columns = [subject, session]
        else:
            group_columns = [subject, session, trial]
        _, group = np.unique(np.stack(group_columns, axis=1).astype(float), axis=0, return_inverse=True)
        y_true = arrays["y_true"].astype(np.int64)
        y_pred = arrays["y_pred"].astype(np.int64)
        n_classes = self.n_classes or int(max(y_true.max(initial=0), y_pred.max(initial=0)) + 1)
        return UnitTable(
            run=arrays["run"].astype(np.int64),
            fold=fold.reshape(-1).astype(np.int64),
            subject=subject,
            group=group.reshape(-1).astype(np.int64),
            cell=cell.reshape(-1).astype(np.int64),
            y_true=y_true,
            y_pred=y_pred,
            n_classes=n_classes,
            subjects=subjects,
            fold_subject=fold_subject,
            extras={
                "run_labels": labels,
                "run_model_seed": np.array([m for _, m in run_keys], dtype=np.int64),
                "run_control_seed": np.array([c for c, _ in run_keys], dtype=np.int64),
                "n_runs": len(run_keys),
                "n_folds": len(fold_cells),
                "unit_keys": arrays["key"].astype(str),
            },
        )

    def _counts(self, table: UnitTable, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_runs, n_folds, n_classes = table.extras["n_runs"], table.extras["n_folds"], table.n_classes
        cell = (table.run * n_folds + table.fold) * n_classes + y_true
        size = n_runs * n_folds * n_classes
        correct = np.bincount(cell, weights=(table.y_pred == y_true).astype(float), minlength=size)
        total = np.bincount(cell, minlength=size).astype(float)
        shape = (n_runs, n_folds, n_classes)
        return correct.reshape(shape), total.reshape(shape)

    def metric_under_weights(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray | None = None
    ) -> float:
        values = self._run_values(table, subject_weights, table.y_true if y_true is None else y_true)
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if len(finite) else float("nan")

    def _run_value(self, table: UnitTable, run: int) -> float:
        return float(self._run_values(table, np.ones(len(table.subjects)), table.y_true)[run])

    def _run_values(self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        correct, total = self._counts(table, y_true)
        fold_weight = np.asarray(subject_weights, dtype=float)[table.fold_subject]
        with np.errstate(invalid="ignore", divide="ignore"):
            if self.aggregation == "pooled":
                k = np.einsum("rfc,f->rc", correct, fold_weight)
                n = np.einsum("rfc,f->rc", total, fold_weight)
                return _metric_from_counts(self.metric, k, n)
            per_fold = _metric_from_counts(self.metric, correct, total)
            defined = np.isfinite(per_fold) & (fold_weight[None, :] > 0)
            weighted = np.where(defined, per_fold * fold_weight[None, :], 0.0).sum(axis=1)
            weight = np.where(defined, fold_weight[None, :], 0.0).sum(axis=1)
            return np.where(weight > 0, weighted / np.where(weight > 0, weight, 1.0), np.nan)

    def chance_level(self, table: UnitTable) -> float:
        if self.metric == "balanced_accuracy" and self.balanced_accuracy_classes == "present":
            present = len(np.unique(table.y_true))
            return 1.0 / float(present) if present else float("nan")
        return 1.0 / float(table.n_classes)

    def fold_values(self, records: Sequence[FoldRecord]) -> list[dict[str, Any]]:
        """The metric on each fold record's own scored units, with the run it belongs to.

        The counts are the ones the headline is built from: for pooled accuracy the
        values weighted by `n_units` give back each run, and under per_fold_mean
        their mean does, as long as a fold record tests one subject.
        """
        values: list[dict[str, Any]] = []
        for record in records:
            units = self.units(record)
            y_true = np.asarray(units["y_true"], dtype=np.int64)
            y_pred = np.asarray(units["y_pred"], dtype=np.int64)
            n_classes = max(self.n_classes or 0, int(y_true.max(initial=-1)) + 1, int(y_pred.max(initial=-1)) + 1)
            correct = np.bincount(y_true, weights=(y_pred == y_true).astype(float), minlength=n_classes)
            total = np.bincount(y_true, minlength=n_classes).astype(float)
            value = float(_metric_from_counts(self.metric, correct, total))
            values.append({
                "run": run_label(record.control_seed, int(record.seed)),
                "fold_id": record.fold_id,
                "value": value if np.isfinite(value) else None,
                "n_units": int(len(y_true)),
            })
        return values


def _mean_by(values: Mapping[str, float], labels: Sequence[str], keys: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key in sorted(set(keys.tolist())):
        finite = [
            values[labels[r]] for r in range(len(labels)) if keys[r] == key and np.isfinite(values[labels[r]])
        ]
        out[str(key)] = float(np.mean(finite)) if finite else None
    return out


def _spread(means: Mapping[str, float | None]) -> dict[str, float] | None:
    finite = np.array([value for value in means.values() if value is not None], dtype=float)
    if len(finite) < 2:
        return None
    return {"min": float(finite.min()), "max": float(finite.max()), "std": float(finite.std(ddof=1))}


def _metric_from_counts(metric: str, correct: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Metric over the last axis (classes) of count arrays; NaN where undefined."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if metric == "accuracy":
            n = total.sum(axis=-1)
            return np.where(n > 0, correct.sum(axis=-1) / np.where(n > 0, n, 1.0), np.nan)
        present = total > 0
        recall = np.where(present, correct / np.where(present, total, 1.0), 0.0)
        classes = present.sum(axis=-1)
        return np.where(classes > 0, recall.sum(axis=-1) / np.where(classes > 0, classes, 1), np.nan)


def _aligned_scores(
    scores: np.ndarray, classes: np.ndarray | None, n_classes: int, n_rows: int, estimator_id: str
) -> np.ndarray:
    """Class probabilities in label order, zero for classes absent from training."""
    if scores.ndim != 2 or scores.shape[0] != n_rows:
        raise CapabilityError(
            f"estimator '{estimator_id}' returned decision_scores of shape {scores.shape}; expected "
            f"({n_rows}, classes)"
        )
    if not np.all(np.isfinite(scores)):
        raise CapabilityError(f"estimator '{estimator_id}' returned decision_scores that are not all finite")
    if classes is None:
        if scores.shape[1] != n_classes:
            raise CapabilityError(
                f"estimator '{estimator_id}' returned {scores.shape[1]} score column(s) for {n_classes} task "
                "classes and declares no classes attribute to align them by"
            )
        return scores
    declared = np.asarray(classes)
    try:
        numeric = declared.astype(float)
    except (TypeError, ValueError):
        numeric = None
    if declared.ndim != 1 or numeric is None or not np.all(np.isfinite(numeric)) or not np.all(numeric == np.round(numeric)):
        raise CapabilityError(f"estimator '{estimator_id}' declares classes {declared.tolist()} that are not whole label codes")
    classes = numeric.astype(int)
    if len(set(classes.tolist())) != len(classes):
        raise CapabilityError(f"estimator '{estimator_id}' declares classes {classes.tolist()} with a code more than once")
    if scores.shape[1] != len(classes):
        raise CapabilityError(
            f"estimator '{estimator_id}' returned {scores.shape[1]} score column(s) but declares {len(classes)} classes"
        )
    if len(classes) and (classes.min() < 0 or classes.max() >= n_classes):
        raise CapabilityError(
            f"estimator '{estimator_id}' declares classes {classes.tolist()} outside the label codes 0..{n_classes - 1}"
        )
    out = np.zeros((scores.shape[0], n_classes))
    for column, label in enumerate(classes):
        out[:, label] = scores[:, column]
    return out
