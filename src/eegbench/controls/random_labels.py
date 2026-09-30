"""Random-label control arm.

Refits every fold of the main run on permuted training labels and scores the
refitted model against the true test labels, once per draw, beside the main
run (application point labels, controls/base.py). The main folds, summary and
statistics do not change. It answers what the label permutation null answers
from fixed predictions, but with the model refitted: how well does the same
pipeline do when the training labels carry no information beyond their
structure?

The two units are the permutation null's (statistics.py):

- cell: inside every subject-session cell of a fold's training rows, the
  labels of whole label groups (trials, for a trial-level label) are permuted
  among the groups of that cell. Each fold permutes its own training groups,
  with the generator SeedSequence([draw, crc32("random_labels"), fold
  position]), so every fold keeps the classes, and the number of groups of
  each class, that the main run trains on, and never trains on one class.
- subject_flip: for a binary label, every subject's labels are flipped with
  probability one half, one flip per subject for the whole draw
  (SeedSequence([draw, crc32("random_labels")]) over the sorted subject ids),
  applied to the training rows of every fold. A draw that leaves some fold
  training on one class is undefined: none of its folds is fitted.

The same labels as the null are refused, and for the same reasons: cell on a
session or subject label, on session_mean scoring or on an epoch label (a
block permutation is not implemented), and subject_flip on more than two
classes. subject_flip is also refused on a protocol that holds out less than
whole subjects: there a fold trains on the test subject's own other data, and
flipping one training subject reverses its labels, which gives about one
minus the main value rather than a random-label value. A task that fits a
continuous target rather than the class labels (regression) is refused: the
permuted labels would not reach its fit. The task words these refusals for
random_labels (permutation_problems with subject random_labels), and a refused
cell ends with advice for the control rather than the null's: use unit
subject_flip where the task's classes and the protocol allow it, otherwise
disable random_labels.

Beside the common arm fields, the record block holds unit; assignments (per
draw, the flipped subjects for subject_flip; for cell, per fold, the training
label groups, how many changed label and how many cells hold two labels or
more); and refit_null, each draw's value against its paired main run's value
(statistics.refit_null), a P value with its floor that the decision rule does
not read.
"""
from __future__ import annotations

import zlib
from typing import Any, Mapping, Sequence

import numpy as np

from eegbench.controls.base import ControlPlanContext, arm_seed_sequence
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.protocols.base import LEVEL_RANK, Fold
from eegbench.registry import register
from eegbench.statistics import refit_null

UNITS = ("cell", "subject_flip")
MIN_DRAWS = 7
"""Fewer draws than this are warned about: the refit P value cannot go below 1/(draws + 1)."""
MIN_FLIP_SUBJECTS = 8
"""subject_flip on a fold with fewer training subjects than this is warned about: few distinct assignments."""

RANDOM_LABELS_DOCS: dict[str, str] = {
    "enabled": (
        "When true, every fold is refitted on permuted training labels once per draw and scored against the "
        "true test labels, beside the main run; the main numbers do not change."
    ),
    "unit": (
        "How the training labels are permuted: among the label groups of each subject-session cell of a fold's "
        "training rows, or by flipping whole subjects' binary labels for the whole draw."
    ),
}

RANDOM_LABELS_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "unit": {
        "cell": (
            "Labels of whole label groups are permuted within each training subject-session cell, per fold; each "
            "fold keeps its training classes."
        ),
        "subject_flip": (
            "Each subject's binary labels are flipped with probability one half, once per draw; a draw leaving a "
            "fold one class is undefined."
        ),
    },
}


@register(
    "control",
    "random_labels",
    defaults={"enabled": False, "unit": "cell"},
    choices={"unit": UNITS},
    uses_seed=True,
    docs=RANDOM_LABELS_DOCS,
    choice_docs=RANDOM_LABELS_CHOICE_DOCS,
)
class RandomLabels:
    """Refit every fold on permuted training labels, once per draw, beside the main run."""

    id = "random_labels"
    application_point = "labels"

    def __init__(self, enabled: bool = False, unit: str = "cell") -> None:
        if unit not in UNITS:
            raise ValueError(f"unknown unit '{unit}'; supported units are: {', '.join(UNITS)}")
        self.enabled = bool(enabled)
        self.unit = unit
        self._assignments: dict[int, Any] = {}

    def plan_problems(self, context: ControlPlanContext) -> list[str]:
        """The task, label level and protocol this unit cannot permute on, asked before loading."""
        if not self.enabled:
            return []
        task = context.task
        if getattr(task, "family", None) != "predictor":
            return [
                f"random_labels refits a predictor on permuted training labels, and task "
                f"'{getattr(task, 'id', task)}' is a {getattr(task, 'family', 'unknown')} task with no training "
                "labels to permute"
            ]
        if not getattr(task, "uses_class_labels", True):
            return [
                f"random_labels refits on permuted class labels, and task '{getattr(task, 'id', task)}' fits a "
                "continuous target instead, so every draw would refit the main run unchanged"
            ]
        problems = []
        permutation = getattr(task, "permutation_problems", None)
        if callable(permutation):
            problems += permutation(
                self.unit, context.capabilities.label_level, subject=self.id, remedy=self._flip_remedy(context)
            )
        grouping = getattr(context.protocol, "grouping_level", None)
        if self.unit == "subject_flip" and callable(grouping) and LEVEL_RANK[grouping()] > LEVEL_RANK[LabelLevel.SUBJECT]:
            problems.append(
                f"random_labels unit subject_flip flips whole training subjects, and protocol "
                f"'{getattr(context.protocol, 'id', context.protocol)}' holds out {grouping().value}s, not subjects, "
                "so a fold trains on its test subject's other data; flipping that subject reverses its labels and "
                "gives about one minus the main value, not a random-label value. Use unit cell or a protocol that "
                "holds out whole subjects"
            )
        return problems

    def _flip_remedy(self, context: ControlPlanContext) -> str:
        """The advice a refused unit cell ends with: unit subject_flip where this spec allows it, else disabling.

        The task's own advice is written for the statistics null ("declare no
        null"); for the control, subject_flip must also fit the protocol.
        """
        reasons = []
        n_classes = getattr(context.task, "n_classes", None)
        if n_classes not in (None, 2):
            reasons.append(f"it flips a binary label and the task has {n_classes} classes")
        grouping = getattr(context.protocol, "grouping_level", None)
        if callable(grouping) and LEVEL_RANK[grouping()] > LEVEL_RANK[LabelLevel.SUBJECT]:
            reasons.append(
                f"protocol '{getattr(context.protocol, 'id', context.protocol)}' holds out {grouping().value}s, "
                "not whole subjects"
            )
        if not reasons:
            return "use unit subject_flip, or disable random_labels"
        return f"disable random_labels, since unit subject_flip is not available here either: {' and '.join(reasons)}"

    def draw_warnings(self, n_draws: int) -> list[str]:
        """A warning when the draws are too few for the refit P value to reach a useful floor."""
        if not self.enabled or n_draws >= MIN_DRAWS:
            return []
        return [
            f"random_labels has {n_draws} draw(s), so its refit P value cannot go below 1/{n_draws + 1} "
            f"({1 / (n_draws + 1):.3f}); give seeds.control {MIN_DRAWS} to 10 seeds for a usable floor"
        ]

    def fold_warnings(self, index: EpochIndex, folds: Sequence[Fold]) -> list[str]:
        """subject_flip on folds with few training subjects: a draw has few distinct label assignments."""
        if not self.enabled or self.unit != "subject_flip":
            return []
        trained = [len(np.unique(index.subject_id[fold.train])) for fold in folds if len(fold.train)]
        if not trained or min(trained) >= MIN_FLIP_SUBJECTS:
            return []
        fewest = min(trained)
        return [
            f"random_labels unit subject_flip flips whole training subjects, and the smallest fold has "
            f"{fewest} training subject(s), so a draw can give at most {2 ** fewest} label assignments there and "
            "draws often repeat or leave a fold with one class (an undefined draw)"
        ]

    def check_index(self, index: EpochIndex) -> list[str]:
        """The label space on the real index, asked after the split and before any fit."""
        if self.enabled and self.unit == "subject_flip" and len(index.label_names) != 2:
            return [
                f"random_labels unit subject_flip flips binary labels, and the data has {len(index.label_names)} "
                "classes"
            ]
        return []

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray | None:
        """The permuted labels of fold.train, in its order, or None when this draw is undefined."""
        train = np.asarray(fold.train, dtype=np.int64)
        truth = index.label[train]
        if self.unit == "subject_flip":
            subjects = np.unique(index.subject_id)
            flips = np.random.default_rng(_draw_sequence(seed, self.id)).integers(0, 2, size=len(subjects)).astype(bool)
            self._assignments[int(seed)] = [int(s) for s in subjects[flips]]
            flipped = flips[np.searchsorted(subjects, index.subject_id[train])]
            labels = np.where(flipped, 1 - truth, truth).astype(np.int64)
            return labels if len(np.unique(labels)) >= 2 else None
        rng = np.random.default_rng(arm_seed_sequence(seed, self.id, fold_position))
        labels, summary = _permute_cells(index, train, rng)
        self._assignments.setdefault(int(seed), {})[str(fold.fold_id)] = summary
        return labels

    def record_fields(self, folds: Sequence[Any]) -> dict[str, Any]:
        """unit, the assignments of every draw asked for so far, and a warning for folds a cell draw left as they were."""
        fields: dict[str, Any] = {
            "unit": self.unit,
            "assignments": {str(draw): assignment for draw, assignment in self._assignments.items()},
        }
        if self.unit == "cell":
            unchanged = sorted({
                fold_id
                for assignment in self._assignments.values()
                for fold_id, summary in assignment.items()
                if summary["mixed_cells"] == 0
            })
            if unchanged:
                fields["warnings"] = [
                    f"random_labels unit cell cannot move a label in fold(s) {', '.join(unchanged[:6])}"
                    f"{' and more' if len(unchanged) > 6 else ''}: every subject-session cell of their training "
                    "rows holds one label, so the permutation is the identity there and the arm repeats the main fit"
                ]
        return fields

    def paired_fields(self, paired: Mapping[str, Any], higher_is_better: bool) -> dict[str, Any]:
        """The refit null: each draw's value against the value of the main run it is paired with."""
        return {"refit_null": refit_null(paired.get("per_draw") or {}, higher_is_better)}


def _draw_sequence(seed: int, control_id: str) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(seed), zlib.crc32(str(control_id).encode("utf-8"))])


def _permute_cells(index: EpochIndex, train: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, int]]:
    """Permute the labels of whole label groups among the groups of each training subject-session cell.

    Cells are taken in ascending (subject, session) order and the groups of a
    cell in ascending group key order, as the permutation null takes them.
    """
    truth = index.label[train]
    columns = index.label_level.grouping_columns or ("subject_id", "session_id", "trial_id")
    keys = np.stack([getattr(index, name)[train] for name in columns], axis=1)
    groups, first, group_of_row = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    group_of_row = group_of_row.reshape(-1)
    group_label = truth[first]
    group_cell_keys = np.stack([index.subject_id[train][first], index.session_id[train][first]], axis=1)
    _, group_cell = np.unique(group_cell_keys, axis=0, return_inverse=True)
    group_cell = group_cell.reshape(-1)
    permuted = group_label.copy()
    mixed = 0
    for cell in np.unique(group_cell):
        members = np.flatnonzero(group_cell == cell)
        permuted[members] = group_label[rng.permutation(members)]
        mixed += int(len(np.unique(group_label[members])) > 1)
    summary = {"groups": int(len(groups)), "changed": int(np.sum(permuted != group_label)), "mixed_cells": mixed}
    return permuted[group_of_row].astype(np.int64), summary
