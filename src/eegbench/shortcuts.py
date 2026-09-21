"""Does this split actually cut the shortcut the label offers?

Two failures that look different in the literature are the same failure here.
If the label is a property of the person and the person is on both sides, a
model that recognises the person wins. If the label is a property of the trial
and the trial is on both sides, a model that recognises the trial wins. Both
are a split whose groups straddle train and test at the height the label is
inherited from.

The check runs twice. Before any data is loaded, the declared label level is
compared with the protocol's declared grouping level. After splitting, the
actual folds are checked group by group, so a protocol that declares more than
it delivers is caught too.

Two weaker issues are warned about rather than blocked:

- A stimulus replayed across sessions or subjects, as SEED does with its
  fifteen clips. Trial groups do not straddle, but the same clip id on both
  sides makes clip position a usable correlate of the label whenever a step
  carries state along the stream. The warning names those steps and says
  whether a control that breaks the positional correlate is enabled.
- An epoch-level label whose trials straddle the split: neighbouring epochs
  of one trial are strongly correlated in time, so a model can score well by
  recognising the moment rather than the label.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.protocols.base import Fold, level_is_cut

PREDICTOR = "predictor"
SCORER = "scorer"


@dataclass(frozen=True)
class ShortcutReport:
    """Problems block the run; warnings are recorded and printed."""

    blocking: bool
    problems: tuple[str, ...]
    warnings: tuple[str, ...]

    def explain(self) -> str:
        lines = [f"blocked: {problem}" for problem in self.problems]
        lines.extend(f"warning: {warning}" for warning in self.warnings)
        return "\n".join(lines) if lines else "no shortcut detected"


def precheck(
    label_level: LabelLevel,
    grouping_level: LabelLevel,
    *,
    task_family: str = PREDICTOR,
    protocol_id: str = "the protocol",
    test_group_level: LabelLevel | None = None,
) -> ShortcutReport:
    """The declared-level check, run during negotiation before loading.

    A label inherited at the session level on a protocol whose folds each test
    exactly one session is refused too: every fold then tests a single class,
    and inside a subject the label cannot be told apart from the session the
    model is asked to generalise across.
    """
    if task_family == SCORER:
        return ShortcutReport(blocking=False, problems=(), warnings=())
    if level_is_cut(label_level, grouping_level):
        if label_level is LabelLevel.SESSION and test_group_level is LabelLevel.SESSION:
            return ShortcutReport(
                blocking=True,
                problems=(
                    f"the label is inherited at the session level and {protocol_id} tests one session per "
                    "fold, so every fold tests a single class and the label is collinear with the session "
                    "held out; use cross_subject",
                ),
                warnings=(),
            )
        return ShortcutReport(blocking=False, problems=(), warnings=())
    advice = {
        LabelLevel.SUBJECT: "recognising the person is enough; use cross_subject",
        LabelLevel.SESSION: "recognising the recording is enough, and the label is collinear with it",
        LabelLevel.TRIAL: "recognising the trial is enough",
    }
    return ShortcutReport(
        blocking=True,
        problems=(
            f"the label is inherited at the {label_level.value} level but {protocol_id} only "
            f"keeps {grouping_level.value}-level groups on one side, so {advice[label_level]}",
        ),
        warnings=(),
    )


def shortcut_report(
    index: EpochIndex,
    folds: Sequence[Fold],
    *,
    positional_controls: Sequence[str] = (),
    stream_steps: Sequence[str] = (),
    repeated_stimuli: bool = False,
    task_family: str = PREDICTOR,
) -> ShortcutReport:
    """The check on the actual folds.

    positional_controls names the enabled controls that break the positional
    correlate of a replayed stimulus; stream_steps names the representation
    steps that carry state along the stream.
    """
    problems: list[str] = []
    warnings: list[str] = []

    empty_test = [f.fold_id for f in folds if len(f.test) == 0]
    empty_train = [f.fold_id for f in folds if len(f.train) == 0]
    if empty_test:
        problems.append(f"{len(empty_test)} fold(s) have no test row: {', '.join(empty_test[:5])}")

    if task_family == SCORER:
        shared = _first_straddle(index.subject_id.reshape(-1, 1), folds)
        if shared is not None:
            fold_id, _ = shared
            problems.append(
                f"fold {fold_id} trains on a subject that is also in the gallery; a learned "
                "comparison must be trained on subjects disjoint from the ones it verifies"
            )
        return ShortcutReport(blocking=bool(problems), problems=tuple(problems), warnings=())

    if empty_train:
        problems.append(f"{len(empty_train)} fold(s) have no training row: {', '.join(empty_train[:5])}")

    level = index.label_level
    columns = level.grouping_columns
    if columns:
        keys = np.stack([getattr(index, column) for column in columns], axis=1)
        straddle = _first_straddle(keys, folds)
        if straddle is not None:
            fold_id, example = straddle
            where = ", ".join(f"{c}={v}" for c, v in zip(columns, example))
            problems.append(
                f"the label is inherited at the {level.value} level and fold {fold_id} puts "
                f"the {level.value} group ({where}) on both sides, so recognising that "
                f"{level.value} is enough to score well"
            )

    if level is LabelLevel.EPOCH:
        trial_keys = np.stack([index.subject_id, index.session_id, index.trial_id], axis=1)
        straddle = _first_straddle(trial_keys, folds)
        if straddle is not None:
            fold_id, example = straddle
            warnings.append(
                f"the label changes between epochs and fold {fold_id} puts epochs of one trial "
                f"(subject {example[0]}, session {example[1]}, trial {example[2]}) on both sides; neighbouring "
                "epochs are strongly correlated in time, so a model can score well by recognising the moment "
                "rather than the label"
            )

    single_class = [f.fold_id for f in folds if len(f.test) and len(np.unique(index.label[f.test])) < 2]
    if level is LabelLevel.SESSION and single_class:
        problems.append(
            f"the label is inherited at the session level and {len(single_class)} fold(s) test "
            "on a single class, so the label and the held-out session are collinear and the "
            "result is not a classification accuracy"
        )
    elif single_class:
        warnings.append(
            f"{len(single_class)} fold(s) test on a single class "
            f"({', '.join(single_class[:5])}{'...' if len(single_class) > 5 else ''}); "
            "per-fold metrics are undefined there"
        )

    if repeated_stimuli and level is LabelLevel.TRIAL and _trial_ids_shared(index, folds):
        shared = "the dataset replays the same stimuli and the same trial ids appear in train and test"
        if positional_controls:
            warnings.append(
                f"{shared}; {', '.join(positional_controls)} permutes the streaming order, which breaks the "
                "positional correlate but not stimulus identity itself"
            )
        elif stream_steps:
            warnings.append(
                f"{shared}, and {', '.join(stream_steps)} carry state along the stream, so trial position is "
                "encoded in the features and is a usable correlate of the label; the clip_order_permutation "
                "control exists to break it and is not enabled"
            )
        else:
            warnings.append(
                f"{shared}; no step in this chain carries state along the stream, so the representation does "
                "not encode trial position, but stimulus identity is still shared across the split"
            )

    return ShortcutReport(blocking=bool(problems), problems=tuple(problems), warnings=tuple(warnings))


def check_inner_split(
    index: EpochIndex, fold_id: str, fit_rows: np.ndarray, validation_rows: np.ndarray
) -> list[str]:
    """An inner split is held to the same rule as the outer one."""
    problems = []
    if len(fit_rows) == 0 or len(validation_rows) == 0:
        problems.append(f"fold {fold_id}: the inner split left one side empty")
    columns = index.label_level.grouping_columns
    if columns:
        keys = np.stack([getattr(index, column) for column in columns], axis=1)
        inner = Fold(fold_id=f"{fold_id}/inner", train=fit_rows, test=validation_rows)
        if _first_straddle(keys, [inner]) is not None:
            problems.append(
                f"fold {fold_id}: the inner split puts a {index.label_level.value} group on both "
                "sides, which reopens the shortcut inside the training fold"
            )
    return problems


def _first_straddle(keys: np.ndarray, folds: Sequence[Fold]) -> tuple[str, list[int]] | None:
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    for fold in folds:
        shared = np.intersect1d(group[fold.train], group[fold.test])
        if len(shared):
            example_row = np.flatnonzero(group == shared[0])[0]
            return fold.fold_id, [int(v) for v in keys[example_row]]
    return None


def _trial_ids_shared(index: EpochIndex, folds: Sequence[Fold]) -> bool:
    return any(
        len(np.intersect1d(index.trial_id[fold.train], index.trial_id[fold.test])) for fold in folds
    )
