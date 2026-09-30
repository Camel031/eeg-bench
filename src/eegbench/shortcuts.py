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

Three weaker issues are warned about rather than blocked:

- A stimulus replayed across sessions or subjects, as SEED does with its
  fifteen clips. Trial groups do not straddle, but the same stimulus on both
  sides makes clip position a usable correlate of the label whenever a step
  carries state along the stream. The check compares the index's stimulus
  ids (the trial ids written as text unless the adapter names its stimuli),
  and runs only when the adapter declares repeated_stimuli. The warning names
  the stateful steps and says whether a control that breaks the positional
  correlate is enabled, or enabled with a variant that keeps the order.
  split_ordering_controls sorts the enabled controls into those two lists
  for the caller; a caller that does not pass the order-keeping list gets a
  wording that is true either way. An extractor whose feature is the epoch's
  time in its session (positional, such as session_time) is named apart:
  it reads the time from the recording, so reordering the stream does not
  break the correlate it carries.
- An epoch-level label whose trials straddle the split: neighbouring epochs
  of one trial are strongly correlated in time, so a model can score well by
  recognising the moment rather than the label.
- A binary label that follows session time within recordings (drowsy trials
  late in a drive): time_trend_warnings, which shortcut_report runs for
  predictor tasks over the rows some fold uses, takes each recording's
  Spearman correlation between the label and session_onset_sec and warns
  when the median absolute value is at least TIME_TREND_THRESHOLD. Rows
  without a session time are left out, and so are recordings holding one
  class or fewer than TIME_TREND_MIN_ROWS rows; more than two classes skip
  the check. For a regression task the continuous target takes the label's
  place.

A regression task fits the index's continuous target, not its class labels,
so both checks then read the target: precheck takes the target's declared
level, and shortcut_report checks its groups at that level, never reads the
class labels, and warns (without blocking) about a fold testing one target
value, where a per-fold correlation is undefined but an error is not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.protocols.base import Fold, level_is_cut

PREDICTOR = "predictor"
SCORER = "scorer"
TIME_TREND_THRESHOLD = 0.3
"""Median absolute within-recording Spearman correlation between label and session time that is warned about."""
TIME_TREND_MIN_ROWS = 10
"""Recordings with fewer rows (used, with a session time) than this give no correlation to the trend check."""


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
    class_labels: bool = True,
) -> ShortcutReport:
    """The declared-level check, run during negotiation before loading.

    A label inherited at the session level on a protocol whose folds each test
    exactly one session is refused too: every fold then tests a single class,
    and inside a subject the label cannot be told apart from the session the
    model is asked to generalise across. For a task that fits a continuous
    target instead of the class labels (class_labels false), label_level is the
    target's declared level and the same rules hold for the target.
    """
    if task_family == SCORER:
        return ShortcutReport(blocking=False, problems=(), warnings=())
    what = "label" if class_labels else "regression target"
    if level_is_cut(label_level, grouping_level):
        if label_level is LabelLevel.SESSION and test_group_level is LabelLevel.SESSION:
            single = "a single class" if class_labels else "a single target value"
            return ShortcutReport(
                blocking=True,
                problems=(
                    f"the {what} is inherited at the session level and {protocol_id} tests one session per "
                    f"fold, so every fold tests {single} and the {what} is collinear with the session "
                    "held out; use cross_subject",
                ),
                warnings=(),
            )
        return ShortcutReport(blocking=False, problems=(), warnings=())
    advice = {
        LabelLevel.SUBJECT: "recognising the person is enough; use cross_subject",
        LabelLevel.SESSION: f"recognising the recording is enough, and the {what} is collinear with it",
        LabelLevel.TRIAL: "recognising the trial is enough",
    }
    return ShortcutReport(
        blocking=True,
        problems=(
            f"the {what} is inherited at the {label_level.value} level but {protocol_id} only "
            f"keeps {grouping_level.value}-level groups on one side, so {advice[label_level]}",
        ),
        warnings=(),
    )


def split_ordering_controls(controls: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(breaking, order_keeping): the enabled controls that break the positional correlate, and those that set
    the streaming order with a variant that keeps it.

    A control counts only when it is enabled (a control without an enabled
    attribute counts as enabled, since the spec drops disabled ones) and
    declares breaks_positional_correlate; an order-keeping one must also set
    the streaming order through a layout method. The two lists are what
    shortcut_report takes as positional_controls and order_keeping_controls.
    """
    breaking: list[str] = []
    keeping: list[str] = []
    for cid, control in controls.items():
        if not getattr(control, "enabled", True) or not hasattr(control, "breaks_positional_correlate"):
            continue
        if control.breaks_positional_correlate:
            breaking.append(cid)
        elif callable(getattr(control, "layout", None)):
            keeping.append(cid)
    return breaking, keeping


def shortcut_report(
    index: EpochIndex,
    folds: Sequence[Fold],
    *,
    positional_controls: Sequence[str] = (),
    stream_steps: Sequence[str] = (),
    repeated_stimuli: bool = False,
    task_family: str = PREDICTOR,
    order_keeping_controls: Sequence[str] | None = None,
    positional_steps: Sequence[str] = (),
    class_labels: bool = True,
    target_level: LabelLevel | None = None,
) -> ShortcutReport:
    """The check on the actual folds.

    class_labels false is a task that fits the index's continuous target
    rather than its class labels (regression): the groups are then checked at
    target_level, the target's declared level, which it requires, the class
    labels are not read, a fold testing one target value is warned about
    rather than blocked (a per-fold correlation is undefined there, an error
    is not), and the time-trend warning reads the target.

    positional_controls names the enabled controls that break the positional
    correlate of a replayed stimulus; order_keeping_controls names enabled
    ordering controls whose variant streams every recording's trials in the
    same order, so they leave the correlate in place (clip_order_permutation
    with calibration_first_fixed); split_ordering_controls gives both lists.
    None means the caller did not say, and the warning then claims neither
    that the control is disabled nor that it is enabled. stream_steps names
    the representation steps that carry state along the stream.
    positional_steps names the extractors whose feature is the epoch's time
    in its session (session_time): they encode trial position without any
    stream state, and since the time is read from the recording, a control
    that permutes the streaming order does not break what they encode.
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

    if class_labels:
        level, what = index.label_level, "label"
    elif target_level is None or index.target is None:
        raise ValueError("a check of a regression target needs the index's target and its declared target_level")
    else:
        level, what = LabelLevel(target_level), "regression target"
    columns = level.grouping_columns
    if columns:
        keys = np.stack([getattr(index, column) for column in columns], axis=1)
        straddle = _first_straddle(keys, folds)
        if straddle is not None:
            fold_id, example = straddle
            where = ", ".join(f"{c}={v}" for c, v in zip(columns, example))
            problems.append(
                f"the {what} is inherited at the {level.value} level and fold {fold_id} puts "
                f"the {level.value} group ({where}) on both sides, so recognising that "
                f"{level.value} is enough to score well"
            )

    if level is LabelLevel.EPOCH:
        trial_keys = np.stack([index.subject_id, index.session_id, index.trial_id], axis=1)
        straddle = _first_straddle(trial_keys, folds)
        if straddle is not None:
            fold_id, example = straddle
            warnings.append(
                f"the {what} changes between epochs and fold {fold_id} puts epochs of one trial "
                f"(subject {example[0]}, session {example[1]}, trial {example[2]}) on both sides; neighbouring "
                "epochs are strongly correlated in time, so a model can score well by recognising the moment "
                f"rather than the {what}"
            )

    single_class = [] if not class_labels else [
        f.fold_id for f in folds if len(f.test) and len(np.unique(index.label[f.test])) < 2
    ]
    single_value = [] if class_labels else [
        f.fold_id for f in folds if len(f.test) and len(np.unique(index.target[f.test])) < 2
    ]
    if single_value:
        warnings.append(
            f"{len(single_value)} fold(s) test one target value "
            f"({', '.join(single_value[:5])}{'...' if len(single_value) > 5 else ''}); a per-fold Pearson "
            "correlation is undefined there"
        )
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

    if repeated_stimuli and level is LabelLevel.TRIAL and _stimuli_shared(index, folds):
        shared = "the dataset replays the same stimuli and the same stimulus ids appear in train and test"
        if positional_steps:
            reordering = (
                f"{', '.join(positional_controls)} permutes the streaming order, which does not change it"
                if positional_controls
                else "no control that reorders the stream breaks it"
            )
            warnings.append(
                f"{shared}, and {', '.join(positional_steps)} encode each epoch's time in its session, so trial "
                f"position is a usable correlate of the {what}; {reordering}, because the time is read from the "
                "recording rather than from the streaming order"
            )
        elif positional_controls:
            warnings.append(
                f"{shared}; {', '.join(positional_controls)} permutes the streaming order, which breaks the "
                "positional correlate but not stimulus identity itself"
            )
        elif stream_steps:
            if order_keeping_controls is None:
                control = (
                    "no enabled control breaks it; clip_order_permutation does when enabled with a variant that "
                    "shuffles the order (any variant but calibration_first_fixed)"
                )
            elif order_keeping_controls:
                control = (
                    f"{', '.join(order_keeping_controls)} is enabled but its variant keeps the positional order "
                    "(every recording streams its trials in the same order), so it does not break it"
                )
            else:
                control = "the clip_order_permutation control exists to break it and is not enabled"
            warnings.append(
                f"{shared}, and {', '.join(stream_steps)} carry state along the stream, so trial position is "
                f"encoded in the features and is a usable correlate of the {what}; {control}"
            )
        else:
            warnings.append(
                f"{shared}; no step in this chain carries state along the stream, so the representation does "
                "not encode trial position, but stimulus identity is still shared across the split"
            )

    # The trend is read over the rows some fold uses, not the trials the protocol leaves out.
    used = [np.asarray(rows, dtype=np.int64) for f in folds for rows in (f.train, f.test)]
    warnings.extend(time_trend_warnings(
        index, use_target=not class_labels, rows=np.concatenate(used) if used else np.array([], dtype=np.int64)
    ))
    return ShortcutReport(blocking=bool(problems), problems=tuple(problems), warnings=tuple(warnings))


def time_trend_warnings(
    index: EpochIndex,
    threshold: float = TIME_TREND_THRESHOLD,
    *,
    use_target: bool = False,
    rows: np.ndarray | None = None,
) -> list[str]:
    """A warning when a binary label follows session time within recordings, or none.

    Per recording, over its rows with a session time, the Spearman correlation
    (average ranks for ties) between the label and session_onset_sec; a
    recording holding one class or one time, or fewer than TIME_TREND_MIN_ROWS
    rows, has none. rows, when given, are the rows some fold uses (every
    fold's training and test rows); the others, such as the trials
    protocol.exclude_trials drops, are left out. The warning names the number
    of recordings with a correlation, their median absolute value, and which
    class tends to come later (the sign of the median), or, when the median is
    exactly 0, that the direction differs across recordings. It is a warning,
    not a refusal: the time course may be the effect being studied. With
    use_target the index's continuous target takes the label's place (a
    reaction time that lengthens over a drive), any number of distinct values
    counts, and the warning says whether the target tends to rise or fall.
    """
    known = ~np.isnan(index.session_onset_sec)
    if rows is not None:
        used = np.zeros(index.n_epochs, dtype=bool)
        used[np.asarray(rows, dtype=np.int64)] = True
        known &= used
    if not known.any():
        return []
    if use_target:
        return [] if index.target is None else _target_trend(index, known, threshold)
    labels = index.label[known]
    classes = np.unique(labels)
    if len(classes) != 2:
        return []
    correlations = _recording_correlations(labels, index.session_onset_sec[known], index.recording_key()[known])
    if not correlations:
        return []
    median_abs = float(np.median(np.abs(correlations)))
    if median_abs < threshold:
        return []
    median = float(np.median(correlations))
    if median == 0.0:
        direction = "the direction differs across recordings (the median correlation is 0)"
    else:
        later = index.label_names[int(classes[1] if median > 0 else classes[0])]
        direction = f"'{later}' tends to come later in a session"
    return [
        f"the label follows session time within recordings: over {len(correlations)} recording(s) holding both "
        f"classes, the median absolute Spearman correlation between the label and session_onset_sec is "
        f"{median_abs:.2f} (warned at {threshold}), and {direction}, so a model can "
        "score by telling early from late rather than by the state; compare with the time-only reference arm "
        "(features: session_time), and prefer a cross-day protocol such as cross_subject_cross_day, which removes "
        "each recording's own time course but not a time-on-task effect shared across sessions"
    ]


def _target_trend(index: EpochIndex, known: np.ndarray, threshold: float) -> list[str]:
    """time_trend_warnings for the continuous target: the same per-recording Spearman correlation and median."""
    values = index.target[known]
    correlations = _recording_correlations(values, index.session_onset_sec[known], index.recording_key()[known])
    if not correlations:
        return []
    median_abs = float(np.median(np.abs(correlations)))
    if median_abs < threshold:
        return []
    median = float(np.median(correlations))
    if median == 0.0:
        direction = "the direction differs across recordings (the median correlation is 0)"
    else:
        direction = f"it tends to {'rise' if median > 0 else 'fall'} later in a session"
    return [
        f"the regression target follows session time within recordings: over {len(correlations)} recording(s), the "
        f"median absolute Spearman correlation between the target '{index.target_name}' and session_onset_sec is "
        f"{median_abs:.2f} (warned at {threshold}), and {direction}, so a model can "
        "score by telling early from late rather than by the state; compare with the time-only reference arm "
        "(features: session_time), and prefer a cross-day protocol such as cross_subject_cross_day, which removes "
        "each recording's own time course but not a time-on-task effect shared across sessions"
    ]


def _recording_correlations(values: np.ndarray, times: np.ndarray, recording: np.ndarray) -> list[float]:
    """Spearman correlation of values and times within each recording of TIME_TREND_MIN_ROWS rows or more
    holding two values and two times."""
    order = np.argsort(recording, kind="stable")
    boundaries = np.flatnonzero(np.diff(recording[order])) + 1
    correlations = []
    for rows in np.split(order, boundaries):
        if len(rows) < TIME_TREND_MIN_ROWS:
            continue
        if len(np.unique(values[rows])) < 2 or len(np.unique(times[rows])) < 2:
            continue
        correlations.append(float(np.corrcoef(rankdata(values[rows]), rankdata(times[rows]))[0, 1]))
    return correlations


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


def _stimuli_shared(index: EpochIndex, folds: Sequence[Fold]) -> bool:
    return any(
        len(np.intersect1d(index.stimulus_id[fold.train], index.stimulus_id[fold.test])) for fold in folds
    )
