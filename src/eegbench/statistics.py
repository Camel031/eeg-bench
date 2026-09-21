"""The statistics layer: intervals and nulls from stored predictions, never refits.

Everything here works on the per-unit rows the fold records hold. That is the
cost structure the design depends on: ten thousand subject resamples cost a
few array operations each, because a resample reweights subjects rather than
refitting anything.

Four pieces, each declared in the spec before the run:

- subject_bootstrap: resample subjects with replacement, recompute the metric,
  report a percentile interval. Model seeds, control seeds, the fold
  assignment and the fitted models stay fixed, so the interval is a lower
  bound on the real uncertainty, and the record says so.
- label_permutation_null: permute labels in a way that respects the label's
  structure (whole label groups within a subject-session cell, or whole
  subjects flipped for binary labels), recompute the metric on the fixed
  predictions, and report a P-value whose floor, 1/(n+1), is stated alongside.
  A label group is what the label is constant within: a trial for a
  trial-level label. Epoch-level labels are refused for the cell unit, because
  neighbouring epochs are not exchangeable.
- materiality: the smallest effect over a declared reference that counts.
- decision_rule: which pre-declared branch holds. The branches are fixed in
  advance so that reading the result cannot choose them.

The observed value the null is compared with is computed along the same path
as every null draw, and a draw that ties with it (within floating-point
rounding) counts as at least as extreme, so the P-value cannot shift with the
order in which the same numbers were averaged.

When the headline value is undefined, nothing is computed, and the record says
which declared statistics were skipped instead of silently leaving them out.

Tasks supply the pieces that depend on what is being measured: how rows become
units, how units become a metric under subject weights, and what chance is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from eegbench.errors import SpecError
from eegbench.record import FoldRecord

TIE_TOLERANCE = 1e-12

BOOTSTRAP_SEMANTICS = (
    "percentile interval over subjects resampled with replacement; model seeds, control seeds, "
    "the fold assignment and the fitted models are held fixed, so this is a lower bound on the "
    "real uncertainty, not all of it"
)
PERMUTATION_SEMANTICS = {
    "cell": (
        "labels permuted among whole label groups (trials for a trial-level label) within each "
        "subject-session cell, predictions held fixed; tests whether the predictions carry label "
        "information beyond the cell structure, assuming the label groups of a cell are exchangeable"
    ),
    "subject_flip": (
        "binary labels flipped for whole subjects at random, predictions held fixed"
    ),
}


@dataclass(frozen=True)
class UnitTable:
    """Scored units across all fold records, in integer codes.

    group is the label group of each unit (the label is constant within it);
    cell is its subject-session cell; extras holds task-specific columns,
    including unit_keys, one string per unit that identifies it across records.
    """

    run: np.ndarray
    fold: np.ndarray
    subject: np.ndarray
    group: np.ndarray
    cell: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    n_classes: int
    subjects: np.ndarray
    fold_subject: np.ndarray
    extras: Mapping[str, Any]


class StatisticalTask(Protocol):
    higher_is_better: bool

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable: ...

    def metric_under_weights(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray | None = None
    ) -> float: ...

    def chance_level(self, table: UnitTable) -> float: ...

    def permutation_problems(self, unit: str) -> list[str]: ...


def compute_statistics(
    records: Sequence[FoldRecord],
    task: StatisticalTask,
    settings: Mapping[str, Any],
    observed: float | None,
) -> dict[str, Any]:
    requested = {key: value for key, value in settings.items() if value is not None}
    if not requested:
        return {}
    if observed is None:
        return {
            "not_computed": (
                f"the declared statistics ({', '.join(sorted(requested))}) were not computed because the "
                "headline value is undefined"
            )
        }
    table = task.unit_table(records)
    observed = task.metric_under_weights(table, np.ones(len(table.subjects)))
    out: dict[str, Any] = {"observed": observed}

    bootstrap = requested.get("subject_bootstrap")
    if bootstrap:
        out["subject_bootstrap"] = subject_bootstrap(
            table, task, n=int(bootstrap["n"]), seed=int(bootstrap["seed"]),
            confidence=float(bootstrap["confidence"]),
        )

    null = requested.get("label_permutation_null")
    if null:
        problems = task.permutation_problems(str(null["unit"]))
        if problems:
            raise SpecError("; ".join(problems))
        out["label_permutation_null"] = permutation_null(
            table, task, observed, n=int(null["n"]), seed=int(null["seed"]), unit=str(null["unit"]),
        )

    materiality = requested.get("materiality")
    if materiality:
        reference_kind = str(materiality["reference"])
        if reference_kind == "null_mean":
            if "label_permutation_null" not in out:
                raise SpecError("materiality.reference null_mean needs label_permutation_null")
            reference = float(out["label_permutation_null"]["null_mean"])
        else:
            reference = task.chance_level(table)
        effect = observed - reference if task.higher_is_better else reference - observed
        out["materiality"] = {
            "reference": reference_kind,
            "reference_value": reference,
            "effect": float(effect),
            "minimum_effect": float(materiality["minimum_effect"]),
            "material": bool(effect >= float(materiality["minimum_effect"]) - TIE_TOLERANCE),
        }

    rule = requested.get("decision_rule")
    if rule:
        out["decision"] = decide(out, alpha=float(rule["alpha"]))
    return out


def subject_bootstrap(
    table: UnitTable, task: StatisticalTask, *, n: int, seed: int, confidence: float
) -> dict[str, Any]:
    if not 0.0 < confidence < 1.0:
        raise SpecError(f"subject_bootstrap.confidence must be in (0, 1), got {confidence}")
    rng = np.random.default_rng(seed)
    n_subjects = len(table.subjects)
    values = np.empty(n)
    for draw in range(n):
        picks = rng.integers(0, n_subjects, size=n_subjects)
        weights = np.bincount(picks, minlength=n_subjects).astype(float)
        values[draw] = task.metric_under_weights(table, weights)
    finite = values[np.isfinite(values)]
    tail = (1.0 - confidence) / 2.0
    low, high = (np.quantile(finite, [tail, 1.0 - tail]) if len(finite) else (np.nan, np.nan))
    return {
        "n": n,
        "seed": seed,
        "confidence": confidence,
        "unit": "subject",
        "n_subjects": int(n_subjects),
        "interval": [float(low), float(high)],
        "undefined_draws": int(n - len(finite)),
        "semantics": BOOTSTRAP_SEMANTICS,
    }


def permutation_null(
    table: UnitTable, task: StatisticalTask, observed: float, *, n: int, seed: int, unit: str
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniform = np.ones(len(table.subjects))
    groups, group_position = np.unique(table.group, return_index=True)
    group_label = table.y_true[group_position]
    group_cell = table.cell[group_position]
    group_subject = table.subject[group_position]
    unit_group = np.searchsorted(groups, table.group)
    if not np.array_equal(group_label[unit_group], table.y_true):
        raise ValueError(
            "a permutation group carries more than one label, so the unit table's groups do not match the "
            "label level; permuting group labels would test a different set of labels"
        )

    null = np.empty(n)
    for draw in range(n):
        permuted = group_label.copy()
        if unit == "cell":
            for cell in np.unique(group_cell):
                members = np.flatnonzero(group_cell == cell)
                permuted[members] = group_label[rng.permutation(members)]
        else:
            flip = rng.integers(0, 2, size=len(table.subjects)).astype(bool)
            subject_position = np.searchsorted(table.subjects, group_subject)
            permuted = np.where(flip[subject_position], 1 - group_label, group_label)
        null[draw] = task.metric_under_weights(table, uniform, y_true=permuted[unit_group])
    finite = null[np.isfinite(null)]
    tolerance = TIE_TOLERANCE * max(1.0, abs(observed))
    if task.higher_is_better:
        extreme = int(np.sum(finite >= observed - tolerance))
    else:
        extreme = int(np.sum(finite <= observed + tolerance))
    return {
        "n": n,
        "seed": seed,
        "unit": unit,
        "p_value": float((1 + extreme) / (len(finite) + 1)),
        "p_floor": float(1.0 / (len(finite) + 1)),
        "null_mean": float(finite.mean()) if len(finite) else None,
        "null_quantiles": {
            q: float(np.quantile(finite, float(q))) for q in ("0.05", "0.5", "0.95")
        } if len(finite) else {},
        "semantics": PERMUTATION_SEMANTICS[unit],
    }


def decide(statistics: Mapping[str, Any], *, alpha: float) -> dict[str, Any]:
    """Name the pre-declared branch that holds; nothing here is chosen after the fact."""
    material = statistics.get("materiality", {}).get("material")
    null = statistics.get("label_permutation_null")
    significant = None if null is None else bool(null["p_value"] <= alpha)
    if significant is None and material is None:
        branch = "no decision inputs were declared"
    elif significant is None:
        branch = "material, significance not tested" if material else "not material, significance not tested"
    elif material is None:
        branch = "significant, materiality not declared" if significant else "not significant"
    elif significant and material:
        branch = "significant and material"
    elif significant:
        branch = "significant but not material"
    else:
        branch = "not significant"
    return {"alpha": alpha, "significant": significant, "material": material, "branch": branch}


def paired_bootstrap(
    left: tuple[StatisticalTask, UnitTable],
    right: tuple[StatisticalTask, UnitTable],
    *,
    n: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    """The difference left minus right, over one shared resample of subjects per draw."""
    task_a, table_a = left
    task_b, table_b = right
    if not np.array_equal(table_a.subjects, table_b.subjects):
        raise SpecError("a paired comparison needs the same subjects on both sides")
    rng = np.random.default_rng(seed)
    size = len(table_a.subjects)
    differences = np.empty(n)
    for draw in range(n):
        weights = np.bincount(rng.integers(0, size, size=size), minlength=size).astype(float)
        differences[draw] = task_a.metric_under_weights(table_a, weights) - task_b.metric_under_weights(
            table_b, weights
        )
    finite = differences[np.isfinite(differences)]
    tail = (1.0 - confidence) / 2.0
    uniform = np.ones(size)
    return {
        "n": n,
        "seed": seed,
        "confidence": confidence,
        "difference": float(
            task_a.metric_under_weights(table_a, uniform) - task_b.metric_under_weights(table_b, uniform)
        ),
        "interval": [float(v) for v in np.quantile(finite, [tail, 1.0 - tail])] if len(finite) else [None, None],
        "semantics": (
            "paired over one resample of subjects per draw and over identical model and control "
            "seeds; the subject composition term cancels in the difference, so this interval is "
            "narrower than the two marginal intervals, and it is still a lower bound"
        ),
    }
