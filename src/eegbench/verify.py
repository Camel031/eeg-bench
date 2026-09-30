"""Rerun a saved record and check that it reproduces, unit by unit.

The comparison engine can say that two records claim to be the same run. This
checks the claim: it resolves the record's own spec, runs it again on this
machine, and compares every fold's predictions, not only the headline number,
and every control's record block: a diagnostic's numbers exactly, a control
arm's folds row by row. A fold record written by a fold-fitted
representation step also carries what the step fitted (its representation
entry); a difference there, the digest of its fitted arrays included, is a
problem, like a differing row. Fold records are matched by fold, model seed,
control seed and pair seed (a verification task that samples pairs writes one
fold record per pair seed).
A difference in code or package versions is reported first, because that is
the most likely explanation when the numbers move.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from eegbench.record import ResultRecord, jsonable
from eegbench.registry import Registry
from eegbench.runner import run
from eegbench.spec import resolve_spec
from eegbench.spec.compare import compare
from eegbench.spec.fingerprint import Fingerprint, values_equal


@dataclass
class VerifyReport:
    reproduced: bool
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rerun: ResultRecord | None = None

    def explain(self) -> str:
        head = "reproduced: every fold's predictions match" if self.reproduced else "NOT reproduced"
        lines = [head]
        lines.extend(f"problem: {problem}" for problem in self.problems)
        lines.extend(f"note: {note}" for note in self.notes)
        return "\n".join(lines)


def verify_record(
    record: ResultRecord,
    *,
    data_roots: Mapping[str, str | Path] | None = None,
    registry: Registry | None = None,
) -> VerifyReport:
    """Rerun the record's spec and compare it fold by fold; `registry` resolves components registered locally."""
    if not record.folds:
        return VerifyReport(reproduced=False, problems=["the record holds no fold record, so there is nothing to reproduce"])
    spec = resolve_spec(record.spec, registry=registry)
    stored = Fingerprint.from_dict(record.fingerprint)
    rerun = run(spec, data_roots=data_roots, registry=registry)
    fresh = Fingerprint.from_dict(rerun.fingerprint)
    report = VerifyReport(reproduced=True, rerun=rerun)

    verdict = compare(stored, fresh)
    if verdict.blocking_differences or verdict.axis_differences:
        report.problems.append("the rerun does not resolve to the same experiment:\n" + verdict.explain())
    if verdict.recorded_differences:
        report.notes.append("recorded differences:\n" + verdict.explain())

    before = {(f.fold_id, f.seed, f.control_seed, f.pair_seed): f for f in record.folds}
    after = {(f.fold_id, f.seed, f.control_seed, f.pair_seed): f for f in rerun.folds}
    if set(before) != set(after):
        report.problems.append(
            f"the rerun produced folds {sorted(set(after) - set(before))[:4]} not in the record and lacks "
            f"{sorted(set(before) - set(after))[:4]}"
        )
    for key in sorted(set(before) & set(after)):
        mismatch = _row_mismatch(before[key].rows, after[key].rows) or _representation_mismatch(
            before[key].representation, after[key].representation
        )
        if mismatch:
            paired = "" if key[3] is None else f", pair seed {key[3]}"
            report.problems.append(
                f"fold {key[0]} (model seed {key[1]}, control seed {key[2]}{paired}): {mismatch}"
            )
    if record.summary.get("value") != rerun.summary.get("value"):
        report.problems.append(
            f"headline value {record.summary.get('value')} became {rerun.summary.get('value')}"
        )
    report.problems.extend(_control_mismatches(record.controls, rerun.controls))
    report.reproduced = not report.problems
    return report


def _control_mismatches(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    """Each control's fields compared exactly, and a control arm's folds row by row, keyed by
    (control id, fold_id, seed, control_seed, pair_seed)."""
    problems = []
    if set(stored) != set(fresh):
        problems.append(f"the record holds controls {sorted(stored)} and the rerun {sorted(fresh)}")
    for cid in sorted(set(stored) & set(fresh)):
        before, after = stored[cid], fresh[cid]
        for name in sorted((set(before) | set(after)) - {"folds", "summary"}):
            if not values_equal(jsonable(before.get(name)), jsonable(after.get(name))):
                problems.append(f"control {cid}: {name} {before.get(name)!r} became {after.get(name)!r}")
        old = {(cid, f.fold_id, f.seed, f.control_seed, f.pair_seed): f for f in before.get("folds") or []}
        new = {(cid, f.fold_id, f.seed, f.control_seed, f.pair_seed): f for f in after.get("folds") or []}
        if set(old) != set(new):
            problems.append(
                f"control {cid}: the rerun produced arm folds {sorted(set(new) - set(old))[:4]} not in the record "
                f"and lacks {sorted(set(old) - set(new))[:4]}"
            )
        for key in sorted(set(old) & set(new)):
            mismatch = _row_mismatch(old[key].rows, new[key].rows) or _representation_mismatch(
                old[key].representation, new[key].representation
            )
            if mismatch:
                paired = "" if key[4] is None else f", pair seed {key[4]}"
                problems.append(
                    f"control {cid} fold {key[1]} (model seed {key[2]}, draw {key[3]}{paired}): {mismatch}"
                )
        value_before = (before.get("summary") or {}).get("value")
        value_after = (after.get("summary") or {}).get("value")
        if value_before != value_after:
            problems.append(f"control {cid}: value {value_before} became {value_after}")
    return problems


def _representation_mismatch(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> str | None:
    """What a fold-fitted step fitted, compared exactly, section by section."""
    for section in sorted(set(stored) | set(fresh)):
        if not values_equal(jsonable(stored.get(section)), jsonable(fresh.get(section))):
            return (
                f"the representation fitted for {section} differs (record {stored.get(section)!r}, rerun "
                f"{fresh.get(section)!r})"
            )
    return None


def _row_mismatch(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> str | None:
    for column in sorted(set(stored) | set(fresh)):
        a, b = stored.get(column), fresh.get(column)
        if a is None and b is None:
            continue
        if a is None or b is None:
            return f"column {column} is present on one side only"
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return f"column {column} has shape {a.shape} in the record and {b.shape} in the rerun"
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            if not np.array_equal(a.astype(float), b.astype(float), equal_nan=True):
                return f"column {column} differs in {int(np.sum(a.astype(float) != b.astype(float)))} place(s)"
        elif not np.array_equal(a, b):
            return f"column {column} differs in {int(np.sum(a != b))} place(s)"
    return None
