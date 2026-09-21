"""Rerun a saved record and check that it reproduces, unit by unit.

The comparison engine can say that two records claim to be the same run. This
checks the claim: it resolves the record's own spec, runs it again on this
machine, and compares every fold's predictions, not only the headline number.
A difference in code or package versions is reported first, because that is
the most likely explanation when the numbers move.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from eegbench.record import ResultRecord
from eegbench.runner import run
from eegbench.spec import resolve_spec
from eegbench.spec.compare import compare
from eegbench.spec.fingerprint import Fingerprint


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


def verify_record(record: ResultRecord, *, data_roots: Mapping[str, str | Path] | None = None) -> VerifyReport:
    if not record.folds:
        return VerifyReport(reproduced=False, problems=["the record holds no fold record, so there is nothing to reproduce"])
    spec = resolve_spec(record.spec)
    stored = Fingerprint.from_dict(record.fingerprint)
    rerun = run(spec, data_roots=data_roots)
    fresh = Fingerprint.from_dict(rerun.fingerprint)
    report = VerifyReport(reproduced=True, rerun=rerun)

    verdict = compare(stored, fresh)
    if verdict.blocking_differences or verdict.axis_differences:
        report.problems.append("the rerun does not resolve to the same experiment:\n" + verdict.explain())
    if verdict.recorded_differences:
        report.notes.append("recorded differences:\n" + verdict.explain())

    before = {(f.fold_id, f.seed, f.control_seed): f for f in record.folds}
    after = {(f.fold_id, f.seed, f.control_seed): f for f in rerun.folds}
    if set(before) != set(after):
        report.problems.append(
            f"the rerun produced folds {sorted(set(after) - set(before))[:4]} not in the record and lacks "
            f"{sorted(set(before) - set(after))[:4]}"
        )
    for key in sorted(set(before) & set(after)):
        mismatch = _row_mismatch(before[key].rows, after[key].rows)
        if mismatch:
            report.problems.append(f"fold {key[0]} (model seed {key[1]}, control seed {key[2]}): {mismatch}")
    if record.summary.get("value") != rerun.summary.get("value"):
        report.problems.append(
            f"headline value {record.summary.get('value')} became {rerun.summary.get('value')}"
        )
    report.reproduced = not report.problems
    return report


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
