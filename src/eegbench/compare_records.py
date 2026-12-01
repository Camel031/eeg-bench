"""Comparing result records.

The source pipeline kept a hand-written list of numbers that should be equal
(verify.py) and checked it after the fact. This covers the part of that job a
system can own:

- Records are grouped by common ground, which includes the data manifest, with
  the same pairwise rule the comparison engine uses, so a group and a pair can
  never disagree.
- Inside a group each pair shows its axis differences and the numbers. A
  difference of headline values is reported only when both records hold fold
  records and ran the same seeds (model, control and pair seeds); per-run
  differences are listed then too.
- A clash is two records with the same experiment key, the same data and the
  same seeds, both holding folds, and different numbers.
- A paired interval is offered only when both sides score the same units under
  the same seeds; otherwise the report says why it was not computed.
- A record without folds has no numbers to compare; the comparison says so and
  counts as unfinished.
- Hardware and timing are recorded, not hashed. A hardware difference is
  noted; timing is not, since every pair of runs differs in timing. Checksums
  taken from a persistent hash cache are noted too.

What it does not cover is declaring that two differently written settings are
meant to be equal, and tracing slides back to records; neither is implemented yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from eegbench.errors import EegBenchRefusal
from eegbench.logs import get_logger
from eegbench.record import ResultRecord
from eegbench.registry import REGISTRY, Registry
from eegbench.spec.compare import compare, group_by_common_ground
from eegbench.spec.fingerprint import Fingerprint, values_equal
from eegbench.statistics import paired_bootstrap

log = get_logger("compare")


@dataclass
class PairReport:
    left: str
    right: str
    comparable: bool
    explanation: str
    difference: float | None = None
    run_differences: dict[str, float] = field(default_factory=dict)
    paired: dict[str, Any] | None = None
    paired_reason: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class RecordComparison:
    names: list[str]
    groups: list[list[int]]
    pairs: list[PairReport] = field(default_factory=list)
    clashes: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)

    @property
    def all_comparable(self) -> bool:
        return len(self.groups) <= 1

    def explain(self) -> str:
        lines = [f"{len(self.names)} record(s) in {len(self.groups)} comparability group(s)"]
        for position, members in enumerate(self.groups, start=1):
            lines.append(f"group {position}: {', '.join(self.names[i] for i in members)}")
        if self.empty:
            lines.append(f"without fold records, so without numbers: {', '.join(self.empty)}")
        for pair in self.pairs:
            lines.append("")
            lines.append(f"{pair.left} vs {pair.right}")
            lines.extend(f"  {line}" for line in pair.explanation.splitlines())
            if pair.difference is not None:
                lines.append(f"  difference in the headline value: {pair.difference:+.4f}")
            for run, value in pair.run_differences.items():
                lines.append(f"    {run}: {value:+.4f}")
            if pair.paired is not None:
                low, high = pair.paired["interval"]
                lines.append(
                    f"  paired {pair.paired['confidence']:.0%} interval for the difference: "
                    f"[{low:+.4f}, {high:+.4f}] over {pair.paired['n']} subject resamples"
                )
            elif pair.paired_reason:
                lines.append(f"  no paired interval: {pair.paired_reason}")
            lines.extend(f"  note: {note}" for note in pair.notes)
        for clash in self.clashes:
            lines.append("")
            lines.append(f"CLASH: {clash}")
        return "\n".join(lines)


def compare_records(
    records: Sequence[ResultRecord],
    names: Sequence[str] | None = None,
    *,
    paired_n: int = 2000,
    paired_seed: int = 0,
    confidence: float = 0.95,
    registry: Registry | None = None,
) -> RecordComparison:
    registry = registry or REGISTRY
    names = list(names or [f"record{i + 1}" for i in range(len(records))])
    fingerprints = [Fingerprint.from_dict(record.fingerprint) for record in records]
    report = RecordComparison(
        names=names,
        groups=group_by_common_ground(fingerprints, registry=registry),
        empty=[name for name, record in zip(names, records) if not record.folds],
    )

    for i, j in combinations(range(len(records)), 2):
        verdict = compare(fingerprints[i], fingerprints[j], registry=registry)
        pair = PairReport(left=names[i], right=names[j], comparable=verdict.comparable, explanation=verdict.explain())
        left, right = records[i], records[j]
        if left.environment.get("hardware") != right.environment.get("hardware"):
            pair.notes.append("the records were produced on different hardware; timing differences are expected")
        for name, record in ((names[i], left), (names[j], right)):
            if (record.data or {}).get("checksum_source") == "persistent_cache":
                pair.notes.append(
                    f"{name} took its data checksums from a persistent cache keyed by file path, size, modification "
                    "time, file id and st_ctime, so its data identity rests on those"
                )
        missing_folds = [name for name, record in ((names[i], left), (names[j], right)) if not record.folds]
        for name in missing_folds:
            pair.notes.append(f"{name} holds no fold record, so it has no numbers to compare")
        if verdict.comparable and not missing_folds:
            _numbers(pair, left, right)
            pair.paired, pair.paired_reason = _paired(left, right, registry, paired_n, paired_seed, confidence)
            if (
                fingerprints[i].experiment == fingerprints[j].experiment
                and _same_seeds(left, right)
                and not values_equal(left.summary.get("per_run"), right.summary.get("per_run"))
            ):
                report.clashes.append(
                    f"{names[i]} and {names[j]} are the same experiment on the same data with the same seeds, and "
                    f"report different numbers ({left.summary.get('value')} vs {right.summary.get('value')}); "
                    + _clash_reason(verdict.recorded_differences)
                )
        elif verdict.comparable:
            pair.paired_reason = "a record holds no fold record"
        report.pairs.append(pair)
    return report


def _clash_reason(recorded: Sequence[str]) -> str:
    """What a clash between two records of one experiment can be put down to."""
    if any(path.startswith("environment.") for path in recorded):
        return "their code or package versions differ, see the recorded differences above"
    if recorded:
        shown = ", ".join(recorded[:4]) + (" and more" if len(recorded) > 4 else "")
        return f"they differ only in {shown}, which is recorded as not changing the measurement"
    return "nothing recorded explains it"


def _numbers(pair: PairReport, left: ResultRecord, right: ResultRecord) -> None:
    a, b = left.summary.get("value"), right.summary.get("value")
    if a is None or b is None:
        pair.notes.append("at least one record has an undefined headline value")
        return
    if not _same_seeds(left, right):
        pair.notes.append(
            "the seed lists differ, so the two headline values are not a paired difference and none is reported"
        )
        return
    pair.difference = float(a) - float(b)
    left_runs, right_runs = left.summary.get("per_run") or {}, right.summary.get("per_run") or {}
    for run in sorted(set(left_runs) & set(right_runs)):
        if left_runs[run] is not None and right_runs[run] is not None:
            pair.run_differences[run] = float(left_runs[run]) - float(right_runs[run])


def _same_seeds(left: ResultRecord, right: ResultRecord) -> bool:
    """Whether both records ran the same model, control and pair seeds; a record without pair seeds has none."""
    return all(
        values_equal(left.derived.get(name), right.derived.get(name))
        for name in ("model_seeds", "control_seeds", "pair_seeds")
    )


def _paired(
    left: ResultRecord, right: ResultRecord, registry: Registry, n: int, seed: int, confidence: float
) -> tuple[dict[str, Any] | None, str | None]:
    if left.spec["task"]["id"] != right.spec["task"]["id"]:
        return None, "the two records run different tasks"
    if not _same_seeds(left, right):
        return None, "the seed lists differ, so seeds cannot be paired"
    try:
        task_a = _task_for(left, registry)
        task_b = _task_for(right, registry)
        table_a = task_a.unit_table(left.folds)
        table_b = task_b.unit_table(right.folds)
    except EegBenchRefusal as refusal:
        log.info("no paired interval: %s", refusal)
        return None, f"the records cannot be rebuilt into unit tables ({refusal})"
    if not np.array_equal(table_a.subjects, table_b.subjects):
        return None, "the two records score different subjects"
    if not np.array_equal(np.sort(table_a.extras["unit_keys"]), np.sort(table_b.extras["unit_keys"])):
        return None, "the two records score different units, so their per-unit outcomes cannot be paired"
    return paired_bootstrap((task_a, table_a), (task_b, table_b), n=n, seed=seed, confidence=confidence), None


def _task_for(record: ResultRecord, registry: Registry) -> Any:
    params = {k: v for k, v in record.spec["task"].items() if k != "id"}
    task = registry.build("task", record.spec["task"]["id"], params)
    task.adopt_record_context(record.derived)
    return task
