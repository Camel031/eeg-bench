"""The dashboard payload: what the page shows, built from saved records without refitting anything.

Grouping, per-field differences, headline differences and paired intervals all
come from the comparison engine (`compare` and `compare_records`), so the page
can never call two records comparable that `eegbench compare` would refuse.
"""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from eegbench import __version__
from eegbench.compare_records import PairReport, compare_records
from eegbench.errors import EegBenchRefusal, RecordError
from eegbench.record import FoldRecord, ResultRecord, jsonable
from eegbench.registry import REGISTRY, Registry
from eegbench.spec import Comparison, Fingerprint, compare
from eegbench.spec.fingerprint import values_equal
from eegbench.spec.resolve import MISSING

FORMAT = "eegbench-dashboard"
VERSION = 1
SCORE_BINS = 20
KEY_NAMES = ("run", "experiment", "tier1", "tier2", "tier3")


def collect_records(paths: Sequence[Path]) -> tuple[list[tuple[Path, ResultRecord]], list[tuple[Path, str]]]:
    """The records under the given files and directories, each file once, and the files that did not load.

    A directory contributes its own `*.json` files in name order, not those of
    its subdirectories. A path that does not exist is refused.
    """
    files: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if not path.exists():
            raise RecordError(f"{path} does not exist")
        candidates = sorted(item for item in path.glob("*.json") if item.is_file()) if path.is_dir() else [path]
        for candidate in candidates:
            key = candidate.resolve()
            if key not in seen:
                seen.add(key)
                files.append(candidate)
    loaded: list[tuple[Path, ResultRecord]] = []
    unreadable: list[tuple[Path, str]] = []
    for file in files:
        try:
            loaded.append((file, ResultRecord.load(file)))
        except EegBenchRefusal as error:
            unreadable.append((file, str(error)))
    return loaded, unreadable


def build_payload(
    loaded: Sequence[tuple[Path, ResultRecord]],
    *,
    sources: Sequence[str] = (),
    unreadable: Sequence[tuple[Path, str]] = (),
    paired_n: int = 2000,
    paired_seed: int = 0,
    registry: Registry | None = None,
) -> dict[str, Any]:
    """Everything the page draws, as plain JSON values; see the template for how each part is shown."""
    registry = registry or REGISTRY
    records = [record for _, record in loaded]
    names = [path.name for path, _ in loaded]
    ids = [f"r{position}" for position in range(1, len(records) + 1)]
    report = compare_records(records, names, paired_n=paired_n, paired_seed=paired_seed, registry=registry)
    fingerprints = [Fingerprint.from_dict(record.fingerprint) for record in records]

    group_of: dict[int, str] = {}
    groups: list[dict[str, Any]] = []
    for position, members in enumerate(report.groups, start=1):
        group_id = f"G{position}"
        for member in members:
            group_of[member] = group_id
        groups.append({
            "id": group_id,
            "members": [ids[member] for member in members],
            "common_ground": _common_ground([fingerprints[member] for member in members]),
        })

    comparisons: dict[tuple[int, int], Comparison] = {}
    pairs: list[dict[str, Any]] = []
    for (left, right), pair_report in zip(combinations(range(len(records)), 2), report.pairs, strict=True):
        comparison = compare(fingerprints[left], fingerprints[right], registry=registry)
        comparisons[(left, right)] = comparison
        pairs.append(_pair(ids[left], ids[right], comparison, pair_report))

    return {
        "format": FORMAT,
        "version": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "eegbench": __version__,
        "sources": [str(source) for source in sources],
        "unreadable": [{"path": str(path), "reason": reason} for path, reason in unreadable],
        "records": [
            _record(ids[position], path, record, group_of[position], registry)
            for position, (path, record) in enumerate(loaded)
        ],
        "groups": groups,
        "pairs": pairs,
        "clashes": list(report.clashes),
        "without_folds": [ids[position] for position, record in enumerate(records) if not record.folds],
        "sweeps": _sweeps(report.groups, ids, fingerprints, comparisons),
    }


def _record(record_id: str, path: Path, record: ResultRecord, group: str, registry: Registry) -> dict[str, Any]:
    run_section = record.spec.get("run", {})
    task_id = record.spec.get("task", {}).get("id")
    higher_is_better: bool | None = None
    chance: float | None = None
    folds: list[dict[str, Any]] = [_fold(fold, None) for fold in record.folds]
    unavailable: str | None = None
    try:
        task = _task(record, registry)
        higher_is_better = bool(task.higher_is_better)
        if record.folds:
            chance = jsonable(float(task.chance_level(task.unit_table(record.folds))))
            folds = [_fold(fold, cell) for fold, cell in zip(record.folds, task.fold_values(record.folds), strict=True)]
    except EegBenchRefusal as refusal:
        unavailable = f"per-fold values and chance cannot be rebuilt from this record ({refusal})"
    return {
        "id": record_id,
        "file": path.name,
        "path": str(path),
        "name": run_section.get("name"),
        "description": run_section.get("description"),
        "group": group,
        "keys": {name: record.fingerprint.get(name) for name in KEY_NAMES},
        "fields": jsonable(dict(record.fingerprint["fields"])),
        "tiers": dict(record.fingerprint["tiers"]),
        "task": {
            "id": task_id,
            "family": record.derived.get("task_family"),
            "metric": record.summary.get("metric"),
            "higher_is_better": higher_is_better,
            "chance": chance,
        },
        "summary": jsonable(dict(record.summary)),
        "statistics": jsonable(dict(record.statistics)),
        "derived": jsonable(dict(record.derived)),
        "timing": jsonable(dict(record.timing)),
        "environment": jsonable(dict(record.environment)),
        "warnings": [str(warning) for warning in record.warnings],
        "stream_orders": jsonable(dict(record.stream_orders)),
        "recordings": [
            {"subject_id": row.get("subject_id"), "session_id": row.get("session_id")}
            for row in record.data.get("recordings", [])
        ],
        "protocol": jsonable(dict(record.spec.get("protocol", {}))),
        "task_spec": jsonable(dict(record.spec.get("task", {}))),
        "folds": folds,
        "unavailable": unavailable,
        "controls": _controls(record),
    }


def _controls(record: ResultRecord) -> dict[str, Any]:
    """Each enabled control's record block without its fold records, which only verify and rescoring read."""
    return {
        str(cid): {str(key): jsonable(value) for key, value in dict(block).items() if key != "folds"}
        for cid, block in record.controls.items()
    }


def _task(record: ResultRecord, registry: Registry) -> Any:
    params = {key: value for key, value in record.spec["task"].items() if key != "id"}
    task = registry.build("task", record.spec["task"]["id"], params)
    task.adopt_record_context(record.derived)
    return task


def _fold(fold: FoldRecord, cell: dict[str, Any] | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "fold_id": fold.fold_id,
        "run": None if cell is None else cell["run"],
        "seed": int(fold.seed),
        "control_seed": None if fold.control_seed is None else int(fold.control_seed),
        "kind": fold.kind,
        "train": jsonable(fold.train),
        "test": jsonable(fold.test),
        "meta": jsonable(fold.meta),
        "fit_seconds": jsonable(float(fold.fit_seconds)),
        "value": None if cell is None else cell["value"],
        "n_units": None if cell is None else cell["n_units"],
    }
    if fold.kind == "verification":
        entry.update(_score_histogram(fold))
    return entry


def _score_histogram(fold: FoldRecord) -> dict[str, Any]:
    """Genuine and impostor score counts on shared bins over this fold's finite scores."""
    scores = np.asarray(fold.rows["score"], dtype=float)
    genuine = np.asarray(fold.rows["is_genuine"], dtype=bool)
    finite = np.isfinite(scores)
    low, high = (float(scores[finite].min()), float(scores[finite].max())) if finite.any() else (0.0, 1.0)
    if low == high:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, SCORE_BINS + 1)
    genuine_counts, _ = np.histogram(scores[finite & genuine], bins=edges)
    impostor_counts, _ = np.histogram(scores[finite & ~genuine], bins=edges)
    return {
        "n_genuine": int(genuine.sum()),
        "n_impostor": int((~genuine).sum()),
        "scores": {"edges": edges.tolist(), "genuine": genuine_counts.tolist(), "impostor": impostor_counts.tolist()},
    }


def _pair(left: str, right: str, comparison: Comparison, report: PairReport) -> dict[str, Any]:
    differences: list[dict[str, Any]] = []
    buckets = (
        ("blocking", comparison.blocking_differences),
        ("axis", comparison.axis_differences),
        ("recorded", comparison.recorded_differences),
    )
    for kind, paths in buckets:
        for path in paths:
            left_value, right_value = comparison.details[path]
            differences.append({
                "path": path,
                "kind": kind,
                "left": None if left_value is MISSING else jsonable(left_value),
                "right": None if right_value is MISSING else jsonable(right_value),
                "left_set": left_value is not MISSING,
                "right_set": right_value is not MISSING,
            })
    return {
        "left": left,
        "right": right,
        "comparable": comparison.comparable,
        "differences": differences,
        "notes": list(dict.fromkeys([*comparison.notes, *report.notes])),
        "difference": jsonable(report.difference),
        "run_differences": jsonable(dict(report.run_differences)),
        "paired": jsonable(report.paired),
        "paired_reason": report.paired_reason,
    }


def _common_ground(fingerprints: Sequence[Fingerprint]) -> dict[str, Any]:
    """The tier-1 fields every member records with the same value."""
    first = fingerprints[0]
    return {
        path: jsonable(value)
        for path, value in first.fields.items()
        if all(
            fingerprint.tiers.get(path) == 1 and path in fingerprint.fields and values_equal(fingerprint.fields[path], value)
            for fingerprint in fingerprints
        )
    }


def _sweeps(
    groups: Sequence[Sequence[int]],
    ids: Sequence[str],
    fingerprints: Sequence[Fingerprint],
    comparisons: dict[tuple[int, int], Comparison],
) -> list[dict[str, Any]]:
    """For each group of two or more, the tier-2 fields that move between its members, derived fields left out."""
    sweeps: list[dict[str, Any]] = []
    for position, members in enumerate(groups, start=1):
        if len(members) < 2:
            continue
        paths = sorted({
            path
            for left, right in combinations(sorted(members), 2)
            for path in comparisons[(left, right)].axis_differences
            if not path.startswith("derived.")
        })
        if not paths:
            continue
        axes = [
            {
                "path": path,
                "values": {ids[m]: jsonable(fingerprints[m].fields[path]) for m in members if path in fingerprints[m].fields},
                "unset": [ids[m] for m in members if path not in fingerprints[m].fields],
            }
            for path in paths
        ]
        sweeps.append({"group": f"G{position}", "axes": axes})
    return sweeps
