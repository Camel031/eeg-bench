"""What a submission would do, answered before anything is submitted.

The page sends a spec and, when a field was given more than one value, the
axes those values form. `expand` turns that into one spec per point; `check`
resolves every point and says, for each, whether it would run, whether the
results directory already holds a record of exactly that run, or whether the
pipeline refuses it and why, and which comparability group it would join.

Nothing here runs an experiment or reads the data. A point is resolved, which
fills defaults, checks types, builds each component once and computes the
spec's fingerprint; the data manifest, which needs the recordings, is not part
of it. So a refusal that only the data can reveal (a missing recording, a
session a protocol needs) still arrives later, as the job's own refusal.

So the key a point carries, `spec_key`, is the hash of the spec alone, while a
record's fingerprint is that spec plus its data manifest. The two are never
equal, which is why the key is not called a fingerprint: a record is matched
by rebuilding its fingerprint without the `data.` fields, and a point that
already has a record reports that record's own fingerprint as well, the one
written inside the record and in its file name. Two points that differ only in
a tier 3 field (a seed, the run name) share a comparability group; a tier 1
difference makes a new one.

A check with axes is checking what `eegbench sweep` would run, because that is
how the page submits more than one point. A sweep declares every swept common
ground field to be the axis under test, by writing `comparability.tiers` into
each generated spec, and that declaration is part of the spec, so it is part of
the fingerprint. The same move is applied here before a point is resolved;
without it no point would ever match the record the sweep itself wrote. The
group each point reports is still the one it has before the move, so the page
can say that changing a tier 1 field starts a new comparability group.

`admit` is the gate both of the service's spec routes pass through, the check
and the submission, so that what a check says would run is what a submission
runs. It is here rather than in the routes because the rules are about specs:
what a page may not send, and how many points it may ask for at once.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from eegbench.errors import EegBenchRefusal, SpecError
from eegbench.logs import get_logger
from eegbench.registry import Registry
from eegbench.serve.catalog import LOCKED_PATHS, dataset_refusal, sweepable_path
from eegbench.spec.fingerprint import Fingerprint, build_fingerprint
from eegbench.spec.resolve import DEFAULT_TIERS, default_tier, resolve_spec

log = get_logger("serve")

MODES = ("grid", "paired")

DEFAULT_LIMIT = 200
"""How many points a check expands before it asks the person to confirm."""

RUNNABLE = "runnable"
EXISTS = "exists"
REFUSED = "refused"


def admit(
    spec: Mapping[str, Any],
    axes: Sequence[Mapping[str, Any]],
    mode: str = "grid",
    *,
    limit: int = DEFAULT_LIMIT,
    refuse_over_limit: bool = False,
    registry: Registry | None = None,
) -> dict[str, Any]:
    """The one gate a submission passes, whether the page is checking it or queueing it.

    Both routes judge a spec here, so a check and a submission can never
    disagree about what the service will run: a spec that names a file to
    extend is refused, a spec that sets a field the service sets itself is
    refused, a spec that names a dataset this service cannot run is refused,
    every axis is checked, and an expansion larger than the limit is
    refused outright for a submission and reported for a check, whose whole
    purpose is to report. The page is not asked and is not believed: it can
    send whatever it likes, and this decides.

    The answer carries the spec and the axes as the caller should use them from
    here on: the spec is a deep copy, so nothing the caller does reaches the
    request body, and the axes are the checked ones.
    """
    prepared = _axes(axes)
    wanted = _mode(mode)
    ceiling = _limit(limit)
    base = _base_spec(spec)
    _datasets_this_service_runs(base, prepared, registry)
    total = _point_count(prepared, wanted)
    message = ""
    if total > ceiling:
        message = f"this expansion has {total} points and the limit is {ceiling}; narrow an axis or raise the limit"
        if refuse_over_limit:
            raise SpecError(message)
    return {
        "spec": base,
        "axes": prepared,
        "mode": wanted,
        "limit": ceiling,
        "points_total": total,
        "over_limit": total > ceiling,
        "message": message,
    }


def expand(
    spec: Mapping[str, Any],
    axes: Sequence[Mapping[str, Any]],
    mode: str = "grid",
) -> list[dict[str, Any]]:
    """One spec per point: the axis values written into a deep copy at their dotted paths."""
    return [point["spec"] for point in _points(spec, axes, mode)]


def check(
    spec: Mapping[str, Any],
    axes: Sequence[Mapping[str, Any]],
    *,
    results_dir: Path,
    mode: str = "grid",
    limit: int = DEFAULT_LIMIT,
    registry: Registry | None = None,
) -> dict[str, Any]:
    """Every point's verdict: runnable, already in the results directory, or refused.

    A point carries `spec_key` and `experiment_key`, the hashes of the spec by
    itself. They are deliberately not called fingerprints: a record's
    fingerprint also covers the data manifest, which a check never reads, so
    neither key ever equals the fingerprint of the record the point would
    write. Hashing the spec alone is what lets a point that has never been
    planned be compared with what is already on disk. A point whose record is
    already there also carries `record_fingerprint`, which is that record's own
    fingerprint, the string the record and its file name show.
    """
    admitted = admit(spec, axes, mode, limit=limit, registry=registry)  # the same gate a submission passes
    answer: dict[str, Any] = {
        "mode": admitted["mode"],
        "points_total": admitted["points_total"],
        "limit": admitted["limit"],
        "over_limit": admitted["over_limit"],
        "message": admitted["message"],
        "counts": {RUNNABLE: 0, EXISTS: 0, REFUSED: 0},
        "points": [],
        "groups": [],
    }
    if answer["over_limit"]:
        return answer

    points = _points(spec, axes, mode)
    records = _records_by_spec_key(Path(results_dir)) if points else {}
    groups: dict[str, list[int]] = {}
    for index, point in enumerate(points):
        entry = _verdict(index, point, records, registry)
        answer["points"].append(entry)
        answer["counts"][entry["status"]] += 1
        if entry["group"] is not None:
            groups.setdefault(entry["group"], []).append(index)
    answer["groups"] = [{"key": key, "points": members} for key, members in groups.items()]
    return answer


def _verdict(
    index: int,
    point: dict[str, Any],
    records: Mapping[str, Mapping[str, str | None]],
    registry: Registry | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "index": index,
        "label": point["label"],
        "overrides": point["overrides"],
        "status": REFUSED,
        "reason": None,
        "name": None,
        "spec_key": None,
        "experiment_key": None,
        "group": None,
        "record": None,
        "record_fingerprint": None,
    }
    moves: Mapping[str, int] = point["tier_moves"]
    try:
        resolved = resolve_spec(_with_tier_moves(point["spec"], moves), registry=registry)
    except EegBenchRefusal as refusal:
        entry["reason"] = str(refusal)
        return entry
    fingerprint = resolved.fingerprint
    entry.update(
        name=resolved.name,
        spec_key=fingerprint.run,
        experiment_key=fingerprint.experiment,
        group=_group_before_moves(fingerprint, moves),
    )
    existing = records.get(fingerprint.run)
    if existing is not None:
        entry["status"] = EXISTS
        entry["record"] = existing["file"]
        entry["record_fingerprint"] = existing["fingerprint"]
    else:
        entry["status"] = RUNNABLE
    return entry


def _points(
    spec: Mapping[str, Any],
    axes: Sequence[Mapping[str, Any]],
    mode: str,
) -> list[dict[str, Any]]:
    base = _base_spec(spec)
    prepared = _axes(axes)
    wanted = _mode(mode)
    moves = _tier_moves(base, [axis["path"] for axis in prepared])
    out: list[dict[str, Any]] = []
    for values in _combinations(prepared, wanted):
        overrides = {axis["path"]: value for axis, value in zip(prepared, values)}
        written = copy.deepcopy(base)
        for path, value in overrides.items():
            _set(written, path, value)
        out.append(
            {"label": _label(overrides), "overrides": overrides, "spec": written, "tier_moves": moves}
        )
    return out


def _tier_moves(base: Mapping[str, Any], paths: Sequence[str]) -> dict[str, int]:
    """The tier moves `eegbench sweep` writes into every spec it generates.

    Sweeping a field that is common ground only makes sense if the sweep says
    so, so the sweep moves every swept tier 1 path to tier 2, unless the base
    spec already gives that path a tier of its own. This mirrors
    `eegbench.sweep._points`; a check that did not mirror it would compute a
    run key no swept record can carry.
    """
    declared = _declared_tiers(base)
    return {
        path: 2
        for path in paths
        if path.split(".", 1)[0] in DEFAULT_TIERS and default_tier(path) == 1 and path not in declared
    }


def _declared_tiers(base: Mapping[str, Any]) -> dict[str, Any]:
    comparability = base.get("comparability")
    if comparability is None:
        return {}
    if not isinstance(comparability, Mapping):
        raise SpecError(
            f"section 'comparability' must be a mapping, got {type(comparability).__name__}"
        )
    written = comparability.get("tiers")
    if written is None:
        return {}
    if not isinstance(written, Mapping):
        raise SpecError("comparability.tiers must be a mapping of field path to tier")
    return {str(path): tier for path, tier in written.items()}


def _with_tier_moves(spec: Mapping[str, Any], moves: Mapping[str, int]) -> dict[str, Any]:
    """The point's spec with the sweep's tier declaration written into it."""
    written = {str(key): value for key, value in spec.items()}
    if not moves:
        return written
    comparability = written.get("comparability")
    section = dict(comparability) if isinstance(comparability, Mapping) else {}
    declared = section.get("tiers")
    tiers = dict(declared) if isinstance(declared, Mapping) else {}
    tiers.update(moves)
    section["tiers"] = tiers
    written["comparability"] = section
    return written


def _group_before_moves(fingerprint: Fingerprint, moves: Mapping[str, int]) -> str:
    """The tier 1 hash the point would have had before the sweep moved its axes.

    The page uses the group to say which points answer the same question, and a
    person who puts three datasets on an axis should be told they are three
    questions, not one. So the move is undone for the group only: the fields the
    declaration itself added are dropped and the moved paths go back to tier 1,
    which gives exactly the hash a plain resolve of that point gives.
    """
    if not moves:
        return fingerprint.tier1
    added = {f"comparability.tiers.{path}" for path in moves}
    fields = {path: value for path, value in fingerprint.fields.items() if path not in added}
    tiers = dict(fingerprint.tiers)
    tiers.update({path: 1 for path in moves})
    return build_fingerprint(fields, {path: tiers[path] for path in fields}).tier1


def _base_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The spec the service will work from, refused when it sets something only the service decides.

    Two things a spec may carry are the service's to decide and not the page's
    to send. `extends` names a file on this machine, and a service that read it
    would run, fingerprint and publish whatever that file happens to hold. The
    locked paths name where the run caches, where it saves and where it looks
    for data, which the service sets itself, and execution.num_workers, which it
    holds at 0 because DataLoader workers are processes of their own that the
    service's cap on execution.n_jobs does not count. Both are refused rather
    than quietly dropped, so a person is told why their spec was not run instead
    of finding that the service ran something else.
    """
    if not isinstance(spec, Mapping):
        raise SpecError(f"a spec must be a mapping, got {type(spec).__name__}")
    if "extends" in spec:
        raise SpecError(
            "a spec sent to the service may not use extends; send the merged spec, since the service does not "
            "read files the page names"
        )
    locked = [path for path in sorted(LOCKED_PATHS) if _holds(spec, path)]
    if locked:
        raise SpecError(
            f"a spec sent to the service may not set {', '.join(locked)}; the service sets these itself, and "
            "they are not the page's to send"
        )
    return {str(key): copy.deepcopy(value) for key, value in spec.items()}


def _datasets_this_service_runs(
    base: Mapping[str, Any], axes: Sequence[Mapping[str, Any]], registry: Registry | None = None
) -> None:
    """Refuse a spec, or an axis value, naming a dataset this service cannot run.

    The catalog says which datasets the service can run and why the others are
    not on the list, and this is the gate that holds a request to the same
    answer, so that the catalog is a description of the service and not a
    promise the page has to keep. Without it the page offers the dataset, the
    check calls the spec runnable, and only the run refuses it, with a message
    naming two remedies nobody at a page can carry out.

    Every dataset a submission could reach is judged, the base spec's and every
    value of an axis that names `dataset.id`, because a sweep that puts three
    datasets on an axis submits all three at once.
    """
    for dataset_id in _named_datasets(base, axes):
        refusal = dataset_refusal(dataset_id, registry)
        if refusal is not None:
            raise SpecError(refusal)


def _named_datasets(base: Mapping[str, Any], axes: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every dataset id this submission could run, written as a section id or as an axis value."""
    found: list[str] = []
    section = base.get("dataset")
    if isinstance(section, str):
        found.append(section)
    elif isinstance(section, Mapping) and isinstance(section.get("id"), str):
        found.append(str(section["id"]))
    for axis in axes:
        if axis.get("path") == "dataset.id":
            found.extend(str(value) for value in axis.get("values", ()) if isinstance(value, str))
    return list(dict.fromkeys(found))


def _holds(spec: Mapping[str, Any], dotted: str) -> bool:
    """Whether the spec writes this dotted path at all, whatever value it gives it."""
    current: Any = spec
    parts = dotted.split(".")
    for key in parts[:-1]:
        if not isinstance(current, Mapping) or key not in current:
            return False
        current = current[key]
    return isinstance(current, Mapping) and parts[-1] in current


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise SpecError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
    return mode


def _limit(limit: Any) -> int:
    """A whole number of points, at least one; a query parameter arrives as text."""
    if isinstance(limit, bool):
        raise SpecError(f"limit must be a whole number of points, got {limit!r}")
    if isinstance(limit, str):
        text = limit.strip()
        if not text.isdigit():
            raise SpecError(f"limit must be a whole number of points, got {limit!r}")
        value = int(text)
    elif isinstance(limit, int):
        value = limit
    else:
        raise SpecError(f"limit must be a whole number of points, got {limit!r}")
    if value < 1:
        raise SpecError(f"limit must be at least 1 point, got {limit!r}")
    return value


def _axes(axes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every axis checked: a dotted path a sweep may name, and at least one value."""
    if not isinstance(axes, (list, tuple)):
        raise SpecError(
            f"axes must be a list, each entry naming a path and its values, got {type(axes).__name__}"
        )
    prepared: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, axis in enumerate(axes):
        if not isinstance(axis, Mapping):
            raise SpecError(f"axis {position} must be a mapping with path and values, got {type(axis).__name__}")
        unknown = sorted(set(map(str, axis)) - {"path", "values"})
        if unknown:
            raise SpecError(f"axis {position} does not declare {', '.join(unknown)}; declared keys are path, values")
        path = axis.get("path")
        if not isinstance(path, str) or not path.strip():
            raise SpecError(f"axis {position} must name a field with path, got {path!r}")
        path = path.strip()
        if "." not in path:
            raise SpecError(f"axis '{path}' must name a field inside a section, such as model.n_estimators")
        if path in seen:
            raise SpecError(f"axis '{path}' is given twice; list every path once")
        if not sweepable_path(path):
            raise SpecError(
                f"axis '{path}' names a section that cannot be swept; the run name identifies a sweep's "
                "records, execution settings describe the machine, and preprocessing is a list of steps"
            )
        values = axis.get("values")
        if not isinstance(values, (list, tuple)) or not values:
            raise SpecError(f"axis '{path}' must list at least one value")
        try:
            json.dumps(list(values), allow_nan=False)
        except (TypeError, ValueError):
            raise SpecError(
                f"axis '{path}' lists a value that is not a finite number, a string, a list or a mapping"
            ) from None
        seen.add(path)
        prepared.append({"path": path, "values": [copy.deepcopy(value) for value in values]})
    return prepared


def _combinations(axes: Sequence[Mapping[str, Any]], mode: str) -> list[tuple[Any, ...]]:
    if not axes:
        return [()]
    if mode == "paired":
        _paired_length(axes)
        return [tuple(values) for values in zip(*(axis["values"] for axis in axes))]
    out: list[tuple[Any, ...]] = [()]
    for axis in axes:
        out = [(*so_far, value) for so_far in out for value in axis["values"]]
    return out


def _paired_length(axes: Sequence[Mapping[str, Any]]) -> int:
    lengths = {len(axis["values"]) for axis in axes}
    if len(lengths) != 1:
        written = ", ".join(f"{axis['path']} ({len(axis['values'])})" for axis in axes)
        raise SpecError(
            f"a paired check needs every axis to list the same number of values; got {written}"
        )
    return lengths.pop()


def _point_count(axes: Sequence[Mapping[str, Any]], mode: str) -> int:
    if not axes:
        return 1
    if mode == "paired":
        return _paired_length(axes)
    total = 1
    for axis in axes:
        total *= len(axis["values"])
    return total


def _label(overrides: Mapping[str, Any]) -> str:
    if not overrides:
        return "base"
    return ", ".join(f"{path}={json.dumps(value)}" for path, value in overrides.items())


def _set(spec: dict[str, Any], dotted: str, value: Any) -> None:
    """Write a value at a dotted path, the way a sweep axis does."""
    parts = dotted.split(".")
    section = parts[0]
    current = spec.get(section)
    if isinstance(current, str):
        current = {"id": current}
    if current is None:
        current = {}
    if not isinstance(current, dict):
        raise SpecError(
            f"axis '{dotted}' names a field inside '{section}', which is a {type(current).__name__}; "
            "an axis can only name fields of mappings"
        )
    spec[section] = current
    for key in parts[1:-1]:
        nested = current.get(key)
        if nested is None:
            nested = {}
        if not isinstance(nested, dict):
            raise SpecError(f"axis '{dotted}' goes through {key}, which is not a mapping")
        current[key] = nested
        current = nested
    current[parts[-1]] = copy.deepcopy(value)


def _records_by_spec_key(results_dir: Path) -> dict[str, dict[str, str | None]]:
    """Spec key to file name and own fingerprint, for every record in the directory.

    The key is what a spec alone hashes to, its data manifest left out, so it
    can be compared with a point that has not been planned. The fingerprint
    kept beside it is the record's whole one, which is what the record and its
    file name show. A file that does not read as a record is skipped: the
    dashboard is where a broken record is reported, not here.
    """
    out: dict[str, dict[str, str | None]] = {}
    try:
        if not results_dir.is_dir():
            return out
        paths = sorted(results_dir.glob("*.json"))
    except OSError as error:
        log.debug("results directory %s cannot be listed: %s", results_dir, error)
        return out
    for path in paths:
        found = _record_keys(path)
        if found is not None:
            out.setdefault(found[0], {"file": path.name, "fingerprint": found[1]})
    return out


def _record_keys(path: Path) -> tuple[str, str | None] | None:
    """This record's spec key and its own fingerprint, or None when the file is not a record."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        log.debug("%s is not readable as a record: %s", path.name, error)
        return None
    fingerprint = payload.get("fingerprint") if isinstance(payload, Mapping) else None
    if not isinstance(fingerprint, Mapping):
        return None
    fields, tiers = fingerprint.get("fields"), fingerprint.get("tiers")
    if not isinstance(fields, Mapping) or not isinstance(tiers, Mapping):
        return None
    kept = {str(key): value for key, value in fields.items() if not str(key).startswith("data.")}
    keep_tiers = {path_: tier for path_, tier in tiers.items() if str(path_) in kept}
    try:
        spec_key = build_fingerprint(kept, keep_tiers).run
    except (TypeError, ValueError) as error:
        log.debug("%s does not rebuild its fingerprint: %s", path.name, error)
        return None
    own = fingerprint.get("run")
    return spec_key, own if isinstance(own, str) else None
