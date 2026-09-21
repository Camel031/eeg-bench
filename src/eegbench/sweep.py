"""Sweeps: one base spec, several values per axis, one record per combination.

Sweeping a field that is common ground only makes sense if the sweep says so,
so every swept path whose default tier is 1 is moved to tier 2 in each
generated spec, explicitly, where it shows in the resolved spec and the
fingerprint. A sweep is resumable: each combination is planned first, and the
plan's fingerprint includes the data manifest, so a combination is skipped only
when a record of the same run on the same data is already in the results
directory.

Sweep file format:

    spec: base.yaml
    mode: product            # or zip
    axes:
      smoother.alpha: [0.02, 0.05]
      task.coverage.skip_after_boundary_sec: [0, 10, 20, 60]
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from eegbench.errors import SpecError
from eegbench.spec import ResolvedSpec, read_spec_file, resolve_spec
from eegbench.spec.resolve import COMPONENT_SECTIONS, DEFAULT_TIERS, default_tier
from eegbench.spec.yaml_io import load_yaml

MODES = ("product", "zip")


@dataclass(frozen=True)
class SweepPoint:
    label: str
    overrides: Mapping[str, Any]
    spec: ResolvedSpec


def load_sweep(path: str | Path) -> list[SweepPoint]:
    path = Path(path)
    try:
        exists, is_file = path.exists(), path.is_file()
    except (OSError, ValueError) as error:
        raise SpecError(f"{str(path)!r} is not a usable sweep path: {error}") from None
    if not exists:
        raise SpecError(f"sweep file {path} does not exist")
    if not is_file:
        raise SpecError(f"{path} is a directory, not a sweep file")
    payload = load_yaml(path)
    if not isinstance(payload, Mapping):
        raise SpecError(f"{path.name} must be a mapping with spec, axes and mode")
    unknown = sorted(set(payload) - {"spec", "axes", "mode"})
    if unknown:
        raise SpecError(f"{path.name} does not declare {', '.join(unknown)}; declared keys are spec, axes, mode")
    if "spec" not in payload or "axes" not in payload:
        raise SpecError(f"{path.name} needs spec and axes")
    mode = str(payload.get("mode", "product"))
    if mode not in MODES:
        raise SpecError(f"sweep mode must be one of {', '.join(MODES)}")
    axes = payload["axes"]
    if not isinstance(axes, Mapping) or not axes:
        raise SpecError("sweep axes must be a non-empty mapping of dotted path to a list of values")
    for axis, values in axes.items():
        if not isinstance(values, list) or not values:
            raise SpecError(f"sweep axis {axis} must list at least one value")
        if axis == "run" or str(axis).startswith("run."):
            raise SpecError(
                f"sweep axis {axis} is not allowed: every combination keeps the base spec's run.name, which is how "
                "the sweep's records are found again"
            )
        try:
            json.dumps(values)
        except (TypeError, ValueError):
            raise SpecError(f"sweep axis {axis} lists a value that is not a number, string, list or mapping") from None
    base = read_spec_file(path.parent / str(payload["spec"]))
    return list(_points(base, dict(axes), mode))


def _points(base: Mapping[str, Any], axes: dict[str, list[Any]], mode: str) -> Iterator[SweepPoint]:
    names = list(axes)
    if mode == "zip":
        lengths = {len(values) for values in axes.values()}
        if len(lengths) != 1:
            raise SpecError("a zip sweep needs every axis to list the same number of values")
        combinations = zip(*axes.values())
    else:
        combinations = itertools.product(*axes.values())
    run_section = base.get("run")
    if run_section is not None and not isinstance(run_section, Mapping):
        raise SpecError(f"section 'run' must be a mapping, got {type(run_section).__name__}")
    base_name = str((run_section or {}).get("name", "sweep"))
    for values in combinations:
        overrides = dict(zip(names, values))
        raw = copy.deepcopy(dict(base))
        comparability = raw.get("comparability") or {}
        written = comparability.get("tiers") if isinstance(comparability, Mapping) else None
        if not isinstance(comparability, Mapping) or not isinstance(written or {}, Mapping):
            raise SpecError("comparability.tiers must be a mapping of field path to tier")
        tiers = dict(written or {})
        for dotted, value in overrides.items():
            _set(raw, dotted, value)
            head = dotted.split(".", 1)[0]
            if head in DEFAULT_TIERS and default_tier(dotted) == 1 and dotted not in tiers:
                tiers[dotted] = 2
        if tiers:
            raw.setdefault("comparability", {})["tiers"] = tiers
        label = ",".join(f"{k}={json.dumps(v)}" for k, v in overrides.items())
        raw.setdefault("run", {})["name"] = base_name
        yield SweepPoint(label=label, overrides=overrides, spec=resolve_spec(raw))


def _set(spec: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    if len(parts) < 2:
        raise SpecError(f"sweep axis '{dotted}' must name a field inside a section")
    section = parts[0]
    current = spec.get(section)
    if isinstance(current, str) and section in COMPONENT_SECTIONS:
        current = {"id": current}
    if current is None:
        current = {}
    if not isinstance(current, dict):
        raise SpecError(
            f"sweep axis '{dotted}' names a field inside '{section}', which is a {type(current).__name__}; "
            "a sweep axis can only name fields of mappings"
        )
    spec[section] = current
    for key in parts[1:-1]:
        nested = current.get(key)
        if nested is None:
            nested = {}
        if not isinstance(nested, dict):
            raise SpecError(f"sweep axis '{dotted}' goes through {key}, which is not a mapping")
        current[key] = nested
        current = nested
    current[parts[-1]] = copy.deepcopy(value)
