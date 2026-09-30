"""Fold records and result records: the one interface both task families share.

A fold record stores per-unit predictions, never a fold accuracy. That is what
makes the statistics layer affordable, and what lets the scored unit change
without rerunning anything.

A result record is written atomically and exclusively (an existing file is
never replaced, even by a concurrent writer), carries a schema version and a
sha256 of its whole content, and can be read back. Reading it back checks, in
this order: that it is readable JSON without non-finite numbers, that it has
the schema version and every required part with the right shape, that its
content matches its digest, that its fingerprint hashes to its own run key,
and that the spec it carries flattens to the fingerprint's spec fields. Any
failure is a RecordError. The digest detects edits; it has no key, so it does
not prove who wrote the record.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from eegbench.environment import hardware, versions
from eegbench.errors import RecordError
from eegbench.logs import get_logger

log = get_logger("record")

SCHEMA_VERSION = 3
REQUIRED_KEYS = ("schema_version", "spec", "fingerprint", "summary", "folds", "content_digest")
MAPPING_KEYS = (
    "spec", "fingerprint", "summary", "statistics", "derived", "data", "environment", "timing", "stream_orders",
    "controls",
)
LIST_KEYS = ("folds", "warnings")


@dataclass(frozen=True)
class FoldMeta:
    """What an estimator is allowed to know about the fold it is fitting.

    groups carries the subject, session and trial of every training row.
    inner_split, when present, was produced by the protocol and already passed
    the same shortcut check as the outer split. n_jobs, device and num_workers
    are the run's execution settings; num_workers is how many data-loading
    worker processes the estimator may start (0 loads in the fitting process).
    channel_kind says what ch_names name: electrodes, or electrode pairs
    ('A~B') when the features are indexed by pairs.
    """

    fold_id: str
    train_rows: np.ndarray
    test_rows: np.ndarray
    class_weight: Any = None
    label_names: tuple[str, ...] = ()
    n_jobs: int = -1
    device: str = "cpu"
    inner_split: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None
    groups: Mapping[str, np.ndarray] = field(default_factory=dict)
    input_kind: str = "design"
    ch_names: tuple[str, ...] = ()
    band_names: tuple[str, ...] = ()
    column_names: tuple[str, ...] = ()
    num_workers: int = 0
    channel_kind: str = "electrode"


@dataclass
class FoldRecord:
    """One fit and its per-unit outputs.

    representation holds, for a run with a fold-fitted representation step,
    what that step fitted for this fold, by section: its id, fit_scope, the
    recordings of its pool, its small fitted values and a digest of its fitted
    arrays (eegbench.fitting.fitted_digest). It is written only when not
    empty, so an older fold record reads back with an empty mapping.

    pair_seed is the seeds.pair value a verification task drew this fold
    record's pairs with (pairs: sampled); each pair seed writes its own fold
    record. It is written only when not None, so an older fold record reads
    back with None.
    """

    fold_id: str
    train: Mapping[str, Any]
    test: Mapping[str, Any]
    rows: Mapping[str, Any]
    effective_params: Mapping[str, Any]
    fit_seconds: float
    seed: int
    control_seed: int | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)
    kind: str = "classification"
    representation: Mapping[str, Any] = field(default_factory=dict)
    pair_seed: int | None = None

    def scored_mask(self) -> np.ndarray:
        scored = self.rows.get("scored")
        if scored is None:
            first = next(value for value in self.rows.values() if value is not None)
            return np.ones(len(first), dtype=bool)
        return np.asarray(scored, dtype=bool)

    def to_json(self) -> dict[str, Any]:
        payload = {
            "fold_id": self.fold_id,
            "kind": self.kind,
            "train": jsonable(self.train),
            "test": jsonable(self.test),
            "rows": {key: jsonable(value) for key, value in self.rows.items()},
            "effective_params": jsonable(self.effective_params),
            "fit_seconds": float(self.fit_seconds),
            "seed": int(self.seed),
            "control_seed": None if self.control_seed is None else int(self.control_seed),
            "meta": jsonable(self.meta),
        }
        if self.representation:
            payload["representation"] = jsonable(self.representation)
        if self.pair_seed is not None:
            payload["pair_seed"] = int(self.pair_seed)
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "FoldRecord":
        representation = payload.get("representation", {})
        if not isinstance(representation, Mapping):
            raise TypeError("its representation is not a mapping")
        return cls(
            fold_id=payload["fold_id"],
            train=payload["train"],
            test=payload["test"],
            rows={key: (None if value is None else np.asarray(value)) for key, value in payload["rows"].items()},
            effective_params=payload["effective_params"],
            fit_seconds=payload["fit_seconds"],
            seed=payload["seed"],
            control_seed=payload.get("control_seed"),
            meta=payload.get("meta", {}),
            kind=payload.get("kind", "classification"),
            representation=dict(representation),
            pair_seed=_pair_seed(payload.get("pair_seed")),
        )


def _pair_seed(value: Any) -> int | None:
    """A fold record's pair seed as read back: None or an integer; a bool or any other type is malformed."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"its pair_seed {value!r} is not an integer")
    return int(value)


@dataclass
class ResultRecord:
    """Everything needed to compare this run against another one later.

    controls maps an enabled control arm or diagnostic to what it did: its
    application_point and its own fields, and for a control arm its draws,
    undefined_draws, summary, paired (each arm run against the main run it is
    paired with, primary minus arm) and folds, the arm's complete fold records,
    kept apart from the main folds so no statistic, comparison or verification
    of the main result reads them. It is written only when not empty, so a record without
    it reads back with an empty mapping.
    """

    spec: Mapping[str, Any]
    fingerprint: Mapping[str, Any]
    folds: Sequence[FoldRecord]
    summary: Mapping[str, Any]
    derived: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, Any] = field(default_factory=dict)
    warnings: Sequence[str] = field(default_factory=tuple)
    statistics: Mapping[str, Any] = field(default_factory=dict)
    stream_orders: Mapping[str, Any] = field(default_factory=dict)
    data: Mapping[str, Any] = field(default_factory=dict)
    timing: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    controls: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "spec": jsonable(self.spec),
            "fingerprint": jsonable(self.fingerprint),
            "summary": jsonable(self.summary),
            "statistics": jsonable(self.statistics),
            "derived": jsonable(self.derived),
            "data": jsonable(self.data),
            "environment": jsonable(self.environment),
            "timing": jsonable(self.timing),
            "warnings": list(self.warnings),
            "stream_orders": jsonable(self.stream_orders),
            "folds": [fold.to_json() for fold in self.folds],
        }
        if self.controls:
            payload["controls"] = _controls_to_json(self.controls)
        payload["content_digest"] = content_digest(payload)
        return payload

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        path = Path(path)
        text = json.dumps(self.to_json(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if overwrite:
                temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
                temporary.write_text(text, encoding="utf-8")
                os.replace(temporary, path)
            else:
                _write_exclusive(path, text)
        except OSError as error:
            raise RecordError(f"the record {path} cannot be written: {error}") from None
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ResultRecord":
        from eegbench.spec.fingerprint import Fingerprint

        path = Path(path)
        payload = _read_payload(path)
        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise RecordError(f"{path} has schema version {version}; this eegbench reads version {SCHEMA_VERSION}")
        missing = [key for key in REQUIRED_KEYS if key not in payload]
        if missing:
            raise RecordError(f"{path} is missing {', '.join(missing)}")
        wrong = [key for key in MAPPING_KEYS if key in payload and not isinstance(payload[key], Mapping)]
        wrong += [key for key in LIST_KEYS if key in payload and not isinstance(payload[key], list)]
        if wrong:
            raise RecordError(f"{path} has {', '.join(wrong)} of the wrong shape")
        try:
            expected = content_digest({k: v for k, v in payload.items() if k != "content_digest"})
        except (TypeError, ValueError, RecursionError) as error:
            raise RecordError(f"{path} content cannot be digested: {error}") from error
        if payload["content_digest"] != expected:
            raise RecordError(f"{path} content does not match its digest; the record was edited after it was written")
        fingerprint = Fingerprint.from_dict(payload["fingerprint"])
        problem = (
            spec_fingerprint_problem(payload["spec"], fingerprint.fields)
            or tier_problem(payload["spec"], fingerprint.tiers)
            or manifest_problem(payload, fingerprint.fields)
        )
        if problem:
            raise RecordError(f"{path}: {problem}")
        try:
            folds = [FoldRecord.from_json(fold) for fold in payload["folds"]]
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise RecordError(f"{path} has a malformed fold record: {error}") from error
        controls = _controls_from_json(payload.get("controls", {}), path)
        return cls(
            spec=payload["spec"], fingerprint=payload["fingerprint"], folds=folds, summary=payload["summary"],
            derived=payload.get("derived", {}), environment=payload.get("environment", {}),
            warnings=tuple(payload.get("warnings", [])), statistics=payload.get("statistics", {}),
            stream_orders=payload.get("stream_orders", {}), data=payload.get("data", {}),
            timing=payload.get("timing", {}), schema_version=version, controls=controls,
        )


def _controls_to_json(controls: Mapping[str, Any]) -> dict[str, Any]:
    """The controls block as plain JSON, each control arm's fold records written as the main ones are."""
    out = {}
    for cid, block in controls.items():
        out[str(cid)] = {
            str(key): [fold.to_json() for fold in value] if key == "folds" else jsonable(value)
            for key, value in block.items()
        }
    return out


def _controls_from_json(payload: Any, path: Path) -> dict[str, Any]:
    """The controls block read back, each control arm's folds as FoldRecord; any other shape is a RecordError."""
    controls: dict[str, Any] = {}
    for cid, block in payload.items():
        if not isinstance(block, Mapping):
            raise RecordError(f"{path} has a malformed control block: controls.{cid} is not a mapping")
        block = dict(block)
        if "folds" in block:
            try:
                if not isinstance(block["folds"], list):
                    raise TypeError("its folds are not a list")
                block["folds"] = [FoldRecord.from_json(fold) for fold in block["folds"]]
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise RecordError(f"{path} has a malformed control block: controls.{cid}: {error}") from error
        controls[str(cid)] = block
    return controls


def spec_fingerprint_problem(spec: Mapping[str, Any], fields: Mapping[str, Any]) -> str | None:
    """Why a record's spec does not flatten to its fingerprint's spec fields, or None when it does."""
    from eegbench.spec.fingerprint import values_equal
    from eegbench.spec.resolve import SPEC_FIELD_HEADS, section_fields

    unknown = sorted(str(section) for section in set(spec) - set(SPEC_FIELD_HEADS))
    if unknown:
        return f"its spec has section(s) {', '.join(unknown[:4])} that no spec declares"
    flattened = section_fields(spec)
    stored = {path: value for path, value in fields.items() if path.split(".", 1)[0] in SPEC_FIELD_HEADS}
    differing = sorted(set(flattened) ^ set(stored))
    differing += sorted(path for path in set(flattened) & set(stored) if not values_equal(flattened[path], stored[path]))
    if differing:
        return (
            f"its spec and its fingerprint disagree on {', '.join(differing[:4])}"
            f"{' and more' if len(differing) > 4 else ''}"
        )
    return None


def tier_problem(spec: Mapping[str, Any], tiers: Mapping[str, int]) -> str | None:
    """Why a record's fingerprint tiers are not the tiers its own spec assigns, or None when they are."""
    from eegbench.spec.resolve import DEFAULT_TIERS, tier_for_path

    comparability = spec.get("comparability") or {}
    overrides = comparability.get("tiers") if isinstance(comparability, Mapping) else None
    if not isinstance(overrides, Mapping):
        return "its spec's comparability.tiers is not a mapping"
    for moved_path, tier in overrides.items():
        if isinstance(tier, bool) or not isinstance(tier, int) or tier not in (1, 2, 3):
            return f"its spec's comparability.tiers gives {moved_path} the tier {tier!r}, which is not 1, 2 or 3"
    stray = sorted(path for path in tiers if path.split(".", 1)[0] not in DEFAULT_TIERS)
    if stray:
        return f"its fingerprint holds field(s) {', '.join(stray[:4])} that belong to no section"
    moved = sorted(path for path, tier in tiers.items() if tier != tier_for_path(path, overrides))
    if moved:
        return (
            f"its fingerprint puts {', '.join(moved[:4])}{' and more' if len(moved) > 4 else ''} in a tier "
            "its spec does not assign"
        )
    return None


def manifest_problem(payload: Mapping[str, Any], fields: Mapping[str, Any]) -> str | None:
    """Why the data manifest in a record's fingerprint and the one it carries disagree, or None."""
    stored = fields.get("data.manifest")
    data = payload.get("data") or {}
    carried = data.get("manifest") if isinstance(data, Mapping) else None
    if stored is not None and carried != stored:
        return f"its fingerprint names data manifest {stored} but it carries manifest {carried}"
    return None


def content_digest(payload: Mapping[str, Any]) -> str:
    from eegbench.spec.fingerprint import canonical_json

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _read_payload(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise RecordError(f"{path} does not exist") from None
    except UnicodeDecodeError as error:
        raise RecordError(f"{path} is not a readable result record: {error}") from error
    except OSError as error:
        raise RecordError(f"{path} cannot be read as a result record: {error}") from error
    try:
        payload = json.loads(text, parse_constant=_refuse_constant)
    except (ValueError, RecursionError) as error:
        raise RecordError(f"{path} is not a readable result record: {error}") from error
    if not isinstance(payload, dict):
        raise RecordError(f"{path} is not a result record")
    return payload


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"it holds the non-finite number {name}, which a record never writes")


def _write_exclusive(path: Path, text: str) -> None:
    """Write to a temporary file and link it into place only if the name is still free."""
    temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise RecordError(f"{path} already exists; a result record is never overwritten") from None
    except OSError as error:
        log.info("hard link unavailable for %s (%s); writing with exclusive create instead", path, error)
        try:
            with open(path, "x", encoding="utf-8") as handle:
                handle.write(text)
        except FileExistsError:
            raise RecordError(f"{path} already exists; a result record is never overwritten") from None
    finally:
        temporary.unlink(missing_ok=True)


def record_filename(name: str, experiment: str, run: str) -> str:
    return f"{safe_name(name)}_{experiment}_{run}.json"


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def free_record_path(directory: str | Path, name: str, experiment: str, run: str) -> Path:
    """The record path for a run, with a counter when the same run was saved before.

    A name is free only when the record and both of its log names are unused, so a log left behind by a
    deleted record cannot give the next record a log under another name.
    """
    base = Path(directory) / record_filename(name, experiment, run)
    candidate = base
    counter = 1
    while any(candidate.with_suffix(suffix).exists() for suffix in (".json", ".log", ".failed.log")):
        counter += 1
        candidate = base.with_name(f"{base.stem}_{counter}{base.suffix}")
    return candidate


def environment_snapshot(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Recorded with every result; the versions also sit in the fingerprint's tier 3."""
    snapshot: dict[str, Any] = {**versions(), "hardware": hardware()}
    snapshot.update(dict(extra or {}))
    return snapshot


def jsonable(value: Any) -> Any:
    """Plain JSON: arrays to lists, numpy scalars to Python, non-finite floats to null."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value
