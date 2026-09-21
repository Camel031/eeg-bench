"""Layered fingerprints.

Three tiers, following the design document:

1. Common ground. A difference here means the two runs are not answering the
   same question, so the comparison is refused.
2. The axis under test. A difference here is the point of the comparison.
3. Reproducibility. Recorded, never blocking, always shown when it differs.

Two keys are derived from the tiers. `run` covers all three and identifies one
execution. `experiment` covers tiers 1 and 2 only, so it survives a change of
machine, thread count or package version.

One canonical form serves both hashing and comparison, so the two can never
disagree about whether two values are the same.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from eegbench.errors import RecordError

TIERS = (1, 2, 3)


def normalise(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalise(item) for item in value]
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value == 0.0:
        return 0.0
    return value


def canonical_json(payload: Any) -> str:
    """Key-order independent, whitespace-free JSON; int and float stay distinct."""
    return json.dumps(
        normalise(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def values_equal(left: Any, right: Any) -> bool:
    return canonical_json(left) == canonical_json(right)


def digest(payload: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:length]


@dataclass(frozen=True)
class Fingerprint:
    """Hashes of the three tiers, the run and experiment keys, and the fields."""

    run: str
    experiment: str
    tier1: str
    tier2: str
    tier3: str
    fields: Mapping[str, Any]
    tiers: Mapping[str, int]

    def tier_fields(self, tier: int) -> dict[str, Any]:
        return {
            path: value
            for path, value in sorted(self.fields.items())
            if self.tiers.get(path) == tier
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "experiment": self.experiment,
            "tier1": self.tier1,
            "tier2": self.tier2,
            "tier3": self.tier3,
            "tiers": dict(sorted(self.tiers.items())),
            "fields": dict(sorted(self.fields.items())),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "Fingerprint":
        """Rebuild a stored fingerprint from its fields and refuse it unless it hashes to its own run key."""
        if not isinstance(payload, Mapping):
            raise RecordError(f"a fingerprint must be a mapping, got {type(payload).__name__}")
        missing = [key for key in ("run", "fields", "tiers") if key not in payload]
        if missing:
            raise RecordError(
                f"fingerprint is missing {', '.join(missing)}, so it cannot be checked against its fields"
            )
        fields, tiers = payload["fields"], payload["tiers"]
        if not isinstance(fields, Mapping) or not isinstance(tiers, Mapping):
            raise RecordError("fingerprint fields and tiers must both be mappings")
        for path, tier in tiers.items():
            if isinstance(tier, bool) or tier not in TIERS:
                raise RecordError(f"fingerprint gives field {path} the tier {tier!r}; tiers are 1, 2 or 3")
        try:
            rebuilt = build_fingerprint(dict(fields), dict(tiers))
        except (TypeError, ValueError) as error:
            raise RecordError(f"fingerprint cannot be rebuilt from its fields: {error}") from error
        if payload["run"] != rebuilt.run:
            raise RecordError(
                f"fingerprint says run {payload['run']} but its fields hash to {rebuilt.run}; the "
                "record was edited or was written by a different hashing scheme"
            )
        return rebuilt


def build_fingerprint(fields: Mapping[str, Any], tiers: Mapping[str, int]) -> Fingerprint:
    unassigned = sorted(set(fields) - set(tiers))
    if unassigned:
        raise ValueError(f"fields without a tier: {', '.join(unassigned)}")
    payloads = {
        tier: {path: value for path, value in fields.items() if tiers[path] == tier}
        for tier in TIERS
    }
    hashes = {tier: digest(payload) for tier, payload in payloads.items()}
    return Fingerprint(
        run=digest({"tier1": hashes[1], "tier2": hashes[2], "tier3": hashes[3]}),
        experiment=digest({"tier1": hashes[1], "tier2": hashes[2]}),
        tier1=hashes[1],
        tier2=hashes[2],
        tier3=hashes[3],
        fields=dict(sorted(fields.items())),
        tiers={path: tiers[path] for path in sorted(fields)},
    )
