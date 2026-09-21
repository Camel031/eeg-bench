"""The comparison engine: refuse first, compare second.

Two runs are compared field by field. Tier-1 differences make them different
questions; tier-2 differences are the axis being reported; tier-3 differences
are shown with their values. The same function decides grouping, so a pair
and a group can never disagree.

Values are compared in the canonical form they are hashed in. Two cases need
more than that:

- A field recorded by one side only. That happens when a component gained a
  parameter after the other record was written. It is filled only from the
  value the component declares as its behaviour before the parameter existed
  (`legacy` at registration); today's default is never used for this, because
  a new default need not be the old behaviour. Without a legacy declaration
  the field counts as a difference in its tier.
- A pre-declared statistical rule (materiality, decision rule, permutation
  null) that one run declares and the other does not. The numbers are still
  comparable, the conclusions drawn from them are not, so the difference is
  shown with a note instead of refusing the comparison. When both runs declare
  a rule and it differs, it is common ground and refuses the comparison.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from eegbench.registry import REGISTRY, Registry
from eegbench.spec.fingerprint import Fingerprint, values_equal
from eegbench.spec.resolve import MISSING, ResolvedSpec, legacy_for_path

RULE_ROOTS = ("statistics.materiality", "statistics.decision_rule", "statistics.label_permutation_null")


@dataclass(frozen=True)
class Comparison:
    """The verdict on whether two runs may be put in the same table."""

    comparable: bool
    blocking_differences: tuple[str, ...]
    axis_differences: tuple[str, ...]
    recorded_differences: tuple[str, ...]
    details: Mapping[str, tuple[Any, Any]]
    notes: tuple[str, ...] = ()

    def explain(self) -> str:
        lines: list[str] = []
        if not self.comparable:
            lines.append("not comparable: the two runs do not share common ground")
            lines.extend(self._lines(self.blocking_differences))
        elif not self.axis_differences:
            lines.append("comparable: identical on the axis under test")
        else:
            lines.append("comparable: differs on the axis under test")
            lines.extend(self._lines(self.axis_differences))
        if self.recorded_differences:
            lines.append("recorded differences (not blocking):")
            lines.extend(self._lines(self.recorded_differences))
        lines.extend(f"note: {note}" for note in self.notes)
        return "\n".join(lines)

    def _lines(self, paths: Sequence[str]) -> list[str]:
        return [f"  {path}: {self.details[path][0]!r} vs {self.details[path][1]!r}" for path in paths]


def compare(
    left: ResolvedSpec | Fingerprint,
    right: ResolvedSpec | Fingerprint,
    *,
    registry: Registry | None = None,
) -> Comparison:
    registry = registry or REGISTRY
    a = _fingerprint(left)
    b = _fingerprint(right)
    buckets: dict[int, list[str]] = {1: [], 2: [], 3: []}
    details: dict[str, tuple[Any, Any]] = {}
    notes: list[str] = []
    one_sided_rules: set[str] = set()

    for path in sorted(set(a.fields) | set(b.fields)):
        left_value = a.fields.get(path, MISSING)
        right_value = b.fields.get(path, MISSING)
        rule = _rule_root(path)
        if rule is not None and _declares(a, rule) != _declares(b, rule):
            one_sided_rules.add(rule)
            buckets[3].append(path)
            details[path] = (left_value, right_value)
            continue
        if left_value is MISSING or right_value is MISSING:
            present = right_value if left_value is MISSING else left_value
            absent_side = a if left_value is MISSING else b
            present_side = b if left_value is MISSING else a
            legacy = legacy_for_path(path, absent_side.fields, registry)
            if legacy is MISSING:
                legacy = legacy_for_path(path, present_side.fields, registry)
            if legacy is not MISSING and values_equal(legacy, present):
                notes.append(
                    f"{path} is recorded on one side only; its component declares {legacy!r} as the behaviour "
                    "before the parameter existed, which matches the other side"
                )
                continue
        elif values_equal(left_value, right_value):
            continue
        tiers = [fp.tiers[path] for fp in (a, b) if path in fp.tiers]
        buckets[min(tiers)].append(path)
        details[path] = (left_value, right_value)

    for rule in sorted(one_sided_rules):
        notes.append(
            f"{rule} is declared by one run only: the numbers are comparable, the decisions drawn from them are not"
        )
    if "derived.causal" in buckets[1] + buckets[2]:
        notes.append(
            "this comparison puts a deployable (causal) pipeline next to one that reads the future; the "
            "difference between them is not available to a live system"
        )
    environment = [path for path in buckets[3] if path.startswith("environment.")]
    if environment:
        notes.append(
            "the two runs were produced by different code or package versions "
            f"({', '.join(p.split('.', 1)[1] for p in environment)}); a numerical difference between them may "
            "come from there rather than from the axis under test"
        )
    return Comparison(
        comparable=not buckets[1],
        blocking_differences=tuple(buckets[1]),
        axis_differences=tuple(buckets[2]),
        recorded_differences=tuple(buckets[3]),
        details=details,
        notes=tuple(notes),
    )


def group_by_common_ground(
    items: Iterable[ResolvedSpec | Fingerprint],
    *,
    registry: Registry | None = None,
) -> list[list[int]]:
    """Positions grouped so that every member is comparable with every other member of its group.

    A one-sided rule declaration makes comparability non-transitive (A without a rule is comparable
    with B and with C, which declare different rules and are not comparable with each other), so a
    position joins the first group all of whose members it is comparable with. Positions are visited in
    the order of their fingerprint keys, not the order they were given in, so the groups do not change
    when the same records are listed in another order.
    """
    fingerprints = [_fingerprint(item) for item in items]
    groups: list[list[int]] = []
    visiting = sorted(range(len(fingerprints)), key=lambda at: (fingerprints[at].experiment, fingerprints[at].run, at))
    for position in visiting:
        fingerprint = fingerprints[position]
        for group in groups:
            if all(compare(fingerprints[member], fingerprint, registry=registry).comparable for member in group):
                group.append(position)
                break
        else:
            groups.append([position])
    for group in groups:
        group.sort()
    return sorted(groups, key=lambda group: group[0])


def _rule_root(path: str) -> str | None:
    for root in RULE_ROOTS:
        if path == root or path.startswith(f"{root}."):
            return root
    return None


def _declares(fingerprint: Fingerprint, root: str) -> bool:
    """A rule left undeclared resolves to a single null field at its root."""
    return fingerprint.fields.get(root, MISSING) is not None


def _fingerprint(value: ResolvedSpec | Fingerprint) -> Fingerprint:
    return value if isinstance(value, Fingerprint) else value.fingerprint
