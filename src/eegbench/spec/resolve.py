"""Turning a written spec into a resolved spec.

Resolution does six things, all before any data is touched:

1. Merges `extends` chains and normalises the shorthand the design document
   writes (montage inside dataset, `params:` blocks, an assembly without id,
   a seed written inside a control).
2. Resolves every component section through the registry, which fills
   defaults, checks types, canonicalises named tables, and constructs the
   component once so its own checks run now.
3. Refuses undeclared keys and out-of-range values in every other section,
   and a task that draws pairs with pair seeds without seeds.pair. Under a
   seeds.policy other than explicit, fills the seeds.model and seeds.control
   lists the written spec leaves out, once: the filled lists are part of the
   resolved spec, so resolving it again fills nothing.
4. Refuses representation steps (montage included) that do not declare their
   causal and fold_safe flags, or that declare themselves not fold safe
   without declaring fold_fitted, which only a contrasts, smoother or
   baseline step may (the runner then fits it inside each fold).
5. Adds the derived causal verdict, the code and package versions, and the
   source digest of every component registered from outside eegbench as
   fields, and leaves machine paths out.
6. Assigns every field a tier, refusing tier moves that name nothing or that
   would turn common ground into a footnote, directly or through a section
   that contains it.
"""
from __future__ import annotations

import copy
import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from eegbench.environment import factory_source_digest, versions
from eegbench.errors import SpecError, UnknownComponentError
from eegbench.fitting import TRAINING_SCOPES, fit_scopes_of
from eegbench.logs import get_logger
from eegbench.registry import REGISTRY, Registry
from eegbench.spec.fingerprint import Fingerprint, build_fingerprint
from eegbench.spec.schema import (
    PLAIN_SCHEMAS,
    REPRESENTATION_ORDER_DEFAULT,
    check_seed,
    resolve_plain,
)
from eegbench.spec.yaml_io import load_yaml
from eegbench.values import coerce, plain

log = get_logger("spec")

COMPONENT_SECTIONS: dict[str, str] = {
    "dataset": "dataset",
    "montage": "montage",
    "features": "features",
    "contrasts": "contrasts",
    "baseline": "baseline",
    "smoother": "smoother",
    "assembly": "assembly",
    "protocol": "protocol",
    "task": "task",
    "model": "estimator",
}

PLAIN_SECTIONS = ("run", "representation", "controls", "statistics", "seeds", "execution", "comparability")

REQUIRED_SECTIONS = ("dataset", "features", "task", "model")

SECTION_FALLBACK_IDS = {
    "montage": "all_channels",
    "contrasts": "none",
    "baseline": "none",
    "smoother": "none",
    "assembly": "flatten",
    "protocol": "within_subject_cross_session",
}

ASSEMBLY_ID_WHEN_OMITTED = "contrast_lag"
"""The design document writes assembly parameters without naming a component."""

REPRESENTATION_SECTIONS = ("montage", "features", "contrasts", "baseline", "smoother", "assembly")

FOLD_FITTABLE_SECTIONS = ("contrasts", "smoother", "baseline")
"""The representation sections whose step may declare fold_fitted, fitted by the runner inside each fold."""

OPTIONAL_ORDER_STEPS = ("contrasts",)
"""Steps representation.order may place, and must place when their section is set."""

DEFAULT_TIERS: dict[str, int] = {
    "run": 3,
    "representation": 2,
    "dataset": 1,
    "montage": 1,
    "protocol": 1,
    "task": 1,
    "controls": 1,
    "features": 2,
    "contrasts": 2,
    "baseline": 2,
    "smoother": 2,
    "assembly": 2,
    "model": 2,
    "derived": 2,
    "statistics": 3,
    "seeds": 3,
    "execution": 3,
    "environment": 3,
    "comparability": 1,
    "preprocessing": 2,
    "data": 1,
}

PATH_TIERS: dict[str, int] = {
    "statistics.materiality": 1,
    "statistics.decision_rule": 1,
    "statistics.label_permutation_null.unit": 1,
}
"""Fields whose tier differs from their section's.

Counts and seeds of the statistics layer only move how precisely an interval
is known, so they are reproducibility. The pre-declared rules (what effect is
material, what significance level decides, what the null permutes) define
what a run concludes, so two runs that declare different rules answer
different questions. A run that declares no rule is still comparable on its
numbers; the comparison engine notes it instead of refusing.
"""

NOT_MOVABLE = ("comparability", "environment", "derived", "data")

EXCLUDED_FROM_FINGERPRINT = (
    "execution.data_roots",
    "execution.cache_dir",
    "execution.results_dir",
    "execution.expected_data_manifest",
)
"""Machine configuration, where things live on this computer, and checks that change nothing that runs.

The expected data manifest is a check: data.manifest, tier 1, already holds
the manifest a run read, so a pinned and an unpinned run of the same data are
the same run.
"""

SPEC_FIELD_HEADS = tuple(section for section in DEFAULT_TIERS if section not in ("derived", "environment", "data"))
"""The fingerprint sections that come straight from the resolved spec."""

POLICY_MODEL_SEED_START = 42
"""The first model seed seeds.policy fills in, the default model seed."""

POLICY_CONTROL_SEED_START = 11
"""The first control seed seeds.policy fills in."""

POLICY_MODEL_SEED_COUNTS: dict[str, int] = {"daily": 5, "paper": 20}
"""Model seeds a filling policy gives a stochastic estimator that declares no seed_budget.

Design section 8: five give a range and a rough spread for daily work, twenty
for a number that goes into a conclusion. A deterministic estimator gets one.
"""

POLICY_CONTROL_SEED_COUNTS: dict[str, int] = {"daily": 7, "paper": 10}
"""Control seeds a filling policy gives when an enabled control draws random numbers (design section 8: 7 to 10)."""

FILLABLE_SEED_LISTS = ("model", "control")
"""The seed lists seeds.policy fills when the written spec leaves them out; seeds.pair is never filled."""


class _Missing:
    def __repr__(self) -> str:
        return "not set"


MISSING: Any = _Missing()


@dataclass(frozen=True)
class ResolvedSpec:
    """A spec with every default filled in and every field assigned a tier."""

    sections: Mapping[str, Any]
    fingerprint: Fingerprint
    flags: Mapping[str, bool | None]

    def component_id(self, section: str) -> str:
        return str(self.sections[section]["id"])

    def section(self, name: str) -> Any:
        """Resolved parameters of a section, without the component id."""
        payload = copy.deepcopy(self.sections[name])
        if name in COMPONENT_SECTIONS:
            payload.pop("id", None)
        return payload

    @property
    def name(self) -> str:
        return str(self.sections["run"]["name"])

    @property
    def is_causal(self) -> bool | None:
        return self.flags["causal"]

    @property
    def is_fold_safe(self) -> bool | None:
        return self.flags["fold_safe"]

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self.sections))

    def flat(self) -> dict[str, Any]:
        return dict(self.fingerprint.fields)


def load_spec_file(path: str | Path, *, registry: Registry | None = None) -> ResolvedSpec:
    return resolve_spec(read_spec_file(Path(path)), registry=registry)


def read_spec_file(path: Path) -> dict[str, Any]:
    """The merged mapping a spec file describes, with its extends chain applied."""
    return _read_with_extends(_resolved(Path(path)), ())


def resolve_spec(
    spec: Mapping[str, Any],
    *,
    registry: Registry | None = None,
    base_dir: str | Path | None = None,
) -> ResolvedSpec:
    if not isinstance(spec, Mapping):
        raise SpecError(f"a spec must be a mapping, got {type(spec).__name__}")
    registry = registry or REGISTRY
    raw = plain(dict(spec))
    if "extends" in raw:
        base = Path(base_dir) if base_dir is not None else Path.cwd()
        parent = _read_with_extends(_resolved(base / str(raw["extends"])), ())
        raw = deep_merge(_as_sections(parent), _as_sections({k: v for k, v in raw.items() if k != "extends"}))

    normalised = _normalise(raw)
    _check_section_names(normalised)
    # Read before resolve_plain fills seeds.model with its default, which would hide that the spec left it out.
    written_seed_lists = _written_seed_lists(normalised.get("seeds"))

    sections: dict[str, Any] = {}
    for section in PLAIN_SECTIONS:
        if section != "controls":
            sections[section] = resolve_plain(section, normalised.get(section))
    for section, kind in COMPONENT_SECTIONS.items():
        sections[section] = _resolve_component(section, kind, normalised, registry)
    _fill_model_seeds(sections, registry, written_seed_lists)
    sections["controls"] = _resolve_controls(
        normalised.get("controls"), registry, sections["seeds"], fill_control="control" not in written_seed_lists
    )
    sections["preprocessing"] = _resolve_preprocessing(normalised.get("preprocessing"), registry)
    _check_pair_seeds(sections, registry)
    _check_representation_order(sections)
    for dataset, root in (sections["execution"].get("data_roots") or {}).items():
        if root is not None and not isinstance(root, str):
            raise SpecError(f"execution.data_roots.{dataset} must be a path written as a string, got {root!r}")

    flags = _derive_flags(sections, registry)
    fields = _fields(sections, flags, registry)
    _refuse_unhashable(fields)
    tiers = _assign_tiers(fields, sections["comparability"]["tiers"], _valid_override_paths(fields, registry))
    return ResolvedSpec(sections=sections, fingerprint=build_fingerprint(fields, tiers), flags=flags)


def _check_pair_seeds(sections: Mapping[str, Any], registry: Registry) -> None:
    """A task that draws verification pairs with pair seeds (uses_pair_seeds) needs seeds.pair written out.

    seeds.pair has no default, and is kept in the resolved spec only when set,
    so a spec whose task draws no pairs keeps its keys; one that sets it anyway
    is warned by the plan.
    """
    task_id = str(sections["task"]["id"])
    task = registry.build("task", task_id, {k: v for k, v in sections["task"].items() if k != "id"})
    if getattr(task, "uses_pair_seeds", False) and sections["seeds"].get("pair") is None:
        raise SpecError(
            f"task '{task_id}' draws its pairs with pair seeds (pairs: sampled) and needs seeds.pair; write the "
            "seed list explicitly, for example seeds: {pair: [0]}"
        )


def _written_seed_lists(given: Any) -> frozenset[str]:
    """The fillable seed lists the written spec sets, null included: a resolved spec always sets both."""
    if not isinstance(given, Mapping):
        return frozenset()
    return frozenset(name for name in FILLABLE_SEED_LISTS if name in given)


def _fill_model_seeds(sections: dict[str, Any], registry: Registry, written: frozenset[str]) -> None:
    """Under a filling seeds.policy, the model seeds the policy gives the estimator, unless the spec lists them."""
    policy = str(sections["seeds"].get("policy", "explicit"))
    if policy == "explicit" or "model" in written:
        return
    model = sections["model"]
    estimator = registry.build("estimator", str(model["id"]), {k: v for k, v in model.items() if k != "id"})
    sections["seeds"]["model"] = policy_model_seeds(policy, estimator)


def seed_budget(estimator: Any) -> dict[str, int]:
    """Model seeds each filling policy gives a stochastic estimator: the defaults, overridden by its seed_budget.

    An estimator may declare seed_budget, a mapping from daily or paper to a
    whole number of seeds, at least 1; a policy it leaves out keeps the
    default. Anything else is refused, naming the estimator.
    """
    budget = dict(POLICY_MODEL_SEED_COUNTS)
    declared = getattr(estimator, "seed_budget", None)
    if declared is None:
        return budget
    label = f"estimator '{getattr(estimator, 'id', type(estimator).__name__)}' seed_budget"
    if not isinstance(declared, Mapping):
        raise SpecError(f"{label} must map {' or '.join(budget)} to a number of model seeds, got {declared!r}")
    for policy, count in declared.items():
        if policy not in budget:
            raise SpecError(f"{label} names {policy!r}; it may set only {', '.join(budget)}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise SpecError(f"{label}[{policy!r}] must be a whole number of model seeds, at least 1, got {count!r}")
        budget[policy] = count
    return budget


def policy_model_seeds(policy: str, estimator: Any) -> list[int]:
    """The model seeds a filling seeds.policy gives an estimator: one when it is deterministic, else its budget."""
    budget = seed_budget(estimator)
    count = budget[policy] if getattr(estimator, "is_stochastic", False) else 1
    return list(range(POLICY_MODEL_SEED_START, POLICY_MODEL_SEED_START + count))


def policy_control_seeds(policy: str) -> list[int]:
    """The control seeds a filling seeds.policy gives when an enabled control draws random numbers."""
    return list(range(POLICY_CONTROL_SEED_START, POLICY_CONTROL_SEED_START + POLICY_CONTROL_SEED_COUNTS[policy]))


def seed_policy_warnings(seeds: Mapping[str, Any], estimator: Any, draws_control_seeds: bool) -> list[str]:
    """A warning for each seed list that differs from what seeds.policy gives now; the list is used as written.

    A list the policy filled differs only when the policy's numbers or the
    estimator's declarations changed after the spec was resolved and saved.
    """
    policy = str(seeds.get("policy", "explicit"))
    if policy == "explicit":
        return []
    warnings = []
    written = list(seeds["model"])
    expected = policy_model_seeds(policy, estimator)
    if written != expected:
        warnings.append(
            f"seeds.model {written} is not what seeds.policy {policy} gives estimator "
            f"'{getattr(estimator, 'id', type(estimator).__name__)}' now "
            f"({expected}); the written list is used, and the policy is only a label"
        )
    if draws_control_seeds:
        written = list(seeds.get("control") or [])
        expected = policy_control_seeds(policy)
        if written != expected:
            warnings.append(
                f"seeds.control {written} is not what seeds.policy {policy} gives now ({expected}); the written "
                "list is used, and the policy is only a label"
            )
    return warnings


def _as_sections(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A component section written as its id alone becomes {id: ...}, so extends merges both spellings alike."""
    return {
        key: ({"id": value} if key in COMPONENT_SECTIONS and isinstance(value, str) else value)
        for key, value in spec.items()
    }


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge override into base; a component section that changes id is replaced."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        current = out.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            if "id" in current and "id" in value and current["id"] != value["id"]:
                out[key] = copy.deepcopy(dict(value))
            else:
                out[key] = deep_merge(current, value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def default_tier(path: str) -> int:
    best: tuple[int, int] | None = None
    for prefix, tier in PATH_TIERS.items():
        if path == prefix or path.startswith(f"{prefix}."):
            if best is None or len(prefix) > best[0]:
                best = (len(prefix), tier)
    if best is not None:
        return best[1]
    return DEFAULT_TIERS[path.split(".", 1)[0]]


def legacy_for_path(path: str, fields: Mapping[str, Any], registry: Registry | None = None) -> Any:
    """The value a component declares for a parameter in records written before the parameter existed.

    Only a component's explicit `legacy` declaration counts. Today's default is
    not used, because a parameter added later may default to a behaviour the
    older records did not have.
    """
    registry = registry or REGISTRY
    section, _, rest = path.partition(".")
    if not rest:
        return MISSING
    try:
        if section in COMPONENT_SECTIONS:
            component_id = fields.get(f"{section}.id")
            if rest == "id" or component_id is None:
                return MISSING
            component = registry.get(COMPONENT_SECTIONS[section], str(component_id))
            name, _, inner = rest.partition(".")
            if name in component.nested and inner:
                # A nested component's parameter: its own legacy, found by the nested id the record holds.
                nested_id = fields.get(f"{section}.{name}.id")
                if inner == "id" or nested_id is None:
                    return MISSING
                return _lookup(registry.get(component.nested[name], str(nested_id)).legacy, inner)
            return _lookup(component.legacy, rest)
        if section == "controls":
            control_id, _, param = rest.partition(".")
            if not param:
                return MISSING
            return _lookup(registry.get("control", control_id).legacy, param)
    except UnknownComponentError as refusal:
        log.debug("no legacy value for %s: %s", path, refusal)
    return MISSING


def section_fields(sections: Mapping[str, Any]) -> dict[str, Any]:
    """The fingerprint fields a set of resolved sections flattens to, machine paths left out."""
    fields: dict[str, Any] = {}
    for section, payload in sections.items():
        _flatten_into(fields, section, payload)
    for path in list(fields):
        if any(path == excluded or path.startswith(f"{excluded}.") for excluded in EXCLUDED_FROM_FINGERPRINT):
            del fields[path]
    return fields


def _lookup(mapping: Any, dotted: str) -> Any:
    current = mapping
    for key in dotted.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return MISSING
        current = current[key]
    return current


def _read_with_extends(path: Path, chain: tuple[Path, ...]) -> dict[str, Any]:
    if path in chain:
        raise SpecError(f"extends forms a cycle: {' -> '.join(p.name for p in (*chain, path))}")
    try:
        is_dir, is_file = path.is_dir(), path.is_file()
    except (OSError, ValueError) as error:
        raise SpecError(f"{str(path)!r} is not a usable spec path: {error}") from None
    if is_dir:
        raise SpecError(f"{path} is a directory, not a spec file")
    if not is_file:
        raise SpecError(f"spec file {path} does not exist")
    raw = load_yaml(path)
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise SpecError(f"{path.name} does not contain a mapping at the top level")
    raw = plain(dict(raw))
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    if not isinstance(parent, str):
        raise SpecError(f"extends in {path.name} must be a path, got {parent!r}")
    return deep_merge(_as_sections(_read_with_extends(_resolved(path.parent / parent), (*chain, path))), _as_sections(raw))


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, ValueError) as error:
        raise SpecError(f"{str(path)!r} is not a usable spec path: {error}") from None


def _normalise(spec: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(spec))
    for section in COMPONENT_SECTIONS:
        if isinstance(out.get(section), str):
            out[section] = {"id": out[section]}
    for section in COMPONENT_SECTIONS:
        value = out.get(section)
        if isinstance(value, Mapping) and "params" in value:
            nested = value["params"] or {}
            if not isinstance(nested, Mapping):
                raise SpecError(f"{section}.params must be a mapping")
            merged = {k: v for k, v in value.items() if k != "params"}
            clash = sorted(set(merged) & set(nested))
            if clash:
                raise SpecError(f"{section} gives {', '.join(clash)} both directly and inside params; keep one")
            merged.update(nested)
            out[section] = merged
    dataset = out.get("dataset")
    if isinstance(dataset, Mapping) and "montage" in dataset:
        if "montage" in out:
            raise SpecError("montage is given both inside dataset and as its own section; keep one")
        montage = dataset["montage"]
        out["dataset"] = {k: v for k, v in dataset.items() if k != "montage"}
        out["montage"] = {"id": montage} if isinstance(montage, str) else copy.deepcopy(montage)
    assembly = out.get("assembly")
    if isinstance(assembly, Mapping) and "id" not in assembly:
        out["assembly"] = {"id": ASSEMBLY_ID_WHEN_OMITTED, **assembly}
    return out


def _check_section_names(spec: Mapping[str, Any]) -> None:
    known = set(COMPONENT_SECTIONS) | set(PLAIN_SECTIONS) | {"preprocessing"}
    unknown = sorted(set(spec) - known)
    if unknown:
        raise SpecError(f"unknown spec section(s): {', '.join(unknown)}; known sections are: {', '.join(sorted(known))}")
    missing = [section for section in REQUIRED_SECTIONS if section not in spec]
    if missing:
        raise SpecError(f"spec is missing required section(s): {', '.join(missing)}")


def _resolve_component(section: str, kind: str, spec: Mapping[str, Any], registry: Registry) -> dict[str, Any]:
    given = spec.get(section)
    if given is None:
        if section not in SECTION_FALLBACK_IDS:
            raise SpecError(f"section '{section}' is required")
        given = {"id": SECTION_FALLBACK_IDS[section]}
    if not isinstance(given, Mapping):
        raise SpecError(f"section '{section}' must be a mapping, got {type(given).__name__}")
    if "id" not in given:
        raise SpecError(f"section '{section}' must name a component with 'id'")
    component_id = str(given["id"])
    params = {k: v for k, v in given.items() if k != "id"}
    try:
        resolved = registry.resolve_params(kind, component_id, params)
        registry.validate(kind, component_id, resolved)
    except UnknownComponentError:
        raise
    except SpecError as error:
        if kind == section:
            raise
        raise SpecError(f"section '{section}': {error}") from error
    return {"id": component_id, **resolved}


def _resolve_controls(
    given: Any, registry: Registry, seeds: dict[str, Any], *, fill_control: bool = False
) -> dict[str, Any]:
    """The enabled controls; fill_control lets a filling seeds.policy set seeds.control, which the spec left out.

    A seed written inside a control is moved to seeds.control, and refused under
    a filling policy, where the list either comes from the policy or is written
    in seeds.control.
    """
    policy = str(seeds.get("policy", "explicit"))
    if given is None:
        given = {}
    if not isinstance(given, Mapping):
        raise SpecError(f"section 'controls' must be a mapping, got {type(given).__name__}")
    enabled: dict[str, Any] = {}
    written_seeds: dict[str, int] = {}
    for control_id, params in given.items():
        if params is not None and not isinstance(params, Mapping):
            raise SpecError(f"controls.{control_id} must be a mapping")
        params = dict(params or {})
        component = registry.get("control", str(control_id))
        written_seed = None
        if "seed" in params and "seed" not in component.defaults:
            label = f"controls.{control_id}.seed"
            written_seed = check_seed(label, coerce(label, params.pop("seed"), types=(int,)))
        resolved = registry.resolve_params("control", str(control_id), params)
        if "enabled" not in resolved:
            raise SpecError(f"control '{control_id}' must declare an 'enabled' parameter")
        registry.validate("control", str(control_id), resolved)
        if resolved["enabled"]:
            enabled[str(control_id)] = resolved
            if written_seed is not None:
                written_seeds[str(control_id)] = written_seed

    if written_seeds and policy != "explicit":
        where = ", ".join(f"controls.{cid}.seed" for cid in written_seeds)
        raise SpecError(
            f"{where} writes a control seed inside the control, which seeds.policy {policy} does not take; list the "
            "control seeds in seeds.control, or leave them to the policy"
        )
    if written_seeds:
        distinct = sorted(set(written_seeds.values()))
        if len(distinct) > 1:
            raise SpecError(f"controls give different seeds {written_seeds}; list the control seeds once, in seeds.control")
        if seeds["control"] is None:
            seeds["control"] = [distinct[0]]
        elif seeds["control"] != [distinct[0]]:
            where = ", ".join(f"controls.{cid}.seed" for cid in written_seeds)
            raise SpecError(
                f"{where} is {distinct[0]} but seeds.control is {seeds['control']}; a control seed may be "
                "written in one place only"
            )

    seeded = [cid for cid in enabled if registry.get("control", cid).uses_seed]
    if seeded and fill_control and policy != "explicit":
        seeds["control"] = policy_control_seeds(policy)
    if seeded and not seeds["control"]:
        raise SpecError(
            f"control(s) {', '.join(seeded)} draw random numbers and need seeds.control; write the seed list "
            "explicitly, for example seeds: {control: [11]}"
        )
    return enabled


def _check_representation_order(sections: Mapping[str, Any]) -> None:
    order = list(sections["representation"].get("order") or [])
    required = list(REPRESENTATION_ORDER_DEFAULT)
    allowed = set(required) | set(OPTIONAL_ORDER_STEPS)
    if set(order) - allowed or any(step not in order for step in required) or len(set(order)) != len(order):
        raise SpecError(
            f"representation.order must list {', '.join(required)} once each, and may add "
            f"{', '.join(OPTIONAL_ORDER_STEPS)}; got {order}"
        )
    if order[0] != "features" or order[-1] != "assembly":
        raise SpecError(f"representation.order must start with 'features' and end with 'assembly'; got {order}")
    for step in OPTIONAL_ORDER_STEPS:
        used = sections[step]["id"] != "none"
        if used and step not in order:
            raise SpecError(
                f"the {step} section is set, so representation.order must say where it runs, for example "
                "[features, smoother, contrasts, baseline, assembly]"
            )
        if not used and step in order:
            raise SpecError(f"representation.order lists {step}, but the {step} section is none")


def _derive_flags(sections: Mapping[str, Any], registry: Registry) -> dict[str, bool | None]:
    """Chain-level causal and fold_safe verdicts from the declared steps.

    Every representation step, montage included, and every component nested in
    one, must declare both flags. A step that declares fold_safe=False is
    refused unless it declares fold_fitted: estimated across recordings and
    applied before splitting, it leaks. A fold-fitted step is fitted by the
    runner inside each fold, which only a contrasts, smoother or baseline step
    may declare; it leaves the chain fold safe only when every scope it fits
    on stays inside the fold's training data (training_rows or
    training_recordings), and not under other_subjects.
    """
    declared = {
        section: step_flags(registry, COMPONENT_SECTIONS[section], sections[section])
        for section in REPRESENTATION_SECTIONS
    }
    undeclared = [
        f"{label} ({', '.join(flag for flag in ('causal', 'fold_safe') if item[flag] is None)})"
        for section, top in declared.items()
        for label, item in _with_nested(f"{section} '{sections[section]['id']}'", top)
        if any(item[flag] is None for flag in ("causal", "fold_safe"))
    ]
    if undeclared:
        raise SpecError(
            f"{'; '.join(undeclared)} do not declare causal or fold_safe; every representation step must, so the "
            "chain's verdict is known"
        )
    misplaced = [
        section for section, item in declared.items() if item["fold_fitted"] and section not in FOLD_FITTABLE_SECTIONS
    ]
    if misplaced:
        names = ", ".join(f"{section} '{sections[section]['id']}'" for section in misplaced)
        raise SpecError(
            f"{names} declare fold_fitted, and only a {', '.join(FOLD_FITTABLE_SECTIONS[:-1])} or "
            f"{FOLD_FITTABLE_SECTIONS[-1]} step may be fitted inside each fold"
        )
    orphaned = [
        label
        for section, top in declared.items()
        if not top["fold_fitted"]
        for label, item in _with_nested(f"{section} '{sections[section]['id']}'", top)[1:]
        if item["fold_fitted"]
    ]
    if orphaned:
        raise SpecError(
            f"{', '.join(orphaned)} declare fold_fitted inside a step that does not, so they would never be fitted; "
            "nest a fold-fitted component only in a fold-fitted step such as train_deploy"
        )
    leaking = [
        label
        for section, top in declared.items()
        for label, item in _with_nested(f"{section} '{sections[section]['id']}'", top)
        if item["fold_safe"] is False and not item["fold_fitted"]
    ]
    if leaking:
        raise SpecError(
            f"{', '.join(leaking)} declare fold_safe=False; a step estimated outside the fold leaks test data into "
            "training when applied before splitting, so it belongs in the preprocessing section, fitted inside "
            "each fold, or must declare fold_fitted so the runner fits it inside each fold"
        )
    return {
        "causal": not any(item["causal"] is False for item in declared.values()),
        "fold_safe": all(
            all(scope in TRAINING_SCOPES for scope in item["fit_scopes"]) if item["fold_fitted"]
            else item["fold_safe"] is not False
            for item in declared.values()
        ),
    }


def step_flags(registry: Registry, kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """A component's causal, fold_safe and fold_fitted declarations, which may depend on its parameters.

    fit_scopes lists, for a fold-fitted component, the pools the runner lets
    it read: fitting.fit_scopes_of of the component built from these
    parameters, its fit_scopes or its one fit_scope, whether a parameter or an
    attribute declares them (train_deploy gathers those of its fold-fitted
    sides). nested maps each nested parameter to that component's flags,
    which a flag function of a component with nested parameters receives as
    its second argument.
    """
    component = registry.get(kind, str(payload["id"]))
    params = {k: v for k, v in payload.items() if k != "id"}
    nested = {
        name: step_flags(registry, nested_kind, params[name])
        for name, nested_kind in component.nested.items()
        if isinstance(params.get(name), Mapping) and "id" in params[name]
    }
    out: dict[str, Any] = {}
    for flag in ("causal", "fold_safe", "fold_fitted"):
        value = getattr(component, flag)
        if callable(value):
            value = value(params, nested) if component.nested else value(params)
        out[flag] = value
    scopes: list[str] = []
    if out["fold_fitted"]:
        # The runner fits the built step on fit_scopes_of(step) and refuses a read of any other pool, so the
        # verdict follows the same declaration, not only a parameter named fit_scope.
        scopes = [str(scope) for scope in fit_scopes_of(registry.build(kind, str(payload["id"]), params))]
    out["fit_scopes"] = list(dict.fromkeys(scopes))
    out["nested"] = nested
    return out


def _with_nested(label: str, flags: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """A step's flags and, labelled by parameter, the flags of every component nested in it."""
    out = [(label, flags)]
    for name, item in flags.get("nested", {}).items():
        out += _with_nested(f"{label} parameter {name}", item)
    return out


def _resolve_preprocessing(given: Any, registry: Registry) -> list[dict[str, Any]]:
    """Fold-scoped steps, fitted inside each fold on its training rows only."""
    if given is None:
        return []
    if not isinstance(given, list):
        raise SpecError("preprocessing must be a list of steps, each naming a fold_step with id")
    steps = []
    for position, step in enumerate(given):
        if isinstance(step, str):
            step = {"id": step}
        if not isinstance(step, Mapping) or "id" not in step:
            raise SpecError(f"preprocessing[{position}] must name a fold_step component with id")
        step_id = str(step["id"])
        params = {k: v for k, v in step.items() if k != "id"}
        resolved = registry.resolve_params("fold_step", step_id, params)
        registry.validate("fold_step", step_id, resolved)
        steps.append({"id": step_id, **resolved})
    return steps


def _fields(sections: Mapping[str, Any], flags: Mapping[str, bool | None], registry: Registry) -> dict[str, Any]:
    fields = section_fields(sections)
    for flag in ("causal", "fold_safe"):
        fields[f"derived.{flag}"] = flags[flag]
    for key, value in versions().items():
        fields[f"environment.{key}"] = value
    for name, source in _component_sources(sections, registry).items():
        fields[f"environment.components.{name}"] = source
    return fields


def _component_sources(sections: Mapping[str, Any], registry: Registry) -> dict[str, str]:
    """Source digests of the components this spec uses that live outside eegbench."""
    factories: dict[str, Callable[..., Any]] = {}
    for section, kind in COMPONENT_SECTIONS.items():
        component = registry.get(kind, sections[section]["id"])
        factories[section] = component.factory
        for name, nested_kind in component.nested.items():
            nested = sections[section].get(name)
            if isinstance(nested, Mapping) and "id" in nested:
                factories[f"{section}.{name}"] = registry.get(nested_kind, str(nested["id"])).factory
    for control_id in sections["controls"]:
        factories[f"controls.{control_id}"] = registry.get("control", control_id).factory
    for position, step in enumerate(sections["preprocessing"]):
        factories[f"preprocessing.{position}"] = registry.get("fold_step", step["id"]).factory
    out: dict[str, str] = {}
    for name, factory in factories.items():
        source = factory_source_digest(factory)
        if source != "eegbench":
            out[name] = source if source is not None else "unlocated"
    return out


def _flatten_into(fields: dict[str, Any], prefix: str, payload: Any) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            _flatten_into(fields, f"{prefix}.{key}", value)
        return
    fields[prefix] = copy.deepcopy(payload)


def _valid_override_paths(fields: Mapping[str, Any], registry: Registry) -> set[str]:
    """Every path a tier move may name, including fields one spec happens to omit."""
    candidates = set(fields)
    for control_id in registry.available("control"):
        candidates.add(f"controls.{control_id}")
        candidates.update(f"controls.{control_id}.{param}" for param in registry.get("control", control_id).defaults)
    for section, schema in PLAIN_SCHEMAS.items():
        for name, spec in schema.items():
            candidates.add(f"{section}.{name}")
            candidates.update(f"{section}.{name}.{child}" for child in (spec.children or {}))
    prefixes: set[str] = set()
    for candidate in candidates:
        parts = candidate.split(".")
        prefixes.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    return prefixes


def _assign_tiers(fields: Mapping[str, Any], overrides: Mapping[str, Any], valid: set[str]) -> dict[str, int]:
    for path, tier in overrides.items():
        if isinstance(tier, bool) or not isinstance(tier, int) or tier not in (1, 2, 3):
            raise SpecError(f"comparability.tiers['{path}'] must be 1, 2 or 3, got {tier!r}")
        head = path.split(".", 1)[0]
        if head in NOT_MOVABLE:
            raise SpecError(f"comparability.tiers may not move '{path}': {head} fields have a fixed tier")
        if path not in valid:
            close = difflib.get_close_matches(path, sorted(valid), n=3)
            hint = f"; did you mean {', '.join(close)}" if close else ""
            raise SpecError(f"comparability.tiers names '{path}', which is not a field of this spec{hint}")
        if tier == 3:
            covered = {c for c in set(fields) | set(PATH_TIERS) if c == path or c.startswith(f"{path}.")}
            covered.add(path)
            common = sorted(c for c in covered if c.split(".", 1)[0] in DEFAULT_TIERS and default_tier(c) == 1)
            if common:
                shown = ", ".join(common[:3]) + (" and more" if len(common) > 3 else "")
                raise SpecError(
                    f"comparability.tiers moves '{path}' to tier 3, but it holds common ground ({shown}); common "
                    "ground may become the axis under test (tier 2), never a footnote"
                )
            measured = sorted(c for c in covered if c.split(".", 1)[0] in DEFAULT_TIERS and default_tier(c) == 2)
            if measured:
                shown = ", ".join(measured[:3]) + (" and more" if len(measured) > 3 else "")
                raise SpecError(
                    f"comparability.tiers moves '{path}' to tier 3, but {shown} changes what is measured (tier 2 "
                    "by default); tier 3 holds only what does not, such as seeds, the run name and execution "
                    "settings"
                )
    return {path: _tier_for(path, overrides) for path in fields}


def tier_for_path(path: str, overrides: Mapping[str, Any]) -> int:
    """The tier a field gets from its section default, the fixed-tier rules and a spec's tier moves."""
    return _tier_for(path, overrides)


def _refuse_unhashable(fields: Mapping[str, Any]) -> None:
    """A value the fingerprint cannot hash (a date, a set, bytes) is refused and named, not left to crash the hash."""
    from eegbench.spec.fingerprint import canonical_json

    for path, value in fields.items():
        try:
            canonical_json(value)
        except (TypeError, ValueError) as error:
            raise SpecError(f"{path} holds {value!r}, which a spec cannot hold: {error}") from None


def _tier_for(path: str, overrides: Mapping[str, int]) -> int:
    head = path.split(".", 1)[0]
    if head in NOT_MOVABLE:
        return DEFAULT_TIERS[head]
    best: tuple[int, int] | None = None
    for candidate, tier in overrides.items():
        if path == candidate or path.startswith(f"{candidate}."):
            if best is None or len(candidate) > best[0]:
                best = (len(candidate), int(tier))
    return best[1] if best is not None else default_tier(path)
