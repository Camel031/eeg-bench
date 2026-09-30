"""Everything the configure page may offer, in one JSON answer.

The page does not know the pipeline: it draws itself from this catalog. So
every field a person may set appears here exactly once, with the tier it sits
in, its default, its type as a short string, the values it offers and what each
one means, the sentence the parameter's author wrote, and whether the page may
sweep it or must show it locked.

Two kinds of section appear:

- A component section (dataset, features, task, model, ...) names a kind of
  component and lists every registered component of that kind with its own
  parameters. The page picks one and its parameters come from that component.
- A plain section (run, seeds, statistics, ...) has declared fields instead,
  taken from `eegbench.spec.schema`. A nested field keeps its dotted path and
  follows its parent, so the page can nest them again.

`controls` and `preprocessing` are the two sections a person adds entries to
rather than choosing one of: they list the components that may be added, and a
field path there names the component that would carry it.

Nothing here reads a spec, a record or the data. The answer depends only on
what is registered, so the service can compute it once per request cheaply.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from eegbench.errors import MissingDataError
from eegbench.logs import get_logger
from eegbench.registry import REGISTRY, Component, Registry
from eegbench.spec.resolve import (
    COMPONENT_SECTIONS,
    DEFAULT_TIERS,
    REQUIRED_SECTIONS,
    SECTION_FALLBACK_IDS,
    default_tier,
)
from eegbench.spec.schema import PLAIN_SCHEMAS, FieldSpec, walk_plain_fields
from eegbench.values import NoneType

log = get_logger("serve")

CATALOG_FORMAT = "eegbench-catalog"
CATALOG_VERSION = 1

MULTI_SECTIONS: dict[str, str] = {"controls": "control", "preprocessing": "fold_step"}
"""Sections a person adds entries to, and the component kind each entry names."""

SECTION_ORDER: tuple[str, ...] = (
    "run",
    "dataset",
    "montage",
    "features",
    "contrasts",
    "baseline",
    "smoother",
    "assembly",
    "representation",
    "preprocessing",
    "protocol",
    "task",
    "model",
    "controls",
    "statistics",
    "seeds",
    "execution",
    "comparability",
)
"""The order the page lists sections in: the pipeline first, then how it is run."""

LOCKED_PATHS: frozenset[str] = frozenset(
    {"execution.cache_dir", "execution.results_dir", "execution.data_roots", "execution.num_workers"}
)
"""Fields the service sets itself; the page shows them and never sends them.

`execution.num_workers` is held at its default of 0: every DataLoader worker a
torch estimator starts is a process of its own, which the service's cap on
`execution.n_jobs` does not count, so a page that could raise it could take
more of a shared machine than that cap allows."""

NOT_SWEEPABLE_SECTIONS: frozenset[str] = frozenset({"run", "execution", "preprocessing"})
"""Sections no sweep axis may name: the run name identifies a sweep's records, the
execution settings are the machine, and preprocessing is a whole list rather than a field."""

NO_DATA_ROOT = (
    "this service passes no data root to a run, so it can only run a dataset that needs no data on the machine"
)
"""Why a dataset that reads recordings from a directory cannot be run from the page.

`execution.data_roots` is a locked path, so a spec may not carry one, and
`serve.yaml` refuses a `data_roots` key at startup because nothing hands it to
a run. Neither of the two remedies the pipeline's own message names, pointing
`execution.data_roots` somewhere or passing `--data-root` on the command line,
is something the person at the page can do, so the service says which datasets
it can run rather than offering one it will refuse at the end.
"""

TIER_DOCS: tuple[dict[str, Any], ...] = (
    {
        "tier": 1,
        "name": "common ground",
        "doc": "Changing it asks a different question, so this run joins a new comparability group.",
    },
    {
        "tier": 2,
        "name": "axis under test",
        "doc": "Changing it stays comparable; the difference is what the comparison reports.",
    },
    {
        "tier": 3,
        "name": "reproducibility",
        "doc": "Changing it is recorded and never blocks a comparison.",
    },
)

_TYPE_NAMES: dict[type, str] = {
    bool: "bool",
    int: "int",
    float: "float",
    str: "str",
    list: "list",
    dict: "map",
    NoneType: "null",
}


def catalog(registry: Registry | None = None) -> dict[str, Any]:
    """The sections, components and fields the configure page may offer."""
    registry = registry or REGISTRY
    return {
        "format": CATALOG_FORMAT,
        "version": CATALOG_VERSION,
        "tiers": [dict(tier) for tier in TIER_DOCS],
        "sections": [_section(name, registry) for name in section_names()],
    }


def section_names() -> tuple[str, ...]:
    """Every section the catalog carries, in page order; a section added later is appended."""
    known = (*PLAIN_SCHEMAS, *COMPONENT_SECTIONS, *MULTI_SECTIONS)
    ordered = [name for name in SECTION_ORDER if name in known]
    return (*ordered, *(name for name in known if name not in SECTION_ORDER))


def dataset_refusal(dataset_id: str, registry: Registry | None = None) -> str | None:
    """Why this service cannot run this dataset, or None when it can, in words a person can act on.

    The service supplies no data root, so the question is whether the dataset
    needs one. The dataset itself answers it: an adapter built from its own
    defaults is asked to describe itself with no root, which reads nothing and
    loads nothing, and a dataset that answers `MissingDataError` is one whose
    recordings have to be somewhere this service cannot point at.

    Asking the adapter rather than keeping a list here means a dataset added
    later is judged by what it does, and the answer is the same one the
    run would reach. A dataset that cannot be built from its defaults, or that
    fails in some other way, is not refused: the service only turns away what
    it positively knows it cannot run, and anything else is left to the run,
    which refuses it by name.
    """
    registry = registry or REGISTRY
    try:
        component = registry.get("dataset", dataset_id)
    except Exception:  # an id that is not registered at all is the spec layer's refusal, not this one
        return None
    if _needs_data_on_the_machine(component):
        runnable = ", ".join(runnable_dataset_ids(registry)) or "none"
        return (
            f"dataset '{dataset_id}' reads recordings from a directory, and {NO_DATA_ROOT}; "
            f"the datasets this service can run are: {runnable}. To run this one, ask an administrator "
            "to run the spec from the command line, where --data-root can name the directory"
        )
    return None


def runnable_dataset_ids(registry: Registry | None = None) -> tuple[str, ...]:
    """The datasets this service can actually run, in the order the registry offers them."""
    registry = registry or REGISTRY
    return tuple(
        dataset_id for dataset_id in registry.available("dataset")
        if not _needs_data_on_the_machine(registry.get("dataset", dataset_id))
    )


def _needs_data_on_the_machine(component: Component) -> bool:
    """Whether this dataset says its recordings are missing when it is given no data root."""
    if component.kind != "dataset":
        return False
    try:
        adapter = component.factory(**component.defaults)
        adapter.capabilities(None)
    except MissingDataError:
        return True
    except Exception as error:  # noqa: BLE001 - anything else is not an answer to this question
        log.debug("dataset '%s' could not be asked whether it needs a data root: %s", component.id, error)
    return False


def sweepable_path(path: str, default: Any = None, *, holds_mapping: bool = False) -> bool:
    """Whether the page may turn a field into a sweep axis.

    A sweep writes one value at one dotted path, so a field that holds a mapping
    cannot be an axis, and neither can a field of a section a sweep may not name.
    """
    if path.split(".", 1)[0] in NOT_SWEEPABLE_SECTIONS:
        return False
    return not holds_mapping and not isinstance(default, Mapping)


def _section(name: str, registry: Registry) -> dict[str, Any]:
    if name in COMPONENT_SECTIONS:
        return _component_section(name, COMPONENT_SECTIONS[name], registry, multiple=False)
    if name in MULTI_SECTIONS:
        return _component_section(name, MULTI_SECTIONS[name], registry, multiple=True)
    return _plain_section(name)


def _component_section(name: str, kind: str, registry: Registry, *, multiple: bool) -> dict[str, Any]:
    components = [
        _component(name, registry.get(kind, component_id), registry, multiple=multiple)
        for component_id in registry.available(kind)
    ]
    return {
        "name": name,
        "kind": kind,
        "tier": DEFAULT_TIERS[name],
        "required": name in REQUIRED_SECTIONS,
        "fallback_id": SECTION_FALLBACK_IDS.get(name),
        "plain": False,
        "multiple": multiple,
        "components": components,
        "fields": [],
    }


def _plain_section(name: str) -> dict[str, Any]:
    fields = [
        _plain_field(path, spec)
        for path, spec in walk_plain_fields()
        if path.split(".", 1)[0] == name
    ]
    return {
        "name": name,
        "kind": None,
        "tier": DEFAULT_TIERS[name],
        "required": False,
        "fallback_id": None,
        "plain": True,
        "multiple": False,
        "components": [],
        "fields": fields,
    }


def _component(section: str, component: Component, registry: Registry, *, multiple: bool) -> dict[str, Any]:
    prefix = f"{section}.{component.id}" if multiple else section
    refusal = dataset_refusal(component.id, registry) if component.kind == "dataset" else None
    return {
        "id": component.id,
        "doc": component.doc.strip(),
        # What this service can run, said here as well as at the gate, so the page is never left to guess.
        "runnable": refusal is None,
        "why_not": refusal,
        "fields": [
            _component_field(prefix, component, name, default)
            for name, default in component.defaults.items()
        ],
    }


def _component_field(prefix: str, component: Component, name: str, default: Any) -> dict[str, Any]:
    path = f"{prefix}.{name}"
    choices = component.choices.get(name)
    return {
        "name": name,
        "path": path,
        "tier": default_tier(path),
        "default": json_safe(default),
        "type": _type_name(component.types.get(name), None, default),
        "choices": None if choices is None else [json_safe(choice) for choice in choices],
        "choice_docs": _choice_docs(choices, component.choice_docs.get(name)),
        "doc": component.docs.get(name, "").strip(),
        "sweepable": sweepable_path(path, default),
        "locked": path in LOCKED_PATHS,
        "range": None,
    }


def _plain_field(path: str, spec: FieldSpec) -> dict[str, Any]:
    holds_mapping = spec.children is not None
    return {
        "name": path.rsplit(".", 1)[-1],
        "path": path,
        "tier": default_tier(path),
        "default": json_safe(spec.default),
        "type": _type_name(spec.types, spec.items, spec.default),
        "choices": None if spec.choices is None else [json_safe(choice) for choice in spec.choices],
        "choice_docs": _choice_docs(spec.choices, spec.choice_docs),
        "doc": spec.doc.strip(),
        "sweepable": sweepable_path(path, spec.default, holds_mapping=holds_mapping),
        "locked": path in LOCKED_PATHS,
        "range": _range(spec),
    }


def _choice_docs(
    choices: Sequence[Any] | None, docs: Mapping[Any, str] | None
) -> list[dict[str, Any]]:
    """One entry per offered value, in the order the field offers them.

    A list, not a mapping, because a value the field offers need not be a string
    and JSON keys are.
    """
    if choices is None:
        return []
    written = dict(docs or {})
    return [
        {"value": json_safe(choice), "doc": str(written.get(choice, "")).strip()}
        for choice in choices
    ]


def _range(spec: FieldSpec) -> dict[str, Any] | None:
    """What a value must satisfy beyond its type, or null when nothing was declared."""
    declared: dict[str, Any] = {}
    if spec.low is not None:
        declared["low"] = json_safe(spec.low)
        declared["open_low"] = spec.open_low
    if spec.high is not None:
        declared["high"] = json_safe(spec.high)
        declared["open_high"] = spec.open_high
    if spec.forbidden:
        declared["forbidden"] = [json_safe(value) for value in spec.forbidden]
    if spec.min_items:
        declared["min_items"] = spec.min_items
    if spec.unique_items:
        declared["unique_items"] = True
    if spec.open_mapping:
        declared["open_mapping"] = True
    return declared or None


def _type_name(types: Sequence[type] | None, items: Sequence[type] | None, default: Any) -> str:
    """A short name for what a field accepts, such as int, str|null or list[int]."""
    if not types:
        return _inferred_type_name(default)
    names = [_TYPE_NAMES.get(one, one.__name__) for one in types]
    if items:
        inner = "|".join(_TYPE_NAMES.get(one, one.__name__) for one in items)
        names = [f"list[{inner}]" if name == "list" else name for name in names]
    return "|".join(names)


def _inferred_type_name(default: Any) -> str:
    """What the spec layer infers when a component declares no types: the default's own type."""
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    if isinstance(default, str):
        return "str"
    if isinstance(default, Mapping):
        return "map"
    if isinstance(default, (list, tuple)):
        return "list"
    return "any"


def json_safe(value: Any) -> Any:
    """The value as JSON can carry it; anything else becomes its text rather than being dropped."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)
