"""Named, swappable components and the parameters they actually accept.

A spec names a component by id; the registry turns that name into an object.
Everything that can be wrong with a component section is caught while the spec
is resolved: a misspelled id, an undeclared parameter, a value of the wrong
type, and a value the component's own constructor rejects.

Each component can canonicalise its parameters: expand a named band set into
its edges, expand a nested default, turn a shorthand into its full form. The
canonical form is what gets hashed, so two spellings of one configuration are
one run, and editing the table behind a name moves the fingerprint.

The causal and fold_safe flags are declared once, at registration. A class
that also carries them as attributes must agree, or registration fails. So is
fold_fitted (default False): a contrasts, smoother or baseline step that the
runner fits inside each fold (eegbench.fitting). A flag may be a function of
the resolved parameters.

A component may take other components as parameters: `nested` maps such a
parameter to the kind of component it names. Its value is written as a
mapping with an id (or as the id alone) and is resolved, defaults filled,
through the same registry, and the factory receives the built component. The
flags of a component with nested parameters, when they are functions, are
called with the parameters and, second, the nested components' own flags.

A component may also declare `legacy` values: what a parameter was, in
effect, before the parameter existed. Comparing with a record written before
a parameter was added fills the missing field from that declaration only,
never from today's default, which may describe a behaviour the older record
did not have.

A component may describe its parameters for people choosing them: `docs` maps a
parameter to one to three sentences, and `choice_docs` maps a parameter with
declared choices to one sentence per value. The configure page shows them as
tooltips. Registration refuses a description of a parameter or a value that
does not exist; tests/test_parameter_docs.py requires every built-in parameter
and value to be described.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from eegbench.errors import SpecError, UnknownComponentError
from eegbench.values import coerce, plain

COMPONENT_KINDS = (
    "dataset",
    "montage",
    "features",
    "contrasts",
    "baseline",
    "smoother",
    "assembly",
    "protocol",
    "task",
    "estimator",
    "control",
    "fold_step",
)

ParamTransform = Callable[[dict[str, Any]], dict[str, Any]]
FlagDeclaration = bool | None | Callable[[dict[str, Any]], bool | None]


@dataclass(frozen=True)
class Component:
    """One registered component and everything the spec layer needs about it."""

    kind: str
    id: str
    factory: Callable[..., Any]
    defaults: Mapping[str, Any] = field(default_factory=dict)
    types: Mapping[str, Sequence[type]] = field(default_factory=dict)
    choices: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    causal: FlagDeclaration = None
    fold_safe: FlagDeclaration = None
    uses_seed: bool = False
    aliases: ParamTransform | None = None
    canonical: ParamTransform | None = None
    doc: str = ""
    legacy: Mapping[str, Any] = field(default_factory=dict)
    docs: Mapping[str, str] = field(default_factory=dict)
    choice_docs: Mapping[str, Mapping[Any, str]] = field(default_factory=dict)
    fold_fitted: FlagDeclaration = False
    nested: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nested", dict(self.nested))
        object.__setattr__(self, "defaults", dict(self.defaults))
        object.__setattr__(self, "legacy", dict(self.legacy))
        object.__setattr__(self, "types", dict(self.types))
        object.__setattr__(self, "choices", dict(self.choices))
        object.__setattr__(self, "docs", dict(self.docs))
        object.__setattr__(self, "choice_docs", {name: dict(values) for name, values in self.choice_docs.items()})


class Registry:
    """A mutable collection of components, keyed by (kind, id)."""

    def __init__(self) -> None:
        self._components: dict[tuple[str, str], Component] = {}

    def register(
        self,
        kind: str,
        id: str,
        factory: Callable[..., Any],
        *,
        defaults: Mapping[str, Any] | None = None,
        types: Mapping[str, Sequence[type]] | None = None,
        choices: Mapping[str, Sequence[Any]] | None = None,
        causal: FlagDeclaration = None,
        fold_safe: FlagDeclaration = None,
        uses_seed: bool = False,
        aliases: ParamTransform | None = None,
        canonical: ParamTransform | None = None,
        doc: str = "",
        legacy: Mapping[str, Any] | None = None,
        docs: Mapping[str, str] | None = None,
        choice_docs: Mapping[str, Mapping[Any, str]] | None = None,
        fold_fitted: FlagDeclaration = False,
        nested: Mapping[str, str] | None = None,
    ) -> Component:
        if kind not in COMPONENT_KINDS:
            raise ValueError(f"unknown component kind '{kind}'; kinds are: {', '.join(COMPONENT_KINDS)}")
        if (kind, id) in self._components:
            raise ValueError(f"{kind} '{id}' is already registered")
        defaults = dict(defaults or {})
        if "id" in defaults:
            raise ValueError(f"{kind} '{id}' may not declare a parameter named 'id'")
        undeclared = sorted((set(types or {}) | set(choices or {})) - set(defaults))
        if undeclared:
            raise ValueError(
                f"{kind} '{id}' types or choices name undeclared parameter(s): {', '.join(undeclared)}"
            )
        legacy = dict(legacy or {})
        unknown_legacy = sorted(set(legacy) - set(defaults))
        if unknown_legacy:
            raise ValueError(
                f"{kind} '{id}' declares legacy values for undeclared parameter(s): {', '.join(unknown_legacy)}"
            )
        docs = dict(docs or {})
        unknown_docs = sorted(set(docs) - set(defaults))
        if unknown_docs:
            raise ValueError(f"{kind} '{id}' describes undeclared parameter(s): {', '.join(unknown_docs)}")
        choice_docs = {name: dict(values) for name, values in (choice_docs or {}).items()}
        unknown_choice_docs = sorted(set(choice_docs) - set(defaults))
        if unknown_choice_docs:
            raise ValueError(f"{kind} '{id}' describes undeclared parameter(s): {', '.join(unknown_choice_docs)}")
        for name, values in choice_docs.items():
            offered = (choices or {}).get(name)
            if offered is None:
                raise ValueError(f"{kind} '{id}' describes values of '{name}', which declares no choices")
            unknown_values = [value for value in values if value not in offered]
            if unknown_values:
                raise ValueError(f"{kind} '{id}' describes value(s) {unknown_values} that '{name}' does not offer")
        nested = dict(nested or {})
        unknown_nested = sorted(set(nested) - set(defaults))
        if unknown_nested:
            raise ValueError(f"{kind} '{id}' nests undeclared parameter(s): {', '.join(unknown_nested)}")
        bad_kinds = sorted(name for name, nested_kind in nested.items() if nested_kind not in COMPONENT_KINDS)
        if bad_kinds:
            raise ValueError(f"{kind} '{id}' nests parameter(s) {', '.join(bad_kinds)} of an unknown kind")
        for flag, declared in (("causal", causal), ("fold_safe", fold_safe), ("fold_fitted", fold_fitted)):
            attribute = getattr(factory, flag, None) if isinstance(factory, type) else None
            if attribute is not None and not callable(declared) and attribute != declared:
                raise ValueError(
                    f"{kind} '{id}' registers {flag}={declared} but its class says {flag}={attribute}; "
                    "declare the flag once"
                )
        component = Component(
            kind=kind, id=id, factory=factory, defaults=defaults, types=dict(types or {}),
            choices=dict(choices or {}), causal=causal, fold_safe=fold_safe, uses_seed=uses_seed,
            aliases=aliases, canonical=canonical, doc=doc, legacy=legacy, docs=docs, choice_docs=choice_docs,
            fold_fitted=fold_fitted, nested=nested,
        )
        self._components[(kind, id)] = component
        return component

    def copy(self) -> "Registry":
        """An independent registry holding the same components, for local additions."""
        clone = Registry()
        clone._components = dict(self._components)
        return clone

    def available(self, kind: str) -> tuple[str, ...]:
        return tuple(sorted(k[1] for k in self._components if k[0] == kind))

    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted({k[0] for k in self._components}))

    def get(self, kind: str, id: str) -> Component:
        try:
            return self._components[(kind, id)]
        except KeyError:
            known = self.available(kind)
            if not known:
                raise UnknownComponentError(
                    f"no components registered for kind '{kind}' "
                    f"(registered kinds: {', '.join(self.kinds()) or 'none'})"
                ) from None
            raise UnknownComponentError(
                f"unknown {kind} '{id}'; registered {kind} ids are: {', '.join(known)}"
            ) from None

    def resolve_params(self, kind: str, id: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
        """Canonical parameters: aliases applied, defaults filled, types checked."""
        component = self.get(kind, id)
        label = f"{kind} '{id}'"
        given = plain(dict(params or {}))
        if component.aliases is not None:
            given = _guarded(label, component.aliases, given)
        unknown = sorted(set(given) - set(component.defaults))
        if unknown:
            declared = ", ".join(sorted(component.defaults)) or "none"
            raise SpecError(
                f"{label} does not accept parameter(s) {', '.join(unknown)}; declared parameters are: {declared}"
            )
        resolved = plain(dict(component.defaults))
        for name, value in given.items():
            resolved[name] = coerce(
                f"{label} parameter '{name}'",
                value,
                default=component.defaults[name],
                types=component.types.get(name),
                choices=component.choices.get(name),
            )
        for name, nested_kind in component.nested.items():
            resolved[name] = self._resolve_nested(f"{label} parameter '{name}'", nested_kind, resolved[name])
        if component.canonical is not None:
            resolved = plain(_guarded(label, component.canonical, resolved))
        return resolved

    def _resolve_nested(self, label: str, kind: str, value: Any) -> dict[str, Any]:
        """A nested component written as {id: ..., params} or as its id alone, resolved and constructed once."""
        if isinstance(value, str):
            value = {"id": value}
        if not isinstance(value, Mapping) or "id" not in value:
            raise SpecError(f"{label} must name a {kind} component with id, got {value!r}")
        nested_id = str(value["id"])
        params = {k: v for k, v in value.items() if k != "id"}
        try:
            resolved = self.resolve_params(kind, nested_id, params)
            self.validate(kind, nested_id, resolved)
        except SpecError as error:
            raise SpecError(f"{label}: {error}") from error
        return {"id": nested_id, **resolved}

    def _construct(self, component: Component, params: Mapping[str, Any]) -> Any:
        """The component built from resolved parameters, each nested parameter built into its component."""
        arguments = dict(params)
        for name, nested_kind in component.nested.items():
            value = dict(arguments[name])
            nested = self.get(nested_kind, str(value.pop("id")))
            arguments[name] = self._construct(nested, value)
        return component.factory(**arguments)

    def validate(self, kind: str, id: str, params: Mapping[str, Any]) -> None:
        """Construct the component once so its own checks run at parse time."""
        component = self.get(kind, id)
        _guarded(f"{kind} '{id}'", lambda p: self._construct(component, p), dict(params))

    def build(self, kind: str, id: str, params: Mapping[str, Any] | None = None) -> Any:
        component = self.get(kind, id)
        return self._construct(component, self.resolve_params(kind, id, params))


def _guarded(label: str, function: Callable[[dict[str, Any]], Any], params: dict[str, Any]) -> Any:
    try:
        return function(params)
    except SpecError:
        raise
    except (ValueError, TypeError, OverflowError) as error:
        raise SpecError(f"{label}: {error}") from error


REGISTRY = Registry()
"""The process-wide registry the built-in components register themselves into."""


def register(
    kind: str,
    id: str,
    *,
    defaults: Mapping[str, Any] | None = None,
    types: Mapping[str, Sequence[type]] | None = None,
    choices: Mapping[str, Sequence[Any]] | None = None,
    causal: FlagDeclaration = None,
    fold_safe: FlagDeclaration = None,
    uses_seed: bool = False,
    aliases: ParamTransform | None = None,
    canonical: ParamTransform | None = None,
    doc: str = "",
    legacy: Mapping[str, Any] | None = None,
    docs: Mapping[str, str] | None = None,
    choice_docs: Mapping[str, Mapping[Any, str]] | None = None,
    fold_fitted: FlagDeclaration = False,
    nested: Mapping[str, str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator form used by the built-in components."""

    def decorate(factory: Callable[..., Any]) -> Callable[..., Any]:
        first_line = (factory.__doc__ or "").strip().splitlines()
        REGISTRY.register(
            kind, id, factory, defaults=defaults, types=types, choices=choices, causal=causal,
            fold_safe=fold_safe, uses_seed=uses_seed, aliases=aliases, canonical=canonical,
            doc=doc or (first_line[0] if first_line else ""), legacy=legacy, docs=docs, choice_docs=choice_docs,
            fold_fitted=fold_fitted, nested=nested,
        )
        return factory

    return decorate
