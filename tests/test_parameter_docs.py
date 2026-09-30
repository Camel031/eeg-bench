"""Every value a spec can set carries a description the configure page shows as a tooltip.

A parameter without a description would leave a blank tooltip, and a declared
choice without one would leave the user guessing between values, so a component
or a plain field that adds either without describing it fails here.
"""
from __future__ import annotations

from typing import Any

import pytest

import eegbench  # noqa: F401  (importing the package registers the built-in components)
from eegbench.registry import COMPONENT_KINDS, REGISTRY
from eegbench.spec.schema import FieldSpec, walk_plain_fields

MAX_DOC = 350
MAX_CHOICE_DOC = 200
COMPONENTS = [(kind, component_id) for kind in COMPONENT_KINDS for component_id in REGISTRY.available(kind)]
COMPONENT_IDS = [f"{kind}-{component_id}" for kind, component_id in COMPONENTS]
PLAIN_FIELDS = list(walk_plain_fields())


def test_the_plain_field_walk_reaches_every_nested_field_once() -> None:
    paths = [path for path, _ in PLAIN_FIELDS]
    assert len(paths) == len(set(paths)) == 30
    assert paths.index("statistics.subject_bootstrap") < paths.index("statistics.subject_bootstrap.n")
    assert "execution.data_roots" in paths
    assert "execution.expected_data_manifest" in paths
    assert "seeds.pair" in paths
    assert "seeds.policy" in paths


def test_every_component_kind_has_registered_components_to_check() -> None:
    assert {kind for kind, _ in COMPONENTS} == set(COMPONENT_KINDS), (
        "a kind with no registered components would turn the checks below into skips instead of failures"
    )


def test_a_field_refuses_a_description_of_a_value_it_does_not_offer() -> None:
    with pytest.raises(ValueError, match="subject_flip"):
        FieldSpec("cell", (str,), choices=("cell",), choice_docs={"subject_flip": "Not offered."})


def _style_problems(label: str, text: Any, limit: int) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return [f"{label} has no description"]
    problems = []
    if any(ord(character) > 126 or ord(character) < 32 for character in text):
        problems.append(f"{label} uses a character outside printable ASCII")
    if len(text) > limit:
        problems.append(f"{label} is {len(text)} characters, more than {limit}")
    if text != text.strip() or not text.endswith("."):
        problems.append(f"{label} must have no surrounding spaces and end with a period")
    return problems


@pytest.mark.parametrize(("kind", "component_id"), COMPONENTS, ids=COMPONENT_IDS)
def test_every_parameter_of_a_registered_component_is_described(kind: str, component_id: str) -> None:
    component = REGISTRY.get(kind, component_id)
    problems: list[str] = []
    for name in component.defaults:
        problems += _style_problems(f"{kind} '{component_id}' parameter '{name}'", component.docs.get(name), MAX_DOC)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(("kind", "component_id"), COMPONENTS, ids=COMPONENT_IDS)
def test_every_declared_choice_of_a_registered_component_is_described(kind: str, component_id: str) -> None:
    component = REGISTRY.get(kind, component_id)
    problems: list[str] = []
    for name, choices in component.choices.items():
        described = component.choice_docs.get(name, {})
        for choice in choices:
            problems += _style_problems(
                f"{kind} '{component_id}' {name}={choice!r}", described.get(choice), MAX_CHOICE_DOC
            )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(("path", "field"), PLAIN_FIELDS, ids=[path for path, _ in PLAIN_FIELDS])
def test_every_plain_spec_field_and_its_choices_are_described(path: str, field: FieldSpec) -> None:
    problems = _style_problems(f"field '{path}'", field.doc, MAX_DOC)
    for choice in field.choices or ():
        problems += _style_problems(
            f"field '{path}' = {choice!r}", (field.choice_docs or {}).get(choice), MAX_CHOICE_DOC
        )
    assert not problems, "\n".join(problems)
