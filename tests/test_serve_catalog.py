"""The configure page draws itself from the catalog, so the catalog must hold everything once.

Every registered component and every declared field of a plain section appears
exactly once, described, in the tier the spec layer gives its path, with the
flags that decide whether the page offers a sweep or shows the field locked.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eegbench.registry import COMPONENT_KINDS, REGISTRY, Registry
from eegbench.serve.catalog import LOCKED_PATHS, MULTI_SECTIONS, catalog
from eegbench.spec.resolve import COMPONENT_SECTIONS, DEFAULT_TIERS, REQUIRED_SECTIONS, default_tier
from eegbench.spec.schema import PLAIN_SCHEMAS, walk_plain_fields


@pytest.fixture(scope="module")
def built() -> dict[str, Any]:
    return catalog()


def _sections(built: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {section["name"]: section for section in built["sections"]}


def _all_fields(built: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for section in built["sections"]:
        out.extend(section["fields"])
        for component in section["components"]:
            out.extend(component["fields"])
    return out


def _field(built: dict[str, Any], path: str) -> dict[str, Any]:
    found = [field for field in _all_fields(built) if field["path"] == path]
    assert found, f"{path} is not in the catalog"
    return found[0]


def test_every_registered_component_appears_exactly_once_with_a_doc(built: dict[str, Any]) -> None:
    listed: list[tuple[str, str]] = []
    for section in built["sections"]:
        for component in section["components"]:
            listed.append((section["name"], component["id"]))
            assert component["doc"], f"{section['name']} '{component['id']}' has no doc"
    assert len(listed) == len(set(listed)), "a component is listed twice"

    expected: list[tuple[str, str]] = []
    for name, kind in {**COMPONENT_SECTIONS, **MULTI_SECTIONS}.items():
        expected.extend((name, component_id) for component_id in REGISTRY.available(kind))
    assert sorted(listed) == sorted(expected)
    offered = {**COMPONENT_SECTIONS, **MULTI_SECTIONS}
    assert set(offered.values()) == {kind for kind in COMPONENT_KINDS if REGISTRY.available(kind)}


def test_every_plain_field_appears_exactly_once_with_its_dotted_path_and_a_doc(built: dict[str, Any]) -> None:
    sections = _sections(built)
    listed = [field["path"] for name in PLAIN_SCHEMAS for field in sections[name]["fields"]]
    assert len(listed) == len(set(listed))
    assert sorted(listed) == sorted(path for path, _ in walk_plain_fields())
    for field in _all_fields(built):
        assert field["doc"], f"{field['path']} has no doc"
        assert field["name"] == field["path"].rsplit(".", 1)[-1]


def test_a_nested_plain_field_follows_its_parent(built: dict[str, Any]) -> None:
    statistics = [field["path"] for field in _sections(built)["statistics"]["fields"]]
    parent = statistics.index("statistics.subject_bootstrap")
    for child in ("n", "seed", "confidence"):
        assert statistics.index(f"statistics.subject_bootstrap.{child}") > parent


def test_every_field_sits_in_the_tier_the_spec_layer_gives_its_path(built: dict[str, Any]) -> None:
    for field in _all_fields(built):
        assert field["tier"] == default_tier(field["path"]), field["path"]
    for section in built["sections"]:
        assert section["tier"] == DEFAULT_TIERS[section["name"]], section["name"]


def test_the_sections_say_which_are_required_and_what_a_missing_one_falls_back_to(built: dict[str, Any]) -> None:
    sections = _sections(built)
    assert {name for name, section in sections.items() if section["required"]} == set(REQUIRED_SECTIONS)
    assert sections["montage"]["fallback_id"] == "all_channels"
    assert sections["dataset"]["fallback_id"] is None
    assert sections["seeds"]["plain"] is True and sections["seeds"]["kind"] is None
    assert sections["dataset"]["plain"] is False and sections["dataset"]["kind"] == "dataset"


def test_the_service_owns_the_result_paths_and_the_page_shows_them_locked(built: dict[str, Any]) -> None:
    for path in LOCKED_PATHS:
        field = _field(built, path)
        assert field["locked"] is True and field["sweepable"] is False, path
    assert _field(built, "execution.results_dir")["locked"] is True
    assert _field(built, "execution.n_jobs")["locked"] is False
    assert _field(built, "run.name")["locked"] is False


def test_a_sweep_may_name_a_parameter_but_not_the_run_name_or_a_mapping(built: dict[str, Any]) -> None:
    assert _field(built, "model.n_estimators")["sweepable"] is True
    assert _field(built, "run.name")["sweepable"] is False
    assert _field(built, "execution.n_jobs")["sweepable"] is False
    coverage = _field(built, "task.coverage")
    assert coverage["default"] == {} and coverage["type"] == "map" and coverage["sweepable"] is False
    assert _field(built, "execution.data_roots")["sweepable"] is False
    assert _field(built, "statistics.subject_bootstrap")["sweepable"] is False
    assert _field(built, "statistics.subject_bootstrap.n")["sweepable"] is True


def test_a_field_carries_its_default_its_type_and_the_values_it_offers(built: dict[str, Any]) -> None:
    trees = _field(built, "model.n_estimators")
    assert (trees["default"], trees["type"], trees["choices"], trees["choice_docs"]) == (200, "int", None, [])
    seeds = _field(built, "seeds.model")
    assert (seeds["default"], seeds["type"]) == ([42], "list[int]")
    results = _field(built, "execution.results_dir")
    assert (results["default"], results["type"]) == (None, "str|null")
    assert _field(built, "execution.n_jobs")["range"] == {"low": -1, "open_low": False, "forbidden": [0]}


def test_every_offered_value_carries_its_own_sentence(built: dict[str, Any]) -> None:
    with_choices = [field for field in _all_fields(built) if field["choices"] is not None]
    assert with_choices
    for field in with_choices:
        assert [entry["value"] for entry in field["choice_docs"]] == field["choices"], field["path"]
        for entry in field["choice_docs"]:
            assert entry["doc"], f"{field['path']} = {entry['value']!r} has no doc"


def test_controls_and_preprocessing_list_the_components_a_person_may_add(built: dict[str, Any]) -> None:
    sections = _sections(built)
    for name, kind in MULTI_SECTIONS.items():
        section = sections[name]
        assert section["multiple"] is True and section["kind"] == kind and section["required"] is False
        assert [component["id"] for component in section["components"]] == list(REGISTRY.available(kind))
        for component in section["components"]:
            for field in component["fields"]:
                assert field["path"].startswith(f"{name}.{component['id']}.")
    assert sections["dataset"]["multiple"] is False
    assert _field(built, "controls.clip_order_permutation.enabled")["tier"] == 1
    assert _field(built, "preprocessing.pca.whiten")["sweepable"] is False


def test_the_catalog_survives_a_json_round_trip(built: dict[str, Any]) -> None:
    text = json.dumps(built, allow_nan=False, ensure_ascii=False)
    assert json.loads(text) == built


def test_a_locally_registered_component_is_offered_with_its_parameters(local_registry: Registry) -> None:
    local_registry.register(
        "estimator",
        "tiny_local",
        lambda depth=1: depth,
        defaults={"depth": 1},
        doc="A local estimator registered only for this test.",
        docs={"depth": "How deep the local estimator pretends to be."},
    )
    section = _sections(catalog(local_registry))["model"]
    listed = {component["id"]: component for component in section["components"]}
    assert "tiny_local" in listed and listed["tiny_local"]["doc"].startswith("A local estimator")
    assert [field["path"] for field in listed["tiny_local"]["fields"]] == ["model.depth"]
    assert listed["tiny_local"]["fields"][0]["default"] == 1
    assert "tiny_local" not in REGISTRY.available("estimator")


def test_a_value_json_cannot_carry_becomes_its_text_and_is_not_dropped(local_registry: Registry) -> None:
    local_registry.register(
        "estimator",
        "odd_default",
        lambda where=None: where,
        defaults={"where": Path("C:/somewhere")},
        doc="An estimator whose default is not a JSON value.",
        docs={"where": "A default JSON cannot carry, kept as its text."},
    )
    built = catalog(local_registry)
    field = _field(built, "model.where")
    assert field["default"] == str(Path("C:/somewhere")) and field["type"] == "any"
    assert json.loads(json.dumps(built, allow_nan=False)) == built
