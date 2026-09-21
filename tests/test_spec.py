"""Spec resolution, layered fingerprints, and the refusal to compare.

The mechanism the whole system rests on: a run is fully determined by its
resolved spec, every field of that spec sits in a declared tier, and two runs
whose tier-1 fields differ are not compared at all rather than compared with a
footnote.
"""
from typing import Any

import pytest

from eegbench.registry import Registry
from eegbench.spec import compare, resolve_spec


def _registry() -> Registry:
    registry = Registry()
    registry.register("dataset", "seed", lambda **kw: kw, defaults={"subjects": None, "sessions": None})
    registry.register("montage", "all62", lambda **kw: kw, defaults={"on_missing": "error"}, causal=True, fold_safe=True)
    registry.register("montage", "glasses4_t7", lambda **kw: kw, defaults={"on_missing": "error"}, causal=True, fold_safe=True)
    registry.register("features", "de_stft", lambda **kw: kw,
                      defaults={"win_sec": 1.0, "hop_sec": 1.0, "bands": "five_standard"},
                      causal=True, fold_safe=True)
    registry.register("baseline", "causal_running_mean", lambda **kw: kw, defaults={},
                      causal=True, fold_safe=True)
    registry.register("baseline", "whole_session_z", lambda **kw: kw, defaults={},
                      causal=False, fold_safe=True)
    registry.register("smoother", "kalman_local_level", lambda **kw: kw,
                      defaults={"alpha": 0.05, "reset": "per_trial"}, causal=True, fold_safe=True)
    registry.register("assembly", "contrast_lag", lambda **kw: kw,
                      defaults={"band_contrasts": "adjacent_4", "lags_sec": [15],
                                "lag_mode": "difference"}, causal=True, fold_safe=True)
    registry.register("protocol", "within_subject_cross_session", lambda **kw: kw,
                      defaults={"exclude_trials": []})
    registry.register("task", "classification", lambda **kw: kw,
                      defaults={"scored_unit": "epoch", "coverage": {}, "metric": "accuracy"})
    registry.register("estimator", "random_forest", lambda **kw: kw,
                      defaults={"n_estimators": 200, "max_features": "sqrt"})
    registry.register("control", "clip_order_permutation", lambda **kw: kw,
                      defaults={"enabled": False, "variant": "uniform", "seed": 0})
    registry.register("contrasts", "none", lambda **kw: kw, causal=True, fold_safe=True)
    return registry


def _spec(**overrides: Any) -> dict[str, Any]:
    spec = {
        "run": {"name": "baseline"},
        "dataset": {"id": "seed"},
        "montage": {"id": "all62"},
        "features": {"id": "de_stft"},
        "baseline": {"id": "causal_running_mean"},
        "smoother": {"id": "kalman_local_level"},
        "assembly": {"id": "contrast_lag"},
        "protocol": {"id": "within_subject_cross_session", "exclude_trials": [2]},
        "task": {"id": "classification"},
        "model": {"id": "random_forest"},
        "controls": {"clip_order_permutation": {"enabled": True, "variant": "calibration_first",
                                                "seed": 11}},
        "seeds": {"model": [42]},
    }
    spec.update(overrides)
    return spec


def test_resolution_fills_every_default_so_nothing_lives_only_in_code() -> None:
    resolved = resolve_spec(_spec(), registry=_registry())
    assert resolved.section("model")["n_estimators"] == 200
    assert resolved.section("smoother")["alpha"] == 0.05
    assert resolved.section("smoother")["reset"] == "per_trial"


def test_unknown_component_id_is_refused_at_parse_time() -> None:
    spec = _spec(smoother={"id": "kalman_lokal_level"})
    with pytest.raises(KeyError, match="kalman_local_level"):
        resolve_spec(spec, registry=_registry())


def test_undeclared_parameter_is_refused_at_parse_time() -> None:
    spec = _spec(smoother={"id": "kalman_local_level", "alpha": 0.05, "gain_ramp": [0.5, 0.05]})
    with pytest.raises(ValueError, match="gain_ramp"):
        resolve_spec(spec, registry=_registry())


def test_montage_may_be_written_inside_dataset_as_the_design_document_does() -> None:
    spec = _spec()
    spec["dataset"] = {"id": "seed", "montage": "all62"}
    del spec["montage"]
    resolved = resolve_spec(spec, registry=_registry())
    assert resolved.component_id("montage") == "all62"


def test_fingerprint_does_not_depend_on_key_order() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    reordered = dict(reversed(list(_spec().items())))
    b = resolve_spec(reordered, registry=registry)
    assert a.fingerprint.run == b.fingerprint.run


def test_changing_a_seed_moves_the_run_fingerprint_but_not_the_comparison_tiers() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    b = resolve_spec(_spec(seeds={"model": [43]}), registry=registry)
    assert a.fingerprint.run != b.fingerprint.run
    assert a.fingerprint.tier1 == b.fingerprint.tier1
    assert a.fingerprint.tier2 == b.fingerprint.tier2


def test_changing_a_model_parameter_moves_tier2_only() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    b = resolve_spec(_spec(model={"id": "random_forest", "n_estimators": 300}), registry=registry)
    assert a.fingerprint.tier1 == b.fingerprint.tier1
    assert a.fingerprint.tier2 != b.fingerprint.tier2


def test_changing_the_trial_exclusion_policy_moves_tier1() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    b = resolve_spec(
        _spec(protocol={"id": "within_subject_cross_session", "exclude_trials": []}),
        registry=registry,
    )
    assert a.fingerprint.tier1 != b.fingerprint.tier1


def test_two_runs_differing_only_on_the_axis_under_test_are_comparable() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    b = resolve_spec(_spec(baseline={"id": "whole_session_z"}), registry=registry)
    result = compare(a, b)
    assert result.comparable
    assert "baseline.id" in result.axis_differences


def test_two_runs_differing_on_common_ground_are_refused_with_the_field_named() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    b = resolve_spec(_spec(montage={"id": "glasses4_t7"}), registry=registry)
    result = compare(a, b)
    assert not result.comparable
    assert "montage.id" in result.blocking_differences
    assert "montage.id" in result.explain()


def test_two_identical_runs_are_comparable_with_no_axis_difference() -> None:
    registry = _registry()
    a = resolve_spec(_spec(), registry=registry)
    b = resolve_spec(_spec(), registry=registry)
    result = compare(a, b)
    assert result.comparable
    assert result.axis_differences == ()


def test_a_field_can_be_promoted_to_the_axis_under_test_by_the_spec() -> None:
    """Moving montage out of common ground is how an electrode ladder is run."""
    registry = _registry()
    promoted = _spec(comparability={"tiers": {"montage": 2}})
    a = resolve_spec(promoted, registry=registry)
    b = resolve_spec(
        _spec(montage={"id": "glasses4_t7"}, comparability={"tiers": {"montage": 2}}),
        registry=registry,
    )
    result = compare(a, b)
    assert result.comparable
    assert "montage.id" in result.axis_differences


def test_moving_a_field_is_itself_common_ground() -> None:
    """A run that moved an axis must not be silently compared against one that did not."""
    registry = _registry()
    moved = resolve_spec(_spec(comparability={"tiers": {"montage": 2}}), registry=registry)
    unmoved = resolve_spec(_spec(), registry=registry)
    result = compare(moved, unmoved)
    assert not result.comparable
    assert any("tiers" in field for field in result.blocking_differences)


def test_a_single_field_can_be_promoted_without_moving_its_whole_section() -> None:
    registry = _registry()
    spec = _spec(comparability={"tiers": {"task.scored_unit": 2}})
    a = resolve_spec(spec, registry=registry)
    b_spec = _spec(
        task={"id": "classification", "scored_unit": "template_k5"},
        comparability={"tiers": {"task.scored_unit": 2}},
    )
    b = resolve_spec(b_spec, registry=registry)
    result = compare(a, b)
    assert result.comparable
    assert "task.scored_unit" in result.axis_differences


def test_resolved_spec_round_trips_through_its_own_serialisation() -> None:
    registry = _registry()
    resolved = resolve_spec(_spec(), registry=registry)
    again = resolve_spec(resolved.as_dict(), registry=registry)
    assert again.fingerprint.run == resolved.fingerprint.run


def test_declared_causal_and_fold_safe_flags_are_derived_for_the_whole_chain() -> None:
    registry = _registry()
    causal_chain = resolve_spec(_spec(), registry=registry)
    assert causal_chain.is_causal is True

    peeking = resolve_spec(_spec(baseline={"id": "whole_session_z"}), registry=registry)
    assert peeking.is_causal is False
    assert peeking.is_fold_safe is True
