"""The spec layer, hardened against the ways the first version could lie.

Every test here corresponds to a finding from the gap audit: a comparison
verdict that contradicted the hash, a default that lived only in a function
body, a typo that was silently accepted, a tier move that silently did
nothing, or a field that should have been visible to the comparison engine and
was not.
"""
from pathlib import Path

import pytest

from eegbench.errors import EegBenchRefusal, SpecError, UnknownComponentError
from eegbench.registry import REGISTRY, Registry
from eegbench.spec import compare, load_spec_file, resolve_spec
from eegbench.spec.yaml_io import load_yaml

DESIGN_DOCUMENT_EXAMPLE = """
run:
  name: seed_rf_causal_baseline
dataset:
  id: seed
  montage: all62
features:
  id: de_stft
  params: {win_sec: 1.0, hop_sec: 1.0, bands: five_standard}
baseline:
  id: causal_running_mean
smoother:
  id: kalman_local_level
  params: {alpha: 0.05, gain_ramp: [0.50, 0.05], reset: per_trial}
assembly:
  band_contrasts: adjacent_4
  lags_sec: [0, 5, 15]
  lag_mode: difference
protocol:
  id: within_subject_cross_session
  exclude_trials: [2]
task:
  id: classification
  scored_unit: {kind: epoch}
  coverage: {skip_after_boundary_sec: 60}
  metric: balanced_accuracy
model:
  id: random_forest
  params: {n_estimators: 200, max_features: sqrt}
controls:
  clip_order_permutation: {enabled: true, variant: calibration_first, seed: 11}
statistics:
  subject_bootstrap: {n: 10000}
  label_permutation_null: {n: 1000, unit: cell}
  materiality: {minimum_effect: 0.02}
seeds:
  model: [42, 43, 44, 45, 46]
"""


def _base() -> dict:
    return {
        "run": {"name": "hardening"},
        "dataset": {"id": "synthetic", "n_subjects": 3, "n_sessions": 2},
        "features": {"id": "de_stft"},
        "smoother": {"id": "kalman_local_level"},
        "baseline": {"id": "causal_running_mean"},
        "assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0, 5]},
        "protocol": {"id": "within_subject_cross_session", "exclude_trials": [2]},
        "task": {"id": "classification", "coverage": {"skip_after_boundary_sec": 2}},
        "model": {"id": "random_forest", "n_estimators": 20},
        "seeds": {"model": [42]},
    }


def _with(**sections: object) -> dict:
    spec = _base()
    spec.update(sections)
    return spec


def test_refusals_share_one_base_class_so_the_cli_can_tell_them_from_crashes() -> None:
    error = UnknownComponentError("unknown smoother 'x'")
    assert isinstance(error, KeyError)
    assert isinstance(error, EegBenchRefusal)
    assert str(error) == "unknown smoother 'x'"
    assert issubclass(SpecError, EegBenchRefusal)


def test_yaml_with_a_duplicate_key_is_refused_with_the_key_and_line() -> None:
    text = "model:\n  n_estimators: 200\n  n_estimators: 300\n"
    with pytest.raises(SpecError, match="n_estimators.*line 3"):
        load_yaml(text)


def test_yaml_reads_exponent_floats_as_numbers() -> None:
    assert load_yaml("alpha: 5e-2")["alpha"] == pytest.approx(0.05)
    assert isinstance(load_yaml("alpha: 5e-2")["alpha"], float)


def test_an_integral_float_for_an_integer_parameter_is_the_same_run() -> None:
    a = resolve_spec(_with(model={"id": "random_forest", "n_estimators": 20}))
    b = resolve_spec(_with(model={"id": "random_forest", "n_estimators": 20.0}))
    assert a.fingerprint.run == b.fingerprint.run
    assert isinstance(b.section("model")["n_estimators"], int)


def test_a_non_integral_value_for_an_integer_parameter_is_refused() -> None:
    with pytest.raises(SpecError, match="n_estimators"):
        resolve_spec(_with(model={"id": "random_forest", "n_estimators": 20.5}))


def test_a_string_for_a_float_parameter_is_refused_at_parse_time() -> None:
    with pytest.raises(SpecError, match="alpha"):
        resolve_spec(_with(smoother={"id": "kalman_local_level", "alpha": "5e-2"}))


def test_hash_and_comparison_agree_on_untyped_values() -> None:
    """1 and 1.0 may mean different things (max_features); both layers must say so."""
    registry = Registry()
    registry.register("dataset", "toy", lambda **kw: kw, defaults={"knob": None})
    for kind, cid in (("features", "f"), ("baseline", "none"), ("smoother", "none"),
                      ("contrasts", "none"), ("assembly", "flatten")):
        registry.register(kind, cid, lambda **kw: kw, causal=True, fold_safe=True)
    registry.register("montage", "all_channels", lambda **kw: kw, causal=True, fold_safe=True)
    registry.register("protocol", "p", lambda **kw: kw)
    registry.register("task", "t", lambda **kw: kw)
    registry.register("estimator", "e", lambda **kw: kw)

    def spec(knob: object) -> dict:
        return {"dataset": {"id": "toy", "knob": knob}, "features": {"id": "f"},
                "protocol": {"id": "p"}, "task": {"id": "t"}, "model": {"id": "e"}}

    for left, right in ((1, 1.0), (True, 1)):
        a = resolve_spec(spec(left), registry=registry)
        b = resolve_spec(spec(right), registry=registry)
        result = compare(a, b, registry=registry)
        assert a.fingerprint.tier1 != b.fingerprint.tier1
        assert "dataset.knob" in result.blocking_differences


def test_an_invalid_component_value_is_refused_at_parse_time_not_at_run_time() -> None:
    with pytest.raises(SpecError, match="smoother"):
        resolve_spec(_with(smoother={"id": "kalman_local_level", "reset": "per_clip"}))


def test_nested_task_defaults_are_expanded_before_hashing() -> None:
    omitted = resolve_spec(_with(task={"id": "classification",
                                       "coverage": {"skip_after_boundary_sec": 2}}))
    explicit = resolve_spec(_with(task={"id": "classification",
                                        "coverage": {"skip_after_boundary_sec": 2,
                                                     "applies_to": ["train", "score"]}}))
    assert omitted.fingerprint.run == explicit.fingerprint.run
    assert "task.coverage.applies_to" in omitted.fingerprint.fields


def test_scored_unit_shorthand_and_mapping_are_the_same_run() -> None:
    short = resolve_spec(_with(task={"id": "classification", "scored_unit": "epoch"}))
    full = resolve_spec(_with(task={"id": "classification", "scored_unit": {"kind": "epoch"}}))
    assert short.fingerprint.run == full.fingerprint.run


@pytest.mark.parametrize(
    ("section", "payload", "offending"),
    [
        ("seeds", {"modle": [1, 2]}, "modle"),
        ("comparability", {"tierz": {"montage": 2}}, "tierz"),
        ("statistics", {"subject_bootstrapp": {"n": 10}}, "subject_bootstrapp"),
        ("execution", {"njobs": 4}, "njobs"),
        ("representation", {"ordr": []}, "ordr"),
        ("run", {"nmae": "x"}, "nmae"),
    ],
)
def test_plain_sections_refuse_keys_they_do_not_declare(
    section: str, payload: dict, offending: str
) -> None:
    with pytest.raises(SpecError, match=offending):
        resolve_spec(_with(**{section: payload}))


def test_a_tier_move_naming_a_field_that_does_not_exist_is_refused() -> None:
    with pytest.raises(SpecError, match="montag"):
        resolve_spec(_with(comparability={"tiers": {"montag": 2}}))


def test_common_ground_may_become_the_axis_but_never_a_footnote() -> None:
    with pytest.raises(SpecError, match="tier 3"):
        resolve_spec(_with(comparability={"tiers": {"protocol": 3}}))


def test_switching_a_control_on_and_off_is_comparable_once_that_control_is_moved() -> None:
    tiers = {"comparability": {"tiers": {"controls.clip_order_permutation": 2}}}
    on = resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True}},
                            seeds={"model": [42], "control": [11]}, **tiers))
    off = resolve_spec(_with(**tiers))
    result = compare(on, off)
    assert result.comparable, result.explain()
    assert any(path.startswith("controls.clip_order_permutation") for path in result.axis_differences)


def test_a_coverage_sweep_is_comparable_once_the_skip_is_moved() -> None:
    tiers = {"comparability": {"tiers": {"task.coverage.skip_after_boundary_sec": 2}}}
    zero = resolve_spec(_with(task={"id": "classification"}, **tiers))
    sixty = resolve_spec(_with(task={"id": "classification",
                                     "coverage": {"skip_after_boundary_sec": 60}}, **tiers))
    result = compare(zero, sixty)
    assert result.comparable, result.explain()
    assert "task.coverage.skip_after_boundary_sec" in result.axis_differences


def test_machine_paths_do_not_enter_the_fingerprint_and_the_experiment_key_ignores_tier_3() -> None:
    here = resolve_spec(_with(execution={"data_roots": {"synthetic": "C:/data"}, "n_jobs": 1}))
    there = resolve_spec(_with(execution={"data_roots": {"synthetic": "X:/other"}, "n_jobs": 8}))
    assert not any("data_roots" in path for path in here.fingerprint.fields)
    assert here.fingerprint.experiment == there.fingerprint.experiment


def test_code_and_package_versions_are_in_the_reproducibility_tier() -> None:
    spec = resolve_spec(_base())
    fields = spec.fingerprint.tier_fields(3)
    for key in ("environment.eegbench", "environment.eegbench_source", "environment.numpy",
                "environment.scikit_learn", "environment.scipy", "environment.python"):
        assert key in fields


def test_the_causal_verdict_is_a_field_the_comparison_engine_can_see() -> None:
    causal = resolve_spec(_base())
    peeking = resolve_spec(_with(baseline={"id": "whole_session_z"}))
    assert causal.fingerprint.fields["derived.causal"] is True
    result = compare(causal, peeking)
    assert "derived.causal" in result.axis_differences
    assert any("deployable" in note for note in result.notes)


def _without(spec: object, path: str) -> object:
    from eegbench.spec.fingerprint import build_fingerprint

    fields = dict(spec.fingerprint.fields)
    tiers = dict(spec.fingerprint.tiers)
    fields.pop(path)
    tiers.pop(path)
    return build_fingerprint(fields, tiers)


def test_a_field_missing_from_an_older_record_without_a_legacy_value_is_a_difference() -> None:
    new = resolve_spec(_base())
    result = compare(new, _without(new, "dataset.drift"))
    assert not result.comparable
    assert "dataset.drift" in result.blocking_differences


def test_a_field_missing_from_an_older_record_is_filled_from_the_declared_legacy_value() -> None:
    new = resolve_spec(_base())
    result = compare(new, _without(new, "task.balanced_accuracy_classes"))
    assert result.comparable, result.explain()
    assert "task.balanced_accuracy_classes" not in result.axis_differences
    assert any("task.balanced_accuracy_classes" in note for note in result.notes)


def test_a_legacy_value_that_differs_from_the_present_value_stays_a_difference() -> None:
    new = resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True}},
                             seeds={"model": [42], "control": [11]}))
    result = compare(new, _without(new, "controls.clip_order_permutation.rng_scope"))
    differing = set(result.blocking_differences) | set(result.axis_differences) | set(result.recorded_differences)
    assert "controls.clip_order_permutation.rng_scope" in differing


def test_a_representation_step_that_is_not_fold_safe_is_refused() -> None:
    registry = Registry()
    for kind, cid in (("features", "f"), ("smoother", "none"), ("contrasts", "none"), ("assembly", "flatten")):
        registry.register(kind, cid, lambda **kw: kw, causal=True, fold_safe=True)
    registry.register("baseline", "cross_subject_z", lambda **kw: kw, causal=True, fold_safe=False)
    registry.register("dataset", "toy", lambda **kw: kw)
    registry.register("montage", "all_channels", lambda **kw: kw, causal=True, fold_safe=True)
    registry.register("protocol", "p", lambda **kw: kw)
    registry.register("task", "t", lambda **kw: kw)
    registry.register("estimator", "e", lambda **kw: kw)
    spec = {"dataset": {"id": "toy"}, "features": {"id": "f"},
            "baseline": {"id": "cross_subject_z"}, "protocol": {"id": "p"},
            "task": {"id": "t"}, "model": {"id": "e"}}
    with pytest.raises(SpecError, match="fold_safe"):
        resolve_spec(spec, registry=registry)


def test_control_seeds_live_with_the_other_seeds_in_tier_3() -> None:
    a = resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True}},
                           seeds={"model": [42], "control": [11]}))
    b = resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True}},
                           seeds={"model": [42], "control": [7, 8, 9]}))
    assert a.fingerprint.tiers["seeds.control"] == 3
    assert compare(a, b).comparable


def test_a_seed_written_inside_a_control_is_moved_to_the_seed_list() -> None:
    spec = resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True, "seed": 11}}))
    assert spec.section("seeds")["control"] == [11]
    assert "seed" not in spec.section("controls")["clip_order_permutation"]


def test_a_seeded_control_without_any_control_seed_is_refused() -> None:
    with pytest.raises(SpecError, match="seeds.control"):
        resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True}}))


def test_two_different_seeds_for_the_same_control_are_refused() -> None:
    with pytest.raises(SpecError, match="seed"):
        resolve_spec(_with(controls={"clip_order_permutation": {"enabled": True, "seed": 11}},
                           seeds={"model": [42], "control": [7]}))


def test_extends_merges_a_base_spec_and_hashes_the_merged_result(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "run: {name: base}\n"
        "dataset: {id: synthetic, n_subjects: 3, n_sessions: 2}\n"
        "features: {id: de_stft}\n"
        "protocol: {id: within_subject_cross_session}\n"
        "task: {id: classification}\n"
        "model: {id: random_forest, n_estimators: 20}\n",
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\nrun: {name: child}\nmodel: {n_estimators: 30}\n", encoding="utf-8"
    )
    child = load_spec_file(tmp_path / "child.yaml")
    assert child.section("model")["n_estimators"] == 30
    assert child.component_id("dataset") == "synthetic"
    assert child.name == "child"


def test_extends_refuses_a_cycle(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(SpecError, match="cycle"):
        load_spec_file(tmp_path / "a.yaml")


def test_the_design_documents_own_example_spec_resolves() -> None:
    spec = resolve_spec(load_yaml(DESIGN_DOCUMENT_EXAMPLE))
    assert spec.component_id("assembly") == "contrast_lag"
    assert spec.section("smoother")["initial_gain"] == pytest.approx(0.5)
    assert spec.section("seeds")["control"] == [11]
    assert spec.section("statistics")["subject_bootstrap"]["n"] == 10000


def test_a_gain_ramp_whose_steady_state_is_not_alpha_is_refused() -> None:
    with pytest.raises(SpecError, match="gain_ramp"):
        resolve_spec(_with(smoother={"id": "kalman_local_level", "alpha": 0.05,
                                     "gain_ramp": [0.5, 0.02]}))


def test_named_tables_are_expanded_into_the_fingerprint() -> None:
    """Editing the band edges behind a name must move the fingerprint."""
    spec = resolve_spec(_base())
    fields = spec.fingerprint.fields
    assert fields["features.bands.edges"][0] == ["delta", 1, 4]
    assert fields["assembly.band_contrasts.pairs"] == [[0, 1], [1, 2], [2, 3], [3, 4]]


def test_a_named_montage_records_its_channel_list() -> None:
    spec = resolve_spec(_with(montage={"id": "glasses4_t7"}))
    assert spec.section("montage")["channels"] == ["F8", "FT8", "T7", "TP7"]


def test_the_forest_records_every_sklearn_parameter_not_only_the_declared_ones() -> None:
    model = resolve_spec(_base()).section("model")
    for name in ("ccp_alpha", "max_samples", "min_impurity_decrease", "oob_score",
                 "monotonic_cst", "max_leaf_nodes", "min_weight_fraction_leaf"):
        assert name in model


def test_every_registered_component_resolves_with_its_own_defaults() -> None:
    """A registered component whose defaults do not survive resolution is dead on arrival."""
    for kind in ("montage", "features", "contrasts", "baseline", "smoother", "assembly", "fold_step"):
        for cid in REGISTRY.available(kind):
            if cid in ("custom", "reference_channel", "leace"):
                continue
            REGISTRY.validate(kind, cid, REGISTRY.resolve_params(kind, cid, {}))


@pytest.mark.parametrize(
    ("kind", "cid", "needed"),
    [("montage", "custom", "channels"), ("baseline", "reference_channel", "channel"), ("fold_step", "leace", "concept")],
)
def test_the_components_left_out_of_the_defaults_loop_refuse_their_defaults_for_the_parameter_they_need(
    kind: str, cid: str, needed: str
) -> None:
    with pytest.raises(SpecError, match=needed):
        REGISTRY.validate(kind, cid, REGISTRY.resolve_params(kind, cid, {}))
