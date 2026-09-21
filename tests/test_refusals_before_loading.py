"""What the plan refuses or warns about before any recording is read.

Each test pins one finding of the third audit round: a mistake the spec or
the data makes visible before loading has to be refused during negotiation,
with a refusal the CLI can tell from a crash, rather than after the features
were computed or not at all. The tests that claim "before loading" use the
no_loading fixture, which fails the test if any recording is read, and they
resolve the spec outside the raises block so the refusal is known to come
from the plan.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.context import WaveformSource
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.environment import factory_source_digest
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, MissingDataError, ShortcutBlocked, SpecError
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.protocols.base import SplitProtocol
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY, Registry
from eegbench.representation.features import DeStft
from eegbench.runner import _features, _layout, plan, run
from eegbench.shortcuts import precheck
from eegbench.spec import legacy_for_path, resolve_spec
from eegbench.spec.resolve import MISSING
from eegbench.statistics import UnitTable, permutation_null
from eegbench.tasks.classification import ClassificationTask

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    for adapter in (SyntheticAdapter, SeedAdapter):
        monkeypatch.setattr(adapter, "iter_recordings", must_not_load)
        monkeypatch.setattr(adapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)
    monkeypatch.setattr(SeedAdapter, "_load_recording", must_not_load)


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _verification_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject"},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4], "training_subjects": [5]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


# Tiers


@pytest.mark.parametrize("path", ["statistics", "statistics.materiality", "statistics.decision_rule"])
def test_a_tier_move_that_would_turn_a_statistics_rule_into_a_footnote_is_refused(path: str) -> None:
    with pytest.raises(SpecError, match="common ground"):
        resolve_spec(_small(comparability={"tiers": {path: 3}}))


# Statistics


def test_a_permutation_equal_to_the_observed_value_up_to_rounding_counts_as_extreme() -> None:
    table = UnitTable(
        run=np.zeros(4, dtype=np.int64),
        fold=np.array([0, 0, 1, 1]),
        subject=np.array([1, 1, 2, 2]),
        group=np.array([0, 1, 2, 3]),
        cell=np.array([0, 0, 1, 1]),
        y_true=np.array([0, 0, 1, 1]),
        y_pred=np.array([0, 1, 1, 1]),
        n_classes=2,
        subjects=np.array([1, 2]),
        fold_subject=np.array([0, 1]),
        extras={"run_labels": ["model=0"], "n_runs": 1, "n_folds": 2},
    )
    task = ClassificationTask()
    task.label_names = ("a", "b")
    task.label_level = LabelLevel.TRIAL
    exact = task.metric_under_weights(table, np.ones(2), y_true=table.y_true)
    null = permutation_null(table, task, exact + 1e-13, n=20, seed=0, unit="cell")
    assert null["p_value"] == 1.0


# Task and estimator parameters


def test_class_weight_by_task_label_is_canonical_and_reaches_the_estimator_as_label_codes() -> None:
    first = resolve_spec(_small(task={"id": "classification", "class_weight": {"class2": 2.0, "class0": 1.0, "class1": 1}}))
    second = resolve_spec(_small(task={"id": "classification", "class_weight": {"class0": 1, "class1": 1.0, "class2": 2}}))
    assert first.fingerprint.run == second.fingerprint.run
    record = run(first)
    assert record.folds[0].effective_params["class_weight"] == {0: 1.0, 1: 1.0, 2: 2.0}


def test_class_weight_that_leaves_a_task_label_out_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_small(task={"id": "classification", "class_weight": {"class0": 1.0, "class1": 2.0}}))
    with pytest.raises(CapabilityError, match="class_weight must name every task label"):
        plan(spec)


@pytest.mark.parametrize(
    "params, match",
    [({"bootstrap": False, "max_samples": 0.5}, "max_samples"), ({"bootstrap": False, "oob_score": True}, "oob_score")],
)
def test_random_forest_parameters_that_contradict_each_other_are_refused_at_resolve(
    params: dict[str, Any], match: str
) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(_small(model={**SMALL_MODEL, **params}))


def test_an_integer_max_features_above_the_planned_width_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_small(model={**SMALL_MODEL, "max_features": 100000}))
    with pytest.raises(CapabilityError, match="max_features=100000 exceeds the 72 columns"):
        plan(spec)


def test_the_dataset_labels_inside_one_task_label_are_a_set() -> None:
    written = [["class2", "class1"], ["class1", "class2"]]
    runs = {
        resolve_spec(_small(task={"id": "classification", "label_space": {"zero": ["class0"], "other": sources}})).fingerprint.run
        for sources in written
    }
    assert len(runs) == 1


# Features


def test_a_misspelled_stft_window_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="window"):
        resolve_spec(_small(features={"id": "de_stft", "window": "hann_typo"}))


@pytest.mark.parametrize(
    "edges, match",
    [
        ([["delta", "1", 4], ["theta", 4, 8]], "numbers in Hz"),
        ([["delta", True, 4], ["theta", 4, 8]], "numbers in Hz"),
        ([["delta", -1, 4], ["theta", 4, 8]], "below 0 Hz"),
        ([], "non-empty"),
        (["abc"], "band edge"),
    ],
)
def test_band_edges_that_are_not_non_negative_numbers_are_refused_at_resolve(edges: list[Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(_small(features={"id": "de_stft", "bands": {"name": "custom", "edges": edges}}))


def test_features_that_do_not_declare_their_band_count_cannot_be_contrasted(
    local_registry: Registry, no_loading: None
) -> None:
    class Unbanded:
        id = "unbanded"
        causal = True
        fold_safe = True
        state_scope = "none"

        def extract(self, epochs: Any) -> Any:
            return DeStft().extract(epochs)

    local_registry.register("features", "unbanded", Unbanded, causal=True, fold_safe=True)
    spec = resolve_spec(_small(features={"id": "unbanded"}), registry=local_registry)
    with pytest.raises(CapabilityError, match="does not declare n_bands"):
        plan(spec, registry=local_registry)


# Contrasts as a step


def test_a_contrasts_step_that_the_order_does_not_place_is_refused() -> None:
    with pytest.raises(SpecError, match="must say where it runs"):
        resolve_spec(_small(contrasts={"id": "band_contrasts"}, assembly={"id": "contrast_lag", "lags_sec": [0, 5]}))


def test_an_order_that_places_contrasts_without_a_contrasts_step_is_refused() -> None:
    order = ["features", "smoother", "contrasts", "baseline", "assembly"]
    with pytest.raises(SpecError, match="the contrasts section is none"):
        resolve_spec(_small(representation={"order": order}))


def _design(spec: dict[str, Any]) -> tuple[Any, Any]:
    p = plan(resolve_spec(spec))
    features, _ = _features(p, lambda message: None, [])
    layout = _layout(p.controls, features.index, None)
    represented = features
    for name in p.spec.section("representation")["order"]:
        if name in p.steps:
            represented = p.steps[name].apply(represented, layout)
    return p, p.assembler.assemble(represented, layout)


def test_contrasts_taken_as_a_step_match_the_assembly_contrasts_up_to_rounding() -> None:
    in_assembly, assembled = _design(_small())
    as_step, stepped = _design(
        _small(
            contrasts={"id": "band_contrasts", "band_contrasts": "adjacent_4"},
            assembly={"id": "contrast_lag", "band_contrasts": "none", "lags_sec": [0, 5]},
            representation={"order": ["features", "smoother", "contrasts", "baseline", "assembly"]},
        )
    )
    assert in_assembly.expected_width == as_step.expected_width == stepped.n_columns == assembled.n_columns
    assert np.allclose(assembled.x, stepped.x, rtol=0.0, atol=1e-9)


# Protocols and tasks


def test_a_verification_task_on_a_classification_protocol_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_verification_spec(protocol={"id": "within_subject_cross_session"}))
    with pytest.raises(CapabilityError, match="gallery protocol"):
        plan(spec)


def test_a_classification_task_on_the_gallery_protocol_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_small(protocol={"id": "verification_gallery"}))
    with pytest.raises(CapabilityError, match="not for classification"):
        plan(spec)


def test_a_scorer_that_learns_from_training_subjects_is_refused_when_the_gallery_has_none(no_loading: None) -> None:
    spec = resolve_spec(_verification_spec(protocol={"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4, 5]}))
    with pytest.raises(CapabilityError, match="learns from training subjects"):
        plan(spec)


def test_preprocessing_on_a_gallery_without_training_subjects_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(
        _verification_spec(
            protocol={"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4, 5]},
            model={"id": "cosine"},
            preprocessing=[{"id": "standard_scaler"}],
        )
    )
    with pytest.raises(CapabilityError, match="preprocessing steps are fitted on training subjects"):
        plan(spec)


@pytest.mark.parametrize("protocol_id", ["within_subject_cross_session", "cross_subject"])
def test_an_exclusion_that_removes_every_trial_is_refused_before_loading(protocol_id: str, no_loading: None) -> None:
    spec = resolve_spec(_small(protocol={"id": protocol_id, "exclude_trials": [1, 2, 3, 4, 5, 6]}))
    with pytest.raises(CapabilityError, match="removes every trial"):
        plan(spec)


def test_training_trials_that_all_carry_one_label_are_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(
        _small(
            protocol={"id": "within_session", "test_trials": [2, 3, 5, 6]},
            baseline={"id": "none"},
            assembly={"id": "flatten"},
        )
    )
    with pytest.raises(CapabilityError, match="all carry the same task label"):
        plan(spec)


def test_a_coverage_skip_that_removes_every_training_epoch_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_small(task={"id": "classification", "coverage": {"skip_after_boundary_sec": 12}}))
    with pytest.raises(CapabilityError, match="removes every epoch"):
        plan(spec)


def test_a_pca_with_more_components_than_the_smallest_fold_has_training_rows_is_refused_before_loading(
    no_loading: None,
) -> None:
    spec = resolve_spec(_small(preprocessing=[{"id": "pca", "n_components": 60}]))
    with pytest.raises(CapabilityError, match="50 training rows the smallest fold"):
        plan(spec)


@pytest.mark.parametrize("protocol_id", sorted(REGISTRY.available("protocol")))
def test_every_registered_protocol_declares_what_the_plan_reasons_from(protocol_id: str) -> None:
    protocol = REGISTRY.build("protocol", protocol_id, {})
    assert isinstance(protocol, SplitProtocol)
    assert protocol.task_family in ("predictor", "scorer")


# Shortcuts


def test_a_stream_that_carries_test_trials_into_training_features_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(
        _small(
            protocol={"id": "within_session", "test_trials": [1, 2]},
            baseline={"id": "causal_running_mean", "reset": "per_session"},
        )
    )
    with pytest.raises(ShortcutBlocked, match="stream reaches test trial"):
        plan(spec)


def test_a_session_level_label_on_a_protocol_that_tests_one_session_per_fold_is_refused_before_loading(
    no_loading: None,
) -> None:
    spec = resolve_spec(_small(dataset={"label_level": "session"}))
    with pytest.raises(ShortcutBlocked, match="collinear"):
        plan(spec)


def test_a_session_level_label_is_allowed_on_a_protocol_that_holds_out_subjects() -> None:
    assert not precheck(LabelLevel.SESSION, LabelLevel.SUBJECT, test_group_level=LabelLevel.SUBJECT).blocking
    assert precheck(LabelLevel.SESSION, LabelLevel.SESSION, test_group_level=LabelLevel.SESSION).blocking


def test_the_replayed_stimulus_warning_names_only_steps_that_carry_state_across_trials() -> None:
    record = run(resolve_spec(_small(dataset={"repeated_stimuli": True}, assembly={"id": "flatten"})))
    text = " ".join(record.warnings)
    assert "baseline 'causal_running_mean'" in text
    assert "smoother 'kalman_local_level'" not in text


# Data manifest


def test_a_manifest_row_without_a_content_identity_is_refused_before_loading(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    rows = [{"subject_id": subject, "session_id": session} for subject in (1, 2, 3) for session in (1, 2)]
    monkeypatch.setattr(SyntheticAdapter, "manifest", lambda self, root=None: rows)
    spec = resolve_spec(_small())
    with pytest.raises(CapabilityError, match="carries no content identity"):
        plan(spec)


def test_a_manifest_listing_a_recording_twice_is_refused_before_loading(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    listed = SyntheticAdapter.manifest
    monkeypatch.setattr(SyntheticAdapter, "manifest", lambda self, root=None: listed(self, root) + listed(self, root)[:1])
    spec = resolve_spec(_small())
    with pytest.raises(CapabilityError, match="more than once"):
        plan(spec)


def test_a_waveform_reread_that_does_not_match_the_planned_manifest_is_refused() -> None:
    shape = {"n_subjects": 2, "n_sessions": 1, "n_trials": 2, "epochs_per_trial": 3, "n_channels": 2}
    adapter = SyntheticAdapter(**shape)
    index = adapter.load(None).index
    montage = REGISTRY.build("montage", "all_channels", {})
    matching = WaveformSource(adapter, montage, None, index, planned_rows=adapter.manifest())
    assert np.array_equal(matching.rows(np.array([4, 0])), adapter.load(None).x[[4, 0]])
    other = SyntheticAdapter(**shape, seed=9).manifest()
    moved = WaveformSource(adapter, montage, None, index, planned_rows=other)
    with pytest.raises(CapabilityError, match="data manifest"):
        moved.rows(np.array([0]))


def test_a_persistent_hash_cache_is_named_in_the_plan_warnings(tmp_path: Path, no_loading: None) -> None:
    spec = resolve_spec(_small(execution={"n_jobs": 1, "hash_cache": True, "cache_dir": str(tmp_path)}))
    assert any("persistent cache" in warning for warning in plan(spec).warnings)


def test_a_run_records_where_its_checksums_came_from() -> None:
    assert run(resolve_spec(_small())).data["checksum_source"] == "content"


# Controls


def test_a_calibration_trial_the_protocol_keeps_is_warned_about(no_loading: None) -> None:
    controls = {"clip_order_permutation": {"enabled": True}}
    seeds = {"model": [42], "control": [11]}
    kept = resolve_spec(_small(protocol={"id": "within_subject_cross_session"}, controls=controls, seeds=seeds))
    excluded = resolve_spec(_small(controls=controls, seeds=seeds))
    assert any("calibration trial 2" in warning for warning in plan(kept).warnings)
    assert not any("calibration trial" in warning for warning in plan(excluded).warnings)


# Seeds


@pytest.mark.parametrize(
    "sections, match",
    [
        ({"seeds": {"model": [-1]}}, r"seeds\.model\[0\]"),
        ({"seeds": {"model": [2**32]}}, r"seeds\.model\[0\]"),
        ({"seeds": {"model": [1], "control": [-1]}}, r"seeds\.control\[0\]"),
        ({"statistics": {"subject_bootstrap": {"seed": -1}}}, "subject_bootstrap.seed"),
        ({"statistics": {"label_permutation_null": {"seed": 2**32}}}, "label_permutation_null.seed"),
        ({"controls": {"clip_order_permutation": {"enabled": True, "seed": -5}}}, "clip_order_permutation.seed"),
    ],
)
def test_a_seed_outside_what_numpy_accepts_is_refused_at_resolve(sections: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(_small(**sections))


def test_the_largest_seed_numpy_accepts_resolves() -> None:
    assert resolve_spec(_small(seeds={"model": [0, 2**32 - 1]})).section("seeds")["model"] == [0, 2**32 - 1]


# Legacy values


def test_a_legacy_value_for_an_undeclared_parameter_is_refused_at_registration() -> None:
    with pytest.raises(ValueError, match="legacy"):
        Registry().register("smoother", "x", lambda **kw: kw, defaults={"alpha": 0.1}, legacy={"beta": 1})


def test_only_a_declared_legacy_value_fills_a_missing_field() -> None:
    fields = {"controls.clip_order_permutation.enabled": True, "dataset.id": "synthetic", "task.id": "classification"}
    assert legacy_for_path("controls.clip_order_permutation.rng_scope", fields) == "global_walk"
    assert legacy_for_path("task.balanced_accuracy_classes", fields) == "present"
    assert legacy_for_path("dataset.drift", fields) is MISSING


# Component sources


class OutsideForest(RandomForestEstimator):
    """A random forest registered from outside eegbench, for the component source digest."""


def test_a_component_from_outside_eegbench_puts_its_source_digest_in_the_reproducibility_tier(
    local_registry: Registry,
) -> None:
    forest = REGISTRY.get("estimator", "random_forest")
    local_registry.register(
        "estimator", "outside_forest", OutsideForest, defaults=forest.defaults, types=forest.types, choices=forest.choices
    )
    spec = resolve_spec(_small(model={"id": "outside_forest", "n_estimators": 5}), registry=local_registry)
    expected = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()[:16]
    assert spec.fingerprint.fields["environment.components.model"] == expected
    assert spec.fingerprint.tiers["environment.components.model"] == 3


def test_a_component_inside_a_package_is_covered_by_every_file_of_that_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "eegbench_outside_package"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "helpers.py").write_text("SCALE = 1\n", encoding="utf-8")
    (package / "component.py").write_text(
        "from eegbench_outside_package.helpers import SCALE\n\n\nclass Scaled:\n    scale = SCALE\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module = importlib.import_module("eegbench_outside_package.component")
        before = factory_source_digest(module.Scaled)
        (package / "helpers.py").write_text("SCALE = 2\n", encoding="utf-8")
        assert before is not None
        assert factory_source_digest(module.Scaled) != before
    finally:
        for name in ("eegbench_outside_package.component", "eegbench_outside_package.helpers", "eegbench_outside_package"):
            sys.modules.pop(name, None)


# SEED files


def test_a_seed_tree_missing_subjects_is_not_a_complete_walk(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES}, trials=15, seconds=1)
    assert SeedAdapter(n_trials=15).capabilities(root).extras["complete_walk"] is False


def test_a_corrupt_recording_file_is_refused_as_missing_data_while_reading_capabilities(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    (root / "Preprocessed_EEG" / f"1_{THREE_DATES[0]}.mat").write_bytes(b"not a mat file at all")
    with pytest.raises(MissingDataError, match="readable"):
        SeedAdapter(n_trials=3).capabilities(root)


# Estimator outputs


class _Scores:
    def __init__(self, mode: str, classes: np.ndarray) -> None:
        self.mode = mode
        self.classes = classes

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), int(self.classes[0]), dtype=np.int64)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        if self.mode == "none":
            return None
        if self.mode == "nan":
            return np.full((len(x), len(self.classes)), np.nan)
        return np.ones((len(x), len(self.classes) + 1))

    def effective_params(self) -> dict[str, Any]:
        return {"id": "scripted_scores", "mode": self.mode}


class ScriptedScores:
    """A predictor whose decision scores are wrong in a chosen way."""

    id = "scripted_scores"
    family = "predictor"
    input_kind = "design"
    provides_scores = True
    is_stochastic = False
    needs_inner_split = False

    def __init__(self, mode: str = "nan") -> None:
        self.mode = mode

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> _Scores:
        return _Scores(self.mode, np.unique(y))


@pytest.mark.parametrize(
    "mode, match",
    [("nan", "not all finite"), ("wide", "score column"), ("none", "gave no class probabilities")],
)
def test_decision_scores_the_task_cannot_use_are_refused(local_registry: Registry, mode: str, match: str) -> None:
    local_registry.register(
        "estimator", "scripted_scores", ScriptedScores, defaults={"mode": "nan"}, choices={"mode": ("nan", "wide", "none")}
    )
    spec = resolve_spec(
        _small(
            model={"id": "scripted_scores", "mode": mode},
            task={"id": "classification", "scored_unit": {"kind": "trial_mean", "vote": "probability"}},
        ),
        registry=local_registry,
    )
    with pytest.raises(CapabilityError, match=match):
        run(spec, registry=local_registry)
