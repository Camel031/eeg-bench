"""User-caused errors are refused before any data is loaded.

Each test pins one spec or data mistake a user can make and the stage that
must refuse it: resolve_spec (the spec alone) or plan (the spec against the
dataset's declared capabilities). Every refusal must be a subclass of
EegBenchRefusal (SpecError, CapabilityError, MissingDataError), never a bare
ValueError or a traceback from deep inside a run. Where a test claims that
nothing was loaded, the dataset adapters are patched so that reading a
recording fails the test.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import savemat

from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.controls.clip_order import ClipOrderPermutation
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError, EegBenchRefusal, MissingDataError, SpecError
from eegbench.estimators.fold_steps import PcaStep
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import plan
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout

SEVEN_BANDS: dict[str, Any] = {
    "name": "seven_custom",
    "edges": [
        ["b1", 1, 4], ["b2", 4, 8], ["b3", 8, 12], ["b4", 12, 16],
        ["b5", 16, 20], ["b6", 20, 30], ["b7", 30, 45],
    ],
}
ADJACENT_4_PAIRS = [[0, 1], [1, 2], [2, 3], [3, 4]]
TRIAL_SCOPED_STEPS: dict[str, Any] = {
    "smoother": {"id": "kalman_local_level", "reset": "per_trial"},
    "baseline": {"id": "causal_running_mean", "reset": "per_trial"},
    "assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0]},
}
VERIFICATION_SECTIONS: dict[str, Any] = {
    "dataset": {"subject_signature": 1.0},
    "protocol": {"id": "verification_gallery"},
    "model": {"id": "cosine"},
    "smoother": {"id": "none"},
    "baseline": {"id": "none"},
    "assembly": {"id": "flatten"},
}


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


def _seed_spec(root: Path, **dataset: Any) -> dict[str, Any]:
    return {
        "run": {"name": "seed_tree"},
        "dataset": {"id": "seed", "n_trials": 3, **dataset},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "seeds": {"model": [42]},
        "execution": {"n_jobs": 1, "data_roots": {"seed": str(root)}},
    }


def _verification_spec(task: dict[str, Any], **sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{**VERIFICATION_SECTIONS, "task": task, **sections})


class _LabelsOnlyEstimator:
    """A predictor that declares no class scores."""

    id = "labels_only"
    family = "predictor"
    is_stochastic = False
    needs_inner_split = False
    input_kind = "design"


class _InertControl:
    """A control that is enabled but has no application point."""

    id = "inert_control"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)


class _ReverseOrderControl:
    """A second control that sets the streaming order."""

    id = "reverse_order"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def layout(self, index: EpochIndex, seed: int | None) -> StreamLayout:
        return StreamLayout.natural(index)


# Clip order permutation


def test_a_calibration_trial_outside_the_trial_list_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True, "calibration_trial": 9}},
        seeds={"model": [42], "control": [1]},
    ))
    with pytest.raises(CapabilityError, match="calibration trial 9"):
        plan(resolved)


def test_clip_order_layout_refuses_a_recording_that_lacks_the_calibration_trial() -> None:
    index = EpochIndex(
        subject_id=[1] * 10,
        session_id=[1] * 6 + [2] * 4,
        trial_id=[1, 1, 2, 2, 3, 3, 1, 1, 3, 3],
        label=[0, 0, 1, 1, 2, 2, 0, 0, 2, 2],
        onset_sec=[0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        label_level=LabelLevel.TRIAL,
        fs=200.0,
        label_names=("a", "b", "c"),
        hop_sec=1.0,
    )
    control = ClipOrderPermutation(enabled=True, variant="calibration_first", calibration_trial=2)
    with pytest.raises(CapabilityError, match="session 2"):
        control.layout(index, seed=1)


# Assembly


def test_a_lag_that_is_not_a_whole_number_of_hops_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        assembly={"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0, 2.5]}
    ))
    with pytest.raises(CapabilityError, match="lag 2.5 s is not a whole number of epochs"):
        plan(resolved)


def test_adjacent_4_written_as_a_mapping_is_refused_at_plan_on_seven_bands(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        features={"id": "de_stft", "bands": SEVEN_BANDS},
        assembly={
            "id": "contrast_lag",
            "band_contrasts": {"name": "adjacent_4", "pairs": ADJACENT_4_PAIRS},
            "lags_sec": [0],
        },
    ))
    with pytest.raises(CapabilityError, match="defined for 5 bands but the features have 7"):
        plan(resolved)


def test_a_mapping_whose_n_bands_contradicts_the_registered_set_is_refused_at_resolve() -> None:
    spec = synthetic_spec(assembly={
        "id": "contrast_lag",
        "band_contrasts": {"name": "adjacent_4", "pairs": ADJACENT_4_PAIRS, "n_bands": 7},
        "lags_sec": [0],
    })
    with pytest.raises(SpecError, match="defined for 5 bands, not 7"):
        resolve_spec(spec)


def test_the_all_pairs_alias_expands_to_the_ten_pairs_of_all_10() -> None:
    resolved = resolve_spec(synthetic_spec(
        assembly={"id": "contrast_lag", "band_contrasts": "all_pairs", "lags_sec": [0]}
    ))
    contrasts = resolved.section("assembly")["band_contrasts"]
    expected = [[a, b] for a in range(5) for b in range(a + 1, 5)]
    assert contrasts == {"name": "all_10", "pairs": expected, "n_bands": 5}


def test_an_explicit_pair_list_plans_with_the_width_its_pairs_give(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        assembly={"id": "contrast_lag", "band_contrasts": [[0, 2], [1, 4]], "lags_sec": [0, 5]}
    ))
    n_channels, n_bands, n_pairs, n_lags = 4, 5, 2, 2
    assert plan(resolved).expected_width == n_channels * (n_bands + n_pairs) * n_lags


@pytest.mark.parametrize(
    ("assembly", "match"),
    [
        pytest.param({"band_contrasts": "adjacent_9", "lags_sec": [0]}, "unknown band_contrasts", id="unknown_name"),
        pytest.param({"band_contrasts": "none", "lags_sec": [5]}, "must contain 0", id="lags_without_zero"),
        pytest.param({"band_contrasts": "none", "lags_sec": [0, 5, 5]}, "more than once", id="duplicate_lag"),
        pytest.param({"band_contrasts": [[-1, 2]], "lags_sec": [0]}, "non-negative", id="negative_band_index"),
        pytest.param(
            {"band_contrasts": {"pairs": [[0, 1]], "weights": 2}, "lags_sec": [0]},
            "does not take weights",
            id="unknown_mapping_key",
        ),
    ],
)
def test_a_malformed_assembly_parameter_is_refused_at_resolve(assembly: dict[str, Any], match: str) -> None:
    spec = synthetic_spec(assembly={"id": "contrast_lag", **assembly})
    with pytest.raises(SpecError, match=match):
        resolve_spec(spec)


# Fold step pca


def test_pca_n_components_of_one_point_zero_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="n_components"):
        resolve_spec(synthetic_spec(preprocessing=[{"id": "pca", "n_components": 1.0}]))


def test_an_integer_pca_n_components_above_the_planned_width_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(preprocessing=[{"id": "pca", "n_components": 10000}]))
    with pytest.raises(CapabilityError, match="exceeds the 72 columns"):
        plan(resolved)


@pytest.mark.parametrize(
    "shape",
    [pytest.param((4, 10), id="more_components_than_rows"), pytest.param((10, 3), id="more_components_than_columns")],
)
def test_pca_fit_refuses_an_integer_n_components_the_training_rows_cannot_give(shape: tuple[int, int]) -> None:
    x = np.random.default_rng(0).normal(size=shape)
    with pytest.raises(CapabilityError, match="n_components=5 exceeds"):
        PcaStep(n_components=5).fit(x)


# Random forest


@pytest.mark.parametrize(
    ("params", "match"),
    [
        pytest.param({"min_samples_leaf": 0}, "min_samples_leaf", id="min_samples_leaf_zero"),
        pytest.param({"criterion": "ginii"}, "criterion", id="criterion_typo"),
    ],
)
def test_an_invalid_random_forest_parameter_is_refused_at_resolve(params: dict[str, Any], match: str) -> None:
    spec = synthetic_spec(model={"id": "random_forest", "n_estimators": 5, **params})
    with pytest.raises(SpecError, match=match):
        resolve_spec(spec)


def test_a_fitted_forest_reports_the_feature_count_max_features_resolved_to() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 16))
    y = np.arange(24) % 3
    meta = FoldMeta(fold_id="f", train_rows=np.arange(24), test_rows=np.arange(0), n_jobs=1)
    fitted = RandomForestEstimator(n_estimators=3).fit(x, y, meta, seed=0)
    assert fitted.effective_params()["max_features_fitted"] == 4


# Verification


@pytest.mark.parametrize("name", ["template_k", "probe_k"])
def test_a_verification_k_above_the_epochs_a_session_holds_is_refused_at_plan(name: str, no_loading: None) -> None:
    # 6 trials of 12 epochs give 72 epochs per session.
    resolved = resolve_spec(_verification_spec({"id": "verification", name: 73}))
    with pytest.raises(CapabilityError, match=f"{name}=73 needs that many epochs"):
        plan(resolved)


def test_verification_k_counts_leave_out_the_trials_the_protocol_excludes(no_loading: None) -> None:
    # With trial 1 excluded, 5 trials of 12 epochs give 60 epochs per session.
    resolved = resolve_spec(_verification_spec(
        {"id": "verification", "probe_k": 61},
        protocol={"id": "verification_gallery", "exclude_trials": [1]},
    ))
    with pytest.raises(CapabilityError, match="offers 60"):
        plan(resolved)


# Classification template


def test_a_template_k_longer_than_the_scored_part_of_a_trial_is_refused_at_plan(no_loading: None) -> None:
    # 12 epochs per trial minus 2 skipped after the boundary leaves 10.
    resolved = resolve_spec(synthetic_spec(task={
        "id": "classification",
        "scored_unit": {"kind": "template", "k": 11},
        "coverage": {"skip_after_boundary_sec": 2},
    }))
    with pytest.raises(CapabilityError, match="template k=11"):
        plan(resolved)


def test_seed_declares_the_shortest_trial_length_read_from_the_file_headers(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    assert SeedAdapter(n_trials=3).capabilities(root).min_epochs_per_trial == 4


def test_a_template_of_ten_epochs_on_four_second_seed_trials_is_refused_at_plan(
    tmp_path: Path, no_loading: None
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root)
    spec["task"] = {"id": "classification", "scored_unit": {"kind": "template", "k": 10}}
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match="shortest trial has 4"):
        plan(resolved)


# SEED adapter


def test_seed_half_second_epochs_with_trial_lengths_from_the_feature_file_are_refused_at_resolve(
    tmp_path: Path,
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    with pytest.raises(SpecError, match="epoch_sec must be 1.0"):
        resolve_spec(_seed_spec(root, epoch_sec=0.5))


def test_seed_waveform_trial_lengths_cut_four_second_trials_into_eight_half_second_epochs(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    spec = _seed_spec(root, epoch_sec=0.5, trial_length_from="waveform")
    spec["features"] = {"id": "de_stft", "win_sec": 0.5, "hop_sec": 0.5}
    params = {k: v for k, v in resolve_spec(spec).section("dataset").items() if k != "id"}
    index = REGISTRY.build("dataset", "seed", params).load(root).index
    _, counts = np.unique(np.stack([index.session_id, index.trial_id]), axis=1, return_counts=True)
    assert counts.tolist() == [8] * 9


def test_a_seed_trial_subset_is_reflected_in_the_declared_trial_ids(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    assert SeedAdapter(n_trials=3, trials=[1, 3]).capabilities(root).trial_ids == (1, 3)


def _write_three_channel_locs(base: Path) -> None:
    lines = [f"{i + 1}\t0.0\t0.0\tCH{i}" for i in range(3)]
    (base / "channel_62_pos.locs").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_locs_file_listing_a_different_channel_count_than_the_recordings_is_refused_on_load(
    tmp_path: Path,
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    _write_three_channel_locs(tmp_path)
    with pytest.raises(MissingDataError, match="lists 3 channel"):
        SeedAdapter(n_trials=3).load(root)


def test_a_locs_file_listing_a_different_channel_count_is_refused_before_loading(
    tmp_path: Path, no_loading: None
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    _write_three_channel_locs(tmp_path)
    resolved = resolve_spec(_seed_spec(root))
    with pytest.raises(EegBenchRefusal, match="channel"):
        plan(resolved)


def test_a_feature_file_without_de_lds_is_refused_while_reading_capabilities(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    rng = np.random.default_rng(0)
    feature_file = root / "ExtractedFeatures_1s" / f"1_{THREE_DATES[0]}.mat"
    savemat(feature_file, {f"de_movingAve{t}": rng.normal(size=(4, 4, 5)) for t in range(1, 4)})
    with pytest.raises(MissingDataError, match="de_LDS1"):
        SeedAdapter(n_trials=3).capabilities(root)


def test_precomputed_features_reading_a_key_the_dataset_does_not_carry_are_refused_at_plan(
    tmp_path: Path, no_loading: None
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root, precomputed=["de_LDS"])
    spec["features"] = {"id": "precomputed", "key": "de_movingAve"}
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match="list it in dataset.precomputed"):
        plan(resolved)


# Protocols


@pytest.mark.parametrize(
    "protocol",
    [
        pytest.param({"id": "within_subject_cross_session", "exclude_trials": [99]}, id="within_subject_cross_session"),
        pytest.param({"id": "cross_subject", "exclude_trials": [99]}, id="cross_subject"),
        pytest.param({"id": "within_session", "test_trials": [5, 6], "exclude_trials": [99]}, id="within_session"),
    ],
)
def test_exclude_trials_naming_a_trial_the_dataset_lacks_is_refused_at_plan(
    protocol: dict[str, Any], no_loading: None
) -> None:
    resolved = resolve_spec(synthetic_spec(protocol=protocol, **TRIAL_SCOPED_STEPS))
    with pytest.raises(CapabilityError, match=re.escape("exclude_trials names trial(s) [99]")):
        plan(resolved)


def test_within_session_test_trials_naming_a_trial_the_dataset_lacks_are_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        protocol={"id": "within_session", "test_trials": [6, 99]}, **TRIAL_SCOPED_STEPS
    ))
    with pytest.raises(CapabilityError, match=re.escape("test_trials names trial(s) [99]")):
        plan(resolved)


def test_test_and_excluded_trials_that_leave_no_training_trial_are_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        protocol={"id": "within_session", "test_trials": [4, 5, 6], "exclude_trials": [1, 2, 3]},
        **TRIAL_SCOPED_STEPS,
    ))
    with pytest.raises(CapabilityError, match="leave no training trial"):
        plan(resolved)


def test_test_sessions_naming_a_session_the_dataset_lacks_are_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(protocol={"id": "within_subject_cross_session", "test_sessions": [7]}))
    with pytest.raises(CapabilityError, match=re.escape("test_sessions names session(s) [7]")):
        plan(resolved)


# Voting


def _labels_only_spec(vote: str) -> dict[str, Any]:
    return synthetic_spec(
        model={"id": "labels_only"},
        task={"id": "classification", "scored_unit": {"kind": "trial_mean", "vote": vote}},
    )


def test_probability_voting_is_refused_at_plan_for_an_estimator_without_scores(
    local_registry: Registry, no_loading: None
) -> None:
    local_registry.register("estimator", "labels_only", _LabelsOnlyEstimator)
    resolved = resolve_spec(_labels_only_spec("probability"), registry=local_registry)
    with pytest.raises(CapabilityError, match="does not declare provides_scores"):
        plan(resolved, registry=local_registry)


def test_majority_voting_plans_for_an_estimator_without_scores(local_registry: Registry, no_loading: None) -> None:
    local_registry.register("estimator", "labels_only", _LabelsOnlyEstimator)
    resolved = resolve_spec(_labels_only_spec("majority"), registry=local_registry)
    assert plan(resolved, registry=local_registry).estimator.id == "labels_only"


# Controls


def test_an_enabled_control_without_an_application_point_is_refused_at_plan(
    local_registry: Registry, no_loading: None
) -> None:
    local_registry.register("control", "inert_control", _InertControl, defaults={"enabled": False})
    resolved = resolve_spec(synthetic_spec(controls={"inert_control": {"enabled": True}}), registry=local_registry)
    with pytest.raises(CapabilityError, match="declares no application point"):
        plan(resolved, registry=local_registry)


def test_two_enabled_controls_that_both_set_the_stream_order_are_refused_at_plan(
    local_registry: Registry, no_loading: None
) -> None:
    local_registry.register("control", "reverse_order", _ReverseOrderControl, defaults={"enabled": False})
    spec = synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True}, "reverse_order": {"enabled": True}},
        seeds={"model": [42], "control": [1]},
    )
    resolved = resolve_spec(spec, registry=local_registry)
    with pytest.raises(CapabilityError, match="enable one at a time"):
        plan(resolved, registry=local_registry)


# Execution


def test_a_persistent_hash_cache_without_a_cache_dir_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(execution={"n_jobs": 1, "hash_cache": True}))
    with pytest.raises(CapabilityError, match="execution.cache_dir, which is not set"):
        plan(resolved)


# Montage


def test_all62_on_a_four_channel_dataset_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(montage={"id": "all62"}))
    with pytest.raises(CapabilityError, match="named set of 62 channels"):
        plan(resolved)


def test_a_named_fixed_montage_with_on_missing_drop_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="fixed set"):
        resolve_spec(synthetic_spec(montage={"id": "glasses4", "on_missing": "drop"}))


def test_a_custom_montage_whose_expect_n_disagrees_with_its_channels_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(montage={"id": "custom", "channels": ["CH0", "CH1"], "expect_n": 3}))
    with pytest.raises(CapabilityError, match="expects 3 channels, the dataset provides 2"):
        plan(resolved)


def test_a_rereference_other_than_none_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="rereference"):
        resolve_spec(synthetic_spec(montage={"id": "custom", "channels": ["CH0"], "rereference": "average"}))


# de_stft


def test_a_de_stft_window_longer_than_the_dataset_epoch_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(features={"id": "de_stft", "win_sec": 2.0, "hop_sec": 2.0}))
    with pytest.raises(CapabilityError, match="win_sec=2.0 s per epoch"):
        plan(resolved)


def test_a_band_that_contains_no_stft_bin_is_refused_at_plan(no_loading: None) -> None:
    bands = {"name": "narrow", "edges": [["a", 1, 4], ["b", 4, 8], ["c", 8, 14], ["d", 14, 31], ["e", 10.2, 10.8]]}
    resolved = resolve_spec(synthetic_spec(features={"id": "de_stft", "bands": bands}))
    with pytest.raises(CapabilityError, match="band e .* contains no STFT bin"):
        plan(resolved)


# Baseline and smoother


def test_an_unknown_baseline_reset_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="reset"):
        resolve_spec(synthetic_spec(baseline={"id": "causal_running_mean", "reset": "per_block"}))


def test_an_unknown_kalman_initial_state_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="initial_state"):
        resolve_spec(synthetic_spec(smoother={"id": "kalman_local_level", "initial_state": "zero"}))


# Seeds


def test_a_deterministic_estimator_given_several_model_seeds_warns_that_only_the_first_is_used(
    no_loading: None,
) -> None:
    resolved = resolve_spec(_verification_spec({"id": "verification"}, seeds={"model": [1, 2]}))
    warnings = plan(resolved).warnings
    assert any("only the first model seed (1) is used" in warning for warning in warnings)
