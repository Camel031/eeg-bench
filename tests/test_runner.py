"""End to end: a spec goes in, a result record comes out.

Real recordings are not on this machine, so the chain is exercised on the
synthetic adapter. That proves the wiring, the split and the bookkeeping. It
proves nothing about EEG, and the record it produces says so in its own
warnings.
"""
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eegbench.capabilities import CapabilityError
from eegbench.runner import ShortcutBlocked, run
from eegbench.spec import resolve_spec


def _spec(**overrides: Any) -> dict[str, Any]:
    spec = {
        "run": {"name": "synthetic_smoke"},
        "dataset": {
            "id": "synthetic",
            "n_subjects": 3,
            "n_sessions": 2,
            "n_trials": 6,
            "epochs_per_trial": 12,
            "n_channels": 4,
            "effect_size": 0.25,
            "seed": 0,
        },
        "montage": {"id": "all_channels"},
        "features": {"id": "de_stft"},
        "smoother": {"id": "kalman_local_level", "alpha": 0.05, "reset": "per_trial"},
        "baseline": {"id": "causal_running_mean"},
        "assembly": {
            "id": "contrast_lag",
            "band_contrasts": "adjacent_4",
            "lags_sec": [0, 5],
            "lag_mode": "difference",
        },
        "protocol": {"id": "within_subject_cross_session", "exclude_trials": [2]},
        "task": {
            "id": "classification",
            "metric": "accuracy",
            "aggregation": "pooled",
            "coverage": {"skip_after_boundary_sec": 2},
        },
        "model": {"id": "random_forest", "n_estimators": 25},
        "controls": {
            "clip_order_permutation": {
                "enabled": True, "variant": "calibration_first", "seed": 11
            }
        },
        "seeds": {"model": [42]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


def test_a_run_produces_one_fold_record_per_fold_and_seed() -> None:
    result = run(resolve_spec(_spec()))
    assert len(result.folds) == 6
    assert result.summary["n_folds"] == 6
    assert result.summary["n_seeds"] == 1


def test_a_run_beats_chance_on_a_dataset_that_has_a_signal() -> None:
    result = run(resolve_spec(_spec()))
    assert result.summary["value"] > 1 / 3


def test_fold_records_hold_one_row_per_scored_epoch() -> None:
    result = run(resolve_spec(_spec()))
    fold = result.folds[0]
    assert len(fold.rows["y_true"]) == len(fold.rows["y_pred"])
    assert fold.rows["scored"].sum() < len(fold.rows["y_true"])
    assert 2 not in np.unique(fold.rows["trial_id"]).tolist()


def test_the_record_carries_the_derived_causal_verdict_and_the_design_width() -> None:
    result = run(resolve_spec(_spec()))
    assert result.derived["causal"] is True
    assert result.derived["fold_safe"] is True
    assert result.derived["design_columns"] == 4 * (5 + 4) * 2
    assert result.derived["coverage_fraction"] == pytest.approx(10 / 12)


def test_a_synthetic_run_says_in_its_own_record_that_it_is_synthetic() -> None:
    result = run(resolve_spec(_spec()))
    assert any("synthetic" in warning for warning in result.warnings)


def test_a_stochastic_estimator_on_one_seed_is_flagged() -> None:
    result = run(resolve_spec(_spec()))
    assert any("seed" in warning for warning in result.warnings)


def test_several_seeds_are_reported_individually_and_as_a_spread() -> None:
    result = run(resolve_spec(_spec(seeds={"model": [42, 43, 44]})))
    assert result.summary["n_seeds"] == 3
    assert set(result.summary["per_seed"]) == {"42", "43", "44"}
    assert "seed_spread" in result.summary
    assert len(result.folds) == 18


def test_a_non_causal_baseline_is_recorded_as_non_causal() -> None:
    result = run(resolve_spec(_spec(baseline={"id": "whole_session_z"})))
    assert result.derived["causal"] is False
    assert result.derived["fold_safe"] is True


def test_the_order_of_the_smoother_and_the_baseline_moves_the_number() -> None:
    """Which is why the order is a spec field and not a convention in the code."""
    reference = run(resolve_spec(_spec()))
    swapped = run(
        resolve_spec(
            _spec(representation={"order": ["features", "baseline", "smoother", "assembly"]})
        )
    )
    assert reference.summary["value"] != swapped.summary["value"]
    assert reference.fingerprint["run"] != swapped.fingerprint["run"]


def test_a_subject_level_label_with_a_within_subject_split_refuses_to_run() -> None:
    spec = _spec()
    spec["dataset"] = {**spec["dataset"], "label_level": "subject", "n_subjects": 4}
    with pytest.raises(ShortcutBlocked, match="subject"):
        run(resolve_spec(spec))


def test_a_single_session_dataset_is_refused_before_anything_is_loaded() -> None:
    spec = _spec()
    spec["dataset"] = {**spec["dataset"], "n_sessions": 1}
    with pytest.raises(CapabilityError, match="session"):
        run(resolve_spec(spec))


def test_the_record_saves_and_reloads_as_json(tmp_path: Path) -> None:
    result = run(resolve_spec(_spec()))
    path = result.save(tmp_path / "run.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["fingerprint"]["run"] == result.fingerprint["run"]
    assert payload["spec"]["model"]["n_estimators"] == 25
    assert len(payload["folds"]) == 6


def test_effective_params_record_what_actually_ran_not_what_was_written() -> None:
    result = run(resolve_spec(_spec()))
    params = result.folds[0].effective_params
    assert params["n_estimators"] == 25
    assert params["random_state"] == 42


def test_two_runs_of_the_same_spec_give_the_same_number() -> None:
    first = run(resolve_spec(_spec()))
    second = run(resolve_spec(_spec()))
    assert first.summary["value"] == second.summary["value"]
    assert first.fingerprint["run"] == second.fingerprint["run"]


def test_versions_sit_in_the_reproducibility_tier_and_hardware_stays_out_of_the_fingerprint() -> None:
    result = run(resolve_spec(_spec()))
    assert "numpy" in result.environment
    assert {"machine", "cpu_count"} <= set(result.environment["hardware"])
    tiers = result.fingerprint["tiers"]
    assert tiers["environment.numpy"] == 3
    assert tiers["environment.scikit_learn"] == 3
    assert not any(path.startswith("environment.hardware") for path in result.fingerprint["fields"])
