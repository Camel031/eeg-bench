"""The specs that ship with the repository have to stay resolvable.

A spec that no longer resolves is the same failure class as a parameter that
only exists in code: the written description and the runnable description have
drifted apart.
"""
from pathlib import Path

import pytest

from eegbench.cli import main
from eegbench.spec import load_spec_file

SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"
SPECS = sorted(SPEC_DIR.glob("*.yaml"))


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_every_shipped_spec_resolves(path: Path) -> None:
    resolved = load_spec_file(path)
    assert resolved.fingerprint.run
    assert resolved.name


def test_the_seed_rf_baseline_spec_encodes_the_reference_configuration() -> None:
    spec = load_spec_file(SPEC_DIR / "seed_rf_causal_baseline.yaml")
    assert spec.component_id("dataset") == "seed"
    assert spec.component_id("montage") == "all62"
    assert spec.section("smoother") == {
        "alpha": 0.05, "initial_gain": 0.5, "reset": "per_trial", "initial_state": "first_observation"
    }
    assert spec.section("baseline") == {"reset": "per_session"}
    assert spec.section("assembly")["lags_sec"] == [0, 15]
    assert spec.section("assembly")["band_contrasts"]["pairs"] == []
    assert spec.component_id("contrasts") == "band_contrasts"
    assert spec.section("contrasts")["band_contrasts"]["name"] == "adjacent_4"
    assert spec.section("protocol")["exclude_trials"] == [2]
    assert spec.section("task")["coverage"]["skip_after_boundary_sec"] == 60
    assert spec.section("task")["metric"] == "accuracy"
    assert spec.section("task")["aggregation"] == "pooled"
    assert spec.section("model")["n_estimators"] == 200
    assert spec.section("seeds")["control"] == [11]
    assert spec.section("controls")["clip_order_permutation"]["rng_scope"] == "global_walk"
    assert spec.section("representation")["order"] == [
        "features", "smoother", "contrasts", "baseline", "assembly"
    ]
    assert spec.is_causal is True
    assert spec.is_fold_safe is True


def test_the_seed_rf_baseline_spec_says_where_the_data_should_be_and_stops_when_it_is_not() -> None:
    from eegbench.runner import run

    spec = load_spec_file(SPEC_DIR / "seed_rf_causal_baseline.yaml")
    with pytest.raises(FileNotFoundError) as excinfo:
        run(spec)
    message = str(excinfo.value)
    assert "Preprocessed_EEG" in message
    assert "--data-root seed=" in message


def test_show_prints_the_three_tiers(capsys: pytest.CaptureFixture) -> None:
    assert main(["show", str(SPEC_DIR / "seed_rf_causal_baseline.yaml")]) == 0
    printed = capsys.readouterr().out
    assert "tier 1 (common ground)" in printed
    assert "protocol.exclude_trials" in printed
    assert "smoother.alpha" in printed


def test_compare_refuses_two_records_that_differ_on_common_ground(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from eegbench.record import ResultRecord
    from eegbench.spec import resolve_spec

    left = load_spec_file(SPEC_DIR / "seed_rf_causal_baseline.yaml")
    right_spec = load_spec_file(SPEC_DIR / "seed_rf_causal_baseline.yaml").as_dict()
    right_spec["protocol"]["exclude_trials"] = []
    right = resolve_spec(right_spec)
    for name, spec in (("left.json", left), ("right.json", right)):
        ResultRecord(
            spec=spec.as_dict(),
            fingerprint=spec.fingerprint.as_dict(),
            folds=[],
            summary={"metric": "accuracy", "value": None},
            derived={"model_seeds": [42], "control_seeds": [11]},
        ).save(tmp_path / name)
    code = main(["compare", str(tmp_path / "left.json"), str(tmp_path / "right.json")])
    printed = capsys.readouterr().out
    assert code == 1
    assert "not comparable" in printed
    assert "protocol.exclude_trials" in printed


def test_the_cli_reports_a_missing_dataset_as_a_refusal_not_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A dataset that is not on this machine is an answer, not a crash."""
    code = main(["run", str(SPEC_DIR / "seed_rf_causal_baseline.yaml"), "--quiet",
                 "--results-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("refused: ")
    assert "Preprocessed_EEG" in captured.err
    assert "Traceback" not in captured.err


PRESETS = sorted((SPEC_DIR / "presets").glob("*.yaml"))


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.name)
def test_every_shipped_preset_resolves(path: Path) -> None:
    assert load_spec_file(path).fingerprint.run


def test_the_summary_preset_differs_from_the_baseline_spec_in_exactly_the_documented_places() -> None:
    from eegbench.spec import compare

    preset = load_spec_file(SPEC_DIR / "presets" / "seed_rf_summary_defaults.yaml")
    baseline = load_spec_file(SPEC_DIR / "seed_rf_causal_baseline.yaml")
    verdict = compare(preset, baseline)
    differing = set(verdict.blocking_differences) | set(verdict.axis_differences)
    contrast_fields = {
        f"{section}.band_contrasts.{key}" for section in ("assembly", "contrasts") for key in ("name", "pairs", "n_bands")
    }
    assert differing == {
        "representation.order", "assembly.lags_sec", "task.metric", "features.store_dtype", "contrasts.id",
        *contrast_fields,
    }


def test_the_shipped_sweep_expands_and_moves_coverage_to_the_axis() -> None:
    from eegbench.sweep import load_sweep

    points = load_sweep(SPEC_DIR / "sweeps" / "synthetic_coverage.yaml")
    assert len(points) == 3
    assert all(
        point.spec.section("comparability")["tiers"] == {"task.coverage.skip_after_boundary_sec": 2}
        for point in points
    )
