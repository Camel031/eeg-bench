"""Guarantees the final adversarial verification found broken or unguarded.

Each test pins one confirmed finding: a sweep that skipped on a record named
for the combination but holding another run, YAML integers read in another
base, band mappings and lags that accepted what they should refuse, extends
merging two spellings of one component differently, values a fingerprint
cannot hash, a sweep axis over run.name, training-row bounds and skeleton
sizes, cache files that could not be written or read, log names taken while a
run computed, a closed stdout, and several CLI and record paths that had no
test holding them to the contract.
"""
from __future__ import annotations

import datetime
import itertools
import json
import logging
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import eegbench.compare_records
import eegbench.runner
from conftest import synthetic_spec
from eegbench.cache import HashCache
from eegbench.cli import _DeferredConsole, _RunLog, main
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.errors import CapabilityError, EegBenchRefusal, RecordError, SpecError
from eegbench.record import ResultRecord, content_digest, free_record_path
from eegbench.registry import Registry
from eegbench.representation.features import DeStft
from eegbench.runner import plan, run
from eegbench.spec import group_by_common_ground, resolve_spec
from eegbench.spec.fingerprint import build_fingerprint
from eegbench.spec.yaml_io import load_yaml
from eegbench.sweep import load_sweep

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _sweep_file(directory: Path, axes: dict[str, Any]) -> Path:
    _write_yaml(directory / "base.yaml", _small())
    return _write_yaml(directory / "sweep.yaml", {"spec": "base.yaml", "axes": axes})


def _rewrite(path: Path, change: Any) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    payload.pop("content_digest", None)
    payload["content_digest"] = content_digest(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture(scope="module")
def saved_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp("pair")
    record = run(resolve_spec(_small()))
    return record.save(directory / "a.json"), record.save(directory / "b.json")


# Sweeps


def test_a_sweep_does_not_skip_on_a_record_named_for_the_point_that_holds_another_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    sweep = _sweep_file(tmp_path, {"model.n_estimators": [3, 4]})
    assert main(["sweep", str(sweep), "--results-dir", str(runs)]) == 0
    by_trees = {ResultRecord.load(path).spec["model"]["n_estimators"]: path for path in runs.glob("*.json")}
    by_trees[4].write_bytes(by_trees[3].read_bytes())
    capsys.readouterr()
    assert main(["sweep", str(sweep), "--results-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "is named for this run but holds run" in out
    assert len(list(runs.glob("*.json"))) == 3


def test_a_sweep_over_run_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="is not allowed"):
        load_sweep(_sweep_file(tmp_path, {"run.name": ["alpha", "beta"]}))


def test_a_sweep_axis_value_that_is_not_plain_data_is_refused(tmp_path: Path) -> None:
    _write_yaml(tmp_path / "base.yaml", _small())
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text("spec: base.yaml\naxes:\n  dataset.seed: [!!timestamp 2024-01-01]\n", encoding="utf-8")
    with pytest.raises(SpecError, match="not a number, string, list or mapping"):
        load_sweep(sweep)


def test_a_sweep_whose_spec_path_holds_a_nul_character_is_refused(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text('spec: "base\\0.yaml"\naxes:\n  model.n_estimators: [3]\n', encoding="utf-8")
    with pytest.raises(SpecError, match="not a usable spec path"):
        load_sweep(sweep)


def test_a_sweep_exits_1_when_a_skipped_record_holds_no_fold(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = tmp_path / "runs"
    sweep = _sweep_file(tmp_path, {"model.n_estimators": [3, 4]})
    assert main(["sweep", str(sweep), "--results-dir", str(runs)]) == 0
    first = sorted(runs.glob("*.json"))[0]
    replace(ResultRecord.load(first), folds=[]).save(first, overwrite=True)
    assert main(["sweep", str(sweep), "--results-dir", str(runs)]) == 1
    capsys.readouterr()


# YAML and spec values


@pytest.mark.parametrize("written", ["010", "0x1F", "0b11", "1:30", "0o7"])
def test_yaml_keeps_a_number_written_in_another_base_as_the_text_that_was_written(written: str) -> None:
    assert load_yaml(f"a: {written}")["a"] == written


def test_yaml_still_reads_plain_decimal_numbers() -> None:
    loaded = load_yaml("a: 10\nb: -3\nc: 1_000\nd: 0\ne: 2.5\nf: .5\ng: 5e-2")
    assert loaded == {"a": 10, "b": -3, "c": 1000, "d": 0, "e": 2.5, "f": 0.5, "g": pytest.approx(0.05)}


def test_yaml_keeps_a_date_as_text() -> None:
    assert load_yaml("a: 2024-01-01")["a"] == "2024-01-01"


def test_a_trial_exclusion_written_with_a_leading_zero_is_refused_rather_than_read_as_octal() -> None:
    protocol = load_yaml("id: within_subject_cross_session\nexclude_trials: [010]")
    with pytest.raises(SpecError, match="whole numbers"):
        resolve_spec(_small(protocol=protocol))


def test_a_band_mapping_with_a_key_it_does_not_take_is_refused() -> None:
    bands = {"name": "custom", "edges": [["low", 1, 4], ["high", 4, 8]], "edge_rule": "half_open"}
    with pytest.raises(SpecError, match="does not take edge_rule"):
        resolve_spec(_small(features={"id": "de_stft", "bands": bands}))


@pytest.mark.parametrize("lag", [True, "inf", "nan"])
def test_a_lag_that_is_not_a_finite_number_of_seconds_is_refused(lag: Any) -> None:
    with pytest.raises(SpecError, match="finite numbers of seconds"):
        resolve_spec(_small(assembly={"id": "contrast_lag", "lags_sec": [0, lag]}))


def test_a_monotonic_constraint_outside_minus_one_zero_one_is_refused() -> None:
    with pytest.raises(SpecError, match="-1, 0 or 1"):
        resolve_spec(_small(dataset={"n_classes": 2}, model={**SMALL_MODEL, "monotonic_cst": [2] * 72}))


def test_an_extreme_class_weight_is_refused_at_resolve() -> None:
    weights = {"class0": 1e308, "class1": 1.0, "class2": 1.0}
    with pytest.raises(SpecError, match="no larger than 1e12"):
        resolve_spec(_small(task={"id": "classification", "class_weight": weights}))


def test_a_component_written_as_its_id_inherits_parameters_through_extends_like_the_mapping(tmp_path: Path) -> None:
    _write_yaml(tmp_path / "parent.yaml", _small(smoother={"id": "ewma", "half_life_sec": 4.0}))
    short = resolve_spec({"extends": "parent.yaml", "smoother": "ewma"}, base_dir=tmp_path)
    mapping = resolve_spec({"extends": "parent.yaml", "smoother": {"id": "ewma"}}, base_dir=tmp_path)
    assert short.fingerprint.run == mapping.fingerprint.run
    assert short.section("smoother")["half_life_sec"] == 4.0


def test_parameters_added_through_extends_keep_a_parent_component_written_as_its_id(tmp_path: Path) -> None:
    _write_yaml(tmp_path / "parent.yaml", _small(smoother="ewma"))
    child = resolve_spec({"extends": "parent.yaml", "smoother": {"half_life_sec": 4.0}}, base_dir=tmp_path)
    assert child.component_id("smoother") == "ewma"
    assert child.section("smoother")["half_life_sec"] == 4.0


class Listy:
    """An estimator whose list parameter is not checked element by element."""

    id = "listy"
    family = "predictor"
    input_kind = "design"
    provides_scores = False
    is_stochastic = False
    needs_inner_split = False

    def __init__(self, values: list[Any] | None = None) -> None:
        self.values = values


def test_a_spec_value_the_fingerprint_cannot_hash_is_refused_and_named(local_registry: Registry) -> None:
    local_registry.register("estimator", "listy", Listy, defaults={"values": [1]})
    spec = _small(model={"id": "listy", "values": [datetime.date(2024, 1, 1)]})
    with pytest.raises(SpecError, match="model.values"):
        resolve_spec(spec, registry=local_registry)


def test_a_data_root_that_is_not_a_string_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="must be a path written as a string"):
        resolve_spec(_small(execution={"n_jobs": 1, "data_roots": {"synthetic": datetime.date(2024, 1, 1)}}))


# Plan bounds and caches


def test_a_stride_longer_than_a_trial_does_not_bound_the_training_rows_at_zero() -> None:
    spec = resolve_spec(
        _small(
            dataset={"epochs_per_trial": 1},
            task={"id": "classification"},
            protocol={"id": "cross_subject", "train_stride": 2},
            preprocessing=[{"id": "pca", "n_components": 1}],
        )
    )
    assert plan(spec).min_training_rows is None


def test_a_skeleton_whose_split_would_be_too_large_is_not_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eegbench.runner, "MAX_SKELETON_CELLS", 10)
    planned = plan(resolve_spec(_small(protocol={"id": "cross_subject"})))
    assert planned.min_training_rows is None
    assert any("splitting the planning skeleton" in warning for warning in planned.warnings)


def test_a_hash_cache_that_cannot_be_written_keeps_its_checksums_in_memory(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    data = tmp_path / "data.bin"
    data.write_bytes(b"x")
    cache = HashCache(blocker / "cache")
    assert len(cache.sha256(data)) == 64
    assert cache.sha256(data) == cache.sha256(data)


def test_a_feature_cache_entry_without_its_montage_record_is_computed_again(tmp_path: Path) -> None:
    spec = resolve_spec(_small(execution={"n_jobs": 1, "cache_dir": str(tmp_path)}))
    first = run(spec)
    for entry in (tmp_path / "features").glob("*.json"):
        meta = json.loads(entry.read_text(encoding="utf-8"))
        meta["extras"] = {}
        entry.write_text(json.dumps(meta), encoding="utf-8")
    assert run(spec).summary["value"] == first.summary["value"]


def test_the_synthetic_trial_and_sample_bounds_are_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="n_trials"):
        resolve_spec(_small(dataset={"n_subjects": 1, "n_sessions": 1, "n_trials": 200_000, "epochs_per_trial": 1}))
    with pytest.raises(SpecError, match="samples per epoch"):
        resolve_spec(_small(dataset={"fs": 2_000_000.0}))


def test_an_stft_window_too_long_to_allocate_is_refused_without_allocating_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_allocate(*args: object, **kwargs: object) -> None:
        raise AssertionError("the STFT frequency grid was computed")

    monkeypatch.setattr(np.fft, "rfftfreq", must_not_allocate)
    capabilities = replace(SyntheticAdapter().capabilities(None), epoch_sec=None)
    problems = DeStft(win_sec=100_000.0, hop_sec=100_000.0).problems(capabilities)
    assert problems and "more than 10000000" in problems[0]


def test_a_scoring_coverage_that_removes_every_epoch_is_refused_before_loading() -> None:
    spec = resolve_spec(_small(task={"id": "classification", "coverage": {"skip_after_boundary_sec": 12, "applies_to": ["score"]}}))
    with pytest.raises(CapabilityError, match="from scoring"):
        plan(spec)


# Fold steps and widths


class Opaque:
    """A fold step that does not say what width it produces."""

    id = "opaque"

    def fit(self, x: np.ndarray) -> "Opaque":
        return self


def test_a_standard_scaler_keeps_the_width_the_estimator_is_checked_against() -> None:
    spec = resolve_spec(
        _small(dataset={"n_classes": 2}, model={**SMALL_MODEL, "monotonic_cst": [0] * 72},
               preprocessing=[{"id": "standard_scaler"}])
    )
    assert plan(spec).expected_width == 72


def test_a_fold_step_that_does_not_declare_its_output_width_leaves_the_width_unknown(local_registry: Registry) -> None:
    local_registry.register("fold_step", "opaque", Opaque, causal=True, fold_safe=False)
    spec = resolve_spec(
        _small(dataset={"n_classes": 2}, model={**SMALL_MODEL, "monotonic_cst": [0] * 72}, preprocessing=[{"id": "opaque"}]),
        registry=local_registry,
    )
    with pytest.raises(CapabilityError, match="monotonic_cst"):
        plan(spec, registry=local_registry)


# Run logs and record names


def test_a_run_log_never_replaces_a_log_that_already_holds_the_record_name(tmp_path: Path) -> None:
    (tmp_path / "rec.log").write_text("earlier", encoding="utf-8")
    with _RunLog(tmp_path, "spec_stem") as run_log:
        run_log.target = tmp_path / "rec.json"
    assert (tmp_path / "rec.log").read_text(encoding="utf-8") == "earlier"
    assert (tmp_path / "rec_2.log").is_file()


def test_a_run_log_falls_back_to_the_spec_name_when_the_record_name_cannot_hold_it(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(EegBenchRefusal):
        with _RunLog(tmp_path, "spec_stem") as run_log:
            run_log.target = blocker / "sub" / "rec.json"
            raise EegBenchRefusal("refused on purpose")
    assert (tmp_path / "spec_stem.failed.log").is_file()
    assert not list(tmp_path.glob("*.pending*"))


def test_an_out_path_whose_log_names_are_taken_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "chosen.log").write_text("", encoding="utf-8")
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    code = main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs"), "--out", str(tmp_path / "chosen.json")])
    err = capsys.readouterr().err
    assert code == 2 and "would share its log name" in err


def test_a_log_name_taken_while_the_run_computed_moves_the_record_to_a_free_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    real = eegbench.runner.execute

    def racing(p: Any, **kwargs: Any) -> Any:
        result = real(p, **kwargs)
        taken = free_record_path(runs, p.spec.name, p.fingerprint.experiment, p.fingerprint.run)
        taken.with_suffix(".log").write_text("another run", encoding="utf-8")
        return result

    monkeypatch.setattr(eegbench.runner, "execute", racing)
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs)]) == 0
    capsys.readouterr()
    records = list(runs.glob("*.json"))
    assert len(records) == 1 and records[0].stem.endswith("_2")
    assert (runs / f"{records[0].stem}.log").is_file()


def test_an_out_path_taken_while_the_run_computed_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = tmp_path / "chosen.json"
    real = eegbench.runner.execute

    def racing(p: Any, **kwargs: Any) -> Any:
        result = real(p, **kwargs)
        chosen.write_text("{}", encoding="utf-8")
        return result

    monkeypatch.setattr(eegbench.runner, "execute", racing)
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    code = main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs"), "--out", str(chosen)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused: ") and "already exists" in err
    assert chosen.read_text(encoding="utf-8") == "{}"


def test_saving_a_record_where_it_cannot_be_written_is_a_record_error(saved_pair: tuple[Path, Path], tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(RecordError, match="cannot be written"):
        ResultRecord.load(saved_pair[0]).save(blocker / "sub" / "r.json")


# Exit codes and console output


def test_verify_exits_1_when_a_fold_does_not_reproduce(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = run(resolve_spec(_small())).save(tmp_path / "record.json")

    def flip(payload: dict[str, Any]) -> None:
        predictions = payload["folds"][0]["rows"]["y_pred"]
        predictions[0] = (predictions[0] + 1) % 3

    _rewrite(path, flip)
    assert main(["verify", str(path)]) == 1
    assert "NOT reproduced" in capsys.readouterr().out


def test_compare_exits_1_on_a_clash(saved_pair: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_bytes(saved_pair[0].read_bytes())
    right.write_bytes(saved_pair[1].read_bytes())

    def shift(payload: dict[str, Any]) -> None:
        first = next(iter(payload["summary"]["per_run"]))
        payload["summary"]["per_run"][first] += 0.1
        payload["summary"]["value"] += 0.1

    _rewrite(right, shift)
    assert main(["compare", str(left), str(right), "--paired-n", "20"]) == 1
    assert "CLASH" in capsys.readouterr().out


def test_an_internal_error_writes_its_traceback_to_the_log_file(
    saved_pair: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("a defect in compare")

    monkeypatch.setattr(eegbench.compare_records, "compare_records", broken)
    log = tmp_path / "compare.log"
    assert main(["--log-file", str(log), "compare", str(saved_pair[0]), str(saved_pair[1])]) == 4
    capsys.readouterr()
    text = log.read_text(encoding="utf-8")
    assert "Traceback" in text and "a defect in compare" in text


def test_a_closed_stdout_ends_the_command_quietly_with_141(
    saved_pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def closed(*args: object, **kwargs: object) -> None:
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(eegbench.compare_records, "compare_records", closed)
    assert main(["compare", str(saved_pair[0]), str(saved_pair[1])]) == 141
    assert "Traceback" not in capsys.readouterr().err


def test_a_repeated_warning_is_printed_once_with_its_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def warn_three_times(*args: object, **kwargs: object) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            for _ in range(3):
                warnings.warn("the same library warning three times", UserWarning)
        raise CapabilityError("refused after warning")

    monkeypatch.setattr(eegbench.runner, "execute", warn_three_times)
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 2
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if "the same library warning three times" in line]
    assert len(lines) == 1 and "(x3)" in lines[0]


def test_progress_is_printed_once_and_not_repeated_as_a_log_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["--log-level", "INFO", "run", str(spec), "--results-dir", str(tmp_path / "runs")]) == 0
    captured = capsys.readouterr()
    assert "... fold" in captured.out
    assert "INFO fold" not in captured.err


# Batch 12: the rest of the mutation check


def test_a_record_whose_spec_gives_a_boolean_tier_is_refused(saved_pair: tuple[Path, Path], tmp_path: Path) -> None:
    path = tmp_path / "boolean.json"
    path.write_bytes(saved_pair[0].read_bytes())

    def boolean(payload: dict[str, Any]) -> None:
        payload["spec"]["comparability"]["tiers"] = {"model.n_estimators": True}
        fields = {**payload["fingerprint"]["fields"], "comparability.tiers.model.n_estimators": True}
        tiers = {**payload["fingerprint"]["tiers"], "comparability.tiers.model.n_estimators": 1}
        payload["fingerprint"] = build_fingerprint(fields, tiers).as_dict()

    _rewrite(path, boolean)
    with pytest.raises(RecordError, match="not 1, 2 or 3"):
        ResultRecord.load(path)


def test_a_record_whose_carried_manifest_was_removed_is_refused(saved_pair: tuple[Path, Path], tmp_path: Path) -> None:
    path = tmp_path / "unmanifested.json"
    path.write_bytes(saved_pair[0].read_bytes())
    _rewrite(path, lambda payload: payload["data"].pop("manifest"))
    with pytest.raises(RecordError, match="carries manifest None"):
        ResultRecord.load(path)


def test_groups_are_listed_by_their_first_member_with_members_in_order() -> None:
    written = [
        {"materiality": {"minimum_effect": 0.10}},
        {},
        {"materiality": {"minimum_effect": 0.02}},
        {"materiality": {"minimum_effect": 0.02}, "decision_rule": {"alpha": 0.05}},
    ]
    specs = [resolve_spec(_small(statistics=statistics)) for statistics in written]
    for order in itertools.permutations(range(len(specs))):
        groups = group_by_common_ground([specs[i] for i in order])
        assert all(group == sorted(group) for group in groups)
        assert [group[0] for group in groups] == sorted(group[0] for group in groups)


def test_the_run_note_counts_only_records_that_are_this_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = tmp_path / "runs"
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs)]) == 0
    next(runs.glob("*.json")).write_text("{not json", encoding="utf-8")
    capsys.readouterr()
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs)]) == 0
    assert "record(s) of the same run" not in capsys.readouterr().out


def test_yaml_reads_only_decimal_floats() -> None:
    assert load_yaml("a: 1:30.5")["a"] == "1:30.5"
    assert load_yaml("a: -.5")["a"] == -0.5


def test_a_sweep_path_that_cannot_be_inspected_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def cannot_stat(self: Path) -> bool:
        raise OSError("cannot inspect this path")

    target = tmp_path / "sweep.yaml"
    monkeypatch.setattr(Path, "exists", cannot_stat)
    with pytest.raises(SpecError, match="not a usable sweep path"):
        load_sweep(target)


def test_a_gallery_without_training_subjects_gets_no_training_row_bound() -> None:
    spec = {
        "run": {"name": "gallery_only"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject", "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    assert plan(resolve_spec(spec)).min_training_rows is None


def test_a_closed_stdout_pipe_ends_a_real_process_with_141(saved_pair: tuple[Path, Path]) -> None:
    child = subprocess.Popen(
        [sys.executable, "-m", "eegbench.cli", "compare", str(saved_pair[0]), str(saved_pair[1]), "--paired-n", "20"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    child.stdout.close()
    err = child.stderr.read().decode("utf-8", "replace")
    assert child.wait(timeout=120) == 141
    assert "Exception ignored" not in err and "Traceback" not in err


def test_a_closed_stdout_during_a_run_is_not_logged_as_an_internal_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def closed(*args: object, **kwargs: object) -> None:
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(eegbench.runner, "execute", closed)
    runs = tmp_path / "runs"
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs)]) == 141
    capsys.readouterr()
    text = next(runs.glob("*.failed.log")).read_text(encoding="utf-8")
    assert "stdout was closed" in text and "internal error" not in text


def test_the_held_console_log_keeps_the_latest_lines_and_says_how_many_were_dropped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    held = _DeferredConsole(logging.StreamHandler(sys.stderr), limit=2)
    for number in range(3):
        held.handle(logging.makeLogRecord({"msg": f"line {number}", "levelno": logging.WARNING, "levelname": "WARNING"}))
    held.flush()
    err = capsys.readouterr().err
    assert "1 earlier console log line(s) were not kept" in err
    assert "line 0" not in err and "line 1" in err and "line 2" in err
