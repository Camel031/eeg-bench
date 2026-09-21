"""Runner, CLI, sweep, stream-leak and waveform-source paths after the round-2 fixes.

This file pins what the plan/execute split promises and what the CLI does with
it:

- the record fingerprint is known at plan time, carries the data manifest in
  tier 1, and differs from the spec-only fingerprint;
- two SEED trees with different content plan to different fingerprints, and a
  sweep pointed at the second tree does not skip because of the first;
- a recording whose manifest row disagrees with the planned one is refused;
- the stream-leak rule refuses a stream that carries test data into training
  features and lets through the layouts that do not;
- an estimator that declares needs_inner_split and never asks is flagged;
- the record carries the expected design width, the stage timings and the
  hardware it ran on;
- factory_source_digest tells built-ins, local classes and unlocatable
  callables apart;
- every data file is hashed once per run;
- CLI run, check, compare and refusal paths behave as documented;
- WaveformSource returns the right rows in the right order and refuses an
  adapter whose re-read disagrees with the index.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import eegbench.cache
from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.cli import main
from eegbench.context import WaveformSource
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.environment import factory_source_digest
from eegbench.epochs import EpochSet
from eegbench.errors import CapabilityError, EegBenchRefusal, ShortcutBlocked
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.record import FoldMeta, ResultRecord
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import execute, plan, run
from eegbench.spec import resolve_spec

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}


class LocalComponent:
    """A component class defined outside eegbench, for factory_source_digest."""


def _small_spec(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _seed_spec(root: Path | None = None) -> dict[str, Any]:
    execution: dict[str, Any] = {"n_jobs": 1}
    if root is not None:
        execution["data_roots"] = {"seed": str(root)}
    return {
        "run": {"name": "seed_tree"},
        "dataset": {"id": "seed", "n_trials": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": dict(SMALL_MODEL),
        "seeds": {"model": [42]},
        "execution": execution,
    }


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _leaking_within_session_spec() -> dict[str, Any]:
    """Within-session, a per-session running mean, and a permuted clip order."""
    return _small_spec(
        protocol={"id": "within_session", "test_trials": [5, 6]},
        baseline={"id": "causal_running_mean", "reset": "per_session"},
        controls={"clip_order_permutation": {"enabled": True}},
        seeds={"model": [42], "control": [11]},
    )


@pytest.fixture(scope="module")
def synthetic_record() -> ResultRecord:
    return run(resolve_spec(_small_spec()))


# Fingerprint known at plan time


def test_the_plan_fingerprint_equals_the_fingerprint_the_run_records() -> None:
    spec = resolve_spec(_small_spec())
    planned = plan(spec).fingerprint.as_dict()
    recorded = run(spec).fingerprint
    assert recorded == planned


def test_the_data_manifest_is_common_ground_in_the_record_fingerprint(synthetic_record: ResultRecord) -> None:
    assert synthetic_record.fingerprint["tiers"]["data.manifest"] == 1


def test_the_spec_only_fingerprint_differs_from_the_record_fingerprint(synthetic_record: ResultRecord) -> None:
    spec = resolve_spec(_small_spec())
    assert spec.fingerprint.as_dict()["experiment"] != synthetic_record.fingerprint["experiment"]


def test_two_seed_trees_with_different_content_plan_to_different_fingerprints(tmp_path: Path) -> None:
    root_a = make_seed_tree(tmp_path / "a", {1: THREE_DATES}, seed=0)
    root_b = make_seed_tree(tmp_path / "b", {1: THREE_DATES}, seed=1)
    spec = resolve_spec(_seed_spec())
    fingerprint_a = plan(spec, data_roots={"seed": root_a}).fingerprint
    fingerprint_b = plan(spec, data_roots={"seed": root_b}).fingerprint
    assert fingerprint_a.experiment != fingerprint_b.experiment


def test_a_sweep_pointed_at_a_different_tree_runs_instead_of_skipping(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root_a = make_seed_tree(tmp_path / "a", {1: THREE_DATES}, seed=0)
    root_b = make_seed_tree(tmp_path / "b", {1: THREE_DATES}, seed=1)
    _write_yaml(tmp_path / "base.yaml", _seed_spec())
    (tmp_path / "sweep.yaml").write_text("spec: base.yaml\naxes:\n  model.n_estimators: [3]\n", encoding="utf-8")
    arguments = ["sweep", str(tmp_path / "sweep.yaml"), "--results-dir", str(tmp_path / "runs")]
    assert main([*arguments, "--data-root", f"seed={root_a}"]) == 0
    capsys.readouterr()
    assert main([*arguments, "--data-root", f"seed={root_b}"]) == 0
    second = capsys.readouterr().out
    assert "skip   " not in second and second.count("run    ") == 1


# Data identity checked while loading


def test_a_recording_that_disagrees_with_the_planned_manifest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    original = SeedAdapter.manifest

    def tampered(self: SeedAdapter, data_root: Path | None) -> list[dict[str, Any]]:
        rows = original(self, data_root)
        rows[0] = {**rows[0], "sha256": "0" * 64}
        return rows

    monkeypatch.setattr(SeedAdapter, "manifest", tampered)
    planned = plan(resolve_spec(_seed_spec(root)))
    with pytest.raises(CapabilityError, match="does not match the data manifest"):
        execute(planned)


def test_every_data_file_is_hashed_once_per_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    counts: collections.Counter[Path] = collections.Counter()
    original = eegbench.cache._sha256

    def counting(path: Path, chunk: int = 1 << 20) -> str:
        counts[Path(path).resolve()] += 1
        return original(path, chunk)

    monkeypatch.setattr(eegbench.cache, "_sha256", counting)
    run(resolve_spec(_seed_spec(root)))
    data_files = {path.resolve() for path in root.rglob("*.mat")} | {(tmp_path / "channel_62_pos.locs").resolve()}
    assert set(counts) == data_files and set(counts.values()) == {1}


# Stream leak rule


def test_a_permuted_clip_order_with_a_per_session_running_mean_is_blocked_within_session() -> None:
    with pytest.raises(ShortcutBlocked, match="carry state along the stream"):
        run(resolve_spec(_leaking_within_session_spec()))


def test_test_trials_at_the_end_of_the_stream_without_a_control_run_within_session() -> None:
    spec = _small_spec(
        protocol={"id": "within_session", "test_trials": [5, 6]},
        baseline={"id": "causal_running_mean", "reset": "per_session"},
    )
    record = run(resolve_spec(spec))
    assert len(record.folds) == 6


def test_early_test_trials_with_a_per_session_running_mean_are_blocked() -> None:
    spec = _small_spec(
        protocol={"id": "within_session", "test_trials": [1, 2]},
        baseline={"id": "causal_running_mean", "reset": "per_session"},
    )
    with pytest.raises(ShortcutBlocked, match="test trial 1"):
        run(resolve_spec(spec))


def test_early_test_trials_run_when_every_stateful_step_restarts_at_each_trial() -> None:
    spec = _small_spec(
        protocol={"id": "within_session", "test_trials": [1, 2]},
        smoother={"id": "kalman_local_level", "reset": "per_trial"},
        baseline={"id": "none"},
        assembly={"id": "flatten"},
    )
    record = run(resolve_spec(spec))
    assert len(record.folds) == 6


# Inner split declared and never used


def test_an_estimator_that_declares_an_inner_split_and_never_asks_is_warned_about(local_registry: Registry) -> None:
    class DeclaresInner(RandomForestEstimator):
        id = "declares_inner"
        is_stochastic = False
        needs_inner_split = True

        def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> Any:
            return super().fit(x, y, meta, seed)

    local_registry.register("estimator", "declares_inner", DeclaresInner, defaults={"n_estimators": 5})
    spec = synthetic_spec(dataset={"n_sessions": 3}, model={"id": "declares_inner"})
    record = run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert any("declares needs_inner_split but never asked" in warning for warning in record.warnings)


# What the record carries


def test_the_record_carries_the_design_width_the_plan_expected(synthetic_record: ResultRecord) -> None:
    derived = synthetic_record.derived
    assert derived["design_columns_expected"] is not None
    assert derived["design_columns_expected"] == derived["design_columns"]


def test_the_record_times_every_stage_of_the_run(synthetic_record: ResultRecord) -> None:
    assert set(synthetic_record.timing["stages"]) == {"features", "representation", "folds", "statistics"}


def test_the_record_names_the_machine_and_its_cpu_count(synthetic_record: ResultRecord) -> None:
    hardware = synthetic_record.environment["hardware"]
    assert hardware["machine"] is not None and "cpu_count" in hardware


# factory_source_digest


def test_a_built_in_component_is_covered_by_the_eegbench_source_digest() -> None:
    assert factory_source_digest(SyntheticAdapter) == "eegbench"


def test_a_component_defined_outside_eegbench_is_covered_by_its_own_file_digest() -> None:
    expected = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()[:16]
    assert factory_source_digest(LocalComponent) == expected


def test_a_callable_without_a_source_file_has_no_digest() -> None:
    assert factory_source_digest(len) is None


# CLI run and refusal paths


def test_cli_run_names_the_log_after_the_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_yaml(tmp_path / "spec.yaml", _small_spec())
    assert main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 0
    capsys.readouterr()
    records = list((tmp_path / "runs").glob("*.json"))
    logs = list((tmp_path / "runs").glob("*.log"))
    assert len(records) == 1 and len(logs) == 1
    assert records[0].stem == logs[0].stem


def _refuse_at_execute(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[int, str, Path]:
    """A run whose plan passes and whose loading is refused: the manifest moves between plan and load."""
    planned = SyntheticAdapter.manifest

    def moved_manifest(self: SyntheticAdapter, root: Path | None = None) -> list[dict[str, Any]]:
        return [
            {**row, "generator": {**row["generator"], "seed": row["generator"]["seed"] + 1}}
            for row in planned(self, root)
        ]

    monkeypatch.setattr(SyntheticAdapter, "manifest", moved_manifest)
    path = _write_yaml(tmp_path / "spec.yaml", _small_spec())
    code = main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")])
    return code, capsys.readouterr().err, tmp_path / "runs"


def test_cli_run_refused_during_execute_exits_with_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    code, _, _ = _refuse_at_execute(tmp_path, capsys, monkeypatch)
    assert code == 2


def test_cli_run_refused_during_execute_starts_stderr_with_the_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, err, _ = _refuse_at_execute(tmp_path, capsys, monkeypatch)
    assert err.startswith("refused: ")
    assert "data manifest" in err
    assert err.rstrip().splitlines()[-1].startswith("log: ")


def test_cli_run_refused_during_execute_prints_the_refusal_once_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, err, _ = _refuse_at_execute(tmp_path, capsys, monkeypatch)
    assert err.count("refused:") == 1 and "Traceback" not in err


def test_cli_run_refused_during_execute_keeps_a_failed_log_with_the_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, runs = _refuse_at_execute(tmp_path, capsys, monkeypatch)
    failed = list(runs.glob("*.failed.log"))
    assert len(failed) == 1
    assert "refused:" in failed[0].read_text(encoding="utf-8")
    assert not list(runs.glob("*.pending*"))


def test_cli_run_refused_during_execute_writes_no_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, runs = _refuse_at_execute(tmp_path, capsys, monkeypatch)
    assert not list(runs.glob("*.json"))


def test_cli_run_refused_during_plan_keeps_a_failed_log_named_after_the_spec(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _small_spec(protocol={"id": "within_session", "test_trials": [1, 2, 3, 4, 5, 6]})
    path = _write_yaml(tmp_path / "spec.yaml", spec)
    code = main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")])
    err = capsys.readouterr().err
    failed = list((tmp_path / "runs").glob("*.failed.log"))
    assert code == 2 and err.startswith("refused: ")
    assert len(failed) == 1 and failed[0].name.startswith("synthetic_test_")
    assert "refused:" in failed[0].read_text(encoding="utf-8")
    assert not list((tmp_path / "runs").glob("*.pending*"))


def test_cli_check_prints_the_keys_the_saved_record_carries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_yaml(tmp_path / "spec.yaml", _small_spec())
    assert main(["check", str(path)]) == 0
    match = re.search(r"record keys: experiment (\w+), run (\w+)", capsys.readouterr().out)
    assert match is not None
    assert main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 0
    capsys.readouterr()
    saved = json.loads(next((tmp_path / "runs").glob("*.json")).read_text(encoding="utf-8"))
    assert (match.group(1), match.group(2)) == (saved["fingerprint"]["experiment"], saved["fingerprint"]["run"])


def test_cli_compare_notes_records_that_hold_no_fold(
    synthetic_record: ResultRecord, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = replace(synthetic_record, folds=[])
    empty.save(tmp_path / "a.json")
    empty.save(tmp_path / "b.json")
    main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--paired-n", "20"])
    assert "holds no fold record" in capsys.readouterr().out


def test_cli_refuses_a_spec_file_with_a_yaml_syntax_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("run: {name: [unclosed\n", encoding="utf-8")
    code = main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused: ")


# WaveformSource


def _small_synthetic() -> SyntheticAdapter:
    return SyntheticAdapter(n_subjects=2, n_sessions=1, n_trials=2, epochs_per_trial=3, n_channels=2)


def test_waveform_source_returns_shuffled_repeated_rows_across_recordings() -> None:
    adapter = _small_synthetic()
    loaded = adapter.load(None)
    montage = REGISTRY.build("montage", "all_channels", {})
    source = WaveformSource(adapter, montage, None, loaded.index)
    rows = np.array([9, 1, 7, 1, 11, 0])
    assert np.array_equal(source.rows(rows), loaded.x[rows])


def test_waveform_source_refuses_a_reread_that_disagrees_with_the_index() -> None:
    class ShiftedOnsets(SyntheticAdapter):
        def _recording(self, subject: int, session: int) -> EpochSet:
            epochs = super()._recording(subject, session)
            return replace(epochs, index=replace(epochs.index, onset_sec=epochs.index.onset_sec + 0.5))

    index = _small_synthetic().load(None).index
    shifted = ShiftedOnsets(n_subjects=2, n_sessions=1, n_trials=2, epochs_per_trial=3, n_channels=2)
    source = WaveformSource(shifted, REGISTRY.build("montage", "all_channels", {}), None, index)
    with pytest.raises(CapabilityError, match="does not reproduce"):
        source.rows(np.array([0]))


# State scope declared by a user component


def test_a_step_declaring_an_unknown_state_scope_is_refused_at_plan(local_registry: Registry) -> None:
    class SessionScoped:
        id = "session_scoped"
        causal = True
        fold_safe = True
        state_scope = "session"

        def apply(self, features: Any, layout: Any) -> Any:
            return features

    local_registry.register("baseline", "session_scoped", SessionScoped, causal=True, fold_safe=True)
    spec = resolve_spec(_small_spec(baseline={"id": "session_scoped"}), registry=local_registry)
    with pytest.raises(EegBenchRefusal, match="state_scope"):
        plan(spec, registry=local_registry)
