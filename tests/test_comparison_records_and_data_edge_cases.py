"""Edge cases the fourth audit round found in comparison, records and data handling.

Each test pins one confirmed finding: a comparability group that held two
records which are not comparable with each other, a measured field moved to
the reproducibility tier, a record whose tiers or manifest were edited, two
spellings of one setting hashed apart, sweep files and extreme inputs that
escaped as non-refusals, a namespace package the source digest missed, and
data problems that were found after loading or not at all.
"""
from __future__ import annotations

import importlib
import itertools
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import yaml
from scipy.io import savemat

from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.cache import HashCache
from eegbench.compare_records import _clash_reason
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.environment import factory_source_digest
from eegbench.errors import CapabilityError, MissingDataError, RecordError, ShortcutBlocked, SpecError
from eegbench.record import ResultRecord, content_digest
from eegbench.runner import plan, run
from eegbench.spec import compare, group_by_common_ground, resolve_spec
from eegbench.spec.fingerprint import build_fingerprint
from eegbench.spec.yaml_io import load_yaml
from eegbench.sweep import load_sweep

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


def _seed_spec(root: Path, **dataset: Any) -> dict[str, Any]:
    return {
        "run": {"name": "seed_tree"},
        "dataset": {"id": "seed", "n_trials": 3, **dataset},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": dict(SMALL_MODEL),
        "seeds": {"model": [42]},
        "execution": {"n_jobs": 1, "data_roots": {"seed": str(root)}},
    }


# Comparability groups and tiers


def _with_materiality(minimum_effect: float | None) -> Any:
    statistics = {} if minimum_effect is None else {"materiality": {"minimum_effect": minimum_effect}}
    return resolve_spec(_small(statistics=statistics))


def test_no_comparability_group_holds_two_runs_that_are_not_comparable_whatever_the_order() -> None:
    specs = [_with_materiality(None), _with_materiality(0.02), _with_materiality(0.10)]
    assert compare(specs[0], specs[1]).comparable and compare(specs[0], specs[2]).comparable
    assert not compare(specs[1], specs[2]).comparable
    for order in itertools.permutations(range(3)):
        ordered = [specs[i] for i in order]
        groups = group_by_common_ground(ordered)
        assert len(groups) == 2
        for group in groups:
            assert all(compare(ordered[i], ordered[j]).comparable for i, j in itertools.combinations(group, 2))


@pytest.mark.parametrize("path", ["model", "smoother.alpha", "representation"])
def test_a_field_that_changes_what_is_measured_cannot_move_to_tier_3(path: str) -> None:
    with pytest.raises(SpecError, match="changes what is measured"):
        resolve_spec(_small(comparability={"tiers": {path: 3}}))


def test_a_tier_written_as_a_float_is_refused() -> None:
    with pytest.raises(SpecError, match="must be 1, 2 or 3"):
        resolve_spec(_small(comparability={"tiers": {"protocol.exclude_trials": 2.0}}))


def test_a_clash_is_put_down_to_code_versions_only_when_versions_differ() -> None:
    assert "versions differ" in _clash_reason(["environment.numpy", "run.name"])
    assert "differ only in execution.n_jobs" in _clash_reason(["execution.n_jobs"])
    assert _clash_reason([]) == "nothing recorded explains it"


# Records edited on one side


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return run(resolve_spec(_small())).save(tmp_path_factory.mktemp("record") / "record.json")


def _rewritten(source: Path, target: Path, change: Callable[[dict[str, Any]], None]) -> Path:
    payload = json.loads(source.read_text(encoding="utf-8"))
    change(payload)
    payload.pop("content_digest", None)
    payload["content_digest"] = content_digest(payload)
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def test_a_record_whose_fingerprint_moved_a_field_to_another_tier_is_refused(saved: Path, tmp_path: Path) -> None:
    def move(payload: dict[str, Any]) -> None:
        fingerprint = payload["fingerprint"]
        tiers = {**fingerprint["tiers"], "task.metric": 3}
        payload["fingerprint"] = build_fingerprint(fingerprint["fields"], tiers).as_dict()

    with pytest.raises(RecordError, match="in a tier its spec does not assign"):
        ResultRecord.load(_rewritten(saved, tmp_path / "tiers.json", move))


def test_a_record_whose_carried_manifest_differs_from_its_fingerprint_is_refused(saved: Path, tmp_path: Path) -> None:
    def swap(payload: dict[str, Any]) -> None:
        payload["data"]["manifest"] = "0" * 24

    with pytest.raises(RecordError, match="carries manifest"):
        ResultRecord.load(_rewritten(saved, tmp_path / "manifest.json", swap))


def test_a_record_whose_spec_sections_were_flattened_into_dotted_keys_is_refused(saved: Path, tmp_path: Path) -> None:
    def flatten(payload: dict[str, Any]) -> None:
        task = payload["spec"].pop("task")
        payload["spec"].update({f"task.{key}": value for key, value in task.items()})

    with pytest.raises(RecordError, match="that no spec declares"):
        ResultRecord.load(_rewritten(saved, tmp_path / "dotted.json", flatten))


# One setting, one key


@pytest.mark.parametrize("left, right", [([1, 2], [2, 1]), ([3], [3.0])])
def test_two_spellings_of_one_trial_exclusion_are_one_run(left: list[Any], right: list[Any]) -> None:
    runs = {
        resolve_spec(_small(protocol={"id": "within_subject_cross_session", "exclude_trials": trials})).fingerprint.run
        for trials in (left, right)
    }
    assert len(runs) == 1


@pytest.mark.parametrize("trials, match", [([1, 1], "more than once"), ([2.5], "whole numbers"), ([True], "whole numbers")])
def test_a_trial_exclusion_that_is_not_a_set_of_whole_numbers_is_refused(trials: list[Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(_small(protocol={"id": "within_subject_cross_session", "exclude_trials": trials}))


def test_band_edges_written_as_integers_or_floats_are_one_run() -> None:
    edges = ([["low", 1, 4], ["high", 4, 8]], [["low", 1.0, 4.0], ["high", 4.0, 8.0]])
    runs = {
        resolve_spec(_small(features={"id": "de_stft", "bands": {"name": "custom", "edges": written}})).fingerprint.run
        for written in edges
    }
    assert len(runs) == 1


def test_model_seeds_written_in_another_order_are_one_run() -> None:
    runs = {resolve_spec(_small(seeds={"model": seeds})).fingerprint.run for seeds in ([2, 1], [1, 2])}
    assert len(runs) == 1


def test_a_seed_subject_list_that_is_not_whole_numbers_is_refused() -> None:
    spec = {"dataset": {"id": "seed", "subjects": [1.5]}, "features": {"id": "de_stft"},
            "task": {"id": "classification"}, "model": dict(SMALL_MODEL)}
    with pytest.raises(SpecError, match="whole numbers"):
        resolve_spec(spec)


# Sweep files and extreme inputs


@pytest.mark.parametrize(
    "change, axes, match",
    [
        ({"run": "plain"}, {"model.n_estimators": [3, 4]}, "section 'run' must be a mapping"),
        ({"comparability": {"tiers": ["model"]}}, {"model.n_estimators": [3, 4]}, "comparability.tiers must be a mapping"),
        ({"preprocessing": [{"id": "pca", "n_components": 2}]}, {"preprocessing.n_components": [2, 3]},
         "only name fields of mappings"),
    ],
)
def test_a_malformed_sweep_is_refused_rather_than_crashing(
    tmp_path: Path, change: dict[str, Any], axes: dict[str, Any], match: str
) -> None:
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({**_small(), **change}), encoding="utf-8")
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(yaml.safe_dump({"spec": "base.yaml", "axes": axes}), encoding="utf-8")
    with pytest.raises(SpecError, match=match):
        load_sweep(sweep)


def test_a_number_too_large_for_a_float_parameter_is_refused() -> None:
    with pytest.raises(SpecError, match="small enough"):
        resolve_spec(_small(smoother={"id": "kalman_local_level", "alpha": 10**400}))


def test_yaml_nested_too_deeply_is_refused() -> None:
    with pytest.raises(SpecError, match="too deeply"):
        load_yaml("a: " + "[" * 20000 + "]" * 20000)


def test_a_record_nested_too_deeply_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "deep.json"
    path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    with pytest.raises(RecordError):
        ResultRecord.load(path)


def test_an_extends_path_with_a_nul_character_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="not a usable spec path"):
        resolve_spec({**_small(), "extends": "base\0.yaml"}, base_dir=tmp_path)


def test_a_component_inside_a_namespace_package_is_covered_by_the_whole_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "eegbench_namespace_package"
    package.mkdir()
    (package / "helpers.py").write_text("SCALE = 1\n", encoding="utf-8")
    (package / "component.py").write_text(
        "from eegbench_namespace_package.helpers import SCALE\n\n\nclass Scaled:\n    scale = SCALE\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        module = importlib.import_module("eegbench_namespace_package.component")
        before = factory_source_digest(module.Scaled)
        (package / "helpers.py").write_text("SCALE = 2\n", encoding="utf-8")
        assert before is not None
        assert factory_source_digest(module.Scaled) != before
    finally:
        for name in ("eegbench_namespace_package.component", "eegbench_namespace_package.helpers", "eegbench_namespace_package"):
            sys.modules.pop(name, None)


# Data identity


def _same_size_replacement(target: Path, scratch: Path, seed: int) -> None:
    """Give a SEED raw file other content of the same size and keep its modification time."""
    before = target.stat()
    other = make_seed_tree(scratch, {1: THREE_DATES}, seed=seed)
    payload = (other / "Preprocessed_EEG" / target.name).read_bytes()
    assert len(payload) == before.st_size
    target.write_bytes(payload)
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_a_later_run_in_the_same_process_hashes_the_data_again(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path / "tree", {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root)
    spec["execution"]["cache_dir"] = str(tmp_path / "cache")
    resolved = resolve_spec(spec)
    first = run(resolved)
    _same_size_replacement(root / "Preprocessed_EEG" / f"1_{THREE_DATES[0]}.mat", tmp_path / "other", seed=11)
    second = run(resolved)
    assert second.data["manifest"] != first.data["manifest"]
    assert second.data["checksum_source"] == "content"


def test_a_seed_file_name_with_a_zero_padded_subject_is_refused(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES[:2], 2: THREE_DATES})
    raw = root / "Preprocessed_EEG"
    shutil.copy(raw / f"1_{THREE_DATES[0]}.mat", raw / f"01_{THREE_DATES[2]}.mat")
    with pytest.raises(MissingDataError, match="leading zero"):
        SeedAdapter(n_trials=3).capabilities(root)


def test_two_sessions_with_identical_content_are_refused_before_loading(tmp_path: Path, no_loading: None) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    raw = root / "Preprocessed_EEG"
    shutil.copy(raw / f"1_{THREE_DATES[0]}.mat", raw / f"1_{THREE_DATES[1]}.mat")
    spec = resolve_spec(_seed_spec(root))
    with pytest.raises(MissingDataError, match="identical content"):
        plan(spec)


def test_shipped_features_with_another_channel_count_are_refused_while_reading_capabilities(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    rng = np.random.default_rng(0)
    arrays = {f"{key}{t}": rng.normal(size=(3, 4, 5)) for key in ("de_LDS", "de_movingAve") for t in range(1, 4)}
    savemat(root / "ExtractedFeatures_1s" / f"1_{THREE_DATES[0]}.mat", arrays)
    with pytest.raises(MissingDataError, match=r"expected \(4 channels"):
        SeedAdapter(n_trials=3).capabilities(root)


def test_a_seed_tree_with_a_short_subject_is_not_a_complete_walk_even_without_an_expected_count(tmp_path: Path) -> None:
    complete = make_seed_tree(tmp_path / "complete", {s: THREE_DATES for s in range(1, 16)}, trials=15, seconds=1)
    short = make_seed_tree(
        tmp_path / "short", {**{s: THREE_DATES for s in range(1, 15)}, 15: THREE_DATES[:2]}, trials=15, seconds=1
    )
    adapter = SeedAdapter(n_trials=15, expected_sessions_per_subject=None)
    assert adapter.capabilities(complete).extras["complete_walk"] is True
    assert adapter.capabilities(short).extras["complete_walk"] is False


def test_a_manifest_row_whose_identity_field_is_empty_is_refused_whatever_else_it_carries(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    listed = SyntheticAdapter.manifest
    monkeypatch.setattr(
        SyntheticAdapter, "manifest",
        lambda self, root=None: [{**row, "generator": None, "file": "x.mat"} for row in listed(self, root)],
    )
    spec = resolve_spec(_small())
    with pytest.raises(CapabilityError, match="no content identity in generator"):
        plan(spec)


def test_an_adapter_that_declares_no_identity_fields_is_refused(monkeypatch: pytest.MonkeyPatch, no_loading: None) -> None:
    monkeypatch.setattr(SyntheticAdapter, "identity_fields", ())
    spec = resolve_spec(_small())
    with pytest.raises(CapabilityError, match="declares no identity_fields"):
        plan(spec)


# Plan-time checks on the skeleton


def _stride_spec() -> dict[str, Any]:
    return _small(
        protocol={"id": "cross_subject", "train_stride": 2, "exclude_trials": [2]},
        preprocessing=[{"id": "pca", "n_components": 60}],
    )


def test_a_stride_is_counted_once_when_the_plan_bounds_the_training_rows(no_loading: None) -> None:
    assert plan(resolve_spec(_stride_spec())).min_training_rows >= 60


def test_every_fold_trains_on_at_least_the_planned_minimum_under_a_stride() -> None:
    record = run(resolve_spec(_stride_spec()))
    assert min(fold.train["n"] for fold in record.folds) >= record.derived["min_training_rows_planned"]


def test_a_protocol_that_can_make_no_fold_is_refused_before_loading(tmp_path: Path, no_loading: None) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES[:2], 2: THREE_DATES})
    spec = _seed_spec(root, allow_incomplete=True)
    spec["protocol"] = {"id": "within_subject_cross_session", "subjects": [1], "test_sessions": [3]}
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match="produced no fold"):
        plan(resolved)


def test_a_fold_with_no_test_row_is_refused_before_loading(tmp_path: Path, no_loading: None) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES[:1], 3: THREE_DATES})
    spec = _seed_spec(root, allow_incomplete=True)
    spec["protocol"] = {"id": "cross_subject", "sessions": [2, 3]}
    resolved = resolve_spec(spec)
    with pytest.raises(ShortcutBlocked, match="no test row: s02"):
        plan(resolved)


def test_a_gallery_subject_without_the_probe_session_is_refused_before_loading(tmp_path: Path, no_loading: None) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES[:1], 2: THREE_DATES, 3: THREE_DATES})
    spec = {
        "run": {"name": "gallery"},
        "dataset": {"id": "seed", "n_trials": 3, "allow_incomplete": True},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2},
        "model": {"id": "cosine"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1, "data_roots": {"seed": str(root)}},
    }
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match=r"gallery subject\(s\) \[1\] lack session"):
        plan(resolved)


# Batch 10: record tiers, group order, fold-step widths, generator seeds


def test_groups_do_not_depend_on_the_order_the_runs_are_given_in() -> None:
    written = [
        {},
        {"materiality": {"minimum_effect": 0.02}},
        {"materiality": {"minimum_effect": 0.10}},
        {"materiality": {"minimum_effect": 0.02}, "decision_rule": {"alpha": 0.05}},
    ]
    specs = [resolve_spec(_small(statistics=statistics)) for statistics in written]
    seen = set()
    for order in itertools.permutations(range(len(specs))):
        groups = group_by_common_ground([specs[i] for i in order])
        seen.add(frozenset(frozenset(order[i] for i in group) for group in groups))
    assert len(seen) == 1


def test_a_record_whose_spec_gives_a_tier_that_is_not_1_2_or_3_is_refused(saved: Path, tmp_path: Path) -> None:
    def fractional(payload: dict[str, Any]) -> None:
        payload["spec"]["comparability"]["tiers"] = {"model.n_estimators": 2.5}
        fields = {**payload["fingerprint"]["fields"], "comparability.tiers.model.n_estimators": 2.5}
        tiers = {**payload["fingerprint"]["tiers"], "comparability.tiers.model.n_estimators": 1}
        payload["fingerprint"] = build_fingerprint(fields, tiers).as_dict()

    with pytest.raises(RecordError, match="not 1, 2 or 3"):
        ResultRecord.load(_rewritten(saved, tmp_path / "fraction.json", fractional))


def test_a_record_whose_fingerprint_holds_a_field_of_no_section_is_refused(saved: Path, tmp_path: Path) -> None:
    def stray(payload: dict[str, Any]) -> None:
        fields = {**payload["fingerprint"]["fields"], "foo.x": 1}
        tiers = {**payload["fingerprint"]["tiers"], "foo.x": 1}
        payload["fingerprint"] = build_fingerprint(fields, tiers).as_dict()

    with pytest.raises(RecordError, match="belong to no section"):
        ResultRecord.load(_rewritten(saved, tmp_path / "stray.json", stray))


def test_a_record_too_deeply_nested_to_digest_is_refused(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eegbench.record as record_module

    def too_deep(payload: object) -> str:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(record_module, "content_digest", too_deep)
    with pytest.raises(RecordError, match="cannot be digested"):
        ResultRecord.load(saved)


def test_a_fold_step_after_one_that_changes_the_width_is_checked_against_its_output(no_loading: None) -> None:
    spec = resolve_spec(_small(preprocessing=[{"id": "pca", "n_components": 10}, {"id": "pca", "n_components": 20}]))
    with pytest.raises(CapabilityError, match="n_components=20 exceeds the 10 columns"):
        plan(spec)


def test_an_integer_max_features_is_checked_against_the_width_after_preprocessing(no_loading: None) -> None:
    spec = resolve_spec(_small(model={**SMALL_MODEL, "max_features": 5}, preprocessing=[{"id": "pca", "n_components": 3}]))
    with pytest.raises(CapabilityError, match="max_features=5 exceeds the 3 columns"):
        plan(spec)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_a_synthetic_generator_seed_outside_what_numpy_accepts_is_refused(seed: int) -> None:
    with pytest.raises(SpecError, match="seed must be from 0"):
        resolve_spec(_small(dataset={"seed": seed}))


# Resource bounds


@pytest.mark.parametrize(
    "dataset, match",
    [
        ({"n_subjects": 10**20}, "recordings"),
        ({"n_channels": 10**9}, "n_channels"),
        ({"n_subjects": 1000, "n_sessions": 10, "n_trials": 100, "epochs_per_trial": 1000}, "epochs"),
    ],
)
def test_a_synthetic_dataset_too_large_to_plan_is_refused_at_resolve(dataset: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(_small(dataset=dataset))


def test_a_planning_skeleton_too_large_to_build_is_skipped_rather_than_allocated(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    import eegbench.runner as runner_module

    monkeypatch.setattr(runner_module, "MAX_SKELETON_ROWS", 10)
    planned = plan(resolve_spec(_small(preprocessing=[{"id": "pca", "n_components": 60}])))
    assert planned.min_training_rows is None
    assert any("planning skeleton would hold 36 rows" in warning for warning in planned.warnings)


def test_an_stft_window_far_longer_than_the_data_allows_is_refused_without_allocating_it(no_loading: None) -> None:
    spec = resolve_spec(_small(dataset={"epoch_sec": 1.0}, features={"id": "de_stft", "win_sec": 1e9, "hop_sec": 1e9}))
    with pytest.raises(CapabilityError, match="win_sec"):
        plan(spec)


# Caches


def test_a_cache_dir_that_is_a_file_is_refused_before_loading(tmp_path: Path, no_loading: None) -> None:
    blocker = tmp_path / "cache"
    blocker.write_text("", encoding="utf-8")
    spec = resolve_spec(_small(execution={"n_jobs": 1, "cache_dir": str(blocker)}))
    with pytest.raises(CapabilityError, match="is a file, not a directory"):
        plan(spec)


@pytest.mark.parametrize(
    "content",
    [b"\xff\xfe", b"[1, 2]", b"{not json", b"[" * 100000 + b"]" * 100000],
    ids=["not_utf8", "a_list", "not_json", "nested_too_deeply"],
)
def test_an_unreadable_hash_cache_file_is_rebuilt(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "file_hashes.json").write_bytes(content)
    data = tmp_path / "data.bin"
    data.write_bytes(b"x")
    assert len(HashCache(tmp_path).sha256(data)) == 64
    assert json.loads((tmp_path / "file_hashes.json").read_text(encoding="utf-8"))


def test_a_corrupt_feature_cache_entry_is_computed_again(tmp_path: Path) -> None:
    spec = resolve_spec(_small(execution={"n_jobs": 1, "cache_dir": str(tmp_path)}))
    first = run(spec)
    entries = list((tmp_path / "features").glob("*.json"))
    assert entries
    for entry in entries:
        entry.write_text("{not json", encoding="utf-8")
    assert run(spec).summary["value"] == first.summary["value"]
