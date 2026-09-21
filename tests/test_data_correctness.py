"""Section one of the gap audit: things that made a number wrong without saying so.

Each test pins one of them: a label space that was accepted and ignored, a
missing recording that silently renumbered sessions, a clip order that
depended on which other recordings were loaded, an inner split request that
was ignored, folds that vanished from a metric, a test session that silently
produced no fold, and a montage that dropped channels without a trace.
"""
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.record import FoldMeta
from eegbench.errors import CapabilityError, MissingDataError
from eegbench.protocols.within_subject_cross_session import WithinSubjectCrossSession
from eegbench.registry import Registry
from eegbench.runner import plan, run
from eegbench.spec import compare, resolve_spec
from eegbench.spec.fingerprint import build_fingerprint


def _seed_spec(root: Path, **dataset: object) -> dict:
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


def test_a_missing_recording_is_refused_before_sessions_can_be_renumbered(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: ["20131027", "20131105"], 2: THREE_DATES})
    with pytest.raises(MissingDataError, match="renumber"):
        SeedAdapter(n_trials=3).capabilities(root)


def test_allow_incomplete_runs_on_what_is_there_and_records_the_gap(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: ["20131027", "20131105"], 2: THREE_DATES})
    capabilities = SeedAdapter(n_trials=3, allow_incomplete=True).capabilities(root)
    assert capabilities.extras["incomplete_subjects"] == {"1": ["20131027", "20131105"]}
    warnings = plan(resolve_spec(_seed_spec(root, allow_incomplete=True, subjects=[2]))).warnings
    assert any("incomplete" in warning for warning in warnings)


def test_capabilities_describe_the_selected_subset_not_the_disk(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    capabilities = SeedAdapter(n_trials=3, sessions=[1]).capabilities(root)
    assert capabilities.session_ids == (1,)
    assert dict(capabilities.sessions_per_subject) == {1: 1, 2: 1}


def test_a_one_session_selection_is_refused_before_anything_is_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("data was loaded before negotiation refused the spec")

    monkeypatch.setattr(SeedAdapter, "_load_recording", must_not_load)
    with pytest.raises(CapabilityError, match="two sessions"):
        run(resolve_spec(_seed_spec(root, sessions=[1])))


def test_a_subject_the_dataset_lacks_is_refused_by_name(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    with pytest.raises(CapabilityError, match="99"):
        plan(resolve_spec(_seed_spec(root, subjects=[99])))


def test_every_file_a_recording_is_built_from_is_checksummed(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES})
    row = SeedAdapter(n_trials=3).load(root).dataset_meta["recordings"][0]
    for key in ("sha256", "feature_sha256", "locs_sha256"):
        assert len(row[key]) == 64


def test_shipped_de_lds_features_run_through_the_precomputed_component(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root, precomputed=["de_LDS"])
    spec["features"] = {"id": "precomputed", "key": "de_LDS"}
    record = run(resolve_spec(spec))
    assert record.derived["causal"] is False
    assert record.derived["design_columns"] == 4 * 5


def test_a_precomputed_feature_whose_causality_contradicts_the_dataset_is_refused(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root, precomputed=["de_LDS"])
    spec["features"] = {"id": "precomputed", "key": "de_LDS", "causal": True}
    with pytest.raises(CapabilityError, match="causal"):
        run(resolve_spec(spec))


def test_label_space_turns_three_classes_into_one_versus_rest() -> None:
    spec = synthetic_spec(
        task={"id": "classification", "label_space": {"class0": ["class0"], "rest": ["class1", "class2"]}}
    )
    record = run(resolve_spec(spec))
    assert record.derived["label_names"] == ["class0", "rest"]
    predictions = np.concatenate([np.asarray(fold.rows["y_pred"]) for fold in record.folds])
    assert set(predictions.tolist()) <= {0, 1}
    assert all(len(matrix) == 2 for matrix in record.summary["confusion_per_run"].values())


def test_a_label_space_naming_a_label_the_dataset_lacks_is_refused_before_loading() -> None:
    spec = synthetic_spec(task={"id": "classification", "label_space": {"positive": ["positive"], "rest": ["class0"]}})
    with pytest.raises(CapabilityError, match="positive"):
        plan(resolve_spec(spec))


def test_a_label_space_leaving_a_label_unmapped_is_refused() -> None:
    spec = synthetic_spec(task={"id": "classification", "label_space": {"a": ["class0"], "b": ["class1"]}})
    with pytest.raises(CapabilityError, match="class2"):
        plan(resolve_spec(spec))


def test_the_legacy_global_walk_on_a_subset_is_flagged(tmp_path: Path) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root, subjects=[2])
    spec["controls"] = {"clip_order_permutation": {"enabled": True, "rng_scope": "global_walk"}}
    spec["seeds"] = {"model": [42], "control": [11]}
    assert any("global walk" in warning for warning in plan(resolve_spec(spec)).warnings)


def test_realised_stream_orders_are_recorded_for_every_control_seed() -> None:
    spec = synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True}}, seeds={"model": [42], "control": [11, 12]}
    )
    record = run(resolve_spec(spec))
    assert set(record.stream_orders) == {"11", "12"}
    for orders in record.stream_orders.values():
        assert all(order[0] == 2 for order in orders.values())
    assert set(record.summary["per_run"]) == {"control=11,model=42", "control=12,model=42"}
    assert set(record.summary["per_seed"]) == {"42"}


def test_an_inner_split_is_provided_and_is_session_disjoint(local_registry: Registry) -> None:
    from eegbench.estimators.random_forest import RandomForestEstimator

    seen: list[tuple[set, set]] = []

    class NeedsInner(RandomForestEstimator):
        id = "needs_inner"
        is_stochastic = False
        needs_inner_split = True

        def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> Any:
            fit_rows, validation_rows = meta.inner_split()
            sessions = meta.groups["session_id"]
            positions = {int(r): i for i, r in enumerate(meta.train_rows)}
            seen.append((
                {int(sessions[positions[int(r)]]) for r in fit_rows},
                {int(sessions[positions[int(r)]]) for r in validation_rows},
            ))
            return super().fit(x, y, meta, seed)

    local_registry.register("estimator", "needs_inner", NeedsInner, defaults={"n_estimators": 5})
    spec = synthetic_spec(dataset={"n_sessions": 3}, model={"id": "needs_inner"})
    run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert seen
    assert all(fit and validation and not (fit & validation) for fit, validation in seen)


def test_an_inner_split_the_protocol_cannot_make_is_refused_before_loading(local_registry: Registry) -> None:
    from eegbench.estimators.random_forest import RandomForestEstimator

    class NeedsInner(RandomForestEstimator):
        id = "needs_inner_two"
        needs_inner_split = True

    local_registry.register("estimator", "needs_inner_two", NeedsInner, defaults={"n_estimators": 5})
    spec = synthetic_spec(model={"id": "needs_inner_two"})
    with pytest.raises(CapabilityError, match="three sessions"):
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)


def test_folds_without_a_scored_unit_are_named_and_the_value_is_undefined(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    # A dataset that does not declare its trial lengths, so the plan cannot see that scoring keeps nothing.
    declared = SyntheticAdapter.capabilities
    monkeypatch.setattr(
        SyntheticAdapter, "capabilities", lambda self, root=None: replace(declared(self, root), max_epochs_per_trial=None)
    )
    spec = synthetic_spec(task={"id": "classification", "coverage": {"skip_after_boundary_sec": 12, "applies_to": ["score"]}})
    record = run(resolve_spec(spec))
    assert record.summary["value"] is None
    assert record.summary["n_folds_scored"] == 0
    assert any("no scored unit" in warning for warning in record.warnings)


def test_a_test_session_a_subject_lacks_is_reported_and_short_subjects_can_be_skipped() -> None:
    rows = []
    for subject, sessions in ((1, (1, 2, 3)), (2, (1, 2))):
        for session in sessions:
            for trial in (1, 2):
                for onset in range(3):
                    rows.append((subject, session, trial, onset, trial - 1))
    columns = np.array(rows)
    index = EpochIndex(
        subject_id=columns[:, 0], session_id=columns[:, 1], trial_id=columns[:, 2],
        onset_sec=columns[:, 3], label=columns[:, 4], label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a", "b"), hop_sec=1.0,
    )
    result = WithinSubjectCrossSession(test_sessions=[3]).split(index)
    assert [fold.fold_id for fold in result] == ["s01_e3"]
    assert any("no session 3" in note for note in result.notes)


def test_the_montage_records_what_it_dropped_and_the_run_says_so() -> None:
    spec = synthetic_spec(montage={"id": "custom", "channels": ["CH0", "CH1", "CH9"], "on_missing": "drop"})
    record = run(resolve_spec(spec))
    assert all(meta["dropped"] == ["CH9"] for meta in record.data["montage"].values())
    assert any("dropped" in warning for warning in record.warnings)


def test_a_montage_that_selects_nothing_is_refused() -> None:
    spec = synthetic_spec(montage={"id": "custom", "channels": ["X1"], "on_missing": "drop"})
    with pytest.raises(CapabilityError, match="no channel"):
        run(resolve_spec(spec))


def test_recordings_that_disagree_on_channels_are_refused_at_the_first_disagreement(local_registry: Registry) -> None:
    class Uneven(SyntheticAdapter):
        id = "uneven"

        def _recording(self, subject: int, session: int) -> EpochSet:
            epochs = super()._recording(subject, session)
            if subject == 2:
                return EpochSet(index=epochs.index, x=epochs.x[:, :-1], ch_names=epochs.ch_names[:-1],
                                dataset_meta=epochs.dataset_meta)
            return epochs

    from eegbench.registry import REGISTRY

    defaults = dict(REGISTRY.get("dataset", "synthetic").defaults)
    local_registry.register("dataset", "uneven", Uneven, defaults=defaults,
                            choices={"label_level": ("subject", "session", "trial", "epoch")})
    spec = synthetic_spec()
    spec["dataset"] = {**spec["dataset"], "id": "uneven"}
    with pytest.raises(CapabilityError, match="agree on the montage"):
        run(resolve_spec(spec, registry=local_registry), registry=local_registry)


def test_the_data_a_run_read_is_common_ground() -> None:
    record = run(resolve_spec(synthetic_spec()))
    fields = dict(record.fingerprint["fields"])
    tiers = dict(record.fingerprint["tiers"])
    assert tiers["data.manifest"] == 1
    other = dict(fields)
    other["data.manifest"] = "a-different-dataset"
    verdict = compare(build_fingerprint(fields, tiers), build_fingerprint(other, tiers))
    assert not verdict.comparable
    assert "data.manifest" in verdict.blocking_differences
