"""Fold-fitted representation steps: fitted inside each fold, on a pool the fold allows.

A representation step that declares fold_fitted is fitted by the runner once
per fold, on the rows of the pool its fit_scope names (the task's training
rows, the whole training recordings, or every recording of the subjects
without a test row), with the pool's labels set to zero, and applied to the
recordings the fold touches. These tests pin: the pools of every protocol;
that the representation after the fitted step, computed on the touched
recordings only, equals the whole-index computation restricted to them, for
every registered step; that a test-only fitted step is fitted once per pool,
never sees a test row or a label, and leaves a record that verifies and
refuses tampering; that the records keep today's order; that resolve refuses
fold_fitted outside contrasts, smoother and baseline and fold_safe=False
without it, and derives fold_safe from the scopes; and that the plan refuses,
before loading, what a fold-fitted step cannot do.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.context import FoldContext
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import DesignMatrix, EpochIndex, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, ShortcutBlocked, SpecError
from eegbench.fitting import (
    FIT_SCOPES,
    RepresentationFit,
    fitted_digest,
    pool_rows,
    touched_rows,
    training_recordings,
)
from eegbench.protocols.base import Fold
from eegbench.record import FoldRecord, ResultRecord
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout
from eegbench.verify import verify_record

FIT_LOG: list[dict[str, Any]] = []


class _FittedPoolMean:
    def __init__(self, mean: np.ndarray, recordings: tuple[tuple[int, int], ...]) -> None:
        self.mean = mean
        self.recordings = recordings

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return features.with_values(features.x - self.mean)

    def fitted_values(self) -> dict[str, Any]:
        return {"n_recordings": len(self.recordings)}

    def fitted_arrays(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean}


class PoolMean:
    """Subtract the mean of the pool's rows, per channel and band (a test-only fold-fitted step)."""

    id = "pool_mean"
    causal = True
    fold_safe = False
    fold_fitted = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def __init__(self, fit_scope: str = "training_recordings") -> None:
        self.fit_scope = fit_scope

    def fit(self, fit: RepresentationFit) -> _FittedPoolMean:
        pool = fit.pool(self.fit_scope)
        FIT_LOG.append({
            "fold_id": fit.fold_id,
            "rows": pool.rows.copy(),
            "labels": pool.features.index.label.copy(),
            "subjects": sorted({int(s) for s in pool.features.index.subject_id}),
            "test_subjects": tuple(fit.test_subjects),
        })
        return _FittedPoolMean(pool.features.x.mean(axis=0), pool.recordings)


def _registry() -> Registry:
    registry = REGISTRY.copy()
    registry.register(
        "baseline", "pool_mean", PoolMean, defaults={"fit_scope": "training_recordings"},
        choices={"fit_scope": FIT_SCOPES}, causal=True, fold_safe=False, fold_fitted=True,
    )
    return registry


def _spec(**sections: Any) -> dict[str, Any]:
    base = synthetic_spec(
        {"n_subjects": 3, "n_sessions": 3, "n_trials": 4, "epochs_per_trial": 6, "n_channels": 3},
        smoother={"id": "none"},
        baseline={"id": "pool_mean", "fit_scope": "other_subjects"},
        assembly={"id": "flatten"},
        protocol={"id": "within_subject_cross_session", "exclude_trials": [2]},
        task={"id": "classification"},
        model={"id": "random_forest", "n_estimators": 5},
    )
    base.update(copy.deepcopy(sections))
    return base


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _index(n_subjects: int = 3, n_sessions: int = 3, n_trials: int = 4, per_trial: int = 3) -> EpochIndex:
    rows = [
        (s, e, t, o)
        for s in range(1, n_subjects + 1)
        for e in range(1, n_sessions + 1)
        for t in range(1, n_trials + 1)
        for o in range(per_trial)
    ]
    columns = np.array(rows)
    return EpochIndex(
        subject_id=columns[:, 0], session_id=columns[:, 1], trial_id=columns[:, 2],
        label=(columns[:, 2] - 1) % 2, onset_sec=columns[:, 3].astype(float),
        label_level=LabelLevel.TRIAL, fs=100.0, label_names=("a", "b"), hop_sec=1.0,
    )


def _protocol(pid: str, **params: Any) -> Any:
    return REGISTRY.build("protocol", pid, params)


def _task(**params: Any) -> Any:
    return REGISTRY.build("task", "classification", params)


# restrict and select


def test_restrict_streams_the_kept_rows_in_the_order_the_layout_streamed_them() -> None:
    index = _index(n_subjects=1, n_sessions=2, n_trials=3, per_trial=2)
    rng = np.random.default_rng(0)
    order = np.concatenate([rng.permutation(np.arange(6)), 6 + rng.permutation(np.arange(6))])
    layout = StreamLayout.from_order(index, order)
    rows = np.array([1, 2, 4, 7, 9, 11])
    restricted = layout.restrict(rows)
    assert np.array_equal(restricted.index.trial_id, index.trial_id[rows])
    assert np.array_equal(rows[restricted.order], order[np.isin(order, rows)])
    for recording in restricted.recordings:
        assert len(restricted.stream_rows(int(recording))) == 3


def test_restrict_refuses_rows_that_are_not_sorted_and_distinct() -> None:
    layout = StreamLayout.natural(_index(n_subjects=1, n_sessions=1))
    with pytest.raises(ValueError, match="sorted, distinct"):
        layout.restrict(np.array([3, 1]))
    with pytest.raises(ValueError, match="sorted, distinct"):
        layout.restrict(np.array([1, 1]))


def test_select_keeps_the_rows_their_index_the_names_and_the_channel_kind() -> None:
    index = _index(n_subjects=1, n_sessions=2, n_trials=2, per_trial=2)
    x = np.arange(index.n_epochs * 2 * 3, dtype=float).reshape(index.n_epochs, 2, 3)
    features = FeatureSet(index=index, x=x, ch_names=("A~B", "A~C"), band_names=("p", "q", "r"), channel_kind="pair")
    kept = features.select(np.array([0, 3, 5]))
    assert np.array_equal(kept.x, x[[0, 3, 5]])
    assert np.array_equal(kept.index.trial_id, index.trial_id[[0, 3, 5]])
    assert kept.ch_names == features.ch_names and kept.channel_kind == "pair"


# pools


def test_within_subject_cross_session_pools_follow_the_design_table() -> None:
    index = _index()
    task = _task()
    fold = next(f for f in _protocol("within_subject_cross_session", exclude_trials=[2]).split(index).folds
                if f.fold_id == "s01_e1")
    s, e = index.subject_id, index.session_id
    assert np.array_equal(pool_rows("training_rows", index, fold, task), fold.train)
    assert np.array_equal(pool_rows("training_recordings", index, fold, task), np.flatnonzero((s == 1) & (e != 1)))
    assert np.array_equal(pool_rows("other_subjects", index, fold, task), np.flatnonzero(s != 1))
    assert training_recordings(index, fold) == ((1, 2), (1, 3))
    assert np.array_equal(touched_rows(index, fold), np.flatnonzero(s == 1))


def test_cross_subject_pools_hold_the_other_subjects() -> None:
    index = _index()
    fold = _protocol("cross_subject").split(index).folds[0]
    s = index.subject_id
    held_out = int(np.unique(s[fold.test])[0])
    assert np.array_equal(pool_rows("training_recordings", index, fold, _task()), np.flatnonzero(s != held_out))
    assert np.array_equal(pool_rows("other_subjects", index, fold, _task()), np.flatnonzero(s != held_out))
    assert np.array_equal(touched_rows(index, fold), np.arange(index.n_epochs))


def test_cross_subject_cross_day_other_subjects_holds_their_test_session_too() -> None:
    index = _index()
    fold = next(f for f in _protocol("cross_subject_cross_day").split(index).folds if f.fold_id.startswith("s01"))
    s, e = index.subject_id, index.session_id
    test_session = int(np.unique(e[fold.test])[0])
    assert np.array_equal(
        pool_rows("training_recordings", index, fold, _task()), np.flatnonzero((s != 1) & (e != test_session))
    )
    assert np.array_equal(pool_rows("other_subjects", index, fold, _task()), np.flatnonzero(s != 1))


def test_within_session_has_no_training_recording_and_trains_on_its_training_trials() -> None:
    index = _index()
    fold = _protocol("within_session", test_trials=[4]).split(index).folds[0]
    assert len(pool_rows("training_recordings", index, fold, _task())) == 0
    assert np.array_equal(pool_rows("training_rows", index, fold, _task()), fold.train)


def test_the_training_rows_pool_is_the_tasks_training_rows_after_coverage() -> None:
    index = _index(per_trial=4)
    fold = _protocol("within_subject_cross_session").split(index).folds[0]
    task = _task(coverage={"skip_after_boundary_sec": 2})
    rows = pool_rows("training_rows", index, fold, task)
    assert np.array_equal(rows, task.training_rows(index, fold.train))
    assert len(rows) < len(fold.train)


def test_verification_gallery_pools_are_the_training_subjects_and_everyone_outside_the_gallery() -> None:
    index = _index(n_subjects=4)
    protocol = _protocol("verification_gallery", gallery_subjects=[1, 2], training_subjects=[3])
    fold = protocol.split(index).folds[0]
    s = index.subject_id
    assert np.array_equal(pool_rows("training_recordings", index, fold, None), np.flatnonzero(s == 3))
    assert np.array_equal(pool_rows("other_subjects", index, fold, None), np.flatnonzero(s >= 3))


class _LeakyTask:
    """A task whose training rows include a test row, as a broken coverage rule might."""

    family = "predictor"

    def training_rows(self, index: EpochIndex, rows: np.ndarray) -> np.ndarray:
        return np.concatenate([rows, [0]])


def test_a_pool_that_would_hold_a_test_row_is_blocked() -> None:
    index = _index(n_subjects=2, n_sessions=1)
    fold = Fold("bad", train=np.flatnonzero(index.subject_id == 2), test=np.array([0]))
    with pytest.raises(ShortcutBlocked, match="test row"):
        pool_rows("training_rows", index, fold, _LeakyTask())


def test_an_empty_pool_is_refused_naming_the_fold_and_the_scope() -> None:
    index = _index(n_subjects=1, n_sessions=1)
    fold = Fold("s01_e1", train=np.array([0, 1]), test=np.array([2]))
    features = FeatureSet(index=index, x=np.zeros((index.n_epochs, 1, 1)), ch_names=("A",), band_names=("b",))
    fit = RepresentationFit(fold, features, StreamLayout.natural(index), task=None, seed=None)
    with pytest.raises(CapabilityError, match="s01_e1.*other_subjects"):
        fit.pool("other_subjects")


def test_a_step_may_read_only_the_pools_it_declares() -> None:
    index = _index()
    fold = _protocol("within_subject_cross_session").split(index).folds[0]
    features = FeatureSet(index=index, x=np.zeros((index.n_epochs, 1, 1)), ch_names=("A",), band_names=("b",))
    fit = RepresentationFit(fold, features, StreamLayout.natural(index), scopes=("training_recordings",))
    assert len(fit.pool("training_recordings").rows)
    with pytest.raises(CapabilityError, match="other_subjects.*training_recordings"):
        fit.pool("other_subjects")


def test_the_pool_zeroes_labels_and_keeps_only_its_rows() -> None:
    index = _index()
    fold = _protocol("within_subject_cross_session").split(index).folds[0]
    x = np.random.default_rng(1).normal(size=(index.n_epochs, 2, 2))
    features = FeatureSet(index=index, x=x, ch_names=("A", "B"), band_names=("p", "q"))
    fit = RepresentationFit(fold, features, StreamLayout.natural(index), task=_task(), seed=None)
    pool = fit.pool("other_subjects")
    assert np.all(pool.features.index.label == 0)
    assert np.array_equal(pool.features.x, x[pool.rows])
    assert pool.recordings == tuple((s, e) for s in (2, 3) for e in (1, 2, 3))
    assert pool.layout.index.n_epochs == len(pool.rows)


def test_the_digest_follows_the_arrays_in_name_order() -> None:
    a = fitted_digest({"b": np.array([1.0, 2.0]), "a": np.array([[3.0]])})
    assert a == fitted_digest({"a": np.array([[3.0]]), "b": np.array([1.0, 2.0])})
    assert len(a) == 24 and a != fitted_digest({"a": np.array([[3.0]]), "b": np.array([1.0, 2.5])})


# the suffix on the touched recordings equals the whole-index suffix


def _suffix_steps() -> list[tuple[str, Any]]:
    steps = []
    for kind in ("contrasts", "smoother", "baseline", "assembly"):
        for cid in REGISTRY.available(kind):
            component = REGISTRY.get(kind, cid)
            fitted = component.fold_fitted
            params = {} if cid != "reference_channel" else {"channel": "C2"}
            resolved = REGISTRY.resolve_params(kind, cid, params)
            if (fitted(resolved) if callable(fitted) else fitted):
                continue
            steps.append((f"{kind}:{cid}", REGISTRY.build(kind, cid, params)))
    return steps


@pytest.mark.parametrize("name, step", _suffix_steps(), ids=[name for name, _ in _suffix_steps()])
def test_a_step_on_whole_recordings_alone_equals_the_whole_index_restricted(name: str, step: Any) -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=3, per_trial=25)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(index.n_epochs, 4, 5)) + 3.0
    features = FeatureSet(
        index=index, x=x, ch_names=("C1", "C2", "C3", "C4"), band_names=("d", "t", "a", "b", "g")
    )
    # Each recording streams its trials in a shuffled order, its epochs in time order within a trial.
    order = np.concatenate([
        np.concatenate([
            np.flatnonzero((index.recording_key() == k) & (index.trial_id == t)) for t in rng.permutation([1, 2, 3])
        ])
        for k in range(4)
    ])
    layout = StreamLayout.from_order(index, order)
    rows = np.flatnonzero(np.isin(index.recording_key(), [1, 2]))
    if name.startswith("assembly:"):
        whole = step.assemble(features, layout).x[rows]
        part = step.assemble(features.select(rows), layout.restrict(rows)).x
    else:
        whole = step.apply(features, layout).x[rows]
        part = step.apply(features.select(rows), layout.restrict(rows)).x
    assert np.array_equal(whole, part)


# resolve


def test_fold_fitted_outside_contrasts_smoother_and_baseline_is_refused() -> None:
    registry = _registry()
    registry.register("assembly", "fitted_flatten", lambda **p: p, causal=True, fold_safe=False, fold_fitted=True)
    with pytest.raises(SpecError, match="fold_fitted"):
        resolve_spec(_spec(assembly={"id": "fitted_flatten"}, baseline={"id": "none"}), registry=registry)


def test_fold_safe_false_without_fold_fitted_is_still_refused() -> None:
    registry = _registry()
    registry.register("baseline", "leaky", lambda **p: p, causal=True, fold_safe=False)
    with pytest.raises(SpecError, match="fold_safe=False"):
        resolve_spec(_spec(baseline={"id": "leaky"}), registry=registry)


def test_a_fold_fitted_component_nested_in_a_step_that_is_not_is_refused() -> None:
    registry = _registry()

    class Wrapper:
        """A test baseline that nests another and is not fold-fitted itself."""

        id = "wrapper"
        state_scope = "none"

        def __init__(self, inner: Any) -> None:
            self.inner = inner

    registry.register(
        "baseline", "wrapper", Wrapper, defaults={"inner": {"id": "none"}}, types={"inner": (dict, str)},
        nested={"inner": "baseline"}, causal=True, fold_safe=True,
    )
    assert resolve_spec(_spec(baseline={"id": "wrapper"}), registry=registry).is_fold_safe
    with pytest.raises(SpecError, match="never be fitted"):
        resolve_spec(_spec(baseline={"id": "wrapper", "inner": "pool_mean"}), registry=registry)


def test_the_registry_refuses_a_class_whose_fold_fitted_attribute_disagrees() -> None:
    with pytest.raises(ValueError, match="fold_fitted"):
        Registry().register("baseline", "pool_mean", PoolMean, causal=True, fold_safe=False, fold_fitted=False)


@pytest.mark.parametrize("scope, fold_safe", [("training_rows", True), ("training_recordings", True),
                                              ("other_subjects", False)])
def test_derived_fold_safe_is_true_only_for_the_training_scopes(scope: str, fold_safe: bool) -> None:
    spec = resolve_spec(_spec(baseline={"id": "pool_mean", "fit_scope": scope}), registry=_registry())
    assert spec.is_fold_safe is fold_safe
    assert spec.fingerprint.fields["derived.fold_safe"] is fold_safe


def test_fit_scope_defaults_to_the_training_recordings() -> None:
    spec = resolve_spec(_spec(baseline={"id": "pool_mean"}), registry=_registry())
    assert spec.section("baseline")["fit_scope"] == "training_recordings"
    assert spec.fingerprint.tiers["baseline.fit_scope"] == 2


# the runner


def test_other_subjects_fits_once_per_subject_and_never_sees_a_test_row_or_a_label() -> None:
    FIT_LOG.clear()
    record = run(resolve_spec(_spec(), registry=_registry()), registry=_registry())
    assert len(record.folds) == 9
    assert len(FIT_LOG) == 3
    for entry in FIT_LOG:
        assert not set(entry["subjects"]) & set(entry["test_subjects"])
        assert np.all(entry["labels"] == 0)
    for fold in record.folds:
        entry = fold.representation["baseline"]
        assert entry["id"] == "pool_mean" and entry["fit_scope"] == "other_subjects"
        subject = int(fold.fold_id[1:3])
        assert all(not label.startswith(f"s{subject:02d}_") for label in entry["pool"]["recordings"])
        assert len(entry["digest"]) == 24
    assert record.derived["fold_fitted_steps"] == ["baseline"]
    assert record.derived["fit_scopes"] == {"baseline": ["other_subjects"]}
    assert record.derived["fold_safe"] is False


SEEN: list[tuple[str, str, np.ndarray, np.ndarray]] = []


class _FittedRecorder:
    classes = np.array([0, 1])

    def __init__(self, fold_id: str, test_rows: np.ndarray) -> None:
        self.fold_id = fold_id
        self.test_rows = test_rows

    def predict(self, x: np.ndarray) -> np.ndarray:
        SEEN.append(("test", self.fold_id, self.test_rows, np.array(x)))
        return np.zeros(len(x), dtype=np.int64)

    def decision_scores(self, x: np.ndarray) -> None:
        return None

    def effective_params(self) -> dict[str, Any]:
        return {}


class Recorder:
    """A test estimator that keeps the design rows it was fitted and scored on."""

    id = "recorder"
    family = "predictor"
    input_kind = "design"
    is_stochastic = False
    provides_scores = False

    def fit(self, x: np.ndarray, y: np.ndarray, meta: Any, seed: int) -> _FittedRecorder:
        SEEN.append(("train", meta.fold_id, np.asarray(meta.train_rows), np.array(x)))
        return _FittedRecorder(meta.fold_id, np.asarray(meta.test_rows))


def test_each_fold_trains_on_its_design_minus_the_mean_of_its_pool() -> None:
    registry = _registry()
    registry.register("estimator", "recorder", Recorder)
    protocol = {"id": "within_subject_cross_session", "exclude_trials": []}
    SEEN.clear()
    run(resolve_spec(_spec(baseline={"id": "none"}, model={"id": "recorder"}, protocol=protocol), registry=registry),
        registry=registry)
    width = SEEN[0][3].shape[1]
    raw = np.full((int(max(rows.max() for _, _, rows, _ in SEEN)) + 1, width), np.nan)
    for side, _, rows, x in SEEN:
        if side == "test":
            raw[rows] = x
    assert not np.isnan(raw).any()
    SEEN.clear()
    run(resolve_spec(_spec(model={"id": "recorder"}, protocol=protocol), registry=registry), registry=registry)
    index = SyntheticAdapter(n_subjects=3, n_sessions=3, n_trials=4, epochs_per_trial=6, n_channels=3).load().index
    trained = [(fold_id, rows, x) for side, fold_id, rows, x in SEEN if side == "train"]
    assert len(trained) == 9
    for fold_id, rows, x in trained:
        pool = index.subject_id != int(fold_id[1:3])
        np.testing.assert_allclose(x, raw[rows] - raw[pool].mean(axis=0), rtol=1e-12, atol=1e-12)


def test_the_training_recordings_scope_fits_once_per_fold_on_the_other_sessions() -> None:
    FIT_LOG.clear()
    run(resolve_spec(_spec(baseline={"id": "pool_mean"}), registry=_registry()), registry=_registry())
    assert len(FIT_LOG) == 9
    index = SyntheticAdapter(n_subjects=3, n_sessions=3, n_trials=4, epochs_per_trial=6, n_channels=3).load().index
    for entry in FIT_LOG:
        subject, session = int(entry["fold_id"][1:3]), int(entry["fold_id"][-1])
        expected = np.flatnonzero((index.subject_id == subject) & (index.session_id != session))
        assert np.array_equal(entry["rows"], expected)


def test_records_keep_the_model_seed_then_fold_order() -> None:
    spec = _spec(seeds={"model": [1, 2]})
    record = run(resolve_spec(spec, registry=_registry()), registry=_registry())
    reference = run(resolve_spec(_spec(seeds={"model": [1, 2]}, baseline={"id": "none"})))
    assert [(f.seed, f.fold_id) for f in record.folds] == [(f.seed, f.fold_id) for f in reference.folds]


def test_the_record_round_trips_and_verifies_and_a_tampered_digest_fails(tmp_path: Any) -> None:
    registry = _registry()
    record = run(resolve_spec(_spec(), registry=registry), registry=registry)
    path = record.save(tmp_path / "fitted.json")
    loaded = ResultRecord.load(path)
    assert loaded.schema_version == 3
    assert loaded.folds[0].representation == record.folds[0].to_json()["representation"]
    assert verify_record(loaded, registry=registry).reproduced
    tampered = ResultRecord.load(path)
    tampered.folds[0].representation["baseline"]["digest"] = "0" * 24
    report = verify_record(tampered, registry=registry)
    assert not report.reproduced
    assert any("representation" in problem for problem in report.problems)


def test_a_fold_record_without_representation_writes_and_reads_none() -> None:
    fold = FoldRecord("f", {}, {}, {"y_true": np.array([1])}, {}, 0.0, 1)
    assert "representation" not in fold.to_json()
    assert FoldRecord.from_json(fold.to_json()).representation == {}


def test_a_control_arm_refits_each_fold_on_the_fold_fitted_representation() -> None:
    registry = _registry()
    spec = _spec(
        controls={"random_labels": {"enabled": True, "unit": "cell"}}, seeds={"model": [42], "control": [3, 4]},
    )
    record = run(resolve_spec(spec, registry=registry), registry=registry)
    arm = record.controls["random_labels"]
    assert arm["draws"] == [3, 4]
    assert len(arm["folds"]) == 2 * 9 - 9 * len(arm["undefined_draws"])
    assert all(fold.representation["baseline"]["id"] == "pool_mean" for fold in arm["folds"])
    assert [(f.control_seed, f.fold_id) for f in arm["folds"]] == sorted(
        ((f.control_seed, f.fold_id) for f in arm["folds"]), key=lambda k: (k[0], k[1])
    )


# FoldContext with local rows


def test_a_fold_context_maps_global_rows_to_its_local_design_and_refuses_others() -> None:
    index = _index(n_subjects=2, n_sessions=1, n_trials=2, per_trial=2)
    local = np.array([4, 5, 6, 7])
    design = DesignMatrix(index=index.select(local), x=np.arange(8.0).reshape(4, 2), column_names=("a", "b"))
    features = FeatureSet(index=index.select(local), x=np.zeros((4, 1, 1)), ch_names=("A",), band_names=("b",))
    context = FoldContext(
        fold=Fold("f", train=np.array([4, 5]), test=np.array([6])), index=index, design=design, features=features,
        estimator=REGISTRY.build("estimator", "random_forest", {}), protocol=None, model_seed=1, local_rows=local,
    )
    assert np.array_equal(context.inputs(np.array([6, 4])), design.x[[2, 0]])
    with pytest.raises(CapabilityError, match="not represented"):
        context.inputs(np.array([0]))


# plan refusals, before loading


def test_within_session_with_the_training_recordings_scope_is_refused_before_loading(no_loading: None) -> None:
    spec = _spec(baseline={"id": "pool_mean"}, protocol={"id": "within_session", "test_trials": [4]})
    with pytest.raises(ShortcutBlocked, match="training_recordings"):
        plan(resolve_spec(spec, registry=_registry()), registry=_registry())


def test_two_fold_fitted_steps_in_one_chain_are_refused_before_loading(no_loading: None) -> None:
    registry = _registry()
    registry.register(
        "smoother", "pool_mean", PoolMean, defaults={"fit_scope": "training_recordings"},
        choices={"fit_scope": FIT_SCOPES}, causal=True, fold_safe=False, fold_fitted=True,
    )
    with pytest.raises(CapabilityError, match="one fold-fitted step"):
        plan(resolve_spec(_spec(smoother={"id": "pool_mean"}), registry=registry), registry=registry)


def test_a_waveform_estimator_with_a_fold_fitted_step_is_refused_before_loading(no_loading: None) -> None:
    registry = _registry()

    class WaveformModel:
        """A test estimator that reads waveforms."""

        id = "waveform_model"
        input_kind = "waveform"
        family = "predictor"

    registry.register("estimator", "waveform_model", WaveformModel)
    spec = _spec(model={"id": "waveform_model"}, assembly={"id": "flatten"})
    with pytest.raises(CapabilityError, match="waveform"):
        plan(resolve_spec(spec, registry=registry), registry=registry)


def test_a_scorer_protocol_without_training_subjects_refuses_the_training_scopes(no_loading: None) -> None:
    spec = _spec(
        baseline={"id": "pool_mean"}, protocol={"id": "verification_gallery"}, task={"id": "verification"},
        model={"id": "cosine"},
    )
    with pytest.raises(CapabilityError, match="training_subjects"):
        plan(resolve_spec(spec, registry=_registry()), registry=_registry())


def test_a_diagnostic_control_with_a_fold_fitted_step_is_refused_before_loading(no_loading: None) -> None:
    spec = _spec(controls={"recording_id_leak": {"enabled": True, "cv": 2}})
    with pytest.raises(CapabilityError, match="recording_id_leak"):
        plan(resolve_spec(spec, registry=_registry()), registry=_registry())


def test_a_fold_fitted_step_without_fit_is_refused_before_loading(no_loading: None) -> None:
    registry = _registry()

    class NoFit:
        """A fold-fitted step that forgot fit."""

        id = "no_fit"
        causal = True
        state_scope = "none"

        def __init__(self, fit_scope: str = "training_recordings") -> None:
            self.fit_scope = fit_scope

    registry.register("baseline", "no_fit", NoFit, defaults={"fit_scope": "training_recordings"}, causal=True,
                      fold_safe=False, fold_fitted=True)
    with pytest.raises(CapabilityError, match="fit"):
        plan(resolve_spec(_spec(baseline={"id": "no_fit"}), registry=registry), registry=registry)


def test_cross_subject_cross_day_warns_that_other_subjects_holds_the_test_session() -> None:
    spec = _spec(protocol={"id": "cross_subject_cross_day"})
    planned = plan(resolve_spec(spec, registry=_registry()), registry=_registry())
    assert any("other_subjects" in warning and "session" in warning for warning in planned.warnings)
