"""The regression task fits a regressor on a continuous target and scores the units by MAE or Pearson r.

Guarantees pinned here: the target is its own float column of the index
(never the integer label), carried through select, concat and the feature
cache, and refused when it is not finite or not constant within its declared
level; a regression fold records float targets and predictions, refuses
non-finite predictions, and stores the median training target as the
constant prediction; pooled MAE and Pearson r under subject weights equal the
plain numpy values on rows repeated by those weights, per_fold_mean is the
weighted mean of the (fold, test subject) cells, and the subject bootstrap
equals explicit resampling; chance is the constant predictor's MAE (0 for
pearson); the cell permutation null permutes whole float target groups and
subject_flip and epoch-level targets are refused; the shortcut checks read
the target's level, not the class label's; a dataset without a target, a
classifier, a scorer protocol, a unit the target level rules out and a
per-fold Pearson with one target value per fold are refused before any
recording is read; ridge and random_forest_regressor are sklearn's models
with the fold's seed, and a regression record round-trips, verifies, pairs
with another and builds a dashboard payload.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from eegbench.cache import FeatureCache
from eegbench.capabilities import Capabilities
from eegbench.compare_records import compare_records
from eegbench.dashboard import build_payload
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel, concat_indexes
from eegbench.errors import CapabilityError, ShortcutBlocked, SpecError
from eegbench.protocols.base import Fold
from eegbench.record import FoldMeta, FoldRecord, ResultRecord
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import plan, run
from eegbench.shortcuts import precheck, shortcut_report, time_trend_warnings
from eegbench.spec import resolve_spec
from eegbench.statistics import permutation_null, subject_bootstrap
from eegbench.verify import verify_record


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _spec(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "regression"},
        "dataset": {
            "id": "synthetic", "n_subjects": 3, "n_sessions": 2, "n_trials": 6, "epochs_per_trial": 6,
            "n_channels": 3, "effect_size": 1.0, "seed": 0, "target": "label", **(dataset or {}),
        },
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "regression"},
        "model": {"id": "ridge"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(sections)
    return spec


# A synthetic dataset whose target sits at any level, for the checks that read the target level


class TargetedAdapter(SyntheticAdapter):
    """Synthetic recordings carrying a target named score at a chosen level."""

    id = "targeted"

    def __init__(self, target_level: str = "trial", vary_within: bool = False, **params: Any) -> None:
        super().__init__(**params)
        self.score_level = LabelLevel(target_level)
        self.vary_within = bool(vary_within)

    def capabilities(self, root: Path | None = None) -> Capabilities:
        return replace(super().capabilities(root), target_name="score", target_level=self.score_level)

    def _recording(self, subject: int, session: int) -> Any:
        epochs = super()._recording(subject, session)
        index = epochs.index
        level = self.score_level
        target = np.full(index.n_epochs, float(subject))
        if level in (LabelLevel.SESSION, LabelLevel.TRIAL, LabelLevel.EPOCH):
            target = target + 0.5 * session
        if level in (LabelLevel.TRIAL, LabelLevel.EPOCH):
            target = target + 0.25 * index.trial_id
        if level is LabelLevel.EPOCH or self.vary_within:
            target = target + 0.01 * index.onset_sec
        return replace(epochs, index=replace(index, target=target, target_name="score"))


@pytest.fixture()
def targeted() -> Registry:
    registry = REGISTRY.copy()
    synthetic = REGISTRY.get("dataset", "synthetic")
    registry.register(
        "dataset", "targeted", TargetedAdapter,
        defaults={**synthetic.defaults, "target_level": "trial", "vary_within": False},
        choices={**synthetic.choices, "target_level": ("subject", "session", "trial", "epoch")},
    )
    return registry


def _targeted(level: str, **sections: Any) -> dict[str, Any]:
    dataset = {"id": "targeted", "target_level": level, "target": "none"}
    spec = _spec(**sections)
    spec["dataset"] = {**spec["dataset"], **dataset}
    return spec


# The index column


def _index(n: int = 4, **fields: Any) -> EpochIndex:
    base: dict[str, Any] = {
        "subject_id": np.ones(n), "session_id": np.ones(n), "trial_id": np.arange(1, n + 1), "label": np.zeros(n),
        "onset_sec": np.zeros(n), "label_level": "trial", "fs": 100.0, "label_names": ("a",),
    }
    return EpochIndex(**{**base, **fields})


def test_an_index_has_no_target_unless_one_is_given_and_a_given_one_is_float64() -> None:
    assert _index().target is None and _index().target_name is None
    index = _index(target=[1, 2, 3, 4], target_name="score")
    assert index.target.dtype == np.float64 and index.target.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert index.label.dtype == np.int64, "the label stays an integer code; the target never goes through it"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        pytest.param({"target": [1.0, np.nan, 2.0, 3.0], "target_name": "score"}, "finite", id="nan"),
        pytest.param({"target": [1.0, np.inf, 2.0, 3.0], "target_name": "score"}, "finite", id="inf"),
        pytest.param({"target": [1.0, 2.0], "target_name": "score"}, "target", id="length"),
        pytest.param({"target": [1.0, 2.0, 3.0, 4.0]}, "target_name", id="no-name"),
        pytest.param({"target_name": "score"}, "target", id="name-without-values"),
    ],
)
def test_an_index_refuses_a_target_that_is_not_one_finite_value_per_epoch_with_a_name(
    fields: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _index(**fields)


def test_select_and_concat_carry_the_target_and_concat_refuses_recordings_that_disagree() -> None:
    first = _index(target=[1.0, 2.0, 3.0, 4.0], target_name="score")
    second = _index(subject_id=np.full(4, 2), target=[5.0, 6.0, 7.0, 8.0], target_name="score")
    assert first.select(np.array([3, 0])).target.tolist() == [4.0, 1.0]
    joined = concat_indexes([first, second])
    assert joined.target.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] and joined.target_name == "score"
    assert concat_indexes([_index(), _index()]).target is None
    with pytest.raises(ValueError, match="target"):
        concat_indexes([first, _index()])
    with pytest.raises(ValueError, match="target"):
        concat_indexes([first, replace(second, target_name="other")])


def test_the_feature_cache_keeps_the_target(tmp_path: Path) -> None:
    cache = FeatureCache(tmp_path)
    for index in (_index(target=[0.5, 1.5, 2.5, 3.5], target_name="score"), _index()):
        features = FeatureSet(index=index, x=np.arange(8.0).reshape(4, 2, 1), ch_names=("A", "B"), band_names=("x",))
        key = f"entry{int(index.target is not None)}"
        cache.save(key, features, {"montage": {}})
        loaded, _ = cache.load(key)
        assert loaded.index.target_name == index.target_name
        if index.target is None:
            assert loaded.index.target is None
        else:
            assert loaded.index.target.tolist() == index.target.tolist()


def test_capabilities_declare_a_target_with_its_level_or_neither() -> None:
    base = dict(dataset_id="d", n_subjects=1, sessions_per_subject={1: 1}, session_ids=(1,),
                label_level=LabelLevel.TRIAL, cross_day=False, ch_names=("A",), fs=100.0)
    declared = Capabilities(**base, target_name="score", target_level="session")
    assert declared.target_level is LabelLevel.SESSION
    assert declared.describe().endswith("at the trial level, target score at the session level")
    assert Capabilities(**base).describe().endswith("at the trial level")
    with pytest.raises(ValueError, match="target_level"):
        Capabilities(**base, target_name="score")
    with pytest.raises(ValueError, match="target_name"):
        Capabilities(**base, target_level=LabelLevel.TRIAL)


# Metric, weights, bootstrap, chance


def _record(fold_id: str, subject: int, y_true: list[float], y_pred: list[float], constant: float,
            seed: int = 0, sessions: list[int] | None = None) -> FoldRecord:
    n = len(y_true)
    return FoldRecord(
        fold_id=fold_id, train={"n": 0}, test={"n": n},
        rows={
            "subject_id": np.full(n, subject), "session_id": np.asarray(sessions or [1] * n),
            "trial_id": np.arange(1, n + 1), "onset_sec": np.zeros(n),
            "y_true": np.asarray(y_true, dtype=float), "y_pred": np.asarray(y_pred, dtype=float),
            "scored": np.ones(n, dtype=bool),
        },
        effective_params={}, fit_seconds=0.0, seed=seed, meta={"constant_prediction": constant}, kind="regression",
    )


RECORDS = [
    _record("s1", 1, [1.0, 2.0, 3.0, 4.0], [1.5, 1.8, 3.9, 3.0], 2.0),
    _record("s2", 2, [0.5, 2.5, 1.0], [1.0, 2.0, 2.0], 1.25),
    _record("s3", 3, [3.0, 1.0, 2.0, 5.0, 4.0], [2.5, 1.5, 2.5, 3.5, 4.5], 3.0),
]


def _task(metric: str = "mae", aggregation: str = "pooled", level: str = "trial") -> Any:
    task = REGISTRY.build("task", "regression", {"metric": metric, "aggregation": aggregation})
    task.adopt_record_context({"target_name": "score", "target_level": level})
    return task


def _numpy_metric(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    if metric == "mae":
        return float(np.mean(np.abs(y - p)))
    if np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def _explicit(metric: str, aggregation: str, weights: np.ndarray, predictions: str = "y_pred") -> float:
    """The metric on rows repeated by their subject's integer weight (pooled), or on repeated cells."""
    if aggregation == "pooled":
        ys, ps = [], []
        for record, weight in zip(RECORDS, weights):
            for _ in range(int(weight)):
                ys.append(record.rows["y_true"])
                ps.append(record.rows[predictions] if predictions == "y_pred" else
                          np.full(len(record.rows["y_true"]), record.meta["constant_prediction"]))
        return _numpy_metric(metric, np.concatenate(ys), np.concatenate(ps))
    cells = []
    for record, weight in zip(RECORDS, weights):
        value = _numpy_metric(metric, record.rows["y_true"], record.rows["y_pred"])
        cells += [value] * int(weight) if np.isfinite(value) else []
    return float(np.mean(cells))


@pytest.mark.parametrize("metric", ["mae", "pearson"])
@pytest.mark.parametrize("aggregation", ["pooled", "per_fold_mean"])
def test_the_metric_under_subject_weights_equals_numpy_on_rows_repeated_by_those_weights(
    metric: str, aggregation: str
) -> None:
    task = _task(metric, aggregation)
    table = task.unit_table(RECORDS)
    assert table.n_classes == 0 and table.y_true.dtype == np.float64 and table.y_pred.dtype == np.float64
    for weights in (np.array([1, 1, 1]), np.array([2, 0, 1]), np.array([0, 3, 1])):
        got = task.metric_under_weights(table, weights.astype(float))
        assert got == pytest.approx(_explicit(metric, aggregation, weights), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("metric", ["mae", "pearson"])
@pytest.mark.parametrize("aggregation", ["pooled", "per_fold_mean"])
def test_the_subject_bootstrap_equals_explicit_resampling_of_subjects(metric: str, aggregation: str) -> None:
    task = _task(metric, aggregation)
    table = task.unit_table(RECORDS)
    got = subject_bootstrap(table, task, n=40, seed=5, confidence=0.9)
    rng = np.random.default_rng(5)
    values = []
    for _ in range(40):
        weights = np.bincount(rng.integers(0, 3, size=3), minlength=3)
        values.append(_explicit(metric, aggregation, weights))
    finite = np.array([v for v in values if np.isfinite(v)])
    assert got["interval"] == pytest.approx(np.quantile(finite, [0.05, 0.95]).tolist(), rel=1e-12)
    assert got["undefined_draws"] == 40 - len(finite)


def test_chance_is_the_mae_of_each_folds_median_training_target_and_zero_for_pearson() -> None:
    for aggregation in ("pooled", "per_fold_mean"):
        task = _task("mae", aggregation)
        table = task.unit_table(RECORDS)
        if aggregation == "pooled":
            errors = np.concatenate([np.abs(r.rows["y_true"] - r.meta["constant_prediction"]) for r in RECORDS])
            expected = float(errors.mean())
        else:
            expected = float(np.mean([np.mean(np.abs(r.rows["y_true"] - r.meta["constant_prediction"]))
                                      for r in RECORDS]))
        assert task.chance_level(table) == pytest.approx(expected, rel=1e-12)
    assert _task("pearson").chance_level(_task("pearson").unit_table(RECORDS)) == 0.0


def test_mae_is_lower_is_better_and_pearson_higher_is_better() -> None:
    assert _task("mae").higher_is_better is False
    assert _task("pearson").higher_is_better is True


def test_units_average_their_epochs_predictions_without_a_vote() -> None:
    record = _record("s1", 1, [2.0, 2.0, 2.0, 7.0], [1.0, 2.0, 6.0, 5.0], 2.0)
    record.rows["trial_id"] = np.array([1, 1, 1, 2])
    record.rows["onset_sec"] = np.array([0.0, 1.0, 2.0, 0.0])
    trial = REGISTRY.build("task", "regression", {"scored_unit": "trial_mean"})
    units = trial.units(record)
    assert units["y_true"].tolist() == [2.0, 7.0] and units["y_pred"].tolist() == [3.0, 5.0]
    template = REGISTRY.build("task", "regression", {"scored_unit": {"kind": "template", "k": 2}})
    units = template.units(record)
    assert units["y_pred"].tolist() == [1.5], "a template takes complete runs of k epochs within a trial"
    with pytest.raises(SpecError, match="vote"):
        resolve_spec(_spec(task={"id": "regression", "scored_unit": {"kind": "trial_mean", "vote": "majority"}}))


def test_the_cell_permutation_null_permutes_whole_float_target_groups_within_cells() -> None:
    records = [
        _record("s1", 1, [1.0, 2.0, 3.0, 4.0], [1.2, 2.5, 2.5, 3.5], 2.0, sessions=[1, 1, 2, 2]),
        _record("s2", 2, [0.5, 2.5, 1.0, 3.0], [1.0, 2.0, 1.5, 2.0], 1.0, sessions=[1, 1, 1, 2]),
    ]
    task = _task("mae")
    table = task.unit_table(records)
    observed = task.metric_under_weights(table, np.ones(2))
    null = permutation_null(table, task, observed, n=25, seed=3, unit="cell")
    rng = np.random.default_rng(3)
    groups, first = np.unique(table.group, return_index=True)
    label, cell = table.y_true[first], table.cell[first]
    position = np.searchsorted(groups, table.group)
    draws = []
    for _ in range(25):
        permuted = label.copy()
        for c in np.unique(cell):
            members = np.flatnonzero(cell == c)
            permuted[members] = label[rng.permutation(members)]
        draws.append(float(np.mean(np.abs(permuted[position] - table.y_pred))))
    assert null["null_mean"] == pytest.approx(float(np.mean(draws)), rel=1e-12)
    extreme = sum(d <= observed + 1e-12 * max(1.0, observed) for d in draws)
    assert null["p_value"] == pytest.approx((1 + extreme) / 26)


def test_subject_flip_and_cell_on_an_epoch_or_session_level_target_are_refused() -> None:
    assert _task(level="trial").permutation_problems("cell") == []
    assert any("subject_flip" in p for p in _task(level="trial").permutation_problems("subject_flip"))
    assert any("epoch" in p for p in _task(level="epoch").permutation_problems("cell"))
    assert any("session" in p for p in _task(level="session").permutation_problems("cell"))


# Shortcut checks read the target level


def test_precheck_blocks_by_the_target_level_and_speaks_of_the_target() -> None:
    blocked = precheck(LabelLevel.SESSION, LabelLevel.SESSION, protocol_id="wscs",
                       test_group_level=LabelLevel.SESSION, class_labels=False)
    assert blocked.blocking and "target" in blocked.problems[0] and "single class" not in blocked.problems[0]
    assert not precheck(LabelLevel.TRIAL, LabelLevel.SESSION, test_group_level=LabelLevel.SESSION,
                        class_labels=False).blocking


def test_the_shortcut_report_checks_the_target_level_and_ignores_the_class_labels() -> None:
    index = _index(8, subject_id=np.repeat([1, 2], 4), session_id=np.tile([1, 1, 2, 2], 2),
                   trial_id=np.tile([1, 2, 1, 2], 2), label=np.zeros(8), label_level="subject",
                   target=np.tile([1.0, 2.0, 3.0, 4.0], 2), target_name="score")
    folds = [Fold("s1", train=np.arange(4, 8), test=np.arange(4)), Fold("s2", train=np.arange(4), test=np.arange(4, 8))]
    assert not shortcut_report(index, folds, class_labels=False, target_level=LabelLevel.TRIAL).blocking
    straddle = [Fold("x", train=np.array([0, 4]), test=np.array([1, 5]))]
    one_trial = _index(4, trial_id=np.ones(4), target=np.full(4, 2.0), target_name="score")
    report = shortcut_report(one_trial, [Fold("x", train=np.array([0, 1]), test=np.array([2, 3]))],
                             class_labels=False, target_level=LabelLevel.TRIAL)
    assert report.blocking and "target" in report.problems[0]
    assert shortcut_report(index, straddle, class_labels=False, target_level=LabelLevel.SUBJECT).blocking


def test_a_session_level_target_with_one_value_per_fold_is_warned_about_not_blocked() -> None:
    index = _index(4, subject_id=np.array([1, 1, 2, 2]), trial_id=np.array([1, 2, 1, 2]),
                   label=np.zeros(4), label_level="session", target=np.array([3.0, 3.0, 5.0, 5.0]),
                   target_name="score")
    folds = [Fold("s1", train=np.array([2, 3]), test=np.array([0, 1])),
             Fold("s2", train=np.array([0, 1]), test=np.array([2, 3]))]
    classified = shortcut_report(index, folds)
    assert classified.blocking, "the class-label check blocks a session-level label tested on one class"
    regressed = shortcut_report(index, folds, class_labels=False, target_level=LabelLevel.SESSION)
    assert not regressed.blocking
    assert any("one target value" in warning for warning in regressed.warnings)


def _two_sessions(target: np.ndarray, per_session: int = 12) -> EpochIndex:
    """One subject, two sessions of per_session epochs one second apart, each epoch its own trial."""
    n = 2 * per_session
    return _index(
        n, session_id=np.repeat([1, 2], per_session), trial_id=np.tile(np.arange(1, per_session + 1), 2),
        onset_sec=np.zeros(n), session_onset_sec=np.tile(np.arange(float(per_session)), 2),
        target=target, target_name="score",
    )


def test_a_target_that_follows_session_time_is_warned_about() -> None:
    onsets = np.tile(np.arange(12.0), 2)
    index = _two_sessions(onsets * 0.1 + 0.3)
    (warning,) = time_trend_warnings(index, use_target=True)
    assert "target follows session time" in warning and "tends to rise later" in warning
    shuffled = replace(index, target=np.array([0.5, 0.1, 0.9, 0.2, 0.4, 0.7, 0.3, 0.8, 0.6, 0.35, 0.15, 0.45] * 2))
    assert not time_trend_warnings(shuffled, use_target=True)


def test_a_target_that_trends_in_opposite_directions_in_two_recordings_is_said_to_differ() -> None:
    onsets = np.arange(12.0)
    (warning,) = time_trend_warnings(_two_sessions(np.concatenate([onsets, -onsets])), use_target=True)
    assert "the direction differs across recordings" in warning
    assert "tends to rise" not in warning and "tends to fall" not in warning


def test_a_target_trend_leaves_out_recordings_shorter_than_ten_rows() -> None:
    onsets = np.tile(np.arange(9.0), 2)
    assert time_trend_warnings(_two_sessions(onsets * 0.1 + 0.3, per_session=9), use_target=True) == []


# Plan refusals before loading


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"dataset": {"target": "none"}}, "target", id="dataset-declares-no-target"),
        pytest.param({"model": {"id": "random_forest", "n_estimators": 3}}, "regressor", id="classifier"),
        pytest.param({"task": {"id": "regression", "scored_unit": "session_mean"}}, "session_mean",
                     id="session-mean-on-a-trial-level-target"),
        pytest.param({"statistics": {"label_permutation_null": {"n": 5, "seed": 0, "unit": "subject_flip"}}},
                     "subject_flip", id="subject-flip-null"),
        pytest.param({"controls": {"random_labels": {"enabled": True}}, "seeds": {"model": [0], "control": [1]}},
                     "random_labels", id="random-labels-arm"),
    ],
)
def test_what_regression_cannot_run_on_is_refused_before_loading(
    no_loading: None, overrides: dict[str, Any], message: str
) -> None:
    spec = _spec()
    for name, value in overrides.items():
        spec[name] = {**spec[name], **value} if name == "dataset" else value
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match=message):
        plan(resolved)


def test_a_regressor_is_refused_by_classification_and_a_scorer_protocol_by_regression(no_loading: None) -> None:
    with pytest.raises(CapabilityError, match="regressor"):
        plan(resolve_spec(_spec(task={"id": "classification"})))
    spec = _spec(protocol={"id": "verification_gallery", "gallery_subjects": [1, 2], "training_subjects": [3]})
    with pytest.raises(CapabilityError, match="predictor"):
        plan(resolve_spec(spec))


def test_units_the_target_level_rules_out_are_refused_before_loading(
    targeted: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TargetedAdapter, "_recording", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    spec = _targeted("epoch", task={"id": "regression", "scored_unit": "trial_mean"})
    with pytest.raises(CapabilityError, match="trial_mean"):
        plan(resolve_spec(spec, registry=targeted), registry=targeted)
    spec = _targeted("epoch", task={"id": "regression", "scored_unit": {"kind": "template", "k": 2}})
    with pytest.raises(CapabilityError, match="template"):
        plan(resolve_spec(spec, registry=targeted), registry=targeted)


def test_per_fold_pearson_with_one_target_value_per_fold_is_refused_before_loading(
    targeted: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TargetedAdapter, "_recording", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    per_fold = {"id": "regression", "metric": "pearson", "aggregation": "per_fold_mean"}
    spec = _targeted("session", task=per_fold, protocol={"id": "cross_subject_cross_day"})
    with pytest.raises(CapabilityError, match="one target value"):
        plan(resolve_spec(spec, registry=targeted), registry=targeted)
    spec = _targeted("session", dataset=None, task=per_fold, protocol={"id": "cross_subject"})
    spec["dataset"]["n_sessions"] = 1
    with pytest.raises(CapabilityError, match="one target value"):
        plan(resolve_spec(spec, registry=targeted), registry=targeted)
    two_sessions = _targeted("session", task=per_fold, protocol={"id": "cross_subject"})
    plan(resolve_spec(two_sessions, registry=targeted), registry=targeted)


def test_precheck_reads_the_target_level_not_the_class_label_level(targeted: Registry) -> None:
    session_target = _targeted("session")
    with pytest.raises(ShortcutBlocked, match="target"):
        plan(resolve_spec(session_target, registry=targeted), registry=targeted)
    session_label = _targeted("trial")
    session_label["dataset"]["label_level"] = "session"
    plan(resolve_spec(session_label, registry=targeted), registry=targeted)
    with pytest.raises(ShortcutBlocked):
        classification = {**session_label, "task": {"id": "classification"},
                          "model": {"id": "random_forest", "n_estimators": 3}}
        plan(resolve_spec(classification, registry=targeted), registry=targeted)


def test_a_session_level_target_runs_on_cross_subject_where_classification_is_blocked(targeted: Registry) -> None:
    spec = _targeted("session", protocol={"id": "cross_subject"})
    spec["dataset"].update(label_level="session", n_classes=2, n_sessions=1)
    record = run(resolve_spec(spec, registry=targeted), registry=targeted)
    assert record.summary["value"] is not None
    assert any("one target value" in warning for warning in record.warnings)
    classification = {**spec, "task": {"id": "classification"}, "model": {"id": "random_forest", "n_estimators": 3}}
    with pytest.raises(ShortcutBlocked):
        run(resolve_spec(classification, registry=targeted), registry=targeted)


def test_a_fold_step_fitted_on_the_labels_is_warned_to_receive_the_class_labels_not_the_target(
    no_loading: None,
) -> None:
    label_step = plan(resolve_spec(_spec(preprocessing=[{"id": "leace", "concept": "label"}])))
    (warning,) = [warning for warning in label_step.warnings if "fit_needs labels" in warning]
    assert "fold step 'leace'" in warning and "class labels" in warning and "regression target 'label'" in warning
    group_step = plan(resolve_spec(_spec(
        protocol={"id": "cross_subject"}, preprocessing=[{"id": "leace", "concept": "subject_id"}],
    )))
    assert not any("fit_needs labels" in warning for warning in group_step.warnings)
    classified = _spec(task={"id": "classification"}, model={"id": "random_forest", "n_estimators": 3},
                       preprocessing=[{"id": "leace", "concept": "label"}])
    assert not any("fit_needs labels" in warning for warning in plan(resolve_spec(classified)).warnings)


def test_a_target_that_varies_within_its_declared_level_is_refused_when_loaded(targeted: Registry) -> None:
    spec = _targeted("trial")
    spec["dataset"]["vary_within"] = True
    with pytest.raises(CapabilityError, match="constant"):
        run(resolve_spec(spec, registry=targeted), registry=targeted)


# Running


def test_a_regression_run_records_float_targets_predictions_and_the_median_training_target() -> None:
    spec = resolve_spec(_spec(protocol={"id": "within_subject_cross_session", "exclude_trials": [2]}))
    record = run(spec)
    index = SyntheticAdapter(**{k: v for k, v in spec.section("dataset").items() if k != "id"}).load().index
    assert index.target_name == "label" and np.array_equal(index.target, index.label.astype(float))
    assert record.derived["target_name"] == "label" and record.derived["target_level"] == "trial"
    assert record.derived["task_family"] == "predictor"
    for fold in record.folds:
        assert fold.kind == "regression"
        assert fold.rows["y_true"].dtype == np.float64 and fold.rows["y_pred"].dtype == np.float64
        subject = fold.test["subjects"][0]
        train = (index.subject_id == subject) & np.isin(index.session_id, fold.train["sessions"])
        train &= index.trial_id != 2
        assert fold.meta["constant_prediction"] == float(np.median(index.target[train]))
    assert record.summary["metric"] == "mae" and np.isfinite(record.summary["value"])
    assert "confusion_per_run" not in record.summary


def test_ridge_folds_equal_sklearn_ridge_on_the_same_design(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    from eegbench.estimators import ridge as ridge_module

    original = ridge_module.RidgeEstimator.fit

    def spy(self: Any, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> Any:
        fitted = original(self, x, y, meta, seed)
        seen.append((x.copy(), y.copy(), fitted.model.coef_.copy()))
        return fitted

    monkeypatch.setattr(ridge_module.RidgeEstimator, "fit", spy)
    run(resolve_spec(_spec(model={"id": "ridge", "alpha": 3.0})))
    assert seen
    for x, y, coef in seen:
        assert np.array_equal(coef, Ridge(alpha=3.0).fit(x, y).coef_)


def test_the_forest_regressor_is_sklearns_forest_with_the_fold_seed() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 5)), rng.normal(size=40)
    meta = FoldMeta(fold_id="f", train_rows=np.arange(40), test_rows=np.arange(0), n_jobs=1)
    estimator = REGISTRY.build("estimator", "random_forest_regressor", {"n_estimators": 7})
    fitted = estimator.fit(x, y, meta, seed=11)
    reference = RandomForestRegressor(n_estimators=7, random_state=11, n_jobs=1).fit(x, y)
    assert np.array_equal(fitted.predict(x), reference.predict(x))
    assert fitted.decision_scores(x) is None and fitted.classes is None
    params = fitted.effective_params()
    assert params["id"] == "random_forest_regressor" and params["random_state"] == 11
    assert (estimator.family, estimator.is_stochastic, estimator.provides_scores) == ("regressor", True, False)
    ridge = REGISTRY.build("estimator", "ridge", {})
    assert (ridge.family, ridge.is_stochastic) == ("regressor", False)


def test_the_regressors_resolve_from_defaults_read_from_sklearn() -> None:
    forest = REGISTRY.resolve_params("estimator", "random_forest_regressor", {})
    expected = {k: v for k, v in RandomForestRegressor().get_params().items()
                if k not in ("random_state", "n_jobs", "verbose", "warm_start")}
    assert forest == {**expected, "n_estimators": 200}
    assert REGISTRY.resolve_params("estimator", "ridge", {}) == {"alpha": Ridge().alpha, "fit_intercept": True}
    with pytest.raises(SpecError):
        REGISTRY.validate("estimator", "ridge", {"alpha": -1.0, "fit_intercept": True})
    with pytest.raises(SpecError, match="max_features"):
        REGISTRY.validate("estimator", "random_forest_regressor", {**forest, "max_features": "half"})


def test_a_prediction_that_is_not_finite_is_refused_in_the_fold() -> None:
    registry = REGISTRY.copy()

    class NanFitted:
        classes = None

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), np.nan)

        def decision_scores(self, x: np.ndarray) -> None:
            return None

        def effective_params(self) -> dict[str, Any]:
            return {"id": "nan_regressor"}

    class NanRegressor:
        """Predicts NaN for every row."""

        id = "nan_regressor"
        family = "regressor"
        provides_scores = False
        is_stochastic = False
        needs_inner_split = False
        input_kind = "design"

        def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> NanFitted:
            return NanFitted()

    registry.register("estimator", "nan_regressor", NanRegressor)
    spec = resolve_spec(_spec(model={"id": "nan_regressor"}), registry=registry)
    with pytest.raises(CapabilityError, match="finite"):
        run(spec, registry=registry)


def test_statistics_run_on_a_regression_record_with_the_cell_null_and_chance_materiality() -> None:
    statistics = {
        "subject_bootstrap": {"n": 30, "seed": 1},
        "label_permutation_null": {"n": 10, "seed": 2, "unit": "cell"},
        "materiality": {"minimum_effect": 0.0, "reference": "chance"},
    }
    record = run(resolve_spec(_spec(statistics=statistics)))
    out = record.statistics
    assert len(out["subject_bootstrap"]["interval"]) == 2
    assert 0 < out["label_permutation_null"]["p_value"] <= 1
    task = _task("mae")
    task.adopt_record_context(record.derived)
    chance = task.chance_level(task.unit_table(record.folds))
    assert out["materiality"]["reference_value"] == pytest.approx(chance)
    assert out["materiality"]["effect"] == pytest.approx(chance - out["observed"])


def test_a_regression_record_round_trips_verifies_pairs_and_builds_a_dashboard_payload(tmp_path: Path) -> None:
    first = run(resolve_spec(_spec(model={"id": "ridge", "alpha": 1.0})))
    second = run(resolve_spec(_spec(model={"id": "random_forest_regressor", "n_estimators": 5},
                                    seeds={"model": [0]})))
    path = first.save(tmp_path / "first.json")
    loaded = ResultRecord.load(path)
    for before, after in zip(first.folds, loaded.folds):
        assert after.kind == "regression" and np.array_equal(before.rows["y_pred"], after.rows["y_pred"])
    task = _task("mae")
    task.adopt_record_context(loaded.derived)
    assert task.summarise(loaded.folds)["value"] == first.summary["value"]
    report = verify_record(loaded)
    assert report.reproduced, report.explain()

    comparison = compare_records([first, second], ["ridge", "forest"], paired_n=50)
    pair = comparison.pairs[0]
    assert pair.comparable and pair.paired is not None, pair.paired_reason
    payload = build_payload([(path, loaded)], sources=["records"], paired_n=10)["records"][0]
    assert payload["task"]["id"] == "regression" and payload["task"]["higher_is_better"] is False
    assert payload["task"]["chance"] is not None and payload["folds"][0]["kind"] == "regression"


def test_two_regression_records_under_the_same_seeds_give_a_paired_interval() -> None:
    first = run(resolve_spec(_spec(model={"id": "ridge", "alpha": 1.0})))
    second = run(resolve_spec(_spec(model={"id": "ridge", "alpha": 50.0})))
    comparison = compare_records([first, second], ["a", "b"], paired_n=50)
    pair = comparison.pairs[0]
    assert pair.comparable and pair.paired is not None, pair.paired_reason
    assert pair.difference == pytest.approx(first.summary["value"] - second.summary["value"])


def test_the_regression_task_resolves_from_its_defaults() -> None:
    assert REGISTRY.resolve_params("task", "regression", {}) == {
        "metric": "mae", "aggregation": "pooled", "scored_unit": {"kind": "epoch"},
        "coverage": {"skip_after_boundary_sec": 0.0, "applies_to": ["train", "score"]},
    }
    task = REGISTRY.build("task", "regression", {})
    assert (task.id, task.family, task.uses_class_labels) == ("regression", "predictor", False)


def test_the_synthetic_target_option_defaults_to_none_with_that_legacy() -> None:
    component = REGISTRY.get("dataset", "synthetic")
    assert component.defaults["target"] == "none" and component.legacy["target"] == "none"
    capabilities = SyntheticAdapter(target="label", label_level="session").capabilities()
    assert (capabilities.target_name, capabilities.target_level) == ("label", LabelLevel.SESSION)
    assert SyntheticAdapter().capabilities().target_name is None


def test_a_fold_fitted_pool_carries_no_target() -> None:
    from eegbench.fitting import RepresentationFit
    from eegbench.stream import StreamLayout

    index = _index(4, subject_id=np.array([1, 1, 2, 2]), target=[1.0, 2.0, 3.0, 4.0], target_name="score")
    features = FeatureSet(index=index, x=np.zeros((4, 1, 1)), ch_names=("A",), band_names=("x",))
    fold = Fold("f", train=np.array([0, 1]), test=np.array([2, 3]))
    fit = RepresentationFit(fold, features, StreamLayout.natural(index))
    pool = fit.pool("training_recordings")
    assert pool.rows.tolist() == [0, 1]
    assert pool.features.index.target is None and pool.features.index.target_name is None
    assert not pool.features.index.label.any()
