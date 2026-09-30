"""Section three of the gap audit: the slots that were declared but could not be used.

Each slot is proven by using it: an estimator that eats waveforms, one that
eats unflattened features, fold-scoped preprocessing, scored units above the
epoch, a verification task with a scorer, and the protocols whose grouping
levels the shortcut rules reason about.
"""
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError, ShortcutBlocked, SpecError
from eegbench.protocols.base import Fold
from eegbench.record import FoldMeta
from eegbench.protocols.cross_subject import CrossSubject
from eegbench.protocols.within_session import WithinSession
from eegbench.registry import Registry
from eegbench.runner import plan, run
from eegbench.shortcuts import check_inner_split, precheck, shortcut_report
from eegbench.spec import resolve_spec


class _Majority:
    def __init__(self, y: np.ndarray, with_scores: bool) -> None:
        values, counts = np.unique(y, return_counts=True)
        self.label = int(values[np.argmax(counts)])
        self.classes = values
        self.with_scores = with_scores

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.label)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        if not self.with_scores:
            return None
        scores = np.zeros((len(x), len(self.classes)))
        scores[:, list(self.classes).index(self.label)] = 1.0
        return scores

    def effective_params(self) -> dict[str, Any]:
        return {"id": "majority"}


def _probe(kind: str, seen: list, with_scores: bool = True) -> type:
    class Probe:
        id = f"probe_{kind}"
        family = "predictor"
        input_kind = kind
        is_stochastic = False
        needs_inner_split = False

        def __init__(self) -> None:
            pass

        def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> _Majority:
            seen.append({"shape": np.asarray(x).shape, "device": meta.device, "rows": meta.train_rows,
                         "x": np.asarray(x), "kind": meta.input_kind})
            return _Majority(y, with_scores)

    return Probe


WAVEFORM_CHAIN = {"smoother": {"id": "none"}, "baseline": {"id": "none"}, "assembly": {"id": "flatten"}}


def test_a_waveform_estimator_receives_the_epochs_themselves(local_registry: Registry) -> None:
    seen: list = []
    local_registry.register("estimator", "probe_waveform", _probe("waveform", seen))
    spec = synthetic_spec(
        model={"id": "probe_waveform"}, execution={"n_jobs": 1, "device": "cuda:0"}, **WAVEFORM_CHAIN
    )
    run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    first = seen[0]
    assert first["shape"][1:] == (4, 200)
    assert first["device"] == "cuda:0"
    epochs = SyntheticAdapter(**{k: v for k, v in spec["dataset"].items() if k != "id"}).load(None)
    assert np.array_equal(first["x"][0], epochs.x[first["rows"][0]])


@pytest.mark.parametrize(
    ("chain", "named"),
    [
        pytest.param({"baseline": {"id": "whole_session_z"}}, ["baseline 'whole_session_z'"], id="baseline"),
        pytest.param(
            {"smoother": {"id": "kalman_local_level"}, "baseline": {"id": "causal_running_mean"},
             "assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0, 5]}},
            ["smoother 'kalman_local_level'", "baseline 'causal_running_mean'", "assembly 'contrast_lag'"],
            id="stream-chain",
        ),
        pytest.param(
            {"contrasts": {"id": "band_contrasts", "band_contrasts": "adjacent_4"},
             "representation": {"order": ["features", "smoother", "contrasts", "baseline", "assembly"]}},
            ["contrasts 'band_contrasts'"],
            id="contrasts",
        ),
    ],
)
def test_a_waveform_estimator_with_a_chain_it_never_reads_is_refused_before_loading(
    local_registry: Registry, monkeypatch: pytest.MonkeyPatch, chain: dict[str, Any], named: list[str]
) -> None:
    # The chain would enter the fingerprint and derived.causal without changing what the estimator reads.
    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    local_registry.register("estimator", "probe_waveform", _probe("waveform", []))
    spec = synthetic_spec(model={"id": "probe_waveform"}, **{**WAVEFORM_CHAIN, **chain})
    with pytest.raises(CapabilityError, match="reads the montage-selected waveform") as refused:
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)
    message = str(refused.value)
    assert all(name in message for name in named)
    others = {"smoother", "baseline", "assembly", "contrasts"} - {name.split()[0] for name in named}
    assert not any(f"{section} '" in message for section in others)


def test_a_waveform_estimator_with_shipped_features_is_refused() -> None:
    from eegbench.runner import _waveform_chain_problems

    class Step:
        def __init__(self, step_id: str) -> None:
            self.id = step_id

    class Shipped:
        id = "precomputed"
        reads_waveform = False

    class Waveform:
        id = "probe_waveform"
        input_kind = "waveform"

    plain = {"contrasts": Step("none"), "smoother": Step("none"), "baseline": Step("none")}
    problems = _waveform_chain_problems(Shipped(), plain, Step("flatten"), Waveform(), {})
    assert len(problems) == 1 and "features 'precomputed' (shipped features)" in problems[0]
    assert _waveform_chain_problems(Step("de_stft"), plain, Step("flatten"), Waveform(), {}) == []
    design = type("Design", (), {"id": "logistic", "input_kind": "design"})()
    assert _waveform_chain_problems(Shipped(), {**plain, "baseline": Step("whole_session_z")}, Step("x"), design,
                                    {}) == []


def test_a_feature_estimator_receives_unflattened_features(local_registry: Registry) -> None:
    seen: list = []
    local_registry.register("estimator", "probe_features", _probe("features", seen))
    spec = synthetic_spec(model={"id": "probe_features"})
    run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert seen[0]["shape"][1:] == (4, 5)
    assert seen[0]["kind"] == "features"


def test_preprocessing_is_fitted_on_each_folds_training_rows_only(local_registry: Registry) -> None:
    fitted_sizes: list[int] = []

    class Counting:
        def __init__(self) -> None:
            pass

        def fit(self, x: np.ndarray) -> "Counting":
            fitted_sizes.append(len(x))
            return self

        def transform(self, x: np.ndarray) -> np.ndarray:
            return x

        def effective_params(self) -> dict[str, Any]:
            return {"id": "counting"}

    local_registry.register("fold_step", "counting", Counting, fold_safe=False)
    spec = synthetic_spec(preprocessing=[{"id": "counting"}, {"id": "standard_scaler"}])
    record = run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert fitted_sizes == [fold.train["n"] for fold in record.folds]
    assert [step["id"] for step in record.folds[0].effective_params["preprocessing"]] == ["counting", "standard_scaler"]


def test_preprocessing_with_a_non_design_estimator_is_refused(local_registry: Registry) -> None:
    local_registry.register("estimator", "probe_features_two", _probe("features", []))
    spec = synthetic_spec(model={"id": "probe_features_two"}, preprocessing=["standard_scaler"])
    with pytest.raises(CapabilityError, match="flat design matrix"):
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)


@pytest.mark.parametrize(("unit", "expected_units"), [({"kind": "template", "k": 3}, 90), ("trial_mean", 30), ("epoch", 300)])
def test_scored_units_above_the_epoch_are_computed_from_stored_predictions(unit: object, expected_units: int) -> None:
    spec = synthetic_spec(task={"id": "classification", "scored_unit": unit, "coverage": {"skip_after_boundary_sec": 2}})
    record = run(resolve_spec(spec))
    assert record.summary["n_scored"] == expected_units
    assert 0.0 <= record.summary["value"] <= 1.0


def test_a_session_average_of_a_trial_level_label_is_refused() -> None:
    spec = synthetic_spec(task={"id": "classification", "scored_unit": "session_mean"})
    with pytest.raises(CapabilityError, match="session"):
        plan(resolve_spec(spec))


def test_a_template_of_epoch_level_labels_is_refused() -> None:
    spec = synthetic_spec(dataset={"label_level": "epoch"}, task={"id": "classification", "scored_unit": {"kind": "template", "k": 2}})
    with pytest.raises(CapabilityError, match="label changes"):
        plan(resolve_spec(spec))


def test_a_template_longer_than_the_scored_trial_is_refused() -> None:
    spec = synthetic_spec(task={"id": "classification", "scored_unit": {"kind": "template", "k": 11},
                                "coverage": {"skip_after_boundary_sec": 2}})
    with pytest.raises(CapabilityError, match="template"):
        plan(resolve_spec(spec))


def test_probability_voting_without_probabilities_is_refused_and_majority_voting_works(local_registry: Registry) -> None:
    local_registry.register("estimator", "probe_noscores", _probe("design", [], with_scores=False))
    probability = synthetic_spec(model={"id": "probe_noscores"}, task={"id": "classification", "scored_unit": "trial_mean"})
    with pytest.raises(CapabilityError, match="majority"):
        plan(resolve_spec(probability, registry=local_registry), registry=local_registry)
    majority = synthetic_spec(model={"id": "probe_noscores"},
                              task={"id": "classification", "scored_unit": {"kind": "trial_mean", "vote": "majority"}})
    record = run(resolve_spec(majority, registry=local_registry), registry=local_registry)
    assert record.summary["value"] is not None


def _verification_spec(**overrides: Any) -> dict:
    spec = {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 8, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 8, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject", "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4, 5, 6], "training_subjects": [7, 8]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


def test_a_verification_task_enrols_scores_and_separates_subjects() -> None:
    record = run(resolve_spec(_verification_spec()))
    summary = record.summary
    assert summary["metric"] == "eer"
    assert summary["value"] < 0.25
    assert summary["n_genuine"] * 5 == summary["n_impostor"]
    assert record.folds[0].kind == "verification"


def test_verification_with_a_predictor_is_refused() -> None:
    with pytest.raises(CapabilityError, match="scorer"):
        plan(resolve_spec(_verification_spec(model={"id": "random_forest"})))


def test_classification_with_a_scorer_is_refused() -> None:
    with pytest.raises(CapabilityError, match="predictor"):
        plan(resolve_spec(synthetic_spec(model={"id": "cosine"})))


def test_a_learned_comparison_trained_on_gallery_subjects_is_blocked() -> None:
    index = SyntheticAdapter(n_subjects=3, n_sessions=2, n_trials=1, epochs_per_trial=2, label_level="subject").load(None).index
    rows = np.arange(index.n_epochs)
    trainer = (index.subject_id == 1) & (index.session_id == 1)
    gallery = ((index.subject_id == 1) & (index.session_id == 2)) | (index.subject_id == 2)
    fold = Fold(fold_id="gallery", train=rows[trainer], test=rows[gallery])
    report = shortcut_report(index, [fold], task_family="scorer")
    assert report.blocking
    disjoint = Fold(fold_id="gallery", train=rows[index.subject_id == 3], test=rows[index.subject_id != 3])
    assert not shortcut_report(index, [disjoint], task_family="scorer").blocking


def test_gallery_and_training_subjects_must_be_disjoint() -> None:
    with pytest.raises(SpecError, match="disjoint"):
        resolve_spec(_verification_spec(protocol={"id": "verification_gallery", "gallery_subjects": [1, 2], "training_subjects": [2]}))


def test_within_session_cuts_trials_but_not_sessions() -> None:
    assert not precheck(LabelLevel.TRIAL, WithinSession().grouping_level()).blocking
    assert precheck(LabelLevel.SESSION, WithinSession().grouping_level()).blocking


def test_within_session_runs_and_its_inner_split_holds_out_trials() -> None:
    record = run(resolve_spec(synthetic_spec(protocol={"id": "within_session", "test_trials": [5, 6]})))
    assert record.summary["n_folds"] == 6
    index = SyntheticAdapter(n_trials=6, epochs_per_trial=2).load(None).index
    train = np.flatnonzero((index.subject_id == 1) & (index.session_id == 1) & (index.trial_id <= 4))
    fit_rows, validation_rows = WithinSession(test_trials=[5, 6]).inner_split(index, train, seed=0)
    assert set(np.unique(index.trial_id[validation_rows]).tolist()) == {3, 4}
    assert not set(index.trial_id[fit_rows].tolist()) & {3, 4}


def test_cross_subject_holds_out_whole_subjects_and_allows_subject_level_labels() -> None:
    assert not precheck(LabelLevel.SUBJECT, CrossSubject().grouping_level()).blocking
    spec = synthetic_spec(dataset={"n_subjects": 5, "label_level": "subject"},
                          protocol={"id": "cross_subject", "train_stride": 2})
    record = run(resolve_spec(spec))
    assert record.summary["n_folds"] == 5
    for fold in record.folds:
        assert not set(fold.train["subjects"]) & set(fold.test["subjects"])


def test_cross_subject_inner_split_holds_out_whole_training_subjects() -> None:
    index = SyntheticAdapter(n_subjects=5, n_trials=2, epochs_per_trial=2).load(None).index
    train = np.flatnonzero(index.subject_id != 1)
    fit_rows, validation_rows = CrossSubject().inner_split(index, train, seed=4)
    assert not set(index.subject_id[fit_rows].tolist()) & set(index.subject_id[validation_rows].tolist())


def test_an_inner_split_that_reopens_the_shortcut_is_blocked() -> None:
    index = SyntheticAdapter(n_subjects=1, n_sessions=1, n_trials=2, epochs_per_trial=4).load(None).index
    rows = np.arange(index.n_epochs)
    problems = check_inner_split(index, "f1", rows[::2], rows[1::2])
    assert any("inner split" in problem for problem in problems)


def test_a_protocol_without_an_inner_split_is_refused_for_an_estimator_that_needs_one(local_registry: Registry) -> None:
    class NeedsInner:
        id = "scorer_needs_inner"
        family = "scorer"
        input_kind = "design"
        is_stochastic = False
        needs_inner_split = True

        def __init__(self) -> None:
            pass

    local_registry.register("estimator", "scorer_needs_inner", NeedsInner)
    spec = _verification_spec(model={"id": "scorer_needs_inner"})
    with pytest.raises(CapabilityError, match="inner split"):
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)


def test_a_declared_split_that_straddles_the_label_group_is_blocked_after_splitting() -> None:
    index = SyntheticAdapter(n_subjects=1, n_sessions=1, n_trials=2, epochs_per_trial=4).load(None).index
    rows = np.arange(index.n_epochs)
    fold = Fold(fold_id="bad", train=rows[::2], test=rows[1::2])
    report = shortcut_report(index, [fold])
    assert report.blocking
    assert "trial" in report.problems[0]


def test_trial_labels_without_replayed_stimuli_raise_no_positional_warning() -> None:
    index = SyntheticAdapter(n_subjects=2, n_sessions=2, n_trials=3, epochs_per_trial=2).load(None).index
    folds = list(__import__("eegbench.protocols.within_subject_cross_session", fromlist=["x"]).WithinSubjectCrossSession().split(index))
    report = shortcut_report(index, folds, repeated_stimuli=False)
    assert not any("stimuli" in warning for warning in report.warnings)


def test_a_synthetic_index_of_epoch_labels_varies_within_trials() -> None:
    index: EpochIndex = SyntheticAdapter(label_level="epoch", n_trials=2, epochs_per_trial=30).load(None).index
    first_trial = (index.subject_id == 1) & (index.session_id == 1) & (index.trial_id == 1)
    assert len(np.unique(index.label[first_trial])) > 1


def test_shortcut_blocked_is_raised_for_a_subject_label_on_a_within_subject_protocol() -> None:
    with pytest.raises(ShortcutBlocked, match="subject"):
        plan(resolve_spec(synthetic_spec(dataset={"label_level": "subject"})))


def test_a_whole_session_baseline_under_a_within_session_split_is_refused() -> None:
    spec = synthetic_spec(baseline={"id": "whole_session_z"}, protocol={"id": "within_session", "test_trials": [5, 6]})
    with pytest.raises(CapabilityError, match="whole recording"):
        plan(resolve_spec(spec))


def test_a_montage_the_dataset_cannot_supply_is_refused_before_loading() -> None:
    with pytest.raises(CapabilityError, match="FT9"):
        plan(resolve_spec(synthetic_spec(montage={"id": "glasses4"})))


def test_protocol_subjects_the_dataset_lacks_are_refused_by_name() -> None:
    spec = synthetic_spec(protocol={"id": "within_subject_cross_session", "subjects": [1, 42]})
    with pytest.raises(CapabilityError, match="42"):
        plan(resolve_spec(spec))


def test_seed_refuses_a_sampling_rate_it_cannot_deliver() -> None:
    spec = synthetic_spec()
    spec["dataset"] = {"id": "seed", "fs": 250}
    with pytest.raises(SpecError, match="200 Hz"):
        resolve_spec(spec)


def test_an_undeclared_representation_step_is_refused(local_registry: Registry) -> None:
    class Quiet:
        id = "quiet"

        def __init__(self) -> None:
            pass

        def apply(self, features: Any, layout: Any) -> Any:
            return features

    local_registry.register("baseline", "quiet", Quiet, causal=None, fold_safe=True)
    spec = synthetic_spec(baseline={"id": "quiet"})
    with pytest.raises(SpecError, match="do not declare causal"):
        resolve_spec(spec, registry=local_registry)
