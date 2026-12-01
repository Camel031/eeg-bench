"""Regression tests for the estimators, the gallery tasks, the controls and the cross-subject protocols.

Each test pins one guarantee that was once broken: a warning the
logistic fit re-issues still meets the warning filters the caller scoped by
module; the recording-id leak diagnostic under grouping trial refuses a
recording whose rows all fall in one held-out block of trial ids, before
loading when the dataset declares that recording's trials and again on the
real index; an identification k that every probe unit would satisfy, and a
subject with too few enrollment or probe epochs, stop the fold before the
scorer is fitted; a sampled verification record lists its whole gallery as
its test subjects; the gallery tasks' plan check counts the trials each
gallery recording declares; the random projection arm hands the replaced step
the inputs it declares in fit_needs, and fits a step that asks for nothing
once per training matrix rather than once per draw and model seed;
random_labels words its refusals for the control, not for the statistics
null; gradient_boosting runs its OpenMP threads within execution.n_jobs; and
the two cross-subject protocols draw the same inner split and ask the same of
the dataset.
"""
from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any, Callable

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.context import FoldContext, StepFitInputs, _fit_needs
from eegbench.controls.base import arm_seed_sequence
from eegbench.controls.random_projection import RandomProjection
from eegbench.controls.recording_id_leak import RecordingIdLeak
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import DesignMatrix, EpochIndex, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.estimators.cosine import CosineScorer
from eegbench.estimators.fold_steps import PcaStep
from eegbench.estimators.gradient_boosting import GradientBoostingEstimator
from eegbench.estimators.logistic import LogisticEstimator
from eegbench.protocols.base import Fold
from eegbench.protocols.cross_subject import CrossSubject
from eegbench.protocols.cross_subject_cross_day import CrossSubjectCrossDay
from eegbench.protocols.verification_gallery import VerificationGallery
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.tasks.identification import IdentificationTask
from eegbench.tasks.verification import VerificationTask


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _classes(n_rows: int = 90, n_features: int = 5, n_classes: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n_rows) % n_classes
    x = rng.normal(size=(n_rows, n_features)) + 0.8 * y[:, None] * np.linspace(1.0, 0.2, n_features)
    return x, y


def _meta(n_rows: int, n_jobs: int = 1) -> FoldMeta:
    return FoldMeta(fold_id="f", train_rows=np.arange(n_rows), test_rows=np.arange(0), n_jobs=n_jobs)


# logistic: re-issued warnings keep their module


def _convergence(shown: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in shown if issubclass(w.category, ConvergenceWarning)]


def test_a_module_scoped_ignore_filter_still_silences_the_warning_the_logistic_fit_reissues() -> None:
    x, y = _classes()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")
        fitted = LogisticEstimator(max_iter=1).fit(x, y, _meta(len(x)), seed=0)
    assert _convergence(shown) == []
    assert fitted.effective_params()["converged"] is False


def test_a_module_scoped_error_filter_still_raises_the_warning_the_logistic_fit_reissues() -> None:
    x, y = _classes()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning, module="sklearn")
        with pytest.raises(ConvergenceWarning):
            LogisticEstimator(max_iter=1).fit(x, y, _meta(len(x)), seed=0)


def test_the_reissued_warning_is_still_shown_once_from_sklearns_own_line_without_a_filter() -> None:
    x, y = _classes()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        LogisticEstimator(max_iter=1).fit(x, y, _meta(len(x)), seed=0)
    caught = _convergence(shown)
    assert len(caught) == 1
    assert "sklearn" in caught[0].filename


# recording_id_leak: a recording held out whole by one trial block


def _leak_index(trials_of: dict[tuple[int, int], tuple[int, ...]], per_trial: int = 6) -> EpochIndex:
    rows = [
        (subject, session, trial, k)
        for (subject, session), trials in trials_of.items()
        for trial in trials
        for k in range(per_trial)
    ]
    table = np.array(rows)
    return EpochIndex(
        subject_id=table[:, 0], session_id=table[:, 1], trial_id=table[:, 2],
        label=np.zeros(len(table), dtype=np.int64), onset_sec=table[:, 3].astype(float),
        label_level=LabelLevel.TRIAL, fs=200.0, label_names=("a",), hop_sec=1.0,
    )


@pytest.mark.parametrize(
    "lone",
    [pytest.param((1,), id="one-trial"), pytest.param((1, 2), id="two-trials-in-one-block")],
)
def test_a_recording_whose_rows_lie_in_one_trial_block_is_refused_on_the_real_index(lone: tuple[int, ...]) -> None:
    index = _leak_index({(1, 1): (1, 2, 3, 4, 5, 6), (2, 1): (1, 2, 3, 4, 5, 6), (3, 1): lone})
    problems = RecordingIdLeak(enabled=True, grouping="trial", cv=3, stride=1).check_index(index)
    assert len(problems) == 1 and "s03_e1" in problems[0]
    assert RecordingIdLeak(enabled=True, grouping="none", cv=3, stride=1).check_index(index) == []
    whole = _leak_index({key: (1, 2, 3, 4, 5, 6) for key in ((1, 1), (2, 1), (3, 1))})
    assert RecordingIdLeak(enabled=True, grouping="trial", cv=3, stride=1).check_index(whole) == []


def _leak_capabilities(**overrides: Any) -> Capabilities:
    fields: dict[str, Any] = {
        "dataset_id": "toy", "n_subjects": 3, "sessions_per_subject": {1: 1, 2: 1, 3: 1}, "session_ids": (1,),
        "label_level": LabelLevel.TRIAL, "cross_day": False, "ch_names": ("C1",), "fs": 200.0,
        "trial_ids": (1, 2, 3, 4, 5, 6), "min_epochs_per_trial": 6, "max_epochs_per_trial": 6,
        "recordings": ((1, 1), (2, 1), (3, 1)),
    }
    fields.update(overrides)
    return Capabilities(**fields)


def test_a_recording_that_declares_a_single_trial_is_refused_before_loading_under_grouping_trial() -> None:
    declared = _leak_capabilities(trial_ids_by_recording={(3, 1): (1,)})
    problems = RecordingIdLeak(enabled=True, grouping="trial", cv=3, stride=1).check_capabilities(declared)
    assert len(problems) == 1 and "subject 3 session 1" in problems[0] and "grouping none" in problems[0]
    assert RecordingIdLeak(enabled=True, grouping="none", cv=3, stride=1).check_capabilities(declared) == []
    assert RecordingIdLeak(enabled=True, grouping="trial", cv=3, stride=1).check_capabilities(
        replace(declared, trial_ids_by_recording={})
    ) == []


# The gallery tasks: what stops a fold stops it before the scorer is fitted


class _CountingScorer:
    """The cosine scorer, counting its fits."""

    id = "counting"
    family = "scorer"
    input_kind = "design"
    is_stochastic = False
    needs_inner_split = False

    def __init__(self) -> None:
        self.fits = 0

    def fit(self, x: np.ndarray, subject_ids: np.ndarray, meta: FoldMeta, seed: int) -> Any:
        self.fits += 1
        return CosineScorer().fit(x, subject_ids, meta, seed)


def _gallery_index(epochs: dict[tuple[int, int], int]) -> EpochIndex:
    rows = [(subject, session, 1, k) for (subject, session), n in epochs.items() for k in range(n)]
    table = np.array(rows)
    subjects = sorted({subject for subject, _ in epochs})
    return EpochIndex(
        subject_id=table[:, 0], session_id=table[:, 1], trial_id=table[:, 2], label=table[:, 0] - 1,
        onset_sec=table[:, 3].astype(float), label_level="subject", fs=100.0,
        label_names=tuple(f"s{s}" for s in subjects), hop_sec=1.0,
    )


def _gallery_context(index: EpochIndex, estimator: Any, pair_seed: int | None = None) -> FoldContext:
    x = np.random.default_rng(5).normal(size=(index.n_epochs, 2, 2))
    features = FeatureSet(index=index, x=x, ch_names=("C1", "C2"), band_names=("b1", "b2"))
    design = DesignMatrix(index=index, x=x.reshape(index.n_epochs, -1), column_names=("c0", "c1", "c2", "c3"))
    fold = Fold(fold_id="gallery", train=np.array([], dtype=np.int64), test=np.arange(index.n_epochs))
    return FoldContext(
        fold=fold, index=index, design=design, features=features, estimator=estimator, protocol=None,
        model_seed=0, pair_seed=pair_seed,
    )


def _both_sessions(subjects: range, n: int, **short: int) -> dict[tuple[int, int], int]:
    epochs = {(s, e): n for s in subjects for e in (1, 2)}
    for key, value in short.items():
        subject, session = (int(part) for part in key[1:].split("_"))
        epochs[(subject, session)] = value
    return epochs


def test_a_k_every_probe_unit_would_satisfy_stops_the_fold_before_the_scorer_is_fitted() -> None:
    scorer = _CountingScorer()
    context = _gallery_context(_gallery_index(_both_sessions(range(1, 4), 4)), scorer)
    with pytest.raises(CapabilityError, match="k=3 would count every probe unit as identified"):
        IdentificationTask(k=3).run_fold(context)
    assert scorer.fits == 0


GALLERY_TASKS: dict[str, Callable[..., Any]] = {
    "verification_all": lambda **k: VerificationTask(**k),
    "identification": lambda **k: IdentificationTask(**k),
}


@pytest.mark.parametrize("task_id", sorted(GALLERY_TASKS))
def test_too_few_enrolment_epochs_for_template_k_stop_the_fold_before_the_scorer_is_fitted(task_id: str) -> None:
    scorer = _CountingScorer()
    context = _gallery_context(_gallery_index(_both_sessions(range(1, 4), 6, s1_1=3)), scorer)
    with pytest.raises(CapabilityError, match="subject 1 has 3 enrollment epochs, template_k is 5"):
        GALLERY_TASKS[task_id](template_k=5).run_fold(context)
    assert scorer.fits == 0


@pytest.mark.parametrize("task_id", sorted(GALLERY_TASKS))
def test_too_few_probe_epochs_for_probe_k_stop_the_fold_before_the_scorer_is_fitted(task_id: str) -> None:
    scorer = _CountingScorer()
    context = _gallery_context(_gallery_index(_both_sessions(range(1, 4), 6, s2_2=2)), scorer)
    with pytest.raises(CapabilityError, match="subject 2 has 2 probe epochs, fewer than probe_k=4"):
        GALLERY_TASKS[task_id](probe_k=4).run_fold(context)
    assert scorer.fits == 0


def test_a_sampled_verification_record_lists_the_whole_gallery_as_its_test_subjects() -> None:
    index = _gallery_index(_both_sessions(range(1, 7), 4))
    task = VerificationTask(pairs="sampled", n_genuine_total=1, n_impostor_total=1)
    record = task.run_fold(_gallery_context(index, CosineScorer(), pair_seed=0))
    assert record.test["subjects"] == [1, 2, 3, 4, 5, 6]
    assert len(set(record.rows["subject_id"].tolist())) < 6


def _gallery_capabilities(**overrides: Any) -> Capabilities:
    fields: dict[str, Any] = {
        "dataset_id": "toy", "n_subjects": 4, "sessions_per_subject": {s: 2 for s in (1, 2, 3, 4)},
        "session_ids": (1, 2), "label_level": LabelLevel.SUBJECT, "cross_day": True, "ch_names": ("C1",),
        "fs": 100.0, "trial_ids": (1, 2, 3, 4, 5, 6), "min_epochs_per_trial": 2, "max_epochs_per_trial": 2,
        "recordings": tuple((s, e) for s in (1, 2, 3, 4) for e in (1, 2)),
    }
    fields.update(overrides)
    return Capabilities(**fields)


GALLERY = VerificationGallery(gallery_subjects=[1, 2, 3], training_subjects=[4])


@pytest.mark.parametrize(
    ("task", "name"),
    [
        pytest.param(VerificationTask(probe_k=10), "probe_k=10", id="verification-probe_k"),
        pytest.param(VerificationTask(enrol_session=2, probe_session=1, template_k=10), "template_k=10",
                     id="verification-template_k"),
        pytest.param(IdentificationTask(probe_k=10), "probe_k=10", id="identification-probe_k"),
    ],
)
def test_the_gallery_plan_check_counts_the_trials_each_gallery_recording_declares(task: Any, name: str) -> None:
    short = _gallery_capabilities(trial_ids_by_recording={(2, 2): (1,)})
    problems = task.check_capabilities(short, GALLERY, CosineScorer())
    assert len(problems) == 1 and name in problems[0] and "offers 2" in problems[0]
    assert "subject 2 session 2" in problems[0]
    assert task.check_capabilities(_gallery_capabilities(), GALLERY, CosineScorer()) == []


def test_a_short_session_of_a_training_only_subject_is_not_refused_by_the_gallery_plan_check() -> None:
    short = _gallery_capabilities(trial_ids_by_recording={(4, 2): (1,)})
    assert VerificationTask(probe_k=10).check_capabilities(short, GALLERY, CosineScorer()) == []


# random_projection: the replaced step's fit_needs, and one fit per training matrix


class _Projection:
    def __init__(self, mean: np.ndarray, basis: np.ndarray) -> None:
        self.mean = mean
        self.basis = basis

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) @ self.basis

    def effective_params(self) -> dict[str, Any]:
        return {"id": "label_reducer", "rank": int(self.basis.shape[1])}


class LabelReducer:
    """A supervised fold step that sets the rank: the span of the training class means, one below the classes."""

    id = "label_reducer"
    sets_rank = True
    fit_needs = ("labels",)

    def __init__(self) -> None:
        self.seen: list[StepFitInputs] = []

    def fit(self, x: np.ndarray, inputs: StepFitInputs) -> _Projection:
        self.seen.append(inputs)
        labels = np.asarray(inputs.labels)
        mean = x.mean(axis=0)
        means = np.array([x[labels == c].mean(axis=0) - mean for c in np.unique(labels)])
        basis = np.linalg.qr(means.T)[0][:, : len(means) - 1]
        return _Projection(mean, basis)


def test_the_random_projection_arm_hands_the_replaced_step_the_inputs_it_declares() -> None:
    inner = LabelReducer()
    control = RandomProjection(enabled=True)
    x, y = _classes(n_classes=3)
    inputs = StepFitInputs(labels=y)
    ranks = []
    for draw in (1, 2):
        step = control.fold_step(inner, arm_seed_sequence(draw, "random_projection", 0))
        assert _fit_needs(step) == ("labels",)
        ranks.append(step.fit(x, inputs).rank)
    assert ranks == [2, 2]
    assert len(inner.seen) == 2 and all(seen is inputs for seen in inner.seen)


def test_a_random_projection_arm_runs_on_a_replaced_step_that_asks_for_labels(local_registry: Registry) -> None:
    local_registry.register("fold_step", "label_reducer", LabelReducer, causal=True, fold_safe=False)
    spec = synthetic_spec(
        preprocessing=[{"id": "label_reducer"}], controls={"random_projection": {"enabled": True}},
        seeds={"model": [42], "control": [5]},
    )
    record = run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    block = record.controls["random_projection"]
    assert block["replaces"] == "label_reducer"
    assert {rank for ranks in block["ranks"].values() for rank in ranks.values()} == {2}


class _CountingPca(PcaStep):
    """The pca fold step, counting its fits."""

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.fits = 0

    def fit(self, x: np.ndarray) -> Any:
        self.fits += 1
        return super().fit(x)


def test_the_random_projection_arm_fits_the_replaced_step_once_per_training_matrix() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 9)) @ rng.normal(size=(9, 9))
    inner = _CountingPca(n_components=0.9)
    control = RandomProjection(enabled=True)
    steps = [control.fold_step(inner, arm_seed_sequence(draw, "random_projection", 0)) for draw in (1, 2, 3)]
    fitted = [step.fit(x) for step in steps for _ in range(2)]
    assert inner.fits == 1
    expected = int(PcaStep(n_components=0.9).fit(x).model.n_components_)
    assert {f.rank for f in fitted} == {expected}
    assert not np.allclose(fitted[0].basis, fitted[2].basis)
    shifted = x[:30]
    assert steps[0].fit(shifted).rank == int(PcaStep(n_components=0.9).fit(shifted).model.n_components_)
    assert inner.fits == 2


# random_labels: refusals advise on the control


def _labels_spec(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(seeds={"model": [42], "control": [1, 2, 3, 4, 5, 6, 7]}, **sections)


def _refusal(spec: dict[str, Any]) -> str:
    with pytest.raises(CapabilityError) as caught:
        plan(resolve_spec(spec))
    return str(caught.value)


@pytest.mark.parametrize(
    ("dataset", "protocol", "flip_available"),
    [
        pytest.param({"label_level": "epoch"}, {"id": "within_subject_cross_session"}, False, id="epoch-sessions"),
        pytest.param({"label_level": "epoch", "n_classes": 2}, {"id": "cross_subject"}, True, id="epoch-subjects"),
        pytest.param({"label_level": "session", "n_classes": 2}, {"id": "within_subject_cross_session"}, False,
                     id="session-sessions"),
        pytest.param({"label_level": "session", "n_classes": 2}, {"id": "cross_subject"}, True, id="session-subjects"),
        pytest.param({"label_level": "session"}, {"id": "cross_subject"}, False, id="session-three-classes"),
    ],
)
def test_random_labels_refusals_advise_on_the_control_not_on_the_statistics_null(
    dataset: dict[str, Any], protocol: dict[str, Any], flip_available: bool, no_loading: None
) -> None:
    message = _refusal(_labels_spec(
        dataset=dataset, protocol=protocol, controls={"random_labels": {"enabled": True, "unit": "cell"}},
    ))
    assert "random_labels unit 'cell'" in message
    assert "label_permutation_null" not in message and "declare no null" not in message
    assert "disable random_labels" in message
    assert ("use unit subject_flip" in message) is flip_available


def test_the_statistics_null_keeps_its_own_advice() -> None:
    task = REGISTRY.build("task", "classification", {})
    epoch = task.permutation_problems("cell", LabelLevel.EPOCH)
    session = task.permutation_problems("cell", LabelLevel.SESSION)
    assert len(epoch) == 1 and epoch[0].startswith("label_permutation_null unit 'cell'")
    assert epoch[0].endswith("so use subject_flip on a binary label space or declare no null")
    assert len(session) == 1 and session[0].endswith("cannot move a label inherited at the session or subject level; "
                                                     "use subject_flip")


# gradient_boosting: OpenMP threads within execution.n_jobs


def _openmp_threads() -> list[int]:
    return [int(info["num_threads"]) for info in threadpool_info() if info["user_api"] == "openmp"]


def _openmp_threads_under(limit: int) -> list[int]:
    """What each OpenMP pool reports under a limit; a stub runtime (torch's libiompstubs) reports 1 whatever it is."""
    with threadpool_limits(limits=limit, user_api="openmp"):
        return _openmp_threads()


def _spy(seen: dict[str, list[list[int]]], name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    def spied(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.setdefault(name, []).append(_openmp_threads())
        return method(self, *args, **kwargs)

    return spied


@pytest.mark.parametrize("n_jobs", [1, 2, -1])
def test_gradient_boosting_fits_and_predicts_within_n_jobs_openmp_threads(
    n_jobs: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, list[list[int]]] = {}
    for name in ("fit", "predict", "predict_proba"):
        original = getattr(HistGradientBoostingClassifier, name)
        monkeypatch.setattr(HistGradientBoostingClassifier, name, _spy(seen, name, original))
    before = _openmp_threads()
    x, y = _classes()
    fitted = GradientBoostingEstimator(max_iter=3).fit(x, y, _meta(len(x), n_jobs=n_jobs), seed=0)
    fitted.predict(x)
    fitted.decision_scores(x)
    assert set(seen) == {"fit", "predict", "predict_proba"}
    expected = before if n_jobs == -1 else _openmp_threads_under(n_jobs)
    assert n_jobs == -1 or all(threads <= n_jobs for threads in expected)
    assert all(threads == expected for calls in seen.values() for threads in calls)
    assert _openmp_threads() == before


# cross_subject and cross_subject_cross_day: one inner split rule


def _two_session_index(n_subjects: int) -> EpochIndex:
    rows = [(s, e, t, k) for s in range(1, n_subjects + 1) for e in (1, 2) for t in (1, 2) for k in range(3)]
    table = np.array(rows)
    return EpochIndex(
        subject_id=table[:, 0], session_id=table[:, 1], trial_id=table[:, 2], label=(table[:, 2] - 1),
        onset_sec=table[:, 3].astype(float), label_level=LabelLevel.TRIAL, fs=200.0, label_names=("a", "b"),
        hop_sec=1.0,
    )


def _inner(protocol: Any, index: EpochIndex, seed: int) -> Any:
    try:
        fit_rows, validation_rows = protocol.inner_split(index, np.arange(index.n_epochs), seed)
    except ValueError as error:
        return str(error)
    return fit_rows.tolist(), validation_rows.tolist()


@pytest.mark.parametrize("held", [1, 2])
@pytest.mark.parametrize("n_subjects", [2, 3, 4, 6])
@pytest.mark.parametrize("subjects", [None, [1, 2, 3]])
def test_the_two_cross_subject_protocols_draw_the_same_inner_split_and_ask_the_same_of_the_dataset(
    held: int, n_subjects: int, subjects: list[int] | None
) -> None:
    index = _two_session_index(n_subjects)
    one = CrossSubject(subjects=subjects, inner_validation_subjects=held)
    other = CrossSubjectCrossDay(subjects=subjects, inner_validation_subjects=held)
    for seed in (0, 4, 42, 2**31):
        assert _inner(one, index, seed) == _inner(other, index, seed)
    capabilities = _gallery_capabilities(
        n_subjects=n_subjects, sessions_per_subject={s: 2 for s in range(1, n_subjects + 1)},
        recordings=tuple((s, e) for s in range(1, n_subjects + 1) for e in (1, 2)),
    )
    assert one.inner_split_problems(capabilities) == other.inner_split_problems(capabilities)
