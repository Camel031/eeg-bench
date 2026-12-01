"""Fold steps that ask for more than their rows, and the LEACE fold step.

A fold step that declares fit_needs must receive exactly the inputs it names
(labels, groups, columns, seed, test_subjects), each aligned with the training
rows it is fitted on, and nothing it did not name; a fold step that declares
nothing must still be called with its rows alone. The LEACE step must compute
the eraser of the reference attr_erasers.fit_eraser (n - 1 covariances, relative
singular value tolerance, no shrinkage, no trace constraint by default),
checked here against a transcription of that function; it must leave no
class-mean gap on the rows it was fitted on for every concept; and it must
refuse what it cannot fit instead of erasing nothing in silence. On the
plan's skeleton folds, whose inputs carry groups but no labels, it must name
the folds where the protocol holds a group concept constant, and pass a
concept that varies or cannot be known before loading; the plan check the
runner calls must collect those refusals and leave a strided protocol to the
fit. The trace constraint is kept for parity with fit_eraser, and because the
whitener and the trace use one covariance, erasing never raises the trace, so
the constraint leaves the eraser unchanged.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.context import FIT_NEEDS, FoldContext, StepFitInputs, planning_fold_problems, planning_step_inputs
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import DesignMatrix, EpochIndex, FeatureSet
from eegbench.errors import CapabilityError, SpecError
from eegbench.estimators.fold_steps import LEACE_CONCEPTS, LeaceStep, _trace_blend
from eegbench.protocols.base import Fold, planning_skeleton
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec


# A transcription of the earlier probe code's scripts/attr_erasers.py:110-208 (fit_eraser, onehot, shrink_cov), kept
# line for line so the step can be compared with it bit for bit.


def _onehot(y: np.ndarray, n_cls: int) -> np.ndarray:
    z = np.zeros((len(y), n_cls))
    z[np.arange(len(y)), y] = 1.0
    return z


def _shrink_cov(s: np.ndarray, a: float) -> np.ndarray:
    if a <= 0.0:
        return s
    p = s.shape[0]
    return (1.0 - a) * s + a * (float(np.trace(s)) / p) * np.eye(p)


def _fit_eraser(
    x: np.ndarray, y: np.ndarray, n_cls: int, *, whiten: bool = True, shrink: float = 0.0,
    svd_tol: float = 1e-8, svd_tol_rel: bool = True, constrain_cov_trace: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    mean_x = x.mean(0)
    xc = x - mean_x
    z = _onehot(y, n_cls)
    zc = z - z.mean(0)
    sigma_xz = xc.T @ zc / (n - 1)
    p = x.shape[1]
    eye = np.eye(p)
    if whiten:
        sigma_xx = _shrink_cov(xc.T @ xc / (n - 1), shrink)
        eigenvalues, vectors = np.linalg.eigh(sigma_xx)
        mask = eigenvalues > (eigenvalues[-1] * p * np.finfo(eigenvalues.dtype).eps)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        w = (vectors * np.where(mask, 1.0 / np.sqrt(np.where(mask, eigenvalues, 1.0)), 0.0)) @ vectors.T
        w_inv = (vectors * np.where(mask, np.sqrt(eigenvalues), 0.0)) @ vectors.T
    else:
        sigma_xx = xc.T @ xc / (n - 1)
        w = w_inv = eye
    u, s, _ = np.linalg.svd(w @ sigma_xz, full_matrices=False)
    tol = svd_tol * (float(s.max()) if svd_tol_rel else 1.0)
    keep = s > tol
    u = u * keep
    proj_left = w_inv @ u
    proj_right = u.T @ w
    if constrain_cov_trace and whiten:
        big_p = eye - proj_left @ proj_right
        old_trace = float(np.trace(sigma_xx))
        new_trace = float(np.trace(big_p @ sigma_xx @ big_p.T))
        if new_trace > old_trace:
            q = eye - u @ u.T
            x_ = new_trace
            y_ = 2.0 * float(np.trace(big_p @ sigma_xx @ q.T))
            z_ = float(np.trace(q @ sigma_xx @ q.T))
            w_ = old_trace
            discr = np.sqrt(4 * w_ * x_ - 4 * w_ * y_ + 4 * w_ * z_ - 4 * x_ * z_ + y_ ** 2)
            a1 = (-y_ / 2 + z_ - discr / 2) / (x_ - y_ + z_)
            a2 = (-y_ / 2 + z_ + discr / 2) / (x_ - y_ + z_)
            alpha = float(np.clip(a1 if a1 > 0 else a2, 0.0, 1.0))
            big_p = alpha * big_p + (1.0 - alpha) * q
            uu, ss, vh = np.linalg.svd(eye - big_p)
            proj_left = uu * np.sqrt(ss)
            proj_right = vh * np.sqrt(ss)[:, None]
    return proj_left, proj_right, mean_x


def _apply(x: np.ndarray, proj_left: np.ndarray, proj_right: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x - ((x - bias) @ proj_right.T) @ proj_left.T


def _concept_data(n: int = 72, p: int = 6, seed: int = 0) -> tuple[np.ndarray, StepFitInputs]:
    """Rows from 3 subjects x 2 sessions x 3 labels, each shifting the mean along its own direction."""
    rng = np.random.default_rng(seed)
    subject = np.repeat(np.array([1, 2, 3]), n // 3)
    session = np.tile(np.repeat(np.array([1, 2]), n // 6), 3)
    label = np.arange(n) % 3
    trial = np.arange(n) // 4
    directions = rng.normal(size=(3, p))
    x = (
        rng.normal(size=(n, p)) @ rng.normal(size=(p, p))
        + 1.5 * directions[0] * label[:, None]
        + 2.0 * directions[1] * subject[:, None]
        + 1.0 * directions[2] * session[:, None]
    )
    groups = {"subject_id": subject, "session_id": session, "trial_id": trial}
    return x, StepFitInputs(labels=label, groups=groups)


def _codes(inputs: StepFitInputs, concept: str) -> np.ndarray:
    if concept == "label":
        values = np.asarray(inputs.labels)[:, None]
    elif concept == "recording":
        values = np.stack([inputs.groups["subject_id"], inputs.groups["session_id"]], axis=1)
    else:
        values = np.asarray(inputs.groups[concept])[:, None]
    return np.unique(values, axis=0, return_inverse=True)[1].reshape(-1)


def _gap(x: np.ndarray, codes: np.ndarray) -> float:
    mu = x.mean(0)
    return max(float(np.linalg.norm(x[codes == c].mean(0) - mu)) for c in np.unique(codes))


# The fit_needs interface


class _Identity:
    def transform(self, x: np.ndarray) -> np.ndarray:
        return x

    def effective_params(self) -> dict[str, Any]:
        return {"id": "probe"}


class _AsksFor:
    """A fold step that records what it was fitted with."""

    id = "asks_for"

    def __init__(self, needs: tuple[str, ...]) -> None:
        self.fit_needs = needs
        self.seen: list[tuple[np.ndarray, StepFitInputs]] = []

    def fit(self, x: np.ndarray, inputs: StepFitInputs) -> _Identity:
        self.seen.append((np.array(x), inputs))
        return _Identity()


class _RowsOnly:
    """A fold step written before fit_needs existed: its fit takes the rows and nothing else."""

    id = "rows_only"

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def fit(self, x: np.ndarray) -> _Identity:
        self.seen.append(np.array(x))
        return _Identity()


class _Model:
    def effective_params(self) -> dict[str, Any]:
        return {"id": "stub"}


class _Estimator:
    id = "stub"

    def fit(self, x: np.ndarray, y: np.ndarray, meta: Any, seed: int) -> _Model:
        return _Model()


def _context(preprocessing: list[Any], model_seed: int = 7) -> tuple[FoldContext, np.ndarray, np.ndarray]:
    """Two subjects x two sessions x three trials x two epochs; column 0 of the design is the row number."""
    subject = np.repeat([1, 2], 12)
    session = np.tile(np.repeat([1, 2], 6), 2)
    trial = np.tile(np.repeat([1, 2, 3], 2), 4)
    index = EpochIndex(
        subject_id=subject, session_id=session, trial_id=trial, label=trial % 2,
        onset_sec=np.tile([0.0, 1.0], 12), label_level="trial", fs=1.0, label_names=("a", "b"),
    )
    x = np.stack([np.arange(24, dtype=float), np.random.default_rng(1).normal(size=24)], axis=1)
    design = DesignMatrix(index=index, x=x, column_names=("row", "noise"))
    features = FeatureSet(index=index, x=x[:, None, :], ch_names=("C1",), band_names=("row", "noise"))
    test = np.flatnonzero((subject == 2) & (session == 2))
    train = np.random.default_rng(2).permutation(np.setdiff1d(np.arange(24), test))
    fold = Fold(fold_id="f0", train=train, test=test)
    context = FoldContext(
        fold=fold, index=index, design=design, features=features, estimator=_Estimator(), protocol=None,
        model_seed=model_seed, preprocessing=preprocessing,
    )
    return context, train, test


def test_a_fold_step_that_declares_nothing_is_still_fitted_on_its_rows_alone() -> None:
    step = _RowsOnly()
    context, train, test = _context([step])
    context.fit(context.inputs(train), context.index.label[train], context.fold_meta(train, test))
    assert len(step.seen) == 1
    assert np.array_equal(step.seen[0], context.design.x[train])


def test_a_fold_step_receives_only_the_inputs_it_declares() -> None:
    step = _AsksFor(("labels",))
    context, train, test = _context([step])
    context.fit(context.inputs(train), context.index.label[train], context.fold_meta(train, test))
    (_, inputs), = step.seen
    assert inputs.labels is not None
    assert (inputs.groups, inputs.columns, inputs.seed, inputs.test_subjects) == (None, None, None, None)


def test_the_inputs_a_fold_step_asks_for_are_aligned_with_the_rows_it_is_fitted_on() -> None:
    first, second = _AsksFor(FIT_NEEDS), _AsksFor(FIT_NEEDS)
    context, train, test = _context([first, second], model_seed=13)
    context.fit(context.inputs(train), context.index.label[train], context.fold_meta(train, test))
    index = context.index
    for step in (first, second):
        (x, inputs), = step.seen
        rows = x[:, 0].astype(int)
        assert np.array_equal(rows, train)
        assert np.array_equal(inputs.labels, index.label[rows])
        assert set(inputs.groups) == {"subject_id", "session_id", "trial_id"}
        for name, column in inputs.groups.items():
            assert np.array_equal(column, getattr(index, name)[rows])
        assert inputs.seed == 13
        assert np.array_equal(inputs.test_subjects, [2])
    assert first.seen[0][1].columns == ("row", "noise")
    assert second.seen[0][1].columns is None


def test_the_labels_a_fold_step_receives_are_the_records_labels_not_the_task_target() -> None:
    step = _AsksFor(("labels",))
    context, train, test = _context([step])
    context.fit(context.inputs(train), context.index.subject_id[train], context.fold_meta(train, test))
    assert np.array_equal(step.seen[0][1].labels, context.index.label[train])


def test_an_unknown_fit_need_is_refused_before_any_step_is_fitted() -> None:
    fine, broken = _RowsOnly(), _AsksFor(("labels", "weather"))
    context, train, test = _context([fine, broken])
    with pytest.raises(CapabilityError, match="weather"):
        context.fit(context.inputs(train), context.index.label[train], context.fold_meta(train, test))
    assert fine.seen == [] and broken.seen == []


def test_a_fold_step_that_declares_an_empty_fit_needs_is_fitted_on_its_rows_alone() -> None:
    step = _RowsOnly()
    step.fit_needs = ()
    context, train, test = _context([step])
    context.fit(context.inputs(train), context.index.label[train], context.fold_meta(train, test))
    assert len(step.seen) == 1 and np.array_equal(step.seen[0], context.design.x[train])


def test_a_fit_needs_written_as_a_method_is_refused_with_a_reason() -> None:
    class AsAMethod(_RowsOnly):
        def fit_needs(self) -> tuple[str, ...]:
            return ("labels",)

    context, train, test = _context([AsAMethod()])
    with pytest.raises(CapabilityError, match="fit_needs.*list of names"):
        context.fit(context.inputs(train), context.index.label[train], context.fold_meta(train, test))


def test_rows_that_do_not_match_the_fold_meta_are_refused_when_a_step_asks_for_labels() -> None:
    step = _AsksFor(("labels",))
    context, train, test = _context([step])
    with pytest.raises(CapabilityError, match="aligned"):
        context.fit(context.inputs(train[:-1]), context.index.label[train[:-1]], context.fold_meta(train, test))


def test_a_fold_step_asking_for_inputs_sees_the_training_rows_of_a_real_run(local_registry: Registry) -> None:
    seen: list[tuple[int, StepFitInputs]] = []

    class Asking:
        fit_needs = FIT_NEEDS

        def fit(self, x: np.ndarray, inputs: StepFitInputs) -> _Identity:
            seen.append((len(x), inputs))
            return _Identity()

    local_registry.register("fold_step", "asking", Asking, causal=True, fold_safe=False)
    spec = synthetic_spec(preprocessing=[{"id": "asking"}], seeds={"model": [5]})
    record = run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert [n for n, _ in seen] == [fold.train["n"] for fold in record.folds]
    for n, inputs in seen:
        assert len(inputs.labels) == n and all(len(column) == n for column in inputs.groups.values())
        assert inputs.seed == 5 and len(inputs.test_subjects) == 1
        assert inputs.columns is not None and all(isinstance(name, str) for name in inputs.columns)


# LEACE


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"whiten": False},
        {"shrinkage": 0.3},
        {"svd_tol": 1e-8, "svd_tol_relative": False},
        {"constrain_cov_trace": True},
    ],
)
@pytest.mark.parametrize("concept", LEACE_CONCEPTS)
def test_leace_is_the_eraser_of_the_transcribed_fit_eraser(concept: str, options: dict[str, Any]) -> None:
    x, inputs = _concept_data()
    fitted = LeaceStep(concept=concept, **options).fit(x, inputs)
    codes = _codes(inputs, concept)
    reference = _fit_eraser(
        x, codes, int(codes.max()) + 1, whiten=options.get("whiten", True), shrink=options.get("shrinkage", 0.0),
        svd_tol=options.get("svd_tol", 1e-8), svd_tol_rel=options.get("svd_tol_relative", True),
        constrain_cov_trace=options.get("constrain_cov_trace", False),
    )
    unseen = np.random.default_rng(9).normal(size=(10, x.shape[1]))
    assert np.array_equal(fitted.transform(x), _apply(x, *reference))
    assert np.array_equal(fitted.transform(unseen), _apply(unseen, *reference))


def test_the_label_concept_is_fit_eraser_over_the_label_space_when_every_class_is_present() -> None:
    x, inputs = _concept_data()
    fitted = LeaceStep(concept="label").fit(x, inputs)
    assert np.array_equal(fitted.transform(x), _apply(x, *_fit_eraser(x, np.asarray(inputs.labels), 3)))


@pytest.mark.parametrize("whiten", [True, False])
@pytest.mark.parametrize("concept", LEACE_CONCEPTS)
def test_leace_leaves_no_class_mean_gap_on_the_rows_it_was_fitted_on(concept: str, whiten: bool) -> None:
    x, inputs = _concept_data()
    codes = _codes(inputs, concept)
    erased = LeaceStep(concept=concept, whiten=whiten).fit(x, inputs).transform(x)
    assert _gap(x, codes) > 1.0
    assert _gap(erased, codes) < 1e-9 * _gap(x, codes)


def test_the_recording_concept_is_the_subject_and_session_pair_not_the_session_number() -> None:
    x, inputs = _concept_data()
    recordings = _codes(inputs, "recording")
    by_session = LeaceStep(concept="session_id").fit(x, inputs).transform(x)
    by_recording = LeaceStep(concept="recording").fit(x, inputs).transform(x)
    assert _gap(by_recording, recordings) < 1e-9 * _gap(x, recordings)
    assert _gap(by_session, recordings) > 0.1 * _gap(x, recordings)


@pytest.mark.parametrize("shrinkage", [0.0, 0.5])
@pytest.mark.parametrize("concept", LEACE_CONCEPTS)
def test_the_trace_constraint_changes_nothing_because_erasing_cannot_raise_the_trace(
    concept: str, shrinkage: float
) -> None:
    x, inputs = _concept_data()
    plain = LeaceStep(concept=concept, shrinkage=shrinkage).fit(x, inputs)
    constrained = LeaceStep(concept=concept, shrinkage=shrinkage, constrain_cov_trace=True).fit(x, inputs)
    assert constrained.effective_params()["trace_blend_alpha"] == 1.0
    assert np.array_equal(constrained.transform(x), plain.transform(x))


def test_the_trace_blend_keeps_the_trace_of_an_oblique_projection_that_raised_it() -> None:
    sigma = np.diag([4.0, 1.0])
    proj_left, proj_right, u = np.array([[1.0], [3.0]]), np.array([[1.0, 0.0]]), np.array([[1.0], [0.0]])
    blended_left, blended_right, alpha = _trace_blend(sigma, proj_left, proj_right, u)
    projection = np.eye(2) - blended_left @ blended_right
    assert alpha == pytest.approx(1.0 / 3.0)
    assert np.allclose(projection, [[0.0, 0.0], [-1.0, 1.0]])
    assert np.trace(projection @ sigma @ projection.T) == pytest.approx(np.trace(sigma))


def test_leace_asks_only_for_what_its_concept_is_coded_from() -> None:
    assert LeaceStep(concept="label").fit_needs == ("labels",)
    for concept in ("subject_id", "session_id", "recording"):
        assert LeaceStep(concept=concept).fit_needs == ("groups",)


def test_leace_records_how_many_directions_it_removed() -> None:
    x, inputs = _concept_data()
    params = LeaceStep(concept="subject_id").fit(x, inputs).effective_params()
    assert params["id"] == "leace" and params["concept"] == "subject_id"
    assert (params["n_classes"], params["rank_kept"]) == (3, 2)
    assert params["n_masked_eig"] == 0


def test_leace_keeps_the_width_it_receives() -> None:
    step = LeaceStep(concept="label")
    assert step.output_width(17) == 17 and step.output_width(None) is None
    x, inputs = _concept_data()
    assert step.fit(x, inputs).transform(x).shape == x.shape


def test_leace_refuses_a_concept_with_one_value_in_the_training_rows() -> None:
    x, inputs = _concept_data()
    one_subject = np.asarray(inputs.groups["subject_id"]) == 1
    groups = {name: column[one_subject] for name, column in inputs.groups.items()}
    with pytest.raises(CapabilityError, match="subject_id takes a single value"):
        LeaceStep(concept="subject_id").fit(x[one_subject], StepFitInputs(groups=groups))


def test_leace_refuses_fewer_than_two_training_rows() -> None:
    step = LeaceStep(concept="label")
    assert step.problems(None, 1) and "at least 2" in step.problems(None, 1)[0]
    assert step.problems(40, None) == [] and step.problems(None, 2) == []
    with pytest.raises(CapabilityError, match="at least 2"):
        step.fit(np.ones((1, 3)), StepFitInputs(labels=np.array([0])))


def test_leace_refuses_to_be_fitted_without_the_inputs_it_declares() -> None:
    x, inputs = _concept_data()
    with pytest.raises(CapabilityError, match="labels"):
        LeaceStep(concept="label").fit(x, StepFitInputs(groups=inputs.groups))


def test_leace_needs_a_concept() -> None:
    with pytest.raises(SpecError, match="concept"):
        resolve_spec(synthetic_spec(preprocessing=[{"id": "leace"}]))
    with pytest.raises(SpecError, match="concept"):
        resolve_spec(synthetic_spec(preprocessing=[{"id": "leace", "concept": "age"}]))


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"shrinkage": -0.1}, "shrinkage"),
        ({"shrinkage": 1.5}, "shrinkage"),
        ({"svd_tol": -1e-8}, "svd_tol"),
        ({"whiten": False, "shrinkage": 0.2}, "whiten"),
        ({"whiten": False, "constrain_cov_trace": True}, "whiten"),
    ],
)
def test_leace_refuses_settings_that_would_do_nothing_or_nonsense(params: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LeaceStep(concept="label", **params)
    with pytest.raises(SpecError, match=message):
        resolve_spec(synthetic_spec(preprocessing=[{"id": "leace", "concept": "label", **params}]))


def test_every_fold_step_but_leace_is_built_from_its_own_defaults() -> None:
    for cid in REGISTRY.available("fold_step"):
        params = REGISTRY.resolve_params("fold_step", cid, {})
        if cid == "leace":
            with pytest.raises(SpecError, match="concept"):
                REGISTRY.validate("fold_step", cid, params)
        else:
            REGISTRY.validate("fold_step", cid, params)
    REGISTRY.validate("fold_step", "leace", REGISTRY.resolve_params("fold_step", "leace", {"concept": "label"}))


def test_leace_runs_inside_each_fold_of_a_classification_run() -> None:
    record = run(resolve_spec(synthetic_spec(preprocessing=[{"id": "leace", "concept": "label"}])))
    for fold in record.folds:
        (params,) = fold.effective_params["preprocessing"]
        assert params["id"] == "leace" and params["rank_kept"] == params["n_classes"] - 1 >= 1


def test_leace_on_a_concept_the_protocol_holds_constant_stops_the_run() -> None:
    spec = synthetic_spec(preprocessing=[{"id": "leace", "concept": "session_id"}])
    with pytest.raises(CapabilityError, match="session_id takes a single value"):
        run(resolve_spec(spec))


# What the plan's skeleton can tell a fold step before loading


def _skeleton(n_subjects: int, n_sessions: int, n_trials: int = 4) -> EpochIndex:
    """One row per trial and no labels, the shape of the runner's planning skeleton."""
    rows = np.array(
        [
            (s, e, t)
            for s in range(1, n_subjects + 1)
            for e in range(1, n_sessions + 1)
            for t in range(1, n_trials + 1)
        ],
        dtype=np.int64,
    )
    return EpochIndex(
        subject_id=rows[:, 0], session_id=rows[:, 1], trial_id=rows[:, 2], label=np.zeros(len(rows), dtype=np.int64),
        onset_sec=np.zeros(len(rows)), label_level="trial", fs=1.0, label_names=("unlabelled",),
    )


def _skeleton_problems(
    step: Any, protocol_id: str, n_subjects: int, n_sessions: int
) -> tuple[list[str], list[str]]:
    """The step's fold_problems on the skeleton folds of the protocol, and those folds' ids."""
    skeleton = _skeleton(n_subjects, n_sessions)
    with planning_skeleton():
        folds = REGISTRY.build("protocol", protocol_id, {}).split(skeleton).folds
    assert folds
    problems = step.fold_problems(
        {fold.fold_id: planning_step_inputs(step, skeleton, fold.train, fold.test) for fold in folds}
    )
    return problems, [fold.fold_id for fold in folds]


def test_planning_inputs_carry_the_skeleton_groups_and_leave_labels_unknown() -> None:
    skeleton = _skeleton(3, 2)
    train, test = np.flatnonzero(skeleton.subject_id != 2), np.flatnonzero(skeleton.subject_id == 2)
    inputs = planning_step_inputs(_AsksFor(FIT_NEEDS), skeleton, train, test)
    assert (inputs.labels, inputs.columns, inputs.seed) == (None, None, None)
    for name, column in inputs.groups.items():
        assert np.array_equal(column, getattr(skeleton, name)[train])
    assert np.array_equal(inputs.test_subjects, [2])
    assert planning_step_inputs(_AsksFor(("labels",)), skeleton, train, test) == StepFitInputs()
    with pytest.raises(CapabilityError, match="weather"):
        planning_step_inputs(_AsksFor(("weather",)), skeleton, train, test)


@pytest.mark.parametrize(
    ("protocol_id", "n_sessions", "concept"),
    [
        ("within_subject_cross_session", 2, "session_id"),
        ("within_subject_cross_session", 2, "subject_id"),
        ("within_subject_cross_session", 2, "recording"),
        ("within_subject_cross_session", 3, "subject_id"),
    ],
)
def test_the_skeleton_shows_a_leace_concept_the_protocol_holds_constant(
    protocol_id: str, n_sessions: int, concept: str
) -> None:
    problems, fold_ids = _skeleton_problems(LeaceStep(concept=concept), protocol_id, 3, n_sessions)
    assert len(problems) == 1
    expected = f"{concept} takes a single value in the training rows of {len(fold_ids)} fold(s): {fold_ids[0]}, "
    assert expected in problems[0]


@pytest.mark.parametrize(
    ("protocol_id", "n_sessions", "concept"),
    [
        ("within_subject_cross_session", 3, "session_id"),
        ("within_subject_cross_session", 3, "recording"),
        ("within_subject_cross_session", 2, "label"),
        ("cross_subject", 2, "subject_id"),
        ("cross_subject", 2, "session_id"),
        ("cross_subject", 1, "recording"),
    ],
)
def test_the_skeleton_passes_a_leace_concept_that_varies_or_is_unknown_before_loading(
    protocol_id: str, n_sessions: int, concept: str
) -> None:
    assert _skeleton_problems(LeaceStep(concept=concept), protocol_id, 3, n_sessions)[0] == []


def _skeleton_folds(protocol_id: str, n_subjects: int, n_sessions: int) -> tuple[EpochIndex, list[Fold]]:
    skeleton = _skeleton(n_subjects, n_sessions)
    with planning_skeleton():
        return skeleton, list(REGISTRY.build("protocol", protocol_id, {}).split(skeleton).folds)


def test_the_plan_check_collects_what_each_fold_step_refuses_on_the_skeleton_folds() -> None:
    skeleton, folds = _skeleton_folds("within_subject_cross_session", 3, 2)
    steps = [REGISTRY.build("fold_step", "standard_scaler", {}), LeaceStep(concept="session_id")]
    (problem,) = planning_fold_problems(steps, skeleton, folds)
    assert f"session_id takes a single value in the training rows of {len(folds)} fold(s)" in problem
    assert planning_fold_problems([LeaceStep(concept="label")], skeleton, folds) == []
    assert planning_fold_problems([REGISTRY.build("fold_step", "pca", {})], skeleton, folds) == []


def test_the_plan_check_leaves_a_strided_protocol_to_the_fit() -> None:
    skeleton, folds = _skeleton_folds("within_subject_cross_session", 3, 2)
    assert planning_fold_problems([LeaceStep(concept="session_id")], skeleton, folds, train_stride=2) == []


def test_the_plan_check_hands_a_fold_step_only_the_folds_with_training_rows() -> None:
    skeleton, folds = _skeleton_folds("within_subject_cross_session", 3, 3)
    seen: list[list[str]] = []

    class Watching(_AsksFor):
        def fold_problems(self, inputs_by_fold: Any) -> list[str]:
            seen.append(list(inputs_by_fold))
            return []

    empty = Fold(fold_id="no_training", train=np.array([], dtype=np.int64), test=folds[0].test)
    assert planning_fold_problems([Watching(("groups",))], skeleton, [*folds, empty]) == []
    assert seen == [[fold.fold_id for fold in folds]]


def test_the_plan_check_reports_an_unknown_fit_need_as_a_problem_whatever_the_stride() -> None:
    skeleton, folds = _skeleton_folds("within_subject_cross_session", 3, 3)
    (problem,) = planning_fold_problems([_AsksFor(("weather",))], skeleton, folds, train_stride=4)
    assert "weather" in problem


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    for name in ("iter_recordings", "load", "_recording"):
        monkeypatch.setattr(SyntheticAdapter, name, must_not_load)


def test_the_plan_refuses_a_leace_concept_the_protocol_holds_constant_before_loading(no_loading: None) -> None:
    spec = resolve_spec(synthetic_spec(preprocessing=[{"id": "leace", "concept": "session_id"}]))
    with pytest.raises(CapabilityError, match="session_id takes a single value in the training rows of 6 fold"):
        plan(spec)


def test_leace_is_applied_to_enrolment_and_probes_of_a_verification_run() -> None:
    spec = {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 6, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 3, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject"},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3], "training_subjects": [4, 5, 6]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "mahalanobis"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    plain = run(resolve_spec(spec))
    erased = run(resolve_spec({**spec, "preprocessing": [{"id": "leace", "concept": "session_id"}]}))
    (params,) = erased.folds[0].effective_params["preprocessing"]
    assert params["concept"] == "session_id" and params["rank_kept"] == 1
    assert not np.allclose(erased.folds[0].rows["score"], plain.folds[0].rows["score"])
