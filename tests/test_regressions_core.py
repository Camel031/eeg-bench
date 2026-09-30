"""Review fixes in the runner, the resolver, the statistics and the environment record.

Each test pins one guarantee a code review found broken: a control arm's
training labels (their shape, codes and label level) are checked before any
fold of the main run is fitted, with or without a fold-fitted step; the refusal of a pinned data manifest gives
the line that pins the data found; an adapter's incomplete_subjects may be a
list; a fold-fitted step's fold_safe verdict follows the scopes the runner
lets it read (fitting.fit_scopes_of), not only a fit_scope parameter; the
seed policy warning names an estimator without an id; a control's
check_capabilities written before control_seeds existed is still asked; the
record's control points are the ones the plan classified the controls by; a
labels arm is refused before loading under a task that fits no class labels;
a package found but not importable is logged; and the paired interval of a
control arm describes the same pairs as its point estimate.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.environment import optional_version
from eegbench.epochs import EpochIndex, FeatureSet
from eegbench.errors import CapabilityError
from eegbench.fitting import FIT_SCOPES, RepresentationFit
from eegbench.protocols.base import Fold
from eegbench.record import FoldRecord
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import execute, plan
from eegbench.spec import resolve_spec
from eegbench.spec.resolve import seed_policy_warnings, step_flags
from eegbench.statistics import paired_runs_bootstrap
from eegbench.stream import StreamLayout

SMALL = {"n_subjects": 2, "n_trials": 4, "epochs_per_trial": 8}


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _small_spec(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    return synthetic_spec(
        dataset={**SMALL, **(dataset or {})}, model={"id": "random_forest", "n_estimators": 3}, **sections
    )


# A labels arm's training labels are checked before any main fold is fitted


class _FloatLabels:
    """A labels arm that gives float labels, which the runner refuses."""

    id = "float_labels"
    application_point = "labels"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray:
        return index.label[fold.train].astype(np.float64)


class _SplitTrialLabels:
    """A labels arm whose labels alternate from epoch to epoch, which a label constant within a trial rules out."""

    id = "split_trial_labels"
    application_point = "labels"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray:
        return np.arange(len(fold.train), dtype=np.int64) % 2


FOLD_FITTED_BASELINE = {"id": "fitted_reference_channel", "fit_scope": "other_subjects"}


@pytest.mark.parametrize(
    ("control", "refusal"),
    [
        pytest.param(_FloatLabels, "training labels of shape", id="float-labels"),
        pytest.param(_SplitTrialLabels, "label level rules out", id="labels-that-break-the-label-level"),
    ],
)
@pytest.mark.parametrize("fold_fitted", [False, True], ids=["whole-index", "fold-fitted"])
def test_a_labels_arm_with_malformed_labels_is_refused_before_any_main_fold_is_fitted(
    local_registry: Registry, control: type, refusal: str, fold_fitted: bool
) -> None:
    local_registry.register("control", control.id, control, defaults={"enabled": False}, uses_seed=True)
    sections: dict[str, Any] = {
        "controls": {control.id: {"enabled": True}}, "seeds": {"model": [42], "control": [3, 4]},
    }
    if fold_fitted:
        sections["baseline"] = FOLD_FITTED_BASELINE
    p = plan(resolve_spec(_small_spec(**sections), registry=local_registry), registry=local_registry)
    assert (p.suffix_start is not None) is fold_fitted
    events: list[dict[str, Any]] = []
    with pytest.raises(CapabilityError, match=refusal):
        execute(p, on_event=lambda fields: events.append(dict(fields)))
    assert [event for event in events if event["event"] == "fold_start"] == []


# The pinned-manifest refusal gives the line that pins the data found


def test_the_pinned_manifest_refusal_gives_the_line_that_pins_the_data_found(no_loading: None) -> None:
    found = plan(resolve_spec(_small_spec(dataset={**SMALL, "seed": 1}))).fingerprint.fields["data.manifest"]
    written_for = plan(resolve_spec(_small_spec())).fingerprint.fields["data.manifest"]
    spec = _small_spec(dataset={**SMALL, "seed": 1})
    spec["execution"] = {**spec["execution"], "expected_data_manifest": written_for}
    with pytest.raises(CapabilityError) as refusal:
        plan(resolve_spec(spec))
    assert f'expected_data_manifest: "{found}"' in str(refusal.value)
    spec["execution"]["expected_data_manifest"] = found
    assert plan(resolve_spec(spec)).fingerprint.fields["data.manifest"] == found


# incomplete_subjects as a list


def _declare(monkeypatch: pytest.MonkeyPatch, **extras: Any) -> None:
    """Make the synthetic adapter's capabilities carry these extras next to its own."""
    original = SyntheticAdapter.capabilities

    def capabilities(self: SyntheticAdapter, root: Any = None) -> Capabilities:
        declared = original(self, root)
        return replace(declared, extras={**declared.extras, **extras})

    monkeypatch.setattr(SyntheticAdapter, "capabilities", capabilities)


@pytest.mark.parametrize(
    ("declared", "shown"),
    [
        pytest.param([3, 7], "[3, 7]", id="list"),
        pytest.param((3, 7), "[3, 7]", id="tuple"),
        pytest.param({7, 3}, "[3, 7]", id="set"),
        pytest.param(["sub-003"], "['sub-003']", id="list-of-names"),
        pytest.param("sub-003", "'sub-003'", id="one-name"),
    ],
)
def test_incomplete_subjects_given_as_a_list_is_warned_about_rather_than_crashing_the_plan(
    monkeypatch: pytest.MonkeyPatch, no_loading: None, declared: Any, shown: str
) -> None:
    _declare(monkeypatch, incomplete_subjects=declared)
    warnings = [w for w in plan(resolve_spec(_small_spec())).warnings if "incomplete" in w]
    assert warnings == [f"the dataset is incomplete: {shown}"]


def test_a_long_list_of_incomplete_subjects_names_at_most_ten(monkeypatch: pytest.MonkeyPatch, no_loading: None) -> None:
    _declare(monkeypatch, incomplete_subjects=list(range(1, 13)))
    (warning,) = [w for w in plan(resolve_spec(_small_spec())).warnings if "incomplete" in w]
    assert warning == f"the dataset is incomplete: {list(range(1, 11))} and 2 more subject(s)"


# fold_safe follows the scopes the runner lets a fold-fitted step read


class _Fitted:
    def __init__(self, mean: np.ndarray) -> None:
        self.mean = mean

    def apply(self, features: FeatureSet, layout: StreamLayout) -> FeatureSet:
        return features.with_values(features.x - self.mean)

    def fitted_values(self) -> dict[str, Any]:
        return {}

    def fitted_arrays(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean}


class _OtherSubjectsByAttribute:
    """A fold-fitted baseline that declares the pool it reads as a class attribute, with no parameter."""

    id = "other_subjects_by_attribute"
    causal = True
    fold_safe = False
    fold_fitted = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")
    fit_scopes = ("other_subjects",)

    def fit(self, fit: RepresentationFit) -> _Fitted:
        return _Fitted(fit.pool("other_subjects").features.x.mean(axis=0))


class _TwoPools:
    """A fold-fitted baseline with a fit_scope parameter that also reads other_subjects (fit_scopes)."""

    id = "two_pools"
    causal = True
    fold_safe = False
    fold_fitted = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")

    def __init__(self, fit_scope: str = "training_recordings") -> None:
        self.fit_scope = fit_scope

    @property
    def fit_scopes(self) -> tuple[str, ...]:
        return (self.fit_scope, "other_subjects")

    def fit(self, fit: RepresentationFit) -> _Fitted:
        fit.pool(self.fit_scope)
        return _Fitted(fit.pool("other_subjects").features.x.mean(axis=0))


def _fitted_registry() -> Registry:
    registry = REGISTRY.copy()
    registry.register(
        "baseline", "other_subjects_by_attribute", _OtherSubjectsByAttribute,
        causal=True, fold_safe=False, fold_fitted=True,
    )
    registry.register(
        "baseline", "two_pools", _TwoPools, defaults={"fit_scope": "training_recordings"},
        choices={"fit_scope": FIT_SCOPES}, causal=True, fold_safe=False, fold_fitted=True,
    )
    return registry


def _fitted_spec(baseline: str) -> dict[str, Any]:
    return synthetic_spec(
        {"n_subjects": 3, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 6, "n_channels": 3},
        smoother={"id": "none"},
        baseline={"id": baseline},
        assembly={"id": "flatten"},
        model={"id": "random_forest", "n_estimators": 3},
    )


@pytest.mark.parametrize(
    ("baseline", "scopes"),
    [
        pytest.param("other_subjects_by_attribute", ["other_subjects"], id="class-attribute"),
        pytest.param("two_pools", ["training_recordings", "other_subjects"], id="parameter-and-fit_scopes"),
    ],
)
def test_a_step_that_reads_other_subjects_through_fit_scopes_is_not_fold_safe(
    no_loading: None, baseline: str, scopes: list[str]
) -> None:
    registry = _fitted_registry()
    resolved = resolve_spec(_fitted_spec(baseline), registry=registry)
    assert step_flags(registry, "baseline", resolved.sections["baseline"])["fit_scopes"] == scopes
    assert resolved.is_fold_safe is False
    assert plan(resolved, registry=registry).fit_scopes == {"baseline": scopes}


# The seed policy warning names an estimator without an id


class _NoId:
    """A stochastic estimator that declares no id."""

    is_stochastic = True


def test_the_seed_policy_warning_names_an_estimator_without_an_id_by_its_class() -> None:
    warnings = seed_policy_warnings({"policy": "daily", "model": [42], "control": None}, _NoId(), False)
    assert len(warnings) == 1
    assert "estimator '_NoId'" in warnings[0]


# A control's one-argument check_capabilities is still asked


class _OldLayout:
    """A layout control whose check_capabilities takes the capabilities alone."""

    id = "old_layout"

    def __init__(self, enabled: bool = False, refuse: bool = False) -> None:
        self.enabled = bool(enabled)
        self.refuse = bool(refuse)
        self.asked: list[Any] = []

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        self.asked.append(capabilities)
        return ["old_layout refuses this dataset"] if self.refuse else []

    def layout(self, index: EpochIndex, seed: int | None) -> StreamLayout:
        return StreamLayout.natural(index)


def test_a_control_whose_check_capabilities_takes_the_capabilities_alone_is_asked_with_them(
    local_registry: Registry, no_loading: None
) -> None:
    local_registry.register(
        "control", "old_layout", _OldLayout, defaults={"enabled": False, "refuse": False}, uses_seed=True
    )
    spec = _small_spec(controls={"old_layout": {"enabled": True}}, seeds={"model": [1], "control": [3]})
    p = plan(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert p.controls["old_layout"].asked == [p.capabilities]
    spec["controls"]["old_layout"]["refuse"] = True
    with pytest.raises(CapabilityError, match="old_layout refuses this dataset"):
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)


# The record's control points are the plan's


class _Point(str, Enum):
    LABELS = "labels"


class _EnumLabels:
    """A labels arm that declares its point as a str Enum member, and moves every label to the next class."""

    id = "enum_labels"
    application_point = _Point.LABELS

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray:
        return (index.label[fold.train] + 1) % len(index.label_names)


def test_a_control_point_declared_as_a_str_enum_is_run_and_recorded_as_the_plan_classified_it(
    local_registry: Registry,
) -> None:
    local_registry.register("control", "enum_labels", _EnumLabels, defaults={"enabled": False}, uses_seed=True)
    spec = _small_spec(controls={"enum_labels": {"enabled": True}}, seeds={"model": [42], "control": [5]})
    p = plan(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert p.control_points == {"enum_labels": "labels"}
    assert type(p.control_points["enum_labels"]) is str
    assert p.arm_seeds == (5,)
    record = execute(p)
    assert record.derived["control_points"] == {"enum_labels": "labels"}
    block = record.controls["enum_labels"]
    assert block["application_point"] == "labels" and type(block["application_point"]) is str
    assert block["draws"] == [5]
    assert len(block["folds"]) == len(record.folds)


# A labels arm under a task that fits no class labels


class _NextLabel:
    """A labels arm that moves every training label to the next class."""

    id = "next_label"
    application_point = "labels"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray:
        return (index.label[fold.train] + 1) % len(index.label_names)


def test_a_labels_arm_under_a_task_that_fits_the_continuous_target_is_refused_before_loading(
    local_registry: Registry, no_loading: None
) -> None:
    local_registry.register("control", "next_label", _NextLabel, defaults={"enabled": False}, uses_seed=True)
    spec = synthetic_spec(
        dataset={**SMALL, "target": "label"},
        smoother={"id": "none"},
        baseline={"id": "none"},
        assembly={"id": "flatten"},
        task={"id": "regression"},
        model={"id": "ridge"},
        controls={"next_label": {"enabled": True}},
        seeds={"model": [0], "control": [1]},
    )
    with pytest.raises(CapabilityError, match="control 'next_label' applies at labels") as refusal:
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert "continuous target" in str(refusal.value)


def test_a_labels_arm_under_a_scorer_task_is_refused_before_loading(
    local_registry: Registry, no_loading: None
) -> None:
    local_registry.register("control", "next_label", _NextLabel, defaults={"enabled": False}, uses_seed=True)
    spec = synthetic_spec(
        dataset={"n_subjects": 4, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 6, "label_level": "subject"},
        smoother={"id": "none"},
        baseline={"id": "none"},
        assembly={"id": "flatten"},
        protocol={"id": "verification_gallery", "gallery_subjects": [1, 2, 3], "training_subjects": [4]},
        task={"id": "identification", "enrol_session": 1, "probe_session": 2, "probe_k": 3},
        model={"id": "cosine"},
        controls={"next_label": {"enabled": True}},
        seeds={"model": [0], "control": [1]},
    )
    with pytest.raises(CapabilityError, match="control 'next_label' applies at labels") as refusal:
        plan(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert "scorer task" in str(refusal.value)


# A package that is found but fails to import is logged


def test_a_package_that_is_found_but_fails_to_import_is_recorded_as_null_and_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    package = tmp_path / "eegbench_broken_probe_package"
    package.mkdir()
    (package / "__init__.py").write_text('raise OSError("simulated DLL load failure")\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="eegbench"):
        assert optional_version("eegbench_broken_probe_package", "eegbench-broken-probe-package") is None
    messages = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert any(
        "eegbench_broken_probe_package" in message and "simulated DLL load failure" in message for message in messages
    )


# The paired interval describes the pairs of the point estimate


def _classification() -> Any:
    return REGISTRY.build("task", "classification", REGISTRY.resolve_params("task", "classification", {}))


def _run(predicted: dict[int, list[int]], seed: int, control_seed: int | None, scored: set[int]) -> list[FoldRecord]:
    """One run over the subjects of predicted, each tested on four units with truth 0, 1, 0, 1."""
    records = []
    for subject, guesses in predicted.items():
        records.append(FoldRecord(
            fold_id=f"f{subject}", train={"n": 10}, test={"n": 4},
            rows={
                "subject_id": np.full(4, subject), "session_id": np.ones(4, dtype=np.int64),
                "trial_id": np.arange(4), "onset_sec": np.zeros(4), "y_true": np.array([0, 1, 0, 1]),
                "y_pred": np.array(guesses), "score": None, "scored": np.full(4, subject in scored),
            },
            effective_params={}, fit_seconds=0.0, seed=seed, control_seed=control_seed,
        ))
    return records


def _pooled_accuracy(records: list[FoldRecord], weights: dict[int, float]) -> float:
    """Accuracy over the scored units with subject weights, computed directly; NaN with no weight."""
    correct = total = 0.0
    for record in records:
        scored = np.asarray(record.rows["scored"], dtype=bool)
        w = weights[int(record.rows["subject_id"][0])]
        correct += w * float(np.sum((record.rows["y_true"] == record.rows["y_pred"])[scored]))
        total += w * float(scored.sum())
    return correct / total if total else float("nan")


def test_the_paired_interval_leaves_out_draws_in_which_a_pair_of_the_point_estimate_is_undefined() -> None:
    task = _classification()
    everyone = {1, 2, 3}
    primary = _run({1: [0, 1, 0, 1], 2: [0, 1, 1, 1], 3: [1, 1, 0, 1]}, 42, None, everyone)
    arm_five = _run({1: [1, 1, 1, 1], 2: [0, 0, 0, 1], 3: [1, 0, 1, 0]}, 42, 5, everyone)
    # Draw 6 scores subject 3 only, so a resample without subject 3 leaves that pair undefined.
    arm_six = _run({1: [0, 1, 1, 1], 2: [0, 1, 0, 1], 3: [0, 0, 0, 1]}, 42, 6, {3})
    paired = paired_runs_bootstrap(
        task, primary, arm_five + arm_six, [((5, 42), (None, 42)), ((6, 42), (None, 42))],
        n=300, seed=3, confidence=0.9,
    )
    assert paired["n_pairs"] == 2
    rng = np.random.default_rng(3)
    draws = []
    undefined = 0
    for _ in range(300):
        counts = np.bincount(rng.integers(0, 3, size=3), minlength=3).astype(float)
        weights = {subject: counts[subject - 1] for subject in (1, 2, 3)}
        differences = [
            _pooled_accuracy(primary, weights) - _pooled_accuracy(arm, weights) for arm in (arm_five, arm_six)
        ]
        if not np.all(np.isfinite(differences)):
            undefined += 1
            continue
        draws.append(np.mean(differences))
    assert undefined > 0
    assert paired["undefined_draws"] == undefined
    assert paired["interval"] == pytest.approx(list(np.quantile(draws, [0.05, 0.95])))
