"""What a dataset or an estimator declares before loading reaches the plan, and through it the record.

Adapter warnings in capabilities.extras["warnings"] become plan and record
warnings. An incomplete selection is warned about in words that fit every
adapter, naming at most ten subjects. A dataset of pre-cut epochs, whose stream
order is not time, gets a warning naming each step whose output depends on the
stream order or on a time window along it, and not a whole-recording statistic
that ignores the order. A dataset that lists each recording's own trials gets a
planning skeleton of exactly those trials. An estimator's execution_problems
hook sees the resolved execution section and refuses before any recording is
read.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import pytest

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.registry import Registry
from eegbench.runner import _skeleton, _skeleton_too_large, plan, run
from eegbench.spec import resolve_spec

STATELESS = {"smoother": {"id": "none"}, "baseline": {"id": "none"}, "assembly": {"id": "flatten"}}
SMALL = {"n_subjects": 2, "n_trials": 3, "epochs_per_trial": 4, "n_channels": 2}


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _declare(monkeypatch: pytest.MonkeyPatch, **extras: Any) -> None:
    """Make the synthetic adapter's capabilities carry these extras next to its own."""
    original = SyntheticAdapter.capabilities

    def capabilities(self: SyntheticAdapter, root: Any = None) -> Capabilities:
        declared = original(self, root)
        return replace(declared, extras={**declared.extras, **extras})

    monkeypatch.setattr(SyntheticAdapter, "capabilities", capabilities)


def _small_spec(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(dataset=SMALL, model={"id": "random_forest", "n_estimators": 3}, **sections)


# Adapter warnings


def test_adapter_warnings_reach_the_plan_and_the_record(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare(monkeypatch, warnings=["the adapter says the files overlap"])
    resolved = resolve_spec(_small_spec())
    assert "the adapter says the files overlap" in plan(resolved).warnings
    assert "the adapter says the files overlap" in run(resolved).warnings


def test_an_adapter_without_warnings_adds_none(monkeypatch: pytest.MonkeyPatch) -> None:
    before = plan(resolve_spec(_small_spec())).warnings
    _declare(monkeypatch, warnings=[])
    assert plan(resolve_spec(_small_spec())).warnings == before


# Incomplete selections


def test_an_incomplete_selection_is_warned_about_without_naming_one_adapter_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _declare(monkeypatch, incomplete_subjects={"3": ["ses-1/EyesOpen_pre", "ses-2"]})
    warnings = [w for w in plan(resolve_spec(_small_spec())).warnings if "incomplete" in w]
    assert warnings == ["the dataset is incomplete: {'3': ['ses-1/EyesOpen_pre', 'ses-2']}"]


def test_an_incomplete_selection_names_at_most_ten_subjects(monkeypatch: pytest.MonkeyPatch) -> None:
    gaps = {str(subject): ["ses-2"] for subject in range(1, 13)}
    _declare(monkeypatch, incomplete_subjects=gaps)
    (warning,) = [w for w in plan(resolve_spec(_small_spec())).warnings if "incomplete" in w]
    shown = {str(subject): ["ses-2"] for subject in range(1, 11)}
    assert warning == f"the dataset is incomplete: {shown} and 2 more subject(s)"


# Pre-cut epochs


def test_steps_that_carry_state_on_pre_cut_epochs_are_warned_about(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare(monkeypatch, precut_epochs=True)
    warnings = plan(resolve_spec(_small_spec())).warnings
    (warning,) = [w for w in warnings if "pre-cut" in w]
    assert "smoother 'kalman_local_level'" in warning and "baseline 'causal_running_mean'" in warning
    assert "assembly 'contrast_lag'" in warning
    assert "features" not in warning


def test_stateless_steps_on_pre_cut_epochs_are_not_warned_about(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare(monkeypatch, precut_epochs=True)
    assert not [w for w in plan(resolve_spec(_small_spec(**STATELESS))).warnings if "pre-cut" in w]


@pytest.mark.parametrize(
    "baseline",
    [
        pytest.param({"id": "whole_session_mean"}, id="whole_session_mean"),
        pytest.param({"id": "whole_session_z"}, id="whole_session_z"),
        pytest.param({"id": "calibration_reference", "source": "trials", "trials": [1]}, id="calibration_trials"),
        pytest.param({"id": "predicted_session_baseline", "calibration_trials": [1]}, id="predicted_session"),
        pytest.param({"id": "train_deploy"}, id="train_deploy"),
    ],
)
def test_whole_session_statistics_that_ignore_the_order_are_not_warned_about_on_pre_cut_epochs(
    monkeypatch: pytest.MonkeyPatch, baseline: dict[str, Any]
) -> None:
    _declare(monkeypatch, precut_epochs=True)
    alone = plan(resolve_spec(_small_spec(**{**STATELESS, "baseline": baseline}))).warnings
    assert not [w for w in alone if "pre-cut" in w]
    smoothed = plan(resolve_spec(_small_spec(**{**STATELESS, "baseline": baseline, "smoother": {"id": "ewma"}})))
    (warning,) = [w for w in smoothed.warnings if "pre-cut" in w]
    assert "smoother 'ewma'" in warning and f"baseline '{baseline['id']}'" not in warning


@pytest.mark.parametrize(
    ("sections", "named"),
    [
        pytest.param({"baseline": {"id": "calibration_reference", "first_sec": 2.0}}, "baseline 'calibration_reference'",
                     id="calibration_first_seconds"),
        pytest.param({"baseline": {"id": "causal_warmup_z", "warmup_sec": 1.0}}, "baseline 'causal_warmup_z'",
                     id="warmup"),
        pytest.param({"assembly": {"id": "contrast_lag", "lags_sec": [0.0, 1.0]}}, "assembly 'contrast_lag'",
                     id="nonzero_lag"),
    ],
)
def test_steps_that_read_the_stream_order_or_a_time_window_are_named_on_pre_cut_epochs(
    monkeypatch: pytest.MonkeyPatch, sections: dict[str, Any], named: str
) -> None:
    _declare(monkeypatch, precut_epochs=True)
    (warning,) = [w for w in plan(resolve_spec(_small_spec(**{**STATELESS, **sections}))).warnings if "pre-cut" in w]
    assert named in warning


def test_continuous_recordings_are_not_warned_about_as_pre_cut() -> None:
    assert not [w for w in plan(resolve_spec(_small_spec())).warnings if "pre-cut" in w]


# The planning skeleton


def _capabilities(**fields: Any) -> Capabilities:
    base = Capabilities(
        dataset_id="probe", n_subjects=2, sessions_per_subject={1: 2, 2: 1}, session_ids=(1, 2),
        label_level=LabelLevel.TRIAL, cross_day=True, ch_names=("A", "B"), fs=100.0, label_names=("a", "b"),
        hop_sec=1.0, epoch_sec=1.0, trial_ids=(1, 2, 3, 5), recordings=((1, 1), (1, 2), (2, 1)),
    )
    return replace(base, **fields)


def test_the_skeleton_holds_each_recordings_own_trials_when_the_dataset_lists_them() -> None:
    by_recording = {(1, 1): (1, 2), (1, 2): (2, 3, 5), (2, 1): (5,)}
    skeleton = _skeleton(_capabilities(trial_ids_by_recording=by_recording))
    assert skeleton is not None
    assert skeleton.n_epochs == sum(len(trials) for trials in by_recording.values())
    rows = list(zip(skeleton.subject_id.tolist(), skeleton.session_id.tolist(), skeleton.trial_id.tolist()))
    assert rows == [(1, 1, 1), (1, 1, 2), (1, 2, 2), (1, 2, 3), (1, 2, 5), (2, 1, 5)]


def test_without_per_recording_lists_every_recording_holds_every_trial_id() -> None:
    skeleton = _skeleton(_capabilities())
    assert skeleton is not None and skeleton.n_epochs == 3 * 4
    partial = _skeleton(_capabilities(trial_ids_by_recording={(1, 2): (3,)}))
    assert partial is not None
    assert partial.trial_id.tolist() == [1, 2, 3, 5, 3, 1, 2, 3, 5]


def test_the_skeleton_size_limit_counts_each_recordings_own_trials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("eegbench.runner.MAX_SKELETON_ROWS", 6)
    assert _skeleton_too_large(_capabilities()) is not None
    listed = _capabilities(trial_ids_by_recording={(1, 1): (1, 2), (1, 2): (2, 3, 5), (2, 1): (5,)})
    assert _skeleton_too_large(listed) is None
    assert _skeleton(listed) is not None


# The execution section before loading


class _DeviceProbe(RandomForestEstimator):
    """A random forest that runs only on cpu and records the execution section the plan showed it."""

    id = "device_probe"
    seen: list[Mapping[str, Any]] = []

    def execution_problems(self, execution: Mapping[str, Any]) -> list[str]:
        type(self).seen.append(dict(execution))
        if execution["device"] != "cpu":
            return [f"device_probe runs on cpu only, and execution.device is {execution['device']!r}"]
        return []


def _probe_registry(local_registry: Registry) -> Registry:
    local_registry.register("estimator", "device_probe", _DeviceProbe)
    return local_registry


def test_an_estimator_sees_the_resolved_execution_section_before_loading(
    local_registry: Registry, no_loading: None
) -> None:
    registry = _probe_registry(local_registry)
    _DeviceProbe.seen.clear()
    spec = synthetic_spec(dataset=SMALL, model={"id": "device_probe"}, execution={"n_jobs": 1, "device": "cuda"})
    with pytest.raises(CapabilityError, match="device_probe runs on cpu only, and execution.device is 'cuda'"):
        plan(resolve_spec(spec, registry=registry), registry=registry)
    assert _DeviceProbe.seen[-1]["device"] == "cuda" and _DeviceProbe.seen[-1]["n_jobs"] == 1
    assert _DeviceProbe.seen[-1]["num_workers"] == 0


def test_an_estimator_without_the_hook_is_not_asked(local_registry: Registry) -> None:
    spec = synthetic_spec(dataset=SMALL, model={"id": "random_forest", "n_estimators": 3},
                          execution={"n_jobs": 1, "device": "no_such_device"})
    assert plan(resolve_spec(spec)).estimator.id == "random_forest"
    registry = _probe_registry(local_registry)
    _DeviceProbe.seen.clear()
    ok = synthetic_spec(dataset=SMALL, model={"id": "device_probe"})
    assert plan(resolve_spec(ok, registry=registry), registry=registry).estimator.id == "device_probe"
    assert [execution["device"] for execution in _DeviceProbe.seen] == ["cpu"]
