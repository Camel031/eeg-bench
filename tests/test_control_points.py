"""Controls reach a run through a declared application point, and the record keeps what each one did.

A control declares one of four application points: layout (it sets the
streaming order of the main run), labels or design (a control arm: the main
folds refitted with one thing changed, stored beside the main run), or
diagnostic (a number computed from the assembled design matrix that touches
no main number). These tests pin the plan's refusals for a control that
declares no known point or lacks the methods its point needs, how seeds.control
is split between the main run and the control arms, that a control arm leaves
the main folds and summary untouched, the order and seeding of arm fits, and
that the controls block round-trips through a record and is checked by verify.
"""
from __future__ import annotations

import copy
import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from conftest import synthetic_spec
from eegbench.cli import main
from eegbench.controls.base import APPLICATION_POINTS, ControlPlanContext, application_point, arm_seed_sequence
from eegbench.controls.clip_order import ClipOrderPermutation
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import DesignMatrix, EpochIndex
from eegbench.errors import CapabilityError, RecordError
from eegbench.protocols.base import Fold
from eegbench.record import ResultRecord, content_digest
from eegbench.registry import Registry
from eegbench.runner import execute, plan, run
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout
from eegbench.verify import verify_record

GOLDEN = Path(__file__).parent / "golden" / "synthetic_tiny.json"


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


class _ShiftLabels:
    """A labels arm that moves every training label to the next class, or leaves a draw undefined."""

    id = "shift_labels"
    application_point = "labels"

    def __init__(self, enabled: bool = False, undefined: list[int] | None = None) -> None:
        self.enabled = bool(enabled)
        self.undefined = [int(seed) for seed in undefined or []]
        self.calls: list[tuple[str, int, int]] = []

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray | None:
        self.calls.append((fold.fold_id, int(seed), int(fold_position)))
        if int(seed) in self.undefined:
            return None
        return (index.label[fold.train] + 1) % len(index.label_names)


class _Wrapped:
    """A fold step that fits its inner step and counts the fits."""

    def __init__(self, inner: Any, seed_sequence: np.random.SeedSequence, fits: list[tuple[int, ...]]) -> None:
        self.inner = inner
        self.seed_sequence = seed_sequence
        self.fits = fits

    def fit(self, x: np.ndarray) -> Any:
        self.fits.append(tuple(int(v) for v in self.seed_sequence.entropy))
        return self.inner.fit(x)


class _WrapFirstStep:
    """A design arm that wraps the first preprocessing step."""

    id = "wrap_first_step"
    application_point = "design"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.made: list[tuple[int, ...]] = []
        self.fits: list[tuple[int, ...]] = []

    def match(self, preprocessing: list[Any]) -> int | None:
        return 0 if preprocessing else None

    def fold_step(self, inner: Any, seed_sequence: np.random.SeedSequence) -> Any:
        self.made.append(tuple(int(v) for v in seed_sequence.entropy))
        return _Wrapped(inner, seed_sequence, self.fits)


class _CountRows:
    """A diagnostic that reports the shape of the design it was handed."""

    id = "count_rows"
    application_point = "diagnostic"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.seen: list[tuple[int, int]] = []

    def diagnose(self, design: DesignMatrix, index: EpochIndex, n_jobs: int) -> dict[str, Any]:
        self.seen.append(design.x.shape)
        return {"n_rows": int(design.x.shape[0]), "width": int(design.n_columns)}

    def diagnostic_fields(self, index: EpochIndex) -> dict[str, Any]:
        return {"n_recordings": int(len(np.unique(index.recording_key())))}


class _UnknownPoint:
    """A control that declares a point the runner does not know."""

    id = "unknown_point"
    application_point = "somewhere"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)


class _LabelsWithoutMethod:
    """A control that declares labels but offers no training_labels."""

    id = "labels_without_method"
    application_point = "labels"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)


class _Peek:
    """A diagnostic that keeps the plan context it was shown."""

    id = "peek"
    application_point = "diagnostic"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.context: ControlPlanContext | None = None
        self.seeds: tuple[int, ...] | None = None

    def check_capabilities(self, capabilities: Any, control_seeds: tuple[int, ...] = ()) -> list[str]:
        self.seeds = tuple(control_seeds)
        return []

    def plan_problems(self, context: ControlPlanContext) -> list[str]:
        self.context = context
        return []

    def diagnose(self, design: DesignMatrix, index: EpochIndex, n_jobs: int) -> dict[str, Any]:
        return {}


def _register(registry: Registry, *names: str) -> Registry:
    stubs = {
        "shift_labels": (_ShiftLabels, {"enabled": False, "undefined": []}, True),
        "wrap_first_step": (_WrapFirstStep, {"enabled": False}, True),
        "count_rows": (_CountRows, {"enabled": False}, False),
        "unknown_point": (_UnknownPoint, {"enabled": False}, False),
        "labels_without_method": (_LabelsWithoutMethod, {"enabled": False}, True),
        "peek": (_Peek, {"enabled": False}, False),
    }
    for name in names:
        factory, defaults, seeded = stubs[name]
        registry.register("control", name, factory, defaults=defaults, uses_seed=seeded)
    return registry


def _plan(registry: Registry, **sections: Any) -> Any:
    return plan(resolve_spec(synthetic_spec(**sections), registry=registry), registry=registry)


# Application points


def test_the_four_application_points_are_layout_labels_design_and_diagnostic() -> None:
    assert APPLICATION_POINTS == ("layout", "labels", "design", "diagnostic")


def test_a_control_with_a_layout_method_and_no_declaration_applies_at_layout() -> None:
    class _Legacy:
        def layout(self, index: EpochIndex, seed: int | None) -> StreamLayout:
            return StreamLayout.natural(index)

    assert application_point(_Legacy()) == "layout"
    assert application_point(ClipOrderPermutation(enabled=True)) == "layout"
    assert application_point(_CountRows()) == "diagnostic"
    assert application_point(object()) is None


def test_a_control_that_declares_an_unknown_point_is_refused_at_plan_naming_the_four_points(
    local_registry: Registry, no_loading: None
) -> None:
    _register(local_registry, "unknown_point")
    with pytest.raises(CapabilityError, match="declares no application point") as refusal:
        _plan(local_registry, controls={"unknown_point": {"enabled": True}})
    assert "'somewhere'" in str(refusal.value)
    assert "layout, labels, design and diagnostic" in str(refusal.value)


def test_a_control_that_lacks_the_method_its_point_needs_is_refused_at_plan(
    local_registry: Registry, no_loading: None
) -> None:
    _register(local_registry, "labels_without_method")
    with pytest.raises(CapabilityError, match="applies at labels but has no training_labels method"):
        _plan(local_registry, controls={"labels_without_method": {"enabled": True}},
              seeds={"model": [42], "control": [1]})


def test_a_control_arm_that_draws_no_seed_is_refused_at_plan(local_registry: Registry, no_loading: None) -> None:
    local_registry.register("control", "shift_labels", _ShiftLabels, defaults={"enabled": False, "undefined": []})
    with pytest.raises(CapabilityError, match="does not register uses_seed"):
        _plan(local_registry, controls={"shift_labels": {"enabled": True}})


def test_a_diagnostic_that_registers_a_seed_is_refused_at_plan(local_registry: Registry, no_loading: None) -> None:
    local_registry.register("control", "count_rows", _CountRows, defaults={"enabled": False}, uses_seed=True)
    with pytest.raises(CapabilityError, match="receives no seed"):
        _plan(local_registry, controls={"count_rows": {"enabled": True}}, seeds={"model": [42], "control": [1]})


def test_a_layout_control_two_arms_and_a_diagnostic_plan_together(local_registry: Registry, no_loading: None) -> None:
    _register(local_registry, "shift_labels", "wrap_first_step", "count_rows")
    p = _plan(
        local_registry,
        controls={
            "clip_order_permutation": {"enabled": True},
            "shift_labels": {"enabled": True},
            "wrap_first_step": {"enabled": True},
            "count_rows": {"enabled": True},
        },
        preprocessing=[{"id": "pca"}],
        seeds={"model": [42], "control": [11, 12]},
    )
    assert p.control_points == {
        "clip_order_permutation": "layout", "shift_labels": "labels",
        "wrap_first_step": "design", "count_rows": "diagnostic",
    }


def test_each_control_is_shown_the_control_seeds_and_the_plan_context(
    local_registry: Registry, no_loading: None
) -> None:
    _register(local_registry, "peek")
    p = _plan(local_registry, controls={"peek": {"enabled": True}}, preprocessing=[{"id": "pca"}])
    peek = p.controls["peek"]
    assert peek.seeds == ()
    context = peek.context
    assert context is not None
    assert context.protocol is p.protocol and context.task is p.task and context.estimator is p.estimator
    assert list(context.preprocessing) == list(p.preprocessing)
    assert context.step_widths == (p.expected_width,)
    assert context.expected_width == p.expected_width
    assert context.capabilities is p.capabilities


def test_a_design_arm_with_no_step_to_replace_is_refused_before_loading(
    local_registry: Registry, no_loading: None
) -> None:
    _register(local_registry, "wrap_first_step")
    with pytest.raises(CapabilityError, match="finds no preprocessing step to replace"):
        _plan(local_registry, controls={"wrap_first_step": {"enabled": True}}, seeds={"model": [42], "control": [1]})


def test_a_design_arm_whose_step_is_gone_by_execute_is_still_refused_before_any_fold(local_registry: Registry) -> None:
    _register(local_registry, "wrap_first_step")
    p = _plan(
        local_registry, controls={"wrap_first_step": {"enabled": True}}, preprocessing=[{"id": "pca"}],
        seeds={"model": [42], "control": [1]},
    )
    p.preprocessing = []
    with pytest.raises(CapabilityError, match="finds no preprocessing step to replace"):
        execute(p)
    assert p.controls["wrap_first_step"].fits == []


# Seeds


def test_with_arms_only_the_main_folds_run_once_and_seeds_control_gives_the_draws(
    local_registry: Registry, no_loading: None
) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(local_registry, controls={"shift_labels": {"enabled": True}}, seeds={"model": [42], "control": [5, 6, 7]})
    assert p.control_seeds == (None,)
    assert p.arm_seeds == (5, 6, 7)
    assert any("the main folds run once" in warning and "3 draw(s)" in warning for warning in p.warnings)
    assert not any("it is unused" in warning for warning in p.warnings)


def test_with_a_seeded_layout_control_each_control_seed_is_one_main_run_and_one_arm_draw(
    local_registry: Registry, no_loading: None
) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(
        local_registry,
        controls={"clip_order_permutation": {"enabled": True}, "shift_labels": {"enabled": True}},
        seeds={"model": [42], "control": [11, 12]},
    )
    assert p.control_seeds == (11, 12)
    assert p.arm_seeds == (11, 12)
    assert not any("the main folds run once" in warning for warning in p.warnings)


def test_seeds_control_with_only_a_diagnostic_is_unused(local_registry: Registry, no_loading: None) -> None:
    _register(local_registry, "count_rows")
    p = _plan(local_registry, controls={"count_rows": {"enabled": True}}, seeds={"model": [42], "control": [3]})
    assert p.control_seeds == (None,)
    assert p.arm_seeds == ()
    assert any("it is unused" in warning for warning in p.warnings)


# Control arms


@pytest.fixture(scope="module")
def plain_record() -> ResultRecord:
    return run(resolve_spec(synthetic_spec()))


def test_a_labels_arm_leaves_the_main_folds_and_summary_untouched(
    local_registry: Registry, plain_record: ResultRecord
) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(local_registry, controls={"shift_labels": {"enabled": True}}, seeds={"model": [42], "control": [5, 6]})
    record = execute(p)
    assert [fold.to_json()["rows"] for fold in record.folds] == [fold.to_json()["rows"] for fold in plain_record.folds]
    assert record.summary == plain_record.summary
    assert record.statistics == plain_record.statistics
    block = record.controls["shift_labels"]
    assert block["application_point"] == "labels"
    assert block["draws"] == [5, 6]
    assert block["undefined_draws"] == []
    assert block["summary"]["value"] is not None
    assert record.derived["control_points"] == {"shift_labels": "labels"}
    assert record.derived["arm_seeds"] == [5, 6]


def test_a_labels_arm_scores_against_the_true_labels_and_fits_in_draw_fold_seed_order(
    local_registry: Registry, plain_record: ResultRecord
) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(local_registry, controls={"shift_labels": {"enabled": True}}, seeds={"model": [42], "control": [5, 6]})
    record = execute(p)
    folds = record.controls["shift_labels"]["folds"]
    fold_ids = [fold.fold_id for fold in plain_record.folds]
    assert [(fold.control_seed, fold.fold_id) for fold in folds] == [(d, f) for d in (5, 6) for f in fold_ids]
    truth = {fold.fold_id: np.asarray(fold.rows["y_true"]) for fold in plain_record.folds}
    for fold in folds:
        assert np.array_equal(fold.rows["y_true"], truth[fold.fold_id])
    calls = p.controls["shift_labels"].calls
    assert calls == [(f, d, position) for d in (5, 6) for position, f in enumerate(fold_ids)]


def test_the_arm_records_differ_from_the_main_records_when_training_labels_move(
    local_registry: Registry, plain_record: ResultRecord
) -> None:
    _register(local_registry, "shift_labels")
    record = execute(_plan(local_registry, controls={"shift_labels": {"enabled": True}},
                           seeds={"model": [42], "control": [5]}))
    arm = record.controls["shift_labels"]["folds"]
    moved = [not np.array_equal(a.rows["y_pred"], m.rows["y_pred"]) for a, m in zip(arm, plain_record.folds)]
    assert any(moved)


class _TrueLabels:
    """A labels arm that hands every fold its own training labels back."""

    id = "true_labels"
    application_point = "labels"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray:
        return index.label[fold.train].copy()


class _SameStep:
    """A design arm that replaces the first preprocessing step with that same step."""

    id = "same_step"
    application_point = "design"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def match(self, preprocessing: list[Any]) -> int | None:
        return 0 if preprocessing else None

    def fold_step(self, inner: Any, seed_sequence: np.random.SeedSequence) -> Any:
        return inner


@pytest.mark.parametrize(
    ("cid", "factory"), [("true_labels", _TrueLabels), ("same_step", _SameStep)], ids=["labels", "design"]
)
def test_an_arm_that_changes_nothing_reproduces_the_main_rows_exactly(
    local_registry: Registry, cid: str, factory: Any
) -> None:
    local_registry.register("control", cid, factory, defaults={"enabled": False}, uses_seed=True)
    record = execute(_plan(
        local_registry, controls={cid: {"enabled": True}}, preprocessing=[{"id": "pca", "n_components": 5}],
        seeds={"model": [42, 43], "control": [5]},
    ))
    # Arm folds run in (draw, fold, model seed) order and the main folds in (model seed, fold) order.
    arm = {(fold.fold_id, fold.seed): fold for fold in record.controls[cid]["folds"]}
    main = {(fold.fold_id, fold.seed): fold for fold in record.folds}
    assert set(arm) == set(main) and len(arm) == len(record.folds) == len(record.controls[cid]["folds"])
    for key, main_fold in main.items():
        assert arm[key].to_json()["rows"] == main_fold.to_json()["rows"]
    assert record.controls[cid]["summary"]["value"] == record.summary["value"]
    assert record.controls[cid]["paired"]["per_draw"]["5"]["primary_minus_arm"] == 0.0


def test_an_undefined_draw_is_not_fitted_and_is_named(local_registry: Registry) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(local_registry, controls={"shift_labels": {"enabled": True, "undefined": [6]}},
              seeds={"model": [42], "control": [5, 6]})
    events: list[dict[str, Any]] = []
    record = execute(p, on_event=lambda fields: events.append(dict(fields)))
    block = record.controls["shift_labels"]
    assert block["draws"] == [5, 6]
    assert block["undefined_draws"] == [6]
    assert {fold.control_seed for fold in block["folds"]} == {5}
    assert any("undefined" in warning and "shift_labels" in warning for warning in record.warnings)
    totals = [event["fold_runs_total"] for event in events if event["event"] == "totals"]
    assert totals == [sum(1 for event in events if event["event"] == "fold_done")]


def test_arm_fold_runs_are_counted_in_the_totals_and_named_in_their_events(local_registry: Registry) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(local_registry, controls={"shift_labels": {"enabled": True}}, seeds={"model": [42], "control": [5, 6]})
    events: list[dict[str, Any]] = []
    record = execute(p, on_event=lambda fields: events.append(dict(fields)))
    n_folds = len(record.folds)
    assert [event["fold_runs_total"] for event in events if event["event"] == "totals"] == [3 * n_folds]
    starts = [event for event in events if event["event"] == "fold_start"]
    assert sum(1 for event in starts if event.get("control") == "shift_labels") == 2 * n_folds
    assert sum(1 for event in events if event["event"] == "fold_done") == 3 * n_folds


def test_a_design_arm_replaces_the_step_once_per_draw_and_fold_and_shares_it_across_model_seeds(
    local_registry: Registry,
) -> None:
    _register(local_registry, "wrap_first_step")
    p = _plan(
        local_registry,
        controls={"wrap_first_step": {"enabled": True}},
        preprocessing=[{"id": "pca"}],
        seeds={"model": [42, 43], "control": [5, 6]},
    )
    record = execute(p)
    control = p.controls["wrap_first_step"]
    n_folds = len(record.folds) // 2
    crc = zlib.crc32(b"wrap_first_step")
    expected = [(d, crc, position) for d in (5, 6) for position in range(n_folds)]
    assert control.made == expected
    assert control.fits == [entry for entry in expected for _ in (42, 43)]
    folds = record.controls["wrap_first_step"]["folds"]
    assert [(f.control_seed, f.seed) for f in folds][:4] == [(5, 42), (5, 43), (5, 42), (5, 43)]


def test_the_arm_seed_sequence_is_draw_seed_control_crc_and_fold_position() -> None:
    sequence = arm_seed_sequence(7, "random_projection", 3)
    assert tuple(sequence.entropy) == (7, zlib.crc32(b"random_projection"), 3)


def test_with_a_seeded_layout_control_each_main_run_is_followed_by_its_own_arm_draw(
    local_registry: Registry,
) -> None:
    _register(local_registry, "shift_labels")
    p = _plan(
        local_registry,
        controls={"clip_order_permutation": {"enabled": True}, "shift_labels": {"enabled": True}},
        seeds={"model": [42], "control": [11, 12]},
    )
    record = execute(p)
    assert {fold.control_seed for fold in record.folds} == {11, 12}
    assert [fold.control_seed for fold in record.controls["shift_labels"]["folds"]][0] == 11
    assert record.controls["shift_labels"]["draws"] == [11, 12]


# Diagnostics


def test_a_diagnostic_sees_the_assembled_design_before_preprocessing_once_per_control_seed(
    local_registry: Registry,
) -> None:
    _register(local_registry, "count_rows")
    p = _plan(
        local_registry,
        controls={"clip_order_permutation": {"enabled": True}, "count_rows": {"enabled": True}},
        preprocessing=[{"id": "pca"}],
        seeds={"model": [42], "control": [11, 12]},
    )
    record = execute(p)
    block = record.controls["count_rows"]
    assert block["application_point"] == "diagnostic"
    assert block["n_recordings"] == 6
    assert set(block["per_control_seed"]) == {"11", "12"}
    width = record.derived["design_columns"]
    assert all(entry == {"n_rows": record.derived["n_epochs"], "width": width}
               for entry in block["per_control_seed"].values())
    assert p.controls["count_rows"].seen == [(record.derived["n_epochs"], width)] * 2
    assert "controls" in record.timing["stages"]


def test_a_diagnostic_without_a_layout_control_is_keyed_by_the_none_seed(local_registry: Registry) -> None:
    _register(local_registry, "count_rows")
    record = execute(_plan(local_registry, controls={"count_rows": {"enabled": True}}))
    assert set(record.controls["count_rows"]["per_control_seed"]) == {"None"}
    assert "arm_seeds" not in record.derived


def test_a_run_without_controls_records_no_controls_block(plain_record: ResultRecord, tmp_path: Path) -> None:
    assert plain_record.controls == {}
    assert "control_points" not in plain_record.derived and "arm_seeds" not in plain_record.derived
    assert set(plain_record.timing["stages"]) == {"features", "representation", "folds", "statistics"}
    payload = json.loads(plain_record.save(tmp_path / "r.json").read_text(encoding="utf-8"))
    assert "controls" not in payload


# Records


def test_the_controls_block_round_trips_through_disk_with_its_fold_records(
    local_registry: Registry, tmp_path: Path
) -> None:
    _register(local_registry, "shift_labels", "count_rows")
    controls = {"shift_labels": {"enabled": True}, "count_rows": {"enabled": True}}
    record = execute(_plan(local_registry, controls=controls, seeds={"model": [42], "control": [5]}))
    loaded = ResultRecord.load(record.save(tmp_path / "r.json"))
    assert set(loaded.controls) == {"shift_labels", "count_rows"}
    before = record.controls["shift_labels"]["folds"]
    after = loaded.controls["shift_labels"]["folds"]
    assert [fold.to_json() for fold in after] == [fold.to_json() for fold in before]
    assert loaded.controls["count_rows"]["per_control_seed"] == record.controls["count_rows"]["per_control_seed"]
    assert loaded.controls["shift_labels"]["summary"]["value"] == record.controls["shift_labels"]["summary"]["value"]


def test_a_record_written_before_controls_existed_loads_with_an_empty_block() -> None:
    assert ResultRecord.load(GOLDEN).controls == {}


def _rewrite(path: Path, edit: Any) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    edit(payload)
    payload["content_digest"] = content_digest({k: v for k, v in payload.items() if k != "content_digest"})
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_a_malformed_arm_fold_record_is_refused_on_load(local_registry: Registry, tmp_path: Path) -> None:
    _register(local_registry, "shift_labels")
    record = execute(_plan(local_registry, controls={"shift_labels": {"enabled": True}},
                           seeds={"model": [42], "control": [5]}))
    path = record.save(tmp_path / "r.json")
    _rewrite(path, lambda payload: payload["controls"]["shift_labels"]["folds"][0].pop("fold_id"))
    with pytest.raises(RecordError, match="malformed control block"):
        ResultRecord.load(path)


def test_a_controls_entry_that_is_not_a_mapping_is_refused_on_load(plain_record: ResultRecord, tmp_path: Path) -> None:
    path = plain_record.save(tmp_path / "r.json")
    _rewrite(path, lambda payload: payload.update(controls={"x": [1, 2]}))
    with pytest.raises(RecordError, match="malformed control block"):
        ResultRecord.load(path)


# Verify


def test_a_record_with_arms_and_a_diagnostic_verifies_and_a_changed_arm_fold_does_not(
    local_registry: Registry,
) -> None:
    _register(local_registry, "shift_labels", "count_rows")
    controls = {"shift_labels": {"enabled": True}, "count_rows": {"enabled": True}}
    record = execute(_plan(local_registry, controls=controls, seeds={"model": [42], "control": [5]}))
    report = verify_record(record, registry=local_registry)
    assert report.reproduced, report.explain()

    tampered = copy.deepcopy(record)
    fold = tampered.controls["shift_labels"]["folds"][0]
    predictions = np.asarray(fold.rows["y_pred"]).copy()
    predictions[0] = (predictions[0] + 1) % 3
    fold.rows = {**fold.rows, "y_pred": predictions}
    report = verify_record(tampered, registry=local_registry)
    assert not report.reproduced
    assert "control shift_labels" in report.explain() and "y_pred" in report.explain()


def test_a_changed_diagnostic_number_does_not_verify(local_registry: Registry) -> None:
    _register(local_registry, "count_rows")
    record = execute(_plan(local_registry, controls={"count_rows": {"enabled": True}}))
    tampered = copy.deepcopy(record)
    tampered.controls["count_rows"]["per_control_seed"]["None"]["width"] += 1
    report = verify_record(tampered, registry=local_registry)
    assert not report.reproduced
    assert "control count_rows" in report.explain() and "per_control_seed" in report.explain()


def test_a_missing_arm_fold_does_not_verify(local_registry: Registry) -> None:
    _register(local_registry, "shift_labels")
    record = execute(_plan(local_registry, controls={"shift_labels": {"enabled": True}},
                           seeds={"model": [42], "control": [5]}))
    tampered = copy.deepcopy(record)
    tampered.controls["shift_labels"]["folds"] = tampered.controls["shift_labels"]["folds"][1:]
    report = verify_record(tampered, registry=local_registry)
    assert not report.reproduced
    assert "control shift_labels" in report.explain()


# CLI


def test_the_cli_prints_one_line_per_control(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = synthetic_spec(controls={"recording_id_leak": {"enabled": True}})
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    assert main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("control ")]
    assert len(lines) == 1
    assert "recording_id_leak" in lines[0] and "diagnostic" in lines[0] and "chance" in lines[0]
