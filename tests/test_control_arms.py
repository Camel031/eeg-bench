"""Control arms: random labels and a same-rank random projection, each refitted beside the main run.

A control arm refits every fold of the main run with one thing changed and
stores the result beside it. random_labels refits on permuted training labels
(the permutation null's two units, cell per fold and subject_flip per draw)
and scores against the true labels; random_projection replaces the fold's pca
by a random orthonormal projection of the same rank. Each arm is compared with
the main run it is paired with, pair by pair (paired_runs_bootstrap), and
random_labels also reports a refitted-label P value. These tests pin the
numbers against independent computations, the refusals before loading, the
warnings, and that the main folds, summary and statistics do not move.
"""
from __future__ import annotations

import copy
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from conftest import synthetic_spec
from eegbench.cli import main
from eegbench.controls.base import arm_seed_sequence
from eegbench.controls.random_labels import RandomLabels
from eegbench.controls.random_projection import RandomProjection, haar_basis
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.estimators.fold_steps import PcaStep, StandardScalerStep
from eegbench.protocols.base import Fold
from eegbench.record import FoldRecord, ResultRecord
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.statistics import paired_runs_bootstrap, refit_null
from eegbench.verify import verify_record


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _classification() -> Any:
    return REGISTRY.build("task", "classification", REGISTRY.resolve_params("task", "classification", {}))


def _fold_record(
    fold_id: str, subject: int, truth: list[int], predicted: list[int], seed: int, control_seed: int | None
) -> FoldRecord:
    n = len(truth)
    return FoldRecord(
        fold_id=fold_id, train={"n": 10}, test={"n": n},
        rows={
            "subject_id": np.full(n, subject), "session_id": np.ones(n, dtype=np.int64),
            "trial_id": np.arange(n), "onset_sec": np.zeros(n), "y_true": np.array(truth),
            "y_pred": np.array(predicted), "score": None, "scored": np.ones(n, dtype=bool),
        },
        effective_params={}, fit_seconds=0.0, seed=seed, control_seed=control_seed,
    )


def _run_records(predicted: dict[int, list[int]], seed: int, control_seed: int | None) -> list[FoldRecord]:
    """One run over three subjects, each tested on the same four units with truth 0, 1, 0, 1."""
    return [
        _fold_record(f"f{subject}", subject, [0, 1, 0, 1], guesses, seed, control_seed)
        for subject, guesses in predicted.items()
    ]


def _accuracy(records: list[FoldRecord], weights: dict[int, float] | None = None) -> float:
    """Pooled accuracy with integer subject weights, computed directly."""
    correct = total = 0.0
    for record in records:
        w = 1.0 if weights is None else weights[int(record.rows["subject_id"][0])]
        correct += w * float(np.sum(record.rows["y_true"] == record.rows["y_pred"]))
        total += w * len(record.rows["y_true"])
    return correct / total if total else float("nan")


# paired_runs_bootstrap and refit_null


def test_on_one_draw_the_paired_mean_is_the_main_value_minus_the_arm_value() -> None:
    task = _classification()
    primary = _run_records({1: [0, 1, 0, 1], 2: [0, 1, 1, 1], 3: [1, 1, 0, 1]}, 42, None)
    arm = _run_records({1: [1, 1, 1, 1], 2: [0, 0, 0, 1], 3: [1, 0, 1, 0]}, 42, 5)
    paired = paired_runs_bootstrap(task, primary, arm, [((5, 42), (None, 42))])
    assert paired["mean"] == pytest.approx(task.summarise(primary)["value"] - task.summarise(arm)["value"])
    assert paired["per_draw"]["5"] == {
        "primary": pytest.approx(_accuracy(primary)), "arm": pytest.approx(_accuracy(arm)),
        "primary_minus_arm": pytest.approx(_accuracy(primary) - _accuracy(arm)),
    }
    assert paired["interval"] is None
    assert "primary minus arm" in paired["semantics"]


def test_the_paired_mean_averages_the_differences_of_defined_pairs_not_the_difference_of_the_means() -> None:
    task = _classification()
    primary = (
        _run_records({1: [0, 1, 0, 1], 2: [0, 1, 1, 1], 3: [0, 1, 0, 0]}, 42, 1)
        + _run_records({1: [1, 1, 1, 1], 2: [0, 0, 0, 0], 3: [1, 0, 1, 0]}, 42, 2)
    )
    arm_one = _run_records({1: [1, 1, 0, 1], 2: [1, 0, 1, 0], 3: [0, 0, 0, 0]}, 42, 1)
    arm_two = _run_records({1: [0, 1, 0, 1], 2: [0, 1, 0, 1], 3: [0, 1, 0, 1]}, 42, 2)
    for record in arm_two:
        record.rows = {**record.rows, "scored": np.zeros(4, dtype=bool)}
    paired = paired_runs_bootstrap(task, primary, arm_one + arm_two, [((1, 42), (1, 42)), ((2, 42), (2, 42))])
    main_one = _accuracy([r for r in primary if r.control_seed == 1])
    assert paired["mean"] == pytest.approx(main_one - _accuracy(arm_one))
    assert paired["n_pairs"] == 1
    assert paired["per_draw"]["2"] == {"primary": None, "arm": None, "primary_minus_arm": None}
    difference_of_means = task.summarise(primary)["value"] - task.summarise(arm_one)["value"]
    assert paired["mean"] != pytest.approx(difference_of_means)


def test_per_draw_values_average_the_pairs_of_a_draw_over_model_seeds() -> None:
    task = _classification()
    primary = (
        _run_records({1: [0, 1, 0, 1], 2: [0, 1, 1, 1]}, 1, None)
        + _run_records({1: [0, 0, 0, 1], 2: [1, 1, 1, 1]}, 2, None)
    )
    arm = (
        _run_records({1: [1, 1, 1, 1], 2: [0, 0, 0, 1]}, 1, 7)
        + _run_records({1: [0, 1, 0, 0], 2: [0, 1, 0, 1]}, 2, 7)
    )
    paired = paired_runs_bootstrap(task, primary, arm, [((7, 1), (None, 1)), ((7, 2), (None, 2))])
    differences = [
        _accuracy([r for r in primary if r.seed == m]) - _accuracy([r for r in arm if r.seed == m]) for m in (1, 2)
    ]
    assert paired["per_draw"]["7"]["primary_minus_arm"] == pytest.approx(np.mean(differences))
    assert paired["mean"] == pytest.approx(np.mean(differences))


def test_the_paired_interval_reweights_subjects_once_per_bootstrap_draw_for_every_pair() -> None:
    task = _classification()
    primary = _run_records({1: [0, 1, 0, 1], 2: [0, 1, 1, 1], 3: [1, 1, 0, 1]}, 42, None)
    arms = {
        5: _run_records({1: [1, 1, 1, 1], 2: [0, 0, 0, 1], 3: [1, 0, 1, 0]}, 42, 5),
        6: _run_records({1: [0, 1, 1, 1], 2: [0, 1, 0, 1], 3: [1, 1, 1, 0]}, 42, 6),
    }
    paired = paired_runs_bootstrap(
        task, primary, arms[5] + arms[6], [((5, 42), (None, 42)), ((6, 42), (None, 42))],
        n=200, seed=3, confidence=0.9,
    )
    rng = np.random.default_rng(3)
    draws = []
    for _ in range(200):
        counts = np.bincount(rng.integers(0, 3, size=3), minlength=3).astype(float)
        weights = {subject: counts[subject - 1] for subject in (1, 2, 3)}
        draws.append(np.mean([_accuracy(primary, weights) - _accuracy(arms[d], weights) for d in (5, 6)]))
    assert paired["interval"] == pytest.approx(list(np.quantile(draws, [0.05, 0.95])))
    assert (paired["n"], paired["seed"], paired["confidence"]) == (200, 3, 0.9)


def test_refit_null_counts_the_draws_at_least_as_good_as_their_main_run() -> None:
    per_draw = {
        "1": {"primary": 0.8, "arm": 0.5, "primary_minus_arm": 0.3},
        "2": {"primary": 0.8, "arm": 0.8, "primary_minus_arm": 0.0},
        "3": {"primary": 0.7, "arm": 0.9, "primary_minus_arm": -0.2},
        "4": {"primary": None, "arm": None, "primary_minus_arm": None},
    }
    higher = refit_null(per_draw, higher_is_better=True)
    assert (higher["n"], higher["not_worse"]) == (3, 2)
    assert higher["p_value"] == pytest.approx(3 / 4)
    assert higher["p_floor"] == pytest.approx(1 / 4)
    lower = refit_null(per_draw, higher_is_better=False)
    assert lower["not_worse"] == 2 and lower["p_value"] == pytest.approx(3 / 4)
    assert "decision_rule" in higher["semantics"]
    assert refit_null({}, higher_is_better=True)["p_value"] is None


# random_labels: the permutations


def _labelled_index(
    labels: dict[tuple[int, int], list[int]], epochs: int = 3, names: tuple[str, ...] = ("a", "b", "c")
) -> EpochIndex:
    """Recordings keyed by (subject, session), each trial t (from 1) labelled labels[key][t - 1]."""
    columns: dict[str, list[Any]] = {"subject": [], "session": [], "trial": [], "label": [], "onset": []}
    for (subject, session), trial_labels in labels.items():
        for trial, label in enumerate(trial_labels, start=1):
            for k in range(epochs):
                columns["subject"].append(subject)
                columns["session"].append(session)
                columns["trial"].append(trial)
                columns["label"].append(label)
                columns["onset"].append(float(k))
    return EpochIndex(
        subject_id=np.array(columns["subject"]), session_id=np.array(columns["session"]),
        trial_id=np.array(columns["trial"]), label=np.array(columns["label"]), onset_sec=np.array(columns["onset"]),
        label_level=LabelLevel.TRIAL, fs=100.0, label_names=names, hop_sec=1.0,
    )


def _fold(
    index: EpochIndex, train_cells: list[tuple[int, int]], test_cells: list[tuple[int, int]], fold_id: str = "f"
) -> Fold:
    def rows(cells: list[tuple[int, int]]) -> np.ndarray:
        mask = np.zeros(index.n_epochs, dtype=bool)
        for subject, session in cells:
            mask |= (index.subject_id == subject) & (index.session_id == session)
        return np.flatnonzero(mask)

    return Fold(fold_id, rows(train_cells), rows(test_cells))


LABELS = {(1, 1): [0, 1, 2, 0, 1, 1], (1, 2): [2, 2, 0, 1, 0, 1], (2, 1): [0, 0, 1, 2, 2, 1], (2, 2): [1, 0, 2, 0, 2, 1]}


def test_a_cell_permutation_keeps_each_cells_training_labels_and_is_constant_within_a_trial() -> None:
    index = _labelled_index(LABELS)
    fold = _fold(index, [(1, 1), (1, 2), (2, 1)], [(2, 2)])
    labels = RandomLabels(enabled=True, unit="cell").training_labels(index, fold, seed=5, fold_position=0)
    assert labels.shape == fold.train.shape and labels.dtype == np.int64
    moved = False
    for subject, session in [(1, 1), (1, 2), (2, 1)]:
        in_cell = (index.subject_id[fold.train] == subject) & (index.session_id[fold.train] == session)
        assert sorted(labels[in_cell]) == sorted(index.label[fold.train][in_cell])
        for trial in np.unique(index.trial_id[fold.train][in_cell]):
            assert len(np.unique(labels[in_cell & (index.trial_id[fold.train] == trial)])) == 1
        moved |= not np.array_equal(labels[in_cell], index.label[fold.train][in_cell])
    assert moved


def test_a_cell_permutation_is_the_trial_labels_permuted_by_the_fold_generator() -> None:
    index = _labelled_index(LABELS)
    fold = _fold(index, [(1, 1), (2, 2)], [(1, 2)])
    labels = RandomLabels(enabled=True, unit="cell").training_labels(index, fold, seed=9, fold_position=4)
    rng = np.random.default_rng(np.random.SeedSequence([9, zlib.crc32(b"random_labels"), 4]))
    for cell in [(1, 1), (2, 2)]:
        trial_labels = np.array(LABELS[cell])
        expected = trial_labels[rng.permutation(len(trial_labels))]
        in_cell = (index.subject_id[fold.train] == cell[0]) & (index.session_id[fold.train] == cell[1])
        assert np.array_equal(labels[in_cell][::3], expected)


def test_a_cell_permutation_depends_only_on_the_seed_and_the_fold_position() -> None:
    index = _labelled_index(LABELS)
    fold = _fold(index, [(1, 1), (1, 2), (2, 1)], [(2, 2)])
    control = RandomLabels(enabled=True, unit="cell")
    first = control.training_labels(index, fold, seed=5, fold_position=0)
    assert np.array_equal(first, RandomLabels(enabled=True).training_labels(index, fold, seed=5, fold_position=0))
    others = [control.training_labels(index, fold, seed=s, fold_position=p) for s, p in [(6, 0), (5, 1)]]
    assert all(not np.array_equal(first, other) for other in others)


def test_a_cell_whose_training_trials_share_one_label_leaves_the_fold_unchanged_and_is_warned() -> None:
    index = _labelled_index({(1, 1): [0, 0, 0], (1, 2): [1, 1, 1], (2, 1): [2, 0, 1]})
    control = RandomLabels(enabled=True, unit="cell")
    fold = _fold(index, [(1, 1), (1, 2)], [(2, 1)], fold_id="s01")
    labels = control.training_labels(index, fold, seed=3, fold_position=0)
    assert np.array_equal(labels, index.label[fold.train])
    fields = control.record_fields([])
    assert fields["assignments"]["3"]["s01"] == {"groups": 6, "changed": 0, "mixed_cells": 0}
    assert any("s01" in warning and "identity" in warning for warning in fields["warnings"])


def test_subject_flip_flips_whole_subjects_with_one_draw_for_every_fold() -> None:
    index = _labelled_index({(s, 1): [0, 1, 0, 1] for s in (1, 2, 3, 4)}, names=("a", "b"))
    control = RandomLabels(enabled=True, unit="subject_flip")
    flips = np.random.default_rng(np.random.SeedSequence([11, zlib.crc32(b"random_labels")])).integers(0, 2, size=4)
    for position, test_subject in enumerate((1, 2)):
        train_cells = [(s, 1) for s in (1, 2, 3, 4) if s != test_subject]
        fold = _fold(index, train_cells, [(test_subject, 1)])
        labels = control.training_labels(index, fold, seed=11, fold_position=position)
        truth = index.label[fold.train]
        flipped = flips[index.subject_id[fold.train] - 1].astype(bool)
        assert np.array_equal(labels, np.where(flipped, 1 - truth, truth))
    assert control.record_fields([])["assignments"]["11"] == [int(s) for s in np.flatnonzero(flips) + 1]


def test_subject_flip_leaves_a_draw_undefined_when_a_fold_would_train_on_one_class() -> None:
    index = _labelled_index({(s, 1): [s % 2] * 3 for s in (1, 2, 3)}, names=("a", "b"))
    control = RandomLabels(enabled=True, unit="subject_flip")
    fold = _fold(index, [(2, 1), (3, 1)], [(1, 1)])
    outcomes = {}
    for seed in range(12):
        flips = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(b"random_labels")])).integers(0, 2, 3)
        outcomes[seed] = (flips[1] != flips[2], control.training_labels(index, fold, seed=seed, fold_position=0))
    assert any(labels is None for _, labels in outcomes.values())
    assert all((labels is None) == same_class for same_class, labels in outcomes.values())


# random_labels: refused and warned before loading


def _spec(**sections: Any) -> dict[str, Any]:
    dataset = sections.pop("dataset", None)
    sections.setdefault("seeds", {"model": [42], "control": [1, 2, 3, 4, 5, 6, 7]})
    return synthetic_spec(dataset=dataset, **sections)


@pytest.mark.parametrize(
    ("sections", "message"),
    [
        (
            {"dataset": {"label_level": "session", "n_classes": 2}, "protocol": {"id": "cross_subject"},
             "controls": {"random_labels": {"enabled": True, "unit": "cell"}}},
            "random_labels unit 'cell' permutes labels",
        ),
        (
            {"dataset": {"label_level": "epoch"}, "controls": {"random_labels": {"enabled": True}}},
            "random_labels unit 'cell' would permute epoch labels",
        ),
        (
            {"protocol": {"id": "cross_subject"}, "controls": {"random_labels": {"enabled": True, "unit": "subject_flip"}}},
            "'subject_flip' is defined for two classes",
        ),
        (
            {"dataset": {"n_classes": 2}, "controls": {"random_labels": {"enabled": True, "unit": "subject_flip"}}},
            "random_labels unit subject_flip flips whole training subjects",
        ),
    ],
)
def test_random_labels_is_refused_before_loading_where_its_unit_is_not_defined(
    sections: dict[str, Any], message: str, no_loading: None
) -> None:
    with pytest.raises(CapabilityError, match=message):
        plan(resolve_spec(_spec(**sections)))


def test_random_labels_is_refused_for_a_scorer_task(no_loading: None) -> None:
    spec = {
        "run": {"name": "v"},
        "dataset": {"id": "synthetic", "n_subjects": 4, "n_sessions": 2, "n_trials": 2, "epochs_per_trial": 6,
                    "n_channels": 4, "label_level": "subject", "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3], "training_subjects": [4]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2},
        "model": {"id": "cosine"},
        "controls": {"random_labels": {"enabled": True}},
        "seeds": {"model": [0], "control": [1]},
    }
    with pytest.raises(CapabilityError, match="random_labels refits a predictor on permuted training labels"):
        plan(resolve_spec(spec))


def test_fewer_than_seven_draws_are_warned_about_the_p_value_floor(no_loading: None) -> None:
    p = plan(resolve_spec(_spec(controls={"random_labels": {"enabled": True}}, seeds={"model": [42], "control": [1, 2]})))
    assert any("random_labels" in w and "2 draw(s)" in w and "1/3" in w for w in p.warnings)
    p = plan(resolve_spec(_spec(controls={"random_labels": {"enabled": True}})))
    assert not any("random_labels" in w and "draw(s)" in w and "floor" in w for w in p.warnings)


def test_subject_flip_with_few_training_subjects_is_warned_before_loading(no_loading: None) -> None:
    p = plan(resolve_spec(_spec(
        dataset={"n_subjects": 4, "n_classes": 2, "label_level": "subject"}, protocol={"id": "cross_subject"},
        controls={"random_labels": {"enabled": True, "unit": "subject_flip"}},
    )))
    assert any("subject_flip" in w and "3 training subject(s)" in w for w in p.warnings)


# random_labels: runs


@pytest.fixture(scope="module")
def plain_record() -> ResultRecord:
    return run(resolve_spec(synthetic_spec(statistics={"subject_bootstrap": {"n": 50, "seed": 4}})))


@pytest.fixture(scope="module")
def labels_record() -> ResultRecord:
    spec = synthetic_spec(
        controls={"random_labels": {"enabled": True}}, seeds={"model": [42], "control": [5, 6]},
        statistics={"subject_bootstrap": {"n": 50, "seed": 4}},
    )
    return run(resolve_spec(spec))


def test_a_random_labels_arm_leaves_the_main_result_untouched(
    plain_record: ResultRecord, labels_record: ResultRecord
) -> None:
    assert [f.to_json()["rows"] for f in labels_record.folds] == [f.to_json()["rows"] for f in plain_record.folds]
    assert labels_record.summary == plain_record.summary
    assert labels_record.statistics == plain_record.statistics


def test_a_random_labels_arm_scores_the_true_labels_and_records_its_block(
    plain_record: ResultRecord, labels_record: ResultRecord
) -> None:
    block = labels_record.controls["random_labels"]
    assert block["application_point"] == "labels" and block["unit"] == "cell"
    assert block["draws"] == [5, 6] and block["undefined_draws"] == []
    truth = {fold.fold_id: np.asarray(fold.rows["y_true"]) for fold in plain_record.folds}
    assert all(np.array_equal(fold.rows["y_true"], truth[fold.fold_id]) for fold in block["folds"])
    assert set(block["assignments"]) == {"5", "6"}
    assert set(block["assignments"]["5"]) == set(truth)


def test_the_paired_block_compares_every_draw_with_the_one_main_run(labels_record: ResultRecord) -> None:
    block = labels_record.controls["random_labels"]
    params = {key: value for key, value in labels_record.spec["task"].items() if key != "id"}
    task = REGISTRY.build("task", "classification", params)
    main_value = labels_record.summary["value"]
    for draw in (5, 6):
        arm_value = task.summarise([f for f in block["folds"] if f.control_seed == draw])["value"]
        entry = block["paired"]["per_draw"][str(draw)]
        assert entry["primary"] == pytest.approx(main_value) and entry["arm"] == pytest.approx(arm_value)
    differences = [block["paired"]["per_draw"][d]["primary_minus_arm"] for d in ("5", "6")]
    assert block["paired"]["mean"] == pytest.approx(np.mean(differences))
    assert block["paired"]["n"] == 50 and block["paired"]["seed"] == 4
    low, high = block["paired"]["interval"]
    assert low <= high
    null = block["refit_null"]
    assert null["n"] == 2 and null["p_floor"] == pytest.approx(1 / 3)
    not_worse = sum(1 for d in ("5", "6") if block["paired"]["per_draw"][d]["arm"] >= main_value)
    assert null["p_value"] == pytest.approx((1 + not_worse) / 3)


def test_the_cell_permutation_is_the_same_with_and_without_a_streaming_order_control() -> None:
    controls = {"random_labels": {"enabled": True}}
    alone = run(resolve_spec(synthetic_spec(controls=controls, seeds={"model": [42], "control": [11]})))
    with_layout = run(resolve_spec(synthetic_spec(
        controls={**controls, "clip_order_permutation": {"enabled": True}}, seeds={"model": [42], "control": [11]},
    )))
    first = alone.controls["random_labels"]
    second = with_layout.controls["random_labels"]
    assert first["assignments"] == second["assignments"]
    assert second["paired"]["per_draw"]["11"]["primary"] == pytest.approx(with_layout.summary["value"])


def test_under_a_layout_control_each_draw_is_paired_with_the_main_run_of_its_own_control_seed() -> None:
    record = run(resolve_spec(synthetic_spec(
        controls={"random_labels": {"enabled": True}, "clip_order_permutation": {"enabled": True}},
        seeds={"model": [42, 43], "control": [7, 8]},
    )))
    block = record.controls["random_labels"]
    task = REGISTRY.build("task", "classification", {k: v for k, v in record.spec["task"].items() if k != "id"})
    primaries = {}
    for draw in (7, 8):
        main = task.summarise([fold for fold in record.folds if fold.control_seed == draw])["value"]
        arm = task.summarise([fold for fold in block["folds"] if fold.control_seed == draw])["value"]
        entry = block["paired"]["per_draw"][str(draw)]
        assert entry["primary"] == pytest.approx(main) and entry["arm"] == pytest.approx(arm)
        assert entry["primary_minus_arm"] == pytest.approx(main - arm)
        primaries[draw] = main
    assert primaries[7] != pytest.approx(primaries[8]), "the two control seeds' main runs must differ to tell them apart"
    assert block["paired"]["mean"] == pytest.approx(
        np.mean([block["paired"]["per_draw"][d]["primary_minus_arm"] for d in ("7", "8")])
    )


def test_without_a_subject_bootstrap_the_paired_block_has_no_interval() -> None:
    record = run(resolve_spec(synthetic_spec(
        controls={"random_labels": {"enabled": True}}, seeds={"model": [42], "control": [5]},
    )))
    paired = record.controls["random_labels"]["paired"]
    assert paired["interval"] is None and "n" not in paired


def test_a_within_session_fold_never_trains_on_one_class_under_the_cell_unit() -> None:
    spec = synthetic_spec(
        smoother={"id": "none"}, baseline={"id": "none"}, assembly={"id": "flatten"},
        protocol={"id": "within_session", "test_trials": [5, 6]},
        controls={"random_labels": {"enabled": True}}, seeds={"model": [42], "control": [1, 2, 3]},
    )
    block = run(resolve_spec(spec)).controls["random_labels"]
    assert block["undefined_draws"] == [] and len(block["folds"]) == 3 * 6


def test_subject_flip_on_four_subjects_leaves_one_draw_undefined_and_fits_the_others() -> None:
    spec = synthetic_spec(
        dataset={"n_subjects": 4, "n_classes": 2, "label_level": "subject"}, protocol={"id": "cross_subject"},
        controls={"random_labels": {"enabled": True, "unit": "subject_flip"}},
        seeds={"model": [42], "control": [2, 3, 4, 6]},
    )
    record = run(resolve_spec(spec))
    block = record.controls["random_labels"]
    labels = {s: (s - 1) % 2 for s in (1, 2, 3, 4)}
    expected = []
    for draw in (2, 3, 4, 6):
        flips = np.random.default_rng(np.random.SeedSequence([draw, zlib.crc32(b"random_labels")])).integers(0, 2, 4)
        flipped = {s: labels[s] ^ int(flips[s - 1]) for s in labels}
        if any(len({flipped[s] for s in labels if s != test}) < 2 for test in labels):
            expected.append(draw)
    assert block["undefined_draws"] == expected
    assert len(expected) == 1
    assert {fold.control_seed for fold in block["folds"]} == {2, 3, 4, 6} - set(expected)
    assert block["paired"]["per_draw"][str(expected[0])]["primary_minus_arm"] is None
    assert block["refit_null"]["n"] == 3


def test_without_a_planning_skeleton_the_few_subjects_warning_comes_from_the_real_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import eegbench.runner as runner_module

    monkeypatch.setattr(runner_module, "MAX_SKELETON_ROWS", 1)
    spec = synthetic_spec(
        dataset={"n_subjects": 4, "n_classes": 2, "label_level": "subject"}, protocol={"id": "cross_subject"},
        controls={"random_labels": {"enabled": True, "unit": "subject_flip"}}, seeds={"model": [42], "control": [3]},
    )
    p = plan(resolve_spec(spec))
    assert not p.skeleton_split
    assert not any("training subject(s)" in warning for warning in p.warnings)
    record = runner_module.execute(p)
    assert sum("3 training subject(s)" in warning for warning in record.warnings) == 1


class _LabelsOnSkippedEpochsOnly:
    """A labels arm whose labels differ only on the epochs the coverage rule drops from training."""

    id = "labels_on_skipped_epochs"
    application_point = "labels"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    def training_labels(self, index: EpochIndex, fold: Fold, seed: int, fold_position: int) -> np.ndarray:
        return np.where(index.onset_sec[fold.train] < 2.0, 1, 0).astype(np.int64)


def test_arm_labels_that_leave_the_coverage_kept_training_rows_one_class_make_the_draw_undefined() -> None:
    registry = REGISTRY.copy()
    registry.register("control", "labels_on_skipped_epochs", _LabelsOnSkippedEpochsOnly,
                      defaults={"enabled": False}, uses_seed=True)
    spec = synthetic_spec(controls={"labels_on_skipped_epochs": {"enabled": True}}, seeds={"model": [42], "control": [1]})
    record = run(resolve_spec(spec, registry=registry), registry=registry)
    block = record.controls["labels_on_skipped_epochs"]
    assert block["undefined_draws"] == [1] and block["folds"] == []
    assert block["paired"]["per_draw"] == {"1": {"primary": None, "arm": None, "primary_minus_arm": None}}


def test_a_random_labels_record_round_trips_and_verifies(labels_record: ResultRecord, tmp_path: Path) -> None:
    loaded = ResultRecord.load(labels_record.save(tmp_path / "r.json"))
    assert loaded.controls["random_labels"]["paired"] == labels_record.controls["random_labels"]["paired"]
    report = verify_record(loaded)
    assert report.reproduced, report.explain()
    tampered = copy.deepcopy(loaded)
    tampered.controls["random_labels"]["refit_null"]["p_value"] = 0.01
    assert "refit_null" in verify_record(tampered).explain()


# random_projection


def test_pca_declares_that_it_sets_the_design_rank() -> None:
    assert PcaStep.sets_rank is True
    assert not getattr(StandardScalerStep, "sets_rank", False)


def test_the_haar_basis_is_orthonormal_with_the_sign_of_r_fixed() -> None:
    q = haar_basis(np.random.default_rng(3), 7, 4)
    assert np.allclose(q.T @ q, np.eye(4), atol=1e-12)
    g = np.random.default_rng(3).standard_normal((7, 4))
    reduced, r = np.linalg.qr(g)
    assert np.allclose(q, reduced * np.sign(np.diag(r)), atol=1e-12)
    assert np.all(np.diag(q.T @ g) > 0)


@pytest.mark.parametrize("whiten", [False, True])
def test_the_projection_centres_on_the_training_mean_at_the_rank_the_pca_would_keep(whiten: bool) -> None:
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(40, 9)) @ rng.normal(size=(9, 9))
    x_test = rng.normal(size=(5, 9))
    inner = PcaStep(n_components=0.9, whiten=whiten)
    rank = int(inner.fit(x_train).model.n_components_)
    sequence = arm_seed_sequence(5, "random_projection", 2)
    fitted = RandomProjection(enabled=True).fold_step(inner, sequence).fit(x_train)
    q = haar_basis(np.random.default_rng(np.random.SeedSequence([5, zlib.crc32(b"random_projection"), 2])), 9, rank)
    expected = (x_test - x_train.mean(axis=0)) @ q
    if whiten:
        expected = expected / ((x_train - x_train.mean(axis=0)) @ q).std(axis=0, ddof=1)
    assert fitted.transform(x_test).shape == (5, rank)
    assert np.allclose(fitted.transform(x_test), expected, atol=1e-12)
    params = fitted.effective_params()
    assert params["id"] == "random_projection" and params["replaces"] == "pca"
    assert (params["rank"], params["input_width"], params["whiten"]) == (rank, 9, whiten)


def test_the_projection_is_the_same_for_every_model_seed_of_a_draw_and_fold() -> None:
    x = np.random.default_rng(1).normal(size=(30, 6))
    step = RandomProjection(enabled=True).fold_step(PcaStep(n_components=3), arm_seed_sequence(4, "random_projection", 0))
    assert np.array_equal(step.fit(x).transform(x), step.fit(x).transform(x))
    other = RandomProjection(enabled=True).fold_step(PcaStep(n_components=3), arm_seed_sequence(4, "random_projection", 1))
    assert not np.allclose(other.fit(x).transform(x), step.fit(x).transform(x))


def test_the_projection_replaces_the_last_step_that_sets_the_rank() -> None:
    control = RandomProjection(enabled=True)
    assert control.match([StandardScalerStep(), PcaStep(), StandardScalerStep()]) == 1
    assert control.match([PcaStep(n_components=5), PcaStep(n_components=3)]) == 1
    assert control.match([StandardScalerStep()]) is None


def test_random_projection_without_a_rank_setting_step_is_refused_before_loading(no_loading: None) -> None:
    spec = _spec(controls={"random_projection": {"enabled": True}}, preprocessing=[{"id": "standard_scaler"}])
    with pytest.raises(CapabilityError, match="random_projection replaces the preprocessing step that sets"):
        plan(resolve_spec(spec))


def test_random_projection_with_a_waveform_estimator_asks_for_a_design_matrix_estimator(no_loading: None) -> None:
    pytest.importorskip("torch")
    spec = _spec(model={"id": "eegnet"}, controls={"random_projection": {"enabled": True}})
    with pytest.raises(CapabilityError) as refused:
        plan(resolve_spec(spec))
    message = str(refused.value)
    assert "random_projection needs an estimator that reads the design matrix" in message
    assert "estimator 'eegnet' reads waveform" in message and "rank-setting preprocessing step" in message
    assert "add a pca step" not in message


def test_random_projection_on_a_pca_that_keeps_every_column_is_refused_before_loading(no_loading: None) -> None:
    width = plan(resolve_spec(_spec())).expected_width
    spec = _spec(controls={"random_projection": {"enabled": True}}, preprocessing=[{"id": "pca", "n_components": width}])
    with pytest.raises(CapabilityError, match="a rotation, not a reduction"):
        plan(resolve_spec(spec))


@pytest.fixture(scope="module")
def projection_record() -> ResultRecord:
    spec = synthetic_spec(
        controls={"random_projection": {"enabled": True}}, preprocessing=[{"id": "pca", "n_components": 0.9}],
        seeds={"model": [42], "control": [5, 6]},
    )
    return run(resolve_spec(spec))


def test_the_projection_arm_keeps_each_folds_pca_rank(projection_record: ResultRecord) -> None:
    block = projection_record.controls["random_projection"]
    assert block["application_point"] == "design" and block["replaces"] == "pca"
    main_ranks = {
        fold.fold_id: fold.effective_params["preprocessing"][0]["n_components_fitted"] for fold in projection_record.folds
    }
    assert block["ranks"] == {"5": main_ranks, "6": main_ranks}
    for fold in block["folds"]:
        assert fold.effective_params["preprocessing"][0]["rank"] == main_ranks[fold.fold_id]
    assert set(block["paired"]["per_draw"]) == {"5", "6"}
    assert "refit_null" not in block and "warnings" not in block


def test_a_projection_that_keeps_every_column_is_warned_in_its_block() -> None:
    spec = synthetic_spec(
        assembly={"id": "flatten"}, controls={"random_projection": {"enabled": True}},
        preprocessing=[{"id": "pca", "n_components": None}], seeds={"model": [42], "control": [5]},
    )
    record = run(resolve_spec(spec))
    warnings = record.controls["random_projection"]["warnings"]
    assert warnings and "rotation" in warnings[0]
    assert any("rotation" in warning for warning in record.warnings)


# CLI


def test_the_cli_line_of_an_arm_gives_the_paired_difference_and_the_refit_p_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = synthetic_spec(controls={"random_labels": {"enabled": True}}, seeds={"model": [42], "control": [5]})
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    assert main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("control ")]
    assert len(lines) == 1
    assert "random_labels (labels)" in lines[0] and "primary minus arm" in lines[0] and "refit P" in lines[0]


# Dashboard payload


def test_the_dashboard_payload_carries_each_control_block_without_its_folds(
    plain_record: ResultRecord, labels_record: ResultRecord, tmp_path: Path
) -> None:
    from eegbench.dashboard import build_payload

    loaded = [(tmp_path / "plain.json", plain_record), (tmp_path / "labels.json", labels_record)]
    payload = build_payload(loaded, paired_n=20)
    plain, labels = payload["records"]
    assert plain["controls"] == {}
    block = labels["controls"]["random_labels"]
    assert "folds" not in block
    assert block["paired"]["per_draw"]["5"]["primary_minus_arm"] == pytest.approx(
        labels_record.controls["random_labels"]["paired"]["per_draw"]["5"]["primary_minus_arm"]
    )
    assert block["refit_null"]["p_floor"] == pytest.approx(1 / 3)
    assert block["unit"] == "cell" and block["application_point"] == "labels"
