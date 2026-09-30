"""The identification task ranks gallery subjects for every probe unit and reports top-k accuracy.

Guarantees pinned here: templates and probe units are formed exactly as the
verification task forms them (the score matrices agree bit for bit); a probe
unit is correct only when its true subject ranks within the top k with every
tie counted against it; the headline is the mean over runs of the fraction of
correct probe units, and the subject bootstrap reweights probe subjects the
way verification does; chance is k over the gallery size; label permutation
nulls, predictors, classification protocols and a k that every probe unit
would satisfy are refused before any recording is read.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eegbench.dashboard import build_payload
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.errors import CapabilityError, SpecError
from eegbench.protocols.verification_gallery import VerificationGallery
from eegbench.record import FoldMeta, FoldRecord, ResultRecord
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.tasks.identification import IdentificationTask, true_subject_rank

GALLERY = [1, 2, 3, 4]


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    for adapter in (SyntheticAdapter, SeedAdapter):
        monkeypatch.setattr(adapter, "iter_recordings", must_not_load)
        monkeypatch.setattr(adapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)
    monkeypatch.setattr(SeedAdapter, "_load_recording", must_not_load)


def _spec(task: dict[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "identification"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject", "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": GALLERY, "training_subjects": [5]},
        "task": task or {"id": "identification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


def _unit_record(
    subjects: list[int], correct: list[bool], seed: int, gallery: list[int], control_seed: int | None = None
) -> FoldRecord:
    n = len(subjects)
    return FoldRecord(
        fold_id="gallery",
        train={"n": 0, "subjects": []},
        test={"n": 0, "subjects": gallery},
        rows={
            "subject_id": np.array(subjects),
            "session_id": np.full(n, 2),
            "trial_id": np.ones(n, dtype=np.int64),
            "probe_index": np.arange(n),
            "score": np.zeros((n, len(gallery))),
            "rank": np.where(np.array(correct), 1, 2),
            "correct": np.array(correct),
        },
        effective_params={},
        fit_seconds=0.0,
        seed=seed,
        control_seed=control_seed,
        kind="identification",
    )


# Registration


def test_identification_is_a_registered_scorer_task_where_higher_is_better() -> None:
    task = REGISTRY.build("task", "identification", {})
    assert isinstance(task, IdentificationTask)
    assert (task.id, task.family, task.higher_is_better) == ("identification", "scorer", True)
    assert (task.enrol_session, task.probe_session, task.template_k, task.probe_k, task.k) == (1, 2, 0, 1, 1)
    assert task.metric == "rank1"
    assert IdentificationTask(k=3).metric == "top3"


# Ranking and the tie rule


def test_the_true_subject_rank_counts_every_tie_against_the_true_subject() -> None:
    scores = np.array([
        [0.9, 0.1, 0.5],
        [0.5, 0.5, 0.1],
        [0.2, 0.7, 0.7],
        [0.3, 0.2, 0.1],
    ])
    true_column = np.array([0, 0, 2, 2])
    rank = true_subject_rank(scores, true_column)
    assert rank.tolist() == [1, 2, 2, 3]
    assert (rank <= 1).tolist() == [True, False, False, False]
    assert (rank <= 2).tolist() == [True, True, True, False]


class _FlatFitted:
    def enrol(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float).reshape(len(x), -1).mean(axis=0, keepdims=True)

    def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        return np.zeros((len(probes), len(templates)))

    def effective_params(self) -> dict[str, Any]:
        return {"id": "flat_scorer"}


class FlatScorer:
    """A scorer that gives every template the same score."""

    id = "flat_scorer"
    family = "scorer"
    input_kind = "design"
    is_stochastic = False
    needs_inner_split = False

    def fit(self, x: np.ndarray, subject_ids: np.ndarray, meta: FoldMeta, seed: int) -> _FlatFitted:
        return _FlatFitted()


@pytest.mark.parametrize("k", [1, 3])
def test_a_scorer_that_ties_every_template_identifies_nobody(local_registry: Registry, k: int) -> None:
    local_registry.register("estimator", "flat_scorer", FlatScorer)
    spec = _spec({"id": "identification", "probe_k": 5, "k": k}, model={"id": "flat_scorer"})
    record = run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    rows = record.folds[0].rows
    assert np.all(rows["rank"] == len(GALLERY))
    assert not rows["correct"].any()
    assert record.summary["value"] == 0.0


# Formation of templates and probe units, and the metric


@pytest.fixture(scope="module")
def identified() -> ResultRecord:
    return run(resolve_spec(_spec()))


def test_identification_scores_the_same_probe_units_against_the_same_templates_as_verification(
    identified: ResultRecord,
) -> None:
    verification = run(resolve_spec(_spec({"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5})))
    pairs = verification.folds[0].rows
    rows = identified.folds[0].rows
    gallery = identified.folds[0].test["subjects"]
    assert gallery == verification.folds[0].test["subjects"] == GALLERY
    n = len(gallery)
    assert np.array_equal(rows["score"], pairs["score"].reshape(-1, n))
    assert np.array_equal(rows["subject_id"], pairs["subject_id"][::n])
    assert np.array_equal(rows["trial_id"], pairs["trial_id"][::n])
    assert np.array_equal(rows["probe_index"], pairs["probe_index"][::n])
    assert np.array_equal(pairs["claimed_subject"].reshape(-1, n), np.tile(gallery, (len(rows["subject_id"]), 1)))
    assert identified.folds[0].kind == "identification"


def test_rank1_is_the_fraction_of_probe_units_whose_true_subject_is_the_unique_top_score(
    identified: ResultRecord,
) -> None:
    fold = identified.folds[0]
    gallery = list(fold.test["subjects"])
    expected = []
    for subject, row in zip(fold.rows["subject_id"], fold.rows["score"]):
        best = max(row)
        winners = [gallery[j] for j, value in enumerate(row) if value == best]
        expected.append(winners == [int(subject)])
    assert fold.rows["correct"].tolist() == expected
    summary = identified.summary
    assert summary["metric"] == "rank1"
    assert summary["value"] == pytest.approx(float(np.mean(expected)))
    assert summary["value"] > 0.5
    assert summary["n_probe_units"] == len(expected) == 4 * (30 // 5)
    assert summary["gallery_size"] == 4


def test_top_k_counts_a_probe_unit_whose_true_subject_is_within_the_k_best(identified: ResultRecord) -> None:
    record = run(resolve_spec(_spec({"id": "identification", "enrol_session": 1, "probe_session": 2, "probe_k": 5, "k": 2})))
    rows = record.folds[0].rows
    assert np.array_equal(rows["score"], identified.folds[0].rows["score"])
    assert np.array_equal(rows["rank"], identified.folds[0].rows["rank"])
    assert np.array_equal(rows["correct"], rows["rank"] <= 2)
    assert record.summary["metric"] == "top2"
    assert record.summary["value"] >= identified.summary["value"]
    task = IdentificationTask(probe_k=5, k=2)
    assert task.chance_level(task.unit_table(record.folds)) == pytest.approx(2 / 4)


def test_chance_is_one_over_the_gallery_size(identified: ResultRecord) -> None:
    task = IdentificationTask(probe_k=5)
    assert task.chance_level(task.unit_table(identified.folds)) == pytest.approx(1 / 4)


def test_the_weighted_metric_is_the_mean_over_runs_of_the_probe_weighted_correct_fraction() -> None:
    gallery = [1, 2, 3]
    records = [
        _unit_record([1, 1, 2, 3], [True, False, True, True], seed=0, gallery=gallery),
        _unit_record([1, 2, 2, 3], [False, False, True, True], seed=1, gallery=gallery),
    ]
    task = IdentificationTask()
    table = task.unit_table(records)
    assert table.subjects.tolist() == [1, 2, 3]
    weights = np.array([2.0, 0.0, 1.0])
    run_a = (2 * 1 + 2 * 0 + 0 * 1 + 1 * 1) / (2 + 2 + 0 + 1)
    run_b = (2 * 0 + 0 * 0 + 0 * 1 + 1 * 1) / (2 + 0 + 0 + 1)
    assert task.metric_under_weights(table, weights) == pytest.approx((run_a + run_b) / 2)
    uniform = task.metric_under_weights(table, np.ones(3))
    assert uniform == pytest.approx((3 / 4 + 2 / 4) / 2)
    assert task.metric_under_weights(table, np.full(3, 2.0)) == pytest.approx(uniform)
    summary = task.summarise(records)
    assert summary["value"] == pytest.approx(uniform)
    assert summary["per_run"] == {"model=0": pytest.approx(3 / 4), "model=1": pytest.approx(2 / 4)}
    assert summary["per_seed"] == {"0": pytest.approx(3 / 4), "1": pytest.approx(2 / 4)}
    assert summary["n_runs"] == 2
    values = task.fold_values(records)
    assert [v["value"] for v in values] == [pytest.approx(3 / 4), pytest.approx(2 / 4)]
    assert [v["n_units"] for v in values] == [4, 4]
    assert [v["run"] for v in values] == ["model=0", "model=1"]


def test_unit_keys_are_unique_per_probe_unit_and_run() -> None:
    gallery = [1, 2]
    records = [
        _unit_record([1, 2], [True, True], seed=0, gallery=gallery, control_seed=1),
        _unit_record([1, 2], [True, False], seed=0, gallery=gallery, control_seed=2),
    ]
    keys = IdentificationTask().unit_table(records).extras["unit_keys"]
    assert len(set(keys.tolist())) == 4


def test_the_headline_is_the_mean_of_the_per_run_values_over_control_seeds() -> None:
    spec = _spec(
        controls={"clip_order_permutation": {"enabled": True, "calibration_trial": 1}},
        seeds={"model": [0], "control": [1, 2]},
        baseline={"id": "causal_running_mean", "reset": "per_session"},
    )
    summary = run(resolve_spec(spec)).summary
    assert summary["n_runs"] == 2
    assert summary["value"] == pytest.approx(np.mean(list(summary["per_run"].values())))
    assert "mean of the per-run" in summary["aggregation_note"]


def test_the_subject_bootstrap_and_materiality_use_the_task_metric_and_chance() -> None:
    spec = _spec(statistics={
        "subject_bootstrap": {"n": 50, "seed": 0},
        "materiality": {"minimum_effect": 0.1, "reference": "chance"},
    })
    record = run(resolve_spec(spec))
    low, high = record.statistics["subject_bootstrap"]["interval"]
    assert low <= record.summary["value"] <= high
    assert record.statistics["materiality"]["reference_value"] == pytest.approx(0.25)
    assert record.statistics["materiality"]["effect"] == pytest.approx(record.summary["value"] - 0.25)


def test_a_saved_identification_record_rebuilds_its_units_and_dashboard_entry(
    identified: ResultRecord, tmp_path: Path
) -> None:
    path = identified.save(tmp_path / "identification.json")
    loaded = ResultRecord.load(path)
    task = IdentificationTask(probe_k=5)
    before, after = task.unit_table(identified.folds), task.unit_table(loaded.folds)
    assert np.array_equal(before.extras["correct"], after.extras["correct"])
    assert np.array_equal(before.extras["unit_keys"], after.extras["unit_keys"])
    assert task.summarise(loaded.folds)["value"] == identified.summary["value"]
    entry = build_payload([(path, loaded)], sources=["records"], paired_n=10)["records"][0]
    assert entry["task"] == {"id": "identification", "family": "scorer", "metric": "rank1",
                             "higher_is_better": True, "chance": pytest.approx(0.25)}
    assert entry["folds"][0]["value"] == pytest.approx(identified.summary["value"])
    assert entry["folds"][0]["n_units"] == identified.summary["n_probe_units"]


# Refusals


def test_a_k_below_one_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="k must be at least 1"):
        resolve_spec(_spec({"id": "identification", "k": 0}))


def test_the_same_enrolment_and_probe_session_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="must differ"):
        resolve_spec(_spec({"id": "identification", "enrol_session": 2, "probe_session": 2}))


@pytest.mark.parametrize("k", [4, 7])
def test_a_k_every_probe_unit_would_satisfy_is_refused_before_loading(no_loading: None, k: int) -> None:
    spec = resolve_spec(_spec({"id": "identification", "probe_k": 5, "k": k}))
    with pytest.raises(CapabilityError, match=f"k={k}"):
        plan(spec)


class GalleryWithoutPlanCheck(VerificationGallery):
    """The gallery protocol without its gallery hook, so only the fold can see the gallery size."""

    id = "gallery_without_plan_check"
    gallery = None

    def check_capabilities(self, capabilities: Any) -> list[str]:
        return []


def test_a_k_every_probe_unit_would_satisfy_is_refused_in_the_fold_when_the_plan_cannot_see_the_gallery(
    local_registry: Registry,
) -> None:
    local_registry.register(
        "protocol", "gallery_without_plan_check", GalleryWithoutPlanCheck,
        defaults={"gallery_subjects": None, "training_subjects": [], "exclude_trials": []},
        types={"gallery_subjects": (list, type(None))},
    )
    spec = resolve_spec(
        _spec({"id": "identification", "probe_k": 5, "k": 4},
              protocol={"id": "gallery_without_plan_check", "gallery_subjects": GALLERY, "training_subjects": [5]}),
        registry=local_registry,
    )
    with pytest.raises(CapabilityError, match="k=4 would count every probe unit as identified"):
        run(spec, registry=local_registry)


def test_identification_with_a_predictor_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_spec(model={"id": "random_forest", "n_estimators": 5}))
    with pytest.raises(CapabilityError, match="identification needs a scorer"):
        plan(spec)


def test_identification_on_a_classification_protocol_is_refused_before_loading(no_loading: None) -> None:
    spec = resolve_spec(_spec(protocol={"id": "within_subject_cross_session"}))
    with pytest.raises(CapabilityError, match="identification needs a gallery protocol"):
        plan(spec)


def test_a_label_permutation_null_is_refused_for_identification(no_loading: None) -> None:
    spec = resolve_spec(_spec(statistics={"label_permutation_null": {"n": 10}}))
    with pytest.raises(CapabilityError, match="identification"):
        plan(spec)
    assert IdentificationTask().permutation_problems("cell")
