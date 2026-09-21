"""The statistics layer: intervals, nulls, materiality and the decision rule.

All of it is computed from stored predictions, so the tests check two kinds
of property: that the numbers mean what the record says they mean (the interval
brackets the point estimate, the P-value never goes below its stated floor),
and that the whole thing is deterministic given its declared seeds.
"""
import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.compare_records import compare_records
from eegbench.errors import CapabilityError
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.tasks.classification import ClassificationTask

STATISTICS = {
    "subject_bootstrap": {"n": 300, "seed": 1},
    "label_permutation_null": {"n": 200, "seed": 2, "unit": "cell"},
    "materiality": {"minimum_effect": 0.05},
    "decision_rule": {"alpha": 0.05},
}


def _strong() -> dict:
    return synthetic_spec(dataset={"effect_size": 0.8, "n_subjects": 4}, statistics=STATISTICS)


def test_the_bootstrap_interval_brackets_the_point_estimate_and_says_it_is_a_lower_bound() -> None:
    record = run(resolve_spec(_strong()))
    low, high = record.statistics["subject_bootstrap"]["interval"]
    assert low <= record.summary["value"] <= high
    assert "lower bound" in record.statistics["subject_bootstrap"]["semantics"]


def test_statistics_are_deterministic_given_their_seeds() -> None:
    first = run(resolve_spec(_strong())).statistics
    second = run(resolve_spec(_strong())).statistics
    assert first == second


def test_the_null_reports_its_floor_and_a_strong_signal_reaches_it() -> None:
    null = run(resolve_spec(_strong())).statistics["label_permutation_null"]
    assert null["p_floor"] == pytest.approx(1 / 201)
    assert null["p_value"] >= null["p_floor"]
    assert null["p_value"] <= 0.05


def test_no_signal_does_not_reach_the_floor() -> None:
    spec = synthetic_spec(dataset={"effect_size": 0.0, "n_subjects": 4}, statistics=STATISTICS)
    null = run(resolve_spec(spec)).statistics["label_permutation_null"]
    assert null["p_value"] > null["p_floor"]


def test_materiality_and_the_decision_branch_are_filled_in_from_declared_rules() -> None:
    statistics = run(resolve_spec(_strong())).statistics
    assert statistics["materiality"]["reference_value"] == pytest.approx(1 / 3)
    assert statistics["materiality"]["material"] is True
    assert statistics["decision"]["branch"] == "significant and material"


def test_subject_flip_needs_two_classes() -> None:
    spec = synthetic_spec(statistics={"label_permutation_null": {"n": 10, "unit": "subject_flip"}})
    with pytest.raises(CapabilityError, match="two classes"):
        run(resolve_spec(spec))


def test_subject_flip_runs_on_a_binary_label_space() -> None:
    spec = synthetic_spec(
        task={"id": "classification", "label_space": {"zero": ["class0"], "other": ["class1", "class2"]}},
        statistics={"label_permutation_null": {"n": 50, "seed": 3, "unit": "subject_flip"}},
    )
    null = run(resolve_spec(spec)).statistics["label_permutation_null"]
    assert null["unit"] == "subject_flip"


def test_a_cell_permutation_cannot_move_a_session_level_label() -> None:
    assert ClassificationTask(scored_unit="session_mean").permutation_problems("cell")


def test_a_null_mean_reference_without_a_null_is_refused() -> None:
    spec = synthetic_spec(statistics={"materiality": {"minimum_effect": 0.01, "reference": "null_mean"}})
    with pytest.raises(CapabilityError, match="null_mean"):
        plan(resolve_spec(spec))


def test_label_permutation_is_refused_for_verification() -> None:
    from test_structure import _verification_spec

    spec = _verification_spec(statistics={"label_permutation_null": {"n": 10}})
    with pytest.raises(CapabilityError, match="verification"):
        plan(resolve_spec(spec))


@pytest.mark.parametrize("aggregation", ["pooled", "per_fold_mean"])
@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy"])
def test_the_weighted_metric_with_uniform_weights_is_the_reported_value(metric: str, aggregation: str) -> None:
    spec = synthetic_spec(task={"id": "classification", "metric": metric, "aggregation": aggregation})
    record = run(resolve_spec(spec))
    task = ClassificationTask(metric=metric, aggregation=aggregation)
    task.label_names = tuple(record.derived["label_names"])
    table = task.unit_table(record.folds)
    uniform = task.metric_under_weights(table, np.ones(len(table.subjects)))
    assert uniform == pytest.approx(record.summary["value"])
    doubled = task.metric_under_weights(table, np.full(len(table.subjects), 2.0))
    assert doubled == pytest.approx(uniform)


def test_verification_bootstraps_over_probe_subjects() -> None:
    from test_structure import _verification_spec

    record = run(resolve_spec(_verification_spec(statistics={"subject_bootstrap": {"n": 100, "seed": 0}})))
    low, high = record.statistics["subject_bootstrap"]["interval"]
    assert low <= record.summary["value"] <= high


def test_a_paired_comparison_is_offered_only_when_subjects_and_seeds_line_up() -> None:
    reference = run(resolve_spec(synthetic_spec()))
    other_baseline = run(resolve_spec(synthetic_spec(baseline={"id": "whole_session_z"})))
    report = compare_records([reference, other_baseline], names=["causal", "session_z"], paired_n=200)
    pair = report.pairs[0]
    assert pair.comparable
    assert pair.paired is not None
    assert pair.paired["interval"][0] <= pair.paired["difference"] <= pair.paired["interval"][1]

    other_seeds = run(resolve_spec(synthetic_spec(seeds={"model": [7]})))
    unpaired = compare_records([reference, other_seeds], paired_n=50).pairs[0]
    assert unpaired.paired is None
    assert "seed" in unpaired.paired_reason
