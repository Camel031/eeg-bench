"""Comparison guarantees: what the spec layer hashes, what records protect, and what comparisons refuse.

This file pins the behaviours that keep two numbers from being put side by side
when they answer different questions, and keeps a saved record from being
trusted after it was edited:

- the label space order is part of the question, and its two spellings agree;
- keys that collapse into one after normalisation, and out-of-range plain
  section values, are refused before anything runs;
- the pre-declared statistical rules are common ground, their counts and seeds
  are reproducibility;
- the registry refuses inconsistent or missing causal and fold_safe flags;
- fingerprints and result records refuse edits with RecordError;
- grouping and pairwise comparison agree, and record comparisons only report a
  difference or a paired interval when seeds and scored units line up;
- verifying a record without folds refuses to claim anything and does not rerun.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from conftest import synthetic_spec
from eegbench.compare_records import PairReport, compare_records
from eegbench.epochs import LabelLevel
from eegbench.errors import RecordError, SpecError
from eegbench.record import ResultRecord, content_digest
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import run
from eegbench.spec import compare, resolve_spec
from eegbench.spec.compare import group_by_common_ground
from eegbench.spec.fingerprint import Fingerprint, build_fingerprint
from eegbench.spec.yaml_io import load_yaml

GAP_FIELD = "task.balanced_accuracy_classes"
"""A field added after the first records were written; its default equals the old behaviour."""


def _small_spec(**sections: Any) -> dict[str, Any]:
    """The shared synthetic spec with a tiny forest and one job, sections replaced as given."""
    spec = synthetic_spec(**sections)
    spec["model"] = {"id": "random_forest", "n_estimators": 3}
    spec["execution"] = {**spec.get("execution", {}), "n_jobs": 1}
    return spec


def _classification(label_space: Any) -> dict[str, Any]:
    return {"id": "classification", "label_space": label_space}


def _only_pair(records: list[ResultRecord]) -> PairReport:
    report = compare_records(records, names=["left", "right"], paired_n=20)
    assert len(report.pairs) == 1
    return report.pairs[0]


def _without_gap_field(fingerprint: Fingerprint | dict[str, Any]) -> Fingerprint:
    """The fingerprint an older eegbench would have written, before GAP_FIELD existed."""
    payload = fingerprint.as_dict() if isinstance(fingerprint, Fingerprint) else fingerprint
    fields = dict(payload["fields"])
    tiers = dict(payload["tiers"])
    fields.pop(GAP_FIELD)
    tiers.pop(GAP_FIELD)
    return build_fingerprint(fields, tiers)


def _write_payload(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def record() -> ResultRecord:
    return run(resolve_spec(_small_spec()))


@pytest.fixture(scope="module")
def other_seed_record() -> ResultRecord:
    return run(resolve_spec(_small_spec(seeds={"model": [43]})))


@pytest.fixture(scope="module")
def unit_records() -> tuple[ResultRecord, ResultRecord]:
    """Two records comparable on exclusion (moved to tier 2) that score different units."""
    tiers = {"tiers": {"protocol.exclude_trials": 2}}
    excluded = run(resolve_spec(_small_spec(comparability=tiers)))
    included = run(resolve_spec(_small_spec(
        comparability=tiers, protocol={"id": "within_subject_cross_session", "exclude_trials": []},
    )))
    return excluded, included


@pytest.fixture()
def saved_payload(record: ResultRecord, tmp_path: Path) -> dict[str, Any]:
    text = record.save(tmp_path / "saved.json").read_text(encoding="utf-8")
    return json.loads(text)


# Label space


def test_a_label_space_written_in_two_orders_hashes_to_different_runs_and_experiments() -> None:
    forward = resolve_spec(_small_spec(task=_classification({"x": ["class0"], "y": ["class1", "class2"]})))
    backward = resolve_spec(_small_spec(task=_classification({"y": ["class1", "class2"], "x": ["class0"]})))
    assert forward.fingerprint.run != backward.fingerprint.run
    assert forward.fingerprint.experiment != backward.fingerprint.experiment


def test_compare_lists_a_reordered_label_space_as_a_common_ground_difference() -> None:
    forward = resolve_spec(_small_spec(task=_classification({"x": ["class0"], "y": ["class1", "class2"]})))
    backward = resolve_spec(_small_spec(task=_classification({"y": ["class1", "class2"], "x": ["class0"]})))
    verdict = compare(forward, backward)
    assert not verdict.comparable
    assert "task.label_space" in verdict.blocking_differences


def test_a_label_space_as_a_mapping_and_as_a_list_in_the_same_order_is_the_same_run() -> None:
    mapping = resolve_spec(_small_spec(task=_classification({"x": ["class0"], "y": ["class1", "class2"]})))
    pairs = resolve_spec(_small_spec(task=_classification([["x", ["class0"]], ["y", ["class1", "class2"]]])))
    assert mapping.fingerprint.run == pairs.fingerprint.run


# Keys and ranges


@pytest.mark.parametrize("text", ["1: a\n", "true: a\n"], ids=["integer_key", "boolean_key"])
def test_yaml_mapping_keys_that_are_not_strings_are_refused(text: str) -> None:
    with pytest.raises(SpecError, match="not a string"):
        load_yaml(text)


def test_resolve_spec_refuses_keys_that_collide_once_turned_into_strings() -> None:
    spec = _small_spec()
    spec["dataset"] = {**spec["dataset"], 1: 2, "1": 3}
    with pytest.raises(SpecError, match="already a key"):
        resolve_spec(spec)


@pytest.mark.parametrize(
    ("sections", "offending"),
    [
        ({"seeds": {"model": [42, 42]}}, "seeds.model"),
        ({"seeds": {"model": []}}, "seeds.model"),
        ({"statistics": {"subject_bootstrap": {"n": 0}}}, "subject_bootstrap.n"),
        ({"statistics": {"label_permutation_null": {"n": 0}}}, "label_permutation_null.n"),
        ({"statistics": {"subject_bootstrap": {"confidence": 1.0}}}, "confidence"),
        ({"statistics": {"decision_rule": {"alpha": 0}}}, "alpha"),
        ({"execution": {"n_jobs": 0}}, "n_jobs"),
    ],
    ids=["duplicate_model_seed", "empty_model_seeds", "bootstrap_n_zero", "null_n_zero",
         "confidence_one", "alpha_zero", "n_jobs_zero"],
)
def test_an_out_of_range_plain_section_value_is_refused_with_its_path(
    sections: dict[str, Any], offending: str
) -> None:
    spec = synthetic_spec(model={"id": "random_forest", "n_estimators": 3}, **sections)
    with pytest.raises(SpecError, match=offending):
        resolve_spec(spec)


# Tiers of the statistics layer


STATISTICS_RULES = {
    "materiality": {"minimum_effect": 0.02},
    "decision_rule": {"alpha": 0.05},
    "label_permutation_null": {"n": 10, "seed": 1, "unit": "cell"},
}


@pytest.mark.parametrize(
    "path",
    ["statistics.materiality.minimum_effect", "statistics.decision_rule.alpha",
     "statistics.label_permutation_null.unit"],
)
def test_a_pre_declared_statistical_rule_is_common_ground(path: str) -> None:
    spec = resolve_spec(_small_spec(statistics=STATISTICS_RULES))
    assert spec.fingerprint.tiers[path] == 1


@pytest.mark.parametrize(
    "path", ["statistics.label_permutation_null.n", "statistics.label_permutation_null.seed"]
)
def test_the_permutation_count_and_seed_are_reproducibility_fields(path: str) -> None:
    spec = resolve_spec(_small_spec(statistics=STATISTICS_RULES))
    assert spec.fingerprint.tiers[path] == 3


def test_moving_materiality_to_tier_3_is_refused() -> None:
    with pytest.raises(SpecError, match="tier 3"):
        resolve_spec(_small_spec(statistics=STATISTICS_RULES,
                                 comparability={"tiers": {"statistics.materiality": 3}}))


def test_moving_materiality_to_tier_2_makes_it_the_axis_under_test() -> None:
    spec = resolve_spec(_small_spec(statistics=STATISTICS_RULES,
                                    comparability={"tiers": {"statistics.materiality": 2}}))
    assert spec.fingerprint.tiers["statistics.materiality.minimum_effect"] == 2


# Registry


def test_a_class_attribute_flag_that_disagrees_with_its_registration_is_refused() -> None:
    class SaysNotCausal:
        causal = False
        fold_safe = True

        def __init__(self, **params: Any) -> None:
            self.params = params

    with pytest.raises(ValueError, match="declare the flag once"):
        Registry().register("baseline", "says_not_causal", SaysNotCausal, causal=True, fold_safe=True)


def test_an_unknown_component_kind_is_refused_at_registration() -> None:
    with pytest.raises(ValueError, match="unknown component kind"):
        Registry().register("augmenter", "noise", lambda **params: params)


@pytest.mark.parametrize(
    "flags", [{}, {"causal": True}, {"fold_safe": True}], ids=["neither", "causal_only", "fold_safe_only"]
)
def test_a_montage_that_does_not_declare_both_flags_is_refused_at_resolve(flags: dict[str, bool]) -> None:
    registry = REGISTRY.copy()
    registry.register("montage", "undeclared", lambda **params: params, **flags)
    with pytest.raises(SpecError, match="do not declare causal or fold_safe"):
        resolve_spec(_small_spec(montage={"id": "undeclared"}), registry=registry)


def test_a_montage_declaring_fold_safe_false_is_refused_at_resolve() -> None:
    registry = REGISTRY.copy()
    registry.register("montage", "leaky", lambda **params: params, causal=True, fold_safe=False)
    with pytest.raises(SpecError, match="fold_safe=False"):
        resolve_spec(_small_spec(montage={"id": "leaky"}), registry=registry)


# Fingerprints


def test_a_fingerprint_without_its_run_key_is_refused() -> None:
    payload = resolve_spec(_small_spec()).fingerprint.as_dict()
    del payload["run"]
    with pytest.raises(RecordError, match="missing run"):
        Fingerprint.from_dict(payload)


def test_a_fingerprint_with_an_edited_field_is_refused() -> None:
    payload = resolve_spec(_small_spec()).fingerprint.as_dict()
    payload["fields"]["model.n_estimators"] = 999
    with pytest.raises(RecordError, match="edited"):
        Fingerprint.from_dict(payload)


# Result records on disk


def test_loading_a_record_missing_a_required_key_raises_record_error_not_key_error(
    saved_payload: dict[str, Any], tmp_path: Path
) -> None:
    del saved_payload["folds"]
    del saved_payload["content_digest"]
    saved_payload["content_digest"] = content_digest(saved_payload)
    path = _write_payload(tmp_path / "missing.json", saved_payload)
    with pytest.raises(RecordError, match="missing folds"):
        ResultRecord.load(path)


def _edit_summary_value(payload: dict[str, Any]) -> None:
    payload["summary"]["value"] = 0.99


def _edit_one_prediction(payload: dict[str, Any]) -> None:
    payload["folds"][0]["rows"]["y_pred"][0] += 1


def _edit_the_spec(payload: dict[str, Any]) -> None:
    payload["spec"]["model"]["n_estimators"] = 777


@pytest.mark.parametrize(
    "edit", [_edit_summary_value, _edit_one_prediction, _edit_the_spec], ids=["summary_value", "y_pred", "spec"]
)
def test_an_edit_outside_the_fingerprint_is_detected_on_load(
    saved_payload: dict[str, Any], tmp_path: Path, edit: Any
) -> None:
    edit(saved_payload)
    path = _write_payload(tmp_path / "edited.json", saved_payload)
    with pytest.raises(RecordError, match="does not match its digest"):
        ResultRecord.load(path)


def _drop_one_tier(payload: dict[str, Any]) -> None:
    payload["fingerprint"]["tiers"].pop("model.n_estimators")


def _make_one_tier_non_numeric(payload: dict[str, Any]) -> None:
    payload["fingerprint"]["tiers"]["model.n_estimators"] = "two"


def _null_the_fingerprint(payload: dict[str, Any]) -> None:
    payload["fingerprint"] = None


@pytest.mark.parametrize(
    "edit", [_drop_one_tier, _make_one_tier_non_numeric, _null_the_fingerprint],
    ids=["tier_entry_removed", "tier_not_a_number", "fingerprint_null"],
)
def test_an_edit_that_corrupts_the_stored_fingerprint_raises_record_error(
    saved_payload: dict[str, Any], tmp_path: Path, edit: Any
) -> None:
    edit(saved_payload)
    path = _write_payload(tmp_path / "corrupted.json", saved_payload)
    with pytest.raises(RecordError):
        ResultRecord.load(path)


def test_a_record_edited_to_hold_a_bare_nan_raises_record_error(
    saved_payload: dict[str, Any], tmp_path: Path
) -> None:
    saved_payload["summary"]["value"] = float("nan")
    path = _write_payload(tmp_path / "nan.json", saved_payload)
    with pytest.raises(RecordError):
        ResultRecord.load(path)


def test_saving_a_record_to_an_existing_path_raises_record_error(record: ResultRecord, tmp_path: Path) -> None:
    path = record.save(tmp_path / "once.json")
    with pytest.raises(RecordError, match="already exists"):
        record.save(path)


def test_loading_a_file_that_is_not_json_raises_record_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RecordError, match="not a readable result record"):
        ResultRecord.load(path)


def test_loading_a_file_that_is_not_utf8_raises_record_error(tmp_path: Path) -> None:
    path = tmp_path / "binary.json"
    path.write_bytes(b"\xff\xfe\x00not text")
    with pytest.raises(RecordError, match="not a readable result record"):
        ResultRecord.load(path)


def test_a_saved_record_is_compact_json_without_indentation(record: ResultRecord, tmp_path: Path) -> None:
    text = record.save(tmp_path / "compact.json").read_text(encoding="utf-8")
    assert "\n" not in text
    assert text.startswith('{"schema_version":')


# Grouping and pairwise comparison agree


def test_grouping_puts_an_older_fingerprint_with_a_default_valued_gap_in_the_same_group() -> None:
    current = resolve_spec(_small_spec()).fingerprint
    older = _without_gap_field(current)
    assert compare(current, older).comparable
    assert group_by_common_ground([current, older]) == [[0, 1]]


def test_compare_records_calls_an_older_record_with_a_default_valued_gap_comparable(record: ResultRecord) -> None:
    older = copy.deepcopy(record)
    older.fingerprint = _without_gap_field(record.fingerprint).as_dict()
    report = compare_records([record, older], names=["current", "older"], paired_n=20)
    assert report.all_comparable, report.explain()


# Record comparison: seeds, hardware, folds, units


def test_different_model_seed_lists_give_no_headline_difference_and_a_seed_note(
    record: ResultRecord, other_seed_record: ResultRecord
) -> None:
    pair = _only_pair([record, other_seed_record])
    assert pair.difference is None
    assert pair.run_differences == {}
    assert any("seed" in note for note in pair.notes)


def test_different_model_seed_lists_give_no_paired_interval_and_a_seed_reason(
    record: ResultRecord, other_seed_record: ResultRecord
) -> None:
    pair = _only_pair([record, other_seed_record])
    assert pair.paired is None
    assert pair.paired_reason is not None and "seed" in pair.paired_reason


def test_records_from_different_hardware_carry_a_hardware_note(record: ResultRecord) -> None:
    moved = copy.deepcopy(record)
    moved.environment = {**record.environment, "hardware": {"machine": "elsewhere", "cpu_count": 1}}
    pair = _only_pair([record, moved])
    assert any("hardware" in note for note in pair.notes)


def test_a_record_without_folds_carries_a_note_in_its_pair(record: ResultRecord) -> None:
    empty = copy.deepcopy(record)
    empty.folds = []
    pair = _only_pair([record, empty])
    assert any("right holds no fold record" in note for note in pair.notes)


def test_records_that_score_different_units_give_no_paired_interval_and_say_why(
    unit_records: tuple[ResultRecord, ResultRecord]
) -> None:
    pair = _only_pair(list(unit_records))
    assert pair.comparable
    assert pair.paired is None
    assert pair.paired_reason is not None and "different units" in pair.paired_reason


# Verification


def test_verifying_a_record_without_folds_is_not_reproduced_and_does_not_rerun(
    record: ResultRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    import eegbench.verify

    def forbidden_rerun(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("verify_record reran a record that holds no folds")

    monkeypatch.setattr(eegbench.verify, "run", forbidden_rerun)
    empty = copy.deepcopy(record)
    empty.folds = []
    report = eegbench.verify.verify_record(empty)
    assert report.reproduced is False
    assert any("no fold record" in problem for problem in report.problems)


# Defaults


def test_a_spec_without_a_protocol_section_resolves_to_within_subject_cross_session() -> None:
    spec = _small_spec()
    del spec["protocol"]
    assert resolve_spec(spec).component_id("protocol") == "within_subject_cross_session"


def test_the_block_label_level_is_the_trial_level() -> None:
    assert LabelLevel("block") is LabelLevel.TRIAL
