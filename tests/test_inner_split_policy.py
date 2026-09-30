"""Each protocol names its inner split rule in the spec, so the rule is part of the fingerprint.

The rule a protocol uses to carve a validation split out of a fold's training
rows used to live only in code, where changing it moved nothing but the source
digest. It is now the protocol parameter inner_split, tier 1 like the rest of
the protocol section, offering one value per protocol for now: the rule that
protocol already used. That value is also the parameter's legacy, so a record
written before the parameter existed stays comparable with a new one, and the
split itself is unchanged. verification_gallery makes no inner split and
offers no such parameter.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import SpecError
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY, Registry
from eegbench.runner import run
from eegbench.spec import compare, legacy_for_path, resolve_spec
from eegbench.spec.fingerprint import build_fingerprint

RULES = {
    "within_subject_cross_session": "session_by_seed",
    "cross_subject": "subjects_by_seed",
    "cross_subject_cross_day": "subjects_by_seed",
    "within_session": "last_trials",
}


def _index(n_subjects: int = 4, n_sessions: int = 3, n_trials: int = 5, per_trial: int = 2) -> EpochIndex:
    rows = [
        (subject, session, trial, trial % 2)
        for subject in range(1, n_subjects + 1)
        for session in range(1, n_sessions + 1)
        for trial in range(1, n_trials + 1)
        for _ in range(per_trial)
    ]
    columns = np.array(rows, dtype=np.int64)
    return EpochIndex(
        subject_id=columns[:, 0], session_id=columns[:, 1], trial_id=columns[:, 2], label=columns[:, 3],
        onset_sec=np.zeros(len(rows)), label_level=LabelLevel.TRIAL, fs=200.0, label_names=("a", "b"),
        hop_sec=1.0,
    )


def _old_rule(protocol_id: str, index: EpochIndex, train: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The inner split each protocol made before the rule was a parameter, transcribed."""
    if protocol_id == "within_subject_cross_session":
        held = np.isin(index.session_id[train], [np.random.RandomState(seed).choice(np.unique(index.session_id[train]))])
    elif protocol_id == "within_session":
        held = np.isin(index.trial_id[train], np.unique(index.trial_id[train])[-2:])
    else:
        chosen = np.random.RandomState(seed).choice(np.unique(index.subject_id[train]), size=1, replace=False)
        held = np.isin(index.subject_id[train], chosen)
    return train[~held], train[held]


@pytest.mark.parametrize("protocol_id", sorted(RULES))
def test_each_protocol_with_an_inner_split_names_its_rule_in_the_resolved_spec(protocol_id: str) -> None:
    resolved = resolve_spec(synthetic_spec(protocol={"id": protocol_id}))
    assert resolved.sections["protocol"]["inner_split"] == RULES[protocol_id]
    assert resolved.fingerprint.tiers["protocol.inner_split"] == 1


@pytest.mark.parametrize("protocol_id", sorted(RULES))
def test_the_only_rule_offered_is_the_one_the_protocol_used_before_and_it_is_the_legacy(protocol_id: str) -> None:
    component = REGISTRY.get("protocol", protocol_id)
    assert tuple(component.choices["inner_split"]) == (RULES[protocol_id],)
    assert component.defaults["inner_split"] == RULES[protocol_id]
    fields = {"protocol.id": protocol_id}
    assert legacy_for_path("protocol.inner_split", fields) == RULES[protocol_id]


@pytest.mark.parametrize("protocol_id", sorted(RULES))
def test_a_record_written_before_the_rule_was_declared_stays_comparable(protocol_id: str) -> None:
    new = resolve_spec(synthetic_spec(protocol={"id": protocol_id})).fingerprint
    old_fields = {path: value for path, value in new.fields.items() if path != "protocol.inner_split"}
    old = build_fingerprint(old_fields, {path: new.tiers[path] for path in old_fields})
    verdict = compare(old, new)
    assert verdict.comparable, verdict.explain()
    assert any("protocol.inner_split" in note for note in verdict.notes)


@pytest.mark.parametrize("protocol_id", sorted(RULES))
def test_a_rule_the_protocol_does_not_offer_is_refused(protocol_id: str) -> None:
    with pytest.raises(SpecError, match="inner_split"):
        resolve_spec(synthetic_spec(protocol={"id": protocol_id, "inner_split": "trials_by_seed"}))
    factory = REGISTRY.get("protocol", protocol_id).factory
    with pytest.raises(ValueError, match="inner_split"):
        factory(inner_split="trials_by_seed")


@pytest.mark.parametrize("protocol_id", sorted(RULES))
@pytest.mark.parametrize("seed", [0, 4, 42])
def test_the_declared_rule_splits_exactly_as_the_protocol_did_before(protocol_id: str, seed: int) -> None:
    index = _index()
    params: dict[str, Any] = {"test_trials": [5]} if protocol_id == "within_session" else {}
    protocol = REGISTRY.build("protocol", protocol_id, {**params, "inner_split": RULES[protocol_id]})
    for fold in protocol.split(index).folds:
        fit_rows, validation_rows = protocol.inner_split(index, fold.train, seed)
        expected_fit, expected_validation = _old_rule(protocol_id, index, fold.train, seed)
        np.testing.assert_array_equal(fit_rows, expected_fit)
        np.testing.assert_array_equal(validation_rows, expected_validation)


@pytest.mark.parametrize("protocol_id", sorted(RULES))
def test_the_plan_check_of_the_inner_split_follows_the_declared_rule_as_the_split_does(protocol_id: str) -> None:
    params: dict[str, Any] = {"test_trials": [5]} if protocol_id == "within_session" else {}
    protocol = REGISTRY.build("protocol", protocol_id, params)
    capabilities = REGISTRY.build("dataset", "synthetic", {}).capabilities(None)
    assert protocol.inner_split_problems(capabilities) == []
    # A rule added later reaches both through inner_split_rule; one neither knows is not silently checked
    # with the old rule's check.
    protocol.inner_split_rule = "a_later_rule"
    index = _index()
    with pytest.raises(KeyError, match="a_later_rule"):
        protocol.inner_split(index, np.arange(index.n_epochs), 0)
    with pytest.raises(KeyError, match="a_later_rule"):
        protocol.inner_split_problems(capabilities)


def test_verification_gallery_makes_no_inner_split_and_offers_no_rule() -> None:
    component = REGISTRY.get("protocol", "verification_gallery")
    assert "inner_split" not in component.defaults
    assert component.factory.supports_inner_split is False


def test_a_run_whose_estimator_asks_for_the_inner_split_gets_the_declared_rule(local_registry: Registry) -> None:
    seen: list[tuple[set[int], set[int], int]] = []

    class NeedsInner(RandomForestEstimator):
        id = "needs_inner_rule"
        is_stochastic = False
        needs_inner_split = True

        def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> Any:
            fit_rows, validation_rows = meta.inner_split()
            session_of = dict(zip(np.asarray(meta.train_rows).tolist(), np.asarray(meta.groups["session_id"]).tolist()))
            training_sessions = sorted(set(session_of.values()))
            held = int(np.random.RandomState(seed).choice(training_sessions))
            seen.append(({session_of[int(r)] for r in fit_rows}, {session_of[int(r)] for r in validation_rows}, held))
            return super().fit(x, y, meta, seed)

    local_registry.register("estimator", "needs_inner_rule", NeedsInner, defaults={"n_estimators": 3})
    spec = synthetic_spec(
        dataset={"n_subjects": 2, "n_sessions": 3, "n_trials": 4, "epochs_per_trial": 6},
        protocol={"id": "within_subject_cross_session", "exclude_trials": [2], "inner_split": "session_by_seed"},
        model={"id": "needs_inner_rule"},
    )
    record = run(resolve_spec(spec, registry=local_registry), registry=local_registry)
    assert record.spec["protocol"]["inner_split"] == "session_by_seed"
    assert len(seen) == len(record.folds) == 6
    for fit_sessions, validation_sessions, held in seen:
        assert validation_sessions == {held}
        assert fit_sessions and held not in fit_sessions
