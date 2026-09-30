"""seeds.policy fills the seed lists a spec does not write, once, while the spec is resolved.

With seeds.policy daily or paper, a spec that writes no seeds.model gets the
model seeds the policy gives its estimator: one for a deterministic estimator,
and for a stochastic one five (daily) or twenty (paper) consecutive seeds from
42, or the counts the estimator declares in seed_budget. Control seeds, seven
or ten from 11, are filled only when an enabled control draws random numbers.
The filled lists are written into the resolved spec, so a saved spec always
carries its lists and is never expanded again, even after the policy's numbers
change; a written list wins over the policy, and the plan warns when the two
differ. The policy is kept in the resolved spec only when it is not explicit,
so specs and records that do not set it keep their resolved spec and keys.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import synthetic_spec
from eegbench.errors import SpecError
from eegbench.estimators.random_forest import RandomForestEstimator
from eegbench.record import ResultRecord
from eegbench.registry import Registry
from eegbench.runner import plan, run
from eegbench.spec import load_spec_file, resolve_spec
from eegbench.spec import resolve as resolve_module
from eegbench.verify import verify_record

GOLDEN = Path(__file__).parent / "golden"
FOREST = {"id": "random_forest", "n_estimators": 3}
CLIP_ORDER = {"clip_order_permutation": {"enabled": True}}
SINGLE_SEED_WARNING = "declares itself stochastic but only one model seed is given"


def _spec(seeds: dict[str, Any] | None, model: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    """A tiny synthetic spec; seeds None leaves the seeds section out."""
    spec = synthetic_spec(
        dataset={"n_subjects": 2, "n_trials": 4, "epochs_per_trial": 8}, model=dict(model or FOREST), **sections
    )
    if seeds is None:
        del spec["seeds"]
    else:
        spec["seeds"] = dict(seeds)
    return spec


def _seeds(spec: dict[str, Any], registry: Registry | None = None) -> dict[str, Any]:
    return resolve_spec(spec, registry=registry).section("seeds")


def _policy_warnings(warnings: list[str]) -> list[str]:
    return [warning for warning in warnings if "seeds.policy" in warning]


def test_a_spec_without_a_policy_resolves_exactly_as_before() -> None:
    for seeds in (None, {"model": [42]}, {"model": [3, 4], "control": [5]}):
        bare = resolve_spec(_spec(seeds))
        explicit = resolve_spec(_spec({**(seeds or {}), "policy": "explicit"}))
        assert "policy" not in bare.section("seeds")
        assert explicit.as_dict() == bare.as_dict()
        assert (explicit.fingerprint.experiment, explicit.fingerprint.run) == (
            bare.fingerprint.experiment, bare.fingerprint.run
        )
        assert not any(path.startswith("seeds.policy") for path in bare.fingerprint.fields)
    assert _seeds(_spec(None)) == {"model": [42], "control": None}


def test_the_golden_spec_resolves_to_the_seed_section_its_record_holds() -> None:
    record = json.loads((GOLDEN / "synthetic_tiny.json").read_text(encoding="utf-8"))
    assert load_spec_file(GOLDEN / "synthetic_tiny.yaml").sections["seeds"] == record["spec"]["seeds"]


@pytest.mark.parametrize(
    ("policy", "model", "expected"),
    [
        pytest.param("daily", FOREST, list(range(42, 47)), id="stochastic-daily"),
        pytest.param("paper", FOREST, list(range(42, 62)), id="stochastic-paper"),
        pytest.param("daily", {"id": "lda"}, [42], id="deterministic-daily"),
        pytest.param("paper", {"id": "lda"}, [42], id="deterministic-paper"),
        pytest.param("daily", {"id": "svm"}, [42], id="svm-without-probability"),
        pytest.param("daily", {"id": "svm", "probability": True}, list(range(42, 47)), id="svm-with-probability"),
    ],
)
def test_the_policy_fills_the_model_seeds_from_the_estimator_declaration(
    policy: str, model: dict[str, Any], expected: list[int]
) -> None:
    assert _seeds(_spec({"policy": policy}, model)) == {"model": expected, "control": None, "policy": policy}


def test_the_policy_reads_the_written_spec_before_the_default_model_seed_is_filled() -> None:
    # seeds.model defaults to [42]; were the default filled before the policy looked, nothing would expand.
    assert _seeds(_spec({"policy": "daily"}))["model"] == list(range(42, 47))
    assert _seeds(_spec({"policy": "daily", "control": None}))["model"] == list(range(42, 47))
    assert _seeds(_spec({"policy": "daily", "model": [42]}))["model"] == [42]


def test_resolving_a_resolved_spec_again_gives_the_same_spec_and_keys() -> None:
    for spec in (_spec({"policy": "daily"}), _spec({"policy": "paper"}, controls=CLIP_ORDER)):
        first = resolve_spec(spec)
        again = resolve_spec(first.as_dict())
        assert again.as_dict() == first.as_dict()
        assert (again.fingerprint.experiment, again.fingerprint.run) == (first.fingerprint.experiment, first.fingerprint.run)


def test_a_saved_spec_keeps_its_seeds_when_the_policy_numbers_change(monkeypatch: pytest.MonkeyPatch) -> None:
    saved = resolve_spec(_spec({"policy": "daily"})).as_dict()
    monkeypatch.setitem(resolve_module.POLICY_MODEL_SEED_COUNTS, "daily", 3)
    reread = resolve_spec(saved)
    assert reread.section("seeds")["model"] == list(range(42, 47))
    assert _seeds(_spec({"policy": "daily"}))["model"] == [42, 43, 44]
    warnings = _policy_warnings(plan(reread).warnings)
    assert len(warnings) == 1
    assert "[42, 43, 44, 45, 46]" in warnings[0] and "[42, 43, 44]" in warnings[0]


def test_a_written_list_wins_over_the_policy_and_the_plan_warns_when_they_differ() -> None:
    written = resolve_spec(_spec({"policy": "daily", "model": [7]}))
    assert written.section("seeds") == {"model": [7], "control": None, "policy": "daily"}
    warnings = plan(written).warnings
    assert len(_policy_warnings(warnings)) == 1
    assert "seeds.model [7]" in _policy_warnings(warnings)[0]
    assert not any(SINGLE_SEED_WARNING in warning for warning in warnings)

    matching = plan(resolve_spec(_spec({"policy": "daily", "model": list(range(42, 47))})))
    assert _policy_warnings(matching.warnings) == []


def test_the_single_seed_warning_stays_for_an_explicit_spec() -> None:
    warnings = plan(resolve_spec(_spec({"model": [42]}))).warnings
    assert any(SINGLE_SEED_WARNING in warning for warning in warnings)
    assert _policy_warnings(warnings) == []


def test_control_seeds_are_filled_only_when_an_enabled_control_draws_random_numbers() -> None:
    assert _seeds(_spec({"policy": "daily"}, controls=CLIP_ORDER))["control"] == list(range(11, 18))
    assert _seeds(_spec({"policy": "paper"}, controls=CLIP_ORDER))["control"] == list(range(11, 21))
    assert _seeds(_spec({"policy": "paper"}))["control"] is None
    disabled = {"clip_order_permutation": {"enabled": False}}
    assert _seeds(_spec({"policy": "paper"}, controls=disabled))["control"] is None


def test_a_control_arm_fills_the_control_seeds_and_draws_once_per_filled_seed() -> None:
    arm = {"random_labels": {"enabled": True}}
    resolved = resolve_spec(_spec({"policy": "daily"}, controls=arm))
    assert resolved.section("seeds")["control"] == list(range(11, 18))
    planned = plan(resolved)
    assert planned.control_seeds == (None,) and planned.arm_seeds == tuple(range(11, 18))
    assert not _policy_warnings(planned.warnings)
    assert _seeds(_spec({"policy": "paper"}, controls=arm))["control"] == list(range(11, 21))
    diagnostic = {"recording_id_leak": {"enabled": True}}
    assert _seeds(_spec({"policy": "paper"}, controls=diagnostic))["control"] is None


def test_a_written_control_list_wins_and_the_plan_warns_when_it_differs() -> None:
    written = resolve_spec(_spec({"policy": "daily", "control": [5]}, controls=CLIP_ORDER))
    assert written.section("seeds")["control"] == [5]
    assert written.section("seeds")["model"] == list(range(42, 47))
    warnings = _policy_warnings(plan(written).warnings)
    assert len(warnings) == 1 and "seeds.control [5]" in warnings[0]


def test_a_seed_written_inside_a_control_is_refused_unless_the_policy_is_explicit() -> None:
    inside = {"clip_order_permutation": {"enabled": True, "seed": 11}}
    for policy in ("daily", "paper"):
        with pytest.raises(SpecError, match="seeds.policy"):
            resolve_spec(_spec({"policy": policy}, controls=inside))
    assert _seeds(_spec({"policy": "explicit"}, controls=inside))["control"] == [11]


def test_an_estimator_declares_its_own_seed_budget(local_registry: Registry) -> None:
    class Budgeted(RandomForestEstimator):
        id = "budgeted"
        seed_budget = {"daily": 3}

    local_registry.register("estimator", "budgeted", Budgeted, defaults={"n_estimators": 3})
    model = {"id": "budgeted"}
    assert _seeds(_spec({"policy": "daily"}, model), local_registry)["model"] == [42, 43, 44]
    assert _seeds(_spec({"policy": "paper"}, model), local_registry)["model"] == list(range(42, 62))
    assert _seeds(_spec({"model": [42]}, model), local_registry)["model"] == [42]


@pytest.mark.parametrize(
    "budget",
    [
        pytest.param({"daily": 0}, id="zero"),
        pytest.param({"daily": 2.5}, id="fraction"),
        pytest.param({"daily": True}, id="boolean"),
        pytest.param({"weekly": 3}, id="unknown-policy"),
        pytest.param({"explicit": 3}, id="explicit"),
        pytest.param([3], id="not-a-mapping"),
    ],
)
def test_a_malformed_seed_budget_is_refused_while_resolving(local_registry: Registry, budget: Any) -> None:
    class Budgeted(RandomForestEstimator):
        id = "badly_budgeted"
        seed_budget = budget

    local_registry.register("estimator", "badly_budgeted", Budgeted, defaults={"n_estimators": 3})
    with pytest.raises(SpecError, match="seed_budget"):
        resolve_spec(_spec({"policy": "daily"}, {"id": "badly_budgeted"}), registry=local_registry)


def test_the_policy_is_a_tier_3_label_that_leaves_the_experiment_key_alone() -> None:
    daily = resolve_spec(_spec({"policy": "daily"}))
    listed = resolve_spec(_spec({"model": list(range(42, 47))}))
    assert daily.fingerprint.tiers["seeds.policy"] == 3
    assert daily.fingerprint.experiment == listed.fingerprint.experiment
    assert daily.fingerprint.run != listed.fingerprint.run


def test_an_unknown_policy_is_refused_while_resolving() -> None:
    with pytest.raises(SpecError, match="seeds.policy"):
        resolve_spec(_spec({"policy": "weekly"}))


def test_pair_seeds_are_never_filled_by_the_policy() -> None:
    spec: dict[str, Any] = {
        "run": {"name": "pair_policy"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 6,
                    "n_channels": 3, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject",
                    "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4], "training_subjects": [5]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "template_k": 3, "probe_k": 2,
                 "pairs": "sampled", "n_genuine_per_subject": 3, "n_impostor_per_subject": 5},
        "model": {"id": "cosine"},
        "seeds": {"policy": "paper"},
        "execution": {"n_jobs": 1},
    }
    with pytest.raises(SpecError, match="seeds.pair"):
        resolve_spec(spec)
    spec["seeds"] = {"policy": "paper", "pair": [0, 1]}
    assert resolve_spec(spec).section("seeds") == {"model": [42], "control": None, "pair": [0, 1], "policy": "paper"}


def test_a_policy_run_records_its_policy_and_reproduces_after_the_numbers_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = run(resolve_spec(_spec({"policy": "daily"})))
    assert record.derived["seed_policy"] == "daily"
    assert record.derived["model_seeds"] == list(range(42, 47))
    assert record.spec["seeds"] == {"model": list(range(42, 47)), "control": None, "policy": "daily"}
    saved = ResultRecord.load(record.save(tmp_path / "daily.json"))
    monkeypatch.setitem(resolve_module.POLICY_MODEL_SEED_COUNTS, "daily", 2)
    report = verify_record(saved)
    assert report.reproduced, report.explain()

    explicit = run(resolve_spec(_spec({"model": [42]})))
    assert "seed_policy" not in explicit.derived
    assert "policy" not in explicit.spec["seeds"]
