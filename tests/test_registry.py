"""A component registry that refuses silent typos.

Every swappable piece is named in a spec and looked up here. The two failures
worth catching at lookup time are a name that does not exist and a parameter
name that does not exist, because both of them otherwise surface as a number
that looks fine.
"""
import pytest

from eegbench.registry import Registry


def test_lookup_of_unknown_id_lists_what_is_available() -> None:
    registry = Registry()
    registry.register("smoother", "kalman_local_level", lambda **kw: kw, defaults={"alpha": 0.05})
    registry.register("smoother", "none", lambda **kw: kw)

    with pytest.raises(KeyError) as excinfo:
        registry.get("smoother", "kalmen_local_level")
    message = str(excinfo.value)
    assert "kalmen_local_level" in message
    assert "kalman_local_level" in message
    assert "none" in message


def test_lookup_of_unknown_kind_is_distinguishable_from_unknown_id() -> None:
    registry = Registry()
    with pytest.raises(KeyError, match="smoother"):
        registry.get("smoother", "anything")


def test_resolving_params_fills_declared_defaults() -> None:
    registry = Registry()
    registry.register(
        "smoother", "kalman_local_level", lambda **kw: kw,
        defaults={"alpha": 0.05, "reset": "per_trial"},
    )
    resolved = registry.resolve_params("smoother", "kalman_local_level", {"alpha": 0.02})
    assert resolved == {"alpha": 0.02, "reset": "per_trial"}


def test_resolving_params_rejects_a_name_the_component_does_not_declare() -> None:
    registry = Registry()
    registry.register("smoother", "kalman_local_level", lambda **kw: kw, defaults={"alpha": 0.05})
    with pytest.raises(ValueError) as excinfo:
        registry.resolve_params("smoother", "kalman_local_level", {"alpha": 0.05, "gain": 0.5})
    message = str(excinfo.value)
    assert "gain" in message
    assert "alpha" in message


def test_registering_the_same_id_twice_is_refused() -> None:
    registry = Registry()
    registry.register("smoother", "none", lambda **kw: kw)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("smoother", "none", lambda **kw: kw)


def test_representation_components_carry_causal_and_fold_safe_flags() -> None:
    """The two flags are independent, so a component declares both separately."""
    registry = Registry()
    registry.register(
        "baseline", "whole_session_z", lambda **kw: kw, causal=False, fold_safe=True
    )
    registry.register(
        "baseline", "causal_running_mean", lambda **kw: kw, causal=True, fold_safe=True
    )
    assert registry.get("baseline", "whole_session_z").causal is False
    assert registry.get("baseline", "whole_session_z").fold_safe is True
    assert registry.get("baseline", "causal_running_mean").causal is True


def test_build_constructs_the_component_with_resolved_params() -> None:
    registry = Registry()
    registry.register("smoother", "ewma", lambda **kw: ("ewma", kw), defaults={"half_life": 8.0})
    assert registry.build("smoother", "ewma", {}) == ("ewma", {"half_life": 8.0})


def test_parameter_and_choice_descriptions_are_kept_with_the_component() -> None:
    registry = Registry()
    component = registry.register(
        "smoother", "kalman_local_level", lambda **kw: kw,
        defaults={"alpha": 0.05, "reset": "per_trial"},
        choices={"reset": ("per_trial", "per_session")},
        docs={"alpha": "Steady-state gain.", "reset": "Where the filter restarts."},
        choice_docs={"reset": {"per_trial": "At every trial.", "per_session": "Once per recording."}},
    )
    assert component.docs["alpha"] == "Steady-state gain."
    assert component.choice_docs["reset"]["per_session"] == "Once per recording."


def test_a_description_of_an_undeclared_parameter_is_refused() -> None:
    registry = Registry()
    with pytest.raises(ValueError, match="gain"):
        registry.register(
            "smoother", "kalman_local_level", lambda **kw: kw,
            defaults={"alpha": 0.05}, docs={"gain": "Not a parameter."},
        )


def test_a_description_of_a_choice_the_parameter_does_not_offer_is_refused() -> None:
    registry = Registry()
    with pytest.raises(ValueError, match="per_block"):
        registry.register(
            "smoother", "kalman_local_level", lambda **kw: kw,
            defaults={"reset": "per_trial"}, choices={"reset": ("per_trial",)},
            choice_docs={"reset": {"per_block": "Not offered."}},
        )


def test_choice_descriptions_for_a_parameter_without_choices_are_refused() -> None:
    registry = Registry()
    with pytest.raises(ValueError, match="declares no choices"):
        registry.register(
            "smoother", "kalman_local_level", lambda **kw: kw,
            defaults={"alpha": 0.05}, choice_docs={"alpha": {0.05: "The default."}},
        )


def test_choice_descriptions_for_an_undeclared_parameter_are_refused_as_undeclared() -> None:
    registry = Registry()
    with pytest.raises(ValueError, match=r"describes undeclared parameter\(s\): rset"):
        registry.register(
            "smoother", "kalman_local_level", lambda **kw: kw,
            defaults={"reset": "per_trial"}, choices={"reset": ("per_trial",)},
            choice_docs={"rset": {"per_trial": "At every trial."}},
        )


def test_a_component_may_be_registered_without_descriptions() -> None:
    registry = Registry()
    component = registry.register("smoother", "none", lambda **kw: kw)
    assert component.docs == {}
    assert component.choice_docs == {}
