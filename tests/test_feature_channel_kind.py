"""Features may put electrode pairs on the channel axis, and every step says whether it can take them.

A FeatureSet declares channel_kind (electrode or pair), keeps it through
with_values and concatenation, refuses to mix kinds, and the feature cache
stores it in a new entry format. Every registered contrasts, baseline,
smoother and assembly declares the kinds it accepts; the plan refuses, before
any recording is read, a step or a features-input estimator that cannot take
what the features produce, where an undeclared step accepts electrodes only.
Steps after the features see the features' own channel names and kind in
their plan context, the planned width counts the features' output channels,
the run refuses an extractor whose output contradicts its declaration, and the
kind reaches FoldMeta and the record. A design too large to hold is warned
about before loading.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import eegbench.runner as runner_module
from conftest import synthetic_spec
from eegbench.cache import FEATURE_CACHE_FORMAT, FeatureCache
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import CHANNEL_KINDS, EpochIndex, FeatureSet, LabelLevel, concat_feature_sets
from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY, Registry
from eegbench.representation.base import PlanContext
from eegbench.representation.features import DeStft, _de_stft_canonical
from eegbench.representation.spatial import LogEuclideanTangent
from eegbench.runner import execute, plan, run
from eegbench.spec import resolve_spec

SMALL = {"n_subjects": 2, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 4, "n_channels": 3}
STATELESS: dict[str, Any] = {
    "smoother": {"id": "none"},
    "baseline": {"id": "none"},
    "assembly": {"id": "flatten"},
    "model": {"id": "random_forest", "n_estimators": 3},
}
TANGENT = {"id": "log_euclidean_tangent", "bands": None}
PAIRS = ("CH0~CH0", "CH1~CH1", "CH2~CH2", "CH0~CH1", "CH0~CH2", "CH1~CH2")
ELECTRODE_ONLY = {"feature_car", "reference_channel", "fitted_reference_channel"}


def _spec(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(dataset=SMALL, **{**STATELESS, **sections})


def _index(n: int) -> EpochIndex:
    return EpochIndex(
        subject_id=np.ones(n, dtype=int), session_id=np.ones(n, dtype=int), trial_id=np.ones(n, dtype=int),
        label=np.zeros(n, dtype=int), onset_sec=np.arange(n, dtype=float), label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a",), hop_sec=1.0,
    )


def _pairs(n: int = 2) -> FeatureSet:
    return FeatureSet(
        index=_index(n), x=np.arange(n * 3 * 2, dtype=float).reshape(n, 3, 2), ch_names=("A~A", "B~B", "A~B"),
        band_names=("broadband", "b01_02"), channel_kind="pair",
    )


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


# FeatureSet and the cache


def test_a_feature_set_holds_electrodes_unless_it_says_otherwise() -> None:
    assert CHANNEL_KINDS == ("electrode", "pair")
    electrodes = FeatureSet(index=_index(2), x=np.zeros((2, 3, 1)), ch_names=("A", "B", "C"), band_names=("b",))
    assert electrodes.channel_kind == "electrode"
    assert _pairs().channel_kind == "pair"


def test_a_feature_set_refuses_an_unknown_channel_kind() -> None:
    with pytest.raises(ValueError, match="channel_kind 'grid'"):
        FeatureSet(index=_index(1), x=np.zeros((1, 1, 1)), ch_names=("A",), band_names=("b",), channel_kind="grid")


def test_new_values_keep_the_channel_kind() -> None:
    features = _pairs()
    assert features.with_values(features.x * 2).channel_kind == "pair"
    assert features.with_values(features.x[:, :, :1], band_names=("broadband",)).channel_kind == "pair"


def test_concatenation_carries_the_kind_and_refuses_to_mix_kinds() -> None:
    pairs = _pairs()
    assert concat_feature_sets([pairs, pairs]).channel_kind == "pair"
    electrodes = FeatureSet(
        index=_index(2), x=np.zeros((2, 3, 2)), ch_names=pairs.ch_names, band_names=pairs.band_names,
    )
    with pytest.raises(ValueError, match="channel kinds"):
        concat_feature_sets([pairs, electrodes])


def test_the_cache_moved_to_format_3_and_stores_the_channel_kind(tmp_path: Path) -> None:
    assert FEATURE_CACHE_FORMAT == 3
    cache = FeatureCache(tmp_path)
    cache.save("entry", _pairs(), {"montage": {}})
    loaded, _ = cache.load("entry")
    assert loaded.channel_kind == "pair"
    assert loaded.ch_names == ("A~A", "B~B", "A~B")
    assert np.array_equal(loaded.x, _pairs().x)


def test_a_cache_entry_without_the_channel_kind_is_computed_again(tmp_path: Path) -> None:
    import json

    cache = FeatureCache(tmp_path)
    cache.save("entry", _pairs(), {"montage": {}})
    meta_path = tmp_path / "features" / "entry.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["channel_kind"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert cache.load("entry") is None


# Declarations


@pytest.mark.parametrize(
    ("kind", "component_id"),
    [(kind, cid) for kind in ("contrasts", "baseline", "smoother", "assembly") for cid in REGISTRY.available(kind)],
)
def test_every_registered_step_declares_the_channel_kinds_it_accepts(kind: str, component_id: str) -> None:
    params = {"channel": "CH0"} if component_id == "reference_channel" else {}
    step = REGISTRY.build(kind, component_id, params)
    assert "channel_kinds" in dir(step), f"{kind} '{component_id}' does not declare channel_kinds"
    expected = ("electrode",) if component_id in ELECTRODE_ONLY else ("electrode", "pair")
    assert tuple(step.channel_kinds) == expected


def test_calibration_reference_takes_pairs_only_per_channel() -> None:
    assert REGISTRY.build("baseline", "calibration_reference", {}).channel_kinds == ("electrode", "pair")
    pooled = REGISTRY.build("baseline", "calibration_reference", {"per_channel": False})
    assert pooled.channel_kinds == ("electrode",)


# Plan refusals before loading


@pytest.mark.parametrize(
    ("baseline", "label"),
    [
        pytest.param({"id": "feature_car"}, "feature_car", id="feature_car"),
        pytest.param({"id": "reference_channel", "channel": "CH0"}, "reference_channel", id="reference_channel"),
        pytest.param(
            {"id": "calibration_reference", "per_channel": False}, "calibration_reference", id="pooled_calibration"
        ),
    ],
)
def test_the_plan_refuses_an_electrode_step_on_electrode_pairs(
    baseline: dict[str, Any], label: str, no_loading: None
) -> None:
    spec = resolve_spec(_spec(features=TANGENT, baseline=baseline))
    with pytest.raises(CapabilityError, match=f"baseline '{label}' accepts electrode channels only.*electrode pairs"):
        plan(spec)


def test_a_reference_channel_on_electrode_pairs_gets_only_the_channel_kind_refusal(no_loading: None) -> None:
    spec = resolve_spec(_spec(features=TANGENT, baseline={"id": "reference_channel", "channel": "CH0"}))
    with pytest.raises(CapabilityError) as refused:
        plan(spec)
    message = str(refused.value)
    assert "baseline 'reference_channel' accepts electrode channels only" in message
    assert "does not keep" not in message and "does not list" not in message


def test_a_per_channel_calibration_reference_is_accepted_on_electrode_pairs(no_loading: None) -> None:
    spec = resolve_spec(_spec(features=TANGENT, baseline={"id": "calibration_reference", "first_sec": 4.0}))
    assert plan(spec).channel_kind == "pair"


class _Majority:
    classes = np.array([0, 1])

    def __init__(self, label: int) -> None:
        self.label = label

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.label)

    def decision_scores(self, x: np.ndarray) -> None:
        return None

    def effective_params(self) -> dict[str, Any]:
        return {}


class _FeatureInput:
    """A features-input estimator that predicts the most frequent training label."""

    id = "feature_input_stub"
    family = "predictor"
    input_kind = "features"
    provides_scores = False
    is_stochastic = False
    needs_inner_split = False
    seen: list[FoldMeta] = []

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> _Majority:
        type(self).seen.append(meta)
        assert x.ndim == 3
        return _Majority(int(np.bincount(y).argmax()))


class _PairFeatureInput(_FeatureInput):
    """A features-input estimator that declares it takes electrode pairs."""

    id = "pair_feature_input_stub"
    channel_kinds = ("electrode", "pair")


def _estimator_registry(local_registry: Registry) -> Registry:
    local_registry.register("estimator", "feature_input_stub", _FeatureInput)
    local_registry.register("estimator", "pair_feature_input_stub", _PairFeatureInput)
    return local_registry


def test_a_features_input_estimator_that_does_not_declare_pairs_is_refused(
    local_registry: Registry, no_loading: None
) -> None:
    registry = _estimator_registry(local_registry)
    spec = resolve_spec(_spec(features=TANGENT, model={"id": "feature_input_stub"}), registry=registry)
    with pytest.raises(CapabilityError, match="estimator 'feature_input_stub' accepts electrode channels only"):
        plan(spec, registry=registry)


def test_a_features_input_estimator_declaring_pairs_receives_them_with_their_kind(local_registry: Registry) -> None:
    registry = _estimator_registry(local_registry)
    _PairFeatureInput.seen.clear()
    spec = resolve_spec(_spec(features=TANGENT, model={"id": "pair_feature_input_stub"}), registry=registry)
    record = run(spec, registry=registry)
    assert _PairFeatureInput.seen and all(meta.channel_kind == "pair" for meta in _PairFeatureInput.seen)
    assert _PairFeatureInput.seen[0].ch_names == PAIRS
    assert record.derived["feature_channel_kind"] == "pair"


def test_an_electrode_run_records_its_channel_kind() -> None:
    record = run(resolve_spec(_spec()))
    assert record.derived["feature_channel_kind"] == "electrode"


class _GridFeatures(DeStft):
    """de_stft that declares a channel kind nobody knows."""

    id = "grid_features"
    channel_kind = "grid"


class _MislabelledFeatures(DeStft):
    """de_stft that declares electrode pairs but produces electrodes."""

    id = "mislabelled_features"
    channel_kind = "pair"


def _feature_registry(local_registry: Registry) -> Registry:
    for component_id, factory in (("grid_features", _GridFeatures), ("mislabelled_features", _MislabelledFeatures)):
        local_registry.register(
            "features", component_id, factory, defaults=dict(REGISTRY.get("features", "de_stft").defaults),
            types={"bands": (str, dict)}, canonical=_de_stft_canonical, causal=True, fold_safe=True,
        )
    return local_registry


def test_an_unknown_declared_channel_kind_is_refused_before_loading(
    local_registry: Registry, no_loading: None
) -> None:
    registry = _feature_registry(local_registry)
    spec = resolve_spec(_spec(features={"id": "grid_features"}), registry=registry)
    with pytest.raises(CapabilityError, match="channel_kind 'grid'"):
        plan(spec, registry=registry)


def test_the_run_refuses_features_that_contradict_their_declared_kind(local_registry: Registry) -> None:
    registry = _feature_registry(local_registry)
    spec = resolve_spec(_spec(features={"id": "mislabelled_features"}), registry=registry)
    p = plan(spec, registry=registry)
    with pytest.raises(CapabilityError, match="declares channel_kind 'pair' but produced 'electrode'"):
        execute(p)


# The plan context and the width


class _ContextSpy:
    """A baseline that records the plan context it is given."""

    id = "context_spy"
    causal = True
    fold_safe = True
    state_scope = "none"
    channel_kinds = ("electrode", "pair")
    seen: list[PlanContext] = []

    def plan_problems(self, context: PlanContext) -> list[str]:
        type(self).seen.append(context)
        return []

    def apply(self, features: FeatureSet, layout: Any) -> FeatureSet:
        return features


class _SpyTangent(LogEuclideanTangent):
    """The tangent features, recording the plan context they are given."""

    seen: list[PlanContext] = []

    def plan_problems(self, context: PlanContext) -> list[str]:
        type(self).seen.append(context)
        return super().plan_problems(context)


def _spy_registry(local_registry: Registry) -> Registry:
    local_registry.register("baseline", "context_spy", _ContextSpy, causal=True, fold_safe=True)
    tangent = REGISTRY.get("features", "log_euclidean_tangent")
    local_registry.register(
        "features", "spy_tangent", _SpyTangent, defaults=dict(tangent.defaults), types=dict(tangent.types),
        canonical=tangent.canonical, causal=True, fold_safe=True,
    )
    return local_registry


def test_steps_after_pair_features_see_the_pair_names_and_kind_in_their_plan_context(
    local_registry: Registry, no_loading: None
) -> None:
    registry = _spy_registry(local_registry)
    _ContextSpy.seen.clear()
    _SpyTangent.seen.clear()
    spec = resolve_spec(
        _spec(features={"id": "spy_tangent", "bands": None}, baseline={"id": "context_spy"}), registry=registry
    )
    plan(spec, registry=registry)
    assert _ContextSpy.seen[-1].channels == PAIRS
    assert _ContextSpy.seen[-1].channel_kind == "pair"
    assert _SpyTangent.seen[-1].channels == ("CH0", "CH1", "CH2")
    assert _SpyTangent.seen[-1].channel_kind == "electrode"


def test_steps_after_electrode_features_see_the_montage_channels(local_registry: Registry, no_loading: None) -> None:
    registry = _spy_registry(local_registry)
    _ContextSpy.seen.clear()
    plan(resolve_spec(_spec(baseline={"id": "context_spy"}), registry=registry), registry=registry)
    assert _ContextSpy.seen[-1].channels == ("CH0", "CH1", "CH2")
    assert _ContextSpy.seen[-1].channel_kind == "electrode"


def test_the_planned_width_counts_the_pairs_and_equals_the_built_width() -> None:
    spec = resolve_spec(_spec(features={"id": "log_euclidean_tangent", "bands": "five_standard"}))
    p = plan(spec)
    assert p.expected_width == 6 * 6
    record = execute(p)
    assert record.derived["design_columns"] == 36


# The design size warning


def test_a_design_larger_than_the_threshold_is_warned_about_with_its_estimate(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    monkeypatch.setattr(runner_module, "DESIGN_WARNING_BYTES", 1000)
    p = plan(resolve_spec(_spec(features=TANGENT)))
    # 4 recordings x 3 trials x 4 epochs x 6 columns x 8 bytes x 3 copies = 6912 bytes.
    warned = [warning for warning in p.warnings if "design matrix" in warning and "GB" in warning]
    assert len(warned) == 1
    assert "6.91e-06 GB" in warned[0]


def test_a_small_design_is_not_warned_about(no_loading: None) -> None:
    p = plan(resolve_spec(_spec(features=TANGENT)))
    assert not any("design matrix" in warning and "GB" in warning for warning in p.warnings)
