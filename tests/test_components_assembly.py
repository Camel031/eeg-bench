"""Flatten order, dropping the raw bands, and the bandrel contrast step.

The guarantees pinned here: the default flatten order is the channel-major
layout the assembly always produced, so older records keep their meaning;
band_major is the same columns reordered so that every channel of band 0
comes first, with the lag blocks still outermost; keep_raw false keeps only
the contrast columns and the planned width follows; and bandrel subtracts
each channel's mean over the bands exactly as the old bandrel.py did. Each
new layout is checked against a plain loop written independently of the
implementation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY, Registry
from eegbench.representation.assembly import ContrastLagAssembly, FlattenAssembly
from eegbench.representation.contrasts import BandContrasts, Bandrel
from eegbench.representation.features import DeStft
from eegbench.runner import plan, run
from eegbench.spec import legacy_for_path, resolve_spec
from eegbench.stream import StreamLayout

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}
CONTRASTS_FIRST = ["features", "smoother", "contrasts", "baseline", "assembly"]
ONE_BAND: dict[str, Any] = {"name": "alpha_only", "edges": [["alpha", 8, 14]]}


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


def _index(per_trial: int = 6, n_trials: int = 2, n_sessions: int = 1) -> EpochIndex:
    subject, session, trial, onset = [], [], [], []
    for s in range(1, n_sessions + 1):
        for t in range(1, n_trials + 1):
            for k in range(per_trial):
                subject.append(1)
                session.append(s)
                trial.append(t)
                onset.append(float((t - 1) * per_trial + k))
    n = len(subject)
    return EpochIndex(
        subject_id=np.array(subject), session_id=np.array(session), trial_id=np.array(trial),
        label=np.zeros(n, dtype=int), onset_sec=np.array(onset), label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a",), hop_sec=1.0,
    )


def _features(index: EpochIndex, n_channels: int = 3, n_bands: int = 5, seed: int = 0) -> FeatureSet:
    rng = np.random.default_rng(seed)
    return FeatureSet(
        index=index,
        x=rng.normal(size=(index.n_epochs, n_channels, n_bands)),
        ch_names=tuple(f"CH{i}" for i in range(n_channels)),
        band_names=("delta", "theta", "alpha", "beta", "gamma")[:n_bands],
    )


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _band_major_loop(
    values: np.ndarray, ch_names: tuple[str, ...], band_names: tuple[str, ...]
) -> tuple[np.ndarray, list[str]]:
    """Every channel of the first band, then every channel of the next, written as a loop."""
    columns, names = [], []
    for b, band in enumerate(band_names):
        for c, ch in enumerate(ch_names):
            columns.append(values[:, c, b])
            names.append(f"{ch}.{band}")
    return np.stack(columns, axis=1), names


# Flatten order


def test_the_default_flatten_order_is_the_channel_major_layout_it_always_had() -> None:
    index = _index()
    features = _features(index)
    design = FlattenAssembly().assemble(features, StreamLayout.natural(index))
    columns, names = [], []
    for c, ch in enumerate(features.ch_names):
        for b, band in enumerate(features.band_names):
            columns.append(features.x[:, c, b])
            names.append(f"{ch}.{band}")
    assert np.array_equal(design.x, np.stack(columns, axis=1))
    assert list(design.column_names) == names


def test_band_major_flatten_puts_every_channel_of_the_first_band_first() -> None:
    index = _index()
    features = _features(index)
    design = FlattenAssembly(order="band_major").assemble(features, StreamLayout.natural(index))
    expected, names = _band_major_loop(features.x, features.ch_names, features.band_names)
    assert np.array_equal(design.x, expected)
    assert list(design.column_names) == names
    assert design.column_names[:3] == ("CH0.delta", "CH1.delta", "CH2.delta")


def test_band_major_is_the_same_columns_as_channel_major_in_another_order() -> None:
    index = _index()
    features = _features(index)
    layout = StreamLayout.natural(index)
    by_channel = ContrastLagAssembly(band_contrasts="adjacent_4", lags_sec=[0, 2]).assemble(features, layout)
    by_band = ContrastLagAssembly(
        band_contrasts="adjacent_4", lags_sec=[0, 2], flatten_order="band_major"
    ).assemble(features, layout)
    assert sorted(by_channel.column_names) == sorted(by_band.column_names)
    position = {name: i for i, name in enumerate(by_channel.column_names)}
    for j, name in enumerate(by_band.column_names):
        assert np.array_equal(by_band.x[:, j], by_channel.x[:, position[name]])


def test_contrast_lag_band_major_keeps_the_lag_blocks_outermost() -> None:
    index = _index(per_trial=5)
    features = _features(index, n_channels=2)
    layout = StreamLayout.natural(index)
    design = ContrastLagAssembly(
        band_contrasts=[[0, 1], [2, 4]], lags_sec=[0, 3], lag_mode="difference", flatten_order="band_major"
    ).assemble(features, layout)

    contrasts = np.stack([features.x[:, :, 0] - features.x[:, :, 1], features.x[:, :, 2] - features.x[:, :, 4]], axis=2)
    widened = np.concatenate([features.x, contrasts], axis=2)
    band_names = features.band_names + ("delta-theta", "alpha-gamma")
    block, names = _band_major_loop(widened, features.ch_names, band_names)
    lagged_rows = np.maximum(np.arange(index.n_epochs) - 3, 0)
    expected = np.concatenate([block, block[lagged_rows] - block], axis=1)
    assert np.allclose(design.x, expected, rtol=0.0, atol=0.0)
    assert list(design.column_names) == names + [f"{name}|dlag3s" for name in names]


def test_contrast_lag_band_major_with_raw_lags_matches_an_independent_loop() -> None:
    index = _index(per_trial=5)
    features = _features(index, n_channels=2)
    design = ContrastLagAssembly(
        band_contrasts=[[0, 1], [2, 4]], lags_sec=[0, 3], lag_mode="raw", flatten_order="band_major"
    ).assemble(features, StreamLayout.natural(index))

    x = features.x
    contrasts = np.stack([x[:, :, 0] - x[:, :, 1], x[:, :, 2] - x[:, :, 4]], axis=2)
    band_names = features.band_names + ("delta-theta", "alpha-gamma")
    block, names = _band_major_loop(np.concatenate([x, contrasts], axis=2), features.ch_names, band_names)
    lagged = np.stack([block[max(row - 3, 0)] for row in range(index.n_epochs)])
    assert np.array_equal(design.x, np.concatenate([block, lagged], axis=1))
    assert list(design.column_names) == names + [f"{name}|lag3s" for name in names]


def test_contrast_lag_without_raw_bands_in_channel_major_order_matches_an_independent_loop() -> None:
    index = _index(per_trial=5)
    features = _features(index, n_channels=2)
    design = ContrastLagAssembly(band_contrasts="adjacent_4", lags_sec=[0, 2], keep_raw_bands=False).assemble(
        features, StreamLayout.natural(index)
    )

    x, bands = features.x, features.band_names
    columns, names = [], []
    for c, ch in enumerate(features.ch_names):
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)):
            columns.append(x[:, c, a] - x[:, c, b])
            names.append(f"{ch}.{bands[a]}-{bands[b]}")
    block = np.stack(columns, axis=1)
    lagged = np.stack([block[max(row - 2, 0)] for row in range(index.n_epochs)])
    assert np.array_equal(design.x, np.concatenate([block, lagged - block], axis=1))
    assert list(design.column_names) == names + [f"{name}|dlag2s" for name in names]


def test_an_unknown_flatten_order_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="'order' must be one of 'channel_major', 'band_major'"):
        resolve_spec(_small(assembly={"id": "flatten", "order": "row_major"}))
    with pytest.raises(SpecError, match="'flatten_order' must be one of 'channel_major', 'band_major'"):
        resolve_spec(_small(assembly={"id": "contrast_lag", "flatten_order": "row_major"}))
    with pytest.raises(ValueError, match="flatten order"):
        FlattenAssembly(order=None)  # type: ignore[arg-type]


def test_the_new_assembly_parameters_default_to_and_declare_the_old_behaviour() -> None:
    flatten = REGISTRY.get("assembly", "flatten")
    contrast_lag = REGISTRY.get("assembly", "contrast_lag")
    band_contrasts = REGISTRY.get("contrasts", "band_contrasts")
    assert flatten.defaults["order"] == flatten.legacy["order"] == "channel_major"
    assert contrast_lag.defaults["flatten_order"] == contrast_lag.legacy["flatten_order"] == "channel_major"
    assert contrast_lag.defaults["keep_raw_bands"] is contrast_lag.legacy["keep_raw_bands"] is True
    assert band_contrasts.defaults["keep_raw"] is band_contrasts.legacy["keep_raw"] is True

    fields = {"assembly.id": "contrast_lag", "contrasts.id": "band_contrasts"}
    assert legacy_for_path("assembly.flatten_order", fields) == "channel_major"
    assert legacy_for_path("assembly.keep_raw_bands", fields) is True
    assert legacy_for_path("contrasts.keep_raw", fields) is True
    assert legacy_for_path("assembly.order", {"assembly.id": "flatten"}) == "channel_major"


def test_the_resolved_assembly_names_its_flatten_order() -> None:
    resolved = resolve_spec(_small())
    assert resolved.section("assembly")["flatten_order"] == "channel_major"
    assert resolved.section("assembly")["keep_raw_bands"] is True
    omitted = _small()
    del omitted["assembly"]
    fallback = resolve_spec(omitted)
    assert fallback.component_id("assembly") == "flatten"
    assert fallback.section("assembly") == {"order": "channel_major"}


# Keeping only the contrasts


def test_keep_raw_false_on_the_contrasts_step_keeps_only_the_contrasts() -> None:
    index = _index()
    features = _features(index)
    step = BandContrasts(band_contrasts="adjacent_4", keep_raw=False)
    out = step.apply(features, StreamLayout.natural(index))
    expected = np.stack([features.x[:, :, a] - features.x[:, :, a + 1] for a in range(4)], axis=2)
    assert np.array_equal(out.x, expected)
    assert out.band_names == ("delta-theta", "theta-alpha", "alpha-beta", "beta-gamma")
    assert step.n_bands_out(5) == 4
    kept = BandContrasts(band_contrasts="adjacent_4").apply(features, StreamLayout.natural(index))
    assert np.array_equal(kept.x[:, :, 5:], out.x)


def test_keep_raw_bands_false_on_contrast_lag_keeps_only_the_contrast_columns() -> None:
    index = _index(per_trial=5)
    features = _features(index, n_channels=2)
    layout = StreamLayout.natural(index)
    assembler = ContrastLagAssembly(band_contrasts="adjacent_4", lags_sec=[0, 2], keep_raw_bands=False)
    design = assembler.assemble(features, layout)
    assert design.n_columns == assembler.output_width(2, 5) == 2 * 4 * 2
    full = ContrastLagAssembly(band_contrasts="adjacent_4", lags_sec=[0, 2]).assemble(features, layout)
    kept = [j for j, name in enumerate(full.column_names) if "-" in name.split("|")[0]]
    assert list(design.column_names) == [full.column_names[j] for j in kept]
    assert np.array_equal(design.x, full.x[:, kept])
    assert design.column_names[0] == "CH0.delta-theta"


def test_keep_raw_false_without_a_pair_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="keep_raw_bands"):
        resolve_spec(_small(assembly={"id": "contrast_lag", "band_contrasts": "none", "keep_raw_bands": False}))
    with pytest.raises(SpecError, match="no pair"):
        resolve_spec(_small(
            contrasts={"id": "band_contrasts", "band_contrasts": [], "keep_raw": False},
            representation={"order": CONTRASTS_FIRST},
        ))


def test_a_null_keep_raw_is_refused_rather_than_read_as_false() -> None:
    with pytest.raises(SpecError, match="keep_raw_bands"):
        resolve_spec(_small(assembly={"id": "contrast_lag", "band_contrasts": "adjacent_4", "keep_raw_bands": None}))
    with pytest.raises(TypeError, match="keep_raw"):
        BandContrasts(keep_raw=None)  # type: ignore[arg-type]


def test_the_plan_width_follows_the_dropped_raw_bands(no_loading: None) -> None:
    in_assembly = resolve_spec(_small(
        assembly={"id": "contrast_lag", "band_contrasts": "adjacent_4", "keep_raw_bands": False, "lags_sec": [0, 5]}
    ))
    n_channels, n_pairs, n_lags = 4, 4, 2
    assert plan(in_assembly).expected_width == n_channels * n_pairs * n_lags
    as_step = resolve_spec(_small(
        contrasts={"id": "band_contrasts", "band_contrasts": [[0, 4]], "keep_raw": False},
        assembly={"id": "flatten", "order": "band_major"},
        representation={"order": CONTRASTS_FIRST},
    ))
    assert plan(as_step).expected_width == n_channels * 1


# bandrel


def _old_bandrel(x3: np.ndarray) -> np.ndarray:
    """bandrel.py:36, transcribed as-is."""
    return x3 - x3.mean(axis=2, keepdims=True)


def test_bandrel_matches_the_old_script_bit_for_bit() -> None:
    index = _index(per_trial=20)
    features = _features(index, n_channels=62, n_bands=5, seed=3)
    out = Bandrel().apply(features, StreamLayout.natural(index))
    assert np.array_equal(out.x, _old_bandrel(features.x.copy()))


def test_bandrel_subtracts_each_channels_mean_over_its_bands() -> None:
    index = _index()
    features = _features(index, n_bands=4)
    out = Bandrel().apply(features, StreamLayout.natural(index))
    expected = np.empty_like(features.x)
    for e in range(features.x.shape[0]):
        for c in range(features.n_channels):
            row = [float(v) for v in features.x[e, c]]
            mean = sum(row) / len(row)
            expected[e, c] = [v - mean for v in row]
    assert np.allclose(out.x, expected, rtol=0.0, atol=1e-12)
    assert np.allclose(out.x.sum(axis=2), 0.0, atol=1e-12)
    assert out.band_names == ("delta-bandmean", "theta-bandmean", "alpha-bandmean", "beta-bandmean")
    assert out.ch_names == features.ch_names


def test_bandrel_cancels_an_offset_shared_by_every_band_of_a_channel() -> None:
    index = _index()
    features = _features(index)
    offset = np.arange(features.n_channels, dtype=float)[None, :, None] * 7.0
    shifted = features.with_values(features.x + offset)
    layout = StreamLayout.natural(index)
    assert np.allclose(Bandrel().apply(shifted, layout).x, Bandrel().apply(features, layout).x, atol=1e-12)


def test_bandrel_is_registered_causal_fold_safe_and_stateless() -> None:
    component = REGISTRY.get("contrasts", "bandrel")
    assert component.causal is True
    assert component.fold_safe is True
    assert component.defaults == {}
    step = Bandrel()
    assert step.state_scope == "none"
    assert step.n_bands_out(5) == 5


def test_bandrel_refuses_a_single_band() -> None:
    step = Bandrel()
    assert step.problems(None, 5) == []  # type: ignore[arg-type]
    assert step.problems(None, None) == []  # type: ignore[arg-type]
    assert any("at least 2 bands" in problem for problem in step.problems(None, 1))  # type: ignore[arg-type]
    index = _index()
    with pytest.raises(CapabilityError, match="at least 2 bands"):
        step.apply(_features(index, n_bands=1), StreamLayout.natural(index))


def test_bandrel_on_a_single_band_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(_small(
        features={"id": "de_stft", "bands": ONE_BAND},
        contrasts={"id": "bandrel"},
        assembly={"id": "flatten"},
        representation={"order": CONTRASTS_FIRST},
    ))
    with pytest.raises(CapabilityError, match="at least 2 bands"):
        plan(resolved)


def test_bandrel_after_features_that_do_not_declare_their_band_count_is_refused_at_plan(
    local_registry: Registry, no_loading: None
) -> None:
    class Unbanded:
        id = "unbanded"
        causal = True
        fold_safe = True
        state_scope = "none"

        def extract(self, epochs: Any) -> Any:
            return DeStft().extract(epochs)

    local_registry.register("features", "unbanded", Unbanded, causal=True, fold_safe=True)
    resolved = resolve_spec(_small(
        features={"id": "unbanded"},
        contrasts={"id": "bandrel"},
        assembly={"id": "flatten"},
        representation={"order": CONTRASTS_FIRST},
    ), registry=local_registry)
    with pytest.raises(CapabilityError, match="'unbanded' does not declare n_bands"):
        plan(resolved, registry=local_registry)


# Causality: every component here is registered causal


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda f, l: Bandrel().apply(f, l).x, id="bandrel"),
        pytest.param(lambda f, l: BandContrasts(keep_raw=False).apply(f, l).x, id="band_contrasts_contrasts_only"),
        pytest.param(
            lambda f, l: ContrastLagAssembly(
                band_contrasts="adjacent_4", lags_sec=[0, 2], keep_raw_bands=False, flatten_order="band_major"
            ).assemble(f, l).x,
            id="contrast_lag_band_major",
        ),
        pytest.param(lambda f, l: FlattenAssembly(order="band_major").assemble(f, l).x, id="flatten_band_major"),
    ],
)
def test_changing_later_rows_does_not_change_earlier_outputs(transform: Any) -> None:
    index = _index(per_trial=8)
    features = _features(index)
    layout = StreamLayout.natural(index)
    before = transform(features, layout)
    cut = 9
    changed = features.x.copy()
    changed[cut:] = np.random.default_rng(99).normal(size=changed[cut:].shape) * 5.0
    after = transform(features.with_values(changed), layout)
    assert np.array_equal(before[:cut], after[:cut])
    assert not np.array_equal(before[cut:], after[cut:])


# End to end


def test_bandrel_then_a_band_major_flatten_runs_end_to_end() -> None:
    record = run(resolve_spec(_small(
        contrasts={"id": "bandrel"},
        assembly={"id": "flatten", "order": "band_major"},
        representation={"order": CONTRASTS_FIRST},
    )))
    assert record.derived["design_columns"] == record.derived["design_columns_expected"] == 4 * 5
    assert record.derived["causal"] is True
    assert record.spec["contrasts"] == {"id": "bandrel"}
    assert record.spec["assembly"] == {"id": "flatten", "order": "band_major"}


def test_contrasts_without_their_raw_bands_run_end_to_end() -> None:
    record = run(resolve_spec(_small(
        assembly={
            "id": "contrast_lag", "band_contrasts": "adjacent_4", "keep_raw_bands": False,
            "flatten_order": "band_major", "lags_sec": [0, 5],
        },
    )))
    assert record.derived["design_columns"] == record.derived["design_columns_expected"] == 4 * 4 * 2
