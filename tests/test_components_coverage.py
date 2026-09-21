"""Registered components that had no direct test, and the two caches."""
from pathlib import Path

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.cache import FeatureCache, HashCache
from eegbench.epochs import EpochIndex, EpochSet, FeatureSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.estimators.fold_steps import PcaStep, StandardScalerStep
from eegbench.registry import REGISTRY
from eegbench.representation.assembly import ContrastLagAssembly
from eegbench.representation.baseline import CausalRunningZ, WholeSessionMean
from eegbench.representation.features import DeStft, Precomputed
from eegbench.representation.smoother import Ewma
from eegbench.runner import run
from eegbench.spec import resolve_spec
from eegbench.stream import StreamLayout


def _index(n: int = 8, hop: float | None = 1.0) -> EpochIndex:
    return EpochIndex(
        subject_id=np.ones(n, dtype=int), session_id=np.ones(n, dtype=int), trial_id=np.ones(n, dtype=int),
        label=np.zeros(n, dtype=int), onset_sec=np.arange(n, dtype=float), label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a",), hop_sec=hop,
    )


def _features(index: EpochIndex, bands: int = 5) -> FeatureSet:
    rng = np.random.default_rng(1)
    return FeatureSet(index=index, x=rng.normal(size=(index.n_epochs, 2, bands)), ch_names=("A", "B"),
                      band_names=tuple(f"b{i}" for i in range(bands)))


def test_ewma_turns_the_half_life_in_seconds_into_a_gain_per_epoch() -> None:
    index = _index(hop=1.0)
    features = _features(index)
    out = Ewma(half_life_sec=1.0, reset="per_session").apply(features, StreamLayout.natural(index))
    expected = np.empty_like(features.x)
    level = features.x[0].copy()
    for t in range(index.n_epochs):
        level = level + 0.5 * (features.x[t] - level)
        expected[t] = level
    assert np.allclose(out.x, expected)


def test_causal_running_z_divides_by_the_running_deviation() -> None:
    index = _index()
    features = _features(index)
    out = CausalRunningZ(reset="per_session").apply(features, StreamLayout.natural(index))
    t = 5
    history = features.x[: t + 1]
    expected = (features.x[t] - history.mean(axis=0)) / np.sqrt(history.var(axis=0) + 1e-12)
    assert np.allclose(out.x[t], expected)


def test_whole_session_mean_centres_each_recording() -> None:
    index = _index()
    out = WholeSessionMean().apply(_features(index), StreamLayout.natural(index))
    assert np.allclose(out.x.mean(axis=0), 0.0)


@pytest.mark.parametrize(("montage", "channels"), [("t7tp7", ["T7", "TP7"]), ("glasses4", ["F8", "FT8", "FT9", "TP7"])])
def test_named_montages_select_their_channels_and_refuse_a_shortfall(montage: str, channels: list[str]) -> None:
    index = _index(n=2)
    names = tuple(channels[:-1]) + ("CZ",)
    epochs = EpochSet(index=index, x=np.zeros((2, len(names), 200)), ch_names=names)
    with pytest.raises(CapabilityError, match=channels[-1]):
        REGISTRY.build("montage", montage).select(epochs)
    with pytest.raises(SpecError, match="fixed set"):
        REGISTRY.build("montage", montage, {"on_missing": "drop"})


def test_the_ten_twenty_montage_lists_nineteen_channels() -> None:
    assert len(resolve_spec(synthetic_spec(montage={"id": "ten_twenty_19"})).section("montage")["channels"]) == 19


def test_a_custom_montage_is_canonicalised_and_an_empty_one_refused() -> None:
    spec = resolve_spec(synthetic_spec(montage={"id": "custom", "channels": ["ch0", "ch1"]}))
    assert spec.section("montage")["channels"] == ["CH0", "CH1"]
    with pytest.raises(SpecError, match="non-empty"):
        resolve_spec(synthetic_spec(montage={"id": "custom", "channels": []}))


def test_a_precomputed_feature_the_dataset_does_not_carry_is_refused() -> None:
    epochs = EpochSet(index=_index(n=2), x=np.zeros((2, 1, 200)), ch_names=("A",))
    with pytest.raises(CapabilityError, match="de_LDS"):
        Precomputed(key="de_LDS").extract(epochs)


def test_a_precomputed_feature_follows_the_montage_by_channel_name() -> None:
    table = {"de_LDS": {"x": np.arange(2 * 3 * 5, dtype=float).reshape(2, 3, 5), "band_names": list("abcde"),
                        "ch_names": ["A", "B", "C"], "causal": False}}
    epochs = EpochSet(index=_index(n=2), x=np.zeros((2, 1, 200)), ch_names=("C",), dataset_meta={"precomputed_features": table})
    out = Precomputed(key="de_LDS").extract(epochs)
    assert np.array_equal(out.x[:, 0], table["de_LDS"]["x"][:, 2])


def test_hop_sec_is_refused_rather_than_guessed_when_it_cannot_be_read_off() -> None:
    single = EpochIndex(
        subject_id=np.array([1, 1]), session_id=np.array([1, 1]), trial_id=np.array([1, 2]), label=np.array([0, 0]),
        onset_sec=np.array([0.0, 0.0]), label_level=LabelLevel.TRIAL, fs=200.0, label_names=("a",),
    )
    with pytest.raises(ValueError, match="hop_sec"):
        single.require_hop_sec()
    uneven = EpochIndex(
        subject_id=np.ones(3, dtype=int), session_id=np.ones(3, dtype=int), trial_id=np.ones(3, dtype=int),
        label=np.zeros(3, dtype=int), onset_sec=np.array([0.0, 1.0, 3.0]), label_level=LabelLevel.TRIAL,
        fs=200.0, label_names=("a",),
    )
    with pytest.raises(ValueError, match="unevenly"):
        uneven.require_hop_sec()


def test_a_half_open_band_edge_rule_differs_from_the_closed_one() -> None:
    rng = np.random.default_rng(2)
    epochs = EpochSet(index=_index(n=1), x=rng.normal(size=(1, 1, 200)), ch_names=("A",))
    closed = DeStft(edge_rule="closed").extract(epochs)
    half_open = DeStft(edge_rule="half_open").extract(epochs)
    assert not np.allclose(closed.x, half_open.x)


def test_a_named_contrast_set_refuses_a_different_band_count() -> None:
    index = _index()
    with pytest.raises(ValueError, match="5 bands"):
        ContrastLagAssembly(band_contrasts="adjacent_4").assemble(_features(index, bands=7), StreamLayout.natural(index))


def test_fold_steps_fit_and_transform() -> None:
    x = np.random.default_rng(3).normal(loc=5.0, size=(40, 6))
    scaled = StandardScalerStep().fit(x).transform(x)
    assert np.allclose(scaled.mean(axis=0), 0.0)
    reduced = PcaStep(n_components=3).fit(x)
    assert reduced.transform(x).shape == (40, 3)
    assert reduced.effective_params()["n_components_fitted"] == 3


def test_the_hash_cache_hashes_a_file_once_until_it_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eegbench.cache

    calls: list[Path] = []
    original = eegbench.cache._sha256

    def counting(path: Path, chunk: int = 1 << 20) -> str:
        calls.append(path)
        return original(path, chunk)

    monkeypatch.setattr(eegbench.cache, "_sha256", counting)
    data = tmp_path / "data.bin"
    data.write_bytes(b"one")
    cache = HashCache(tmp_path / "cache")
    first = cache.sha256(data)
    assert HashCache(tmp_path / "cache").sha256(data) == first
    assert len(calls) == 1
    data.write_bytes(b"two, longer")
    assert HashCache(tmp_path / "cache").sha256(data) != first
    assert len(calls) == 2


def test_the_feature_cache_hits_on_a_rerun_and_misses_when_a_parameter_changes(tmp_path: Path) -> None:
    execution = {"n_jobs": 1, "cache_dir": str(tmp_path / "cache")}
    messages: list[str] = []
    first = run(resolve_spec(synthetic_spec(execution=execution)), on_progress=messages.append)
    assert not any("cache" in m for m in messages)
    messages.clear()
    second = run(resolve_spec(synthetic_spec(execution=execution)), on_progress=messages.append)
    assert any("features loaded from cache" in m for m in messages)
    assert second.summary["value"] == first.summary["value"]
    messages.clear()
    run(resolve_spec(synthetic_spec(execution=execution, features={"id": "de_stft", "log_eps": 1e-9})), on_progress=messages.append)
    assert not any("features loaded from cache" in m for m in messages)
    assert FeatureCache(tmp_path / "cache").enabled
