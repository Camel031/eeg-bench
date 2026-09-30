"""Re-referencing in the montage: the reference is taken before the selection.

The guarantee pinned here: rereference average subtracts, per sample, the mean
over every channel the recording carries, and linked_mastoid subtracts the mean
of the named mastoid channels (matched case-insensitively), both before the
channel selection, so the reference channels may be dropped afterwards. none
leaves the waveform exactly as it was. The operation is per sample, so it never
reads a later sample. The spec is refused before loading when the mastoids are
not among the channels the dataset lists, and when the features are shipped
precomputed features that no re-reference can reach. The
existing montages resolve as before apart from the new mastoids field, whose
legacy value reproduces the old behaviour.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, EpochSet, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY
from eegbench.representation.montage import NAMED_MONTAGES, Montage
from eegbench.runner import plan, run
from eegbench.spec import resolve_spec
from eegbench.spec.resolve import legacy_for_path

NAMES = ("Fp1", "T7", "tp9", "TP7", "Tp10", "F8")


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


def _epochs(names: tuple[str, ...] = NAMES, n: int = 3, samples: int = 7, dtype: type = np.float64) -> EpochSet:
    index = EpochIndex(
        subject_id=np.ones(n, dtype=int), session_id=np.ones(n, dtype=int), trial_id=np.ones(n, dtype=int),
        label=np.zeros(n, dtype=int), onset_sec=np.arange(n, dtype=float), label_level=LabelLevel.TRIAL,
        fs=float(samples), label_names=("a",), hop_sec=1.0,
    )
    x = np.random.default_rng(3).normal(size=(n, len(names), samples)).astype(dtype)
    return EpochSet(index=index, x=x, ch_names=names)


def _capabilities(names: tuple[str, ...], **extras: object) -> Capabilities:
    return Capabilities(
        dataset_id="probe", n_subjects=1, sessions_per_subject={1: 1}, session_ids=(1,),
        label_level=LabelLevel.TRIAL, cross_day=False, ch_names=names, fs=200.0, extras=dict(extras),
    )


def _seed_spec(root: Path, **dataset: object) -> dict:
    return {
        "run": {"name": "seed_tree"},
        "dataset": {"id": "seed", "n_trials": 3, **dataset},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "seeds": {"model": [42]},
        "execution": {"n_jobs": 1, "data_roots": {"seed": str(root)}},
    }


# The formula


def test_the_average_reference_subtracts_the_mean_over_every_recorded_channel_before_selection() -> None:
    epochs = _epochs()
    out = Montage(channels=["T7", "F8"], rereference="average").select(epochs)
    expected = np.empty((3, 2, 7))
    for e in range(3):
        for s in range(7):
            mean = sum(epochs.x[e, c, s] for c in range(len(NAMES))) / len(NAMES)
            expected[e, 0, s] = epochs.x[e, 1, s] - mean
            expected[e, 1, s] = epochs.x[e, 5, s] - mean
    assert out.ch_names == ("T7", "F8")
    assert np.allclose(out.x, expected, rtol=0, atol=1e-12)
    full = epochs.x - epochs.x.mean(axis=1, keepdims=True)
    assert np.array_equal(out.x, full[:, [1, 5], :])


def test_the_linked_mastoid_reference_matches_the_mastoids_case_insensitively_and_may_drop_them() -> None:
    epochs = _epochs()
    out = Montage(channels=["t7", "F8"], rereference="linked_mastoid", mastoids=["TP9", "tp10"]).select(epochs)
    expected = np.empty((3, 2, 7))
    for e in range(3):
        for s in range(7):
            reference = (epochs.x[e, 2, s] + epochs.x[e, 4, s]) / 2.0
            expected[e, 0, s] = epochs.x[e, 1, s] - reference
            expected[e, 1, s] = epochs.x[e, 5, s] - reference
    assert out.ch_names == ("T7", "F8")
    assert np.allclose(out.x, expected, rtol=0, atol=1e-12)


def test_a_kept_mastoid_becomes_half_the_difference_of_the_two_mastoids() -> None:
    epochs = _epochs()
    out = Montage(channels=["TP9", "TP10"], rereference="linked_mastoid").select(epochs)
    half = (epochs.x[:, 2] - epochs.x[:, 4]) / 2.0
    assert np.allclose(out.x[:, 0], half, rtol=0, atol=1e-12)
    assert np.allclose(out.x[:, 1], -half, rtol=0, atol=1e-12)


def test_no_rereference_leaves_the_waveform_and_its_dtype_untouched() -> None:
    epochs = _epochs(dtype=np.float32)
    out = Montage(channels=["T7", "F8"]).select(epochs)
    assert out.x.dtype == np.float32
    assert np.array_equal(out.x, epochs.x[:, [1, 5], :])


def test_a_float32_waveform_is_re_referenced_in_float64() -> None:
    epochs = _epochs(dtype=np.float32)
    out = Montage(rereference="average").select(epochs)
    wide = epochs.x.astype(np.float64)
    assert out.x.dtype == np.float64
    assert np.allclose(out.x, wide - wide.mean(axis=1, keepdims=True), rtol=0, atol=1e-12)


def test_the_input_waveform_is_not_modified_in_place() -> None:
    epochs = _epochs()
    before = epochs.x.copy()
    Montage(rereference="average").select(epochs)
    Montage(rereference="linked_mastoid").select(epochs)
    assert np.array_equal(epochs.x, before)


def test_re_referencing_never_reads_a_later_sample_or_another_epoch() -> None:
    """Causal: changing later samples, or a later epoch, leaves earlier outputs unchanged."""
    for montage in (Montage(rereference="average"), Montage(rereference="linked_mastoid")):
        epochs = _epochs()
        changed_x = epochs.x.copy()
        changed_x[:, :, 4:] += 100.0
        changed_x[2] -= 50.0
        changed = EpochSet(index=epochs.index, x=changed_x, ch_names=epochs.ch_names)
        a = montage.select(epochs).x
        b = montage.select(changed).x
        assert np.array_equal(a[:2, :, :4], b[:2, :, :4])
        assert not np.array_equal(a, b)


def test_the_montage_metadata_records_the_rereference_and_its_channels() -> None:
    epochs = _epochs()
    none = Montage(channels=["T7"]).select(epochs).dataset_meta["montage"]
    average = Montage(channels=["T7"], rereference="average").select(epochs).dataset_meta["montage"]
    mastoid = Montage(channels=["T7"], rereference="linked_mastoid").select(epochs).dataset_meta["montage"]
    assert none["rereference"] == "none" and none["reference_channels"] == []
    assert average["rereference"] == "average"
    assert average["reference_channels"] == [name.upper() for name in NAMES]
    assert mastoid["rereference"] == "linked_mastoid" and mastoid["reference_channels"] == ["TP9", "TP10"]
    assert mastoid["selected"] == ["T7"] and mastoid["dropped"] == []


# Refusals


def test_an_undefined_rereference_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="rereference"):
        resolve_spec(synthetic_spec(montage={"id": "all_channels", "rereference": "common"}))
    with pytest.raises(ValueError, match="common"):
        Montage(rereference="common")


def test_an_empty_or_repeated_mastoid_list_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="mastoids"):
        resolve_spec(synthetic_spec(montage={"id": "all_channels", "mastoids": []}))
    with pytest.raises(SpecError, match="repeats"):
        resolve_spec(synthetic_spec(montage={"id": "custom", "channels": ["CH0"], "mastoids": ["A1", "a1"]}))


def test_linked_mastoid_with_channels_the_dataset_does_not_list_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(montage={"id": "all_channels", "rereference": "linked_mastoid"}))
    with pytest.raises(CapabilityError, match="TP9, TP10"):
        plan(resolved)


def test_mastoids_are_checked_only_when_linked_mastoid_is_chosen() -> None:
    capabilities = _capabilities(("CH0", "CH1"))
    assert Montage(rereference="none").problems(capabilities) == []
    assert Montage(rereference="average").problems(capabilities) == []
    assert Montage(rereference="linked_mastoid", mastoids=["ch0", "CH1"]).problems(capabilities) == []
    assert Montage(rereference="linked_mastoid", mastoids=["A1", "A2"]).problems(_capabilities(())) == []


def test_a_rereference_on_a_dataset_carrying_shipped_features_is_refused_at_plan(
    tmp_path: Path, no_loading: None
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root, precomputed=["de_LDS"])
    spec["features"] = {"id": "precomputed", "key": "de_LDS"}
    spec["montage"] = {"id": "all_channels", "rereference": "average"}
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match="precomputed features"):
        plan(resolved)
    assert Montage(rereference="none").problems(_capabilities(("CH0",), precomputed={"de_LDS": ["a"]})) == []


def test_a_rereference_is_accepted_when_the_features_come_from_the_waveform_of_a_dataset_with_shipped_ones(
    tmp_path: Path, no_loading: None
) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    spec = _seed_spec(root, precomputed=["de_LDS"])
    spec["montage"] = {"id": "all_channels", "rereference": "average"}
    assert plan(resolve_spec(spec)).montage.rereference == "average"


def test_the_montage_tells_the_plan_which_channels_it_keeps() -> None:
    listed = _capabilities(("Fp1", "t7", "F8"))
    unlisted = _capabilities(())
    assert Montage().kept_channels(listed) == ("FP1", "T7", "F8")
    assert Montage().kept_channels(unlisted) is None
    assert Montage(channels=["F8", "tp7"]).kept_channels(listed) == ("F8", "TP7")
    assert Montage(channels=["F8", "tp7"]).kept_channels(unlisted) == ("F8", "TP7")
    assert Montage(channels=["F8", "tp7", "T7"], on_missing="drop").kept_channels(listed) == ("F8", "T7")
    assert Montage(channels=["F8"], on_missing="drop").kept_channels(unlisted) is None


@pytest.mark.parametrize("mastoids", [[1, 2], ["TP9", None], ["TP9", ""]], ids=["integers", "null", "empty"])
def test_mastoids_that_are_not_channel_names_are_refused_at_resolve(mastoids: list[object]) -> None:
    with pytest.raises(SpecError, match="mastoids must be channel names"):
        resolve_spec(synthetic_spec(montage={"id": "all_channels", "mastoids": mastoids}))
    with pytest.raises(SpecError, match="mastoids must be channel names"):
        resolve_spec(synthetic_spec(montage={"id": "custom", "channels": ["CH0"], "mastoids": mastoids}))
    with pytest.raises(TypeError, match="mastoids must be channel names"):
        Montage(mastoids=mastoids)  # type: ignore[arg-type]


def test_a_common_average_of_a_single_channel_is_refused() -> None:
    assert any("single channel" in p for p in Montage(rereference="average").problems(_capabilities(("CH0",))))
    with pytest.raises(CapabilityError, match="single channel"):
        Montage(rereference="average").select(_epochs(names=("CZ",)))


def test_a_recording_without_a_mastoid_is_refused_when_selecting() -> None:
    with pytest.raises(CapabilityError, match="TP10"):
        Montage(rereference="linked_mastoid").select(_epochs(names=("Fp1", "T7", "TP9")))


# The resolved spec


def test_existing_montages_resolve_as_before_apart_from_the_new_mastoids_field() -> None:
    for cid, table in NAMED_MONTAGES.items():
        expected = {
            "on_missing": "error",
            "rereference": "none",
            "channels": list(table["channels"]) if table["channels"] is not None else None,
            "expect_n": table["expect_n"],
            "expect_names": list(table["expect_names"]) if table["expect_names"] is not None else None,
            "mastoids": ["TP9", "TP10"],
        }
        assert REGISTRY.resolve_params("montage", cid, {}) == expected
    assert REGISTRY.resolve_params("montage", "custom", {"channels": ["ch0"]}) == {
        "channels": ["CH0"], "on_missing": "error", "rereference": "none", "expect_n": None,
        "mastoids": ["TP9", "TP10"],
    }


def test_mastoids_are_upper_cased_in_the_resolved_spec() -> None:
    resolved = resolve_spec(synthetic_spec(montage={"id": "all_channels", "mastoids": ["a1", "A2"]}))
    assert resolved.section("montage")["mastoids"] == ["A1", "A2"]


def test_the_mastoids_legacy_value_is_the_default_for_every_montage() -> None:
    for cid in REGISTRY.available("montage"):
        assert legacy_for_path("montage.mastoids", {"montage.id": cid}) == ["TP9", "TP10"]


# End to end


def test_a_synthetic_run_re_references_and_records_it() -> None:
    spec = synthetic_spec(
        montage={"id": "custom", "channels": ["CH2", "CH3"], "rereference": "linked_mastoid",
                 "mastoids": ["ch0", "ch1"]},
    )
    record = run(resolve_spec(spec))
    metas = list(record.data["montage"].values())
    assert metas and all(meta["rereference"] == "linked_mastoid" for meta in metas)
    assert all(meta["reference_channels"] == ["CH0", "CH1"] and meta["selected"] == ["CH2", "CH3"] for meta in metas)
    average = run(resolve_spec(synthetic_spec(montage={"id": "all_channels", "rereference": "average"})))
    assert all(meta["rereference"] == "average" for meta in average.data["montage"].values())
    assert average.summary["value"] is not None
