"""Clip-order control: the per-subject seed walk, the generator choice and the fixed variant.

The source pipeline drew clip orders three more ways than the first version of
the control offered: a fresh RandomState(subject) per subject walking every
recording (_leak_control.py, ewma_sweep.py), one PCG64 default_rng(7) shared
across recordings (neutral_seeded_causal.py), and the calibration clip first
with the other clips left in their original order (the same script, no
generator). Each is pinned here against a transcription of the source loop, so
a historical stream can be reproduced exactly, and the refusals and warnings
that keep the per-subject walk honest are checked before any data is loaded.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import THREE_DATES, make_seed_tree, synthetic_spec
from eegbench.controls.clip_order import ClipOrderPermutation
from eegbench.datasets.seed import SeedAdapter
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.spec import legacy_for_path, resolve_spec
from eegbench.stream import StreamLayout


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


def _index(n_subjects: int = 2, n_sessions: int = 2, n_trials: int = 5, per_trial: int = 2) -> EpochIndex:
    subject, session, trial, onset, label = [], [], [], [], []
    for s in range(1, n_subjects + 1):
        for e in range(1, n_sessions + 1):
            for t in range(1, n_trials + 1):
                for k in range(per_trial):
                    subject.append(s)
                    session.append(e)
                    trial.append(t)
                    onset.append(float(k))
                    label.append(t % 2)
    return EpochIndex(
        subject_id=np.array(subject),
        session_id=np.array(session),
        trial_id=np.array(trial),
        label=np.array(label),
        onset_sec=np.array(onset),
        label_level=LabelLevel.TRIAL,
        fs=200.0,
        label_names=("a", "b"),
        hop_sec=1.0,
    )


def _orders(index: EpochIndex, layout: StreamLayout) -> dict[tuple[int, int], list[int]]:
    orders = {}
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        key = (int(index.subject_id[rows[0]]), int(index.session_id[rows[0]]))
        orders[key] = [int(t) for t in dict.fromkeys(index.trial_id[rows].tolist())]
    return orders


def _leak_control_streams(n_subjects: int, n_sessions: int, n_trials: int) -> dict[tuple[int, int], list[int]]:
    """Transcription of _leak_control.py build(permute=True, seed=s), one generator per subject."""
    key = np.array([s * 10 + e for s in range(1, n_subjects + 1) for e in range(1, n_sessions + 1)])
    streams = {}
    for s in range(1, n_subjects + 1):
        rng = np.random.RandomState(s)
        for k in np.unique(key):
            order = rng.permutation(np.arange(1, n_trials + 1))
            if k // 10 == s:
                streams[(s, int(k % 10))] = [int(t) for t in order]
    return streams


def _neutral_seeded_streams(
    recordings: list[tuple[int, int]], n_trials: int, cal: int = 2
) -> dict[tuple[int, int], list[int]]:
    """Transcription of neutral_seeded_causal.py stream_baseline(rng=np.random.default_rng(7))."""
    rng = np.random.default_rng(7)
    streams = {}
    for recording in sorted(recordings):
        rest = [t for t in range(1, n_trials + 1) if t != cal]
        rng.shuffle(rest)
        streams[recording] = [cal] + rest
    return streams


# rng_scope subject_seed


def test_subject_seed_with_control_seed_zero_reproduces_the_source_per_subject_streams() -> None:
    index = _index(n_subjects=15, n_sessions=3, n_trials=15, per_trial=1)
    layout = ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed").layout(index, seed=0)
    assert _orders(index, layout) == _leak_control_streams(15, 3, 15)


def test_subject_seed_gives_recording_s_e_draw_number_three_s_minus_one_plus_e_on_fifteen_by_three() -> None:
    index = _index(n_subjects=15, n_sessions=3, n_trials=15, per_trial=1)
    orders = _orders(
        index, ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed").layout(index, seed=0)
    )
    for s in (1, 7, 15):
        rng = np.random.RandomState(s)
        draws = [[int(t) for t in rng.permutation(np.arange(1, 16))] for _ in range(45)]
        for e in (1, 2, 3):
            assert orders[(s, e)] == draws[3 * (s - 1) + e - 1]


def test_subject_seed_offsets_each_subject_generator_by_the_control_seed() -> None:
    index = _index(n_subjects=3, n_sessions=2, n_trials=6)
    control = ClipOrderPermutation(enabled=True, variant="calibration_first", rng_scope="subject_seed")
    orders = _orders(index, control.layout(index, seed=5))
    recordings = [(s, e) for s in range(1, 4) for e in range(1, 3)]
    for subject in range(1, 4):
        rng = np.random.RandomState(5 + subject)
        walked = [[2] + [int(t) for t in rng.permutation([1, 3, 4, 5, 6])] for _ in recordings]
        for position, recording in enumerate(recordings):
            if recording[0] == subject:
                assert orders[recording] == walked[position]


def test_subject_seed_orders_of_a_subject_do_not_come_from_another_subjects_generator() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=8)
    orders = _orders(
        index, ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed").layout(index, seed=0)
    )
    rng = np.random.RandomState(1)
    subject_one_walk = [[int(t) for t in rng.permutation(list(range(1, 9)))] for _ in range(4)]
    assert orders[(1, 1)] == subject_one_walk[0] and orders[(1, 2)] == subject_one_walk[1]
    assert [orders[(2, 1)], orders[(2, 2)]] != subject_one_walk[2:]


def test_subject_seed_with_non_contiguous_subject_ids_seeds_by_the_id_and_draws_by_walk_position() -> None:
    """Subjects 3, 5 and 9: each generator is seeded with control seed plus the id, not the subject's rank."""
    base = _index(n_subjects=3, n_sessions=3, n_trials=15, per_trial=1)
    index = replace(base, subject_id=np.array([3, 5, 9])[base.subject_id - 1])
    control = ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed")
    orders = _orders(index, control.layout(index, seed=4))
    recordings = [(s, e) for s in (3, 5, 9) for e in (1, 2, 3)]
    assert sorted(orders) == recordings
    for subject in (3, 5, 9):
        rng = np.random.RandomState(4 + subject)
        walked = [[int(t) for t in rng.permutation(np.arange(1, 16))] for _ in recordings]
        for position, recording in enumerate(recordings):
            if recording[0] == subject:
                assert orders[recording] == walked[position]


def test_subject_seed_keeps_the_time_order_inside_each_clip() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=5, per_trial=4)
    layout = ClipOrderPermutation(enabled=True, rng_scope="subject_seed").layout(index, seed=3)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        for trial in np.unique(index.trial_id[rows]):
            onsets = index.onset_sec[rows][index.trial_id[rows] == trial]
            assert np.array_equal(onsets, np.sort(onsets))


def test_subject_seed_refuses_a_generator_seed_past_what_numpy_accepts() -> None:
    index = _index(n_subjects=2, n_sessions=1)
    control = ClipOrderPermutation(enabled=True, rng_scope="subject_seed")
    with pytest.raises(CapabilityError, match="control seed plus subject id"):
        control.layout(index, seed=2**32 - 1)


def test_subject_seed_past_what_numpy_accepts_is_refused_at_plan(no_loading: None) -> None:
    resolved = resolve_spec(synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True, "rng_scope": "subject_seed"}},
        seeds={"model": [42], "control": [2**32 - 2]},
    ))
    with pytest.raises(CapabilityError, match="control seed plus subject id"):
        plan(resolved)


def test_subject_seed_past_what_numpy_accepts_is_a_capability_problem_of_the_control() -> None:
    capabilities = SyntheticAdapter().capabilities()
    control = ClipOrderPermutation(enabled=True, rng_scope="subject_seed")
    problems = control.check_capabilities(capabilities, (0, 2**32 - 2))
    assert len(problems) == 1 and "control seed plus subject id" in problems[0] and "4294967294 + 2" in problems[0]
    assert control.check_capabilities(capabilities, (0, 5)) == []
    assert control.check_capabilities(capabilities) == []
    per_recording = ClipOrderPermutation(enabled=True, rng_scope="per_recording")
    assert per_recording.check_capabilities(capabilities, (2**32 - 2,)) == []


def test_subject_seed_past_what_numpy_accepts_is_refused_at_plan_without_the_skeleton(
    monkeypatch: pytest.MonkeyPatch, no_loading: None
) -> None:
    monkeypatch.setattr("eegbench.runner.MAX_SKELETON_ROWS", 1)
    resolved = resolve_spec(synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True, "rng_scope": "subject_seed"}},
        seeds={"model": [42], "control": [2**32 - 2]},
    ))
    with pytest.raises(CapabilityError, match=r"(?s)this spec cannot run.*control seed plus subject id"):
        plan(resolved)


def test_subject_seed_needs_the_complete_walk() -> None:
    capabilities = SyntheticAdapter().capabilities()
    incomplete = replace(capabilities, extras={"complete_walk": False})
    control = ClipOrderPermutation(enabled=True, rng_scope="subject_seed")
    assert control.check_capabilities(capabilities) == []
    assert any("complete" in problem for problem in control.check_capabilities(incomplete))


def test_subject_seed_on_a_subset_of_subjects_is_refused_at_plan(tmp_path: Path, no_loading: None) -> None:
    root = make_seed_tree(tmp_path, {1: THREE_DATES, 2: THREE_DATES})
    resolved = resolve_spec({
        "run": {"name": "seed_tree"},
        "dataset": {"id": "seed", "n_trials": 3, "subjects": [2]},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "controls": {"clip_order_permutation": {"enabled": True, "variant": "uniform", "rng_scope": "subject_seed"}},
        "seeds": {"model": [42], "control": [0]},
        "execution": {"n_jobs": 1, "data_roots": {"seed": str(root)}},
    })
    with pytest.raises(CapabilityError, match="subject_seed"):
        plan(resolved)


def test_subject_seed_refuses_subject_ids_that_are_not_integers() -> None:
    capabilities = SyntheticAdapter().capabilities()
    odd = replace(
        capabilities, subjects=("a", "b"), recordings=(("a", 1), ("b", 1)), sessions_per_subject={"a": 1, "b": 1}
    )
    control = ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed")
    assert any("integer" in problem for problem in control.check_capabilities(odd))
    whole = replace(capabilities, subjects=(1.0, 2.0, 3.0))
    assert control.check_capabilities(whole) == []


def test_subject_seed_warns_when_the_protocol_uses_other_subjects_recordings() -> None:
    capabilities = SyntheticAdapter().capabilities()
    control = ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed")
    across = REGISTRY.build("protocol", "cross_subject", {})
    within = REGISTRY.build("protocol", "within_subject_cross_session", {})
    assert any("own generators" in warning for warning in control.plan_warnings(capabilities, across))
    assert not any("own generators" in warning for warning in control.plan_warnings(capabilities, within))


# generator


def test_generator_shuffle_of_a_list_equals_permutation_on_the_installed_numpy() -> None:
    for seed in (0, 7, 11):
        shuffled = list(range(1, 15))
        np.random.default_rng(seed).shuffle(shuffled)
        assert shuffled == [int(t) for t in np.random.default_rng(seed).permutation(list(range(1, 15)))]


def test_pcg64_global_walk_calibration_first_reproduces_the_neutral_seeded_causal_stream() -> None:
    index = _index(n_subjects=3, n_sessions=3, n_trials=15, per_trial=1)
    control = ClipOrderPermutation(
        enabled=True, variant="calibration_first", calibration_trial=2, rng_scope="global_walk", generator="pcg64"
    )
    recordings = [(s, e) for s in range(1, 4) for e in range(1, 4)]
    assert _orders(index, control.layout(index, seed=7)) == _neutral_seeded_streams(recordings, 15)


def test_pcg64_per_recording_seeds_default_rng_from_seed_subject_and_session() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=6)
    control = ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="per_recording", generator="pcg64")
    orders = _orders(index, control.layout(index, seed=11))
    for (subject, session), seen in orders.items():
        rng = np.random.default_rng(np.random.SeedSequence([11, subject, session]))
        assert seen == [int(t) for t in rng.permutation(list(range(1, 7)))]


def test_pcg64_subject_seed_walks_default_rng_seeded_with_control_seed_plus_subject() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=6)
    control = ClipOrderPermutation(enabled=True, variant="uniform", rng_scope="subject_seed", generator="pcg64")
    orders = _orders(index, control.layout(index, seed=4))
    for subject in (1, 2):
        rng = np.random.default_rng(4 + subject)
        walked = [[int(t) for t in rng.permutation(list(range(1, 7)))] for _ in range(4)]
        assert [orders[(subject, 1)], orders[(subject, 2)]] == walked[2 * (subject - 1): 2 * subject]


def test_mt19937_keeps_the_per_recording_orders_the_control_drew_before_the_generator_parameter() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=6)
    orders = _orders(index, ClipOrderPermutation(enabled=True, generator="mt19937").layout(index, seed=11))
    for (subject, session), seen in orders.items():
        state = np.random.SeedSequence([11, subject, session]).generate_state(1)[0]
        rng = np.random.RandomState(int(state))
        assert seen == [2] + [int(t) for t in rng.permutation([1, 3, 4, 5, 6])]


def test_the_two_generators_give_different_orders() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=10)
    legacy = ClipOrderPermutation(enabled=True, rng_scope="global_walk", generator="mt19937").layout(index, seed=11)
    modern = ClipOrderPermutation(enabled=True, rng_scope="global_walk", generator="pcg64").layout(index, seed=11)
    assert not np.array_equal(legacy.order, modern.order)


def test_mt19937_is_the_default_and_the_legacy_generator() -> None:
    component = REGISTRY.get("control", "clip_order_permutation")
    assert component.defaults["generator"] == "mt19937"
    assert component.legacy["generator"] == "mt19937"
    fields = {"controls.clip_order_permutation.enabled": True, "dataset.id": "synthetic", "task.id": "classification"}
    assert legacy_for_path("controls.clip_order_permutation.generator", fields) == "mt19937"


def test_the_resolved_control_gains_only_the_generator_field() -> None:
    resolved = resolve_spec(synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True}}, seeds={"model": [42], "control": [11]}
    ))
    assert resolved.section("controls")["clip_order_permutation"] == {
        "enabled": True,
        "variant": "calibration_first",
        "calibration_trial": 2,
        "rng_scope": "per_recording",
        "generator": "mt19937",
    }


def test_an_unknown_generator_is_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="generator"):
        resolve_spec(synthetic_spec(
            controls={"clip_order_permutation": {"enabled": True, "generator": "philox"}},
            seeds={"model": [42], "control": [11]},
        ))
    with pytest.raises(ValueError, match="generator"):
        ClipOrderPermutation(generator="philox")


# variant calibration_first_fixed


def test_calibration_first_fixed_streams_the_calibration_clip_then_the_rest_in_trial_id_order() -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=6)
    orders = _orders(index, ClipOrderPermutation(
        enabled=True, variant="calibration_first_fixed", calibration_trial=4
    ).layout(index, seed=11))
    assert set(map(tuple, orders.values())) == {(4, 1, 2, 3, 5, 6)}


def test_calibration_first_fixed_reproduces_the_unshuffled_neutral_seeded_causal_stream() -> None:
    index = _index(n_subjects=2, n_sessions=3, n_trials=15, per_trial=1)
    orders = _orders(index, ClipOrderPermutation(enabled=True, variant="calibration_first_fixed").layout(index, seed=7))
    assert all(order == [2] + [t for t in range(1, 16) if t != 2] for order in orders.values())


@pytest.mark.parametrize("rng_scope", ["per_recording", "global_walk", "subject_seed"])
@pytest.mark.parametrize("generator", ["mt19937", "pcg64"])
def test_calibration_first_fixed_does_not_depend_on_the_seed_scope_or_generator(rng_scope: str, generator: str) -> None:
    index = _index(n_subjects=2, n_sessions=2, n_trials=6)
    control = ClipOrderPermutation(
        enabled=True, variant="calibration_first_fixed", rng_scope=rng_scope, generator=generator
    )
    reference = ClipOrderPermutation(enabled=True, variant="calibration_first_fixed").layout(index, seed=0)
    for seed in (0, 11, 2**31):
        assert np.array_equal(control.layout(index, seed=seed).order, reference.order)


def test_calibration_first_fixed_warns_that_the_control_seeds_do_not_change_the_stream() -> None:
    capabilities = SyntheticAdapter().capabilities()
    protocol = REGISTRY.build("protocol", "within_subject_cross_session", {"exclude_trials": [2]})
    fixed = ClipOrderPermutation(enabled=True, variant="calibration_first_fixed")
    shuffled = ClipOrderPermutation(enabled=True, variant="calibration_first")
    assert any("control seeds do not change the stream" in w for w in fixed.plan_warnings(capabilities, protocol))
    assert not any("control seeds" in w for w in shuffled.plan_warnings(capabilities, protocol))


def test_calibration_first_fixed_warns_when_the_protocol_keeps_the_calibration_trial() -> None:
    capabilities = SyntheticAdapter().capabilities()
    keeps = REGISTRY.build("protocol", "within_subject_cross_session", {})
    fixed = ClipOrderPermutation(enabled=True, variant="calibration_first_fixed")
    assert any("calibration trial 2" in warning for warning in fixed.plan_warnings(capabilities, keeps))


def test_calibration_first_fixed_does_not_claim_to_break_the_positional_correlate() -> None:
    assert ClipOrderPermutation(enabled=True, variant="calibration_first_fixed").breaks_positional_correlate is False
    assert ClipOrderPermutation(enabled=True, variant="calibration_first").breaks_positional_correlate is True
    assert ClipOrderPermutation(enabled=True, variant="uniform").breaks_positional_correlate is True


def test_calibration_first_fixed_with_a_calibration_trial_outside_the_trial_list_is_refused_at_plan(
    no_loading: None,
) -> None:
    resolved = resolve_spec(synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True, "variant": "calibration_first_fixed",
                                             "calibration_trial": 9}},
        seeds={"model": [42], "control": [1]},
    ))
    with pytest.raises(CapabilityError, match="calibration trial 9"):
        plan(resolved)


def test_calibration_first_fixed_refuses_a_recording_without_the_calibration_trial() -> None:
    index = _index(n_subjects=1, n_sessions=1, n_trials=3)
    control = ClipOrderPermutation(enabled=True, variant="calibration_first_fixed", calibration_trial=5)
    with pytest.raises(CapabilityError, match="calibration_first_fixed"):
        control.layout(index, seed=0)


# End to end


def test_a_synthetic_run_streams_each_subject_with_its_own_generator_walk() -> None:
    spec = synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True, "rng_scope": "subject_seed"}},
        seeds={"model": [42], "control": [0]},
    )
    record = run(resolve_spec(spec))
    recordings = [(s, e) for s in range(1, 4) for e in range(1, 3)]
    expected = {}
    for subject in range(1, 4):
        rng = np.random.RandomState(subject)
        for s, e in recordings:
            order = [2] + [int(t) for t in rng.permutation([1, 3, 4, 5, 6])]
            if s == subject:
                expected[f"s{s:02d}_e{e}"] = order
    assert record.stream_orders["0"] == expected
    assert record.summary["value"] is not None


def test_a_synthetic_run_with_the_fixed_variant_gives_every_control_seed_the_same_stream() -> None:
    spec = synthetic_spec(
        controls={"clip_order_permutation": {"enabled": True, "variant": "calibration_first_fixed"}},
        seeds={"model": [42], "control": [11, 12]},
    )
    resolved = resolve_spec(spec)
    assert any("control seeds do not change the stream" in warning for warning in plan(resolved).warnings)
    record = run(resolved)
    assert record.stream_orders["11"] == record.stream_orders["12"]
    assert all(order == [2, 1, 3, 4, 5, 6] for order in record.stream_orders["11"].values())


def test_calibration_first_fixed_ignores_the_seed_scope_checks_it_does_not_use() -> None:
    capabilities = SyntheticAdapter().capabilities()
    incomplete = replace(capabilities, extras={"complete_walk": False})
    across = REGISTRY.build("protocol", "cross_subject", {})
    for rng_scope in ("global_walk", "subject_seed"):
        fixed = ClipOrderPermutation(enabled=True, variant="calibration_first_fixed", rng_scope=rng_scope)
        assert fixed.check_capabilities(incomplete) == []
        warnings = fixed.plan_warnings(incomplete, across)
        assert not any("global walk" in w or "own generators" in w for w in warnings)
