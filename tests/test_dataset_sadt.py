"""The SADT adapter turns lane-departure trials into alert and drowsy epochs exactly as prep_sadt.py labels them.

The guarantees pinned here: a recording is one date of one subject, numbered
from 1 in date order, and only the first file of a date (by part, suffix, name)
is read; s05 is left out unless listed, and listing it is warned about. A
trial is a 251 or 252 deviation immediately followed by a 253 response; its
label follows the Cui 2021 rule transcribed from prep_sadt.py (label_trials),
and its epochs are the trial_window_sec before the deviation onset, cut into
epoch_sec pieces, with onsets inside the window and in the session. Planning
reads headers and events only, each file once per adapter, and not at all when
a persistent hash cache already holds its facts. Channel labels are renamed to
the modern 10-10 names, the vehicle position channel is dropped and A1/A2 are
kept, so a linked-mastoid montage plans and runs. Every fixture is a tiny .set
written into tmp_path; the one real-data test is opt-in.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.io as sio
from scipy.signal import resample_poly

from eegbench.cache import HashCache
from eegbench.datasets import sadt as sadt_module
from eegbench.datasets.sadt import SadtAdapter, label_trials, lane_departures
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, MissingDataError, SpecError
from eegbench.runner import _skeleton, execute, plan, run
from eegbench.spec import resolve_spec

FS = 100.0
LABELS = ["FP1", "T3", "T5", "A1", "A2", "vehicle position"]
ALERT_THEN_DROWSY = [0.5, 0.45, 0.55, 0.5, 0.6, 0.5, 0.45, 0.5, 2.0, 2.2, 1.9, 2.1, 2.4, 2.0, 2.3, 2.1]
MIXED = [0.6, 0.5, 0.2, 0.55, 0.5, 2.2, 2.5, 0.45, 0.5, 2.1, 2.4, 2.6, 2.3, 0.5, 2.2, 2.0]
REAL_ROOT = Path("D:/sadt_raw")


def _prep_label_trials(onset: np.ndarray, rt: np.ndarray, fs: float, min_rt: float = 0.3, alert_pctl: float = 5.0,
                       alert_mult: float = 1.5, drowsy_mult: float = 2.5,
                       global_win_sec: float = 90.0) -> np.ndarray:
    """prep_sadt.py:136-166 label_trials, transcribed line for line."""
    rt = np.asarray(rt, dtype=float)
    valid = rt >= min_rt
    lab = np.full(len(rt), -1, dtype=int)
    if valid.sum() < 2:
        return lab
    alert_rt = float(np.percentile(rt[valid], alert_pctl))
    on_sec = np.asarray(onset, dtype=float) / fs
    for i in np.where(valid)[0]:
        m = valid & (on_sec >= on_sec[i] - global_win_sec) & (on_sec <= on_sec[i])
        g = float(rt[m].mean())
        if rt[i] < alert_mult * alert_rt and g < alert_mult * alert_rt:
            lab[i] = 0
        elif rt[i] > drowsy_mult * alert_rt and g > drowsy_mult * alert_rt:
            lab[i] = 1
    return lab


def _events(rts: list[float], fs: float, first: float, spacing: float) -> list[tuple[int, float]]:
    """One deviation, response and end-of-correction triple per trial, as 1-based latencies."""
    events: list[tuple[int, float]] = []
    for i, rt in enumerate(rts):
        deviation = round((first + i * spacing) * fs) + 1
        response = deviation + round(rt * fs)
        events += [(251 if i % 2 == 0 else 252, float(deviation)), (253, float(response)),
                   (254, float(response + fs))]
    return events


def _write_sadt(
    path: Path,
    rts: list[float],
    *,
    fs: float = FS,
    labels: list[str] | None = None,
    first: float = 20.0,
    spacing: float = 10.0,
    events: list[tuple[Any, float]] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """A .set in SADT's layout: one EEG struct, samples embedded, numeric event types as doubles."""
    labels = LABELS if labels is None else labels
    pnts = int(round((first + spacing * max(len(rts) - 1, 0) + 10.0) * fs))
    data = np.random.default_rng(seed).normal(size=(len(labels), pnts)).astype(np.float32)
    chanlocs = np.zeros((1, len(labels)), dtype=[("labels", "O")])
    for i, name in enumerate(labels):
        chanlocs[0, i]["labels"] = name
    event_list = _events(rts, fs, first, spacing) if events is None else events
    event = np.zeros((1, len(event_list)), dtype=[("type", "O"), ("latency", "O")])
    for i, (kind, latency) in enumerate(event_list):
        event[0, i]["type"] = np.array([[float(kind)]])
        event[0, i]["latency"] = np.array([[float(latency)]])
    fields = {"nbchan": len(labels), "pnts": pnts, "srate": float(fs), "trials": 1, "chanlocs": chanlocs,
              "event": event, "data": data}
    sio.savemat(path, {"EEG": fields})
    return data


def _tree(base: Path, files: dict[str, list[float]]) -> Path:
    root = base / "sadt_raw"
    root.mkdir()
    for number, (name, rts) in enumerate(sorted(files.items())):
        _write_sadt(root / name, rts, seed=number)
    return root


def _adapter(**params: Any) -> SadtAdapter:
    return SadtAdapter(**{"fs": FS, **params})


def _spec(root: Path, **sections: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "sadt_tree"},
        "dataset": {"id": "sadt", "fs": FS, "epoch_sec": 1.0},
        "montage": {"id": "all_channels", "rereference": "linked_mastoid", "mastoids": ["A1", "A2"]},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1, "data_roots": {"sadt": str(root)}},
    }
    spec.update(sections)
    return spec


@pytest.fixture()
def two_by_two(tmp_path: Path) -> Path:
    return _tree(tmp_path, {
        "s01_051017m.set": ALERT_THEN_DROWSY,
        "s01_060227n.set": MIXED,
        "s02_050921m.set": MIXED,
        "s02_051115m.set": ALERT_THEN_DROWSY,
    })


# The label rule


@pytest.mark.parametrize("params", [
    pytest.param({}, id="defaults"),
    pytest.param({"min_rt": 0.5, "alert_pctl": 20.0, "alert_mult": 1.2, "drowsy_mult": 1.8,
                  "global_win_sec": 30.0}, id="other-parameters"),
])
def test_the_label_rule_matches_a_transcription_of_prep_sadt(params: dict[str, float]) -> None:
    rng = np.random.default_rng(11)
    for _ in range(20):
        n = int(rng.integers(0, 60))
        onset = np.sort(rng.choice(np.arange(0, 500 * 1800), size=n, replace=False)).astype(float)
        rt = np.where(rng.random(n) < 0.5, rng.uniform(0.2, 0.9, n), rng.uniform(0.9, 4.0, n))
        expected = _prep_label_trials(onset, rt, 500.0, **params)
        labels, _ = label_trials(
            onset, rt, 500.0,
            min_rt=params.get("min_rt", 0.3), alert_percentile=params.get("alert_pctl", 5.0),
            alert_factor=params.get("alert_mult", 1.5), drowsy_factor=params.get("drowsy_mult", 2.5),
            global_window_sec=params.get("global_win_sec", 90.0),
        )
        assert np.array_equal(labels, expected)


def test_a_session_with_fewer_than_two_valid_reaction_times_gets_no_label() -> None:
    labels, alert_rt = label_trials(
        np.array([0.0, 5000.0, 9000.0]), np.array([0.1, 0.5, 0.2]), 500.0, min_rt=0.3, alert_percentile=5.0,
        alert_factor=1.5, drowsy_factor=2.5, global_window_sec=90.0,
    )
    assert labels.tolist() == [-1, -1, -1] and alert_rt is None


def test_a_trial_is_a_deviation_immediately_followed_by_a_response() -> None:
    events = (
        ("251", 100.0), ("253", 400.0), ("254", 900.0),   # a trial
        ("252", 1000.0), ("254", 1200.0), ("253", 1300.0),   # the response does not follow the deviation
        ("255", 1400.0), ("252", 2000.0), ("253", 2250.0),   # 255 is not a deviation or a response
        ("251", 3000.0),   # a last deviation without a response
    )
    assert lane_departures(events) == [(100.0, 400.0), (2000.0, 2250.0)]


# Recordings, sessions and subjects


def test_a_session_is_a_date_and_only_the_first_file_of_a_date_is_read(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "s01_051017m.set": ALERT_THEN_DROWSY,
        "s01_060926_2n.set": MIXED,
        "s01_060926_1n.set": ALERT_THEN_DROWSY,
        "s01_060227n.set": MIXED,
    })
    adapter = _adapter()
    capabilities = adapter.capabilities(root)
    assert capabilities.recordings == ((1, 1), (1, 2), (1, 3))
    assert capabilities.sessions_per_subject == {1: 3}
    rows = adapter.manifest(root)
    assert [(row["session_id"], row["date"], row["file"]) for row in rows] == [
        (1, "20051017", "s01_051017m.set"), (2, "20060227", "s01_060227n.set"), (3, "20060926", "s01_060926_1n.set"),
    ]
    assert rows[2]["same_date_files"] == ["s01_060926_2n.set"]
    assert rows[0]["same_date_files"] == []
    assert all(len(row["sha256"]) == 64 for row in rows)


def test_s05_is_left_out_by_default_and_listing_it_reads_it_with_a_warning(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "s04_051130m.set": ALERT_THEN_DROWSY, "s05_051120m.set": ALERT_THEN_DROWSY, "s06_051119m.set": MIXED,
    })
    default = _adapter().capabilities(root)
    assert default.subjects == (4, 6)
    assert not default.extras["warnings"]
    listed = _adapter(subjects=[5, 4]).capabilities(root)
    assert listed.subjects == (4, 5)
    assert any("s05" in warning and "s04_051130m.set" in warning for warning in listed.extras["warnings"])


def test_the_manifest_rows_of_the_two_files_that_hold_the_same_eeg_name_each_other(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "s04_051130m.set": ALERT_THEN_DROWSY, "s05_051120m.set": ALERT_THEN_DROWSY, "s05_060308n.set": MIXED,
        "s06_051119m.set": MIXED,
    })
    adapter = _adapter(subjects=[4, 5, 6])
    rows = {row["file"]: row["same_eeg_files"] for row in adapter.manifest(root)}
    assert rows == {
        "s04_051130m.set": ["s05_051120m.set"], "s05_051120m.set": ["s04_051130m.set"], "s05_060308n.set": [],
        "s06_051119m.set": [],
    }
    carried = {e.dataset_meta["recordings"][0]["file"]: e.dataset_meta["recordings"][0] for e in
               adapter.iter_recordings(root)}
    assert carried["s05_051120m.set"]["same_eeg_files"] == ["s04_051130m.set"]


def test_a_run_that_lists_s05_keeps_the_duplicate_in_its_record(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "s04_051130m.set": ALERT_THEN_DROWSY, "s04_060227n.set": MIXED,
        "s05_051120m.set": ALERT_THEN_DROWSY, "s05_060227n.set": MIXED,
    })
    spec = _spec(root)
    spec["dataset"]["subjects"] = [4, 5]
    planned = plan(resolve_spec(spec))
    assert any("s05" in warning for warning in planned.capabilities.extras["warnings"])
    record = execute(planned)
    same = {row["file"]: row["same_eeg_files"] for row in record.data["recordings"]}
    assert same["s05_051120m.set"] == ["s04_051130m.set"]
    assert same["s04_051130m.set"] == ["s05_051120m.set"]
    assert same["s04_060227n.set"] == same["s05_060227n.set"] == []


def test_listing_s05_and_leaving_a_recording_out_are_warned_about_in_the_plan_and_the_record(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "s04_051130m.set": ALERT_THEN_DROWSY, "s04_060227n.set": MIXED, "s04_060310n.set": [0.1, 0.1, 0.1, 0.1],
        "s05_051120m.set": ALERT_THEN_DROWSY, "s05_060227n.set": MIXED,
    })
    spec = _spec(root)
    spec["dataset"]["subjects"] = [4, 5]
    planned = plan(resolve_spec(spec))
    assert any("s05" in warning and "s04_051130m.set" in warning for warning in planned.warnings)
    assert any("s04_060310n.set" in warning for warning in planned.warnings)
    record = execute(planned)
    assert any("s05" in warning and "s04_051130m.set" in warning for warning in record.warnings)
    assert any("s04_060310n.set" in warning for warning in record.warnings)


@pytest.mark.parametrize("params", [{"subjects": []}, {"sessions": []}], ids=["subjects", "sessions"])
def test_an_empty_selection_list_is_refused_when_the_adapter_is_built_directly(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="empty"):
        SadtAdapter(**params)


def test_subject_and_session_filters_select_recordings_without_changing_them(two_by_two: Path) -> None:
    adapter = _adapter()
    full = {(int(e.index.subject_id[0]), int(e.index.session_id[0])): e for e in adapter.iter_recordings(two_by_two)}
    alone = list(_adapter().iter_recordings(two_by_two, subjects=[2], sessions=[1]))
    assert len(alone) == 1
    assert np.array_equal(alone[0].x, full[(2, 1)].x)
    assert np.array_equal(alone[0].index.trial_id, full[(2, 1)].index.trial_id)
    assert _adapter(subjects=[2], sessions=[2]).capabilities(two_by_two).recordings == ((2, 2),)


def test_a_set_file_whose_name_does_not_parse_is_refused_rather_than_skipped(two_by_two: Path) -> None:
    _write_sadt(two_by_two / "s03-051017m.set", ALERT_THEN_DROWSY)
    with pytest.raises(MissingDataError, match=r"s03-051017m\.set"):
        _adapter().capabilities(two_by_two)


def test_subjects_or_sessions_that_are_not_on_disk_stop_planning(two_by_two: Path) -> None:
    with pytest.raises(CapabilityError, match=r"\[7\]"):
        _adapter(subjects=[1, 7]).capabilities(two_by_two)
    with pytest.raises(CapabilityError, match=r"\[3\]"):
        _adapter(sessions=[3]).capabilities(two_by_two)


def test_without_a_data_root_the_adapter_says_the_data_is_missing_at_once() -> None:
    started = time.perf_counter()
    with pytest.raises(MissingDataError, match="sadt"):
        SadtAdapter().capabilities(None)
    assert time.perf_counter() - started < 1.0


# Capabilities from headers and events alone


def test_capabilities_declare_trials_labels_and_epochs_from_headers_and_events(
    two_by_two: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("samples were read while planning")

    monkeypatch.setattr(sadt_module, "read_set_data", must_not_read)
    adapter = _adapter(epoch_sec=1.0)
    capabilities = adapter.capabilities(two_by_two)
    adapter.manifest(two_by_two)
    onset = np.array([(20.0 + 10.0 * i) * FS for i in range(len(MIXED))])
    expected = _prep_label_trials(onset, np.array(MIXED), FS)
    by_recording = capabilities.extras["trial_labels_by_recording"]
    assert by_recording[(1, 2)] == {i + 1: int(label) for i, label in enumerate(expected) if label >= 0}
    assert set(by_recording[(1, 2)].values()) == {0, 1}
    assert capabilities.trial_labels == {}
    assert capabilities.trial_ids == tuple(sorted(set().union(*(set(t) for t in by_recording.values()))))
    assert capabilities.label_level is LabelLevel.TRIAL
    assert capabilities.label_names == ("alert", "drowsy")
    assert capabilities.cross_day is True
    assert capabilities.repeated_stimuli is False
    assert (capabilities.min_epochs_per_trial, capabilities.max_epochs_per_trial) == (4, 4)
    assert (capabilities.hop_sec, capabilities.epoch_sec, capabilities.fs) == (1.0, 1.0, FS)
    assert capabilities.ch_names == ("FP1", "T7", "P7", "A1", "A2")


def test_the_planning_skeleton_holds_each_recordings_own_labelled_trials(two_by_two: Path) -> None:
    capabilities = _adapter().capabilities(two_by_two)
    by_recording = capabilities.extras["trial_labels_by_recording"]
    assert capabilities.trial_ids_by_recording == {key: tuple(sorted(labels)) for key, labels in by_recording.items()}
    assert len({trials for trials in capabilities.trial_ids_by_recording.values()}) > 1
    skeleton = _skeleton(capabilities)
    assert skeleton is not None
    assert skeleton.n_epochs == sum(len(labels) for labels in by_recording.values())
    assert skeleton.n_epochs < len(capabilities.recordings) * len(capabilities.trial_ids)
    for (subject, session), labels in by_recording.items():
        rows = (skeleton.subject_id == subject) & (skeleton.session_id == session)
        assert skeleton.trial_id[rows].tolist() == sorted(labels)


def test_planning_a_run_reads_no_samples(two_by_two: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("samples were read while planning")

    monkeypatch.setattr(sadt_module, "read_set_data", must_not_read)
    planned = plan(resolve_spec(_spec(two_by_two)))
    assert planned.capabilities.recordings == ((1, 1), (1, 2), (2, 1), (2, 2))
    assert len(planned.manifest_rows) == 4


def test_the_plan_warns_that_state_carried_across_trials_counts_streamed_epochs_not_drive_seconds(
    two_by_two: Path,
) -> None:
    # The stream holds only each trial's 4 s window, and the fixture's deviations are 10 s apart.
    assert _adapter().capabilities(two_by_two).extras["stream_gaps"] is True
    gap = "trials are not contiguous in session time"
    across = plan(resolve_spec(_spec(two_by_two, baseline={"id": "causal_warmup_z", "warmup_sec": 2.0})))
    assert any(gap in warning and "baseline 'causal_warmup_z'" in warning for warning in across.warnings)
    lagged = plan(resolve_spec(_spec(two_by_two, assembly={"id": "contrast_lag", "lags_sec": [0, 1]})))
    assert any(gap in warning and "assembly 'contrast_lag'" in warning for warning in lagged.warnings)
    within_trial = plan(resolve_spec(_spec(two_by_two, smoother={"id": "ewma", "half_life_sec": 2.0})))
    assert not any(gap in warning for warning in within_trial.warnings)
    whole_session = plan(resolve_spec(_spec(two_by_two, baseline={"id": "whole_session_z"})))
    assert not any(gap in warning for warning in whole_session.warnings)
    assert not any(gap in warning for warning in plan(resolve_spec(_spec(two_by_two))).warnings)


def test_each_header_is_read_once_per_adapter_and_a_persistent_hash_cache_keeps_the_facts(
    two_by_two: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []
    real = sadt_module.read_set_header

    def counting(path: Path, **kwargs: Any) -> Any:
        reads.append(Path(path).name)
        return real(path, **kwargs)

    monkeypatch.setattr(sadt_module, "read_set_header", counting)
    adapter = _adapter()
    first = adapter.capabilities(two_by_two)
    adapter.capabilities(two_by_two)
    adapter.manifest(two_by_two)
    assert sorted(reads) == sorted(p.name for p in two_by_two.glob("*.set"))

    reads.clear()
    cached = _adapter()
    cached.hash_cache = HashCache(tmp_path / "cache")
    cached.capabilities(two_by_two)
    assert len(reads) == 4
    reads.clear()
    again = _adapter()
    again.hash_cache = HashCache(tmp_path / "cache")
    assert again.capabilities(two_by_two).extras == first.extras
    assert reads == []

    _write_sadt(two_by_two / "s02_050921m.set", ALERT_THEN_DROWSY, seed=9)
    changed = _adapter()
    changed.hash_cache = HashCache(tmp_path / "cache")
    labels = changed.capabilities(two_by_two).extras["trial_labels_by_recording"]
    assert reads == ["s02_050921m.set"]
    assert labels[(2, 1)] == labels[(1, 1)]


def test_a_file_changed_after_planning_is_refused_even_with_its_size_and_modification_time_kept(
    two_by_two: Path,
) -> None:
    planned = plan(resolve_spec(_spec(two_by_two)))
    path = two_by_two / "s02_051115m.set"
    before = path.stat()
    _write_sadt(path, ALERT_THEN_DROWSY, seed=99)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    with pytest.raises(CapabilityError, match="does not match the data manifest"):
        execute(planned)


def test_a_recording_without_a_labelled_trial_is_left_out_with_a_warning(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"s01_051017m.set": ALERT_THEN_DROWSY, "s01_060227n.set": [0.1, 0.2, 0.5]})
    adapter = _adapter()
    capabilities = adapter.capabilities(root)
    assert capabilities.recordings == ((1, 1),)
    assert any("s01_060227n.set" in warning for warning in capabilities.extras["warnings"])
    assert [row["session_id"] for row in adapter.manifest(root)] == [1]
    assert [int(e.index.session_id[0]) for e in adapter.iter_recordings(root)] == [1]


def test_duplicate_deviation_onsets_are_refused(tmp_path: Path) -> None:
    root = tmp_path / "sadt_raw"
    root.mkdir()
    events = _events(ALERT_THEN_DROWSY, FS, 20.0, 10.0) + [(251, 2001.0), (253, 2051.0)]
    _write_sadt(root / "s01_051017m.set", ALERT_THEN_DROWSY, events=events)
    with pytest.raises(MissingDataError, match=r"s01_051017m\.set.*duplicate deviation onset.*2000"):
        _adapter().capabilities(root)


def test_recordings_that_disagree_on_their_channels_are_refused(two_by_two: Path) -> None:
    _write_sadt(two_by_two / "s02_051115m.set", ALERT_THEN_DROWSY, labels=["FP1", "T3", "T5", "A1", "A2", "O1"])
    with pytest.raises(MissingDataError, match="disagree on their channels"):
        _adapter().capabilities(two_by_two)


# Epochs


def test_each_trial_contributes_the_window_that_ends_at_its_deviation_onset(tmp_path: Path) -> None:
    root = tmp_path / "sadt_raw"
    root.mkdir()
    data = _write_sadt(root / "s01_051017m.set", ALERT_THEN_DROWSY)
    adapter = _adapter()
    epochs = next(adapter.iter_recordings(root))
    onset = np.array([round((20.0 + 10.0 * i) * FS) for i in range(len(ALERT_THEN_DROWSY))])
    expected = _prep_label_trials(onset.astype(float), np.array(ALERT_THEN_DROWSY), FS)
    kept = np.flatnonzero(expected >= 0)
    assert epochs.index.trial_id.tolist() == (kept + 1).tolist()
    assert epochs.index.label.tolist() == expected[kept].tolist()
    assert epochs.ch_names == ("FP1", "T7", "P7", "A1", "A2")
    for row, trial in enumerate(kept):
        window = data[:5, onset[trial] - 400:onset[trial]].astype(np.float64)
        assert np.array_equal(epochs.x[row], window)
    assert np.array_equal(epochs.index.onset_sec, np.zeros(len(kept)))
    assert np.allclose(epochs.index.session_onset_sec, (onset[kept] - 400) / FS)
    assert len(set(epochs.index.stimulus_id.tolist())) == len(kept)
    assert epochs.index.hop_sec == 4.0 and epochs.index.fs == FS
    assert epochs.dataset_meta["recordings"] == adapter.manifest(root)
    assert epochs.dataset_meta["resample"] == {"native_fs": FS, "fs": FS, "up": 1, "down": 1}


def test_epoch_sec_cuts_the_window_into_consecutive_epochs(tmp_path: Path) -> None:
    root = tmp_path / "sadt_raw"
    root.mkdir()
    data = _write_sadt(root / "s01_051017m.set", ALERT_THEN_DROWSY)
    epochs = next(_adapter(epoch_sec=1.0).iter_recordings(root))
    first = int(epochs.index.trial_id[0]) - 1
    end = round((20.0 + 10.0 * first) * FS)
    assert epochs.index.onset_sec[:4].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert np.allclose(epochs.index.session_onset_sec[:4], (end - 400 + 100 * np.arange(4)) / FS)
    for k in range(4):
        assert np.array_equal(epochs.x[k], data[:5, end - 400 + 100 * k:end - 300 + 100 * k].astype(np.float64))
    assert np.array_equal(epochs.index.trial_id[:4], np.full(4, first + 1))


def test_a_trial_whose_window_starts_before_the_recording_is_dropped_but_still_counts_for_the_labels(
    tmp_path: Path,
) -> None:
    root = tmp_path / "sadt_raw"
    root.mkdir()
    _write_sadt(root / "s01_051017m.set", ALERT_THEN_DROWSY, first=2.0)
    capabilities = _adapter().capabilities(root)
    onset = np.array([(2.0 + 10.0 * i) * FS for i in range(len(ALERT_THEN_DROWSY))])
    expected = _prep_label_trials(onset, np.array(ALERT_THEN_DROWSY), FS)
    assert expected[0] == 0
    labels = capabilities.extras["trial_labels_by_recording"][(1, 1)]
    assert 1 not in labels
    assert labels == {i + 1: int(v) for i, v in enumerate(expected) if v >= 0 and i > 0}


def test_another_fs_resamples_the_whole_recording_before_the_windows_are_cut(tmp_path: Path) -> None:
    root = tmp_path / "sadt_raw"
    root.mkdir()
    data = _write_sadt(root / "s01_051017m.set", ALERT_THEN_DROWSY)
    epochs = next(_adapter(fs=50.0).iter_recordings(root))
    resampled = resample_poly(data[:5].astype(np.float64), 1, 2, axis=1)
    first = int(epochs.index.trial_id[0]) - 1
    end = round((20.0 + 10.0 * first) * FS) // 2
    assert np.array_equal(epochs.x[0], resampled[:, end - 200:end])
    assert epochs.index.fs == 50.0 and epochs.n_samples == 200
    assert epochs.dataset_meta["resample"] == {"native_fs": FS, "fs": 50.0, "up": 1, "down": 2}


def test_channel_names_as_recorded_keeps_the_old_temporal_labels(two_by_two: Path) -> None:
    assert _adapter(channel_names="as_recorded").capabilities(two_by_two).ch_names == ("FP1", "T3", "T5", "A1", "A2")


# Refusals at resolve


@pytest.mark.parametrize("dataset, message", [
    pytest.param({"epoch_sec": 3.0}, "divide", id="epoch-does-not-divide-window"),
    pytest.param({"epoch_sec": 0.0033}, "whole number of samples", id="epoch-not-whole-samples"),
    pytest.param({"fs": 333.3}, "1000", id="resample-ratio-too-large"),
    pytest.param({"alert_factor": 3.0}, "drowsy_factor", id="alert-factor-above-drowsy-factor"),
    pytest.param({"alert_percentile": 120.0}, "alert_percentile", id="percentile-out-of-range"),
    pytest.param({"subjects": []}, "empty", id="empty-subject-list"),
    pytest.param({"channel_names": "legacy"}, "channel_names", id="unknown-naming"),
])
def test_invalid_dataset_parameters_are_refused_at_resolve(tmp_path: Path, dataset: dict[str, Any],
                                                           message: str) -> None:
    spec = _spec(tmp_path)
    spec["dataset"] = {"id": "sadt", **dataset}
    with pytest.raises(SpecError, match=message):
        resolve_spec(spec)


def test_the_adapter_resolves_from_its_defaults() -> None:
    adapter = SadtAdapter()
    assert adapter.id == "sadt" and adapter.identity_fields == ("sha256",)
    assert (adapter.fs, adapter.epoch_sec, adapter.trial_window_sec) == (500.0, 4.0, 4.0)


# End to end


def test_a_run_on_a_miniature_sadt_tree_with_a_linked_mastoid_montage_completes(two_by_two: Path) -> None:
    record = run(resolve_spec(_spec(two_by_two)))
    assert record.summary["metric"]
    assert [row["file"] for row in record.data["recordings"]] == [
        "s01_051017m.set", "s01_060227n.set", "s02_050921m.set", "s02_051115m.set",
    ]
    assert all(
        meta["rereference"] == "linked_mastoid" and meta["reference_channels"] == ["A1", "A2"]
        for meta in record.data["montage"].values()
    )


# The reaction-time target


def test_no_target_by_default_and_reaction_time_puts_each_trials_rt_on_its_epochs(tmp_path: Path) -> None:
    root = tmp_path / "sadt_raw"
    root.mkdir()
    _write_sadt(root / "s01_051017m.set", MIXED)
    plain = _adapter(epoch_sec=1.0)
    assert plain.capabilities(root).target_name is None
    assert next(plain.iter_recordings(root)).index.target is None
    timed = _adapter(epoch_sec=1.0, target="reaction_time")
    capabilities = timed.capabilities(root)
    assert (capabilities.target_name, capabilities.target_level) == ("reaction_time", LabelLevel.TRIAL)
    epochs = next(timed.iter_recordings(root))
    reference = next(plain.iter_recordings(root))
    assert np.array_equal(epochs.index.trial_id, reference.index.trial_id), "the trials are the labelled ones"
    assert np.array_equal(epochs.index.label, reference.index.label) and np.array_equal(epochs.x, reference.x)
    rt = np.array([round(value * FS) / FS for value in MIXED])
    assert epochs.index.target_name == "reaction_time"
    assert np.allclose(epochs.index.target, rt[epochs.index.trial_id - 1], rtol=0, atol=1e-12)
    assert (epochs.index.target >= 0.3).all(), "a labelled trial has a valid RT"


def test_the_target_parameter_defaults_to_none_with_that_legacy_and_refuses_other_values(tmp_path: Path) -> None:
    from eegbench.registry import REGISTRY

    component = REGISTRY.get("dataset", "sadt")
    assert component.defaults["target"] == "none" and component.legacy["target"] == "none"
    spec = _spec(tmp_path)
    spec["dataset"] = {"id": "sadt", "target": "response_time"}
    with pytest.raises(SpecError, match="target"):
        resolve_spec(spec)


def test_a_reaction_time_regression_runs_on_a_miniature_sadt_tree(two_by_two: Path) -> None:
    spec = _spec(two_by_two, task={"id": "regression"}, model={"id": "ridge"})
    spec["dataset"] = {**spec["dataset"], "target": "reaction_time"}
    record = run(resolve_spec(spec))
    assert record.derived["target_name"] == "reaction_time" and record.derived["target_level"] == "trial"
    assert record.summary["metric"] == "mae" and record.summary["value"] is not None
    rts = {round(value * FS) / FS for value in ALERT_THEN_DROWSY + MIXED}
    for fold in record.folds:
        assert fold.kind == "regression"
        assert all(any(abs(value - rt) < 1e-12 for rt in rts) for value in fold.rows["y_true"].tolist())


@pytest.mark.skipif(
    os.environ.get("EEGBENCH_REAL_DATA") != "1" or not REAL_ROOT.is_dir(),
    reason="opt-in: set EEGBENCH_REAL_DATA=1 with the SADT release at D:/sadt_raw",
)
def test_real_sadt_s01_first_session_matches_the_counts_prep_sadt_recorded() -> None:
    """prep_sadt.py's sessions.json for s01_051017m.set: alert-RT 0.6338 s, 31 alert and 35 drowsy trials."""
    adapter = SadtAdapter(subjects=[1], sessions=[1])
    capabilities = adapter.capabilities(REAL_ROOT)
    assert capabilities.recordings == ((1, 1),)
    labels = list(capabilities.extras["trial_labels_by_recording"][(1, 1)].values())
    assert np.bincount(labels, minlength=2).tolist() == [31, 35]
    epochs = next(adapter.iter_recordings(REAL_ROOT))
    assert epochs.x.shape == (66, 32, 2000)
    assert {"T7", "T8", "P7", "P8", "A1", "A2"} <= set(epochs.ch_names)
    assert np.isclose(epochs.dataset_meta["alert_rt_sec"], 0.6338)
    assert epochs.dataset_meta["recordings"][0]["file"] == "s01_051017m.set"
