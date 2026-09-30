"""The Dortmund adapter reads resting blocks from EDF files into trials with the labels the spec asks for.

Every recording is (subject, session); each requested resting block is one
trial with a fixed id and a stimulus id naming the block; the label is the eye
state of the block, or the subject's sex, age class or identity from
participants.tsv. Capabilities come from file names and EDF headers alone, so
planning never reads samples. Epochs are non-overlapping windows of the block
after trimming, at the target rate, with channels read by name. Every test
builds a miniature tree of small EDF files in tmp_path; the one real-data test
runs only when EEGBENCH_REAL_DATA=1 and the data folder exists.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.signal import resample_poly

from conftest import synthetic_spec
from eegbench.cache import HashCache
from eegbench.datasets import dortmund
from eegbench.datasets.dortmund import CHANNELS, DortmundAdapter
from eegbench.errors import CapabilityError, MissingDataError, ShortcutBlocked, SpecError
from eegbench.epochs import LabelLevel
from eegbench.registry import REGISTRY
from eegbench.runner import _skeleton, plan, run
from eegbench.spec import resolve_spec
from eegbench.spec.fingerprint import values_equal

NATIVE = 100
PMIN, PMAX, DMIN, DMAX = -3276.8, 3276.7, -32768, 32767
ALL_TASKS = ["EyesClosed_pre", "EyesOpen_pre", "EyesClosed_post"]
FILE_TASKS = {"EyesClosed_pre": ("EyesClosed", "pre"), "EyesOpen_pre": ("EyesOpen", "pre"),
              "EyesClosed_post": ("EyesClosed", "post")}
PEOPLE = {1: ("F", 30), 2: ("M", 50), 3: ("F", 45), 4: ("M", 61)}
"""Subject 4 has a participants.tsv row but no folder."""


def _field(value: Any, width: int) -> bytes:
    text = str(value)
    assert len(text) <= width, text
    return text.ljust(width).encode("ascii")


def _write_edf(path: Path, labels: list[str], digital: np.ndarray, fs: int) -> None:
    """A plain EDF file with one-second records, every signal at fs and scaled by 0.1 uV per step."""
    ns, n_samples = digital.shape
    n_records = n_samples // fs
    header = (
        _field("0", 8) + _field("X X X X", 80) + _field("Startdate X X X X", 80) + _field("22.05.24", 8)
        + _field("10.23.48", 8) + _field(256 + 256 * ns, 8) + _field("", 44) + _field(n_records, 8)
        + _field(1, 8) + _field(ns, 4)
    )
    columns = (("label", labels), ("transducer", [""] * ns), ("unit", ["uV"] * ns), ("pmin", [PMIN] * ns),
               ("pmax", [PMAX] * ns), ("dmin", [DMIN] * ns), ("dmax", [DMAX] * ns), ("prefilter", [""] * ns),
               ("spr", [fs] * ns), ("reserved", [""] * ns))
    widths = {"label": 16, "transducer": 80, "unit": 8, "pmin": 8, "pmax": 8, "dmin": 8, "dmax": 8,
              "prefilter": 80, "spr": 8, "reserved": 32}
    for key, values in columns:
        header += b"".join(_field(value, widths[key]) for value in values)
    records = digital.reshape(ns, n_records, fs).transpose(1, 0, 2).astype("<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + records)


def _physical(digital: np.ndarray) -> np.ndarray:
    return (digital.astype(np.float64) - DMIN) * (PMAX - PMIN) / (DMAX - DMIN) + PMIN


def _edf_path(root: Path, subject: int, session: int, task: str) -> Path:
    name, acq = FILE_TASKS[task]
    sub = f"sub-{subject:03d}"
    return root / sub / f"ses-{session}" / "eeg" / f"{sub}_ses-{session}_task-{name}_acq-{acq}_eeg.edf"


def _tree(
    tmp_path: Path,
    layout: dict[int, dict[int, dict[str, int]]] | None = None,
    *,
    fs: int = NATIVE,
    people: dict[int, tuple[str, float]] | None = None,
    labels: dict[tuple[int, int, str], list[str]] | None = None,
) -> tuple[Path, dict[tuple[int, int, str], np.ndarray]]:
    """A miniature ds005385 tree: EDF files of 64 EEG channels plus Status, and participants.tsv.

    layout maps subject -> session -> task -> seconds. The default is two complete subjects with both sessions
    and a third with only its first-session eyes-closed block, as the single-session participants on disk have.
    Returns the root and the digital EEG samples written per (subject, session, task), in CHANNELS order.
    """
    if layout is None:
        full = {task: 6 for task in ALL_TASKS}
        layout = {1: {1: full, 2: full}, 2: {1: full, 2: full}, 3: {1: {"EyesClosed_pre": 6}}}
    root = tmp_path / "dortmund_ds005385"
    root.mkdir()
    rng = np.random.default_rng(0)
    written: dict[tuple[int, int, str], np.ndarray] = {}
    for subject, sessions in layout.items():
        for session, tasks in sessions.items():
            for task, seconds in tasks.items():
                eeg = rng.integers(-3000, 3000, size=(len(CHANNELS), seconds * fs)).astype(np.int16)
                status = np.zeros((1, seconds * fs), dtype=np.int16)
                order = (labels or {}).get((subject, session, task), list(CHANNELS))
                rows = [eeg[CHANNELS.index(label)] if label in CHANNELS else eeg[0] for label in order]
                _write_edf(_edf_path(root, subject, session, task), order + ["Status"],
                           np.vstack(rows + [status]), fs)
                written[(subject, session, task)] = eeg
    with open(root / "participants.tsv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["participant_id", "sex", "age", "handedness", "session1", "late_ses1", "session2",
                         "late_ses2"])
        for subject, (sex, age) in (people or PEOPLE).items():
            writer.writerow([f"sub-{subject:03d}", sex, age, "right", "yes", "0", "yes", "0"])
    return root, written


def _spec(root: Path, **dataset: Any) -> dict[str, Any]:
    return {
        "run": {"name": "dortmund_tree"},
        "dataset": {"id": "dortmund", "fs": float(NATIVE), "epoch_sec": 1.0, **dataset},
        "features": {"id": "de_stft"},
        "assembly": {"id": "flatten"},
        "protocol": {"id": "within_subject_cross_session", "short_subjects": "skip"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "seeds": {"model": [42]},
        "execution": {"n_jobs": 1, "data_roots": {"dortmund": str(root)}},
    }


def _adapter(**params: Any) -> DortmundAdapter:
    return DortmundAdapter(**{"fs": float(NATIVE), "epoch_sec": 1.0, **params})


def test_the_adapter_is_registered_under_its_class_id_and_needs_a_data_root(tmp_path: Path) -> None:
    component = REGISTRY.get("dataset", "dortmund")
    adapter = component.factory(**component.defaults)
    assert adapter.id == "dortmund"
    assert isinstance(adapter.hash_cache, HashCache)
    assert adapter.identity_fields
    started = time.perf_counter()
    with pytest.raises(MissingDataError, match="dortmund"):
        adapter.capabilities(None)
    assert time.perf_counter() - started < 1.0
    with pytest.raises(MissingDataError, match="sub-"):
        adapter.capabilities(tmp_path / "nowhere")


def test_capabilities_come_from_file_names_and_edf_headers_without_reading_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _tree(tmp_path)

    def no_samples(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("capabilities read samples")

    monkeypatch.setattr(dortmund, "read_edf_data", no_samples)
    capabilities = _adapter().capabilities(root)
    assert capabilities.dataset_id == "dortmund"
    assert capabilities.recordings == ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1))
    assert capabilities.subjects == (1, 2, 3)
    assert dict(capabilities.sessions_per_subject) == {1: 2, 2: 2, 3: 1}
    assert capabilities.session_ids == (1, 2)
    assert capabilities.trial_ids == (1, 2)
    assert capabilities.n_trials_per_session is None, "subject 3's one recording holds one of the two blocks"
    assert capabilities.label_level is LabelLevel.TRIAL
    assert capabilities.label_names == ("EyesClosed", "EyesOpen")
    assert dict(capabilities.trial_labels) == {1: 0, 2: 1}
    assert capabilities.cross_day is True
    assert capabilities.repeated_stimuli is True
    assert capabilities.ch_names == CHANNELS
    assert capabilities.fs == NATIVE
    assert capabilities.hop_sec == capabilities.epoch_sec == 1.0
    assert capabilities.min_epochs_per_trial == capabilities.max_epochs_per_trial == 6
    assert capabilities.extras["incomplete_subjects"] == {"3": ["ses-1/EyesOpen_pre", "ses-2"]}


def test_the_default_tasks_are_the_two_pre_blocks_and_the_channels_are_the_64_eeg_electrodes() -> None:
    adapter = DortmundAdapter()
    assert adapter.tasks == ("EyesClosed_pre", "EyesOpen_pre")
    assert adapter.label == "eye_state"
    assert adapter.fs == 1000.0 and adapter.epoch_sec == 4.0 and adapter.trim_sec == 0.0
    assert len(CHANNELS) == 64 and len(set(CHANNELS)) == 64 and "Status" not in CHANNELS
    assert {"T7", "T8", "P7", "P8", "TP9", "TP10", "Fp1", "Fp2", "Oz"} <= set(CHANNELS)


def test_trial_ids_are_fixed_per_task_and_stimulus_ids_name_the_task(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    epochs = _adapter(tasks=["EyesClosed_post", "EyesClosed_pre", "EyesOpen_pre"]).load(root)
    for trial, task in ((1, "EyesClosed_pre"), (2, "EyesOpen_pre"), (3, "EyesClosed_post")):
        rows = epochs.index.trial_id == trial
        assert set(epochs.index.stimulus_id[rows].tolist()) == {task}
    single = (epochs.index.subject_id == 3)
    assert set(epochs.index.trial_id[single].tolist()) == {1}


def test_task_lists_are_written_in_trial_id_order_in_the_resolved_spec() -> None:
    tasks = ["EyesOpen_pre", "EyesClosed_pre"]
    spec = resolve_spec({**synthetic_spec(), "dataset": {"id": "dortmund", "tasks": tasks}})
    assert spec.section("dataset")["tasks"] == ["EyesClosed_pre", "EyesOpen_pre"]


def test_eye_state_labels_are_closed_zero_open_one_and_constant_within_a_block(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    epochs = _adapter(tasks=ALL_TASKS).load(root)
    assert epochs.index.label_level is LabelLevel.TRIAL
    assert epochs.index.label_names == ("EyesClosed", "EyesOpen")
    for trial, label in ((1, 0), (2, 1), (3, 0)):
        assert set(epochs.index.label[epochs.index.trial_id == trial].tolist()) == {label}


def test_sex_and_age_labels_come_from_participants_at_the_subject_level(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    sex = _adapter(label="sex").load(root)
    assert sex.index.label_level is LabelLevel.SUBJECT
    assert sex.index.label_names == ("F", "M")
    assert {s: set(sex.index.label[sex.index.subject_id == s].tolist()) for s in (1, 2, 3)} == {
        1: {0}, 2: {1}, 3: {0}
    }
    age = _adapter(label="age").load(root)
    assert age.index.label_names == ("age<40", "age>=40")
    assert {s: set(age.index.label[age.index.subject_id == s].tolist()) for s in (1, 2, 3)} == {
        1: {0}, 2: {1}, 3: {1}
    }
    three = _adapter(label="age", age_bins=[40, 48]).load(root)
    assert three.index.label_names == ("age<40", "40<=age<48", "age>=48")
    assert {s: int(three.index.label[three.index.subject_id == s][0]) for s in (1, 2, 3)} == {1: 0, 2: 2, 3: 1}


def test_an_age_edge_equal_to_an_age_starts_the_upper_class(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    epochs = _adapter(label="age", age_bins=[45]).load(root)
    assert int(epochs.index.label[epochs.index.subject_id == 3][0]) == 1


def test_age_bins_that_leave_a_class_empty_in_the_selection_are_refused_before_loading(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    with pytest.raises(CapabilityError, match="age>=60"):
        _adapter(label="age", age_bins=[60]).capabilities(root)
    with pytest.raises(CapabilityError, match="age<40"):
        _adapter(label="age", subjects=[2, 3]).capabilities(root)
    assert _adapter(label="age").capabilities(root).label_names == ("age<40", "age>=40")


def test_a_sex_outside_f_and_m_in_the_selection_is_refused_before_loading(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path, people={1: ("F", 30), 2: ("n/a", 50), 3: ("F", 45)})
    with pytest.raises(CapabilityError, match="sub-002"):
        _adapter(label="sex").capabilities(root)
    assert _adapter(label="sex", subjects=[1, 3]).capabilities(root).label_names == ("F", "M")


@pytest.mark.parametrize(
    ("params", "message"),
    [
        pytest.param({"tasks": []}, "tasks", id="no-task"),
        pytest.param({"tasks": ["EyesOpen_post"]}, "EyesOpen_post", id="unknown-task"),
        pytest.param({"label": "handedness"}, "handedness", id="unknown-label"),
        pytest.param({"age_bins": []}, "age_bins", id="no-age-edge"),
        pytest.param({"age_bins": [50, 40]}, "increasing", id="unsorted-age-edges"),
        pytest.param({"age_bins": ["forty"]}, "age_bins", id="age-edge-not-a-number"),
        pytest.param({"epoch_sec": 0.0}, "epoch_sec", id="empty-epoch"),
        pytest.param({"epoch_sec": 0.0005}, "whole number of samples", id="epoch-not-whole-samples"),
        pytest.param({"trim_sec": -1.0}, "trim_sec", id="negative-trim"),
        pytest.param({"fs": 333.3}, "ratio", id="resample-ratio-too-fine"),
        pytest.param({"subjects": []}, "subjects", id="empty-subjects"),
        pytest.param({"sessions": [1.5]}, "sessions", id="fractional-session"),
    ],
)
def test_invalid_parameters_are_refused_when_the_spec_is_resolved(params: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        resolve_spec({**synthetic_spec(), "dataset": {"id": "dortmund", **params}})


def test_identity_labels_are_the_subject_and_do_not_depend_on_which_subjects_are_loaded(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    adapter = _adapter(label="identity")
    everything = adapter.load(root)
    assert everything.index.label_level is LabelLevel.SUBJECT
    assert everything.index.label_names == ("sub-001", "sub-002", "sub-003")
    assert np.array_equal(everything.index.label, everything.index.subject_id - 1)
    alone = list(adapter.iter_recordings(root, subjects=[2], sessions=[2]))
    assert len(alone) == 1
    assert set(alone[0].index.label.tolist()) == {1}
    assert alone[0].index.label_names == everything.index.label_names


def test_epochs_are_non_overlapping_windows_of_the_block_after_trimming_both_ends(tmp_path: Path) -> None:
    root, written = _tree(tmp_path, {1: {1: {"EyesClosed_pre": 7}}})
    adapter = _adapter(epoch_sec=2.0, trim_sec=0.5, tasks=["EyesClosed_pre"])
    epochs = adapter.load(root)
    assert adapter.capabilities(root).min_epochs_per_trial == 3
    assert epochs.x.shape == (3, 64, 200)
    physical = _physical(written[(1, 1, "EyesClosed_pre")])
    for k in range(3):
        start = 50 + 200 * k
        assert np.allclose(epochs.x[k], physical[:, start:start + 200])
    assert np.array_equal(epochs.index.onset_sec, [0.0, 2.0, 4.0])
    assert np.isnan(epochs.index.session_onset_sec).all()
    assert epochs.index.hop_sec == 2.0
    assert epochs.dataset_meta["epoching"] == {"epoch_sec": 2.0, "hop_sec": 2.0, "trim_sec": 0.5}


def test_resampling_applies_resample_poly_to_the_whole_block_before_epoching(tmp_path: Path) -> None:
    root, written = _tree(tmp_path, {1: {1: {"EyesClosed_pre": 7}}})
    epochs = _adapter(fs=50.0, epoch_sec=2.0, tasks=["EyesClosed_pre"]).load(root)
    expected = resample_poly(_physical(written[(1, 1, "EyesClosed_pre")]), 1, 2, axis=-1)
    assert epochs.x.shape == (3, 64, 100)
    for k in range(3):
        assert np.allclose(epochs.x[k], expected[:, 100 * k:100 * (k + 1)])
    assert epochs.index.fs == 50.0
    assert epochs.dataset_meta["resample"] == {"native_fs": 100.0, "fs": 50.0, "up": 1, "down": 2}


def test_declared_epochs_per_trial_match_the_loaded_ones_when_resampling_rounds_up(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path, {1: {1: {"EyesClosed_pre": 7}}})
    adapter = _adapter(fs=62.5, epoch_sec=1.168, tasks=["EyesClosed_pre"])
    declared = adapter.capabilities(root)
    loaded = adapter.load(root)
    assert declared.min_epochs_per_trial == declared.max_epochs_per_trial == len(loaded.x) == 6


def test_channels_are_read_by_name_so_a_file_in_another_order_yields_the_same_montage(tmp_path: Path) -> None:
    swapped = ["Fp2", "Fp1"] + list(CHANNELS[2:])
    root, written = _tree(tmp_path, {1: {1: {"EyesClosed_pre": 6}}}, labels={(1, 1, "EyesClosed_pre"): swapped})
    epochs = _adapter(tasks=["EyesClosed_pre"]).load(root)
    assert epochs.ch_names == CHANNELS
    physical = _physical(written[(1, 1, "EyesClosed_pre")])
    assert np.allclose(epochs.x[0, CHANNELS.index("Fp1")], physical[CHANNELS.index("Fp1"), :NATIVE])
    assert np.allclose(epochs.x[0, CHANNELS.index("Fp2")], physical[CHANNELS.index("Fp2"), :NATIVE])
    assert "Status" not in epochs.ch_names


def test_a_file_lacking_an_eeg_channel_is_refused_before_loading(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path, {1: {1: {"EyesClosed_pre": 6}}},
                    labels={(1, 1, "EyesClosed_pre"): [c if c != "Oz" else "Xx" for c in CHANNELS]})
    with pytest.raises(MissingDataError, match="Oz"):
        _adapter(tasks=["EyesClosed_pre"]).capabilities(root)


def test_a_block_shorter_than_one_epoch_after_trimming_is_refused_before_loading(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path, {1: {1: {"EyesClosed_pre": 6}}})
    with pytest.raises(MissingDataError, match="shorter than one epoch"):
        _adapter(tasks=["EyesClosed_pre"], trim_sec=3.0).capabilities(root)


def test_unknown_subjects_and_sessions_are_refused_and_participants_rows_without_files_are_ignored(
    tmp_path: Path,
) -> None:
    root, _ = _tree(tmp_path)
    with pytest.raises(CapabilityError, match=r"\[4\]"):
        _adapter(subjects=[4]).capabilities(root)
    with pytest.raises(CapabilityError, match=r"\[3\]"):
        _adapter(sessions=[3]).capabilities(root)
    epochs = next(_adapter().iter_recordings(root, subjects=[1], sessions=[1]))
    assert epochs.dataset_meta["participants"] == {"rows": 4, "with_files": 3, "without_files": 1}


def test_a_selection_of_one_session_is_not_called_incomplete(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    capabilities = _adapter(sessions=[1], tasks=["EyesClosed_pre"]).capabilities(root)
    assert capabilities.recordings == ((1, 1), (2, 1), (3, 1))
    assert not capabilities.extras.get("incomplete_subjects")


def test_a_session_with_none_of_the_requested_blocks_is_not_a_recording(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    capabilities = _adapter(tasks=["EyesOpen_pre"]).capabilities(root)
    assert capabilities.subjects == (1, 2)
    assert capabilities.extras["incomplete_subjects"] == {"3": ["ses-1", "ses-2"]}


def test_the_planning_skeleton_holds_each_recordings_own_blocks(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    capabilities = _adapter().capabilities(root)
    assert capabilities.trial_ids_by_recording == {
        (1, 1): (1, 2), (1, 2): (1, 2), (2, 1): (1, 2), (2, 2): (1, 2), (3, 1): (1,),
    }
    skeleton = _skeleton(capabilities)
    assert skeleton is not None and skeleton.n_epochs == 9
    only_open = _adapter(tasks=["EyesOpen_pre"]).capabilities(root)
    assert set(only_open.trial_ids_by_recording.values()) == {(2,)}


def _break_participants(root: Path) -> None:
    """Give participants.tsv a second row for sub-001, which a label read from it cannot use."""
    with open(root / "participants.tsv", "a", encoding="utf-8", newline="") as handle:
        handle.write("sub-001\tM\t70\tright\tyes\t0\tyes\t0\n")


@pytest.mark.parametrize("label", ["eye_state", "identity"])
def test_a_malformed_participants_file_does_not_stop_a_label_that_does_not_read_it(
    tmp_path: Path, label: str
) -> None:
    root, _ = _tree(tmp_path)
    _break_participants(root)
    capabilities = _adapter(label=label).capabilities(root)
    (warning,) = capabilities.extras["warnings"]
    assert "participants.tsv" in warning and "more than once" in warning and label in warning
    epochs = next(_adapter(label=label).iter_recordings(root, subjects=[1], sessions=[1]))
    assert epochs.dataset_meta["participants"] is None


def test_a_malformed_participants_file_is_a_plan_warning_for_eye_state_and_a_refusal_for_sex(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    _break_participants(root)
    warnings = plan(resolve_spec(_spec(root))).warnings
    assert any("participants.tsv" in warning and "more than once" in warning for warning in warnings)
    for label in ("sex", "age"):
        with pytest.raises(MissingDataError, match="more than once"):
            plan(resolve_spec(_spec(root, label=label)))


def _unparsable_participants(root: Path) -> None:
    """Give participants.tsv a field longer than the csv module's field size limit, which csv refuses to parse."""
    with open(root / "participants.tsv", "a", encoding="utf-8", newline="") as handle:
        handle.write("sub-009\t" + "x" * (csv.field_size_limit() + 1) + "\t40\tright\tyes\t0\tyes\t0\n")


@pytest.mark.parametrize("label", ["eye_state", "identity"])
def test_a_participants_file_csv_cannot_parse_is_the_same_warning_for_a_label_that_does_not_read_it(
    tmp_path: Path, label: str
) -> None:
    root, _ = _tree(tmp_path)
    _unparsable_participants(root)
    (warning,) = _adapter(label=label).capabilities(root).extras["warnings"]
    assert "participants.tsv" in warning and "field larger than field limit" in warning and label in warning
    epochs = next(_adapter(label=label).iter_recordings(root, subjects=[1], sessions=[1]))
    assert epochs.dataset_meta["participants"] is None
    with pytest.raises(MissingDataError, match="field larger than field limit"):
        _adapter(label="sex").capabilities(root)


def test_the_participants_warning_is_logged_once_per_adapter_not_once_per_recording(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root, _ = _tree(tmp_path)
    _break_participants(root)
    adapter = _adapter()
    with caplog.at_level("WARNING"):
        adapter.capabilities(root)
        recordings = list(adapter.iter_recordings(root))
    assert len(recordings) == 5
    logged = [record for record in caplog.records if "participants.tsv" in record.getMessage()]
    assert len(logged) == 1
    other = _adapter()
    with caplog.at_level("WARNING"):
        other.capabilities(root)
    assert len([record for record in caplog.records if "participants.tsv" in record.getMessage()]) == 2


def test_the_trials_per_session_are_the_count_every_recording_shares_or_none(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    assert _adapter(tasks=["EyesClosed_pre"]).capabilities(root).n_trials_per_session == 1
    assert _adapter().capabilities(root).n_trials_per_session is None, "subject 3 holds one block of two"
    full = {task: 6 for task in ALL_TASKS}
    (tmp_path / "complete").mkdir()
    complete, _ = _tree(tmp_path / "complete", {1: {1: full, 2: full}, 2: {1: full}})
    assert _adapter(tasks=ALL_TASKS).capabilities(complete).n_trials_per_session == 3


def test_a_well_formed_or_absent_participants_file_adds_no_warning(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    assert "warnings" not in _adapter().capabilities(root).extras
    (root / "participants.tsv").unlink()
    assert "warnings" not in _adapter().capabilities(root).extras
    epochs = next(_adapter().iter_recordings(root, subjects=[1], sessions=[1]))
    assert epochs.dataset_meta["participants"] is None


def test_every_recording_carries_its_own_manifest_row(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    adapter = _adapter()
    rows = adapter.manifest(root)
    assert [(row["subject_id"], row["session_id"]) for row in rows] == [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)]
    assert rows[0]["files"] == {
        "EyesClosed_pre": "sub-001_ses-1_task-EyesClosed_acq-pre_eeg.edf",
        "EyesOpen_pre": "sub-001_ses-1_task-EyesOpen_acq-pre_eeg.edf",
    }
    assert rows[-1]["trials"] == [1] and list(rows[-1]["sha256"]) == ["EyesClosed_pre"]
    assert all(row[field] for row in rows for field in adapter.identity_fields)
    for epochs in adapter.iter_recordings(root):
        (row,) = epochs.dataset_meta["recordings"]
        match = [r for r in rows if (r["subject_id"], r["session_id"]) == (row["subject_id"], row["session_id"])]
        assert values_equal(epochs.dataset_meta["recordings"], match)


def test_labels_read_from_participants_put_its_checksum_in_the_manifest(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    assert "participants_sha256" not in _adapter().identity_fields
    adapter = _adapter(label="sex")
    assert "participants_sha256" in adapter.identity_fields
    rows = adapter.manifest(root)
    assert len({row["participants_sha256"] for row in rows}) == 1
    epochs = next(adapter.iter_recordings(root, subjects=[1], sessions=[1]))
    assert values_equal(epochs.dataset_meta["recordings"], rows[:1])


def test_a_small_end_to_end_run_warns_about_the_incomplete_subject(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    resolved = resolve_spec(_spec(root))
    assert any("incomplete" in warning and "'3'" in warning for warning in plan(resolved).warnings)
    record = run(resolved)
    assert record.summary["metric"]
    assert record.derived["label_names"] == ["EyesClosed", "EyesOpen"]


def test_identity_labels_under_classification_within_subject_are_refused_by_the_shortcut_check(
    tmp_path: Path,
) -> None:
    root, _ = _tree(tmp_path)
    with pytest.raises(ShortcutBlocked, match="recognising the person"):
        plan(resolve_spec(_spec(root, label="identity")))


def test_identity_labels_across_subjects_never_train_the_tested_class_so_accuracy_is_zero(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    spec = _spec(root, label="identity")
    spec["protocol"] = {"id": "cross_subject"}
    record = run(resolve_spec(spec))
    assert record.summary["value"] == 0.0


REAL_ROOT = Path("D:/dortmund_ds005385")


@pytest.mark.skipif(
    os.environ.get("EEGBENCH_REAL_DATA") != "1" or not REAL_ROOT.is_dir(),
    reason="real Dortmund data: set EEGBENCH_REAL_DATA=1 with the data at D:/dortmund_ds005385",
)
def test_real_dortmund_recordings_read_as_declared() -> None:
    adapter = DortmundAdapter(subjects=[1, 2], fs=250.0)
    capabilities = adapter.capabilities(REAL_ROOT)
    assert capabilities.recordings == ((1, 1), (1, 2), (2, 1))
    assert capabilities.extras["incomplete_subjects"] == {"2": ["ses-1/EyesOpen_pre", "ses-2"]}
    epochs = next(adapter.iter_recordings(REAL_ROOT, subjects=[1], sessions=[1]))
    assert epochs.ch_names == CHANNELS
    assert epochs.x.shape[1:] == (64, 1000)
    assert capabilities.min_epochs_per_trial <= np.bincount(epochs.index.trial_id)[1:].min()
    assert epochs.dataset_meta["resample"] == {"native_fs": 1000.0, "fs": 250.0, "up": 1, "down": 4}
    assert np.isfinite(epochs.x).all() and 1.0 < np.std(epochs.x) < 1000.0
