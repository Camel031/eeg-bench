"""The M3CV adapter reads the release's label tables and pre-cut epoch files exactly as they are.

A recording is one subject's session, a trial is one task within it, and a
trial's epochs are its shipped four-second epochs in EpochID order, with the
Marker row dropped. Negotiation reads only the label tables and the folder
listings, never a waveform; the manifest checksums every epoch file a recording
is built from, and a loaded recording carries a row computed from the bytes it
read. Testing rows whose SubjectID is None are never read. Every fixture is a
miniature release written into tmp_path; one opt-in test reads the real data
when EEGBENCH_REAL_DATA=1 and D:/m3cv_full exists.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import savemat
from scipy.signal import resample_poly

from eegbench.cache import HashCache
from eegbench.datasets import m3cv
from eegbench.datasets.m3cv import M3cvAdapter
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, MissingDataError, ShortcutBlocked, SpecError
from eegbench.registry import REGISTRY
from eegbench.runner import _skeleton, plan, run
from eegbench.spec import resolve_spec
from eegbench.spec.fingerprint import values_equal

REAL_ROOT = Path("D:/m3cv_full")

ENROLMENT = [
    ("Enrollment", subject, 1, task)
    for subject in ("sub001", "sub002", "sub003")
    for task in (2, 1, 3, 1, 3, 2)
]
SESSION_TWO = [
    ("Testing", "None", 2, 1),
    ("Calibration", "sub001", 2, 1),
    ("Testing", "sub001", 2, 1),
    ("Calibration", "sub001", 2, 2),
    ("Calibration", "sub001", 2, 3),
    ("Calibration", "sub002", 2, 3),
    ("Calibration", "sub002", 2, 1),
    ("Calibration", "sub002", 2, 2),
    ("Testing", "sub003", 2, 2),
    ("Testing", "None", 2, 2),
    ("Testing", "sub002", 2, 2),
]
LAYOUT = ENROLMENT + SESSION_TWO
"""Epoch files in EpochID order; Calibration and Testing ids interleave, as they do in the release."""


def _epoch(number: int) -> np.ndarray:
    """The (65, 1000) single-precision array stored for epoch number; row 65 is the marker."""
    data = np.random.default_rng(number).normal(scale=10.0, size=(65, 1000)).astype(np.float32)
    data[64] = np.where(np.arange(1000) % 250 == 0, 10.0, 0.0)
    return data


def _write_tree(base: Path, layout: list[tuple[str, str, int, int]] = LAYOUT) -> Path:
    """A miniature M3CV release: <Part>_Info.csv beside a <Part>/ folder of <EpochID>.mat files."""
    root = base / "m3cv_full"
    lines: dict[str, list[str]] = {}
    for number, (part, subject, session, task) in enumerate(layout, start=1):
        folder = root / part
        folder.mkdir(parents=True, exist_ok=True)
        epoch_id = f"epoch{number:06d}"
        usage = {"Enrollment": 1, "Calibration": 2}.get(part, 3 if subject == "None" else 4)
        lines.setdefault(part, ["EpochID,SubjectID,Session,Task,Usage"]).append(
            f"{epoch_id},{subject},{session},{task},{usage}"
        )
        savemat(folder / f"{epoch_id}.mat", {"epoch_data": _epoch(number)})
    for part, rows in lines.items():
        (root / f"{part}_Info.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def _numbers(layout: list[tuple[str, str, int, int]], subject: str, session: int, task: int,
             parts: tuple[str, ...] = ("Enrollment", "Calibration")) -> list[int]:
    return [
        number
        for number, (part, s, e, t) in enumerate(layout, start=1)
        if part in parts and s == subject and e == session and t == task
    ]


@pytest.fixture()
def m3cv_root(tmp_path: Path) -> Path:
    return _write_tree(tmp_path)


def _recording(adapter: M3cvAdapter, root: Path, subject: int, session: int) -> Any:
    parts = list(adapter.iter_recordings(root, subjects=[subject], sessions=[session]))
    assert len(parts) == 1
    return parts[0]


def _m3cv_spec(root: Path, **dataset: Any) -> dict[str, Any]:
    return {
        "run": {"name": "m3cv_tree"},
        "dataset": {"id": "m3cv", "subjects": [1, 2], "label": "task", **dataset},
        "features": {"id": "de_stft", "win_sec": 4.0, "hop_sec": 4.0},
        "assembly": {"id": "flatten"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1, "data_roots": {"m3cv": str(root)}},
    }


def test_the_adapter_is_registered_under_its_own_id_with_an_in_memory_hash_cache() -> None:
    adapter = REGISTRY.build("dataset", "m3cv")
    assert isinstance(adapter, M3cvAdapter)
    assert adapter.id == "m3cv"
    assert adapter.identity_fields
    assert isinstance(adapter.hash_cache, HashCache) and adapter.hash_cache.path is None


def test_capabilities_without_a_root_say_the_data_is_missing_and_return_at_once() -> None:
    started = time.perf_counter()
    with pytest.raises(MissingDataError, match="m3cv"):
        M3cvAdapter().capabilities(None)
    assert time.perf_counter() - started < 1.0


def test_a_root_without_the_label_table_is_missing_data(tmp_path: Path) -> None:
    (tmp_path / "Enrollment").mkdir()
    with pytest.raises(MissingDataError, match="Enrollment_Info.csv"):
        M3cvAdapter().capabilities(tmp_path)


def test_capabilities_describe_recordings_trials_and_epoch_counts_from_the_label_tables(m3cv_root: Path) -> None:
    capabilities = M3cvAdapter().capabilities(m3cv_root)
    assert capabilities.dataset_id == "m3cv"
    assert capabilities.recordings == ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1))
    assert dict(capabilities.sessions_per_subject) == {1: 2, 2: 2, 3: 1}
    assert capabilities.subjects == (1, 2, 3)
    assert capabilities.session_ids == (1, 2)
    assert capabilities.trial_ids == (1, 2, 3)
    assert capabilities.n_trials_per_session == 3
    assert (capabilities.min_epochs_per_trial, capabilities.max_epochs_per_trial) == (1, 2)
    assert capabilities.fs == 250.0
    assert capabilities.epoch_sec == 4.0 and capabilities.hop_sec == 4.0
    assert capabilities.cross_day is True
    assert capabilities.repeated_stimuli is True
    assert capabilities.extras["precut_epochs"] is True
    assert capabilities.extras["complete_walk"] is False, "the default parts leave Testing out of the walk"
    assert len(capabilities.ch_names) == 64
    assert "Marker" not in capabilities.ch_names
    assert capabilities.ch_names[:3] == ("Fp1", "Fp2", "F3") and capabilities.ch_names[-1] == "FCz"


def test_capabilities_read_no_waveform(m3cv_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("capabilities opened an epoch file")

    monkeypatch.setattr(m3cv, "loadmat", must_not_read)
    monkeypatch.setattr(m3cv, "_read_bytes", must_not_read)
    for path in (m3cv_root / "Enrollment").glob("*.mat"):
        path.write_bytes(b"not a mat file")
    assert M3cvAdapter().capabilities(m3cv_root).recordings[0] == (1, 1)


def test_identity_labels_are_the_selected_subjects_at_the_subject_level(m3cv_root: Path) -> None:
    adapter = M3cvAdapter(subjects=[2, 3])
    capabilities = adapter.capabilities(m3cv_root)
    assert capabilities.label_level is LabelLevel.SUBJECT
    assert capabilities.label_names == ("sub002", "sub003")
    assert dict(capabilities.trial_labels) == {}
    epochs = _recording(adapter, m3cv_root, 3, 1)
    assert set(epochs.index.label.tolist()) == {1}
    assert epochs.index.label_names == ("sub002", "sub003")


def test_task_labels_are_the_task_ids_at_the_trial_level(m3cv_root: Path) -> None:
    adapter = M3cvAdapter(label="task")
    capabilities = adapter.capabilities(m3cv_root)
    assert capabilities.label_level is LabelLevel.TRIAL
    assert capabilities.label_names == tuple(f"task{t}" for t in range(1, 14))
    assert dict(capabilities.trial_labels) == {1: 0, 2: 1, 3: 2}
    epochs = _recording(adapter, m3cv_root, 1, 1)
    assert np.array_equal(epochs.index.label, epochs.index.trial_id - 1)


def test_a_trial_holds_its_shipped_epochs_in_epoch_id_order_without_the_marker_row(m3cv_root: Path) -> None:
    epochs = _recording(M3cvAdapter(), m3cv_root, 1, 1)
    assert epochs.x.shape == (6, 64, 1000)
    assert epochs.x.dtype == np.float64
    assert epochs.index.trial_id.tolist() == [1, 1, 2, 2, 3, 3]
    assert epochs.index.onset_sec.tolist() == [0.0, 4.0, 0.0, 4.0, 0.0, 4.0]
    assert np.isnan(epochs.index.session_onset_sec).all()
    assert epochs.index.stimulus_id.tolist() == ["1", "1", "2", "2", "3", "3"]
    expected = [n for task in (1, 2, 3) for n in _numbers(LAYOUT, "sub001", 1, task)]
    for row, number in enumerate(expected):
        assert np.array_equal(epochs.x[row], _epoch(number)[:64].astype(np.float64))


def test_testing_rows_join_session_two_in_epoch_id_order_and_hidden_rows_are_never_read(
    m3cv_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hidden = {f"epoch{n:06d}.mat" for n, entry in enumerate(LAYOUT, start=1) if entry[1] == "None"}
    real_read = m3cv._read_bytes

    def refuse_hidden(path: Path) -> bytes:
        assert Path(path).name not in hidden, f"{path} holds a hidden competition label"
        return real_read(path)

    monkeypatch.setattr(m3cv, "_read_bytes", refuse_hidden)
    adapter = M3cvAdapter(parts=["Enrollment", "Calibration", "Testing"])
    capabilities = adapter.capabilities(m3cv_root)
    assert capabilities.recordings == ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2))
    epochs = _recording(adapter, m3cv_root, 1, 2)
    both = ("Calibration", "Testing")
    task_one = _numbers(LAYOUT, "sub001", 2, 1, parts=both)
    assert len(task_one) == 2
    assert np.array_equal(epochs.x[0], _epoch(task_one[0])[:64].astype(np.float64))
    assert np.array_equal(epochs.x[1], _epoch(task_one[1])[:64].astype(np.float64))
    assert epochs.dataset_meta["recordings"][0]["parts"] == ["Calibration", "Testing"]
    only_testing = _recording(adapter, m3cv_root, 3, 2)
    assert only_testing.index.trial_id.tolist() == [2]
    adapter.load(m3cv_root)


def test_parts_are_written_in_release_order_and_unknown_or_empty_parts_are_refused() -> None:
    resolved = REGISTRY.resolve_params("dataset", "m3cv", {"parts": ["Testing", "Enrollment", "Testing"]})
    assert resolved["parts"] == ["Enrollment", "Testing"]
    assert REGISTRY.resolve_params("dataset", "m3cv", {})["parts"] == ["Enrollment", "Calibration"]
    with pytest.raises(SpecError, match="Baseline"):
        REGISTRY.resolve_params("dataset", "m3cv", {"parts": ["Baseline"]})
    with pytest.raises(SpecError, match="empty"):
        REGISTRY.resolve_params("dataset", "m3cv", {"parts": []})
    with pytest.raises(SpecError, match="empty"):
        REGISTRY.resolve_params("dataset", "m3cv", {"subjects": []})


def test_an_empty_subject_list_is_refused_when_the_adapter_is_built_directly() -> None:
    with pytest.raises(ValueError, match="empty"):
        M3cvAdapter(subjects=[])
    assert M3cvAdapter(subjects=None).subjects is None


def test_the_planning_skeleton_and_the_trial_count_follow_each_recordings_own_tasks(m3cv_root: Path) -> None:
    every_part = M3cvAdapter(parts=["Enrollment", "Calibration", "Testing"]).capabilities(m3cv_root)
    assert every_part.trial_ids_by_recording == {
        (1, 1): (1, 2, 3), (1, 2): (1, 2, 3), (2, 1): (1, 2, 3), (2, 2): (1, 2, 3), (3, 1): (1, 2, 3), (3, 2): (2,),
    }
    assert every_part.n_trials_per_session is None
    skeleton = _skeleton(every_part)
    assert skeleton is not None and skeleton.n_epochs == 5 * 3 + 1
    default = M3cvAdapter().capabilities(m3cv_root)
    assert set(default.trial_ids_by_recording.values()) == {(1, 2, 3)}
    assert default.n_trials_per_session == 3


def test_a_step_that_carries_state_on_the_pre_cut_epochs_is_warned_about(m3cv_root: Path) -> None:
    stateful = _m3cv_spec(m3cv_root)
    stateful["smoother"] = {"id": "kalman_local_level"}
    warnings = plan(resolve_spec(stateful)).warnings
    assert any("pre-cut" in warning and "smoother 'kalman_local_level'" in warning for warning in warnings)
    assert not any("pre-cut" in warning for warning in plan(resolve_spec(_m3cv_spec(m3cv_root))).warnings)


def test_a_subject_absent_from_the_chosen_parts_is_refused_by_name(m3cv_root: Path) -> None:
    with pytest.raises(CapabilityError, match="99"):
        M3cvAdapter(subjects=[1, 99]).capabilities(m3cv_root)


def test_an_epoch_file_the_label_table_lists_but_the_folder_lacks_is_missing_data(m3cv_root: Path) -> None:
    (m3cv_root / "Calibration" / "epoch000020.mat").unlink()
    with pytest.raises(MissingDataError, match="epoch000020"):
        M3cvAdapter().capabilities(m3cv_root)


def test_a_label_table_without_the_release_columns_is_refused(m3cv_root: Path) -> None:
    (m3cv_root / "Calibration_Info.csv").write_text("EpochID,Subject\nepoch000020,sub001\n", encoding="utf-8")
    with pytest.raises(MissingDataError, match="SubjectID"):
        M3cvAdapter().capabilities(m3cv_root)


def test_a_subject_id_that_is_not_sub_and_a_number_is_refused(m3cv_root: Path) -> None:
    path = m3cv_root / "Calibration_Info.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("sub002", "subject2"), encoding="utf-8")
    with pytest.raises(MissingDataError, match="subject2"):
        M3cvAdapter().capabilities(m3cv_root)


def test_an_epoch_file_of_the_wrong_shape_is_refused_by_name(m3cv_root: Path) -> None:
    savemat(m3cv_root / "Enrollment" / "epoch000001.mat", {"epoch_data": np.zeros((64, 1000), np.float32)})
    with pytest.raises(MissingDataError, match="epoch000001"):
        _recording(M3cvAdapter(), m3cv_root, 1, 1)


def test_a_shorter_epoch_sec_cuts_each_shipped_epoch_into_consecutive_epochs(m3cv_root: Path) -> None:
    adapter = M3cvAdapter(epoch_sec=2.0)
    capabilities = adapter.capabilities(m3cv_root)
    assert (capabilities.min_epochs_per_trial, capabilities.max_epochs_per_trial) == (2, 4)
    assert capabilities.hop_sec == 2.0
    epochs = _recording(adapter, m3cv_root, 1, 1)
    assert epochs.x.shape == (12, 64, 500)
    assert epochs.index.onset_sec[:4].tolist() == [0.0, 2.0, 4.0, 6.0]
    first = _epoch(_numbers(LAYOUT, "sub001", 1, 1)[0])[:64].astype(np.float64)
    assert np.array_equal(epochs.x[0], first[:, :500])
    assert np.array_equal(epochs.x[1], first[:, 500:])
    assert epochs.index.require_hop_sec() == 2.0


def test_resampling_applies_resample_poly_to_each_shipped_epoch_and_records_the_ratio(m3cv_root: Path) -> None:
    adapter = M3cvAdapter(fs=100.0)
    assert adapter.capabilities(m3cv_root).fs == 100.0
    epochs = _recording(adapter, m3cv_root, 1, 1)
    assert epochs.x.shape == (6, 64, 400)
    first = _epoch(_numbers(LAYOUT, "sub001", 1, 1)[0])[:64].astype(np.float64)
    assert np.allclose(epochs.x[0], resample_poly(first, 2, 5, axis=-1), rtol=0, atol=1e-10)
    assert epochs.dataset_meta["resample"] == {"native_fs": 250.0, "fs": 100.0, "up": 2, "down": 5}
    assert epochs.index.fs == 100.0


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        pytest.param({"epoch_sec": 3.0}, "divide", id="epoch-not-dividing-four-seconds"),
        pytest.param({"epoch_sec": 0.0}, "positive", id="epoch-zero"),
        pytest.param({"epoch_sec": 8.0}, "divide", id="epoch-longer-than-shipped"),
        pytest.param({"fs": 15.625}, "whole number of samples", id="four-seconds-not-whole-samples"),
        pytest.param({"fs": 125.0, "epoch_sec": 0.5}, "whole number of samples", id="epoch-not-whole-samples"),
        pytest.param({"fs": 250.3}, "1000", id="ratio-too-complex"),
        pytest.param({"fs": -1.0}, "positive", id="negative-rate"),
        pytest.param({"label": "paradigm"}, "label", id="unknown-label"),
        pytest.param({"channel_names": "old"}, "channel_names", id="unknown-naming"),
    ],
)
def test_invalid_parameters_are_refused_when_the_spec_is_resolved(params: dict[str, Any], fragment: str) -> None:
    with pytest.raises(SpecError, match=fragment):
        REGISTRY.validate("dataset", "m3cv", REGISTRY.resolve_params("dataset", "m3cv", params))


def test_the_manifest_row_of_a_recording_is_the_row_the_loaded_recording_carries(m3cv_root: Path) -> None:
    adapter = M3cvAdapter(parts=["Enrollment", "Calibration", "Testing"])
    rows = adapter.manifest(m3cv_root)
    keys = [(row["subject_id"], row["session_id"]) for row in rows]
    assert keys == sorted(set(keys)) and len(keys) == 6
    for row in rows:
        for field in adapter.identity_fields:
            assert isinstance(row[field], str) and len(row[field]) == 64
    carried = [epochs.dataset_meta["recordings"] for epochs in adapter.iter_recordings(m3cv_root)]
    assert all(len(rows_of) == 1 for rows_of in carried)
    assert values_equal([rows_of[0] for rows_of in carried], rows)
    first = rows[0]
    assert first["n_files"] == 6 and first["tasks"] == [1, 2, 3] and first["parts"] == ["Enrollment"]


def test_the_manifest_checksums_every_file_once_through_the_hash_cache(
    m3cv_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashed: list[str] = []
    real = HashCache.sha256

    def counting(self: HashCache, file: Path) -> str:
        hashed.append(Path(file).name)
        return real(self, file)

    monkeypatch.setattr(HashCache, "sha256", counting)
    adapter = M3cvAdapter()
    first = adapter.manifest(m3cv_root)
    assert sorted(hashed) == sorted(
        f"epoch{n:06d}.mat" for n, entry in enumerate(LAYOUT, start=1) if entry[0] in ("Enrollment", "Calibration")
    )
    assert adapter.manifest(m3cv_root) == first


def test_a_changed_epoch_file_or_task_assignment_changes_the_recording_row(m3cv_root: Path) -> None:
    adapter = M3cvAdapter()
    before = {(r["subject_id"], r["session_id"]): r for r in adapter.manifest(m3cv_root)}
    changed = _epoch(1)
    changed[0, 0] += 1.0
    savemat(m3cv_root / "Enrollment" / "epoch000001.mat", {"epoch_data": changed})
    after = {(r["subject_id"], r["session_id"]): r for r in M3cvAdapter().manifest(m3cv_root)}
    assert after[(1, 1)]["sha256"] != before[(1, 1)]["sha256"]
    assert after[(2, 1)] == before[(2, 1)]
    carried = _recording(M3cvAdapter(), m3cv_root, 1, 1).dataset_meta["recordings"][0]
    assert carried["sha256"] == after[(1, 1)]["sha256"]
    path = m3cv_root / "Calibration_Info.csv"
    text = path.read_text(encoding="utf-8").splitlines()
    epoch_id, subject, session, _, usage = text[1].split(",")
    text[1] = ",".join([epoch_id, subject, session, "3", usage])
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    relabelled = {(r["subject_id"], r["session_id"]): r for r in M3cvAdapter().manifest(m3cv_root)}
    assert relabelled[(1, 2)]["info_sha256"] != after[(1, 2)]["info_sha256"]
    assert relabelled[(1, 2)]["sha256"] == after[(1, 2)]["sha256"]


def test_re_reading_one_recording_gives_the_epochs_the_full_pass_gave(m3cv_root: Path) -> None:
    adapter = M3cvAdapter(label="task")
    full = {
        (int(e.index.subject_id[0]), int(e.index.session_id[0])): e for e in adapter.iter_recordings(m3cv_root)
    }
    alone = _recording(adapter, m3cv_root, 2, 2)
    assert np.array_equal(alone.x, full[(2, 2)].x)
    assert np.array_equal(alone.index.onset_sec, full[(2, 2)].index.onset_sec)
    assert np.array_equal(alone.index.label, full[(2, 2)].index.label)


def test_a_selection_that_matches_no_recording_is_refused(m3cv_root: Path) -> None:
    with pytest.raises(CapabilityError, match="no recording"):
        list(M3cvAdapter().iter_recordings(m3cv_root, subjects=[3], sessions=[2]))


def test_a_small_task_classification_runs_end_to_end(m3cv_root: Path) -> None:
    record = run(resolve_spec(_m3cv_spec(m3cv_root)))
    assert record.derived["label_names"] == [f"task{t}" for t in range(1, 14)]
    assert record.derived["design_columns"] == 64 * 5
    assert len(record.data["recordings"]) == 4
    assert record.summary["value"] is not None


def test_the_default_identity_label_plans_a_verification_run(m3cv_root: Path) -> None:
    spec = _m3cv_spec(m3cv_root, label="identity")
    spec["protocol"] = {"id": "verification_gallery"}
    spec["task"] = {"id": "verification"}
    spec["model"] = {"id": "cosine"}
    planned = plan(resolve_spec(spec))
    assert planned.capabilities.label_level is LabelLevel.SUBJECT
    assert len(planned.manifest_rows) == 4


def test_classification_of_identity_on_a_within_subject_split_is_blocked(m3cv_root: Path) -> None:
    with pytest.raises(ShortcutBlocked, match="recognising the person"):
        plan(resolve_spec(_m3cv_spec(m3cv_root, label="identity")))


@pytest.mark.skipif(
    os.environ.get("EEGBENCH_REAL_DATA") != "1" or not REAL_ROOT.is_dir(),
    reason="reads the real M3CV release; set EEGBENCH_REAL_DATA=1 with D:/m3cv_full present",
)
def test_the_real_release_reads_two_sessions_of_one_subject() -> None:
    adapter = M3cvAdapter(subjects=[1], label="task")
    capabilities = adapter.capabilities(REAL_ROOT)
    assert capabilities.recordings == ((1, 1), (1, 2))
    assert capabilities.trial_ids == tuple(range(1, 14))
    rows = adapter.manifest(REAL_ROOT)
    recordings = list(adapter.iter_recordings(REAL_ROOT))
    assert values_equal([r.dataset_meta["recordings"][0] for r in recordings], rows)
    for epochs in recordings:
        assert epochs.x.shape[1:] == (64, 1000)
        assert np.isfinite(epochs.x).all()
        assert sorted(set(epochs.index.trial_id.tolist())) == list(range(1, 14))
