"""The ds004902 adapter reads each (subject, session) resting recording as one trial labelled by its sleep state.

ses-1 is the normal-sleep visit (label 0) and ses-2 the sleep-deprived one
(label 1), at the session level. Each recording is cut from its first sample
into non-overlapping epochs, in one fixed channel order whatever order the
file stores, after resampling the file's own rate to the target fs with
resample_poly. The chronological visit order from participants.tsv is carried
in every manifest row and in the capabilities. A truncated .fdt is refused
before loading, from the header and the file size alone, and the default
subject list leaves out the three subjects whose ses-2 .fdt is truncated in
the release. Every fixture is written into tmp_path by the test; the one test
that reads D:/ds004902 is skipped unless EEGBENCH_REAL_DATA=1.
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

from eegbench.datasets import ds004902 as module
from eegbench.datasets.ds004902 import CHANNELS, DEFAULT_SUBJECTS, STATE_NAMES, TRUNCATED_SUBJECTS, Ds004902Adapter
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, MissingDataError, SpecError
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.serve.catalog import runnable_dataset_ids
from eegbench.spec import resolve_spec

NATIVE = 100.0
SECONDS = 6
REAL_ROOT = Path("D:/ds004902")
ORDERS = {1: "NS->SD", 2: "SD->NS", 3: "n/a"}


def _signal(subject: int, session: int, n_samples: int) -> np.ndarray:
    return np.random.default_rng([subject, session]).normal(size=(len(CHANNELS), n_samples)).astype(np.float32)


def _write_recording(
    root: Path,
    subject: int,
    session: int,
    *,
    fs: float = NATIVE,
    seconds: float = SECONDS,
    labels: list[str] | None = None,
    events: list[tuple[str, float]] | None = None,
    embedded: bool = False,
) -> np.ndarray:
    """A .set and its .fdt (or, embedded, the samples inside the .set) as EEGLAB writes them.

    Returns the samples in CHANNELS order.
    """
    folder = root / f"sub-{subject:02d}" / f"ses-{session}" / "eeg"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"sub-{subject:02d}_ses-{session}_task-eyesopen_eeg"
    data = _signal(subject, session, int(round(seconds * fs)))
    labels = list(CHANNELS) if labels is None else labels
    stored = data[[CHANNELS.index(name) if name in CHANNELS else i for i, name in enumerate(labels)]]
    chanlocs = np.zeros((1, len(labels)), dtype=[("labels", "O")])
    for i, name in enumerate(labels):
        chanlocs[0, i]["labels"] = name
    fields: dict[str, Any] = {
        "nbchan": len(labels), "pnts": stored.shape[1], "srate": float(fs), "trials": 1,
        "chanlocs": chanlocs, "data": stored if embedded else f"{stem}.fdt",
    }
    if not embedded:
        fields["datfile"] = f"{stem}.fdt"
    if events:
        event = np.zeros((1, len(events)), dtype=[("type", "O"), ("latency", "O")])
        for i, (kind, latency) in enumerate(events):
            event[0, i]["type"] = kind
            event[0, i]["latency"] = np.array([[latency]])
        fields["event"] = event
    sio.savemat(folder / f"{stem}.set", {"EEG": fields})
    if not embedded:
        (folder / f"{stem}.fdt").write_bytes(np.ascontiguousarray(stored.T).astype("<f4").tobytes())
    return data


def _write_participants(root: Path, orders: dict[int, str], *, bom: bool = True) -> None:
    """participants.tsv with CRLF line ends and more columns than the adapter reads, with a BOM unless bom is false.

    The copy of the release on this machine has CRLF line ends and no BOM.
    """
    lines = ["participant_id\tGender\tSessionOrder\tKSS_NS"]
    lines += [f"sub-{subject:02d}\tM\t{order}\t3" for subject, order in orders.items()]
    mark = "\ufeff" if bom else ""
    (root / "participants.tsv").write_bytes((mark + "\r\n".join(lines) + "\r\n").encode("utf-8"))


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """Three subjects, both sessions; sub-03 ses-2 stores its channels in another order, sub-02 ses-1 has events."""
    root = tmp_path / "ds004902"
    root.mkdir()
    _write_participants(root, ORDERS)
    shuffled = list(CHANNELS[::-1])
    for subject in (1, 2, 3):
        for session in (1, 2):
            _write_recording(
                root, subject, session,
                labels=shuffled if (subject, session) == (3, 2) else None,
                events=[("boundary", 1.0), ("S 33", 1.0)] if (subject, session) == (2, 1) else None,
            )
    return root


def _adapter(**params: Any) -> Ds004902Adapter:
    return Ds004902Adapter(**{"subjects": None, "fs": NATIVE, "epoch_sec": 1.0, **params})


def _spec(root: Path, **dataset: Any) -> dict[str, Any]:
    return {
        "run": {"name": "ds004902_tree"},
        "dataset": {"id": "ds004902", "subjects": None, "fs": NATIVE, "epoch_sec": 1.0, **dataset},
        "features": {"id": "de_stft"},
        "protocol": {"id": "cross_subject"},
        "task": {"id": "classification"},
        "model": {"id": "random_forest", "n_estimators": 5},
        "seeds": {"model": [42]},
        "execution": {"n_jobs": 1, "data_roots": {"ds004902": str(root)}},
    }


def _truncate(root: Path, subject: int, session: int, n_bytes: int = 8) -> Path:
    stem = f"sub-{subject:02d}_ses-{session}_task-eyesopen_eeg"
    fdt = root / f"sub-{subject:02d}" / f"ses-{session}" / "eeg" / f"{stem}.fdt"
    fdt.write_bytes(fdt.read_bytes()[:-n_bytes])
    return fdt


# Registration and defaults


def test_the_adapter_is_registered_under_its_own_id() -> None:
    component = REGISTRY.get("dataset", "ds004902")
    assert component.factory is Ds004902Adapter
    assert Ds004902Adapter.id == "ds004902"
    assert Ds004902Adapter(**component.defaults).identity_fields


def test_the_default_subjects_are_the_release_without_the_three_truncated_ones() -> None:
    defaults = REGISTRY.get("dataset", "ds004902").defaults
    assert TRUNCATED_SUBJECTS == (1, 28, 44)
    assert defaults["subjects"] == list(DEFAULT_SUBJECTS)
    assert DEFAULT_SUBJECTS == tuple(s for s in range(1, 72) if s not in (1, 28, 44))
    doc = REGISTRY.get("dataset", "ds004902").docs["subjects"]
    assert "1, 28 and 44" in doc and "truncated" in doc


def test_without_a_data_root_the_adapter_says_the_data_is_missing_quickly() -> None:
    adapter = Ds004902Adapter(**REGISTRY.get("dataset", "ds004902").defaults)
    started = time.perf_counter()
    with pytest.raises(MissingDataError, match="ds004902"):
        adapter.capabilities(None)
    assert time.perf_counter() - started < 1.0
    assert "ds004902" not in runnable_dataset_ids()


@pytest.mark.parametrize(
    "dataset, fragment",
    [
        pytest.param({"subjects": []}, "must not be an empty list", id="empty-subjects"),
        pytest.param({"sessions": [3]}, "sessions", id="unknown-session"),
        pytest.param({"epoch_sec": 0.333}, "whole number of samples", id="fractional-epoch"),
        pytest.param({"fs": 0.0}, "fs", id="zero-fs"),
        pytest.param({"channel_names": "legacy"}, "channel_names", id="unknown-naming"),
    ],
)
def test_invalid_parameters_are_refused_at_resolve(tmp_path: Path, dataset: dict[str, Any], fragment: str) -> None:
    with pytest.raises(SpecError, match=fragment):
        resolve_spec(_spec(tmp_path, **dataset))


def test_subject_and_session_lists_are_sorted_and_deduplicated_in_the_resolved_spec(tmp_path: Path) -> None:
    resolved = resolve_spec(_spec(tmp_path, subjects=[3, 2, 3], sessions=[2, 1]))
    assert resolved.section("dataset")["subjects"] == [2, 3]
    assert resolved.section("dataset")["sessions"] == [1, 2]


# Capabilities


def test_capabilities_describe_the_selection_from_headers_alone(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("capabilities read samples")

    monkeypatch.setattr(module, "_samples", must_not_read)
    capabilities = _adapter().capabilities(tree)
    assert capabilities.dataset_id == "ds004902"
    assert capabilities.subjects == (1, 2, 3)
    assert capabilities.session_ids == (1, 2)
    assert capabilities.recordings == tuple((s, e) for s in (1, 2, 3) for e in (1, 2))
    assert dict(capabilities.sessions_per_subject) == {1: 2, 2: 2, 3: 2}
    assert capabilities.label_level is LabelLevel.SESSION
    assert capabilities.label_names == STATE_NAMES == ("NormalSleep", "SleepDeprived")
    assert capabilities.cross_day is True
    assert capabilities.ch_names == CHANNELS and len(CHANNELS) == 61
    assert capabilities.fs == NATIVE
    assert capabilities.trial_ids == (1,) and capabilities.n_trials_per_session == 1
    assert capabilities.hop_sec == capabilities.epoch_sec == 1.0
    assert capabilities.min_epochs_per_trial == capabilities.max_epochs_per_trial == SECONDS
    assert dict(capabilities.trial_labels) == {}


def test_the_visit_order_comes_from_session_order_in_participants(tree: Path) -> None:
    visits = _adapter().capabilities(tree).extras["visits"]
    assert visits == {(1, 1): 1, (1, 2): 2, (2, 1): 2, (2, 2): 1, (3, 1): None, (3, 2): None}
    rows = {(row["subject_id"], row["session_id"]): row for row in _adapter().manifest(tree)}
    assert rows[(2, 1)]["visit"] == 2 and rows[(2, 2)]["visit"] == 1
    assert rows[(3, 1)]["visit"] is None


def test_a_participants_file_without_a_byte_order_mark_gives_the_same_visits(tree: Path) -> None:
    """The local copy of the release has CRLF line ends and no BOM; utf-8-sig reads both forms."""
    with_mark = _adapter().capabilities(tree).extras["visits"]
    _write_participants(tree, ORDERS, bom=False)
    raw = (tree / "participants.tsv").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" in raw
    assert _adapter().capabilities(tree).extras["visits"] == with_mark


def test_the_planning_skeleton_holds_the_one_trial_of_every_recording(tree: Path) -> None:
    capabilities = _adapter().capabilities(tree)
    assert capabilities.trial_ids_by_recording == {recording: (1,) for recording in capabilities.recordings}


def test_a_subject_that_is_not_on_disk_is_refused(tree: Path) -> None:
    with pytest.raises(CapabilityError, match=r"subject\(s\) \[9\]"):
        _adapter(subjects=[2, 9]).capabilities(tree)


def test_the_default_subject_list_is_refused_on_a_partial_tree(tree: Path) -> None:
    with pytest.raises(CapabilityError, match="not under"):
        Ds004902Adapter(fs=NATIVE, epoch_sec=1.0).capabilities(tree)


def test_a_missing_participants_file_is_reported_as_missing_data(tree: Path) -> None:
    (tree / "participants.tsv").unlink()
    with pytest.raises(MissingDataError, match="participants.tsv"):
        _adapter().capabilities(tree)


def test_a_recording_with_other_channels_is_refused_naming_the_file(tree: Path) -> None:
    labels = list(CHANNELS)
    labels[0] = "EOG"
    _write_recording(tree, 2, 2, labels=labels)
    with pytest.raises(MissingDataError, match=r"sub-02_ses-2_task-eyesopen_eeg\.set.*EOG"):
        _adapter().capabilities(tree)


def test_an_epoch_longer_than_a_recording_is_refused(tree: Path) -> None:
    with pytest.raises(CapabilityError, match="shorter than one epoch"):
        _adapter(epoch_sec=SECONDS + 1.0).capabilities(tree)


# Truncated .fdt files


def test_a_truncated_fdt_is_refused_at_plan_naming_it_and_the_subjects_parameter(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(Ds004902Adapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(Ds004902Adapter, "manifest", must_not_load)
    _truncate(tree, 1, 2)
    resolved = resolve_spec(_spec(tree))
    with pytest.raises(CapabilityError) as excinfo:
        plan(resolved)
    message = str(excinfo.value)
    assert "sub-01_ses-2_task-eyesopen_eeg.fdt" in message
    assert str(len(CHANNELS) * SECONDS * int(NATIVE) * 4) in message
    assert "dataset.subjects" in message and "[1]" in message


def test_leaving_the_truncated_subject_out_or_its_session_lets_the_plan_through(tree: Path) -> None:
    _truncate(tree, 1, 2)
    assert _adapter(subjects=[2, 3]).capabilities(tree).subjects == (2, 3)
    assert _adapter(sessions=[1]).capabilities(tree).recordings == ((1, 1), (2, 1), (3, 1))


def test_loading_a_truncated_fdt_is_refused(tree: Path) -> None:
    _truncate(tree, 1, 2)
    with pytest.raises(MissingDataError, match="bytes"):
        list(_adapter().iter_recordings(tree, subjects=[1], sessions=[2]))


# Loading


def test_epochs_carry_the_session_state_as_a_session_level_label(tree: Path) -> None:
    epochs = _adapter().load(tree)
    index = epochs.index
    assert index.label_level is LabelLevel.SESSION
    assert index.label_names == STATE_NAMES
    assert np.array_equal(index.label, (index.session_id == 2).astype(np.int64))
    assert set(index.trial_id.tolist()) == {1}
    assert index.n_epochs == 6 * SECONDS
    assert set(index.stimulus_id[index.session_id == 1].tolist()) == {"NormalSleep"}
    assert set(index.stimulus_id[index.session_id == 2].tolist()) == {"SleepDeprived"}


def test_each_recording_is_cut_from_its_first_sample_into_non_overlapping_epochs(tree: Path) -> None:
    for epochs in _adapter().iter_recordings(tree):
        subject, session = int(epochs.index.subject_id[0]), int(epochs.index.session_id[0])
        expected = _signal(subject, session, SECONDS * int(NATIVE)).astype(np.float64)
        assert epochs.ch_names == CHANNELS
        assert epochs.x.shape == (SECONDS, len(CHANNELS), int(NATIVE))
        assert np.array_equal(epochs.x, expected.reshape(len(CHANNELS), SECONDS, -1).transpose(1, 0, 2))
        assert np.array_equal(epochs.index.onset_sec, np.arange(SECONDS, dtype=float))
        assert np.array_equal(epochs.index.session_onset_sec, epochs.index.onset_sec)
        assert epochs.index.hop_sec == 1.0 and epochs.index.fs == NATIVE


def test_a_file_that_stores_another_channel_order_is_put_in_the_fixed_order(tree: Path) -> None:
    (epochs,) = _adapter().iter_recordings(tree, subjects=[3], sessions=[2])
    expected = _signal(3, 2, SECONDS * int(NATIVE)).astype(np.float64)
    assert epochs.ch_names == CHANNELS
    assert np.array_equal(epochs.x[0], expected[:, : int(NATIVE)])


def test_a_partial_last_epoch_is_dropped(tmp_path: Path) -> None:
    root = tmp_path / "ds004902"
    root.mkdir()
    _write_participants(root, {1: "NS->SD"})
    _write_recording(root, 1, 1, seconds=2.5)
    adapter = _adapter(sessions=[1])
    assert adapter.capabilities(root).min_epochs_per_trial == 2
    (epochs,) = adapter.iter_recordings(root)
    assert epochs.index.n_epochs == 2


def test_every_recording_carries_its_own_manifest_row(tree: Path) -> None:
    adapter = _adapter()
    rows = adapter.manifest(tree)
    assert len({(row["subject_id"], row["session_id"]) for row in rows}) == len(rows) == 6
    assert all(len(row["sha256"]) == 64 and len(row["fdt_sha256"]) == 64 for row in rows)
    by_key = {(row["subject_id"], row["session_id"]): row for row in rows}
    for epochs in adapter.iter_recordings(tree):
        key = (int(epochs.index.subject_id[0]), int(epochs.index.session_id[0]))
        assert epochs.dataset_meta["recordings"] == [by_key[key]]
        assert by_key[key]["state"] == STATE_NAMES[key[1] - 1]


def test_re_reading_one_recording_gives_exactly_what_the_full_pass_gave(tree: Path) -> None:
    adapter = _adapter()
    full = {(int(e.index.subject_id[0]), int(e.index.session_id[0])): e for e in adapter.iter_recordings(tree)}
    (again,) = adapter.iter_recordings(tree, subjects=[2], sessions=[1])
    assert np.array_equal(again.x, full[(2, 1)].x)
    assert again.dataset_meta == full[(2, 1)].dataset_meta


def test_a_set_that_embeds_its_samples_is_read_without_a_fdt(tree: Path) -> None:
    _write_recording(tree, 2, 2, embedded=True)
    (tree / "sub-02" / "ses-2" / "eeg" / "sub-02_ses-2_task-eyesopen_eeg.fdt").unlink()
    adapter = _adapter(subjects=[2], sessions=[2])
    (row,) = adapter.manifest(tree)
    assert row["fdt_file"] is None and row["fdt_sha256"] is None and len(row["sha256"]) == 64
    (epochs,) = adapter.iter_recordings(tree)
    assert epochs.dataset_meta["recordings"] == [row]
    expected = _signal(2, 2, SECONDS * int(NATIVE)).astype(np.float64)
    assert np.array_equal(epochs.x[1], expected[:, int(NATIVE): 2 * int(NATIVE)])


def test_subject_and_session_selections_are_honoured(tree: Path) -> None:
    epochs = _adapter(subjects=[2], sessions=[2]).load(tree)
    assert set(epochs.index.subject_id.tolist()) == {2}
    assert set(epochs.index.session_id.tolist()) == {2}


def test_a_file_at_ten_times_the_rate_is_decimated_with_resample_poly(tree: Path) -> None:
    fast = _write_recording(tree, 4, 2, fs=NATIVE * 10)
    _write_participants(tree, {**ORDERS, 4: "NS->SD"})
    adapter = _adapter(subjects=[4], sessions=[2])
    assert adapter.capabilities(tree).min_epochs_per_trial == SECONDS
    (epochs,) = adapter.iter_recordings(tree)
    expected = resample_poly(fast.astype(np.float64), 1, 10, axis=-1)
    assert epochs.x.shape == (SECONDS, len(CHANNELS), int(NATIVE))
    assert np.array_equal(epochs.x, expected.reshape(len(CHANNELS), SECONDS, -1).transpose(1, 0, 2))
    assert epochs.dataset_meta["resample"] == {"native_fs": NATIVE * 10, "fs": NATIVE, "up": 1, "down": 10}


def test_a_target_rate_too_far_from_a_file_rate_is_refused_at_capabilities(tree: Path) -> None:
    with pytest.raises(CapabilityError, match="1003/1000"):
        _adapter(fs=100.3, epoch_sec=10.0).capabilities(tree)


def test_a_tiny_run_goes_end_to_end_across_subjects(tree: Path) -> None:
    record = run(resolve_spec(_spec(tree)))
    assert sorted(fold.fold_id for fold in record.folds) == ["s01", "s02", "s03"]
    assert record.summary["value"] is not None
    assert record.derived["label_names"] == list(STATE_NAMES)


# Real data (opt-in)


@pytest.mark.skipif(
    os.environ.get("EEGBENCH_REAL_DATA") != "1" or not REAL_ROOT.is_dir(),
    reason="set EEGBENCH_REAL_DATA=1 with ds004902 at D:/ds004902 to read the real release",
)
def test_real_release_headers_and_two_recordings() -> None:
    with pytest.raises(CapabilityError) as excinfo:
        Ds004902Adapter(subjects=None).capabilities(REAL_ROOT)
    for subject in TRUNCATED_SUBJECTS:
        assert f"sub-{subject:02d}_ses-2_task-eyesopen_eeg.fdt" in str(excinfo.value)
    adapter = Ds004902Adapter(subjects=[2, 39], sessions=[2])
    capabilities = adapter.capabilities(REAL_ROOT)
    assert capabilities.ch_names == CHANNELS and capabilities.fs == 500.0
    assert capabilities.extras["visits"] == {(2, 2): 2, (39, 2): 2}
    for epochs in adapter.iter_recordings(REAL_ROOT):
        assert epochs.x.shape == (75, 61, 2000)
        assert np.isfinite(epochs.x).all()
    assert epochs.dataset_meta["resample"] == {"native_fs": 5000.0, "fs": 500.0, "up": 1, "down": 10}
