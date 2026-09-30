"""The dataset readers and adapters refuse what they cannot read while planning, and read each file's bytes once.

Regression tests for verified review findings. Headers refuse counts and rates
that describe no recording (a fractional or infinite count, an infinite rate,
epoched data) before any sample is read, naming the file, and reading a header
does not copy its embedded samples; a malformed EDF header is refused once,
naming the file once; an EDF rate is the exact quotient of its header fields;
a recording's samples come from the bytes whose checksum its row carries; a
data file name cannot lead outside the .set's folder; a length only close to a
whole number of samples is refused. Dortmund declares the gaps between the
blocks it streams back to back and refuses a discontinuous or mixed-unit file
while planning; M3CV declares a complete walk only for every subject of every
part; a malformed SADT header-facts entry is logged, not dropped silently.
Planning parses each ds004902 header once, and loading Dortmund reads each
block once and participants.tsv once per pass. Every fixture is written into
tmp_path.
"""
from __future__ import annotations

import hashlib
import json
import os
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import scipy.io as sio

from eegbench.cache import HashCache
from eegbench.datasets import dortmund, ds004902, sadt
from eegbench.datasets import edf as edf_module
from eegbench.datasets.dortmund import CHANNELS as DORTMUND_CHANNELS
from eegbench.datasets.dortmund import DortmundAdapter
from eegbench.datasets.ds004902 import CHANNELS as DS004902_CHANNELS
from eegbench.datasets.ds004902 import Ds004902Adapter
from eegbench.datasets.edf import read_edf_header
from eegbench.datasets.eeglab import fdt_path, read_set_header
from eegbench.datasets.m3cv import PARTS, M3cvAdapter
from eegbench.datasets.sadt import SadtAdapter
from eegbench.datasets.signal import resample_ratio
from eegbench.errors import CapabilityError, MissingDataError
from eegbench.runner import plan
from eegbench.spec import resolve_spec
from test_dataset_dortmund import ALL_TASKS, _edf_path
from test_dataset_dortmund import _adapter as dortmund_adapter
from test_dataset_dortmund import _spec as dortmund_spec
from test_dataset_dortmund import _tree as dortmund_tree
from test_dataset_ds004902 import _spec as ds004902_spec
from test_dataset_ds004902 import _write_participants, _write_recording
from test_dataset_m3cv import _write_tree as m3cv_tree
from test_dataset_readers import _signals, _write_edf
from test_dataset_sadt import ALERT_THEN_DROWSY, MIXED, _write_sadt
from test_dataset_sadt import _adapter as sadt_adapter
from test_dataset_sadt import _tree as sadt_tree


def _write_fields(path: Path, **overrides: Any) -> Path:
    """A .set holding one EEG struct of two channels and 40 embedded samples; overrides replace or add fields."""
    labels = overrides.pop("labels", ["Fp1", "Cz"])
    chanlocs = np.zeros((1, len(labels)), dtype=[("labels", "O")])
    for i, name in enumerate(labels):
        chanlocs[0, i]["labels"] = name
    fields: dict[str, Any] = {
        "nbchan": len(labels), "pnts": 40, "srate": 250.0, "trials": 1, "chanlocs": chanlocs,
        "data": np.zeros((len(labels), 40), dtype=np.float32),
    }
    fields.update(overrides)
    sio.savemat(path, {"EEG": fields})
    return path


def _patch(path: Path, offset: int, text: str, width: int) -> None:
    """Overwrite one fixed-width ASCII header field of a file in place."""
    payload = bytearray(path.read_bytes())
    payload[offset:offset + width] = text.ljust(width).encode("ascii")
    path.write_bytes(bytes(payload))


def _ds004902_tree(tmp_path: Path) -> Path:
    root = tmp_path / "ds004902"
    root.mkdir()
    _write_participants(root, {1: "NS->SD", 2: "SD->NS", 3: "n/a"})
    for subject in (1, 2, 3):
        for session in (1, 2):
            _write_recording(root, subject, session)
    return root


# EEGLAB .set headers


def test_reading_an_embedded_set_header_does_not_copy_its_samples(tmp_path: Path) -> None:
    """loadmat hands the samples back Fortran-ordered; looking at EEG.data's first element must not copy them."""
    data = np.random.default_rng(0).normal(size=(33, 30000)).astype(np.float32)
    path = _write_fields(tmp_path / "big.set", labels=[f"E{i}" for i in range(33)], pnts=30000, data=data)
    tracemalloc.start()
    try:
        read_set_header(path, require_events=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1.5 * data.nbytes


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        pytest.param("nbchan", 2.7, "'nbchan' must be a whole number", id="fractional-nbchan"),
        pytest.param("pnts", 40.9, "'pnts' must be a whole number", id="fractional-pnts"),
        pytest.param("trials", 0.5, "'trials' must be a whole number", id="fractional-trials"),
        pytest.param("trials", 0, "'trials' must be at least 1", id="no-trials"),
        pytest.param("nbchan", float("inf"), "'nbchan' must be finite", id="infinite-nbchan"),
        pytest.param("pnts", float("inf"), "'pnts' must be finite", id="infinite-pnts"),
        pytest.param("trials", float("inf"), "'trials' must be finite", id="infinite-trials"),
        pytest.param("srate", float("inf"), "'srate' must be finite", id="infinite-srate"),
    ],
)
def test_header_counts_and_rates_that_describe_no_recording_are_refused_naming_the_file(
    tmp_path: Path, field: str, value: float, message: str
) -> None:
    path = _write_fields(tmp_path / "bad.set", **{field: value})
    with pytest.raises(MissingDataError, match=message) as caught:
        read_set_header(path, require_events=False)
    assert str(caught.value).startswith(str(path.resolve()))


@pytest.mark.parametrize("rate", [float("inf"), float("-inf"), float("nan")])
def test_a_non_finite_sampling_rate_is_refused_as_a_capability_not_a_crash(rate: float) -> None:
    with pytest.raises(CapabilityError, match="finite"):
        resample_ratio(rate, 500.0)
    with pytest.raises(CapabilityError, match="finite"):
        resample_ratio(500.0, rate)


def test_a_drive_prefixed_data_file_name_is_looked_up_beside_the_set(tmp_path: Path) -> None:
    """Only the file name is trusted: a drive prefix such as Q: must not replace the .set's folder."""
    folder = tmp_path / "data"
    folder.mkdir()
    path = _write_fields(folder / "rec.set", data="Q:secret.fdt", datfile="Q:secret.fdt")
    (folder / "secret.fdt").write_bytes(np.zeros(80, dtype="<f4").tobytes())
    header = read_set_header(path, require_events=False)
    assert fdt_path(header) == folder.resolve() / "secret.fdt"


@pytest.mark.parametrize("name", ["..", ".", "Q:"])
def test_a_data_file_name_that_names_no_file_falls_back_to_the_set_stem(tmp_path: Path, name: str) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    path = _write_fields(folder / "rec.set", data=name, datfile=name)
    (folder / "rec.fdt").write_bytes(np.zeros(80, dtype="<f4").tobytes())
    assert fdt_path(read_set_header(path, require_events=False)) == folder.resolve() / "rec.fdt"


# EDF headers


def test_a_short_edf_file_is_refused_once_naming_the_file_once(tmp_path: Path) -> None:
    path = tmp_path / "short.edf"
    path.write_bytes(b"0" * 100)
    with pytest.raises(MissingDataError, match="100 bytes, fewer than the 256-byte EDF header") as caught:
        read_edf_header(path)
    message = str(caught.value)
    assert "cannot read the file" not in message
    assert message.count(str(path.resolve())) == 1


@pytest.mark.parametrize(("count", "message"), [("0", "declares 0 signals"), ("abc", "not a number")])
def test_a_malformed_edf_signal_count_is_refused_as_a_header_problem_not_a_read_failure(
    tmp_path: Path, count: str, message: str
) -> None:
    path = _write_edf(tmp_path / "rec.edf", _signals(), 5)
    _patch(path, 252, count, 4)
    with pytest.raises(MissingDataError, match=message) as caught:
        read_edf_header(path)
    assert "cannot read the file" not in str(caught.value)
    assert str(caught.value).count(str(path.resolve())) == 1


def test_an_edf_rate_is_the_exact_quotient_of_samples_per_record_and_record_duration(tmp_path: Path) -> None:
    """350 samples per 0.7 s record is 500 Hz exactly, not the float quotient 500.00000000000006."""
    path = _write_edf(tmp_path / "rec.edf", _signals(n_records=4, rates=(350, 350, 350)), 4, duration=0.7)
    header = read_edf_header(path)
    assert header.fs("Cz") == 500.0
    assert resample_ratio(header.fs("Cz"), 250.0) == (1, 2)


def test_edf_bytes_already_read_give_the_same_header_and_samples_as_the_file(tmp_path: Path) -> None:
    path = _write_edf(tmp_path / "rec.edf", _signals(), 5)
    payload = path.read_bytes()
    from_file = read_edf_header(path)
    from_bytes = read_edf_header(path, payload=payload)
    assert from_bytes == from_file
    full = edf_module.read_edf_data(from_file)
    assert np.array_equal(edf_module.read_edf_data(from_bytes, payload=payload), full)
    part = edf_module.read_edf_data(from_bytes, ["Cz", "Fp1"], start=150, stop=420, payload=payload)
    assert np.array_equal(part, full[[2, 0], 150:420])
    with pytest.raises(MissingDataError, match="changed after its header was read"):
        edf_module.read_edf_data(from_bytes, payload=payload[:-10])


# Whole numbers of samples


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: DortmundAdapter(fs=1000.0, epoch_sec=2.000004), id="dortmund-epoch"),
        pytest.param(lambda: DortmundAdapter(fs=1000.0, trim_sec=10.00004), id="dortmund-trim"),
        pytest.param(lambda: Ds004902Adapter(fs=500.0, epoch_sec=2.00001), id="ds004902-epoch"),
        pytest.param(lambda: SadtAdapter(fs=500.0, trial_window_sec=4.00002, epoch_sec=4.00002), id="sadt-window"),
    ],
)
def test_a_length_only_close_to_a_whole_number_of_samples_is_refused(build: Callable[[], Any]) -> None:
    with pytest.raises(ValueError, match="whole number of samples"):
        build()


def test_lengths_that_are_whole_numbers_of_samples_up_to_float_rounding_are_accepted() -> None:
    assert DortmundAdapter(fs=250.0, epoch_sec=0.1, trim_sec=0.3).samples_per_epoch == 25
    assert Ds004902Adapter(fs=250.0, epoch_sec=0.1).samples_per_epoch == 25
    assert SadtAdapter(fs=250.0, trial_window_sec=0.3, epoch_sec=0.1).epochs_per_trial == 3


# ds004902


def test_a_ds004902_set_holding_epoched_data_is_refused_while_planning(tmp_path: Path) -> None:
    root = _ds004902_tree(tmp_path)
    folder = root / "sub-02" / "ses-1" / "eeg"
    stem = "sub-02_ses-1_task-eyesopen_eeg"
    # The .fdt written for 600 samples holds exactly two trials of 300, so both .fdt size checks pass.
    _write_fields(
        folder / f"{stem}.set", labels=list(DS004902_CHANNELS), pnts=300, srate=100.0, trials=2,
        data=f"{stem}.fdt", datfile=f"{stem}.fdt",
    )
    with pytest.raises(MissingDataError, match=r"epoched data \(trials=2\) is not supported") as caught:
        Ds004902Adapter(subjects=None, fs=100.0, epoch_sec=1.0).capabilities(root)
    assert f"{stem}.set" in str(caught.value)
    with pytest.raises(MissingDataError, match=r"epoched data \(trials=2\)"):
        plan(resolve_spec(ds004902_spec(root)))


def test_planning_ds004902_parses_each_set_header_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _ds004902_tree(tmp_path)
    reads: list[str] = []
    real = ds004902.read_set_header

    def counting(path: Path, **kwargs: Any) -> Any:
        reads.append(Path(path).name)
        return real(path, **kwargs)

    monkeypatch.setattr(ds004902, "read_set_header", counting)
    planned = plan(resolve_spec(ds004902_spec(root)))
    assert len(planned.manifest_rows) == 6
    assert all(row["fdt_file"] and row["fdt_sha256"] for row in planned.manifest_rows)
    assert sorted(reads) == sorted(path.name for path in root.glob("sub-*/ses-*/eeg/*.set"))


# SADT


def test_sadt_epochs_come_from_the_bytes_whose_checksum_the_recording_row_carries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = sadt_tree(tmp_path, {"s01_051017m.set": ALERT_THEN_DROWSY})
    path = root / "s01_051017m.set"
    before = path.read_bytes()
    (expected,) = list(sadt_adapter().iter_recordings(root))
    replacement = tmp_path / "replacement.set"
    _write_sadt(replacement, ALERT_THEN_DROWSY, seed=99)
    real = sadt.read_set_header

    def replaced_before_parsing(target: Path, **kwargs: Any) -> Any:
        # A sync client finishing a download between the load-time hash and the parse.
        if replacement.exists():
            os.replace(replacement, target)
        return real(target, **kwargs)

    monkeypatch.setattr(sadt, "read_set_header", replaced_before_parsing)
    (loaded,) = list(sadt_adapter().iter_recordings(root))
    assert path.read_bytes() != before
    assert loaded.dataset_meta["recordings"][0]["sha256"] == hashlib.sha256(before).hexdigest()
    assert np.array_equal(loaded.x, expected.x)


def test_a_malformed_sadt_header_facts_entry_is_logged_before_the_header_is_read_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = sadt_tree(tmp_path, {"s01_051017m.set": ALERT_THEN_DROWSY, "s01_060227n.set": MIXED})
    cache = tmp_path / "cache"
    first = sadt_adapter()
    first.hash_cache = HashCache(cache)
    expected = first.capabilities(root).extras
    store = cache / "sadt_header_facts.json"
    payload = json.loads(store.read_text(encoding="utf-8"))
    del next(iter(payload["entries"].values()))["events"]
    store.write_text(json.dumps(payload), encoding="utf-8")
    again = sadt_adapter()
    again.hash_cache = HashCache(cache)
    with caplog.at_level("WARNING"):
        assert again.capabilities(root).extras == expected
    logged = [record.getMessage() for record in caplog.records if "malformed" in record.getMessage()]
    assert len(logged) == 1 and str(store) in logged[0]


# Dortmund


def test_dortmund_declares_stream_gaps_when_its_recordings_stream_several_blocks(tmp_path: Path) -> None:
    root, _ = dortmund_tree(tmp_path)
    assert dortmund_adapter(tasks=ALL_TASKS).capabilities(root).extras.get("stream_gaps") is True
    assert "stream_gaps" not in dortmund_adapter(tasks=["EyesClosed_pre"]).capabilities(root).extras
    spec = dortmund_spec(root, tasks=ALL_TASKS)
    spec["baseline"] = {"id": "causal_running_mean"}
    warnings = plan(resolve_spec(spec)).warnings
    assert any("state runs across trials in baseline 'causal_running_mean'" in warning for warning in warnings)


def test_a_discontinuous_dortmund_block_is_refused_while_planning(tmp_path: Path) -> None:
    root, _ = dortmund_tree(tmp_path)
    block = _edf_path(root, 2, 2, "EyesOpen_pre")
    _patch(block, 192, "EDF+D", 44)
    with pytest.raises(MissingDataError, match="discontinuous") as caught:
        dortmund_adapter(tasks=ALL_TASKS).capabilities(root)
    assert block.name in str(caught.value)


@pytest.mark.parametrize(
    ("channels", "message"),
    [
        pytest.param(len(DORTMUND_CHANNELS), "selected blocks store their EEG in different units", id="across-files"),
        pytest.param(1, "EEG channels are stored in different units", id="within-a-file"),
    ],
)
def test_dortmund_blocks_in_different_units_are_refused_while_planning(
    tmp_path: Path, channels: int, message: str
) -> None:
    root, _ = dortmund_tree(tmp_path)
    block = _edf_path(root, 2, 2, "EyesOpen_pre")
    ns = len(DORTMUND_CHANNELS) + 1
    for i in range(channels):
        _patch(block, 256 + ns * (16 + 80) + i * 8, "mV", 8)
    with pytest.raises(MissingDataError, match=message) as caught:
        dortmund_adapter(tasks=ALL_TASKS).capabilities(root)
    assert block.name in str(caught.value)


def test_loading_dortmund_reads_each_block_once_and_participants_tsv_once_per_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = dortmund_tree(tmp_path)
    adapter = dortmund_adapter(tasks=ALL_TASKS, label="sex")
    adapter.capabilities(root)
    calls: dict[str, list[str]] = {"table": [], "counts": [], "read": []}
    real_table, real_counts, real_read = (
        dortmund._participant_table, dortmund._participant_counts, dortmund._read_bytes
    )

    def counting_table(payload: bytes, path: Path) -> Any:
        calls["table"].append(path.name)
        return real_table(payload, path)

    def counting_counts(table: Any, where: Path) -> Any:
        calls["counts"].append(where.name)
        return real_counts(table, where)

    def counting_read(path: Path) -> bytes:
        calls["read"].append(path.name)
        return real_read(path)

    def no_path_read(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the EDF reader opened a block by its path while loading")

    monkeypatch.setattr(dortmund, "_participant_table", counting_table)
    monkeypatch.setattr(dortmund, "_participant_counts", counting_counts)
    monkeypatch.setattr(dortmund, "_read_bytes", counting_read)
    monkeypatch.setattr(edf_module, "open", no_path_read, raising=False)
    recordings = list(adapter.iter_recordings(root))
    assert len(recordings) == 5
    assert calls["table"] == ["participants.tsv"] and len(calls["counts"]) == 1
    blocks = sorted(path.name for path in root.glob("sub-*/ses-*/eeg/*.edf"))
    assert sorted(name for name in calls["read"] if name.endswith(".edf")) == blocks
    rows = [recording.dataset_meta["recordings"][0] for recording in recordings]
    assert rows == adapter.manifest(root)


# M3CV


def test_m3cv_declares_a_complete_walk_only_for_every_subject_of_every_part(tmp_path: Path) -> None:
    root = m3cv_tree(tmp_path)
    assert M3cvAdapter(parts=list(PARTS)).capabilities(root).extras["complete_walk"] is True
    assert M3cvAdapter().capabilities(root).extras["complete_walk"] is False
    assert M3cvAdapter(parts=["Enrollment"]).capabilities(root).extras["complete_walk"] is False
    assert M3cvAdapter(parts=list(PARTS), subjects=[1, 2]).capabilities(root).extras["complete_walk"] is False
