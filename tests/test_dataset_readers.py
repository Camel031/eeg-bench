"""The file readers and signal helpers the dataset adapters share return exactly what the file holds.

The EEGLAB reader gives the header fields, channel labels and events of a .set
file, and its samples whether they are embedded or in a .fdt beside it; a .fdt
whose size disagrees with the header is refused, naming the file and both
byte counts. The EDF reader gives the fixed and per-signal headers, skips the
annotation signal, scales digital samples to physical units, and reads a
subset of signals over a sample range without reading the rest of the file.
The signal helpers resample by the reduced rational ratio and rename the old
10-20 temporal labels. Every fixture is written into tmp_path by the test.
"""
from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.io as sio
from scipy.signal import resample_poly

from eegbench.datasets.edf import read_edf_data, read_edf_header
from eegbench.datasets.eeglab import fdt_size_problem, read_set_data, read_set_header
from eegbench.datasets.signal import (
    CHANNEL_NAMINGS,
    MAX_RESAMPLE_FACTOR,
    channel_names,
    resample,
    resample_ratio,
    resample_record,
)
from eegbench.errors import CapabilityError, MissingDataError

LABELS = ["Fp1", "T3", "Cz"]


def _write_set(
    path: Path,
    data: np.ndarray,
    *,
    labels: list[str] | None = None,
    fs: float = 250.0,
    events: list[tuple[Any, float]] | None = None,
    layout: str = "struct",
    fdt: str | None = None,
    trials: int = 1,
    omit: tuple[str, ...] = (),
) -> Path:
    """An EEGLAB .set as EEGLAB writes it: numeric event types as doubles, data embedded or in a .fdt."""
    labels = LABELS if labels is None else labels
    n_channels, n_samples = data.shape[0], data.shape[1]
    chanlocs = np.zeros((1, len(labels)), dtype=[("labels", "O")])
    for i, name in enumerate(labels):
        chanlocs[0, i]["labels"] = name
    event_list = [("251", 101.0), (253, 351.0)] if events is None else events
    if event_list:
        event = np.zeros((1, len(event_list)), dtype=[("type", "O"), ("latency", "O")])
        for i, (kind, latency) in enumerate(event_list):
            event[0, i]["type"] = kind if isinstance(kind, str) else np.array([[float(kind)]])
            event[0, i]["latency"] = np.array([[float(latency)]])
    else:
        event = np.array([])
    fields: dict[str, Any] = {
        "nbchan": n_channels, "pnts": n_samples, "srate": float(fs), "trials": trials,
        "chanlocs": chanlocs, "event": event,
    }
    if fdt is None:
        fields["data"] = data.astype(np.float32)
    else:
        fields["data"] = fdt
        fields["datfile"] = fdt
        flat = np.ascontiguousarray(data.reshape(n_channels, -1).T).astype("<f4")
        (path.parent / fdt).write_bytes(flat.tobytes())
    for name in omit:
        fields.pop(name)
    sio.savemat(path, {"EEG": fields} if layout == "struct" else fields)
    return path


def _data(n_channels: int = 3, n_samples: int = 40, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n_channels, n_samples)).astype(np.float32)


# EEGLAB .set


@pytest.mark.parametrize("layout", ["struct", "flat"])
def test_a_set_header_gives_rate_shape_labels_and_events(tmp_path: Path, layout: str) -> None:
    path = _write_set(tmp_path / "rec.set", _data(), layout=layout)
    header = read_set_header(path)
    assert header.srate == 250.0
    assert (header.nbchan, header.pnts, header.trials) == (3, 40, 1)
    assert header.labels == ("Fp1", "T3", "Cz")
    assert header.events == (("251", 101.0), ("253", 351.0))
    assert header.path == path.resolve()


@pytest.mark.parametrize("fdt", [None, "rec.fdt"])
def test_set_samples_read_back_exactly_embedded_or_from_the_fdt(tmp_path: Path, fdt: str | None) -> None:
    data = _data()
    header = read_set_header(_write_set(tmp_path / "rec.set", data, fdt=fdt))
    assert isinstance(header.data_ref, str) == (fdt is not None)
    out = read_set_data(header)
    assert out.dtype == np.float32 and out.flags.c_contiguous
    assert np.array_equal(out, data)


def test_a_truncated_fdt_is_refused_naming_the_file_and_both_byte_counts(tmp_path: Path) -> None:
    header = read_set_header(_write_set(tmp_path / "rec.set", _data(), fdt="rec.fdt"))
    fdt = tmp_path / "rec.fdt"
    fdt.write_bytes(fdt.read_bytes()[:-8])
    problem = fdt_size_problem(header)
    assert problem is not None and "rec.fdt" in problem and "472" in problem and "480" in problem
    with pytest.raises(MissingDataError, match=r"rec\.fdt has 472 bytes.*480"):
        read_set_data(header)


def test_a_complete_fdt_and_embedded_data_have_no_size_problem(tmp_path: Path) -> None:
    assert fdt_size_problem(read_set_header(_write_set(tmp_path / "a.set", _data(), fdt="a.fdt"))) is None
    assert fdt_size_problem(read_set_header(_write_set(tmp_path / "b.set", _data()))) is None


def test_the_fdt_is_found_beside_the_set_whatever_folder_the_header_names(tmp_path: Path) -> None:
    data = _data()
    path = _write_set(tmp_path / "rec.set", data, fdt="rec.fdt")
    header = read_set_header(path)
    header = type(header)(**{**header.__dict__, "data_ref": "C:\\recording_pc\\study\\rec.fdt"})
    assert np.array_equal(read_set_data(header), data)


def test_a_missing_fdt_is_refused_naming_where_it_was_looked_for(tmp_path: Path) -> None:
    header = read_set_header(_write_set(tmp_path / "rec.set", _data(), fdt="rec.fdt"))
    (tmp_path / "rec.fdt").unlink()
    with pytest.raises(MissingDataError, match="data file not found"):
        read_set_data(header)


def test_a_mat_v73_file_is_refused_with_a_clear_message(tmp_path: Path) -> None:
    path = tmp_path / "hdf5.set"
    text = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Mon Jan  1 00:00:00 2024 HDF5 schema 1.00 ."
    path.write_bytes(text.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM" + b"\x00" * 512)
    with pytest.raises(MissingDataError, match="MAT v7.3"):
        read_set_header(path)


def test_a_file_that_is_not_a_mat_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "junk.set"
    path.write_bytes(b"not a mat file at all")
    with pytest.raises(MissingDataError, match="junk.set"):
        read_set_header(path)


def test_a_memory_error_while_parsing_is_not_turned_into_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_set(tmp_path / "rec.set", _data())

    def exhausted(*args: Any, **kwargs: Any) -> None:
        raise MemoryError("machine is out of memory")

    monkeypatch.setattr(sio, "loadmat", exhausted)
    with pytest.raises(MemoryError):
        read_set_header(path)


def test_integer_valued_numeric_event_types_become_their_code(tmp_path: Path) -> None:
    header = read_set_header(_write_set(tmp_path / "rec.set", _data(), events=[(252.0, 10.0), ("boundary", 1.0)]))
    assert header.events == (("252", 10.0), ("boundary", 1.0))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"events": [(251.5, 10.0)]}, "non-integer type", id="fractional-type"),
        pytest.param({"labels": ["Fp1", "Cz"]}, "2 labels but nbchan=3", id="label-count"),
        pytest.param({"labels": ["Fp1", " ", "Cz"]}, "empty label", id="blank-label"),
        pytest.param({"omit": ("srate",)}, "missing required field 'srate'", id="no-srate"),
        pytest.param({"omit": ("event",)}, "no event field", id="no-event-field"),
        pytest.param({"fs": 0.0}, "'srate' must be positive", id="zero-rate"),
    ],
)
def test_malformed_set_headers_are_refused_naming_the_file(tmp_path: Path, kwargs: dict, message: str) -> None:
    path = _write_set(tmp_path / "bad.set", _data(), **kwargs)
    with pytest.raises(MissingDataError, match=message) as caught:
        read_set_header(path)
    assert "bad.set" in str(caught.value)


def test_a_resting_recording_without_events_reads_when_events_are_not_required(tmp_path: Path) -> None:
    path = _write_set(tmp_path / "rest.set", _data(), omit=("event",))
    assert read_set_header(path, require_events=False).events == ()


def test_epoched_set_data_is_refused(tmp_path: Path) -> None:
    data = np.zeros((3, 10, 2), dtype=np.float32)
    header = read_set_header(_write_set(tmp_path / "ep.set", data, trials=2))
    with pytest.raises(MissingDataError, match="epoched"):
        read_set_data(header)


# EDF


def _field(value: Any, width: int) -> bytes:
    text = str(value)
    assert len(text) <= width, text
    return text.ljust(width).encode("ascii")


def _write_edf(
    path: Path,
    signals: list[dict[str, Any]],
    n_records: int,
    *,
    duration: float = 1.0,
    reserved: str = "EDF+C",
    annotation_samples: int = 4,
) -> Path:
    """signals: dicts with label, pmin, pmax, dmin, dmax and digital (n_records * samples_per_record int16)."""
    table = [dict(s) for s in signals]
    if annotation_samples:
        table.append({
            "label": "EDF Annotations", "pmin": -1, "pmax": 1, "dmin": -32768, "dmax": 32767,
            "digital": np.zeros(n_records * annotation_samples, dtype=np.int16),
        })
    for signal in table:
        signal["spr"] = len(signal["digital"]) // n_records
    ns = len(table)
    header = (
        _field("0", 8) + _field("X X X X", 80) + _field("Startdate 01-JAN-2024 X X X", 80)
        + _field("01.01.24", 8) + _field("10.00.00", 8) + _field(256 + 256 * ns, 8) + _field(reserved, 44)
        + _field(n_records, 8) + _field(f"{duration:g}", 8) + _field(ns, 4)
    )
    for key, width in (("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8), ("pmax", 8),
                       ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("spr", 8), ("reserved", 32)):
        header += b"".join(_field(signal.get(key, "uV" if key == "unit" else ""), width) for signal in table)
    records = b"".join(
        np.asarray(signal["digital"][r * signal["spr"]:(r + 1) * signal["spr"]], dtype="<i2").tobytes()
        for r in range(n_records)
        for signal in table
    )
    path.write_bytes(header + records)
    return path


def _signals(n_records: int = 5, rates: tuple[int, ...] = (100, 100, 100), seed: int = 0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    scales = [(-3200.5, 3200.5, -32768, 32767), (-500.0, 1500.0, -2048, 2047), (100.0, -100.0, 0, 1000)]
    return [
        {
            "label": label, "pmin": pmin, "pmax": pmax, "dmin": dmin, "dmax": dmax,
            "digital": rng.integers(dmin, dmax + 1, size=n_records * rate).astype(np.int16),
        }
        for label, rate, (pmin, pmax, dmin, dmax) in zip(LABELS, rates, scales)
    ]


def _physical(signal: dict[str, Any]) -> np.ndarray:
    digital = signal["digital"].astype(np.float64)
    scale = (signal["pmax"] - signal["pmin"]) / (signal["dmax"] - signal["dmin"])
    return (digital - signal["dmin"]) * scale + signal["pmin"]


def test_the_edf_header_lists_the_eeg_signals_and_skips_the_annotation_signal(tmp_path: Path) -> None:
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", _signals(), 5))
    assert header.labels == ("Fp1", "T3", "Cz")
    assert header.n_records == 5 and header.record_duration == 1.0
    assert header.edf_plus and not header.discontinuous
    assert header.fs("T3") == 100.0
    assert len(header.signals) == 4 and header.signals[-1].label == "EDF Annotations"
    assert header.n_samples("Cz") == 500


def test_edf_digital_samples_are_scaled_to_physical_units(tmp_path: Path) -> None:
    signals = _signals()
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", signals, 5))
    out = read_edf_data(header)
    assert out.shape == (3, 500) and out.dtype == np.float64
    np.testing.assert_allclose(out, np.stack([_physical(s) for s in signals]), rtol=1e-12, atol=1e-9)


def test_a_subset_of_signals_over_a_sample_range_matches_the_full_read(tmp_path: Path) -> None:
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", _signals(), 5))
    full = read_edf_data(header)
    part = read_edf_data(header, ["Cz", "Fp1"], start=150, stop=420)
    assert np.array_equal(part, full[[2, 0], 150:420])
    assert np.array_equal(read_edf_data(header, ["T3"], start=499, stop=500), full[[1], 499:500])


def test_a_sample_range_reads_only_the_data_records_it_covers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", _signals(n_records=50), 50))
    requested: list[int] = []
    real_fromfile = np.fromfile

    def counting(file: Any, dtype: Any = float, count: int = -1, **kwargs: Any) -> np.ndarray:
        requested.append(count)
        return real_fromfile(file, dtype=dtype, count=count, **kwargs)

    monkeypatch.setattr(np, "fromfile", counting)
    read_edf_data(header, ["Cz"], start=250, stop=320)
    record_values = sum(signal.samples_per_record for signal in header.signals)
    assert requested == [2 * record_values]


def test_a_truncated_edf_is_refused_naming_the_file_and_both_byte_counts(tmp_path: Path) -> None:
    path = _write_edf(tmp_path / "rec.edf", _signals(), 5)
    complete = path.stat().st_size
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(MissingDataError, match=rf"rec\.edf has {complete - 10} bytes.*{complete}"):
        read_edf_header(path)


def test_bytes_after_the_declared_records_are_counted_and_left_unread(tmp_path: Path) -> None:
    """EDFlib (and so pyEDFlib) opens such a file too: every declared record is present."""
    signals = _signals()
    path = _write_edf(tmp_path / "rec.edf", signals, 5)
    assert read_edf_header(path).trailing_bytes == 0
    path.write_bytes(path.read_bytes() + b"\x01" * 7)
    header = read_edf_header(path)
    assert header.trailing_bytes == 7
    assert header.n_records == 5
    np.testing.assert_allclose(read_edf_data(header), np.stack([_physical(s) for s in signals]), rtol=1e-12, atol=1e-9)


def test_requested_edf_signals_with_different_sampling_rates_are_refused(tmp_path: Path) -> None:
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", _signals(rates=(100, 50, 100)), 5))
    with pytest.raises(MissingDataError, match="different sampling rates"):
        read_edf_data(header, ["Fp1", "T3"])
    assert read_edf_data(header, ["Fp1", "Cz"]).shape == (2, 500)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param({"dmax": -32768}, "digital maximum", id="flat-digital-range"),
        pytest.param({"pmax": -3200.5}, "physical minimum and maximum", id="flat-physical-range"),
        pytest.param({"pmin": "abc"}, "not a number", id="non-numeric"),
    ],
)
def test_malformed_edf_signal_headers_are_refused(tmp_path: Path, change: dict, message: str) -> None:
    signals = _signals()
    signals[0].update(change)
    with pytest.raises(MissingDataError, match=message):
        read_edf_header(_write_edf(tmp_path / "bad.edf", signals, 5))


def test_unknown_signals_and_ranges_outside_the_recording_are_refused(tmp_path: Path) -> None:
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", _signals(), 5))
    with pytest.raises(MissingDataError, match="no signal labelled 'O1'"):
        read_edf_data(header, ["O1"])
    with pytest.raises(MissingDataError, match="EDF Annotations"):
        read_edf_data(header, ["EDF Annotations"])
    with pytest.raises(MissingDataError, match="sample range"):
        read_edf_data(header, ["Cz"], start=400, stop=501)


def test_a_discontinuous_edf_plus_file_is_not_read_as_a_continuous_signal(tmp_path: Path) -> None:
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", _signals(), 5, reserved="EDF+D"))
    assert header.discontinuous
    with pytest.raises(MissingDataError, match="discontinuous"):
        read_edf_data(header)


def test_a_plain_edf_without_annotations_reads_every_signal(tmp_path: Path) -> None:
    signals = _signals()
    header = read_edf_header(_write_edf(tmp_path / "rec.edf", signals, 5, reserved="", annotation_samples=0))
    assert not header.edf_plus
    assert np.allclose(read_edf_data(header, ["T3"]), _physical(signals[1]))


# Resampling and channel names


@pytest.mark.parametrize(
    ("native", "target", "ratio"),
    [
        pytest.param(1000.0, 250.0, (1, 4), id="decimate-by-4"),
        pytest.param(5000.0, 500.0, (1, 10), id="decimate-by-10"),
        pytest.param(250.0, 256.0, (128, 125), id="rational"),
        pytest.param(500.0, 500.0, (1, 1), id="identity"),
        pytest.param(200.0, 128.0, (16, 25), id="down-rational"),
    ],
)
def test_the_resample_ratio_is_the_reduced_fraction_target_over_native(
    native: float, target: float, ratio: tuple[int, int]
) -> None:
    assert resample_ratio(native, target) == ratio


def test_a_ratio_needing_factors_above_the_limit_is_refused() -> None:
    assert MAX_RESAMPLE_FACTOR == 1000
    with pytest.raises(CapabilityError, match="1001/1000"):
        resample_ratio(1000.0, 1001.0)
    with pytest.raises(CapabilityError, match="positive"):
        resample_ratio(500.0, 0.0)


def test_resampling_applies_resample_poly_with_the_reduced_ratio() -> None:
    x = np.random.default_rng(1).normal(size=(2, 3, 1000)).astype(np.float32)
    out = resample(x, 1000.0, 250.0)
    assert out.dtype == np.float64 and out.shape == (2, 3, 250)
    assert np.array_equal(out, resample_poly(x.astype(np.float64), 1, 4, axis=-1))
    same = resample(x, 1000.0, 1000.0)
    assert same.dtype == np.float64 and np.array_equal(same, x.astype(np.float64))


def test_the_resample_record_names_the_native_rate_and_the_ratio() -> None:
    assert resample_record(5000.0, 500.0) == {"native_fs": 5000.0, "fs": 500.0, "up": 1, "down": 10}


def test_modern_channel_names_rename_the_old_temporal_labels_in_any_case() -> None:
    names = ["FP1", "t3", "T4", " T5", "t6", "Cz", "A1"]
    assert channel_names(names, "modern") == ("FP1", "T7", "T8", "P7", "P8", "Cz", "A1")
    assert channel_names(names, "as_recorded") == tuple(names)
    assert CHANNEL_NAMINGS == ("modern", "as_recorded")


def test_a_rename_that_collides_with_a_recorded_channel_is_refused() -> None:
    with pytest.raises(CapabilityError, match="as_recorded"):
        channel_names(["T3", "T7", "Cz"], "modern")


def test_an_unknown_channel_naming_is_refused() -> None:
    with pytest.raises(ValueError, match="modern, as_recorded"):
        channel_names(["Cz"], "legacy")


def test_readers_never_open_a_file_for_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    set_path = _write_set(tmp_path / "rec.set", _data(), fdt="rec.fdt")
    edf_path = _write_edf(tmp_path / "rec.edf", _signals(), 5)
    real_open = builtins.open

    def read_only(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        assert not any(flag in mode for flag in "wax+"), f"{file} opened with mode {mode}"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", read_only)
    read_set_data(read_set_header(set_path))
    read_edf_data(read_edf_header(edf_path), ["Cz"], start=10, stop=20)
