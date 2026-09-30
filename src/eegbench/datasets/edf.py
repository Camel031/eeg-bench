"""EDF and EDF+ files, read with numpy alone (eeg-bench does not depend on pyEDFlib).

The layout is the one in the EDF specification (Kemp et al. 1992) and its
EDF+ extension (Kemp and Olivan 2003): a 256-byte fixed header, then 256
bytes per signal stored field by field (all labels, then all transducers, and
so on), then the data records, each holding samples_per_record little-endian
int16 values of every signal in turn. The header is checked against the file
size, so a truncated file is refused before any sample is read, naming the
file and both byte counts. Bytes after the last declared record are left
unread and counted in EdfHeader.trailing_bytes, as EDFlib opens such a file
too: every declared record is present.

The "EDF Annotations" signal of EDF+ holds text, not samples: it counts
towards the record layout but is left out of labels and cannot be read as a
signal. EDF+D (discontinuous) files are refused for sample reading, because
there a sample index is not a time. BDF (24-bit samples) is not read.

Digital values become physical ones as bitvalue * (offset + digital), with
bitvalue = (physical_max - physical_min) / (digital_max - digital_min) and
offset = physical_max / bitvalue - digital_max. That is the standard linear
map, (digital - digital_min) * bitvalue + physical_min, written the way EDFlib
(which pyEDFlib wraps) evaluates it, so the float64 values follow the same
arithmetic. Values outside the declared digital range are scaled, not clipped.

A signal's rate is samples per record over the record duration, divided as
the decimal numbers the header writes (350 per 0.7 s is 500 Hz exactly), so a
duration a float cannot hold does not turn a whole rate into one no resample
ratio reduces. A malformed header is refused as a header problem, never
reported as a failure to read the file.

read_edf_data reads a subset of signals over a sample range: it seeks to the
first data record the range touches and reads only the records it covers, so
a short window of a long file costs a few records, not the file. The requested
signals must share one sampling rate. A caller that has read and hashed the
file itself passes its bytes as payload to both functions, which then parse
those bytes and never open the file, so the samples come from the bytes that
were hashed and the file is read once.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np

from eegbench.errors import MissingDataError

ANNOTATION_LABEL = "EDF Annotations"
FIXED_HEADER_BYTES = 256
SIGNAL_HEADER_BYTES = 256
_SIGNAL_FIELDS = (
    ("label", 16), ("transducer", 80), ("physical_dimension", 8), ("physical_min", 8), ("physical_max", 8),
    ("digital_min", 8), ("digital_max", 8), ("prefiltering", 80), ("samples_per_record", 8), ("reserved", 32),
)


@dataclass(frozen=True)
class EdfSignal:
    """One signal's header: its label, units, scaling and samples per data record."""

    label: str
    transducer: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    prefiltering: str
    samples_per_record: int

    @property
    def is_annotation(self) -> bool:
        return self.label == ANNOTATION_LABEL

    @property
    def bitvalue(self) -> float:
        return (self.physical_max - self.physical_min) / (self.digital_max - self.digital_min)

    @property
    def offset(self) -> float:
        return self.physical_max / self.bitvalue - self.digital_max


@dataclass(frozen=True)
class EdfHeader:
    """The fixed header and every signal header of an EDF or EDF+ file."""

    path: Path
    version: str
    patient: str
    recording: str
    start_date: str
    start_time: str
    header_bytes: int
    reserved: str
    n_records: int
    record_duration: float
    signals: tuple[EdfSignal, ...]
    file_size: int
    record_duration_exact: Fraction
    """The duration field as the decimal number it is written as (0.7 is 7/10), which fs divides by."""

    @property
    def edf_plus(self) -> bool:
        return self.reserved.startswith("EDF+")

    @property
    def discontinuous(self) -> bool:
        return self.reserved.startswith("EDF+D")

    @property
    def labels(self) -> tuple[str, ...]:
        """The labels of the signals that hold samples, in file order."""
        return tuple(signal.label for signal in self.signals if not signal.is_annotation)

    @property
    def record_values(self) -> int:
        return sum(signal.samples_per_record for signal in self.signals)

    @property
    def record_bytes(self) -> int:
        return 2 * self.record_values

    @property
    def file_bytes(self) -> int:
        """The size the header implies: header bytes plus every declared data record."""
        return self.header_bytes + self.n_records * self.record_bytes

    @property
    def trailing_bytes(self) -> int:
        """Bytes after the last declared data record, which are not read."""
        return self.file_size - self.file_bytes

    def signal(self, label: str) -> tuple[int, EdfSignal]:
        """Position among all signals and header of the one sample signal labelled label."""
        if label == ANNOTATION_LABEL:
            raise MissingDataError(f"{self.path}: '{ANNOTATION_LABEL}' holds EDF+ annotation text, not samples")
        found = [(i, signal) for i, signal in enumerate(self.signals) if signal.label == label]
        if not found:
            raise MissingDataError(f"{self.path}: no signal labelled {label!r}; the signals are {list(self.labels)}")
        if len(found) > 1:
            raise MissingDataError(f"{self.path}: {len(found)} signals are labelled {label!r}")
        return found[0]

    def fs(self, label: str) -> float:
        """Sampling rate of a signal in Hz: samples per record over the record duration, divided exactly.

        350 samples per 0.7 s record is 500.0, not the float quotient
        500.00000000000006, which resample_ratio would read as a ratio no
        target rate reduces to a small fraction.
        """
        return float(self.signal(label)[1].samples_per_record / self.record_duration_exact)

    def n_samples(self, label: str) -> int:
        return self.signal(label)[1].samples_per_record * self.n_records


def _text(raw: bytes) -> str:
    return raw.decode("latin-1").strip()


def _number(raw: bytes, what: str, path: Path, *, integer: bool = False) -> float:
    text = _text(raw)
    try:
        value = float(text)
    except ValueError:
        raise MissingDataError(f"{path}: the {what} field is not a number ({text!r})") from None
    if not np.isfinite(value) or (integer and not value.is_integer()):
        expected = "an integer" if integer else "finite"
        raise MissingDataError(f"{path}: the {what} field must be {expected}, got {text!r}")
    return value


def read_edf_header(path: Path | str, *, payload: bytes | None = None) -> EdfHeader:
    """The fixed and per-signal headers of an EDF or EDF+ file; a file shorter than they imply is refused.

    payload, when given, is the file's bytes already read (and hashed) by the
    caller: the header is parsed from them and the file is not opened.
    """
    path = Path(path).resolve()
    if payload is None and not path.is_file():
        raise MissingDataError(f"{path}: file not found")
    size = path.stat().st_size if payload is None else len(payload)
    try:
        with open(path, "rb") if payload is None else io.BytesIO(payload) as handle:
            fixed = handle.read(FIXED_HEADER_BYTES)
            if len(fixed) < FIXED_HEADER_BYTES:
                raise MissingDataError(f"{path} has {size} bytes, fewer than the {FIXED_HEADER_BYTES}-byte EDF header")
            ns = int(_number(fixed[252:256], "number of signals", path, integer=True))
            if ns < 1:
                raise MissingDataError(f"{path}: the header declares {ns} signals")
            table = handle.read(ns * SIGNAL_HEADER_BYTES)
    except MissingDataError:
        # MissingDataError is an OSError (FileNotFoundError); a malformed header is not a failure to read the file.
        raise
    except OSError as error:
        raise MissingDataError(f"{path}: cannot read the file ({error})") from error
    if len(table) < ns * SIGNAL_HEADER_BYTES:
        raise MissingDataError(f"{path} has {size} bytes, fewer than its header of {ns} signals needs")
    version = _text(fixed[0:8])
    if version != "0":
        raise MissingDataError(
            f"{path}: version field {version!r}; only EDF and EDF+ (version 0) are read, BDF's 24-bit samples are not"
        )
    header_bytes = int(_number(fixed[184:192], "header size", path, integer=True))
    if header_bytes != FIXED_HEADER_BYTES + ns * SIGNAL_HEADER_BYTES:
        raise MissingDataError(
            f"{path}: the header size field says {header_bytes} bytes, but {ns} signals need "
            f"{FIXED_HEADER_BYTES + ns * SIGNAL_HEADER_BYTES}"
        )
    n_records = int(_number(fixed[236:244], "number of data records", path, integer=True))
    if n_records < 1:
        raise MissingDataError(
            f"{path}: the header gives {n_records} data records (EDF writes -1 while a file is still being recorded)"
        )
    duration = _number(fixed[244:252], "data record duration", path)
    if duration <= 0:
        raise MissingDataError(f"{path}: the data record duration must be positive, got {duration}")
    try:
        duration_exact = Fraction(_text(fixed[244:252]))
    except ValueError:
        # A spelling float() reads and Fraction() does not; the float is then the best reading there is.
        duration_exact = Fraction(duration)

    fields: dict[str, list[bytes]] = {}
    position = 0
    for name, width in _SIGNAL_FIELDS:
        fields[name] = [table[position + i * width: position + (i + 1) * width] for i in range(ns)]
        position += ns * width
    signals = []
    for i in range(ns):
        label = _text(fields["label"][i])
        signal = EdfSignal(
            label=label,
            transducer=_text(fields["transducer"][i]),
            physical_dimension=_text(fields["physical_dimension"][i]),
            physical_min=_number(fields["physical_min"][i], f"physical minimum of {label!r}", path),
            physical_max=_number(fields["physical_max"][i], f"physical maximum of {label!r}", path),
            digital_min=int(_number(fields["digital_min"][i], f"digital minimum of {label!r}", path, integer=True)),
            digital_max=int(_number(fields["digital_max"][i], f"digital maximum of {label!r}", path, integer=True)),
            prefiltering=_text(fields["prefiltering"][i]),
            samples_per_record=int(
                _number(fields["samples_per_record"][i], f"samples per record of {label!r}", path, integer=True)
            ),
        )
        if signal.samples_per_record < 1:
            raise MissingDataError(f"{path}: signal {label!r} has {signal.samples_per_record} samples per record")
        if not signal.is_annotation:
            if signal.digital_max <= signal.digital_min:
                raise MissingDataError(
                    f"{path}: signal {label!r} has digital maximum {signal.digital_max}, which must exceed its "
                    f"digital minimum {signal.digital_min}"
                )
            if signal.physical_max == signal.physical_min:
                raise MissingDataError(
                    f"{path}: signal {label!r} has physical minimum and maximum both {signal.physical_min}, so "
                    "its samples cannot be scaled"
                )
        signals.append(signal)

    header = EdfHeader(
        path=path,
        version=version,
        patient=_text(fixed[8:88]),
        recording=_text(fixed[88:168]),
        start_date=_text(fixed[168:176]),
        start_time=_text(fixed[176:184]),
        header_bytes=header_bytes,
        reserved=_text(fixed[192:236]),
        n_records=n_records,
        record_duration=duration,
        signals=tuple(signals),
        file_size=size,
        record_duration_exact=duration_exact,
    )
    if size < header.file_bytes:
        raise MissingDataError(
            f"{path} has {size} bytes, but its header implies {header.file_bytes} ({header_bytes} header bytes + "
            f"{n_records} data records x {header.record_bytes} bytes)"
        )
    return header


def read_edf_data(
    header: EdfHeader,
    signals: Sequence[str] | None = None,
    start: int = 0,
    stop: int | None = None,
    *,
    payload: bytes | None = None,
) -> np.ndarray:
    """(signals, stop - start) physical samples in float64; all sample signals when signals is None.

    payload, when given, is the file's bytes the header was parsed from: the
    records are read from them without a copy and the file is not opened.
    """
    if header.discontinuous:
        raise MissingDataError(
            f"{header.path}: EDF+D files are discontinuous, so a sample index is not a time; they are not read"
        )
    labels = header.labels if signals is None else tuple(signals)
    if not labels:
        raise MissingDataError(f"{header.path}: no signal was requested")
    chosen = [header.signal(label) for label in labels]
    rates = {signal.samples_per_record for _, signal in chosen}
    if len(rates) > 1:
        listed = ", ".join(
            f"{signal.label} {signal.samples_per_record / header.record_duration:g} Hz" for _, signal in chosen
        )
        raise MissingDataError(
            f"{header.path}: the requested signals have different sampling rates ({listed}); read them separately"
        )
    per_record = rates.pop()
    total = per_record * header.n_records
    stop = total if stop is None else int(stop)
    start = int(start)
    if not 0 <= start < stop <= total:
        raise MissingDataError(
            f"{header.path}: the sample range {start} to {stop} lies outside the recording's {total} samples"
        )
    first = start // per_record
    count = -(-stop // per_record) - first
    offset = header.header_bytes + first * header.record_bytes
    if payload is None:
        try:
            with open(header.path, "rb") as handle:
                handle.seek(offset)
                values = np.fromfile(handle, dtype="<i2", count=count * header.record_values)
        except OSError as error:
            raise MissingDataError(f"{header.path}: cannot read the data records ({error})") from error
    else:
        view = memoryview(payload)[offset:offset + 2 * count * header.record_values]
        values = np.frombuffer(view[:len(view) - len(view) % 2], dtype="<i2")
    if values.size != count * header.record_values:
        raise MissingDataError(
            f"{header.path}: ended after {values.size} of the {count * header.record_values} values requested; "
            "the file changed after its header was read"
        )
    records = values.reshape(count, header.record_values)
    starts = np.concatenate([[0], np.cumsum([signal.samples_per_record for signal in header.signals])])
    skip = start - first * per_record
    out = np.empty((len(chosen), stop - start), dtype=np.float64)
    for row, (position, signal) in enumerate(chosen):
        column = starts[position]
        digital = records[:, column:column + per_record].reshape(-1)[skip:skip + stop - start]
        out[row] = signal.bitvalue * (signal.offset + digital.astype(np.float64))
    return out
