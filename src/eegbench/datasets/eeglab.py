"""EEGLAB .set files, read with scipy and numpy alone (eeg-bench has no mne).

Ported from the earlier probe code's scripts/eeglab_set.py. Two MAT v5 layouts occur: one
top-level EEG struct (SADT, most ds004902 files) and a flattened layout where
every field of EEG is its own top-level variable. EEG.data is either the
samples themselves, a float32 (nbchan, pnts) array embedded in the .set
(SADT), or the name of a .fdt beside the .set (ds004902). A .fdt is
little-endian float32 written sample-major by EEGLAB, so it is read as
reshape(pnts, nbchan).T, after checking that its size is exactly
nbchan * pnts * trials * 4 bytes; fdt_size_problem runs that check from the
header alone, so an adapter can refuse a truncated file before loading.
MAT v7.3 (HDF5) files are refused with a message saying so.

The header is parsed with scipy's loadmat, which reads the whole file: for a
.set with embedded samples the header therefore carries the samples too
(data_ref), and read_set_data(release=True) drops them from the header once
the C-ordered copy exists, which halves peak memory on large files. A caller
that has already read and hashed the file passes its bytes as payload, and
the header is parsed from them, so it describes the bytes that were hashed.

Every bad file raises MissingDataError whose message starts with the .set
path. A MemoryError is the machine, not the file, and passes through
unwrapped. Nothing is dropped quietly: a channel without a label, an event
without a type or latency, a label count that disagrees with nbchan and
epoched data (trials > 1) are refused, and so are an nbchan, pnts or trials
that is not a finite whole number of at least 1 and an srate that is not
finite and positive. An absent event field is refused too, unless the caller
passes require_events=False, which resting recordings need because they
carry no markers.

Event types are text: a numeric type (EEGLAB writes codes as doubles) becomes
its integer code as text, and a fractional one is refused. Latencies are
returned as EEGLAB stores them, 1-based samples; callers subtract one.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Callable

import numpy as np
import scipy.io as sio
from scipy.io.matlab import matfile_version

from eegbench.errors import MissingDataError


@dataclass
class SetHeader:
    """What a .set file says about its recording, and where its samples are."""

    path: Path
    nbchan: int
    pnts: int
    srate: float
    labels: tuple[str, ...]
    events: tuple[tuple[str, float], ...]
    data_ref: np.ndarray | str | None
    trials: int = 1
    released: bool = False


def _first(value: object) -> object:
    """First scalar of a MAT field, which scipy hands back 0-d, 1-element or nested; None when empty.

    It reads through .flat, which never copies: loadmat hands the embedded
    samples back Fortran-ordered, where ravel would copy the whole matrix.
    """
    array = np.asarray(value)
    return None if array.size == 0 else array.flat[0]


def _text(value: object) -> str | None:
    """A MAT char field as a plain str, or None when it is absent or blank."""
    if not isinstance(value, str):
        value = _first(value)
    if isinstance(value, (str, np.str_)):
        text = str(value).strip()
        return text or None
    return None


def _samples(value: object) -> np.ndarray | None:
    """The embedded samples of EEG.data, or None when the field holds no usable array.

    None covers the empty array older EEGLAB versions leave when the samples
    live in a .fdt, so the caller falls back to datfile.
    """
    if value is None or isinstance(value, str):
        return None
    array = np.asarray(value)
    if array.size == 0 or not np.issubdtype(array.dtype, np.number):
        return None
    return array


def _labels(chanlocs: object, path: Path) -> tuple[str, ...]:
    out: list[str] = []
    if chanlocs is None:
        return ()
    for i, channel in enumerate(np.atleast_1d(chanlocs)):
        raw = _first(getattr(channel, "labels", None))
        name = "" if raw is None else str(raw)
        if not name.strip():
            raise MissingDataError(f"{path}: channel {i} has an empty label in chanlocs")
        out.append(name)
    return tuple(out)


def _events(event: object, path: Path, *, require: bool) -> tuple[tuple[str, float], ...]:
    if event is None:
        if not require:
            # A resting recording has no markers to lose, so an absent field is the file saying so.
            return ()
        raise MissingDataError(f"{path}: no event field, so the markers this file should carry cannot be read")
    out: list[tuple[str, float]] = []
    for i, item in enumerate(np.atleast_1d(event)):
        raw_type = _first(getattr(item, "type", None))
        raw_latency = _first(getattr(item, "latency", None))
        if raw_type is None:
            raise MissingDataError(f"{path}: event {i} has no type")
        if raw_latency is None:
            raise MissingDataError(f"{path}: event {i} has no latency")
        if isinstance(raw_type, (int, float, np.integer, np.floating)):
            # EEGLAB writes numeric codes as doubles, so 251.0 is the code 251; a fractional value is not a code.
            value = float(raw_type)
            if not value.is_integer():
                raise MissingDataError(f"{path}: event {i} has a non-integer type {raw_type!r}")
            kind = str(int(value))
        else:
            kind = str(raw_type).strip()
        if not kind:
            raise MissingDataError(f"{path}: event {i} has an empty type")
        try:
            latency = float(raw_latency)
        except (TypeError, ValueError):
            raise MissingDataError(f"{path}: event {i} has an unparsable latency {raw_latency!r}") from None
        if not math.isfinite(latency):
            raise MissingDataError(f"{path}: event {i} has a non-finite latency {raw_latency!r}")
        out.append((kind, latency))
    return tuple(out)


def read_set_header(
    path: Path | str, *, require_events: bool = True, payload: bytes | None = None
) -> SetHeader:
    """nbchan, pnts, srate, trials, channel labels, events and the data reference of a .set file.

    The path is resolved to an absolute one, so a header read through a
    relative path still finds the .fdt beside its .set. payload, when given,
    is the file's bytes already read (and hashed) by the caller: they are
    parsed instead of the file, so the header describes exactly those bytes.
    """
    path = Path(path).resolve()
    if payload is None and not path.is_file():
        raise MissingDataError(f"{path}: file not found")
    source: Path | io.BytesIO = path if payload is None else io.BytesIO(payload)
    try:
        if matfile_version(source)[0] == 2:
            raise MissingDataError(
                f"{path}: MAT v7.3 (HDF5) .set files are not supported; save the dataset from EEGLAB as a "
                "MAT v5 or v7 file"
            )
        if isinstance(source, io.BytesIO):
            source.seek(0)
        contents = sio.loadmat(source, squeeze_me=True, struct_as_record=False)
    except MemoryError:
        raise
    except MissingDataError:
        raise
    except Exception as error:
        # OSError for a missing file, and for a file that is not a MAT file whatever the parser trips over
        # first: ValueError, MatReadError or (scipy 1.18, short files) IndexError.
        raise MissingDataError(f"{path}: cannot read the MAT file ({error})") from error

    eeg = contents.get("EEG")
    get: Callable[[str], object]
    if eeg is not None and hasattr(eeg, "_fieldnames"):
        def get(key: str) -> object:
            return getattr(eeg, key, None)
    elif "nbchan" in contents:
        def get(key: str) -> object:
            return contents.get(key)
    else:
        top = sorted(k for k in contents if not k.startswith("__"))
        detail = "EEG is present but is not a struct" if eeg is not None else "there is no EEG variable"
        raise MissingDataError(
            f"{path}: not an EEGLAB .set ({detail} and there is no top-level nbchan); top-level variables are {top}"
        )

    def need(key: str, cast: Callable[[Any], Any]) -> Any:
        value = _first(get(key))
        if value is None:
            raise MissingDataError(f"{path}: missing required field '{key}'")
        try:
            return cast(value)
        except (TypeError, ValueError):
            raise MissingDataError(f"{path}: field '{key}' is not numeric ({value!r})") from None

    def finite(key: str) -> float:
        value = float(need(key, float))
        if not math.isfinite(value):
            raise MissingDataError(f"{path}: field '{key}' must be finite, got {value}")
        return value

    def count(key: str) -> int:
        # int() would truncate 2.7 to 2 and raise OverflowError on inf, so a count is checked as a float first.
        value = finite(key)
        if not value.is_integer():
            raise MissingDataError(f"{path}: field '{key}' must be a whole number, got {value}")
        if value < 1:
            raise MissingDataError(f"{path}: field '{key}' must be at least 1, got {int(value)}")
        return int(value)

    nbchan = count("nbchan")
    pnts = count("pnts")
    srate = finite("srate")
    if not srate > 0:
        raise MissingDataError(f"{path}: field 'srate' must be positive, got {srate}")
    trials = 1 if _first(get("trials")) is None else count("trials")

    labels = _labels(get("chanlocs"), path)
    if len(labels) != nbchan:
        raise MissingDataError(f"{path}: chanlocs has {len(labels)} labels but nbchan={nbchan}")

    # EEGLAB names the .fdt in data; datfile carries the same name in files from older versions whose data field
    # was left empty. Embedded samples win: a file that carries its data may still name a datfile never shipped.
    raw_data = get("data")
    data_ref: np.ndarray | str | None = _text(raw_data)
    if data_ref is None:
        data_ref = _samples(raw_data)
    if data_ref is None:
        data_ref = _text(get("datfile"))
    if data_ref is None:
        data_ref = raw_data  # type: ignore[assignment]

    return SetHeader(
        path=path, nbchan=nbchan, pnts=pnts, srate=srate, labels=labels,
        events=_events(get("event"), path, require=require_events), data_ref=data_ref, trials=trials,
    )


def fdt_path(header: SetHeader) -> Path | None:
    """The .fdt beside the .set, or None when the samples are embedded; MissingDataError when it is absent.

    EEGLAB stores whatever path the recording machine used, so only the file
    name is trusted, then the .set stem. The name is taken as a Windows path
    on every platform, which splits on either separator and drops a drive
    (Q:secret.fdt is secret.fdt), so it is always looked up beside the .set;
    a name that is empty, . or .. names no file there.
    """
    if not isinstance(header.data_ref, str):
        return None
    name = PureWindowsPath(header.data_ref).name
    beside = [header.path.parent / name] if name not in ("", ".", "..") else []
    tried: list[str] = []
    for candidate in (*beside, header.path.with_suffix(".fdt")):
        if candidate.is_file():
            return candidate
        if str(candidate) not in tried:
            tried.append(str(candidate))
    raise MissingDataError(f"{header.path}: data file not found; tried {tried}")


def expected_fdt_bytes(header: SetHeader) -> int:
    """nbchan * pnts * trials float32 samples."""
    return header.nbchan * header.pnts * header.trials * 4


def fdt_size_problem(header: SetHeader) -> str | None:
    """Why the .fdt cannot hold the samples the header declares, or None (also for embedded samples)."""
    fdt = fdt_path(header)
    if fdt is None:
        return None
    expected = expected_fdt_bytes(header)
    try:
        got = fdt.stat().st_size
    except OSError as error:
        return f"{header.path}: cannot read {fdt}: {error}"
    if got != expected:
        return (
            f"{header.path}: {fdt} has {got} bytes, header implies {expected} ({header.nbchan} channels x "
            f"{header.pnts} samples x {header.trials} trials x 4 bytes)"
        )
    return None


def read_set_data(header: SetHeader, *, release: bool = False) -> np.ndarray:
    """(nbchan, pnts) float32, C-contiguous, in the file's own unit.

    release=True drops the embedded array scipy parsed from the header once the
    C-ordered copy exists, so the header is single-use afterwards; a
    .fdt-backed header only holds a file name and can be read again.
    """
    if header.trials > 1:
        raise MissingDataError(f"{header.path}: epoched data (trials={header.trials}) is not supported")
    if isinstance(header.data_ref, str):
        problem = fdt_size_problem(header)
        if problem is not None:
            raise MissingDataError(problem)
        fdt = fdt_path(header)
        try:
            raw = np.fromfile(fdt, dtype="<f4")
        except OSError as error:
            raise MissingDataError(f"{header.path}: cannot read {fdt}: {error}") from error
        return np.ascontiguousarray(raw.reshape(header.pnts, header.nbchan).T)
    if header.data_ref is None:
        if header.released:
            raise MissingDataError(f"{header.path}: data was released by an earlier read_set_data(release=True)")
        raise MissingDataError(f"{header.path}: no data field and no datfile, so there are no samples to read")
    samples = np.asarray(header.data_ref)
    if samples.ndim == 3:
        raise MissingDataError(f"{header.path}: epoched data (trials={samples.shape[2]}) is not supported")
    try:
        samples = samples.astype(np.float32, copy=False)
    except (TypeError, ValueError) as error:
        raise MissingDataError(f"{header.path}: data field is not numeric ({error})") from error
    if samples.ndim == 1:
        samples = samples.reshape(header.nbchan, -1)
    if samples.shape != (header.nbchan, header.pnts):
        raise MissingDataError(
            f"{header.path}: data shape {samples.shape}, header says ({header.nbchan}, {header.pnts})"
        )
    out = np.ascontiguousarray(samples)
    if release:
        header.data_ref = None
        header.released = True
    return out
