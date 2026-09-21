"""serve.yaml: what this service is, read once at startup and refused with the offending item named.

An administrator who runs the service for other people writes one file: which
mode the service is in, where the socket, the results, the queue, the cache and
the service log live, which dataset roots a spec may name, what the queue's
limits are, and who the administrators are. Local mode needs no file at all:
`ServeConfig.local(results_dir)` is exactly what the defaults below say, so the
two modes are the same object and no route has to ask which one it is holding.

Every refusal is an `EegBenchRefusal` whose message names the key, so the CLI
prints it as a "refused:" line and leaves with exit code 2, the way every other
refusal in eegbench does. The file is read with the spec loader, which refuses a
repeated key rather than silently keeping the last one: a configuration that
reads as one thing and runs as another is the failure this whole file exists to
prevent.

A relative path is resolved against the directory of the file it was written in,
so the same serve.yaml means the same thing whatever directory the service was
started from. Nothing here is secret, and nothing is reread: an administrator
who changes the file restarts the service.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from eegbench.errors import EegBenchRefusal
from eegbench.spec.yaml_io import load_yaml

LOCAL_MODE = "local"
SERVER_MODE = "server"
MODES: tuple[str, ...] = (LOCAL_MODE, SERVER_MODE)

# The queue's directory name, as `eegbench.serve.jobs.JOBS_DIRECTORY` has it. It is
# repeated here rather than imported so that reading a configuration never pulls in
# the queue, the runner and subprocess; a test pins the two to the same string.
QUEUE_DIRECTORY_NAME = "jobs"

# A limit of 0 means no limit: no cap on how many jobs run at once, on
# execution.n_jobs, or on how long a finished job directory is kept. An empty list
# means no restriction either: everyone may start now, and any device is allowed.
DEFAULT_SLOTS = 0
# Server mode shares one machine between people, so a file that names no slot limit
# gets the queue's own default of one run at a time rather than no limit at all: an
# administrator who wants every submission to start at once writes `slots: 0` and
# means it. `eegbench.serve.jobs.JobQueue` has the same default, and a test pins the
# two to the same number.
DEFAULT_SERVER_SLOTS = 1
DEFAULT_EXTRA_SLOTS = 1
DEFAULT_SWEEP_POINTS = 200  # `eegbench.serve.check.DEFAULT_LIMIT`, pinned by a test
DEFAULT_N_JOBS = 0
DEFAULT_JOB_DAYS = 0

CONFIG_KEYS: tuple[str, ...] = (
    "mode",
    "socket",
    "results_dir",
    "queue_dir",
    "cache_dir",
    "log_file",
    "data_roots",
    "limits",
    "admins",
)
LIMIT_KEYS: tuple[str, ...] = (
    "slots",
    "extra_slots",
    "start_now_accounts",
    "sweep_points",
    "n_jobs",
    "devices",
    "job_days",
)


@dataclass(frozen=True)
class ServeLimits:
    """What the queue and a submitted spec may ask for. The defaults are local mode's: no limits.

    `slots` is how many jobs run at once and `extra_slots` is what a start-now job
    may take beyond them; 0 slots means nothing ever waits, which is what a person
    on their own machine gets, while a server-mode file that names no slot limit is
    read as one run at a time. `start_now_accounts` and `devices` empty mean
    everyone and anything. `sweep_points` is the largest expansion a submission may
    carry and is at least 1, because a submission of no points is not a submission.
    """

    slots: int = DEFAULT_SLOTS
    extra_slots: int = DEFAULT_EXTRA_SLOTS
    start_now_accounts: tuple[str, ...] = ()
    sweep_points: int = DEFAULT_SWEEP_POINTS
    n_jobs: int = DEFAULT_N_JOBS
    devices: tuple[str, ...] = ()
    job_days: int = DEFAULT_JOB_DAYS


def _empty_roots() -> Mapping[str, Path]:
    return MappingProxyType({})


@dataclass(frozen=True)
class ServeConfig:
    """One service's configuration, read from serve.yaml or built for local mode.

    `source` is the file it was read from, or None for local mode, so a later
    message can say where a setting came from. `data_roots` is a read-only mapping
    from dataset id to the directory holding it: a spec names a dataset, never a
    path, and this is where that name is answered.
    """

    results_dir: Path
    queue_dir: Path
    mode: str = LOCAL_MODE
    socket: Path | None = None
    cache_dir: Path | None = None
    log_file: Path | None = None
    data_roots: Mapping[str, Path] = field(default_factory=_empty_roots)
    limits: ServeLimits = field(default_factory=ServeLimits)
    admins: tuple[str, ...] = ()
    source: Path | None = None

    @property
    def is_server(self) -> bool:
        """True when this service listens on a Unix socket and identifies its users by their account."""
        return self.mode == SERVER_MODE

    def is_admin(self, account: str) -> bool:
        """True when this account may cancel or start now any job, not only its own."""
        return account in self.admins

    def may_start_now(self, account: str) -> bool:
        """True when this account may ask for an extra slot; an empty list means everyone may."""
        return not self.limits.start_now_accounts or account in self.limits.start_now_accounts

    def allows_device(self, device: str) -> bool:
        """True when a submitted spec may name this execution.device; an empty list allows any."""
        return not self.limits.devices or device in self.limits.devices

    def allows_n_jobs(self, n_jobs: int) -> bool:
        """True when a submitted spec may ask for this execution.n_jobs; a cap of 0 allows any."""
        return self.limits.n_jobs == 0 or n_jobs <= self.limits.n_jobs

    @classmethod
    def local(cls, results_dir: str | Path) -> "ServeConfig":
        """Local mode: one person, their own account, their own machine, and no limits.

        The queue sits under the results directory, as phase 4 wrote it, and there
        is no socket, no cache directory, no service log named here and no
        administrator, because a person is not an administrator over themselves.
        """
        directory = Path(results_dir)
        return cls(
            results_dir=directory,
            queue_dir=directory / QUEUE_DIRECTORY_NAME,
            mode=LOCAL_MODE,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ServeConfig":
        """Read serve.yaml, or refuse it naming the key that is wrong."""
        source = Path(path)
        where = str(source)
        try:
            document = load_yaml(source)
        except EegBenchRefusal as error:
            raise EegBenchRefusal(f"{where} cannot be read as a serve configuration: {error}") from None
        base = source.resolve().parent
        if document is None:
            raise EegBenchRefusal(
                f"{where} is empty; a serve configuration is a mapping of {_listed(CONFIG_KEYS)}"
            )
        if not isinstance(document, Mapping):
            raise EegBenchRefusal(
                f"{where} is not a mapping, so no key can be read from it; a serve configuration is a "
                f"mapping of {_listed(CONFIG_KEYS)}"
            )
        _refuse_unknown(where, document, CONFIG_KEYS, "")

        mode = _mode(where, document.get("mode", LOCAL_MODE))
        results_dir = _directory(where, "results_dir", document.get("results_dir"), base, required=True)
        assert results_dir is not None  # required=True already refused a missing value
        given_queue = _directory(where, "queue_dir", document.get("queue_dir"), base, required=False)
        # Whoever builds the queue has to build it at this directory. Phase 4's
        # `JobQueue` puts its jobs under the results directory and takes no path of
        # its own, so until it does, a file that names a queue_dir elsewhere is a
        # setting that reads as one thing and runs as another.
        queue_dir = given_queue if given_queue is not None else results_dir / QUEUE_DIRECTORY_NAME
        cache_dir = _directory(where, "cache_dir", document.get("cache_dir"), base, required=False)
        log_file = _file(where, "log_file", document.get("log_file"), base)
        socket = _socket(where, mode, document.get("socket"), base)
        data_roots = _data_roots(where, document.get("data_roots"), base)
        limits = _limits(where, document.get("limits"), mode)
        admins = _names(where, "admins", document.get("admins"), "an account name")
        return cls(
            results_dir=results_dir,
            queue_dir=queue_dir,
            mode=mode,
            socket=socket,
            cache_dir=cache_dir,
            log_file=log_file,
            data_roots=data_roots,
            limits=limits,
            admins=admins,
            source=source,
        )


def _listed(keys: Sequence[str]) -> str:
    return ", ".join(sorted(keys))


def _refuse_unknown(where: str, mapping: Mapping[str, Any], known: Sequence[str], prefix: str) -> None:
    """Refuse the first unknown key, by name, so a misspelling is never a silently ignored setting."""
    section = prefix[:-1] if prefix else "the top level"
    for key in sorted(str(name) for name in mapping):
        if key not in known:
            raise EegBenchRefusal(
                f"{where}: {prefix}{key} is not a key of a serve configuration; the keys under "
                f"{section} are {_listed(known)}"
            )


def _mode(where: str, value: Any) -> str:
    if not isinstance(value, str) or value not in MODES:
        raise EegBenchRefusal(f"{where}: mode must be one of {_listed(MODES)}, got {value!r}")
    return value


def _text(where: str, name: str, value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise EegBenchRefusal(f"{where}: {name} must be {what} written as text, got {value!r}")
    text = value.strip()
    if not text:
        raise EegBenchRefusal(f"{where}: {name} must be {what} written as text, got an empty value")
    return text


def _resolved(where: str, name: str, value: Any, base: Path) -> Path:
    """A path from the file, resolved against the file's own directory when it is relative.

    `..` is folded away here rather than by `Path.resolve`, so that one directory
    written two ways is one path to everything that compares them, while a symbolic
    link the administrator put in the way still means what they wrote.
    """
    written = Path(_text(where, name, value, "a path"))
    joined = written if written.is_absolute() else base / written
    return Path(os.path.normpath(joined))


def _directory(where: str, name: str, value: Any, base: Path, *, required: bool) -> Path | None:
    if value is None:
        if required:
            raise EegBenchRefusal(
                f"{where}: {name} is missing; a serve configuration says where this service keeps its work"
            )
        return None
    directory = _resolved(where, name, value, base)
    if directory.exists() and not directory.is_dir():
        raise EegBenchRefusal(f"{where}: {name} {directory} is a file, so the service cannot use it as a directory")
    return directory


def _file(where: str, name: str, value: Any, base: Path) -> Path | None:
    if value is None:
        return None
    target = _resolved(where, name, value, base)
    if target.is_dir():
        raise EegBenchRefusal(f"{where}: {name} {target} is a directory, so the service cannot write to it")
    if target.parent.exists() and not target.parent.is_dir():
        raise EegBenchRefusal(f"{where}: {name} {target} cannot be written: {target.parent} is a file")
    return target


def _socket(where: str, mode: str, value: Any, base: Path) -> Path | None:
    """The Unix socket server mode listens on; its directory has to exist before the service starts."""
    if mode != SERVER_MODE:
        if value is not None:
            raise EegBenchRefusal(
                f"{where}: socket is set but mode is {mode}; only server mode listens on a socket, so "
                "this setting would do nothing"
            )
        return None
    if value is None:
        raise EegBenchRefusal(
            f"{where}: socket is missing; server mode has no other door, so it needs the path of the "
            "Unix socket it listens on"
        )
    target = _resolved(where, "socket", value, base)
    if not target.parent.is_dir():
        raise EegBenchRefusal(
            f"{where}: the directory of socket, {target.parent}, does not exist; create it, owned by the "
            "service account and open to its group, before starting the service"
        )
    if target.is_dir():
        raise EegBenchRefusal(f"{where}: socket {target} is a directory, not a socket file")
    return target


def _data_roots(where: str, value: Any, base: Path) -> Mapping[str, Path]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise EegBenchRefusal(
            f"{where}: data_roots must be a mapping from dataset id to the directory holding it, got {value!r}"
        )
    roots: dict[str, Path] = {}
    for key in sorted(str(name) for name in value):
        dataset = key.strip()
        if not dataset:
            raise EegBenchRefusal(f"{where}: data_roots has an empty dataset id; every root is named for its dataset")
        roots[dataset] = _resolved(where, f"data_roots.{dataset}", value[key], base)
    return MappingProxyType(roots)


def _whole(where: str, name: str, value: Any, *, minimum: int) -> int:
    """A whole number at or above its floor; true and false are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise EegBenchRefusal(f"{where}: {name} must be a whole number, got {value!r}")
    if value < minimum:
        raise EegBenchRefusal(f"{where}: {name} must be {minimum} or more, got {value!r}")
    return value


def _names(where: str, name: str, value: Any, what: str) -> tuple[str, ...]:
    """A list of names; a bare string is refused, because it would read as a list of its letters."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise EegBenchRefusal(f"{where}: {name} must be a list of {what}s, got {value!r}")
    return tuple(_text(where, f"{name}[{index}]", item, what) for index, item in enumerate(value))


def _limits(where: str, value: Any, mode: str) -> ServeLimits:
    """The limits of one file; a server that names no slot limit runs one job at a time.

    Local mode is one person on their own machine, so nothing waits there unless
    they say so. Server mode is several people on one machine, and a file that
    forgot `slots` is far more likely to be an omission than a request to start
    every submission at once, so it gets the queue's own default of one.
    """
    default_slots = DEFAULT_SERVER_SLOTS if mode == SERVER_MODE else DEFAULT_SLOTS
    if value is None:
        return ServeLimits(slots=default_slots)
    if not isinstance(value, Mapping):
        raise EegBenchRefusal(f"{where}: limits must be a mapping of {_listed(LIMIT_KEYS)}, got {value!r}")
    _refuse_unknown(where, value, LIMIT_KEYS, "limits.")
    return ServeLimits(
        slots=_whole(where, "limits.slots", value.get("slots", default_slots), minimum=0),
        extra_slots=_whole(where, "limits.extra_slots", value.get("extra_slots", DEFAULT_EXTRA_SLOTS), minimum=0),
        start_now_accounts=_names(where, "limits.start_now_accounts", value.get("start_now_accounts"), "an account name"),
        sweep_points=_whole(where, "limits.sweep_points", value.get("sweep_points", DEFAULT_SWEEP_POINTS), minimum=1),
        n_jobs=_whole(where, "limits.n_jobs", value.get("n_jobs", DEFAULT_N_JOBS), minimum=0),
        devices=_names(where, "limits.devices", value.get("devices"), "a device name"),
        job_days=_whole(where, "limits.job_days", value.get("job_days", DEFAULT_JOB_DAYS), minimum=0),
    )
