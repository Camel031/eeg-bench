"""One entry point: run, check, show, compare, verify, sweep, dashboard, serve.

Exit codes are part of the interface:

- 0: done. For compare, every record is in one comparability group, every
  record holds fold records, and there is no clash; for verify, every fold
  reproduced; for sweep, every point ran or was skipped, every record holds
  fold records and there is no clash. A sweep prints its comparability groups
  but does not fail on them, since a sweep over data or common ground makes
  several on purpose. For dashboard, the page was written and every .json file
  it was given loaded as a record; like a sweep, it does not fail on groups.
  For serve, the service ran until it was stopped with Ctrl+C.
- 1: compare found more than one comparability group, a record without folds,
  or a clash; verify did not reproduce; sweep found a record without folds or
  a clash; dashboard left out a file that does not load as a record (the page
  is written anyway and lists it).
- 2: refused. stderr starts with "refused:"; the message continues on further
  lines when there is more than one reason, and a line "log: <path>" names the
  run log when there is one.
- 3: the command line itself is malformed. That includes a --data-root that is
  not DATASET=PATH for a registered dataset, a --paired-n below 1, a
  --paired-seed outside 0 to 2**32 - 1, a --log-file that does not end in
  .log, so a record or a spec can never be appended to, a dashboard --out that
  does not end in .html or a --progress-file that does not end in .json, so a
  record or a spec can never be replaced, and a serve --port outside 0 to
  65535.
- 4: a defect in eegbench. The traceback is printed to stderr and written to
  the logs, so a program error is never dressed up as a refusal or as "not
  comparable".
- 130: interrupted. stderr starts with "interrupted", followed by the run log's
  path when there is one. Ctrl+C sends it, and so does Ctrl+Break on Windows,
  which is how a program that owns this process group asks a run to stop: both
  end the command as an interruption, with the run log renamed to .failed.log
  and no record written.
- 141: stdout was closed before the command finished writing (piping into
  head, for example; EPIPE, or EINVAL on a Windows pipe); nothing more is
  written to it.

Warnings raised while a command runs (scikit-learn's, for example) and the log
lines eegbench itself sends to the console (a planning warning, a cache that
could not be read) are held until the command ends and printed to stderr after
its own messages, so they never come before a "refused:", "interrupted" or
internal-error line. At most the last 100,000 console log lines are held, and
a note says how many earlier ones were dropped. The log files receive
eegbench's log lines as they happen, and the warnings once, counted, when the
run or the command ends.

`run` and `sweep` open a run log in the results directory before planning, so
a refusal or a failure during planning leaves a trace too; a refusal while
reading the spec or sweep file itself leaves none, because the results
directory can come from that file. The pending log is created exclusively, so
concurrent runs never share one. After planning, the record's fingerprint (data
manifest included) names the record, and the path is checked for writing
before the run starts. A record name counts as free only when its .json, .log
and .failed.log are all unused; without --out, a name another process takes
while this run computes moves the record to the next free name instead of
refusing it. The log takes the record's name when the run succeeds, or that
name ending in `.failed.log` when it is refused, fails or is interrupted. A
relative execution.results_dir is resolved against the directory of the spec
or sweep file named on the command line. `--log-file` adds a log for any
command.

`run` and `sweep` also take `--progress-file PATH`, a .json file another
program reads to follow the run: how many fold runs and points are done of how
many, and the fold, model seed and control seed under way. It is written once
at the start, once for each fold run and each point, and once at the end, each
time by writing a temporary file next to it and renaming it over the old one,
so a reader never sees half a file. The totals of a run are known once the
data is split, and are 0 until then. Writing it is never allowed to stop the
run: a write that fails is logged at debug level and the run goes on.

`serve` shows the records of one results directory to a browser and reads them
again on every page load. Without `--config` it is local mode: it listens on
127.0.0.1 only and prints a link that signs in one browser. With
`--config serve.yaml` an administrator says what the service is; a file that
names `mode: server` makes it listen on a Unix socket instead, where the
account of each connection is its user, so there is no link to print and no
browser to open. A configuration that cannot be read is refused at startup with
the offending key named, like any other refusal, and so is a setting that would
be read and then not acted on. Its log lines reach the console as they happen
instead of when it stops, and are also written to a log file: where `log_file`
says, and in local mode, where nobody else reads the results, eegbench-serve.log
in the results directory as before. Server mode shares every directory it knows
with the people it serves, so it is refused unless `log_file` says where its own
log goes.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import errno
import json
import logging
import os
import signal
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, Iterator, Mapping, NoReturn, Sequence

if TYPE_CHECKING:  # the configuration is read only by serve, which imports it when it runs
    from eegbench.serve.config import ServeConfig

from eegbench.errors import EegBenchRefusal, RecordError
from eegbench.logs import configure, get_logger, release
from eegbench.record import ResultRecord, free_record_path, safe_name
from eegbench.spec import load_spec_file
from eegbench.spec.schema import SEED_MAX

log = get_logger("cli")

DEFAULT_RESULTS_DIR = Path.home() / "eegbench-runs"
SERVE_LOG_NAME = "eegbench-serve.log"
REFUSED = 2
USAGE_ERROR = 3
INTERNAL_ERROR = 4
INTERRUPTED = 130
BROKEN_PIPE = 141
_NAME_ATTEMPTS = 10_000
_PROGRESS_REPLACE_ATTEMPTS = 6
_PROGRESS_REPLACE_PAUSE = 0.05


class _Parser(argparse.ArgumentParser):
    """argparse with a usage-error exit code that cannot be mistaken for a refusal."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(USAGE_ERROR, f"{self.prog}: error: {message}\n")


class _WithoutProgress(logging.Filter):
    """Keep the runner's progress messages off the console when they are printed anyway."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "eegbench.runner" and record.levelno == logging.INFO)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    level = logging.WARNING if getattr(args, "quiet", False) else getattr(logging, args.log_level)
    try:
        handlers = configure(level=level, log_file=args.log_file)
    except OSError as error:
        print(f"refused: the log file {args.log_file} cannot be written: {error}", file=sys.stderr)
        return REFUSED
    console = handlers[0]
    deferred = _defer(console)
    handlers = [deferred, *handlers[1:]]
    args.console = deferred
    with _interruptible(), warnings.catch_warnings(record=True) as caught:
        args.caught = caught
        try:
            code = args.handler(args)
            sys.stdout.flush()
            return code
        except EegBenchRefusal as error:
            print(f"refused: {error}", file=sys.stderr)
            if getattr(error, "log_path", None) is not None:
                print(f"log: {_log_line(error)}", file=sys.stderr)
            _to_log_files(handlers, logging.INFO, f"refused: {error}")
            return REFUSED
        except KeyboardInterrupt as error:
            print("interrupted", file=sys.stderr)
            if getattr(error, "log_path", None) is not None:
                print(f"log: {_log_line(error)}", file=sys.stderr)
            _to_log_files(handlers, logging.WARNING, "interrupted by KeyboardInterrupt")
            return INTERRUPTED
        except Exception as error:
            if _closed_pipe(error):
                _to_log_files(handlers, logging.WARNING, "stdout was closed before the command finished writing")
                _silence_stdout()
                return BROKEN_PIPE
            _to_log_files(handlers, logging.ERROR, "eegbench failed with an internal error", sys.exc_info())
            where = f"; log: {_log_line(error)}" if getattr(error, "log_path", None) is not None else ""
            print(f"eegbench failed with an internal error{where}; the traceback follows", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return INTERNAL_ERROR
        finally:
            _report_warnings(caught, handlers)
            deferred.flush()
            release(handlers)
            console.close()


class _DeferredConsole(logging.Handler):
    """Hold console log records until the command has printed its own messages, keeping the latest `limit`."""

    def __init__(self, target: logging.Handler, limit: int = 100_000) -> None:
        super().__init__(level=target.level)
        self.target = target
        self.held: collections.deque[logging.LogRecord] = collections.deque(maxlen=limit)
        self.dropped = 0

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.held) == self.held.maxlen:
            self.dropped += 1
        self.held.append(record)

    def flush(self) -> None:
        if self.dropped:
            print(f"note: {self.dropped} earlier console log line(s) were not kept; the log files have them", file=sys.stderr)
            self.dropped = 0
        while self.held:
            self.target.handle(self.held.popleft())
        self.target.flush()


def _defer(console: logging.Handler) -> _DeferredConsole:
    """Hold the console's log lines until the command has printed its own messages."""
    root = logging.getLogger("eegbench")
    deferred = _DeferredConsole(console)
    root.removeHandler(console)
    root.addHandler(deferred)
    return deferred


@contextlib.contextmanager
def _live_console(held: _DeferredConsole) -> Iterator[None]:
    """Let console log lines out as they happen, for a command that runs until it is stopped."""
    root = logging.getLogger("eegbench")
    held.flush()
    root.removeHandler(held)
    root.addHandler(held.target)
    try:
        yield
    finally:
        root.removeHandler(held.target)
        root.addHandler(held)


def _raise_interrupt(number: int, frame: FrameType | None) -> NoReturn:
    """Turn a stop signal into the interruption every command already handles."""
    raise KeyboardInterrupt(f"signal {number}")


@contextlib.contextmanager
def _interruptible() -> Iterator[None]:
    """Treat a job runner's stop signal like Ctrl+C: SIGINT everywhere, and Ctrl+Break on Windows as well.

    A process in its own process group is stopped on Windows with CTRL_BREAK_EVENT, which the C runtime hands
    over as SIGBREAK; with no handler for it the process ends where it stands, leaving a half-written run
    behind. Handlers can only be installed from the main thread, so a caller on another thread keeps whatever
    the process already had.
    """
    installed: list[tuple[Any, Any]] = []
    for name in ("SIGINT", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            installed.append((number, signal.signal(number, _raise_interrupt)))
        except (OSError, ValueError) as error:
            log.debug("the %s handler was not installed: %s", name, error)
    try:
        yield
    finally:
        for number, previous in installed:
            try:
                signal.signal(number, previous)
            except (OSError, ValueError):
                pass


class _ProgressFile:
    """What a run has done so far, as JSON another program reads, replaced atomically on every update.

    It is never in the way of the run: every write that fails is logged at debug level and dropped, and the
    hook the runner calls swallows whatever goes wrong inside it.
    """

    def __init__(self, path: Path, *, points_total: int) -> None:
        self.path = path
        self.points_total = points_total
        self.state: dict[str, Any] = {
            "points_done": 0,
            "points_total": points_total,
            "fold_runs_done": 0,
            "fold_runs_total": 0,
            "point": f"1 of {points_total}",
            "fold": None,
            "model_seed": None,
            "control_seed": None,
            "updated_utc": None,
        }
        self._fold_runs_before = 0
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            log.debug("the progress file's directory %s was not created: %s", path.parent, error)
        self.write()

    def point(self, index: int) -> None:
        """A point starts: the only one of a run, or the index-th of a sweep."""
        self.state.update(point=f"{index} of {self.points_total}", fold=None, model_seed=None, control_seed=None)
        self.write()

    def point_done(self, index: int) -> None:
        """A point ended, whether it ran or was skipped; its fold runs stay in the totals."""
        self._fold_runs_before = int(self.state["fold_runs_total"])
        self.state["points_done"] = index
        self.write()

    def finish(self) -> None:
        self.state["points_done"] = self.points_total
        self.write()

    def event(self, fields: Mapping[str, Any]) -> None:
        """The runner's hook: the totals once the split is known, then each fold run as it starts and ends."""
        try:
            kind = fields.get("event")
            if kind == "totals":
                self.state["fold_runs_total"] = self._fold_runs_before + int(fields["fold_runs_total"])
            elif kind == "fold_start":
                seed = fields.get("control_seed")
                self.state.update(
                    fold=str(fields.get("fold")),
                    model_seed=int(fields["model_seed"]),
                    control_seed=None if seed is None else int(seed),
                )
            elif kind == "fold_done":
                self.state["fold_runs_done"] = int(self.state["fold_runs_done"]) + 1
            else:
                return
        except Exception as error:  # the run is worth more than its progress file
            log.debug("the progress event %r was not recorded: %s", dict(fields), error)
            return
        self.write()

    def write(self) -> None:
        """Replace the file through a temporary one next to it, so a reader never sees half of it."""
        temporary = self.path.with_name(f"{self.path.name}.tmp{os.getpid()}")
        try:
            self.state["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(self.state, handle)
            self._replace(temporary)
        except Exception as error:  # the run is worth more than its progress file
            log.debug("the progress file %s was not written: %s", self.path, error)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _replace(self, temporary: Path) -> None:
        """Rename the temporary file over the old one, waiting out a reader that still holds it."""
        for attempt in range(_PROGRESS_REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, self.path)
            except PermissionError:
                # Windows refuses the rename while another process has the old file open; it lets go in a moment.
                if attempt == _PROGRESS_REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_PROGRESS_REPLACE_PAUSE)
                continue
            return


def _progress_file(args: argparse.Namespace, points_total: int) -> _ProgressFile | None:
    path = getattr(args, "progress_file", None)
    return None if path is None else _ProgressFile(path, points_total=points_total)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if not 0 <= value <= SEED_MAX:
        raise argparse.ArgumentTypeError(f"must be from 0 to {SEED_MAX}, got {value}")
    return value


def _port(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"must be from 0 to 65535, got {value}")
    return value


def _log_file(text: str) -> Path:
    path = Path(text)
    if path.suffix.lower() != ".log":
        raise argparse.ArgumentTypeError(
            f"a log file must end in .log, so that a record or a spec is never appended to; got {text!r}"
        )
    return path


def _html_file(text: str) -> Path:
    path = Path(text)
    if path.suffix.lower() != ".html":
        raise argparse.ArgumentTypeError(
            f"a dashboard must end in .html, so that a record or a spec is never replaced; got {text!r}"
        )
    return path


def _json_file(text: str) -> Path:
    path = Path(text)
    if path.suffix.lower() != ".json":
        raise argparse.ArgumentTypeError(
            f"a progress file must end in .json, so that a record or a spec is never replaced; got {text!r}"
        )
    return path


def _data_root(text: str) -> tuple[str, str]:
    from eegbench.registry import REGISTRY

    dataset, separator, path = text.partition("=")
    if not separator or not dataset or not path:
        raise argparse.ArgumentTypeError(f"expected DATASET=PATH, got {text!r}")
    known = REGISTRY.available("dataset")
    if dataset not in known:
        raise argparse.ArgumentTypeError(f"no dataset is registered as {dataset!r}; registered: {', '.join(known)}")
    return dataset, path


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="eegbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-level", default="WARNING", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--log-file", type=_log_file, default=None, help="also write this command's log to a .log file")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run one spec and save its record")
    run_parser.add_argument("spec", type=Path)
    run_parser.add_argument("--out", type=Path, default=None, help="exact record path")
    run_parser.add_argument("--results-dir", type=Path, default=None)
    run_parser.add_argument("--data-root", type=_data_root, action="append", default=[], metavar="DATASET=PATH")
    run_parser.add_argument(
        "--progress-file", type=_json_file, default=None, help="write this run's progress to a .json file as it goes"
    )
    run_parser.add_argument("--quiet", action="store_true")
    run_parser.set_defaults(handler=_run)

    check_parser = sub.add_parser("check", help="negotiate a spec against the data without running it")
    check_parser.add_argument("spec", type=Path)
    check_parser.add_argument("--data-root", type=_data_root, action="append", default=[], metavar="DATASET=PATH")
    check_parser.set_defaults(handler=_check)

    show_parser = sub.add_parser("show", help="resolve a spec and print its tiers")
    show_parser.add_argument("spec", type=Path)
    show_parser.set_defaults(handler=_show)

    compare_parser = sub.add_parser("compare", help="compare saved records")
    compare_parser.add_argument("records", type=Path, nargs="+")
    compare_parser.add_argument(
        "--paired-n", type=_positive_int, default=2000, help="subject resamples for each paired interval (default 2000)"
    )
    compare_parser.add_argument("--paired-seed", type=_seed, default=0, help="seed of those resamples (default 0)")
    compare_parser.set_defaults(handler=_compare)

    verify_parser = sub.add_parser("verify", help="rerun a record and check every fold reproduces")
    verify_parser.add_argument("record", type=Path)
    verify_parser.add_argument("--data-root", type=_data_root, action="append", default=[], metavar="DATASET=PATH")
    verify_parser.set_defaults(handler=_verify)

    sweep_parser = sub.add_parser("sweep", help="run every combination of a sweep file")
    sweep_parser.add_argument("sweep", type=Path)
    sweep_parser.add_argument("--results-dir", type=Path, default=None)
    sweep_parser.add_argument("--data-root", type=_data_root, action="append", default=[], metavar="DATASET=PATH")
    sweep_parser.add_argument(
        "--progress-file", type=_json_file, default=None, help="write this sweep's progress to a .json file as it goes"
    )
    sweep_parser.set_defaults(handler=_sweep)

    dashboard_parser = sub.add_parser("dashboard", help="write one HTML page over saved records")
    dashboard_parser.add_argument("records", type=Path, nargs="*", help="record files or directories of records")
    dashboard_parser.add_argument(
        "--out", type=_html_file, default=None, help="page path; default dashboard.html in the first directory given"
    )
    dashboard_parser.add_argument("--results-dir", type=Path, default=None, help="read this directory when no record is given")
    dashboard_parser.add_argument(
        "--paired-n", type=_positive_int, default=2000, help="subject resamples for each paired interval (default 2000)"
    )
    dashboard_parser.add_argument("--paired-seed", type=_seed, default=0, help="seed of those resamples (default 0)")
    dashboard_parser.set_defaults(handler=_dashboard)

    serve_parser = sub.add_parser("serve", help="show saved records to a browser on this machine")
    serve_parser.add_argument(
        "--results-dir", type=Path, default=None, help="records to show; default EEGBENCH_RESULTS_DIR, else ~/eegbench-runs"
    )
    serve_parser.add_argument(
        "--config", type=Path, default=None, help="serve.yaml: the mode, the socket, the directories and the limits"
    )
    serve_parser.add_argument("--port", type=_port, default=0, help="port on 127.0.0.1; default a free one")
    serve_parser.add_argument("--open", action="store_true", help="open the link in the default browser")
    serve_parser.add_argument(
        "--paired-n", type=_positive_int, default=2000, help="subject resamples for each paired interval (default 2000)"
    )
    serve_parser.add_argument("--paired-seed", type=_seed, default=0, help="seed of those resamples (default 0)")
    serve_parser.set_defaults(handler=_serve)
    return parser


class _RunLog:
    """A log that exists from before planning until the run ends, and then takes the record's name."""

    def __init__(self, directory: Path, stem: str, caught: list[warnings.WarningMessage] | None = None) -> None:
        self.directory = directory
        self.stem = stem
        self.target: Path | None = None
        self.discarded = False
        self.rename_problem: str | None = None
        self.caught = caught if caught is not None else []
        self.first_warning = len(self.caught)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise EegBenchRefusal(f"the results directory {directory} cannot be created: {error}") from None
        self.path = _create_exclusively(directory, f"{stem}.pending", ".log")
        try:
            self.handlers = configure(level=logging.CRITICAL + 1, log_file=self.path)
        except OSError as error:
            self.path.unlink(missing_ok=True)
            raise EegBenchRefusal(f"the run log {self.path} cannot be written: {error}") from None

    def __enter__(self) -> "_RunLog":
        return self

    def discard(self) -> None:
        release(self.handlers)
        self.path.unlink(missing_ok=True)
        self.discarded = True

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> bool:
        if self.discarded:
            return False
        if error is not None:
            if isinstance(error, EegBenchRefusal):
                _to_log_files(self.handlers, logging.INFO, f"refused: {error}")
            elif _closed_pipe(error):
                _to_log_files(self.handlers, logging.WARNING, "stdout was closed before the command finished writing")
            elif isinstance(error, Exception):
                _to_log_files(self.handlers, logging.ERROR, "eegbench failed with an internal error", (kind, error, trace))
            else:
                _to_log_files(self.handlers, logging.WARNING, f"interrupted by {type(error).__name__}")
        for item in self.caught[self.first_warning:]:
            _to_log_files(self.handlers, logging.WARNING, _warning_text(item))
        release(self.handlers)
        final = self._rename(".log" if error is None else ".failed.log")
        if error is not None:
            try:
                setattr(error, "log_path", final)
                setattr(error, "log_note", self.rename_problem)
            except AttributeError:
                pass
        return False

    def _rename(self, suffix: str) -> Path:
        """Move the pending log to the record's name, else to the spec's name, else leave it pending."""
        places = [(self.target.parent, self.target.stem)] if self.target is not None else []
        places.append((self.directory, self.stem))
        problem: str | None = None
        for parent, stem in places:
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                problem = str(error)
                continue
            for attempt in range(1, _NAME_ATTEMPTS + 1):
                candidate = parent / (f"{stem}{suffix}" if attempt == 1 else f"{stem}_{attempt}{suffix}")
                try:
                    _move_exclusively(self.path, candidate)
                    return candidate
                except FileExistsError:
                    continue
                except OSError as error:
                    problem = str(error)
                    break
        self.rename_problem = problem or "no free name"
        if suffix == ".log":
            log.warning("the run log stays at %s: %s", self.path, self.rename_problem)
        return self.path


def _create_exclusively(directory: Path, stem: str, suffix: str) -> Path:
    """Create an empty file under the first free name, atomically, so two processes never get the same one."""
    for attempt in range(1, _NAME_ATTEMPTS + 1):
        candidate = directory / (f"{stem}{suffix}" if attempt == 1 else f"{stem}_{attempt}{suffix}")
        try:
            with open(candidate, "x", encoding="utf-8"):
                return candidate
        except FileExistsError:
            continue
        except OSError as error:
            raise EegBenchRefusal(f"the run log cannot be created in {directory}: {error}") from None
    raise EegBenchRefusal(f"the run log cannot be created in {directory}: no free name after {_NAME_ATTEMPTS} tries")


def _move_exclusively(source: Path, target: Path) -> None:
    """Move a file to a name that must still be free; FileExistsError when another file holds it."""
    try:
        os.link(source, target)
    except FileExistsError:
        raise
    except OSError:
        if target.exists():
            raise FileExistsError(str(target)) from None
        os.replace(source, target)
        return
    source.unlink()


def _log_line(error: BaseException) -> str:
    """The log path a failed command left, and why it kept its pending name when it could not be renamed."""
    note = getattr(error, "log_note", None)
    path = getattr(error, "log_path", None)
    return f"{path} (kept under its pending name: {note})" if note else f"{path}"


def _closed_pipe(error: BaseException) -> bool:
    """Whether an error means stdout's reader went away: EPIPE on POSIX, EINVAL on a Windows pipe."""
    if isinstance(error, BrokenPipeError):
        return True
    return isinstance(error, OSError) and error.errno in (errno.EPIPE, errno.EINVAL) and _stdout_is_closed()


def _stdout_is_closed() -> bool:
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        return True
    return False


def _silence_stdout() -> None:
    """Point stdout at the null device, so the interpreter's last flush does not fail on the closed pipe."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        pass


def _warning_text(item: warnings.WarningMessage) -> str:
    return f"{item.category.__name__}: {item.message} ({item.filename}:{item.lineno})"


def _report_warnings(caught: list[warnings.WarningMessage], handlers: list[logging.Handler]) -> None:
    """Warnings raised during the command, once each with a count, after the command's own messages."""
    counts: dict[str, int] = {}
    for item in caught:
        text = _warning_text(item)
        counts[text] = counts.get(text, 0) + 1
    for text, count in counts.items():
        shown = f"{text} (x{count})" if count > 1 else text
        print(f"warning: {shown}", file=sys.stderr)
        _to_log_files(handlers, logging.WARNING, shown)


def _results_dir(explicit: Path | None, spec_setting: str | None, given: Path) -> Path:
    """--results-dir, then execution.results_dir (relative to the given file), then EEGBENCH_RESULTS_DIR, then ~/eegbench-runs."""
    if explicit is not None:
        return explicit
    if spec_setting:
        setting = Path(spec_setting)
        return setting if setting.is_absolute() else given.resolve().parent / setting
    env = os.environ.get("EEGBENCH_RESULTS_DIR")
    return Path(env) if env else DEFAULT_RESULTS_DIR


def _check_writable(path: Path) -> None:
    """Refuse a record path that cannot be written, before the run spends its time."""
    if path.parent.exists() and not path.parent.is_dir():
        raise EegBenchRefusal(f"{path.parent} is a file, so the record {path.name} cannot be written there")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EegBenchRefusal(f"the record {path} cannot be written: {error}") from None
    probe = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        with open(probe, "x", encoding="utf-8"):
            pass
    except FileExistsError:
        return
    except OSError as error:
        raise EegBenchRefusal(f"the record {path} cannot be written: {error}") from None
    probe.unlink(missing_ok=True)


def _record_path(explicit: Path | None, directory: Path, name: str, p: Any) -> Path:
    if explicit is not None:
        if explicit.exists():
            raise EegBenchRefusal(f"{explicit} already exists; a result record is never overwritten")
        taken = [path.name for path in (explicit.with_suffix(".log"), explicit.with_suffix(".failed.log")) if path.exists()]
        if taken:
            raise EegBenchRefusal(
                f"{explicit.name} would share its log name with {', '.join(taken)}; choose another --out"
            )
        _check_writable(explicit)
        return explicit
    out = free_record_path(directory, name, p.fingerprint.experiment, p.fingerprint.run)
    _check_writable(out)
    return out


def _save(result: ResultRecord, out: Path, explicit: bool, directory: Path, name: str, p: Any) -> Path:
    """Save under the planned name; without --out, a name taken in the meantime moves to the next free one."""
    for _ in range(_NAME_ATTEMPTS):
        if not explicit and any(out.with_suffix(suffix).exists() for suffix in (".log", ".failed.log")):
            out = free_record_path(directory, name, p.fingerprint.experiment, p.fingerprint.run)
        try:
            result.save(out)
            return out
        except RecordError:
            if explicit or not out.exists():
                raise
            taken = out
            out = free_record_path(directory, name, p.fingerprint.experiment, p.fingerprint.run)
            log.info("%s was taken while this run computed; saving as %s", taken.name, out.name)
    raise RecordError(f"no free record name in {directory} after {_NAME_ATTEMPTS} tries")


def _run(args: argparse.Namespace) -> int:
    from eegbench.runner import execute, plan

    spec = load_spec_file(args.spec)
    directory = _results_dir(args.results_dir, spec.section("execution")["results_dir"], args.spec)
    if not args.quiet:
        args.console.addFilter(_WithoutProgress())
    progress = _progress_file(args, 1)
    with _RunLog(directory, f"{safe_name(spec.name)}_{spec.fingerprint.experiment}", args.caught) as run_log:
        p = plan(spec, data_roots=dict(args.data_root))
        existing = _usable_records(_existing_records(directory, p), p, say=None) if args.out is None else []
        out = _record_path(args.out, directory, spec.name, p)
        run_log.target = out
        if existing:
            print(
                f"note: {len(existing)} record(s) of the same run on the same data already exist "
                f"({existing[0].name}); this one is saved as {out.name}"
            )
        log.info("record %s: experiment %s, run %s", out.name, p.fingerprint.experiment, p.fingerprint.run)
        result = execute(
            p,
            on_progress=None if args.quiet else _print_progress,
            on_event=None if progress is None else progress.event,
        )
        out = _save(result, out, args.out is not None, directory, spec.name, p)
        run_log.target = out
    if progress is not None:
        progress.finish()
    _print_result(spec.name, result, out)
    return 0


def _print_progress(message: str) -> None:
    print(f"... {message}", flush=True)


def _existing_records(directory: Path, p: Any) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"*_{p.fingerprint.experiment}_{p.fingerprint.run}*.json"))


def _to_log_files(handlers: list[logging.Handler], level: int, message: str, exc_info: Any = None) -> None:
    """Write one entry to the file handlers only; the console gets its own message."""
    entry = log.makeRecord(log.name, level, __file__, 0, message, (), exc_info)
    for handler in handlers:
        if isinstance(handler, logging.FileHandler):
            handler.handle(entry)


def _print_result(name: str, result: ResultRecord, out: Path) -> None:
    summary = result.summary
    value = summary.get("value")
    shown = "undefined" if value is None else f"{value:.4f}"
    print()
    print(f"run          {name}")
    print(f"experiment   {result.fingerprint['experiment']}   run {result.fingerprint['run']}")
    print(f"{summary['metric']:<12} {shown}")
    if "seed_spread" in summary:
        spread = summary["seed_spread"]
        print(f"seed spread  {spread['min']:.4f} to {spread['max']:.4f} (sd {spread['std']:.4f})")
    if "control_seed_spread" in summary:
        spread = summary["control_seed_spread"]
        print(f"control seed {spread['min']:.4f} to {spread['max']:.4f} (sd {spread['std']:.4f})")
    bootstrap = result.statistics.get("subject_bootstrap")
    if bootstrap:
        low, high = bootstrap["interval"]
        print(f"interval     [{low:.4f}, {high:.4f}] ({bootstrap['confidence']:.0%}, subject bootstrap, lower bound)")
    null = result.statistics.get("label_permutation_null")
    if null:
        print(f"null         p = {null['p_value']:.4f} (floor {null['p_floor']:.4f}, unit {null['unit']})")
    decision = result.statistics.get("decision")
    if decision:
        print(f"decision     {decision['branch']}")
    for cid, block in result.controls.items():
        print(f"control      {_control_line(cid, block)}")
    print(f"causal       {result.derived['causal']}   fold_safe {result.derived['fold_safe']}")
    print(f"coverage     {result.derived['coverage_fraction']:.3f}")
    for warning in result.warnings:
        print(f"warning      {warning}")
    print(f"saved        {out}")


def _control_line(cid: str, block: Mapping[str, Any]) -> str:
    """One line per enabled control arm or diagnostic: what it measured, next to what it is compared with."""
    point = block.get("application_point")
    if point == "diagnostic":
        per_seed = [entry for entry in (block.get("per_control_seed") or {}).values() if isinstance(entry, Mapping)]
        accuracies = [entry["accuracy"] for entry in per_seed if isinstance(entry.get("accuracy"), (int, float))]
        line = f"{cid} (diagnostic) over {len(per_seed)} control seed(s)"
        if accuracies:
            line += f": accuracy {sum(accuracies) / len(accuracies):.4f}"
        if isinstance(block.get("chance"), (int, float)):
            line += f", chance {block['chance']:.4f}"
        return line
    summary = block.get("summary") or {}
    draws = list(block.get("draws") or [])
    undefined = list(block.get("undefined_draws") or [])
    value = summary.get("value")
    shown = "undefined" if value is None else f"{value:.4f}"
    line = (
        f"{cid} ({point}): {summary.get('metric', 'value')} {shown} over {len(draws) - len(undefined)} draw(s)"
        f"{f', {len(undefined)} undefined' if undefined else ''}"
    )
    paired = block.get("paired") or {}
    if isinstance(paired.get("mean"), (int, float)):
        line += f", primary minus arm {paired['mean']:.4f}"
        interval = paired.get("interval")
        if isinstance(interval, list) and len(interval) == 2 and all(isinstance(v, (int, float)) for v in interval):
            line += f" [{interval[0]:.4f}, {interval[1]:.4f}]"
    null = block.get("refit_null") or {}
    if isinstance(null.get("p_value"), (int, float)) and isinstance(null.get("p_floor"), (int, float)):
        line += f", refit P {null['p_value']:.4f} (floor {null['p_floor']:.4f})"
    return line


def _check(args: argparse.Namespace) -> int:
    from eegbench.runner import plan

    spec = load_spec_file(args.spec)
    p = plan(spec, data_roots=dict(args.data_root))
    print(f"ok: {p.capabilities.describe()}")
    print(f"protocol {p.protocol.id}, task {p.task.id}, estimator {p.estimator.id}")
    arm_draws = f", control arm draws {list(p.arm_seeds)}" if p.arm_seeds else ""
    print(f"model seeds {list(p.model_seeds)}, control seeds {list(p.control_seeds)}{arm_draws}")
    manifest = p.fingerprint.fields["data.manifest"]
    print(
        f"record keys: experiment {p.fingerprint.experiment}, run {p.fingerprint.run}, "
        f"data manifest {manifest}"
    )
    # Quoted, because YAML reads a digest made only of digits as a number.
    print("to refuse any other data, paste under execution:")
    print(f'  expected_data_manifest: "{manifest}"')
    for warning in p.warnings:
        print(f"warning: {warning}")
    return 0


def _show(args: argparse.Namespace) -> int:
    spec = load_spec_file(args.spec)
    print(f"experiment {spec.fingerprint.experiment}   run {spec.fingerprint.run}   (spec only, before the data manifest)")
    print(f"causal {spec.is_causal}   fold_safe {spec.is_fold_safe}")
    for tier, title in ((1, "common ground"), (2, "axis under test"), (3, "reproducibility")):
        print()
        print(f"tier {tier} ({title}) {spec.fingerprint.as_dict()[f'tier{tier}']}")
        for path, value in spec.fingerprint.tier_fields(tier).items():
            print(f"  {path} = {value!r}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from eegbench.compare_records import compare_records

    records = [ResultRecord.load(path) for path in args.records]
    report = compare_records(
        records, names=[path.name for path in args.records], paired_n=args.paired_n, paired_seed=args.paired_seed
    )
    print(report.explain())
    return 0 if report.all_comparable and not report.clashes and not report.empty else 1


def _dashboard(args: argparse.Namespace) -> int:
    from eegbench.dashboard import build_payload, check_page_path, collect_records, write_dashboard

    given = list(args.records) or [_results_dir(args.results_dir, None, Path.cwd())]
    first = given[0]
    out = args.out or (first if first.is_dir() else first.parent) / "dashboard.html"
    check_page_path(out)
    loaded, unreadable = collect_records(given)
    for path, reason in unreadable:
        print(f"note   {path.name} cannot be read ({reason}); the page leaves it out")
    if not loaded:
        raise RecordError(f"no readable record in {', '.join(str(path) for path in given)}")
    payload = build_payload(
        loaded, sources=[str(path) for path in given], unreadable=unreadable,
        paired_n=args.paired_n, paired_seed=args.paired_seed,
    )
    write_dashboard(payload, out)
    print(f"{len(payload['records'])} record(s) in {len(payload['groups'])} comparability group(s)")
    print(f"saved  {out}")
    return 1 if unreadable else 0


def _serve_log_path(config: "ServeConfig") -> Path:
    """Where this service writes its own log: what the configuration says, else the results directory.

    One rule, not two that meet: the log goes where `log_file` says, and where
    nothing says, it goes with the records. That is only honest in local mode,
    where the records are the one person's own. The service log belongs to the
    service rather than to the records, and on a server the results directory
    and the queue directory are both readable by the group this service serves,
    so neither of them is a place to put it and a server mode that named no
    `log_file` is refused; `_unwired` refuses it at startup, before anything is
    built, and this refuses it again for whoever asks here first.
    """
    if config.log_file is not None:
        return Path(config.log_file)
    if config.is_server:
        raise EegBenchRefusal(_no_log_file(config))
    return config.results_dir / SERVE_LOG_NAME


def _no_log_file(config: "ServeConfig") -> str:
    """Why a server-mode configuration has to say where its own log goes."""
    where = config.source if config.source is not None else "this configuration"
    return (
        f"{where}: log_file is missing; in server mode the results directory and the queue directory are both "
        "readable by the group this service serves, so it will not leave its own log in either of them: "
        "say log_file"
    )


def _unwired(config: "ServeConfig") -> str | None:
    """Why this configuration would be read and then not acted on, or None when every setting reaches something.

    A setting that is validated and then ignored tells an administrator their
    file took effect when it did not, so `eegbench serve` refuses it rather than
    starting. `data_roots` and `cache_dir` are the two the design names that
    nothing carries into a run yet: a submitted spec may not set
    `execution.data_roots` or `execution.cache_dir` itself, and the job command
    passes neither, so a spec that names a dataset would still not find it.
    """
    where = config.source if config.source is not None else "this configuration"
    if config.is_server and config.log_file is None:
        return _no_log_file(config)
    if config.data_roots:
        return (
            f"{where}: data_roots is set, but nothing carries it into a run yet, and a submitted spec may not "
            "name a dataset root itself, so a spec that names a dataset would still not find it; leave "
            "data_roots out until the queue passes it on"
        )
    if config.cache_dir is not None:
        return (
            f"{where}: cache_dir is set, but nothing carries it into a run yet, so every run would still use "
            "its own default cache; leave cache_dir out until the queue passes it on"
        )
    return None


def _make_results_dir(name: str, directory: Path) -> None:
    """One of the directories the service writes into, made before the log is opened.

    The service log is opened first of everything the service itself does, so
    that the sweep its own startup runs reaches it; the directories it will
    write records and jobs into are made before even that, so a path that
    cannot hold a directory is refused by the name of that directory rather
    than by the name of a log inside it.
    """
    if directory.exists() and not directory.is_dir():
        raise EegBenchRefusal(f"{directory} is a file, so it cannot be the {name} directory")
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EegBenchRefusal(f"the {name} directory {directory} cannot be created: {error}") from None


def _open_serve_log(path: Path) -> list[logging.Handler]:
    """Open the service log, refusing with its path when it cannot be written."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return configure(level=logging.CRITICAL + 1, log_file=path)
    except OSError as error:
        raise EegBenchRefusal(f"the service log {path} cannot be written: {error}") from None


def _serve(args: argparse.Namespace) -> int:
    from eegbench.serve.config import ServeConfig

    config = ServeConfig.load(args.config) if args.config is not None else None
    if config is not None and args.results_dir is not None:
        raise EegBenchRefusal(
            f"{args.config} already says results_dir, so --results-dir cannot be given with --config"
        )
    if config is not None and (unwired := _unwired(config)) is not None:
        raise EegBenchRefusal(unwired)
    if config is not None and config.is_server:
        return _serve_on_socket(args, config)
    return _serve_on_port(args, config)


def _serve_on_port(args: argparse.Namespace, config: "ServeConfig | None") -> int:
    """Local mode: one person, one browser, a port on 127.0.0.1 and the one-time link that signs it in.

    The log is opened before the service is built and closed after it is shut
    down, so everything the service does belongs in it: building it sweeps the
    old job directories and writes down what it removed, and closing it writes
    down that the queue stopped scheduling. Opened the other way round, those
    two lines would only ever reach the console. The results directory is made
    before either, so a machine that cannot hold it is refused by its own name
    rather than through the log that would go into it.
    """
    import webbrowser

    from eegbench.serve.config import ServeConfig
    from eegbench.serve.transport import LocalService

    directory = config.results_dir if config is not None else _results_dir(args.results_dir, None, Path.cwd())
    settings = config if config is not None else ServeConfig.local(directory)
    _make_results_dir("results", directory)
    log_path = _serve_log_path(settings)
    handlers = _open_serve_log(log_path)
    try:
        service = LocalService(
            directory, port=args.port, paired_n=args.paired_n, paired_seed=args.paired_seed, config=settings
        )
    except BaseException:
        release(handlers)
        raise
    try:
        log.info("serving %s for %s on 127.0.0.1:%s", directory, service.user, service.port)
        print(f"serving {directory} for {service.user} on 127.0.0.1:{service.port}")
        print(f"log    {log_path}")
        print(f"open   {service.url}")
        print("the link signs in one browser; press Ctrl+C to stop", flush=True)
        if args.open:
            webbrowser.open(service.url)
        with _live_console(args.console):
            service.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        service.close()
        release(handlers)
    return 0


def _serve_on_socket(args: argparse.Namespace, config: "ServeConfig") -> int:
    """Server mode: a Unix socket, the account of every connection as its user, and no link to hand out.

    The log is opened first and released last, for the reason `_serve_on_port`
    gives: the retention sweep runs while the service is being built and the
    queue writes its last line while it is being closed, and the deployment
    document sends an administrator to `log_file` to read both.
    """
    from eegbench.serve.transport import ServerService

    if args.port:
        raise EegBenchRefusal(
            f"server mode listens on {config.socket}, not on a port, so --port {args.port} cannot be honoured"
        )
    if args.open:
        raise EegBenchRefusal("server mode has no browser to open; reach the page through an SSH forward instead")
    for name, directory in (("results", config.results_dir), ("queue", config.queue_dir)):
        _make_results_dir(name, directory)
    log_path = _serve_log_path(config)
    handlers = _open_serve_log(log_path)
    try:
        service = ServerService(config, paired_n=args.paired_n, paired_seed=args.paired_seed)
    except BaseException:
        release(handlers)
        raise
    try:
        service.open()
        administrators = ", ".join(config.admins) if config.admins else "none"
        log.info("serving %s on %s for the accounts of the socket's group", config.results_dir, config.socket)
        print(f"serving {config.results_dir} on {config.socket}")
        print(f"log    {log_path}")
        print(f"who    every account that may reach the socket, named by the system; administrators: {administrators}")
        print("the socket is the sign-in; reach the page through an SSH forward. Press Ctrl+C to stop", flush=True)
        with _live_console(args.console):
            service.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        service.close()
        release(handlers)
    return 0


def _verify(args: argparse.Namespace) -> int:
    from eegbench.verify import verify_record

    report = verify_record(ResultRecord.load(args.record), data_roots=dict(args.data_root))
    print(report.explain())
    return 0 if report.reproduced else 1


def _usable_records(paths: Sequence[Path], p: Any, say: Any = print) -> list[Path]:
    """Existing records that are this run on this data: they load and carry the planned fingerprint keys.

    A file is matched by name first, and a name says nothing certain about what the file holds.
    """
    usable = []
    for path in paths:
        try:
            stored = ResultRecord.load(path).fingerprint
        except EegBenchRefusal as error:
            if say is not None:
                say(f"note   {path.name} cannot be read ({error}); the point runs again")
            continue
        if (stored.get("experiment"), stored.get("run")) != (p.fingerprint.experiment, p.fingerprint.run):
            if say is not None:
                say(f"note   {path.name} is named for this run but holds run {stored.get('run')}; it is not used")
            continue
        usable.append(path)
    return usable


def _sweep(args: argparse.Namespace) -> int:
    from eegbench.compare_records import compare_records
    from eegbench.runner import execute, plan
    from eegbench.sweep import load_sweep

    points = load_sweep(args.sweep)
    progress = _progress_file(args, len(points))
    saved: list[Path] = []
    for index, point in enumerate(points, start=1):
        if progress is not None:
            progress.point(index)
        directory = _results_dir(args.results_dir, point.spec.section("execution")["results_dir"], args.sweep)
        stem = f"{safe_name(point.spec.name)}_{point.spec.fingerprint.experiment}"
        with _RunLog(directory, stem, args.caught) as run_log:
            p = plan(point.spec, data_roots=dict(args.data_root))
            existing = _usable_records(_existing_records(directory, p), p)
            if existing:
                run_log.discard()
                print(f"skip   {point.label} (record exists: {existing[0].name})")
                saved.append(existing[0])
                if progress is not None:
                    progress.point_done(index)
                continue
            print(f"run    {point.label}")
            out = _record_path(None, directory, point.spec.name, p)
            run_log.target = out
            result = execute(p, on_event=None if progress is None else progress.event)
            out = _save(result, out, False, directory, point.spec.name, p)
            run_log.target = out
        value = result.summary.get("value")
        print(f"       {result.summary['metric']} {'undefined' if value is None else f'{value:.4f}'} -> {out.name}")
        saved.append(out)
        if progress is not None:
            progress.point_done(index)
    if progress is not None:
        progress.finish()
    report = compare_records([ResultRecord.load(path) for path in saved], names=[p.label for p in points])
    print()
    print(report.explain())
    return 0 if not report.clashes and not report.empty else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
