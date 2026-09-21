"""The process that owns one run, so that a run never depends on the service.

`python -m eegbench.serve.jobrun <job directory>` starts `eegbench run` (or
`eegbench sweep`), waits for it, and writes down how it ended. The service
starts this program detached from itself, so the service can stop, be restarted
or crash while the run continues; everything the page shows afterwards is read
back from the job directory.

That directory is the only thing the two sides share, so its shape is defined
here, next to the program that writes it: the file names, the eight states, the
exit codes those states come from, and the atomic write that keeps a reader
from ever seeing half a state. The service side in jobs.py reads them back
through the same helpers. This module stays small on purpose: it imports
nothing from the service, and it reaches eegbench itself only as the child
process it starts.

A cancel arrives either as an interrupt (SIGINT, or CTRL_BREAK on Windows) or
as a cancel file in the job directory. The file is what makes a cancel work at
all on Windows, where a console event cannot reach a process that was started
without a console. Either way the child is asked to stop first, the way Ctrl+C
asks, so it can write its log and leave no half record behind; only when it has
not stopped within `GRACE_SECONDS`, or when the interrupt could not be
delivered at all, is it ended outright.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

JOB_FILE = "job.json"
SPEC_FILE = "spec.yaml"
SWEEP_FILE = "sweep.yaml"
PROGRESS_FILE = "progress.json"
LOG_FILE = "run.log"
CANCEL_FILE = "cancel.json"
LAUNCH_FILE = "launch.json"

WAITING = "waiting"
RUNNING = "running"
DONE = "done"
FINDINGS = "findings"
REFUSED = "refused"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"

STATES: tuple[str, ...] = (WAITING, RUNNING, DONE, FINDINGS, REFUSED, FAILED, CANCELLED, INTERRUPTED)
END_STATES = frozenset((DONE, FINDINGS, REFUSED, FAILED, CANCELLED, INTERRUPTED))
EXIT_STATES: dict[int, str] = {0: DONE, 1: FINDINGS, 2: REFUSED, 4: FAILED, 130: CANCELLED}

USAGE_ERROR = 3
GRACE_SECONDS = 30.0
KILL_SECONDS = 10.0
POLL_SECONDS = 0.2
MESSAGE_LIMIT = 4000
READ_ATTEMPTS = 6
READ_PAUSE = 0.05

_STOP = threading.Event()


def now() -> str:
    """The moment, in UTC, in the one format every job file uses."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def state_for_exit_code(code: int) -> str:
    """What the child's exit code says the job became; anything unexpected is a failure."""
    return EXIT_STATES.get(code, FAILED)


def read_json(path: Path, attempts: int = READ_ATTEMPTS) -> dict[str, Any] | None:
    """Read a JSON file another process may be replacing right now; None when there is nothing to read."""
    for attempt in range(attempts):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            if attempt == attempts - 1:
                return None
            time.sleep(READ_PAUSE)
            continue
        return payload if isinstance(payload, dict) else None
    return None


def write_json(path: Path, payload: Mapping[str, Any], attempts: int = READ_ATTEMPTS) -> None:
    """Write by renaming a temporary file over the old one, so a reader never sees half a state."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2) + "\n", encoding="utf-8")
    for attempt in range(attempts):
        try:
            os.replace(temporary, path)
        except PermissionError:
            # Windows refuses the rename while another process has the old file open; it lets go in a moment.
            if attempt == attempts - 1:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(READ_PAUSE)
            continue
        return


def process_alive(pid: Any) -> bool:
    """True when a process with this id is still running. It never signals the process."""
    try:
        number = int(pid)
    except (TypeError, ValueError):
        return False
    if number <= 0:
        return False
    if os.name == "nt":
        return _alive_on_windows(number)
    try:
        os.kill(number, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _alive_on_windows(pid: int) -> bool:
    """Ask Windows for the process's exit code; os.kill with signal 0 would terminate it instead."""
    import ctypes
    from ctypes import wintypes

    query_limited_information = 0x1000
    still_active = 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(query_limited_information, False, pid)
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("usage: python -m eegbench.serve.jobrun <job directory>", file=sys.stderr)
        return USAGE_ERROR
    return run_job(Path(arguments[0]))


def run_job(directory: Path) -> int:
    """Own one job directory from `running` to whatever it ends as."""
    directory = Path(directory).resolve()
    job = read_json(directory / JOB_FILE)
    if job is None:
        print(f"{directory} does not hold a {JOB_FILE}", file=sys.stderr)
        return USAGE_ERROR
    if (directory / CANCEL_FILE).exists():
        _write_end(directory, job, CANCELLED, None, message="cancelled before it started")
        return 0
    _install_handlers()
    job = dict(job)
    job["state"] = RUNNING
    job["pid"] = os.getpid()
    job["started_utc"] = now()
    job["ended_utc"] = None
    write_json(directory / JOB_FILE, job)
    code, cancelled = _execute(_command(directory, job, progress=True), directory)
    if not cancelled and code == USAGE_ERROR and "--progress-file" in _log_text(directory):
        # This eegbench does not take --progress-file yet: run it again without asking for progress.
        code, cancelled = _execute(_command(directory, job, progress=False), directory)
    text = _log_text(directory)
    state = CANCELLED if cancelled else state_for_exit_code(code)
    _write_end(directory, job, state, code, message=_message(text, state, code), record=_saved_record(text))
    return 0


def _command(directory: Path, job: Mapping[str, Any], *, progress: bool) -> list[str]:
    """The eegbench command this job is: the spec or sweep in the job directory, saving into the results directory.

    The job file says where the record belongs, because a service may keep its
    queue outside the results directory, and then where this job directory sits
    says nothing about where the record goes. A job file written before that was
    recorded still means what it meant: the queue directory's own parent.
    """
    kind = str(job.get("kind") or "run")
    source = directory / (SWEEP_FILE if kind == "sweep" else SPEC_FILE)
    written = job.get("results_dir")
    results_dir = written.strip() if isinstance(written, str) and written.strip() else str(directory.parent.parent)
    command = [sys.executable, "-m", "eegbench.cli", kind, str(source),
               "--results-dir", results_dir]
    if progress:
        command += ["--progress-file", str(directory / PROGRESS_FILE)]
    return command


def _execute(command: Sequence[str], directory: Path) -> tuple[int, bool]:
    """Run the command with everything it writes in run.log; return its exit code and whether it was cancelled."""
    with (directory / LOG_FILE).open("wb") as handle:
        try:
            child = subprocess.Popen(
                list(command), stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                cwd=str(directory), **_own_group(),
            )
        except OSError as error:
            handle.write(f"the run could not be started: {error}\n".encode("utf-8"))
            return -1, False
        return _wait_for(child, directory)


def _own_group() -> dict[str, Any]:
    """Put the child in its own group, so an interrupt can be aimed at it and at nothing else."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _wait_for(child: "subprocess.Popen[bytes]", directory: Path) -> tuple[int, bool]:
    """Wait for the child, passing on a cancel: ask first, end it only when asking did not work."""
    cancelled = False
    end_at: float | None = None
    while True:
        try:
            return child.wait(timeout=POLL_SECONDS), cancelled
        except subprocess.TimeoutExpired:
            pass
        if not cancelled and (_STOP.is_set() or (directory / CANCEL_FILE).exists()):
            cancelled = True
            end_at = time.monotonic() + (GRACE_SECONDS if _pass_interrupt(child) else 0.0)
        if end_at is not None and time.monotonic() >= end_at:
            end_at = None
            return _end_child(child), cancelled


def _pass_interrupt(child: "subprocess.Popen[bytes]") -> bool:
    """Ask the child to stop the way Ctrl+C does; False when this machine cannot deliver that."""
    try:
        child.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
    except (OSError, ValueError, AttributeError):
        # On Windows a console event cannot reach a process started without a console.
        return False
    return True


def _end_child(child: "subprocess.Popen[bytes]") -> int:
    """End a child that did not stop when it was asked."""
    child.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        return child.wait(timeout=KILL_SECONDS)
    child.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        return child.wait(timeout=KILL_SECONDS)
    return -1


def _install_handlers() -> None:
    """Remember an interrupt instead of dying on it: the child has to be told first."""
    for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            signal.signal(number, _on_stop)


def _on_stop(signum: int, frame: Any) -> None:
    _STOP.set()


def _write_end(directory: Path, job: Mapping[str, Any], state: str, code: int | None, *,
               message: str = "", record: str | None = None) -> None:
    """Write the end state once, atomically, so the service reads a whole answer or the old one."""
    ended = dict(job)
    ended["state"] = state
    ended["exit_code"] = code
    ended["ended_utc"] = now()
    ended["record"] = record
    ended["message"] = message
    ended.pop("progress", None)
    write_json(directory / JOB_FILE, ended)


def _log_text(directory: Path) -> str:
    try:
        return (directory / LOG_FILE).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _saved_record(text: str) -> str | None:
    """The record file name the child printed after `saved`, when it saved one."""
    for line in reversed(text.splitlines()):
        if line.startswith("saved") and len(line.split(None, 1)) == 2:
            return Path(line.split(None, 1)[1].strip()).name
    return None


def _message(text: str, state: str, code: int | None) -> str:
    """What to show next to the state: the refusal when there is one, otherwise the last thing the run said."""
    if state == CANCELLED:
        return "cancelled"
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    refusal = next((index for index, line in enumerate(lines) if line.startswith("refused:")), None)
    if refusal is not None:
        kept = [line for line in lines[refusal:] if not line.startswith("log:")]
        return "\n".join(kept)[:MESSAGE_LIMIT]
    if state == DONE:
        return ""
    if lines:
        return lines[-1][:MESSAGE_LIMIT]
    return f"the run ended with exit code {code}"


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
