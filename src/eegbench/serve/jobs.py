"""The queue: what the page submitted, what is running, and what it left behind.

A job is a directory under `<results_dir>/jobs/`, never an object in this
process. Submitting writes that directory; starting a job means starting
`eegbench.serve.jobrun` on it, detached, so the run belongs to the machine and
not to the service. Everything this module answers with, it read from disk a
moment earlier, so a service that was restarted, or a second service over the
same results directory, sees the same queue, and a run that outlived the
service is still there when the page comes back.

The scheduler is not a thread. It runs when something happens that could free
or fill a slot: a submit, a cancel, or the page asking for the listing, which
it does every few seconds while it is open. `slots=0` means no limit, which is
what local mode passes: a user on their own machine is never held behind their
own run, so every job starts as it is submitted and `start_now` asks for what
it would get anyway. With a limit, jobs start first-come-first-served and a
`start_now` job may take one of the extra slots when the ordinary ones are
full. `limits` says which of the two this service is, so the page can offer
`start_now` where it means something and leave it out where it does not.

A caller may act on a job of their own, and an administrator of the service may
act on any job; who the administrators are is the configuration's business, so
the caller hands in the list rather than the queue learning where to find it.
Reading a job's spec or log is open to everyone the service admits, so nothing
here guards it.

Finished job directories are removed once they are older than the retention the
administrator set, and only those: a directory that is still waiting or running
stays whatever its age, and so does anything the queue did not write, which it
tells by the spec or sweep file it writes into every job directory itself.

A cancel is a file in the job directory and nothing else. The service does not
signal the run: all it holds is a process id someone wrote in a file, and a
process id is not evidence. The machine gives the same id to something else
soon enough, and on Windows a console event addressed to a process id reaches
a whole console group, so a service that signalled on that evidence would
sooner or later interrupt a stranger. `jobrun` owns its child legitimately,
reads the cancel file within a fraction of a second and asks it to stop the
way Ctrl+C does.

A run whose process is gone without an end state is read back as `interrupted`
and written back so once. Nothing is ever rerun on its own: a number that was
half computed is not a number.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from eegbench.errors import EegBenchRefusal
from eegbench.logs import get_logger
from eegbench.serve.jobrun import (
    CANCEL_FILE,
    CANCELLED,
    END_STATES,
    FAILED,
    INTERRUPTED,
    JOB_FILE,
    LAUNCH_FILE,
    LOG_FILE,
    PROGRESS_FILE,
    RUNNING,
    SPEC_FILE,
    SWEEP_FILE,
    WAITING,
    now,
    process_alive,
    read_json,
    write_json,
)

log = get_logger("serve")

KINDS = ("run", "sweep")
ID_LENGTH = 12
ID_CHARACTERS = frozenset("0123456789abcdef")
JOBS_DIRECTORY = "jobs"
LOG_TAIL_BYTES = 256 * 1024
LOG_NAME_LIMIT = 120
"""How much of a job's name one log line carries; the name itself is kept whole."""


class JobQueue:
    """The runs of one results directory: submit, list, watch, cancel.

    Every method may be called from a request thread. Nothing held in this
    object is the source of truth; the job directories are.
    """

    def __init__(self, results_dir: Path, *, slots: int = 1, extra_slots: int = 1, python: str | None = None,
                 directory: Path | None = None) -> None:
        self.results_dir = Path(results_dir)
        self.directory = Path(directory) if directory is not None else self.results_dir / JOBS_DIRECTORY
        self.slots = int(slots)
        self.extra_slots = int(extra_slots)
        self.python = python or sys.executable
        self._lock = threading.Lock()
        self._closed = False
        self._started: set[str] = set()

    @property
    def limits(self) -> dict[str, Any]:
        """What this queue's slots mean, so nothing offers an action this service would ignore.

        `start_now_starts_sooner` is the honest answer to what the page's
        second submit button would do here. With a slot limit it is true: a
        `start_now` job takes one of the extra slots and starts while ordinary
        jobs wait. In local mode, where `slots` is 0 and nothing ever waits, it
        is false, because every job already starts as it is submitted and
        asking to start now would change nothing.
        """
        return {
            "slots": self.slots,
            "extra_slots": self.extra_slots,
            "start_now_starts_sooner": self.slots > 0 and self.extra_slots > 0,
        }

    def submit(self, *, kind: str, name: str, user: str, spec: Mapping[str, Any] | None = None,
               sweep: Mapping[str, Any] | None = None, start_now: bool = False,
               points_total: int = 1) -> dict[str, Any]:
        """Write the job down, then start what the slots allow. The spec is judged by the run, not here.

        A sweep is written with its base spec beside it when one is given, since
        a sweep file names its base by file name and the run reads it from the
        job directory.
        """
        if kind not in KINDS:
            raise EegBenchRefusal(f"a job is one of {', '.join(KINDS)}, not {kind!r}")
        points = _whole_number(points_total)
        body = spec if kind == "run" else sweep
        wanted = "spec" if kind == "run" else "sweep"
        if not isinstance(body, Mapping) or not body:
            raise EegBenchRefusal(f"a {kind} job needs a {wanted} to run")
        with self._lock:
            if self._closed:
                raise EegBenchRefusal("the service is stopping, so this run was not queued")
        written = _plain(body)
        base = _plain(spec) if kind == "sweep" and isinstance(spec, Mapping) and spec else None
        if base is not None:
            # A sweep names its base spec by file name, so the base has to sit next to it in the job directory.
            written.setdefault("spec", SPEC_FILE)
        try:
            text = yaml.safe_dump(written, sort_keys=False, allow_unicode=False)
            base_text = None if base is None else yaml.safe_dump(base, sort_keys=False, allow_unicode=False)
        except yaml.YAMLError as error:
            raise EegBenchRefusal(f"this {wanted} cannot be written as YAML: {error}") from None
        job_id = uuid.uuid4().hex[:ID_LENGTH]
        directory = self.directory / job_id
        job = {
            "id": job_id,
            "kind": kind,
            "name": str(name or kind),
            "user": str(user),
            "state": WAITING,
            "start_now": bool(start_now),
            "submitted_utc": now(),
            "started_utc": None,
            "ended_utc": None,
            "pid": None,
            "exit_code": None,
            "record": None,
            "message": "",
            "points_total": points,
            # Where the record this job writes belongs. The queue directory is not always inside the
            # results directory, so the run cannot be left to work it out from where it was started.
            "results_dir": str(self.results_dir),
        }
        try:
            directory.mkdir(parents=True, exist_ok=False)
            (directory / (SWEEP_FILE if kind == "sweep" else SPEC_FILE)).write_text(text, encoding="utf-8")
            if base_text is not None:
                (directory / SPEC_FILE).write_text(base_text, encoding="utf-8")
            write_json(directory / JOB_FILE, job)
        except OSError as error:
            raise EegBenchRefusal(f"the job could not be written to {directory}: {error}") from None
        log.info("queued %s %s (%s) for %s", kind, job_id, _loggable(job["name"]), user)
        self._schedule()
        return self.get(job_id) or job

    def listing(self) -> list[dict[str, Any]]:
        """Every job, newest first, as it is on disk right now, each with its progress when it has one."""
        jobs = self._read_all()
        self._schedule(jobs)
        return jobs

    def get(self, job_id: str) -> dict[str, Any] | None:
        """One job, or None when there is no such job."""
        directory = self._job_directory(job_id)
        return None if directory is None else self._read(directory)

    def log_tail(self, job_id: str, lines: int = 200) -> str:
        """The last lines the run wrote; empty while it has written nothing."""
        directory = self._job_directory(job_id)
        if directory is None:
            return ""
        try:
            with (directory / LOG_FILE).open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                stream.seek(max(0, size - LOG_TAIL_BYTES))
                data = stream.read()
        except OSError:
            return ""
        text = data.decode("utf-8", errors="replace")
        if size > LOG_TAIL_BYTES:
            text = text.split("\n", 1)[-1]
        return "\n".join(text.splitlines()[-max(1, int(lines)):])

    def cancel(self, job_id: str, user: str, *, admins: Sequence[str] = ()) -> dict[str, Any] | None:
        """Stop a job of one's own, or any job when the caller administers this service.

        A waiting job is ended here; a running one is left the cancel file its
        own process reads. `admins` is the list of accounts that may act on
        anyone's job, handed in by whoever holds the configuration.
        """
        directory = self._job_directory(job_id)
        job = None if directory is None else self._read(directory)
        if directory is None or job is None:
            return None
        _permit(job, user, admins, "cancel")
        if job.get("state") in END_STATES:
            return job
        try:
            write_json(directory / CANCEL_FILE, {"user": str(user), "requested_utc": now()})
        except OSError as error:
            # Nothing asked the run to stop, so say so rather than answer as if it had been cancelled.
            raise EegBenchRefusal(f"the cancel could not be written to {directory}: {error}") from None
        if job.get("state") == RUNNING:
            # The cancel file is the whole cancel. Its own process polls it while it waits for the run and
            # interrupts the child it started itself; the service signals nothing, because the only thing it
            # has is a process id out of a file, which is no evidence that the process is still this run.
            log.info("asked job %s to stop", job.get("id"))
            return job
        if (directory / LAUNCH_FILE).exists():
            # Its process is starting, and reads the cancel file before it starts the run.
            return job
        ended = _state_file(job)
        ended["state"] = CANCELLED
        ended["ended_utc"] = now()
        ended["message"] = "cancelled before it started"
        try:
            write_json(directory / JOB_FILE, ended)
        except OSError as error:
            raise EegBenchRefusal(f"the cancel could not be written to {directory}: {error}") from None
        log.info("cancelled waiting job %s", job.get("id"))
        self._schedule()
        return self._read(directory) or ended

    def start_now(self, job_id: str, user: str, *, admins: Sequence[str] = ()) -> dict[str, Any] | None:
        """Move a waiting job into one of the extra slots, or say why it cannot go into one.

        Only a job that is still waiting can be started now: one that is
        already running is there, and one that has ended is not coming back.
        The room is looked for before anything is written, so that a caller who
        is told the job was started now is told the truth, and a caller who is
        not is told what to wait for. A queue with no slot limit holds nobody
        back, so there is always room in it.
        """
        with self._lock:
            if self._closed:
                raise EegBenchRefusal("the service is stopping, so this job was not started now")
        directory = self._job_directory(job_id)
        job = None if directory is None else self._read(directory)
        if directory is None or job is None:
            return None
        _permit(job, user, admins, "start")
        state = str(job.get("state") or "")
        if state != WAITING:
            raise EegBenchRefusal(
                f"this job is {state}, and only a job that is still waiting can be started now"
            )
        if not self._room_to_start_now():
            raise EegBenchRefusal(
                f"every slot is taken: this service runs {self.slots} at a time and keeps {self.extra_slots} "
                "for jobs that are started now. This job stays in the queue, and starts when one of them ends"
            )
        ahead = _state_file(job)
        ahead["start_now"] = True
        try:
            write_json(directory / JOB_FILE, ahead)
        except OSError as error:
            raise EegBenchRefusal(f"the request to start now could not be written to {directory}: {error}") from None
        log.info("job %s was given an extra slot at the asking of %s", job.get("id"), user)
        self._schedule()
        return self._read(directory) or ahead

    def remove_old(self, days: int) -> list[str]:
        """Remove the directories of jobs that finished more than `days` ago, and answer with their ids.

        `days` of 0 keeps every job for ever, which is the default. Only a
        directory named as a job id, holding the spec or sweep file this queue
        writes and a job file that reads as a finished job and says when it
        ended, is ever removed: a job that is waiting or running stays whatever
        its age, and anything this queue did not write is not this queue's to
        delete. A directory that cannot be removed is logged and left; retention
        is housekeeping and never a reason to fail a request.
        """
        if days <= 0:
            return []
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        removed: list[str] = []
        for directory in self._directories():
            if not _written_by_the_queue(directory):
                continue
            job = read_json(directory / JOB_FILE)
            if job is None or job.get("state") not in END_STATES:
                continue
            ended = _stamp(job.get("ended_utc"))
            if ended is None or ended > cutoff:
                continue
            try:
                shutil.rmtree(directory)
            except OSError as error:
                log.warning("the job directory %s could not be removed: %s", directory, error)
                continue
            removed.append(directory.name)
        return removed

    def close(self) -> None:
        """Stop scheduling. What is running keeps running: it is not this service's process."""
        with self._lock:
            self._closed = True
        log.info("the queue stopped scheduling; runs already started keep running")

    def _read_all(self) -> list[dict[str, Any]]:
        found = [job for job in (self._read(path) for path in self._directories()) if job is not None]
        found.sort(key=lambda job: (str(job.get("submitted_utc") or ""), str(job.get("id") or "")), reverse=True)
        return found

    def _directories(self) -> list[Path]:
        try:
            return [path for path in self.directory.iterdir() if _is_job_id(path.name) and path.is_dir()]
        except OSError:
            return []

    def _read(self, directory: Path) -> dict[str, Any] | None:
        job = read_json(directory / JOB_FILE)
        if job is None:
            return None
        job = self._repair(directory, job)
        progress = read_json(directory / PROGRESS_FILE)
        if progress is not None:
            job["progress"] = progress
        return job

    def _repair(self, directory: Path, job: dict[str, Any]) -> dict[str, Any]:
        """A job whose process is gone without an end state is interrupted, and is written back so once."""
        state = job.get("state")
        if state == RUNNING:
            gone = not process_alive(job.get("pid"))
        elif state == WAITING:
            launch = read_json(directory / LAUNCH_FILE)
            gone = launch is not None and not process_alive(launch.get("pid"))
        else:
            return job
        if not gone:
            return job
        fresh = read_json(directory / JOB_FILE)
        if fresh is None:
            return job
        if fresh.get("state") != state:
            return fresh
        fresh["state"] = INTERRUPTED
        fresh["ended_utc"] = now()
        fresh["message"] = "the process that was running this job is gone; nothing was rerun"
        with contextlib.suppress(OSError):
            write_json(directory / JOB_FILE, fresh)
        log.warning("job %s was interrupted: its process is gone", fresh.get("id"))
        return fresh

    def _job_directory(self, job_id: str) -> Path | None:
        """This job's directory, or None: an id from a request never reaches the file system unchecked."""
        if not _is_job_id(str(job_id)):
            return None
        directory = self.directory / str(job_id)
        return directory if (directory / JOB_FILE).is_file() else None

    def _schedule(self, jobs: list[dict[str, Any]] | None = None) -> None:
        """Start the jobs the slots allow, oldest first; `slots` 0 means no limit.

        With no limit every waiting job is started, `start_now` or not, which
        is what local mode wants and what `limits` tells the page it does.
        """
        with self._lock:
            if self._closed:
                return
            listing = jobs if jobs is not None else self._read_all()
            self._started = {str(job.get("id")) for job in listing
                             if job.get("state") == WAITING and str(job.get("id")) in self._started}
            busy = _busy(listing, self._started)
            waiting = sorted((job for job in listing if job.get("state") == WAITING),
                             key=lambda job: (str(job.get("submitted_utc") or ""), str(job.get("id") or "")))
            for job in waiting:
                if str(job.get("id")) in self._started:
                    continue
                if self.slots > 0:
                    room = self.slots + self.extra_slots if job.get("start_now") else self.slots
                    if busy >= room:
                        continue
                    busy += 1
                self._start(job)

    def _room_to_start_now(self) -> bool:
        """Whether a waiting job could start this moment, in an ordinary slot or in an extra one."""
        with self._lock:
            listing = self._read_all()
            busy = _busy(listing, self._started)
        if self.slots <= 0:
            return True
        return busy < self.slots + self.extra_slots

    def _start(self, job: Mapping[str, Any]) -> None:
        """Start this job's own process, detached from the service, and note that it has been started."""
        job_id = str(job.get("id"))
        directory = self.directory / job_id
        marker = directory / LAUNCH_FILE
        try:
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            self._started.add(job_id)
            return
        except OSError as error:
            log.warning("job %s was not started: %s", job_id, error)
            return
        command = [self.python, "-m", "eegbench.serve.jobrun", str(directory)]
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True, **_detached(),
            )
        except OSError as error:
            self._started.add(job_id)
            _write_failure(directory, f"the run could not be started: {error}")
            return
        with contextlib.suppress(OSError):
            write_json(marker, {"pid": process.pid, "launched_utc": now()})
        self._started.add(job_id)
        log.info("started job %s as process %d", job_id, process.pid)


def _is_job_id(text: str) -> bool:
    return len(text) == ID_LENGTH and set(text) <= ID_CHARACTERS


def _loggable(name: str) -> str:
    """A name from a request as one piece of one log line, whatever it holds.

    The service log is one line per entry and its lines are the record of who
    asked this service for what, so nothing that arrives in a request may put a
    line break in it: a name is written as its repr, which escapes every control
    character, and cut to a length, so no name can either forge a line or fill
    the log with one. What is stored and shown keeps the name as it was sent.
    """
    text = str(name)
    shortened = text[:LOG_NAME_LIMIT] + ("..." if len(text) > LOG_NAME_LIMIT else "")
    return repr(shortened)


def _written_by_the_queue(directory: Path) -> bool:
    """Whether this directory holds the spec or sweep file `submit` writes into every job directory.

    Retention removes directories, so it asks for evidence that the queue made
    the one it is about to remove, and not only that the name and the job file
    look right. A directory somebody else left under a job-id name, even one
    holding a job file that reads as long finished, is not this queue's to
    delete.
    """
    return (directory / SPEC_FILE).exists() or (directory / SWEEP_FILE).exists()


def _busy(listing: Sequence[Mapping[str, Any]], started: set[str]) -> int:
    """How many jobs are on the machine, as the directories read now.

    A job counts once it is running, and from the moment this service started
    its process, which is a little before the process writes `running` down.
    What the machine carries is counted, not the flag each job arrived with:
    `extra_slots` is how far past `slots` a `start_now` job may reach, not a
    second kind of occupant. Counting by the flag would let a `start_now` job
    standing in an ordinary slot be read as standing in an extra one, which
    frees the ordinary slot for the next one, and then there is no bound left.
    """
    return sum(1 for job in listing if job.get("state") == RUNNING or str(job.get("id")) in started)


def _permit(job: Mapping[str, Any], user: str, admins: Sequence[str], what: str) -> None:
    """Let a caller act on their own job, and an administrator on any job; refuse anyone else.

    The refusal does not say who owns the job: a caller who may not touch it
    learns nothing from being refused beyond that it is not theirs.
    """
    if job.get("user") == user or user in tuple(admins):
        return
    raise EegBenchRefusal(f"this job was submitted by someone else; you can {what} only your own")


def _stamp(value: Any) -> datetime | None:
    """A time a job file wrote down, or None when it holds none this reader understands.

    A job file without a readable end time is one this queue cannot date, and
    what cannot be dated is never old enough to remove.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _whole_number(points_total: Any) -> int:
    """How many points the page says this job is; a field from a request, so a bad one is a refusal."""
    try:
        points = int(points_total)
    except (TypeError, ValueError):
        raise EegBenchRefusal(f"points_total must be a whole number, not {points_total!r}") from None
    if points < 1:
        raise EegBenchRefusal(f"points_total must be at least 1, not {points}")
    return points


def _state_file(job: Mapping[str, Any]) -> dict[str, Any]:
    """What belongs in job.json, without what the reader added to it."""
    return {key: value for key, value in job.items() if key != "progress"}


def _plain(body: Mapping[str, Any]) -> dict[str, Any]:
    """The mapping as plain dictionaries and lists, so YAML writes a spec and not a Python object."""
    return {str(key): _plain_value(value) for key, value in body.items()}


def _plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _plain(value)
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    return value


def _detached() -> dict[str, Any]:
    """Start the run outside this service, in a console of its own that has no window.

    The console has to be the job's own and not this service's, or a Ctrl+C
    aimed at the service would reach every run it ever started. Both flags give
    it that; the difference is what the person sees. `DETACHED_PROCESS` leaves
    the job's process with no console at all, so when it starts the run, a
    console program, Windows gives that run a console of its own, and that one
    has a window: it appears in front of whatever the person was doing, once
    per job. `CREATE_NO_WINDOW` separates it just as far and shows nothing. The
    job's process gets a console with no window, the run it starts inherits
    that console, and the interrupt the job sends its own child, which is a
    console event, still has a console to travel through. Nothing on POSIX
    shows a window; a session of its own is the whole story there.
    """
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def _write_failure(directory: Path, message: str) -> None:
    """Write down that a job never got as far as its own process."""
    job = read_json(directory / JOB_FILE)
    if job is None:
        return
    job["state"] = FAILED
    job["ended_utc"] = now()
    job["message"] = message
    with contextlib.suppress(OSError):
        write_json(directory / JOB_FILE, job)
