"""The queue: a job is a directory on disk, and the run that fills it is not the service's child.

The runs here are the smallest synthetic experiment that still goes through the
whole pipeline, and the long one exists only to be cancelled while it is still
working. Every job the tests start is cancelled and waited for at the end, so no
run outlives the test that made it.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import pytest

from conftest import synthetic_spec
from eegbench.errors import EegBenchRefusal
from eegbench.serve import jobrun
from eegbench.serve import jobs as jobs_module
from eegbench.serve.jobrun import (
    CANCEL_FILE,
    END_STATES,
    EXIT_STATES,
    JOB_FILE,
    SPEC_FILE,
    STATES,
    process_alive,
    state_for_exit_code,
    write_json,
)
from eegbench.serve.jobs import JobQueue

TINY = synthetic_spec(
    dataset={"n_subjects": 2, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 4},
    model={"id": "random_forest", "n_estimators": 5},
    seeds={"model": [42]},
)
IMPOSSIBLE = synthetic_spec(
    dataset={"n_subjects": 2, "n_sessions": 2, "n_trials": 2, "epochs_per_trial": 4},
    model={"id": "random_forest", "n_estimators": 5},
    seeds={"model": [42]},
)
LONG = synthetic_spec(
    dataset={"n_subjects": 2, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 4},
    model={"id": "random_forest", "n_estimators": 100},
    seeds={"model": list(range(300))},
)
LIMIT = 90.0
CONSOLE_WINDOW_CLASSES = ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow")


def _await(queue: JobQueue, job_id: str, states: set[str], limit: float = LIMIT) -> dict[str, Any]:
    """Wait for one job to reach one of these states, reading the directory the way the page would."""
    deadline = time.monotonic() + limit
    job: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        job = queue.get(job_id)
        if job is not None and job.get("state") in states:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} stayed at {job and job.get('state')}, never reached one of {sorted(states)}")


def _await_log(queue: JobQueue, job_id: str, text: str, limit: float = LIMIT) -> str:
    """Wait until the run has written this much: proof that the run itself, not its start-up, is under way."""
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        tail = queue.log_tail(job_id, 50)
        if text in tail:
            return tail
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never wrote {text!r} to its log")


def _await_gone(pid: Any, limit: float = 30.0) -> None:
    """Wait for the job's own process to go: it writes the end state and only then leaves."""
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if not process_alive(pid):
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} was still running after the job ended")


def _stop_everything(queue: JobQueue) -> None:
    """Leave no run behind, whatever the test did."""
    for job in queue.listing():
        if job.get("state") not in END_STATES:
            try:
                queue.cancel(str(job["id"]), str(job.get("user")))
            except Exception:  # teardown never fails a test over a job that has already ended
                pass
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if all(job.get("state") in END_STATES for job in queue.listing()):
            return
        time.sleep(0.1)


@pytest.fixture()
def queues() -> Iterator[Callable[..., JobQueue]]:
    made: list[JobQueue] = []

    def build(results_dir: Path, **options: Any) -> JobQueue:
        queue = JobQueue(results_dir, **options)
        made.append(queue)
        return queue

    yield build
    for queue in made:
        queue.close()
        _stop_everything(queue)


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A runnable spec, a spec the pipeline refuses and a one-point sweep, submitted together and waited for once."""
    root = tmp_path_factory.mktemp("serve_jobs")
    queue = JobQueue(root, slots=0)
    submitted = {
        "good": queue.submit(kind="run", name="smoke", user="ada", spec=TINY),
        "bad": queue.submit(kind="run", name="impossible", user="ada", spec=IMPOSSIBLE),
        "swept": queue.submit(kind="sweep", name="one point", user="ada", spec=TINY,
                              sweep={"axes": {"model.n_estimators": [7]}}),
    }
    ended = {name: _await(queue, job["id"], set(END_STATES)) for name, job in submitted.items()}
    queue.close()
    return {"root": root, "queue": queue, **ended}


def test_a_submitted_run_reaches_done_and_its_record_lands_in_the_results_directory(finished: dict[str, Any]) -> None:
    job = finished["good"]
    assert (job["state"], job["exit_code"]) == ("done", 0), job["message"]
    assert job["kind"] == "run" and job["name"] == "smoke" and job["user"] == "ada"
    assert job["started_utc"] is not None and job["ended_utc"] is not None
    record = finished["root"] / str(job["record"])
    assert record.is_file() and record.suffix == ".json"
    assert record.name in {path.name for path in finished["root"].glob("*.json")}


def test_a_spec_the_pipeline_refuses_reaches_refused_with_the_refusal_on_the_job(finished: dict[str, Any]) -> None:
    job = finished["bad"]
    assert (job["state"], job["exit_code"]) == ("refused", 2)
    assert job["message"].startswith("refused:") and "the same task label" in job["message"]
    assert job["record"] is None
    assert "log:" not in job["message"]


def test_a_sweep_job_runs_with_its_base_spec_beside_it_in_the_job_directory(finished: dict[str, Any]) -> None:
    job = finished["swept"]
    assert (job["state"], job["exit_code"], job["kind"]) == ("done", 0, "sweep"), job["message"]
    directory = finished["root"] / "jobs" / job["id"]
    assert (directory / "sweep.yaml").read_text(encoding="utf-8").count("spec: spec.yaml") == 1
    assert (directory / "spec.yaml").is_file()
    assert "n_estimators 7" in finished["queue"].log_tail(job["id"], 50).replace("=", " ")


def test_the_job_directory_holds_the_spec_the_state_and_the_log(finished: dict[str, Any]) -> None:
    directory = finished["root"] / "jobs" / finished["good"]["id"]
    assert {JOB_FILE, "launch.json", "run.log", "spec.yaml"} <= {path.name for path in directory.iterdir()}
    assert "synthetic" in (directory / "spec.yaml").read_text(encoding="utf-8")


def test_the_log_tail_returns_the_last_lines_of_the_run(finished: dict[str, Any]) -> None:
    queue: JobQueue = finished["queue"]
    job_id = finished["good"]["id"]
    whole = queue.log_tail(job_id, 10_000).splitlines()
    assert len(whole) > 2 and any(line.startswith("saved") for line in whole)
    assert queue.log_tail(job_id, 2).splitlines() == whole[-2:]
    assert queue.log_tail("0" * 12, 5) == ""


def test_the_command_line_asks_the_run_for_a_progress_file(finished: dict[str, Any]) -> None:
    """--progress-file is being added to the CLI in the same round; jobrun asks for it either way."""
    from eegbench.serve import jobrun

    directory = finished["root"] / "jobs" / finished["good"]["id"]
    command = jobrun._command(directory, {"kind": "run"}, progress=True)
    assert command[1:4] == ["-m", "eegbench.cli", "run"]
    assert command[-2:] == ["--progress-file", str(directory / "progress.json")]


def test_every_exit_code_the_cli_can_give_names_one_of_the_eight_states() -> None:
    assert len(STATES) == 8 and set(EXIT_STATES.values()) <= set(STATES)
    assert [state_for_exit_code(code) for code in (0, 1, 2, 4, 130)] == \
        ["done", "findings", "refused", "failed", "cancelled"]
    assert state_for_exit_code(3) == "failed" and state_for_exit_code(-1) == "failed"


def test_a_running_job_whose_process_is_gone_is_read_back_as_interrupted(tmp_path: Path) -> None:
    gone = _spent_pid()
    _write_job(tmp_path, "aaaaaaaaaaaa", state="running", pid=gone, started_utc="2026-09-16T10:00:00+00:00")
    queue = JobQueue(tmp_path, slots=0)

    job = queue.get("aaaaaaaaaaaa")

    assert job is not None and job["state"] == "interrupted"
    assert job["ended_utc"] is not None and "is gone" in job["message"]
    again = queue.get("aaaaaaaaaaaa")
    assert again is not None and (again["state"], again["ended_utc"]) == ("interrupted", job["ended_utc"])


def test_a_job_whose_process_died_before_it_wrote_running_is_interrupted_too(tmp_path: Path) -> None:
    directory = _write_job(tmp_path, "f" * 12, state="waiting")
    write_json(directory / "launch.json", {"pid": _spent_pid(), "launched_utc": "2026-09-16T10:00:00+00:00"})
    queue = JobQueue(tmp_path, slots=0)

    job = queue.get("f" * 12)

    assert job is not None and job["state"] == "interrupted"
    assert [one["state"] for one in queue.listing()] == ["interrupted"]


def test_the_listing_is_newest_first_and_carries_the_progress_of_a_job_that_has_one(tmp_path: Path) -> None:
    older = _write_job(tmp_path, "b" * 12, state="done", submitted_utc="2026-09-16T10:00:00+00:00")
    newer = _write_job(tmp_path, "c" * 12, state="done", submitted_utc="2026-09-16T11:00:00+00:00")
    write_json(newer / "progress.json", {"points_done": 0, "points_total": 1, "fold_runs_done": 14,
                                         "fold_runs_total": 36, "fold": "s01_e2"})
    queue = JobQueue(tmp_path, slots=0)

    listing = queue.listing()

    assert [job["id"] for job in listing] == [newer.name, older.name]
    assert listing[0]["progress"]["fold_runs_done"] == 14
    assert "progress" not in listing[1]


def test_another_users_job_cannot_be_cancelled_and_the_refusal_does_not_name_its_owner(tmp_path: Path) -> None:
    """A caller who may not touch this job does not learn from the refusal whose job it is."""
    _write_job(tmp_path, "d" * 12, state="waiting", user="bob")
    queue = JobQueue(tmp_path, slots=0)

    with pytest.raises(EegBenchRefusal) as refusal:
        queue.cancel("d" * 12, "ada")

    assert "bob" not in str(refusal.value), "the refusal told a stranger who owns the job"
    assert "you can cancel only your own" in str(refusal.value)
    assert queue.get("d" * 12)["state"] == "waiting"
    assert queue.cancel("e" * 12, "ada") is None


def test_a_job_json_holding_a_foreign_process_id_is_never_signalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel writes the cancel file and signals nothing: a process id in a file is not evidence.

    The id here is this test's own process, which is alive and is certainly not
    a run this queue started. A machine hands the same id to something else
    soon enough, and on Windows a console event addressed to an id reaches a
    whole console group, so signalling on that evidence ends a stranger. The
    run's own process reads the cancel file instead, and it owns its child.
    """
    signalled: list[tuple[Any, int]] = []
    real_kill = os.kill

    def watch(pid: Any, number: int, *rest: Any) -> Any:
        signalled.append((pid, int(number)))
        if int(number) == 0:  # a liveness probe on POSIX, which sends nothing
            return real_kill(pid, number, *rest)
        raise AssertionError(f"the queue signalled process {pid} with signal {number}")

    stranger = os.getpid()
    _write_job(tmp_path, "9" * 12, state="running", pid=stranger, started_utc="2026-09-16T10:00:00+00:00")
    queue = JobQueue(tmp_path, slots=0)
    monkeypatch.setattr(os, "kill", watch)

    job = queue.cancel("9" * 12, "ada")

    monkeypatch.undo()
    assert [entry for entry in signalled if entry[1] != 0] == [], "the queue signalled a process it cannot vouch for"
    assert job is not None and job["state"] == "running", "a cancel does not decide the state of a running job"
    written = json.loads((tmp_path / "jobs" / ("9" * 12) / CANCEL_FILE).read_text(encoding="utf-8"))
    assert written["user"] == "ada" and written["requested_utc"]
    assert process_alive(stranger), "the test's own process survived the cancel"


def test_job_json_is_replaced_whole_so_a_reader_never_sees_half_a_state(tmp_path: Path) -> None:
    """The service and the page read job.json while the run writes it, so it is written by rename.

    A reader that saw half a state would show a job as nothing at all, now and
    then, which is the kind of defect nobody finds by hand. The writes here are
    the ones the queue itself makes, through the same helper, and they are big
    enough that a write in place would be caught in the act.
    """
    directory = _write_job(tmp_path, "8" * 12, state="waiting")
    path = directory / JOB_FILE
    base = json.loads(path.read_text(encoding="utf-8"))
    stop = threading.Event()
    reads: list[str] = []
    reader = threading.Thread(target=_follow, args=(path, stop, reads), daemon=True)
    reader.start()
    try:
        for turn in range(100):
            # A generous retry budget, because Windows blocks the rename while the reader holds the file
            # open: what is under test is that a reader never sees half a state, not how long a write waits.
            write_json(path, {**base, "state": "running" if turn % 2 else "waiting",
                              "message": str(turn % 10) * 300_000}, 60)
            time.sleep(0.003)
    finally:
        stop.set()
        reader.join(timeout=30.0)

    assert not reader.is_alive(), "the reader thread outlived the writes"
    assert len(reads) > 40, f"the reader read the file only {len(reads)} times, which proves little"
    for text in reads:
        try:
            state = json.loads(text)
        except ValueError as error:
            pytest.fail(f"a reader saw half a job.json: {error}; it held {text[:200]!r}")
        assert state["id"] == "8" * 12 and state["state"] in STATES
        assert len(state["message"]) in (0, 300_000), "a reader saw a message that was still being written"


def test_with_a_slot_limit_a_start_now_job_takes_an_extra_slot_and_the_next_one_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The extra slot is what Start now buys: one job past the limit, and only one.

    Nothing is really started here; the scheduler's decision is what is under
    test, so the process it would start is a stand-in that records the command.
    """
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)

    ordinary = queue.submit(kind="run", name="first", user="ada", spec=TINY)
    waiting = queue.submit(kind="run", name="second", user="ada", spec=TINY)
    jumped = queue.submit(kind="run", name="in a hurry", user="ada", spec=TINY, start_now=True)
    too_late = queue.submit(kind="run", name="also in a hurry", user="ada", spec=TINY, start_now=True)

    assert started == [ordinary["id"], jumped["id"]], "the slots let through the wrong jobs"
    assert queue.get(waiting["id"])["state"] == "waiting"
    assert queue.get(too_late["id"])["state"] == "waiting", "the second start_now job took a slot that is not there"
    assert queue.limits == {"slots": 1, "extra_slots": 1, "start_now_starts_sooner": True}


def test_in_local_mode_every_job_starts_as_it_is_submitted_and_start_now_is_not_a_queue_jump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no slot limit nothing ever waits, so Start now asks for what every job already gets.

    `limits` is how the service says so, rather than leaving the page to offer
    a button that would change nothing here.
    """
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=0)

    submitted = [queue.submit(kind="run", name=str(turn), user="ada", spec=TINY, start_now=turn == 2)
                 for turn in range(4)]

    assert started == [job["id"] for job in submitted], "a job waited although this queue holds nobody back"
    assert [job["start_now"] for job in submitted] == [False, False, True, False]
    assert queue.limits == {"slots": 0, "extra_slots": 1, "start_now_starts_sooner": False}


def test_a_job_id_from_a_request_cannot_leave_the_jobs_directory(tmp_path: Path) -> None:
    """The id in a request is a name the queue looks up, never a path it follows out of its own directory."""
    results = tmp_path / "results"
    _write_job(results, "a" * 12, state="done")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    write_json(outside / JOB_FILE, {"id": "elsewhere", "kind": "run", "name": "not a job of ours",
                                    "user": "ada", "state": "waiting"})
    (outside / "run.log").write_text("a line from somewhere else\n", encoding="utf-8")
    _write_job(results, "b" * 12, state="done")
    queue = JobQueue(results, slots=0)

    for job_id in (
        "../../elsewhere", "..", "../", ".", "A" * 12, "a" * 13, "a" * 11, "", "a" * 11 + "/",
        "a" * 11 + "\\", str(outside), str(outside / JOB_FILE), "a" * 12 + "/../../elsewhere",
        "..\\..\\elsewhere", "%2e%2e%2felsewhere", "a" * 11 + "\x00", "ａ" * 12, "a" * 12 + " ",
        "../" * 500 + "elsewhere", "a" * 100_000, "aaaaaaaaaaag", "0x1234567890",
    ):
        assert queue.get(job_id) is None, job_id
        assert queue.log_tail(job_id, 5) == "", job_id
        assert queue.cancel(job_id, "ada") is None, job_id
    assert queue.get("a" * 12) is not None and queue.get("b" * 12) is not None
    assert [job["id"] for job in queue.listing()] == ["b" * 12, "a" * 12]
    assert not (outside / CANCEL_FILE).exists(), "a cancel reached a directory outside the jobs directory"


def test_a_points_total_that_is_not_a_whole_number_is_refused(tmp_path: Path) -> None:
    """points_total comes from the request body, so a bad one is a refusal and not a traceback."""
    queue = JobQueue(tmp_path, slots=0)

    for bad in ("lots", None, "1.5", 0, -3):
        with pytest.raises(EegBenchRefusal) as refusal:
            queue.submit(kind="run", name="x", user="ada", spec=TINY, points_total=bad)
        assert "points_total" in str(refusal.value), bad

    assert queue.listing() == []


def test_a_cancel_that_cannot_be_written_is_refused_instead_of_answered_with_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel nothing could write down is not a cancel: the caller hears about it, both files over."""
    real = jobs_module.write_json
    for index, failing in enumerate((CANCEL_FILE, JOB_FILE)):
        job_id = str(index) * 12
        _write_job(tmp_path, job_id, state="waiting")
        queue = JobQueue(tmp_path, slots=0)

        monkeypatch.setattr(jobs_module, "write_json", _fail_writes_to(failing, real))
        with pytest.raises(EegBenchRefusal) as refusal:
            queue.cancel(job_id, "ada")
        monkeypatch.undo()

        assert "could not be written" in str(refusal.value), failing
        assert queue.get(job_id)["state"] == "waiting", failing


def test_a_job_that_is_neither_a_run_nor_a_sweep_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    queue = JobQueue(tmp_path, slots=0)

    with pytest.raises(EegBenchRefusal):
        queue.submit(kind="guess", name="x", user="ada", spec=TINY)
    with pytest.raises(EegBenchRefusal):
        queue.submit(kind="run", name="x", user="ada", spec=None)

    assert queue.listing() == []


def test_cancelling_a_waiting_job_and_a_running_one_both_end_cancelled_and_leave_no_record(
    tmp_path: Path, queues: Callable[..., JobQueue]
) -> None:
    queue = queues(tmp_path, slots=1)
    running = queue.submit(kind="run", name="long", user="ada", spec=LONG)
    waiting = queue.submit(kind="run", name="queued", user="ada", spec=TINY)
    _await_log(queue, running["id"], "... fold")
    assert queue.get(waiting["id"])["state"] == "waiting"

    assert queue.cancel(waiting["id"], "ada")["state"] == "cancelled"
    queue.cancel(running["id"], "ada")

    stopped = _await(queue, running["id"], set(END_STATES))
    assert stopped["state"] == "cancelled" and stopped["message"] == "cancelled"
    _await_gone(stopped["pid"])
    assert list(tmp_path.glob("*.json")) == []
    assert _await(queue, waiting["id"], set(END_STATES))["state"] == "cancelled"


@pytest.mark.skipif(os.name != "nt", reason="only Windows gives a new process a console window")
def test_starting_a_job_opens_no_console_window_and_a_cancel_still_stops_it(
    tmp_path: Path, queues: Callable[..., JobQueue]
) -> None:
    """A job starts quietly, and the quiet start does not cost the cancel.

    The service is meant to leave no trace on the screen, and a console window
    in front of whatever the person is doing is the loudest trace there is.
    Silencing it must not cost the cancel: the job's own process asks the run
    it started to stop the way Ctrl+C does, and that ask is a console event,
    which travels through a console. So this ends the run as well, and asks
    that it ended by being asked and not by being killed.

    The count is of the console windows on this desktop, because that is what
    the person would see. It is taken immediately before the job is started and
    again while the run is working, so only a window that appeared in those few
    seconds is counted.
    """
    before = _console_windows()
    queue = queues(tmp_path, slots=0)
    job = queue.submit(kind="run", name="long", user="ada", spec=LONG)
    _await_log(queue, job["id"], "... fold")

    appeared = _console_windows() - before
    assert appeared == set(), f"starting a job opened {len(appeared)} console window(s) on the desktop"

    queue.cancel(job["id"], "ada")

    ended = _await(queue, job["id"], set(END_STATES))
    assert ended["state"] == "cancelled", ended["message"]
    assert ended["exit_code"] == 130, "the run was ended outright instead of being asked to stop"
    _await_gone(ended["pid"])
    assert _console_windows() - before == set(), "a console window outlived the job"
    assert list(tmp_path.glob("*.json")) == [], "a cancelled run left a record behind"


@pytest.mark.skipif(os.name != "nt", reason="the flags this pins exist only on Windows")
def test_a_job_is_started_in_a_console_of_its_own_that_has_no_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the flags have to say, named, so the next reader does not have to rediscover it.

    `DETACHED_PROCESS` reads like the careful choice and is the one that opens
    the window: the run it leaves without a console starts a console program of
    its own, and Windows gives that one a console with a window.
    `CREATE_NO_WINDOW` keeps the run out of this service's console just as
    completely and shows nothing.
    """
    options: list[dict[str, Any]] = []

    def popen(command: list[str], **given: Any) -> Any:
        options.append(given)
        return _Started(os.getpid())

    monkeypatch.setattr(jobs_module.subprocess, "Popen", popen)
    queue = JobQueue(tmp_path, slots=0)
    queue.submit(kind="run", name="quiet", user="ada", spec=TINY)

    flags = int(options[0]["creationflags"])
    assert flags & subprocess.CREATE_NO_WINDOW, "the run's console was given a window"
    assert not flags & subprocess.DETACHED_PROCESS, "with no console of its own the run is given a new one, with a window"
    assert flags & subprocess.CREATE_NEW_PROCESS_GROUP, "the run has to be a group of its own to be interrupted alone"


def test_close_stops_scheduling_but_leaves_a_running_job_running(
    tmp_path: Path, queues: Callable[..., JobQueue]
) -> None:
    queue = queues(tmp_path, slots=0)
    job = queue.submit(kind="run", name="long", user="ada", spec=LONG)
    _await_log(queue, job["id"], "... fold")

    queue.close()

    still = queue.get(job["id"])
    assert still["state"] == "running" and process_alive(still["pid"])
    with pytest.raises(EegBenchRefusal):
        queue.submit(kind="run", name="after", user="ada", spec=TINY)
    time.sleep(0.5)
    later = queue.get(job["id"])
    assert later["state"] == "running" and process_alive(later["pid"])


def test_the_queue_may_sit_outside_the_results_directory_and_the_record_still_goes_to_the_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An administrator may keep the queue on another disk; where a job sits says nothing about where its record goes.

    The run is told the results directory rather than working it out from the
    job directory it was given, because with the queue moved there is nothing to
    work out from.
    """
    started = _starts_recorded_instead_of_run(monkeypatch)
    results = tmp_path / "runs"
    elsewhere = tmp_path / "queue"
    queue = JobQueue(results, slots=0, directory=elsewhere)

    job = queue.submit(kind="run", name="far away", user="ada", spec=TINY)

    directory = elsewhere / job["id"]
    assert directory.is_dir() and not (results / "jobs").exists()
    assert started == [job["id"]]
    assert queue.get(job["id"])["name"] == "far away"
    command = jobrun._command(directory, queue.get(job["id"]), progress=False)
    assert command[-2:] == ["--results-dir", str(results)]


def test_a_job_written_before_the_queue_said_where_the_results_go_still_saves_where_it_did(tmp_path: Path) -> None:
    """A job directory from before this round carries no results directory, and still means the one it meant."""
    directory = tmp_path / "jobs" / ("a" * 12)
    assert jobrun._command(directory, {"kind": "run"}, progress=False)[-2:] == ["--results-dir", str(tmp_path)]


def test_an_administrator_cancels_anyones_job_and_a_stranger_still_learns_nothing(tmp_path: Path) -> None:
    """Who may act on a job is handed to the queue, not looked up by it: it is the configuration that says."""
    _write_job(tmp_path, "d" * 12, state="waiting", user="bob")
    queue = JobQueue(tmp_path, slots=0)

    with pytest.raises(EegBenchRefusal) as refusal:
        queue.cancel("d" * 12, "ada")

    assert "bob" not in str(refusal.value), "the refusal told a stranger who owns the job"
    assert queue.get("d" * 12)["state"] == "waiting"
    assert queue.cancel("d" * 12, "ada", admins=("ada",))["state"] == "cancelled"


def test_start_now_gives_a_waiting_job_an_extra_slot_and_refuses_when_there_is_no_slot_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The extra slot is what start now buys, and when it is taken the refusal says what to wait for.

    Nothing is really started here; what the queue decides is under test, so the
    process it would start is a stand-in that records the job it was given.
    """
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)
    running = queue.submit(kind="run", name="first", user="ada", spec=TINY)
    waiting = queue.submit(kind="run", name="second", user="ada", spec=TINY)
    last = queue.submit(kind="run", name="third", user="ada", spec=TINY)
    assert started == [running["id"]]

    jumped = queue.start_now(waiting["id"], "ada")

    assert started == [running["id"], waiting["id"]]
    assert jumped["start_now"] is True

    with pytest.raises(EegBenchRefusal) as refusal:
        queue.start_now(last["id"], "ada")

    assert "every slot is taken" in str(refusal.value)
    assert queue.get(last["id"])["start_now"] is False, "a refused request was written down anyway"
    assert started == [running["id"], waiting["id"]]


def test_jobs_that_all_ask_to_start_now_never_take_more_of_the_machine_than_the_slots_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound is the machine, not the flag: `slots` plus `extra_slots` is the most that ever runs.

    Every job here asks to start now, which is the ordering in which a rule
    that counted the flag rather than the machine let each start-now job free
    the ordinary slot it was standing in, and so start them all.
    """
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=2, extra_slots=1)
    submitted = [queue.submit(kind="run", name=f"hurry{index}", user="ada", spec=TINY, start_now=True)["id"]
                 for index in range(6)]

    for _ in range(4):
        # The page asks for the listing every few seconds, and the listing is what schedules.
        queue.listing()
        assert len(started) <= 3, f"{len(started)} jobs on a machine that runs 2 and keeps 1 extra"

    assert started == submitted[:3]
    waiting = {job["id"] for job in queue.listing()
               if job["state"] == "waiting" and job["id"] not in started}
    assert waiting == set(submitted[3:]), "the jobs beyond the slots did not stay in the queue"


def test_an_ordinary_job_waits_for_the_ordinary_slots_even_when_a_start_now_job_is_the_one_holding_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start-now job in an ordinary slot holds it: the extra slot is what it reaches for when they are full."""
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)
    hurried = queue.submit(kind="run", name="hurried", user="ada", spec=TINY, start_now=True)
    ordinary = queue.submit(kind="run", name="ordinary", user="ada", spec=TINY)
    queue.listing()

    assert started == [hurried["id"]]
    assert queue.get(ordinary["id"])["state"] == "waiting"


def test_the_waiting_job_that_starts_is_the_one_that_was_submitted_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First come, first served, which nothing else in the suite watched: newest first left the suite green.

    The three jobs are written by hand with their submission times an hour
    apart and in an order the directory listing does not give, so what is
    measured is the sort and not the order the directories happen to be read
    in. With one slot and no extra one, exactly the oldest may start.
    """
    started: list[str] = []
    monkeypatch.setattr(JobQueue, "_start", lambda self, job: started.append(str(job["id"])))
    for job_id, submitted in (("b" * 12, "11:00"), ("c" * 12, "12:00"), ("a" * 12, "10:00")):
        _write_job(tmp_path, job_id, state="waiting", submitted_utc=f"2026-09-16T{submitted}:00+00:00")
    queue = JobQueue(tmp_path, slots=1, extra_slots=0)

    queue.listing()

    assert started == ["a" * 12], "the queue started something other than the job that had waited longest"


def test_an_extra_slot_also_goes_to_the_oldest_of_the_jobs_that_asked_for_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The extra slot is not a way round the order: among the jobs that asked, the one that waited longest starts."""
    started: list[str] = []
    monkeypatch.setattr(JobQueue, "_start", lambda self, job: started.append(str(job["id"])))
    _write_job(tmp_path, "d" * 12, state="running", pid=os.getpid(), started_utc="2026-09-16T09:00:00+00:00")
    for job_id, submitted in (("c" * 12, "12:00"), ("a" * 12, "10:00"), ("b" * 12, "11:00")):
        _write_job(tmp_path, job_id, state="waiting", start_now=True,
                   submitted_utc=f"2026-09-16T{submitted}:00+00:00")
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)

    queue.listing()

    assert started == ["a" * 12], "the extra slot went to a job that had waited less than another asking for it"


def test_start_now_is_refused_for_a_job_that_is_not_waiting_and_answers_nothing_for_one_that_is_not_there(
    tmp_path: Path
) -> None:
    _write_job(tmp_path, "b" * 12, state="done", ended_utc="2026-09-16T11:00:00+00:00")
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)

    with pytest.raises(EegBenchRefusal) as refusal:
        queue.start_now("b" * 12, "ada")

    assert "done" in str(refusal.value) and "waiting" in str(refusal.value)
    assert queue.start_now("e" * 12, "ada") is None


def test_start_now_on_someone_elses_job_needs_an_administrator_and_the_refusal_names_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _starts_recorded_instead_of_run(monkeypatch)
    _write_job(tmp_path, "c" * 12, state="waiting", user="bob")
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)

    with pytest.raises(EegBenchRefusal) as refusal:
        queue.start_now("c" * 12, "ada")

    assert "bob" not in str(refusal.value), "the refusal told a stranger who owns the job"
    assert started == []
    assert queue.start_now("c" * 12, "ada", admins=("ada",))["start_now"] is True
    assert started == ["c" * 12]


def test_retention_removes_an_old_finished_job_and_leaves_everything_else_where_it_is(tmp_path: Path) -> None:
    """A job still waiting or running is never old enough, and what the queue did not write is not its to remove."""
    old = _write_job(tmp_path, "a" * 12, state="done", ended_utc="2026-01-01T00:00:00+00:00")
    young = _write_job(tmp_path, "b" * 12, state="done", ended_utc=jobrun.now())
    running = _write_job(tmp_path, "c" * 12, state="running", pid=os.getpid(),
                         started_utc="2026-01-01T00:00:00+00:00")
    waiting = _write_job(tmp_path, "d" * 12, state="waiting", submitted_utc="2026-01-01T00:00:00+00:00")
    stray = tmp_path / "jobs" / "notes from the administrator"
    stray.mkdir()
    (stray / "keep.txt").write_text("not a job directory", encoding="utf-8")
    queue = JobQueue(tmp_path, slots=0)

    removed = queue.remove_old(30)

    assert removed == ["a" * 12]
    assert not old.exists()
    assert young.is_dir() and running.is_dir() and waiting.is_dir()
    assert (stray / "keep.txt").is_file()


def test_retention_counts_the_days_from_when_the_job_ended(tmp_path: Path) -> None:
    moment = datetime.now(timezone.utc)
    over = _write_job(tmp_path, "a" * 12, state="done",
                      ended_utc=(moment - timedelta(days=7, minutes=1)).isoformat(timespec="seconds"))
    under = _write_job(tmp_path, "b" * 12, state="done",
                       ended_utc=(moment - timedelta(days=7) + timedelta(minutes=1)).isoformat(timespec="seconds"))
    queue = JobQueue(tmp_path, slots=0)

    assert queue.remove_old(7) == ["a" * 12]
    assert not over.exists() and under.is_dir()


def test_retention_leaves_a_job_id_directory_the_queue_did_not_write(tmp_path: Path) -> None:
    """The directory name and a finished job file are not evidence the queue made it, and retention deletes.

    A job directory the queue wrote always holds the spec or the sweep it was
    submitted with. One that holds neither was written by something else, under
    a name that happens to read as a job id, and a service that removed it would
    be deleting a stranger's directory on the strength of its name.
    """
    hand_written = _write_job(tmp_path, "f" * 12, spec=False, state="done", ended_utc="2020-01-01T00:00:00+00:00")
    ours = _write_job(tmp_path, "a" * 12, state="done", ended_utc="2020-01-01T00:00:00+00:00")
    queue = JobQueue(tmp_path, slots=0)

    removed = queue.remove_old(1)

    assert removed == ["a" * 12]
    assert hand_written.is_dir() and (hand_written / JOB_FILE).is_file()
    assert not ours.exists()


def test_a_job_name_cannot_write_a_line_of_its_own_into_the_service_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log is one line per entry and the audit lines live in it, so no name may open a second line.

    The routes refuse a name with a control character in it, so this is the
    queue's own half of the same guarantee: whatever name reaches it, the line
    it writes stays one line.
    """
    forged = (
        "pretty\n2026-09-18 00:00:00,000 INFO eegbench.serve: "
        "audit cancel account=ada job=9283c72de737 kind=run at=2026-09-18T00:00:00+00:00"
    )
    _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=0)

    with caplog.at_level(logging.INFO, logger="eegbench.serve"):
        job = queue.submit(kind="run", name=forged, user="carol", spec=dict(TINY))

    queued = [entry.getMessage() for entry in caplog.records if entry.getMessage().startswith("queued ")]
    assert len(queued) == 1, "one submission wrote more than one line"
    assert "\n" not in queued[0] and "\\n" in queued[0], "the break in the name was written as a break"
    assert forged not in queued[0], "the name went into the line as it was sent"
    assert job["name"] == forged, "the name itself was rewritten rather than only the log line"


def test_a_retention_of_no_days_keeps_every_job_and_one_that_cannot_be_dated_is_kept_too(tmp_path: Path) -> None:
    ancient = _write_job(tmp_path, "a" * 12, state="done", ended_utc="2020-01-01T00:00:00+00:00")
    undated = _write_job(tmp_path, "b" * 12, state="done", ended_utc=None)
    queue = JobQueue(tmp_path, slots=0)

    assert queue.remove_old(0) == [], "a retention of no days removed something"
    assert queue.remove_old(1) == ["a" * 12]
    assert ancient.exists() is False and undated.is_dir()


def _write_job(root: Path, job_id: str, *, spec: bool = True, **fields: Any) -> Path:
    """A job directory as the queue writes it, so a reader can be tested without starting a run.

    The queue writes a spec file into every job directory it makes, and
    retention asks for one before it removes anything, so one is written here
    too; `spec=False` is the directory somebody else left under a job-id name.
    """
    directory = root / "jobs" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    job: dict[str, Any] = {
        "id": job_id, "kind": "run", "name": job_id, "user": "ada", "state": "waiting",
        "start_now": False, "submitted_utc": "2026-09-16T10:00:00+00:00", "started_utc": None,
        "ended_utc": None, "pid": None, "exit_code": None, "record": None, "message": "",
        "points_total": 1,
    }
    job.update(fields)
    write_json(directory / JOB_FILE, job)
    if spec:
        (directory / SPEC_FILE).write_text("run:\n  name: written by the queue\n", encoding="utf-8")
    return directory


def _console_windows() -> set[int]:
    """Every console window on this desktop right now, by handle; nothing to count off Windows.

    A window a job opens is opened here, in front of whatever the person is
    doing, so counting what the person would see is the honest measure.
    """
    if os.name != "nt":
        return set()
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    found: set[int] = set()

    def keep(handle: int, _: int) -> bool:
        if user32.IsWindowVisible(handle):
            name = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(handle, name, 64)
            if name.value in CONSOLE_WINDOW_CLASSES:
                found.add(int(handle))
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(keep), 0)
    return found


def _fail_writes_to(name: str, real: Callable[..., None]) -> Callable[..., None]:
    """A write_json that refuses one file name and writes the others, so one failing write can be tested alone."""
    def write(path: Path, payload: Mapping[str, Any], attempts: int = 6) -> None:
        if path.name == name:
            raise PermissionError(13, "the file is held open by another process")
        real(path, payload, attempts)

    return write


def _follow(path: Path, stop: threading.Event, reads: list[str]) -> None:
    """Read the file the way the service's listing does, over and over, until the writing is over.

    The pause is there because Windows refuses a rename while the file is open:
    a reader that never lets go would block the writer rather than test it.
    """
    deadline = time.monotonic() + 30.0
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            reads.append(path.read_text(encoding="utf-8"))
        except OSError:
            pass
        time.sleep(0.003)


def _starts_recorded_instead_of_run(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Write down which jobs the scheduler starts without starting anything; the ids, in the order they went.

    The stand-in answers with this process's own id, which is alive, so a job
    it "started" is not read back as interrupted while the test is still going.
    """
    started: list[str] = []

    def popen(command: list[str], **options: Any) -> Any:
        started.append(Path(command[-1]).name)
        return _Started(os.getpid())

    monkeypatch.setattr(jobs_module.subprocess, "Popen", popen)
    return started


class _Started:
    """What Popen gives back, as far as the queue is concerned: a process id."""

    def __init__(self, pid: int) -> None:
        self.pid = pid


def _spent_pid() -> int:
    """The process id of something that has certainly ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child.wait(timeout=60)
    return child.pid
