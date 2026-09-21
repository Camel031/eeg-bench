"""The service's routes: the page stub, the session, the records payload, and what a submission may carry.

Nothing here starts a run. The submissions are the ones the service refuses,
and every one of them is checked to have left no job directory behind, so the
routes can be tested over what they let through without a process being
started to prove it. The few tests that are about which job the queue would
start put a stand-in in the place of the process, and start nothing either.

The limits are the other half: every one of them is read from the
configuration the service was built with, so each is tested at the number that
is allowed and the next one, which is not.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import synthetic_spec
from eegbench.dashboard import PLACEHOLDER
from eegbench.errors import RecordError
from eegbench.runner import run
from eegbench.serve import app as app_module
from eegbench.serve import jobs as jobs_module
from eegbench.serve.app import SERVICE_FORMAT, Request, ServiceApp
from eegbench.serve.catalog import LOCKED_PATHS
from eegbench.serve.config import ServeConfig
from eegbench.serve.jobs import JobQueue
from eegbench.spec import resolve_spec

JOB_ID = "0f3a91c22b47"
SWEEP_ID = "1a2b3c4d5e6f"


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("serve_records")
    run(resolve_spec(synthetic_spec(seeds={"model": [1]}))).save(directory / "one.json")
    return directory


def _app(results_dir: Path) -> ServiceApp:
    return ServiceApp(results_dir, mode="local", paired_n=50)


def _json(body: bytes) -> Any:
    return json.loads(body.decode("utf-8"))


def _post(app: ServiceApp, path: str, payload: Any, user: str = "ada") -> Any:
    return app.handle(Request("POST", path, user, body=json.dumps(payload).encode("utf-8")))


def _config(results_dir: Path, *, admins: tuple[str, ...] = (), **limits: Any) -> ServeConfig:
    """A configuration as a serve.yaml gives one, with only what a test is about set on it."""
    base = ServeConfig.local(results_dir)
    return replace(base, admins=admins, limits=replace(base.limits, **limits))


def _service(results_dir: Path, *, admins: tuple[str, ...] = (), **limits: Any) -> ServiceApp:
    """A service held to these limits, over a queue that writes a job directory and starts nothing."""
    return ServiceApp(
        results_dir, mode="local", paired_n=50,
        config=_config(results_dir, admins=admins, **limits),
        jobs=_QueueThatWritesButNeverStarts(results_dir),
    )


def _starts_recorded_instead_of_run(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The queue's decisions without a run: what it would start is recorded, and nothing is started.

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


class _Clock:
    """A clock a test moves, in the place of the module the service reads the time of day's passing from."""

    def __init__(self, moment: float) -> None:
        self.moment = moment

    def monotonic(self) -> float:
        return self.moment


def _write_job(
    results_dir: Path,
    job_id: str,
    *,
    kind: str = "run",
    spec: Any = None,
    sweep: Any = None,
    **fields: Any,
) -> Path:
    """A finished job directory written by hand, so nothing here starts a process."""
    directory = results_dir / "jobs" / job_id
    directory.mkdir(parents=True)
    job: dict[str, Any] = {
        "id": job_id, "kind": kind, "name": "from the page", "user": "ada", "state": "done",
        "start_now": False, "submitted_utc": "2026-09-16T10:38:21+00:00",
        "started_utc": "2026-09-16T10:38:22+00:00", "ended_utc": "2026-09-16T10:38:30+00:00",
        "pid": None, "exit_code": 0, "record": "one.json", "message": "", "points_total": 1,
    }
    job.update(fields)
    (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
    if spec is not None:
        (directory / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    if sweep is not None:
        (directory / "sweep.yaml").write_text(yaml.safe_dump(sweep, sort_keys=False), encoding="utf-8")
    return directory


def _stub(body: bytes) -> Any:
    line = next(line.strip() for line in body.decode("utf-8").splitlines() if line.strip().startswith("const DATA = "))
    return json.loads(line[len("const DATA = "):-1])


def test_the_session_names_the_user_the_mode_and_the_directory_and_holds_no_secret(tmp_path: Path) -> None:
    response = _app(tmp_path).handle(Request("GET", "/api/session", "ada"))
    assert response.status == 200 and response.content_type.startswith("application/json")
    session = _json(response.body)
    assert set(session) == {
        "user", "mode", "results_dir", "eegbench", "queue", "admin", "may_start_now", "sweep_points",
    }
    assert (session["user"], session["mode"], session["results_dir"]) == ("ada", "local", str(tmp_path))


def test_the_session_says_what_this_services_queue_would_do_with_start_now(tmp_path: Path) -> None:
    """The page must not offer an action this service ignores, so the service says what its slots mean.

    Local mode runs everything as it is submitted, so asking to start now
    starts nothing sooner; a service with a slot limit is the other answer.
    """
    local = _json(_app(tmp_path).handle(Request("GET", "/api/session", "ada")).body)["queue"]
    assert local == {"slots": 0, "extra_slots": 1, "start_now_starts_sooner": False}

    limited = ServiceApp(tmp_path, mode="local", jobs=JobQueue(tmp_path, slots=2, extra_slots=1))
    assert _json(limited.handle(Request("GET", "/api/session", "ada")).body)["queue"] == {
        "slots": 2, "extra_slots": 1, "start_now_starts_sooner": True,
    }


def test_the_records_are_the_dashboard_payload_over_the_results_directory(saved: Path) -> None:
    payload = _json(_app(saved).handle(Request("GET", "/api/records", "ada")).body)
    assert payload["format"] == "eegbench-dashboard"
    assert [record["file"] for record in payload["records"]] == ["one.json"]
    assert payload["sources"] == [str(saved)]


def test_a_file_that_is_not_a_record_is_listed_and_the_rest_still_load(saved: Path, tmp_path: Path) -> None:
    (tmp_path / "one.json").write_bytes((saved / "one.json").read_bytes())
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    payload = _json(_app(tmp_path).handle(Request("GET", "/api/records", "ada")).body)
    assert len(payload["records"]) == 1
    assert [Path(item["path"]).name for item in payload["unreadable"]] == ["broken.json"]


def test_a_results_directory_that_does_not_exist_yet_has_no_records(tmp_path: Path) -> None:
    response = _app(tmp_path / "not_yet").handle(Request("GET", "/api/records", "ada"))
    assert response.status == 200
    assert _json(response.body)["records"] == []


def test_the_page_is_the_dashboard_filled_with_the_service_stub(tmp_path: Path) -> None:
    response = _app(tmp_path).handle(Request("GET", "/", ""))
    assert response.status == 200 and response.content_type.startswith("text/html")
    assert PLACEHOLDER not in response.body.decode("utf-8")
    assert _stub(response.body) == {"format": SERVICE_FORMAT, "version": 1}


def test_only_the_page_a_link_opens_carries_the_credential(tmp_path: Path) -> None:
    opened = _app(tmp_path).handle(Request("GET", "/", "ada", credential="the-credential"))
    assert _stub(opened.body) == {"format": SERVICE_FORMAT, "version": 1, "credential": "the-credential"}
    assert "credential" not in _stub(_app(tmp_path).handle(Request("GET", "/", "")).body)


@pytest.mark.parametrize(("path", "is_api"), [("/api/nothing", True), ("/nothing", False)])
def test_an_unknown_address_is_404_in_json_under_the_api_and_in_text_elsewhere(
    tmp_path: Path, path: str, is_api: bool
) -> None:
    response = _app(tmp_path).handle(Request("GET", path, "ada"))
    assert response.status == 404
    if is_api:
        assert "nothing is served" in _json(response.body)["error"]
    else:
        assert response.content_type.startswith("text/plain") and b"nothing is served" in response.body


def test_a_route_answers_only_its_own_method(tmp_path: Path) -> None:
    assert _app(tmp_path).handle(Request("POST", "/api/records", "ada")).status == 404


def test_a_refusal_while_reading_records_is_422_with_its_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(paths: object) -> object:
        raise RecordError("the directory went away")

    monkeypatch.setattr(app_module, "collect_records", refuse)
    response = _app(tmp_path).handle(Request("GET", "/api/records", "ada"))
    assert response.status == 422
    assert _json(response.body)["error"] == "refused: the directory went away"


def test_a_results_directory_that_became_a_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "runs"
    target.write_text("", encoding="utf-8")
    response = _app(target).handle(Request("GET", "/api/records", "ada"))
    assert response.status == 422 and "is a file" in _json(response.body)["error"]


def test_a_defect_is_500_without_its_details_and_the_traceback_goes_to_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(paths: object) -> object:
        raise RuntimeError("a defect")

    monkeypatch.setattr(app_module, "collect_records", broken)
    with caplog.at_level(logging.ERROR, logger="eegbench.serve"):
        response = _app(tmp_path).handle(Request("GET", "/api/records", "ada"))
    text = response.body.decode("utf-8")
    assert response.status == 500
    assert "Traceback" not in text and "a defect" not in text
    assert any(entry.exc_info and "a defect" in str(entry.exc_info[1]) for entry in caplog.records)


def test_the_page_script_recognises_the_service_stub(tmp_path: Path) -> None:
    html = _app(tmp_path).handle(Request("GET", "/", "ada")).body.decode("utf-8")
    assert f'const SERVICE_FORMAT = "{SERVICE_FORMAT}";' in html


def test_the_page_turns_only_a_stamp_with_an_offset_into_the_viewers_time(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, so the page's time formatting cannot be run")
    html = _app(tmp_path).handle(Request("GET", "/", "ada")).body.decode("utf-8")
    source = html[html.index("function pad2("):html.index("function stampParts(")]
    shown = {
        "2026-09-15T10:00:00+00:00": "2026-09-15 15:30:00 UTC+05:30",
        "2026-09-15 10:00:00.5-07:00": "2026-09-15 22:30:00 UTC+05:30",
        "12": "12",
        "run 12": "run 12",
        "2026-09-15T10:00:00": "2026-09-15T10:00:00",
        "2026-09-15": "2026-09-15",
    }
    script = source + "\nprocess.stdout.write(JSON.stringify(" + json.dumps(list(shown)) + ".map(fmtTime)));\n"
    result = subprocess.run(
        [node, "-"], input=script, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "TZ": "Asia/Kolkata"}, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert dict(zip(shown, json.loads(result.stdout))) == shown


def test_a_submission_that_extends_a_file_on_this_machine_is_refused_the_way_a_check_is(tmp_path: Path) -> None:
    """A spec may not name a file for the service to read: the run would take in whatever that file holds.

    The check route refused this from the first day; the submit route is what
    actually starts a run, so it is the one that has to refuse it, with and
    without axes, before a job directory exists.
    """
    results = tmp_path / "results"
    outside = tmp_path / "secret.yaml"
    outside.write_text(yaml.safe_dump({"model": {"id": "taken_from_outside"}}), encoding="utf-8")
    body: dict[str, Any] = {"spec": {"extends": str(outside), **synthetic_spec(seeds={"model": [1]})},
                            "name": "from the page"}
    app = _app(results)

    answers = {
        "check": _post(app, "/api/check", body),
        "run": _post(app, "/api/jobs", body),
        "sweep": _post(app, "/api/jobs", {**body, "axes": [{"path": "model.n_estimators", "values": [5, 7]}]}),
    }

    for what, response in answers.items():
        assert response.status == 422, what
        assert "extends" in _json(response.body)["error"], what
    assert not (results / "jobs").exists(), "a refused submission wrote a job directory"


@pytest.mark.parametrize("locked", sorted(LOCKED_PATHS))
def test_a_submission_that_sets_a_field_the_service_sets_itself_is_refused(tmp_path: Path, locked: str) -> None:
    """Where a run caches, where it saves and where it looks for data are the service's to decide."""
    results = tmp_path / "results"
    section, field = locked.split(".", 1)
    spec = synthetic_spec(seeds={"model": [1]})
    spec[section] = {**spec.get(section, {}), field: str(tmp_path / "far" / "away")}
    app = _app(results)

    for route in ("/api/check", "/api/jobs"):
        response = _post(app, route, {"spec": spec, "name": "from the page"})
        assert response.status == 422, route
        assert locked in _json(response.body)["error"], route
    assert not (tmp_path / "far").exists()
    assert not (results / "jobs").exists()


def test_a_submission_over_the_point_limit_is_refused_with_the_message_the_check_gives(tmp_path: Path) -> None:
    """The limit is the service's, not the page's confirm: a submission that never asked is held to it too."""
    results = tmp_path / "results"
    body = {
        "spec": synthetic_spec(seeds={"model": [1]}),
        "axes": [
            {"path": "model.n_estimators", "values": list(range(5, 65))},
            {"path": "smoother.alpha", "values": [n / 100 for n in range(1, 61)]},
        ],
        "name": "far too many",
    }
    app = _app(results)

    checked = _json(_post(app, "/api/check", body).body)
    assert (checked["points_total"], checked["over_limit"]) == (3600, True)

    response = _post(app, "/api/jobs", body)

    assert response.status == 422
    assert _json(response.body)["error"] == f"refused: {checked['message']}"
    assert not (results / "jobs").exists()


def test_a_submission_the_gate_admits_is_the_spec_the_job_directory_gets(tmp_path: Path) -> None:
    """What passes the gate is what is written down, whatever else the request body carried."""
    results = tmp_path / "results"
    spec = synthetic_spec(seeds={"model": [1]})
    app = ServiceApp(results, mode="local", jobs=_QueueThatWritesButNeverStarts(results))

    response = _post(app, "/api/jobs", {"spec": spec, "name": "quiet one"})

    assert response.status == 202
    written = yaml.safe_load((results / "jobs" / _json(response.body)["job"]["id"] / "spec.yaml").read_text("utf-8"))
    assert "extends" not in written
    assert not any(field in written.get("execution", {}) for field in ("cache_dir", "results_dir", "data_roots"))
    assert written["dataset"] == spec["dataset"] and written["run"]["name"] == "quiet one"


class _QueueThatWritesButNeverStarts(JobQueue):
    """A queue that writes the job directory and starts nothing, so a submission can be read without a run."""

    def _schedule(self, jobs: Any = None) -> None:
        return None


def test_a_run_jobs_spec_is_read_back_from_its_job_directory(tmp_path: Path) -> None:
    spec = synthetic_spec(seeds={"model": [1]})
    _write_job(tmp_path, JOB_ID, spec=spec)
    response = _post(_app(tmp_path), "/api/jobs/spec", {"id": JOB_ID})
    assert response.status == 200 and response.content_type.startswith("application/json")
    answer = _json(response.body)
    assert answer == {"id": JOB_ID, "kind": "run", "spec": spec, "sweep": None}


def test_a_sweep_job_carries_its_sweep_and_the_base_spec_beside_it(tmp_path: Path) -> None:
    spec = synthetic_spec(seeds={"model": [1]})
    sweep = {"spec": "spec.yaml", "mode": "product", "axes": {"model.n_estimators": [5, 7]}}
    _write_job(tmp_path, SWEEP_ID, kind="sweep", spec=spec, sweep=sweep)
    answer = _json(_post(_app(tmp_path), "/api/jobs/spec", {"id": SWEEP_ID}).body)
    assert answer["id"] == SWEEP_ID and answer["kind"] == "sweep"
    assert answer["spec"] == spec and answer["sweep"] == sweep


def test_a_sweep_that_was_submitted_without_a_base_spec_answers_with_no_spec(tmp_path: Path) -> None:
    sweep = {"mode": "product", "axes": {"model.n_estimators": [5, 7]}}
    _write_job(tmp_path, SWEEP_ID, kind="sweep", sweep=sweep)
    answer = _json(_post(_app(tmp_path), "/api/jobs/spec", {"id": SWEEP_ID}).body)
    assert answer["spec"] is None and answer["sweep"] == sweep


def test_the_listing_stays_light_and_leaves_the_spec_to_its_own_route(tmp_path: Path) -> None:
    _write_job(tmp_path, JOB_ID, spec=synthetic_spec(seeds={"model": [1]}))
    listed = _json(_app(tmp_path).handle(Request("GET", "/api/jobs", "ada")).body)["jobs"]
    assert [job["id"] for job in listed] == [JOB_ID]
    assert "spec" not in listed[0] and "sweep" not in listed[0]


def test_asking_for_the_spec_of_a_job_that_is_not_there_is_404(tmp_path: Path) -> None:
    _write_job(tmp_path, JOB_ID, spec=synthetic_spec(seeds={"model": [1]}))
    response = _post(_app(tmp_path), "/api/jobs/spec", {"id": "ffffffffffff"})
    assert response.status == 404 and _json(response.body)["error"] == "no run has that id"


@pytest.mark.parametrize("job_id", [
    "..", "../..", "..\\..", "../secrets", "0f3a91c22b47/..", "", None,
    "C:/Windows/System32", "/etc/passwd", "%2e%2e%2f%2e%2e", "..%5c..", "0f3a91c22b4\x00",
    "\uff10f3a91c22b47", "0F3A91C22B47", "0f3a91c22b47 ", " 0f3a91c22b47", "0f3a91c22b47/spec.yaml",
    "0f3a91c22b47.", "../" * 500, "a" * 10_000, 12, True, ["0f3a91c22b47"], {"id": "0f3a91c22b47"},
])
def test_an_id_that_tries_to_leave_the_jobs_directory_is_refused_and_reads_nothing(
    tmp_path: Path, job_id: Any
) -> None:
    """A job directory is named by 12 hex characters; anything else never reaches the file system.

    Every route that takes an id answers the same way to all of these, so
    nothing is learnt from the shape of the answer either.
    """
    (tmp_path / "jobs").mkdir()
    for directory in (tmp_path, tmp_path / "jobs"):
        (directory / "job.json").write_text(json.dumps({"id": "x", "kind": "run", "state": "done"}), encoding="utf-8")
        (directory / "spec.yaml").write_text(yaml.safe_dump({"secret": "not the page's"}), encoding="utf-8")
        (directory / "run.log").write_text("a line from somewhere else\n", encoding="utf-8")
    app = _app(tmp_path)
    for route in ("/api/jobs/spec", "/api/jobs/log", "/api/jobs/cancel", "/api/jobs/start-now"):
        response = _post(app, route, {"id": job_id})
        assert response.status == 404, route
        assert _json(response.body)["error"] == "no run has that id", route
        assert b"secret" not in response.body and b"somewhere else" not in response.body, route


def test_only_the_id_of_a_request_body_names_a_job_and_nothing_else_in_it_is_a_path(tmp_path: Path) -> None:
    """A request body may carry anything it likes; the routes read the id and follow nothing else."""
    spec = synthetic_spec(seeds={"model": [1]})
    _write_job(tmp_path, JOB_ID, spec=spec)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "spec.yaml").write_text(yaml.safe_dump({"secret": "not the page's"}), encoding="utf-8")
    (outside / "run.log").write_text("a line from somewhere else\n", encoding="utf-8")
    body = {
        "id": JOB_ID,
        "path": str(outside / "spec.yaml"),
        "directory": str(outside),
        "file": "../outside/run.log",
        "jobs_dir": str(outside),
        "results_dir": str(outside),
    }
    app = _app(tmp_path)

    answer = _json(_post(app, "/api/jobs/spec", body).body)
    tail = _json(_post(app, "/api/jobs/log", body).body)

    assert answer == {"id": JOB_ID, "kind": "run", "spec": spec, "sweep": None}
    assert (tail["id"], tail["log"]) == (JOB_ID, "")


def test_a_jobs_spec_answer_is_json_a_browser_can_read(tmp_path: Path) -> None:
    """Nothing in a job directory may reach the page as NaN or Infinity, which JSON cannot carry."""
    _write_job(tmp_path, JOB_ID, spec=synthetic_spec(seeds={"model": [1]}))
    answer = _json(_post(_app(tmp_path), "/api/jobs/spec", {"id": JOB_ID}).body)
    assert json.dumps(answer, allow_nan=False)


def test_a_spec_yaml_that_cannot_be_sent_as_json_is_refused_with_the_file_named(tmp_path: Path) -> None:
    directory = _write_job(tmp_path, JOB_ID, spec=synthetic_spec(seeds={"model": [1]}))
    (directory / "spec.yaml").write_text("model:\n  n_estimators: .inf\n", encoding="utf-8")
    response = _post(_app(tmp_path), "/api/jobs/spec", {"id": JOB_ID})
    assert response.status == 422
    assert "spec.yaml" in _json(response.body)["error"]


def test_a_jobs_spec_route_answers_only_a_post(tmp_path: Path) -> None:
    _write_job(tmp_path, JOB_ID, spec=synthetic_spec(seeds={"model": [1]}))
    assert _app(tmp_path).handle(Request("GET", "/api/jobs/spec", "ada")).status == 404


def test_the_point_limit_is_the_one_the_configuration_names_and_not_a_constant(tmp_path: Path) -> None:
    """A service that shares a machine sets its own point limit, and both spec routes are held to it."""
    results = tmp_path / "results"
    spec = synthetic_spec(seeds={"model": [1]})
    app = _service(results, sweep_points=4)

    allowed = {"spec": spec, "axes": [{"path": "model.n_estimators", "values": [5, 7, 9, 11]}], "name": "four"}
    over = {"spec": spec, "axes": [{"path": "model.n_estimators", "values": [5, 7, 9, 11, 13]}], "name": "five"}

    assert _json(_post(app, "/api/check", allowed).body)["limit"] == 4
    admitted = _post(app, "/api/jobs", allowed)
    assert admitted.status == 202

    reported = _json(_post(app, "/api/check", over).body)
    assert (reported["points_total"], reported["over_limit"], reported["limit"]) == (5, True, 4)
    refused = _post(app, "/api/jobs", over)
    assert refused.status == 422 and "the limit is 4" in _json(refused.body)["error"]
    assert [path.name for path in (results / "jobs").iterdir()] == [_json(admitted.body)["job"]["id"]]


@pytest.mark.parametrize(
    ("n_jobs", "allowed"),
    [(1, True), (4, True), (5, False), (-1, False), (4.0, True), (8.0, False), (-1.0, False)],
)
def test_a_spec_may_not_ask_for_more_processors_than_this_service_allows(
    tmp_path: Path, n_jobs: float, allowed: bool
) -> None:
    """-1 means every processor on the machine, which under a cap is over it whatever the number is.

    A decimal point does not change what a run takes. The spec layer reads an
    integral float as the whole number it spells, so `8.0` is eight processors
    and `-1.0` is every processor on the machine; a limit that looked at the
    JSON type instead of at the value let both of those through, and only
    `-1` and `8` were ever judged.
    """
    results = tmp_path / "results"
    spec = {**synthetic_spec(seeds={"model": [1]}), "execution": {"n_jobs": n_jobs}}
    app = _service(results, n_jobs=4)

    answers = {route: _post(app, route, {"spec": spec, "name": "how many"})
               for route in ("/api/check", "/api/jobs")}

    for route, response in answers.items():
        if allowed:
            assert response.status in (200, 202), (route, response.body)
        else:
            assert response.status == 422, route
            assert "execution.n_jobs" in _json(response.body)["error"], route
    if not allowed:
        assert not (results / "jobs").exists(), "a refused submission wrote a job directory"


def test_a_number_written_with_a_decimal_point_is_judged_as_the_whole_number_it_spells(tmp_path: Path) -> None:
    """The refusal says both the value that was written and the value the service is holding it to."""
    results = tmp_path / "results"
    app = _service(results, n_jobs=2)

    over = _post(app, "/api/jobs", {"spec": {**synthetic_spec(seeds={"model": [1]}),
                                             "execution": {"n_jobs": 8.0}}, "name": "eight"})
    everything = _post(app, "/api/jobs", {"spec": {**synthetic_spec(seeds={"model": [1]}),
                                                   "execution": {"n_jobs": -1.0}}, "name": "all of them"})

    assert over.status == 422 and everything.status == 422
    assert _json(over.body)["error"] == (
        "refused: execution.n_jobs of 8.0, which this service holds to the int 8, "
        "is more than this service allows; lower it to 2 or less"
    )
    assert _json(everything.body)["error"] == (
        "refused: execution.n_jobs of -1.0, which this service holds to the int -1, "
        "asks for every processor on this machine, and this service allows up to 2; name a number from 1 to 2"
    )
    assert not (results / "jobs").exists()


@pytest.mark.parametrize(
    ("execution", "named"),
    [
        ({"n_jobs": "64"}, "execution.n_jobs must be an integer"),
        ({"n_jobs": 2.5}, "execution.n_jobs must be an integer"),
        ({"device": 7}, "execution.device must be a string"),
        ({"n_jobs": 0}, "execution.n_jobs may not be 0"),
        ({"sockets": 4}, "section 'execution' does not declare execution.sockets"),
    ],
)
def test_an_execution_value_the_pipeline_would_refuse_is_refused_here_rather_than_queued(
    tmp_path: Path, execution: dict[str, Any], named: str
) -> None:
    """A value the run cannot use is not work to queue; the service refuses what the spec layer would refuse.

    Letting it through meant the person watched a job reach the queue, start
    and end as Refused for a reason the service already knew at the gate. The
    words are the spec layer's own, so the answer does not depend on which
    layer happened to say it.
    """
    results = tmp_path / "results"
    spec = {**synthetic_spec(seeds={"model": [1]}), "execution": execution}
    app = _service(results, n_jobs=4, devices=("cpu",))

    for route in ("/api/check", "/api/jobs"):
        response = _post(app, route, {"spec": spec, "name": "wrongly written"})
        assert response.status == 422, (route, response.body)
        assert named in _json(response.body)["error"], (route, response.body)
    assert not (results / "jobs").exists(), "a refused submission wrote a job directory"


def test_a_run_section_that_is_not_a_mapping_is_refused_and_not_answered_with_a_traceback(tmp_path: Path) -> None:
    """The name is read before anything resolves the spec, so the shape of that section is checked there too."""
    response = _post(_service(tmp_path / "results"), "/api/jobs", {"spec": {"run": "just a name"}})
    assert response.status == 422
    assert "section 'run' must be a mapping" in _json(response.body)["error"]


@pytest.mark.parametrize(
    ("execution", "how"),
    [(None, "no execution section at all"), ({"device": "cpu"}, "an execution section without n_jobs")],
)
def test_a_spec_that_leaves_n_jobs_out_is_held_to_the_cap_the_default_would_break(
    tmp_path: Path, execution: dict[str, Any] | None, how: str
) -> None:
    """Leaving the field out is not asking for less: the run gets the schema default, which is every processor.

    A limit judged on what the request mentions is no limit at all, because the
    most natural way to write the spec, saying nothing about execution, is also
    the way past it.
    """
    results = tmp_path / "results"
    spec = {key: value for key, value in synthetic_spec(seeds={"model": [1]}).items() if key != "execution"}
    if execution is not None:
        spec["execution"] = execution
    assert resolve_spec(spec).sections["execution"]["n_jobs"] == -1, "the default this test is about is not -1"
    app = _service(results, n_jobs=4)

    for route in ("/api/check", "/api/jobs"):
        response = _post(app, route, {"spec": spec, "name": how})
        assert response.status == 422, (route, how)
        error = _json(response.body)["error"]
        assert "execution.n_jobs" in error and "default" in error, (route, error)
    assert not (results / "jobs").exists(), "a submission that went past the cap wrote a job directory"

    within = {**spec, "execution": {**(execution or {}), "n_jobs": 4}}
    assert _post(app, "/api/jobs", {"spec": within, "name": how}).status == 202


def test_a_spec_that_leaves_the_device_out_is_held_to_the_devices_this_service_runs_on(tmp_path: Path) -> None:
    """The same rule for the other execution field: the default is what the machine would really be asked for."""
    results = tmp_path / "results"
    spec = {key: value for key, value in synthetic_spec(seeds={"model": [1]}).items() if key != "execution"}
    assert resolve_spec(spec).sections["execution"]["device"] == "cpu"

    response = _post(_service(results, devices=("cuda",)), "/api/jobs", {"spec": spec, "name": "on what"})

    assert response.status == 422
    error = _json(response.body)["error"]
    assert "execution.device" in error and "default" in error and "cuda" in error
    named = {**spec, "execution": {"device": "cuda"}}
    assert _post(_service(results, devices=("cuda",)), "/api/jobs", {"spec": named, "name": "there"}).status == 202


def test_with_no_cap_a_spec_may_still_ask_for_every_processor(tmp_path: Path) -> None:
    """The default is no cap at all, which is what one person on their own machine gets."""
    results = tmp_path / "results"
    spec = {**synthetic_spec(seeds={"model": [1]}), "execution": {"n_jobs": -1}}
    assert _post(_service(results), "/api/jobs", {"spec": spec, "name": "all of them"}).status == 202


def test_the_service_refuses_a_spec_over_the_cap_rather_than_lowering_it(tmp_path: Path) -> None:
    """A service that quietly lowered n_jobs would publish a record of a spec it did not run."""
    results = tmp_path / "results"
    app = _service(results, n_jobs=4)
    spec = {**synthetic_spec(seeds={"model": [1]}), "execution": {"n_jobs": 4}}

    answer = _post(app, "/api/jobs", {"spec": spec, "name": "as asked"})

    written = yaml.safe_load((results / "jobs" / _json(answer.body)["job"]["id"] / "spec.yaml").read_text("utf-8"))
    assert written["execution"]["n_jobs"] == 4, "the service changed what it was sent"


def test_the_example_the_page_starts_from_fits_the_cap_this_service_holds_people_to(tmp_path: Path) -> None:
    """The example asks for every processor, which a capped service will not run, so it is offered at the cap."""
    plain = _json(_service(tmp_path).handle(Request("GET", "/api/catalog", "ada")).body)["example"]
    capped = _json(_service(tmp_path, n_jobs=4).handle(Request("GET", "/api/catalog", "ada")).body)["example"]
    assert plain["execution"]["n_jobs"] == -1
    assert capped["execution"]["n_jobs"] == 4
    assert capped["dataset"] == plain["dataset"], "the example changed in more than the cap"


@pytest.mark.parametrize(("device", "allowed"), [("cpu", True), ("cuda", False)])
def test_a_spec_may_only_name_a_device_this_service_runs_on(tmp_path: Path, device: str, allowed: bool) -> None:
    results = tmp_path / "results"
    spec = {**synthetic_spec(seeds={"model": [1]}), "execution": {"device": device}}
    app = _service(results, devices=("cpu",))

    response = _post(app, "/api/jobs", {"spec": spec, "name": "on what"})

    if allowed:
        assert response.status == 202
    else:
        assert response.status == 422
        error = _json(response.body)["error"]
        assert "execution.device" in error and "cpu" in error
        assert not (results / "jobs").exists()


def test_with_no_device_list_a_spec_may_name_any_device(tmp_path: Path) -> None:
    spec = {**synthetic_spec(seeds={"model": [1]}), "execution": {"device": "cuda"}}
    assert _post(_service(tmp_path / "results"), "/api/jobs", {"spec": spec, "name": "anywhere"}).status == 202


@pytest.mark.parametrize("lines", [1e400, -1e400, "many", None, [], {}])
def test_a_line_count_the_route_does_not_expect_falls_back_rather_than_failing(tmp_path: Path, lines: Any) -> None:
    """A body a route does not expect is refused or ignored, never answered with a 500 and a traceback.

    `1e400` is the case this is about: JSON carries it, Python reads it as
    infinity, and `int()` of infinity raises OverflowError, which is neither
    TypeError nor ValueError. It reached the generic handler, so one request
    put a traceback in the service log, which is where an administrator reads
    the audit lines.
    """
    directory = _write_job(tmp_path, JOB_ID)
    (directory / "run.log").write_text("".join(f"line {number}\n" for number in range(300)), encoding="utf-8")

    response = _post(_app(tmp_path), "/api/jobs/log", {"id": JOB_ID, "lines": lines})

    assert response.status == 200, response.body
    answer = _json(response.body)
    assert answer["id"] == JOB_ID
    assert answer["log"].splitlines()[0] == "line 100", "the default of 200 lines was not used"
    assert answer["log"].count("\n") == 199


def test_the_log_route_defaults_to_two_hundred_lines_when_the_body_does_not_ask(tmp_path: Path) -> None:
    """The page always asks for 200, so nothing else pins the number the route falls back to."""
    directory = _write_job(tmp_path, JOB_ID)
    (directory / "run.log").write_text("".join(f"line {number}\n" for number in range(300)), encoding="utf-8")
    answer = _json(_post(_app(tmp_path), "/api/jobs/log", {"id": JOB_ID}).body)
    assert answer["log"].splitlines()[0] == "line 100" and answer["log"].count("\n") == 199


def test_the_catalog_says_which_datasets_this_service_can_run_and_why_the_others_are_not(tmp_path: Path) -> None:
    """The page is told the same thing the gate will decide, so it never offers what will be refused."""
    answer = _json(_service(tmp_path).handle(Request("GET", "/api/catalog", "ada")).body)
    datasets = {component["id"]: component
                for section in answer["sections"] if section["name"] == "dataset"
                for component in section["components"]}

    assert datasets["synthetic"]["runnable"] is True and datasets["synthetic"]["why_not"] is None
    assert datasets["seed"]["runnable"] is False
    assert "no data root" in datasets["seed"]["why_not"]
    assert "synthetic" in datasets["seed"]["why_not"], "the page is not told what it may offer instead"


def test_a_submission_of_a_run_the_results_directory_already_holds_is_refused(tmp_path: Path) -> None:
    """The design says a run the shared folder already has is reused, not run again; now a single run is too.

    A sweep skipped the points it already had, but a single run was queued, run
    again and saved beside the record it matched, a moment after the check had
    told the person the record was already saved. The check is the one that was
    right, so the submission is refused and the record it matched is named.
    """
    results = tmp_path / "results"
    results.mkdir()
    spec = {**synthetic_spec(seeds={"model": [1]}), "run": {"name": "once is enough"}}
    run(resolve_spec(spec)).save(results / "one.json")
    app = _service(results)

    checked = _json(_post(app, "/api/check", {"spec": spec, "name": "once is enough"}).body)
    response = _post(app, "/api/jobs", {"spec": spec, "name": "once is enough"})

    assert checked["counts"] == {"runnable": 0, "exists": 1, "refused": 0}
    assert response.status == 422
    error = _json(response.body)["error"]
    assert "already" in error and "one.json" in error, error
    assert not (results / "jobs").exists(), "a refused submission wrote a job directory"

    under_another_name = _post(app, "/api/jobs", {"spec": spec, "name": "a different question"})
    assert under_another_name.status == 202, "the remedy the refusal names does not work"


def test_a_sweep_with_one_point_left_to_run_is_queued_and_one_with_none_is_not(tmp_path: Path) -> None:
    """Reuse is skipping the points that are there, not refusing the submission that carries them."""
    results = tmp_path / "results"
    results.mkdir()
    spec = {**synthetic_spec(seeds={"model": [1]}), "run": {"name": "swept"}}
    for estimators in (5, 7):
        point = {**spec, "model": {**spec["model"], "n_estimators": estimators}}
        run(resolve_spec(point)).save(results / f"point_{estimators}.json")
    app = _service(results)
    body: dict[str, Any] = {"spec": spec, "name": "swept", "axes": [{"path": "model.n_estimators", "values": []}]}

    body["axes"][0]["values"] = [5, 7]
    nothing_new = _post(app, "/api/jobs", body)
    body["axes"][0]["values"] = [5, 7, 9]
    something_new = _post(app, "/api/jobs", body)

    assert nothing_new.status == 422 and "all 2 of these points" in _json(nothing_new.body)["error"]
    assert something_new.status == 202, something_new.body
    assert _json(something_new.body)["job"]["points_total"] == 3


def test_a_check_and_a_submission_of_one_body_agree_on_the_run_they_are_talking_about(tmp_path: Path) -> None:
    """The run's name is part of what identifies a run, so a check that left it out judged another run.

    A sweep cannot vary the name, so this is the one field where the check
    route and the submit route read from two different places in the body: the
    check used to resolve the spec as written and the submission wrote the
    payload's name into it first.
    """
    results = tmp_path / "results"
    results.mkdir()
    named = {**synthetic_spec(seeds={"model": [1]}), "run": {"name": "the name in the payload"}}
    run(resolve_spec(named)).save(results / "one.json")
    app = _service(results)
    body = {"spec": {**named, "run": {"name": "the name in the spec"}}, "name": "the name in the payload"}

    checked = _json(_post(app, "/api/check", body).body)

    assert checked["points"][0]["status"] == "exists", "the check judged a run the submission would not have saved"
    assert checked["points"][0]["name"] == "the name in the payload"
    assert _post(app, "/api/jobs", body).status == 422, "the submission did not agree with its own check"


def test_a_dataset_this_service_cannot_run_is_refused_at_both_spec_routes(tmp_path: Path) -> None:
    """Only the run used to refuse SEED, with a message naming two remedies the page cannot carry out."""
    results = tmp_path / "results"
    spec = {**synthetic_spec(seeds={"model": [1]}), "dataset": {"id": "seed"}}
    app = _service(results)

    for route in ("/api/check", "/api/jobs"):
        response = _post(app, route, {"spec": spec, "name": "on seed"})
        assert response.status == 422, route
        error = _json(response.body)["error"]
        assert "dataset 'seed'" in error and "ask an administrator" in error, route
        assert "--data-root seed=" not in error, "the refusal repeats a remedy the page cannot carry out"
    assert not (results / "jobs").exists()


def test_an_administrator_cancels_another_accounts_job_and_a_stranger_is_refused_without_the_owner(
    tmp_path: Path
) -> None:
    """Who may act on a job is the configuration's answer, and a refusal never says whose job it is."""
    _write_job(tmp_path, JOB_ID, state="waiting", user="bob", ended_utc=None,
               started_utc=None, record=None, exit_code=None)

    stranger = _post(_service(tmp_path), "/api/jobs/cancel", {"id": JOB_ID}, user="ada")
    assert stranger.status == 422
    assert "bob" not in _json(stranger.body)["error"]

    administrator = _post(_service(tmp_path, admins=("ada",)), "/api/jobs/cancel", {"id": JOB_ID}, user="ada")
    assert administrator.status == 200
    assert _json(administrator.body)["job"]["state"] == "cancelled"


def test_anyone_the_service_admits_may_read_any_jobs_spec_and_log(tmp_path: Path) -> None:
    """Reading is open, as the design says: only cancelling and starting now belong to the owner."""
    spec = synthetic_spec(seeds={"model": [1]})
    directory = _write_job(tmp_path, JOB_ID, spec=spec, user="ada")
    (directory / "run.log").write_text("a line ada's run wrote\n", encoding="utf-8")
    app = _service(tmp_path)

    assert _json(_post(app, "/api/jobs/spec", {"id": JOB_ID}, user="bob").body)["spec"] == spec
    assert "a line ada's run wrote" in _json(_post(app, "/api/jobs/log", {"id": JOB_ID}, user="bob").body)["log"]


def test_start_now_takes_an_extra_slot_and_answers_with_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)
    app = ServiceApp(tmp_path, mode="local", config=_config(tmp_path, slots=1, extra_slots=1), jobs=queue)
    running = _json(_post(app, "/api/jobs", {"spec": synthetic_spec(seeds={"model": [1]}), "name": "first"}).body)
    waiting = _json(_post(app, "/api/jobs", {"spec": synthetic_spec(seeds={"model": [2]}), "name": "second"}).body)
    assert started == [running["job"]["id"]]

    response = _post(app, "/api/jobs/start-now", {"id": waiting["job"]["id"]})

    assert response.status == 200 and response.content_type.startswith("application/json")
    assert _json(response.body)["job"]["id"] == waiting["job"]["id"]
    assert _json(response.body)["job"]["start_now"] is True
    assert started == [running["job"]["id"], waiting["job"]["id"]]


def test_start_now_is_refused_with_something_a_person_can_act_on_when_no_extra_slot_is_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=1, extra_slots=0)
    app = ServiceApp(tmp_path, mode="local", config=_config(tmp_path, slots=1, extra_slots=0), jobs=queue)
    _post(app, "/api/jobs", {"spec": synthetic_spec(seeds={"model": [1]}), "name": "first"})
    waiting = _json(_post(app, "/api/jobs", {"spec": synthetic_spec(seeds={"model": [2]}), "name": "second"}).body)

    response = _post(app, "/api/jobs/start-now", {"id": waiting["job"]["id"]})

    assert response.status == 422
    error = _json(response.body)["error"]
    assert "every slot is taken" in error and "starts when one of them ends" in error
    assert len(started) == 1 and queue.get(waiting["job"]["id"])["state"] == "waiting"


def test_the_routes_never_put_more_jobs_on_the_machine_than_this_services_slots_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound holds where the page reaches it: submits that all ask to start now, and the polling between them.

    The page asks for the listing every few seconds, and that listing is what
    schedules, so the poll goes between the submits here as it does there.
    """
    started = _starts_recorded_instead_of_run(monkeypatch)
    queue = JobQueue(tmp_path, slots=1, extra_slots=1)
    app = ServiceApp(tmp_path, mode="server", config=_config(tmp_path, slots=1, extra_slots=1), jobs=queue)
    hurried: list[str] = []

    for index in range(4):
        body = {"spec": synthetic_spec(seeds={"model": [index + 1]}), "name": f"hurry{index}", "start_now": True}
        response = _post(app, "/api/jobs", body)
        assert response.status == 202
        hurried.append(_json(response.body)["job"]["id"])
        app.handle(Request("GET", "/api/jobs", "ada"))
        assert len(started) <= 2, f"{len(started)} jobs on a service that runs 1 and keeps 1 extra"

    refused = _post(app, "/api/jobs/start-now", {"id": hurried[-1]})

    assert refused.status == 422 and "every slot is taken" in _json(refused.body)["error"]
    assert len(started) == 2
    listing = _json(app.handle(Request("GET", "/api/jobs", "ada")).body)["jobs"]
    held = {job["id"] for job in listing if job["state"] == "waiting" and job["id"] not in started}
    assert held == set(hurried) - set(started), "a job beyond the slots was neither started nor left waiting"


def test_start_now_is_refused_for_a_job_that_is_not_waiting(tmp_path: Path) -> None:
    _write_job(tmp_path, JOB_ID)

    response = _post(_service(tmp_path), "/api/jobs/start-now", {"id": JOB_ID})

    assert response.status == 422
    assert "done" in _json(response.body)["error"]


def test_only_the_accounts_the_configuration_names_may_start_a_job_now(tmp_path: Path) -> None:
    """An empty list is everyone, a named list is those accounts, and an administrator is never held out."""
    _write_job(tmp_path, JOB_ID, state="waiting", user="ada", ended_utc=None, started_utc=None,
               record=None, exit_code=None)

    refused = _post(_service(tmp_path, start_now_accounts=("bob",)), "/api/jobs/start-now", {"id": JOB_ID},
                    user="ada")
    assert refused.status == 422
    assert "extra slots" in _json(refused.body)["error"]

    allowed = _post(_service(tmp_path, start_now_accounts=("ada",)), "/api/jobs/start-now", {"id": JOB_ID},
                    user="ada")
    assert allowed.status == 200

    _write_job(tmp_path, SWEEP_ID, state="waiting", user="bob", ended_utc=None, started_utc=None,
               record=None, exit_code=None)
    administrator = _service(tmp_path, admins=("ada",), start_now_accounts=("bob",))
    assert _post(administrator, "/api/jobs/start-now", {"id": SWEEP_ID}, user="ada").status == 200


def test_a_submission_that_asks_to_start_now_is_refused_for_an_account_that_may_not(tmp_path: Path) -> None:
    """The submission is refused, not quietly queued as an ordinary one: it is not the service's to change."""
    results = tmp_path / "results"
    app = _service(results, start_now_accounts=("bob",))
    body = {"spec": synthetic_spec(seeds={"model": [1]}), "name": "in a hurry", "start_now": True}

    response = _post(app, "/api/jobs", body, user="ada")

    assert response.status == 422 and "extra slots" in _json(response.body)["error"]
    assert not (results / "jobs").exists()
    assert _post(app, "/api/jobs", {**body, "start_now": False}, user="ada").status == 202


def test_old_finished_jobs_are_removed_when_the_service_starts_and_nothing_else_is(tmp_path: Path) -> None:
    """Retention is the administrator's number, and only a finished job directory is ever old enough."""
    long_ago = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat(timespec="seconds")
    written = synthetic_spec(seeds={"model": [1]})
    old = _write_job(tmp_path, "a" * 12, spec=written, ended_utc=long_ago)
    young = _write_job(tmp_path, "b" * 12, spec=written,
                       ended_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    running = _write_job(tmp_path, "c" * 12, spec=written, state="running", pid=os.getpid(),
                         started_utc=long_ago, ended_utc=None)
    by_hand = _write_job(tmp_path, "d" * 12, ended_utc=long_ago)  # a job-id name, but no spec the queue wrote
    stray = tmp_path / "jobs" / "somebody elses directory"
    stray.mkdir(parents=True)
    (stray / "keep.txt").write_text("not a job directory", encoding="utf-8")

    _service(tmp_path, job_days=30)

    assert not old.exists()
    assert young.is_dir() and running.is_dir() and by_hand.is_dir() and (stray / "keep.txt").is_file()


def test_a_service_with_no_retention_keeps_every_job_for_ever(tmp_path: Path) -> None:
    long_ago = (datetime.now(timezone.utc) - timedelta(days=4000)).isoformat(timespec="seconds")
    ancient = _write_job(tmp_path, "a" * 12, ended_utc=long_ago)

    app = _service(tmp_path)
    app.handle(Request("GET", "/api/jobs", "ada"))

    assert ancient.is_dir(), "a service with job_days 0 removed a job directory"


def test_every_submit_cancel_and_start_now_leaves_one_audit_line_naming_the_account(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The service log is where an administrator reads who asked for what, and when."""
    results = tmp_path / "results"
    app = _service(results, admins=("ada",))
    spec = synthetic_spec(seeds={"model": [1]})

    with caplog.at_level(logging.INFO, logger="eegbench.serve"):
        submitted = _json(_post(app, "/api/jobs", {"spec": spec, "name": "audited"}, user="bob").body)["job"]
        _post(app, "/api/jobs/start-now", {"id": submitted["id"]}, user="ada")
        _post(app, "/api/jobs/cancel", {"id": submitted["id"]}, user="ada")

    lines = [entry.getMessage() for entry in caplog.records if entry.getMessage().startswith("audit ")]
    assert [line.split()[1] for line in lines] == ["submit", "start-now", "cancel"]
    assert [line for line in lines if "account=bob" in line] == [lines[0]]
    assert all(f"job={submitted['id']}" in line and "kind=run" in line for line in lines)
    assert all(datetime.fromisoformat(line.split("at=")[1]).tzinfo is not None for line in lines)


def test_a_name_holding_a_line_break_cannot_write_an_audit_line_of_its_own(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The service log is the only record of who asked this service for what, and its lines are one line each.

    The shape of an audit line is not a secret, so a name carrying a line break
    and the text of one would put a line in that record that reads exactly like
    somebody else's cancel. The name is refused, and nothing the request sent
    reaches the log as a line of its own.
    """
    results = tmp_path / "results"
    app = _service(results)
    spec = synthetic_spec(seeds={"model": [1]})
    forged = (
        "pretty\n2026-09-18 00:00:00,000 INFO eegbench.serve: "
        "audit cancel account=ada job=9283c72de737 kind=run at=2026-09-18T00:00:00+00:00"
    )

    with caplog.at_level(logging.INFO, logger="eegbench.serve"):
        response = _post(app, "/api/jobs", {"spec": spec, "name": forged}, user="carol")

    assert response.status == 422 and "control character" in _json(response.body)["error"]
    assert not (results / "jobs").exists(), "a refused name still wrote a job directory"
    written = [entry.getMessage() for entry in caplog.records]
    assert not any("\n" in line for line in written), "a request wrote a second line into the service log"
    assert not any(line.startswith("audit cancel") for line in written)


def test_a_name_longer_than_a_line_is_refused_and_an_ordinary_one_is_kept_as_sent(tmp_path: Path) -> None:
    """A name is one line of text of a length, and what is within that is stored exactly as it was sent."""
    results = tmp_path / "results"
    app = _service(results)
    spec = synthetic_spec(seeds={"model": [1]})

    too_long = _post(app, "/api/jobs", {"spec": spec, "name": "n" * (app_module.NAME_LIMIT + 1)})
    assert too_long.status == 422 and str(app_module.NAME_LIMIT) in _json(too_long.body)["error"]

    kept = "a run's name, with punctuation: 100% fine"
    answer = _post(app, "/api/jobs", {"spec": spec, "name": kept})
    assert answer.status == 202 and _json(answer.body)["job"]["name"] == kept


def test_the_retention_sweep_runs_at_the_start_and_then_once_a_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rhythm the configuration promises: at startup, and not again until a day of serving has passed."""
    swept: list[int] = []
    monkeypatch.setattr(jobs_module.JobQueue, "remove_old", lambda self, days: swept.append(days) or [])
    clock = _Clock(1000.0)
    monkeypatch.setattr(app_module, "time", clock)

    app = _service(tmp_path, job_days=30)
    assert swept == [30], "the sweep did not run when the service started"

    clock.moment += app_module.RETENTION_SECONDS - 1
    app.handle(Request("GET", "/api/jobs", "ada"))
    app.handle(Request("GET", "/api/jobs", "ada"))
    assert swept == [30], "the sweep ran again within the day"

    clock.moment += 2
    app.handle(Request("GET", "/api/jobs", "ada"))
    assert swept == [30, 30], "the sweep did not run again after a day"


def test_the_session_says_whether_this_account_administers_the_service_and_may_start_now(tmp_path: Path) -> None:
    """The page tells the truth in either mode by asking, rather than by guessing from the mode."""
    app = _service(tmp_path, admins=("ada",), start_now_accounts=("ada",), sweep_points=40)

    ada = _json(app.handle(Request("GET", "/api/session", "ada")).body)
    bob = _json(app.handle(Request("GET", "/api/session", "bob")).body)

    assert (ada["admin"], ada["may_start_now"], ada["sweep_points"]) == (True, True, 40)
    assert (bob["admin"], bob["may_start_now"]) == (False, False)
    everyone = _json(_service(tmp_path).handle(Request("GET", "/api/session", "bob")).body)
    assert (everyone["admin"], everyone["may_start_now"]) == (False, True)
