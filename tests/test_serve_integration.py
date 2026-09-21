"""The service end to end: a real socket, a real run, and a cancel that leaves nothing behind.

Every request here goes over the port the service binds, carrying the session
credential and the Origin a browser would send, so what is tested is the whole
way from the page's request to the record on disk. Two experiments are started:
the smallest synthetic one that still goes through the pipeline, which is waited
for and whose record is compared with the one `eegbench run` writes for the same
spec, and one long enough to still be working when it is cancelled. Both are
waited for before their service closes, so no run outlives this file, and every
wait gives up after DEADLINE seconds rather than hanging the suite.
"""
from __future__ import annotations

import http.client
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

import pytest
import yaml

from conftest import synthetic_spec
from eegbench.serve.jobrun import END_STATES, process_alive
from eegbench.serve.security import SESSION_HEADER
from eegbench.serve.transport import LocalService

# The smallest experiment that still goes through the whole pipeline: it finishes in about a second.
TINY: dict[str, Any] = synthetic_spec(
    dataset={"n_subjects": 2, "n_sessions": 2, "n_trials": 2, "epochs_per_trial": 4,
             "n_channels": 8, "n_classes": 3},
    protocol={"id": "within_subject_cross_session"},
    task={"id": "classification"},
    model={"id": "random_forest", "n_estimators": 5},
    seeds={"model": [42]},
    run={"name": "integration_tiny"},
)
# Many model seeds, so the run is certainly still working when the cancel reaches it.
LONG: dict[str, Any] = synthetic_spec(
    dataset={"n_subjects": 2, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 4,
             "n_channels": 8, "n_classes": 3},
    protocol={"id": "within_subject_cross_session"},
    task={"id": "classification"},
    model={"id": "random_forest", "n_estimators": 100},
    seeds={"model": list(range(300))},
    run={"name": "integration_long"},
)

DEADLINE = 90.0
TEARDOWN_DEADLINE = 60.0
PAUSE = 0.1
CHANGING_ROUTES = ("/api/check", "/api/jobs", "/api/jobs/cancel", "/api/jobs/log")


def _origin(service: LocalService) -> str:
    """The Origin the service's own page sends with everything that changes something."""
    return f"http://127.0.0.1:{service.port}"


def _request(
    port: int,
    target: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, bytes]:
    """One request over the socket, with the Host header a browser addresses this service by."""
    sent = dict(headers or {})
    if body is not None:
        sent.setdefault("Content-Length", str(len(body)))
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.putrequest(method, target, skip_host=True, skip_accept_encoding=True)
        for name, value in {"Host": f"127.0.0.1:{port}", **sent}.items():
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _sign_in(service: LocalService) -> str:
    """Open the one-time link as a browser would and return the credential the page carries."""
    status, body = _request(service.port, f"/?code={service.access.code}")
    assert status == 200, body
    prefix = "const DATA = "
    line = next(text.strip() for text in body.decode("utf-8").splitlines() if text.strip().startswith(prefix))
    credential = json.loads(line[len(prefix):-1])["credential"]
    return str(credential)


def _get(service: LocalService, path: str, credential: str | None) -> tuple[int, Any]:
    """A read the page makes: the credential, and no Origin, which a read does not need."""
    headers = {} if credential is None else {SESSION_HEADER: credential}
    status, body = _request(service.port, path, headers=headers)
    return status, json.loads(body.decode("utf-8"))


def _post(
    service: LocalService,
    path: str,
    payload: Mapping[str, Any],
    *,
    credential: str | None,
    origin: str | None,
) -> tuple[int, Any]:
    """A request that changes something: JSON, the credential, and the Origin, either left out."""
    headers = {"Content-Type": "application/json"}
    if credential is not None:
        headers[SESSION_HEADER] = credential
    if origin is not None:
        headers["Origin"] = origin
    body = json.dumps(payload).encode("utf-8")
    status, answer = _request(service.port, path, method="POST", headers=headers, body=body)
    return status, json.loads(answer.decode("utf-8"))


def _listing(service: LocalService, credential: str) -> dict[str, dict[str, Any]]:
    """Every job the queue page would show, by id."""
    status, payload = _get(service, "/api/jobs", credential)
    assert status == 200, payload
    return {str(job["id"]): job for job in payload["jobs"]}


def _state_of(service: LocalService, credential: str, job_id: str) -> str:
    job = _listing(service, credential).get(job_id)
    return "no such job" if job is None else str(job.get("state"))


def _await_state(
    service: LocalService, credential: str, job_id: str, states: set[str], limit: float = DEADLINE
) -> dict[str, Any]:
    """Poll the listing the way the page does until this job reaches one of these states."""
    deadline = time.monotonic() + limit
    job: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        job = _listing(service, credential).get(job_id)
        if job is not None and job.get("state") in states:
            return job
        time.sleep(PAUSE)
    state = "no such job" if job is None else str(job.get("state"))
    raise AssertionError(
        f"job {job_id} was still {state} after {limit} seconds; it never reached one of {sorted(states)}"
    )


def _await_log(
    service: LocalService, credential: str, job_id: str, text: str, limit: float = DEADLINE
) -> str:
    """Poll the log route until the run has written this much: proof the run itself is under way."""
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        status, payload = _post(
            service, "/api/jobs/log", {"id": job_id, "lines": 200},
            credential=credential, origin=_origin(service),
        )
        assert status == 200, payload
        tail = str(payload["log"])
        if text in tail:
            return tail
        time.sleep(PAUSE)
    raise AssertionError(
        f"job {job_id} never wrote {text!r} to its log within {limit} seconds; "
        f"it is {_state_of(service, credential, job_id)}"
    )


def _await_gone(pid: Any, limit: float = 30.0) -> None:
    """Wait for the job's own process to go: it writes the end state and only then leaves."""
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if not process_alive(pid):
            return
        time.sleep(PAUSE)
    raise AssertionError(f"process {pid} was still running {limit} seconds after the job ended")


def _stop_everything(service: LocalService, credential: str) -> None:
    """Leave no run behind, whatever the test did."""
    deadline = time.monotonic() + TEARDOWN_DEADLINE
    try:
        for job in _listing(service, credential).values():
            if job.get("state") not in END_STATES:
                _post(service, "/api/jobs/cancel", {"id": job["id"]},
                      credential=credential, origin=_origin(service))
        while time.monotonic() < deadline:
            jobs = _listing(service, credential).values()
            if all(job.get("state") in END_STATES for job in jobs):
                for job in jobs:
                    _await_gone(job.get("pid"), limit=max(1.0, deadline - time.monotonic()))
                return
            time.sleep(PAUSE)
    except Exception:  # teardown never fails a test over a job that has already ended
        pass


def _record_of(results: Path, job: Mapping[str, Any]) -> dict[str, Any]:
    """The record file the job says it saved, read back from the results directory."""
    payload = json.loads((results / str(job["record"])).read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The whole flow the page walks, once, over one socket: catalog, check, submit, listing, log."""
    root = tmp_path_factory.mktemp("serve_integration_flow")
    results = root / "results"
    with LocalService(results, user="ada") as service:
        service.start()
        credential = _sign_in(service)
        origin = _origin(service)
        answered: dict[str, Any] = {
            "results": results,
            "service": service,
            "credential": credential,
            "catalog": _get(service, "/api/catalog", credential),
            "check": _post(service, "/api/check", {"spec": TINY}, credential=credential, origin=origin),
        }
        submitted = _post(service, "/api/jobs", {"spec": TINY}, credential=credential, origin=origin)
        job_id = str(submitted[1]["job"]["id"])
        answered["submitted"] = submitted
        answered["job_id"] = job_id
        answered["queued"] = _listing(service, credential)
        answered["ended"] = _await_state(service, credential, job_id, set(END_STATES))
        answered["log"] = _post(
            service, "/api/jobs/log", {"id": job_id, "lines": 200}, credential=credential, origin=origin
        )
        try:
            yield answered
        finally:
            _stop_everything(service, credential)


@pytest.fixture(scope="module")
def cancelled(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """One run long enough to be cancelled while it is working, on a results directory of its own."""
    root = tmp_path_factory.mktemp("serve_integration_cancel")
    results = root / "results"
    with LocalService(results, user="ada") as service:
        service.start()
        credential = _sign_in(service)
        origin = _origin(service)
        status, payload = _post(
            service, "/api/jobs", {"spec": LONG, "name": "long one"}, credential=credential, origin=origin
        )
        assert status == 202, payload
        job_id = str(payload["job"]["id"])
        _await_log(service, credential, job_id, "... fold")
        running = _await_state(service, credential, job_id, {"running"})
        answered_cancel = _post(
            service, "/api/jobs/cancel", {"id": job_id}, credential=credential, origin=origin
        )
        ended = _await_state(service, credential, job_id, set(END_STATES))
        _await_gone(ended.get("pid"))
        log = _post(
            service, "/api/jobs/log", {"id": job_id, "lines": 200}, credential=credential, origin=origin
        )
        try:
            yield {
                "results": results,
                "job_id": job_id,
                "running": running,
                "cancel": answered_cancel,
                "ended": ended,
                "log": log,
            }
        finally:
            _stop_everything(service, credential)


def test_a_run_submitted_over_the_socket_reaches_done_and_its_record_lands_in_the_results_directory(
    flow: dict[str, Any]
) -> None:
    status, payload = flow["submitted"]
    assert (status, payload["job"]["state"]) == (202, "waiting"), payload
    assert payload["job"]["name"] == "integration_tiny" and payload["job"]["user"] == "ada"

    job = flow["ended"]

    assert (job["state"], job["exit_code"]) == ("done", 0), job["message"]
    assert job["started_utc"] is not None and job["ended_utc"] is not None
    record = flow["results"] / str(job["record"])
    assert record.is_file() and record.suffix == ".json"
    assert record.name in {path.name for path in flow["results"].glob("*.json")}


def test_the_record_the_service_wrote_carries_the_fingerprint_eegbench_run_gives_the_same_spec(
    flow: dict[str, Any], tmp_path: Path
) -> None:
    """The point of the service: what it runs is the same experiment, not merely a similar one."""
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(yaml.safe_dump(TINY, sort_keys=False, allow_unicode=False), encoding="utf-8")
    direct = tmp_path / "direct"

    finished = subprocess.run(
        [sys.executable, "-m", "eegbench.cli", "run", str(spec_file), "--results-dir", str(direct)],
        capture_output=True, text=True, timeout=DEADLINE,
    )

    assert finished.returncode == 0, finished.stdout + finished.stderr
    [written] = sorted(direct.glob("*.json"))
    alone = json.loads(written.read_text(encoding="utf-8"))["fingerprint"]
    served = _record_of(flow["results"], flow["ended"])["fingerprint"]
    assert (served["run"], served["experiment"]) == (alone["run"], alone["experiment"])
    assert served == alone
    assert written.name == str(flow["ended"]["record"])


def test_cancelling_a_running_job_ends_cancelled_and_its_log_records_the_interruption(
    cancelled: dict[str, Any]
) -> None:
    status, payload = cancelled["cancel"]
    assert status == 200 and payload["job"]["id"] == cancelled["job_id"], payload
    assert cancelled["running"]["state"] == "running"

    job = cancelled["ended"]

    assert job["state"] == "cancelled", job["message"]
    assert job["message"] == "cancelled" and job["ended_utc"] is not None
    assert "interrupted" in str(cancelled["log"][1]["log"])


def test_a_cancelled_run_leaves_no_record_and_no_half_written_record_behind(
    cancelled: dict[str, Any]
) -> None:
    results: Path = cancelled["results"]

    assert cancelled["ended"]["record"] is None
    assert list(results.glob("*.json")) == []
    assert list(results.glob("*.json.tmp*")) == [], "a record was left half written"
    left = sorted(path.name for path in results.iterdir() if path.is_file())
    assert all(name.endswith(".log") for name in left), left


def test_the_catalog_the_page_builds_its_form_from_arrives_over_the_socket(flow: dict[str, Any]) -> None:
    status, payload = flow["catalog"]

    assert status == 200, payload
    names = [str(section["name"]) for section in payload["sections"]]
    assert {"dataset", "protocol", "task", "model", "features", "seeds", "execution"} <= set(names)
    assert len(names) == len(set(names))
    for section in payload["sections"]:
        assert section.get("components") or section.get("fields"), section["name"]
    assert payload["example"]["dataset"]["id"] == "synthetic"


def test_the_check_answers_that_the_point_is_runnable_before_anything_is_submitted(
    flow: dict[str, Any]
) -> None:
    status, payload = flow["check"]

    assert status == 200, payload
    assert payload["points_total"] == 1 and payload["over_limit"] is False
    assert payload["counts"] == {"runnable": 1, "exists": 0, "refused": 0}
    [point] = payload["points"]
    assert (point["status"], point["reason"], point["record"]) == ("runnable", None, None)
    assert point["name"] == "integration_tiny" and point["group"]


def test_the_queue_page_sees_the_job_and_reads_back_what_the_run_wrote(flow: dict[str, Any]) -> None:
    job_id = flow["job_id"]

    assert job_id in flow["queued"], sorted(flow["queued"])
    assert flow["queued"][job_id]["name"] == "integration_tiny"
    status, payload = flow["log"]
    assert (status, payload["id"]) == (200, job_id)
    lines = str(payload["log"]).splitlines()
    assert any(line.startswith("saved") for line in lines), lines[-5:]
    assert any("fold" in line for line in lines), lines[-5:]


@pytest.mark.parametrize("path", CHANGING_ROUTES)
def test_a_request_that_changes_something_is_refused_without_this_service_s_own_origin(
    flow: dict[str, Any], path: str
) -> None:
    """A page on another site can send a form post; it may not make this service act on one."""
    service: LocalService = flow["service"]
    credential: str = flow["credential"]
    payload = {"spec": TINY, "id": flow["job_id"]}
    foreign = ("http://evil.example", f"http://127.0.0.1:{service.port + 1}", "null")

    for origin in (None, *foreign):
        status, answered = _post(service, path, payload, credential=credential, origin=origin)
        assert status == 403, (origin, status, answered)
        assert "own page" in answered["error"], answered

    assert set(_listing(service, credential)) == {flow["job_id"]}
    assert _listing(service, credential)[flow["job_id"]]["state"] == "done"


@pytest.mark.parametrize("path", CHANGING_ROUTES)
def test_a_request_without_the_session_credential_is_refused_however_it_is_addressed(
    flow: dict[str, Any], path: str
) -> None:
    service: LocalService = flow["service"]
    payload = {"spec": TINY, "id": flow["job_id"]}

    status, answered = _post(service, path, payload, credential=None, origin=_origin(service))

    assert status == 401, answered
    assert "not signed in" in answered["error"], answered
    assert set(_listing(service, flow["credential"])) == {flow["job_id"]}


@pytest.mark.parametrize("path", ["/api/catalog", "/api/jobs"])
def test_a_read_without_the_session_credential_is_refused_too(flow: dict[str, Any], path: str) -> None:
    status, answered = _get(flow["service"], path, None)

    assert status == 401, answered
    assert "not signed in" in answered["error"], answered
