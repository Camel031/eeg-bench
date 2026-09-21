"""Both doors over a real socket: the port local mode binds, and the connections server mode answers.

Local mode is tested end to end over 127.0.0.1, as before. Server mode needs a
Unix socket with peer credentials, which this Python has neither of on Windows,
so what runs there is everything that does not need the kernel to name an
account: the handler itself over a socket pair, which is the same handler a
real connection reaches, the refusal written to a connection over the handler
cap, and the wiring that hands the channel the cap and that refusal. The rest
is skipped with "peer credentials need Linux" and named in the report.

The request deadline and the handler cap are tested over real sockets with
bounded waits: a client that trickles its body, a client that stops in the
middle of its headers, and a connection that arrives while the cap is full.
"""
from __future__ import annotations

import getpass
import http.client
import json
import logging
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import pytest

from conftest import synthetic_spec
from eegbench.errors import EegBenchRefusal
from eegbench.runner import run
from eegbench.serve import channel
from eegbench.serve import transport as transport_module
from eegbench.serve.config import ServeConfig, ServeLimits
from eegbench.serve.security import SESSION_HEADER
from eegbench.serve.transport import BODY_LIMIT, HOST, MAX_HANDLERS, LocalService, ServerService, refuse_over_cap
from eegbench.spec import resolve_spec

needs_linux = pytest.mark.skipif(sys.platform == "win32", reason="peer credentials need Linux")
WAIT = 15.0


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("transport_records")
    run(resolve_spec(synthetic_spec(seeds={"model": [1]}))).save(directory / "one.json")
    return directory


def _request(
    port: int, target: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: bytes | None = None
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.putrequest(method, target, skip_host=True, skip_accept_encoding=True)
        for name, value in {"Host": f"127.0.0.1:{port}", **(headers or {})}.items():
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, {name.lower(): value for name, value in response.getheaders()}, response.read()
    finally:
        connection.close()


def _sign_in(service: LocalService) -> str:
    """Open the one-time link as a browser would and return the credential the page carries."""
    status, headers, body = _request(service.port, f"/?code={service.access.code}")
    assert status == 200 and "set-cookie" not in headers
    line = next(line.strip() for line in body.decode("utf-8").splitlines() if line.strip().startswith("const DATA = "))
    return json.loads(line[len("const DATA = "):-1])["credential"]


def test_a_signed_in_browser_reads_the_page_and_the_records(saved: Path) -> None:
    with LocalService(saved, paired_n=50, user="ada") as service:
        service.start()
        credential = _sign_in(service)
        status, headers, body = _request(service.port, "/api/records", headers={SESSION_HEADER: credential})
        assert status == 200 and headers["content-type"].startswith("application/json")
        assert [record["file"] for record in json.loads(body)["records"]] == ["one.json"]
        status, _, body = _request(service.port, "/")
        assert status == 200 and b'"format":"eegbench-service"' in body and b'"credential"' not in body


def test_every_answer_is_private_cannot_be_framed_and_sets_no_cookie(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        link = f"/?code={service.access.code}"
        for target in ("/", link, link, "/api/session"):
            _, headers, _ = _request(service.port, target)
            assert headers["cache-control"] == "no-store"
            assert headers["x-frame-options"] == "DENY"
            assert headers["x-content-type-options"] == "nosniff"
            assert headers["referrer-policy"] == "no-referrer"
            assert "set-cookie" not in headers


def test_a_request_under_another_host_name_is_refused_over_the_socket(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        headers = {"Host": f"rebound.example:{service.port}", SESSION_HEADER: _sign_in(service)}
        status, _, body = _request(service.port, "/api/session", headers=headers)
        assert status == 403 and b"127.0.0.1" in body


@pytest.mark.parametrize("method", ["HEAD", "PUT", "DELETE", "OPTIONS", "PATCH"])
def test_every_method_meets_the_host_check_and_the_security_headers_first(tmp_path: Path, method: str) -> None:
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        headers = {"Host": f"rebound.example:{service.port}"}
        status, answered, body = _request(service.port, "/api/records", method=method, headers=headers)
        assert status == 403 and answered["x-frame-options"] == "DENY"
        assert (body == b"") if method == "HEAD" else (b"127.0.0.1" in body)


def test_a_head_answer_carries_the_headers_but_no_body(tmp_path: Path) -> None:
    # read from a raw socket, because http.client never reads a body after HEAD
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        with socket.create_connection(("127.0.0.1", service.port), timeout=10) as raw:
            raw.sendall(f"HEAD /api/records HTTP/1.0\r\nHost: rebound.example:{service.port}\r\n\r\n".encode("ascii"))
            answer = b""
            while chunk := raw.recv(65536):
                answer += chunk
    head, _, body = answer.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 403") and b"X-Frame-Options: DENY" in head
    assert body == b""


def test_a_request_with_two_host_headers_is_refused(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        connection = http.client.HTTPConnection("127.0.0.1", service.port, timeout=60)
        try:
            connection.putrequest("GET", "/api/session", skip_host=True, skip_accept_encoding=True)
            connection.putheader("Host", f"127.0.0.1:{service.port}")
            connection.putheader("Host", f"rebound.example:{service.port}")
            connection.endheaders()
            assert connection.getresponse().status == 400
        finally:
            connection.close()


@pytest.mark.parametrize(("host", "status"), [("127.0.0.1", 400), ("rebound.example", 403)])
def test_a_target_that_is_not_a_path_is_answered_not_dropped(tmp_path: Path, host: str, status: int) -> None:
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        answered, _, _ = _request(service.port, "http://[/?code=x", headers={"Host": f"{host}:{service.port}"})
        assert answered == status


def test_the_service_listens_on_the_loopback_address_only(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as service:
        assert service._server.socket.getsockname()[0] == "127.0.0.1"
        assert service.url.startswith(f"http://127.0.0.1:{service.port}/?code=")


def test_a_port_in_use_is_refused(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as first:
        with pytest.raises(EegBenchRefusal, match=f"port {first.port}"):
            LocalService(tmp_path, port=first.port, user="ada")


def test_a_results_directory_that_is_a_file_is_refused_before_binding(tmp_path: Path) -> None:
    target = tmp_path / "runs"
    target.write_text("", encoding="utf-8")
    with pytest.raises(EegBenchRefusal, match="is a file"):
        LocalService(target, user="ada")


def test_a_body_over_the_limit_is_refused_before_it_arrives(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        headers = {
            SESSION_HEADER: _sign_in(service),
            "Origin": f"http://127.0.0.1:{service.port}",
            "Content-Length": "2000000",
        }
        status, _, body = _request(service.port, "/api/anything", method="POST", headers=headers)
        assert status == 413 and b"at most" in body


@pytest.mark.parametrize(("signed_in", "status"), [(True, 413), (False, 401)])
def test_a_refusal_reaches_a_client_that_really_sends_the_body(tmp_path: Path, signed_in: bool, status: int) -> None:
    # larger than the socket buffers, so closing with the body unread would reset the connection
    body = bytes(8 * BODY_LIMIT)
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        headers = {"Origin": f"http://127.0.0.1:{service.port}", "Content-Length": str(len(body))}
        if signed_in:
            headers[SESSION_HEADER] = _sign_in(service)
        for _ in range(5):
            answered, _, _ = _request(service.port, "/api/anything", method="POST", headers=headers, body=body)
            assert answered == status


@pytest.mark.parametrize(("signed_in", "status"), [(True, 411), (False, 401)])
def test_a_chunked_body_is_refused_and_the_refusal_arrives(tmp_path: Path, signed_in: bool, status: int) -> None:
    payload = bytes(8 * BODY_LIMIT)
    chunked = f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n"
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        headers = {"Origin": f"http://127.0.0.1:{service.port}", "Transfer-Encoding": "chunked"}
        if signed_in:
            headers[SESSION_HEADER] = _sign_in(service)
        for _ in range(3):
            answered, _, _ = _request(service.port, "/api/anything", method="POST", headers=headers, body=chunked)
            assert answered == status


def test_a_connection_that_sends_nothing_is_closed_after_the_handler_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert transport_module._Handler.timeout == transport_module.HANDLER_TIMEOUT == 30.0
    monkeypatch.setattr(transport_module._Handler, "timeout", 0.5)
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        with socket.create_connection(("127.0.0.1", service.port), timeout=10) as idle:
            started = time.monotonic()
            assert idle.recv(1024) == b""
            assert time.monotonic() - started < 8


def test_after_close_a_connection_accepted_earlier_gets_no_answer(tmp_path: Path) -> None:
    service = LocalService(tmp_path, user="ada")
    service.start()
    credential = _sign_in(service)
    with socket.create_connection(("127.0.0.1", service.port), timeout=10) as early:
        time.sleep(0.5)
        service.close()
        request = f"GET /api/session HTTP/1.0\r\nHost: 127.0.0.1:{service.port}\r\n{SESSION_HEADER}: {credential}\r\n\r\n"
        try:
            early.sendall(request.encode("ascii"))
            answer = early.recv(4096)
        except OSError:
            answer = b""
    assert b"200" not in answer


@pytest.mark.parametrize(
    ("error", "level"),
    [
        (ConnectionResetError("reset by the browser"), logging.DEBUG),
        (TimeoutError("timed out"), logging.DEBUG),
        (RuntimeError("a defect"), logging.ERROR),
    ],
)
def test_a_closed_or_timed_out_connection_is_logged_quietly_and_a_defect_with_its_traceback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception, level: int
) -> None:
    with LocalService(tmp_path, user="ada") as service, caplog.at_level(logging.DEBUG, logger="eegbench.serve"):
        caplog.clear()
        try:
            raise error
        except Exception:
            service._server.handle_error(None, ("127.0.0.1", 50000))
        # only what handle_error wrote: closing the service logs to the same logger a moment later
        entries = [entry for entry in caplog.records if entry.name == "eegbench.serve"]
    [entry] = entries
    assert entry.levelno == level
    assert (entry.exc_info is not None) == (level == logging.ERROR)


def test_request_log_lines_leave_out_query_strings_and_escape_control_characters(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="eegbench.serve"):
        with LocalService(tmp_path, user="ada") as service:
            service.start()
            code = service.access.code
            # under a foreign Host the code stays valid, so that log line must not carry it either
            _request(service.port, f"/?%63ode={code}", headers={"Host": f"rebound.example:{service.port}"})
            for target in (f"/?x=1;code={code}", f"/?x=1&code={code}", f"/?code={code}"):
                _request(service.port, target)
            # a request line http.client would not send: a query with a space or a quote, and one with an escape
            lines = (f"GET /?\tcode={code} HTTP/1.0", f'GET /?a="&code={code} HTTP/1.0', "GET /note\x1b[31m HTTP/1.0")
            for line in lines:
                with socket.create_connection(("127.0.0.1", service.port), timeout=10) as raw:
                    raw.sendall(f"{line}\r\nHost: 127.0.0.1:{service.port}\r\n\r\n".encode("latin-1"))
                    raw.recv(4096)
    logged = "\n".join(entry.getMessage() for entry in caplog.records)
    assert code not in logged and logged.count("?...") >= 6
    assert "\x1b" not in logged and "\\x1b" in logged


def _read_all(connection: socket.socket) -> bytes:
    """Everything the service answered, up to the end of the connection, within a bounded wait."""
    connection.settimeout(WAIT)
    answer = b""
    while chunk := connection.recv(65536):
        answer += chunk
    return answer


def _parsed(answer: bytes) -> tuple[int, dict[str, str], bytes]:
    head, _, body = answer.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    headers = {name.lower(): value for name, value in (line.split(": ", 1) for line in lines[1:] if ": " in line)}
    return int(lines[0].split()[1]), headers, body


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("the service did not reach the expected state in time")


def test_the_whole_request_must_arrive_within_the_request_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert transport_module.REQUEST_DEADLINE == 60.0
    monkeypatch.setattr(transport_module, "REQUEST_DEADLINE", 0.5)
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        head = (
            f"POST /api/check HTTP/1.0\r\nHost: {HOST}:{service.port}\r\n"
            f"Origin: http://{HOST}:{service.port}\r\n{SESSION_HEADER}: {_sign_in(service)}\r\n"
            "Content-Length: 100\r\n\r\n"
        )
        with socket.create_connection((HOST, service.port), timeout=WAIT) as trickle:
            trickle.sendall(head.encode("ascii") + b"{}")  # two bytes of the hundred, then nothing
            started = time.monotonic()
            status, headers, body = _parsed(_read_all(trickle))
            waited = time.monotonic() - started
    assert status == 408 and b"within" in body
    assert headers["x-frame-options"] == "DENY" and headers["cache-control"] == "no-store"
    assert waited < transport_module.HANDLER_TIMEOUT / 2  # the deadline answered, not the per-read timeout


def test_a_request_that_stops_inside_its_headers_is_closed_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transport_module, "REQUEST_DEADLINE", 0.5)
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        with socket.create_connection((HOST, service.port), timeout=WAIT) as stalled:
            # the request line and one header, but never the blank line that ends them
            stalled.sendall(f"GET /api/session HTTP/1.0\r\nHost: {HOST}:{service.port}\r\n".encode("ascii"))
            started = time.monotonic()
            answer = _read_all(stalled)
            waited = time.monotonic() - started
    assert answer == b""  # nothing was parsed, so there is no request version to answer in
    assert waited < transport_module.HANDLER_TIMEOUT / 2


def test_a_connection_over_the_handler_cap_is_refused_instead_of_given_a_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transport_module, "MAX_HANDLERS", 1)
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        with socket.create_connection((HOST, service.port), timeout=WAIT) as holding:
            _until(lambda: service._server.active_handlers == 1)
            with socket.create_connection((HOST, service.port), timeout=WAIT) as over:
                over.sendall(f"GET /api/session HTTP/1.0\r\nHost: {HOST}:{service.port}\r\n\r\n".encode("ascii"))
                status, headers, body = _parsed(_read_all(over))
                assert service._server.active_handlers == 1  # the refused connection never became a handler
            assert service._server.active_handlers == 1  # and the one being answered was left alone
    assert status == 503 and b"already answering" in body
    assert headers["x-frame-options"] == "DENY" and headers["content-type"].startswith("application/json")


def test_the_busy_refusal_is_json_the_page_can_read_rather_than_a_body_it_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy moment on a shared machine must not read as a broken service.

    The page reads the JSON object of an answer and says what it holds. Told in
    plain text it can only say that the service answered without a readable
    body, which is what a broken service looks like; the words it needs are the
    service's own.
    """
    monkeypatch.setattr(transport_module, "MAX_HANDLERS", 1)
    with LocalService(tmp_path, user="ada") as service:
        service.start()
        with socket.create_connection((HOST, service.port), timeout=WAIT):
            _until(lambda: service._server.active_handlers == 1)
            with socket.create_connection((HOST, service.port), timeout=WAIT) as over:
                over.sendall(f"GET /api/records HTTP/1.0\r\nHost: {HOST}:{service.port}\r\n\r\n".encode("ascii"))
                status, headers, body = _parsed(_read_all(over))

    assert status == 503 and headers["content-type"].startswith("application/json")
    assert json.loads(body) == {"error": transport_module.TOO_BUSY}


def test_the_over_the_cap_refusal_is_one_whole_http_answer_on_the_connection() -> None:
    told, connection = socket.socketpair()
    try:
        refuse_over_cap(connection)
        connection.shutdown(socket.SHUT_WR)
        status, headers, body = _parsed(_read_all(told))
    finally:
        connection.close()
        told.close()
    assert status == 503 and json.loads(body)["error"] == transport_module.TOO_BUSY
    assert headers["content-length"] == str(len(body)) and headers["connection"] == "close"
    assert all(headers[name.lower()] == value for name, value in transport_module.SECURITY_HEADERS.items())


def test_a_connection_that_is_refused_and_says_nothing_does_not_hold_the_accept_loop() -> None:
    """The refusal is written on the accept thread, so what it waits for is what a flood of them costs.

    The other end here never sends and never closes, which is the whole attack:
    if the refusal drained for its send budget, every such connection would stop
    the loop accepting anyone else for that long.
    """
    told, connection = socket.socketpair()
    try:
        started = time.monotonic()
        refuse_over_cap(connection)
        held = time.monotonic() - started
        connection.shutdown(socket.SHUT_WR)
        status, _, body = _parsed(_read_all(told))
    finally:
        connection.close()
        told.close()
    assert status == 503 and json.loads(body)["error"] == transport_module.TOO_BUSY
    assert held < transport_module.REFUSE_SECONDS / 4, f"the accept loop was held for {held:.2f}s"


def _server_config(tmp_path: Path, **changes: object) -> ServeConfig:
    """A server-mode configuration over tmp_path; the socket path is only used by open()."""
    settings: dict[str, object] = {
        "results_dir": tmp_path / "runs",
        "queue_dir": tmp_path / "queue",
        "mode": "server",
        "socket": tmp_path / "eegbench.sock",
    }
    settings.update(changes)
    return ServeConfig(**settings)  # type: ignore[arg-type]


def _answered(service: ServerService, user: str, request: bytes) -> tuple[int, dict[str, str], bytes]:
    """One request through server mode's handler over a real socket pair, with a bounded wait."""
    client, connection = socket.socketpair()
    try:
        worker = threading.Thread(target=service.handle, args=(connection, user), daemon=True)
        worker.start()
        client.sendall(request)
        worker.join(WAIT)
        assert not worker.is_alive(), "the handler did not finish"
        connection.shutdown(socket.SHUT_WR)
        return _parsed(_read_all(client))
    finally:
        connection.close()
        client.close()


def test_server_mode_answers_the_account_the_socket_named_without_any_credential(tmp_path: Path) -> None:
    with ServerService(_server_config(tmp_path)) as service:
        status, headers, body = _answered(
            service, "ada", b"GET /api/session HTTP/1.0\r\nHost: localhost:8765\r\n\r\n"
        )
    assert status == 200 and headers["content-type"].startswith("application/json")
    assert json.loads(body)["user"] == "ada" and json.loads(body)["mode"] == "server"
    assert headers["x-frame-options"] == "DENY" and "set-cookie" not in headers


def test_server_mode_serves_the_page_with_no_credential_written_into_it(tmp_path: Path) -> None:
    with ServerService(_server_config(tmp_path)) as service:
        status, headers, body = _answered(service, "ada", b"GET / HTTP/1.0\r\nHost: 127.0.0.1:41234\r\n\r\n")
    assert status == 200 and headers["content-type"].startswith("text/html")
    assert b'"format":"eegbench-service"' in body and b'"credential"' not in body


def test_server_mode_refuses_another_host_name_over_the_connection(tmp_path: Path) -> None:
    with ServerService(_server_config(tmp_path)) as service:
        status, _, body = _answered(
            service, "ada", b"GET /api/session HTTP/1.0\r\nHost: rebound.example:8765\r\n\r\n"
        )
    assert status == 403 and b"localhost" in body


def test_server_mode_refuses_a_change_that_does_not_come_from_its_own_page(tmp_path: Path) -> None:
    request = b"POST /api/jobs HTTP/1.0\r\nHost: localhost:8765\r\nContent-Length: 2\r\n\r\n{}"
    with_origin = (
        b"POST /api/jobs HTTP/1.0\r\nHost: localhost:8765\r\nOrigin: http://localhost:8765\r\n"
        b"Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
    )
    with ServerService(_server_config(tmp_path)) as service:
        refused, _, body = _answered(service, "ada", request)
        admitted, _, _ = _answered(service, "ada", with_origin)
    assert refused == 403 and b"own page" in body
    assert admitted != 403  # the app answers it now, whatever it makes of the body


def test_server_mode_refuses_a_change_a_page_on_another_local_port_could_have_sent(tmp_path: Path) -> None:
    """Over a real connection: the forwarded Origin is not enough, because every localhost page can send one.

    The body here is the JSON a submission carries, sent as a content type a
    cross-site form may use; only the request that says application/json, which
    a cross-origin page cannot say without a preflight this service never
    answers, reaches the app.
    """
    line = b"POST /api/jobs HTTP/1.0\r\nHost: localhost:8765\r\nOrigin: http://localhost:3000\r\n"
    as_form = line + b"Content-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}"
    as_json = line + b"Content-Type: application/json; charset=utf-8\r\nContent-Length: 2\r\n\r\n{}"

    with ServerService(_server_config(tmp_path)) as service:
        refused, headers, body = _answered(service, "ada", as_form)
        reached, _, _ = _answered(service, "ada", as_json)

    assert refused == 415 and b"application/json" in body
    assert headers["content-type"].startswith("application/json")
    assert reached == 422, "the app never saw the request that named the content type it asks for"
    assert not (tmp_path / "queue").exists() or not any((tmp_path / "queue").iterdir())


def test_server_mode_hands_the_channel_the_handler_cap_and_the_over_the_cap_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert MAX_HANDLERS == channel.MAX_HANDLERS  # one number, both doors
    listening = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listening.bind((HOST, 0))
    listening.listen(1)
    given: dict[str, object] = {}
    monkeypatch.setattr(channel, "listen", lambda path, group_only=True: listening)
    monkeypatch.setattr(channel, "serve_forever", lambda server, handle, **rest: given.update(rest, server=server))
    with ServerService(_server_config(tmp_path)) as service:
        service.serve_forever()
    assert given["server"] is listening and given["max_handlers"] == MAX_HANDLERS
    assert given["refuse"] is refuse_over_cap and listening.fileno() < 0  # close() gave the socket up


def test_the_service_takes_its_limits_and_its_queue_directory_from_the_configuration(tmp_path: Path) -> None:
    config = ServeConfig(
        results_dir=tmp_path / "runs",
        queue_dir=tmp_path / "elsewhere",
        mode="local",
        limits=ServeLimits(slots=2, extra_slots=3),
    )
    with LocalService(tmp_path / "runs", user="ada", config=config) as service:
        assert (service.app.jobs.slots, service.app.jobs.extra_slots) == (2, 3)
        assert service.app.jobs.directory == tmp_path / "elsewhere"
        assert service.config is config


def test_a_local_service_without_a_configuration_is_the_local_one(tmp_path: Path) -> None:
    with LocalService(tmp_path, user="ada") as service:
        assert service.config.mode == "local" and service.config.results_dir == tmp_path
        assert service.app.jobs.slots == 0 and service.app.jobs.directory == tmp_path / "jobs"


def test_a_configuration_that_is_not_server_mode_has_no_socket_to_listen_on(tmp_path: Path) -> None:
    with pytest.raises(EegBenchRefusal, match="local mode"):
        ServerService(ServeConfig.local(tmp_path))


def test_a_server_results_directory_that_is_a_file_is_refused_before_the_socket(tmp_path: Path) -> None:
    (tmp_path / "runs").write_text("", encoding="utf-8")
    with pytest.raises(EegBenchRefusal, match="is a file"):
        ServerService(_server_config(tmp_path))


@pytest.mark.skipif(hasattr(socket, "AF_UNIX"), reason="this system has Unix sockets")
def test_server_mode_is_refused_where_the_system_has_no_unix_sockets(tmp_path: Path) -> None:
    with ServerService(_server_config(tmp_path)) as service:
        with pytest.raises(EegBenchRefusal, match="Unix sockets"):
            service.open()


@pytest.fixture
def socket_dir() -> Iterator[Path]:
    """A directory with a short name: a Unix socket path is limited to about 108 bytes, which tmp_path can pass."""
    directory = Path(tempfile.mkdtemp(prefix="ebtrans"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@needs_linux
def test_a_real_unix_socket_answers_the_account_the_kernel_names(socket_dir: Path) -> None:
    config = _server_config(socket_dir, socket=socket_dir / "s.sock")
    with ServerService(config) as service:
        service.start()
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined]
        try:
            client.settimeout(WAIT)
            client.connect(str(config.socket))
            client.sendall(b"GET /api/session HTTP/1.0\r\nHost: localhost:8765\r\n\r\n")
            status, _, body = _parsed(_read_all(client))
        finally:
            client.close()
    assert status == 200 and json.loads(body)["user"] == getpass.getuser()
    assert not config.socket.exists()  # close() took the socket file with it
