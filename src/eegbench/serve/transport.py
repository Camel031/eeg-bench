"""The two doors: local mode's port on 127.0.0.1 and server mode's Unix socket, behind one HTTP handler.

Local mode binds a port exclusively (SO_EXCLUSIVEADDRUSE on Windows, and never
SO_REUSEADDR), so no other program can take over requests to it while the
service runs. Server mode binds nothing: it takes the socket `channel.listen`
opened, and every connection carries the account `channel.peer_user` read from
the kernel, so there is no one-time link and no session credential there. A
connection whose account cannot be read never reaches this file; `channel`
closes it, because an unidentified peer is not a user.

Both doors answer with the same handler, so a refusal has the same shape and an
answer the same security headers whichever way it arrived. GET, HEAD, POST,
PUT, PATCH, DELETE and OPTIONS all go through the same checks, so the Host
check and the security headers come first for each of them, and a request with
more than one Host header is refused; any other method, and a request line or
headers http.server cannot parse, still get http.server's own error page. Each
connection carries one request (HTTP/1.0), so the unread body of a refused
request can never be read as the next request; that body is drained so the
refusal still arrives, and a body sent without a Content-Length
(Transfer-Encoding) is refused with 411.

Three limits keep one client from holding the service. Every read from a
connection waits at most HANDLER_TIMEOUT seconds, as before. The whole request,
its line, its headers and its body, must arrive within REQUEST_DEADLINE
seconds: a client that trickles gets 408 once the request line has been read,
and one that stalls before that is closed at the deadline, because an answer
needs a request version to be written into. And at most MAX_HANDLERS
connections are answered at once; the next one is refused with 503 by the
accept loop itself and never becomes a thread, and it carries the same JSON
body as every other refusal, so the page tells the person the service is busy
in the service's own words. That refusal is written on the
accept thread, so it waits for nothing the client controls: the 503 is small
enough to leave at once, and what the client already sent is read for
REFUSE_DRAIN_SECONDS and no longer, because a connection that sends nothing
would otherwise cost the loop the whole budget and stop it accepting anyone.

After close(), a request arriving on a connection accepted earlier gets no
answer, while a request already being answered finishes. Request log lines
leave out query strings, where the one-time code travels, and escape control
characters. A browser connection that closes early or times out is logged at
debug level; any other failure while answering goes to the log with its
traceback, never to the page.
"""
from __future__ import annotations

import re
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

from eegbench.errors import EegBenchRefusal
from eegbench.logs import get_logger
from eegbench.serve import channel
from eegbench.serve.access import Admission, LocalAccess, admit, admit_server, local_user
from eegbench.serve.app import Request, Response, ServiceApp, error_response, json_response
from eegbench.serve.config import QUEUE_DIRECTORY_NAME, ServeConfig
from eegbench.serve.jobs import JobQueue

log = get_logger("serve")

HOST = "127.0.0.1"
BODY_LIMIT = 1_000_000
DRAIN_LIMIT = 16 * BODY_LIMIT
DRAIN_SECONDS = 2.0
HANDLER_TIMEOUT = 30.0
REQUEST_DEADLINE = 60.0  # the request line, the headers and the body together, so a trickle cannot hold a handler
READ_CHUNK = 65536
REFUSE_SECONDS = 2.0  # how long the accept loop may spend sending an over-the-cap refusal
# What is read back from a refused connection before it is closed, and the one number a flood can multiply:
# the refusal is written from the accept loop, so a client that sends nothing must not be waited for.
REFUSE_DRAIN_SECONDS = 0.05
# One number for both doors: the channel's accept loop caps server mode with it and _Server caps local mode.
MAX_HANDLERS = channel.MAX_HANDLERS
QUERY_IN_TARGET = re.compile(r"\?.*")
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
TOO_BUSY = "this service is already answering as many connections as it can at once; try again in a moment"
NO_ACCOUNT = "this service could not be told which account this connection came from, so it answers nothing"
TOO_SLOW = "a request must arrive in full within {seconds:.0f} seconds"


def _too_slow() -> str:
    return TOO_SLOW.format(seconds=REQUEST_DEADLINE)


def refuse_over_cap(connection: socket.socket) -> None:
    """Tell a connection that arrived over the handler cap that the service is busy, and close it.

    This is written from the accept loop, before any request exists, so it
    names no path; it is written as JSON all the same, the shape every refusal
    under /api/ has, because the page reads the answer to its request and not
    the status alone. Told in plain text, the page could only say that the
    service answered without a readable body, which reads as a broken service
    rather than a busy one, and a busy moment on a shared machine is expected.
    Whatever the client already sent is read and dropped afterwards, because
    closing a connection with data still unread resets it and the reset would
    take the refusal with it. That read is given REFUSE_DRAIN_SECONDS rather
    than the whole REFUSE_SECONDS: the request of a client that meant to be
    answered is already in the receive buffer by then, while a client that
    sends nothing and does not close would otherwise hold the accept loop for
    the whole budget, which is a way to stop the service accepting at all.
    """
    connection.settimeout(REFUSE_SECONDS)
    connection.sendall(_refusal_bytes(HTTPStatus.SERVICE_UNAVAILABLE, TOO_BUSY))
    _drop_pending(connection, REFUSE_DRAIN_SECONDS)


def _drop_pending(connection: socket.socket, seconds: float) -> None:
    """Read and drop what the client already sent, so the answer is not lost when the connection closes.

    Closing a connection that still holds unread data resets it, and the reset
    discards the answer before the client reads it. So the sending side is shut
    first, then up to DRAIN_LIMIT bytes are read for at most `seconds`.
    """
    deadline = time.monotonic() + seconds
    remaining = DRAIN_LIMIT
    try:
        connection.shutdown(socket.SHUT_WR)
        while remaining > 0 and (left := deadline - time.monotonic()) > 0:
            connection.settimeout(left)
            chunk = connection.recv(min(remaining, READ_CHUNK))
            if not chunk:
                break
            remaining -= len(chunk)
    except OSError as error:
        log.debug("stopped reading what a refused connection was still sending: %s", error)


def _refusal_bytes(status: HTTPStatus, message: str) -> bytes:
    """One HTTP/1.0 answer as bytes, for a refusal written without a handler behind it.

    The body is the same JSON object a refusal under /api/ carries, built by the
    same function, so a page that reads one reads the other.
    """
    answer = json_response(int(status), {"error": message})
    body = answer.body
    lines = [f"HTTP/1.0 {int(status)} {status.phrase}"]
    lines += [f"{name}: {value}" for name, value in SECURITY_HEADERS.items()]
    lines += [
        f"Content-Type: {answer.content_type}",
        f"Content-Length: {len(body)}",
        "Connection: close",
        "",
        "",
    ]
    return "\r\n".join(lines).encode("ascii") + body


def _queue(config: ServeConfig) -> JobQueue:
    """The queue this configuration asks for, at the directory it names."""
    limits = config.limits
    if config.queue_dir == config.results_dir / QUEUE_DIRECTORY_NAME:
        return JobQueue(config.results_dir, slots=limits.slots, extra_slots=limits.extra_slots)
    return JobQueue(
        config.results_dir, slots=limits.slots, extra_slots=limits.extra_slots, directory=config.queue_dir
    )


class LocalService:
    """One run of the local service: the bound port, its access and the app behind it."""

    def __init__(
        self,
        results_dir: Path,
        *,
        port: int = 0,
        paired_n: int = 2000,
        paired_seed: int = 0,
        user: str | None = None,
        config: ServeConfig | None = None,
    ) -> None:
        if results_dir.exists() and not results_dir.is_dir():
            raise EegBenchRefusal(f"{results_dir} is a file, so it cannot be the results directory")
        self.results_dir = results_dir
        # a local mode with no serve.yaml is exactly ServeConfig.local: one person, their own account, no limits
        self.config = config if config is not None else ServeConfig.local(results_dir)
        self.user = user or local_user()
        self.closed = False
        try:
            self._server = _Server(port, self)
        except OSError as error:
            raise EegBenchRefusal(f"port {port} on {HOST} cannot be used: {error}") from None
        self.port = int(self._server.server_address[1])
        self.access = LocalAccess(self.port, self.user)
        self.app = ServiceApp(
            results_dir,
            mode=self.config.mode,
            paired_n=paired_n,
            paired_seed=paired_seed,
            config=self.config,
            jobs=_queue(self.config),
        )
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """The one-time link: it signs one browser in, then leaves the address bar."""
        return f"http://{HOST}:{self.port}/?code={self.access.code}"

    def admit(self, method: str, target: str, headers: Any, peer: str | None) -> Admission:
        """Local mode's door; `peer` is None here, because a port names nobody."""
        return admit(method, target, headers, self.access)

    def serve_forever(self) -> None:
        self._server.serve_forever(poll_interval=0.25)

    def start(self) -> None:
        """Serve from a background thread until close()."""
        self._thread = threading.Thread(target=self.serve_forever, name="eegbench-serve", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop answering, stop the background thread when there is one, and release the port."""
        self.closed = True
        self.app.jobs.close()
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join(timeout=10)
            self._thread = None
        self._server.server_close()

    def __enter__(self) -> "LocalService":
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()


class ServerService:
    """One run of the server-mode service: the Unix socket, the accounts it names, and the app behind it.

    The socket is taken by `open()` rather than by `__init__`, so a caller can
    build the service, learn what it would say, and still be refused before
    anything is printed; `serve_forever` opens it when it has not been opened
    yet. Everything about who may reach the service is the socket file's and
    its directory's, which `channel.listen` sets; nothing here asks a browser
    to prove anything, because the kernel already did.
    """

    def __init__(self, config: ServeConfig, *, paired_n: int = 2000, paired_seed: int = 0) -> None:
        if not config.is_server:
            raise EegBenchRefusal(f"this configuration is in {config.mode} mode, so it has no socket to listen on")
        if config.socket is None:  # pragma: no cover - ServeConfig.load refuses server mode without a socket
            raise EegBenchRefusal("server mode needs the path of the Unix socket it listens on")
        if config.results_dir.exists() and not config.results_dir.is_dir():
            raise EegBenchRefusal(f"{config.results_dir} is a file, so it cannot be the results directory")
        self.config = config
        self.results_dir = config.results_dir
        self.socket_path = config.socket
        self.closed = False
        self.app = ServiceApp(
            config.results_dir,
            mode=config.mode,
            paired_n=paired_n,
            paired_seed=paired_seed,
            config=config,
            jobs=_queue(config),
        )
        self._holder = _Holder(self)
        self._socket: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def admit(self, method: str, target: str, headers: Any, peer: str | None) -> Admission:
        """Server mode's door; `peer` is the account the socket named."""
        if not peer:  # pragma: no cover - the channel closes a connection it cannot name before it reaches a handler
            return Admission(response=error_response(403, NO_ACCOUNT, target.split("?", 1)[0]))
        return admit_server(method, target, headers, peer)

    def open(self) -> None:
        """Take the socket, so a start that cannot listen is refused before anything is printed."""
        if self._socket is None:
            self._socket = channel.listen(self.socket_path, group_only=True)

    def handle(self, connection: socket.socket, user: str) -> None:
        """Answer one request from a connection the socket already named; the channel closes it afterwards."""
        _ServerHandler(connection, user, self._holder)

    def serve_forever(self) -> None:
        self.open()
        assert self._socket is not None  # open() either set it or raised
        channel.serve_forever(
            self._socket, self.handle, stop=self._stop, max_handlers=MAX_HANDLERS, refuse=refuse_over_cap
        )

    def start(self) -> None:
        """Serve from a background thread until close()."""
        self.open()
        self._thread = threading.Thread(target=self.serve_forever, name="eegbench-serve", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop accepting, wait for the background thread when there is one, and give up the socket file."""
        self.closed = True
        self._stop.set()
        self.app.jobs.close()
        if self._thread is not None:
            self._thread.join(timeout=channel.JOIN_SECONDS + 5)
            self._thread = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def __enter__(self) -> "ServerService":
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()


class _Holder:
    """What a handler reads off `self.server`: the service behind it, and nothing else."""

    def __init__(self, service: Any) -> None:
        self.service = service


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, port: int, service: LocalService) -> None:
        self.service = service
        self._active = 0
        self._counter = threading.Lock()
        super().__init__((HOST, port), _LocalHandler)

    @property
    def active_handlers(self) -> int:
        """How many connections are being answered right now."""
        with self._counter:
            return self._active

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request: Any, client_address: Any) -> None:
        """Give this connection a thread, or refuse it here when the cap is already reached.

        Counting here rather than inside the thread is what makes the cap a cap:
        a connection over it is answered and closed on the accept thread and
        never costs the service account a thread of its own.
        """
        with self._counter:
            over = 0 < MAX_HANDLERS <= self._active
            if not over:
                self._active += 1
        if over:
            log.warning("a connection was refused because this service is already answering %d of them", MAX_HANDLERS)
            try:
                refuse_over_cap(request)
            except OSError as error:
                log.debug("a refused connection closed before it could be told: %s", error)
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._counter:
                self._active -= 1

    def handle_error(self, request: Any, client_address: Any) -> None:
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionError, TimeoutError)):
            log.debug("a browser connection closed early or timed out: %s", error)
        else:
            log.error("the service failed while answering %s", client_address, exc_info=True)


class _TimedReader:
    """The request as it arrives: every read waits at most HANDLER_TIMEOUT, and all of it must be here by `deadline`.

    A buffered reader over a socket loops on recv inside one read, so a client
    that sends a byte at a time can hold a handler for as long as it likes
    without any single recv timing out. This reads one recv at a time and
    checks the deadline before each, so the time a request can take is bounded
    by the deadline whatever shape it arrives in. `readline` and `read` are all
    http.server and the body reader ask of it.
    """

    def __init__(self, connection: socket.socket, *, deadline: float, timeout: float) -> None:
        self._connection = connection
        self._deadline = deadline
        self._timeout = timeout
        self._buffer = b""

    def readline(self, limit: int = -1) -> bytes:
        while True:
            end = self._buffer.find(b"\n")
            if end >= 0:
                return self._take(end + 1, limit)
            if 0 <= limit <= len(self._buffer):
                return self._take(limit, limit)
            if not self._fill():
                return self._take(len(self._buffer), limit)

    def read(self, size: int = -1) -> bytes:
        while size < 0 or len(self._buffer) < size:
            if not self._fill():
                break
        return self._take(len(self._buffer) if size < 0 else size, -1)

    def close(self) -> None:
        self._buffer = b""

    def _take(self, count: int, limit: int) -> bytes:
        if 0 <= limit < count:
            count = limit
        count = min(count, len(self._buffer))
        taken, self._buffer = self._buffer[:count], self._buffer[count:]
        return taken

    def _fill(self) -> bool:
        """One recv, after the deadline says there is still time for it; False at the end of the connection."""
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(_too_slow())
        self._connection.settimeout(min(self._timeout, left))
        chunk = self._connection.recv(READ_CHUNK)
        if not chunk:
            return False
        self._buffer += chunk
        return True


class _Handler(BaseHTTPRequestHandler):
    """The HTTP both doors answer with; the door itself is `_admit`."""

    server_version = "eegbench"
    sys_version = ""
    timeout = HANDLER_TIMEOUT
    peer: str | None = None  # server mode: the account the socket named

    def setup(self) -> None:
        super().setup()
        # the buffered reader socketserver made cannot hold a whole request to a deadline, so one that can replaces it
        reader = _TimedReader(
            self.connection,
            deadline=time.monotonic() + REQUEST_DEADLINE,
            timeout=self.timeout if self.timeout else HANDLER_TIMEOUT,
        )
        buffered, self.rfile = self.rfile, reader
        buffered.close()

    def _admit(self) -> Admission:
        return self.server.service.admit(self.command, self.path, self.headers, self.peer)

    def do_GET(self) -> None:
        self._answer()

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_GET

    def _answer(self) -> None:
        service = self.server.service
        if service.closed:
            self.close_connection = True
            return
        body: bytes | None = None
        late = False
        if len(self.headers.get_all("Host") or []) > 1:
            response = error_response(400, "a request must carry exactly one Host header", self.path.split("?", 1)[0])
        else:
            admission = self._admit()
            response = admission.response
            if response is None:
                # the door has parsed the target already and answers one that cannot be parsed
                path = urlsplit(self.path).path
                if "Transfer-Encoding" in self.headers:
                    response = error_response(411, "a request body must state its length in Content-Length", path)
                else:
                    try:
                        body = self._body()
                    except TimeoutError:
                        late, response = True, error_response(408, _too_slow(), path)
                    else:
                        if body is None:
                            response = error_response(
                                413, f"a request body must state its length and be at most {BODY_LIMIT} bytes", path
                            )
                        else:
                            request = Request(self.command, path, admission.user, body, admission.credential)
                            response = service.app.handle(request)
        self._send(response)
        if not late and body is None and ("Content-Length" in self.headers or "Transfer-Encoding" in self.headers):
            self._drain()

    def _body(self) -> bytes | None:
        declared = self.headers.get("Content-Length")
        if declared is None:
            return b""
        try:
            length = int(declared)
        except ValueError:
            return None
        return self.rfile.read(length) if 0 <= length <= BODY_LIMIT else None

    def _drain(self) -> None:
        """Read and drop the body a refusal left unread, so the refusal reaches the client."""
        try:
            self.wfile.flush()
        except OSError as error:
            log.debug("a refused request's answer could not be flushed: %s", error)
            return
        _drop_pending(self.connection, DRAIN_SECONDS)

    def _send(self, response: Response) -> None:
        self.send_response(response.status)
        for name, value in {**SECURITY_HEADERS, **response.headers}.items():
            self.send_header(name, value)
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(response.body)

    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        """Log the request line without its query string; the status and the size still say what happened."""
        self._log(f'"{QUERY_IN_TARGET.sub("?...", self.requestline)}" {code} {size}')

    def log_message(self, message: str, *args: Any) -> None:
        # http.server's own error lines quote the whole request line, so everything from the query on goes
        self._log(QUERY_IN_TARGET.sub("?...", message % args))

    def _log(self, text: str) -> None:
        log.debug("%s %s", self.address_string(), text.translate(self._control_char_table))


class _LocalHandler(_Handler):
    """Local mode: the one-time code and the session credential decide, and the port names nobody."""

    server: _Server


class _ServerHandler(_Handler):
    """Server mode: the account the socket named is the user, and the request carries no credential."""

    server: _Holder

    def __init__(self, connection: socket.socket, user: str, holder: _Holder) -> None:
        self.peer = user
        # the client address of a Unix socket is empty, so the account stands in for it in the log lines
        super().__init__(connection, (user, 0), holder)
