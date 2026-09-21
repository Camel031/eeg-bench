"""The server-mode channel: the socket file, the account behind a connection, and the accept loop.

The socket file tests need a real `AF_UNIX`, which this Python does not have on
Windows, and the account tests need peer credentials, which Windows does not
have at all; both are skipped there with "peer credentials need Linux". What
still runs on Windows is every path this machine can actually take: `listen`
refusing a system without Unix sockets, `peer_user` answering None for a
connection the kernel cannot name, and the whole accept loop over a loopback
socket, which is the same loop server mode runs, including the read deadline it
gives a connection and the cap on how many it answers at once.

Several tests here are written against the order things happen in rather than
the state left behind, because that is where the guarantee lives: the socket
file is narrowed before it is listened on, the accept loop waits for a handler
that is still answering before it returns, and a start holds the start lock
while it judges a leftover socket file.

The file modes are asserted twice on purpose. The Linux tests watch `listen`
put them on a real socket file, which is the behaviour; the first test here
asserts the numbers and what they grant, which is all that can be watched on a
machine with no Unix sockets, and is what stands between this repository and a
one-character change that opens server mode to every account on the machine.
"""
from __future__ import annotations

import inspect
import logging
import os
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import pytest

from eegbench.errors import EegBenchRefusal
from eegbench.serve import channel
from eegbench.serve.channel import listen, peer_user, serve_forever
from eegbench.serve.transport import ServerService

needs_linux = pytest.mark.skipif(sys.platform == "win32", reason="peer credentials need Linux")
WAIT = 10.0


def test_the_guest_list_of_server_mode_is_these_numbers_and_nothing_wider() -> None:
    """The whole guest list of server mode is the socket file's mode, and this is the only test of it here.

    Every test that watches `listen` set the mode needs a real Unix socket and
    is skipped on Windows, so on this machine the numbers themselves had no
    guard at all: `GROUP_ONLY_MODE` could go from 0o660 to 0o666, which hands
    the service to every account on the machine, and the suite stayed green.
    What is asserted is both the number and what it means, so a change that
    widens it fails on the sentence as well as on the digits.
    """
    assert channel.GROUP_ONLY_MODE == 0o660, "the socket file no longer keeps the service to its own group"
    assert channel.EVERYONE_MODE == 0o666
    assert channel.LOCK_MODE == 0o660, "the start lock no longer keeps to the group"
    for named, mode in (("GROUP_ONLY_MODE", channel.GROUP_ONLY_MODE), ("LOCK_MODE", channel.LOCK_MODE)):
        assert not mode & 0o007, f"{named} grants something to accounts outside the group"
        assert not mode & 0o111, f"{named} grants execute, which a socket file and a lock file never need"
    assert channel.EVERYONE_MODE & 0o006, "EVERYONE_MODE is meant to be the wide one and is not"


def test_listen_is_group_only_unless_it_is_asked_for_the_other_one() -> None:
    """Server mode never passes the flag by mistake: the default and the one call site both say group only."""
    assert inspect.signature(listen).parameters["group_only"].default is True

    taken: dict[str, object] = {}

    class _Service:
        socket_path = Path("/run/eegbench/eegbench.sock")
        _socket = None

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(
            channel, "listen",
            lambda path, *, group_only=True: taken.update(path=path, group_only=group_only) or "a socket",
        )
        ServerService.open(_Service())  # type: ignore[arg-type]

    assert taken == {"path": _Service.socket_path, "group_only": True}


@pytest.fixture
def socket_dir() -> Iterator[Path]:
    """A directory with a short name: a Unix socket path is limited to about 108 bytes, which tmp_path can pass."""
    directory = Path(tempfile.mkdtemp(prefix="ebchan"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _loopback() -> socket.socket:
    """A listening TCP socket: the accept loop is the same one, and its peer is one nothing can name."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    return server


@contextmanager
def _running(
    server: socket.socket, handle: Callable[[socket.socket, str], None]
) -> Iterator[tuple[threading.Event, threading.Thread]]:
    """Run serve_forever in a thread and make sure it and its handlers are gone at the end."""
    stop = threading.Event()
    thread = threading.Thread(
        target=serve_forever, args=(server, handle), kwargs={"stop": stop}, name="test-serve-forever", daemon=True
    )
    thread.start()
    try:
        yield stop, thread
    finally:
        stop.set()
        thread.join(timeout=WAIT)
        alive = thread.is_alive()
        server.close()
        assert not alive, "serve_forever did not return after its stop event was set"


def _connect(server: socket.socket) -> socket.socket:
    client = socket.create_connection(server.getsockname(), timeout=WAIT)
    client.settimeout(WAIT)
    return client


@pytest.mark.skipif(hasattr(socket, "AF_UNIX"), reason="this system has Unix sockets")
def test_a_system_without_unix_sockets_refuses_to_listen_and_says_so(socket_dir: Path) -> None:
    with pytest.raises(EegBenchRefusal) as refusal:
        listen(socket_dir / "eegbench.sock")
    assert "server mode needs Linux" in str(refusal.value)
    assert not (socket_dir / "eegbench.sock").exists()


def test_peer_user_is_none_for_a_connection_the_system_cannot_name() -> None:
    server = _loopback()
    try:
        with _connect(server) as client:
            accepted, _ = server.accept()
            with accepted:
                assert peer_user(accepted) is None
                assert peer_user(client) is None
    finally:
        server.close()


def test_a_connection_with_no_account_behind_it_is_refused_without_an_answer() -> None:
    handled: list[str] = []

    def handle(connection: socket.socket, user: str) -> None:
        handled.append(user)
        connection.sendall(b"answered")

    server = _loopback()
    with _running(server, handle):
        with _connect(server) as client:
            assert client.recv(64) == b""
    assert handled == []


def test_serve_forever_hands_each_connection_to_the_handler_with_the_user_it_identified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(channel, "peer_user", lambda connection: "ada")
    seen: list[str] = []

    def handle(connection: socket.socket, user: str) -> None:
        seen.append(user)
        connection.sendall(b"answered")

    server = _loopback()
    with _running(server, handle):
        for _ in range(2):
            with _connect(server) as client:
                assert client.recv(64) == b"answered"
    assert seen == ["ada", "ada"]


def test_an_accepted_connection_carries_the_read_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every read a handler makes is bounded, because the connection it is handed already carries the deadline."""
    monkeypatch.setattr(channel, "peer_user", lambda connection: "ada")
    deadlines: list[float | None] = []
    answered = threading.Event()

    def handle(connection: socket.socket, user: str) -> None:
        deadlines.append(connection.gettimeout())
        answered.set()

    server = _loopback()
    with _running(server, handle):
        with _connect(server) as client:
            assert answered.wait(WAIT)
            assert client.recv(64) == b""
    assert deadlines == [channel.HANDLER_TIMEOUT]


def test_serve_forever_stops_within_a_second_of_its_stop_event() -> None:
    def handle(connection: socket.socket, user: str) -> None:  # pragma: no cover - no peer is ever identified here
        raise AssertionError("no connection can be identified over loopback")

    server = _loopback()
    try:
        stop = threading.Event()
        thread = threading.Thread(target=serve_forever, args=(server, handle), kwargs={"stop": stop}, daemon=True)
        thread.start()
        with _connect(server) as client:  # the loop is accepting once it has refused this one
            assert client.recv(64) == b""
        started = time.monotonic()
        stop.set()
        thread.join(timeout=WAIT)
        elapsed = time.monotonic() - started
        assert not thread.is_alive()
        assert elapsed < 1.0, f"serve_forever took {elapsed:.2f}s to stop"
    finally:
        server.close()


def test_a_handler_that_raises_loses_its_connection_and_not_the_loop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(channel, "peer_user", lambda connection: "ada")
    calls: list[str] = []

    def handle(connection: socket.socket, user: str) -> None:
        calls.append(user)
        if len(calls) == 1:
            raise RuntimeError("a defect while answering")
        connection.sendall(b"answered")

    server = _loopback()
    with caplog.at_level(logging.ERROR, logger="eegbench.serve"), _running(server, handle):
        with _connect(server) as client:
            assert client.recv(64) == b""
        with _connect(server) as client:
            assert client.recv(64) == b"answered"
    assert calls == ["ada", "ada"]
    assert any(entry.exc_info and "a defect while answering" in str(entry.exc_info[1]) for entry in caplog.records)


def test_serve_forever_waits_for_a_handler_that_is_still_answering_before_it_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop is set while the handler is still blocked, so what is measured is the wait and not the handler finishing."""
    monkeypatch.setattr(channel, "peer_user", lambda connection: "ada")
    entered = threading.Event()
    release = threading.Event()

    def handle(connection: socket.socket, user: str) -> None:
        entered.set()
        assert release.wait(WAIT)

    server = _loopback()
    stop = threading.Event()
    loop = threading.Thread(
        target=serve_forever, args=(server, handle), kwargs={"stop": stop}, name="test-serve-forever", daemon=True
    )
    loop.start()
    try:
        with _connect(server) as client:
            assert entered.wait(WAIT)
            stop.set()
            loop.join(timeout=0.5)
            assert loop.is_alive(), "serve_forever returned while a handler was still answering"
            release.set()
            loop.join(timeout=WAIT)
            assert not loop.is_alive(), "serve_forever did not return once its last handler had finished"
            assert client.recv(64) == b""
    finally:
        release.set()
        stop.set()
        loop.join(timeout=WAIT)
        server.close()
    assert not [worker for worker in threading.enumerate() if worker.name.startswith("eegbench-conn")]


def test_a_connection_over_the_handler_cap_is_refused_without_a_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap is on threads, not on work: the connection over it never reaches a handler and never gets a thread."""
    monkeypatch.setattr(channel, "peer_user", lambda connection: "ada")
    entered = threading.Event()
    release = threading.Event()
    handled: list[str] = []
    refused: list[float | None] = []

    def handle(connection: socket.socket, user: str) -> None:
        handled.append(user)
        entered.set()
        assert release.wait(WAIT)
        connection.sendall(b"answered")

    def refuse(connection: socket.socket) -> None:
        refused.append(connection.gettimeout())
        connection.sendall(b"busy")

    server = _loopback()
    stop = threading.Event()
    loop = threading.Thread(
        target=serve_forever,
        args=(server, handle),
        kwargs={"stop": stop, "max_handlers": 1, "refuse": refuse},
        name="test-serve-forever",
        daemon=True,
    )
    loop.start()
    try:
        with _connect(server) as first:
            assert entered.wait(WAIT)
            with _connect(server) as second:
                assert second.recv(64) == b"busy"
            release.set()
            assert first.recv(64) == b"answered"
    finally:
        release.set()
        stop.set()
        loop.join(timeout=WAIT)
        alive = loop.is_alive()
        server.close()
    assert not alive, "serve_forever did not return after its stop event was set"
    assert handled == ["ada"], "a connection over the cap was given to the handler"
    assert refused == [channel.REFUSE_SECONDS], "the refusal was written without a deadline of its own"
    assert not [worker for worker in threading.enumerate() if worker.name.startswith("eegbench-conn")]


@needs_linux
def test_the_socket_file_is_group_only_and_goes_away_when_the_socket_closes(socket_dir: Path) -> None:
    path = socket_dir / "eegbench.sock"
    server = listen(path)
    try:
        assert stat.S_ISSOCK(os.stat(path).st_mode)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o660
    finally:
        server.close()
    assert not path.exists()
    open_to_all = listen(path, group_only=False)
    try:
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o666
    finally:
        open_to_all.close()
    assert not path.exists()


@needs_linux
def test_the_socket_file_is_narrowed_before_the_service_starts_listening(
    socket_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The order is the guarantee: a bound socket that is not listening refuses everyone, a listening one does not."""
    path = socket_dir / "eegbench.sock"
    order: list[str] = []
    real_chmod = os.chmod
    real_listen = socket.socket.listen

    def chmod(target: object, mode: int, *args: object, **kwargs: object) -> None:
        if isinstance(target, (str, os.PathLike)) and Path(os.fspath(target)) == path:
            order.append(f"chmod {mode:04o}")
        real_chmod(target, mode, *args, **kwargs)  # type: ignore[arg-type]

    def note_listen(self: socket.socket, backlog: int = 0) -> None:
        order.append("listen")
        real_listen(self, backlog)

    monkeypatch.setattr(os, "chmod", chmod)
    monkeypatch.setattr(socket.socket, "listen", note_listen)
    server = listen(path)
    try:
        assert order == ["chmod 0660", "listen"], order
    finally:
        server.close()


@needs_linux
def test_a_stale_socket_file_a_dead_service_left_behind_is_replaced(socket_dir: Path) -> None:
    path = socket_dir / "eegbench.sock"
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(path))
    dead.listen(1)
    dead.close()
    assert path.exists(), "closing a Unix socket leaves its file, which is what makes a stale file possible"
    with socket.socket(socket.AF_UNIX) as probe:
        probe.settimeout(WAIT)
        with pytest.raises(ConnectionRefusedError):
            probe.connect(str(path))
    server = listen(path)
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(WAIT)
            client.connect(str(path))
    finally:
        server.close()
    assert not path.exists()


@needs_linux
def test_a_leftover_this_service_cannot_probe_is_kept_and_the_start_refused(
    socket_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that neither connects nor is refused proves nothing, so the file stays and the start does not happen."""
    path = socket_dir / "eegbench.sock"
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(path))
    dead.close()
    assert path.exists()
    real_connect = socket.socket.connect

    def blocked(self: socket.socket, address: object) -> None:
        if isinstance(address, str) and address == str(path):
            raise PermissionError(13, "Permission denied")
        real_connect(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", blocked)
    with pytest.raises(EegBenchRefusal) as refusal:
        listen(path)
    assert "cannot prove is unused" in str(refusal.value)
    assert path.exists(), "a socket file this service could not probe was removed anyway"


@needs_linux
def test_a_second_service_on_a_live_socket_is_refused_and_the_first_one_keeps_it(socket_dir: Path) -> None:
    path = socket_dir / "eegbench.sock"
    server = listen(path)
    try:
        first = os.stat(path).st_ino
        with pytest.raises(EegBenchRefusal) as refusal:
            listen(path)
        assert f"another service is already listening on {path}" == str(refusal.value)
        assert os.stat(path).st_ino == first
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(WAIT)
            client.connect(str(path))
    finally:
        server.close()


@needs_linux
def test_a_second_start_inside_the_first_ones_bind_window_is_refused_and_leaves_its_socket_file(
    socket_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A socket that is bound and not yet listening reads like a dead one, so the start lock is what tells them apart."""
    path = socket_dir / "eegbench.sock"
    bound = threading.Event()
    go = threading.Event()
    real_listen = socket.socket.listen
    started: list[socket.socket] = []
    failed: list[BaseException] = []

    def wait_before_listening(self: socket.socket, backlog: int = 0) -> None:
        bound.set()
        assert go.wait(WAIT)
        real_listen(self, backlog)

    def start_first() -> None:
        try:
            started.append(listen(path))
        except BaseException as error:  # noqa: BLE001 - a thread has no other way to report
            failed.append(error)

    monkeypatch.setattr(socket.socket, "listen", wait_before_listening)
    first = threading.Thread(target=start_first, name="test-first-start", daemon=True)
    first.start()
    try:
        assert bound.wait(WAIT), "the first start never reached listen()"
        inode = os.stat(path).st_ino
        with pytest.raises(EegBenchRefusal) as refusal:
            listen(path)
        assert "start lock" in str(refusal.value)
        assert os.stat(path).st_ino == inode, "the second start unlinked the socket file the first one had bound"
    finally:
        go.set()
        first.join(timeout=WAIT)
        for server in started:
            server.close()
    assert not failed, f"the first start failed: {failed}"
    assert not first.is_alive()
    assert not path.exists()


@needs_linux
def test_a_socket_file_that_is_no_longer_ours_is_left_alone(socket_dir: Path) -> None:
    """The first file is renamed rather than unlinked, so its inode cannot be handed straight to the successor."""
    path = socket_dir / "eegbench.sock"
    moved = socket_dir / "moved.sock"
    server = listen(path)
    os.rename(path, moved)
    successor = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    successor.bind(str(path))
    successor.listen(1)
    try:
        server.close()
        assert path.exists(), "the socket file of the service that replaced this one was removed by its close()"
        assert stat.S_ISSOCK(os.stat(path).st_mode)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(WAIT)
            client.connect(str(path))
    finally:
        successor.close()
    assert moved.exists()


@needs_linux
def test_a_path_that_is_not_a_socket_is_refused_and_left_alone(socket_dir: Path) -> None:
    path = socket_dir / "eegbench.sock"
    path.write_text("not a socket\n", encoding="utf-8")
    with pytest.raises(EegBenchRefusal) as refusal:
        listen(path)
    assert "exists and is not a socket" in str(refusal.value)
    assert path.read_text(encoding="utf-8") == "not a socket\n"


@needs_linux
def test_a_socket_in_a_directory_that_does_not_exist_is_refused(socket_dir: Path) -> None:
    missing = socket_dir / "run" / "eegbench.sock"
    with pytest.raises(EegBenchRefusal) as refusal:
        listen(missing)
    assert str(missing.parent) in str(refusal.value)


@needs_linux
def test_peer_user_names_the_account_of_the_process_on_the_other_end(socket_dir: Path) -> None:
    import pwd

    path = socket_dir / "eegbench.sock"
    server = listen(path)
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(WAIT)
            client.connect(str(path))
            server.settimeout(WAIT)
            accepted, _ = server.accept()
            with accepted:
                assert peer_user(accepted) == pwd.getpwuid(os.getuid()).pw_name
    finally:
        server.close()


@needs_linux
def test_a_user_id_with_no_account_is_not_answered_with_the_number(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """None is never a fallback account: a number that names nobody must not be matched against serve.yaml's lists."""
    import pwd

    def no_account(uid: int) -> object:
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.setattr(pwd, "getpwuid", no_account)
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with caplog.at_level(logging.WARNING, logger="eegbench.serve"):
            assert peer_user(left) is None
    finally:
        left.close()
        right.close()
    assert any("has no account" in entry.getMessage() for entry in caplog.records)


@needs_linux
def test_a_connection_that_is_not_a_unix_socket_is_never_given_a_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even where the kernel would answer with a user id, a connection that is not a Unix socket is not identified."""
    monkeypatch.setattr(channel, "_peer_uid", lambda connection: os.getuid())
    server = _loopback()
    try:
        with _connect(server) as client:
            accepted, _ = server.accept()
            with accepted:
                assert peer_user(accepted) is None
                assert peer_user(client) is None
    finally:
        server.close()


@needs_linux
def test_serve_forever_over_a_unix_socket_answers_with_the_account_the_kernel_gave(socket_dir: Path) -> None:
    import pwd

    seen: list[str] = []

    def handle(connection: socket.socket, user: str) -> None:
        seen.append(user)
        connection.sendall(user.encode("utf-8"))

    path = socket_dir / "eegbench.sock"
    server = listen(path)
    with _running(server, handle):
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(WAIT)
            client.connect(str(path))
            assert client.recv(64).decode("utf-8") == pwd.getpwuid(os.getuid()).pw_name
    assert seen == [pwd.getpwuid(os.getuid()).pw_name]
    assert not path.exists()
