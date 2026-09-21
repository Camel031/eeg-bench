"""Server mode's door: a Unix socket whose file mode is the guest list and whose peer is the identity.

Local mode hands one browser a one-time link and a session credential because
the operating system cannot tell two programs on `127.0.0.1` apart. A Unix
socket can: the kernel knows which process connected and under which account,
so server mode asks it instead of asking the browser. Nothing here knows about
routes, HTTP or the queue; it opens the socket, names the peer, and hands each
connection over.

Who may reach the socket is decided by the socket file, so `listen` sets its
mode before it calls `listen(2)`: a connect to a bound socket that is not yet
listening is refused by the kernel, so there is no moment in which a wider mode
is reachable. Group-only (0o660) means the service account and the group the
administrator puts its users in, and nobody else, as the deployment design
asks; the directory above it is expected to be group-only too, which is what
actually keeps a stranger from naming the path at all.

A socket file outlives the process that made it, so a service that was killed
leaves one behind. The only honest test of such a file is to connect to it: a
refused connection means nothing is listening and the file is a leftover, which
`listen` removes; a connection that succeeds means a live service, which
`listen` refuses to displace. Anything else, a permission error or a timeout,
proves nothing either way, so the file stays and the start is refused. On the
way out the socket file is unlinked only when it is still the same file, by
device and inode, that this socket bound, so a service that is shutting down
cannot delete its successor's socket.

That rule reads a bound socket that is not yet listening exactly as it reads a
dead one, because both refuse a connection, so two starts at once are kept
apart by a lock file beside the socket: a start holds `<socket>.lock` from
before it judges a leftover until it is listening, and a second start is
refused rather than allowed to unlink a socket file the first one is about to
serve on. The lock is advisory, the file is empty and never read, and the lock
is let go as soon as the start is over.

`peer_user` reads `SO_PEERCRED` on Linux and `LOCAL_PEERCRED` on macOS, and
returns None wherever the platform cannot say, including every connection that
is not a Unix socket. None is not a fallback account: `serve_forever` closes a
connection it cannot name, because an unidentified peer is not a user.

`serve_forever` gives each connection its own thread, up to `MAX_HANDLERS` at
once. A connection that arrives over the cap is never given a thread: it goes
to the caller's `refuse`, which is where the 503 line is written because
nothing here knows HTTP, and is then closed. So the threads a flood can cost
the service account are bounded, and the bound is the caller's to choose.

Windows has neither peer credentials nor `flock`, and this Python does not even
define `socket.AF_UNIX`, so `listen` refuses there by name and server mode
stays a Linux deployment; local mode is what Windows runs.
"""
from __future__ import annotations

import os
import socket
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import IO, Callable

from eegbench.errors import EegBenchRefusal
from eegbench.logs import get_logger

log = get_logger("serve")

BACKLOG = 64
GROUP_ONLY_MODE = 0o660
EVERYONE_MODE = 0o666
LOCK_SUFFIX = ".lock"
LOCK_MODE = 0o660
POLL_SECONDS = 0.2
PROBE_SECONDS = 1.0
HANDLER_TIMEOUT = 30.0  # the same read deadline transport.py gives a local connection
REFUSE_SECONDS = 2.0  # the accept loop writes an over-the-cap refusal itself, so it must not wait on the client
MAX_HANDLERS = 64  # connections answered at once; over this the next one is refused instead of given a thread
JOIN_SECONDS = 10.0
NO_UNIX_SOCKETS = (
    "this system has no Unix sockets, so server mode needs Linux; on this machine run eegbench serve in local mode"
)
_SOL_LOCAL = 0  # macOS: the option level of LOCAL_PEERCRED, which Python does not name
_LOCAL_PEERCRED = 1
_XUCRED = "IIh16I"  # macOS struct xucred: version, uid, ngroups, groups[16]
_XUCRED_VERSION = 0


def listen(path: Path, *, group_only: bool = True) -> socket.socket:
    """Bind and listen on the Unix socket `path`, and return it; closing it removes the socket file.

    The socket file is created with mode 0o660 when `group_only`, so only the
    service account and its group may connect, and 0o666 otherwise. The start is
    refused when the parent directory is missing, when `path` exists and is not
    a socket, when another service is listening on it, when another start holds
    the start lock, and when a leftover socket file cannot be proved unused.
    """
    if not hasattr(socket, "AF_UNIX"):
        raise EegBenchRefusal(NO_UNIX_SOCKETS)
    if not path.parent.is_dir():
        raise EegBenchRefusal(f"{path.parent} is not a directory, so the socket {path.name} cannot be created there")
    mode = GROUP_ONLY_MODE if group_only else EVERYONE_MODE
    lock = _take_start_lock(path)
    try:
        return _bind_and_listen(path, mode)
    finally:
        _release_start_lock(lock)


def peer_user(connection: socket.socket) -> str | None:
    """The account of the process on the other end, or None where the platform cannot say.

    None is returned for every connection that is not a Unix socket, on every
    platform without peer credentials, and for a peer whose user id has no
    account name, because a number that names no account cannot be matched
    against the administrator and start-now lists in serve.yaml.
    """
    if not hasattr(socket, "AF_UNIX") or connection.family != socket.AF_UNIX:
        return None
    uid = _peer_uid(connection)
    if uid is None:
        return None
    try:
        import pwd
    except ImportError:  # pragma: no cover - reached only where pwd is missing but AF_UNIX is not
        log.debug("this system has no pwd module, so a peer user id cannot be named")
        return None
    try:
        return str(pwd.getpwuid(uid).pw_name)
    except KeyError:
        log.warning("the peer's user id %d has no account, so the connection cannot be identified", uid)
        return None


def serve_forever(
    server: socket.socket,
    handle: Callable[[socket.socket, str], None],
    *,
    stop: threading.Event,
    max_handlers: int = MAX_HANDLERS,
    refuse: Callable[[socket.socket], None] | None = None,
) -> None:
    """Accept until `stop` is set, giving each identified connection to `handle` in its own thread.

    The accept wakes every POLL_SECONDS, so the loop stops within that of `stop`
    being set, and then waits up to JOIN_SECONDS for the handlers still running,
    so nothing is left behind when this returns. A connection whose peer cannot
    be named is closed without an answer. A connection that arrives while
    `max_handlers` are already being answered is handed to `refuse`, which is
    where the caller writes its 503, and closed without a thread; a
    `max_handlers` of 0 means no cap. A handler that raises is logged and loses
    only its own connection: the loop keeps accepting.
    """
    server.settimeout(POLL_SECONDS)
    workers: list[threading.Thread] = []
    started = 0
    try:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            except OSError as error:
                if stop.is_set() or server.fileno() < 0:
                    break
                log.warning("the service could not accept a connection: %s", error)
                time.sleep(POLL_SECONDS)
                continue
            connection.settimeout(HANDLER_TIMEOUT)
            workers = [thread for thread in workers if thread.is_alive()]
            if 0 < max_handlers <= len(workers):
                log.warning(
                    "a connection was refused because this service is already answering %d of them", len(workers)
                )
                _refuse(connection, refuse)
                continue
            user = peer_user(connection)
            if user is None:
                log.warning("a connection was refused because the system could not say which account it came from")
                _shut(connection)
                continue
            started += 1
            worker = threading.Thread(
                target=_run_handler, args=(handle, connection, user), name=f"eegbench-conn-{started}", daemon=True
            )
            workers.append(worker)
            worker.start()
    finally:
        _join(workers)


def _bind_and_listen(path: Path, mode: int) -> socket.socket:
    """Judge a leftover socket file, bind, narrow the file, and only then start listening."""
    _clear(path)
    server = _ServerSocket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(path))
    except OSError as error:
        server.close()
        raise EegBenchRefusal(f"{path} cannot be used as a socket: {error}") from None
    try:
        server.adopt(path)
        os.chmod(path, mode)
        actual = stat.S_IMODE(os.stat(path).st_mode)
        if actual != mode:
            raise EegBenchRefusal(
                f"{path} was left with mode {actual:04o} instead of {mode:04o}, "
                "so who may reach this service cannot be said"
            )
        server.listen(BACKLOG)
    except EegBenchRefusal:
        server.close()
        raise
    except OSError as error:
        server.close()
        raise EegBenchRefusal(f"{path} cannot be used as a socket: {error}") from None
    log.info("serving on %s with mode %04o", path, mode)
    return server


def _take_start_lock(path: Path) -> IO[bytes] | None:
    """Hold `<path>.lock` for the length of this start, so no two starts judge the same socket file at once.

    A leftover is judged by connecting to it, and a socket that is bound but not
    yet listening refuses a connection exactly as a dead one does, so without
    this lock a start that lands in another start's bind window would unlink a
    socket file that is about to be served on. The lock is taken without
    waiting, because a start that has to wait is a start that is racing. None is
    returned where the system has no `flock`, which is where server mode does
    not run anyway.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - a Unix without fcntl
        log.debug("this system has no fcntl, so two starts at once cannot be kept apart")
        return None
    lock_path = path.with_name(path.name + LOCK_SUFFIX)
    try:
        handle = open(lock_path, "ab")
    except OSError as error:
        raise EegBenchRefusal(
            f"the start lock {lock_path} cannot be opened, so this start cannot be told apart from another: {error}"
        ) from None
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise EegBenchRefusal(
            f"another eegbench serve is starting on {path}: it holds the start lock {lock_path} ({error})"
        ) from None
    try:
        os.chmod(lock_path, LOCK_MODE)
    except OSError as error:  # this start holds the lock either way; only a later one by another account is affected
        log.debug("the start lock %s could not be given mode %04o: %s", lock_path, LOCK_MODE, error)
    return handle


def _release_start_lock(handle: IO[bytes] | None) -> None:
    """Let go of the start lock: closing the file releases the flock with it."""
    if handle is None:
        return
    try:
        handle.close()
    except OSError as error:  # pragma: no cover - closing a file opened a moment ago
        log.debug("the start lock could not be closed: %s", error)


def _refuse(connection: socket.socket, refuse: Callable[[socket.socket], None] | None) -> None:
    """Tell an over-the-cap connection it was refused, in the accept loop itself, and close it."""
    if refuse is not None:
        connection.settimeout(REFUSE_SECONDS)
        try:
            refuse(connection)
        except OSError as error:
            log.debug("a refused connection closed before it could be told: %s", error)
        except Exception:
            log.error("the service failed while refusing a connection over the handler cap", exc_info=True)
    _shut(connection)


def _run_handler(handle: Callable[[socket.socket, str], None], connection: socket.socket, user: str) -> None:
    try:
        handle(connection, user)
    except (ConnectionError, TimeoutError) as error:
        log.debug("a connection closed early or timed out: %s", error)
    except Exception:
        log.error("the service failed while answering a connection from %s", user, exc_info=True)
    finally:
        _shut(connection)


def _join(workers: list[threading.Thread]) -> None:
    deadline = time.monotonic() + JOIN_SECONDS
    for worker in workers:
        worker.join(timeout=max(0.0, deadline - time.monotonic()))
    left = [worker.name for worker in workers if worker.is_alive()]
    if left:
        log.warning("the service stopped accepting while %s were still answering", ", ".join(left))


def _shut(connection: socket.socket) -> None:
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    connection.close()


def _clear(path: Path) -> None:
    """Refuse a path that is in use or is not a socket, and remove a socket file nothing is listening on."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as error:
        raise EegBenchRefusal(f"{path} cannot be read, so it cannot be used as a socket: {error}") from None
    if not stat.S_ISSOCK(info.st_mode):
        raise EegBenchRefusal(f"{path} exists and is not a socket, so this service will not replace it")
    if _in_use(path):
        raise EegBenchRefusal(f"another service is already listening on {path}")
    try:
        os.unlink(path)
    except OSError as error:
        raise EegBenchRefusal(f"the stale socket file {path} cannot be removed: {error}") from None
    log.info("removed the stale socket file %s, which nothing was listening on", path)


def _in_use(path: Path) -> bool:
    """True when something answers on `path`; a refused connection is the only proof that nothing does."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(PROBE_SECONDS)
        probe.connect(str(path))
        return True
    except ConnectionRefusedError:
        return False
    except OSError as error:
        raise EegBenchRefusal(
            f"{path} is a socket file this service cannot prove is unused, so it will not remove it: {error}"
        ) from None
    finally:
        probe.close()


class _ServerSocket(socket.socket):
    """A listening socket that takes its socket file with it: close() unlinks what bind() created.

    Closing a Unix socket leaves its file on disk, and the next start would then
    have to prove the leftover unused. This removes it at once, but only when
    the file is still the one this socket bound: after a device and inode check,
    so a late close can never delete the socket of the service that replaced it.
    """

    _path: Path | None = None
    _identity: tuple[int, int] | None = None

    def adopt(self, path: Path) -> None:
        """Remember the socket file this socket just bound, so close() can remove exactly that file."""
        info = os.stat(path)
        self._path = path
        self._identity = (info.st_dev, info.st_ino)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._remove()

    def _remove(self) -> None:
        path, identity = self._path, self._identity
        if path is None or identity is None:
            return
        self._path = None
        self._identity = None
        try:
            info = os.lstat(path)
        except OSError:
            return
        if (info.st_dev, info.st_ino) != identity or not stat.S_ISSOCK(info.st_mode):
            log.debug("%s is no longer the socket file this service bound, so it was left alone", path)
            return
        try:
            os.unlink(path)
        except OSError as error:
            log.warning("the socket file %s could not be removed: %s", path, error)


def _peer_uid(connection: socket.socket) -> int | None:
    """The peer's user id from the kernel, or None where the platform does not offer one."""
    try:
        if sys.platform.startswith("linux") and hasattr(socket, "SO_PEERCRED"):
            size = struct.calcsize("3i")
            credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size)
            _, uid, _ = struct.unpack("3i", credentials)
            return int(uid)
        if sys.platform == "darwin":
            size = struct.calcsize(_XUCRED)
            credentials = connection.getsockopt(_SOL_LOCAL, _LOCAL_PEERCRED, size)
            version, uid = struct.unpack(_XUCRED, credentials)[:2]
            if version != _XUCRED_VERSION:
                log.debug("this system answered LOCAL_PEERCRED with version %d, which is not the one known", version)
                return None
            return int(uid)
    except OSError as error:
        log.warning("the system could not say which account a connection came from: %s", error)
        return None
    except struct.error as error:  # pragma: no cover - a kernel answering a shorter structure than it documents
        log.warning("the peer credentials this system gave could not be read: %s", error)
        return None
    return None
