"""The two doors: local mode's one-time link and session credential, and server mode's account behind the socket.

Local mode prints one link with a random code. Opening it the first time
answers with the page and the session credential written into it. The page
keeps the credential in the browser storage of the service's own origin
(localStorage, which is separate for every port) and sends it in the
X-EEGBench-Session header with every API request. The credential is not a
cookie, because a browser sends a cookie for 127.0.0.1 to every server on
127.0.0.1 whatever its port, so any other local program could collect it.
Another site's page can neither read the credential nor send it. A used or
wrong code sends the browser to `/`, where a page that already holds the
credential goes on working and one that does not shows how to sign in.

`admit` runs the checks in a fixed order: the Host header first, so a
rebinding site learns nothing, not even whether a code is valid; then a
request target that is not a plain path is refused; then the page at `/`,
which holds no data and needs no credential; then the credential for
everything else; then, for a request that changes something, the Origin.

`admit_server` is the same order without the credential step, because there is
nothing to sign in with: the Unix socket already told the service which account
connected (channel.peer_user), and a request arrives on no other way in. So
server mode has no one-time code, no session credential and no exchange, and
every admitted request is the account's own.

What stays in both is the pair of browser checks, because the browser still
reaches the page over an SSH forward and any other site open in that browser
can send requests to it. The forwarded port is the person's own choice, so in
server mode the Host and the Origin may name localhost or 127.0.0.1 on any
port, and nothing else; in local mode they must name the port the service
itself bound. That makes the Origin a weaker statement in server mode than in
local mode, where it names one port and the credential says the rest, so a
server-mode request that changes something must in addition be sent as
application/json: a page on another origin cannot send that header without a
preflight, and this service answers none.
"""
from __future__ import annotations

import getpass
import secrets
import threading
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import parse_qs, urlsplit

from eegbench.serve.app import Response, error_response
from eegbench.serve.security import HOST_NAMES, READ_ONLY_METHODS, SESSION_HEADER, check_host, check_origin

NOT_SIGNED_IN = (
    "this browser is not signed in: open the one-time link eegbench serve printed when it started, "
    "or restart eegbench serve for a new link if that one was opened in another browser"
)
NOT_A_PATH = "the request target is not a plain path"
NOT_FORWARDED = (
    "this service answers only requests addressed to localhost or 127.0.0.1, on whatever port the "
    "SSH forward gave them"
)
CHANGE_NEEDS_PAGE = "a request that changes something must come from this service's own page"
CHANGE_NEEDS_JSON = (
    "a request that changes something must be sent as application/json, which is what this service's own "
    "page sends"
)
HIGHEST_PORT = 65535
JSON_TYPE = "application/json"


def local_user() -> str:
    """The account the service runs under, which is the only user local mode has."""
    try:
        return getpass.getuser()
    except (ImportError, KeyError, OSError):
        return "local user"


class LocalAccess:
    """The one-time code and the session credential of one service run."""

    def __init__(self, port: int, user: str) -> None:
        self.port = port
        self.user = user
        self.code = secrets.token_urlsafe(24)
        self.credential = secrets.token_urlsafe(32)
        self._code_used = False
        self._lock = threading.Lock()

    def exchange(self, code: str) -> bool:
        """True the first time the printed code is given; False for any other code and for every later try."""
        with self._lock:
            if self._code_used or not _same(code, self.code):
                return False
            self._code_used = True
            return True

    def identify(self, headers: Mapping[str, str]) -> str | None:
        """The user when the request carries this run's credential in its header, else None."""
        given = headers.get(SESSION_HEADER)
        if given is not None and _same(given, self.credential):
            return self.user
        return None


def _same(given: str, expected: str) -> bool:
    return secrets.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


@dataclass(frozen=True)
class Admission:
    """What an admitted request hands the app, or the response that answers it instead.

    When response is None the request is admitted: user is the signed-in user,
    or "" for the page at `/`, which anyone may load; credential is set only
    for the page a one-time link opens, which hands the browser its credential.
    """

    user: str = ""
    credential: str | None = None
    response: Response | None = None


def admit(method: str, target: str, headers: Mapping[str, str], access: LocalAccess) -> Admission:
    path = target.split("?", 1)[0]
    refusal = check_host(headers.get("Host"), access.port)
    if refusal is not None:
        return Admission(response=error_response(403, refusal, path))
    try:
        parts = urlsplit(target)
    except ValueError:
        return Admission(response=error_response(400, NOT_A_PATH, path))
    if parts.scheme or parts.netloc:
        return Admission(response=error_response(400, NOT_A_PATH, path))
    if method == "GET" and parts.path == "/":
        codes = parse_qs(parts.query).get("code")
        if not codes:
            return Admission()
        if access.exchange(codes[0]):
            return Admission(user=access.user, credential=access.credential)
        return Admission(response=Response(303, b"", "text/plain; charset=utf-8", {"Location": "/"}))
    user = access.identify(headers)
    if user is None:
        return Admission(response=error_response(401, NOT_SIGNED_IN, parts.path))
    refusal = check_origin(method, headers, access.port)
    if refusal is not None:
        return Admission(response=error_response(403, refusal, parts.path))
    return Admission(user=user)


def admit_server(method: str, target: str, headers: Mapping[str, str], user: str) -> Admission:
    """Server mode's door: the socket named the account, so the request carries no credential at all.

    `user` is what `channel.peer_user` read from the kernel; a connection it
    could not name never reaches here, because an unidentified peer is not a
    user. What is left to check is the browser: the Host header, so another
    site that resolves its own name to the forwarded address learns nothing,
    then a request target that is not a plain path, then, for a request that
    changes something, the Origin and the content type. There is no page
    exception at `/`: everyone the socket admits is already somebody.

    A change is held to two things here rather than one. The forwarded port is
    the person's own choice, so the Origin can only be read as far as
    "localhost or 127.0.0.1 on some port", and every page on every other
    localhost port in the same browser answers that description; local mode has
    the session credential as its second lock, and server mode has no
    credential at all. The second lock here is the content type: a form, an
    image or a beacon can be sent across origins without the browser asking
    first, but only as one of three content types, and application/json is not
    one of them, so a cross-origin request that sets it is preflighted and this
    service grants no preflight. The page already sends it on every request it
    makes.
    """
    path = target.split("?", 1)[0]
    if not _forwarded(headers.get("Host")):
        return Admission(response=error_response(403, NOT_FORWARDED, path))
    try:
        parts = urlsplit(target)
    except ValueError:
        return Admission(response=error_response(400, NOT_A_PATH, path))
    if parts.scheme or parts.netloc:
        return Admission(response=error_response(400, NOT_A_PATH, path))
    if method not in READ_ONLY_METHODS:
        if not _forwarded_origin(headers.get("Origin")):
            return Admission(response=error_response(403, CHANGE_NEEDS_PAGE, parts.path))
        if not _sent_as_json(headers.get("Content-Type")):
            return Admission(response=error_response(415, CHANGE_NEEDS_JSON, parts.path))
    return Admission(user=user)


def _forwarded(host: str | None) -> bool:
    """Whether a Host header names this service over an SSH forward: localhost or 127.0.0.1, any port.

    The person chooses the local port of their own forward, so the port is not
    checked against anything; that it is a port at all still is, so a name with
    something else after the colon is refused rather than read as a host name.
    """
    text = (host or "").strip()
    name, separator, port = text.rpartition(":")
    if not separator:  # a Host header without a port names port 80, as a browser sends it for that port
        return text.lower() in HOST_NAMES
    return name.lower() in HOST_NAMES and port.isdigit() and 0 < int(port) <= HIGHEST_PORT


def _sent_as_json(content_type: str | None) -> bool:
    """Whether a request says it carries JSON, which is what a cross-site form cannot say.

    Only three content types travel across origins without the browser asking
    the service first, and none of them is this one, so a page on another
    origin cannot send this header without a preflight that this service never
    answers. The charset a browser adds is read past; anything else is not JSON.
    """
    media, _, _ = (content_type or "").partition(";")
    return media.strip().lower() == JSON_TYPE


def _forwarded_origin(origin: str | None) -> bool:
    """Whether an Origin header is this service's own page over such a forward, and nothing else."""
    text = (origin or "").strip()
    scheme, separator, rest = text.partition("://")
    if not separator or scheme.lower() != "http" or "/" in rest:
        return False
    return _forwarded(rest)
