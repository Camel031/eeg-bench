"""The checks every request to the service passes before it is answered.

Any web page open in the browser can send requests to 127.0.0.1. So the Host
header must name the service itself, localhost or 127.0.0.1 with its port (a
browser leaves port 80 out), which stops a site that points its own domain at
127.0.0.1 (DNS rebinding) from reading any answer. The API also needs the
session credential in the X-EEGBench-Session header (access.py), which a page
on another site can neither read nor send: a custom header across origins
needs a CORS preflight, and the service never grants one. A request that
changes anything must in addition come from the service's own page (its
Origin header).
"""
from __future__ import annotations

from typing import Mapping

HOST_NAMES = ("localhost", "127.0.0.1")
SESSION_HEADER = "X-EEGBench-Session"
READ_ONLY_METHODS = ("GET", "HEAD")


def check_host(host: str | None, port: int) -> str | None:
    """None when the Host header names this service, else the reason the request is refused.

    A Host header without a port names port 80, as a browser sends it for that port.
    """
    text = host or ""
    name, separator, given_port = text.rpartition(":")
    if not separator:
        name, given_port = text, "80"
    if name.lower() in HOST_NAMES and given_port == str(port):
        return None
    return f"this service answers only requests addressed to 127.0.0.1:{port} or localhost:{port}"


def check_origin(method: str, headers: Mapping[str, str], port: int) -> str | None:
    """None for a read, or for a change sent from the service's own page; else the reason it is refused."""
    if method in READ_ONLY_METHODS:
        return None
    suffix = "" if port == 80 else f":{port}"
    if headers.get("Origin") not in {f"http://{name}{suffix}" for name in HOST_NAMES}:
        return "a request that changes something must come from this service's own page"
    return None
