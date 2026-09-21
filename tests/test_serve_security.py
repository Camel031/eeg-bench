"""The service answers only requests addressed to itself, and changes only what its own page asks for."""
from __future__ import annotations

import pytest

from eegbench.serve.security import check_host, check_origin

PORT = 8123


@pytest.mark.parametrize("host", ["127.0.0.1:8123", "localhost:8123", "LocalHost:8123"])
def test_a_request_addressed_to_the_service_passes(host: str) -> None:
    assert check_host(host, PORT) is None


@pytest.mark.parametrize(
    "host",
    [
        None,
        "",
        "127.0.0.1",
        "127.0.0.1:9999",
        "evil.example:8123",
        "127.0.0.1.evil.example:8123",
        "[::1]:8123",
        "localhost:8123@evil.example",
        "localhost.:8123",
        "127.0.0.1:8123:8123",
        "ada@localhost:8123",
        "localhost:",
    ],
)
def test_a_request_addressed_to_any_other_name_or_port_is_refused(host: str | None) -> None:
    refusal = check_host(host, PORT)
    assert refusal is not None and "127.0.0.1:8123" in refusal


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "127.0.0.1:80"])
def test_a_host_without_a_port_names_port_80_as_a_browser_sends_it(host: str) -> None:
    assert check_host(host, 80) is None


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_a_read_needs_no_origin(method: str) -> None:
    assert check_origin(method, {}, PORT) is None


@pytest.mark.parametrize("origin", ["http://127.0.0.1:8123", "http://localhost:8123"])
def test_a_change_from_the_service_page_passes(origin: str) -> None:
    assert check_origin("POST", {"Origin": origin}, PORT) is None


@pytest.mark.parametrize(
    "origin",
    [
        None,
        "null",
        "http://evil.example",
        "http://evil.example:8123",
        "http://localhost.evil.example:8123",
        "http://127.0.0.1:9999",
        "https://127.0.0.1:8123",
    ],
)
def test_a_change_from_any_other_origin_is_refused(origin: str | None) -> None:
    headers = {} if origin is None else {"Origin": origin}
    refusal = check_origin("DELETE", headers, PORT)
    assert refusal is not None and "own page" in refusal


def test_a_method_in_lower_case_is_not_taken_for_a_read() -> None:
    refusal = check_origin("get", {}, PORT)
    assert refusal is not None and "own page" in refusal


def test_a_change_to_a_service_on_port_80_comes_from_an_origin_without_a_port() -> None:
    assert check_origin("POST", {"Origin": "http://127.0.0.1"}, 80) is None
    assert check_origin("POST", {"Origin": "http://127.0.0.1:8123"}, 80) is not None
