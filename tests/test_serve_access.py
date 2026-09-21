"""The two doors: local mode's one-time link and credential, and server mode's account behind the socket.

Local mode's checks run in a fixed order and end at the session credential.
Server mode has no credential at all, so the same requests are read against the
account the socket named; what both keep is the pair of browser checks, with
the port free in server mode because the person chooses their own SSH forward.
Because that leaves the Origin naming any localhost port, a server-mode change
is held to a second thing a cross-site page cannot send: a JSON content type.
"""
from __future__ import annotations

import getpass

import pytest

from eegbench.serve.access import (
    CHANGE_NEEDS_JSON,
    CHANGE_NEEDS_PAGE,
    NOT_A_PATH,
    NOT_FORWARDED,
    NOT_SIGNED_IN,
    LocalAccess,
    admit,
    admit_server,
    local_user,
)
from eegbench.serve.security import SESSION_HEADER

PORT = 8123
HOST = {"Host": f"127.0.0.1:{PORT}"}
ORIGIN = {"Origin": f"http://127.0.0.1:{PORT}"}
FORWARDED = {"Host": "localhost:8765"}
FORWARDED_ORIGIN = {"Origin": "http://localhost:8765"}
AS_JSON = {"Content-Type": "application/json"}


@pytest.fixture()
def access() -> LocalAccess:
    return LocalAccess(PORT, "ada")


def _signed_in(access: LocalAccess) -> dict[str, str]:
    return {**HOST, SESSION_HEADER: access.credential}


def test_the_printed_code_opens_the_page_with_the_credential(access: LocalAccess) -> None:
    admission = admit("GET", f"/?code={access.code}", HOST, access)
    assert admission.response is None
    assert (admission.user, admission.credential) == ("ada", access.credential)


def test_the_code_works_once_and_a_used_link_goes_home_without_the_credential(access: LocalAccess) -> None:
    first = admit("GET", f"/?code={access.code}", HOST, access)
    assert first.response is None and first.credential == access.credential
    again = admit("GET", f"/?code={access.code}", HOST, access)
    assert again.credential is None and again.response is not None
    assert again.response.status == 303 and again.response.headers["Location"] == "/"


def test_a_wrong_code_goes_home_and_does_not_use_up_the_right_one(access: LocalAccess) -> None:
    wrong = admit("GET", "/?code=guess", HOST, access).response
    assert wrong is not None and wrong.status == 303
    assert admit("GET", f"/?code={access.code}", HOST, access).credential == access.credential


def test_the_page_at_the_root_needs_no_credential_and_gets_none(access: LocalAccess) -> None:
    admission = admit("GET", "/", HOST, access)
    assert admission.response is None and admission.user == "" and admission.credential is None


@pytest.mark.parametrize(
    ("method", "target", "headers"),
    [
        ("HEAD", "/?code={code}", {}),
        ("POST", "/?code={code}", ORIGIN),
        ("GET", "/api/records?code={code}", {}),
        ("GET", "/other?code={code}", {}),
    ],
)
def test_only_a_get_of_the_root_uses_up_the_code(
    access: LocalAccess, method: str, target: str, headers: dict[str, str]
) -> None:
    admit(method, target.format(code=access.code), {**HOST, **headers}, access)
    assert admit("GET", f"/?code={access.code}", HOST, access).credential == access.credential


@pytest.mark.parametrize("target", ["/api/records", "/api/session", "/other"])
def test_without_the_credential_nothing_but_the_page_is_answered(access: LocalAccess, target: str) -> None:
    response = admit("GET", target, HOST, access).response
    assert response is not None and response.status == 401
    assert NOT_SIGNED_IN in response.body.decode("utf-8")


def test_a_refusal_is_json_for_the_api_and_text_elsewhere(access: LocalAccess) -> None:
    api = admit("GET", "/api/records", HOST, access).response
    other = admit("GET", "/other", HOST, access).response
    assert api is not None and api.content_type.startswith("application/json")
    assert other is not None and other.content_type.startswith("text/plain")


@pytest.mark.parametrize("given", ["wrong", "", "another run"])
def test_a_wrong_credential_or_another_runs_credential_is_refused(access: LocalAccess, given: str) -> None:
    value = LocalAccess(PORT, "ada").credential if given == "another run" else given
    response = admit("GET", "/api/records", {**HOST, SESSION_HEADER: value}, access).response
    assert response is not None and response.status == 401


def test_the_credential_admits_its_user(access: LocalAccess) -> None:
    admission = admit("GET", "/api/records", _signed_in(access), access)
    assert admission.response is None and admission.user == "ada" and admission.credential is None


@pytest.mark.parametrize("name", ["credential", SESSION_HEADER])
def test_a_credential_in_the_query_string_is_no_credential(access: LocalAccess, name: str) -> None:
    response = admit("GET", f"/api/records?{name}={access.credential}", HOST, access).response
    assert response is not None and response.status == 401


def test_a_cookie_is_no_credential(access: LocalAccess) -> None:
    cookie = f"{SESSION_HEADER}={access.credential}; eegbench_session_{PORT}={access.credential}"
    response = admit("GET", "/api/records", {**HOST, "Cookie": cookie}, access).response
    assert response is not None and response.status == 401


def test_the_host_is_checked_before_the_credential(access: LocalAccess) -> None:
    headers = {**_signed_in(access), "Host": f"evil.example:{PORT}"}
    response = admit("GET", "/api/records", headers, access).response
    assert response is not None and response.status == 403


def test_a_link_opened_under_a_foreign_host_does_not_use_up_the_code(access: LocalAccess) -> None:
    foreign = admit("GET", f"/?code={access.code}", {"Host": f"evil.example:{PORT}"}, access).response
    assert foreign is not None and foreign.status == 403
    assert admit("GET", f"/?code={access.code}", HOST, access).credential == access.credential


@pytest.mark.parametrize("target", ["//[x]/?code=x", "http://[/api/records", "http://127.0.0.1:8123/api/records"])
def test_a_target_that_is_not_a_plain_path_is_refused_after_the_host_check(access: LocalAccess, target: str) -> None:
    foreign = admit("GET", target, {**_signed_in(access), "Host": f"evil.example:{PORT}"}, access).response
    assert foreign is not None and foreign.status == 403
    own = admit("GET", target, _signed_in(access), access).response
    assert own is not None and own.status == 400


def test_a_change_needs_the_credential_first_and_then_the_page_origin(access: LocalAccess) -> None:
    for origin in ({}, ORIGIN, {"Origin": "http://evil.example"}):
        without_credential = admit("POST", "/api/anything", {**HOST, **origin}, access).response
        assert without_credential is not None and without_credential.status == 401
    without_origin = admit("POST", "/api/anything", _signed_in(access), access).response
    assert without_origin is not None and without_origin.status == 403
    admitted = admit("POST", "/api/anything", {**_signed_in(access), **ORIGIN}, access)
    assert admitted.response is None and admitted.user == "ada"


def test_nothing_the_door_answers_sets_a_cookie(access: LocalAccess) -> None:
    answers = [
        admit("GET", "/?code=guess", HOST, access).response,
        admit("GET", "/api/records", HOST, access).response,
        admit("GET", "/api/records", {"Host": "evil.example:1"}, access).response,
        admit("POST", "/api/anything", _signed_in(access), access).response,
    ]
    assert all(answer is not None and "Set-Cookie" not in answer.headers for answer in answers)


def test_every_run_has_its_own_code_and_credential() -> None:
    first, second = LocalAccess(PORT, "ada"), LocalAccess(PORT, "ada")
    assert first.code != second.code
    assert first.credential != second.credential


def test_the_local_user_falls_back_when_the_account_name_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable() -> str:
        raise OSError("no account name")

    monkeypatch.setattr(getpass, "getuser", unreadable)
    assert local_user() == "local user"


@pytest.mark.parametrize("target", ["/api/records", "/api/session", "/", "/other"])
def test_in_server_mode_a_request_with_no_credential_is_admitted_as_the_account(target: str) -> None:
    admission = admit_server("GET", target, FORWARDED, "ada")
    assert admission.response is None and admission.user == "ada" and admission.credential is None


@pytest.mark.parametrize("target", ["/api/records", "/api/session", "/other"])
def test_in_local_mode_the_same_request_with_no_credential_is_refused(access: LocalAccess, target: str) -> None:
    response = admit("GET", target, HOST, access).response
    assert response is not None and response.status == 401 and NOT_SIGNED_IN in response.body.decode("utf-8")


def test_server_mode_has_no_code_to_exchange_so_the_page_is_the_accounts_own() -> None:
    admission = admit_server("GET", "/?code=whatever", FORWARDED, "ada")
    assert admission.response is None and admission.user == "ada" and admission.credential is None


@pytest.mark.parametrize(
    "host", ["localhost:8765", "127.0.0.1:8765", "LocalHost:8765", "localhost:1", "127.0.0.1:65535", "localhost", "127.0.0.1"]
)
def test_server_mode_takes_the_forwarded_port_the_person_chose(host: str) -> None:
    assert admit_server("GET", "/api/records", {"Host": host}, "ada").response is None


@pytest.mark.parametrize(
    "host",
    [
        "rebound.example:8765",
        "localhost.rebound.example:8765",
        "127.0.0.1.rebound.example:8765",
        "127.0.0.2:8765",
        "[::1]:8765",
        "localhost:",
        "localhost:no",
        "localhost:0",
        "localhost:70000",
        "",
    ],
)
def test_server_mode_refuses_every_other_host(host: str) -> None:
    response = admit_server("GET", "/api/records", {"Host": host}, "ada").response
    assert response is not None and response.status == 403 and NOT_FORWARDED in response.body.decode("utf-8")


@pytest.mark.parametrize("origin", ["http://localhost:8765", "http://127.0.0.1:8765", "http://localhost"])
def test_a_change_in_server_mode_comes_from_the_page_on_the_forwarded_port(origin: str) -> None:
    admission = admit_server("POST", "/api/jobs", {**FORWARDED, **AS_JSON, "Origin": origin}, "ada")
    assert admission.response is None and admission.user == "ada"


@pytest.mark.parametrize(
    "content_type",
    [None, "", "text/plain", "text/plain;charset=UTF-8", "application/x-www-form-urlencoded",
     "multipart/form-data; boundary=x", "application/jsonx", "text/json"],
)
def test_a_change_in_server_mode_that_a_cross_site_form_could_send_is_refused(content_type: str | None) -> None:
    """The Origin alone is not a gate in server mode: it says localhost on some port, and so does every other page.

    A form, an image or a beacon reaches another origin without the browser
    asking the service first, but only as one of three content types. A request
    that says application/json is either same-origin or preflighted, and this
    service answers no preflight, so requiring it is the second lock local mode
    gets from its session credential.
    """
    headers = {**FORWARDED, **FORWARDED_ORIGIN}
    if content_type is not None:
        headers["Content-Type"] = content_type

    response = admit_server("POST", "/api/jobs", headers, "ada").response

    assert response is not None and response.status == 415
    assert CHANGE_NEEDS_JSON in response.body.decode("utf-8")


@pytest.mark.parametrize("content_type", ["application/json", "application/json; charset=utf-8", "APPLICATION/JSON"])
def test_the_content_type_the_page_sends_is_what_a_change_in_server_mode_is_admitted_with(content_type: str) -> None:
    headers = {**FORWARDED, **FORWARDED_ORIGIN, "Content-Type": content_type}
    assert admit_server("POST", "/api/jobs", headers, "ada").response is None


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_every_state_changing_method_in_server_mode_needs_the_json_content_type(method: str) -> None:
    refused = admit_server(method, "/api/jobs", {**FORWARDED, **FORWARDED_ORIGIN}, "ada").response
    assert refused is not None and refused.status == 415
    assert admit_server(method, "/api/jobs", {**FORWARDED, **FORWARDED_ORIGIN, **AS_JSON}, "ada").response is None


def test_local_mode_asks_for_no_content_type_because_the_credential_is_its_second_lock(
    access: LocalAccess
) -> None:
    """Local mode is unchanged: a page on another origin can neither read nor send the session credential."""
    headers = {**HOST, **ORIGIN, SESSION_HEADER: access.credential}
    assert admit("POST", "/api/jobs", headers, access).response is None
    assert admit("POST", "/api/jobs", {**headers, "Content-Type": "text/plain"}, access).response is None


@pytest.mark.parametrize(
    "origin",
    [
        None,
        "",
        "null",
        "http://rebound.example:8765",
        "https://localhost:8765",
        "http://localhost:8765/",
        "http://localhost:8765@rebound.example",
    ],
)
def test_a_change_in_server_mode_from_anywhere_else_is_refused(origin: str | None) -> None:
    headers = FORWARDED if origin is None else {**FORWARDED, "Origin": origin}
    response = admit_server("POST", "/api/jobs", headers, "ada").response
    assert response is not None and response.status == 403 and CHANGE_NEEDS_PAGE in response.body.decode("utf-8")


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_a_read_in_server_mode_needs_no_origin(method: str) -> None:
    assert admit_server(method, "/api/records", FORWARDED, "ada").response is None


def test_the_host_is_checked_before_the_origin_in_server_mode() -> None:
    headers = {"Host": "rebound.example:8765", **FORWARDED_ORIGIN}
    response = admit_server("POST", "/api/jobs", headers, "ada").response
    assert response is not None and response.status == 403
    assert NOT_FORWARDED in response.body.decode("utf-8")


@pytest.mark.parametrize("target", ["//[x]/?code=x", "http://[/api/records", "http://localhost:8765/api/records"])
def test_a_target_that_is_not_a_plain_path_is_refused_in_server_mode_too(target: str) -> None:
    foreign = admit_server("GET", target, {"Host": "rebound.example:8765"}, "ada").response
    assert foreign is not None and foreign.status == 403
    own = admit_server("GET", target, FORWARDED, "ada").response
    assert own is not None and own.status == 400 and NOT_A_PATH in own.body.decode("utf-8")


def test_a_server_mode_refusal_is_json_for_the_api_and_text_elsewhere_and_sets_no_cookie() -> None:
    headers = {"Host": "rebound.example:8765"}
    api = admit_server("GET", "/api/records", headers, "ada").response
    other = admit_server("GET", "/other", headers, "ada").response
    assert api is not None and api.content_type.startswith("application/json")
    assert other is not None and other.content_type.startswith("text/plain")
    assert all(answer is not None and "Set-Cookie" not in answer.headers for answer in (api, other))


def test_both_doors_say_the_same_thing_about_a_change_from_another_page(access: LocalAccess) -> None:
    local = admit("POST", "/api/jobs", {**HOST, SESSION_HEADER: access.credential}, access).response
    server = admit_server("POST", "/api/jobs", FORWARDED, "ada").response
    assert local is not None and server is not None
    assert local.status == server.status == 403
    assert local.body == server.body and CHANGE_NEEDS_PAGE in local.body.decode("utf-8")
