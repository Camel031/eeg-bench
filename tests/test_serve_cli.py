"""eegbench serve on the command line: its refusals, its link, its socket, its log and a clean stop.

Local mode is what this machine runs, so it is tested as it is started. Server
mode needs a Unix socket, which this Python does not have on Windows, so what
is tested there is everything the command decides before and around the socket:
the configuration it refuses, the message it prints, and where it puts its log.
Taking the socket itself is `channel.listen`'s, and is tested there.
"""
from __future__ import annotations

import http.client
import logging
import queue
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from eegbench.cli import SERVE_LOG_NAME, _serve_log_path, main
from eegbench.errors import EegBenchRefusal
from eegbench.serve.config import ServeConfig
from eegbench.serve.transport import LocalService, ServerService


def _interrupted(self: LocalService) -> None:
    raise KeyboardInterrupt


@pytest.fixture(autouse=True)
def never_really_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test in this file may reach a real accept loop, whatever it was written to expect.

    Most of the tests here call `main(["serve", ...])` for a refusal and assert
    the exit code, without putting anything in the place of `serve_forever`. On
    the day one of those refusals stops happening, the command does what it is
    asked: it opens the service and never returns. The test does not go red, it
    hangs, and it takes the whole run with it, so what a person sees is a job
    killed for taking too long rather than a named failure.

    Standing in for the loop turns that back into an assertion: the command
    returns 0 instead of the refusal's 2 or 3, and the test that lost its
    refusal is the one that fails. A test that means to run the loop replaces
    this with its own stand-in, which is applied after this one and wins.
    """
    monkeypatch.setattr(LocalService, "serve_forever", _interrupted)
    monkeypatch.setattr(ServerService, "serve_forever", _interrupted)


def _config_file(tmp_path: Path, body: str) -> Path:
    """Write a serve.yaml; paths go in with forward slashes, which YAML reads as written on Windows too."""
    path = tmp_path / "serve.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def _server_config(tmp_path: Path, extra: str = "", *, log_file: bool = True) -> Path:
    """A server-mode serve.yaml; it carries a log_file, because server mode is refused without one."""
    (tmp_path / "run").mkdir(exist_ok=True)
    named = f"log_file: {(tmp_path / 'service' / SERVE_LOG_NAME).as_posix()}\n" if log_file else ""
    return _config_file(
        tmp_path,
        "mode: server\n"
        f"socket: {(tmp_path / 'run' / 'eegbench.sock').as_posix()}\n"
        f"results_dir: {(tmp_path / 'runs').as_posix()}\n"
        "admins: [ada]\n" + named + extra,
    )


def _without_a_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the server-mode command without taking a socket, which this Python cannot do on Windows."""
    monkeypatch.setattr(ServerService, "open", lambda self: None)
    monkeypatch.setattr(ServerService, "serve_forever", _interrupted)


def test_a_port_outside_the_range_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["serve", "--port", "70000"])
    assert stopped.value.code == 3
    assert "65535" in capsys.readouterr().err


def test_a_results_directory_that_is_a_file_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "runs"
    target.write_text("", encoding="utf-8")
    assert main(["serve", "--results-dir", str(target)]) == 2
    assert capsys.readouterr().err.startswith("refused:")


def test_a_results_directory_that_cannot_be_created_is_refused_as_such(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "afile"
    blocker.write_text("", encoding="utf-8")
    with LocalService(tmp_path, user="ada") as probe:
        port = probe.port
    assert main(["serve", "--results-dir", str(blocker / "runs"), "--port", str(port)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "results directory" in err
    with LocalService(tmp_path, port=port, user="ada"):
        pass


def test_a_port_in_use_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with LocalService(tmp_path, user="ada") as taken:
        assert main(["serve", "--results-dir", str(tmp_path), "--port", str(taken.port)]) == 2
    assert f"port {taken.port}" in capsys.readouterr().err


def test_a_log_that_cannot_be_written_is_refused_and_the_port_released(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "eegbench-serve.log").mkdir()
    with LocalService(tmp_path, user="ada") as probe:
        port = probe.port
    assert main(["serve", "--results-dir", str(tmp_path), "--port", str(port)]) == 2
    assert "service log" in capsys.readouterr().err
    with LocalService(tmp_path, port=port, user="ada"):
        pass


def test_ctrl_c_stops_the_service_with_exit_code_0_and_releases_the_port(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ports: list[int] = []

    def interrupted(self: LocalService) -> None:
        ports.append(self.port)
        raise KeyboardInterrupt

    monkeypatch.setattr(LocalService, "serve_forever", interrupted)
    assert main(["serve", "--results-dir", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert f"open   http://127.0.0.1:{ports[0]}/?code=" in printed
    assert printed.rstrip().endswith("stopped")
    with LocalService(tmp_path, port=ports[0], user="ada"):
        pass


def test_log_lines_reach_the_console_while_serving_and_the_log_handlers_come_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    during: list[str] = []

    def serving(self: LocalService) -> None:
        logging.getLogger("eegbench.serve").warning("a line written while serving")
        during.append(capsys.readouterr().err)
        raise KeyboardInterrupt

    monkeypatch.setattr(LocalService, "serve_forever", serving)
    before = list(logging.getLogger("eegbench").handlers)
    assert main(["serve", "--results-dir", str(tmp_path)]) == 0
    assert "a line written while serving" in during[0]
    assert logging.getLogger("eegbench").handlers == before
    written = (tmp_path / "eegbench-serve.log").read_text(encoding="utf-8")
    assert f"serving {tmp_path}" in written and "a line written while serving" in written


def test_open_hands_the_one_time_link_to_the_browser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(LocalService, "serve_forever", _interrupted)
    assert main(["serve", "--results-dir", str(tmp_path), "--open"]) == 0
    assert len(opened) == 1 and f"open   {opened[0]}" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["compare", "dashboard", "serve"])
def test_the_paired_options_are_explained_in_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([command, "--help"])
    assert stopped.value.code == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "subject resamples for each paired interval" in shown and "seed of those resamples" in shown


def test_a_real_process_prints_a_link_that_signs_a_browser_in(tmp_path: Path) -> None:
    child = subprocess.Popen(
        [sys.executable, "-m", "eegbench.cli", "serve", "--results-dir", str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        for line in child.stdout or ():
            lines.put(line)
        lines.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        link = ""
        while not link:
            line = lines.get(timeout=120)
            assert line is not None, "eegbench serve ended without printing its link"
            if line.startswith("open   "):
                link = line.split()[1]
        parts = urlsplit(link)
        connection = http.client.HTTPConnection(parts.hostname or "127.0.0.1", parts.port, timeout=60)
        try:
            connection.request("GET", f"{parts.path}?{parts.query}")
            response = connection.getresponse()
            assert response.status == 200 and response.getheader("Set-Cookie") is None
            assert b'"credential":"' in response.read()
        finally:
            connection.close()
    finally:
        child.terminate()
        child.wait(timeout=60)
        reader.join(timeout=10)
        if child.stdout is not None:
            child.stdout.close()
    assert (tmp_path / "eegbench-serve.log").is_file()


def test_a_configuration_with_a_key_that_is_not_one_is_refused_with_that_key_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _config_file(tmp_path, f"results_dir: {tmp_path.as_posix()}\nslots: 2\n")
    assert main(["serve", "--config", str(path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "slots is not a key" in err


def test_a_configuration_that_is_not_there_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serve", "--config", str(tmp_path / "missing.yaml")]) == 2
    assert capsys.readouterr().err.startswith("refused:")


def test_a_socket_whose_directory_does_not_exist_is_refused_at_startup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nowhere"
    path = _config_file(
        tmp_path,
        f"mode: server\nsocket: {(missing / 'eegbench.sock').as_posix()}\nresults_dir: {tmp_path.as_posix()}\n",
    )
    assert main(["serve", "--config", str(path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "socket" in err and str(missing) in err


def test_a_results_directory_on_the_command_line_and_in_the_file_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _config_file(tmp_path, f"results_dir: {tmp_path.as_posix()}\n")
    assert main(["serve", "--config", str(path), "--results-dir", str(tmp_path)]) == 2
    assert "--results-dir cannot be given with --config" in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "reason"), [(["--open"], "no browser"), (["--port", "8123"], "not on a port")])
def test_server_mode_refuses_what_only_local_mode_has(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: list[str], reason: str
) -> None:
    path = _server_config(tmp_path)
    assert main(["serve", "--config", str(path), *flag]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and reason in err


def test_server_mode_names_the_socket_and_the_accounts_rule_instead_of_a_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _without_a_socket(monkeypatch)
    path = _server_config(tmp_path)
    assert main(["serve", "--config", str(path)]) == 0
    printed = capsys.readouterr().out
    assert f"serving {tmp_path / 'runs'} on {tmp_path / 'run' / 'eegbench.sock'}" in printed
    assert "administrators: ada" in printed and "every account that may reach the socket" in printed
    assert "open   http://" not in printed and "?code=" not in printed
    assert printed.rstrip().endswith("stopped")


def test_the_server_log_stays_out_of_the_directories_the_group_can_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _without_a_socket(monkeypatch)
    assert main(["serve", "--config", str(_server_config(tmp_path))]) == 0
    assert (tmp_path / "service" / SERVE_LOG_NAME).is_file()
    assert not (tmp_path / "runs" / SERVE_LOG_NAME).exists()
    assert not (tmp_path / "runs" / "jobs" / SERVE_LOG_NAME).exists()


@pytest.mark.parametrize("queue", ["", "queue_dir: {runs}\n", "queue_dir: {other}\n"])
def test_a_server_that_does_not_say_where_its_log_goes_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, queue: str
) -> None:
    """Whatever the queue directory is, including the results directory itself, the answer is the same one."""
    _without_a_socket(monkeypatch)
    extra = queue.format(runs=(tmp_path / "runs").as_posix(), other=(tmp_path / "service" / "queue").as_posix())
    assert main(["serve", "--config", str(_server_config(tmp_path, extra, log_file=False))]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "log_file is missing" in err
    assert not list(tmp_path.rglob(SERVE_LOG_NAME))


def test_a_server_with_no_log_file_is_refused_before_a_directory_of_its_own_is_made(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal comes at startup, before anything is built, which is the difference from refusing it later.

    A configuration that cannot say where its log goes is not a configuration
    this service starts from, so nothing of it is made: no results directory,
    no queue directory, no socket, no job swept.
    """
    _without_a_socket(monkeypatch)
    taken: list[str] = []
    monkeypatch.setattr(ServerService, "__init__", lambda *rest, **more: taken.append("built"))

    assert main(["serve", "--config", str(_server_config(tmp_path, log_file=False))]) == 2

    err = capsys.readouterr().err
    assert err.startswith("refused:") and "log_file is missing" in err
    assert taken == [], "the service was built before the configuration was refused"
    assert not (tmp_path / "runs").exists(), "the results directory was made for a refused configuration"
    assert not (tmp_path / "runs" / "jobs").exists() and not list(tmp_path.rglob(SERVE_LOG_NAME))


def test_what_the_service_does_at_startup_and_at_the_stop_is_in_the_log_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deployment checklist sends an administrator to log_file for the retention line, so it has to be there.

    The sweep runs while the service is being built and the queue writes its
    last line while it is being closed, so the log is opened before the one and
    released after the other.
    """
    monkeypatch.setattr(LocalService, "serve_forever", _interrupted)
    runs = tmp_path / "runs"
    jobs = runs / "jobs" / ("a" * 12)
    jobs.mkdir(parents=True)
    (jobs / "spec.yaml").write_text("run:\n  name: long finished\n", encoding="utf-8")
    (jobs / "job.json").write_text(
        '{"id": "aaaaaaaaaaaa", "kind": "run", "name": "old", "user": "ada", "state": "done", '
        '"ended_utc": "2020-01-01T00:00:00+00:00"}',
        encoding="utf-8",
    )
    named = tmp_path / "logs" / "service.log"
    path = _config_file(
        tmp_path,
        f"results_dir: {runs.as_posix()}\nlog_file: {named.as_posix()}\nlimits:\n  job_days: 1\n",
    )

    assert main(["serve", "--config", str(path)]) == 0

    written = named.read_text(encoding="utf-8")
    assert not jobs.exists(), "the startup sweep did not remove the old job directory"
    assert "retention removed 1 job directory" in written, "the startup line never reached the log file"
    assert "the queue stopped scheduling" in written, "the closing line never reached the log file"


def test_asking_where_a_server_log_goes_without_a_log_file_is_refused_rather_than_answered(tmp_path: Path) -> None:
    """The one place that answers the question refuses it too, so no later caller is given a path to the records."""
    config = ServeConfig(
        results_dir=tmp_path / "runs", queue_dir=tmp_path / "runs", mode="server", socket=tmp_path / "eegbench.sock"
    )
    with pytest.raises(EegBenchRefusal, match="log_file is missing"):
        _serve_log_path(config)
    assert _serve_log_path(ServeConfig.local(tmp_path / "runs")) == tmp_path / "runs" / SERVE_LOG_NAME


def test_the_log_goes_where_the_configuration_says(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LocalService, "serve_forever", _interrupted)
    named = tmp_path / "logs" / "service.log"  # a directory that does not exist yet
    path = _config_file(tmp_path, f"results_dir: {(tmp_path / 'runs').as_posix()}\nlog_file: {named.as_posix()}\n")
    assert main(["serve", "--config", str(path)]) == 0
    assert named.is_file() and f"log    {named}" in capsys.readouterr().out
    assert not (tmp_path / "runs" / SERVE_LOG_NAME).exists()


def test_a_local_configuration_still_prints_the_one_time_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LocalService, "serve_forever", _interrupted)
    path = _config_file(tmp_path, f"results_dir: {(tmp_path / 'runs').as_posix()}\nlimits:\n  slots: 2\n")
    assert main(["serve", "--config", str(path)]) == 0
    printed = capsys.readouterr().out
    assert f"serving {tmp_path / 'runs'} for " in printed and "open   http://127.0.0.1:" in printed
    assert (tmp_path / "runs" / SERVE_LOG_NAME).is_file()


def test_a_local_queue_that_is_the_results_directory_keeps_the_log_with_the_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local mode is one person's own machine, so its log stays with their records whatever the queue is."""
    monkeypatch.setattr(LocalService, "serve_forever", _interrupted)
    runs = tmp_path / "runs"
    path = _config_file(tmp_path, f"results_dir: {runs.as_posix()}\nqueue_dir: {runs.as_posix()}\n")
    assert main(["serve", "--config", str(path)]) == 0
    assert (runs / SERVE_LOG_NAME).is_file()
    assert not (tmp_path / SERVE_LOG_NAME).exists()  # never one directory above the records


@pytest.mark.parametrize(
    ("setting", "named"),
    [("data_roots:\n  seed: {where}\n", "data_roots"), ("cache_dir: {where}\n", "cache_dir")],
)
def test_a_setting_that_reaches_no_run_is_refused_rather_than_silently_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], setting: str, named: str
) -> None:
    """serve.yaml may not say something the service reads and then does not act on."""
    body = f"results_dir: {(tmp_path / 'runs').as_posix()}\n" + setting.format(where=(tmp_path / "data").as_posix())
    assert main(["serve", "--config", str(_config_file(tmp_path, body))]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and f"{named} is set" in err and "until the queue passes it on" in err
