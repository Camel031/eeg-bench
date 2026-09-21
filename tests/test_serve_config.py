"""serve.yaml is read once and every wrong item is refused by name, never silently ignored.

A configuration that is half read is worse than one that is not read at all: the
service would run with a limit the administrator thinks they set. So each test
here writes one file with one thing wrong in it and asks for the key in the
message, and the whole-file test asks for every field back with its own type.
"""
from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType

import pytest

from eegbench.cli import REFUSED
from eegbench.errors import EegBenchRefusal
from eegbench.serve.check import DEFAULT_LIMIT
from eegbench.serve.config import (
    CONFIG_KEYS,
    DEFAULT_EXTRA_SLOTS,
    DEFAULT_SERVER_SLOTS,
    DEFAULT_SWEEP_POINTS,
    LIMIT_KEYS,
    LOCAL_MODE,
    QUEUE_DIRECTORY_NAME,
    SERVER_MODE,
    ServeConfig,
    ServeLimits,
)
from eegbench.serve.jobs import JOBS_DIRECTORY, JobQueue

COMPLETE = """\
mode: server
socket: {socket}
results_dir: {results}
queue_dir: {queue}
cache_dir: {cache}
log_file: {log}
data_roots:
  seed: {seed}
limits:
  slots: 2
  extra_slots: 1
  start_now_accounts: [ada, bob]
  sweep_points: 200
  n_jobs: 8
  devices: [cpu]
  job_days: 30
admins: [ada]
"""


def _write(path: Path, text: str) -> Path:
    """Write one configuration file, so every test says only what it is about."""
    path.write_text(text, encoding="utf-8")
    return path


def _refusal(path: Path, text: str) -> str:
    """Load a configuration that must be refused, and hand back what the message says about it.

    The file's own path is taken out first. pytest names a tmp_path directory after
    the test that asked for it, so a message that begins with that path already
    contains words like "empty", "socket" or "local", and an assertion for one of
    them would pass however the refusal itself was worded. That the message names
    the file is its own guarantee, pinned by its own test below.
    """
    with pytest.raises(EegBenchRefusal) as caught:
        ServeConfig.load(_write(path, text))
    return str(caught.value).replace(str(path), "<config>")


@pytest.fixture()
def complete(tmp_path: Path) -> Path:
    """A server-mode file whose every directory already exists, so nothing but the keys is under test."""
    for name in ("socket_dir", "runs", "queue", "cache", "logs", "data"):
        (tmp_path / name).mkdir()
    return _write(
        tmp_path / "serve.yaml",
        COMPLETE.format(
            socket=(tmp_path / "socket_dir" / "eegbench.sock").as_posix(),
            results=(tmp_path / "runs").as_posix(),
            queue=(tmp_path / "queue").as_posix(),
            cache=(tmp_path / "cache").as_posix(),
            log=(tmp_path / "logs" / "serve.log").as_posix(),
            seed=(tmp_path / "data").as_posix(),
        ),
    )


def test_every_field_of_a_complete_file_is_read_with_its_own_type(complete: Path, tmp_path: Path) -> None:
    config = ServeConfig.load(complete)
    assert config.mode == SERVER_MODE and config.is_server
    assert config.socket == tmp_path / "socket_dir" / "eegbench.sock"
    assert config.results_dir == tmp_path / "runs"
    assert config.queue_dir == tmp_path / "queue"
    assert config.cache_dir == tmp_path / "cache"
    assert config.log_file == tmp_path / "logs" / "serve.log"
    assert config.data_roots == {"seed": tmp_path / "data"}
    assert config.admins == ("ada",)
    assert config.source == complete
    assert config.limits == ServeLimits(
        slots=2,
        extra_slots=1,
        start_now_accounts=("ada", "bob"),
        sweep_points=200,
        n_jobs=8,
        devices=("cpu",),
        job_days=30,
    )
    assert isinstance(config.socket, Path) and isinstance(config.results_dir, Path)
    assert isinstance(config.data_roots["seed"], Path)
    assert all(isinstance(name, str) for name in config.admins + config.limits.devices)
    assert isinstance(config.limits.slots, int) and isinstance(config.limits.job_days, int)


def test_a_complete_file_is_frozen_and_its_data_roots_cannot_be_written_to(complete: Path, tmp_path: Path) -> None:
    config = ServeConfig.load(complete)
    with pytest.raises(FrozenInstanceError):
        config.results_dir = tmp_path  # type: ignore[misc]
    with pytest.raises(TypeError):
        config.data_roots["seed"] = tmp_path  # type: ignore[index]


def test_local_mode_needs_no_file_and_has_no_limits(tmp_path: Path) -> None:
    config = ServeConfig.local(tmp_path / "runs")
    assert config.mode == LOCAL_MODE and not config.is_server
    assert config.results_dir == tmp_path / "runs"
    assert config.queue_dir == tmp_path / "runs" / QUEUE_DIRECTORY_NAME
    assert config.socket is None and config.cache_dir is None and config.log_file is None
    assert config.data_roots == MappingProxyType({})
    assert config.admins == ()
    assert config.limits == ServeLimits()
    assert config.limits.slots == 0 and config.limits.job_days == 0
    assert config.limits.extra_slots == 1 and config.limits.n_jobs == 0
    assert config.limits.start_now_accounts == () and config.limits.devices == ()
    assert config.limits.sweep_points == DEFAULT_SWEEP_POINTS
    assert config.source is None


def test_the_queue_directory_name_is_the_one_the_queue_itself_uses() -> None:
    assert QUEUE_DIRECTORY_NAME == JOBS_DIRECTORY


def test_the_default_sweep_limit_is_the_one_the_check_already_applies() -> None:
    assert DEFAULT_SWEEP_POINTS == DEFAULT_LIMIT


def test_the_slot_defaults_are_the_ones_the_queue_itself_applies() -> None:
    """A file that leaves a slot count out must mean what the queue would have done on its own."""
    parameters = inspect.signature(JobQueue.__init__).parameters
    assert DEFAULT_SERVER_SLOTS == 1 and parameters["slots"].default == DEFAULT_SERVER_SLOTS
    assert DEFAULT_EXTRA_SLOTS == 1 and parameters["extra_slots"].default == DEFAULT_EXTRA_SLOTS


def _server_file(tmp_path: Path, limits: str) -> Path:
    """A smallest server-mode file, with whatever limits section the test is about."""
    room = tmp_path / "socket_dir"
    room.mkdir(exist_ok=True)
    return _write(
        tmp_path / "serve.yaml",
        f"mode: server\nsocket: {(room / 'eegbench.sock').as_posix()}\n"
        f"results_dir: {tmp_path.as_posix()}\n{limits}",
    )


@pytest.mark.parametrize("limits", ["", "limits:\n  n_jobs: 4\n"])
def test_a_server_that_names_no_slot_limit_runs_one_job_at_a_time(tmp_path: Path, limits: str) -> None:
    """Server mode is several people on one machine, so a forgotten slot count must not mean no limit."""
    config = ServeConfig.load(_server_file(tmp_path, limits))
    assert config.limits.slots == 1 and config.limits.slots == DEFAULT_SERVER_SLOTS
    assert config.limits.extra_slots == DEFAULT_EXTRA_SLOTS


def test_a_server_that_wants_no_slot_limit_says_so_and_is_believed(tmp_path: Path) -> None:
    config = ServeConfig.load(_server_file(tmp_path, "limits:\n  slots: 0\n"))
    assert config.limits.slots == 0


def test_a_file_that_names_no_queue_directory_puts_the_queue_under_the_results(tmp_path: Path) -> None:
    config = ServeConfig.load(_write(tmp_path / "serve.yaml", f"results_dir: {(tmp_path / 'runs').as_posix()}\n"))
    assert config.queue_dir == tmp_path / "runs" / QUEUE_DIRECTORY_NAME
    assert config.mode == LOCAL_MODE
    assert config.limits == ServeLimits()


def test_a_relative_path_resolves_against_the_file_not_the_working_directory(tmp_path: Path) -> None:
    room = tmp_path / "etc"
    room.mkdir()
    (room / "data").mkdir()
    config = ServeConfig.load(
        _write(room / "serve.yaml", "results_dir: runs\nqueue_dir: ../queue\ndata_roots:\n  seed: data\n")
    )
    assert config.results_dir == room / "runs"
    assert config.queue_dir == room.parent / "queue"
    assert config.data_roots["seed"] == room / "data"


def test_an_unknown_key_is_refused_with_that_key_named(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nslotz: 2\n")
    assert "slotz" in message
    assert all(key in message for key in CONFIG_KEYS)


def test_an_unknown_key_under_limits_is_refused_with_its_full_path(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  slotz: 2\n")
    assert "limits.slotz" in message
    assert all(key in message for key in LIMIT_KEYS)


def test_a_key_of_the_wrong_type_is_refused_with_that_key_named(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", "results_dir: 3\n")
    assert "results_dir" in message and "3" in message


def test_a_limit_of_the_wrong_type_is_refused_with_that_key_named(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  slots: two\n"
    )
    assert "limits.slots" in message and "two" in message


def test_a_negative_slot_count_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  slots: -1\n")
    assert "limits.slots" in message and "-1" in message


@pytest.mark.parametrize("key", ["extra_slots", "n_jobs", "job_days"])
def test_a_negative_limit_is_refused_with_that_key_named(tmp_path: Path, key: str) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  {key}: -2\n")
    assert f"limits.{key}" in message and "-2" in message


@pytest.mark.parametrize("points", ["0", "-5"])
def test_a_sweep_limit_below_one_point_is_refused(tmp_path: Path, points: str) -> None:
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  sweep_points: {points}\n"
    )
    assert "limits.sweep_points" in message and points in message


def test_a_slot_count_written_as_true_is_refused_rather_than_counted_as_one(tmp_path: Path) -> None:
    """Python would read True as 1, so a file that says `slots: true` would silently run one job at a time."""
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  slots: true\n")
    assert "limits.slots" in message and "whole number" in message and "True" in message


def test_limits_that_are_not_a_mapping_are_refused_with_the_keys_listed(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  - slots\n")
    assert "limits must be a mapping" in message and all(key in message for key in LIMIT_KEYS)


def test_a_path_written_as_an_empty_string_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", 'results_dir: ""\n')
    assert "results_dir" in message and "an empty value" in message


def test_a_service_log_under_something_that_is_not_a_directory_is_refused(tmp_path: Path) -> None:
    """The log's parent is a file, so the service could never open the log it was told to write."""
    occupied = tmp_path / "taken"
    occupied.write_text("not a directory\n", encoding="utf-8")
    message = _refusal(
        tmp_path / "serve.yaml",
        f"results_dir: {tmp_path.as_posix()}\nlog_file: {(occupied / 'serve.log').as_posix()}\n",
    )
    assert "cannot be written" in message and f"{occupied} is a file" in message


def test_a_socket_path_that_is_an_existing_directory_is_refused(tmp_path: Path) -> None:
    room = tmp_path / "runs"
    room.mkdir()
    message = _refusal(
        tmp_path / "serve.yaml",
        f"mode: server\nsocket: {room.as_posix()}\nresults_dir: {room.as_posix()}\n",
    )
    assert "not a socket file" in message and str(room) in message


def test_data_roots_that_are_not_a_mapping_are_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\ndata_roots:\n  - seed\n")
    assert "data_roots must be a mapping" in message and "seed" in message


def test_a_data_root_with_no_dataset_id_is_refused(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml", f'results_dir: {tmp_path.as_posix()}\ndata_roots:\n  "": /data/seed\n'
    )
    assert "data_roots" in message and "empty dataset id" in message


def test_a_server_that_names_no_socket_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"mode: server\nresults_dir: {tmp_path.as_posix()}\n")
    assert "socket" in message


def test_a_socket_whose_directory_does_not_exist_is_refused(tmp_path: Path) -> None:
    missing = tmp_path / "run" / "eegbench" / "eegbench.sock"
    message = _refusal(
        tmp_path / "serve.yaml",
        f"mode: server\nsocket: {missing.as_posix()}\nresults_dir: {tmp_path.as_posix()}\n",
    )
    assert "socket" in message and str(missing.parent) in message


def test_a_socket_in_local_mode_is_refused_rather_than_ignored(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml",
        f"mode: local\nsocket: {(tmp_path / 'eegbench.sock').as_posix()}\nresults_dir: {tmp_path.as_posix()}\n",
    )
    assert "socket" in message and "local" in message


def test_a_mode_that_is_neither_local_nor_server_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"mode: cluster\nresults_dir: {tmp_path.as_posix()}\n")
    assert "mode" in message and "cluster" in message


def test_a_results_directory_that_is_a_file_is_refused(tmp_path: Path) -> None:
    occupied = tmp_path / "runs"
    occupied.write_text("not a directory\n", encoding="utf-8")
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {occupied.as_posix()}\n")
    assert "results_dir" in message and str(occupied) in message


@pytest.mark.parametrize("key", ["queue_dir", "cache_dir"])
def test_another_directory_that_is_a_file_is_refused_with_that_key_named(tmp_path: Path, key: str) -> None:
    occupied = tmp_path / "taken"
    occupied.write_text("not a directory\n", encoding="utf-8")
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\n{key}: {occupied.as_posix()}\n"
    )
    assert key in message and str(occupied) in message


def test_a_log_file_that_is_a_directory_is_refused(tmp_path: Path) -> None:
    room = tmp_path / "logs"
    room.mkdir()
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlog_file: {room.as_posix()}\n"
    )
    assert "log_file" in message and str(room) in message


def test_a_device_that_is_not_a_string_is_refused(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  devices: [cpu, 7]\n"
    )
    assert "limits.devices[1]" in message and "7" in message


def test_a_device_list_that_is_a_bare_string_is_refused(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nlimits:\n  devices: cpu\n"
    )
    assert "limits.devices" in message and "cpu" in message


def test_an_admin_that_is_not_a_string_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\nadmins: [ada, 12]\n")
    assert "admins[1]" in message and "12" in message


def test_a_start_now_account_that_is_not_a_string_is_refused(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml",
        f"results_dir: {tmp_path.as_posix()}\nlimits:\n  start_now_accounts: [3.5]\n",
    )
    assert "limits.start_now_accounts[0]" in message and "3.5" in message


def test_a_data_root_that_is_not_a_path_is_refused_with_its_dataset_named(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml", f"results_dir: {tmp_path.as_posix()}\ndata_roots:\n  seed: 5\n"
    )
    assert "data_roots.seed" in message and "5" in message


def test_a_duplicate_key_is_refused_with_that_key_named(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path / "serve.yaml",
        f"results_dir: {tmp_path.as_posix()}\nlimits:\n  slots: 2\n  slots: 4\n",
    )
    assert "slots" in message and "duplicate" in message


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", "- mode: server\n- results_dir: /srv/runs\n")
    assert "mapping" in message and "<config>" in message


def test_a_refusal_names_the_file_it_was_read_from(tmp_path: Path) -> None:
    """The message begins with the path, so an administrator with two files knows which one is wrong."""
    path = _write(tmp_path / "serve.yaml", "mode: cluster\nresults_dir: .\n")
    with pytest.raises(EegBenchRefusal) as caught:
        ServeConfig.load(path)
    assert str(caught.value).startswith(str(path))


def test_an_empty_file_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", "\n")
    assert "empty" in message and all(key in message for key in CONFIG_KEYS)


def test_a_file_that_names_no_results_directory_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path / "serve.yaml", "mode: local\n")
    assert "results_dir" in message


def test_a_file_that_is_not_there_is_refused_by_name(tmp_path: Path) -> None:
    missing = tmp_path / "absent.yaml"
    with pytest.raises(EegBenchRefusal) as caught:
        ServeConfig.load(missing)
    assert str(missing) in str(caught.value)


def test_every_refusal_is_the_kind_the_cli_turns_into_exit_code_two(tmp_path: Path) -> None:
    """The CLI answers an EegBenchRefusal with a "refused:" line and exit code 2, and nothing else."""
    assert REFUSED == 2
    wrong = [
        "\n",
        "- mode: server\n",
        "mode: cluster\nresults_dir: .\n",
        f"results_dir: {tmp_path.as_posix()}\nslotz: 1\n",
        f"results_dir: {tmp_path.as_posix()}\nlimits:\n  slots: -1\n",
        f"results_dir: {tmp_path.as_posix()}\nlimits:\n  sweep_points: 0\n",
        f"mode: server\nresults_dir: {tmp_path.as_posix()}\n",
        f"results_dir: {tmp_path.as_posix()}\nadmins: [3]\n",
    ]
    for index, text in enumerate(wrong):
        path = _write(tmp_path / f"serve_{index}.yaml", text)
        with pytest.raises(EegBenchRefusal) as caught:
            ServeConfig.load(path)
        assert isinstance(caught.value, EegBenchRefusal)
        assert str(caught.value).strip()


def test_who_may_administer_start_now_and_which_devices_a_spec_may_ask_for(complete: Path) -> None:
    config = ServeConfig.load(complete)
    assert config.is_admin("ada") and not config.is_admin("cleo")
    assert config.may_start_now("bob") and not config.may_start_now("cleo")
    assert config.allows_device("cpu") and not config.allows_device("cuda")
    assert config.allows_n_jobs(8) and not config.allows_n_jobs(9)


def test_an_empty_list_and_a_zero_limit_mean_no_restriction(tmp_path: Path) -> None:
    config = ServeConfig.local(tmp_path)
    assert config.may_start_now("anyone")
    assert config.allows_device("cuda") and config.allows_device("cpu")
    assert config.allows_n_jobs(1024)
    assert not config.is_admin("anyone")
