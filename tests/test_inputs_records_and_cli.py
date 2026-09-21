"""Files a user hands to eegbench, records read back, and the CLI contract around them.

A spec that is not UTF-8, a path that is a directory, a sweep file that is not
there, a record whose fingerprint or spec was edited with the digest
recomputed: each is the user's mistake and has to come back as a refusal. The
CLI keeps its exit codes apart (0 done, 1 not comparable or not reproduced,
2 refused, 3 malformed command line), prints a refusal before the log path,
and leaves a log for refusals, internal errors and interruptions alike.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

import eegbench.runner
from eegbench.cache import HashCache
from conftest import synthetic_spec
from eegbench.cli import main
from eegbench.errors import RecordError, SpecError
from eegbench.record import ResultRecord, content_digest
from eegbench.runner import run
from eegbench.spec import load_spec_file, resolve_spec
from eegbench.sweep import load_sweep

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return run(resolve_spec(_small())).save(tmp_path_factory.mktemp("record") / "record.json")


def _payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rewrite_with_digest(path: Path, payload: dict[str, Any]) -> Path:
    payload.pop("content_digest", None)
    payload["content_digest"] = content_digest(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# Spec and sweep files


def test_a_spec_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "latin.yaml"
    path.write_bytes("run: {name: café}\n".encode("latin-1"))
    with pytest.raises(SpecError, match="not UTF-8"):
        load_spec_file(path)


def test_a_spec_path_that_is_a_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="is a directory"):
        load_spec_file(tmp_path)


def test_a_sweep_file_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="does not exist"):
        load_sweep(tmp_path / "missing.yaml")


def test_a_sweep_path_that_is_a_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="is a directory"):
        load_sweep(tmp_path)


# Records read back


def test_a_record_whose_fingerprint_tiers_became_a_list_is_refused_even_with_a_matching_digest(
    saved: Path, tmp_path: Path
) -> None:
    payload = _payload(saved)
    payload["fingerprint"]["tiers"] = list(payload["fingerprint"]["tiers"].items())
    with pytest.raises(RecordError):
        ResultRecord.load(_rewrite_with_digest(tmp_path / "tiers.json", payload))


def test_a_record_whose_spec_no_longer_matches_its_fingerprint_is_refused_even_with_a_matching_digest(
    saved: Path, tmp_path: Path
) -> None:
    payload = _payload(saved)
    payload["spec"]["model"]["n_estimators"] = 500
    with pytest.raises(RecordError, match="disagree on model.n_estimators"):
        ResultRecord.load(_rewrite_with_digest(tmp_path / "spec.json", payload))


def test_loading_a_directory_as_a_record_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RecordError):
        ResultRecord.load(tmp_path)


# CLI exit codes and messages


def test_cli_compare_on_a_directory_is_a_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["compare", str(tmp_path), str(tmp_path)])
    assert code == 2 and capsys.readouterr().err.startswith("refused: ")


def test_cli_compare_exits_1_when_a_record_holds_no_fold(saved: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = replace(ResultRecord.load(saved), folds=[])
    first = empty.save(tmp_path / "a.json")
    second = empty.save(tmp_path / "b.json")
    assert main(["compare", str(first), str(second), "--paired-n", "20"]) == 1
    capsys.readouterr()


def test_a_malformed_command_line_exits_3_not_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["run"])
    assert exited.value.code == 3
    capsys.readouterr()


def test_cli_run_with_an_out_path_under_a_file_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    code = main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs"), "--out", str(blocker / "r.json")])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused: ") and "is a file" in err


def test_cli_run_a_second_time_notes_the_record_that_already_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    arguments = ["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs")]
    assert main(arguments) == 0
    capsys.readouterr()
    assert main(arguments) == 0
    assert "note: 1 record(s) of the same run on the same data already exist" in capsys.readouterr().out
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2
    assert len(list((tmp_path / "runs").glob("*.log"))) == 2


def test_an_internal_error_during_a_run_exits_4_and_leaves_a_failed_log_with_the_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("a defect in eegbench")

    monkeypatch.setattr(eegbench.runner, "execute", broken)
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 4
    err = capsys.readouterr().err
    assert "internal error" in err and "log: " in err and "refused:" not in err
    assert "RuntimeError: a defect in eegbench" in err
    failed = list((tmp_path / "runs").glob("*.failed.log"))
    assert len(failed) == 1
    assert "RuntimeError: a defect in eegbench" in failed[0].read_text(encoding="utf-8")


def test_an_interrupted_run_leaves_a_failed_log_that_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(eegbench.runner, "execute", interrupted)
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 130
    err = capsys.readouterr().err
    assert err.startswith("interrupted") and "log: " in err
    failed = list((tmp_path / "runs").glob("*.failed.log"))
    assert len(failed) == 1
    assert "interrupted by KeyboardInterrupt" in failed[0].read_text(encoding="utf-8")
    assert not list((tmp_path / "runs").glob("*.json"))


def test_the_log_file_option_writes_a_log_for_any_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    log = tmp_path / "logs" / "show.log"
    assert main(["--log-file", str(log), "show", str(spec)]) == 0
    capsys.readouterr()
    assert log.is_file()


def _rewrite_keeping_size_and_mtime(
    path: Path, payload: bytes, *, replace_file: bool
) -> tuple[os.stat_result, os.stat_result]:
    before = path.stat()
    if replace_file:
        path.unlink()
    path.write_bytes(payload)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    return before, path.stat()


@pytest.mark.parametrize("replace_file", [False, True], ids=["edited_in_place", "replaced"])
def test_a_persistent_hash_cache_rehashes_a_file_whose_id_or_ctime_moved(tmp_path: Path, replace_file: bool) -> None:
    data = tmp_path / "recording.mat"
    data.write_bytes(b"a" * 64)
    first = HashCache(tmp_path / "cache").sha256(data)
    before, after = _rewrite_keeping_size_and_mtime(data, b"b" * 64, replace_file=replace_file)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    if (after.st_ino, after.st_ctime_ns) == (before.st_ino, before.st_ctime_ns):
        pytest.skip("this filesystem kept the file id and st_ctime (on Windows st_ctime is the creation time)")
    assert HashCache(tmp_path / "cache").sha256(data) != first
