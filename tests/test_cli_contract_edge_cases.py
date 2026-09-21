"""The CLI contract under the conditions the fourth audit round found it breaking.

Concurrent runs of one spec sharing a results directory, a program defect that
exited like "not comparable", a record path that could not be written only
after the run, out-of-range compare options, a --log-file aimed at a record,
a sweep that exited 1 over data it swept on purpose, a library warning printed
before the refusal, an orphaned log that gave the next record a log of another
name, a sweep that skipped on a record it could not read, and a relative
results directory that depended on the working directory.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
import yaml

import eegbench.compare_records
import eegbench.runner
from conftest import synthetic_spec
from eegbench.cli import _RunLog, main
from eegbench.errors import CapabilityError
from eegbench.record import ResultRecord, free_record_path
from eegbench.runner import run
from eegbench.spec import resolve_spec

SMALL_MODEL: dict[str, Any] = {"id": "random_forest", "n_estimators": 5}


def _small(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(**{"model": SMALL_MODEL, **sections})


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _sweep_file(directory: Path, axes: dict[str, Any]) -> Path:
    _write_yaml(directory / "base.yaml", _small())
    return _write_yaml(directory / "sweep.yaml", {"spec": "base.yaml", "axes": axes})


# Concurrent runs and record names


def test_two_run_logs_opened_for_one_spec_at_once_never_share_a_file(tmp_path: Path) -> None:
    first = _RunLog(tmp_path, "same_stem")
    second = _RunLog(tmp_path, "same_stem")
    try:
        assert first.path != second.path
        assert first.path.is_file() and second.path.is_file()
    finally:
        first.discard()
        second.discard()


def test_a_record_name_taken_while_the_run_computed_moves_to_the_next_free_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    real = eegbench.runner.execute

    def racing(p: Any, **kwargs: Any) -> Any:
        result = real(p, **kwargs)
        free_record_path(runs, p.spec.name, p.fingerprint.experiment, p.fingerprint.run).write_text("{}", encoding="utf-8")
        return result

    monkeypatch.setattr(eegbench.runner, "execute", racing)
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    saved = [path for path in runs.glob("*.json") if path.read_text(encoding="utf-8") != "{}"]
    assert len(saved) == 1 and saved[0].stem.endswith("_2")
    assert ResultRecord.load(saved[0]).folds
    assert (runs / f"{saved[0].stem}.log").is_file()
    assert saved[0].name in out
    assert not list(runs.glob("*.pending*"))


def test_a_record_name_is_free_only_when_its_logs_are_free(tmp_path: Path) -> None:
    (tmp_path / "name_exp_run.log").write_text("", encoding="utf-8")
    assert free_record_path(tmp_path, "name", "exp", "run").name == "name_exp_run_2.json"
    (tmp_path / "name_exp_run_2.failed.log").write_text("", encoding="utf-8")
    assert free_record_path(tmp_path, "name", "exp", "run").name == "name_exp_run_3.json"


def test_a_rerun_after_deleting_the_record_keeps_record_and_log_under_one_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    arguments = ["run", str(_write_yaml(tmp_path / "spec.yaml", _small())), "--quiet", "--results-dir", str(runs)]
    assert main(arguments) == 0
    for record in runs.glob("*.json"):
        record.unlink()
    assert main(arguments) == 0
    capsys.readouterr()
    records = list(runs.glob("*.json"))
    assert len(records) == 1
    assert (runs / f"{records[0].stem}.log").is_file()


def test_a_record_path_that_cannot_be_created_is_refused_before_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("the run started before its record path was checked")

    monkeypatch.setattr(eegbench.runner, "execute", must_not_run)
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    runs = tmp_path / "runs"
    code = main(["run", str(spec), "--quiet", "--results-dir", str(runs), "--out", str(blocker / "sub" / "r.json")])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused: ") and "cannot be written" in err
    assert len(list(runs.glob("*.failed.log"))) == 1
    assert not list(runs.glob("*.pending*"))


# Exit codes


def test_an_internal_error_in_compare_exits_4_not_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    record = run(resolve_spec(_small()))
    first = record.save(tmp_path / "a.json")
    second = record.save(tmp_path / "b.json")

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("a defect in compare")

    monkeypatch.setattr(eegbench.compare_records, "compare_records", broken)
    assert main(["compare", str(first), str(second)]) == 4
    err = capsys.readouterr().err
    assert "internal error" in err and "RuntimeError: a defect in compare" in err


@pytest.mark.parametrize(
    "options", [["--paired-n", "0"], ["--paired-n", "-1"], ["--paired-seed", "-1"], ["--paired-seed", str(2**32)]]
)
def test_compare_options_out_of_range_are_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"), *options])
    assert exited.value.code == 3
    capsys.readouterr()


@pytest.mark.parametrize("value", ["no_equals_sign", "=", "synthetic=", "=somewhere", "no_such_dataset=C:/data"])
def test_a_data_root_that_is_not_a_registered_dataset_and_a_path_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    with pytest.raises(SystemExit) as exited:
        main(["check", str(spec), "--data-root", value])
    assert exited.value.code == 3
    capsys.readouterr()


def test_a_log_file_that_is_not_a_log_is_a_usage_error_and_the_file_is_left_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = tmp_path / "record.json"
    record.write_text('{"kept": true}', encoding="utf-8")
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    with pytest.raises(SystemExit) as exited:
        main(["--log-file", str(record), "show", str(spec)])
    assert exited.value.code == 3
    assert record.read_text(encoding="utf-8") == '{"kept": true}'
    capsys.readouterr()


def test_a_sweep_over_different_data_that_ran_every_point_exits_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sweep = _sweep_file(tmp_path, {"dataset.seed": [0, 1]})
    assert main(["sweep", str(sweep), "--results-dir", str(tmp_path / "runs")]) == 0
    assert "2 comparability group(s)" in capsys.readouterr().out


def test_a_library_warning_is_printed_after_the_refusal_and_kept_in_the_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def warn_then_refuse(*args: object, **kwargs: object) -> None:
        warnings.warn("a library speaks before the refusal", UserWarning)
        raise CapabilityError("the data changed")

    monkeypatch.setattr(eegbench.runner, "execute", warn_then_refuse)
    runs = tmp_path / "runs"
    spec = _write_yaml(tmp_path / "spec.yaml", _small())
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: the data changed")
    assert "warning: UserWarning: a library speaks before the refusal" in err
    failed = list(runs.glob("*.failed.log"))
    assert len(failed) == 1 and "a library speaks before the refusal" in failed[0].read_text(encoding="utf-8")


def test_an_eegbench_warning_logged_while_planning_never_comes_before_the_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "file_hashes.json").write_text("{not json", encoding="utf-8")
    taken = tmp_path / "taken.json"
    taken.write_text("{}", encoding="utf-8")
    execution = {"n_jobs": 1, "hash_cache": True, "cache_dir": str(cache)}
    spec = _write_yaml(tmp_path / "spec.yaml", _small(execution=execution))
    code = main(["run", str(spec), "--results-dir", str(tmp_path / "runs"), "--out", str(taken)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused: ")
    assert "hash cache" in err


# Sweeps and results directories


def test_a_sweep_runs_a_point_again_when_its_existing_record_cannot_be_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    sweep = _sweep_file(tmp_path, {"model.n_estimators": [3, 4]})
    assert main(["sweep", str(sweep), "--results-dir", str(runs)]) == 0
    sorted(runs.glob("*.json"))[0].write_text("{not json", encoding="utf-8")
    assert main(["sweep", str(sweep), "--results-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "cannot be read" in out
    assert len(list(runs.glob("*.json"))) == 3


def test_a_relative_results_dir_in_a_spec_is_resolved_against_the_spec_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = tmp_path / "specs"
    specs.mkdir()
    spec = _write_yaml(specs / "spec.yaml", _small(execution={"n_jobs": 1, "results_dir": "out"}))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert main(["run", str(spec), "--quiet"]) == 0
    capsys.readouterr()
    assert list((specs / "out").glob("*.json"))
    assert not (elsewhere / "out").exists()
