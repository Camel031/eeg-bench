"""Records that can be read back, comparisons that read numbers, and a CLI that tells refusals from crashes."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from conftest import synthetic_spec
from eegbench.cli import main
from eegbench.compare_records import compare_records
from eegbench.errors import RecordError
from eegbench.record import ResultRecord, free_record_path, jsonable
from eegbench.runner import run
from eegbench.spec import resolve_spec
from eegbench.sweep import load_sweep
from eegbench.verify import verify_record


@pytest.fixture(scope="module")
def record() -> ResultRecord:
    return run(resolve_spec(synthetic_spec()))


def _write_spec(path: Path, spec: dict) -> Path:
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def test_a_record_round_trips_through_disk(record: ResultRecord, tmp_path: Path) -> None:
    path = record.save(tmp_path / "r.json")
    loaded = ResultRecord.load(path)
    assert loaded.fingerprint["run"] == record.fingerprint["run"]
    assert loaded.summary["value"] == record.summary["value"]
    assert (loaded.folds[0].rows["y_pred"] == record.folds[0].rows["y_pred"]).all()


def test_a_record_is_never_overwritten_and_the_next_free_path_is_offered(record: ResultRecord, tmp_path: Path) -> None:
    fingerprint = record.fingerprint
    first = free_record_path(tmp_path, "run", fingerprint["experiment"], fingerprint["run"])
    record.save(first)
    with pytest.raises(RecordError, match="never overwritten"):
        record.save(first)
    second = free_record_path(tmp_path, "run", fingerprint["experiment"], fingerprint["run"])
    assert second != first and second.stem.endswith("_2")


def test_an_edited_record_is_detected_on_load(record: ResultRecord, tmp_path: Path) -> None:
    path = record.save(tmp_path / "r.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fingerprint"]["fields"]["model.n_estimators"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RecordError, match="edited"):
        ResultRecord.load(path)


def test_a_record_from_another_schema_version_is_refused(record: ResultRecord, tmp_path: Path) -> None:
    path = record.save(tmp_path / "r.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RecordError, match="schema version"):
        ResultRecord.load(path)


def test_non_finite_numbers_are_written_as_null() -> None:
    assert jsonable({"a": float("nan"), "b": [float("inf"), 1.0]}) == {"a": None, "b": [None, 1.0]}


def test_the_same_experiment_with_different_numbers_is_a_clash(record: ResultRecord) -> None:
    tampered = copy.deepcopy(record)
    tampered.summary = {**record.summary, "per_run": {"model=42": 0.123}, "value": 0.123}
    report = compare_records([record, tampered], names=["original", "tampered"])
    assert report.clashes
    assert "same experiment" in report.clashes[0]


def test_a_rerun_of_a_record_reproduces_every_fold(record: ResultRecord) -> None:
    report = verify_record(record)
    assert report.reproduced, report.explain()


def test_a_record_whose_predictions_were_changed_does_not_verify(record: ResultRecord) -> None:
    tampered = copy.deepcopy(record)
    predictions = tampered.folds[0].rows["y_pred"].copy()
    predictions[0] = (predictions[0] + 1) % 3
    tampered.folds[0].rows = {**tampered.folds[0].rows, "y_pred": predictions}
    report = verify_record(tampered)
    assert not report.reproduced
    assert "y_pred" in report.explain()


def test_cli_compare_reads_numbers_and_refuses_across_groups(record: ResultRecord, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    other = run(resolve_spec(synthetic_spec(protocol={"id": "within_subject_cross_session", "exclude_trials": []})))
    record.save(tmp_path / "a.json")
    other.save(tmp_path / "b.json")
    code = main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--paired-n", "50"])
    out = capsys.readouterr().out
    assert code == 1
    assert "2 comparability group(s)" in out
    assert "protocol.exclude_trials" in out


def test_cli_run_writes_the_record_and_a_log_next_to_it(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    spec = synthetic_spec(statistics={"subject_bootstrap": {"n": 50}})
    path = _write_spec(tmp_path / "spec.yaml", spec)
    code = main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert code == 0
    assert "interval" in out
    records = list((tmp_path / "runs").glob("*.json"))
    logs = list((tmp_path / "runs").glob("*.log"))
    assert len(records) == 1 and len(logs) == 1
    assert "fold" in logs[0].read_text(encoding="utf-8")


def test_cli_check_negotiates_without_running(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = _write_spec(tmp_path / "spec.yaml", synthetic_spec())
    assert main(["check", str(path)]) == 0
    assert capsys.readouterr().out.startswith("ok: ")


def test_cli_prints_a_refusal_for_a_bad_parameter_without_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = _write_spec(tmp_path / "spec.yaml", synthetic_spec(smoother={"id": "kalman_local_level", "reset": "per_clip"}))
    code = main(["show", str(path)])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("refused: ")
    assert "Traceback" not in err


def test_cli_reports_an_internal_error_with_its_own_exit_code_instead_of_calling_it_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import eegbench.runner

    def broken(*args: object, **kwargs: object) -> None:
        raise KeyError("an internal defect")

    monkeypatch.setattr(eegbench.runner, "execute", broken)
    path = _write_spec(tmp_path / "spec.yaml", synthetic_spec())
    assert main(["run", str(path), "--quiet", "--results-dir", str(tmp_path / "runs")]) == 4
    err = capsys.readouterr().err
    assert "Traceback" in err and "refused:" not in err
    failed = list((tmp_path / "runs").glob("*.failed.log"))
    assert len(failed) == 1
    text = failed[0].read_text(encoding="utf-8")
    assert "an internal defect" in text and "Traceback" in text
    assert not list((tmp_path / "runs").glob("*.json"))


def test_a_sweep_moves_swept_common_ground_to_the_axis_and_resumes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    _write_spec(tmp_path / "base.yaml", synthetic_spec())
    (tmp_path / "sweep.yaml").write_text(
        "spec: base.yaml\naxes:\n  task.coverage.skip_after_boundary_sec: [0, 4]\n  smoother.alpha: [0.05]\n",
        encoding="utf-8",
    )
    points = load_sweep(tmp_path / "sweep.yaml")
    assert len(points) == 2
    assert all(point.spec.section("comparability")["tiers"] == {"task.coverage.skip_after_boundary_sec": 2} for point in points)

    arguments = ["sweep", str(tmp_path / "sweep.yaml"), "--results-dir", str(tmp_path / "runs")]
    assert main(arguments) == 0
    first = capsys.readouterr().out
    assert first.count("run    ") == 2
    assert "1 comparability group(s)" in first
    assert main(arguments) == 0
    assert capsys.readouterr().out.count("skip   ") == 2
