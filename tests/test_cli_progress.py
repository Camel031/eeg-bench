"""--progress-file on run and sweep, and a run stopped the way a job runner stops one.

The file is what another program reads to follow a run it did not start, so
these tests pin what it holds, that a write that cannot happen never touches
the run, and that a stop signal ends the command as an interruption without
leaving a record behind.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import synthetic_spec
from eegbench import cli
from eegbench.cli import main
from eegbench.record import ResultRecord

TINY_DATASET = {"n_subjects": 2, "n_sessions": 2, "n_trials": 2, "epochs_per_trial": 4, "n_channels": 2}
POLL_SECONDS = 0.02
PATIENCE_SECONDS = 120.0
PROGRESS_KEYS = {
    "points_done", "points_total", "fold_runs_done", "fold_runs_total",
    "point", "fold", "model_seed", "control_seed", "updated_utc",
}


def _spec(**sections: Any) -> dict[str, Any]:
    """The smallest synthetic spec that still runs four folds: two subjects, two sessions, two trials."""
    spec = synthetic_spec(
        dataset=TINY_DATASET,
        assembly={"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0]},
        protocol={"id": "within_subject_cross_session"},
        task={"id": "classification"},
        model={"id": "random_forest", "n_estimators": 5},
    )
    spec.update({name: value for name, value in sections.items()})
    return spec


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_run_writes_its_totals_and_ends_with_every_fold_run_done(tmp_path: Path) -> None:
    spec = _write(
        tmp_path / "spec.yaml",
        _spec(controls={"clip_order_permutation": {"enabled": True}}, seeds={"model": [42, 43], "control": [11, 12]}),
    )
    runs = tmp_path / "runs"
    progress = tmp_path / "follow" / "progress.json"
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs), "--progress-file", str(progress)]) == 0
    record = ResultRecord.load(next(runs.glob("*.json")))
    fold_runs = record.derived["n_folds"] * len(record.derived["model_seeds"]) * len(record.derived["control_seeds"])
    assert fold_runs == len(record.folds) == 16
    written = _read(progress)
    assert written["fold_runs_total"] == fold_runs and written["fold_runs_done"] == fold_runs
    assert written["points_total"] == 1 and written["points_done"] == 1 and written["point"] == "1 of 1"
    assert written["fold"] in {fold.fold_id for fold in record.folds}
    assert written["model_seed"] in record.derived["model_seeds"]
    assert written["control_seed"] in record.derived["control_seeds"]
    assert datetime.fromisoformat(written["updated_utc"]).tzinfo is not None
    assert [path.name for path in progress.parent.iterdir()] == ["progress.json"]


def test_a_reader_following_a_run_never_sees_half_a_progress_file(tmp_path: Path) -> None:
    """A reader holding the file open is what the service does, and on Windows it also blocks the rename."""
    spec = _write(tmp_path / "spec.yaml", _spec(seeds={"model": [42, 43]}))
    runs = tmp_path / "runs"
    progress = tmp_path / "progress.json"
    stop = threading.Event()
    reads: list[str] = []
    reader = threading.Thread(target=_follow, args=(progress, stop, reads), daemon=True)
    reader.start()
    try:
        assert main(["run", str(spec), "--quiet", "--results-dir", str(runs), "--progress-file", str(progress)]) == 0
    finally:
        stop.set()
        reader.join(timeout=PATIENCE_SECONDS)
    assert not reader.is_alive(), "the reader thread outlived the run"
    started = next((index for index, text in enumerate(reads) if text), None)
    assert started is not None, "the reader never saw the progress file"
    after = reads[started:]
    assert len(after) > 50, f"the reader only read the file {len(after)} times, which proves little"
    for text in after:
        try:
            state = json.loads(text)
        except ValueError as error:
            pytest.fail(f"a reader saw half a progress file: {error}; it held {text!r}")
        assert set(state) == PROGRESS_KEYS, f"a reader saw {sorted(state)}"
    record = ResultRecord.load(next(runs.glob("*.json")))
    final = _read(progress)
    assert final["points_done"] == final["points_total"] == 1
    assert final["fold_runs_done"] == final["fold_runs_total"] == len(record.folds) == 8


def test_the_progress_of_a_run_is_written_as_the_folds_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy_on_the_progress_file(monkeypatch)
    spec = _write(tmp_path / "spec.yaml", _spec())
    progress = tmp_path / "progress.json"
    assert main(["run", str(spec), "--quiet", "--results-dir", str(tmp_path / "runs"), "--progress-file", str(progress)]) == 0
    done = [state["fold_runs_done"] for state in seen]
    assert done == sorted(done) and done[0] == 0 and done[-1] == 4
    assert seen[0]["fold_runs_total"] == 0, "the totals are unknown until the run has split its data"
    first_fold = next(state for state in seen if state["fold"] is not None)
    assert first_fold["fold_runs_total"] == 4 and first_fold["fold_runs_done"] == 0
    assert _read(progress) == seen[-1]


@pytest.mark.parametrize("command", ["run", "sweep"])
def test_a_progress_file_that_does_not_end_in_json_is_a_usage_error(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([command, str(tmp_path / "spec.yaml"), "--progress-file", str(tmp_path / "progress.txt")])
    assert stopped.value.code == 3
    assert "must end in .json" in capsys.readouterr().err


def test_a_progress_file_that_cannot_be_written_does_not_stop_the_run(tmp_path: Path) -> None:
    blocker = tmp_path / "afile"
    blocker.write_text("", encoding="utf-8")
    spec = _write(tmp_path / "spec.yaml", _spec())
    runs = tmp_path / "runs"
    progress = blocker / "progress.json"
    assert main(["run", str(spec), "--quiet", "--results-dir", str(runs), "--progress-file", str(progress)]) == 0
    assert not progress.exists() and blocker.read_text(encoding="utf-8") == ""
    assert len(list(runs.glob("*.json"))) == 1


def test_a_sweep_writes_points_done_as_it_goes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path / "base.yaml", _spec())
    sweep = _write(tmp_path / "sweep.yaml", {"spec": "base.yaml", "axes": {"model.n_estimators": [5, 7]}})
    seen = _spy_on_the_progress_file(monkeypatch)
    progress = tmp_path / "progress.json"
    assert main(["sweep", str(sweep), "--results-dir", str(tmp_path / "runs"), "--progress-file", str(progress)]) == 0
    points = [state["points_done"] for state in seen]
    assert points == sorted(points) and points[0] == 0 and points[-1] == 2
    assert all(state["points_total"] == 2 for state in seen)
    ended_first = seen[points.index(1)]
    assert ended_first["point"] == "1 of 2" and ended_first["fold_runs_done"] == ended_first["fold_runs_total"] == 4
    assert any(state["point"] == "2 of 2" for state in seen)
    assert seen[-1]["fold_runs_done"] == seen[-1]["fold_runs_total"] == 8
    assert _read(progress) == seen[-1]


def test_an_interrupted_run_ends_with_130_and_leaves_no_record(tmp_path: Path) -> None:
    spec = _write(
        tmp_path / "spec.yaml",
        _spec(model={"id": "random_forest", "n_estimators": 100}, seeds={"model": [1, 2, 3, 4, 5, 6]}),
    )
    runs = tmp_path / "runs"
    progress = tmp_path / "progress.json"
    child = subprocess.Popen(
        [sys.executable, "-m", "eegbench.cli", "run", str(spec), "--results-dir", str(runs),
         "--progress-file", str(progress)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
    )
    try:
        assert _wait_for_the_folds(progress, child), "the run ended before it reached its folds"
        stop = signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT
        try:
            os.kill(child.pid, stop)
        except OSError as error:  # a process without a console cannot raise a console control event
            pytest.skip(f"this process cannot send the stop signal: {error}")
        err = child.communicate(timeout=PATIENCE_SECONDS)[1]
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=PATIENCE_SECONDS)
    assert child.returncode == 130
    assert err.startswith("interrupted")
    left = sorted(path.name for path in runs.iterdir())
    assert len(left) == 1 and left[0].endswith(".failed.log"), f"the interrupted run left {left}"
    assert "interrupted" in (runs / left[0]).read_text(encoding="utf-8")
    assert _read(progress)["fold_runs_total"] == 24


def _spy_on_the_progress_file(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every state the file held, read back from the file itself right after each write."""
    seen: list[dict[str, Any]] = []
    write = cli._ProgressFile.write

    def spy(self: cli._ProgressFile) -> None:
        write(self)
        seen.append(_read(self.path))

    monkeypatch.setattr(cli._ProgressFile, "write", spy)
    return seen


def _follow(path: Path, stop: threading.Event, reads: list[str]) -> None:
    """Read the file the way the service's listing does, as fast as it can, until the run is over."""
    deadline = time.monotonic() + PATIENCE_SECONDS
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            reads.append(path.read_text(encoding="utf-8"))
        except OSError:
            continue


def _wait_for_the_folds(progress: Path, child: subprocess.Popen[str]) -> bool:
    """Whether the run reached its fold loop, which is when its totals are known, while it is still running."""
    deadline = time.monotonic() + PATIENCE_SECONDS
    while time.monotonic() < deadline:
        try:
            if int(_read(progress)["fold_runs_total"]) > 0:
                return True
        except (OSError, ValueError, KeyError):
            pass
        if child.poll() is not None:
            return False
        time.sleep(POLL_SECONDS)
    return False
