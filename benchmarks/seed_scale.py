"""End-to-end cost at SEED's shape, through the real runner, on synthetic recordings.

Fifteen subjects, three sessions, fifteen trials of 200 one-second epochs, 62
channels at 200 Hz: the same epoch count order, channel count and design width
as the SEED random-forest baseline. Everything except reading .mat files runs as it would on
SEED: streaming feature extraction, the global-walk clip order, per-trial
Kalman, running-mean baseline, 1116-column assembly, 45 folds of a 200-tree
forest, the statistics that spec asks for, and saving and loading the
record.

The stage times come from the record's own timing, so this script measures
what every run records.

Run from the repository root:
    .venv/Scripts/python.exe benchmarks/seed_scale.py
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from eegbench.record import ResultRecord
from eegbench.runner import execute, plan
from eegbench.spec import resolve_spec

SPEC = {
    "run": {"name": "seed_scale_benchmark"},
    "dataset": {
        "id": "synthetic", "n_subjects": 15, "n_sessions": 3, "n_trials": 15, "epochs_per_trial": 200,
        "n_channels": 62, "n_classes": 3, "effect_size": 0.3, "seed": 0,
    },
    "features": {"id": "de_stft", "store_dtype": "float32"},
    "smoother": {"id": "kalman_local_level", "alpha": 0.05, "reset": "per_trial"},
    "baseline": {"id": "causal_running_mean", "reset": "per_session"},
    "contrasts": {"id": "band_contrasts", "band_contrasts": "adjacent_4"},
    "assembly": {"id": "contrast_lag", "band_contrasts": "none", "lags_sec": [0, 15]},
    "representation": {"order": ["features", "smoother", "contrasts", "baseline", "assembly"]},
    "protocol": {"id": "within_subject_cross_session", "exclude_trials": [2]},
    "task": {"id": "classification", "coverage": {"skip_after_boundary_sec": 60}},
    "model": {"id": "random_forest", "n_estimators": 200},
    "controls": {"clip_order_permutation": {"enabled": True, "rng_scope": "global_walk"}},
    "seeds": {"model": [42], "control": [11]},
    "statistics": {
        "subject_bootstrap": {"n": 10000, "seed": 0},
        "label_permutation_null": {"n": 1000, "seed": 0, "unit": "cell"},
    },
    "execution": {"n_jobs": -1},
}


def main() -> int:
    started = time.perf_counter()
    planned = plan(resolve_spec(SPEC))
    plan_seconds = time.perf_counter() - started
    record = execute(planned)
    stages = record.timing["stages"]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "record.json"
        clock = time.perf_counter()
        record.save(path)
        save_seconds = time.perf_counter() - clock
        size_mb = path.stat().st_size / 1e6
        clock = time.perf_counter()
        ResultRecord.load(path)
        load_seconds = time.perf_counter() - clock
    print(f"epochs              {record.derived['n_epochs']}")
    print(f"design columns      {record.derived['design_columns']}")
    print(f"folds               {record.derived['n_folds']}")
    print(f"plan                {plan_seconds:8.1f}s")
    print(f"feature extraction  {stages['features']:8.1f}s")
    print(f"representation      {stages['representation']:8.1f}s")
    print(f"fitting             {stages['folds']:8.1f}s")
    print(f"statistics          {stages['statistics']:8.1f}s")
    print(f"run total           {record.timing['seconds']:8.1f}s")
    print(f"record save         {save_seconds:8.1f}s  ({size_mb:.1f} MB)")
    print(f"record load         {load_seconds:8.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
