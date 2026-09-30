"""Save the four records the serve page check shows.

Two runs differ only in the forest size (a sweep inside one group), one runs on
other data (a second group) with a random-label control arm and the
recording-id leak diagnostic, so the protocol view has a Controls card to
draw, and one is a verification run, as in tests/test_dashboard.py.

Usage, from the repository root: python tests/page/make_page_records.py DIRECTORY
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and len(sys.argv) != 2:
    print("usage: python tests/page/make_page_records.py DIRECTORY", file=sys.stderr)
    raise SystemExit(2)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conftest import synthetic_spec  # noqa: E402
from eegbench.runner import run  # noqa: E402
from eegbench.spec import resolve_spec  # noqa: E402


def verification_spec() -> dict[str, Any]:
    return {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 6, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 0.2, "effect_size": 0.0, "label_level": "subject",
                    "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4, 5], "training_subjects": [6]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0, 1]},
        "execution": {"n_jobs": 1},
    }


def main(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    specs = [
        synthetic_spec(model={"id": "random_forest", "n_estimators": 5}, seeds={"model": [1, 2]}),
        synthetic_spec(model={"id": "random_forest", "n_estimators": 15}, seeds={"model": [1, 2]}),
        synthetic_spec(
            dataset={"seed": 9}, seeds={"model": [1, 2], "control": [5, 6]},
            controls={"random_labels": {"enabled": True}, "recording_id_leak": {"enabled": True}},
            statistics={"subject_bootstrap": {"n": 200, "seed": 1}},
        ),
        verification_spec(),
    ]
    for position, spec in enumerate(specs, start=1):
        path = directory / f"{position}_record.json"
        run(resolve_spec(spec)).save(path)
        print(f"saved  {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
