"""Shared builders: a small synthetic spec, a miniature SEED tree, a local registry."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from scipy.io import savemat

from eegbench.registry import REGISTRY, Registry

BASE_SYNTHETIC: dict[str, Any] = {
    "run": {"name": "synthetic_test"},
    "dataset": {
        "id": "synthetic",
        "n_subjects": 3,
        "n_sessions": 2,
        "n_trials": 6,
        "epochs_per_trial": 12,
        "n_channels": 4,
        "effect_size": 0.25,
        "seed": 0,
    },
    "features": {"id": "de_stft"},
    "smoother": {"id": "kalman_local_level"},
    "baseline": {"id": "causal_running_mean"},
    "assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0, 5]},
    "protocol": {"id": "within_subject_cross_session", "exclude_trials": [2]},
    "task": {"id": "classification", "coverage": {"skip_after_boundary_sec": 2}},
    "model": {"id": "random_forest", "n_estimators": 15},
    "seeds": {"model": [42]},
    "execution": {"n_jobs": 1},
}


def synthetic_spec(dataset: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    """The base synthetic spec; dataset parameters merge, other sections replace."""
    spec = copy.deepcopy(BASE_SYNTHETIC)
    if dataset:
        spec["dataset"] = {**spec["dataset"], **dataset}
    for name, value in sections.items():
        spec[name] = copy.deepcopy(value)
    return spec


def make_seed_tree(
    base: Path,
    dates_by_subject: dict[int, list[str]],
    *,
    trials: int = 3,
    seconds: int = 4,
    channels: int = 4,
    fs: int = 200,
    seed: int = 0,
) -> Path:
    """A miniature SEED directory in the real layout, with shipped de_LDS and de_movingAve."""
    root = base / "SEED_EEG"
    raw = root / "Preprocessed_EEG"
    shipped = root / "ExtractedFeatures_1s"
    raw.mkdir(parents=True)
    shipped.mkdir(parents=True)
    (base / "channel_62_pos.locs").write_text(
        "\n".join(f"{i + 1}\t0.0\t0.0\tCH{i}" for i in range(channels)) + "\n", encoding="utf-8"
    )
    rng = np.random.default_rng(seed)
    for subject, dates in dates_by_subject.items():
        for date in dates:
            savemat(raw / f"{subject}_{date}.mat",
                    {f"xx_eeg{t}": rng.normal(size=(channels, seconds * fs)) for t in range(1, trials + 1)})
            payload = {}
            for t in range(1, trials + 1):
                payload[f"de_LDS{t}"] = rng.normal(size=(channels, seconds, 5))
                payload[f"de_movingAve{t}"] = rng.normal(size=(channels, seconds, 5))
            savemat(shipped / f"{subject}_{date}.mat", payload)
    return root


THREE_DATES = ["20131027", "20131030", "20131105"]


@pytest.fixture()
def local_registry() -> Registry:
    return REGISTRY.copy()


@pytest.fixture()
def spec_builder() -> Callable[..., dict[str, Any]]:
    return synthetic_spec
