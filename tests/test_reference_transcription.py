"""The SEED random-forest baseline spec against a line-by-line transcription of the reference script.

The transcription follows the source pipeline's clip_onset_skip.py on the same
DE features: a local-level Kalman filter restarted at every trial, adjacent
band contrasts, a running mean over the permuted stream (calibration clip
first, one RandomState(11) walk across recordings in ascending order), a
difference against fifteen seconds back, a cast to float32, and a random forest
with random_state 42. On a miniature SEED tree with the real 62 channel names,
the eegbench design matrix cast to float32 has to equal the transcription bit
for bit, and every fold has to predict the same labels. This is what the
contrasts step exists for: contrasting after the running mean gives the same
numbers in float64, but not in float32.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from conftest import THREE_DATES, make_seed_tree
from eegbench.representation.montage import SEED_62
from eegbench.runner import _features, _layout, execute, plan
from eegbench.spec import resolve_spec
from eegbench.spec.resolve import read_spec_file

SPEC = Path(__file__).resolve().parents[1] / "specs" / "seed_rf_causal_baseline.yaml"
SECONDS = 17
SKIP = 3
TREES = 5
ALPHA, CALIBRATION, LAG, CONTROL_SEED, MODEL_SEED = 0.05, 2, 15, 11, 42
ADJACENT = ((0, 1), (1, 2), (2, 3), (3, 4))


def _kalman(z: np.ndarray, a: float) -> np.ndarray:
    q = a * a / (1.0 - a)
    out = np.empty_like(z)
    x = z[0].copy()
    p = np.ones_like(z[0])
    for t in range(len(z)):
        if t > 0:
            p = p + q
        k = p / (p + 1.0)
        x = x + k * (z[t] - x)
        p = (1 - k) * p
        out[t] = x
    return out


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("reference")
    root = make_seed_tree(base, {1: THREE_DATES, 2: THREE_DATES}, trials=15, seconds=SECONDS, channels=62, seed=5)
    (base / "channel_62_pos.locs").write_text(
        "\n".join(f"{i + 1}\t0.0\t0.0\t{name}" for i, name in enumerate(SEED_62)) + "\n", encoding="utf-8"
    )
    raw = read_spec_file(SPEC)
    raw["task"]["coverage"]["skip_after_boundary_sec"] = SKIP
    raw["model"]["n_estimators"] = TREES
    raw["execution"]["n_jobs"] = 1
    raw["execution"]["data_roots"] = {"seed": str(root)}
    planned = plan(resolve_spec(raw))
    features, _ = _features(planned, lambda message: None, [])
    index = planned.task.prepare_index(features.index)
    return {"plan": planned, "features": features, "index": index, "record": execute(planned)}


def _transcription(features: np.ndarray, index: Any) -> dict[str, Any]:
    subject = index.subject_id.astype(int)
    session = index.session_id.astype(int)
    trial = index.trial_id.astype(int)
    key = subject * 10 + session
    recordings = np.unique(key)
    n = len(trial)
    walk = np.random.RandomState(CONTROL_SEED)
    stream: dict[int, np.ndarray] = {}
    for recording in recordings:
        rows = np.flatnonzero(key == recording)
        order = [CALIBRATION] + list(walk.permutation([t for t in range(1, 16) if t != CALIBRATION]))
        stream[int(recording)] = np.concatenate([rows[trial[rows] == t] for t in order])
    onset = np.zeros(n, dtype=np.int32)
    smoothed = np.empty_like(features)
    for recording in recordings:
        for t in range(1, 16):
            rows = np.flatnonzero((key == recording) & (trial == t))
            onset[rows] = np.arange(len(rows))
            for band in range(features.shape[2]):
                smoothed[rows, :, band] = _kalman(features[rows][:, :, band], ALPHA)
    contrasts = np.stack([smoothed[:, :, i] - smoothed[:, :, j] for i, j in ADJACENT], axis=2)
    flat = np.concatenate([smoothed, contrasts], axis=2).reshape(n, -1)
    design = np.empty((n, flat.shape[1] * 2), dtype=np.float32)
    for recording in recordings:
        rows = stream[int(recording)]
        block = flat[rows]
        counts = np.arange(1, len(block) + 1)[:, None]
        centered = block - np.cumsum(block, 0) / counts
        back = np.maximum(np.arange(len(centered)) - LAG, 0)
        design[rows] = np.concatenate([centered, centered[back] - centered], 1).astype(np.float32)
    return {"stream": stream, "smoothed": smoothed, "design": design, "onset": onset, "key": key}


def test_the_design_matrix_equals_the_reference_transcription_bit_for_bit(reference: dict[str, Any]) -> None:
    planned, features, index = reference["plan"], reference["features"], reference["index"]
    expected = _transcription(features.x.astype(np.float64), index)
    layout = _layout(planned.controls, index, CONTROL_SEED)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        assert np.array_equal(rows, expected["stream"][int(expected["key"][rows[0]])])
    assert np.array_equal(planned.steps["smoother"].apply(features, layout).x, expected["smoothed"])
    represented = features
    for name in planned.spec.section("representation")["order"]:
        if name in planned.steps:
            represented = planned.steps[name].apply(represented, layout)
    design = planned.assembler.assemble(represented, layout)
    assert np.array_equal(design.x.astype(np.float32), expected["design"])


def test_every_fold_predicts_what_the_reference_script_predicts(reference: dict[str, Any]) -> None:
    features, index, record = reference["features"], reference["index"], reference["record"]
    expected = _transcription(features.x.astype(np.float64), index)
    design, onset = expected["design"], expected["onset"]
    labels = index.label.astype(int)
    subject, session, trial = index.subject_id.astype(int), index.session_id.astype(int), index.trial_id.astype(int)
    scored = trial != CALIBRATION
    folds = {fold.fold_id: fold for fold in record.folds}
    correct = np.zeros(len(labels), dtype=bool)
    tested = np.zeros(len(labels), dtype=bool)
    for s in np.unique(subject):
        for e in (1, 2, 3):
            train = (subject == s) & (session != e) & scored & (onset >= SKIP)
            test = np.flatnonzero((subject == s) & (session == e) & scored)
            forest = RandomForestClassifier(n_estimators=TREES, max_features="sqrt", random_state=MODEL_SEED, n_jobs=1)
            predicted = forest.fit(design[train], labels[train]).predict(design[test])
            fold = folds[f"s{s:02d}_e{e}"]
            assert fold.train["n"] == int(train.sum())
            assert np.array_equal(np.asarray(fold.rows["y_pred"]), predicted)
            correct[test] = predicted == labels[test]
            tested[test] = True
    assert record.summary["value"] == float(correct[(onset >= SKIP) & tested].mean())
