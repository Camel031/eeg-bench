"""Verification pair sampling: pairs drawn with a pair seed, one fold record per pair seed.

Guarantees pinned here: under pairs: sampled each pair draws its own template
and probe epochs without replacement, from the fold's index rows and the pair
seed alone, so two scorers and two control seeds see the same pairs and two
pair seeds see different ones; every gallery subject gets the declared numbers
of genuine and impostor pairs (the per-subject scheme), or the total scheme
reproduces the earlier probe scripts' pair sampler draw for draw where the
rows are in trial and onset order, the order it draws in; the scores
and the equal error rate follow from a direct computation on the drawn rows;
each pair seed writes its own fold record, carried through the run label,
fold_values, per_run, verify's fold key, the record round trip, the
comparison's seed check and a control arm's draws, which run every pair seed
and pair with the main run over them; seeds.pair is a tier 3 field that a
spec without it does not gain, so existing keys do not move; the refusals
happen at resolve, and an unused seeds.pair is warned.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from eegbench.compare_records import compare_records
from eegbench.context import FittedPipeline, FoldContext
from eegbench.epochs import DesignMatrix, EpochIndex, FeatureSet
from eegbench.errors import SpecError
from eegbench.estimators.cosine import CosineScorer, FittedCosine
from eegbench.estimators.mahalanobis import FittedMahalanobis
from eegbench.protocols.base import Fold
from eegbench.record import FoldRecord, ResultRecord
from eegbench.runner import execute, plan, run
from eegbench.spec import resolve_spec
from eegbench.spec.compare import compare
from eegbench.spec.fingerprint import Fingerprint, build_fingerprint
from eegbench.tasks.base import run_label
from eegbench.tasks.verification import VerificationTask
from eegbench.verify import verify_record

GALLERY = [1, 2, 3, 4]
SAMPLED = {
    "id": "verification", "enrol_session": 1, "probe_session": 2, "template_k": 3, "probe_k": 2,
    "pairs": "sampled", "n_genuine_per_subject": 3, "n_impostor_per_subject": 5,
}


def _spec(task: dict[str, Any] | None = None, seeds: dict[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "run": {"name": "pair_sampling"},
        "dataset": {"id": "synthetic", "n_subjects": 5, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 6,
                    "n_channels": 3, "subject_signature": 1.0, "effect_size": 0.0, "label_level": "subject",
                    "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": GALLERY, "training_subjects": [5]},
        "task": task or dict(SAMPLED),
        "model": {"id": "cosine"},
        "seeds": seeds if seeds is not None else {"model": [0], "pair": [0, 1]},
        "execution": {"n_jobs": 1},
    }
    spec.update(overrides)
    return spec


def _index(n_subjects: int = 3, trials: int = 2, per_trial: int = 5) -> EpochIndex:
    rows = [
        (s, e, t, k)
        for s in range(1, n_subjects + 1)
        for e in (1, 2)
        for t in range(1, trials + 1)
        for k in range(per_trial)
    ]
    table = np.array(rows)
    return EpochIndex(
        subject_id=table[:, 0], session_id=table[:, 1], trial_id=table[:, 2], label=table[:, 0] - 1,
        onset_sec=table[:, 3].astype(float), label_level="subject", fs=100.0,
        label_names=tuple(f"s{s}" for s in range(1, n_subjects + 1)), hop_sec=1.0,
    )


def _context(index: EpochIndex, pair_seed: int | None, *, model_seed: int = 0, control_seed: int | None = None,
             offset: float = 0.0) -> FoldContext:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(index.n_epochs, 2, 3)) + offset
    features = FeatureSet(index=index, x=x, ch_names=("C1", "C2"), band_names=("b1", "b2", "b3"))
    design = DesignMatrix(index=index, x=x.reshape(index.n_epochs, -1), column_names=tuple(f"c{i}" for i in range(6)))
    fold = Fold(fold_id="gallery", train=np.array([], dtype=np.int64), test=np.arange(index.n_epochs))
    return FoldContext(
        fold=fold, index=index, design=design, features=features, estimator=CosineScorer(), protocol=None,
        model_seed=model_seed, control_seed=control_seed, pair_seed=pair_seed,
    )


def _direct_eer(scores: np.ndarray, genuine: np.ndarray) -> float:
    """Accept a pair when its score reaches the threshold; scan every threshold from above the top score down."""
    best: tuple[float, float] | None = None
    for threshold in [np.inf, *sorted(set(scores.tolist()), reverse=True)]:
        false_accept = float(np.mean(scores[~genuine] >= threshold))
        false_reject = float(np.mean(scores[genuine] < threshold))
        gap = abs(false_accept - false_reject)
        if best is None or gap < best[0]:
            best = (gap, (false_accept + false_reject) / 2.0)
    assert best is not None
    return best[1]


@pytest.fixture(scope="module")
def sampled() -> ResultRecord:
    return run(resolve_spec(_spec()))


def test_the_same_pair_seed_draws_the_same_pairs_whatever_the_model_control_seed_or_design() -> None:
    index = _index()
    task = VerificationTask(**{k: v for k, v in SAMPLED.items() if k != "id"})
    first = task.draw_pairs(index, np.arange(index.n_epochs), 7)
    again = task.draw_pairs(index, np.arange(index.n_epochs), 7)
    for a, b in zip(first.template_rows + first.probe_rows, again.template_rows + again.probe_rows, strict=True):
        assert np.array_equal(a, b)
    records = [
        task.run_fold(_context(index, 7)),
        task.run_fold(_context(index, 7, model_seed=5, control_seed=11, offset=3.0)),
    ]
    for column in ("subject_id", "claimed_subject", "trial_id", "pair_index", "is_genuine"):
        assert np.array_equal(records[0].rows[column], records[1].rows[column])
    assert not np.array_equal(records[0].rows["score"], records[1].rows["score"])


def test_different_pair_seeds_draw_different_pairs() -> None:
    index = _index()
    task = VerificationTask(**{k: v for k, v in SAMPLED.items() if k != "id"})
    a = task.draw_pairs(index, np.arange(index.n_epochs), 0)
    b = task.draw_pairs(index, np.arange(index.n_epochs), 1)
    assert any(not np.array_equal(x, y) for x, y in zip(a.probe_rows, b.probe_rows, strict=True))


def test_every_probe_subject_gets_the_declared_pairs_each_drawn_without_replacement_from_the_right_rows() -> None:
    index = _index()
    task = VerificationTask(**{k: v for k, v in SAMPLED.items() if k != "id"})
    pairs = task.draw_pairs(index, np.arange(index.n_epochs), 3)
    genuine = pairs.probe_subject == pairs.claimed_subject
    for subject in (1, 2, 3):
        mine = pairs.probe_subject == subject
        assert int(np.sum(mine & genuine)) == 3
        assert int(np.sum(mine & ~genuine)) == 5
    for probe_subject, claimed, template, probe in zip(
        pairs.probe_subject, pairs.claimed_subject, pairs.template_rows, pairs.probe_rows, strict=True
    ):
        assert len(template) == len(set(template.tolist())) == 3
        assert len(probe) == len(set(probe.tolist())) == 2
        assert set(index.subject_id[template]) == {claimed} and set(index.session_id[template]) == {1}
        assert set(index.subject_id[probe]) == {probe_subject} and set(index.session_id[probe]) == {2}


def test_template_k_zero_uses_every_enrolment_epoch_of_the_claimed_subject_under_sampling() -> None:
    index = _index()
    params = {**{k: v for k, v in SAMPLED.items() if k != "id"}, "template_k": 0}
    pairs = VerificationTask(**params).draw_pairs(index, np.arange(index.n_epochs), 3)
    for claimed, template in zip(pairs.claimed_subject, pairs.template_rows, strict=True):
        expected = np.flatnonzero((index.subject_id == claimed) & (index.session_id == 1))
        assert np.array_equal(template, expected)


def test_the_total_scheme_reproduces_the_earlier_pair_sampler_draw_for_draw() -> None:
    """The loop of the earlier probe code scripts/probe_paperA_sessions.py pair_set, transcribed, with k = template_k = probe_k."""
    index = _index(n_subjects=4)
    k, n_pairs, seed = 2, 6, 9
    task = VerificationTask(
        enrol_session=1, probe_session=2, template_k=k, probe_k=k, pairs="sampled",
        n_genuine_total=n_pairs, n_impostor_total=n_pairs,
    )
    pairs = task.draw_pairs(index, np.arange(index.n_epochs), seed)

    rows = np.arange(index.n_epochs)
    ok = [1, 2, 3, 4]
    pe = {s: rows[(index.subject_id == s) & (index.session_id == 1)] for s in ok}
    pp = {s: rows[(index.subject_id == s) & (index.session_id == 2)] for s in ok}
    rng = np.random.default_rng(seed)
    a_rows, b_rows, left, right = [], [], [], []
    for _ in range(n_pairs):
        s = ok[rng.integers(len(ok))]
        a_rows.append(rng.choice(pe[s], k, replace=False))
        b_rows.append(rng.choice(pp[s], k, replace=False))
        left.append(s)
        right.append(s)
    for _ in range(n_pairs):
        p, q = rng.choice(ok, 2, replace=False)
        a_rows.append(rng.choice(pe[p], k, replace=False))
        b_rows.append(rng.choice(pp[q], k, replace=False))
        left.append(int(p))
        right.append(int(q))

    assert pairs.claimed_subject.tolist() == left
    assert pairs.probe_subject.tolist() == right
    for ours, theirs in zip(pairs.template_rows, a_rows, strict=True):
        assert np.array_equal(ours, theirs)
    for ours, theirs in zip(pairs.probe_rows, b_rows, strict=True):
        assert np.array_equal(ours, theirs)


def test_the_total_scheme_draws_in_trial_and_onset_order_not_in_row_order() -> None:
    """So it matches the earlier row-order sampler only where the rows are already in trial and onset order."""
    index = _index(n_subjects=4)
    task = VerificationTask(
        enrol_session=1, probe_session=2, template_k=2, probe_k=2, pairs="sampled",
        n_genuine_total=6, n_impostor_total=6,
    )
    order = np.random.default_rng(5).permutation(index.n_epochs)
    shuffled = index.select(order)
    ordered = task.draw_pairs(index, np.arange(index.n_epochs), 9)
    reordered = task.draw_pairs(shuffled, np.arange(shuffled.n_epochs), 9)
    assert reordered.claimed_subject.tolist() == ordered.claimed_subject.tolist()
    for ours, theirs in zip(reordered.template_rows, ordered.template_rows, strict=True):
        assert np.array_equal(order[ours], theirs)
    for ours, theirs in zip(reordered.probe_rows, ordered.probe_rows, strict=True):
        assert np.array_equal(order[ours], theirs)


def test_the_subject_bootstrap_of_a_sampled_run_says_the_pair_seeds_and_their_pairs_are_held_fixed() -> None:
    record = run(resolve_spec(_spec(statistics={"subject_bootstrap": {"n": 20, "seed": 0}})))
    semantics = record.statistics["subject_bootstrap"]["semantics"]
    assert "pairs: sampled so are the pair seeds and the pairs they drew" in semantics and "lower bound" in semantics


def test_sampled_scores_and_their_eer_follow_from_a_direct_computation_on_the_drawn_rows() -> None:
    index = _index()
    task = VerificationTask(**{k: v for k, v in SAMPLED.items() if k != "id"})
    context = _context(index, 4)
    record = task.run_fold(context)
    pairs = task.draw_pairs(index, context.fold.test, 4)
    x = context.design.x
    expected = []
    for template_rows, probe_rows in zip(pairs.template_rows, pairs.probe_rows, strict=True):
        template = x[template_rows].mean(axis=0)
        probe = x[probe_rows].mean(axis=0)
        expected.append(template @ probe / (np.linalg.norm(template) * np.linalg.norm(probe)))
    scores = np.asarray(record.rows["score"], dtype=float)
    assert np.allclose(scores, expected, rtol=0, atol=1e-12)
    assert record.rows["trial_id"].tolist() == [int(index.trial_id[p[0]]) for p in pairs.probe_rows]
    assert record.rows["pair_index"].tolist() == list(range(len(scores)))
    assert record.pair_seed == 4
    genuine = np.asarray(record.rows["is_genuine"], dtype=bool)
    assert np.array_equal(genuine, record.rows["subject_id"] == record.rows["claimed_subject"])
    value = task.fold_values([record])[0]["value"]
    assert value == pytest.approx(_direct_eer(scores, genuine), abs=1e-12)


def test_every_pair_seed_writes_its_own_fold_record_with_its_own_run(sampled: ResultRecord) -> None:
    assert sorted(fold.pair_seed for fold in sampled.folds) == [0, 1]
    assert sampled.derived["pair_seeds"] == [0, 1]
    task = VerificationTask(**{k: v for k, v in SAMPLED.items() if k != "id"})
    values = task.fold_values(sampled.folds)
    assert [entry["run"] for entry in values] == ["model=0,pair=0", "model=0,pair=1"]
    assert all(entry["n_units"] == 4 * (3 + 5) for entry in values)
    summary = sampled.summary
    assert set(summary["per_run"]) == {"model=0,pair=0", "model=0,pair=1"}
    assert summary["per_run"]["model=0,pair=0"] == pytest.approx(values[0]["value"])
    assert summary["per_run"]["model=0,pair=1"] == pytest.approx(values[1]["value"])
    assert summary["value"] == pytest.approx(np.mean([values[0]["value"], values[1]["value"]]))
    assert summary["per_pair_seed"] == {"0": summary["per_run"]["model=0,pair=0"],
                                        "1": summary["per_run"]["model=0,pair=1"]}
    assert set(summary["pair_seed_spread"]) == {"min", "max", "std"}
    assert summary["pairs"] == "sampled" and summary["n_runs"] == 2
    assert summary["n_genuine"] == 2 * 4 * 3 and summary["n_impostor"] == 2 * 4 * 5
    keys = task.unit_table(sampled.folds).extras["unit_keys"]
    assert len(keys) == len(set(keys.tolist())) == 2 * 4 * 8


def test_the_run_label_carries_the_pair_seed_only_when_there_is_one() -> None:
    assert run_label(None, 3) == "model=3"
    assert run_label(11, 3) == "control=11,model=3"
    assert run_label(None, 3, 5) == "model=3,pair=5"
    assert run_label(11, 3, 5) == "control=11,model=3,pair=5"


def test_a_fold_record_round_trips_its_pair_seed_and_one_without_it_writes_no_key(sampled: ResultRecord) -> None:
    fold = sampled.folds[1]
    payload = fold.to_json()
    assert payload["pair_seed"] == 1
    assert FoldRecord.from_json(payload).pair_seed == 1
    older = {key: value for key, value in payload.items() if key != "pair_seed"}
    assert FoldRecord.from_json(older).pair_seed is None
    plain = copy.deepcopy(fold)
    plain.pair_seed = None
    assert "pair_seed" not in plain.to_json()


def test_a_saved_sampled_record_loads_back_with_its_pair_seeds(sampled: ResultRecord, tmp_path: Any) -> None:
    path = sampled.save(tmp_path / "sampled.json")
    loaded = ResultRecord.load(path)
    assert [fold.pair_seed for fold in loaded.folds] == [fold.pair_seed for fold in sampled.folds]
    assert loaded.summary["per_run"] == sampled.summary["per_run"]


def test_verify_reproduces_a_sampled_record_and_matches_its_folds_by_pair_seed(sampled: ResultRecord) -> None:
    assert verify_record(sampled).reproduced
    swapped = copy.deepcopy(sampled)
    swapped.folds[0].pair_seed, swapped.folds[1].pair_seed = 1, 0
    report = verify_record(swapped)
    assert not report.reproduced
    assert any("pair seed 0)" in problem and "differs" in problem for problem in report.problems)


def test_records_drawn_with_different_pair_seeds_are_not_paired(sampled: ResultRecord) -> None:
    other = run(resolve_spec(_spec(seeds={"model": [0], "pair": [0, 2]})))
    comparison = compare_records([sampled, other], names=["a", "b"], paired_n=20)
    pair = comparison.pairs[0]
    assert pair.comparable
    assert pair.difference is None
    assert pair.paired is None and "seed lists differ" in (pair.paired_reason or "")


def test_two_scorers_on_the_same_pair_seeds_score_the_same_pairs_and_are_paired(sampled: ResultRecord) -> None:
    other = run(resolve_spec(_spec(model={"id": "mahalanobis"})))
    comparison = compare_records([sampled, other], names=["cosine", "mahalanobis"], paired_n=20)
    pair = comparison.pairs[0]
    assert pair.comparable and pair.difference is not None
    assert pair.paired is not None, pair.paired_reason
    for left, right in zip(sampled.folds, other.folds, strict=True):
        for column in ("subject_id", "claimed_subject", "trial_id", "pair_index"):
            assert np.array_equal(left.rows[column], right.rows[column])
        assert not np.array_equal(left.rows["score"], right.rows["score"])


def test_seeds_pair_is_a_tier_3_field() -> None:
    spec = resolve_spec(_spec())
    assert spec.section("seeds")["pair"] == [0, 1]
    assert spec.fingerprint.tiers["seeds.pair"] == 3


def test_a_spec_that_does_not_write_seeds_pair_does_not_gain_it() -> None:
    spec = resolve_spec(_spec(task={"id": "verification", "probe_k": 5}, seeds={"model": [0]}))
    assert "pair" not in spec.sections["seeds"]
    assert not any(path.startswith("seeds.pair") for path in spec.fingerprint.fields)


def test_the_pair_seeds_are_sorted_and_each_listed_once() -> None:
    assert resolve_spec(_spec(seeds={"model": [0], "pair": [5, 2]})).section("seeds")["pair"] == [2, 5]
    with pytest.raises(SpecError, match="seeds.pair"):
        resolve_spec(_spec(seeds={"model": [0], "pair": [1, 1]}))
    with pytest.raises(SpecError, match="seeds.pair"):
        resolve_spec(_spec(seeds={"model": [0], "pair": []}))


def test_an_older_pairs_all_record_stays_comparable_through_the_legacy_counts() -> None:
    new = resolve_spec(_spec(task={"id": "verification", "probe_k": 5}, seeds={"model": [0]})).fingerprint
    counts = ("n_genuine_per_subject", "n_impostor_per_subject", "n_genuine_total", "n_impostor_total")
    kept = {path: value for path, value in new.fields.items() if path.split(".")[-1] not in counts}
    assert len(kept) == len(new.fields) - 4
    older = build_fingerprint(kept, {path: new.tiers[path] for path in kept})
    verdict = compare(older, Fingerprint.from_dict(new.as_dict()))
    assert verdict.comparable and not verdict.axis_differences, verdict.explain()


def test_sampled_pairs_without_seeds_pair_are_refused_at_resolve() -> None:
    with pytest.raises(SpecError, match="seeds.pair"):
        resolve_spec(_spec(seeds={"model": [0]}))


@pytest.mark.parametrize(
    ("task", "match"),
    [
        ({"pairs": "all", "n_genuine_per_subject": 3}, "pairs: all"),
        ({"pairs": "sampled"}, "n_genuine_per_subject"),
        ({"pairs": "sampled", "n_genuine_per_subject": 3}, "n_impostor_per_subject"),
        ({"pairs": "sampled", "n_genuine_per_subject": 0, "n_impostor_per_subject": 2}, "at least 1"),
        ({"pairs": "sampled", "n_genuine_total": 4, "n_impostor_total": -1}, "at least 1"),
        (
            {"pairs": "sampled", "n_genuine_per_subject": 3, "n_impostor_per_subject": 2, "n_genuine_total": 4},
            "not both",
        ),
        ({"pairs": "sampled", "n_genuine_per_subject": 3, "n_impostor_total": 2}, "not both"),
    ],
)
def test_pair_counts_that_do_not_fit_the_pair_policy_are_refused_at_resolve(
    task: dict[str, Any], match: str
) -> None:
    with pytest.raises(SpecError, match=match):
        resolve_spec(_spec(task={"id": "verification", "probe_k": 2, **task}))


def test_a_seeds_pair_the_task_does_not_use_is_warned() -> None:
    p = plan(resolve_spec(_spec(task={"id": "verification", "probe_k": 5}, seeds={"model": [0], "pair": [3]})))
    assert p.pair_seeds == (None,)
    assert any("seeds.pair" in warning and "unused" in warning for warning in p.warnings)


def test_the_fold_run_total_and_fold_events_count_every_pair_seed() -> None:
    events: list[dict[str, Any]] = []
    record = execute(plan(resolve_spec(_spec())), on_event=lambda fields: events.append(dict(fields)))
    totals = [event for event in events if event["event"] == "totals"]
    starts = [event for event in events if event["event"] == "fold_start"]
    assert totals == [{"event": "totals", "fold_runs_total": 2}]
    assert [event.get("pair_seed") for event in starts] == [0, 1]
    assert len([event for event in events if event["event"] == "fold_done"]) == len(record.folds) == 2


def test_a_control_arm_draw_runs_every_pair_seed_and_is_paired_with_the_main_run_over_them() -> None:
    record = run(resolve_spec(_spec(
        preprocessing=[{"id": "pca", "n_components": 4}], controls={"random_projection": {"enabled": True}},
        seeds={"model": [0], "pair": [0, 1], "control": [11]},
    )))
    block = record.controls["random_projection"]
    assert [(fold.control_seed, fold.pair_seed) for fold in block["folds"]] == [(11, 0), (11, 1)]
    assert block["paired"]["per_draw"]["11"]["primary"] == pytest.approx(record.summary["value"])
    assert block["paired"]["per_draw"]["11"]["arm"] == pytest.approx(block["summary"]["value"])


def test_a_pairs_all_run_writes_no_pair_seed_anywhere() -> None:
    record = run(resolve_spec(_spec(task={"id": "verification", "probe_k": 5}, seeds={"model": [0]})))
    assert all(fold.pair_seed is None for fold in record.folds)
    assert "pair_seeds" not in record.derived
    assert "per_pair_seed" not in record.summary
    assert "pair_index" not in record.folds[0].rows
    assert list(record.summary["per_run"]) == ["model=0"]


def test_score_pairs_of_the_built_in_scorers_equal_the_matching_entries_of_score() -> None:
    rng = np.random.default_rng(0)
    templates = rng.normal(size=(6, 4))
    probes = rng.normal(size=(6, 4))
    cosine = FittedCosine(center="none", offset=None, n_training=0)
    assert np.allclose(cosine.score_pairs(templates, probes), np.diag(cosine.score(templates, probes)),
                       rtol=0, atol=1e-14)
    root = rng.normal(size=(4, 4))
    factor = np.linalg.cholesky(root @ root.T + 4 * np.eye(4))
    mahalanobis = FittedMahalanobis("ledoit_wolf", 0.1, factor, n_training=10, n_subjects=2)
    assert np.array_equal(mahalanobis.score_pairs(templates, probes), np.diag(mahalanobis.score(templates, probes)))


def test_a_scorer_without_score_pairs_is_scored_pair_by_pair() -> None:
    class Plain:
        def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
            return -np.abs(probes[:, None, 0] - templates[None, :, 0])

    rng = np.random.default_rng(1)
    templates = rng.normal(size=(5, 3))
    probes = rng.normal(size=(5, 3))
    fitted = FittedPipeline([], Plain())
    assert np.array_equal(fitted.score_pairs(templates, probes), np.diag(Plain().score(templates, probes)))
