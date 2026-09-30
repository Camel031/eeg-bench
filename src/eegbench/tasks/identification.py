"""The identification task (closed set).

Identification asks which gallery subject a probe belongs to. Templates and
probe units are formed exactly as the verification task forms them, through
the shared GalleryTask: a template per gallery subject from the enrolment
session, probe units of probe_k consecutive epochs from the probe session,
every probe unit scored against every template by the scorer. Instead of
separating genuine from impostor pairs, each probe unit ranks the gallery
subjects by score, and it counts as identified when its true subject ranks
within the top k. k = 1 reports rank-1 accuracy (metric rank1), a larger k
reports top-k accuracy (metric top{k}). Chance is k over the gallery size.

Ties count against the true subject: its rank is one plus the number of other
gallery subjects scoring at least as high, so under k = 1 a probe unit is
correct only when its true subject is the unique maximum. A scorer that gives
every template the same score identifies nobody.

The headline is the mean over runs (one control seed with one model seed) of
the fraction of probe units identified. The subject bootstrap weights each
probe unit by its probe subject's draw count, the probe-side weighting the
verification task uses: a subject a resample leaves out stays in the gallery
as a candidate. Whether gallery tasks should also reweight the gallery side is
an open research decision recorded in docs/backlog.md; identification follows
the verification convention until that is decided.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.context import FoldContext
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError
from eegbench.record import FoldRecord
from eegbench.registry import register
from eegbench.statistics import UnitTable
from eegbench.tasks.base import run_label
from eegbench.tasks.verification import VERIFICATION_DOCS, GalleryTask

IDENTIFICATION_DOCS: dict[str, str] = {
    **{name: VERIFICATION_DOCS[name] for name in ("enrol_session", "probe_session", "template_k", "probe_k")},
    "k": (
        "Rank within which the true subject must fall for a probe unit to count as identified: 1 reports "
        "rank-1 accuracy (metric rank1), a larger value top-k accuracy (metric top{k}). A tie with the true "
        "subject's score counts against it. Must be at least 1 and smaller than the number of gallery subjects."
    ),
}


def true_subject_rank(scores: np.ndarray, true_column: np.ndarray) -> np.ndarray:
    """Per probe unit, one plus the number of other gallery subjects scoring at least as high as the true one."""
    scores = np.asarray(scores, dtype=float)
    true_score = scores[np.arange(len(scores)), np.asarray(true_column, dtype=np.int64)]
    return np.sum(scores >= true_score[:, None], axis=1).astype(np.int64)


@register(
    "task",
    "identification",
    defaults={"enrol_session": 1, "probe_session": 2, "template_k": 0, "probe_k": 1, "k": 1},
    docs=IDENTIFICATION_DOCS,
)
class IdentificationTask(GalleryTask):
    """Enrol on one session, rank the gallery subjects for every probe unit, report top-k accuracy."""

    id = "identification"
    family = "scorer"
    higher_is_better = True

    def __init__(
        self,
        enrol_session: int = 1,
        probe_session: int = 2,
        template_k: int = 0,
        probe_k: int = 1,
        k: int = 1,
    ) -> None:
        super().__init__(enrol_session, probe_session, template_k, probe_k)
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.k = int(k)
        self.metric = "rank1" if self.k == 1 else f"top{self.k}"

    def adopt_record_context(self, derived: Mapping[str, Any]) -> None:
        """Nothing in an identification unit table depends on the record's label space."""

    def check_capabilities(self, capabilities: Capabilities, protocol: Any, estimator: Any) -> list[str]:
        problems = super().check_capabilities(capabilities, protocol, estimator)
        gallery_of = getattr(protocol, "gallery", None)
        if callable(gallery_of):
            size = len(gallery_of(capabilities))
            if size >= 2 and self.k >= size:
                problems.append(
                    f"identification with k={self.k} on a gallery of {size} subjects counts every probe unit as "
                    "identified; k must be smaller than the number of gallery subjects"
                )
        return problems

    def permutation_problems(
        self, unit: str, label_level: LabelLevel | None = None, *, subject: str = "label_permutation_null",
        remedy: str | None = None,
    ) -> list[str]:
        return [
            f"{subject} is defined for classification; permuting labels is not defined for an identification task"
        ]

    def run_fold(self, context: FoldContext) -> FoldRecord:
        index = context.index
        # The gallery size is known from the index alone, so a k it would make meaningless stops the fold
        # before the scorer is fitted.
        _, _, fold_gallery = self._gallery(index, np.asarray(context.fold.test, dtype=np.int64), context.fold.fold_id)
        if self.k >= len(fold_gallery):
            raise CapabilityError(
                f"fold {context.fold.fold_id} has {len(fold_gallery)} gallery subjects with both sessions; "
                f"identification with k={self.k} would count every probe unit as identified"
            )
        scored = self.score_probes(context)
        gallery = scored.gallery
        rank = true_subject_rank(scored.scores, np.searchsorted(gallery, scored.probe_subjects))
        n = len(scored.probe_subjects)
        return FoldRecord(
            fold_id=context.fold.fold_id,
            train={"n": int(len(scored.train)), "subjects": np.unique(index.subject_id[scored.train]).tolist()},
            test={"n": int(len(scored.test)), "subjects": gallery.tolist()},
            rows={
                "subject_id": scored.probe_subjects,
                "session_id": np.full(n, self.probe_session),
                "trial_id": scored.probe_trials,
                "probe_index": scored.probe_index,
                "score": scored.scores,
                "rank": rank,
                "correct": rank <= self.k,
            },
            effective_params=scored.fitted.effective_params(),
            fit_seconds=scored.seconds,
            seed=int(context.model_seed),
            control_seed=context.control_seed,
            meta={**dict(context.fold.meta), "template_k": self.template_k, "probe_k": self.probe_k, "k": self.k},
            kind="identification",
        )

    def summarise(self, records: Sequence[FoldRecord]) -> dict[str, Any]:
        table = self.unit_table(records)
        value = self.metric_under_weights(table, np.ones(len(table.subjects)))
        correct = table.extras["correct"]
        model_seed = table.extras["seed"]
        control_seed = table.extras["control_seed"]
        runs = sorted({(int(c), int(m)) for c, m in zip(control_seed, model_seed)})
        per_run = {
            (control, seed): float(np.mean(correct[(control_seed == control) & (model_seed == seed)]))
            for control, seed in runs
        }
        sizes = sorted({len(r.test["subjects"]) for r in records})
        return {
            "metric": self.metric,
            "value": None if not np.isfinite(value) else float(value),
            "per_seed": {
                str(seed): float(np.mean([v for (_, run_seed), v in per_run.items() if run_seed == seed]))
                for seed in sorted({seed for _, seed in runs})
            },
            "per_run": {
                run_label(None if control == -1 else control, seed): v for (control, seed), v in per_run.items()
            },
            "aggregation_note": (
                "value is the mean of the per-run fractions of probe units whose true subject ranks within the "
                "top k, ties counting against the true subject; per_seed averages the runs of a model seed over "
                "its control seeds"
            ),
            "n_seeds": len(set(model_seed.tolist())),
            "n_runs": len(runs),
            "n_folds": len({r.fold_id for r in records}),
            "n_probe_units": int(len(correct)),
            "n_correct": int(correct.sum()),
            "gallery_size": sizes[0] if len(sizes) == 1 else sizes,
            "k": self.k,
            "template_k": self.template_k,
            "probe_k": self.probe_k,
            "warnings": [],
        }

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable:
        """One unit per probe unit; y_true holds the correct indicator and y_pred is unused, as in verification."""
        subject = _joined(records, "subject_id", np.int64)
        correct = _joined(records, "correct", bool)
        rank = _joined(records, "rank", np.int64)
        seed = _per_unit(records, lambda r: int(r.seed))
        control_seed = _per_unit(records, lambda r: -1 if r.control_seed is None else int(r.control_seed))
        gallery_size = _per_unit(records, lambda r: len(r.test["subjects"]))
        keys = np.concatenate([
            np.array([
                f"{run_label(r.control_seed, int(r.seed))}|{r.fold_id}|{s}|{p}"
                for s, p in zip(r.rows["subject_id"], r.rows["probe_index"])
            ], dtype=object)
            for r in records
        ]) if records else np.array([], dtype=object)
        subjects = np.unique(subject)
        position = np.searchsorted(subjects, subject)
        run_pairs = np.stack([control_seed, seed], axis=1) if len(subject) else np.empty((0, 2), dtype=np.int64)
        _, run_code = np.unique(run_pairs, axis=0, return_inverse=True)
        return UnitTable(
            run=np.asarray(run_code, dtype=np.int64).reshape(-1),
            fold=np.zeros(len(subject), dtype=np.int64),
            subject=subject,
            group=position,
            cell=position,
            y_true=correct.astype(np.int64),
            y_pred=np.zeros(len(subject), dtype=np.int64),
            n_classes=2,
            subjects=subjects,
            fold_subject=np.zeros(1, dtype=np.int64),
            extras={
                "correct": correct, "rank": rank, "subject_position": position, "seed": seed,
                "control_seed": control_seed, "gallery_size": gallery_size, "unit_keys": keys.astype(str),
            },
        )

    def metric_under_weights(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray | None = None
    ) -> float:
        """The mean over runs of each run's fraction of identified probe units, each weighted by its probe subject."""
        weights = np.asarray(subject_weights, dtype=float)[table.extras["subject_position"]]
        correct = table.extras["correct"].astype(float)
        values = []
        for code in np.unique(table.run):
            mask = table.run == code
            total = weights[mask].sum()
            values.append(float(np.dot(weights[mask], correct[mask]) / total) if total > 0 else float("nan"))
        return float(np.mean(values)) if values else float("nan")

    def chance_level(self, table: UnitTable) -> float:
        """k over the gallery size (the mean over probe units should galleries differ)."""
        sizes = np.asarray(table.extras["gallery_size"], dtype=float)
        return float(np.mean(self.k / sizes)) if len(sizes) else float("nan")

    def fold_values(self, records: Sequence[FoldRecord]) -> list[dict[str, Any]]:
        """The fraction of each fold record's probe units identified; under the gallery protocol a run is one record."""
        values: list[dict[str, Any]] = []
        for record in records:
            correct = np.asarray(record.rows["correct"], dtype=bool)
            values.append({
                "run": run_label(record.control_seed, int(record.seed)),
                "fold_id": record.fold_id,
                "value": float(correct.mean()) if len(correct) else None,
                "n_units": int(len(correct)),
            })
        return values


def _joined(records: Sequence[FoldRecord], column: str, dtype: type) -> np.ndarray:
    if not records:
        return np.array([], dtype=dtype)
    return np.concatenate([np.asarray(r.rows[column], dtype=dtype) for r in records])


def _per_unit(records: Sequence[FoldRecord], value: Any) -> np.ndarray:
    if not records:
        return np.array([], dtype=np.int64)
    return np.concatenate([np.full(len(r.rows["correct"]), value(r), dtype=np.int64) for r in records])
