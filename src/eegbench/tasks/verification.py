"""The verification task.

A verification task does not fit and predict. It builds a template for each
gallery subject from the enrolment session, scores probes from the probe
session against every template, and reports how well genuine pairs separate
from impostor pairs. Which epochs make a template and a probe unit, and how
many, belong here in the task, because changing K changes the answer and is
part of what is being released. The scorer decides how a set of epochs is
turned into one vector and how two vectors are compared.

Every probe unit is scored against every gallery template, so the genuine and
impostor pairs are exhaustive. The design document also describes sampling a
declared number of pairs with a pair seed; that is not implemented, and
`pairs` is a declared field with the one value `all` so that adding sampling
later moves the fingerprint.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.context import FoldContext
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.record import FoldRecord
from eegbench.registry import register
from eegbench.statistics import UnitTable
from eegbench.tasks.base import run_label

PAIR_POLICIES = ("all",)


VERIFICATION_DOCS: dict[str, str] = {
    "enrol_session": (
        "Session id whose epochs build each gallery subject's template. It must differ from "
        "probe_session and be present in the selected data."
    ),
    "probe_session": (
        "Session id whose epochs form the probe units scored against every gallery template. "
        "It must differ from enrol_session, and every gallery subject needs both sessions."
    ),
    "template_k": (
        "Number of enrolment epochs per subject that make the template: the first template_k "
        "in trial then onset order. 0 uses all enrolment epochs; negative values are rejected, "
        "and a subject with fewer epochs stops the fold with an error."
    ),
    "probe_k": (
        "Number of consecutive probe-session epochs (trial then onset order) averaged into one "
        "probe unit; epochs left after the last full unit are dropped. Must be at least 1, and "
        "a subject with fewer probe epochs than probe_k stops the fold with an error."
    ),
    "pairs": (
        "Which genuine and impostor pairs are scored. Sampling a subset of pairs is not "
        "implemented."
    ),
    "metric": "Metric reported for the run; lower is better.",
}

VERIFICATION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "metric": {
        "eer": (
            "Equal error rate of genuine versus impostor pair scores, averaged over runs; chance "
            "is 0.5."
        ),
    },
    "pairs": {
        "all": "Scores every probe unit against every gallery template.",
    },
}


@register(
    "task",
    "verification",
    defaults={"enrol_session": 1, "probe_session": 2, "template_k": 0, "probe_k": 1, "pairs": "all", "metric": "eer"},
    choices={"metric": ("eer",), "pairs": PAIR_POLICIES},
    legacy={"pairs": "all"},
    docs=VERIFICATION_DOCS,
    choice_docs=VERIFICATION_CHOICE_DOCS,
)
class VerificationTask:
    """Enrol on one session, probe with another, report the equal error rate."""

    id = "verification"
    family = "scorer"
    higher_is_better = False

    def __init__(
        self,
        enrol_session: int = 1,
        probe_session: int = 2,
        template_k: int = 0,
        probe_k: int = 1,
        pairs: str = "all",
        metric: str = "eer",
    ) -> None:
        if enrol_session == probe_session:
            raise ValueError("enrol_session and probe_session must differ")
        if template_k < 0 or probe_k < 1:
            raise ValueError("template_k must be 0 (all enrolment epochs) or positive, probe_k at least 1")
        if pairs not in PAIR_POLICIES:
            raise ValueError(f"pairs must be one of {', '.join(PAIR_POLICIES)}")
        self.enrol_session = int(enrol_session)
        self.probe_session = int(probe_session)
        self.template_k = int(template_k)
        self.probe_k = int(probe_k)
        self.pairs = pairs
        self.metric = metric

    def prepare_index(self, index: EpochIndex) -> EpochIndex:
        return index

    def adopt_record_context(self, derived: Mapping[str, Any]) -> None:
        """Nothing in a verification unit table depends on the record's label space."""

    def check_capabilities(self, capabilities: Capabilities, protocol: Any, estimator: Any) -> list[str]:
        problems = []
        if getattr(estimator, "family", "predictor") != "scorer":
            problems.append(
                f"verification needs a scorer; estimator '{getattr(estimator, 'id', estimator)}' is a predictor"
            )
        protocol_family = getattr(protocol, "task_family", "predictor")
        if protocol_family != "scorer":
            problems.append(
                f"protocol '{getattr(protocol, 'id', protocol)}' makes folds for a {protocol_family} task; "
                "verification needs a gallery protocol such as verification_gallery"
            )
        for session in (self.enrol_session, self.probe_session):
            if session not in capabilities.session_ids:
                problems.append(
                    f"verification uses session {session}, which this selection does not have "
                    f"(sessions {list(capabilities.session_ids)})"
                )
        both = [s for s, n in capabilities.sessions_per_subject.items() if n >= 2]
        if len(both) < 2:
            problems.append("verification needs at least two subjects with both sessions")
        gallery_of = getattr(protocol, "gallery", None)
        if callable(gallery_of) and capabilities.recordings:
            recorded = set(capabilities.recordings)
            lacking = [
                subject
                for subject in gallery_of(capabilities)
                if (subject, self.enrol_session) not in recorded or (subject, self.probe_session) not in recorded
            ]
            if lacking:
                problems.append(
                    f"gallery subject(s) {lacking} lack session {self.enrol_session} or {self.probe_session}; "
                    "every gallery subject needs both, or the gallery would shrink without saying so"
                )
        needs = [(name, k) for name, k in (("template_k", self.template_k), ("probe_k", self.probe_k)) if k > 1]
        if needs:
            excluded = set(getattr(protocol, "exclude_trials", ()) or ())
            trials = [t for t in capabilities.trial_ids if t not in excluded]
            if capabilities.min_epochs_per_trial is None or not capabilities.trial_ids:
                problems.append(
                    "verification with template_k or probe_k above 1 needs the dataset to declare "
                    "min_epochs_per_trial and trial_ids, so the counts can be checked before loading"
                )
            else:
                available = capabilities.min_epochs_per_trial * len(trials)
                for name, k in needs:
                    if k > available:
                        problems.append(
                            f"{name}={k} needs that many epochs in a subject's session, but the shortest session "
                            f"offers {available} after excluded trials"
                        )
        return problems

    def training_epochs_per_trial(self, capabilities: Capabilities) -> int | None:
        return capabilities.min_epochs_per_trial

    def permutation_problems(self, unit: str, label_level: LabelLevel | None = None) -> list[str]:
        return ["label_permutation_null is defined for classification; a verification task has no label to permute"]

    def coverage_fraction(self, index: EpochIndex, rows: np.ndarray) -> float:
        return 1.0

    def run_fold(self, context: FoldContext) -> FoldRecord:
        index = context.index
        test = np.asarray(context.fold.test, dtype=np.int64)
        train = np.asarray(context.fold.train, dtype=np.int64)
        enrol = test[index.session_id[test] == self.enrol_session]
        probe = test[index.session_id[test] == self.probe_session]
        gallery = np.intersect1d(np.unique(index.subject_id[enrol]), np.unique(index.subject_id[probe]))
        if len(gallery) < 2:
            raise CapabilityError(f"fold {context.fold.fold_id} has fewer than two subjects with both sessions")

        meta = context.fold_meta(train, test)
        x_train = context.inputs(train) if len(train) else np.empty((0,) + context.inputs(test[:1]).shape[1:])
        fitted, seconds = context.fit(x_train, index.subject_id[train], meta)

        templates = []
        for subject in gallery:
            rows = self._ordered(index, enrol[index.subject_id[enrol] == subject])
            if self.template_k:
                if len(rows) < self.template_k:
                    raise CapabilityError(
                        f"subject {subject} has {len(rows)} enrolment epochs, template_k is {self.template_k}"
                    )
                rows = rows[: self.template_k]
            templates.append(fitted.enrol(context.inputs(rows)))
        templates = np.vstack(templates)

        probe_vectors, probe_subjects, probe_trials, probe_index = [], [], [], []
        for subject in gallery:
            rows = self._ordered(index, probe[index.subject_id[probe] == subject])
            n_units = len(rows) // self.probe_k
            if n_units == 0:
                raise CapabilityError(
                    f"subject {subject} has {len(rows)} probe epochs, fewer than probe_k={self.probe_k}"
                )
            for unit in range(n_units):
                members = rows[unit * self.probe_k:(unit + 1) * self.probe_k]
                probe_vectors.append(np.asarray(context.inputs(members)).mean(axis=0))
                probe_subjects.append(int(subject))
                probe_trials.append(int(index.trial_id[members[0]]))
                probe_index.append(unit)
        scores = np.asarray(fitted.score(templates, np.vstack(probe_vectors)), dtype=float)
        expected_shape = (len(probe_vectors), len(gallery))
        scorer = getattr(context.estimator, "id", type(context.estimator).__name__)
        if scores.shape != expected_shape:
            raise CapabilityError(
                f"scorer '{scorer}' returned scores of shape {scores.shape} in fold {context.fold.fold_id}; "
                f"expected (probes, templates) = {expected_shape}"
            )
        if not np.all(np.isfinite(scores)):
            raise CapabilityError(
                f"scorer '{scorer}' returned scores that are not all finite in fold {context.fold.fold_id}"
            )
        probe_subjects_arr = np.repeat(np.array(probe_subjects), len(gallery))
        claimed = np.tile(gallery, len(probe_subjects))
        return FoldRecord(
            fold_id=context.fold.fold_id,
            train={"n": int(len(train)), "subjects": np.unique(index.subject_id[train]).tolist()},
            test={"n": int(len(test)), "subjects": gallery.tolist()},
            rows={
                "subject_id": probe_subjects_arr,
                "session_id": np.full(len(probe_subjects_arr), self.probe_session),
                "trial_id": np.repeat(np.array(probe_trials), len(gallery)),
                "probe_index": np.repeat(np.array(probe_index), len(gallery)),
                "claimed_subject": claimed,
                "score": scores.reshape(-1),
                "is_genuine": probe_subjects_arr == claimed,
            },
            effective_params=fitted.effective_params(),
            fit_seconds=float(seconds),
            seed=int(context.model_seed),
            control_seed=context.control_seed,
            meta={**dict(context.fold.meta), "template_k": self.template_k, "probe_k": self.probe_k},
            kind="verification",
        )

    @staticmethod
    def _ordered(index: EpochIndex, rows: np.ndarray) -> np.ndarray:
        order = np.lexsort((index.onset_sec[rows], index.trial_id[rows]))
        return rows[order]

    def summarise(self, records: Sequence[FoldRecord]) -> dict[str, Any]:
        table = self.unit_table(records)
        value = self.metric_under_weights(table, np.ones(len(table.subjects)))
        genuine = table.extras["genuine"]
        score = table.extras["score"]
        model_seed = table.extras["seed"]
        control_seed = table.extras["control_seed"]
        runs = sorted({(int(c), int(m)) for c, m in zip(control_seed, model_seed)})
        per_run = {
            (control, seed): _weighted_eer(
                score[(control_seed == control) & (model_seed == seed)],
                genuine[(control_seed == control) & (model_seed == seed)],
                np.ones(int(np.sum((control_seed == control) & (model_seed == seed)))),
            )
            for control, seed in runs
        }
        return {
            "metric": self.metric,
            "value": None if not np.isfinite(value) else float(value),
            "per_seed": {
                str(seed): float(np.mean([eer for (_, run_seed), eer in per_run.items() if run_seed == seed]))
                for seed in sorted({seed for _, seed in runs})
            },
            "per_run": {
                run_label(None if control == -1 else control, seed): eer for (control, seed), eer in per_run.items()
            },
            "aggregation_note": (
                "value is the mean of the per-run EERs, each run pooling its own pairs; per_seed averages the runs "
                "of a model seed over its control seeds"
            ),
            "n_seeds": len(set(model_seed.tolist())),
            "n_runs": len(runs),
            "n_folds": len({r.fold_id for r in records}),
            "n_pairs": int(len(genuine)),
            "n_genuine": int(genuine.sum()),
            "n_impostor": int((~genuine).sum()),
            "template_k": self.template_k,
            "probe_k": self.probe_k,
            "pairs": self.pairs,
            "warnings": [],
        }

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable:
        subject = _joined(records, "subject_id", np.int64)
        score = _joined(records, "score", float)
        genuine = _joined(records, "is_genuine", bool)
        seed = np.concatenate([np.full(len(r.rows["score"]), int(r.seed)) for r in records]) if records else np.array([], dtype=np.int64)
        control_seed = np.concatenate([
            np.full(len(r.rows["score"]), -1 if r.control_seed is None else int(r.control_seed)) for r in records
        ]) if records else np.array([], dtype=np.int64)
        keys = np.concatenate([
            np.array([
                f"{run_label(r.control_seed, int(r.seed))}|{r.fold_id}|{s}|{p}|{c}"
                for s, p, c in zip(r.rows["subject_id"], r.rows["probe_index"], r.rows["claimed_subject"])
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
            y_true=genuine.astype(np.int64),
            y_pred=np.zeros(len(subject), dtype=np.int64),
            n_classes=2,
            subjects=subjects,
            fold_subject=np.zeros(1, dtype=np.int64),
            extras={
                "score": score, "genuine": genuine, "subject_position": position, "seed": seed,
                "control_seed": control_seed, "unit_keys": keys.astype(str),
            },
        )

    def metric_under_weights(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray | None = None
    ) -> float:
        """The mean over runs of each run's EER, with each pair weighted by its probe subject's weight."""
        weights = np.asarray(subject_weights, dtype=float)[table.extras["subject_position"]]
        values = [
            _weighted_eer(table.extras["score"][mask], table.extras["genuine"][mask], weights[mask])
            for mask in (table.run == code for code in np.unique(table.run))
        ]
        return float(np.mean(values)) if values else float("nan")

    def chance_level(self, table: UnitTable) -> float:
        return 0.5

    def fold_values(self, records: Sequence[FoldRecord]) -> list[dict[str, Any]]:
        """The equal error rate of each fold record's own pairs; under the gallery protocol a run is one fold record."""
        values: list[dict[str, Any]] = []
        for record in records:
            scores = np.asarray(record.rows["score"], dtype=float)
            genuine = np.asarray(record.rows["is_genuine"], dtype=bool)
            value = _weighted_eer(scores, genuine, np.ones(len(scores)))
            values.append({
                "run": run_label(record.control_seed, int(record.seed)),
                "fold_id": record.fold_id,
                "value": value if np.isfinite(value) else None,
                "n_units": int(len(scores)),
            })
        return values


def _joined(records: Sequence[FoldRecord], column: str, dtype: type) -> np.ndarray:
    if not records:
        return np.array([], dtype=dtype)
    return np.concatenate([np.asarray(r.rows[column], dtype=dtype) for r in records])


def _weighted_eer(scores: np.ndarray, genuine: np.ndarray, weights: np.ndarray) -> float:
    """Equal error rate with per-pair weights; accept a pair when its score reaches the threshold."""
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    g = genuine[order]
    w = weights[order]
    wg = w * g
    wi = w * (~g)
    total_genuine, total_impostor = wg.sum(), wi.sum()
    if total_genuine <= 0 or total_impostor <= 0:
        return float("nan")
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    accept_rate = np.cumsum(wg)[last] / total_genuine
    false_accept = np.cumsum(wi)[last] / total_impostor
    false_reject = np.r_[1.0, 1.0 - accept_rate]
    false_accept = np.r_[0.0, false_accept]
    best = int(np.argmin(np.abs(false_accept - false_reject)))
    return float((false_accept[best] + false_reject[best]) / 2.0)
