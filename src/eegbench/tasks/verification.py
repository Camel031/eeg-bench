"""The verification task.

A verification task does not fit and predict. It builds a template for each
gallery subject from the enrolment session, scores probes from the probe
session against every template, and reports how well genuine pairs separate
from impostor pairs. Which epochs make a template and a probe unit, and how
many, belong here in the task, because changing K changes the answer and is
part of what is being released. The scorer decides how a set of epochs is
turned into one vector and how two vectors are compared.

Under `pairs: all` every probe unit is scored against every gallery template,
so the genuine and impostor pairs are exhaustive.

Under `pairs: sampled` each pair draws its own epochs, the way the source
probe scripts did: template_k enrolment epochs of the claimed subject (every
enrolment epoch when template_k is 0) and probe_k probe epochs of the probe
subject, each without replacement, with numpy's default_rng seeded by the
pair seed. A template is the scorer's enrol of its epochs and a probe the
mean of its epochs, as under `all`. The draw reads nothing but the fold's
index rows and the pair seed, so every scorer, model seed, control seed and
representation sees the same pairs. Two schemes set the counts:

- per subject (n_genuine_per_subject, n_impostor_per_subject): every gallery
  subject, in ascending order, is the probe side of that many genuine pairs
  and then that many impostor pairs, each impostor claiming another gallery
  subject drawn uniformly. Every subject's pair count is fixed, so the probe
  subject weights of the subject bootstrap are not themselves random.
- total (n_genuine_total, n_impostor_total): that many genuine pairs, each for
  a gallery subject drawn uniformly with replacement, then that many impostor
  pairs, each from two distinct gallery subjects (the claimed subject first).
  This reproduces the pair sampler of the earlier probe code's probe scripts draw for draw
  when their subjects are listed in ascending order and each recording's rows
  are in trial and onset order: those scripts draw epochs from their data rows
  in row order, this sampler from each subject's rows ordered by trial and
  onset. A subject's pair count is then random.

Each pair seed in seeds.pair gives its own fold record, a run of its own
beside the control and model seeds. The scored unit is then a pair, not a
probe unit: pairs of one subject share epochs and templates, so they are not
independent, and the subject bootstrap covers only the dependence between
subjects. The probe-side weighting the bootstrap uses for verification is an
open research decision (docs/backlog.md); sampling does not change it.

How templates and probe units are formed lives in GalleryTask, which the
identification task shares, so the two tasks score the same units.
"""
from __future__ import annotations

from dataclasses import dataclass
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
from eegbench.values import NoneType

PAIR_POLICIES = ("all", "sampled")
PER_SUBJECT_COUNTS = ("n_genuine_per_subject", "n_impostor_per_subject")
TOTAL_COUNTS = ("n_genuine_total", "n_impostor_total")
PAIR_COUNTS = PER_SUBJECT_COUNTS + TOTAL_COUNTS
"""The pair-count parameters: exactly one of the two schemes under pairs: sampled, none under pairs: all."""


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
        "Which genuine and impostor pairs are scored: every pair, or pairs drawn with each seed in "
        "seeds.pair, one fold record per pair seed."
    ),
    "metric": "Metric reported for the run; lower is better.",
}
"""The descriptions the gallery tasks share; identification takes its four session and count fields from here."""

SAMPLING_DOCS: dict[str, str] = {
    "template_k": (
        "Number of enrolment epochs per subject that make the template: the first template_k in trial then "
        "onset order, or under pairs: sampled template_k drawn at random without replacement for each pair. "
        "0 uses all enrolment epochs; a subject with fewer epochs stops the fold with an error."
    ),
    "probe_k": (
        "Number of probe-session epochs averaged into one probe unit: consecutive epochs in trial then onset "
        "order, dropping those after the last full unit, or under pairs: sampled probe_k drawn at random "
        "without replacement for each pair. At least 1; a subject with fewer stops the fold with an error."
    ),
    "n_genuine_per_subject": (
        "Genuine pairs drawn for every gallery subject under pairs: sampled, each with its own randomly drawn "
        "template and probe epochs. Give it with n_impostor_per_subject, or give the two total counts "
        "instead. At least 1; null under pairs: all."
    ),
    "n_impostor_per_subject": (
        "Impostor pairs drawn with every gallery subject on the probe side under pairs: sampled, each claiming "
        "another gallery subject drawn uniformly. Give it with n_genuine_per_subject. At least 1; null under "
        "pairs: all."
    ),
    "n_genuine_total": (
        "Genuine pairs drawn in total under pairs: sampled, each for a gallery subject drawn uniformly with "
        "replacement, as the pair sampler of the earlier probe scripts did. Give it with n_impostor_total "
        "instead of the per-subject counts. At least 1; null otherwise."
    ),
    "n_impostor_total": (
        "Impostor pairs drawn in total under pairs: sampled, each from two distinct gallery subjects drawn "
        "uniformly, the claimed subject first. Give it with n_genuine_total instead of the per-subject "
        "counts. At least 1; null otherwise."
    ),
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
        "sampled": (
            "Draws each pair's template and probe epochs at random with a pair seed from seeds.pair; needs "
            "the two per-subject counts or the two total counts."
        ),
    },
}


@dataclass(frozen=True)
class ScoredProbes:
    """One fold's gallery, the fitted scorer, and every probe unit scored against every template."""

    train: np.ndarray
    test: np.ndarray
    gallery: np.ndarray
    fitted: Any
    seconds: float
    scores: np.ndarray
    probe_subjects: np.ndarray
    probe_trials: np.ndarray
    probe_index: np.ndarray


@dataclass(frozen=True)
class SampledPairs:
    """The pairs one pair seed draws: per pair, the probe subject, the claimed subject and the index rows of
    the template's enrolment epochs and of the probe's epochs, in the order they were drawn."""

    probe_subject: np.ndarray
    claimed_subject: np.ndarray
    template_rows: tuple[np.ndarray, ...]
    probe_rows: tuple[np.ndarray, ...]


class GalleryTask:
    """Enrolment templates and probe units, formed the same way for every gallery task."""

    id = "gallery"
    family = "scorer"

    def __init__(self, enrol_session: int = 1, probe_session: int = 2, template_k: int = 0, probe_k: int = 1) -> None:
        if enrol_session == probe_session:
            raise ValueError("enrol_session and probe_session must differ")
        if template_k < 0 or probe_k < 1:
            raise ValueError("template_k must be 0 (all enrolment epochs) or positive, probe_k at least 1")
        self.enrol_session = int(enrol_session)
        self.probe_session = int(probe_session)
        self.template_k = int(template_k)
        self.probe_k = int(probe_k)

    def prepare_index(self, index: EpochIndex) -> EpochIndex:
        return index

    def check_capabilities(self, capabilities: Capabilities, protocol: Any, estimator: Any) -> list[str]:
        problems = []
        if getattr(estimator, "family", "predictor") != "scorer":
            problems.append(
                f"{self.id} needs a scorer; estimator '{getattr(estimator, 'id', estimator)}' is a predictor"
            )
        protocol_family = getattr(protocol, "task_family", "predictor")
        if protocol_family != "scorer":
            problems.append(
                f"protocol '{getattr(protocol, 'id', protocol)}' makes folds for a {protocol_family} task; "
                f"{self.id} needs a gallery protocol such as verification_gallery"
            )
        for session in (self.enrol_session, self.probe_session):
            if session not in capabilities.session_ids:
                problems.append(
                    f"{self.id} uses session {session}, which this selection does not have "
                    f"(sessions {list(capabilities.session_ids)})"
                )
        both = [s for s, n in capabilities.sessions_per_subject.items() if n >= 2]
        if len(both) < 2:
            problems.append(f"{self.id} needs at least two subjects with both sessions")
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
            if capabilities.min_epochs_per_trial is None or not capabilities.trial_ids:
                problems.append(
                    f"{self.id} with template_k or probe_k above 1 needs the dataset to declare "
                    "min_epochs_per_trial and trial_ids, so the counts can be checked before loading"
                )
            else:
                for name, k in needs:
                    session = self.enrol_session if name == "template_k" else self.probe_session
                    available, where = self._shortest_session(capabilities, protocol, session)
                    if k > available:
                        problems.append(
                            f"{name}={k} needs that many epochs in a subject's session, but the shortest session "
                            f"{where}offers {available} after excluded trials"
                        )
        return problems

    def _shortest_session(self, capabilities: Capabilities, protocol: Any, session: int) -> tuple[int, str]:
        """The fewest epochs a gallery subject's recording of session is sure to hold, and which recording it is.

        Each recording holds min_epochs_per_trial epochs per trial it holds that
        the protocol does not exclude: the trials trial_ids_by_recording lists
        for it, or every id in trial_ids. The gallery is the protocol's own when
        it names one before loading, every subject recorded in both sessions
        otherwise. Without a per-recording declaration every recording holds the
        same trials, and no recording is named.
        """
        excluded = set(getattr(protocol, "exclude_trials", ()) or ())
        per_trial = int(capabilities.min_epochs_per_trial or 0)
        every = per_trial * len([t for t in capabilities.trial_ids if t not in excluded])
        by_recording = capabilities.trial_ids_by_recording or {}
        recorded = set(capabilities.recordings)
        if not recorded or not by_recording:
            return every, ""
        gallery_of = getattr(protocol, "gallery", None)
        if callable(gallery_of):
            candidates = [int(subject) for subject in gallery_of(capabilities)]
        else:
            candidates = sorted({
                int(subject) for subject, _ in recorded
                if (subject, self.enrol_session) in recorded and (subject, self.probe_session) in recorded
            })
        fewest: tuple[int, str] | None = None
        for subject in candidates:
            if (subject, session) not in recorded:
                continue
            trials = by_recording.get((subject, session), capabilities.trial_ids)
            count = per_trial * len([t for t in trials if t not in excluded])
            if fewest is None or count < fewest[0]:
                fewest = (count, f"(subject {subject} session {session}) ")
        return fewest if fewest is not None else (every, "")

    def training_epochs_per_trial(self, capabilities: Capabilities) -> int | None:
        return capabilities.min_epochs_per_trial

    def coverage_fraction(self, index: EpochIndex, rows: np.ndarray) -> float:
        return 1.0

    def score_probes(self, context: FoldContext) -> ScoredProbes:
        """Fit the scorer, enrol each gallery subject, and score every probe unit against every template."""
        index = context.index
        test = np.asarray(context.fold.test, dtype=np.int64)
        train = np.asarray(context.fold.train, dtype=np.int64)
        enrol, probe, gallery = self._gallery(index, test, context.fold.fold_id)
        # The counts are read from the index, so a subject short of epochs stops the fold before the scorer is
        # fitted, as draw_pairs stops it under pairs: sampled.
        enrol_of = {int(s): self._ordered(index, enrol[index.subject_id[enrol] == s]) for s in gallery}
        probe_of = {int(s): self._ordered(index, probe[index.subject_id[probe] == s]) for s in gallery}
        for subject in gallery:
            if self.template_k and len(enrol_of[int(subject)]) < self.template_k:
                raise CapabilityError(
                    f"subject {subject} has {len(enrol_of[int(subject)])} enrolment epochs, template_k is "
                    f"{self.template_k}"
                )
        for subject in gallery:
            if len(probe_of[int(subject)]) < self.probe_k:
                raise CapabilityError(
                    f"subject {subject} has {len(probe_of[int(subject)])} probe epochs, fewer than "
                    f"probe_k={self.probe_k}"
                )
        fitted, seconds = self._fit_scorer(context, train, test)

        templates = []
        for subject in gallery:
            rows = enrol_of[int(subject)]
            if self.template_k:
                rows = rows[: self.template_k]
            templates.append(fitted.enrol(context.inputs(rows)))
        templates = np.vstack(templates)

        probe_vectors, probe_subjects, probe_trials, probe_index = [], [], [], []
        for subject in gallery:
            rows = probe_of[int(subject)]
            n_units = len(rows) // self.probe_k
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
        return ScoredProbes(
            train=train, test=test, gallery=gallery, fitted=fitted, seconds=float(seconds), scores=scores,
            probe_subjects=np.array(probe_subjects), probe_trials=np.array(probe_trials),
            probe_index=np.array(probe_index),
        )

    def _gallery(self, index: EpochIndex, test: np.ndarray, fold_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The fold's enrolment rows, probe rows and gallery: the subjects with test rows in both sessions."""
        enrol = test[index.session_id[test] == self.enrol_session]
        probe = test[index.session_id[test] == self.probe_session]
        gallery = np.intersect1d(np.unique(index.subject_id[enrol]), np.unique(index.subject_id[probe]))
        if len(gallery) < 2:
            raise CapabilityError(f"fold {fold_id} has fewer than two subjects with both sessions")
        return enrol, probe, gallery

    @staticmethod
    def _fit_scorer(context: FoldContext, train: np.ndarray, test: np.ndarray) -> tuple[Any, float]:
        """The scorer, and its preprocessing, fitted on the fold's training rows (which may be none)."""
        meta = context.fold_meta(train, test)
        x_train = context.inputs(train) if len(train) else np.empty((0,) + context.inputs(test[:1]).shape[1:])
        return context.fit(x_train, context.index.subject_id[train], meta)

    @staticmethod
    def _ordered(index: EpochIndex, rows: np.ndarray) -> np.ndarray:
        order = np.lexsort((index.onset_sec[rows], index.trial_id[rows]))
        return rows[order]


@register(
    "task",
    "verification",
    defaults={
        "enrol_session": 1, "probe_session": 2, "template_k": 0, "probe_k": 1, "pairs": "all",
        "n_genuine_per_subject": None, "n_impostor_per_subject": None, "n_genuine_total": None,
        "n_impostor_total": None, "metric": "eer",
    },
    types={name: (int, NoneType) for name in PAIR_COUNTS},
    choices={"metric": ("eer",), "pairs": PAIR_POLICIES},
    legacy={"pairs": "all", **{name: None for name in PAIR_COUNTS}},
    docs={**VERIFICATION_DOCS, **SAMPLING_DOCS},
    choice_docs=VERIFICATION_CHOICE_DOCS,
)
class VerificationTask(GalleryTask):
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
        n_genuine_per_subject: int | None = None,
        n_impostor_per_subject: int | None = None,
        n_genuine_total: int | None = None,
        n_impostor_total: int | None = None,
        metric: str = "eer",
    ) -> None:
        super().__init__(enrol_session, probe_session, template_k, probe_k)
        if pairs not in PAIR_POLICIES:
            raise ValueError(f"pairs must be one of {', '.join(PAIR_POLICIES)}")
        counts = {
            "n_genuine_per_subject": n_genuine_per_subject, "n_impostor_per_subject": n_impostor_per_subject,
            "n_genuine_total": n_genuine_total, "n_impostor_total": n_impostor_total,
        }
        self.counts = _pair_counts(pairs, counts)
        self.pairs = pairs
        self.metric = metric

    @property
    def uses_pair_seeds(self) -> bool:
        """Whether the task draws its pairs with the seeds in seeds.pair, which resolution then requires."""
        return self.pairs == "sampled"

    def adopt_record_context(self, derived: Mapping[str, Any]) -> None:
        """Nothing in a verification unit table depends on the record's label space."""

    def permutation_problems(
        self, unit: str, label_level: LabelLevel | None = None, *, subject: str = "label_permutation_null",
        remedy: str | None = None,
    ) -> list[str]:
        return [f"{subject} is defined for classification; a verification task has no label to permute"]

    def run_fold(self, context: FoldContext) -> FoldRecord:
        if self.pairs == "sampled":
            return self._run_sampled(context)
        index = context.index
        scored = self.score_probes(context)
        gallery = scored.gallery
        probe_subjects_arr = np.repeat(scored.probe_subjects, len(gallery))
        claimed = np.tile(gallery, len(scored.probe_subjects))
        return FoldRecord(
            fold_id=context.fold.fold_id,
            train={"n": int(len(scored.train)), "subjects": np.unique(index.subject_id[scored.train]).tolist()},
            test={"n": int(len(scored.test)), "subjects": gallery.tolist()},
            rows={
                "subject_id": probe_subjects_arr,
                "session_id": np.full(len(probe_subjects_arr), self.probe_session),
                "trial_id": np.repeat(scored.probe_trials, len(gallery)),
                "probe_index": np.repeat(scored.probe_index, len(gallery)),
                "claimed_subject": claimed,
                "score": scored.scores.reshape(-1),
                "is_genuine": probe_subjects_arr == claimed,
            },
            effective_params=scored.fitted.effective_params(),
            fit_seconds=scored.seconds,
            seed=int(context.model_seed),
            control_seed=context.control_seed,
            meta={**dict(context.fold.meta), "template_k": self.template_k, "probe_k": self.probe_k},
            kind="verification",
        )

    def draw_pairs(
        self, index: EpochIndex, test_rows: np.ndarray, pair_seed: int, fold_id: str = "gallery"
    ) -> SampledPairs:
        """The pairs pair_seed draws from the fold's test rows; it reads nothing but the index and the seed."""
        test = np.asarray(test_rows, dtype=np.int64)
        enrol, probe, gallery = self._gallery(index, test, fold_id)
        enrol_of = {int(s): self._ordered(index, enrol[index.subject_id[enrol] == s]) for s in gallery}
        probe_of = {int(s): self._ordered(index, probe[index.subject_id[probe] == s]) for s in gallery}
        for subject in enrol_of:
            if self.template_k and len(enrol_of[subject]) < self.template_k:
                raise CapabilityError(
                    f"subject {subject} has {len(enrol_of[subject])} enrolment epochs, template_k is "
                    f"{self.template_k}"
                )
            if len(probe_of[subject]) < self.probe_k:
                raise CapabilityError(
                    f"subject {subject} has {len(probe_of[subject])} probe epochs, fewer than probe_k={self.probe_k}"
                )
        rng = np.random.default_rng(int(pair_seed))
        drawn: dict[str, list[Any]] = {"probe": [], "claimed": [], "template_rows": [], "probe_rows": []}

        def add(probe_subject: int, claimed: int) -> None:
            # The template's epochs are drawn before the probe's, as the source sampler drew them.
            template = enrol_of[claimed]
            if self.template_k:
                template = rng.choice(template, self.template_k, replace=False)
            drawn["template_rows"].append(np.asarray(template, dtype=np.int64))
            drawn["probe_rows"].append(np.asarray(rng.choice(probe_of[probe_subject], self.probe_k, replace=False)))
            drawn["probe"].append(probe_subject)
            drawn["claimed"].append(claimed)

        if self.counts["n_genuine_per_subject"] is not None:
            for subject in gallery:
                others = gallery[gallery != subject]
                for _ in range(self.counts["n_genuine_per_subject"]):
                    add(int(subject), int(subject))
                for _ in range(self.counts["n_impostor_per_subject"]):
                    add(int(subject), int(others[rng.integers(len(others))]))
        else:
            for _ in range(self.counts["n_genuine_total"]):
                subject = int(gallery[rng.integers(len(gallery))])
                add(subject, subject)
            for _ in range(self.counts["n_impostor_total"]):
                claimed, probe_subject = rng.choice(gallery, 2, replace=False)
                add(int(probe_subject), int(claimed))
        return SampledPairs(
            probe_subject=np.asarray(drawn["probe"], dtype=np.int64),
            claimed_subject=np.asarray(drawn["claimed"], dtype=np.int64),
            template_rows=tuple(drawn["template_rows"]),
            probe_rows=tuple(drawn["probe_rows"]),
        )

    def _run_sampled(self, context: FoldContext) -> FoldRecord:
        """Draw the fold's pairs with its pair seed, fit the scorer, and score each pair's template and probe."""
        if context.pair_seed is None:
            raise CapabilityError(
                f"fold {context.fold.fold_id} was given no pair seed; verification with pairs: sampled draws its "
                "pairs with the seeds in seeds.pair"
            )
        index = context.index
        test = np.asarray(context.fold.test, dtype=np.int64)
        train = np.asarray(context.fold.train, dtype=np.int64)
        pairs = self.draw_pairs(index, test, int(context.pair_seed), context.fold.fold_id)
        fitted, seconds = self._fit_scorer(context, train, test)
        full: dict[int, np.ndarray] = {}
        templates = []
        for claimed, rows in zip(pairs.claimed_subject.tolist(), pairs.template_rows):
            if self.template_k:
                templates.append(fitted.enrol(context.inputs(rows)))
                continue
            # Every enrolment epoch makes the template, so a subject's template is built once.
            if claimed not in full:
                full[claimed] = fitted.enrol(context.inputs(rows))
            templates.append(full[claimed])
        probes = np.vstack([np.asarray(context.inputs(rows)).mean(axis=0) for rows in pairs.probe_rows])
        scores = np.asarray(fitted.score_pairs(np.vstack(templates), probes), dtype=float)
        scorer = getattr(context.estimator, "id", type(context.estimator).__name__)
        if scores.shape != (len(pairs.probe_rows),):
            raise CapabilityError(
                f"scorer '{scorer}' returned pair scores of shape {scores.shape} in fold {context.fold.fold_id}; "
                f"expected one per pair, ({len(pairs.probe_rows)},)"
            )
        if not np.all(np.isfinite(scores)):
            raise CapabilityError(
                f"scorer '{scorer}' returned scores that are not all finite in fold {context.fold.fold_id}"
            )
        # The test subjects are the gallery the pairs were drawn from, not only the subjects a draw put on the
        # probe side, so every pair seed's record of the fold names the same gallery.
        _, _, gallery = self._gallery(index, test, context.fold.fold_id)
        return FoldRecord(
            fold_id=context.fold.fold_id,
            train={"n": int(len(train)), "subjects": np.unique(index.subject_id[train]).tolist()},
            test={"n": int(len(test)), "subjects": gallery.tolist()},
            rows={
                "subject_id": pairs.probe_subject,
                "session_id": np.full(len(scores), self.probe_session),
                "trial_id": np.array([int(index.trial_id[rows[0]]) for rows in pairs.probe_rows], dtype=np.int64),
                "pair_index": np.arange(len(scores)),
                "claimed_subject": pairs.claimed_subject,
                "score": scores,
                "is_genuine": pairs.probe_subject == pairs.claimed_subject,
            },
            effective_params=fitted.effective_params(),
            fit_seconds=float(seconds),
            seed=int(context.model_seed),
            control_seed=context.control_seed,
            meta={**dict(context.fold.meta), "template_k": self.template_k, "probe_k": self.probe_k},
            kind="verification",
            pair_seed=int(context.pair_seed),
        )

    def summarise(self, records: Sequence[FoldRecord]) -> dict[str, Any]:
        table = self.unit_table(records)
        value = self.metric_under_weights(table, np.ones(len(table.subjects)))
        genuine = table.extras["genuine"]
        score = table.extras["score"]
        model_seed = table.extras["seed"]
        control_seed = table.extras["control_seed"]
        pair_seed = table.extras["pair_seed"]
        runs = sorted({(int(c), int(m), int(p)) for c, m, p in zip(control_seed, model_seed, pair_seed)})
        per_run = {}
        for control, seed, pair in runs:
            mask = (control_seed == control) & (model_seed == seed) & (pair_seed == pair)
            per_run[(control, seed, pair)] = _weighted_eer(score[mask], genuine[mask], np.ones(int(mask.sum())))
        sampled = any(pair != -1 for _, _, pair in runs)
        summary: dict[str, Any] = {
            "metric": self.metric,
            "value": None if not np.isfinite(value) else float(value),
            "per_seed": {
                str(seed): float(np.mean([eer for (_, run_seed, _), eer in per_run.items() if run_seed == seed]))
                for seed in sorted({seed for _, seed, _ in runs})
            },
            "per_run": {
                run_label(None if control == -1 else control, seed, None if pair == -1 else pair): eer
                for (control, seed, pair), eer in per_run.items()
            },
            "aggregation_note": (
                "value is the mean of the per-run EERs, each run (control seed, model seed and pair seed) pooling "
                "its own sampled pairs; per_seed averages the runs of a model seed over its control and pair "
                "seeds, per_pair_seed the runs of a pair seed over its control and model seeds"
                if sampled else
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
        if sampled:
            per_pair_seed = {
                str(pair): float(np.mean([eer for (_, _, run_pair), eer in per_run.items() if run_pair == pair]))
                for pair in sorted({pair for _, _, pair in runs})
            }
            summary["per_pair_seed"] = per_pair_seed
            spread = _spread(per_pair_seed.values())
            if spread is not None:
                summary["pair_seed_spread"] = spread
        return summary

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable:
        subject = _joined(records, "subject_id", np.int64)
        score = _joined(records, "score", float)
        genuine = _joined(records, "is_genuine", bool)
        seed = _per_row(records, lambda r: int(r.seed))
        control_seed = _per_row(records, lambda r: -1 if r.control_seed is None else int(r.control_seed))
        pair_seed = _per_row(records, lambda r: -1 if r.pair_seed is None else int(r.pair_seed))
        keys = np.concatenate([
            np.array([
                f"{run_label(r.control_seed, int(r.seed), r.pair_seed)}|{r.fold_id}|{s}|{p}|{c}"
                for s, p, c in zip(r.rows["subject_id"], _unit_column(r), r.rows["claimed_subject"])
            ], dtype=object)
            for r in records
        ]) if records else np.array([], dtype=object)
        subjects = np.unique(subject)
        position = np.searchsorted(subjects, subject)
        run_keys = (
            np.stack([control_seed, seed, pair_seed], axis=1) if len(subject) else np.empty((0, 3), dtype=np.int64)
        )
        _, run_code = np.unique(run_keys, axis=0, return_inverse=True)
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
                "control_seed": control_seed, "pair_seed": pair_seed, "unit_keys": keys.astype(str),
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
                "run": run_label(record.control_seed, int(record.seed), record.pair_seed),
                "fold_id": record.fold_id,
                "value": value if np.isfinite(value) else None,
                "n_units": int(len(scores)),
            })
        return values


def _pair_counts(pairs: str, counts: Mapping[str, int | None]) -> dict[str, int | None]:
    """The pair counts checked against the pair policy: none under all, one complete scheme under sampled."""
    given = [name for name in PAIR_COUNTS if counts[name] is not None]
    if pairs == "all":
        if given:
            raise ValueError(
                f"pairs: all scores every pair, so {', '.join(given)} must be null; write pairs: sampled to draw pairs"
            )
        return dict(counts)
    per_subject = [name for name in PER_SUBJECT_COUNTS if name in given]
    total = [name for name in TOTAL_COUNTS if name in given]
    if per_subject and total:
        raise ValueError(
            "pairs: sampled takes the per-subject counts or the total counts, not both; "
            f"{', '.join(per_subject + total)} were given"
        )
    if not given:
        raise ValueError(
            "pairs: sampled needs n_genuine_per_subject and n_impostor_per_subject, or n_genuine_total and "
            "n_impostor_total"
        )
    scheme = PER_SUBJECT_COUNTS if per_subject else TOTAL_COUNTS
    missing = [name for name in scheme if name not in given]
    if missing:
        raise ValueError(f"pairs: sampled with {', '.join(given)} also needs {', '.join(missing)}")
    for name in given:
        value = counts[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be at least 1, got {value!r}")
    return {name: (None if counts[name] is None else int(counts[name])) for name in PAIR_COUNTS}


def _unit_column(record: FoldRecord) -> Any:
    """What tells a record's units of one subject apart: probe_index under pairs: all, pair_index when sampled."""
    return record.rows["probe_index"] if "probe_index" in record.rows else record.rows["pair_index"]


def _per_row(records: Sequence[FoldRecord], value: Any) -> np.ndarray:
    """One value per fold record, repeated over the record's rows."""
    if not records:
        return np.array([], dtype=np.int64)
    return np.concatenate([np.full(len(r.rows["score"]), value(r), dtype=np.int64) for r in records])


def _spread(means: Any) -> dict[str, float] | None:
    """The minimum, maximum and standard deviation (ddof 1) of the finite means, when there are two or more."""
    finite = np.array([value for value in means if value is not None and np.isfinite(value)], dtype=float)
    if len(finite) < 2:
        return None
    return {"min": float(finite.min()), "max": float(finite.max()), "std": float(finite.std(ddof=1))}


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
