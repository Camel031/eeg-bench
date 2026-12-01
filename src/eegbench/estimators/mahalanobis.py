"""Mahalanobis distance: a scorer that learns a covariance from training subjects.

The fit estimates how design rows vary within a subject. Each training row is
centered on the mean of its own subject's training rows, and the pooled
within-subject covariance is S = C'C / n over the n centered rows C (population
normalization, ddof 0, no further mean removed). S is then shrunk toward a
scaled identity, (1 - s) S + s (trace(S) / p) I for p columns: with shrinkage
ledoit_wolf, s is sklearn's Ledoit-Wolf coefficient for the centered rows
(LedoitWolf with assume_centered, since the rows are already centered), and a
number from 0 to 1 fixes s directly.

Templates follow cosine's contract: a template is the mean of its enrollment
rows. The score of a probe against a template is minus the Mahalanobis
distance between them under the shrunk covariance, so a higher score means
more similar and a probe equal to its template scores 0. The covariance is
learned, so the protocol must give training subjects disjoint from the
gallery. A fold with fewer than two training rows, or whose shrunk covariance
is singular (numpy's default matrix-rank tolerance), is refused: it happens,
for example, with shrinkage 0 and fewer centered rows than columns, or when
every training subject contributes a single row.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.covariance import LedoitWolf

from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import register

MAHALANOBIS_DOCS: dict[str, str] = {
    "shrinkage": (
        "Shrinkage of the pooled within-subject covariance S toward a scaled identity, (1 - s) S + "
        "s (trace(S) / columns) I: ledoit_wolf takes s from sklearn's Ledoit-Wolf estimate on the "
        "centered training rows, and a number from 0 to 1 fixes s. A singular result stops the "
        "fold with an error."
    ),
}


@register(
    "estimator",
    "mahalanobis",
    defaults={"shrinkage": "ledoit_wolf"},
    types={"shrinkage": (str, float)},
    docs=MAHALANOBIS_DOCS,
)
class MahalanobisScorer:
    """Mean-vector templates compared by negative Mahalanobis distance under a pooled within-subject covariance."""

    id = "mahalanobis"
    family = "scorer"
    input_kind = "design"
    is_stochastic = False
    needs_inner_split = False
    needs_training_subjects = True

    def __init__(self, shrinkage: str | float = "ledoit_wolf") -> None:
        refusal = f"mahalanobis shrinkage must be 'ledoit_wolf' or a number from 0 to 1, got {shrinkage!r}"
        if isinstance(shrinkage, str):
            if shrinkage != "ledoit_wolf":
                raise ValueError(refusal)
        elif isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float)) or not 0.0 <= shrinkage <= 1.0:
            raise ValueError(refusal)
        else:
            shrinkage = float(shrinkage)
        self.shrinkage = shrinkage

    def fit(self, x: np.ndarray, subject_ids: np.ndarray, meta: FoldMeta, seed: int) -> "FittedMahalanobis":
        if len(x) < 2:
            raise CapabilityError(
                f"mahalanobis estimates a covariance from the training rows and needs at least two, but fold "
                f"{meta.fold_id} has {len(x)}; give the protocol training_subjects disjoint from the gallery"
            )
        flat = np.asarray(x, dtype=float).reshape(len(x), -1)
        subjects = np.asarray(subject_ids)
        centered = np.empty_like(flat)
        for subject in np.unique(subjects):
            rows = subjects == subject
            centered[rows] = flat[rows] - flat[rows].mean(axis=0)
        n_columns = flat.shape[1]
        if self.shrinkage == "ledoit_wolf":
            coefficient = float(LedoitWolf(assume_centered=True).fit(centered).shrinkage_)
        else:
            coefficient = float(self.shrinkage)
        pooled = centered.T @ centered / len(centered)
        covariance = (1.0 - coefficient) * pooled + coefficient * (np.trace(pooled) / n_columns) * np.eye(n_columns)
        if np.linalg.matrix_rank(covariance, hermitian=True) < n_columns:
            if coefficient >= 1.0 or not np.trace(pooled) > 0.0:
                # The shrinkage target is trace(S)/p times I, so no shrinkage helps once the trace is 0.
                advice = (
                    "the centered training rows have zero variance, so no shrinkage can make it invertible; give "
                    "training rows that vary within each subject"
                )
            else:
                advice = "give more training rows per subject or a shrinkage above 0"
            raise CapabilityError(
                f"mahalanobis: the pooled within-subject covariance of fold {meta.fold_id} is singular after "
                f"shrinkage {coefficient:g} ({len(flat)} training rows from {len(np.unique(subjects))} subject(s), "
                f"{n_columns} columns); {advice}"
            )
        try:
            factor = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            raise CapabilityError(
                f"mahalanobis: the pooled within-subject covariance of fold {meta.fold_id} could not be factored "
                f"after shrinkage {coefficient:g}; give more training rows per subject or a larger shrinkage"
            ) from None
        return FittedMahalanobis(
            shrinkage=self.shrinkage,
            coefficient=coefficient,
            factor=factor,
            n_training=int(len(flat)),
            n_subjects=int(len(np.unique(subjects))),
        )


class FittedMahalanobis:
    def __init__(
        self, shrinkage: str | float, coefficient: float, factor: np.ndarray, n_training: int, n_subjects: int
    ) -> None:
        self.shrinkage = shrinkage
        self.coefficient = coefficient
        self.factor = factor
        self.n_training = n_training
        self.n_subjects = n_subjects

    def enrol(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float).reshape(len(x), -1).mean(axis=0, keepdims=True)

    def _whitened(self, x: np.ndarray) -> np.ndarray:
        """Rows mapped by the inverse Cholesky factor, where Mahalanobis distance is Euclidean."""
        return solve_triangular(self.factor, np.asarray(x, dtype=float).reshape(len(x), -1).T, lower=True).T

    def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        t = self._whitened(templates)
        p = self._whitened(probes)
        out = np.empty((len(p), len(t)))
        for column, template in enumerate(t):
            out[:, column] = -np.linalg.norm(p - template, axis=1)
        return out

    def score_pairs(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        """The negative distance of each probe to the template in the same row, as score computes it."""
        return -np.linalg.norm(self._whitened(probes) - self._whitened(templates), axis=1)

    def effective_params(self) -> dict[str, Any]:
        return {
            "id": MahalanobisScorer.id,
            "shrinkage": self.shrinkage,
            "shrinkage_fitted": self.coefficient,
            "n_training_rows": self.n_training,
            "n_training_subjects": self.n_subjects,
            "n_features": int(self.factor.shape[0]),
        }
