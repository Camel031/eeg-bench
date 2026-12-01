"""Cosine similarity: the simplest member of the scorer family.

A template is the mean of the enrollment vectors; a score is the cosine between
a probe and a template. With center: training_mean, vectors are centered on the
mean of the training subjects first, which is a learned step and therefore
needs training subjects disjoint from the gallery.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import register


COSINE_DOCS: dict[str, str] = {
    "center": (
        "Whether vectors are centered before templates are built and cosine scores computed. "
        "training_mean subtracts the mean of the fold's training rows, so the protocol must "
        "give training subjects disjoint from the gallery."
    ),
}

COSINE_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "center": {
        "none": (
            "Enrollment and probe vectors are compared as they are, and the training rows are not "
            "used."
        ),
        "training_mean": (
            "Subtracts the mean vector of the fold's training rows from enrollment and probe "
            "vectors; a fold with no training rows is an error."
        ),
    },
}


@register(
    "estimator",
    "cosine",
    defaults={"center": "none"},
    choices={"center": ("none", "training_mean")},
    docs=COSINE_DOCS,
    choice_docs=COSINE_CHOICE_DOCS,
)
class CosineScorer:
    """Mean-vector templates compared by cosine similarity."""

    id = "cosine"
    family = "scorer"
    input_kind = "design"
    is_stochastic = False
    needs_inner_split = False

    def __init__(self, center: str = "none") -> None:
        if center not in ("none", "training_mean"):
            raise ValueError("center must be 'none' or 'training_mean'")
        self.center = center

    @property
    def needs_training_subjects(self) -> bool:
        return self.center == "training_mean"

    def fit(self, x: np.ndarray, subject_ids: np.ndarray, meta: FoldMeta, seed: int) -> "FittedCosine":
        if self.center == "training_mean":
            if len(x) == 0:
                raise CapabilityError(
                    "cosine with center: training_mean learns a mean from training subjects, and this "
                    "fold has none; give the protocol training_subjects disjoint from the gallery"
                )
            offset = np.asarray(x, dtype=float).reshape(len(x), -1).mean(axis=0)
        else:
            offset = None
        return FittedCosine(center=self.center, offset=offset, n_training=int(len(x)))


class FittedCosine:
    def __init__(self, center: str, offset: np.ndarray | None, n_training: int) -> None:
        self.center = center
        self.offset = offset
        self.n_training = n_training

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        flat = np.asarray(x, dtype=float).reshape(len(x), -1)
        if self.offset is not None:
            flat = flat - self.offset
        return flat

    def enrol(self, x: np.ndarray) -> np.ndarray:
        return self._prepare(x).mean(axis=0, keepdims=True)

    def score(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        t = np.asarray(templates, dtype=float)
        p = self._prepare(probes)
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        return p @ t.T

    def score_pairs(self, templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
        """The cosine of each probe with the template in the same row; score's matching entries up to rounding."""
        t = np.asarray(templates, dtype=float)
        p = self._prepare(probes)
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        return np.einsum("ij,ij->i", p, t)

    def effective_params(self) -> dict[str, Any]:
        return {"id": CosineScorer.id, "center": self.center, "n_training_rows": self.n_training}
