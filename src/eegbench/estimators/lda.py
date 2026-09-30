"""Linear discriminant analysis.

sklearn's LinearDiscriminantAnalysis with its solver, shrinkage and tol
declared, and every other sklearn parameter left at its default. The fit uses
no random numbers, so the estimator is deterministic and one model seed is
enough.

LDA has no class weight: its class priors come from the class frequencies of
the training rows. It declares class_weight_support uniform_only, so a task
that asks for weights that are not all equal (balanced, balanced_subsample,
or a mapping with unequal weights) is refused before loading, and again when
the fold is fitted; balanced is refused even when a fold's classes happen to
be balanced. A mapping that weights every class equally changes nothing and
is accepted. The eigen solver needs a nonsingular within-class
covariance; a fold where it is singular is refused with a pointer to
shrinkage rather than failing inside the linear algebra.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import register
from eegbench.values import NoneType

LDA_SOLVERS = ("svd", "lsqr", "eigen")

LDA_DOCS: dict[str, str] = {
    "solver": (
        "How the discriminants are computed: svd, lsqr or eigen. Only lsqr and eigen accept "
        "shrinkage; eigen also needs a nonsingular within-class covariance, and a fold where it "
        "is singular is refused."
    ),
    "shrinkage": (
        "Shrinkage of the within-class covariance toward a scaled identity: null for none, auto "
        "for the Ledoit-Wolf coefficient, or a fixed number from 0 to 1. Needs solver lsqr or "
        "eigen; the spec is rejected when it is set with svd."
    ),
    "tol": (
        "Singular values of the scaled training data at or below this threshold count as zero "
        "when the svd solver estimates the rank. Must be at least 0. The lsqr and eigen solvers "
        "do not use it."
    ),
}

LDA_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "solver": {
        "svd": "Singular value decomposition; never forms the covariance and takes no shrinkage.",
        "lsqr": "Least-squares solution of the discriminant equations; accepts shrinkage.",
        "eigen": (
            "Eigenvalue decomposition of the between-class against the within-class covariance; "
            "accepts shrinkage."
        ),
    },
}


def _uniform_class_weight(class_weight: Any) -> bool:
    """Whether the task's class weight leaves every class weighted the same."""
    if class_weight is None:
        return True
    if isinstance(class_weight, Mapping):
        return len({float(weight) for weight in class_weight.values()}) <= 1
    return False


@register(
    "estimator",
    "lda",
    defaults={"solver": "svd", "shrinkage": None, "tol": 1e-4},
    types={"shrinkage": (NoneType, str, float)},
    choices={"solver": LDA_SOLVERS},
    docs=LDA_DOCS,
    choice_docs=LDA_CHOICE_DOCS,
)
class LdaEstimator:
    """sklearn's linear discriminant analysis, deterministic and without class weights."""

    id = "lda"
    family = "predictor"
    provides_scores = True
    is_stochastic = False
    needs_inner_split = False
    input_kind = "design"
    class_weight_support = "uniform_only"

    def __init__(self, solver: str = "svd", shrinkage: str | float | None = None, tol: float = 1e-4) -> None:
        if solver not in LDA_SOLVERS:
            raise ValueError(f"unknown lda solver '{solver}'; supported solvers are: {', '.join(LDA_SOLVERS)}")
        if isinstance(shrinkage, str):
            if shrinkage != "auto":
                raise ValueError(f"lda shrinkage must be null, 'auto' or a number from 0 to 1, got {shrinkage!r}")
        elif shrinkage is not None:
            if isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float)) or not 0.0 <= shrinkage <= 1.0:
                raise ValueError(f"lda shrinkage must be null, 'auto' or a number from 0 to 1, got {shrinkage!r}")
            shrinkage = float(shrinkage)
        if shrinkage is not None and solver == "svd":
            raise ValueError("lda shrinkage needs solver lsqr or eigen; the svd solver does not shrink")
        self.params: dict[str, Any] = {"solver": solver, "shrinkage": shrinkage, "tol": tol}
        LinearDiscriminantAnalysis(**self.params)._validate_params()

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> "FittedLda":
        if not _uniform_class_weight(meta.class_weight):
            raise CapabilityError(
                f"lda has no class weight, and the task asks for class_weight {meta.class_weight!r} in fold "
                f"{meta.fold_id}; set the task's class_weight to null or use an estimator that takes one"
            )
        model = LinearDiscriminantAnalysis(**self.params)
        try:
            model.fit(x, y)
        except np.linalg.LinAlgError as error:
            raise CapabilityError(
                f"lda solver {self.params['solver']} could not factor the within-class covariance in fold "
                f"{meta.fold_id} ({error}); it is singular when there are fewer training rows than columns or "
                "columns are collinear; set shrinkage, or use solver svd"
            ) from None
        return FittedLda(model=model)


class FittedLda:
    """A fitted LDA and the parameters that actually produced it."""

    def __init__(self, model: LinearDiscriminantAnalysis) -> None:
        self.model = model

    @property
    def classes(self) -> np.ndarray:
        return self.model.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        return self.model.predict_proba(x)

    def effective_params(self) -> dict[str, Any]:
        params = dict(self.model.get_params())
        params.update(
            {
                "id": LdaEstimator.id,
                "n_features_in": int(getattr(self.model, "n_features_in_", 0)),
                "classes": [int(c) for c in self.model.classes_],
                "sklearn_estimator": type(self.model).__name__,
            }
        )
        return params
