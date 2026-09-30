"""Histogram gradient boosting.

sklearn's HistGradientBoostingClassifier with early stopping switched off, so
every fit runs exactly max_iter boosting iterations on all of the fold's
training rows and no validation rows are held out behind the protocol's back.
The declared parameters are the ones that shape the trees and the steps;
every other sklearn parameter keeps its default.

The model seed is the random state. With these parameters the only draw is
the subsample sklearn takes to find the bin edges when a fold has more than
200000 training rows, so smaller folds give the same model for every seed;
the estimator still declares itself stochastic because larger ones do not.
Class weight comes from the task, as for the random forest; balanced_subsample
is a random forest weighting, so the estimator declares class_weight_support
no_subsample and it is refused before loading, and again when the fold is
fitted.

sklearn grows the trees on OpenMP threads, one per physical core unless told
otherwise, and has no n_jobs parameter for it. The fit and every prediction
therefore run under threadpoolctl's limit of execution.n_jobs OpenMP threads,
restored afterwards, so a service's cap on n_jobs holds for this estimator
too; -1 leaves sklearn's own count. The thread count can move the last bits of
the gradient sums sklearn reduces over threads, so a result repeats bit for
bit for the same seed, n_jobs, machine and sklearn build.
"""
from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import register
from eegbench.values import NoneType

GRADIENT_BOOSTING_DOCS: dict[str, str] = {
    "learning_rate": (
        "Shrinkage applied to each tree's contribution; smaller values need more iterations. Must "
        "be greater than 0."
    ),
    "max_iter": (
        "Number of boosting iterations. Early stopping is off, so every fit runs exactly this "
        "many; a multiclass task grows one tree per class per iteration. Must be at least 1."
    ),
    "max_leaf_nodes": "Maximum number of leaves per tree. null leaves it unlimited; an integer must be at least 2.",
    "max_depth": (
        "Maximum depth of each tree, counted in edges from the root. null leaves the depth "
        "unlimited; an integer must be at least 1."
    ),
    "min_samples_leaf": (
        "Minimum number of training rows each leaf must keep. Must be at least 1; the default 20 "
        "leaves very small folds with shallow trees."
    ),
    "l2_regularization": "L2 penalty on the leaf values. 0.0 applies none; must be at least 0.0.",
    "max_bins": (
        "Maximum number of bins each column's values are sorted into before the trees are grown, "
        "from 2 to 255. Missing values use one more bin of their own."
    ),
}


@register(
    "estimator",
    "gradient_boosting",
    defaults={
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "max_depth": None,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "max_bins": 255,
    },
    types={"max_leaf_nodes": (int, NoneType), "max_depth": (int, NoneType)},
    docs=GRADIENT_BOOSTING_DOCS,
)
class GradientBoostingEstimator:
    """sklearn's histogram gradient boosting without early stopping, seeded per run."""

    id = "gradient_boosting"
    family = "predictor"
    provides_scores = True
    is_stochastic = True
    needs_inner_split = False
    input_kind = "design"
    class_weight_support = "no_subsample"

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_leaf_nodes: int | None = 31,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_bins: int = 255,
    ) -> None:
        self.params: dict[str, Any] = {
            "learning_rate": learning_rate,
            "max_iter": max_iter,
            "max_leaf_nodes": max_leaf_nodes,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "l2_regularization": l2_regularization,
            "max_bins": max_bins,
        }
        HistGradientBoostingClassifier(early_stopping=False, **self.params)._validate_params()

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> "FittedGradientBoosting":
        if meta.class_weight == "balanced_subsample":
            raise CapabilityError(
                f"gradient_boosting takes class_weight balanced or a mapping; balanced_subsample reweights a random "
                f"forest's bootstrap samples and has no meaning here (fold {meta.fold_id}); use balanced"
            )
        model = HistGradientBoostingClassifier(
            early_stopping=False, random_state=int(seed), class_weight=meta.class_weight, **self.params
        )
        with openmp_threads(meta.n_jobs):
            model.fit(x, y)
        return FittedGradientBoosting(model=model, n_jobs=meta.n_jobs)


def openmp_threads(n_jobs: int) -> AbstractContextManager[Any]:
    """At most n_jobs OpenMP threads inside, restored after; -1 (or any value below 1) leaves them as they are."""
    return threadpool_limits(limits=int(n_jobs), user_api="openmp") if int(n_jobs) > 0 else nullcontext()


class FittedGradientBoosting:
    """A fitted boosting model and the parameters that actually produced it."""

    def __init__(self, model: HistGradientBoostingClassifier, n_jobs: int = -1) -> None:
        self.model = model
        self.n_jobs = n_jobs

    @property
    def classes(self) -> np.ndarray:
        return self.model.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        with openmp_threads(self.n_jobs):
            return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        with openmp_threads(self.n_jobs):
            return self.model.predict_proba(x)

    def effective_params(self) -> dict[str, Any]:
        params = {k: v for k, v in self.model.get_params().items() if k not in ("verbose",)}
        params.update(
            {
                "id": GradientBoostingEstimator.id,
                "n_features_in": int(getattr(self.model, "n_features_in_", 0)),
                "classes": [int(c) for c in self.model.classes_],
                "sklearn_estimator": type(self.model).__name__,
                "n_iter": int(self.model.n_iter_),
            }
        )
        return params
