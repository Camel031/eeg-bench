"""Ridge regression, of the regressor family.

sklearn's Ridge on the flat design matrix. A regressor predicts a continuous
target, so it declares family regressor: the regression task accepts it and
nothing else does (classification refuses anything but a predictor). alpha
and fit_intercept are declared, alpha's default read from the installed
sklearn so an upgrade that changes it moves the fingerprint. The solver is
sklearn's auto, which on a dense design is a closed form that draws no random
numbers, so the estimator is deterministic and one model seed is run. The
columns are not scaled here; put a scaling fold step before it when their
units differ. effective_params records the parameters sklearn ran with and
the solver it chose.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from eegbench.record import FoldMeta
from eegbench.registry import register

RIDGE_DEFAULTS: dict[str, Any] = {
    "alpha": float(Ridge().get_params()["alpha"]),
    "fit_intercept": bool(Ridge().get_params()["fit_intercept"]),
}

RIDGE_DOCS: dict[str, str] = {
    "alpha": (
        "Strength of the L2 penalty on the coefficients; larger values shrink them more and 0 is ordinary least "
        "squares. The intercept is not penalized. Must be at least 0; the default is sklearn's."
    ),
    "fit_intercept": (
        "When true an intercept is fitted, so the targets need not be centered; when false the prediction for an "
        "all-zero row is 0."
    ),
}


@register(
    "estimator",
    "ridge",
    defaults=RIDGE_DEFAULTS,
    types={"alpha": (float,), "fit_intercept": (bool,)},
    docs=RIDGE_DOCS,
)
class RidgeEstimator:
    """sklearn's ridge regression for a continuous target, deterministic."""

    id = "ridge"
    family = "regressor"
    provides_scores = False
    is_stochastic = False
    needs_inner_split = False
    input_kind = "design"

    def __init__(self, alpha: float = RIDGE_DEFAULTS["alpha"], fit_intercept: bool = True) -> None:
        self.params: dict[str, Any] = {"alpha": float(alpha), "fit_intercept": bool(fit_intercept)}
        Ridge(**self.params)._validate_params()

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> "FittedRidge":
        model = Ridge(**self.params)
        model.fit(x, np.asarray(y, dtype=np.float64))
        return FittedRidge(model=model)


class FittedRidge:
    """A fitted ridge regression and the parameters that produced it."""

    classes = None

    def __init__(self, model: Ridge) -> None:
        self.model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        return None

    def effective_params(self) -> dict[str, Any]:
        params = dict(self.model.get_params())
        params.update(
            {
                "id": RidgeEstimator.id,
                "n_features_in": int(getattr(self.model, "n_features_in_", 0)),
                "sklearn_estimator": type(self.model).__name__,
                "solver_fitted": str(getattr(self.model, "solver_", params.get("solver"))),
            }
        )
        return params
