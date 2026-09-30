"""L2-regularised logistic regression.

sklearn's LogisticRegression with the lbfgs solver and the L2 penalty, which
is sklearn's default penalty in every supported version; C, max_iter and tol
are declared and nothing else is. lbfgs draws no random numbers, so the
estimator is deterministic. Class weight comes from the task, as for the
random forest, and is handed to sklearn as it is; balanced_subsample is a
random forest weighting, so the estimator declares class_weight_support
no_subsample and it is refused before loading, and again when the fold is
fitted.

A fit that stops before converging is not a refusal, but it must not pass
unnoticed either: every warning raised while fitting is re-issued after the
fit, and the fold's effective_params record the iteration count, whether the
solver converged, and the text of any convergence warning. A re-issued warning
keeps the module that raised it (sklearn.linear_model._logistic for lbfgs), so
the caller's warning filters scoped by module still apply to it: an ignore
filter for module sklearn silences it, and an error filter raises it.
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import register

LOGISTIC_DOCS: dict[str, str] = {
    "C": (
        "Inverse strength of the L2 penalty on the coefficients; smaller values regularise more. "
        "The intercept is not penalised. Must be greater than 0."
    ),
    "max_iter": (
        "Maximum number of lbfgs iterations. A fit that reaches it without converging still "
        "counts; the warning is re-issued and the fold's effective_params record converged "
        "false. Must be at least 0."
    ),
    "tol": (
        "Stopping tolerance of the lbfgs solver on the size of the projected gradient. Must be "
        "at least 0."
    ),
}


@register(
    "estimator",
    "logistic",
    defaults={"C": 1.0, "max_iter": 1000, "tol": 1e-4},
    docs=LOGISTIC_DOCS,
)
class LogisticEstimator:
    """sklearn's logistic regression with lbfgs and an L2 penalty, deterministic."""

    id = "logistic"
    family = "predictor"
    provides_scores = True
    is_stochastic = False
    needs_inner_split = False
    input_kind = "design"
    class_weight_support = "no_subsample"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, tol: float = 1e-4) -> None:
        self.params: dict[str, Any] = {"C": C, "max_iter": max_iter, "tol": tol}
        LogisticRegression(solver="lbfgs", **self.params)._validate_params()

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> "FittedLogistic":
        if meta.class_weight == "balanced_subsample":
            raise CapabilityError(
                f"logistic takes class_weight balanced or a mapping; balanced_subsample reweights a random forest's "
                f"bootstrap samples and has no meaning here (fold {meta.fold_id}); use balanced"
            )
        model = LogisticRegression(solver="lbfgs", class_weight=meta.class_weight, **self.params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y)
        for warning in caught:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno,
                module=module_of_file(warning.filename),
            )
        convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        return FittedLogistic(model=model, convergence_warnings=convergence)


def module_of_file(filename: str) -> str | None:
    """The name of the imported module whose source is filename, as warnings.warn names it; None if none is.

    warnings.warn_explicit without a module takes the file path for one, which
    no filter scoped by module (module='sklearn') matches.
    """
    target = os.path.normcase(os.path.abspath(filename))
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if isinstance(path, str) and path and os.path.normcase(os.path.abspath(path)) == target:
            return str(getattr(module, "__name__", name))
    return None


class FittedLogistic:
    """A fitted logistic regression, how its solver ended, and the parameters that produced it."""

    def __init__(self, model: LogisticRegression, convergence_warnings: list[str]) -> None:
        self.model = model
        self.convergence_warnings = convergence_warnings

    @property
    def classes(self) -> np.ndarray:
        return self.model.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        return self.model.predict_proba(x)

    def effective_params(self) -> dict[str, Any]:
        params = {k: v for k, v in self.model.get_params().items() if k not in ("verbose", "penalty")}
        params.update(
            {
                "id": LogisticEstimator.id,
                "penalty": "l2",
                "n_features_in": int(getattr(self.model, "n_features_in_", 0)),
                "classes": [int(c) for c in self.model.classes_],
                "sklearn_estimator": type(self.model).__name__,
                "n_iter": int(np.max(self.model.n_iter_)),
                "converged": not self.convergence_warnings,
                "convergence_warnings": list(self.convergence_warnings),
            }
        )
        return params
