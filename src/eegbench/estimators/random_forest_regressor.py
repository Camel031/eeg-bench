"""Random forest regression, of the regressor family.

The regression counterpart of random_forest, written the same way: every
parameter sklearn's RandomForestRegressor accepts is declared, with sklearn's
own default read from the installed version, so the resolved spec shows all
of them and an sklearn upgrade that changes a default moves the fingerprint
instead of the number. The one departure is the tree count, 200, as for the
classifier. It is a separate id with family regressor rather than a mode of
random_forest, so the classifier's resolved spec, which the golden record
pins, does not change, and the regression task is the only one that accepts
it.

random_state and n_jobs are not model parameters: the seed comes from the
seed list (the forest is stochastic, so every model seed is run) and n_jobs
from the execution section. There is no class weight. sklearn validates every
value when the spec is resolved, together with the combinations it only
checks when fitting (max_samples and oob_score need bootstrap); max_features
and monotonic_cst against the design width are checked when the run is
planned. effective_params reads the fitted model back, including the feature
count max_features resolved to.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from eegbench.capabilities import Capabilities
from eegbench.estimators.random_forest import FOREST_TYPES, RANDOM_FOREST_DOCS
from eegbench.record import FoldMeta
from eegbench.registry import register

_NOT_MODEL_PARAMETERS = ("random_state", "n_jobs", "verbose", "warm_start")
CRITERIA = ("squared_error", "absolute_error", "friedman_mse", "poisson")

REGRESSOR_DEFAULTS: dict[str, Any] = {
    name: value
    for name, value in sorted(RandomForestRegressor().get_params().items())
    if name not in _NOT_MODEL_PARAMETERS
}
REGRESSOR_DEFAULTS["n_estimators"] = 200

_SHARED_DOCS = ("ccp_alpha", "max_depth", "max_leaf_nodes", "min_impurity_decrease", "min_samples_leaf",
                "min_samples_split", "n_estimators")

RANDOM_FOREST_REGRESSOR_DOCS: dict[str, str] = {
    **{name: RANDOM_FOREST_DOCS[name] for name in _SHARED_DOCS},
    "bootstrap": (
        "When true, each tree is fitted on a bootstrap sample of the fold's training rows; when false every tree "
        "sees all training rows. max_samples and oob_score need true, and the spec is rejected otherwise."
    ),
    "criterion": (
        "Error each tree's splits reduce. poisson needs non-negative targets with a positive sum; absolute_error "
        "is much slower to fit than the others."
    ),
    "max_features": (
        "Columns each split considers: floor of sqrt or log2 of the column count, an integer count, a fraction "
        "in (0, 1] of the columns (at least 1), or null for all columns; sklearn's regression default is 1.0, all "
        "columns. An integer above the width is reported at planning when the width is known."
    ),
    "max_samples": (
        "Size of each tree's bootstrap sample: an integer row count, a float fraction of the training row count, "
        "or null for as many rows as the training set has. Requires bootstrap true."
    ),
    "min_weight_fraction_leaf": (
        "Minimum fraction of a tree's total sample weight that each leaf must hold, from 0.0 to 0.5; 0.0 applies "
        "no limit. With bootstrap true a row's weight is its draw count, otherwise 1."
    ),
    "monotonic_cst": (
        "One constraint per column the forest receives: 1 increasing, 0 none, -1 decreasing, holding over the "
        "predicted target. null applies no constraints. The list length must match a column count known when "
        "the run is planned."
    ),
    "oob_score": (
        "When true, sklearn also computes the R squared of the forest on the training rows each bootstrap sample "
        "leaves out. Requires bootstrap true. The resulting estimate is not recorded in effective_params."
    ),
}

RANDOM_FOREST_REGRESSOR_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "criterion": {
        "squared_error": "Splits minimize the squared error, the variance of the targets in each branch.",
        "absolute_error": "Splits minimize the absolute error around each branch's median target.",
        "friedman_mse": "Splits minimize the squared error with Friedman's improvement score.",
        "poisson": "Splits minimize the Poisson deviance; the targets must be non-negative with a positive sum.",
    },
}


@register(
    "estimator",
    "random_forest_regressor",
    defaults=REGRESSOR_DEFAULTS,
    types={k: v for k, v in FOREST_TYPES.items() if k in REGRESSOR_DEFAULTS},
    choices={"criterion": CRITERIA},
    docs=RANDOM_FOREST_REGRESSOR_DOCS,
    choice_docs=RANDOM_FOREST_REGRESSOR_CHOICE_DOCS,
)
class RandomForestRegressorEstimator:
    """sklearn's random forest regression for a continuous target, with the seed supplied per run."""

    id = "random_forest_regressor"
    family = "regressor"
    provides_scores = False
    is_stochastic = True
    needs_inner_split = False
    input_kind = "design"

    def __init__(self, **params: Any) -> None:
        unknown = sorted(set(params) - set(REGRESSOR_DEFAULTS))
        if unknown:
            raise TypeError(f"random_forest_regressor does not accept {', '.join(unknown)}")
        self.params: dict[str, Any] = {**REGRESSOR_DEFAULTS, **params}
        max_features = self.params["max_features"]
        if isinstance(max_features, str) and max_features not in ("sqrt", "log2"):
            raise ValueError(f"max_features must be 'sqrt', 'log2', a count or a fraction, got {max_features!r}")
        if int(self.params["n_estimators"]) < 1:
            raise ValueError("n_estimators must be at least 1")
        RandomForestRegressor(**self.params)._validate_params()
        for value in self.params["monotonic_cst"] or ():
            if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 0, 1):
                raise ValueError(f"monotonic_cst entries must be -1, 0 or 1, got {value!r}")
        if not self.params["bootstrap"]:
            if self.params["max_samples"] is not None:
                raise ValueError("max_samples sets the size of each tree's bootstrap sample, so it needs bootstrap: true")
            if self.params["oob_score"]:
                raise ValueError("oob_score is measured on the rows a bootstrap sample leaves out, so it needs bootstrap: true")

    def problems(self, capabilities: Capabilities, width: int | None, n_classes: int | None) -> list[str]:
        """What depends on the design width, checked before loading."""
        problems = []
        max_features = self.params["max_features"]
        if isinstance(max_features, int) and not isinstance(max_features, bool) and width is not None and max_features > width:
            problems.append(
                f"random_forest_regressor max_features={max_features} exceeds the {width} columns the forest receives"
            )
        constraints = self.params["monotonic_cst"]
        if constraints is not None:
            if width is None:
                problems.append(
                    "random_forest_regressor monotonic_cst lists one constraint per column the forest sees, and that "
                    "width is not known before loading (a preprocessing step changes it, or the assembly cannot say)"
                )
            elif len(constraints) != width:
                problems.append(
                    f"random_forest_regressor monotonic_cst lists {len(constraints)} constraint(s) for {width} columns"
                )
        return problems

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> "FittedRandomForestRegressor":
        model = RandomForestRegressor(random_state=int(seed), n_jobs=meta.n_jobs, **self.params)
        model.fit(x, np.asarray(y, dtype=np.float64))
        return FittedRandomForestRegressor(model=model)


class FittedRandomForestRegressor:
    """A fitted regression forest and the parameters that actually produced it."""

    classes = None

    def __init__(self, model: RandomForestRegressor) -> None:
        self.model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        return None

    def effective_params(self) -> dict[str, Any]:
        params = {k: v for k, v in self.model.get_params().items() if k not in ("verbose",)}
        n_features = int(getattr(self.model, "n_features_in_", 0))
        params.update(
            {
                "id": RandomForestRegressorEstimator.id,
                "n_features_in": n_features,
                "sklearn_estimator": type(self.model).__name__,
            }
        )
        trees = getattr(self.model, "estimators_", None)
        if trees:
            params["max_features_fitted"] = int(min(trees[0].max_features_, n_features))
        return params
