"""Random forest.

The source pipeline documents one recipe and then hand-writes it in twenty-five
places, with tree counts of 200, 300, 120 and 100 in circulation. Here every
parameter sklearn's forest accepts is declared, with sklearn's own default
read from the installed version, so the resolved spec shows all of them and an
sklearn upgrade that changes a default moves the fingerprint instead of moving
the number silently. The one deliberate departure from sklearn's defaults is
the tree count, 200, which is the recipe the source pipeline documents.

random_state, n_jobs and class_weight are not model parameters: the seed comes
from the seed list, n_jobs from the execution section, and class weight from
the task, because how much each class counts while fitting is part of the
question being asked. Every value is checked by sklearn's own parameter
validation when the spec is resolved, together with the combinations sklearn
only checks when fitting (max_samples and oob_score need bootstrap). What
depends on the data (max_features against the design width, monotonic
constraints against the columns and the classes) is checked when the run is
planned. effective_params reads the fitted model back, including the feature
count max_features resolved to, so the record shows what actually ran.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from eegbench.capabilities import Capabilities
from eegbench.record import FoldMeta
from eegbench.registry import register
from eegbench.values import NoneType

_NOT_MODEL_PARAMETERS = ("random_state", "n_jobs", "class_weight", "verbose", "warm_start")

FOREST_DEFAULTS: dict[str, Any] = {
    name: value
    for name, value in sorted(RandomForestClassifier().get_params().items())
    if name not in _NOT_MODEL_PARAMETERS
}
FOREST_DEFAULTS["n_estimators"] = 200

FOREST_TYPES = {
    "max_features": (str, int, float, NoneType),
    "max_depth": (int, NoneType),
    "max_samples": (int, float, NoneType),
    "max_leaf_nodes": (int, NoneType),
    "monotonic_cst": (list, NoneType),
    "min_samples_split": (int, float),
    "min_samples_leaf": (int, float),
}


RANDOM_FOREST_DOCS: dict[str, str] = {
    "bootstrap": (
        "When true, each tree is fitted on a bootstrap sample of the fold's training rows; "
        "when false every tree sees all training rows. If the task sets class_weight to "
        "balanced or a mapping, rows are drawn in proportion to their class weight. "
        "max_samples and oob_score need true, and the spec is rejected otherwise."
    ),
    "ccp_alpha": (
        "Strength of minimal cost-complexity pruning applied to each tree; 0.0 performs no "
        "pruning and larger values prune more. Must be at least 0.0."
    ),
    "criterion": (
        "Impurity measure each tree uses to choose its splits. gini uses Gini impurity; "
        "entropy and log_loss both use Shannon information gain."
    ),
    "max_depth": (
        "Maximum depth of each tree. null grows nodes until leaves are pure or hold fewer than "
        "min_samples_split training rows. An integer must be at least 1."
    ),
    "max_features": (
        "Columns each split considers: floor of sqrt or log2 of the column count, an integer "
        "count, a fraction in (0, 1] of the columns (at least 1), or null for all columns. An "
        "integer above the width is reported at planning when the width is known. The resolved "
        "count is recorded as max_features_fitted."
    ),
    "max_leaf_nodes": (
        "Caps the number of leaves per tree, grown best-first by relative impurity reduction. "
        "null leaves the leaf count unlimited. An integer must be at least 2."
    ),
    "max_samples": (
        "Size of each tree's bootstrap sample: an integer row count, a float multiple of the "
        "training row count (of the summed class weights when the task gives class_weight as a "
        "mapping), or null for as many rows as the training set has. Requires bootstrap true."
    ),
    "min_impurity_decrease": (
        "A node is split only if the split lowers the weighted impurity by at least this "
        "amount. 0.0 places no such limit; the value must be at least 0.0."
    ),
    "min_samples_leaf": (
        "Minimum training rows each leaf must keep; a split is considered only if both "
        "branches keep at least this many. An integer must be at least 1; a float in (0, 1) is "
        "a fraction of the rows, rounded up."
    ),
    "min_samples_split": (
        "Minimum training rows a node needs before it can be split. An integer must be at "
        "least 2; a float in (0, 1] is a fraction of the rows, rounded up and at least 2. The "
        "effective value is never below twice min_samples_leaf."
    ),
    "min_weight_fraction_leaf": (
        "Minimum fraction of a tree's total sample weight that each leaf must hold, from 0.0 "
        "to 0.5; 0.0 applies no limit. With bootstrap true a row's weight is its draw count "
        "(times balanced_subsample weights); otherwise it is its task class weight, or 1."
    ),
    "monotonic_cst": (
        "One constraint per column the forest receives: 1 increasing, 0 none, -1 decreasing, "
        "holding over the positive-class probability. null applies no constraints. Only "
        "two-class tasks are supported, and the list length must match a column count known "
        "when the run is planned."
    ),
    "n_estimators": (
        "Number of trees in the forest. The default is 200 rather than sklearn's 100, matching "
        "the tree count the source pipeline documents. Must be at least 1."
    ),
    "oob_score": (
        "When true, sklearn also computes the accuracy of the forest on the training rows each "
        "bootstrap sample leaves out. Requires bootstrap true. The resulting estimate is not "
        "recorded in effective_params."
    ),
}

RANDOM_FOREST_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "criterion": {
        "gini": "Splits are chosen by Gini impurity.",
        "entropy": "Splits are chosen by Shannon information gain.",
        "log_loss": "Splits are chosen by Shannon information gain, the same criterion as entropy.",
    },
}


@register(
    "estimator",
    "random_forest",
    defaults=FOREST_DEFAULTS,
    types={k: v for k, v in FOREST_TYPES.items() if k in FOREST_DEFAULTS},
    choices={"criterion": ("gini", "entropy", "log_loss")},
    docs=RANDOM_FOREST_DOCS,
    choice_docs=RANDOM_FOREST_CHOICE_DOCS,
)
class RandomForestEstimator:
    """sklearn's random forest, with the seed supplied per run rather than pinned."""

    id = "random_forest"
    family = "predictor"
    provides_scores = True
    is_stochastic = True
    needs_inner_split = False
    input_kind = "design"
    class_weight_support = "any"

    def __init__(self, **params: Any) -> None:
        unknown = sorted(set(params) - set(FOREST_DEFAULTS))
        if unknown:
            raise TypeError(f"random_forest does not accept {', '.join(unknown)}")
        self.params: dict[str, Any] = {**FOREST_DEFAULTS, **params}
        max_features = self.params["max_features"]
        if isinstance(max_features, str) and max_features not in ("sqrt", "log2"):
            raise ValueError(f"max_features must be 'sqrt', 'log2', a count or a fraction, got {max_features!r}")
        if int(self.params["n_estimators"]) < 1:
            raise ValueError("n_estimators must be at least 1")
        RandomForestClassifier(**self.params)._validate_params()
        for value in self.params["monotonic_cst"] or ():
            if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 0, 1):
                raise ValueError(f"monotonic_cst entries must be -1, 0 or 1, got {value!r}")
        if not self.params["bootstrap"]:
            if self.params["max_samples"] is not None:
                raise ValueError("max_samples sets the size of each tree's bootstrap sample, so it needs bootstrap: true")
            if self.params["oob_score"]:
                raise ValueError("oob_score is measured on the rows a bootstrap sample leaves out, so it needs bootstrap: true")

    def problems(self, capabilities: Capabilities, width: int | None, n_classes: int | None) -> list[str]:
        """What depends on the design matrix and the label space, checked before loading."""
        problems = []
        max_features = self.params["max_features"]
        if isinstance(max_features, int) and not isinstance(max_features, bool) and width is not None and max_features > width:
            problems.append(f"random_forest max_features={max_features} exceeds the {width} columns the forest receives")
        constraints = self.params["monotonic_cst"]
        if constraints is not None:
            if n_classes is not None and n_classes > 2:
                problems.append("random_forest monotonic_cst is only supported for two classes")
            if width is None:
                problems.append(
                    "random_forest monotonic_cst lists one constraint per column the forest sees, and that width "
                    "is not known before loading (a preprocessing step changes it, or the assembly cannot say)"
                )
            if width is not None and len(constraints) != width:
                problems.append(f"random_forest monotonic_cst lists {len(constraints)} constraint(s) for {width} columns")
        return problems

    def fit(
        self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int
    ) -> "FittedRandomForest":
        model = RandomForestClassifier(
            random_state=int(seed),
            n_jobs=meta.n_jobs,
            class_weight=meta.class_weight,
            **self.params,
        )
        model.fit(x, y)
        return FittedRandomForest(model=model)


class FittedRandomForest:
    """A fitted forest and the parameters that actually produced it."""

    def __init__(self, model: RandomForestClassifier) -> None:
        self.model = model

    @property
    def classes(self) -> np.ndarray:
        return self.model.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        return self.model.predict_proba(x)

    def effective_params(self) -> dict[str, Any]:
        params = {k: v for k, v in self.model.get_params().items() if k not in ("verbose",)}
        n_features = int(getattr(self.model, "n_features_in_", 0))
        params.update(
            {
                "id": RandomForestEstimator.id,
                "n_features_in": n_features,
                "classes": [int(c) for c in self.model.classes_],
                "sklearn_estimator": type(self.model).__name__,
            }
        )
        trees = getattr(self.model, "estimators_", None)
        if trees:
            params["max_features_fitted"] = int(min(trees[0].max_features_, n_features))
        return params
