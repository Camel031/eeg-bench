"""Support vector classifier.

sklearn's SVC with kernel, C, gamma, degree and probability declared, and
every other sklearn parameter left at its default. Class weight comes from the
task and scales C per class; balanced_subsample is a random forest weighting,
so the estimator declares class_weight_support no_subsample and it is refused
before loading, and again when the fold is fitted.

Without probability the fit draws no random numbers, so the estimator is
deterministic, does not declare provides_scores, and its decision scores are
sklearn's decision_function: the one-versus-rest columns for three or more
classes, and for two classes the single signed distance d written as the two
columns (-d, d), so that each column still belongs to one class and the larger
one is the predicted class. With probability true, sklearn calibrates Platt
probabilities by an internal five-fold cross-validation that shuffles with the
model seed, so the estimator is stochastic and its scores are predict_proba.
predict still follows the decision function, so a predicted label can differ
from the class with the highest probability (sklearn documents this).

scikit-learn 1.9 deprecates SVC's probability parameter and says 1.11 will
remove it. With probability false the parameter is not passed to sklearn at
all, so no deprecation warning is raised; with probability true sklearn's
FutureWarning is raised at every fit and is left visible.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.svm import SVC

from eegbench.errors import CapabilityError
from eegbench.record import FoldMeta
from eegbench.registry import register

SVM_KERNELS = ("rbf", "linear", "poly", "sigmoid")
SVM_GAMMA_WORDS = ("scale", "auto")

SVM_DOCS: dict[str, str] = {
    "kernel": "Kernel the support vector classifier uses to compare two rows.",
    "C": (
        "Penalty on margin violations; smaller values allow more violations and regularize more. "
        "The task's class weight multiplies it per class. Must be greater than 0."
    ),
    "gamma": (
        "Kernel coefficient for rbf, poly and sigmoid: scale uses 1/(columns * variance of all "
        "training values), auto uses 1/columns, or a number greater than 0. The linear kernel "
        "ignores it."
    ),
    "degree": "Degree of the polynomial kernel. Only kernel poly uses it. Must be at least 0.",
    "probability": (
        "When true, sklearn fits Platt probabilities by internal cross-validation seeded with the "
        "model seed: the estimator becomes stochastic and provides class probabilities. When "
        "false it is deterministic and its scores are decision function values."
    ),
}

SVM_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "kernel": {
        "rbf": "Gaussian kernel exp(-gamma * squared distance).",
        "linear": "Plain dot product between the rows.",
        "poly": "Polynomial kernel: gamma * dot product raised to degree (sklearn's coef0 stays 0).",
        "sigmoid": "Hyperbolic tangent of gamma * dot product (sklearn's coef0 stays 0).",
    },
}


@register(
    "estimator",
    "svm",
    defaults={"kernel": "rbf", "C": 1.0, "gamma": "scale", "degree": 3, "probability": False},
    types={"gamma": (str, float)},
    choices={"kernel": SVM_KERNELS},
    docs=SVM_DOCS,
    choice_docs=SVM_CHOICE_DOCS,
)
class SvmEstimator:
    """sklearn's support vector classifier; seeded and probabilistic only with probability true."""

    id = "svm"
    family = "predictor"
    needs_inner_split = False
    input_kind = "design"
    class_weight_support = "no_subsample"

    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: str | float = "scale",
        degree: int = 3,
        probability: bool = False,
    ) -> None:
        if kernel not in SVM_KERNELS:
            raise ValueError(f"unknown svm kernel '{kernel}'; supported kernels are: {', '.join(SVM_KERNELS)}")
        if isinstance(gamma, str):
            if gamma not in SVM_GAMMA_WORDS:
                raise ValueError(f"svm gamma must be 'scale', 'auto' or a number greater than 0, got {gamma!r}")
        elif isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not gamma > 0:
            raise ValueError(f"svm gamma must be 'scale', 'auto' or a number greater than 0, got {gamma!r}")
        if not isinstance(probability, bool):
            raise TypeError(f"svm probability must be true or false, got {probability!r}")
        self.params: dict[str, Any] = {"kernel": kernel, "C": C, "gamma": gamma, "degree": degree}
        self.probability = probability
        SVC(**self.params)._validate_params()

    @property
    def is_stochastic(self) -> bool:
        return self.probability

    @property
    def provides_scores(self) -> bool:
        return self.probability

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> "FittedSvm":
        if meta.class_weight == "balanced_subsample":
            raise CapabilityError(
                f"svm takes class_weight balanced or a mapping; balanced_subsample reweights a random forest's "
                f"bootstrap samples and has no meaning here (fold {meta.fold_id}); use balanced"
            )
        if self.probability:
            model = SVC(class_weight=meta.class_weight, probability=True, random_state=int(seed), **self.params)
        else:
            model = SVC(class_weight=meta.class_weight, **self.params)
        model.fit(x, y)
        return FittedSvm(model=model, probability=self.probability)


class FittedSvm:
    """A fitted support vector classifier and the parameters that actually produced it."""

    def __init__(self, model: SVC, probability: bool) -> None:
        self.model = model
        self.probability = probability

    @property
    def classes(self) -> np.ndarray:
        return self.model.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        if self.probability:
            return self.model.predict_proba(x)
        decision = self.model.decision_function(x)
        if decision.ndim == 1:
            return np.column_stack([-decision, decision])
        return decision

    def effective_params(self) -> dict[str, Any]:
        params = {k: v for k, v in self.model.get_params().items() if k not in ("verbose",)}
        params.update(
            {
                "id": SvmEstimator.id,
                "probability": self.probability,
                "n_features_in": int(getattr(self.model, "n_features_in_", 0)),
                "classes": [int(c) for c in self.model.classes_],
                "sklearn_estimator": type(self.model).__name__,
            }
        )
        return params
