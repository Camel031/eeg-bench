"""Estimators: the predictor family, the regressor family, the scorer family, and fold-scoped steps."""
from eegbench.estimators import cosine, fold_steps, gradient_boosting, lda, logistic, mahalanobis, random_forest, svm
from eegbench.estimators import random_forest_regressor, ridge
from eegbench.estimators import dgcnn, eegnet  # torch estimators; torch itself is imported only when one is built
from eegbench.estimators.base import Estimator, Fitted, FittedScorer, Scorer

__all__ = [
    "Estimator", "Fitted", "FittedScorer", "Scorer", "cosine", "dgcnn", "eegnet", "fold_steps", "gradient_boosting",
    "lda", "logistic", "mahalanobis", "random_forest", "random_forest_regressor", "ridge", "svm",
]
