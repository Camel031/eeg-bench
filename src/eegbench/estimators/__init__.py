"""Estimators: the predictor family, the scorer family, and fold-scoped steps."""
from eegbench.estimators import cosine, fold_steps, random_forest
from eegbench.estimators.base import Estimator, Fitted, FittedScorer, Scorer

__all__ = ["Estimator", "Fitted", "FittedScorer", "Scorer", "cosine", "fold_steps", "random_forest"]
