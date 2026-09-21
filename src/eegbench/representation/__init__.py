"""The representation cells between raw recordings and a design matrix."""
from eegbench.representation import assembly, baseline, contrasts, features, montage, smoother
from eegbench.representation.base import Assembler, FeatureExtractor, FeatureTransform

__all__ = [
    "Assembler",
    "FeatureExtractor",
    "FeatureTransform",
    "assembly",
    "baseline",
    "contrasts",
    "features",
    "montage",
    "smoother",
]
