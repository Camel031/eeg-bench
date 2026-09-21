"""eegbench: a swappable EEG experiment pipeline.

The point of this package is not that every layer is replaceable; it is that a
comparison between two runs is only offered when the system can prove the two
runs answer the same question. See docs/design_deviations.md for where this
implementation departs from the design document it was built from, and why.
"""
from eegbench import controls, datasets, estimators, protocols, representation, tasks
from eegbench.registry import REGISTRY

__version__ = "0.1.0"

__all__ = [
    "REGISTRY",
    "controls",
    "datasets",
    "estimators",
    "protocols",
    "representation",
    "tasks",
]
