"""Dataset adapters: raw recordings to the unified epoch representation."""
from eegbench.datasets import seed, synthetic
from eegbench.datasets.base import DatasetAdapter

__all__ = ["DatasetAdapter", "seed", "synthetic"]
