"""Dataset adapters: raw recordings to the unified epoch representation."""
from eegbench.datasets import seed, synthetic
from eegbench.datasets import dortmund  # noqa: F401
from eegbench.datasets import ds004902  # noqa: F401
from eegbench.datasets import m3cv  # noqa: F401
from eegbench.datasets import sadt  # noqa: F401
from eegbench.datasets.base import DatasetAdapter

__all__ = ["DatasetAdapter", "seed", "synthetic"]
