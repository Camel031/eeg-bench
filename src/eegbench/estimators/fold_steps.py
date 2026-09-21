"""Fold-scoped preprocessing: the only home for steps that are not fold safe.

A scaler or a PCA estimated on all subjects and applied before splitting leaks
the test fold into training. Declared here instead, it is fitted on each fold's
training rows and applied to that fold's test rows, and the spec layer refuses
the same step anywhere in the representation layer.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.values import NoneType


def _flat(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(
            f"preprocessing steps take a flat design matrix, got shape {x.shape}; use an estimator "
            "with input_kind design"
        )
    return x


class _FittedSklearn:
    def __init__(self, name: str, model: Any) -> None:
        self.name = name
        self.model = model

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.model.transform(_flat(x))

    def effective_params(self) -> dict[str, Any]:
        params = {"id": self.name, **self.model.get_params()}
        if hasattr(self.model, "n_components_"):
            params["n_components_fitted"] = int(self.model.n_components_)
        return params


STANDARD_SCALER_DOCS: dict[str, str] = {
    "with_mean": (
        "When true, each column is centred on its mean over the fold's training rows before "
        "scaling, and the same offset is applied to the test rows."
    ),
    "with_std": (
        "When true, each column is divided by its standard deviation over the fold's training "
        "rows, giving unit variance, and the same scale is applied to the test rows. A "
        "zero-variance column is left unscaled."
    ),
}


@register(
    "fold_step",
    "standard_scaler",
    defaults={"with_mean": True, "with_std": True},
    causal=True,
    fold_safe=False,
    docs=STANDARD_SCALER_DOCS,
)
class StandardScalerStep:
    """Standardise each column with the fold's training mean and deviation."""

    id = "standard_scaler"

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)

    def output_width(self, width: int | None) -> int | None:
        return width

    def fit(self, x: np.ndarray) -> _FittedSklearn:
        return _FittedSklearn(self.id, StandardScaler(with_mean=self.with_mean, with_std=self.with_std).fit(_flat(x)))


PCA_DOCS: dict[str, str] = {
    "n_components": (
        "Components kept by the PCA fitted on each fold's training rows: an integer count of "
        "at least 1, a fraction in (0, 1) keeping the fewest components whose explained "
        "variance exceeds that share, or null to keep min(rows, columns). An integer above the "
        "fold's rows or columns is an error."
    ),
    "whiten": (
        "When true, each output component is rescaled to unit variance, which removes the "
        "relative variance scales of the components. The scaling is estimated on the fold's "
        "training rows."
    ),
}


@register(
    "fold_step",
    "pca",
    defaults={"n_components": 0.99, "whiten": False},
    types={"n_components": (int, float, NoneType)},
    causal=True,
    fold_safe=False,
    docs=PCA_DOCS,
)
class PcaStep:
    """Principal components estimated on the fold's training rows (full SVD, deterministic)."""

    id = "pca"

    def __init__(self, n_components: int | float | None = 0.99, whiten: bool = False) -> None:
        if isinstance(n_components, int) and n_components < 1:
            raise ValueError("an integer n_components must be at least 1")
        PCA(n_components=n_components, whiten=bool(whiten), svd_solver="full")._validate_params()
        self.n_components = n_components
        self.whiten = bool(whiten)

    def problems(self, width: int | None, min_rows: int | None = None) -> list[str]:
        """An integer n_components against the planned design width and the smallest fold's training rows."""
        if not isinstance(self.n_components, int):
            return []
        problems = []
        if width is not None and self.n_components > width:
            problems.append(f"pca n_components={self.n_components} exceeds the {width} columns it receives")
        if min_rows is not None and self.n_components > min_rows:
            problems.append(
                f"pca n_components={self.n_components} exceeds the {min_rows} training rows the smallest fold "
                "is guaranteed to have"
            )
        return problems

    def output_width(self, width: int | None) -> int | None:
        """An integer n_components fixes the width; a fraction or None leaves it to the data."""
        return self.n_components if isinstance(self.n_components, int) else None

    def fit(self, x: np.ndarray) -> _FittedSklearn:
        flat = _flat(x)
        if isinstance(self.n_components, int) and self.n_components > min(flat.shape):
            raise CapabilityError(
                f"pca n_components={self.n_components} exceeds what the fold's training data allows "
                f"({flat.shape[0]} rows, {flat.shape[1]} columns)"
            )
        model = PCA(n_components=self.n_components, whiten=self.whiten, svd_solver="full")
        return _FittedSklearn(self.id, model.fit(flat))
