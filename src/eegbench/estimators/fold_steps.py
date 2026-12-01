"""Fold-scoped preprocessing: the only home for steps that are not fold safe.

A scaler or a PCA estimated on all subjects and applied before splitting leaks
the test fold into training. Declared here instead, it is fitted on each fold's
training rows and applied to that fold's test rows, and the spec layer refuses
the same step anywhere in the representation layer.

A step that needs the training rows' labels or groups (LEACE erases a concept
coded from them) declares fit_needs and is fitted as fit(x, inputs); see
eegbench.context.StepFitInputs.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.values import NoneType

if TYPE_CHECKING:
    from eegbench.context import StepFitInputs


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
        "When true, each column is centered on its mean over the fold's training rows before "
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
    """Standardize each column with the fold's training mean and deviation."""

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
    """Principal components estimated on the fold's training rows (full SVD, deterministic).

    sets_rank marks it as the step that decides the design's rank, the step
    the random_projection control arm replaces.
    """

    id = "pca"
    sets_rank = True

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


LEACE_CONCEPTS = ("label", "subject_id", "session_id", "recording")
"""What leace can erase, each coded from the fold's training rows."""

LEACE_DOCS: dict[str, str] = {
    "concept": (
        "What is erased, coded on each fold's training rows: one class per value present there. "
        "Required; the null default is refused."
    ),
    "whiten": (
        "When true, the projection is LEACE: oblique, through the symmetric square root of the "
        "training covariance. When false, it is the orthogonal projection off the class-mean "
        "differences (mean projection)."
    ),
    "shrinkage": (
        "Fraction in [0, 1] of the training covariance moved toward the isotropic matrix of equal "
        "trace before whitening; 0 keeps the sample covariance (n - 1). Needs whiten true."
    ),
    "svd_tol": (
        "Singular values of the whitened cross-covariance at or below this tolerance are dropped "
        "from the erased subspace. 0 is not safe: the direction that centering the one-hot concept "
        "makes numerically zero survives, and a random extra direction is erased."
    ),
    "svd_tol_relative": (
        "When true, svd_tol is in units of the largest singular value; when false it is absolute, "
        "which can drop the concept direction itself when the features are small."
    ),
    "constrain_cov_trace": (
        "When true, an erasure that would raise the covariance trace is blended with the orthogonal "
        "projection to keep it, as upstream concept-erasure does. The whitener and the trace use the "
        "same covariance here, so the trace cannot rise and this changes nothing beyond rounding. "
        "Needs whiten true."
    ),
}

LEACE_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "concept": {
        "label": "The record's label of each training row; a class absent from the fold's training rows adds nothing.",
        "subject_id": "The subject of each training row.",
        "session_id": "The session number of each training row, the same number pooled across subjects.",
        "recording": "The recording of each training row: its subject and session together.",
    },
}


def _concept_values(concept: str, inputs: StepFitInputs) -> np.ndarray:
    """The concept's value on each training row, one row of values per training row."""
    if concept == "label":
        if inputs.labels is None:
            raise CapabilityError("leace concept label needs the training labels, and the fold gave none")
        return np.asarray(inputs.labels).reshape(-1, 1)
    if inputs.groups is None:
        raise CapabilityError(f"leace concept {concept} needs the training groups, and the fold gave none")
    if concept == "recording":
        return np.stack([np.asarray(inputs.groups["subject_id"]), np.asarray(inputs.groups["session_id"])], axis=1)
    return np.asarray(inputs.groups[concept]).reshape(-1, 1)


def _concept_codes(concept: str, inputs: StepFitInputs, n_rows: int) -> np.ndarray:
    """Class of each training row, numbered 0..k-1 in the sorted order of the concept's values."""
    values = _concept_values(concept, inputs)
    if len(values) != n_rows:
        raise CapabilityError(f"leace received {len(values)} concept values for {n_rows} training rows")
    return np.unique(values, axis=0, return_inverse=True)[1].reshape(-1)


def _single_value(concept: str, where: str) -> str:
    return (
        f"leace concept {concept} takes a single value in the training rows of {where}, so there is nothing to "
        "erase; choose a concept that varies within every fold's training rows"
    )


class _FittedLeace:
    """The affine eraser r(x) = x - proj_left proj_right (x - bias), applied to rows."""

    def __init__(
        self, params: dict[str, Any], proj_left: np.ndarray, proj_right: np.ndarray, bias: np.ndarray,
        info: dict[str, Any],
    ) -> None:
        self.params = params
        self.proj_left = proj_left
        self.proj_right = proj_right
        self.bias = bias
        self.info = info

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = _flat(x)
        return x - ((x - self.bias) @ self.proj_right.T) @ self.proj_left.T

    def effective_params(self) -> dict[str, Any]:
        return {"id": LeaceStep.id, **self.params, **self.info}


@register(
    "fold_step",
    "leace",
    defaults={
        "concept": None,
        "whiten": True,
        "shrinkage": 0.0,
        "svd_tol": 1e-8,
        "svd_tol_relative": True,
        "constrain_cov_trace": False,
    },
    types={"concept": (str, NoneType)},
    choices={"concept": LEACE_CONCEPTS},
    causal=True,
    fold_safe=False,
    docs=LEACE_DOCS,
    choice_docs=LEACE_CHOICE_DOCS,
)
class LeaceStep:
    """Erase a concept linearly with LEACE (Belrose et al. 2023), fitted on each fold's training rows.

    The eraser is r(x) = x - W+ P W (x - mu), where mu is the training mean,
    W the pseudo-inverse of the symmetric square root of the training
    covariance (n - 1), and P the projection onto the left singular vectors of
    W times the cross-covariance with the centered one-hot concept. It
    reproduces fit_eraser of the earlier probe code's scripts/attr_erasers.py, whose
    choices follow the concept-erasure package: the eigenvalue mask pinv uses,
    a relative singular value tolerance, no shrinkage and no trace constraint.
    On the rows it was fitted on, every class mean of the output equals the
    grand mean.
    """

    id = "leace"

    def __init__(
        self,
        concept: str | None = None,
        whiten: bool = True,
        shrinkage: float = 0.0,
        svd_tol: float = 1e-8,
        svd_tol_relative: bool = True,
        constrain_cov_trace: bool = False,
    ) -> None:
        if concept is None:
            raise ValueError(f"leace needs concept: name what to erase, one of {', '.join(LEACE_CONCEPTS)}")
        if concept not in LEACE_CONCEPTS:
            raise ValueError(f"unknown concept {concept!r}; supported concepts are: {', '.join(LEACE_CONCEPTS)}")
        shrinkage, svd_tol = float(shrinkage), float(svd_tol)
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"shrinkage must be a fraction in [0, 1], got {shrinkage}")
        if not (math.isfinite(svd_tol) and svd_tol >= 0.0):
            raise ValueError(f"svd_tol must be a finite number of at least 0, got {svd_tol}")
        if not whiten and shrinkage > 0.0:
            raise ValueError("shrinkage acts on the whitening covariance, and whiten is false; set shrinkage 0")
        if not whiten and constrain_cov_trace:
            raise ValueError(
                "constrain_cov_trace blends the whitened LEACE projection, and whiten is false; set it false"
            )
        self.concept = concept
        self.whiten = bool(whiten)
        self.shrinkage = shrinkage
        self.svd_tol = svd_tol
        self.svd_tol_relative = bool(svd_tol_relative)
        self.constrain_cov_trace = bool(constrain_cov_trace)

    @property
    def fit_needs(self) -> tuple[str, ...]:
        """The label concept is coded from the training labels, the others from the training groups."""
        return ("labels",) if self.concept == "label" else ("groups",)

    def problems(self, width: int | None, min_rows: int | None = None) -> list[str]:
        """The n - 1 covariances need two training rows in the smallest fold."""
        if min_rows is not None and min_rows < 2:
            return [
                f"leace estimates covariances with n - 1 and needs at least 2 training rows, and the smallest "
                f"fold is guaranteed only {min_rows}"
            ]
        return []

    def fold_problems(self, inputs_by_fold: Mapping[str, StepFitInputs]) -> list[str]:
        """Folds whose training rows hold one value of the concept, from each fold's inputs before loading.

        Meant for the plan's skeleton folds (eegbench.context.planning_fold_problems).
        The labels are unknown there, so concept label is left to the fit; a
        fold without training rows is left to the empty-fold check.
        """
        if self.concept == "label":
            return []
        constant = [
            fold_id for fold_id, inputs in inputs_by_fold.items()
            if len(np.unique(_concept_values(self.concept, inputs), axis=0)) == 1
        ]
        if not constant:
            return []
        named = ", ".join(constant[:5]) + (f" and {len(constant) - 5} more" if len(constant) > 5 else "")
        return [_single_value(self.concept, f"{len(constant)} fold(s): {named}")]

    def output_width(self, width: int | None) -> int | None:
        return width

    def fit(self, x: np.ndarray, inputs: StepFitInputs) -> _FittedLeace:
        flat = _flat(x)
        n, p = flat.shape
        if n < 2:
            raise CapabilityError(
                f"leace estimates covariances with n - 1 and needs at least 2 training rows, got {n}"
            )
        codes = _concept_codes(self.concept, inputs, n)
        n_cls = int(codes.max()) + 1
        if n_cls < 2:
            raise CapabilityError(_single_value(self.concept, "the fold"))
        mean_x = flat.mean(0)
        xc = flat - mean_x
        z = np.zeros((n, n_cls))
        z[np.arange(n), codes] = 1.0
        zc = z - z.mean(0)
        sigma_xz = xc.T @ zc / (n - 1)
        eye = np.eye(p)
        info: dict[str, Any] = {"n_classes": n_cls}
        sigma_xx = eye
        if self.whiten:
            sigma_xx = xc.T @ xc / (n - 1)
            if self.shrinkage > 0.0:
                sigma_xx = (
                    (1.0 - self.shrinkage) * sigma_xx + self.shrinkage * (float(np.trace(sigma_xx)) / p) * eye
                )
            eigenvalues, vectors = np.linalg.eigh(sigma_xx)
            mask = eigenvalues > (eigenvalues[-1] * p * np.finfo(eigenvalues.dtype).eps)
            eigenvalues = np.clip(eigenvalues, 0.0, None)
            w = (vectors * np.where(mask, 1.0 / np.sqrt(np.where(mask, eigenvalues, 1.0)), 0.0)) @ vectors.T
            w_inv = (vectors * np.where(mask, np.sqrt(eigenvalues), 0.0)) @ vectors.T
            info["n_masked_eig"] = int((~mask).sum())
        else:
            w = w_inv = eye
        u, s, _ = np.linalg.svd(w @ sigma_xz, full_matrices=False)
        tol = self.svd_tol * (float(s.max()) if self.svd_tol_relative else 1.0)
        keep = s > tol
        info["rank_kept"] = int(keep.sum())
        u = u * keep
        proj_left = w_inv @ u
        proj_right = u.T @ w
        if self.constrain_cov_trace:
            proj_left, proj_right, info["trace_blend_alpha"] = _trace_blend(sigma_xx, proj_left, proj_right, u)
        params = {
            "concept": self.concept, "whiten": self.whiten, "shrinkage": self.shrinkage, "svd_tol": self.svd_tol,
            "svd_tol_relative": self.svd_tol_relative, "constrain_cov_trace": self.constrain_cov_trace,
        }
        return _FittedLeace(params, proj_left, proj_right, mean_x, info)


def _trace_blend(
    sigma_xx: np.ndarray, proj_left: np.ndarray, proj_right: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Blend LEACE with the orthogonal projection so the covariance trace is kept, as concept-erasure does.

    With the whitener built from sigma_xx itself, erasing removes
    ||sigma_xx^(1/2) U||^2 from the trace, so the blend is reached only by rounding.
    """
    eye = np.eye(len(sigma_xx))
    big_p = eye - proj_left @ proj_right
    old_trace = float(np.trace(sigma_xx))
    new_trace = float(np.trace(big_p @ sigma_xx @ big_p.T))
    if new_trace <= old_trace:
        return proj_left, proj_right, 1.0
    q = eye - u @ u.T
    x_ = new_trace
    y_ = 2.0 * float(np.trace(big_p @ sigma_xx @ q.T))
    z_ = float(np.trace(q @ sigma_xx @ q.T))
    w_ = old_trace
    with np.errstate(invalid="ignore", divide="ignore"):
        discr = np.sqrt(4 * w_ * x_ - 4 * w_ * y_ + 4 * w_ * z_ - 4 * x_ * z_ + y_ ** 2)
        a1 = (-y_ / 2 + z_ - discr / 2) / (x_ - y_ + z_)
        a2 = (-y_ / 2 + z_ + discr / 2) / (x_ - y_ + z_)
    alpha = float(np.clip(a1 if a1 > 0 else a2, 0.0, 1.0))
    if not math.isfinite(alpha):
        raise CapabilityError(
            "leace constrain_cov_trace found no blend that keeps the covariance trace; set constrain_cov_trace false"
        )
    big_p = alpha * big_p + (1.0 - alpha) * q
    uu, ss, vh = np.linalg.svd(eye - big_p)
    return uu * np.sqrt(ss), vh * np.sqrt(ss)[:, None], alpha
