"""Same-rank random projection control arm.

Refits every fold of the main run with its rank-setting preprocessing step
(pca, the last step that declares sets_rank) replaced by a random projection to
the same number of columns, once per draw, beside the main run (application
point design, controls/base.py). The main folds, summary and statistics do not
change. It asks whether the directions the step chose matter, or whether any
directions of that rank would do as well (the random-basis control of the
source attribute probes).

In each arm fold the replaced step is first fitted as the main run fits it,
on the fold's training rows and with the inputs it declares in fit_needs
(labels, groups and the rest, handed on as the main run hands them), which
gives the fold's own rank r, so a fractional n_components is matched fold by
fold. A step that declares no fit_needs is a function of its training rows,
so its rank is fitted once per distinct training matrix (keyed by a digest of
the matrix) and reused by every draw and model seed of the fold; a step that
asks for inputs, which may include the model seed, is fitted every time. The
projection is then
y = (x - training mean) Q, with Q the d x r orthonormal basis of a reduced QR
of a standard normal matrix whose column signs are fixed by the sign of the
diagonal of R, which makes Q Haar distributed (the source probe did not fix
the signs). When the pca whitens, every column of y is divided by its training
standard deviation (ddof 1, as sklearn's explained_variance_). Q is drawn from
the arm seed sequence of the draw and the fold, so it differs between folds
and draws and is the same for every model seed of one fold and draw.

Beside the common arm fields, the record block holds replaces, the replaced
step's id, and ranks, per draw the rank of every fold. A fold whose rank equals
its input width (the pca kept every column) is warned about in the block: the
projection is then a rotation of the whole design, not a reduction.
"""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np

from eegbench.context import StepFitInputs, _fit_needs
from eegbench.controls.base import ControlPlanContext
from eegbench.registry import register

RANDOM_PROJECTION_DOCS: dict[str, str] = {
    "enabled": (
        "When true, every fold is refitted once per draw with its rank-setting preprocessing step (pca) replaced "
        "by a random orthonormal projection to the same rank, beside the main run; the main numbers do not change."
    ),
}


def haar_basis(rng: np.random.Generator, width: int, rank: int) -> np.ndarray:
    """A width x rank matrix with orthonormal columns, Haar distributed: reduced QR of a normal matrix, signs fixed."""
    q, r = np.linalg.qr(rng.standard_normal((int(width), int(rank))))
    signs = np.sign(np.diag(r))
    return q * np.where(signs == 0, 1.0, signs)


class FittedRandomProjection:
    """A random projection fitted on one fold's training rows."""

    def __init__(self, replaces: str, mean: np.ndarray, basis: np.ndarray, scale: np.ndarray | None) -> None:
        self.replaces = replaces
        self.mean = mean
        self.basis = basis
        self.scale = scale

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    def transform(self, x: np.ndarray) -> np.ndarray:
        projected = (_flat(x) - self.mean) @ self.basis
        return projected if self.scale is None else projected / self.scale

    def effective_params(self) -> dict[str, Any]:
        return {
            "id": "random_projection",
            "replaces": self.replaces,
            "rank": self.rank,
            "input_width": int(self.basis.shape[0]),
            "whiten": self.scale is not None,
        }


class RandomProjectionStep:
    """The fold step fitted in place of the replaced one: its rank, a random basis of that rank.

    It declares the replaced step's fit_needs and hands the inputs on, so the
    replaced step is fitted as in the main run. ranks, shared by the steps of
    one control, holds the rank of a step without fit_needs per training
    matrix, so the step is not refitted for every draw and model seed.
    """

    def __init__(
        self,
        inner: Any,
        seed_sequence: np.random.SeedSequence,
        ranks: dict[tuple[int, str], tuple[Any, int]] | None = None,
    ) -> None:
        self.inner = inner
        self.seed_sequence = seed_sequence
        self.id = "random_projection"
        self.fit_needs = _fit_needs(inner)
        self.ranks = {} if ranks is None else ranks

    def fit(self, x: np.ndarray, inputs: StepFitInputs | None = None) -> FittedRandomProjection:
        flat = _flat(x)
        rank = self._rank(flat, inputs)
        basis = haar_basis(np.random.default_rng(self.seed_sequence), flat.shape[1], rank)
        mean = flat.mean(axis=0)
        scale = None
        if getattr(self.inner, "whiten", False):
            spread = ((flat - mean) @ basis).std(axis=0, ddof=1)
            # A direction with no training spread is left unscaled rather than divided by zero.
            scale = np.where(spread > 0, spread, 1.0)
        return FittedRandomProjection(str(getattr(self.inner, "id", type(self.inner).__name__)), mean, basis, scale)

    def _rank(self, flat: np.ndarray, inputs: StepFitInputs | None) -> int:
        """The rank the replaced step gives these training rows, fitted as the main run fits it."""
        if self.fit_needs:
            return int(np.asarray(self.inner.fit(flat, inputs).transform(flat[:1])).shape[1])
        digest = hashlib.blake2b(np.ascontiguousarray(flat).tobytes(), digest_size=20)
        digest.update(repr(flat.shape).encode())
        # The key holds the step itself, so its id cannot be reused by another step while the entry lives.
        key = (id(self.inner), digest.hexdigest())
        if key not in self.ranks:
            rank = int(np.asarray(self.inner.fit(flat).transform(flat[:1])).shape[1])
            self.ranks[key] = (self.inner, rank)
        return self.ranks[key][1]


@register(
    "control",
    "random_projection",
    defaults={"enabled": False},
    uses_seed=True,
    docs=RANDOM_PROJECTION_DOCS,
)
class RandomProjection:
    """Refit every fold with its pca replaced by a random projection of the same rank, once per draw."""

    id = "random_projection"
    application_point = "design"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._ranks: dict[tuple[int, str], tuple[Any, int]] = {}

    def match(self, preprocessing: Sequence[Any]) -> int | None:
        """The position of the last preprocessing step that sets the design's rank, or None."""
        positions = [at for at, step in enumerate(preprocessing) if getattr(step, "sets_rank", False)]
        return positions[-1] if positions else None

    def fold_step(self, inner: Any, seed_sequence: np.random.SeedSequence) -> RandomProjectionStep:
        return RandomProjectionStep(inner, seed_sequence, self._ranks)

    def plan_problems(self, context: ControlPlanContext) -> list[str]:
        """No step to replace, or a pca whose integer n_components keeps every column it receives.

        An estimator that reads the waveform or the unflattened features takes
        no preprocessing step at all, so the refusal then asks for an estimator
        that reads the design matrix rather than for a pca step.
        """
        if not self.enabled:
            return []
        input_kind = getattr(context.estimator, "input_kind", "design")
        if input_kind != "design":
            return [
                "random_projection needs an estimator that reads the design matrix, with a rank-setting "
                "preprocessing step (pca) for it to replace, and estimator "
                f"'{getattr(context.estimator, 'id', context.estimator)}' reads {input_kind}, which takes no "
                "preprocessing step; use a design-matrix estimator with a pca step, or disable the control"
            ]
        at = self.match(context.preprocessing)
        if at is None:
            return [
                "random_projection replaces the preprocessing step that sets the design's rank (pca, the last step "
                "declaring sets_rank) with a random projection of the same rank, and preprocessing has none; add a "
                "pca step"
            ]
        step = context.preprocessing[at]
        kept = getattr(step, "n_components", None)
        width = context.step_widths[at] if at < len(context.step_widths) else None
        if isinstance(kept, int) and not isinstance(kept, bool) and width is not None and kept == width:
            return [
                f"random_projection matches the rank of {getattr(step, 'id', 'the step')} n_components={kept}, "
                f"which keeps every one of the {width} columns it receives, so the projection would be a rotation, "
                "not a reduction; lower n_components"
            ]
        return []

    def record_fields(self, folds: Sequence[Any]) -> dict[str, Any]:
        """replaces, the rank of every fold per draw, and a warning for folds whose rank is their input width."""
        replaces = None
        ranks: dict[str, dict[str, int]] = {}
        full: list[str] = []
        for fold in folds:
            params = next(
                (entry for entry in (fold.effective_params or {}).get("preprocessing", [])
                 if isinstance(entry, dict) and entry.get("id") == "random_projection"),
                None,
            )
            if params is None:
                continue
            replaces = params.get("replaces", replaces)
            ranks.setdefault(str(fold.control_seed), {})[str(fold.fold_id)] = int(params["rank"])
            if int(params["rank"]) == int(params["input_width"]) and str(fold.fold_id) not in full:
                full.append(str(fold.fold_id))
        fields: dict[str, Any] = {"replaces": replaces, "ranks": ranks}
        if full:
            fields["warnings"] = [
                f"random_projection kept every input column in fold(s) {', '.join(full[:6])}"
                f"{' and more' if len(full) > 6 else ''} (the replaced step's rank equals its input width), so "
                "the projection there is a rotation of the whole design, not a same-rank reduction; lower "
                "n_components"
            ]
        return fields


def _flat(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"random_projection takes a flat design matrix, got shape {x.shape}")
    return x
