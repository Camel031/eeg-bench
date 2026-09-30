"""How a control reaches a run: its application point.

A control declares, as the class attribute `application_point`, where the
runner applies it. A control that declares none but has a `layout` method
applies at layout, so a control written before the attribute existed keeps
working.

- layout: `layout(index, seed) -> StreamLayout` sets the streaming order of
  the main run, before the representation steps, once per control seed. At
  most one layout control may be enabled.
- labels: a control arm. After the main folds of a control seed, each draw
  refits every fold with training labels from
  `training_labels(index, fold, seed, fold_position)`: an integer array
  aligned with fold.train, or None when the draw is undefined (the runner then
  fits none of that draw's folds). Test labels stay true.
- design: a control arm. `match(preprocessing)` names the position of the
  preprocessing step it replaces (None for none), and
  `fold_step(inner, seed_sequence)` returns the step fitted in its place, once
  per draw and fold, shared across model seeds; the seed sequence is
  arm_seed_sequence(draw, control id, fold position).
- diagnostic: `diagnose(design, index, n_jobs)` returns a mapping computed from
  the assembled design matrix of each control seed, before the fold
  preprocessing; it changes no main number. The optional
  `diagnostic_fields(index)` returns the fields shared by every control seed.

A control arm draws once per seeds.control value: with a layout control that
draws a seed, each control seed's main run is followed by that seed's draw;
without one, the main folds run once and every seed is a draw. So a control
arm must register uses_seed, and a diagnostic, which receives no seed, must
not. Every control may also offer `check_capabilities(capabilities,
control_seeds)`, `plan_problems(ControlPlanContext)`, `plan_warnings(
capabilities, protocol)`, `fold_warnings(index, folds)` (asked on the plan's
skeleton folds, or on the real split when no skeleton was split) and
`check_index(index)`, the last asked on the real index after the split and
before any fit. An arm may offer `draw_warnings(n_draws)`, asked at plan with
its number of draws.

An arm's record block holds its draws, undefined_draws, summary and folds, and
paired: each arm run compared with the main run it is paired with (the same
model seed, and the same control seed under a layout control that draws one),
primary minus arm, from statistics.paired_runs_bootstrap, every draw listed in
per_draw (an undefined one with no value), with an interval when
statistics.subject_bootstrap is declared. The arm's optional
`record_fields(folds)` adds its own fields (a warnings list among them is also
copied into the run's warnings), and `paired_fields(paired,
higher_is_better)` adds fields computed from paired.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from eegbench.capabilities import Capabilities

APPLICATION_POINTS = ("layout", "labels", "design", "diagnostic")
ARM_POINTS = ("labels", "design")
REQUIRED_METHODS: dict[str, tuple[str, ...]] = {
    "layout": ("layout",),
    "labels": ("training_labels",),
    "design": ("match", "fold_step"),
    "diagnostic": ("diagnose",),
}


def application_point(control: Any) -> Any:
    """The point a control declares; a control with a layout method and no declaration applies at layout."""
    declared = getattr(control, "application_point", None)
    if declared is None and callable(getattr(control, "layout", None)):
        return "layout"
    return declared


@dataclass(frozen=True)
class ControlPlanContext:
    """What a control may check before loading, besides the capabilities and the control seeds.

    step_widths holds the design width entering each preprocessing step, None
    where it cannot be known before loading; expected_width is the assembled
    design width, or None.
    """

    capabilities: Capabilities
    control_seeds: tuple[int, ...]
    protocol: Any
    task: Any
    estimator: Any
    preprocessing: tuple[Any, ...]
    step_widths: tuple[int | None, ...]
    expected_width: int | None


def arm_seed_sequence(seed: int, control_id: str, fold_position: int) -> np.random.SeedSequence:
    """The seed sequence of one control arm fold: the draw seed, the crc32 of the control id, the fold position."""
    return np.random.SeedSequence([int(seed), zlib.crc32(str(control_id).encode("utf-8")), int(fold_position)])


def missing_methods(control: Any, point: str) -> Sequence[str]:
    """The methods a control declaring this point lacks."""
    return [name for name in REQUIRED_METHODS.get(point, ()) if not callable(getattr(control, name, None))]
