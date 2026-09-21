"""Clip-order permutation.

SEED replays the same fifteen clips in the same order in every session, so
clip position is a correlate of the label that survives a cross-session split.
Permuting the streaming order per recording breaks that correlate for every
causal step downstream.

A control reaches the run through a declared application point. This one sets
the streaming order (`layout`); the runner refuses an enabled control that
declares no application point it knows, rather than hashing it into the
fingerprint and doing nothing with it.

Two ways to draw the permutation are offered, because they answer different
needs and the choice has to be visible:

- per_recording: each recording's order comes from a generator seeded by
  (seed, subject, session). A recording's order does not depend on which other
  recordings were loaded, so a single subject can be rerun alone and a missing
  file elsewhere changes nothing here. This is the default.
- global_walk: one legacy generator walks recordings in ascending
  (subject, session) order, which is what the source pipeline does. It exists
  to reproduce historical numbers, and the plan warns when it is used on a
  subset of subjects, sessions or trials, because then the orders no longer
  match the full walk.

Either way the realised order of every recording is written into the record.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.stream import StreamLayout

VARIANTS = ("uniform", "calibration_first")
RNG_SCOPES = ("per_recording", "global_walk")


CLIP_ORDER_PERMUTATION_DOCS: dict[str, str] = {
    "enabled": (
        "When true, the trials of each recording are streamed in a permuted order, drawn once "
        "per seeds.control value, for every causal step; when false, the control is dropped "
        "and the natural order (recording, trial, onset) is kept."
    ),
    "variant": (
        "How the permuted trial order is drawn for each recording: all trials shuffled, or the "
        "calibration trial pinned first and the rest shuffled."
    ),
    "calibration_trial": (
        "Trial id streamed first in every recording when variant is calibration_first; the run "
        "refuses a recording or selection without it. Unused with variant uniform. The plan "
        "warns unless the protocol excludes this trial."
    ),
    "rng_scope": (
        "How the random generator behind the permutation is seeded from the control seed: one "
        "generator per recording, or one legacy generator shared across all recordings. The "
        "realised orders are recorded either way."
    ),
}

CLIP_ORDER_PERMUTATION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "variant": {
        "uniform": "All trials of each recording are shuffled together.",
        "calibration_first": (
            "The calibration trial is streamed first in every recording and the remaining trials "
            "are shuffled after it."
        ),
    },
    "rng_scope": {
        "per_recording": (
            "Each recording's order comes from a generator seeded by (seed, subject, session), so "
            "it does not depend on which other recordings were loaded."
        ),
        "global_walk": (
            "One RandomState(seed) walks recordings in ascending (subject, session) order, "
            "reproducing the source pipeline; orders change when only a subset is selected."
        ),
    },
}


@register(
    "control",
    "clip_order_permutation",
    defaults={
        "enabled": False,
        "variant": "calibration_first",
        "calibration_trial": 2,
        "rng_scope": "per_recording",
    },
    choices={"variant": VARIANTS, "rng_scope": RNG_SCOPES},
    uses_seed=True,
    legacy={"rng_scope": "global_walk"},
    docs=CLIP_ORDER_PERMUTATION_DOCS,
    choice_docs=CLIP_ORDER_PERMUTATION_CHOICE_DOCS,
)
class ClipOrderPermutation:
    """Permute the order clips are streamed in, per recording."""

    id = "clip_order_permutation"
    breaks_positional_correlate = True

    def __init__(
        self,
        enabled: bool = False,
        variant: str = "calibration_first",
        calibration_trial: int = 2,
        rng_scope: str = "per_recording",
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"unknown clip order variant '{variant}'; supported variants are: {', '.join(VARIANTS)}"
            )
        if rng_scope not in RNG_SCOPES:
            raise ValueError(f"unknown rng_scope '{rng_scope}'; supported scopes are: {', '.join(RNG_SCOPES)}")
        self.enabled = bool(enabled)
        self.variant = variant
        self.calibration_trial = int(calibration_trial)
        self.rng_scope = rng_scope

    def check_capabilities(self, capabilities: Capabilities) -> list[str]:
        if not self.enabled or self.variant != "calibration_first":
            return []
        if not capabilities.trial_ids:
            return [
                "clip_order_permutation variant calibration_first needs the dataset to declare its trial ids, "
                "so the calibration trial can be checked before loading"
            ]
        if self.calibration_trial not in capabilities.trial_ids:
            return [
                f"clip_order_permutation pins calibration trial {self.calibration_trial} first, but the "
                f"selection has trials {list(capabilities.trial_ids)}"
            ]
        return []

    def plan_warnings(self, capabilities: Capabilities, protocol: Any = None) -> list[str]:
        warnings = []
        if (
            self.enabled
            and self.variant == "calibration_first"
            and protocol is not None
            and self.calibration_trial not in set(getattr(protocol, "exclude_trials", ()) or ())
        ):
            warnings.append(
                f"clip_order_permutation streams calibration trial {self.calibration_trial} first in every "
                "recording and the protocol does not exclude it, so that trial keeps a fixed position and its "
                "label stays tied to position; the reference pipeline excludes it (protocol.exclude_trials)"
            )
        if self.enabled and self.rng_scope == "global_walk" and not capabilities.extras.get("complete_walk", False):
            warnings.append(
                "clip_order_permutation draws with the legacy global walk, but this selection is not the "
                "complete dataset (subjects, sessions or trials), so each recording's order differs from what "
                "the full walk gives; the realised orders are recorded"
            )
        return warnings

    def layout(self, index: EpochIndex, seed: int) -> StreamLayout:
        natural = StreamLayout.natural(index)
        if not self.enabled:
            return natural

        walk = np.random.RandomState(int(seed)) if self.rng_scope == "global_walk" else None
        order: list[np.ndarray] = []
        for recording in natural.recordings:
            rows = natural.stream_rows(int(recording))
            subject = int(index.subject_id[rows[0]])
            session = int(index.session_id[rows[0]])
            rng = walk if walk is not None else _recording_generator(int(seed), subject, session)
            trials = [int(t) for t in np.unique(index.trial_id[rows])]
            if self.variant == "calibration_first":
                if self.calibration_trial not in trials:
                    raise CapabilityError(
                        f"clip_order_permutation variant 'calibration_first' needs trial "
                        f"{self.calibration_trial} in every recording; subject {subject} "
                        f"session {session} has trials {trials}"
                    )
                rest = [t for t in trials if t != self.calibration_trial]
                sequence = [self.calibration_trial] + [int(t) for t in rng.permutation(rest)]
            else:
                sequence = [int(t) for t in rng.permutation(trials)]
            trial_of_row = index.trial_id[rows]
            order.append(np.concatenate([rows[trial_of_row == t] for t in sequence]))
        return StreamLayout.from_order(index, np.concatenate(order))


def _recording_generator(seed: int, subject: int, session: int) -> np.random.RandomState:
    state = np.random.SeedSequence([seed, subject, session]).generate_state(1)[0]
    return np.random.RandomState(int(state))
