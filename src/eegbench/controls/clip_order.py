"""Clip-order permutation.

SEED replays the same fifteen clips in the same order in every session, so
clip position is a correlate of the label that survives a cross-session split.
Permuting the streaming order per recording breaks that correlate for every
causal step downstream.

A control reaches the run through a declared application point. This one sets
the streaming order (`layout`); the runner refuses an enabled control that
declares no application point it knows, rather than hashing it into the
fingerprint and doing nothing with it.

Three ways to seed the permutation are offered, because they answer different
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
- subject_seed: for each subject s, a generator seeded with (seed + s) walks
  every recording in ascending (subject, session) order, drawing one order per
  recording as global_walk does, and s's own recordings keep the draws at their
  positions in that walk. With seed 0 this is the source pipeline's per-subject
  stream (_leak_control.py, ewma_sweep.py), where recording (s, e) of the
  15 x 3 walk gets draw 3(s - 1) + e of RandomState(s). It depends on the whole
  walk, so the plan refuses it on anything but the complete dataset, and it
  refuses a control seed that, added to a declared subject id, falls outside
  the seed range (check_capabilities receives the control seeds for this).

The generator is either the legacy Mersenne Twister (numpy RandomState, most of
the source scripts) or PCG64 (numpy default_rng, neutral_seeded_causal.py),
for every scope.

The calibration_first_fixed variant pins the calibration trial first and keeps
the other trials in ascending trial id order. It draws no random numbers, so it
reproduces the source's unshuffled calibration-first stream but does not break
the positional correlate. The control still declares that it uses a seed (the
registry reads that flag per component, not per parameter value), so the plan
warns that the control seeds do not change the stream.

The uniform variant shuffles every trial, with no calibration trial pinned, so
it also serves as a general stream-reordering control on data without a
calibration clip, such as a time-ordered drive. It changes numbers only
through a step that carries state across trials (state_scope recording); on a
stateless chain every control seed repeats the same numbers, and the plan
warns.

Either way the realized order of every recording is written into the record.
"""
from __future__ import annotations

import numbers
from typing import Any, Sequence

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.spec.schema import SEED_MAX
from eegbench.stream import StreamLayout

VARIANTS = ("uniform", "calibration_first", "calibration_first_fixed")
RNG_SCOPES = ("per_recording", "global_walk", "subject_seed")
GENERATORS = ("mt19937", "pcg64")


CLIP_ORDER_PERMUTATION_DOCS: dict[str, str] = {
    "enabled": (
        "When true, the trials of each recording are streamed in a permuted order, drawn once "
        "per seeds.control value, for every causal step; when false, the control is dropped "
        "and the natural order (recording, trial, onset) is kept."
    ),
    "variant": (
        "How the trial order of each recording is set: all trials shuffled, the calibration trial "
        "pinned first and the rest shuffled, or the calibration trial pinned first and the rest kept "
        "in ascending trial id order without drawing random numbers."
    ),
    "calibration_trial": (
        "Trial id streamed first in every recording when variant is calibration_first or "
        "calibration_first_fixed; the run refuses a recording or selection without it. Unused with "
        "variant uniform. The plan warns unless the protocol excludes this trial."
    ),
    "rng_scope": (
        "How the random generator behind the permutation is seeded from the control seed: one "
        "generator per recording, one generator shared across all recordings, or one generator per "
        "subject that walks all recordings. The realized orders are recorded either way."
    ),
    "generator": (
        "Which numpy generator draws the permutations, for every rng_scope: the legacy Mersenne "
        "Twister (RandomState) or PCG64 (default_rng). Unused with variant calibration_first_fixed."
    ),
}

CLIP_ORDER_PERMUTATION_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "variant": {
        "uniform": "All trials of each recording are shuffled together.",
        "calibration_first": (
            "The calibration trial is streamed first in every recording and the remaining trials "
            "are shuffled after it."
        ),
        "calibration_first_fixed": (
            "The calibration trial is streamed first and the remaining trials follow in ascending "
            "trial id order; no random numbers are drawn, so the control seed does not change it."
        ),
    },
    "rng_scope": {
        "per_recording": (
            "Each recording's order comes from a generator seeded by (seed, subject, session), so "
            "it does not depend on which other recordings were loaded."
        ),
        "global_walk": (
            "One generator seeded with the control seed walks recordings in ascending (subject, "
            "session) order, reproducing the source pipeline; orders change on a subset."
        ),
        "subject_seed": (
            "Per subject, a generator seeded with control seed plus subject id walks all recordings "
            "in ascending order and that subject keeps its own draws; needs the complete dataset."
        ),
    },
    "generator": {
        "mt19937": "numpy RandomState (Mersenne Twister), the generator of most source scripts.",
        "pcg64": "numpy default_rng (PCG64), drawing with Generator.permutation.",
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
        "generator": "mt19937",
    },
    choices={"variant": VARIANTS, "rng_scope": RNG_SCOPES, "generator": GENERATORS},
    uses_seed=True,
    legacy={"rng_scope": "global_walk", "generator": "mt19937"},
    docs=CLIP_ORDER_PERMUTATION_DOCS,
    choice_docs=CLIP_ORDER_PERMUTATION_CHOICE_DOCS,
)
class ClipOrderPermutation:
    """Permute the order clips are streamed in, per recording."""

    id = "clip_order_permutation"
    application_point = "layout"

    def __init__(
        self,
        enabled: bool = False,
        variant: str = "calibration_first",
        calibration_trial: int = 2,
        rng_scope: str = "per_recording",
        generator: str = "mt19937",
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(
                f"unknown clip order variant '{variant}'; supported variants are: {', '.join(VARIANTS)}"
            )
        if rng_scope not in RNG_SCOPES:
            raise ValueError(f"unknown rng_scope '{rng_scope}'; supported scopes are: {', '.join(RNG_SCOPES)}")
        if generator not in GENERATORS:
            raise ValueError(
                f"unknown generator '{generator}'; supported generators are: {', '.join(GENERATORS)}"
            )
        self.enabled = bool(enabled)
        self.variant = variant
        self.calibration_trial = int(calibration_trial)
        self.rng_scope = rng_scope
        self.generator = generator

    @property
    def _draws(self) -> bool:
        return self.variant != "calibration_first_fixed"

    @property
    def breaks_positional_correlate(self) -> bool:
        # The fixed variant gives every recording the same order, so position still names the trial.
        return self._draws

    def check_capabilities(self, capabilities: Capabilities, control_seeds: Sequence[int] = ()) -> list[str]:
        """What the dataset and the control seeds rule out, asked before loading."""
        if not self.enabled:
            return []
        problems = []
        if self.variant != "uniform":
            if not capabilities.trial_ids:
                problems.append(
                    f"clip_order_permutation variant {self.variant} needs the dataset to declare its trial ids, "
                    "so the calibration trial can be checked before loading"
                )
            elif self.calibration_trial not in capabilities.trial_ids:
                problems.append(
                    f"clip_order_permutation pins calibration trial {self.calibration_trial} first, but the "
                    f"selection has trials {list(capabilities.trial_ids)}"
                )
        if self.rng_scope == "subject_seed" and self._draws:
            problems += _subject_seed_problems(capabilities, control_seeds)
        return problems

    def plan_warnings(self, capabilities: Capabilities, protocol: Any = None) -> list[str]:
        warnings = []
        if (
            self.enabled
            and self.variant != "uniform"
            and protocol is not None
            and self.calibration_trial not in set(getattr(protocol, "exclude_trials", ()) or ())
        ):
            warnings.append(
                f"clip_order_permutation streams calibration trial {self.calibration_trial} first in every "
                "recording and the protocol does not exclude it, so that trial keeps a fixed position and its "
                "label stays tied to position; the reference pipeline excludes it (protocol.exclude_trials)"
            )
        if self.enabled and self.variant == "calibration_first_fixed":
            warnings.append(
                f"clip_order_permutation variant calibration_first_fixed streams calibration trial "
                f"{self.calibration_trial} first and the other trials in ascending trial id order without "
                "drawing random numbers, so the control seeds do not change the stream (every extra control seed "
                "repeats the same runs) and trial position stays tied to the label; rng_scope and generator are "
                "unused"
            )
        if (
            self.enabled
            and self._draws
            and self.rng_scope == "global_walk"
            and not capabilities.extras.get("complete_walk", False)
        ):
            warnings.append(
                "clip_order_permutation draws with the legacy global walk, but this selection is not the "
                "complete dataset (subjects, sessions or trials), so each recording's order differs from what "
                "the full walk gives; the realized orders are recorded"
            )
        if self.enabled and self._draws and self.rng_scope == "subject_seed" and _groups_by_subject(protocol):
            warnings.append(
                f"clip_order_permutation rng_scope subject_seed gives each subject's recordings the draws of that "
                f"subject's own generator, and protocol '{getattr(protocol, 'id', protocol)}' holds subjects out, "
                "so a fold also uses other subjects' recordings, whose orders come from their own generators; the "
                "source pipeline's per-subject stream reordered every recording with the held-out subject's "
                "generator and was only used within subject"
            )
        return warnings

    def layout(self, index: EpochIndex, seed: int) -> StreamLayout:
        natural = StreamLayout.natural(index)
        if not self.enabled:
            return natural

        recordings: list[tuple[np.ndarray, int, int, list[int]]] = []
        for recording in natural.recordings:
            rows = natural.stream_rows(int(recording))
            subject = int(index.subject_id[rows[0]])
            session = int(index.session_id[rows[0]])
            trials = [int(t) for t in np.unique(index.trial_id[rows])]
            if self.variant != "uniform" and self.calibration_trial not in trials:
                raise CapabilityError(
                    f"clip_order_permutation variant '{self.variant}' needs trial "
                    f"{self.calibration_trial} in every recording; subject {subject} "
                    f"session {session} has trials {trials}"
                )
            recordings.append((rows, subject, session, trials))

        order: list[np.ndarray] = []
        for (rows, _, _, _), sequence in zip(recordings, self._sequences(recordings, int(seed))):
            trial_of_row = index.trial_id[rows]
            order.append(np.concatenate([rows[trial_of_row == t] for t in sequence]))
        return StreamLayout.from_order(index, np.concatenate(order))

    def _sequences(
        self, recordings: list[tuple[np.ndarray, int, int, list[int]]], seed: int
    ) -> list[list[int]]:
        """The trial sequence of every recording, in the ascending (subject, session) order given."""
        if self.variant == "calibration_first_fixed":
            return [self._sequence(trials, None) for _, _, _, trials in recordings]
        if self.rng_scope == "subject_seed":
            sequences: list[list[int]] = [[] for _ in recordings]
            for subject in sorted({owner for _, owner, _, _ in recordings}):
                rng = self._generator(_subject_generator_seed(seed, subject))
                for position, (_, owner, _, trials) in enumerate(recordings):
                    if owner > subject:
                        # Later draws of this walk belong to other subjects' recordings and are never used.
                        break
                    sequence = self._sequence(trials, rng)
                    if owner == subject:
                        sequences[position] = sequence
            return sequences
        walk = self._generator(seed) if self.rng_scope == "global_walk" else None
        return [
            self._sequence(
                trials, walk if walk is not None else _recording_generator(seed, subject, session, self.generator)
            )
            for _, subject, session, trials in recordings
        ]

    def _sequence(self, trials: list[int], rng: Any) -> list[int]:
        if self.variant == "uniform":
            return [int(t) for t in rng.permutation(trials)]
        rest = [t for t in trials if t != self.calibration_trial]
        if self.variant == "calibration_first_fixed":
            return [self.calibration_trial] + rest
        return [self.calibration_trial] + [int(t) for t in rng.permutation(rest)]

    def _generator(self, seed: int) -> Any:
        if self.generator == "pcg64":
            return np.random.default_rng(seed)
        return np.random.RandomState(seed)


def _recording_generator(seed: int, subject: int, session: int, generator: str = "mt19937") -> Any:
    sequence = np.random.SeedSequence([seed, subject, session])
    if generator == "pcg64":
        return np.random.default_rng(sequence)
    state = sequence.generate_state(1)[0]
    return np.random.RandomState(int(state))


def _subject_seed_range_problem(seed: int, subject: int) -> str | None:
    value = int(seed) + int(subject)
    if not 0 <= value <= SEED_MAX:
        return (
            f"clip_order_permutation rng_scope subject_seed seeds subject {subject}'s generator with the control "
            f"seed plus subject id, {seed} + {subject} = {value}, which is outside 0 to {SEED_MAX}; use a smaller "
            "control seed"
        )
    return None


def _subject_generator_seed(seed: int, subject: int) -> int:
    """The seed of subject's generator; the plan checks the range first, so this refusal is a second line."""
    problem = _subject_seed_range_problem(seed, subject)
    if problem:
        raise CapabilityError(problem)
    return int(seed) + int(subject)


def _subject_seed_problems(capabilities: Capabilities, control_seeds: Sequence[int] = ()) -> list[str]:
    problems = []
    if not capabilities.extras.get("complete_walk", False):
        problems.append(
            "clip_order_permutation rng_scope subject_seed walks every recording of the dataset for each subject, "
            "but this selection is not the complete dataset (subjects, sessions or trials), so the orders would "
            "not be the full per-subject walk; select the complete dataset or use rng_scope per_recording"
        )
    subjects = (
        set(capabilities.subjects)
        | {subject for subject, _ in capabilities.recordings}
        | set(capabilities.sessions_per_subject)
    )
    if not subjects:
        problems.append(
            "clip_order_permutation rng_scope subject_seed seeds a generator per subject id, and the dataset "
            "declares no subject ids, so the walk cannot be checked before loading"
        )
    odd = sorted((s for s in subjects if not _integer_like(s)), key=repr)
    if odd:
        problems.append(
            f"clip_order_permutation rng_scope subject_seed adds the subject id to the control seed, so subject "
            f"ids must be integers; the dataset declares {odd[:5]}"
        )
    whole = sorted(int(s) for s in subjects if _integer_like(s))
    out_of_range = next(
        (problem for seed in control_seeds for s in whole if (problem := _subject_seed_range_problem(seed, s))), None
    )
    if out_of_range:
        problems.append(out_of_range)
    return problems


def _integer_like(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    return float(value).is_integer()


def _groups_by_subject(protocol: Any) -> bool:
    """Whether a fold holds subjects out, so it uses other subjects' recordings alongside the test subject's."""
    grouping = getattr(protocol, "grouping_level", None)
    return callable(grouping) and grouping() == LabelLevel.SUBJECT
