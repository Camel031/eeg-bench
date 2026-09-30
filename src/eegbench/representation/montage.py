"""Channel selection.

The named sets exist so that a spec cannot accidentally pick a different four
electrodes than the frozen ones: glasses4 and glasses4_t7 differ by a single
channel, and the difference is invisible in a results table. Each named set
writes its channel list, its channel count and, for all62, the names of SEED's
62 channels into the resolved spec, so all of it is part of the fingerprint
rather than a closure nobody can see.

all62 keeps the recording's own channel order, because reordering columns
changes which features a random forest samples; what it checks is that the
recording holds exactly SEED's 62 channel names. A named set is a fixed set:
dropping a missing channel would make it a different set under the same name,
so on_missing drop is only accepted for a custom list.

A channel a recording lacks is a property of the data. It is refused during
negotiation when the dataset lists its channel names, and again per recording.
Under on_missing=drop a custom montage uses what is there and records exactly
what it dropped; it never produces zero channels.

Re-referencing is applied to each recording's waveform before the selection,
per sample: average subtracts the mean over every channel the recording
carries, and linked_mastoid subtracts the mean of the mastoids channels. The
reference channels can then be dropped by the selection like any other
channel. It needs a waveform, and shipped precomputed features were computed
with the original reference and would pass through unchanged, so the spec is
refused when the features are features 'precomputed'; a dataset that merely
carries shipped features while the features are computed from the waveform
is accepted. The design's "common" reference is not defined anywhere, so it
is not offered.

A NaN or infinite sample in any channel the montage reads, a kept channel or
a channel the reference is taken from, is refused per recording, naming the
recording and the channels: under average one bad channel outside the
selection would otherwise reach every kept channel.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochSet
from eegbench.errors import CapabilityError
from eegbench.registry import register
from eegbench.representation.base import PlanContext
from eegbench.values import NoneType

ON_MISSING = ("error", "drop")
REREFERENCE = ("none", "average", "linked_mastoid")
DEFAULT_MASTOIDS = ("TP9", "TP10")

TEN_TWENTY_19 = (
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
    "T7", "C3", "CZ", "C4", "T8",
    "P7", "P3", "PZ", "P4", "P8",
    "O1", "O2",
)

SEED_62 = (
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
)

NAMED_MONTAGES: dict[str, dict[str, Any]] = {
    "all_channels": {"channels": None, "expect_n": None, "expect_names": None},
    "all62": {"channels": None, "expect_n": 62, "expect_names": SEED_62},
    "glasses4_t7": {"channels": ("F8", "FT8", "T7", "TP7"), "expect_n": 4, "expect_names": None},
    "glasses4": {"channels": ("F8", "FT8", "FT9", "TP7"), "expect_n": 4, "expect_names": None},
    "t7tp7": {"channels": ("T7", "TP7"), "expect_n": 2, "expect_names": None},
    "ten_twenty_19": {"channels": TEN_TWENTY_19, "expect_n": 19, "expect_names": None},
}


class Montage:
    """A channel selection with an explicit policy for missing channels."""

    def __init__(
        self,
        channels: list[str] | tuple[str, ...] | None = None,
        on_missing: str = "error",
        expect_n: int | None = None,
        rereference: str = "none",
        montage_id: str = "custom",
        expect_names: list[str] | tuple[str, ...] | None = None,
        mastoids: list[str] | tuple[str, ...] = DEFAULT_MASTOIDS,
    ) -> None:
        if on_missing not in ON_MISSING:
            raise ValueError(
                f"unknown on_missing '{on_missing}'; supported policies are: "
                f"{', '.join(ON_MISSING)}. Spatial nearest-neighbour substitution is not "
                "implemented; a substitute electrode is not the electrode."
            )
        if rereference not in REREFERENCE:
            raise ValueError(
                f"unknown rereference '{rereference}'; supported values are: {', '.join(REREFERENCE)}. "
                "The design's 'common' reference is not defined, so it is not offered."
            )
        mastoid_names = _upper_list(list(mastoids))
        if not mastoid_names:
            raise ValueError("mastoids must name at least one channel")
        if len(set(mastoid_names)) != len(mastoid_names):
            raise ValueError(f"mastoids repeats a channel: {mastoid_names}")
        self.mastoids = tuple(mastoid_names)
        if channels is not None:
            upper = [str(c).upper() for c in channels]
            if not upper:
                raise ValueError("a channel list must not be empty")
            if len(set(upper)) != len(upper):
                raise ValueError(f"channel list repeats a channel: {upper}")
            self.channels: tuple[str, ...] | None = tuple(upper)
        else:
            self.channels = None
        if expect_n is not None and expect_n < 1:
            raise ValueError(f"expect_n must be at least 1, got {expect_n}")
        self.on_missing = on_missing
        self.expect_n = expect_n
        self.expect_names = tuple(str(c).upper() for c in expect_names) if expect_names is not None else None
        self.rereference = rereference
        self.id = montage_id

    def problems(self, capabilities: Capabilities) -> list[str]:
        """What can be checked against the dataset's channel list before loading."""
        listed = [name.upper() for name in capabilities.ch_names]
        reference = self._reference_problems(capabilities, listed)
        if not listed:
            if self.channels is not None or self.expect_names is not None or self.expect_n is not None:
                return [
                    f"montage '{self.id}' fixes its channels, but the dataset does not list channel names before "
                    "loading, so the selection cannot be checked"
                ] + reference
            return reference
        problems = []
        if self.expect_names is not None:
            problems += self._name_problems(listed)
        if self.channels is not None:
            absent = [name for name in self.channels if name not in listed]
            if absent and self.on_missing == "error":
                problems.append(
                    f"montage '{self.id}' needs channel(s) {', '.join(absent)} that the dataset does not list"
                )
            elif len(absent) == len(self.channels):
                problems.append(f"montage '{self.id}' selects no channel the dataset lists")
            kept = len(self.channels) - len(absent)
        else:
            kept = len(listed)
        if self.expect_n is not None and kept != self.expect_n and not problems:
            problems.append(f"montage '{self.id}' expects {self.expect_n} channels, the dataset provides {kept}")
        return problems + reference

    def plan_problems(self, context: PlanContext) -> list[str]:
        """A re-reference the features never see, because they are shipped precomputed features."""
        if self.rereference == "none" or context.reads_waveform:
            return []
        return [
            f"montage '{self.id}' re-references the waveform (rereference {self.rereference}), but features "
            f"'{context.features_id}' reads shipped precomputed features computed with the original reference, "
            "which would pass through unchanged; use rereference: none, or compute the features from the waveform"
        ]

    def kept_channels(self, capabilities: Capabilities) -> tuple[str, ...] | None:
        """The upper-cased channels select will keep, in order, or None when the dataset does not say.

        A fixed list under on_missing error is kept whole (a channel the dataset
        lacks is refused by problems); under drop it is intersected with the
        dataset's list. Without a fixed list every listed channel is kept.
        """
        listed = [name.upper() for name in capabilities.ch_names]
        if self.channels is not None:
            if self.on_missing == "error":
                return self.channels
            return tuple(name for name in self.channels if name in listed) if listed else None
        return tuple(listed) if listed else None

    def _reference_problems(self, capabilities: Capabilities, listed: list[str]) -> list[str]:
        if self.rereference == "none":
            return []
        problems = []
        if self.rereference == "average" and len(listed) == 1:
            problems.append(
                f"montage '{self.id}' re-references to the common average, but the dataset lists a single channel, "
                "so every re-referenced sample would be zero"
            )
        if self.rereference == "linked_mastoid" and listed:
            absent = [name for name in self.mastoids if name not in listed]
            if absent:
                problems.append(
                    f"montage '{self.id}' re-references to the linked mastoids {', '.join(self.mastoids)}, but the "
                    f"dataset does not list {', '.join(absent)}; set montage.mastoids to the dataset's mastoid "
                    "channels"
                )
        return problems

    def expected_channel_count(self, capabilities: Capabilities) -> int | None:
        listed = [name.upper() for name in capabilities.ch_names]
        if self.channels is not None:
            if not listed:
                return len(self.channels) if self.on_missing == "error" else None
            return sum(1 for name in self.channels if name in listed)
        return len(listed) if listed else None

    def select(self, epochs: EpochSet) -> EpochSet:
        available = {name.upper(): i for i, name in enumerate(epochs.ch_names)}
        if self.expect_names is not None:
            problems = self._name_problems(list(available))
            if problems:
                raise CapabilityError(problems[0])
        wanted = self.channels if self.channels is not None else tuple(name.upper() for name in epochs.ch_names)
        missing = [name for name in wanted if name not in available]
        if missing and self.on_missing == "error":
            raise CapabilityError(
                f"montage '{self.id}' needs channel(s) {', '.join(missing)} which this "
                f"recording does not have; it has: {', '.join(sorted(available))}"
            )
        keep = [name for name in wanted if name in available]
        if not keep:
            raise CapabilityError(
                f"montage '{self.id}' selects no channel from this recording; it has: "
                f"{', '.join(sorted(available))}"
            )
        if self.expect_n is not None and len(keep) != self.expect_n:
            raise CapabilityError(
                f"montage '{self.id}' expects {self.expect_n} channels, the recording provides {len(keep)}"
            )
        picks = np.array([available[name] for name in keep], dtype=np.int64)
        problem = self._non_finite_problem(epochs, available, keep)
        if problem:
            raise CapabilityError(problem)
        x, reference_channels = self._rereferenced(epochs, available, picks)
        meta = dict(epochs.dataset_meta or {})
        meta["montage"] = {
            "id": self.id,
            "requested": list(wanted),
            "selected": list(keep),
            "dropped": missing,
            "rereference": self.rereference,
            "reference_channels": reference_channels,
        }
        return EpochSet(
            index=epochs.index,
            x=x,
            ch_names=tuple(keep),
            dataset_meta=meta,
        )

    def _non_finite_problem(self, epochs: EpochSet, available: dict[str, int], keep: list[str]) -> str | None:
        """Channels the montage reads (the kept ones and the reference's) that hold a NaN or infinite sample.

        A common average reads every channel, so one bad sample outside the
        selection reaches every kept channel; a channel the montage never
        reads is not checked.
        """
        if epochs.index.n_epochs == 0:
            return None
        finite = np.isfinite(epochs.x).all(axis=(0, 2))
        if finite.all():
            return None
        read = list(keep)
        if self.rereference == "average":
            read += [name for name in available if name not in read]
            role = "as kept channels or for the common average reference, which reads every channel"
        elif self.rereference == "linked_mastoid":
            read += [name for name in self.mastoids if name in available and name not in read]
            role = "as kept channels or as the linked mastoids"
        else:
            role = "as kept channels"
        bad = [name for name in read if not finite[available[name]]]
        if not bad:
            return None
        where = f"subject {int(epochs.index.subject_id[0])} session {int(epochs.index.session_id[0])}"
        return (
            f"montage '{self.id}': {where} holds non-finite samples (NaN or infinite) in channel(s) "
            f"{', '.join(bad)}, which the montage reads {role}, so they would reach the features; clean the "
            "recording, or leave those channels out of the selection and the reference"
        )

    def _rereferenced(
        self, epochs: EpochSet, available: dict[str, int], picks: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        """The picked channels after subtracting, per sample, a reference taken over all recorded channels."""
        if self.rereference == "none":
            return epochs.x[:, picks, :], []
        if self.rereference == "average":
            if len(available) < 2:
                raise CapabilityError(
                    f"montage '{self.id}' re-references to the common average, but this recording has a single "
                    "channel, so every re-referenced sample would be zero"
                )
            reference = epochs.x.mean(axis=1, keepdims=True, dtype=np.float64)
            reference_channels = [name.upper() for name in epochs.ch_names]
        else:
            lacking = [name for name in self.mastoids if name not in available]
            if lacking:
                raise CapabilityError(
                    f"montage '{self.id}' re-references to the linked mastoids {', '.join(self.mastoids)}, but this "
                    f"recording lacks {', '.join(lacking)}; it has: {', '.join(sorted(available))}"
                )
            sources = [available[name] for name in self.mastoids]
            reference = epochs.x[:, sources, :].mean(axis=1, keepdims=True, dtype=np.float64)
            reference_channels = list(self.mastoids)
        x = epochs.x[:, picks, :].astype(np.float64)
        x -= reference
        return x, reference_channels

    def _name_problems(self, names: list[str]) -> list[str]:
        expected = set(self.expect_names or ())
        lacking = sorted(expected - set(names))
        extra = sorted(set(names) - expected)
        if not lacking and not extra:
            return []
        return [
            f"montage '{self.id}' is the named set of {len(expected)} channels; the data lacks "
            f"{lacking or 'none'} and has {extra or 'none'} outside it"
        ]


REREFERENCE_DOC = (
    "Re-referencing applied, per sample, to the recording's waveform before channel selection, so the "
    "reference channels may be dropped by the selection. Any value other than none is refused when the "
    "features read shipped precomputed features (features precomputed), which would pass through unchanged."
)

MASTOIDS_DOC = (
    "Channels whose mean is the reference under rereference linked_mastoid, matched case-insensitively and "
    "upper-cased; at least one, no repeats. No effect under none or average. The spec is refused if the "
    "dataset lists channel names without them, and loading fails if a recording lacks one."
)

REREFERENCE_CHOICE_DOCS: dict[str, str] = {
    "none": "No re-referencing is applied to the selected channels.",
    "average": (
        "Subtracts, per sample, the mean over every channel the recording carries, before selection; a "
        "single-channel recording is refused."
    ),
    "linked_mastoid": (
        "Subtracts, per sample, the mean of the mastoids channels, before selection; the mastoids may then be "
        "dropped like any other channel."
    ),
}

NAMED_MONTAGE_DOCS: dict[str, dict[str, str]] = {
    "all62": {
        "on_missing": (
            "Policy for channels a recording lacks. This montage requests every channel the "
            "recording has, so nothing can be missing and both values select the same channels; "
            "the check for SEED's 62 names still applies."
        ),
        "rereference": REREFERENCE_DOC,
        "mastoids": MASTOIDS_DOC,
        "channels": (
            "This montage keeps every channel in the recording's own order, so channels must stay "
            "null. Any list is refused; use montage custom to pick channels."
        ),
        "expect_n": (
            "Fixed to 62 by this montage; leave null or give 62. The spec is refused, or loading "
            "fails, if the data does not provide exactly 62 channels."
        ),
        "expect_names": (
            "Fixed to SEED's 62 channel names; leave null or give exactly that list. The dataset "
            "must list its channel names before loading, and the data must hold exactly those "
            "names, none lacking and none extra."
        ),
    },
    "all_channels": {
        "on_missing": (
            "Policy for channels a recording lacks. This montage requests every channel the "
            "recording has and checks neither names nor count, so nothing can be missing and both "
            "values select the same channels."
        ),
        "rereference": REREFERENCE_DOC,
        "mastoids": MASTOIDS_DOC,
        "channels": (
            "This montage keeps every channel the recording has, in its own order, so channels "
            "must stay null. Any list is refused; use montage custom to pick channels."
        ),
        "expect_n": (
            "This montage does not check a channel count, so expect_n must stay null; any other "
            "value is refused."
        ),
        "expect_names": (
            "This montage does not check channel names, so expect_names must stay null; any list "
            "is refused."
        ),
    },
    "glasses4": {
        "on_missing": (
            "What happens when the dataset or a recording lacks a channel of this set. Only error "
            "is accepted; drop is refused because it would change a fixed set under the same name."
        ),
        "rereference": REREFERENCE_DOC,
        "mastoids": MASTOIDS_DOC,
        "channels": (
            "Fixed by this montage to F8, FT8, FT9, TP7; leave null or give exactly that list, or "
            "use montage custom. The dataset must list its channel names before loading."
        ),
        "expect_n": "Fixed to 4 by this montage; leave null or give 4. Any other value is refused.",
        "expect_names": "Not used by this montage, so it must stay null; any list is refused.",
    },
    "glasses4_t7": {
        "on_missing": (
            "What happens when the dataset or a recording lacks a channel of this set. Only error "
            "is accepted; drop is refused because it would change a fixed set under the same name."
        ),
        "rereference": REREFERENCE_DOC,
        "mastoids": MASTOIDS_DOC,
        "channels": (
            "Fixed by this montage to F8, FT8, T7, TP7; leave null or give exactly that list, or "
            "use montage custom. The dataset must list its channel names before loading."
        ),
        "expect_n": "Fixed to 4 by this montage; leave null or give 4. Any other value is refused.",
        "expect_names": "Not used by this montage, so it must stay null; any list is refused.",
    },
    "t7tp7": {
        "on_missing": (
            "What happens when the dataset or a recording lacks T7 or TP7. Only error is accepted; "
            "drop is refused because it would change a fixed set under the same name."
        ),
        "rereference": REREFERENCE_DOC,
        "mastoids": MASTOIDS_DOC,
        "channels": (
            "Fixed by this montage to T7, TP7; leave null or give exactly that list, or use "
            "montage custom. The dataset must list its channel names before loading."
        ),
        "expect_n": "Fixed to 2 by this montage; leave null or give 2. Any other value is refused.",
        "expect_names": "Not used by this montage, so it must stay null; any list is refused.",
    },
    "ten_twenty_19": {
        "on_missing": (
            "What happens when the dataset or a recording lacks one of the 19 channels. Only error "
            "is accepted; drop is refused because it would change a fixed set under the same name."
        ),
        "rereference": REREFERENCE_DOC,
        "mastoids": MASTOIDS_DOC,
        "channels": (
            "Fixed by this montage to FP1, FP2, F7, F3, FZ, F4, F8, T7, C3, CZ, C4, T8, P7, P3, "
            "PZ, P4, P8, O1, O2; leave null or give exactly that list. The dataset must list its "
            "channel names before loading."
        ),
        "expect_n": "Fixed to 19 by this montage; leave null or give 19. Any other value is refused.",
        "expect_names": "Not used by this montage, so it must stay null; any list is refused.",
    },
}

NAMED_MONTAGE_CHOICE_DOCS: dict[str, dict[str, dict[str, str]]] = {
    "all62": {
        "on_missing": {
            "error": "Accepted; no channel can be missing because every recording channel is requested.",
            "drop": "Accepted but has no effect here, since every recording channel is requested.",
        },
        "rereference": REREFERENCE_CHOICE_DOCS,
    },
    "all_channels": {
        "on_missing": {
            "error": "Accepted; no channel can be missing because every recording channel is requested.",
            "drop": "Accepted but has no effect here, since every recording channel is requested.",
        },
        "rereference": REREFERENCE_CHOICE_DOCS,
    },
    "glasses4": {
        "on_missing": {
            "error": "The spec is refused, or loading fails, when any of the four channels is missing.",
            "drop": "Refused for this fixed set; use montage custom with on_missing drop instead.",
        },
        "rereference": REREFERENCE_CHOICE_DOCS,
    },
    "glasses4_t7": {
        "on_missing": {
            "error": "The spec is refused, or loading fails, when any of the four channels is missing.",
            "drop": "Refused for this fixed set; use montage custom with on_missing drop instead.",
        },
        "rereference": REREFERENCE_CHOICE_DOCS,
    },
    "t7tp7": {
        "on_missing": {
            "error": "The spec is refused, or loading fails, when T7 or TP7 is missing.",
            "drop": "Refused for this fixed set; use montage custom with on_missing drop instead.",
        },
        "rereference": REREFERENCE_CHOICE_DOCS,
    },
    "ten_twenty_19": {
        "on_missing": {
            "error": "The spec is refused, or loading fails, when any of the 19 channels is missing.",
            "drop": "Refused for this fixed set; use montage custom with on_missing drop instead.",
        },
        "rereference": REREFERENCE_CHOICE_DOCS,
    },
}


def _upper_list(names: list[Any]) -> list[str]:
    """Mastoid names upper-cased; anything but a non-empty string is refused rather than turned into one."""
    odd = [name for name in names if not isinstance(name, str) or not name]
    if odd:
        raise TypeError(f"mastoids must be channel names (non-empty strings), got {odd!r}")
    return [name.upper() for name in names]


def _named(montage_id: str) -> None:
    fixed = NAMED_MONTAGES[montage_id]
    fixed_channels = list(fixed["channels"]) if fixed["channels"] is not None else None
    fixed_names = list(fixed["expect_names"]) if fixed["expect_names"] is not None else None

    def canonical(params: dict[str, Any]) -> dict[str, Any]:
        for key, value in (("channels", fixed_channels), ("expect_n", fixed["expect_n"]), ("expect_names", fixed_names)):
            if params.get(key) not in (None, value):
                raise ValueError(
                    f"montage '{montage_id}' fixes {key} to {value}; use montage 'custom' for a different selection"
                )
        if fixed_channels is not None and params["on_missing"] == "drop":
            raise ValueError(
                f"montage '{montage_id}' is a fixed set, and dropping a missing channel would make it a different "
                "set under the same name; use montage 'custom' with on_missing: drop"
            )
        return {
            **params,
            "channels": fixed_channels,
            "expect_n": fixed["expect_n"],
            "expect_names": fixed_names,
            "mastoids": _upper_list(params["mastoids"]),
        }

    def factory(
        on_missing: str = "error",
        rereference: str = "none",
        channels: list[str] | None = None,
        expect_n: int | None = None,
        expect_names: list[str] | None = None,
        mastoids: list[str] | tuple[str, ...] = DEFAULT_MASTOIDS,
    ) -> Montage:
        return Montage(
            channels=fixed["channels"],
            on_missing=on_missing,
            expect_n=fixed["expect_n"],
            rereference=rereference,
            montage_id=montage_id,
            expect_names=fixed["expect_names"],
            mastoids=mastoids,
        )

    register(
        "montage",
        montage_id,
        defaults={
            "on_missing": "error",
            "rereference": "none",
            "channels": None,
            "expect_n": None,
            "expect_names": None,
            "mastoids": list(DEFAULT_MASTOIDS),
        },
        types={
            "channels": (list, NoneType),
            "expect_n": (int, NoneType),
            "expect_names": (list, NoneType),
            "mastoids": (list,),
        },
        choices={"on_missing": ON_MISSING, "rereference": REREFERENCE},
        canonical=canonical,
        causal=True,
        fold_safe=True,
        legacy={"mastoids": list(DEFAULT_MASTOIDS)},
        doc=f"montage {montage_id}",
        docs=NAMED_MONTAGE_DOCS[montage_id],
        choice_docs=NAMED_MONTAGE_CHOICE_DOCS[montage_id],
    )(factory)


for _montage_id in NAMED_MONTAGES:
    _named(_montage_id)


def _custom_canonical(params: dict[str, Any]) -> dict[str, Any]:
    channels = [str(c).upper() for c in params["channels"]]
    if not channels:
        raise ValueError("montage 'custom' requires a non-empty channels list")
    return {**params, "channels": channels, "mastoids": _upper_list(params["mastoids"])}


CUSTOM_DOCS: dict[str, str] = {
    "channels": (
        "Channels to keep, in the order written; names are upper-cased. The list must be "
        "non-empty and must not repeat a channel, so the empty default is refused. The dataset "
        "must list its channel names before loading."
    ),
    "on_missing": (
        "Policy when the dataset or a recording lacks a listed channel. With drop the present "
        "channels are kept and the dropped ones are recorded in the montage metadata; zero "
        "remaining channels always fails."
    ),
    "rereference": REREFERENCE_DOC,
    "mastoids": MASTOIDS_DOC,
    "expect_n": (
        "Number of channels the selection must yield; the spec is refused, or loading fails, "
        "on any other count. Must be at least 1. Null means no count check."
    ),
}

CUSTOM_CHOICE_DOCS: dict[str, dict[Any, str]] = {
    "on_missing": {
        "error": "The spec is refused, or loading fails, when any listed channel is missing.",
        "drop": (
            "Missing channels are skipped and recorded as dropped; fails only if no listed channel "
            "is present."
        ),
    },
    "rereference": REREFERENCE_CHOICE_DOCS,
}


@register(
    "montage",
    "custom",
    defaults={
        "channels": [],
        "on_missing": "error",
        "rereference": "none",
        "expect_n": None,
        "mastoids": list(DEFAULT_MASTOIDS),
    },
    types={"channels": (list,), "expect_n": (int, NoneType), "mastoids": (list,)},
    choices={"on_missing": ON_MISSING, "rereference": REREFERENCE},
    canonical=_custom_canonical,
    causal=True,
    fold_safe=True,
    legacy={"mastoids": list(DEFAULT_MASTOIDS)},
    docs=CUSTOM_DOCS,
    choice_docs=CUSTOM_CHOICE_DOCS,
)
def _custom(
    channels: list[str],
    on_missing: str = "error",
    rereference: str = "none",
    expect_n: int | None = None,
    mastoids: list[str] | tuple[str, ...] = DEFAULT_MASTOIDS,
) -> Montage:
    """A channel list written out in the spec."""
    return Montage(
        channels=channels,
        on_missing=on_missing,
        expect_n=expect_n,
        rereference=rereference,
        montage_id="custom",
        mastoids=mastoids,
    )
