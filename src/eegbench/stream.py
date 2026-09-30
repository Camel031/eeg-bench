"""The order a causal step sees, and where that step is allowed to reset.

Every causal transform is defined relative to a streaming order. In the old
code that order lived in a per-script `STREAM[k]` dictionary rebuilt from a
`RandomState` in fifteen different files; here it is built once from the
spec's controls and handed to every transform, so a run cannot end up with a
filter running on one order and a baseline running on another.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from eegbench.epochs import EpochIndex

RESET_POLICIES = ("per_session", "per_trial")


@dataclass(frozen=True)
class StreamLayout:
    """A streaming order over the rows of one epoch index."""

    index: EpochIndex
    order: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "order", np.asarray(self.order, dtype=np.int64))
        n = self.index.n_epochs
        if self.order.shape != (n,) or not np.array_equal(np.sort(self.order), np.arange(n)):
            raise ValueError(
                f"stream order must be a permutation of all {n} rows, "
                f"got {len(self.order)} value(s)"
            )
        recording = self.index.recording_key()[self.order]
        boundaries = np.flatnonzero(np.diff(recording)) + 1
        seen = recording[np.concatenate([[0], boundaries])]
        if len(np.unique(seen)) != len(seen):
            raise ValueError(
                "stream order interleaves rows from different recordings; a stream is "
                "one recording, so every recording's rows must be contiguous"
            )

    @classmethod
    def natural(cls, index: EpochIndex) -> "StreamLayout":
        """Recording by recording, trial by trial, in time order."""
        keys = np.stack(
            [index.recording_key(), index.trial_id, index.onset_sec, np.arange(index.n_epochs)]
        )
        order = np.lexsort(keys[::-1])
        return cls(index=index, order=order)

    @classmethod
    def from_order(cls, index: EpochIndex, order: Sequence[int] | np.ndarray) -> "StreamLayout":
        return cls(index=index, order=np.asarray(order, dtype=np.int64))

    def restrict(self, rows: Sequence[int] | np.ndarray) -> "StreamLayout":
        """The layout of index.select(rows): the kept rows, streamed in the order this layout streams them.

        rows must be sorted and distinct, the way the fold-fitted runner takes
        them, so row i of the restricted index is rows[i]. Dropping rows keeps
        each recording's rows contiguous, so the result is a valid layout.
        """
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1 or (len(rows) > 1 and np.any(np.diff(rows) <= 0)):
            raise ValueError("restrict takes sorted, distinct row indices")
        if len(rows) and (rows[0] < 0 or rows[-1] >= self.index.n_epochs):
            raise ValueError(f"restrict got rows outside the layout's {self.index.n_epochs} rows")
        kept = self.order[np.isin(self.order, rows)]
        return StreamLayout(index=self.index.select(rows), order=np.searchsorted(rows, kept))

    @property
    def recordings(self) -> np.ndarray:
        return np.unique(self.index.recording_key())

    @property
    def n_recordings(self) -> int:
        return int(len(self.recordings))

    def stream_rows(self, recording: int) -> np.ndarray:
        """Row indices of one recording, in streaming order."""
        table = self.__dict__.get("_stream_rows")
        if table is None:
            keyed = self.index.recording_key()[self.order]
            boundaries = np.flatnonzero(np.diff(keyed)) + 1
            table = {
                int(block[0]): rows
                for block, rows in zip(np.split(keyed, boundaries), np.split(self.order, boundaries))
            }
            self.__dict__["_stream_rows"] = table
        return table[int(recording)]

    def segments(self, reset: str) -> list[np.ndarray]:
        """Row indices per segment; a causal step restarts at each segment."""
        if reset not in RESET_POLICIES:
            raise ValueError(
                f"unknown reset policy '{reset}'; supported policies are: "
                f"{', '.join(RESET_POLICIES)}"
            )
        segments: list[np.ndarray] = []
        for recording in self.recordings:
            rows = self.stream_rows(int(recording))
            if reset == "per_session":
                segments.append(rows)
                continue
            trials = self.index.trial_id[rows]
            cuts = np.flatnonzero(np.diff(trials)) + 1
            segments.extend(np.split(rows, cuts))
        return segments
