"""What a dataset adapter owes the rest of the system.

`capabilities` answers the questions a protocol, task or estimator asks during
negotiation, cheaply enough to run before any data is loaded, and describes
the subset the spec selects rather than everything on disk: subjects, session
ids, trial ids, the shortest trial, the epoch length.

`manifest` lists every file the selection reads, with a content checksum, one
row per recording. The runner computes it before loading, so the data manifest
is in the record's fingerprint before the run starts: the record's file name,
the sweep's resume check and the feature cache key all see the data, and the
comparison engine refuses two runs on different data. Each recording the
adapter then yields carries its own manifest row, and the runner checks that
the two agree.

`iter_recordings` yields one recording at a time and accepts subject and
session filters. Filtering must not change what a recording contains, so a
waveform re-read for one fold is identical to what the full pass saw.

`identity_fields` names the manifest fields that identify a recording's
content (a checksum, or the parameters that generate it); the plan refuses a
manifest row in which any of them is empty.

Checksums go through the adapter's `hash_cache`. By default each adapter
instance keeps an in-memory cache and every plan builds a new adapter, so a
file is hashed once per plan and run and hashed again by a later plan. A
persistent cache (execution.hash_cache) remembers checksums across runs
against path, size, modification time, file id and st_ctime; on Windows an
edit in place that keeps size and modification time defeats it, so it is off
unless asked for.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol, runtime_checkable

import numpy as np

from eegbench.cache import HashCache
from eegbench.capabilities import Capabilities
from eegbench.epochs import EpochSet, concat_indexes
from eegbench.errors import MissingDataError
from eegbench.spec.fingerprint import digest


@runtime_checkable
class DatasetAdapter(Protocol):
    """Raw recordings to the unified epoch representation."""

    id: str
    hash_cache: HashCache
    identity_fields: tuple[str, ...]

    def capabilities(self, root: Path | None) -> Capabilities: ...

    def manifest(self, root: Path | None) -> list[dict[str, Any]]: ...

    def iter_recordings(
        self,
        root: Path | None,
        subjects: Iterable[int] | None = None,
        sessions: Iterable[int] | None = None,
    ) -> Iterator[EpochSet]: ...

    def load(self, root: Path | None) -> EpochSet: ...


def file_sha256(path: Path, cache: HashCache | None = None) -> str:
    """Checksum of a data file, through the given hash cache when there is one."""
    return (cache or HashCache(None)).sha256(Path(path))


def recording_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row["subject_id"]), int(row["session_id"])


def manifest_digest(recordings: list[dict[str, Any]]) -> str:
    """One hash for the data a run reads, independent of reading order."""
    rows = sorted(recordings, key=lambda row: (row.get("subject_id", 0), row.get("session_id", 0)))
    return digest(rows, length=24)


def missing_data(root: Path | None, expected: str, dataset: str) -> MissingDataError:
    """One error shape for 'the data is not on this machine'."""
    return MissingDataError(
        f"dataset '{dataset}' needs {expected} under {root}, which does not exist. "
        "Point execution.data_roots at the directory that holds it, or pass --data-root "
        f"{dataset}=<path> on the command line."
    )


def concat_epoch_sets(parts: list[EpochSet]) -> EpochSet:
    """Stack per-recording epoch sets, merging recording metadata and shipped features.

    Useful for tests and small datasets. The runner does not use it: at SEED's
    size the waveform for every recording at once is about 15 GB, so the runner
    extracts features per recording and only ever holds one recording's waveform.
    """
    if not parts:
        raise ValueError("nothing to concatenate")
    first = parts[0]
    for part in parts[1:]:
        if part.ch_names != first.ch_names:
            raise ValueError("recordings disagree on channel names")
    meta: dict[str, Any] = {}
    recordings: list[dict[str, Any]] = []
    shipped: dict[str, dict[str, Any]] = {}
    for part in parts:
        for key, value in (part.dataset_meta or {}).items():
            if key == "recordings":
                recordings.extend(value)
            elif key == "precomputed_features":
                for name, payload in value.items():
                    entry = shipped.setdefault(name, {**payload, "x": []})
                    entry["x"].append(np.asarray(payload["x"]))
            else:
                meta[key] = value
    if recordings:
        meta["recordings"] = recordings
    if shipped:
        meta["precomputed_features"] = {
            name: {**payload, "x": np.concatenate(payload["x"])} for name, payload in shipped.items()
        }
    return EpochSet(
        index=concat_indexes([p.index for p in parts]),
        x=np.concatenate([p.x for p in parts]),
        ch_names=first.ch_names,
        dataset_meta=meta,
    )
