"""Caches that are allowed to exist because their keys cannot go stale.

Two caches, both living in execution.cache_dir and both keyed so that any
change that could alter their contents misses:

- HashCache remembers a data file's sha256 against its resolved path, size,
  modification time, file id (st_ino) and st_ctime, so a dataset is hashed once
  rather than on every run. On POSIX st_ctime moves on every write, including
  the one that restores a copied file's modification time, so an in-place edit
  misses. On Windows st_ctime is the creation time, so an edit in place that
  keeps size and modification time still defeats it. A persistent one is
  therefore used only when execution.hash_cache asks for it, and the plan warns
  when it does. Otherwise each adapter instance keeps an in-memory one, and
  every plan builds a new adapter, so a file is hashed once per plan and run
  and a later plan in the same process hashes it again.
- FeatureCache stores extracted features keyed by the dataset, montage and
  feature parameters, the data manifest (content checksums of every file
  read), the digest of the eegbench source and package versions, and the
  source digest of any of those three components registered from outside
  eegbench (its file, or every file of the package it lives in). Editing the
  extraction code, a parameter, or a data file therefore misses; editing code
  such a component imports from outside its own package does not. The key
  also names the entry format, FEATURE_CACHE_FORMAT, which moves whenever
  the stored columns change (format 2 added the stimulus_id and
  session_onset_sec index columns, format 3 the features' channel_kind and
  the index's regression target with its name), and an entry that lacks a
  column is read as a miss and computed again.

The design document asks for the cache key to be the fingerprint of all six
representation cells. Only the first three are cached here: baseline,
smoother and assembly depend on the control seed's streaming order, they are
cheap, and they are recomputed. See docs/design_deviations.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from eegbench.environment import versions
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel
from eegbench.logs import get_logger
from eegbench.spec.fingerprint import digest

log = get_logger("cache")

FEATURE_CACHE_FORMAT = 3
"""Version of the stored feature entry; part of the key, so entries in an older layout are never read."""


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


class HashCache:
    """sha256 of data files, remembered against path, size, mtime, file id and st_ctime."""

    def __init__(self, directory: Path | None) -> None:
        self.path = Path(directory) / "file_hashes.json" if directory else None
        self._entries: dict[str, str] = {}
        if self.path is not None and self.path.is_file():
            try:
                entries = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError) as error:
                entries = None
                log.warning("hash cache %s is unreadable (%s) and will be rebuilt", self.path, error)
            if isinstance(entries, dict) and all(isinstance(v, str) for v in entries.values()):
                self._entries = {str(k): v for k, v in entries.items()}
            elif entries is not None:
                log.warning("hash cache %s does not hold checksums and will be rebuilt", self.path)

    def sha256(self, file: Path) -> str:
        file = Path(file).resolve()
        stat = file.stat()
        key = f"{file}|{stat.st_size}|{stat.st_mtime_ns}|{stat.st_ino}|{stat.st_ctime_ns}"
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        value = _sha256(file)
        self._entries[key] = value
        if self.path is not None:
            try:
                atomic_write_bytes(self.path, json.dumps(self._entries, indent=0).encode("utf-8"))
            except OSError as error:
                log.warning("hash cache %s cannot be written (%s); checksums stay in memory", self.path, error)
                self.path = None
        return value


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


class FeatureCache:
    """Extracted features, keyed by everything that could change them."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = Path(directory) / "features" if directory else None

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def key(self, sections: Mapping[str, Any], manifest: str, sources: Mapping[str, str]) -> str:
        return digest(
            {
                "dataset": sections["dataset"],
                "montage": sections["montage"],
                "features": sections["features"],
                "data": manifest,
                "code": versions(),
                "components": dict(sources),
                "format": FEATURE_CACHE_FORMAT,
            },
            length=24,
        )

    def load(self, key: str) -> tuple[FeatureSet, dict[str, Any]] | None:
        if self.directory is None:
            return None
        arrays_path = self.directory / f"{key}.npz"
        meta_path = self.directory / f"{key}.json"
        if not (arrays_path.is_file() and meta_path.is_file()):
            return None
        try:
            return self._read(key, arrays_path, meta_path)
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as error:
            log.warning("feature cache entry %s is unreadable (%s); the features are computed again", key, error)
            return None

    def _read(self, key: str, arrays_path: Path, meta_path: Path) -> tuple[FeatureSet, dict[str, Any]]:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        extras = meta.get("extras") if isinstance(meta, dict) else None
        if not isinstance(extras, dict) or not isinstance(extras.get("montage"), dict):
            raise ValueError("the entry's metadata does not carry the montage record")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            index = EpochIndex(
                subject_id=arrays["subject_id"],
                session_id=arrays["session_id"],
                trial_id=arrays["trial_id"],
                label=arrays["label"],
                onset_sec=arrays["onset_sec"],
                label_level=LabelLevel(meta["label_level"]),
                fs=meta["fs"],
                label_names=tuple(meta["label_names"]),
                hop_sec=meta["hop_sec"],
                stimulus_id=arrays["stimulus_id"],
                session_onset_sec=arrays["session_onset_sec"],
                target=arrays["target"] if meta["target_name"] is not None else None,
                target_name=meta["target_name"],
            )
            features = FeatureSet(
                index=index,
                x=arrays["x"],
                ch_names=tuple(meta["ch_names"]),
                band_names=tuple(meta["band_names"]),
                channel_kind=meta["channel_kind"],
            )
        log.info("feature cache hit %s", key)
        return features, meta["extras"]

    def save(self, key: str, features: FeatureSet, extras: Mapping[str, Any]) -> None:
        if self.directory is None:
            return
        try:
            self._write(key, features, extras)
        except OSError as error:
            log.warning("feature cache entry %s could not be written (%s); the run goes on without it", key, error)

    def _write(self, key: str, features: FeatureSet, extras: Mapping[str, Any]) -> None:
        assert self.directory is not None
        self.directory.mkdir(parents=True, exist_ok=True)
        index = features.index
        temporary = self.directory / f"{key}.tmp{os.getpid()}.npz"
        target = {} if index.target is None else {"target": index.target}
        np.savez(
            temporary,
            x=features.x,
            subject_id=index.subject_id,
            session_id=index.session_id,
            trial_id=index.trial_id,
            label=index.label,
            onset_sec=index.onset_sec,
            stimulus_id=index.stimulus_id,
            session_onset_sec=index.session_onset_sec,
            **target,
        )
        os.replace(temporary, self.directory / f"{key}.npz")
        meta = {
            "label_level": index.label_level.value,
            "fs": index.fs,
            "label_names": list(index.label_names),
            "hop_sec": index.hop_sec,
            "ch_names": list(features.ch_names),
            "band_names": list(features.band_names),
            "channel_kind": features.channel_kind,
            "target_name": index.target_name,
            "extras": dict(extras),
        }
        atomic_write_bytes(self.directory / f"{key}.json", json.dumps(meta).encode("utf-8"))
        log.info("feature cache stored %s", key)
