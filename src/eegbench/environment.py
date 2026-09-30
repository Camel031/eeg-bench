"""What code and which packages produced a run.

These go into the reproducibility tier of every fingerprint. They never block
a comparison, but a comparison between runs produced by different code or
different package versions says so, because a numerical difference between
them may come from there rather than from the axis under test.

The source digest covers every Python file in the package, so it moves even
when nobody bumped the version number and even when the repository has no
commits.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
import platform
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from eegbench.logs import get_logger


@lru_cache(maxsize=1)
def source_digest() -> str:
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


@lru_cache(maxsize=1)
def versions() -> dict[str, str | None]:
    """Package versions; torch, an optional extra, is null when it is not installed (see optional_version)."""
    import numpy
    import scipy
    import sklearn
    import yaml

    from eegbench import __version__

    return {
        "eegbench": __version__,
        "eegbench_source": source_digest(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyyaml": yaml.__version__,
        "torch": optional_version("torch", "torch"),
    }


def optional_version(module: str, distribution: str) -> str | None:
    """The installed version of an optional package, or None when it cannot be found.

    The version is read from the package metadata, which does not import the
    package: importing torch takes over a second, and every resolved spec asks
    for these versions whether or not it uses torch. Only a package that can be
    found but carries no metadata is imported to read its __version__.
    Installed is therefore not the same as importable: a broken installation
    that has metadata but fails to import is still recorded with its version.
    For torch that can only happen in a run that does not use it, because a
    spec naming a torch estimator imports torch when it is resolved and is
    refused there when the import fails. A package that is found, carries no
    metadata and fails to import (or declares no __version__) is recorded as
    None too, the value of a missing package, so the failure is logged as a
    warning naming the package and the error, to tell the two apart.
    """
    if importlib.util.find_spec(module) is None:
        return None
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        return str(importlib.import_module(module).__version__)
    except (ImportError, OSError, AttributeError) as error:
        get_logger("environment").warning(
            "package %s is present but its version cannot be read (%s: %s); the record gives its version as null, "
            "as for a package that is not installed",
            module, type(error).__name__, error,
        )
        return None


def hardware() -> dict[str, str | int | None]:
    """Recorded with a result, never hashed: hardware is not part of the question."""
    return {
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "system": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count(),
    }


def factory_source_digest(factory: Callable[..., Any]) -> str | None:
    """Where a component's code lives: "eegbench" for a built-in, a source digest otherwise, None if unknown.

    The eegbench source digest already covers built-in components. A component
    registered from a lone module is covered by the digest of that file. One
    registered from inside a package, a namespace package included, is covered
    by the digest of every Python file of its top-level package, so an edit to
    a helper it imports from a sibling module moves the digest too. Code
    imported from outside that package is not covered; its version is the
    user's to pin.
    """
    try:
        source = inspect.getsourcefile(factory)
    except TypeError:
        return None
    if source is None:
        return None
    path = Path(source).resolve()
    if Path(__file__).resolve().parent in path.parents:
        return "eegbench"
    try:
        return _closure_digest(factory, path)
    except OSError:
        return None


def _closure_digest(factory: Callable[..., Any], path: Path) -> str:
    """The file alone, or every Python file of the top-level package the factory's module belongs to.

    The package is found from the module's name, not from __init__.py files, so a namespace package
    (a directory without one) is covered as well.
    """
    module = inspect.getmodule(factory)
    name = getattr(module, "__name__", "") or ""
    roots: list[Path] = []
    if module is not None and ("." in name or hasattr(module, "__path__")):
        package = sys.modules.get(name.split(".", 1)[0])
        roots = sorted({Path(entry).resolve() for entry in (getattr(package, "__path__", None) or [])})
    if not roots:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    digest = hashlib.sha256()
    for root, member in sorted((root, member) for root in roots for member in root.rglob("*.py")):
        if "__pycache__" in member.parts:
            continue
        digest.update(f"{root.name}/{member.relative_to(root).as_posix()}".encode("utf-8"))
        digest.update(b"\0")
        digest.update(member.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]
