"""Run specs: the single source of truth for what a run is.

A run is fully determined by its resolved spec. Nothing that moves a number is
allowed to live only in code, and every field of the resolved spec sits in a
declared tier so that the comparison engine can refuse a comparison instead of
printing a table that merely looks comparable.
"""
from eegbench.errors import SpecError
from eegbench.spec.compare import Comparison, compare, group_by_common_ground
from eegbench.spec.fingerprint import Fingerprint
from eegbench.spec.resolve import (
    COMPONENT_SECTIONS,
    DEFAULT_TIERS,
    ResolvedSpec,
    legacy_for_path,
    load_spec_file,
    read_spec_file,
    resolve_spec,
)

__all__ = [
    "COMPONENT_SECTIONS",
    "DEFAULT_TIERS",
    "Comparison",
    "Fingerprint",
    "ResolvedSpec",
    "SpecError",
    "compare",
    "group_by_common_ground",
    "legacy_for_path",
    "load_spec_file",
    "read_spec_file",
    "resolve_spec",
]
