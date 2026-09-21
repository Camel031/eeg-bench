"""Declared fields of the sections that are not components.

Every such section declares its fields, types, ranges and choices here. An
undeclared key is refused, and so is a value outside its range: a bootstrap of
zero draws, a significance level of 1.5, or a seed listed twice would all
produce a record that looks fine and means nothing.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

from eegbench.errors import SpecError
from eegbench.values import NoneType, coerce

REPRESENTATION_ORDER_DEFAULT = ["features", "smoother", "baseline", "assembly"]
"""The order the reference pipeline applies the representation steps in.

The design document's figure draws baseline before smoother; the pipeline this
system reproduces smooths first. A time-varying filter and a running mean do
not commute, so the order is a spec field rather than a fact about the code.
"""

_MISSING = object()

SEED_MAX = 2**32 - 1
"""The largest seed numpy's legacy generators accept; every seed here is passed to one."""


def check_seed(label: str, value: int) -> int:
    """A seed from 0 to 2**32 - 1, the range every generator this system seeds accepts."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= SEED_MAX:
        raise SpecError(f"{label} must be an integer from 0 to {SEED_MAX}, got {value!r}")
    return value


@dataclass(frozen=True)
class FieldSpec:
    """One declared field: default, accepted types, and the checks its value must pass."""

    default: Any
    types: tuple[type, ...]
    choices: tuple[Any, ...] | None = None
    children: Mapping[str, "FieldSpec"] | None = None
    items: tuple[type, ...] | None = None
    open_mapping: bool = False
    low: float | None = None
    high: float | None = None
    open_low: bool = False
    open_high: bool = False
    forbidden: tuple[Any, ...] = ()
    unique_items: bool = False
    min_items: int = 0
    seed_items: bool = False
    doc: str = ""
    choice_docs: Mapping[Any, str] | None = None

    def __post_init__(self) -> None:
        unknown = [value for value in (self.choice_docs or {}) if value not in (self.choices or ())]
        if unknown:
            raise ValueError(f"choice_docs describe value(s) {unknown} that the field does not offer")


PLAIN_SCHEMAS: dict[str, dict[str, FieldSpec]] = {
    "run": {
        "name": FieldSpec(
            "unnamed", (str,),
            doc=(
                "Label for the run; the saved record and run log file names use it, with characters "
                "other than letters, digits, - and _ replaced by _. It is a tier 3 field, so changing "
                "it leaves the experiment key unchanged. A sweep cannot vary it and gives every point "
                "the base spec's name, or sweep when the base sets none."
            ),
        ),
        "description": FieldSpec(
            None, (str, NoneType),
            doc=(
                "Free-text note kept in the record's spec and shown on the dashboard. Null means no "
                "description. It is a tier 3 field, so it does not change the experiment key."
            ),
        ),
    },
    "representation": {
        "order": FieldSpec(
            list(REPRESENTATION_ORDER_DEFAULT), (list,), items=(str,),
            doc=(
                "Order in which the representation steps transform the features before the design "
                "matrix is built. It must start with features, end with assembly, list smoother and "
                "baseline once each, and include contrasts exactly when the contrasts section is not "
                "none. It is a tier 2 field."
            ),
        ),
        "natural_order": FieldSpec(
            "trial_then_onset", (str,), choices=("trial_then_onset",),
            doc=(
                "Names the base order of epochs within a recording. The only accepted value is "
                "trial_then_onset, and no code outside the schema reads the field, so it is recorded "
                "in the fingerprint without changing the result."
            ),
            choice_docs={
                "trial_then_onset": "Epochs of each recording ordered by trial id, then by onset time.",
            },
        ),
    },
    "seeds": {
        "model": FieldSpec(
            [42], (list,), items=(int,), unique_items=True, min_items=1, seed_items=True,
            doc=(
                "Seeds passed to the estimator; every fold is fitted once per seed. Integers from 0 to "
                "2**32 - 1, each listed once, at least one, sorted on resolution. A deterministic "
                "estimator uses only the first (smallest) seed, and a stochastic one given a single "
                "seed gets a warning."
            ),
        ),
        "control": FieldSpec(
            None, (list, NoneType), items=(int,), unique_items=True, min_items=1, seed_items=True,
            doc=(
                "Seeds for enabled controls that draw random numbers; the representation and every "
                "fold are repeated once per control seed. Null means none, which is refused when such "
                "a control is enabled; a list with no such control is unused and warned about. "
                "Integers from 0 to 2**32 - 1, each once."
            ),
        ),
    },
    "execution": {
        "n_jobs": FieldSpec(
            -1, (int,), low=-1, forbidden=(0,),
            doc=(
                "Number of parallel jobs handed to the estimator for fitting; -1 means all processors. "
                "Must be -1 or a positive integer (0 is refused). The built-in random_forest passes it "
                "to scikit-learn, which parallelizes fit and predict over the trees."
            ),
        ),
        "device": FieldSpec(
            "cpu", (str,),
            doc=(
                "Device name handed to the estimator in the fold metadata. No built-in estimator reads "
                "it, so it only matters for externally registered estimators that use it. It is a tier "
                "3 field."
            ),
        ),
        "cache_dir": FieldSpec(
            None, (str, NoneType),
            doc=(
                "Directory for the feature cache and, when hash_cache is true, the persistent file "
                "checksum cache; a relative path is taken from the working directory. Null disables "
                "both, so features are extracted again on every run. A path that is a file is refused. "
                "Not part of the fingerprint."
            ),
        ),
        "results_dir": FieldSpec(
            None, (str, NoneType),
            doc=(
                "Directory where run and sweep save records and logs. A relative path is resolved "
                "against the folder of the spec or sweep file, and --results-dir overrides it. Null "
                "falls back to EEGBENCH_RESULTS_DIR, then ~/eegbench-runs. Not part of the fingerprint."
            ),
        ),
        "hash_cache": FieldSpec(
            False, (bool,),
            doc=(
                "When true, data file sha256 checksums are kept in execution.cache_dir across runs, "
                "keyed by path, size, modification time, file id and st_ctime, and planning warns that "
                "an in-place edit can go unnoticed on Windows; a null cache_dir is refused. When "
                "false, each plan hashes the files again."
            ),
        ),
        "data_roots": FieldSpec(
            {}, (dict,), open_mapping=True,
            doc=(
                "Mapping from dataset id to the directory holding that dataset, each path written as a "
                "string; only the entry for the spec's dataset is used. A --data-root DATASET=PATH on "
                "the command line overrides that entry. Not part of the fingerprint."
            ),
        ),
    },
    "comparability": {
        "tiers": FieldSpec(
            {}, (dict,), open_mapping=True,
            doc=(
                "Maps a field or section path to tier 1, 2 or 3 for every field under it: a tier 1 "
                "difference refuses a comparison, tier 2 is the axis under test, tier 3 is only "
                "recorded. Unknown paths are refused, comparability, environment, derived and data "
                "cannot move, and nothing tier 1 or 2 by default may move to tier 3."
            ),
        ),
    },
    "statistics": {
        "subject_bootstrap": FieldSpec(
            None,
            (dict, NoneType),
            children={
                "n": FieldSpec(
                    10000, (int,), low=1,
                    doc=(
                        "Number of subject resamples drawn for the interval; at least 1. Draws whose metric is "
                        "undefined are dropped from the interval and counted as undefined_draws."
                    ),
                ),
                "seed": FieldSpec(
                    0, (int,), low=0, high=SEED_MAX,
                    doc=(
                        "Seed of the numpy generator that draws the subject resamples, from 0 to 2**32 - 1. It "
                        "is a tier 3 field."
                    ),
                ),
                "confidence": FieldSpec(
                    0.95, (float,), low=0.0, high=1.0, open_low=True, open_high=True,
                    doc=(
                        "Coverage of the percentile interval, strictly between 0 and 1. For 0.95 the interval "
                        "runs from the 2.5th to the 97.5th percentile of the bootstrap values."
                    ),
                ),
            },
            doc=(
                "Percentile interval from resampling subjects with replacement on the stored "
                "predictions, with no refitting. Null skips it. Seeds, folds and fitted models stay "
                "fixed, so the interval is a lower bound on the uncertainty."
            ),
        ),
        "label_permutation_null": FieldSpec(
            None,
            (dict, NoneType),
            children={
                "n": FieldSpec(
                    1000, (int,), low=1,
                    doc=(
                        "Number of label permutations drawn; at least 1. The smallest P-value the test can "
                        "report is 1 over the number of finite draws plus 1."
                    ),
                ),
                "seed": FieldSpec(
                    0, (int,), low=0, high=SEED_MAX,
                    doc=(
                        "Seed of the numpy generator that draws the label permutations, from 0 to 2**32 - 1. "
                        "It is a tier 3 field."
                    ),
                ),
                "unit": FieldSpec(
                    "cell", (str,), choices=("cell", "subject_flip"),
                    doc=(
                        "What the permutation moves when building the null. It is a tier 1 field, so two runs "
                        "that both declare the null with different units are not compared."
                    ),
                    choice_docs={
                        "cell": (
                            "Permutes labels among label groups (trials for a trial-level label) within each "
                            "subject-session cell; refused for epoch, session or subject labels and for "
                            "session-mean scoring."
                        ),
                        "subject_flip": (
                            "Flips the binary label of each whole subject with probability 0.5; refused when the "
                            "task has more than two classes."
                        ),
                    },
                ),
            },
            doc=(
                "Permutation test on the stored predictions: labels are permuted n times without "
                "refitting, the metric is recomputed, and the P-value, its floor, the null mean and "
                "the 5, 50 and 95 percent quantiles are recorded. Null skips it. The verification task "
                "refuses it."
            ),
        ),
        "materiality": FieldSpec(
            None,
            (dict, NoneType),
            children={
                "minimum_effect": FieldSpec(
                    0.02, (float,), low=0.0,
                    doc=(
                        "Smallest effect, in the units of the task metric, that counts as material; must be at "
                        "least 0. An effect within 1e-12 below it still counts."
                    ),
                ),
                "reference": FieldSpec(
                    "chance", (str,), choices=("chance", "null_mean"),
                    doc="Value the effect is measured from.",
                    choice_docs={
                        "chance": (
                            "Uses the task's chance level: 1 over the number of classes (the classes present in "
                            "the labels when balanced accuracy counts present classes), or 0.5 for verification."
                        ),
                        "null_mean": (
                            "Uses the mean of the label permutation null; requires label_permutation_null to be "
                            "declared."
                        ),
                    },
                ),
            },
            doc=(
                "Declares the smallest effect over a reference that counts as material, and records "
                "the effect and whether it is material. Null skips it. The effect is observed minus "
                "reference when higher is better, reference minus observed when lower is better "
                "(verification)."
            ),
        ),
        "decision_rule": FieldSpec(
            None,
            (dict, NoneType),
            children={
                "alpha": FieldSpec(
                    0.05, (float,), low=0.0, high=1.0, open_low=True, open_high=True,
                    doc=(
                        "Significance level: the result counts as significant when the permutation P-value is "
                        "at most alpha. Strictly between 0 and 1. Without label_permutation_null, significance "
                        "is not tested."
                    ),
                ),
            },
            doc=(
                "Reports which pre-declared branch holds, such as significant and material, from the "
                "permutation P-value and materiality. Null skips it. If only one of two compared runs "
                "declares it, the numbers stay comparable and a note is added."
            ),
        ),
    },
}


def walk_plain_fields() -> Iterator[tuple[str, FieldSpec]]:
    """Every declared field of the plain sections as (dotted path, spec), a parent before its children."""
    for section, table in PLAIN_SCHEMAS.items():
        yield from _walk(section, table)


def _walk(prefix: str, table: Mapping[str, FieldSpec]) -> Iterator[tuple[str, FieldSpec]]:
    for name, spec in table.items():
        path = f"{prefix}.{name}"
        yield path, spec
        if spec.children:
            yield from _walk(path, spec.children)


def resolve_plain(section: str, given: Any) -> dict[str, Any]:
    schema = PLAIN_SCHEMAS[section]
    if given is None:
        given = {}
    if not isinstance(given, Mapping):
        raise SpecError(f"section '{section}' must be a mapping, got {type(given).__name__}")
    unknown = sorted(set(given) - set(schema))
    if unknown:
        raise SpecError(
            f"section '{section}' does not declare "
            f"{', '.join(f'{section}.{key}' for key in unknown)}; declared fields are: "
            f"{', '.join(sorted(schema))}"
        )
    return {
        name: _resolve_field(f"{section}.{name}", spec, given.get(name, _MISSING))
        for name, spec in schema.items()
    }


def schema_defaults(section: str) -> dict[str, Any]:
    return resolve_plain(section, {})


def _resolve_field(label: str, spec: FieldSpec, value: Any) -> Any:
    if value is _MISSING:
        value = copy.deepcopy(spec.default)
        if value is None:
            return None
    if spec.children is not None:
        if value is None:
            if NoneType in spec.types:
                return None
            raise SpecError(f"{label} may not be empty")
        if not isinstance(value, Mapping):
            raise SpecError(f"{label} must be a mapping, got {type(value).__name__}")
        unknown = sorted(set(value) - set(spec.children))
        if unknown:
            raise SpecError(
                f"{label} does not declare {', '.join(f'{label}.{key}' for key in unknown)}; "
                f"declared fields are: {', '.join(sorted(spec.children))}"
            )
        return {
            name: _resolve_field(f"{label}.{name}", child, value.get(name, _MISSING))
            for name, child in spec.children.items()
        }
    out = coerce(label, value, default=spec.default, types=spec.types, choices=spec.choices)
    if out is None:
        return None
    if spec.items is not None:
        out = [coerce(f"{label}[{position}]", item, types=spec.items) for position, item in enumerate(out)]
        if len(out) < spec.min_items:
            raise SpecError(f"{label} must list at least {spec.min_items} value(s)")
        if spec.unique_items and len(set(out)) != len(out):
            repeated = sorted({item for item in out if out.count(item) > 1})
            raise SpecError(f"{label} lists {repeated} more than once; every value may appear once")
        if spec.seed_items:
            # A seed list is a set: the runs it produces do not depend on the order it was written in.
            out = sorted(check_seed(f"{label}[{position}]", item) for position, item in enumerate(out))
    _check_range(label, spec, out)
    return out


def _check_range(label: str, spec: FieldSpec, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    if value in spec.forbidden:
        raise SpecError(f"{label} may not be {value!r}")
    if spec.low is not None and (value < spec.low or (spec.open_low and value == spec.low)):
        bound = ">" if spec.open_low else ">="
        raise SpecError(f"{label} must be {bound} {spec.low}, got {value!r}")
    if spec.high is not None and (value > spec.high or (spec.open_high and value == spec.high)):
        bound = "<" if spec.open_high else "<="
        raise SpecError(f"{label} must be {bound} {spec.high}, got {value!r}")
