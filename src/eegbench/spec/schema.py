"""Declared fields of the sections that are not components.

Every such section declares its fields, types, ranges and choices here. An
undeclared key is refused, and so is a value outside its range: a bootstrap of
zero draws, a significance level of 1.5, or a seed listed twice would all
produce a record that looks fine and means nothing.
"""
from __future__ import annotations

import copy
import re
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

MANIFEST_DIGEST_PATTERN = r"[0-9a-f]{24}"
"""The form of datasets.base.manifest_digest: the first 24 hexadecimal characters of a sha256."""

SEED_POLICIES = ("explicit", "daily", "paper")
"""Values of seeds.policy; spec.resolve holds the seeds daily and paper fill in."""


def check_seed(label: str, value: int) -> int:
    """A seed from 0 to 2**32 - 1, the range every generator this system seeds accepts."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= SEED_MAX:
        raise SpecError(f"{label} must be an integer from 0 to {SEED_MAX}, got {value!r}")
    return value


@dataclass(frozen=True)
class FieldSpec:
    """One declared field: default, accepted types, and the checks its value must pass.

    pattern is a regular expression a string value must match whole, described
    by pattern_doc in the refusal. omitted_at_default leaves the field out of
    the resolved section when it holds its default, so adding such a field does
    not change the resolved spec, or the keys, of specs that do not set it.
    """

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
    pattern: str | None = None
    pattern_doc: str = ""
    omitted_at_default: bool = False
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
                "estimator uses only the first (smallest) seed; a stochastic one given a single seed is "
                "warned under seeds.policy explicit. Left out, seeds.policy may fill it."
            ),
        ),
        "control": FieldSpec(
            None, (list, NoneType), items=(int,), unique_items=True, min_items=1, seed_items=True,
            doc=(
                "Seeds for controls that draw random numbers. A streaming-order control repeats the "
                "representation and every fold per seed; each control arm draws once per seed, and with "
                "arms only the main folds run once. Null means none, refused when such a control is on; "
                "unused seeds are warned. Integers 0 to 2**32 - 1, once each. seeds.policy may fill it."
            ),
        ),
        "pair": FieldSpec(
            None, (list, NoneType), items=(int,), unique_items=True, min_items=1, seed_items=True,
            omitted_at_default=True,
            doc=(
                "Pair seeds of a verification task with pairs: sampled, required there; each draws its own "
                "pairs from the fold's rows alone, so every scorer and control seed sees the same pairs, and "
                "writes its own fold records. Unused seeds are warned. Kept in the resolved spec only when "
                "set. Integers 0 to 2**32 - 1, once each."
            ),
        ),
        "policy": FieldSpec(
            "explicit", (str,), choices=SEED_POLICIES, omitted_at_default=True,
            doc=(
                "Fills a seeds.model or seeds.control list the spec does not write, while resolving, and saves "
                "the filled list, so a saved spec is never filled again. A written list wins; the plan warns "
                "when it differs from what the policy gives now. A control may not hold its own seed then. Kept "
                "in the resolved spec only when not explicit."
            ),
            choice_docs={
                "explicit": "Fills nothing: seeds.model defaults to [42] and seeds.control to none.",
                "daily": (
                    "Model seeds from 42: one for a deterministic estimator, else its declared daily budget (5 "
                    "unless it declares seed_budget). Control seeds 11 to 17 when an enabled control draws random "
                    "numbers."
                ),
                "paper": (
                    "Model seeds from 42: one for a deterministic estimator, else its declared paper budget (20 "
                    "unless it declares seed_budget). Control seeds 11 to 20 when an enabled control draws random "
                    "numbers."
                ),
            },
        ),
    },
    "execution": {
        "n_jobs": FieldSpec(
            -1, (int,), low=-1, forbidden=(0,),
            doc=(
                "Number of parallel jobs handed to the estimator for fitting; -1 means all processors. "
                "Must be -1 or a positive integer (0 is refused). The built-in random_forest passes it "
                "to scikit-learn, which parallelizes fit and predict over the trees; eegnet and dgcnn "
                "use it as torch's thread count, and -1 keeps torch's own default."
            ),
        ),
        "device": FieldSpec(
            "cpu", (str,),
            doc=(
                "Device name handed to the estimator in the fold metadata. eegnet and dgcnn run on cpu "
                "or cuda and refuse any other name, or cuda where torch sees no CUDA device, while the "
                "run is planned; the other built-in estimators ignore it. It is a tier 3 field."
            ),
        ),
        "num_workers": FieldSpec(
            0, (int,), low=0,
            doc=(
                "Number of DataLoader worker processes the torch estimators (eegnet, dgcnn) start to "
                "feed training batches, handed to them in the fold metadata; 0 loads them in the fitting "
                "process. The batch order does not depend on it. At least 0. The service refuses a spec "
                "that sets it. It is a tier 3 field."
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
        "expected_data_manifest": FieldSpec(
            None, (str, NoneType), pattern=MANIFEST_DIGEST_PATTERN,
            pattern_doc="24 lowercase hexadecimal characters, the data manifest eegbench check prints",
            omitted_at_default=True,
            doc=(
                "Data manifest the run expects: the 24 lowercase hexadecimal characters eegbench check prints. "
                "Planning refuses data with another manifest before any recording is read. Null checks nothing. "
                "Not part of the fingerprint, and kept in the resolved spec only when set. Under hash_cache the "
                "manifest comes from cached checksums."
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
                "the 5, 50 and 95 percent quantiles are recorded. Null skips it. The verification and "
                "identification tasks refuse it."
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
                    doc=(
                        "Value the effect is measured from. For the regression task chance is 0 under pearson and, "
                        "under mae, the error of predicting every unit as its fold's median training target."
                    ),
                    choice_docs={
                        "chance": (
                            "Uses the task's chance level: 1 over the class count (present classes under balanced "
                            "accuracy), 0.5 for verification, k over the gallery size for identification, or "
                            "regression's."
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
                "(verification, regression under mae)."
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
    resolved = {}
    for name, spec in schema.items():
        value = _resolve_field(f"{section}.{name}", spec, given.get(name, _MISSING))
        if spec.omitted_at_default and value == spec.default:
            continue
        resolved[name] = value
    return resolved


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
    if spec.pattern is not None and isinstance(out, str) and re.fullmatch(spec.pattern, out) is None:
        raise SpecError(f"{label} must be {spec.pattern_doc or f'a string matching {spec.pattern}'}, got {out!r}")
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
