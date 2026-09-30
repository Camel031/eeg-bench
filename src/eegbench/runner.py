"""Running a resolved spec.

The order of operations is the point of the whole design, so it is written
out once here rather than assembled differently in every script:

1. plan: build every component and negotiate, before any data is read: the
   protocol, task and estimator needs; the montage against the dataset's
   channel list; the features against its sampling rate and epoch length; the
   contrasts and the assembly against the band count and the hop; each
   representation step's plan_problems against the channels entering it (the
   electrodes the montage keeps, or the features' electrode pairs) and the band
   count entering the step; every step and a features-input estimator against
   the features' channel_kind; fold steps and the estimator against the
   design width; the estimator against the execution section
   (execution_problems); each control's application point (layout, labels,
   design or diagnostic, controls/base.py) and requirements, a design arm's
   match against the preprocessing steps among them; the statistics
   requests; and the declared-level shortcut check. The dataset's own
   warnings, an incomplete selection and order-dependent steps on pre-cut
   epochs become plan warnings. Then, on a skeleton of the dataset (one row
   per trial of every recording, each recording's own trials when the
   dataset lists them), the protocol splits and every control seed lays out
   its stream, so a stream that would carry test data into training
   features, a fold step whose fit the skeleton folds' groups already rule
   out (a leace concept the protocol holds constant), and a fold step that
   needs more training rows than a fold can have, are refused before loading
   too. Last, the plan computes the data manifest, so the record's
   fingerprint, and with it the record's file name, is known before the run
   starts, and refuses a manifest other than the one
   execution.expected_data_manifest pins.
2. features: read one recording at a time, check it against the manifest,
   select channels, extract features, refuse recordings that disagree on the
   montage; hit the feature cache when one is configured.
3. split once and check the actual folds for shortcuts, each control
   against the real index, and every draw of a labels arm against every fold
   (one integer label per training row, within the label codes and the
   label level), before any fold is fitted.
4. per control seed of the layout control (once when none draws a seed):
   build the streaming order, check it against the real index, apply the
   representation steps in the declared order, assemble the design matrix and
   check its width against the plan; run each diagnostic control on that
   design; then per model seed and per fold hand a FoldContext to the task,
   which runs the fold, once per pair seed when the task draws verification
   pairs (seeds.pair); then each control arm refits every fold once per draw
   (draw, fold, model seed), its records kept apart from the main ones.
   With a fold-fitted step (eegbench.fitting) the steps before it are applied
   to every row once per control seed, and then, fold by fold, the step is
   fitted on the fold's pool (folds with the same pool share one fit) and it
   and the steps after it are applied to the recordings the fold touches,
   assembled and checked, before the fold's model seeds and control arm draws
   run on that design; the records are put back in the order above.
5. summarise, compute the declared statistics, and return a record that holds
   everything needed to compare this run with another, the controls block
   included.
"""
from __future__ import annotations

import copy
import inspect
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

import numpy as np

from eegbench.cache import FeatureCache, HashCache
from eegbench.capabilities import Capabilities, require
from eegbench.context import FoldContext, WaveformSource, _fit_needs, planning_fold_problems
from eegbench.controls.base import (
    APPLICATION_POINTS,
    ARM_POINTS,
    ControlPlanContext,
    application_point,
    arm_seed_sequence,
    missing_methods,
)
from eegbench.datasets.base import manifest_digest, recording_key
from eegbench.environment import factory_source_digest
from eegbench.epochs import CHANNEL_KINDS, EpochIndex, FeatureSet, LabelLevel, concat_feature_sets
from eegbench.errors import CapabilityError, EegBenchRefusal, ShortcutBlocked
from eegbench.fitting import (
    TRAINING_SCOPES,
    RepresentationFit,
    empty_pool_message,
    fit_key,
    fit_scopes_of,
    fitted_digest,
    pool_rows,
    recording_label,
    recordings_of,
    touched_rows,
)
from eegbench.logs import get_logger
from eegbench.protocols.base import LEVEL_RANK, Fold, planning_skeleton
from eegbench.record import FoldRecord, ResultRecord, environment_snapshot, jsonable
from eegbench.registry import REGISTRY, Registry
from eegbench.representation.base import PlanContext
from eegbench.shortcuts import precheck, shortcut_report, split_ordering_controls
from eegbench.spec import COMPONENT_SECTIONS, ResolvedSpec
from eegbench.spec.fingerprint import Fingerprint, build_fingerprint, values_equal
from eegbench.spec.resolve import seed_policy_warnings, step_flags
from eegbench.statistics import compute_statistics, paired_runs_bootstrap
from eegbench.stream import StreamLayout

__all__ = ["Plan", "ShortcutBlocked", "execute", "plan", "run"]

log = get_logger("runner")
ProgressFn = Callable[[str], None]
EventFn = Callable[[Mapping[str, Any]], None]
"""A machine-readable progress hook, one mapping per event, each with an "event" key:

- ``{"event": "totals", "fold_runs_total": int}``, once, after the real split and before the first fold run.
- ``{"event": "fold_start", "fold": str, "model_seed": int, "control_seed": int | None}``, before each fold run;
  a control arm's fold run adds ``"control": str``, the control id, and its control_seed is the draw; a fold run
  of a task that draws verification pairs adds ``"pair_seed": int``.
- ``{"event": "fold_done"}``, after each fold run; the fold runs of an undefined control arm draw are not
  fitted and each gives ``{"event": "fold_done", "skipped": True}``, so the count still reaches the total.

The hook runs on the run's own time and must not raise: whatever it does with an event is its own problem.
"""
STATE_SCOPES = ("none", "trial", "recording")
CACHED_SECTIONS = ("dataset", "montage", "features")
STEP_SECTIONS = ("contrasts", "smoother", "baseline")
MAX_SKELETON_ROWS = 2_000_000
"""Above this many trials across recordings the planning skeleton is not built; the checks run after loading."""
MAX_SKELETON_CELLS = 20_000_000
"""Above this many rows times subjects the skeleton is not split either: a leave-one-subject-out split holds
nearly every row once per subject."""
DESIGN_WARNING_BYTES = 8_000_000_000
"""Above this estimated size of the three feature and design copies a run holds at once, the plan warns."""


@dataclass
class Plan:
    """Every component of a run, built and negotiated, before any data is read."""

    spec: ResolvedSpec
    registry: Registry
    root: Path | None
    capabilities: Capabilities
    dataset: Any
    montage: Any
    extractor: Any
    steps: dict[str, Any]
    assembler: Any
    protocol: Any
    task: Any
    estimator: Any
    preprocessing: list[Any]
    controls: dict[str, Any]
    model_seeds: tuple[int, ...]
    control_seeds: tuple[int | None, ...]
    manifest_rows: list[dict[str, Any]]
    fingerprint: Fingerprint
    expected_width: int | None = None
    min_training_rows: int | None = None
    warnings: list[str] = field(default_factory=list)
    channel_kind: str = "electrode"
    arm_seeds: tuple[int, ...] = ()
    """The draws of the control arms when no layout control draws a seed; with one, each control seed is a draw."""
    pair_seeds: tuple[int | None, ...] = (None,)
    """The seeds.pair values a task that draws verification pairs runs every fold and model seed once per;
    (None,) for every other task."""
    control_points: dict[str, str] = field(default_factory=dict)
    skeleton_split: bool = False
    """Whether the planning skeleton was split, so each control's fold_warnings already ran on its folds."""
    fitted_sections: tuple[str, ...] = ()
    """The sections whose step is fold-fitted, in representation order; at most one is accepted."""
    suffix_start: int | None = None
    """The position in representation.order of the fold-fitted step; None runs the representation once."""
    fit_scopes: dict[str, list[str]] = field(default_factory=dict)
    train_side_causal: dict[str, bool | None] = field(default_factory=dict)
    """For a fold-fitted step that reads the sides, the causal verdict of its train side (not in the fingerprint)."""

    def stream_components(self) -> dict[str, Any]:
        """The steps applied along the stream, by section name."""
        return _stream_components(self.extractor, self.steps, self.assembler)


def plan(
    spec: ResolvedSpec,
    *,
    data_roots: Mapping[str, str | Path] | None = None,
    registry: Registry | None = None,
) -> Plan:
    registry = registry or REGISTRY
    dataset = _build(registry, spec, "dataset")
    montage = _build(registry, spec, "montage")
    extractor = _build(registry, spec, "features")
    steps = {section: _build(registry, spec, section) for section in STEP_SECTIONS}
    assembler = _build(registry, spec, "assembly")
    protocol = _build(registry, spec, "protocol")
    task = _build(registry, spec, "task")
    estimator = _build(registry, spec, "model")
    preprocessing = [
        registry.build("fold_step", step["id"], {k: v for k, v in step.items() if k != "id"})
        for step in spec.sections["preprocessing"]
    ]
    controls = {cid: registry.build("control", cid, params) for cid, params in spec.section("controls").items()}
    components = _stream_components(extractor, steps, assembler)

    execution = spec.section("execution")
    root = _data_root(spec, dataset.id, data_roots)
    problems: list[str] = []
    warnings: list[str] = []
    cache_dir = Path(execution["cache_dir"]) if execution["cache_dir"] else None
    if cache_dir is not None and cache_dir.exists() and not cache_dir.is_dir():
        problems.append(f"execution.cache_dir {cache_dir} is a file, not a directory")
    if execution["hash_cache"]:
        if execution["cache_dir"]:
            dataset.hash_cache = HashCache(Path(execution["cache_dir"]))
            warnings.append(
                "data checksums come from a persistent cache keyed by file path, size, modification time, file id "
                "and st_ctime (the creation time on Windows); loading re-hashes what it reads and refuses a changed "
                "file, but a sweep can skip on the cached checksum and features taken from the feature cache are not "
                "re-read, so on Windows an edit in place that kept size and modification time could reuse old results"
            )
        else:
            problems.append("execution.hash_cache keeps checksums in execution.cache_dir, which is not set")

    capabilities = dataset.capabilities(root)
    problems += protocol.check_capabilities(capabilities)
    problems += task.check_capabilities(capabilities, protocol, estimator)
    problems += _call(montage, "problems", capabilities)
    for name, component in components.items():
        try:
            _state_scope(component)
        except CapabilityError as error:
            problems.append(str(error))
    for component in (extractor, steps["smoother"], steps["baseline"]):
        problems += _call(component, "problems", capabilities)
    n_bands = extractor.n_bands(capabilities) if hasattr(extractor, "n_bands") else None
    problems += _call(steps["contrasts"], "problems", capabilities, n_bands)
    assembled_bands = _bands_after(steps["contrasts"], n_bands)
    problems += _call(assembler, "problems", capabilities, assembled_bands)
    if n_bands is None and _uses_contrasts(steps["contrasts"], assembler):
        problems.append(
            f"features '{extractor.id}' does not declare n_bands, so the band count the contrasts need cannot be "
            "checked before loading; give the component an n_bands(capabilities) method"
        )
    problems += _plan_context_problems(
        spec.section("representation")["order"], montage, extractor, steps, assembler, capabilities, n_bands
    )
    channel_kind = str(getattr(extractor, "channel_kind", "electrode"))
    problems += _channel_kind_problems(channel_kind, extractor, steps, assembler, estimator)
    if not getattr(extractor, "band_contrasts_ok", True) and _uses_contrasts(steps["contrasts"], assembler):
        problems.append(
            f"features '{extractor.id}' does not take band contrasts (band_contrasts_ok is false): the "
            "differences between its streams are not meaningful features, so the contrasts step must be none "
            "and the assembly must list no band_contrasts"
        )
    problems += _reference_arm_problems(extractor, steps, assembler, estimator)
    expected_width, width_reason = _expected_width(montage, extractor, assembler, capabilities, assembled_bands)
    if expected_width is None:
        warnings.append(f"the design width cannot be computed before loading ({width_reason}), so it is not checked")
    # Each fold step is checked against the width it receives; a step without output_width, or one that
    # returns None, leaves the width unknown to the steps and the estimator after it.
    step_width = expected_width
    step_widths: list[int | None] = []
    for step in preprocessing:
        step_widths.append(step_width)
        problems += _call(step, "problems", step_width)
        step_width = step.output_width(step_width) if callable(getattr(step, "output_width", None)) else None
    problems += _call(estimator, "problems", capabilities, step_width, getattr(task, "n_classes", None))
    problems += _call(estimator, "execution_problems", execution)
    problems += _scope_problems(protocol, {"features": extractor, **steps})
    written_control_seeds = tuple(int(s) for s in spec.section("seeds")["control"] or ())
    seeded = {cid for cid in controls if registry.get("control", cid).uses_seed}
    problems += _control_problems(
        controls,
        ControlPlanContext(
            capabilities=capabilities, control_seeds=written_control_seeds, protocol=protocol, task=task,
            estimator=estimator, preprocessing=tuple(preprocessing), step_widths=tuple(step_widths),
            expected_width=expected_width,
        ),
        seeded,
    )
    input_kind = getattr(estimator, "input_kind", "design")
    if getattr(estimator, "needs_inner_split", False):
        if not getattr(protocol, "supports_inner_split", False):
            problems.append(
                f"estimator '{estimator.id}' needs an inner split and protocol '{protocol.id}' does not provide one"
            )
        else:
            problems += _call(protocol, "inner_split_problems", capabilities)
    if preprocessing and input_kind != "design":
        problems.append(
            f"preprocessing steps take the flat design matrix, but estimator '{estimator.id}' reads {input_kind}"
        )
    if task.family == "scorer" and hasattr(protocol, "training_subjects") and not protocol.training_subjects:
        if preprocessing:
            problems.append(
                f"preprocessing steps are fitted on training subjects, and protocol '{protocol.id}' has none; give "
                "it training_subjects disjoint from the gallery"
            )
        if getattr(estimator, "needs_training_subjects", False):
            problems.append(
                f"estimator '{estimator.id}' learns from training subjects, and protocol '{protocol.id}' has none; "
                "give it training_subjects disjoint from the gallery"
            )
    statistics = spec.section("statistics")
    # A task that fits the continuous target rather than the class labels (regression) is checked at its level.
    class_labels = bool(getattr(task, "uses_class_labels", True))
    checked_level = capabilities.label_level
    if not class_labels and capabilities.target_level is not None:
        checked_level = capabilities.target_level
    if statistics["label_permutation_null"]:
        problems += task.permutation_problems(statistics["label_permutation_null"]["unit"], checked_level)
    if (statistics["materiality"] or {}).get("reference") == "null_mean" and not statistics["label_permutation_null"]:
        problems.append("statistics.materiality.reference null_mean needs statistics.label_permutation_null")
    written_pair_seeds = spec.section("seeds").get("pair")
    uses_pair_seeds = bool(getattr(task, "uses_pair_seeds", False))
    if uses_pair_seeds and not written_pair_seeds:
        problems.append(f"task '{task.id}' draws its pairs with pair seeds and needs seeds.pair")
    fitted = _fold_fitted_flags(registry, spec)
    problems += _fold_fitted_problems(fitted, steps, protocol, task, estimator, controls)
    problems += _waveform_chain_problems(extractor, steps, assembler, estimator, fitted)
    require(problems, "this spec")

    report = precheck(
        checked_level, protocol.grouping_level(), task_family=task.family, protocol_id=protocol.id,
        test_group_level=getattr(protocol, "test_group_level", None), class_labels=class_labels,
    )
    if report.blocking:
        raise ShortcutBlocked(report.explain())

    if capabilities.extras.get("synthetic"):
        warnings.append("this run used the synthetic adapter: it exercises the pipeline and says nothing about EEG")
    if capabilities.extras.get("incomplete_subjects"):
        warnings.append(_incomplete_warning(capabilities.extras["incomplete_subjects"]))
    warnings += [str(warning) for warning in capabilities.extras.get("warnings", ())]
    if capabilities.extras.get("precut_epochs"):
        warnings += _precut_warnings(components)
    if capabilities.extras.get("stream_gaps"):
        warnings += _stream_gap_warnings(components)
    for control in controls.values():
        warnings += _call(control, "plan_warnings", capabilities, protocol)
    warnings += _call(extractor, "plan_warnings", capabilities, montage)
    warnings += _fold_fitted_warnings(fitted, steps, protocol, capabilities)
    if not class_labels:
        warnings += _label_step_warnings(preprocessing, task, capabilities)
    size_warning = _design_size_warning(capabilities, expected_width)
    if size_warning:
        warnings.append(size_warning)
    if (
        protocol.grouping_level() is LabelLevel.SESSION
        and not capabilities.cross_day
        and not capabilities.extras.get("synthetic")
    ):
        warnings.append(
            "the dataset's sessions were not recorded on different days, so a cross-session result here is not a "
            "cross-day result"
        )

    seeds = spec.section("seeds")
    model_seeds = tuple(int(s) for s in seeds["model"])
    # Under a filling seeds.policy the policy chose the seed count, so a single seed is not warned; a list that
    # differs from what the policy gives now is.
    explicit_seeds = seeds.get("policy", "explicit") == "explicit"
    warnings += seed_policy_warnings(seeds, estimator, bool(seeded))
    if not getattr(estimator, "is_stochastic", False):
        if len(model_seeds) > 1:
            warnings.append(
                f"estimator '{estimator.id}' is deterministic, so only the first model seed "
                f"({model_seeds[0]}) is used; the others would repeat the same numbers"
            )
        model_seeds = model_seeds[:1]
    elif len(model_seeds) == 1 and explicit_seeds:
        warnings.append(
            f"estimator '{estimator.id}' declares itself stochastic but only one model seed is given, so the "
            "reported number carries no measure of how much it moves with the seed; pin one seed deliberately "
            "to reproduce a historical number, otherwise give several"
        )
    # Every fold and model seed runs once per pair seed, each run drawing its own verification pairs.
    pair_seeds: tuple[int | None, ...] = (
        tuple(int(s) for s in written_pair_seeds) if uses_pair_seeds else (None,)
    )
    if written_pair_seeds and not uses_pair_seeds:
        warnings.append(
            f"seeds.pair is given but task '{task.id}' draws no pairs with it (only verification with pairs: "
            "sampled does), so it is unused"
        )
    # The main run repeats per control seed only for a layout control that draws one; a control arm draws once
    # per seed, beside that seed's main run, or, without such a layout control, beside the one main run.
    # Every control declares a known point by now (_control_problems); a point declared as a str subclass, such
    # as a str Enum member, is recorded as the plain name it equals, and execute reads the points from here.
    control_points = {
        cid: next(point for point in APPLICATION_POINTS if point == application_point(control))
        for cid, control in controls.items()
    }
    layout_seeded = [cid for cid in seeded if control_points[cid] == "layout"]
    arms = [cid for cid in controls if control_points[cid] in ARM_POINTS]
    if layout_seeded:
        control_seeds: tuple[int | None, ...] = tuple(int(s) for s in seeds["control"])
    else:
        control_seeds = (None,)
    arm_seeds = tuple(int(s) for s in seeds["control"] or ()) if arms else ()
    if seeds["control"] and not seeded:
        warnings.append("seeds.control is given but no enabled control draws random numbers; it is unused")
    if arms and not layout_seeded:
        warnings.append(
            f"control arm(s) {', '.join(arms)} run beside the main run: the main folds run once (no enabled control "
            f"sets the streaming order with a seed), and seeds.control gives the {len(arm_seeds)} draw(s) of each arm, "
            "every fold refitted once per draw"
        )
    warnings += _unseen_layout_warnings(layout_seeded, controls, components)
    # An arm draws once per seeds.control value, whether or not a layout control draws them too.
    n_draws = len(seeds["control"] or ())
    for cid in arms:
        warnings += _call(controls[cid], "draw_warnings", n_draws)

    skeleton_skipped = _skeleton_too_large(capabilities)
    if skeleton_skipped:
        warnings.append(f"{skeleton_skipped}, so the stream-leak, empty-fold and training-row checks run only after loading")
    min_training_rows, skeleton_split = _skeleton_checks(
        protocol, task, components, controls, preprocessing, capabilities, control_seeds, expected_width, warnings,
        fitted={section: (steps[section], flags["fit_scopes"]) for section, flags in fitted.items()},
    )

    manifest_rows = dataset.manifest(root)
    require(
        _manifest_problems(manifest_rows, tuple(getattr(dataset, "identity_fields", ()) or ())),
        "the dataset adapter's manifest",
    )
    _check_manifest_pin(execution.get("expected_data_manifest"), manifest_rows, root)
    return Plan(
        spec=spec, registry=registry, root=root, capabilities=capabilities, dataset=dataset, montage=montage,
        extractor=extractor, steps=steps, assembler=assembler, protocol=protocol, task=task,
        estimator=estimator, preprocessing=preprocessing, controls=controls, model_seeds=model_seeds,
        control_seeds=control_seeds, manifest_rows=manifest_rows,
        fingerprint=_record_fingerprint(spec, manifest_rows), expected_width=expected_width,
        min_training_rows=min_training_rows, warnings=warnings, channel_kind=channel_kind,
        arm_seeds=arm_seeds, pair_seeds=pair_seeds, control_points=control_points, skeleton_split=skeleton_split,
        fitted_sections=tuple(fitted),
        suffix_start=(
            min(list(spec.section("representation")["order"]).index(section) for section in fitted) if fitted else None
        ),
        fit_scopes={section: list(flags["fit_scopes"]) for section, flags in fitted.items()},
        train_side_causal={
            section: flags["nested"]["train"]["causal"]
            for section, flags in fitted.items()
            if getattr(steps[section], "reads_sides", False) and "train" in flags["nested"]
        },
    )


def run(
    spec: ResolvedSpec,
    *,
    data_roots: Mapping[str, str | Path] | None = None,
    registry: Registry | None = None,
    on_progress: ProgressFn | None = None,
) -> ResultRecord:
    return execute(plan(spec, data_roots=data_roots, registry=registry), on_progress=on_progress)


def execute(p: Plan, *, on_progress: ProgressFn | None = None, on_event: EventFn | None = None) -> ResultRecord:
    """Run the plan. `on_progress` receives a line a person reads; `on_event` the mappings EventFn describes."""
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stages = {"features": 0.0, "representation": 0.0, "folds": 0.0, "statistics": 0.0}

    def progress(message: str) -> None:
        log.info(message)
        if on_progress is not None:
            on_progress(message)

    def event(**fields: Any) -> None:
        if on_event is not None:
            on_event(fields)

    spec = p.spec
    warnings = list(p.warnings)
    components = p.stream_components()
    clock = time.perf_counter()
    features, montage_meta = _features(p, progress, warnings)
    if features.channel_kind != p.channel_kind:
        raise CapabilityError(
            f"features '{p.extractor.id}' declares channel_kind '{p.channel_kind}' but produced "
            f"'{features.channel_kind}', so the plan checked its steps against the wrong channels"
        )
    index = p.task.prepare_index(features.index)
    features = replace(features, index=index)
    stages["features"] = time.perf_counter() - clock
    dropped = {key: meta["dropped"] for key, meta in montage_meta.items() if meta.get("dropped")}
    if dropped:
        warnings.append(f"the montage dropped channels in {len(dropped)} recording(s): {dict(list(dropped.items())[:4])}")

    progress("splitting")
    split = p.protocol.split(index)
    breaking, keeping = split_ordering_controls(p.controls)
    report = shortcut_report(
        index,
        split.folds,
        positional_controls=breaking,
        order_keeping_controls=keeping,
        stream_steps=[
            f"{name} '{component.id}'"
            for name, component in components.items()
            if _state_scope(component) == "recording"
        ],
        positional_steps=[
            f"{name} '{component.id}'"
            for name, component in components.items()
            if getattr(component, "positional", False)
        ],
        repeated_stimuli=p.capabilities.repeated_stimuli,
        task_family=p.task.family,
        class_labels=bool(getattr(p.task, "uses_class_labels", True)),
        target_level=p.capabilities.target_level,
    )
    if report.blocking:
        raise ShortcutBlocked(report.explain())
    warnings.extend(split.notes)
    warnings.extend(report.warnings)
    control_problems: list[str] = []
    for control in p.controls.values():
        control_problems += _call(control, "check_index", index)
    require(control_problems, "the enabled controls")
    if not p.skeleton_split:
        for control in p.controls.values():
            warnings += _call(control, "fold_warnings", index, split.folds)
    arms = {cid: control for cid, control in p.controls.items() if p.control_points[cid] in ARM_POINTS}
    diagnostics = {cid: control for cid, control in p.controls.items() if p.control_points[cid] == "diagnostic"}
    label_runs = _label_level_runs(index) if any(p.control_points[cid] == "labels" for cid in arms) else None
    replaced = _design_arm_positions(arms, p.preprocessing)
    if arms or diagnostics:
        stages["controls"] = 0.0
    if p.fitted_sections:
        # The real folds' pools, checked before anything is fitted, as the skeleton's were.
        empty, pool_problems = _fold_pool_problems(
            {section: (p.steps[section], p.fit_scopes.get(section, [])) for section in p.fitted_sections},
            p.task, index, split.folds,
        )
        if empty:
            raise CapabilityError("; ".join(empty[:5]) + (f"; and {len(empty) - 5} more" if len(empty) > 5 else ""))
        require(pool_problems, "the fold-fitted step")

    def arm_draws(control_seed: int | None) -> tuple[int, ...]:
        # With a layout control that draws a seed, each control seed's main run gets that seed's draw.
        return (int(control_seed),) if control_seed is not None else p.arm_seeds

    fold_runs = len(split.folds) * len(p.model_seeds) * len(p.pair_seeds)
    arm_runs = sum(len(arm_draws(seed)) for seed in p.control_seeds) * len(arms)
    event(event="totals", fold_runs_total=fold_runs * (len(p.control_seeds) + arm_runs))

    waveforms = None
    if getattr(p.estimator, "input_kind", "design") == "waveform":
        waveforms = WaveformSource(p.dataset, p.montage, p.root, index, planned_rows=p.manifest_rows)
    execution = spec.section("execution")
    usage: dict[str, int] = {"inner_split": 0}
    records: list[FoldRecord] = []
    stream_orders: dict[str, Any] = {}
    design_columns = 0
    diagnosed: dict[str, dict[str, Any]] = {cid: {} for cid in diagnostics}
    arm_state: dict[str, dict[str, list[Any]]] = {
        cid: {"draws": [], "undefined_draws": [], "folds": []} for cid in arms
    }

    def fit_fold(
        fold: Fold,
        fold_index: EpochIndex,
        design: Any,
        represented: FeatureSet,
        model_seed: int,
        control_seed: int | None,
        preprocessing: Sequence[Any],
        control_id: str | None = None,
        local_rows: np.ndarray | None = None,
        representation: Mapping[str, Any] | None = None,
    ) -> list[FoldRecord]:
        """One fold run per pair seed (one run when the task draws no verification pairs), in pair seed order."""
        records_of_fold = []
        for pair_seed in p.pair_seeds:
            paired = "" if pair_seed is None else f" pair seed {pair_seed}"
            pair_field = {"pair_seed": pair_seed} if pair_seed is not None else {}
            if control_id is None:
                progress(f"fold {fold.fold_id} control seed {control_seed} model seed {model_seed}{paired}")
                event(
                    event="fold_start", fold=fold.fold_id, model_seed=model_seed, control_seed=control_seed,
                    **pair_field,
                )
            else:
                progress(
                    f"control {control_id} draw {control_seed} fold {fold.fold_id} model seed {model_seed}{paired}"
                )
                event(
                    event="fold_start", fold=fold.fold_id, model_seed=model_seed, control_seed=control_seed,
                    control=control_id, **pair_field,
                )
            context = FoldContext(
                fold=fold, index=fold_index, design=design, features=represented, estimator=p.estimator,
                protocol=p.protocol, model_seed=model_seed, control_seed=control_seed, waveforms=waveforms,
                preprocessing=preprocessing, n_jobs=int(execution["n_jobs"]), device=str(execution["device"]),
                usage=usage, num_workers=int(execution["num_workers"]), local_rows=local_rows, pair_seed=pair_seed,
            )
            record = p.task.run_fold(context)
            if representation:
                record.representation = copy.deepcopy(dict(representation))
            event(event="fold_done")
            records_of_fold.append(record)
        return records_of_fold

    def arm_labels(cid: str, control: Any, draw: int) -> list[np.ndarray | None] | None:
        """A draw's training labels per fold (None per fold unless the arm applies at labels), None if undefined.

        Each fold's labels are checked against the fold, the label codes and the
        dataset's label level here; execute asks every draw once, before any
        fold of the main run is fitted, so a malformed arm is refused then.
        """
        assigned: list[np.ndarray | None] = [None] * len(split.folds)
        if p.control_points[cid] == "labels":
            assigned = [
                _arm_training_labels(cid, control, index, fold, draw, position, p.task)
                for position, fold in enumerate(split.folds)
            ]
            if any(labels is None for labels in assigned):
                return None
            for fold, labels in zip(split.folds, assigned):
                _check_arm_label_level(cid, index, fold, labels, label_runs)
        return assigned

    def arm_fold_inputs(
        cid: str, control: Any, draw: int, position: int, fold: Fold, labels: np.ndarray | None
    ) -> tuple[EpochIndex, Sequence[Any]]:
        """The index and the preprocessing steps one fold of a control arm draw runs with."""
        fold_index = index if labels is None else _arm_index(cid, index, fold, labels)
        steps: Sequence[Any] = p.preprocessing
        if p.control_points[cid] == "design":
            at = replaced[cid]
            steps = list(p.preprocessing)
            steps[at] = control.fold_step(p.preprocessing[at], arm_seed_sequence(draw, cid, position))
        return fold_index, steps

    def run_arm(
        cid: str, control: Any, draw: int, assigned: list[np.ndarray | None], design: Any, represented: FeatureSet
    ) -> list[FoldRecord]:
        """One defined draw of a control arm over every fold (fold, then model seed), given its labels per fold."""
        arm_records = []
        for position, fold in enumerate(split.folds):
            fold_index, steps = arm_fold_inputs(cid, control, draw, position, fold, assigned[position])
            for model_seed in p.model_seeds:
                arm_records.extend(
                    fit_fold(fold, fold_index, design, represented, model_seed, draw, steps, control_id=cid)
                )
        return arm_records

    def run_fold_fitted(control_seed: int | None, layout: StreamLayout) -> int:
        """One control seed's folds when a step is fold-fitted: fold by fold, the records put back in order.

        The steps before the fold-fitted one run once over every row; each fold
        then gets its own representation from that step on (_fold_representation),
        its model seeds, and each control arm draw's fit of it. Main records are
        returned to (model seed, fold) order and each arm's to (draw, fold,
        model seed), as without a fold-fitted step. Returns the design width.
        """
        clock = time.perf_counter()
        order = list(spec.section("representation")["order"])
        prefix = features
        for name in order[1:p.suffix_start]:
            if name in p.steps:
                prefix = p.steps[name].apply(prefix, layout)
        stages["representation"] += time.perf_counter() - clock
        drawn: dict[str, list[tuple[int, list[np.ndarray | None]]]] = {cid: [] for cid in arms}
        for cid, control in arms.items():
            for draw in arm_draws(control_seed):
                arm_state[cid]["draws"].append(int(draw))
                assigned = labels_of_draw.pop((cid, int(draw)))
                if assigned is None:
                    # An undefined draw fits none of its fold runs; each is counted done, so the total is reached.
                    arm_state[cid]["undefined_draws"].append(int(draw))
                    for _ in range(fold_runs):
                        event(event="fold_done", skipped=True)
                else:
                    drawn[cid].append((int(draw), assigned))
        fits: dict[Any, tuple[Any, dict[str, Any]]] = {}
        main: list[list[FoldRecord]] = [[] for _ in p.model_seeds]
        arm_folds: dict[tuple[str, int], list[list[FoldRecord]]] = {
            (cid, draw): [[] for _ in split.folds] for cid in arms for draw, _ in drawn[cid]
        }
        width: int | None = None
        for position, fold in enumerate(split.folds):
            clock = time.perf_counter()
            rows, design, represented, entry = _fold_representation(p, prefix, layout, fold, control_seed, fits)
            _check_fold_design(p, design, fold, control_seed)
            if width is not None and design.n_columns != width:
                raise ValueError(
                    f"fold {fold.fold_id} was represented with {design.n_columns} columns and an earlier fold with "
                    f"{width}; a fold-fitted step must not change the design width from fold to fold"
                )
            width = design.n_columns
            stages["representation"] += time.perf_counter() - clock
            clock = time.perf_counter()
            for slot, model_seed in enumerate(p.model_seeds):
                main[slot].extend(fit_fold(
                    fold, index, design, represented, model_seed, control_seed, p.preprocessing,
                    local_rows=rows, representation=entry,
                ))
            stages["folds"] += time.perf_counter() - clock
            clock = time.perf_counter()
            for cid, control in arms.items():
                for draw, assigned in drawn[cid]:
                    fold_index, steps = arm_fold_inputs(cid, control, draw, position, fold, assigned[position])
                    for model_seed in p.model_seeds:
                        arm_folds[(cid, draw)][position].extend(fit_fold(
                            fold, fold_index, design, represented, model_seed, draw, steps, control_id=cid,
                            local_rows=rows, representation=entry,
                        ))
            if arms:
                stages["controls"] += time.perf_counter() - clock
        for slot_records in main:
            records.extend(slot_records)
        for cid in arms:
            for draw, _ in drawn[cid]:
                for fold_records in arm_folds[(cid, draw)]:
                    arm_state[cid]["folds"].extend(fold_records)
        return int(width or 0)

    # Every draw of every control arm gets its training labels, each asked once and checked against every fold,
    # before any fold of the main run is fitted, so a malformed arm is refused before the main run's compute is
    # spent. A draw's labels are held until its control seed runs it (None for an undefined draw).
    clock = time.perf_counter()
    labels_of_draw: dict[tuple[str, int], list[np.ndarray | None] | None] = {
        (cid, int(draw)): arm_labels(cid, control, int(draw))
        for control_seed in p.control_seeds
        for cid, control in arms.items()
        for draw in arm_draws(control_seed)
    }
    if arms:
        stages["controls"] += time.perf_counter() - clock
    for control_seed in p.control_seeds:
        clock = time.perf_counter()
        layout = _layout(p.controls, index, control_seed)
        stream_orders[str(control_seed)] = _realised_orders(index, layout)
        leak = _stream_leak(p.protocol, components, index, split.folds, layout)
        if leak is not None:
            raise ShortcutBlocked(leak)
        if p.suffix_start is not None:
            design_columns = run_fold_fitted(control_seed, layout)
            continue
        represented = features
        for name in spec.section("representation")["order"]:
            if name in p.steps:
                represented = p.steps[name].apply(represented, layout)
        design = p.assembler.assemble(represented, layout)
        design_columns = design.n_columns
        _check_fold_design(p, design, None, control_seed)
        stages["representation"] += time.perf_counter() - clock
        clock = time.perf_counter()
        for cid, control in diagnostics.items():
            progress(f"control {cid} control seed {control_seed}")
            result = control.diagnose(design, index, int(execution["n_jobs"]))
            diagnosed[cid][str(control_seed)] = jsonable(dict(result))
        if diagnostics:
            stages["controls"] += time.perf_counter() - clock
        clock = time.perf_counter()
        for model_seed in p.model_seeds:
            for fold in split.folds:
                records.extend(
                    fit_fold(fold, index, design, represented, model_seed, control_seed, p.preprocessing)
                )
        stages["folds"] += time.perf_counter() - clock
        clock = time.perf_counter()
        for cid, control in arms.items():
            for draw in arm_draws(control_seed):
                arm_state[cid]["draws"].append(int(draw))
                assigned = labels_of_draw.pop((cid, int(draw)))
                if assigned is None:
                    # An undefined draw fits none of its fold runs; each is counted done, so the total is reached.
                    arm_state[cid]["undefined_draws"].append(int(draw))
                    for _ in range(fold_runs):
                        event(event="fold_done", skipped=True)
                else:
                    arm_state[cid]["folds"].extend(run_arm(cid, control, int(draw), assigned, design, represented))
        if arms:
            stages["controls"] += time.perf_counter() - clock
    if getattr(p.estimator, "needs_inner_split", False) and usage["inner_split"] == 0:
        warnings.append(
            f"estimator '{p.estimator.id}' declares needs_inner_split but never asked for the inner split; "
            "either it does not need one or its fit ignores the split it was offered"
        )

    clock = time.perf_counter()
    summary = p.task.summarise(records)
    warnings.extend(summary.get("warnings", []))
    progress("computing statistics")
    statistics = compute_statistics(records, p.task, spec.section("statistics"), summary.get("value"))
    if "not_computed" in statistics:
        warnings.append(statistics["not_computed"])
    stages["statistics"] = time.perf_counter() - clock

    clock = time.perf_counter()
    controls_block: dict[str, Any] = {}
    for cid, control in diagnostics.items():
        shared = dict(control.diagnostic_fields(index)) if callable(getattr(control, "diagnostic_fields", None)) else {}
        controls_block[cid] = {
            **jsonable(shared), "application_point": "diagnostic", "per_control_seed": diagnosed[cid],
        }
    bootstrap = spec.section("statistics").get("subject_bootstrap") or {}
    layout_seeded = p.control_seeds != (None,)
    for cid, control in arms.items():
        state = arm_state[cid]
        arm_folds = state["folds"]
        extra = dict(control.record_fields(arm_folds)) if callable(getattr(control, "record_fields", None)) else {}
        # An arm run (draw, model seed) is paired with the main run of the same model seed and, when a layout
        # control draws a seed, of the control seed that was that draw.
        pairs = [
            (run_key, (run_key[0] if layout_seeded else None, run_key[1]))
            for run_key in dict.fromkeys((int(fold.control_seed), int(fold.seed)) for fold in arm_folds)
        ]
        paired = paired_runs_bootstrap(
            p.task, records, arm_folds, pairs, n=bootstrap.get("n"), seed=bootstrap.get("seed"),
            confidence=bootstrap.get("confidence"),
        )
        # An undefined draw fitted nothing, so it has no pair; it is listed, in draw order, with no value.
        undefined = {"primary": None, "arm": None, "primary_minus_arm": None}
        paired["per_draw"] = {str(d): paired["per_draw"].get(str(d), dict(undefined)) for d in state["draws"]}
        if callable(getattr(control, "paired_fields", None)):
            extra.update(control.paired_fields(paired, bool(p.task.higher_is_better)))
        controls_block[cid] = {
            **extra,
            "application_point": p.control_points[cid],
            "draws": state["draws"],
            "undefined_draws": state["undefined_draws"],
            "summary": p.task.summarise(arm_folds) if arm_folds else None,
            "paired": paired,
            "folds": arm_folds,
        }
        warnings.extend(f"control arm '{cid}': {warning}" for warning in extra.get("warnings", ()))
        if state["undefined_draws"]:
            warnings.append(
                f"control arm '{cid}' left draw(s) {state['undefined_draws']} undefined (it gave no training labels "
                f"for some fold), so none of their folds was fitted; the arm holds "
                f"{len(state['draws']) - len(state['undefined_draws'])} of {len(state['draws'])} draw(s)"
            )
    if arms:
        stages["controls"] += time.perf_counter() - clock

    all_test = np.concatenate([fold.test for fold in split.folds])
    derived = {
        "causal": spec.is_causal,
        "fold_safe": spec.is_fold_safe,
        "design_columns": int(design_columns),
        "design_columns_expected": p.expected_width,
        "min_training_rows_planned": p.min_training_rows,
        "n_epochs": int(index.n_epochs),
        "n_folds": len(split.folds),
        "coverage_fraction": p.task.coverage_fraction(index, all_test),
        "label_level": index.label_level.value,
        "label_names": list(index.label_names),
        "dataset": p.capabilities.describe(),
        "representation_order": list(spec.section("representation")["order"]),
        "state_scopes": {name: _state_scope(component) for name, component in components.items()},
        "task_family": p.task.family,
        "input_kind": getattr(p.estimator, "input_kind", "design"),
        "feature_channel_kind": features.channel_kind,
        "model_seeds": list(p.model_seeds),
        "control_seeds": list(p.control_seeds),
    }
    if p.pair_seeds != (None,):
        derived["pair_seeds"] = list(p.pair_seeds)
    seed_policy = spec.section("seeds").get("policy", "explicit")
    if seed_policy != "explicit":
        derived["seed_policy"] = seed_policy
    if getattr(p.extractor, "non_eeg_reference", False):
        derived["non_eeg_reference"] = True
    if index.target is not None:
        derived["target_name"] = index.target_name
        derived["target_level"] = p.capabilities.target_level.value if p.capabilities.target_level else None
    if p.controls:
        derived["control_points"] = dict(p.control_points)
    if arms:
        derived["arm_seeds"] = list(p.arm_seeds)
    if p.fitted_sections:
        derived["fold_fitted_steps"] = list(p.fitted_sections)
        derived["fit_scopes"] = {section: list(p.fit_scopes.get(section, [])) for section in p.fitted_sections}
    if p.train_side_causal:
        derived["train_side_causal"] = dict(p.train_side_causal)
    return ResultRecord(
        spec=spec.as_dict(),
        fingerprint=p.fingerprint.as_dict(),
        folds=records,
        summary=summary,
        statistics=statistics,
        derived=derived,
        environment=environment_snapshot({"data_root": str(p.root) if p.root else None}),
        warnings=tuple(warnings),
        stream_orders=stream_orders,
        data={
            "manifest": p.fingerprint.fields["data.manifest"],
            "checksum_source": "persistent_cache" if execution["hash_cache"] else "content",
            "recordings": p.manifest_rows,
            "montage": montage_meta,
        },
        timing={
            "started_utc": started_utc,
            "seconds": round(time.perf_counter() - started, 3),
            "stages": {name: round(seconds, 3) for name, seconds in stages.items()},
        },
        controls=controls_block,
    )


def _features(p: Plan, progress: ProgressFn, warnings: list[str]) -> tuple[FeatureSet, dict[str, Any]]:
    """Read and featurise one recording at a time, or reuse a cached result."""
    cache = FeatureCache(p.spec.section("execution")["cache_dir"])
    key = None
    if cache.enabled:
        sources = {
            name: factory_source_digest(p.registry.get(COMPONENT_SECTIONS[name], p.spec.component_id(name)).factory)
            for name in CACHED_SECTIONS
        }
        unknown = sorted(name for name, value in sources.items() if value is None)
        if unknown:
            warnings.append(
                f"the feature cache was not used: the source of the {', '.join(unknown)} component cannot be "
                "located, so a change to its code could not be detected"
            )
        else:
            key = cache.key(p.spec.sections, p.fingerprint.fields["data.manifest"], sources)
            hit = cache.load(key)
            if hit is not None:
                progress("features loaded from cache")
                features, extras = hit
                return features, extras["montage"]
    planned = {recording_key(row): row for row in p.manifest_rows}
    parts: list[FeatureSet] = []
    montage: dict[str, Any] = {}
    channels: tuple[str, ...] | None = None
    for epochs in p.dataset.iter_recordings(p.root):
        subject = int(epochs.index.subject_id[0])
        session = int(epochs.index.session_id[0])
        rows = list(epochs.dataset_meta.get("recordings", []))
        expected = planned.pop((subject, session), None)
        if expected is None or len(rows) != 1 or not values_equal(rows[0], expected):
            raise CapabilityError(
                f"subject {subject} session {session} does not match the data manifest computed before loading; "
                "the data changed after the run was planned, or the adapter's manifest and its recordings disagree"
            )
        label = f"s{subject:02d}_e{session}"
        progress(f"featurising subject {subject} session {session}")
        selected = p.montage.select(epochs)
        if channels is None:
            channels = selected.ch_names
        elif selected.ch_names != channels:
            raise CapabilityError(
                f"subject {subject} session {session} yields channels {list(selected.ch_names)} but the first "
                f"recording yielded {list(channels)}; recordings must agree on the montage"
            )
        montage[label] = selected.dataset_meta["montage"]
        parts.append(p.extractor.extract(selected))
    if not parts:
        raise CapabilityError("the dataset adapter yielded no recordings")
    if planned:
        raise CapabilityError(f"the data manifest lists recording(s) {sorted(planned)} that the adapter did not yield")
    features = concat_feature_sets(parts)
    if key is not None:
        cache.save(key, features, {"montage": montage})
    return features, montage


def _build(registry: Registry, spec: ResolvedSpec, section: str) -> Any:
    return registry.build(COMPONENT_SECTIONS[section], spec.component_id(section), spec.section(section))


def _call(component: Any, name: str, *args: Any) -> list[str]:
    method = getattr(component, name, None)
    return list(method(*args)) if callable(method) else []


def _stream_components(extractor: Any, steps: Mapping[str, Any], assembler: Any) -> dict[str, Any]:
    return {"features": extractor, **steps, "assembly": assembler}


def _state_scope(component: Any) -> str:
    """How far along the stream a step's output depends on earlier rows; undeclared means the whole recording."""
    scope = getattr(component, "state_scope", "recording")
    if scope not in STATE_SCOPES:
        raise CapabilityError(
            f"component '{getattr(component, 'id', component)}' declares state_scope {scope!r}; "
            f"use one of {', '.join(STATE_SCOPES)}"
        )
    return scope


def _bands_after(contrasts: Any, n_bands: int | None) -> int | None:
    if n_bands is None or not hasattr(contrasts, "n_bands_out"):
        return n_bands
    try:
        return int(contrasts.n_bands_out(n_bands))
    except EegBenchRefusal:
        return None


def _uses_contrasts(contrasts: Any, assembler: Any) -> bool:
    """Whether a contrasts step (any but none, such as bandrel) or the assembly's pairs need the band count."""
    step_pairs = (getattr(contrasts, "band_contrasts", None) or {}).get("pairs")
    assembly_pairs = (getattr(assembler, "band_contrasts", None) or {}).get("pairs")
    return bool(step_pairs) or bool(assembly_pairs) or getattr(contrasts, "id", "none") != "none"


def _plan_context_problems(
    order: Sequence[str],
    montage: Any,
    extractor: Any,
    steps: Mapping[str, Any],
    assembler: Any,
    capabilities: Capabilities,
    n_bands: int | None,
) -> list[str]:
    """Each representation step's plan_problems, given what it can know about its input before loading.

    The montage and the features see the electrodes the montage keeps. Every
    step after the features sees the features' output channels, named by the
    extractor's channel_names_out when it declares one (electrode pairs), and
    the extractor's channel_kind. The band count entering a step follows
    representation.order: the features' count, changed by the contrasts step
    for every step after it.
    """
    kept = montage.kept_channels(capabilities) if callable(getattr(montage, "kept_channels", None)) else None
    kept = tuple(kept) if kept is not None else None
    context = PlanContext(
        capabilities=capabilities,
        channels=kept,
        n_bands=None,
        features_id=str(extractor.id),
        reads_waveform=bool(getattr(extractor, "reads_waveform", True)),
    )
    problems = _call(montage, "plan_problems", context) + _call(extractor, "plan_problems", context)
    names_out = getattr(extractor, "channel_names_out", None)
    produced = names_out(kept) if callable(names_out) else kept
    context = replace(
        context,
        channels=tuple(produced) if produced is not None else None,
        channel_kind=str(getattr(extractor, "channel_kind", "electrode")),
    )
    bands = n_bands
    for name in order:
        if name == "features":
            continue
        step = assembler if name == "assembly" else steps[name]
        problems += _call(step, "plan_problems", replace(context, n_bands=bands))
        if name == "contrasts":
            bands = _bands_after(step, bands)
    return problems


def _channel_kind_problems(
    kind: str, extractor: Any, steps: Mapping[str, Any], assembler: Any, estimator: Any
) -> list[str]:
    """Steps, and a features-input estimator, that cannot take what the features put on the channel axis.

    A step that does not declare channel_kinds accepts electrodes only.
    """
    if kind not in CHANNEL_KINDS:
        return [
            f"features '{extractor.id}' declares channel_kind '{kind}'; use one of {', '.join(CHANNEL_KINDS)}"
        ]
    consumers = {**steps, "assembly": assembler}
    if getattr(estimator, "input_kind", "design") == "features":
        consumers["estimator"] = estimator
    described = {"electrode": "electrode channels", "pair": "electrode pairs"}
    problems = []
    for name, consumer in consumers.items():
        accepted = tuple(getattr(consumer, "channel_kinds", ("electrode",)))
        if kind not in accepted:
            problems.append(
                f"{name} '{consumer.id}' accepts {' and '.join(described.get(k, k) for k in accepted)} only, but "
                f"features '{extractor.id}' produces {described[kind]} (channel_kind {kind})"
            )
    return problems


def _expected_width(
    montage: Any, extractor: Any, assembler: Any, capabilities: Capabilities, n_bands: int | None
) -> tuple[int | None, str]:
    count = montage.expected_channel_count(capabilities) if hasattr(montage, "expected_channel_count") else None
    if count is None:
        return None, "the channel count is not known before loading"
    if callable(getattr(extractor, "n_channels_out", None)):
        count = int(extractor.n_channels_out(count))
    if n_bands is None:
        return None, "the band count is not known before loading"
    if not hasattr(assembler, "output_width"):
        return None, f"assembly '{assembler.id}' does not declare output_width"
    try:
        return int(assembler.output_width(count, n_bands)), ""
    except EegBenchRefusal as refusal:
        return None, str(refusal)


def _design_size_warning(capabilities: Capabilities, width: int | None) -> str | None:
    """A warning when the features, the represented features and the design together may not fit in memory.

    The estimate is trials times the longest trial's epochs times the design
    width times 8 bytes, times the three copies a run holds at once; it needs
    the recordings, the trial ids, the longest trial and the width declared
    before loading, and is skipped otherwise.
    """
    longest = capabilities.max_epochs_per_trial
    if width is None or not longest or not capabilities.recordings or not capabilities.trial_ids:
        return None
    trials = sum(len(ids) for _, _, ids in _skeleton_trials(capabilities))
    estimate = trials * int(longest) * int(width) * 8 * 3
    if estimate <= DESIGN_WARNING_BYTES:
        return None
    return (
        f"the design matrix and the feature copies it is built from are estimated at {estimate / 1e9:.3g} GB "
        f"({trials} trials x up to {longest} epochs x {width} columns x 8 bytes x 3 copies held at once), so the "
        "run may run out of memory; keep fewer channels, bands or lags"
    )


def _scope_problems(protocol: Any, components: Mapping[str, Any]) -> list[str]:
    if LEVEL_RANK[protocol.grouping_level()] <= LEVEL_RANK[LabelLevel.SESSION]:
        return []
    return [
        f"{name} '{step.id}' estimates over the whole recording, and protocol '{protocol.id}' puts parts of one "
        "recording on both sides of a fold, so the test trials would shape the training features; use a step "
        "that does not look past the training rows, or a protocol that holds out whole sessions"
        for name, step in components.items()
        if getattr(step, "estimation_scope", None) == "recording"
    ]


def _fold_fitted_flags(registry: Registry, spec: ResolvedSpec) -> dict[str, dict[str, Any]]:
    """The flags of each fold-fitted step (spec.resolve.step_flags), by section, in representation order."""
    flags = {
        section: step_flags(registry, COMPONENT_SECTIONS[section], spec.sections[section]) for section in STEP_SECTIONS
    }
    order = list(spec.section("representation")["order"])
    return {
        section: flags[section]
        for section in sorted(flags, key=lambda name: order.index(name) if name in order else len(order))
        if flags[section]["fold_fitted"]
    }


def _fold_fitted_problems(
    fitted: Mapping[str, Mapping[str, Any]],
    steps: Mapping[str, Any],
    protocol: Any,
    task: Any,
    estimator: Any,
    controls: Mapping[str, Any],
) -> list[str]:
    """What a fold-fitted step cannot do with the rest of the spec, refused before loading."""
    if not fitted:
        return []
    problems = []
    named = [f"{section} '{steps[section].id}'" for section in fitted]
    if len(fitted) > 1:
        problems.append(
            f"{' and '.join(named)} are both fold-fitted, and a chain may hold one fold-fitted step: the second "
            "would be fitted on the first one's output over recordings the fold does not touch; keep one"
        )
    if getattr(estimator, "input_kind", "design") == "waveform":
        problems.append(
            f"{', '.join(named)} is fitted inside each fold, but estimator '{estimator.id}' reads the waveform, so "
            "the fitted representation would never be used"
        )
    grouping = LEVEL_RANK[protocol.grouping_level()]
    no_training_subjects = (
        task.family == "scorer" and hasattr(protocol, "training_subjects") and not protocol.training_subjects
    )
    for section, flags in fitted.items():
        step = steps[section]
        if not callable(getattr(step, "fit", None)):
            problems.append(f"{section} '{step.id}' declares fold_fitted but has no fit method to fit it with")
        if getattr(step, "side_by_recording", False) and grouping > LEVEL_RANK[LabelLevel.SESSION]:
            problems.append(
                f"{section} '{step.id}' treats a recording as training or test as a whole, and protocol "
                f"'{protocol.id}' puts parts of one recording on both sides of a fold; use a protocol that holds "
                "out whole sessions"
            )
        training = [scope for scope in flags["fit_scopes"] if scope in TRAINING_SCOPES]
        if no_training_subjects and training:
            problems.append(
                f"{section} '{step.id}' is fitted on the fold's training data (fit_scope {', '.join(training)}), "
                f"and protocol '{protocol.id}' has no training subjects; give it training_subjects disjoint from "
                "the gallery, or write fit_scope other_subjects"
            )
    diagnostics = [cid for cid, control in controls.items() if application_point(control) == "diagnostic"]
    if diagnostics:
        problems.append(
            f"control(s) {', '.join(diagnostics)} diagnose the one design matrix of each control seed, and "
            f"{', '.join(named)} builds one design matrix per fold; disable the diagnostic or the fold-fitted step"
        )
    return problems


def _fold_fitted_warnings(
    fitted: Mapping[str, Mapping[str, Any]], steps: Mapping[str, Any], protocol: Any, capabilities: Capabilities
) -> list[str]:
    """Replayed stimuli seen through another subject's trials, and the protocol's own notes on each scope."""
    warnings = []
    for section, flags in fitted.items():
        step = steps[section]
        scopes = list(flags["fit_scopes"])
        if "other_subjects" in scopes and capabilities.repeated_stimuli and getattr(step, "reads_trial_ids", False):
            warnings.append(
                f"{section} '{step.id}' reads trial ids and is fitted on other subjects (fit_scope other_subjects), "
                "and the dataset replays its stimuli in every recording: where the trial order is fixed a trial id "
                "names its label, so the fit can learn label information from the other subjects' same trials even "
                "with their labels set to 0"
            )
        for scope in scopes:
            warnings += _call(protocol, "fit_pool_warnings", scope)
    return warnings


def _label_step_warnings(preprocessing: Sequence[Any], task: Any, capabilities: Capabilities) -> list[str]:
    """Fold steps fitted on the labels (fit_needs labels) under a task that fits the continuous target instead.

    FoldContext hands such a step the index's class labels whatever the task
    fits, so under regression the step (leace with concept label, say) is
    fitted on the dataset's classes, not on the regression target. The
    declaration is read as the fit reads it (context._fit_needs); one the fit
    refuses is left to that refusal and not warned about here.
    """
    named = []
    for step in preprocessing:
        try:
            needs = _fit_needs(step)
        except CapabilityError:
            needs = ()
        if "labels" in needs:
            named.append(f"fold step '{getattr(step, 'id', type(step).__name__)}'")
    if not named:
        return []
    target = f" '{capabilities.target_name}'" if capabilities.target_name else ""
    classes = f" ({', '.join(str(name) for name in capabilities.label_names)})" if capabilities.label_names else ""
    return [
        f"{', '.join(named)} declare(s) fit_needs labels, and task '{task.id}' fits the continuous target: the "
        f"step receives the dataset's class labels{classes}, not the regression target{target}"
    ]


def _fold_representation(
    p: "Plan",
    prefix: FeatureSet,
    layout: StreamLayout,
    fold: Fold,
    control_seed: int | None,
    fits: dict[Any, tuple[Any, dict[str, Any]]],
) -> tuple[np.ndarray, Any, FeatureSet, dict[str, Any]]:
    """One fold's representation from the fold-fitted step on, over the recordings the fold touches.

    The step is fitted on the fold's pool, or its fit is reused from an earlier
    fold with the same pool (fits, keyed by fitting.fit_key); it and the steps
    after it are applied to the touched recordings alone, which equals the
    whole-index result there because no step carries state or estimates across
    recordings. Returns the touched rows, the design, the represented features
    and the fold record's representation entry.
    """
    order = list(p.spec.section("representation")["order"])
    section = order[p.suffix_start]
    step = p.steps[section]
    fit = RepresentationFit(fold, prefix, layout, task=p.task, seed=control_seed, scopes=fit_scopes_of(step))
    key = fit_key(step, fit)
    if key not in fits:
        fitted = step.fit(fit)
        recordings = sorted({pair for scope in fit.used for pair in recordings_of(prefix.index, fit.pool_rows(scope))})
        fits[key] = (fitted, {
            "id": str(step.id),
            "fit_scope": getattr(step, "fit_scope", None),
            "pool": {"recordings": [recording_label(pair) for pair in recordings]},
            "values": jsonable(dict(fitted.fitted_values())),
            "digest": fitted_digest(fitted.fitted_arrays()),
        })
    fitted, entry = fits[key]
    rows = touched_rows(prefix.index, fold)
    local_layout = layout.restrict(rows)
    # Every EpochIndex built is validated again, so when the layout streams the prefix's own index the touched
    # rows reuse the index the restricted layout already selected.
    local = (
        replace(prefix, index=local_layout.index, x=prefix.x[rows])
        if layout.index is prefix.index else prefix.select(rows)
    )
    represented = fitted.apply(local, local_layout)
    for name in order[p.suffix_start + 1:]:
        if name in p.steps:
            represented = p.steps[name].apply(represented, local_layout)
    design = p.assembler.assemble(represented, local_layout)
    return rows, design, represented, {section: entry}


def _check_fold_design(p: "Plan", design: Any, fold: Fold | None, control_seed: int | None) -> None:
    """The width and finite-value checks of a design matrix: one fold's, or with fold None the whole index's."""
    for_fold = "" if fold is None else f" for fold {fold.fold_id}"
    if p.expected_width is not None and design.n_columns != p.expected_width:
        raise ValueError(
            f"assembly '{p.assembler.id}' built {design.n_columns} columns{for_fold}, but its parameters give "
            f"{p.expected_width}"
        )
    bad_rows = int(np.sum(~np.all(np.isfinite(design.x.reshape(design.x.shape[0], -1)), axis=1)))
    if bad_rows:
        of_fold = "" if fold is None else f" of fold {fold.fold_id}"
        raise CapabilityError(
            f"the design matrix{of_fold} under control seed {control_seed} holds non-finite values in {bad_rows} "
            "row(s); a representation step divided by or took the log of something that reached zero, or a "
            "parameter such as eps is too small"
        )


def _fold_pool_problems(
    fitted: Mapping[str, tuple[Any, Sequence[str]]],
    task: Any,
    index: EpochIndex,
    folds: Sequence[Fold],
    *,
    skeleton: bool = False,
) -> tuple[list[str], list[str]]:
    """Folds whose pool is empty, and what each fold-fitted step's pool_problems finds.

    fitted maps a section to its step and the scopes it fits on; the step's
    optional pool_problems(scope, index, rows, fold_id) sees each pool's rows
    of the index (the skeleton's trial rows before loading). Returns the
    empty-pool messages and the step's problems apart, so the plan can refuse
    the first like an empty fold.
    """
    empty: list[str] = []
    problems: list[str] = []
    for step, scopes in fitted.values():
        for scope in scopes:
            for fold in folds:
                rows = pool_rows(scope, index, fold, task, skeleton=skeleton)
                if len(rows) == 0:
                    empty.append(empty_pool_message(fold.fold_id, scope))
                    continue
                problems += _call(step, "pool_problems", scope, index, rows, fold.fold_id)
    return empty, list(dict.fromkeys(problems))


MAX_INCOMPLETE_SHOWN = 10
"""How many subjects the incomplete-dataset warning names before it only counts the rest."""


def _incomplete_warning(incomplete: Any) -> str:
    """The adapter's incomplete_subjects, first MAX_INCOMPLETE_SHOWN subjects as the adapter wrote them.

    What each subject's entry lists is the adapter's to say (SEED lists the
    dates it found, Dortmund the sessions and blocks missing), so the wording
    names no adapter parameter. A mapping is shown subject by subject; a
    collection of subject ids as a list (a set sorted); any other value, a
    single name say, as it is.
    """
    if isinstance(incomplete, Mapping):
        entries = list(incomplete.items())
        shown: Any = dict(entries[:MAX_INCOMPLETE_SHOWN])
    elif isinstance(incomplete, Iterable) and not isinstance(incomplete, (str, bytes)):
        entries = list(incomplete)
        if isinstance(incomplete, (set, frozenset)):
            try:
                entries = sorted(entries)
            except TypeError:
                entries = sorted(entries, key=repr)
        shown = entries[:MAX_INCOMPLETE_SHOWN]
    else:
        return f"the dataset is incomplete: {incomplete!r}"
    rest = len(entries) - len(shown)
    return f"the dataset is incomplete: {shown}" + (f" and {rest} more subject(s)" if rest > 0 else "")


def _precut_warnings(components: Mapping[str, Any]) -> list[str]:
    """Steps whose output depends on the stream order or on a time window, on a dataset of pre-cut epochs.

    A step with state (state_scope trial or recording) is named unless it
    declares order_independent: a statistic of a whole recording or of named
    trials (whole_session_mean, whole_session_z, calibration_reference with
    source trials) gives the same output whatever order the epochs stream in.
    """
    ordered = [
        f"{name} '{step.id}'"
        for name, step in components.items()
        if _state_scope(step) != "none" and not getattr(step, "order_independent", False)
    ]
    if not ordered:
        return []
    return [
        f"the dataset ships its epochs pre-cut, so the order they are streamed in is not known to be the order "
        f"they were recorded in, and the output of {', '.join(ordered)} depends on that order or on a time window "
        "along it (a smoother, a running baseline, a nonzero lag, a warmup, a first-seconds calibration part), "
        "so those steps treat that order as time"
    ]


def _stream_gap_warnings(components: Mapping[str, Any]) -> list[str]:
    """Steps that carry state across trials, on a dataset whose trials are not contiguous in session time.

    That is a dataset that streams windows cut out of each recording (sadt) or
    joins separate block files in trial order (dortmund). Consecutive trials are
    then apart in session time by whatever was recorded between them, while
    every time scale along the stream (a warmup,
    a half life, a lag, a first-seconds calibration part, a smoother's gain per
    epoch) is counted in streamed epochs at the hop. A step with state_scope
    recording is named unless it declares order_independent; state kept within
    one trial stays inside one window, where stream time is session time.
    """
    spanning = [
        f"{name} '{step.id}'"
        for name, step in components.items()
        if _state_scope(step) == "recording" and not getattr(step, "order_independent", False)
    ]
    if not spanning:
        return []
    return [
        f"the dataset's trials are not contiguous in session time (windows cut out of a recording, or separate "
        f"block files joined in trial order), so consecutive trials are apart by whatever was recorded between "
        f"them, and state runs across trials in {', '.join(spanning)}: every "
        "time scale along it (a warmup, a half life, a lag, a first-seconds calibration part, a smoother's gain per "
        "epoch) counts streamed epochs at the hop, not session seconds"
    ]


def _reference_arm_problems(extractor: Any, steps: Mapping[str, Any], assembler: Any, estimator: Any) -> list[str]:
    """Steps that would transform the one feature of a non-EEG reference arm (session_time), or bypass it.

    Band contrasts, and any baseline, smoother or assembly that carries state
    along the stream (state_scope trial or recording), would turn the time into
    something else, so the arm is refused unless it is written with contrasts
    none, stateless steps and a stateless assembly. An estimator that reads the
    waveform would ignore the feature and fit the EEG instead.
    """
    if not getattr(extractor, "non_eeg_reference", False):
        return []
    arm = (
        f"features '{extractor.id}' is a time-only reference arm, whose one feature must reach the design "
        "unchanged (contrasts none, a stateless baseline and smoother, assembly flatten)"
    )
    problems = []
    if _uses_contrasts(steps["contrasts"], assembler):
        problems.append(f"{arm}, but the chain takes band contrasts of it")
    stateful = [
        f"{name} '{step.id}'"
        for name, step in (("baseline", steps["baseline"]), ("smoother", steps["smoother"]), ("assembly", assembler))
        if getattr(step, "state_scope", "recording") != "none"
    ]
    if stateful:
        problems.append(f"{arm}, but {', '.join(stateful)} carry state along the stream and would transform it")
    if getattr(estimator, "input_kind", "design") == "waveform":
        problems.append(f"{arm}, but estimator '{estimator.id}' reads the waveform and would fit the EEG instead")
    return problems


def _waveform_chain_problems(
    extractor: Any, steps: Mapping[str, Any], assembler: Any, estimator: Any, fitted: Collection[str]
) -> list[str]:
    """Representation steps that an estimator reading the waveform would never see.

    Such an estimator takes each epoch's montage-selected waveform, so a
    contrasts, smoother or baseline step, an assembly other than flatten, or
    shipped features change nothing it reads, yet they would still be written
    into the fingerprint and derived.causal of the record. A fold-fitted step
    is refused by _fold_fitted_problems and is not named again here.
    """
    if getattr(estimator, "input_kind", "design") != "waveform":
        return []
    unused = [
        f"{section} '{step.id}'" for section, step in steps.items() if step.id != "none" and section not in fitted
    ]
    if assembler.id != "flatten":
        unused.append(f"assembly '{assembler.id}'")
    problems = []
    if unused:
        problems.append(
            f"estimator '{estimator.id}' reads the montage-selected waveform and never sees {', '.join(unused)}, "
            "which the record would still describe as part of the pipeline; write contrasts, smoother and baseline "
            "as none and assembly as flatten"
        )
    if not getattr(extractor, "reads_waveform", True):
        problems.append(
            f"estimator '{estimator.id}' reads the waveform and never sees features '{extractor.id}' (shipped "
            "features), which the record would still describe as part of the pipeline; name a feature computed "
            "from the waveform"
        )
    return problems


def _unseen_layout_warnings(
    layout_seeded: Sequence[str], controls: Mapping[str, Any], components: Mapping[str, Any]
) -> list[str]:
    """A layout control drawing a new order per control seed when no step carries state across trials.

    The streaming order reaches the numbers only through a step with
    state_scope recording, so without one every control seed's main run
    repeats the same numbers. A variant that keeps the order (it declares
    breaks_positional_correlate false) already warns that its seeds change
    nothing, and is left out.
    """
    drawing = [cid for cid in layout_seeded if getattr(controls[cid], "breaks_positional_correlate", True)]
    if not drawing or any(_state_scope(component) == "recording" for component in components.values()):
        return []
    return [
        f"control(s) {', '.join(drawing)} set a new streaming order per control seed, but no step carries state "
        "across a recording's trials (state_scope recording), so the order changes no feature and every control "
        "seed's main run repeats the same numbers; the order matters only to a stateful baseline, smoother or lag"
    ]


def _control_problems(
    controls: Mapping[str, Any], context: ControlPlanContext, seeded: Collection[str]
) -> list[str]:
    """Application points, and each control's check_capabilities and plan_problems(context).

    Every enabled control must declare a point the runner knows and the
    methods that point needs; at most one sets the streaming order. Control
    arms and diagnostics may be enabled together, each applied on its own.
    seeded names the controls registered with uses_seed: an arm draws once per
    control seed, so it must be one of them, and a diagnostic, which receives
    no seed, must not. check_capabilities receives the context's capabilities
    and control seeds, or the capabilities alone when it takes one argument
    (_check_capabilities). Unless the control's own plan_problems already
    refused the spec, a design arm whose match finds no preprocessing step to
    replace is refused, and so is a labels arm under a task whose fit never
    reads the class labels it would relabel (_labels_point_problems).
    """
    problems = []
    known = ", ".join(APPLICATION_POINTS[:-1]) + f" and {APPLICATION_POINTS[-1]}"
    ordering = []
    for cid, control in controls.items():
        point = application_point(control)
        lacking: Sequence[str] = ()
        if point not in APPLICATION_POINTS:
            declared = "" if point is None else f" ({point!r} is not one of them)"
            problems.append(
                f"control '{cid}' is enabled but declares no application point the runner knows (an "
                f"application_point attribute naming {known}, or a layout method that sets the streaming "
                f"order){declared}, so it would change the fingerprint and nothing else"
            )
        else:
            point = next(name for name in APPLICATION_POINTS if name == point)
            lacking = missing_methods(control, point)
            if lacking:
                problems.append(f"control '{cid}' applies at {point} but has no {' or '.join(lacking)} method")
            if point == "layout":
                ordering.append(cid)
            if point in ARM_POINTS and cid not in seeded:
                problems.append(
                    f"control '{cid}' applies at {point}, a control arm drawn once per seeds.control value, but does "
                    "not register uses_seed, so it would have no draw"
                )
            if point == "diagnostic" and cid in seeded:
                problems.append(
                    f"control '{cid}' applies at diagnostic, which receives no seed, but registers uses_seed, so "
                    "seeds.control would only repeat it"
                )
        problems += _check_capabilities(control, context.capabilities, context.control_seeds)
        own = _call(control, "plan_problems", context)
        problems += own
        if point == "design" and not lacking and not own:
            problems += _design_arm_matches({cid: control}, context.preprocessing)[1]
        if point == "labels" and not own:
            problems += _labels_point_problems(cid, context.task)
    if len(ordering) > 1:
        problems.append(f"controls {', '.join(ordering)} all set the streaming order; enable one at a time")
    return problems


def _check_capabilities(control: Any, capabilities: Capabilities, control_seeds: tuple[int, ...]) -> list[str]:
    """A control's optional check_capabilities, given the control seeds when it takes a second argument.

    The hook took the capabilities alone before control_seeds was added, so a
    control written then, whose hook takes one positional argument, is asked
    with the capabilities alone rather than failing the plan with a TypeError.
    """
    method = getattr(control, "check_capabilities", None)
    if not callable(method):
        return []
    try:
        parameters = list(inspect.signature(method).parameters.values())
    except (TypeError, ValueError):
        return list(method(capabilities, control_seeds))
    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(positional) >= 2 or any(p.kind is p.VAR_POSITIONAL for p in parameters):
        return list(method(capabilities, control_seeds))
    return list(method(capabilities))


def _labels_point_problems(cid: str, task: Any) -> list[str]:
    """A labels arm under a task whose fit never reads the class labels the arm relabels.

    The runner relabels only index.label on a draw's training rows
    (_arm_index). A scorer task fits on the training subjects and a task that
    declares uses_class_labels false fits the continuous target, so every draw
    would refit the main run unchanged and report a paired difference of 0.
    """
    task_id = getattr(task, "id", type(task).__name__)
    family = getattr(task, "family", None)
    if family != "predictor":
        return [
            f"control '{cid}' applies at labels, which relabels the training rows' class labels, and task "
            f"'{task_id}' is a {family} task, whose fit reads no class labels, so every draw would refit the main "
            "run unchanged"
        ]
    if not getattr(task, "uses_class_labels", True):
        return [
            f"control '{cid}' applies at labels, which relabels the training rows' class labels, and task "
            f"'{task_id}' fits the continuous target instead, so every draw would refit the main run unchanged"
        ]
    return []


def _skeleton_checks(
    protocol: Any,
    task: Any,
    components: Mapping[str, Any],
    controls: Mapping[str, Any],
    preprocessing: Sequence[Any],
    capabilities: Capabilities,
    control_seeds: Sequence[int | None],
    expected_width: int | None,
    warnings: list[str],
    *,
    fitted: Mapping[str, tuple[Any, Sequence[str]]] | None = None,
) -> tuple[int | None, bool]:
    """Split and lay out one row per trial, to refuse leaks and undersized folds before loading.

    Returns the fewest training rows any fold will have, when the dataset
    declares enough to say, and whether the skeleton was split. Each control's
    fold_warnings(skeleton, folds) is added to warnings; when the skeleton is
    not split, execute asks it on the real split instead. fitted maps each
    fold-fitted step's section to the step and its fit scopes: a fold whose
    pool is empty is refused, and so is what the step's pool_problems finds.
    """
    skeleton = _skeleton(capabilities)
    if skeleton is None:
        return None, False
    try:
        with planning_skeleton():
            folds = protocol.split(skeleton).folds
    except EegBenchRefusal:
        raise
    except ValueError as error:
        log.debug("the protocol cannot split the planning skeleton (%s); the real split will say more", error)
        return None, False
    empty_test = [fold.fold_id for fold in folds if len(fold.test) == 0]
    empty_train = [] if task.family == "scorer" else [fold.fold_id for fold in folds if len(fold.train) == 0]
    blocked = []
    if empty_test:
        blocked.append(f"{len(empty_test)} fold(s) have no test row: {', '.join(empty_test[:5])}")
    if empty_train:
        blocked.append(f"{len(empty_train)} fold(s) have no training row: {', '.join(empty_train[:5])}")
    if blocked:
        raise ShortcutBlocked("; ".join(blocked))
    for control_seed in control_seeds:
        with planning_skeleton():
            layout = _layout(controls, skeleton, control_seed)
        leak = _stream_leak(protocol, components, skeleton, folds, layout)
        if leak is not None:
            raise ShortcutBlocked(leak)
    # A fold step that can tell from the skeleton folds' groups that its fit would refuse says so here.
    require(
        planning_fold_problems(preprocessing, skeleton, folds, int(getattr(protocol, "train_stride", 1) or 1)),
        "this spec",
    )
    if fitted:
        empty, pool_problems = _fold_pool_problems(fitted, task, skeleton, folds, skeleton=True)
        if empty:
            raise ShortcutBlocked("; ".join(empty[:5]) + (f"; and {len(empty) - 5} more" if len(empty) > 5 else ""))
        require(pool_problems, "this spec")
    for control in controls.values():
        warnings += _call(control, "fold_warnings", skeleton, folds)
    per_trial = task.training_epochs_per_trial(capabilities) if hasattr(task, "training_epochs_per_trial") else None
    if per_trial is None or not folds:
        return None, True
    # The skeleton has one row per trial and the protocol strides it, so a fold that kept n skeleton rows
    # trains on at least (n - 1) * stride + 1 trials; striding a trial's run of epochs keeps at least
    # floor(epochs / stride) of them.
    stride = max(1, int(getattr(protocol, "train_stride", 1) or 1))
    trained = [fold for fold in folds if len(fold.train)]
    if not trained or per_trial // stride == 0:
        # With fewer epochs per trial than the stride, striding may keep a trial's epochs or skip them all, so
        # there is no lower bound worth refusing on.
        return None, True
    min_rows = min(((len(fold.train) - 1) * stride + 1) * (per_trial // stride) for fold in trained)
    problems: list[str] = []
    for step in preprocessing:
        problems += _call(step, "problems", None, min_rows)
    require(problems, "this spec")
    return min_rows, True


def _skeleton_trials(capabilities: Capabilities) -> list[tuple[int, int, tuple[int, ...]]]:
    """Each recording with the trial ids its skeleton rows stand for.

    A recording's own list when the dataset declares one in
    trial_ids_by_recording, every id in trial_ids otherwise.
    """
    by_recording = capabilities.trial_ids_by_recording or {}
    return [
        (int(subject), int(session), tuple(by_recording.get((subject, session), capabilities.trial_ids)))
        for subject, session in capabilities.recordings
    ]


def _skeleton_too_large(capabilities: Capabilities) -> str | None:
    """Why the planning skeleton is not built, or None when it is small enough to build and split."""
    if not capabilities.recordings or not capabilities.trial_ids:
        return None
    rows = sum(len(trials) for _, _, trials in _skeleton_trials(capabilities))
    if rows > MAX_SKELETON_ROWS:
        return f"the planning skeleton would hold {rows} rows, more than {MAX_SKELETON_ROWS}"
    subjects = max(1, len(capabilities.sessions_per_subject))
    if rows * subjects > MAX_SKELETON_CELLS:
        return (
            f"splitting the planning skeleton could hold about {rows * subjects} fold rows ({rows} rows times "
            f"{subjects} subjects), more than {MAX_SKELETON_CELLS}"
        )
    return None


def _skeleton(capabilities: Capabilities) -> EpochIndex | None:
    if not capabilities.recordings or not capabilities.trial_ids:
        return None
    if _skeleton_too_large(capabilities):
        return None
    rows = [
        (subject, session, trial) for subject, session, trials in _skeleton_trials(capabilities) for trial in trials
    ]
    if not rows:
        return None
    columns = np.array(rows, dtype=np.int64)
    return EpochIndex(
        subject_id=columns[:, 0],
        session_id=columns[:, 1],
        trial_id=columns[:, 2],
        label=np.zeros(len(rows), dtype=np.int64),
        onset_sec=np.zeros(len(rows)),
        label_level=capabilities.label_level,
        fs=capabilities.fs,
        label_names=tuple(capabilities.label_names) or ("unlabelled",),
        hop_sec=capabilities.hop_sec,
    )


def _manifest_problems(rows: Sequence[Mapping[str, Any]], identity_fields: Sequence[str]) -> list[str]:
    if not identity_fields:
        return [
            "the dataset adapter declares no identity_fields, the manifest fields that identify a recording's "
            "content (a checksum, or the parameters that generate it)"
        ]
    if not rows:
        return ["the manifest lists no recording"]
    keys = []
    for row in rows:
        if not isinstance(row, Mapping) or "subject_id" not in row or "session_id" not in row:
            return ["every manifest row must name subject_id and session_id"]
        empty = [name for name in identity_fields if row.get(name) in (None, "", [], {})]
        if empty:
            return [
                f"the manifest row of subject {row['subject_id']} session {row['session_id']} carries no content "
                f"identity in {', '.join(empty)}, so runs on different data could not be told apart"
            ]
        keys.append(recording_key(row))
    if len(set(keys)) != len(keys):
        return ["the manifest lists a recording more than once"]
    return []


def _check_manifest_pin(pinned: str | None, manifest_rows: list[dict[str, Any]], root: Path | None) -> None:
    """Refuse, before any recording is read, data whose manifest is not the pinned one."""
    if pinned is None:
        return
    found = manifest_digest(manifest_rows)
    if found != pinned:
        where = f" under {root}" if root is not None else ""
        raise CapabilityError(
            f"execution.expected_data_manifest pins data manifest {pinned}, but the data{where} has manifest "
            f"{found}: the data changed since the pin was written, or the dataset section selects other "
            "recordings. Only once the data is the intended one, pin it by writing under execution: "
            f'expected_data_manifest: "{found}" (eegbench check refuses this spec as the run does; on the spec '
            "without the pin it prints the same line)"
        )


def _layout(controls: Mapping[str, Any], index: EpochIndex, control_seed: int | None) -> StreamLayout:
    for control in controls.values():
        if application_point(control) == "layout" and callable(getattr(control, "layout", None)):
            return control.layout(index, seed=control_seed)
    return StreamLayout.natural(index)


def _design_arm_positions(arms: Mapping[str, Any], preprocessing: Sequence[Any]) -> dict[str, int]:
    """The preprocessing step each design arm replaces; an arm that finds none is refused before any fold.

    The plan already refused such an arm (_control_problems); this is the
    second line, for a plan whose preprocessing changed after planning.
    """
    positions, problems = _design_arm_matches(arms, preprocessing)
    if problems:
        raise CapabilityError(problems[0])
    return positions


def _design_arm_matches(arms: Mapping[str, Any], preprocessing: Sequence[Any]) -> tuple[dict[str, int], list[str]]:
    """The position each design arm's match(preprocessing) names, and a problem for each arm that finds none."""
    positions = {}
    problems = []
    for cid, control in arms.items():
        if application_point(control) != "design":
            continue
        at = control.match(list(preprocessing))
        if at is None or isinstance(at, bool) or not 0 <= int(at) < len(preprocessing):
            problems.append(
                f"control '{cid}' applies at design but finds no preprocessing step to replace among "
                f"{[getattr(step, 'id', type(step).__name__) for step in preprocessing]}"
            )
            continue
        positions[cid] = int(at)
    return positions, problems


def _arm_training_labels(
    cid: str, control: Any, index: EpochIndex, fold: Fold, draw: int, position: int, task: Any = None
) -> np.ndarray | None:
    """A labels arm's training labels for one fold, checked against the fold and the label codes.

    Labels that leave a predictor task's training rows (after its coverage
    rule) with one class make the draw undefined, rather than stopping the
    whole run at that fold's fit.
    """
    labels = control.training_labels(index, fold, seed=int(draw), fold_position=int(position))
    if labels is None:
        return None
    labels = np.asarray(labels)
    n_classes = len(index.label_names)
    if labels.shape != (len(fold.train),) or labels.dtype.kind not in "iu":
        raise CapabilityError(
            f"control '{cid}' gave fold {fold.fold_id} training labels of shape {labels.shape} and dtype "
            f"{labels.dtype}; it must give one integer label per training row ({len(fold.train)})"
        )
    if len(labels) and (labels.min() < 0 or labels.max() >= n_classes):
        raise CapabilityError(
            f"control '{cid}' gave fold {fold.fold_id} training labels outside the label codes 0..{n_classes - 1}"
        )
    training_rows = getattr(task, "training_rows", None)
    if getattr(task, "family", None) == "predictor" and callable(training_rows):
        relabelled = index.label.copy()
        relabelled[fold.train] = labels
        if len(np.unique(relabelled[np.asarray(training_rows(index, fold.train), dtype=np.int64)])) < 2:
            return None
    return labels.astype(np.int64)


def _label_level_runs(index: EpochIndex) -> tuple[np.ndarray, np.ndarray] | None:
    """The rows sorted by the groups of the label level, and whether each sorted row is in the previous one's group.

    None when the label level groups nothing (epoch) or the index is empty.
    Computed once per run, so _check_arm_label_level checks a labels arm
    fold in one pass over the rows rather than by building an EpochIndex.
    """
    columns = index.label_level.grouping_columns
    if not columns or index.n_epochs == 0:
        return None
    keys = np.stack([getattr(index, name) for name in columns], axis=1)
    order = np.lexsort(keys.T[::-1])
    ordered = keys[order]
    return order, np.all(ordered[1:] == ordered[:-1], axis=1)


def _check_arm_label_level(
    cid: str, index: EpochIndex, fold: Fold, labels: np.ndarray | None, runs: tuple[np.ndarray, np.ndarray] | None
) -> None:
    """Refuse a labels arm fold whose labels vary within a group the label level holds constant.

    It is the check _arm_index leaves to the EpochIndex it builds, made from
    _label_level_runs before any fold is fitted; _arm_index still makes it
    when the fold runs.
    """
    if runs is None or labels is None:
        return
    order, same = runs
    relabelled = index.label.copy()
    relabelled[fold.train] = labels
    ordered = relabelled[order]
    varying = np.flatnonzero(same & (ordered[1:] != ordered[:-1]))
    if len(varying):
        row = int(order[varying[0] + 1])
        columns = index.label_level.grouping_columns
        where = ", ".join(f"{name}={int(getattr(index, name)[row])}" for name in columns)
        raise CapabilityError(
            f"control '{cid}' gave fold {fold.fold_id} training labels that the dataset's label level rules out: "
            f"label_level={index.label_level.value} holds the label constant within ({', '.join(columns)}), but "
            f"the rows of {where} would carry more than one label"
        )


def _arm_index(cid: str, index: EpochIndex, fold: Fold, labels: np.ndarray) -> EpochIndex:
    """The index a labels arm's fold runs on: its training rows relabelled, every other row true."""
    relabelled = index.label.copy()
    relabelled[fold.train] = labels
    try:
        return replace(index, label=relabelled)
    except ValueError as error:
        raise CapabilityError(
            f"control '{cid}' gave fold {fold.fold_id} training labels that the dataset's label level rules out: "
            f"{error}"
        ) from error


def _stream_leak(
    protocol: Any, components: Mapping[str, Any], index: EpochIndex, folds: Sequence[Fold], layout: StreamLayout
) -> str | None:
    """A training row whose features were computed after test data entered the same state."""
    grouping = LEVEL_RANK[protocol.grouping_level()]
    if grouping <= LEVEL_RANK[LabelLevel.SESSION]:
        return None
    carrying = []
    for name, component in components.items():
        scope = _state_scope(component)
        if scope == "recording" or (scope == "trial" and grouping > LEVEL_RANK[LabelLevel.TRIAL]):
            carrying.append(f"{name} '{component.id}'")
    if not carrying:
        return None
    position = np.empty(index.n_epochs, dtype=np.int64)
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        position[rows] = np.arange(len(rows))
    recording_of = index.recording_key()
    for fold in folds:
        train_recordings = recording_of[fold.train]
        test_recordings = recording_of[fold.test]
        for recording in np.intersect1d(train_recordings, test_recordings):
            train = fold.train[train_recordings == recording]
            test = fold.test[test_recordings == recording]
            late_train = train[np.argmax(position[train])]
            early_test = test[np.argmin(position[test])]
            if position[late_train] > position[early_test]:
                return (
                    f"fold {fold.fold_id}: in subject {int(index.subject_id[early_test])} session "
                    f"{int(index.session_id[early_test])} the stream reaches test trial "
                    f"{int(index.trial_id[early_test])} before training trial {int(index.trial_id[late_train])}, "
                    f"and {', '.join(carrying)} carry state along the stream, so test data shapes the training "
                    "features; stream the test trials after the training trials (no clip-order control, later "
                    "test_trials), or use steps whose state restarts at every trial"
                )
    return None


def _realised_orders(index: EpochIndex, layout: StreamLayout) -> dict[str, list[int]]:
    orders = {}
    for recording in layout.recordings:
        rows = layout.stream_rows(int(recording))
        subject = int(index.subject_id[rows[0]])
        session = int(index.session_id[rows[0]])
        orders[f"s{subject:02d}_e{session}"] = [int(t) for t in dict.fromkeys(index.trial_id[rows].tolist())]
    return orders


def _record_fingerprint(spec: ResolvedSpec, manifest_rows: list[dict[str, Any]]) -> Fingerprint:
    fields = dict(spec.fingerprint.fields)
    tiers = dict(spec.fingerprint.tiers)
    fields["data.manifest"] = manifest_digest(manifest_rows)
    tiers["data.manifest"] = 1
    return build_fingerprint(fields, tiers)


def _data_root(spec: ResolvedSpec, dataset_id: str, data_roots: Mapping[str, str | Path] | None) -> Path | None:
    roots = dict(spec.section("execution").get("data_roots") or {})
    roots.update(dict(data_roots or {}))
    root = roots.get(dataset_id)
    return Path(root) if root else None
