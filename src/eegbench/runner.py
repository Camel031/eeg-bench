"""Running a resolved spec.

The order of operations is the point of the whole design, so it is written
out once here rather than assembled differently in every script:

1. plan: build every component and negotiate, before any data is read: the
   protocol, task and estimator needs; the montage against the dataset's
   channel list; the features against its sampling rate and epoch length; the
   contrasts and the assembly against the band count and the hop; fold steps
   and the estimator against the design width; each control's application
   point and requirements; the statistics requests; and the declared-level
   shortcut check. Then, on a skeleton of the dataset (one row per trial of
   every recording), the protocol splits and every control seed lays out its
   stream, so a stream that would carry test data into training features, and
   a fold step that needs more training rows than a fold can have, are refused
   before loading too. Last, the plan computes the data manifest, so the
   record's fingerprint, and with it the record's file name, is known before
   the run starts.
2. features: read one recording at a time, check it against the manifest,
   select channels, extract features, refuse recordings that disagree on the
   montage; hit the feature cache when one is configured.
3. split once and check the actual folds for shortcuts.
4. per control seed: build the streaming order, check it against the real
   index, apply the representation steps in the declared order, assemble the
   design matrix and check its width against the plan; then per model seed
   and per fold hand a FoldContext to the task, which runs the fold.
5. summarise, compute the declared statistics, and return a record that holds
   everything needed to compare this run with another.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from eegbench.cache import FeatureCache, HashCache
from eegbench.capabilities import Capabilities, require
from eegbench.context import FoldContext, WaveformSource
from eegbench.datasets.base import manifest_digest, recording_key
from eegbench.environment import factory_source_digest
from eegbench.epochs import EpochIndex, FeatureSet, LabelLevel, concat_feature_sets
from eegbench.errors import CapabilityError, EegBenchRefusal, ShortcutBlocked
from eegbench.logs import get_logger
from eegbench.protocols.base import LEVEL_RANK, Fold
from eegbench.record import FoldRecord, ResultRecord, environment_snapshot
from eegbench.registry import REGISTRY, Registry
from eegbench.shortcuts import precheck, shortcut_report
from eegbench.spec import COMPONENT_SECTIONS, ResolvedSpec
from eegbench.spec.fingerprint import Fingerprint, build_fingerprint, values_equal
from eegbench.statistics import compute_statistics
from eegbench.stream import StreamLayout

__all__ = ["Plan", "ShortcutBlocked", "execute", "plan", "run"]

log = get_logger("runner")
ProgressFn = Callable[[str], None]
EventFn = Callable[[Mapping[str, Any]], None]
"""A machine-readable progress hook, one mapping per event, each with an "event" key:

- ``{"event": "totals", "fold_runs_total": int}``, once, after the real split and before the first fold run.
- ``{"event": "fold_start", "fold": str, "model_seed": int, "control_seed": int | None}``, before each fold run.
- ``{"event": "fold_done"}``, after each fold run.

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
            f"features '{extractor.id}' does not declare n_bands, so the band contrasts cannot be checked before "
            "loading; give the component an n_bands(capabilities) method"
        )
    expected_width, width_reason = _expected_width(montage, assembler, capabilities, assembled_bands)
    if expected_width is None:
        warnings.append(f"the design width cannot be computed before loading ({width_reason}), so it is not checked")
    # Each fold step is checked against the width it receives; a step without output_width, or one that
    # returns None, leaves the width unknown to the steps and the estimator after it.
    step_width = expected_width
    for step in preprocessing:
        problems += _call(step, "problems", step_width)
        step_width = step.output_width(step_width) if callable(getattr(step, "output_width", None)) else None
    problems += _call(estimator, "problems", capabilities, step_width, getattr(task, "n_classes", None))
    problems += _scope_problems(protocol, {"features": extractor, **steps})
    problems += _control_problems(controls, capabilities)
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
    if statistics["label_permutation_null"]:
        problems += task.permutation_problems(statistics["label_permutation_null"]["unit"], capabilities.label_level)
    if (statistics["materiality"] or {}).get("reference") == "null_mean" and not statistics["label_permutation_null"]:
        problems.append("statistics.materiality.reference null_mean needs statistics.label_permutation_null")
    require(problems, "this spec")

    report = precheck(
        capabilities.label_level, protocol.grouping_level(), task_family=task.family, protocol_id=protocol.id,
        test_group_level=getattr(protocol, "test_group_level", None),
    )
    if report.blocking:
        raise ShortcutBlocked(report.explain())

    if capabilities.extras.get("synthetic"):
        warnings.append("this run used the synthetic adapter: it exercises the pipeline and says nothing about EEG")
    if capabilities.extras.get("incomplete_subjects"):
        warnings.append(
            f"the dataset is incomplete and allow_incomplete is set: {capabilities.extras['incomplete_subjects']}"
        )
    for control in controls.values():
        warnings += _call(control, "plan_warnings", capabilities, protocol)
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
    if not getattr(estimator, "is_stochastic", False):
        if len(model_seeds) > 1:
            warnings.append(
                f"estimator '{estimator.id}' is deterministic, so only the first model seed "
                f"({model_seeds[0]}) is used; the others would repeat the same numbers"
            )
        model_seeds = model_seeds[:1]
    elif len(model_seeds) == 1:
        warnings.append(
            f"estimator '{estimator.id}' declares itself stochastic but only one model seed is given, so the "
            "reported number carries no measure of how much it moves with the seed; pin one seed deliberately "
            "to reproduce a historical number, otherwise give several"
        )
    seeded = [cid for cid in controls if registry.get("control", cid).uses_seed]
    if seeded:
        control_seeds: tuple[int | None, ...] = tuple(int(s) for s in seeds["control"])
    else:
        control_seeds = (None,)
        if seeds["control"]:
            warnings.append("seeds.control is given but no enabled control draws random numbers; it is unused")

    skeleton_skipped = _skeleton_too_large(capabilities)
    if skeleton_skipped:
        warnings.append(f"{skeleton_skipped}, so the stream-leak, empty-fold and training-row checks run only after loading")
    min_training_rows = _skeleton_checks(
        protocol, task, components, controls, preprocessing, capabilities, control_seeds, expected_width
    )

    manifest_rows = dataset.manifest(root)
    require(
        _manifest_problems(manifest_rows, tuple(getattr(dataset, "identity_fields", ()) or ())),
        "the dataset adapter's manifest",
    )
    return Plan(
        spec=spec, registry=registry, root=root, capabilities=capabilities, dataset=dataset, montage=montage,
        extractor=extractor, steps=steps, assembler=assembler, protocol=protocol, task=task,
        estimator=estimator, preprocessing=preprocessing, controls=controls, model_seeds=model_seeds,
        control_seeds=control_seeds, manifest_rows=manifest_rows,
        fingerprint=_record_fingerprint(spec, manifest_rows), expected_width=expected_width,
        min_training_rows=min_training_rows, warnings=warnings,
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
    index = p.task.prepare_index(features.index)
    features = replace(features, index=index)
    stages["features"] = time.perf_counter() - clock
    dropped = {key: meta["dropped"] for key, meta in montage_meta.items() if meta.get("dropped")}
    if dropped:
        warnings.append(f"the montage dropped channels in {len(dropped)} recording(s): {dict(list(dropped.items())[:4])}")

    progress("splitting")
    split = p.protocol.split(index)
    report = shortcut_report(
        index,
        split.folds,
        positional_controls=[
            cid for cid, control in p.controls.items() if getattr(control, "breaks_positional_correlate", False)
        ],
        stream_steps=[
            f"{name} '{component.id}'"
            for name, component in components.items()
            if _state_scope(component) == "recording"
        ],
        repeated_stimuli=p.capabilities.repeated_stimuli,
        task_family=p.task.family,
    )
    if report.blocking:
        raise ShortcutBlocked(report.explain())
    warnings.extend(split.notes)
    warnings.extend(report.warnings)
    event(event="totals", fold_runs_total=len(split.folds) * len(p.model_seeds) * len(p.control_seeds))

    waveforms = None
    if getattr(p.estimator, "input_kind", "design") == "waveform":
        waveforms = WaveformSource(p.dataset, p.montage, p.root, index, planned_rows=p.manifest_rows)
    execution = spec.section("execution")
    usage: dict[str, int] = {"inner_split": 0}
    records: list[FoldRecord] = []
    stream_orders: dict[str, Any] = {}
    design_columns = 0
    for control_seed in p.control_seeds:
        clock = time.perf_counter()
        layout = _layout(p.controls, index, control_seed)
        stream_orders[str(control_seed)] = _realised_orders(index, layout)
        leak = _stream_leak(p.protocol, components, index, split.folds, layout)
        if leak is not None:
            raise ShortcutBlocked(leak)
        represented = features
        for name in spec.section("representation")["order"]:
            if name in p.steps:
                represented = p.steps[name].apply(represented, layout)
        design = p.assembler.assemble(represented, layout)
        design_columns = design.n_columns
        if p.expected_width is not None and design_columns != p.expected_width:
            raise ValueError(
                f"assembly '{p.assembler.id}' built {design_columns} columns, but its parameters give "
                f"{p.expected_width}"
            )
        bad_rows = int(np.sum(~np.all(np.isfinite(design.x.reshape(design.x.shape[0], -1)), axis=1)))
        if bad_rows:
            raise CapabilityError(
                f"the design matrix under control seed {control_seed} holds non-finite values in {bad_rows} row(s); "
                "a representation step divided by or took the log of something that reached zero, or a "
                "parameter such as eps is too small"
            )
        stages["representation"] += time.perf_counter() - clock
        clock = time.perf_counter()
        for model_seed in p.model_seeds:
            for fold in split.folds:
                progress(f"fold {fold.fold_id} control seed {control_seed} model seed {model_seed}")
                event(
                    event="fold_start", fold=fold.fold_id, model_seed=model_seed, control_seed=control_seed
                )
                context = FoldContext(
                    fold=fold, index=index, design=design, features=represented, estimator=p.estimator,
                    protocol=p.protocol, model_seed=model_seed, control_seed=control_seed, waveforms=waveforms,
                    preprocessing=p.preprocessing, n_jobs=int(execution["n_jobs"]), device=str(execution["device"]),
                    usage=usage,
                )
                records.append(p.task.run_fold(context))
                event(event="fold_done")
        stages["folds"] += time.perf_counter() - clock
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
        "model_seeds": list(p.model_seeds),
        "control_seeds": list(p.control_seeds),
    }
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
    step_pairs = (getattr(contrasts, "band_contrasts", None) or {}).get("pairs")
    assembly_pairs = (getattr(assembler, "band_contrasts", None) or {}).get("pairs")
    return bool(step_pairs) or bool(assembly_pairs)


def _expected_width(
    montage: Any, assembler: Any, capabilities: Capabilities, n_bands: int | None
) -> tuple[int | None, str]:
    count = montage.expected_channel_count(capabilities) if hasattr(montage, "expected_channel_count") else None
    if count is None:
        return None, "the channel count is not known before loading"
    if n_bands is None:
        return None, "the band count is not known before loading"
    if not hasattr(assembler, "output_width"):
        return None, f"assembly '{assembler.id}' does not declare output_width"
    try:
        return int(assembler.output_width(count, n_bands)), ""
    except EegBenchRefusal as refusal:
        return None, str(refusal)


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


def _control_problems(controls: Mapping[str, Any], capabilities: Capabilities) -> list[str]:
    problems = []
    ordering = [cid for cid, control in controls.items() if callable(getattr(control, "layout", None))]
    for cid, control in controls.items():
        if cid not in ordering:
            problems.append(
                f"control '{cid}' is enabled but declares no application point the runner knows (a layout method "
                "that sets the streaming order), so it would change the fingerprint and nothing else"
            )
        problems += _call(control, "check_capabilities", capabilities)
    if len(ordering) > 1:
        problems.append(f"controls {', '.join(ordering)} all set the streaming order; enable one at a time")
    return problems


def _skeleton_checks(
    protocol: Any,
    task: Any,
    components: Mapping[str, Any],
    controls: Mapping[str, Any],
    preprocessing: Sequence[Any],
    capabilities: Capabilities,
    control_seeds: Sequence[int | None],
    expected_width: int | None,
) -> int | None:
    """Split and lay out one row per trial, to refuse leaks and undersized folds before loading.

    Returns the fewest training rows any fold will have, when the dataset
    declares enough to say.
    """
    skeleton = _skeleton(capabilities)
    if skeleton is None:
        return None
    try:
        folds = protocol.split(skeleton).folds
    except EegBenchRefusal:
        raise
    except ValueError as error:
        log.debug("the protocol cannot split the planning skeleton (%s); the real split will say more", error)
        return None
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
        leak = _stream_leak(protocol, components, skeleton, folds, _layout(controls, skeleton, control_seed))
        if leak is not None:
            raise ShortcutBlocked(leak)
    per_trial = task.training_epochs_per_trial(capabilities) if hasattr(task, "training_epochs_per_trial") else None
    if per_trial is None or not folds:
        return None
    # The skeleton has one row per trial and the protocol strides it, so a fold that kept n skeleton rows
    # trains on at least (n - 1) * stride + 1 trials; striding a trial's run of epochs keeps at least
    # floor(epochs / stride) of them.
    stride = max(1, int(getattr(protocol, "train_stride", 1) or 1))
    trained = [fold for fold in folds if len(fold.train)]
    if not trained or per_trial // stride == 0:
        # With fewer epochs per trial than the stride, striding may keep a trial's epochs or skip them all, so
        # there is no lower bound worth refusing on.
        return None
    min_rows = min(((len(fold.train) - 1) * stride + 1) * (per_trial // stride) for fold in trained)
    problems: list[str] = []
    for step in preprocessing:
        problems += _call(step, "problems", None, min_rows)
    require(problems, "this spec")
    return min_rows


def _skeleton_too_large(capabilities: Capabilities) -> str | None:
    """Why the planning skeleton is not built, or None when it is small enough to build and split."""
    if not capabilities.recordings or not capabilities.trial_ids:
        return None
    rows = len(capabilities.recordings) * len(capabilities.trial_ids)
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
        (subject, session, trial)
        for subject, session in capabilities.recordings
        for trial in capabilities.trial_ids
    ]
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


def _layout(controls: Mapping[str, Any], index: EpochIndex, control_seed: int | None) -> StreamLayout:
    for control in controls.values():
        if callable(getattr(control, "layout", None)):
            return control.layout(index, seed=control_seed)
    return StreamLayout.natural(index)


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
