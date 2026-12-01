# Adding components

How to register a new dataset adapter, representation step, protocol, task, estimator or control.

Components are registered with `eegbench.registry.register(kind, id, defaults=...)`,
which declares every parameter a component accepts, with its types and
choices; an undeclared parameter is refused when a spec is resolved. Pass
`docs=` (one to three sentences per parameter) and `choice_docs=` (one sentence
per declared value): the configure page shows them as tooltips, registration
refuses a description of a parameter or value that does not exist, and
`tests/test_parameter_docs.py` fails for a built-in parameter or value left
undescribed. The plain sections describe their fields with `FieldSpec(doc=...,
choice_docs=...)` in `eegbench/spec/schema.py`; a `FieldSpec` may also take
`pattern` (a regular expression a string value must match whole),
`pattern_doc` (how the refusal describes it) and `omitted_at_default` (the
resolved section leaves the field out while it holds its default, so adding
such a field changes no existing resolved spec or key). `register` also takes
`fold_fitted` (a flag, or a function of the parameters, like `causal`) and
`nested={param: kind}` for a parameter that is itself a component section, as
`train_deploy`'s `train` and `deploy` are.

- A dataset: a `dataset` component with `id`, `identity_fields` and
  `hash_cache`, and these methods:
  - `capabilities(root)`: what negotiation may ask, cheap enough to run before
    loading, describing the selection rather than the whole disk: subjects and
    `recordings`, session ids, `label_level` and `label_names`, `trial_ids`,
    `trial_labels` when a trial's label is fixed, channel names, `fs`,
    `epoch_sec` and `hop_sec`, the shortest and longest trial in epochs, and
    whether stimuli repeat. Optional: `trial_ids_by_recording` (each
    recording's own trial ids, for the planning skeleton), `session_onset`
    (`exact`, `cumulative` or None, what `session_onset_sec` holds),
    `target_name` and `target_level` together (a regression target), and
    `extras`: `warnings` (copied into the plan's and the record's warnings),
    `incomplete_subjects` (warned about as an incomplete dataset: a mapping
    from subject to what it lacks, or a collection of subject ids; the
    warning names at most 10 subjects and counts the rest),
    `precut_epochs` (the stream order is not time), `stream_gaps` (the stream
    is time ordered but its trials are apart in session time) and
    `complete_walk` (the
    selection is the whole dataset, which `clip_order_permutation`'s
    `global_walk` and `subject_seed` read).
  - `manifest(root)`: one row per recording with `subject_id`, `session_id`
    and a non-empty value in every field `identity_fields` names. Those are the
    fields that identify the recording's content: a checksum of every file read
    (SEED: `sha256`, and `feature_sha256` when the shipped feature file is
    read) or the parameters that generate the data (synthetic: `generator`).
    An adapter that declares no `identity_fields`, an empty manifest, a row
    without `subject_id` or `session_id` or with an empty identity field, or a
    recording listed twice is refused when the run is planned.
  - `iter_recordings(root, subjects=None, sessions=None)`: one EpochSet per
    recording, whose `dataset_meta["recordings"]` holds exactly one row, equal
    to that recording's manifest row, or the run is refused. Filtering must not
    change what a recording contains.
  - `load(root)`.

  Set `hash_cache` to `eegbench.cache.HashCache(None)` in the constructor, an
  in-memory cache for that instance, and compute checksums with
  `eegbench.datasets.base.file_sha256(path, self.hash_cache)`; the plan puts
  the persistent cache in its place when `execution.hash_cache` is set. Add the
  adapter's import line to `datasets/__init__.py`. Readers in `datasets/`
  (`edf.py`, `eeglab.py`) and the helpers in `datasets/signal.py` (resampling
  with a recorded ratio, the `channel_names` parameter and its docs) are there
  to reuse.
- A model: an `estimator` component declaring `family` (predictor, scorer or
  regressor), `input_kind` (design, features or waveform; with waveform the
  plan refuses a representation chain the estimator would not read, as for
  `eegnet`), `is_stochastic` and `needs_inner_split`, and for a predictor
  `provides_scores`. Optional
  declarations: `class_weight_support` (a predictor; one of
  `estimators.base.CLASS_WEIGHT_SUPPORT`: `any`, the default when undeclared,
  `no_subsample` or `uniform_only`; any other value is refused);
  `seed_budget` (a stochastic estimator; a mapping from `daily` and/or `paper`
  to a whole number of at least 1 model seeds, refused when malformed and a
  filling seed policy reads it); `channel_kinds` (a features-input estimator;
  the channel kinds it accepts, electrodes only when undeclared);
  `execution_problems(execution)`, called while planning with the resolved
  execution section (the torch estimators refuse a device there). A regressor
  has the predictor's `fit(x, y, meta, seed)` with the float target as y; its
  `predict` returns one finite float per row, `classes` is None and it gives
  no `decision_scores`. A predictor's
  `fit(x, y, meta, seed)` returns an object with `classes`, `predict` (one
  label code per row), `decision_scores` (None, or a finite rows by classes
  array aligned with `classes`, which must then be distinct label codes of the
  task) and `effective_params`; a fold whose outputs break these rules is
  refused. A scorer's `fit(x, subject_ids, meta, seed)` returns an object with
  `enrol(x)`, `score(templates, probes)`, which must return a finite (probes,
  templates) array, and `effective_params`, and may offer
  `score_pairs(templates, probes)` (one score per row, equal to the matching
  entries of `score` up to rounding) for sampled verification pairs; a scorer
  that learns from training subjects declares `needs_training_subjects`. An optional
  `problems(capabilities, width, n_classes)` runs before loading with the
  planned class count and the width the estimator receives: the design width
  passed through each preprocessing step's `output_width`. The width is None
  when the design width cannot be computed before loading, when a
  preprocessing step has no `output_width`, or when a step returns None (`pca`
  with a fractional or null `n_components`), and a check that needs it is then
  refused (random_forest's `monotonic_cst`) or skipped (random_forest's integer
  `max_features`; with scikit-learn 1.9.1, the version checked, a forest whose
  `max_features` exceeds the columns left after such a `pca` fits without
  error, and `effective_params` records the count used as
  `max_features_fitted`). Splitting, seed loops, inner splits, fold records,
  statistics and comparison are not yours to write.
- A protocol: a `protocol` component declaring `id`, `task_family` (predictor
  or scorer), `test_group_level` (the level whose single group makes up every
  fold's test side, such as session for `within_subject_cross_session`, or
  None) and `supports_inner_split`, with the methods `grouping_level()`,
  `check_capabilities(capabilities)` (`protocols.base.unknown_trials` and
  `exclusion_problems` check trial parameters), `training_trial_ids(capabilities)`
  (or None when the capabilities do not say), and `split(index)`, which returns
  the folds together with notes about anything it skipped. `split` also runs
  on the planning skeleton when one is built: a refusal it raises there
  refuses the plan (`within_session` and `within_subject_cross_session` raise
  CapabilityError when no fold can be made), while a plain ValueError only
  skips the skeleton checks. A protocol that subsamples training rows declares
  `train_stride`, which the plan's training-row guarantee uses. A scorer
  protocol that offers `gallery(capabilities)` lets the verification task check
  each gallery subject's sessions before loading. When `supports_inner_split`
  is true, `inner_split(index, train_rows, seed)` and
  `inner_split_problems(capabilities)` are required too; the built-in
  protocols name their rule in an `inner_split` parameter and store it as the
  attribute `inner_split_rule`, since `inner_split` is the method. The runner
  splits the planning skeleton inside `protocols.base.planning_skeleton()`,
  whose rows stand for trials, not epochs: protocol code asks
  `protocols.base.in_planning_skeleton()` and never infers it from the
  index's shape, so a protocol that counts epochs in `split` must not count
  them on the skeleton (`protocols.base.short_cells` skips it, and
  `short_cell_problems` gives the plan-time check from
  `max_epochs_per_trial`). An optional `fit_pool_warnings(scope)` warns about
  a fold-fitted step's pool under this protocol.
- A representation step: register it with `causal` and `fold_safe`, once (a
  value, or a function of the resolved parameters). A class that also carries
  them as attributes must agree, or registration fails; a step that leaves
  either undeclared is refused when a spec using it is resolved. Declare
  `state_scope`: `none`, `trial` (state restarts at every trial) or `recording`
  (state carried across a whole recording); an undeclared scope counts as
  `recording`, and an unknown one is refused when the run is planned. A step
  that estimates over a whole recording declares `estimation_scope =
  "recording"`. Put what can be checked before loading in `problems(capabilities)`
  (`problems(capabilities, n_bands)` for contrasts and assembly); features
  declare `n_bands(capabilities)`, a contrasts step `n_bands_out(n_bands)` and
  an assembly `output_width(n_channels, n_bands)`, so the plan can compute the
  design width. A new kind of step, beyond features, contrasts, smoother,
  baseline and assembly, needs changes to the spec layer and the runner.
  More optional declarations:
  - `plan_problems(context)` on any montage, features, contrasts, smoother,
    baseline or assembly step, called before loading with a
    `representation.base.PlanContext`: `capabilities`; `channels`, the
    upper-cased names entering the step (the montage's kept electrodes for
    the montage and the features, the features' output channels after them),
    or None; `n_bands`, the band count entering the step as
    `representation.order` places it (a contrasts step before the smoother or
    baseline changes it; None for the montage and the features, or when
    unknown); `features_id`; `reads_waveform`; and `channel_kind`. A montage
    may declare `kept_channels(capabilities)`, and a features step
    `reads_waveform` (default true; `precomputed` is false).
  - `channel_kinds` on every contrasts, baseline, smoother and assembly step:
    the channel kinds it accepts, electrodes only when undeclared. A features
    step that puts something other than electrodes on the channel axis
    declares `channel_kind`, `n_channels_out(n)` and `channel_names_out(names)`,
    and may declare `plan_warnings(capabilities, montage)`. Every built-in
    features step declares `band_contrasts_ok` (false for `hjorth`,
    `session_time` and `covariance`), and a test requires every registered
    features component to; the runner still reads an undeclared flag as true.
  - `order_independent = True` on a step with state whose output does not
    depend on the stream order, so the pre-cut-epochs warning leaves it out.
  - A fold-fitted contrasts, smoother or baseline step registers with
    `fold_fitted` and a `fit_scope` parameter whose choices are
    `fitting.FIT_SCOPES`, documented with `FIT_SCOPE_DOC` and
    `FIT_SCOPE_CHOICE_DOCS`. Its `fit(fit)` receives a
    `fitting.RepresentationFit` and returns an object with
    `apply(features, layout)`, `fitted_values()` (a small JSON mapping for the
    fold record) and `fitted_arrays()` (summarized by the digest). It may
    declare `pool_problems(scope, index, rows, fold_id)` (asked on the
    skeleton folds and again after the real split), `reads_trial_ids`,
    `reads_sides` and `side_by_recording`, and `fit_scopes` when it reads
    several pools; reading a pool it did not declare is refused. The scopes
    are read from the built step by `fitting.fit_scopes_of` (its
    `fit_scopes`, or its one `fit_scope`, as a parameter, an attribute or a
    property), and the same declaration sets `derived.fold_safe`,
    `derived.fit_scopes` and the plan's pool checks. No step may
    carry state or estimate across recordings.
- A preprocessing step: a `fold_step` component whose `fit(x)` returns an
  object with `transform` and `effective_params`. Declare `output_width(width)`,
  the column count the step hands on given the count it receives (which may be
  None): `standard_scaler` returns what it receives, and `pca` returns an
  integer `n_components`, or None for a fraction or null. A step without
  `output_width` leaves the width unknown to every step after it and to the
  estimator. An optional `problems(width, min_rows=None)` is called once with
  the width that step receives and, when the skeleton gives a training-row
  guarantee, once more with width None and that guarantee. A step that needs
  more than its training rows declares `fit_needs`, a list or tuple of names
  from `context.FIT_NEEDS` (`labels`, `groups`, `columns`, `seed`,
  `test_subjects`), as an attribute or a property (a method is refused), and
  is then fitted as `fit(x, inputs)` with a `context.StepFitInputs` holding
  only what it named; `columns` goes to the first step only. It may offer
  `fold_problems(inputs_by_fold)`, which the plan calls for each skeleton fold
  with training rows, with the groups and test subjects filled and the labels,
  columns and seed None; the call is skipped under a `train_stride` above 1.
  An unknown `fit_needs` name is a plan problem when a skeleton exists, and
  always refused at fit. A step that sets the design's rank declares
  `sets_rank` (pca does), which `random_projection` looks for.
- A task: a gallery task can subclass `tasks.verification.GalleryTask`, which
  forms templates and probe units (`score_probes`) and runs the pre-loading
  checks; `identification` does. A task that fits something other than the
  class labels declares `uses_class_labels = False` (regression), so the
  shortcut checks, the null and the unit groups read the target's level. A
  task that draws verification pairs declares `uses_pair_seeds`. A task reads
  the estimator's input only through `FoldContext.inputs(rows)`, naming rows
  by their global row numbers: under a fold-fitted step, `design` and
  `features` hold only the rows in `local_rows`, so indexing them with
  `fold.train` or `fold.test` reads the wrong rows (nothing guards this at
  run time). `permutation_problems(unit, label_level=None, *,
  subject='label_permutation_null', remedy=None)` gives the null's refusals;
  `subject` names what permutes the labels in the messages and `remedy`
  replaces the advice written for the null, which `random_labels` uses with
  `subject='random_labels'`.
- A control: a `control` component with an `enabled` parameter, registered
  with `uses_seed=True` if it draws random numbers, that declares its
  `application_point` (`controls/base.py`); one without the declaration but
  with a `layout` method applies at layout. The points and their methods:
  layout, `layout(index, seed)`; labels, `training_labels(index, fold, seed,
  fold_position)` returning an integer array aligned with `fold.train`, or None
  for an undefined draw, deterministic in (seed, fold, fold_position) since
  every draw is asked up front and held until it runs; design, `match(preprocessing)` (the position of the
  step it replaces, or None) and `fold_step(inner, seed_sequence)`;
  diagnostic, `diagnose(design, index, n_jobs)` and optionally
  `diagnostic_fields(index)`. An enabled control without a known point or its
  methods is refused when the run is planned, and so are two layout controls,
  a control arm without `uses_seed`, a diagnostic with it, a design arm
  whose `match` finds no step, and a labels arm under a scorer task or a task
  with `uses_class_labels` false (unless the control's own `plan_problems`
  already refused the spec). Optional on every control:
  `check_capabilities(capabilities, control_seeds)` (the runner passes the
  resolved `seeds.control`; a hook written before `control_seeds` existed,
  taking `capabilities` alone, is still asked with the capabilities alone,
  since the runner passes the seeds only to a hook that takes a second
  positional argument or `*args`), `plan_problems(ControlPlanContext)`,
  `plan_warnings(capabilities, protocol)`, `fold_warnings(index, folds)`
  (skeleton folds, or the real split when no skeleton was split) and
  `check_index(index)` (the real index, before any fit); on an arm,
  `draw_warnings(n_draws)`, `record_fields(folds)` (a `warnings` list in it is
  copied into the run's warnings) and `paired_fields(paired,
  higher_is_better)`.

