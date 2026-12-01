# Comparability tiers and records

How a resolved spec is turned into a fingerprint, when two runs may be compared, and what a saved record contains.

## Tiers and fingerprints

A resolved spec is flattened into dotted fields, each in a tier:

- Tier 1, common ground. dataset, montage, protocol, task, controls, the
  pre-declared statistical rules (`statistics.materiality`,
  `statistics.decision_rule`, `statistics.label_permutation_null.unit`), the
  tier assignment itself (`comparability`), and, in a record, the manifest of
  the data that was read. A difference refuses the comparison and names the
  field.
- Tier 2, the axis under test. features, contrasts, smoother, baseline,
  assembly, representation order, preprocessing, model, and the derived
  `causal` and `fold_safe` verdicts.
- Tier 3, reproducibility. The run name, seeds, execution settings, the counts,
  seeds and confidence of the statistics layer, the eegbench version and source
  digest together with the python, numpy, scipy, scikit-learn and PyYAML
  versions and the installed torch version (null without it), and `environment.components.<name>` (a section, `controls.<id>` or
  `preprocessing.<position>`): the source digest of each component registered
  from outside eegbench (its file, or every file of the top-level package it
  lives in, found from the module's name, so a namespace package without
  `__init__.py` is covered too; `unlocated` when the source cannot be found).
  Recorded and shown, never blocking; a version difference is noted, since a
  numerical difference may come from there.

Hardware (machine, processor, system, CPU count) goes into the record's
`environment.hardware`, and the run's timing (start, seconds, seconds per
stage) into `timing`. Neither is in the fingerprint, and neither are machine
paths. `compare` notes a hardware difference and does not compare timing.

Two keys follow: `run` covers all three tiers, `experiment` covers tiers 1 and
2 and survives a change of machine or package version. Values are hashed and
compared in one canonical form, so the hash and the verdict cannot disagree.
The plan computes the data manifest before loading and adds it to the record's
fingerprint, so the record's file name and the sweep's resume check already
know which data a run reads.

Tiers are configurable through `comparability.tiers`, a mapping from a field or
section path to the integer 1, 2 or 3 (`2.0` and `true` are refused), within
these limits:

- The path must be a field of the spec, or a declared field of a non-component
  section or a registered control parameter that this spec happens to omit.
- `comparability`, `environment`, `derived` and `data` have fixed tiers.
- Common ground may become the axis under test, never a footnote, and what
  changes the measurement stays on the axis: a move to tier 3 is refused when
  the path is, or contains, a field whose default tier is 1 (the statistical
  rules included, and so `statistics` as a whole) or 2 (`model`, `features`,
  `smoother`, `representation` and the other sections that change what is
  measured). Tier 3 holds only what is there by default: the run section,
  seeds, execution settings, and the counts, seeds and confidence of the
  statistics layer.
- A sweep moves each swept common-ground field to tier 2 for you.

A record written before a parameter existed lacks that field. The comparison
fills it only from the value the component declares as its behavior before
the parameter existed (`legacy=` at registration), never from today's default;
without a declaration, the missing field is a difference in its tier. Declared
today: `balanced_accuracy_classes: present` for `classification`;
`pairs: all` and null for the four pair counts for `verification`;
`rng_scope: global_walk` (today's default is `per_recording`, so an older
record without the field differs from a new run on the default) and
`generator: mt19937` for `clip_order_permutation`; `initial_state:
first_observation` for `kalman_local_level` and `ewma`, and `alpha: null` for
`ewma`; `keep_raw: true` for `band_contrasts`; `order: channel_major` for
`flatten`, and `flatten_order: channel_major` and `keep_raw_bands: true` for
`contrast_lag`; `mastoids: [TP9, TP10]` for every montage; `min_epochs_per_cell:
0` for `within_subject_cross_session`, `within_session` and `cross_subject`;
`inner_split` equal to the one rule each of `within_subject_cross_session`,
`within_session`, `cross_subject` and `cross_subject_cross_day` offers; and
`target: none` for `sadt` and `synthetic`. A legacy value for a parameter the
component does not declare fails registration.

Legacy keeps records comparable, not their keys. The new tier-1 fields
(`protocol.min_epochs_per_cell`, `protocol.inner_split`, `montage.mastoids`,
`controls.clip_order_permutation.generator`, `dataset.target`, and for
`verification` the four pair counts `task.n_genuine_per_subject`,
`task.n_impostor_per_subject`, `task.n_genuine_total` and
`task.n_impostor_total`), the new tier-2 parameters with legacy values
(`ewma.alpha` among them), and the new tier-3 fields
`execution.num_workers` and `environment.torch` appear in every resolved spec
that uses those components, so the experiment and run keys of records made
before these parameters were added differ from those of the same run today, and a sweep runs
those points again. `seeds.policy`, `seeds.pair` and
`execution.expected_data_manifest` are written only when set, so they move no
existing key.

When one run declares a statistical rule and the other does not, the
difference is shown with a note: the numbers are comparable, the decisions
drawn from them are not. When both declare it and it differs, the comparison
is refused.

Before any data is read, the plan builds every component and refuses what it
can decide from the spec and the dataset's capabilities. It also splits a
skeleton of the dataset (one row per trial of every recording, each
recording's own trials when the adapter declares `trial_ids_by_recording`)
and lays out every control seed's stream on it. A protocol that raises a
refusal on the skeleton refuses the plan, and so does a fold with no test row,
a predictor fold with no training row, a stream in which a step that carries
state would see a test trial before a training trial, a fold step whose fit
the skeleton folds' groups already rule out (a `leace` concept the protocol
holds constant), a fold-fitted step whose pool is empty or unusable in some
fold, and a fold step that needs more training rows than the smallest fold is
guaranteed to have. Each control's `fold_warnings` is asked on the skeleton
folds too. That guarantee,
`derived.min_training_rows_planned`, is the smallest, over the folds that have
training rows, of ((n - 1) * stride + 1) * floor(e / stride), where n is the
fold's skeleton training rows, stride is the protocol's `train_stride` (1 when
it has none), and e is the fewest training epochs a trial keeps after
coverage. There is no guarantee (null, and nothing is refused on it) when no
fold has a training row, or when e is smaller than the stride, since striding
may then keep a trial's epochs or skip them all. The skeleton is not built when
it would exceed 2,000,000 rows (the sum over recordings of their trials,
`runner.MAX_SKELETON_ROWS`), or when its rows times the number of subjects
would exceed 20,000,000 (`runner.MAX_SKELETON_CELLS`, since a
leave-one-subject-out split holds nearly every row once per subject): the plan
then says so in its warnings, which `check` prints and the record keeps,
records the guarantee as null, and the stream is checked for leaks only after
loading. Under a protocol that splits one recording across a fold, a step that
estimates over the whole recording is refused too. A step that is not fold
safe is refused in the representation layer; it belongs in the
`preprocessing` section, fitted inside each fold.

## Records

A record is compact, single-line JSON with schema version 3 and a sha256
`content_digest`. It holds per-epoch predictions: the record of
`benchmarks/seed_scale.py`, with one model seed and one control seed, has 45
folds of 2,800 rows each (the benchmark excludes trial 2, so each held-out
session keeps 14 trials of 200 epochs) and is 5.0 MB, and the size grows with
the number of fold records, which is folds times model seeds times control
seeds. Keep specs and sweep files under version
control and records outside the repository. Records are written exclusively (a
hard link into place, or an exclusive create where links are unavailable), so
neither a rerun nor a concurrent writer replaces one, and a record that cannot
be written is refused.
Loading checks, in order: readable UTF-8 JSON without non-finite numbers and
not nested too deeply to parse, the schema version (another version is
refused; there is no migration), the required parts and their shapes, a digest
that can be computed (a record nested too deeply for that is refused too) and
matches, a fingerprint whose tiers are 1, 2 or 3 and that hashes to its own run
key, a spec whose top-level keys are all spec sections (a dotted key is not
one) and that flattens to the fingerprint's spec fields, a
`comparability.tiers` in that spec that is a mapping to the integers 1, 2 or 3
(not booleans), fingerprint fields that all belong to a known section,
fingerprint tiers equal to the tiers the record's own spec assigns (its
`comparability.tiers` included), a record `data.manifest` equal to the
fingerprint's `data.manifest` whenever the fingerprint has one (a missing or
null record manifest is refused), and well-formed fold records.
Any failure is a RecordError, so a command that loads such a record exits with
2 (refused).

The schema version stays 3 through the later components; everything they
add is optional, written only when not empty and read back with a default:

- `controls`, one block per enabled control arm or diagnostic. An arm's block
  holds `application_point`, `draws`, `undefined_draws`, `summary`, `folds`
  (its complete fold records, never in the record's `folds`, so statistics,
  `compare` and the dashboard's numbers ignore them) and `paired`:
  `per_draw` (`primary`, `arm` and `primary_minus_arm` of each draw, nulls for
  an undefined one), `mean`, `n_pairs`, `semantics` and `interval`, which is
  null unless `statistics.subject_bootstrap` is declared; its n, seed and
  confidence are then reused and recorded beside the interval. In each
  bootstrap draw the interval averages the same pairs as `mean` (those defined
  at the observed weights); a draw in which any of them is undefined is left
  out and counted in the interval's `undefined_draws`. The difference is always primary minus arm, so for
  an EER a positive value means the main run is worse. `random_labels` adds
  `unit`, `assignments` and `refit_null` (`n`, `not_worse`, `p_value`,
  `p_floor`, `semantics`; the decision rule does not read it);
  `random_projection` adds `replaces` and `ranks` (per draw and fold). A
  diagnostic's block holds its shared fields, `application_point` and
  `per_control_seed`, keyed by the control seed as text (`None` without a
  layout seed). `verify` compares every control field and every arm fold row
  by row.
- `FoldRecord.representation` for a fold-fitted step (see [spec-reference.md](spec-reference.md#fold-fitted-representation-steps)) and
  `FoldRecord.pair_seed` for sampled verification pairs.
- A regression fold record has `kind: regression`, float `y_true` and
  `y_pred`, and `meta.constant_prediction`; its summary names the target and
  has no `confusion_per_run`. An identification fold record has `kind:
  identification`.
- `derived` gains `feature_channel_kind` on every run; `control_points`
  whenever a control is enabled; `arm_seeds` with a control arm;
  `pair_seeds`, `seed_policy`, `non_eeg_reference`, `target_name` and
  `target_level`, `fold_fitted_steps` and `fit_scopes`, and
  `train_side_causal` when they apply. `timing.stages.controls` appears when
  an arm or a diagnostic ran. An arm fold's progress event carries its
  control, and an undefined draw sends one skipped `fold_done` per fold run it
  did not fit, so progress still reaches the total. The digest has no key: it catches accidental edits and edits that
did not recompute it, not a forgery that does, although editing the spec, the
fingerprint's tiers or the manifest on one side only is caught by the
consistency checks.

