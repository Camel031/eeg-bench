# eeg-bench

A swappable EEG experiment pipeline where the legality of a comparison is
guaranteed by the system rather than by anyone remembering.

The failure this is built against is documented, not hypothetical: in the
pipeline this replaces, the 45-fold cross-session mask was copy-pasted into 32
scripts, one local-level Kalman recursion into 18 files with two different
alpha values in circulation, the random forest recipe into 25 places with four
different tree counts, and 11 scripts silently disagreed about whether the
calibration trial is excluded. Two scripts measuring the same setting printed
two different numbers.

So: a run is fully determined by a declarative spec plus the data it reads,
every field sits in a declared comparability tier, and two runs whose tier-1
fields differ are refused rather than tabulated side by side.

## Install

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

## Commands

```
eegbench show specs/seed_rf_causal_baseline.yaml
eegbench check specs/seed_rf_causal_baseline.yaml --data-root seed=/data/SEED/SEED_EEG
eegbench run specs/synthetic_smoke.yaml --results-dir runs
eegbench compare runs/<record-a>.json runs/<record-b>.json
eegbench verify runs/<record-a>.json
eegbench sweep specs/sweeps/synthetic_coverage.yaml --results-dir runs
eegbench dashboard runs --out runs/dashboard.html
eegbench serve --results-dir runs
eegbench --log-file show.log show specs/synthetic_smoke.yaml
```

- `show` resolves a spec and prints every field under its tier. Its keys are
  the spec's alone, before the data manifest, so they are not the keys in a
  record's file name.
- `check` plans the spec against the data without running it, so every refusal
  that can be decided before loading happens here. It prints the dataset's
  capabilities, the protocol, task and estimator, the seeds, the record's keys
  (experiment, run and data manifest) and the plan's warnings.
- `run` plans, runs and saves a record named `<run name>_<experiment>_<run>.json`
  in the results directory: `--results-dir`, else `execution.results_dir` in
  the spec (a relative path is taken relative to the directory of the spec
  file named on the command line, not the working directory), else the
  environment variable `EEGBENCH_RESULTS_DIR`, else `~/eegbench-runs`. `--out`
  names the exact record path instead. A record is never overwritten. After
  planning and before the run starts, an `--out` path is refused when it
  exists, when a `.log` or `.failed.log` of the same name exists, or when it
  cannot be written (it lies under a file, say); without `--out`, the chosen
  path is checked for writing the same way. Without `--out`, a record name
  counts as free only when its `.json`, `.log` and `.failed.log` are all
  unused, so a second record of the same run on the same data, or a record
  whose name still has a log left behind, is saved under a numbered name
  (`_2`, `_3`, ...), and `run` prints a note when an earlier record of the
  same run on the same data exists and can be read. When another process
  takes the name, or its log names, while the run computes, the record is
  saved under the next free name. With `--out`, a record path taken in the
  meantime is refused, while a log name taken in the meantime is not: the
  record is saved at the `--out` path, and the run log, when its own name was
  taken, gets a numbered name (`_2`, ...).
- `compare` groups any number of records by common ground (data manifest
  included) so that every pair inside a group is comparable. Comparability is
  not transitive (a record that declares no statistical rule is comparable
  with two records that declare different rules, and those two are not
  comparable with each other), so the records are visited in the order of
  their fingerprint keys (experiment, then run), not in the order they were
  given in, and each joins the first group all of whose members it is
  comparable with. The groups, their number and with it the exit code do not
  change when the same records are listed in another order; the groups are
  printed in the order of their first member on the command line. Every pair
  is shown: a comparable pair gets its axis differences and numbers, also when
  its two records ended up in different groups, and a pair without common
  ground prints `not comparable:`.
  The headline difference and the per-run differences are reported only when
  both records hold fold records and list the same
  model and control seeds; a paired interval also needs the same task,
  subjects and scored units, and otherwise the report says why there is none.
  A clash is two records with the same experiment key, on the same data, with
  the same seeds, that report different numbers. The clash message puts it
  down to code or package versions only when an `environment.*` field differs;
  otherwise it names the recorded differences (those that do not block), or
  says that nothing recorded explains it. A record without fold records is
  listed as having no numbers. A hardware difference is noted, and so is a
  record whose data checksums came from a persistent hash cache; timing is not
  compared, since it differs on every run.
- `verify` reruns a record's own spec on this machine and compares every
  fold's rows, not only the headline value.
- `sweep` expands a sweep file (the product or the zip of its axes), moves each
  swept common-ground field to the axis under test explicitly, and runs the
  combinations one after another. Each combination is planned first and
  skipped when the results directory already holds a record of it: a file
  named with the same experiment and run keys, which include the data
  manifest, that loads and whose fingerprint carries those keys. A file with
  such a name that cannot be read, or that holds another run, gets a printed
  `note` line and is not used, so the combination runs again. A relative
  `execution.results_dir` is taken relative to the sweep file's directory. It
  ends by comparing the records of all combinations. A sweep file declares
  `spec` (a path relative to the sweep file), `axes` and, optionally, `mode`,
  and nothing else. Each axis is a dotted path to a field inside a mapping,
  with a non-empty list of values that can be written as JSON. Refused are an
  axis that goes through a list (such as `preprocessing`), an axis `run` or
  `run.*` (every combination keeps the base spec's run name, by which the
  sweep finds its records again), a base spec whose `run` section or
  `comparability.tiers` is not a mapping, and a `spec` path the system cannot
  use (one holding a NUL character, say).
- `dashboard` writes one self-contained HTML page over saved records: record
  files, directories of records (their own `*.json` files, not those of
  subdirectories), or, with no path, the results directory (`--results-dir`,
  else `EEGBENCH_RESULTS_DIR`, else `~/eegbench-runs`). The page has five
  views: a run browser that filters on any fingerprint field; the
  comparability groups, with the pairs `compare` reports and, between groups,
  the fields that refuse the comparison; the sweeps inside each group; one run
  in detail; and its protocol, that is which folds test and train on which
  subject and session. Groups, per-field differences, headline differences and
  paired intervals come from the same comparison engine as `compare`
  (`--paired-n` and `--paired-seed` mean the same), and per-fold values come
  from each task's `fold_values` over the stored predictions, so nothing is
  refitted and no metric is computed a second way. The page loads nothing from
  the network and can be opened from a file share. `--out` must end in
  `.html`; without it the page is `dashboard.html` in the first directory
  given, or beside the first record file. An existing page there is replaced,
  since a page can always be rebuilt from its records. A `.json` file that
  does not load as a record is named in a `note` line and in the page.
- `serve` shows that same page live, and lets it start runs. In local mode it
  binds a port on `127.0.0.1` (`--port`, else a free one) and prints a one-time
  link. Opening the link signs in one browser, by handing it a credential the
  page sends with every request; a second use of it, or any other browser, is
  told to open the printed link instead. It reads and writes the results
  directory (`--results-dir`, else `EEGBENCH_RESULTS_DIR`, else
  `~/eegbench-runs`) and leaves its own log beside the records as
  `eegbench-serve.log`. The page has the dashboard's five views and two more:
  Configure, which builds a spec from the service's own catalog of components
  and fields, says what each point would do before anything is submitted, and
  submits it as one run or as a sweep; and Queue, which watches what was
  submitted, reads a job's log and spec, and cancels one. A job is a directory
  under the queue directory (`<results dir>/jobs` by default) and its run is
  its own process, so a job outlives the service and is read back from disk
  when the service starts again. `--config serve.yaml` can instead put the
  service in server mode, where it listens on a Unix socket, the kernel names
  the account behind every connection, and everyone the socket admits shares
  one results directory and one queue. Server mode needs Linux and is written
  up for an administrator in `docs/serve_deployment.md`.

### Exit codes, messages and logs

- 0: done. For `compare`, every record is in one comparability group, every
  record holds fold records, and there is no clash; for `sweep`, every
  combination ran or was skipped, every record holds fold records, and there
  is no clash; for `verify`, every fold reproduced; for `dashboard`, the page
  was written and every `.json` file it was given loaded as a record. A sweep
  prints its comparability groups but does not fail on them, since a sweep over
  data or common ground makes several on purpose, and neither does a dashboard.
- 1: `compare` found more than one comparability group, a record without fold
  records, or a clash; `sweep` found a record without fold records or a clash;
  `verify` did not reproduce; or `dashboard` left out a file that does not load
  as a record (the page is written anyway). A pair that does not share common ground
  prints `not comparable:` on stdout; that is a finding, not a refusal.
- 2: refused. stderr starts with `refused:`. When there is more than one reason
  the message continues on further, indented lines, and for `run` and `sweep` a
  line `log: <path>` follows that names the run log, when there is one.
- 3: the command line itself is malformed; argparse prints its usage and an
  error line. That includes a `--data-root` that is not
  `DATASET=PATH` with a registered dataset and a non-empty path, a
  `--paired-n` below 1, a `--paired-seed` outside 0 to `2**32 - 1`, a
  `--log-file` that does not end in `.log`, so that a record or a spec is never
  appended to, and a `dashboard --out` that does not end in `.html`, so that a
  record or a spec is never replaced. A `dashboard` with no readable record, or
  with an `--out` it cannot write, is refused (2).
- 4: an internal error, meaning an exception that eegbench did not turn into a
  refusal, which is a defect in eegbench. stderr says
  `eegbench failed with an internal error`, followed by `; log: <path>` when
  there is a run log, then `; the traceback follows` and the traceback, which
  is also written to the log files. The command returns 4 instead of letting
  the exception propagate, so a program error is never dressed up as a
  refusal.
- 130: interrupted by KeyboardInterrupt. stderr starts with `interrupted`,
  followed by a `log: <path>` line when there is a run log.
- 141: stdout was closed before the command finished writing (piping into
  `head`, for example). Python reports this as BrokenPipeError on POSIX and as
  OSError with errno EINVAL on a Windows pipe; the command flushes stdout
  before it returns, so either is caught. It ends without a traceback, points
  stdout at the null device so nothing more is written to the closed pipe, and
  the `--log-file` log, when there is one, notes the closed stdout. A run log
  that was still open at that moment ends in `.failed.log` with the same note,
  not as an internal error.

While a command runs, the log lines eegbench sends to the console (a planning
warning, a cache that cannot be read) and Python warnings (scikit-learn's, for
example) are held back from stderr. eegbench's log lines reach the log files as
they happen; Python warnings are written to the run log when it closes and to
the `--log-file` log when the command ends. stderr gets both only after the
command's own messages (`refused:`, `interrupted`, the internal-error line and
its traceback, or the result): first each distinct warning once, as
`warning: <category>: <message> (<file>:<line>)`, with ` (xN)` added when N
identical warnings were recorded (under Python's default warning filter, a
warning raised repeatedly from the same code location is normally recorded
only once, so N can be lower than the number of times it was raised), then
the held console log lines (at most the last 100,000; when more arrive, the
earliest are dropped and a `note:` line says how many). So stderr starts with
`refused:` on a refusal, and the `log:` line is not necessarily the last line
on stderr. The cost is that a long run shows no live log on the console; use
`--log-file` for one. `run` still prints its progress to stdout as it goes,
unless `--quiet`.

`run` and `sweep` create a log named `<run name>_<spec experiment>.pending.log`
in the results directory before planning, so a refusal during planning leaves
a trace too. The pending log is created exclusively, under a numbered name
such as `<run name>_<spec experiment>.pending_2.log` when that one exists, so
concurrent runs never share a log. A refusal while reading the spec or sweep
file itself leaves no log, since the results directory can come from that
file. When the run ends, the log is moved to a name that must still be free
(a hard link that fails when the name is taken, then removing the pending
name; where the link fails for another reason, a replace once the name is
found free):

- after success, the record's name with `.log`;
- after a refusal, a failure or an interruption (by KeyboardInterrupt, for
  example), the record's name with `.failed.log` once the record path has
  been chosen, which happens after planning and the record-path checks, and
  `<run name>_<spec experiment>.failed.log` before that.

A name that is taken gets a number (`_2`, `_3`, ...). If the log cannot be
moved under the record's name, it goes under the spec's name,
`<run name>_<spec experiment>` with the same suffix; if that fails too, it
keeps its pending name. For a run that did not succeed, the `log:` line then
reads `log: <path> (kept under its pending name: <reason>)`; a successful run
prints no `log:` line and logs the warning
`the run log stays at <path>: <reason>` instead. An interrupted run's log says
`interrupted by KeyboardInterrupt`, and the `log:` line is printed for it too.
A sweep combination that is skipped discards its pending log.
`--log-file PATH`, given before the subcommand, writes an extra log for any
command.

## Writing a spec

A spec needs `dataset`, `features`, `task` and `model`. An omitted component
section falls back to a neutral choice rather than to the design document's
section 16: montage `all_channels`, contrasts `none`, baseline `none`, smoother
`none`, assembly `flatten`, protocol `within_subject_cross_session`, and no
control. Section 16 itself is `specs/presets/design_section16.yaml`, for
`extends`: a spec that names a parent file (a path relative to its own
directory) is merged into the parent mapping by mapping, and a cycle of
`extends` is refused. A component section written as its id alone
(`smoother: ewma`) is read as `{id: ewma}` before merging, so both spellings
merge alike: a section that names another id than the parent's replaces the
parent's section, and one that names the same id, or gives parameters without
an id, keeps the parent's component and its other parameters.
Undeclared keys and out-of-range values are refused. Every seed, including a
statistics seed, one written inside a control and the synthetic dataset's
`dataset.seed`, must lie between 0 and `2**32 - 1`. Among the other value
limits, random_forest's `monotonic_cst` entries must be -1, 0 or 1, and a
`class_weight` mapping must give each task label a positive finite weight no
larger than 1e12.

Spec and sweep files are read strictly. A repeated key, and a key that is not a
string, are refused. Only decimal notation makes a number: `1_000`, `-3`, `.5`
and `5e-2` are numbers, while YAML 1.1's octal, hexadecimal, binary and base-60
forms (`010`, `0x1F`, `0b11`, `1:30`) and dates (`2024-01-01`) stay strings, so
a numeric field given one of them is refused. A value that cannot be hashed
into the fingerprint, which can reach a spec given as a Python mapping, is
refused with its field named, and every value of `execution.data_roots` must
be a string or null; null leaves that dataset without a root unless
`--data-root` gives one.

Two spellings of one setting give one key. The protocol's `subjects`,
`sessions`, `test_sessions`, `test_trials`, `exclude_trials`,
`gallery_subjects` and `training_subjects` are stored sorted, as whole numbers
(`2.0` is 2); a value that is not a whole number, or one listed twice, is
refused. SEED's `dataset.subjects`, `sessions` and `trials` are stored sorted
and without repeats, and a value that is not a whole number is refused.
`seeds.model` and `seeds.control` are stored sorted (a seed listed twice is
refused), and a `de_stft` band set, named or written out, is stored with float
edges; written out as a mapping, it takes only `name` and `edges`. A spec path
the system cannot use (one holding a NUL character, say), a YAML file nested
too deeply to parse, and an integer too large for a float parameter are
refused rather than raising an internal error.

### Labels and scored units

- A dataset declares the level its label is inherited from: subject, session,
  trial or epoch. The design document's "trial or block" level is the trial
  level here: a dataset whose label changes per block writes each block as a
  `trial_id` (an adapter may declare `LabelLevel("block")`, which is the trial
  level), and the shortcut checks group it like a trial. The replayed-stimulus
  warning compares trial ids, so a `trial_id` must also identify the stimulus.
- The shortcut check compares the declared label level with the protocol's
  grouping level before loading, and checks the actual folds after splitting.
  A session-level label under a protocol that tests one session per fold
  (`within_subject_cross_session`) is refused before loading, since every fold
  would test a single class.
- `task.scored_unit` is applied when summarising, from per-epoch predictions:
  `epoch`, `template` (k consecutive scored epochs of one trial), `trial_mean`
  or `session_mean`. A unit's vote, by majority or by summed probability, goes
  to the lowest label code when it ties. A template drops the scored epochs at
  a trial's end that do not fill k. Per run, `summary.n_scored` counts scored
  units and `summary.n_scored_epochs` counts the epochs the coverage rule kept,
  the dropped tail included, so the epochs that entered template units are
  `n_scored` times k.
- `task.coverage.skip_after_boundary_sec` drops, from training, scoring or both
  (`applies_to`), every epoch whose position in hops from the trial's start,
  round(onset / hop), is below ceil(skip / hop). The plan's checks count the
  skipped epochs the same way, so a hop that is not a whole number of seconds
  cannot make the run drop one more epoch per trial than the plan checked. A
  skip that drops every epoch of even the longest trial is refused when the
  run is planned, from training and from scoring alike.
- `task.aggregation: per_fold_mean` averages (fold, test subject) cells, which
  is the mean over folds under the built-in classification protocols, each of
  whose folds tests one subject; `summary.aggregation_note` says so.
- A verification run scores every probe unit against every gallery template.
  Its `summary.value` is the mean of the per-run equal error rates, a run
  being one control seed with one model seed and pooling its own pairs;
  `per_seed` averages a model seed's runs over its control seeds, and
  `summary.aggregation_note` says so. The subject bootstrap and materiality use
  the same mean of per-run rates. The bootstrap weights each pair by its probe
  subject only: a subject a resample leaves out still has its template scored
  as an impostor, and a subject drawn twice does not count twice as the
  claimed identity. Under `verification_gallery`, a gallery subject without
  both the enrolment and the probe session is refused before loading.
- `statistics.label_permutation_null.unit: cell` is refused before loading for
  an epoch-level label (neighbouring epochs are not exchangeable, which would
  make the null too narrow) and for a session- or subject-level label; use
  `subject_flip` on a binary label space.

### Dataset

- Epoch length is a dataset parameter, `dataset.epoch_sec`. For SEED it must be
  a whole number of samples at 200 Hz, and exactly 1.0 when the trial length or
  precomputed features come from the shipped feature files
  (`trial_length_from: extracted_features`, the default); both are refused when
  the spec is resolved. `features.de_stft.win_sec` must equal the dataset's
  epoch length, which is refused when the run is planned, and its `hop_sec`
  must equal `win_sec`. When the window matches the epoch length, or the
  dataset does not declare one, the plan also refuses a band that holds no
  STFT bin, and refuses a window of more than 10,000,000 samples without
  building its frequency grid.
- With `trial_length_from: waveform`, a trial gives floor(samples / samples per
  epoch) epochs, and the samples left at its end are dropped without a warning.
  With `extracted_features`, a trial has as many epochs as the shipped feature
  file has rows, and the waveform past them is dropped too.
- SEED is refused before loading when a file name writes the subject with a
  leading zero (`01_<date>.mat`), when the raw files of two sessions have
  identical content, when a shipped feature (`de_LDS`, `de_movingAve`) does not
  have the raw file's channel count and five bands, or when a `.mat` file
  cannot be read. `clip_order_permutation` with `rng_scope: global_walk` warns
  unless the selection is SEED's complete walk: all 15 subjects on disk, each
  with exactly three sessions, and no subset of subjects, sessions or trials.
- The synthetic adapter refuses, when the spec is resolved, more than it
  exists to exercise: over 100,000 recordings (`n_subjects` times
  `n_sessions`), 4,096 channels, 100,000 trials, 10,000,000 epochs in total, or
  1,000,000 samples per epoch (`epoch_sec` times `fs`).

### Montage

- A named set writes its channel list, its channel count and, for `all62`,
  SEED's 62 channel names (`expect_names`) into the resolved spec, so all of it
  is in the fingerprint.
- `all62` keeps the recording's own channel order and requires the recording
  to hold exactly SEED's 62 channel names.
- The fixed sets `glasses4`, `glasses4_t7`, `t7tp7` and `ten_twenty_19` refuse
  `on_missing: drop` when the spec is resolved, since dropping a channel would
  make a different set under the same name; use `custom` for that. `all62` and
  `all_channels` accept `drop` but have no fixed list to drop from, so nothing
  is dropped.
- Under `on_missing: error`, the default, a channel the dataset does not list
  is refused when the run is planned, and again per recording.

### Representation order, band contrasts and the design width

- `representation.order` lists `features`, `smoother`, `baseline` and
  `assembly` once each, starting with `features` and ending with `assembly`.
  The default, `[features, smoother, baseline, assembly]`, is the reference
  pipeline's order. A time-varying smoother and a running mean do not commute,
  so the order is a field, in tier 2.
- Band contrasts can be taken in two places. The `contrasts` section
  (`id: band_contrasts`, with `band_contrasts: adjacent_4` by default) is a step
  of its own that appends the contrasts to the band axis wherever
  `representation.order` puts it: when the section is set, the order must list
  `contrasts`, and when it is `none` (the default), the order must not. The
  assembly's own `band_contrasts` takes them after the baseline instead. Under
  a running-mean baseline the two places give the same numbers in float64 up to
  rounding, but the random forest casts the design matrix to float32, where a
  few cells round differently and a tree can split differently; under the
  z-scoring baselines, which divide, they give different numbers. The SEED
  milestone spec uses the step, before the baseline, as the reference does.
- The plan computes the design width from the montage's channel count, the
  band count after contrasts and the assembly's parameters, and records it as
  `derived.design_columns_expected`; the run checks the matrix it built against
  it, and a mismatch is a defect in eegbench. When the width cannot be computed
  before loading, the plan says why in a warning. Features that do not declare
  a band count are refused when band contrasts are requested. Column names are
  not written to the record; the estimator gets them in `FoldMeta.column_names`.
  The run also refuses a design matrix that holds NaN or infinite values, which
  a step produces when it divides by or takes the log of something that
  reached zero, or when a parameter such as `eps` is too small.
- `contrast_lag`'s `lags_sec` are declared in seconds: each must be a finite
  number (a boolean or a string is refused), 0 must be among them, none may be
  negative or listed twice, and each must be a whole number of epochs at the
  dataset's hop.

### Execution and seeds

- `execution.n_jobs` (default -1) and `execution.device` (default cpu) are
  tier-3 fields. `execution.data_roots`, `cache_dir` and `results_dir` are
  machine configuration and are left out of the fingerprint.
- `execution.cache_dir` turns on the feature cache for the dataset, montage and
  features steps. Its key is those three sections, the data manifest, the
  eegbench and package versions, and the source digest of any of those three
  components registered from outside eegbench; when such a source cannot be
  located, the cache is not used and the run warns. A `cache_dir` that names
  an existing file is refused when the run is planned. A cache entry that
  cannot be read, including one whose metadata lacks the montage record, is
  computed again, and one that cannot be written is skipped; both log a
  warning.
- The plan checksums every file the data manifest lists through the dataset
  adapter's hash cache. By default each adapter instance keeps its own
  in-memory cache and every plan builds new adapters, so a plan hashes each
  file once, and a later plan in the same process hashes it again. Loading
  does not go through that cache: the SEED adapter hashes the bytes it reads
  for each recording, and the run refuses a recording whose manifest row then
  differs from the plan's, both in the full pass and when a waveform estimator
  re-reads a recording. `execution.hash_cache: true` (default false; without
  `cache_dir` the plan refuses it) keeps checksums across plans and processes
  in `cache_dir/file_hashes.json`, keyed by path, size, modification time, file
  id and `st_ctime`, and the plan warns about it. On POSIX `st_ctime` changes
  on every write, including the one that restores a copied file's modification
  time, so an edited file is hashed again. On Windows `st_ctime` is the
  creation time, so a file edited in place that keeps its size and
  modification time is not re-hashed: the data manifest, the record keys, the
  sweep's resume check and a feature-cache hit all reuse the old checksum. The
  SEED adapter still hashes the bytes it loads and refuses a recording that
  does not match the plan, but a feature-cache hit loads nothing. Such a record
  says `data.checksum_source: persistent_cache`, and `compare` notes it. Leave
  the option off where data files may be edited in place. A `file_hashes.json`
  that cannot be read, that cannot be parsed as JSON (one nested too deeply to
  parse included), or that holds anything other than a JSON object whose values
  are all strings is rebuilt with a logged warning, except that a file holding
  JSON `null` is rebuilt without one. When the file cannot be written, a
  warning is logged and the adapter keeps its checksums in memory only.
- `seeds.model` defaults to `[42]`. A stochastic estimator given one model seed
  runs with a warning; a deterministic one uses only the first seed.

## The mechanism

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
  versions, and `environment.components.<name>` (a section, `controls.<id>` or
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
fills it only from the value the component declares as its behaviour before
the parameter existed (`legacy=` at registration), never from today's default;
without a declaration, the missing field is a difference in its tier. Declared
today: `balanced_accuracy_classes: present` for `classification`,
`pairs: all` for `verification`, `rng_scope: global_walk` for
`clip_order_permutation` (today's default is `per_recording`, so an older
record without the field differs from a new run on the default), and
`initial_state: first_observation` for `kalman_local_level` and `ewma`. A
legacy value for a parameter the component does not declare fails
registration.

When one run declares a statistical rule and the other does not, the
difference is shown with a note: the numbers are comparable, the decisions
drawn from them are not. When both declare it and it differs, the comparison
is refused.

Before any data is read, the plan builds every component and refuses what it
can decide from the spec and the dataset's capabilities. It also splits a
skeleton of the dataset (one row per trial of every recording) and lays out
every control seed's stream on it. A protocol that raises a refusal on the
skeleton refuses the plan, and so does a fold with no test row, a predictor
fold with no training row, a stream in which a step that carries state would
see a test trial before a training trial, and a fold step that needs more
training rows than the smallest fold is guaranteed to have. That guarantee,
`derived.min_training_rows_planned`, is the smallest, over the folds that have
training rows, of ((n - 1) * stride + 1) * floor(e / stride), where n is the
fold's skeleton training rows, stride is the protocol's `train_stride` (1 when
it has none), and e is the fewest training epochs a trial keeps after
coverage. There is no guarantee (null, and nothing is refused on it) when no
fold has a training row, or when e is smaller than the stride, since striding
may then keep a trial's epochs or skip them all. The skeleton is not built when
it would exceed 2,000,000 rows (recordings times trials,
`runner.MAX_SKELETON_ROWS`), or when its rows times the number of subjects
would exceed 20,000,000 (`runner.MAX_SKELETON_CELLS`, since a
leave-one-subject-out split holds nearly every row once per subject): the plan
then says so in its warnings, which `check` prints and the record keeps,
records the guarantee as null, and the stream is checked for leaks only after
loading. Under a protocol that splits one recording across a fold, a step that
estimates over the whole recording is refused too. A step that is not fold
safe is refused in the representation layer; it belongs in the
`preprocessing` section, fitted inside each fold.

### Records

A record is compact, single-line JSON with schema version 3 and a sha256
`content_digest`. It holds per-epoch predictions: the record of
`benchmarks/seed_scale.py`, with one model seed and one control seed, has 45
folds of 2,800 rows each (the benchmark excludes trial 2, so each held-out
session keeps 14 trials of 200 epochs) and is 5.0 MB, and the size grows with
the number of fold records, which is folds times model seeds times control
seeds (`docs/milestone_seed_0787.md`). Keep specs and sweep files under version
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
2 (refused). The digest has no key: it catches accidental edits and edits that
did not recompute it, not a forgery that does, although editing the spec, the
fingerprint's tiers or the manifest on one side only is caught by the
consistency checks.

## Layout

```
src/eegbench/
  spec/            resolution, schemas, strict YAML, fingerprints, comparison
  registry.py      named components, their parameters, flags and legacy values
  epochs.py        the unified epoch representation and its invariants
  stream.py        streaming order and reset segments for causal steps
  capabilities.py  what an adapter offers
  shortcuts.py     does this split cut the shortcut the label offers
  datasets/        seed, synthetic
  representation/  montage, features, contrasts, smoother, baseline, assembly
  protocols/       within_subject_cross_session, within_session, cross_subject, verification_gallery
  tasks/           classification, verification
  estimators/      random_forest, cosine, fold steps (standard_scaler, pca)
  controls/        clip_order_permutation
  context.py       what one fold is handed, including lazily read waveforms
  runner.py        plan (negotiate and fingerprint before loading), then execute
  statistics.py    subject bootstrap, label permutation null, materiality, decisions
  record.py        fold and result records: written exclusively, content-hashed, loadable, versioned
  environment.py   code and package versions, component source digests, hardware
  dashboard/       payload.py (records to one JSON payload), page.py (injection), template.html (the page)
  serve/           config.py, access.py and security.py (the two doors), channel.py (the Unix socket),
                   transport.py (HTTP), catalog.py, check.py, app.py (the routes), jobs.py, jobrun.py
  compare_records.py, verify.py, sweep.py, cache.py, cli.py, logs.py, errors.py, values.py
specs/             runnable specs, a sweep, and the design document's section 16 preset
benchmarks/        seed_scale.py: end-to-end cost at SEED's shape on synthetic recordings
docs/              deviations from the design document, runner design, milestone, backlog
```

## Adding things

Components are registered with `eegbench.registry.register(kind, id, defaults=...)`,
which declares every parameter a component accepts, with its types and
choices; an undeclared parameter is refused when a spec is resolved. Pass
`docs=` (one to three sentences per parameter) and `choice_docs=` (one sentence
per declared value): the configure page shows them as tooltips, registration
refuses a description of a parameter or value that does not exist, and
`tests/test_parameter_docs.py` fails for a built-in parameter or value left
undescribed. The plain sections describe their fields with `FieldSpec(doc=...,
choice_docs=...)` in `eegbench/spec/schema.py`.

- A dataset: a `dataset` component with `id`, `identity_fields` and
  `hash_cache`, and these methods:
  - `capabilities(root)`: what negotiation may ask, cheap enough to run before
    loading, describing the selection rather than the whole disk: subjects and
    `recordings`, session ids, `label_level` and `label_names`, `trial_ids`,
    `trial_labels` when a trial's label is fixed, channel names, `fs`,
    `epoch_sec` and `hop_sec`, the shortest and longest trial in epochs, and
    whether stimuli repeat.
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
  adapter's import line to `datasets/__init__.py`.
- A model: an `estimator` component declaring `family` (predictor or scorer),
  `input_kind` (design, features or waveform), `is_stochastic` and
  `needs_inner_split`, and for a predictor `provides_scores`. A predictor's
  `fit(x, y, meta, seed)` returns an object with `classes`, `predict` (one
  label code per row), `decision_scores` (None, or a finite rows by classes
  array aligned with `classes`, which must then be distinct label codes of the
  task) and `effective_params`; a fold whose outputs break these rules is
  refused. A scorer's `fit(x, subject_ids, meta, seed)` returns an object with
  `enrol(x)`, `score(templates, probes)`, which must return a finite (probes,
  templates) array, and `effective_params`; a scorer that learns from training
  subjects declares `needs_training_subjects`. An optional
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
  `inner_split_problems(capabilities)` are required too.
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
- A preprocessing step: a `fold_step` component whose `fit(x)` returns an
  object with `transform` and `effective_params`. Declare `output_width(width)`,
  the column count the step hands on given the count it receives (which may be
  None): `standard_scaler` returns what it receives, and `pca` returns an
  integer `n_components`, or None for a fraction or null. A step without
  `output_width` leaves the width unknown to every step after it and to the
  estimator. An optional `problems(width, min_rows=None)` is called once with
  the width that step receives and, when the skeleton gives a training-row
  guarantee, once more with width None and that guarantee.
- A control: a `control` component with an `enabled` parameter, registered
  with `uses_seed=True` if it draws random numbers. It must set the streaming
  order through `layout(index, seed)`; an enabled control without one is
  refused when the run is planned, and only one ordering control may be
  enabled. `check_capabilities(capabilities)` and
  `plan_warnings(capabilities, protocol)` are optional. A control that needs
  another application point, such as the design matrix or the training labels,
  needs a runner change.

## Status

The first milestone, reproducing 0.787, is encoded in
`specs/seed_rf_causal_baseline.yaml` and blocked on data that is not on this
machine; see `docs/milestone_seed_0787.md`. Where this implementation departs
from the design document, and why: `docs/design_deviations.md`. What is not
implemented yet: `docs/backlog.md`.

## Tests

```
.venv/Scripts/python.exe -m pytest tests/
.venv/Scripts/python.exe benchmarks/seed_scale.py
```

`tests/test_reference_transcription.py` builds a miniature SEED tree with the
real 62 channel names and checks that the milestone spec's design matrix, cast
to float32, equals a line-by-line transcription of the reference script bit for
bit, and that every fold predicts the same labels. `tests/test_golden_record.py`
checks that `tests/golden/synthetic_tiny.json`, a record saved by an earlier
build, still loads under the current schema, matches the spec next to it, and
reproduces fold for fold.
