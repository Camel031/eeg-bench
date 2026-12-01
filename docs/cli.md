# Command-line reference

Every `eegbench` subcommand, its exit codes, and how it writes messages and logs. For a first run, start with the [README](../README.md).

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
  capabilities, the protocol, task and estimator, the seeds (and the draws of
  any control arm), the record's keys (experiment, run and data manifest), a
  line to paste under `execution:` that pins the data
  (`expected_data_manifest: "<digest>"`, quoted because YAML reads an
  all-digit digest as a number), and the plan's warnings. A spec whose pin
  does not match the data is refused by `check` as by `run`, so the line is
  printed only for the spec without the pin. It does not print
  the pair seeds of a verification run.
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
  taken, gets a numbered name (`_2`, ...). The printed result has one
  `control` line per control arm or diagnostic: an arm's value over its
  draws with the paired difference primary minus arm (its interval, and the
  refit P value with its floor, when the record has them), a diagnostic's
  mean accuracy over its control seeds against chance.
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
  subject and session, with a Controls card for the run's control arms and
  diagnostics. Where a classification run's detail view shows its confusion
  matrix, a regression run shows a Regression target panel (target, metric,
  aggregation, direction, chance) and an identification run an Identification
  panel (metric, k, gallery size per fold, probe units, identified units,
  enrollment and probe session, `template_k`, `probe_k`, chance). Per-run and
  per-fold values appear only in the Per-run values and Per-fold values
  panels, where a fold without a value is listed as n/a and drawn as "not
  scored"; the aggregation note appears once, in the headline card. Metric ids
  are shown by name (`rank1` as Rank-1 accuracy, `top{k}` as Top-k accuracy).
  With more than one control seed, the `recording_id_leak` card's headline
  reads "Mean accuracy over N control seeds", the mean of the per-seed
  accuracies in its table and the number the CLI prints; with one seed it
  reads "Accuracy". Groups, per-field differences, headline differences and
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

## Exit codes, messages and logs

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

