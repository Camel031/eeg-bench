# eeg-bench

繁體中文版：[README.zh-TW.md](README.zh-TW.md)

eeg-bench is an EEG experiment pipeline for people who compare many variants
of one analysis (features, normalization, smoothing, models) and need to know
that two numbers they put side by side were measured the same way. Every
layer can be swapped through a YAML spec, and the program decides from the
spec fields two runs share whether their numbers may be compared.

![The dashboard's run browser over five demo records](docs/images/dashboard-runs.png)

## Why it exists

I wrote it to replace my own earlier research code, a private collection of
scripts for EEG experiments on the SEED dataset. Over time the copies of one
experiment in those scripts stopped agreeing with each other. The 45-fold
cross-session split was copy-pasted into 32 scripts, one Kalman smoother into
18 files with two different alpha values in circulation, and the random
forest recipe into 25 places with four different tree counts. Eleven scripts
silently disagreed about whether the calibration trial was excluded. Two
scripts that claimed to measure the same setting printed two different
numbers.

eeg-bench turns each of those inconsistencies into either a spec field or a
reported error:

- A run is fully determined by a spec plus the data it reads. All settings
  live in the spec.
- Every field of the spec belongs to one of three comparability tiers. Two
  runs that differ in a tier-1 field (dataset, protocol, task, statistical
  rule, the data actually read) are reported as not comparable instead of
  being tabulated side by side.
- Before any data is loaded, a planning step checks the whole spec against
  the dataset and rejects what it can already tell is wrong: a split with an
  empty fold, a causal step that would see a test trial before a training
  trial, a feature step that does not fit the channels the montage kept.
- Results are saved as content-hashed records that are never overwritten, so
  a number can always be traced back to the exact spec, data manifest and
  package versions that produced it.

## Install

Python 3.11 or newer. With [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/Camel031/eeg-bench.git
cd eeg-bench
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

The commands below assume the environment is active, so `eegbench` is on the
path.

Plain `pip install -e ".[dev]"` inside any virtual environment works too. The
core dependencies are numpy, scipy, scikit-learn and PyYAML. The two neural
network estimators (`eegnet`, `dgcnn`) need the optional `torch` extra:
`pip install -e ".[torch]"`. eegbench imports torch only when a spec names one
of them.

## A first run, no EEG data needed

The `synthetic` dataset adapter generates recordings with a known effect,
drift and subject structure, so the whole pipeline can be exercised on a
laptop. The `specs/presets/demo_*.yaml` presets all share the same dataset,
protocol, task and seeds and differ only in the representation or the model.
Each run takes about ten seconds.

```
eegbench run specs/presets/demo_rf_causal_chain.yaml --results-dir runs
eegbench run specs/presets/demo_lda.yaml --results-dir runs
eegbench run specs/presets/demo_other_recordings.yaml --results-dir runs
eegbench compare runs/*.json
eegbench dashboard runs --out runs/dashboard.html
```

`run` prints the headline value, the fingerprint keys and any warnings, then
saves a record. The experiment key depends only on what was measured; the run
key also covers package versions and the source digest, so yours will differ:

```
run          demo_rf_causal_chain
experiment   01c48481f3cc5802   run bdf915c75c6660e3
accuracy     0.9495
causal       True   fold_safe True
coverage     0.667
warning      this run used the synthetic adapter: it exercises the pipeline and says nothing about EEG
warning      estimator 'random_forest' declares itself stochastic but only one model seed is given, ...
saved        runs/demo_rf_causal_chain_01c48481f3cc5802_bdf915c75c6660e3.json
```

`compare` puts the first two records in one group and reports what differs
between them, with a paired subject-bootstrap interval for the difference.
The third preset reads differently generated recordings, so it lands in its
own group and every pair across the two groups is refused, with the reason:

```
demo_lda_<keys>.json vs demo_other_recordings_<keys>.json
  not comparable: the two runs do not share common ground
    data.manifest: '91ea2691d0c8d083eb6722f4' vs '542257feea2984ca98867639'
    dataset.seed: 0 vs 1
```

The dashboard is one self-contained HTML file with a run browser, the
comparison groups, sweeps, a per-run detail view and a view of which folds
train and test on which subject and session.

![The Compare view: shared setup, headline values and the fields that differ](docs/images/dashboard-compare.png)

## Commands

| Command | What it does |
|---|---|
| `eegbench show SPEC` | Resolve a spec and print every field under its tier |
| `eegbench check SPEC` | Plan the spec against the data without running it |
| `eegbench run SPEC` | Plan, run and save a record |
| `eegbench compare RECORD...` | Group records into comparable sets and report differences |
| `eegbench verify RECORD` | Rerun a record's spec and check every fold reproduces |
| `eegbench sweep SWEEP` | Run the product (or zip) of a few spec fields, skipping points already saved |
| `eegbench dashboard [PATH...]` | Write the static HTML dashboard over saved records |
| `eegbench serve` | Serve the dashboard live, with pages to configure and queue runs |

Real datasets are passed with `--data-root DATASET=PATH`, for example
`eegbench check specs/presets/sadt_fatigue_glasses4.yaml --data-root sadt=/data/sadt`.
Exit codes are part of the interface: 0 done, 1 a finding (more than one
comparability group, a fold that did not reproduce), 2 refused, 3 bad command
line, 4 internal error. The full reference is in [docs/cli.md](docs/cli.md).

`eegbench serve` adds a Configure page that builds a spec from the registered
components, checks it before submission, and queues it as a run or a sweep,
plus a Queue page for progress, logs and cancelling. By default it binds to
127.0.0.1 and signs in one browser through a one-time link. A multi-user
server mode over a Unix socket is described in
[docs/serve-deployment.md](docs/serve-deployment.md).

## How a run is put together

A spec has one section per stage. Any section can name a different
registered component:

```
dataset      seed, sadt, ds004902, dortmund, m3cv, synthetic
montage      channel selection and re-referencing
features     de_stft, band_power, hjorth, kurtosis, covariance, log_euclidean_tangent, session_time
smoother     kalman_local_level, ewma, lds, ...      (along time, per trial or per recording)
contrasts    band-to-band contrasts
baseline     causal running mean, warm-up z-score, calibration reference, ...
assembly     how the feature cube becomes a design matrix
preprocessing  steps fitted inside each fold only (standard_scaler, pca, leace)
protocol     within_subject_cross_session, within_session, cross_subject, ...
task         classification, verification, identification, regression
model        random_forest, lda, logistic, svm, ridge, eegnet, dgcnn, ...
controls     label permutation and random projection arms, leakage diagnostics
statistics   subject bootstrap, label permutation null, decision rules
seeds, execution
```

A run goes through four steps: resolve (merge `extends`, fill defaults,
reject unknown keys and out-of-range values), plan (build every component and
check it against the dataset's metadata before loading), execute (stream the
recordings through the representation, fit each fold) and record (write the
fingerprint, per-epoch predictions, statistics and environment).

The three tiers decide what a comparison means:

- Tier 1, the shared setup ("common ground" in the program's output):
  dataset, montage, protocol, task, controls, the declared statistical rules
  and the manifest of the data read. Any difference makes two runs not
  comparable.
- Tier 2, the variable under test: features, smoothing, baseline, assembly,
  preprocessing and model. Differences are listed and the numbers compared.
- Tier 3, reproducibility: run name, seeds, execution settings, package
  versions and source digests. Recorded and shown, never blocking.

A spec can change a field's tier within limits. A tier-1 field may be moved
to tier 2 so it becomes the variable under test. A field that affects the
measured number can never be moved to tier 3. A sweep moves the fields it
varies to tier 2 automatically.
Details: [docs/comparability-and-records.md](docs/comparability-and-records.md).

## Datasets

No EEG data is included in this repository, and none is downloaded. Each
adapter reads a dataset's original release from a directory you point it at,
and you are responsible for obtaining each dataset under its own license or
data use agreement.

| Adapter | Dataset | Labels |
|---|---|---|
| `synthetic` | generated on the fly | any declared level |
| `seed` | SEED emotion dataset | emotion, per trial |
| `sadt` | sustained-attention driving task | alert / drowsy, reaction time |
| `ds004902` | OpenNeuro ds004902, sleep deprivation | normal sleep / sleep deprived, per session |
| `dortmund` | OpenNeuro ds005385, Dortmund Vital Study | eye state; sex, age, identity |
| `m3cv` | M3CV multi-subject, multi-session database | identity; task |

Known quirks of each release (excluded subjects, truncated files, channel
naming) are listed in [docs/spec-reference.md](docs/spec-reference.md#dataset).

## Repository layout

```
src/eegbench/
  spec/            spec resolution, schemas, strict YAML, fingerprints, comparison
  registry.py      component registration: parameters, docs, legacy values
  runner.py        plan (checks before loading), then execute
  datasets/        adapters and the EDF and EEGLAB readers
  representation/  montage, features, smoothers, contrasts, baselines, assembly
  protocols/       how folds are split
  tasks/           scoring for each task
  estimators/      models and fold-fitted preprocessing steps
  controls/        control arms and diagnostics
  statistics.py    subject bootstrap, permutation null, decisions
  record.py        result records: exclusive writes, content hashes, loading checks
  dashboard/       the static dashboard page
  serve/           the web service, job queue and access control
specs/             runnable specs, presets and a sweep
benchmarks/        end-to-end cost at SEED's size on synthetic recordings
tests/             pytest suite, golden record, browser page check
docs/              reference documentation
```

Writing a spec: [docs/spec-reference.md](docs/spec-reference.md). Adding a
dataset, feature, model or control: [docs/extending.md](docs/extending.md).

## Tests

```
python -m pytest
```

The suite runs on synthetic data and takes a few minutes. Tests that read the
real datasets are skipped unless `EEGBENCH_REAL_DATA=1` is set, Linux-only
server mode tests are skipped elsewhere, and torch tests are skipped without
the extra. `tests/test_golden_record.py` checks that a record saved by an
earlier build still loads and reproduces fold for fold, and
`tests/test_reference_transcription.py` checks the SEED random-forest
baseline spec against a line-by-line transcription of the script in my earlier
private research code. A browser check
of the serve page is in `tests/page/serve_page_check.mjs` (needs Node and
Chrome).

## Status and limitations

This is research software at version 0.1, written by one person.

- The SEED random-forest causal baseline (`specs/seed_rf_causal_baseline.yaml`)
  is written and checked against the script in my earlier private research
  code, which is not published, but it has not been run on the real SEED
  data with eeg-bench yet.
- Server mode of `eegbench serve` was developed on Windows. The code paths
  that identify users through Unix socket peer credentials have not run on
  Linux yet; see section 9 of [docs/serve-deployment.md](docs/serve-deployment.md).
- Not implemented: cross-frequency coupling features, a `cross_dataset`
  protocol, electrode coordinates with nearest-neighbor substitution for
  missing channels, overlapping epochs, block permutation nulls for
  epoch-level labels, and batched waveform loading for the torch models.
- A record holds per-epoch predictions, so records can be several megabytes.
  Keep specs under version control and records outside the repository.

## License

MIT. See [LICENSE](LICENSE).
