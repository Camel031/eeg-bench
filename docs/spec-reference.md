# Spec reference

A spec is a YAML file that fully determines a run, together with the data it reads. This page lists every section and the rules applied when a spec is resolved. The comparability tiers that decide which fields may differ between two compared runs are described in [comparability-and-records.md](comparability-and-records.md).

## General rules

A spec needs `dataset`, `features`, `task` and `model`. An omitted component
section falls back to a neutral choice rather than to the SEED random-forest baseline: montage `all_channels`, contrasts `none`, baseline `none`, smoother
`none`, assembly `flatten`, protocol `within_subject_cross_session`, and no
control. That baseline, as its short summary states it, is
`specs/presets/seed_rf_summary_defaults.yaml`, for `extends`: a spec that names a parent file (a path relative to its own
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
`seeds.model`, `seeds.control` and `seeds.pair` are stored sorted (a seed
listed twice is refused), and a band set of `de_stft`, `band_power`,
`kurtosis`, `covariance` or `log_euclidean_tangent`, named or written out, is
stored with float edges; written out as a mapping, it takes only `name` and
`edges`. The other adapters' `subjects` and `sessions` are stored sorted and
without repeats too; M3CV's `parts` is stored in release order and Dortmund's
`tasks` in trial-id order, each without repeats. Channel names written in a
spec (`custom` channels, `mastoids`, `reference_channel`) are upper-cased. A spec path
the system cannot use (one holding a NUL character, say), a YAML file nested
too deeply to parse, and an integer too large for a float parameter are
refused rather than raising an internal error.

## Labels and scored units

- A dataset declares the level its label is inherited from: subject, session,
  trial or epoch. A "trial or block" level is the trial
  level here: a dataset whose label changes per block writes each block as a
  `trial_id` (an adapter may declare `LabelLevel("block")`, which is the trial
  level), and the shortcut checks group it like a trial. The replayed-stimulus
  warning compares trial ids, so a `trial_id` must also identify the stimulus.
- The shortcut check compares the declared label level with the protocol's
  grouping level before loading, and checks the actual folds after splitting.
  A session-level label under a protocol that tests one session per fold
  (`within_subject_cross_session`) is refused before loading, since every fold
  would test a single class.
- `task.scored_unit` is applied when summarizing, from per-epoch predictions:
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
  both the enrollment and the probe session is refused before loading.
- `template_k` and `probe_k` (verification and identification) are checked
  before loading against each gallery recording's own declared trials
  (`trial_ids_by_recording`, every id in `trial_ids` for a recording it does
  not list, minus `exclude_trials`) times `min_epochs_per_trial`:
  `template_k` against the gallery subjects' enrollment-session recordings and
  `probe_k` against their probe-session recordings, so a short session of a
  training-only subject is not refused. When the dataset declares trials per
  recording, the message names the shortest recording. The bound stays
  conservative: a spec whose trials are longer than the shortest one can be
  refused. After loading, a gallery subject short of epochs, and an
  identification `k` at or above the fold's gallery size, stop the fold
  before the scorer is fitted.
- Verification pairs. `task.pairs: all` (the default) scores every probe unit
  against every gallery template. `pairs: sampled` draws each pair's own
  epochs: `template_k` enrollment epochs of the claimed subject (all of them
  when `template_k` is 0) and `probe_k` probe epochs of the probe subject,
  without replacement, with numpy's `default_rng(pair seed)`; the template is
  the scorer's `enrol`, the probe the mean. The draw reads only the fold's
  index rows and the pair seed, so every scorer, model seed, control seed and
  representation sees the same pairs. Exactly one count scheme is required
  under `sampled`, and none under `all`: per subject
  (`n_genuine_per_subject`, `n_impostor_per_subject`: every gallery subject,
  in ascending order, is the probe side of that many genuine and then that
  many impostor pairs, the impostor's claimed subject drawn uniformly from the
  others), which fixes each subject's pair count and is the one to prefer; or
  total (`n_genuine_total`, `n_impostor_total`: a genuine subject drawn
  uniformly with replacement, an impostor pair drawn as two distinct gallery
  subjects, the claimed one first), which reproduces the pair sampler of
  the earlier probe scripts draw for draw when their subject list is
  ascending and each recording's rows are in trial and onset order. The pair
  seeds are `seeds.pair` (below); each writes its own fold records. A sampled
  row's `subject_id` is the probe subject, its `trial_id` the trial of the
  first drawn probe epoch, and `pair_index` replaces `probe_index`. A fold
  record's `test.subjects` lists the whole gallery the pairs were drawn from,
  not only the subjects a pair seed drew on the probe side. The scored
  unit is then a pair, and pairs of one subject share epochs, so the subject
  bootstrap covers only the dependence between subjects.
- `task: identification` (closed set, `verification_gallery`, a scorer) forms
  templates and probe units exactly as verification does and ranks the gallery
  subjects for every probe unit. A unit is correct when its true subject ranks
  within the top `k`, every tie counted against it (rank is one plus the number
  of other gallery subjects scoring at least as high, so `k: 1` needs the
  unique maximum). `summary.metric` is `rank1` for `k: 1` and `top{k}`
  otherwise, `summary.value` the mean over runs of each run's fraction of
  correct units, and chance is `k` over the gallery size. The bootstrap weights
  units by their probe subject, as verification does. `k` at or above the
  gallery size and `label_permutation_null` are refused before loading. Its
  fold rows hold `probe_index`, the (probes, gallery) `score` matrix with
  columns in the order of the fold's test subjects, `rank` and `correct`.
- `task: regression` fits the dataset's continuous target
  (`EpochIndex.target`, a float column beside the integer label, named by
  `capabilities.target_name` and constant within `capabilities.target_level`,
  which may differ from the label level) with an estimator of family
  `regressor` (`ridge`, `random_forest_regressor`) on a predictor protocol. A
  unit's prediction is the mean of its epochs' predictions, so there is no vote
  and no tie rule. `metric` is `mae` (lower is better; chance is the MAE of
  predicting each unit as its fold's median training target, stored as fold
  `meta.constant_prediction`) or `pearson` (higher is better, chance 0,
  undefined where the targets or the predictions are constant). `pooled` weighs
  each unit by its (fold, test subject) cell; `per_fold_mean` averages the cell
  values, a simple mean of r rather than a Fisher z average. A pooled r over
  several subjects also rewards predicting each subject's mean target, which
  `summary.aggregation_note` says. Refused before loading: a dataset that
  declares no target, an estimator that is not a regressor, a protocol that is
  not a predictor protocol, `template` or `trial_mean` on an epoch-level
  target, `session_mean` on a trial- or epoch-level target, and `per_fold_mean`
  with `pearson` when every fold can test only one target value. The
  permutation null takes `unit: cell` only for a trial-level target;
  `subject_flip` and the `random_labels` control are refused. The shortcut
  checks read the target's level instead of the label's, and a fold testing a
  single target value is warned about, not blocked. A fold step that declares
  `fit_needs` labels (leace with `concept: label`) is fitted on the dataset's
  class labels, not on the target, and the plan says so in a warning.
- `statistics.label_permutation_null.unit: cell` is refused before loading for
  an epoch-level label (neighboring epochs are not exchangeable, which would
  make the null too narrow) and for a session- or subject-level label; use
  `subject_flip` on a binary label space. The verification and identification
  tasks refuse the null.
- The replayed-stimulus warning (a dataset declaring `repeated_stimuli`, a
  trial-level label, the same stimulus id in train and test) compares the
  index's `stimulus_id`, the trial id as text unless the adapter names its
  stimuli, and says which of four cases holds: an enabled control breaks the
  positional correlate but not stimulus identity; an enabled ordering control
  keeps the order (`clip_order_permutation` with `calibration_first_fixed`);
  no ordering control is enabled; or no step carries state along the stream.
  A positional extractor (`session_time`) is named apart, since reordering the
  stream does not break a time read from the recording.
- A binary label that follows session time within recordings is warned about
  for predictor tasks: per recording, over the rows some fold uses (trials
  that `protocol.exclude_trials` removes are left out) that have a session
  time, the Spearman correlation between the label and `session_onset_sec`,
  skipping recordings with one class or fewer than `TIME_TREND_MIN_ROWS` (10)
  such rows; the warning fires when the median absolute value is at least 0.3,
  names the class that tends to come later (or says the direction differs
  across recordings when the median is exactly 0), and points to
  `features: session_time` and `cross_subject_cross_day`. More than two classes
  skip the check; under regression the target takes the label's place. A small
  synthetic run with fewer than 10 epochs per recording therefore carries no
  trend warning.

## Dataset

- Epoch length is a dataset parameter, `dataset.epoch_sec`. For SEED it must be
  a whole number of samples at 200 Hz, and exactly 1.0 when the trial length or
  precomputed features come from the shipped feature files
  (`trial_length_from: extracted_features`, the default); both are refused when
  the spec is resolved. `features.de_stft.win_sec` must equal the dataset's
  epoch length, which is refused when the run is planned, and its `hop_sec`
  must equal `win_sec`. When the window matches the epoch length, or the
  dataset does not declare one, the plan also refuses a band that holds no
  STFT bin, and refuses a window of more than 10,000,000 samples without
  building its frequency grid. The same rules apply to `band_power`. `hjorth`
  is refused when an epoch has fewer than 3 samples, and `kurtosis` with bands
  when a band holds no bin of an epoch-length FFT (bins fs / round(epoch_sec
  * fs) apart); both checks run before loading when the dataset declares
  `epoch_sec` and `fs`, and otherwise fail at extraction.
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
  1,000,000 samples per epoch (`epoch_sec` times `fs`). Its `target: label`
  gives each epoch its label code as a float regression target, only to
  exercise the regression path, and its epochs carry a cumulative session
  time (trials laid end to end).
- Four more adapters read real releases; each parameter's full description is
  in its registration (and on the serve Configure page):
  - `sadt`: Cao 2019 sustained-attention driving, one EEGLAB `.set` per drive
    at 500 Hz. A recording is a date (the first file of a date is read, the
    others named in the manifest row's `same_date_files`). A trial is a lane
    departure (event 251 or 252) followed by a response (253), numbered in
    event order; the label follows Cui 2021 (alert 0, drowsy 1, the rest left
    out) from the reaction times, with `rt_min_sec`, `alert_percentile`,
    `global_window_sec`, `alert_factor` and `drowsy_factor`. A trial gives
    the `trial_window_sec` ending at its deviation onset, cut into `epoch_sec`
    epochs. Subject 5 is left out unless listed, because `s05_051120m.set`
    holds the same EEG as `s04_051130m.set`; listing it reads it with a plan
    warning, and both manifest rows name each other in `same_eeg_files`. A
    recording left with no labeled trial is left out with a plan warning, and
    a file whose deviation onsets go backwards in its event list is refused.
    The 32 electrodes include the mastoids A1 and A2 (write `mastoids: [A1,
    A2]` for a linked-mastoid reference). `target: reaction_time` puts each
    trial's reaction time in seconds on its epochs at the trial level; the
    trials stay the labeled alert and drowsy ones, so the target covers the
    two ends of the reaction-time range, not every valid trial, and it has no
    upper cap. Session time is exact, but the stream holds only the trial
    windows, which lie seconds to minutes apart in the drive (6.6 s to 537 s
    on s01's first drive), so across trials a warmup, half life, lag,
    `first_sec` or smoother gain counts streamed epochs, not drive seconds:
    the default `warmup_sec` of 20 zeroes the first five windows, about the
    first three minutes of that drive. It declares `extras["stream_gaps"]`, and
    the plan warns about every step that carries state across trials.
  - `ds004902`: OpenNeuro resting EEG after normal sleep (session 1, label
    NormalSleep) and after sleep deprivation (session 2, SleepDeprived), eyes
    open only, EEGLAB `.set` with `.fdt`. A recording is one trial (id 1) cut
    from its first sample; the label is at the session level, so use
    `cross_subject` (the plan refuses a protocol that tests single sessions).
    The default subjects leave out 1, 28 and 44, whose session-2 `.fdt` files
    are truncated; a truncated file is refused before loading. Each file is
    resampled from its own rate (500 Hz, a few at 5000 Hz) to `fs`, and every
    recording is put into one fixed order of 61 channels. The chronological
    visit from `participants.tsv` (`SessionOrder`) is in each manifest row as
    `visit` and in `capabilities.extras["visits"]`. Session time is exact.
  - `dortmund`: the Dortmund Vital Study (ds005385), EDF resting blocks in two
    sessions about five years apart, read with eegbench's own EDF reader (no
    pyEDFlib). Each requested block of `tasks` is a trial with a fixed id
    (EyesClosed_pre 1, EyesOpen_pre 2, EyesClosed_post 3); a session lacking a
    block keeps its others and the plan warns that the dataset is incomplete.
    `label` is `eye_state` (trial level), or `sex`, `age` (classes from
    `age_bins`) or `identity` (subject level); `sex` and `age` read
    `participants.tsv`, whose checksum then enters the manifest, and refuse a
    file or row they cannot use, while `eye_state` and `identity` turn an
    unparseable `participants.tsv` into a plan warning. Blocks are resampled
    from 1000 Hz to `fs`, trimmed by `trim_sec` at both ends and cut into
    `epoch_sec` epochs. The 64 EEG channels are read by label (the Status
    trigger track never is). Session time is unknown. A recording's blocks are
    separate files streamed back to back in trial-id order, although the order
    of the two pre blocks is undocumented and the post block comes about two
    hours later, so the adapter declares `extras["stream_gaps"]` whenever a
    selected recording holds more than one block. Refused while planning: an
    EDF+D (discontinuous) block, a block whose EEG channels are stored in
    different units, and a selection whose blocks store their EEG in
    different units (samples are not converted between units).
  - `m3cv`: the M3CV biometrics release, pre-cut 4 s epochs at 250 Hz, one
    `.mat` file each, with `<Part>_Info.csv` label tables; `parts` picks
    Enrollment, Calibration and Testing (Testing rows without a SubjectID are
    never read). A recording is a (subject, Session column) pair pooled over
    the parts, a trial one task id (1 to 13) within it. `label` is `identity`
    (subject level, the default) or `task` (trial level, `task1` to `task13`;
    the paradigm of each id is unpublished). The channel names are a restatement of the competition page's
    list and are unverified.
    `onset_sec` is a position, not a time, and the adapter declares
    `extras["precut_epochs"]`: the plan warns when a step whose output depends
    on the stream order or on a time window along it runs on such data.
    Session time is unknown. It declares `extras["complete_walk"]` only when
    `subjects` is null and `parts` lists all of Enrollment, Calibration and
    Testing, so with the default `parts` `clip_order_permutation` warns under
    `global_walk` that the selection is not the complete dataset and refuses
    `subject_seed`.
- `identity` labels (Dortmund, M3CV) are meant for verification and
  identification. Under classification a within-subject protocol is refused by
  the shortcut precheck, and `cross_subject` runs but never trains the tested
  subject's class, so its accuracy is 0 with a single-class-fold warning.
- `channel_names` (`modern`, the default, or `as_recorded`), on every adapter
  but SEED and synthetic, renames the old 10-20 labels T3, T4, T5 and T6 to T7,
  T8, P7 and P8 so montages written with modern names match; a rename that
  would give two channels one name is refused. Where an adapter takes an `fs`
  other than its files' rate, it resamples with `scipy.signal.resample_poly`
  by the reduced ratio (refused when a reduced factor exceeds 1000), on the
  continuous recording or, for M3CV, on each shipped epoch, and records the
  native rate and the ratio in `dataset_meta["resample"]`; a rate that is not
  finite is refused there as a CapabilityError.
- The readers. The EEGLAB reader refuses, as a MissingDataError naming the
  `.set`, an `nbchan`, `pnts` or `trials` that is not a finite whole number of
  at least 1 and an `srate` that is not finite. Of `EEG.data` or `datfile` it
  trusts only the file name, read as a Windows path, so a drive or directory
  prefix (`C:x.fdt`, `../x.fdt`) is dropped and the `.fdt` is always looked
  up beside the `.set`. `ds004902` refuses an epoched `.set` (`trials` above
  1) while planning. The EDF rate is the exact quotient of the header's
  decimal fields (350 samples per 0.7 s record is 500 Hz exactly). `dortmund`,
  `ds004902` and `sadt`, like `m3cv`, accept a duration as a whole number of
  samples only within 1e-6 samples (no relative tolerance). `sadt` and
  `dortmund` read each file once when loading, hash those bytes and parse the
  header and samples from the same bytes, so a recording's checksum and its
  samples cannot come from two versions of a file.
- An adapter may put plan warnings in `capabilities.extras["warnings"]`; the
  plan copies them into its warnings and the record's. An adapter that lists
  incomplete subjects in `extras["incomplete_subjects"]` gets the warning
  "the dataset is incomplete: ..." with at most 10 subjects shown and a count
  of the rest. The value may be a mapping from subject to what it lacks (SEED,
  Dortmund) or a collection of subject ids.
- `Capabilities.session_onset` says what the index's `session_onset_sec`
  holds: `exact` (seconds from the recording's first sample, read from the
  file, so an unrecorded pause is not counted: sadt, ds004902), `cumulative`
  (trials laid end to end, gaps unknown: synthetic), or None (unknown: seed,
  dortmund, m3cv), which refuses the `session_time` features.
- `Capabilities.trial_ids_by_recording`, when an adapter knows it before
  loading (sadt, ds004902, dortmund and m3cv fill it), maps each recording to
  its own trial ids, so the planning skeleton holds exactly the trials each
  recording will yield; a recording it does not list holds every id in
  `trial_ids`.

## Montage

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
- `rereference` is applied per sample to each recording's waveform before the
  channel selection, so the selection may drop the reference channels. `none`
  (the default) leaves the waveform as it was, dtype included. `average`
  subtracts the mean over every channel the recording carries, not only the
  selected ones, and is refused on a single-channel dataset or recording.
  `linked_mastoid` subtracts the mean of the channels in `mastoids` (default
  `[TP9, TP10]`; one or more non-empty names, matched case-insensitively,
  upper-cased in the resolved spec, no repeats), refused before loading when
  the dataset lists channel names without them and at loading when a
  recording lacks one; a mastoid the selection keeps becomes half the mastoid
  difference. `mastoids` has no effect under the other values but is part of
  the fingerprint. The reference is computed in float64. Any value other than
  `none` is refused with `features: precomputed`, whose shipped features were
  computed with the original reference. Every montage records `rereference`
  and `reference_channels` in the record's `data.montage`. A
  `common` reference has no single definition, so it is not offered.
- A NaN or infinite sample in a channel the montage reads is refused per
  recording, naming the subject, session and channels: the kept channels
  always, every channel of the recording under `average` (one bad channel
  would reach every kept one through the mean), and the mastoids under
  `linked_mastoid`. Channels the montage never reads are not checked, and a
  flat or railed channel is not detected.

## Representation order, band contrasts and the design width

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
  random-forest baseline spec uses the step, before the baseline, as the reference does.
- The plan computes the design width from the montage's channel count (the
  features' own channel count when they declare `n_channels_out`, as the pair
  features do), the band count after contrasts and the assembly's parameters,
  and records it as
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
  dataset's hop; two lags that become the same number of epochs (5 and
  5.0000000001 s at a 1 s hop) are refused too, naming both. Every duration
  in seconds (`lags_sec`, `lag_sec`, `warmup_sec`, `first_sec`,
  `warmup_hold_sec`) counts as a whole number of epochs by one rule: within
  1e-9 of an epoch.
- Widths and layouts. `contrasts: band_contrasts` takes `keep_raw` (default
  true); false replaces the band axis by the contrasts alone, so the steps
  after it see only contrasts, and the step gives (bands if kept) + pairs
  bands. `contrasts: bandrel` subtracts each channel's mean over its bands, per
  epoch, and renames the bands `<band>-bandmean`; it needs at least two bands.
  `contrast_lag` takes `keep_raw_bands` (default true; false needs at least
  one pair) and `flatten_order`, and its width is channels * ((bands if kept)
  + pairs) * lags. `flatten` takes `order`. Both orders are `channel_major`
  (the default and the layout before the parameter existed: the bands, then
  the contrasts, of one channel, then the next) or `band_major` (every channel
  of the first band first, contrasts last); lag blocks stay outermost and
  column names stay `<channel>.<band>`. A contrasts step other than `none`
  after features that do not declare their band count is refused before
  loading.

## Representation components

- Features. `de_stft` (differential entropy of a one-window STFT) and
  `precomputed` (SEED's shipped `de_LDS` and `de_movingAve`), and:
  - `band_power`: the mean of |Z|^2 over the STFT bins inside each band, the
    same scipy call and scaling as `de_stft`; `log: true` gives
    ln(power + `log_eps`), which is 2 DE - ln(2 pi e) up to where `log_eps`
    enters.
  - `hjorth`: activity, mobility and complexity per channel, on the band axis
    (population variance; in the ratios a variance of at most
    (n * eps * rms)^2, the kurtosis rule for a constant signal, counts as 0,
    and a ratio with a zero denominator is 0, so a flat channel or a linear
    ramp has mobility and complexity 0);
    `log_activity` logs only the activity. Band contrasts are refused after
    it (activity, mobility and complexity are different quantities, so their
    differences mean nothing).
  - `kurtosis`: excess (Fisher) kurtosis per channel without bias correction,
    one `broadband` value when `bands` is null, or per band on the epoch with
    its FFT bins outside the band zeroed (`edge_rule` as in `de_stft`). A flat
    channel gives 0.
  - `covariance` and `log_euclidean_tangent`: per epoch and filter stream,
    C = Xc Xc^T / T + `ridge` I (ddof 0, an absolute ridge, 1e-5 by default,
    which would swamp data stored in volts). The streams are the unfiltered
    epoch (`broadband`, stream index 0, which contrast pair indices count)
    and then each band of `bands` (default `low12`, null for broadband only)
    through a Butterworth band-pass of `filter_order` run with `sosfiltfilt`.
    `covariance` returns the raw diagonal and then the strict upper triangle
    row by row; the tangent returns the same entries of log(C) (eigenvalues
    floored at `eig_floor`), the off-diagonal ones times sqrt(2), so vector
    distance equals the Frobenius distance of the logarithms. The reference
    point is the identity; re-centering in the log domain is left to a baseline
    such as `whole_session_mean`. Both compute in float64 and are declared
    causal, since the zero-phase filter reads only the epoch. The streams are
    filtered and reduced one at a time; with `low12` plus broadband, memory
    peaked at about 4.5 times the float64 recording, not about 18 times.
  - `session_time`: one feature, the epoch's start time in its session
    (`session_onset_sec`), a time-only reference arm to set beside an EEG run
    on the same folds, not a chance level; under a cross-subject protocol it
    learns the population's time course. It is refused on a dataset whose
    `session_onset` is None, with band contrasts, with a baseline, smoother or
    assembly that carries state (`state_scope` trial or recording), and with a
    waveform estimator; an epoch without a session time is refused when the
    features are extracted. Its record carries `derived.non_eeg_reference:
    true`.
  - Named band sets are `five_standard` and `low12` (twelve 1 Hz bands
    `b01_02` to `b12_13`, 1 to 13 Hz); `de_stft`, `band_power` and `kurtosis`
    take either. A band set may not repeat a label, since the label names the
    band's features.
- Channel kind. A FeatureSet's channel axis holds electrodes or electrode
  pairs (`channel_kind`). `covariance` and `log_euclidean_tangent` put pairs
  there, named `A~B` (`A~A` on the diagonal), with the streams on the band
  axis. Every contrasts, baseline, smoother and assembly step, and every
  estimator reading the features, declares the kinds it accepts; the
  electrode-wise ones (`feature_car`, `reference_channel`,
  `fitted_reference_channel`, `calibration_reference` with `per_channel:
  false`, `dgcnn`) are refused before loading on pairs. Only the tangent takes
  band contrasts; after `covariance` a contrasts step or assembly contrasts
  are refused. The plan also refuses a band edge at or below 0 or at or above
  fs/2 (found at extraction when the rate is not declared, and reported as
  such rather than as a short epoch), an epoch too short for the filter's
  padding, an electrode name holding `~`, and a band labeled `broadband`
  while `broadband` is true, and warns when a band has fewer than 3 cycles per
  epoch, when `rereference: average` meets pair features (each covariance
  then has rank C-1, and one tangent direction sits at log(ridge)), when a
  `linked_mastoid` reference keeps every mastoid (rank C-1 again; a single
  kept mastoid is zero), when the epoch length or
  channel names are unknown before loading, and when the estimated design
  (recordings x trials x longest trial x width x 8 bytes, three copies)
  exceeds 8 GB. `FoldMeta.channel_kind` and `derived.feature_channel_kind`
  carry the kind; code that reads `FoldMeta.ch_names` as electrodes must check
  it.
- Baselines. `none`, `causal_running_mean`, `causal_running_z`,
  `whole_session_mean` and `whole_session_z`, and:
  - `causal_warmup_z`: the old exp01/exp02 `_causal` running z, bit for bit
    with the defaults: a deviation floor `sd_floor` (divide by 1 below it),
    and the output of the first `warmup_sec` of each reset segment set to 0
    while those epochs still enter the statistics.
  - `ewma_z`: the old exp05 half-life z-score (`half_life_sec`, `sd_floor`,
    `warmup_sec`), bit for bit at a 1 s hop.
  - Both refuse a reset segment the warm-up covers whole, which would leave
    every feature 0 and score at chance: under `reset: per_trial` before
    loading when the dataset's shortest trial (`min_epochs_per_trial`) is no
    longer than the warm-up, and otherwise when the step runs, naming the
    subject, session and, per trial, the trial.
  - `calibration_reference`: per-recording statistics estimated once from a
    calibration part (`source: first_seconds` with `first_sec`, the first
    epochs in natural order, or `source: trials` with `trials`) and applied,
    frozen, to every row (`mode` subtract or zscore; `per_channel` false pools
    the channels). It reads ahead, so it is not causal. `first_sec: 60`,
    `mode: zscore`, `sd_floor: 1e-8` is the old calib60; `trials: [2]`,
    `mode: subtract` the frozen single-clip baseline; `trials: [2, 5, 8, 11,
    13]` the neutral five-clip baseline.
  - `feature_car`: subtracts the across-channel mean per epoch and band, in
    the feature domain (not the waveform re-reference of the montage).
  - `reference_channel`: subtracts (`mode: subtract`, diff-ref) or
    divides by (`mode: divide`, the old ratio_ref, no zero guard) a reference
    channel named in the spec, one name or one per band reaching the step;
    it has no default channel. A reference the montage does not keep, or a
    per-band list of the wrong length, is refused before loading.
  - `warmup_sec`, `first_sec` and a smoother's `lag_sec` must be whole numbers
    of epochs at the hop, refused before loading when the dataset declares
    `hop_sec` and otherwise when the step runs.
- Smoothers. `none`, `kalman_local_level` and `ewma`, and:
  - `kalman_adaptive`: a local-level Kalman whose variance goes back to P0
    wherever the innovation exceeds `threshold` * sqrt(P + 1).
  - `kalman_fixed_lag`: the local-level filter plus a Rauch-Tung-Striebel pass
    reading `lag_sec` ahead; not causal.
  - `lds`: SEED-style linear dynamical system smoothing (prior at the
    segment's mean, forward Kalman, optional RTS pass); not causal.
  - `ewma` also takes `alpha`, the per-epoch gain given directly as the old
    ramp comparison did, instead of `half_life_sec` (write `half_life_sec:
    null`); the half-life path cannot reproduce such a gain bit for bit.
  - `alpha` on the Kalman smoothers and `ewma`, and `ewma`'s `half_life_sec`,
    take a number or a list with one value per band reaching the smoother
    (after contrasts when the contrasts step comes first), checked before
    loading when the features declare their band count and again when the
    step runs.
  - `kalman_fixed_lag` and `lds` with `reset: per_session` estimate over the
    whole recording, so a protocol that splits one recording's trials refuses
    them.
- Pre-cut epochs. On a dataset that declares `extras["precut_epochs"]` (M3CV)
  the plan names every step whose output depends on the stream order or on a
  time window along it (smoothers, running baselines, nonzero lags, a warmup,
  a first-seconds calibration part). A step that carries state but declares
  `order_independent` (`whole_session_mean`, `whole_session_z`,
  `calibration_reference` with `source: trials`, `predicted_session_baseline`,
  and `train_deploy` when both sides are) is left out.
- Stream gaps. On a dataset that declares `extras["stream_gaps"]` (sadt, and
  dortmund when a recording holds more than one block), the
  stream is time ordered but holds only windows cut out of each recording, so
  consecutive trials are apart in session time by whatever lay between them,
  and every time scale along the stream counts streamed epochs at the hop. The
  plan names every step that carries state across trials (`state_scope`
  recording) and does not declare `order_independent`; state kept within one
  trial stays inside one window, where stream time is session time.

## Fold-fitted representation steps

A contrasts, smoother or baseline step may be fitted inside each fold
(`fold_fitted`, declared at registration). The steps before it run once over
every row per control seed; then, for each fold, the runner fits the step on
the fold's pool and applies it, the steps after it and the assembly only to
the recordings the fold touches, before the fold's model seeds run on that
design. Folds with the same pool share one fit. Records keep the (model seed,
fold) order, but progress events arrive fold first; the totals do not change.

`fit_scope` names the pool:

- `training_recordings` (the default): every row of each recording that holds
  a training row and no test row, excluded trials such as the calibration
  trial included.
- `training_rows`: the task's training rows after coverage.
- `other_subjects`: every recording of each loaded subject with no test row in
  the fold, taken from the loaded selection, not from the protocol's subjects.
  It reproduces the source scripts, is not inside the fold's training data, and
  makes `derived.fold_safe` false.

`derived.fold_safe`, `derived.fit_scopes` and the plan's pool checks follow
the scopes the runner lets the step read, `fitting.fit_scopes_of` of the built
step: its `fit_scopes`, or its one `fit_scope`, whether declared as a
parameter, an attribute or a property. A plugin step that reads
`other_subjects` through such a declaration is therefore reported not fold
safe; a record written earlier for such a step carries `fold_safe` true and a
different fingerprint. A fold-fitted step that declares no scope counts as
fold safe, since it may read no pool at all.

The pool's features carry labels set to 0 and no regression target. The
pool's layout (`PoolData.layout.index`) still carries the real labels and
target, which the built-in steps do not read (not implemented yet). The
components:

- `seeded_running_mean`: exp08 neutral_seeded_causal.py. A running mean along
  the stream, corrected by delta_bar times c_t / t, delta_bar being the pool's
  mean of calibration mean minus recording mean and c_t the calibration rows
  among the first t. `warmup_hold_sec` holds the mean over the first seconds
  at the value it reaches just after them (above 0 the step is not causal and
  a protocol that splits recordings refuses it). The source's condition E is
  `warmup_hold_sec: 20` with `fit_scope: other_subjects` on a
  `calibration_first` stream; condition F, the cold running mean, is
  `correction: none` on a shuffled calibration-first stream with control seed
  7. Under `correction: none` nothing is fitted, the step is fold safe, and
  the resolved spec writes `fit_scope` and `calibration_trial` as null.
- `fitted_reference_channel`: the source's diff_ref (`mode: subtract`) or
  ratio_ref (`mode: divide`) with the reference picked per band on the pool:
  the channel whose recording means vary least across the pool recordings. A
  one-recording pool is refused.
- `predicted_session_baseline`: baseline_net.py's `global`, `const`, `ridge`
  and `mlp` predictors of each recording's session mean, subtracted from every
  row. `random_state` seeds the mlp and is a parameter of the step, not a model
  seed. For `mlp`, the fold record's representation entry lists the
  ConvergenceWarning texts in `values.convergence_warnings` (empty when the fit
  converged), and the warnings are re-issued. The resolved spec writes null
  for the parameters the chosen predictor ignores: `calibration_trials` under
  `global`, `ridge_alpha` except under `ridge`, and `mlp_hidden`,
  `mlp_max_iter`, `mlp_n_iter_no_change` and `random_state` except under
  `mlp`. A value is still validated before it is nulled, and a null for a
  parameter the predictor uses is refused, so specs that differ only in an
  ignored parameter share their keys.
- `train_deploy`: two nested baselines, `train` on every recording holding a
  training row and `deploy` on every other recording (a verification
  gallery's enrollment and probes alike). The default is neutral_offset_async.py
  condition B; condition C is `deploy: {id: predicted_session_baseline,
  predictor: const, fit_scope: other_subjects}`. The run's causal verdict is
  the deploy side's; the train side's goes to `derived.train_side_causal`, out
  of the fingerprint.

Refused before loading: two fold-fitted steps in one chain; a waveform
estimator with a fold-fitted step; an empty pool in some fold (for example
`within_session` with `training_recordings`); `train_deploy` on a protocol
that splits recordings; `training_rows` or `training_recordings` under a scorer
protocol with no `training_subjects`; `recording_id_leak` with a fold-fitted
step; a fold-fitted step without a fit method, or nested in a step that is not
fold-fitted; a pool recording lacking the calibration trial; and a
one-recording pool for `fitted_reference_channel`. The calibration refusal
tells a recording that holds no calibration row (pick a trial every recording
holds, or narrow the selection) from one whose calibration rows a
`training_rows` pool leaves out through the protocol's `exclude_trials` or
`test_trials` (use `fit_scope: training_recordings`). A calibration trial
named in a parameter that the selection does not have is refused with the
protocols' wording ("parameter <name> names trial(s) [...] that the dataset
selection does not have"), and these steps name recordings as the record does
(`s01_e2`). A test recording without the calibration trial that
`predicted_session_baseline` reads is still refused only when the fold runs
(not implemented yet). Warned: `other_subjects`
on a dataset that replays its stimuli, for a step that reads trial ids (where
the trial order is fixed a trial id names its label), and `other_subjects`
under `cross_subject_cross_day`, where it includes the other subjects' test
session.

Each fold record of such a run carries `representation`: per section its
`id`, `fit_scope`, `pool.recordings`, small fitted `values` and a `digest`, the
first 24 hex characters of the sha256 over the fitted arrays in name order
(each name, shape and little-endian float64 bytes). `verify` reports any
difference there as a problem. The record's `derived` gains
`fold_fitted_steps` and `fit_scopes`.

## Protocols

- `within_subject_cross_session` (the default), `within_session`,
  `cross_subject` and `verification_gallery`, and
  `cross_subject_cross_day`: one fold per (held-out subject s, test session
  e), named `s{subject:02d}_e{session}`, testing s's recording of e and
  training on every other selected subject's recordings of every session
  other than e (sessions outside `test_sessions` included). It takes
  `subjects`, `test_sessions` (null tests each session in turn),
  `exclude_trials`, `short_subjects`, `train_stride`,
  `inner_validation_subjects`, `min_epochs_per_cell` and `inner_split`. It is
  refused before loading with fewer than two subjects or two session ids, on a
  dataset that declares `cross_day` false (the synthetic adapter excepted),
  with a session-level label (every fold would test one class; use
  `cross_subject`), for unknown test sessions, and for a fold whose training
  side would be empty, under either `short_subjects` policy.
- `min_epochs_per_cell` (on every protocol but `verification_gallery`,
  default 0 for none) is the fewest eligible epochs, those left after
  `exclude_trials`, each (subject, session) cell the protocol uses must hold.
  The plan refuses before loading only when `max_epochs_per_trial` times the
  trials left is below it, since every cell is then short; otherwise `split`
  checks the loaded index. A short cell refuses the run, or, under
  `short_subjects: skip` (`within_subject_cross_session`,
  `cross_subject_cross_day`), leaves that subject out with a split note, which
  the record's warnings carry.
- Inner split policy. `within_subject_cross_session`, `cross_subject`,
  `cross_subject_cross_day` and `within_session` take a tier-1 `inner_split`
  that names the rule carving a validation split out of a fold's training rows
  for an estimator that needs one: `session_by_seed`, `subjects_by_seed`,
  `subjects_by_seed` and `last_trials`. Each offers only the rule it has always
  used, so behavior is unchanged; naming it puts the rule in the fingerprint.
  `verification_gallery` makes no inner split. No built-in estimator declares
  `needs_inner_split` yet.

## Estimators

- Predictors on the design matrix: `random_forest`, and
  - `lda`: deterministic, probabilities from `predict_proba`; `shrinkage` only
    with solver `lsqr` or `eigen`; a singular within-class covariance under
    `eigen` is refused in the fold. It takes no unequal class weight.
  - `logistic`: lbfgs with the L2 penalty, deterministic. A fit that does not
    converge still counts: its warning is re-issued and `effective_params`
    records `n_iter`, `converged` and `convergence_warnings`. A re-issued
    warning keeps the module that raised it (`sklearn.linear_model._logistic`),
    so a warning filter scoped by module (an `ignore` or `error` filter with
    `module='sklearn'`, a pytest `filterwarnings` entry) applies to it as to a
    plain scikit-learn fit. The mlp of `predicted_session_baseline` does not
    do this yet (not implemented yet).
  - `svm`: with `probability: false` (the default) deterministic, scored by
    its decision function and without `provides_scores`; with `probability:
    true` seeded by the model seed, with `predict_proba` scores (scikit-learn
    1.9 warns that the parameter is deprecated). For two classes the stored
    scores are the columns (-d, d) of the decision value d.
  - `gradient_boosting`: scikit-learn's HistGradientBoostingClassifier with
    early stopping off, so `max_iter` iterations always run; seeded, so it is
    stochastic.
- Scorers: `cosine`, and `mahalanobis`: training rows centered on
  their own subject's training mean, the pooled covariance shrunk toward a
  scaled identity (`shrinkage: ledoit_wolf` or a fixed number), score minus
  the Mahalanobis distance. It needs training subjects, and a singular result
  is refused, with a message saying so when the centered rows have zero
  variance. A fitted scorer may offer `score_pairs(templates, probes)` for
  sampled verification pairs (`cosine` and `mahalanobis` do); others are
  scored pair by pair through `score`.
- torch predictors (the torch extra): `eegnet` (EEGNet-8,2 on the waveform,
  kernels given in seconds) and `dgcnn` (DGCNN on the (channel, band)
  features, electrodes only). Both train `training_epochs` passes with Adam at
  `learning_rate`, no early stopping and no inner split, give softmax scores,
  and are stochastic. A fit seeds torch's and numpy's global generators with
  the model seed inside a fork and restores them, draws the batch order from a
  separately seeded generator so `execution.num_workers` does not change the
  result, and switches on `torch.use_deterministic_algorithms` on the CPU. A
  result repeats bit for bit for the same seed, `n_jobs` thread count, machine
  and torch build; on cuda only approximately. `execution.device` other than
  cpu or cuda, or cuda where torch sees no CUDA device, is refused before
  loading. A waveform estimator (`eegnet`) reads only each epoch's
  montage-selected waveform, so the plan refuses it with a contrasts,
  smoother or baseline step other than none, an assembly other than
  `flatten`, any preprocessing step, or shipped (`precomputed`) features:
  the record would describe steps that never reached the estimator, and
  their causal flags would still set `derived.causal`. The features section
  is still required; the design it builds is what `recording_id_leak` reads.
- Regressors (family `regressor`, only for `task: regression`): `ridge`
  (deterministic) and `random_forest_regressor` (scikit-learn's regression
  forest, 200 trees by default, stochastic).
- `task.class_weight` and the predictors. Each predictor declares
  `class_weight_support`: `random_forest` takes every value; `logistic`,
  `svm`, `gradient_boosting`, `eegnet` and `dgcnn` refuse
  `balanced_subsample`, a random-forest weighting; `lda` takes only null or a
  mapping that weights every class alike. The classification task refuses
  the rest before loading, and the fits refuse them again.
- `execution.n_jobs` reaches scikit-learn through `random_forest`,
  `random_forest_regressor` and the random forest of the `recording_id_leak`
  diagnostic, whatever the estimator; `eegnet` and `dgcnn` use it as torch's
  thread count. `gradient_boosting` runs its fit and every prediction on at
  most `n_jobs` OpenMP threads (a threadpoolctl limit, restored afterwards;
  -1 keeps scikit-learn's own count, one per physical core), so a service's
  `n_jobs` cap holds for it; its result repeats bit for bit for the same seed,
  `n_jobs`, machine and scikit-learn build. `lda`, `svm`, `logistic` and
  `mahalanobis` do not read `n_jobs`, and the BLAS threads that numpy and
  scipy start (in those estimators, in `ridge`, `pca` and the representation
  steps) are not capped by it.
- `leace` is a fold step (in `preprocessing`), beside `standard_scaler` and `pca`: LEACE concept erasure,
  r(x) = x - W+ P W (x - mu), fitted on each fold's training rows as
  the reference LEACE implementation computes it. `concept` (required)
  is `label`, `subject_id`, `session_id` or `recording`. A concept the
  protocol holds constant in some fold's training rows (such as `subject_id`
  under a within-subject protocol, or `session_id` under
  `within_subject_cross_session`) is refused before loading, naming the
  folds; `concept: label`, a protocol with `train_stride` above 1 and a
  dataset without a planning skeleton are refused at the first affected fold
  instead. `shrinkage` above 0 and `constrain_cov_trace` need `whiten: true`.

## Controls

A control declares where it applies (`application_point`):

- `layout` sets the streaming order of the main run, once per control seed;
  at most one may be enabled. `clip_order_permutation` is one.
- `labels` and `design` are control arms: each refits every fold of the main
  run with one thing changed, once per draw, beside the main run. The main
  folds, summary and statistics do not change, and scoring is always against
  the true labels.
- `diagnostic` computes something from each control seed's assembled design
  matrix, before the fold preprocessing, and changes no main number.

Arms and diagnostics may be enabled together and are applied one at a time,
never crossed. An arm must register `uses_seed` and a diagnostic must not.
With a layout control that draws a seed, the representation and every fold
repeat per control seed and each arm draws once per seed beside that run
(arm run (a, m) is paired with main run (a, m)); with arms only, the main
folds run once and every `seeds.control` value is one draw, which the plan
says in a warning. An arm draws, then loops over folds, then model seeds; a
design arm's step is built once per (draw, fold) from
`SeedSequence([draw, crc32(control id), fold position])` and shared across
model seeds.

Every draw of a labels arm, across all control seeds, has its training labels
asked once per fold and checked before any fold of the main run is fitted,
with or without a fold-fitted step: one integer label per training row,
within the label codes, and constant within the dataset's label level. A
malformed arm is therefore refused before the main run's compute is spent,
and each draw's labels are held until the draw runs, so `training_labels`
must be deterministic in (seed, fold, fold_position). A labels arm is refused
before loading under a scorer task, whose fit reads subject ids rather than
class labels, and under a task that declares `uses_class_labels` false, such
as regression, since every draw would refit the main run unchanged.

- `clip_order_permutation` offers `variant` `uniform`,
  `calibration_first` or `calibration_first_fixed` (the calibration trial
  first and the rest in ascending trial id order, drawing nothing: the control
  seeds do not change it, which the plan says); `rng_scope` `per_recording`,
  `global_walk` or `subject_seed` (per subject, a generator seeded with control
  seed plus subject id walks every recording in ascending order and the
  subject keeps its own draws; refused unless the selection is the complete
  walk and the subject ids are whole numbers, and when a control seed plus a
  subject id leaves 0 to `2**32 - 1`; warned under a protocol that trains on
  other subjects); and `generator` `mt19937` (numpy `RandomState`) or `pcg64`
  (`default_rng`). The old exp02 `_leak_control.py` stream is `variant:
  uniform, rng_scope: subject_seed, generator: mt19937` with `seeds.control:
  [0]`; the old neutral_seeded_causal.py shuffled stream is `variant:
  calibration_first, calibration_trial: 2, rng_scope: global_walk, generator:
  pcg64` with `seeds.control: [7]`, and its unshuffled stream is
  `calibration_first_fixed`. The plan warns when a drawing variant is enabled
  but no step carries state across a recording (`state_scope` recording), since
  every control seed's main run then repeats the same numbers; `uniform` can
  serve as a general stream-reordering control.
- `random_labels` (labels): `unit: cell` permutes whole label groups within
  each training subject-session cell, per fold, so each fold keeps its
  training classes; `unit: subject_flip` flips each subject's binary labels
  with probability 1/2, one flip vector per draw for every fold, and a draw
  that leaves a fold one class is undefined (none of its folds is fitted).
  It is refused on scorer tasks and on regression, with the permutation null's
  label refusals, and `subject_flip` on protocols that hold out less than whole
  subjects. Its refusals are worded for the control: they name
  `random_labels` and suggest `unit: subject_flip` only where the task has two
  classes and the protocol holds out whole subjects, and otherwise say to
  disable `random_labels` and why subject_flip is not available either (the
  permutation null keeps its own advice, "declare no null"). The plan warns
  below 7 draws (the P floor) and, for
  `subject_flip`, below 8 training subjects in the smallest fold.
- `random_projection` (design): replaces the rank-setting preprocessing step
  (`pca`, the last step declaring `sets_rank`) by a random orthonormal (Haar)
  projection to the rank that fold's pca keeps, centered on the training mean
  and whitened when the pca whitens. It has no parameter but `enabled`. It is
  refused before loading when no step matches, when an integer `n_components`
  equals the width it receives, and with an estimator that reads the waveform
  or the features, which takes no preprocessing (use a design-matrix estimator
  with a pca step). A fold whose pca kept every column is warned about. The
  arm hands the replaced step the inputs it declares in `fit_needs`, as the
  main run does. A replaced step without `fit_needs` is fitted once per
  distinct training matrix per run, not once per draw and model seed, and its
  rank is reused; one with `fit_needs` is fitted every time.
- `recording_id_leak` (diagnostic): a random forest (`n_estimators`, default
  120; `random_state` 42, not a control seed) cross-validated (`cv`, default
  3) on every `stride`-th row (default 6) of the assembled design to predict
  the recording, once per control seed, with `var_ratio`, the between- over
  within-recording variance averaged over columns. `grouping: trial` (the
  default) holds out contiguous blocks of trial ids. It refuses a recording
  whose kept rows all fall in one block, because the fold that holds that
  block out would train on none of its rows and count all of them as misses:
  before loading when `trial_ids_by_recording` declares a single trial for
  the recording (Dortmund's default selection, where 150 subjects hold only
  session 1 EyesClosed_pre), and otherwise on the real index after the split,
  since the blocks come from the trial ids of the kept rows; use `grouping:
  none` there. `grouping: none` is an unshuffled StratifiedKFold that
  reproduces the old `cross_val_score`
  exactly (write `n_estimators: 200` for norm_diagnostic.py, 120 for
  band_ref.py and bandpair.py). The forest runs `execution.n_jobs` jobs, the
  same count the estimator gets. Enabling it changes tier 1
  (`controls.recording_id_leak.*`); compare with a run without it through
  `comparability.tiers: {controls.recording_id_leak: 2}`.

## Execution and seeds

- `execution.n_jobs` (default -1) and `execution.device` (default cpu) are
  tier-3 fields. `execution.num_workers` (default 0, tier 3) is the number of
  DataLoader worker processes `eegnet` and `dgcnn` start, handed to them as
  `FoldMeta.num_workers`; the batch order does not depend on it, and `serve`
  refuses a spec that sets it, because those workers are processes its
  `n_jobs` cap does not count. `execution.data_roots`, `cache_dir` and
  `results_dir` are machine configuration and are left out of the fingerprint.
- `execution.expected_data_manifest` pins the data: the 24 lowercase hex
  characters `check` prints. The plan compares it with the computed manifest
  and refuses a mismatch, naming both, before any recording is read; the
  refusal ends with the paste-ready line `expected_data_manifest: "<found>"`
  for when the data found is the intended one. `check` refuses a spec with a
  wrong pin too, so it prints the manifest line only for the spec without the
  pin. A malformed value is refused while resolving. It is left out of the
  fingerprint (`data.manifest` already identifies the data), so a pinned and
  an unpinned run of the same data share their keys, and it is written into
  the resolved spec only when set. Under `execution.hash_cache` the manifest
  comes from cached checksums, so the pin inherits that cache's blind spot on
  Windows. `verify` re-plans with the stored pin.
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
  runs with a warning (under `seeds.policy: explicit`); a deterministic one
  uses only the first seed.
- `seeds.control` feeds controls that draw random numbers: a layout control
  repeats the representation and every fold per seed, and each control arm
  draws once per seed (see Controls). Unused seeds are warned about.
- `seeds.pair` (tier 3) lists the pair seeds of a verification task with
  `pairs: sampled`, which is refused while resolving without it. Every fold
  and model seed runs once per pair seed, each writing its own fold record
  (`FoldRecord.pair_seed`); run labels become `model=M,pair=P`
  (`control=C,model=M,pair=P`), the summary gains `per_pair_seed` and
  `pair_seed_spread`, progress events carry the pair seed and
  `fold_runs_total` counts it, `verify` matches folds by fold, model seed,
  control seed and pair seed, and `compare` pairs two records only when their
  model, control and pair seed lists all match. It is kept in the resolved
  spec only when written, and warned as unused when the task draws no pairs.
- `seeds.policy` (`explicit`, the default, `daily` or `paper`) fills a
  `seeds.model` or `seeds.control` list the written spec leaves out, while it
  resolves. `explicit` fills nothing. Under `daily` or `paper`, model seeds are
  `[42]` for a deterministic estimator, otherwise 5 (daily) or 20 (paper)
  consecutive seeds from 42, or the counts the estimator declares in
  `seed_budget`; control seeds are 11 to 17 (daily) or 11 to 20 (paper), and
  only when an enabled control draws random numbers. `seeds.pair` is never
  filled. The rule is per list and reads the written spec (an `extends`
  parent included) before defaults are filled: a written list wins, the
  policy is then only a label, and the plan warns when it differs from what
  the policy gives now. The filled lists are written into the resolved spec,
  so re-resolving a saved spec fills nothing and a later change to the
  constants cannot invalidate a record. The policy is tier 3 and written into
  the resolved spec only when it is not `explicit`, and the record carries
  `derived.seed_policy` then. A control that writes its own `seed` is refused
  under `daily` and `paper`. No built-in estimator declares `seed_budget`, so
  `eegnet` and `dgcnn` get 5 and 20 today. The serve Configure page starts
  from an example spec that writes `seeds.model`, so choosing `daily` or
  `paper` there keeps that list, with a warning, until the list is removed.

