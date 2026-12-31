# Validation

This page says what has been checked about the **software**, how to repeat each check, and what has not been checked. It makes no
claim about ageing biology. The trained models in the demonstration tables were fitted to simulated data; one run on real data,
made on another machine, is reported separately below and was not reproduced here.

## In one paragraph

The test suite collects 413 tests, and three more modules skip as a whole without their optional packages: 410 pass, 6 skip
because optional packages are not installed (`httpx`, `torch`), none fail (Python 3.13, scikit-learn 1.9.1, Linux, 2 CPUs, about
two minutes). The tests include positive controls (a leaky procedure that the protocol must *not* reproduce), planted-truth recovery on
simulated cohorts, an independent re-implementation of PhenoAge, and checks that two runs with the same seed give the same bytes,
whatever the number of worker processes. The web interface was exercised in headless Chromium at desktop and phone widths in
light and dark themes.

Version 2.0 was also run by the project owner on Windows 11 with Python 3.12 and every optional package installed (XGBoost, SHAP,
PyTorch, httpx). There 270 tests passed, 2 failed and 1 skipped. Both failures were faults of a test fixture and of a numeric
tolerance, not of a result, and version 2.1 fixes them; the fixes were checked on Linux only. The same run downloaded the real
NHANES 2015-2016 and 2017-2018 files and GEO series GSE40279 and validated models on them. Those results are in
[Real-data results from another machine](#real-data-results-from-another-machine), with what they do and do not show.

## Repeat the checks

```bash
pip install -e ".[web,dev]"
python -m pytest tests -q            # 410 passed, 6 skipped on the development machine (about two minutes on 2 CPUs)
ruff check .                         # ruff's default rules; configured in pyproject.toml, not run in the development workspace
bioage demo                          # fits both simulated cohorts end to end and writes HTML reports
pip install playwright && playwright install chromium
python scripts/ui_smoke.py           # optional: 7 pages x desktop/phone x light/dark in headless Chromium
```

`scripts/ui_smoke.py` builds its own throw-away data and run folders, so it leaves nothing behind. It fails if a page writes a
console error or warning, throws, scrolls sideways, is empty, shows an unrendered value (`undefined`, `NaN`, `[object`), or lacks the
simulated-data stamp. Since 2.1 it also checks, on the report page, that PhenoAge sits in the "Reference formulas, not ranked" block
and not in Figure 1, and that a long run name does not squeeze the title against the details box (limit: the box is at most 300
pixels wide); on the runs page, that the external-test form says "Mixed data" when the two cohorts differ in kind and that the list
stamps such a run as mixed. It was itself checked by injecting faults: a layout fault and a console error (2.0), and the old
stylesheet and the old list logic (2.1). Each was reported and the exit status was 1. Since 3.0 it builds simulated follow-up and also
checks that the survival, subgroup and nested-selection sections appear on the report and external pages.

## The test suite

| File | Tests | What it establishes |
| --- | ---: | --- |
| `test_protocol.py` | 64 | splitting, preprocessing, leakage controls, metrics, uncertainty, model comparison (with Holm adjustment), nested selection, follow-up, planted-truth recovery, determinism, parallel permutation null, progress that never moves backwards, external validation and its warnings (details below); grouped rows |
| `test_survival.py` | 19 | the Cox model, concordance and proportional-hazards test against independent references (below); separation, collinearity, clustered errors |
| `test_mortality.py` | 28 | the NCHS fixed-width layout, linkage rules, refusals, the download against a local stand-in, and the `outcomes` step |
| `test_outcomes.py` | 12 | the age-gap analysis: planted and absent effects, too few deaths, Holm, sex adjustment, repeated rows, degenerate gaps |
| `test_data_layer.py` | 76 | the dataset container and its reference block, NHANES and GEO parsing (any line ending, blank lines, clock probes read apart from the model matrix), the NHANES lab-change note and warning, the downloader, the dataset store, the simulators |
| `test_clocks.py` | 29 | PhenoAge against an independent implementation and its placement outside the ranking; coefficient-file handling for Horvath and Hannum; in-sample and possibly in-sample clocks; clocks read from the reference block; no model result changes when that block is present; no embedded methylation weights |
| `test_runs.py` | 25 | the run folder, background execution, cancellation, recovery, progress that never moves backwards, model bundles, report escaping, reference formulas apart from the ranking, 2.0 reports read correctly, mixed data kinds |
| `test_shap_consistency.py` | 14 | attributions add up to the prediction minus the base value within a tolerance set by the method, and match closed forms where those exist |
| `test_api.py` | 18 | the HTTP API over a real socket, security headers, error shapes, ids and follow-up through upload and prediction, and that every module and API path the interface uses exists |
| `test_cli.py` | 10 | every command, one-line errors, the refusal to bind publicly, the example configurations, `--workers` and `--group-column`, follow-up and prediction ids |
| `test_upload.py` | 9 | the CSV upload format, its notes and error messages, and that identifiers never become features |
| `test_csvio.py` | 19 | encodings, separators, decimal commas, thousands separators, and escaping of spreadsheet formulas |
| `test_report.py` | 4 | the new report sections, old reports still rendering, escaping, too few deaths |
| `test_notebook.py` | 1 | the quickstart notebook runs cell by cell and its text is true (simulated stamp, skill against the baseline, shuffled-age control, acceleration correlations); against the old 1.0 notebook it fails |
| `test_paths.py` | 3 | where the data and runs folders live: the environment variables win; a source checkout keeps them next to the code; an installed copy uses the working directory |
| `test_legacy_paths.py` | 3 | the inherited modules write under `BIOAGE_DATA_DIR`, not into the source tree or the current directory; 1 test skips without `httpx` |
| `test_repo_hygiene.py` | 22 | no deprecated pandas option, no two files that differ only by case, every relative Markdown link resolves with its exact case |
| `test_data_leakage.py`, `test_preprocessing.py`, `test_models.py`, `test_metrics.py`, `test_profiler.py` | 5, 3, 5, 3, 2 | inherited tests, updated to the 2.0 interfaces, plus Holm in `test_metrics.py` |
| `test_acquisition.py`, `test_network.py` | 38, 1 | inherited layers (23 inherited tests plus 15 new ones that keep downloads and search honest, see below); 1 test in each file skips without `httpx` (the counts here include the skipped ones) |
| `test_ai_and_integrations.py`, `test_integrations.py`, `test_gnn.py` | skipped | whole files skip without `httpx` or `torch` |

**Control against the previous version.** A test that passes on any code proves nothing, so the 2.1 suite was also run once against
the unchanged 2.0 source (Linux, Python 3.13): 38 tests failed, 259 passed and 6 skipped. The 38 are the ones that exercise what 2.1
changed: the placement of PhenoAge and of in-sample clocks outside the ranking (4, with reports written by 2.0), the parallel
permutation test and the worker count (5), the cohort-shift and laboratory-change warnings (7), the GEO parser's doubled-CR, blank-line,
progress and reference-probe handling (10), the TreeSHAP tolerance (4), the *Mixed data* stamp (1), the progress of a run (3), where the
inherited layers write (2), the `float_precision` scan (1) and the new command-line flags (1). The 259 that passed describe behaviour that did not change
(among them the line-ending test of the audit, which passes against the 2.0 parser once its fixture writes bytes, so that failure was
the fixture's). This is a one-off check, not part of the suite.

The same check was made for 2.1.1: its suite run against the unchanged 2.1.0 source gives 10 failures and 293 passes (and the same 6
skips). The 10 are the tests of what 2.1.1 changed: the parser's reference-probe block (4), the dataset's reference block and its
storage (1), the GEO build that keeps the model matrix identical with or without the clock tables (1), clocks read from the block (1),
the whole-run check that a planted age-like block changes no model prediction (1), Horvath not ranked on GSE40279 (1), and the GEO search that no longer asks NCBI (1).

For 3.0.0 the suite was run against the unchanged 2.1.1 source: four new test files cannot be imported (their modules did not
exist), 28 other tests fail, 4 error and 300 pass, with the same 6 skips.

### Properties checked in `test_protocol.py`

* **Splits.** Every sample is tested exactly once per repeat and folds never overlap. Folds are balanced on age. The seed controls
  the partition. With groups, no group is ever split between train and test. Tiny or constant-age data still split.
* **Preprocessing sees training data only.** Statistics come from the training fold, `transform` cannot change what was learned,
  sparse and constant features are dropped with a recorded reason, non-positive CRP becomes missing rather than being clipped, column
  order and missing columns are handled, and the pipeline survives `clone` and pickling.
* **Leakage controls.** *Positive control:* on pure noise (80 samples, 3,000 features), selecting features on all the data and then
  cross-validating reports a skill above 0.15, while the protocol's in-fold screening reports a skill below 0.05 and R-squared
  below 0.05. This shows the tests can detect the leak they guard against (Hastie, Tibshirani and Friedman, *Elements of Statistical
  Learning*, section 7.10.2). *Permutation null:* with ages shuffled, the whole protocol falls back to the baseline (null skill near
  zero) and the observed error lies outside the null. *Audit:* target leakage, tiny samples, duplicates, narrow or top-coded age
  ranges and a missing group column are reported, and critical findings stop the run.
* **Metrics and uncertainty.** The baseline has zero skill and every model beats it on the planted data; ranking follows MAE;
  bootstrap intervals contain their estimates; held-out conformal coverage is close to the nominal level; the calibration slope shows
  regression to the mean; residual acceleration is uncorrelated with age while raw acceleration is not.
* **Model comparison.** The corrected resampled t-test (Nadeau and Bengio) is more conservative than the naive paired t-test.
* **Planted truth.** With 40 age-related sites planted among 800, at least 20 of the elastic net's top 30 are planted ones (chance
  would give about 1.5), and they are chosen in most folds. The planted sites are scattered, not the first columns. Residual
  acceleration tracks the planted biological-age offset.
* **Determinism.** The same seed gives the same results and a different seed gives a different partition.
* **Robustness of the machinery.** Cancellation stops a run cleanly, progress is monotone and ends at 1, configuration errors are
  explicit, unknown or unavailable models are refused, and skipped optional checks are *stated* in the report instead of dropped.
* **External validation.** Transfer between two simulated cohorts works, a deliberately shifted cohort is detected by the
  covariate-shift AUC, and age-range and modality mismatches are reported or refused. Since 2.1 the report also words the shift as
  warnings: an adversarial AUC of 0.70 or more and a standardised mean difference of 0.5 or more (the feature is named, with its
  sign). Two cohorts drawn from the same generator give no warning, and the real numbers from the Windows run (AUC 0.868, albumin
  +0.78) give two. NHANES cohorts on different sides of the documented laboratory change get a third warning that says so, also for
  data sets built by 2.0, and a data set that merely claims another source never does.
* **Survival statistics.** The Cox likelihood, estimates and variances match a loop-by-loop implementation written for the test,
  maximised numerically, for Efron and Breslow ties; the published 6-mercaptopurine analysis (Freireich et al., 1963) is
  reproduced; without ties the score test equals the log-rank test computed from its definition; a planted hazard ratio is
  recovered; concordance matches a pair-by-pair count and does not depend on the block size; the proportional-hazards test has
  near-nominal size and detects a reversing effect; the score residuals sum to the gradient, the cluster-robust error matches a
  jackknife over clusters, and collinear or separated problems are refused. No comparison with R or lifelines has been made.
* **Parallel permutation null.** One worker and several give identical nulls, for a linear model and for a random forest, with and
  without groups; cancelling and progress reporting work with workers; the number of workers is validated. The quickstart notebook,
  whose stored outputs came from 2.0, reproduces them digit for digit under 2.1.

### Other properties worth knowing

* **PhenoAge** matches a separate textbook transcription of the published equations (written to share no code with the library) to
  within 1e-6 years on 200 random profiles. It stays finite when the mortality score saturates, rises with age, returns NaN rather
  than clipping a non-positive CRP, and propagates missing inputs.
* **Clock files.** A coefficient table must have the published number of probes (353 for Horvath, 71 for Hannum); malformed tables
  are rejected, partial coverage is refused, and missing probes are never imputed. A regression test checks that the clock module
  holds no hand-typed Horvath or Hannum weights (an earlier version shipped some; the test looks for two of those probe ids).
  Tests with random weights written to a temporary folder (never shipped) check that `build_geo_dataset` keeps all 71 probes of a
  table when `top_variance` would have dropped them, that tables with the wrong size or content are ignored, and that a data set
  built while no table was present says so in its notes and tells you to run `bioage fetch` again.
* **Formulas that are not predictions of age.** PhenoAge takes age as an input: when it is given shuffled ages as that input, its
  error against the true ages rises by more than a factor of 1.5 (a model that reads only biomarkers has no age input to corrupt),
  and the report draws it only in the
  "Reference formulas, not ranked" block, never in the model-comparison figure, in the HTML report, the Markdown report and the web
  page alike. A clock fitted on the evaluated series (Hannum on GSE40279) and one scored on partial probe coverage are placed there
  too. Reports written by 2.0 are read correctly: everything except PhenoAge counted as ranked, as before.
* **Data kind.** An external run on a real and a simulated or uploaded cohort is stamped "Mixed data" in the report, the run list
  and the summary, never with the kind of the test cohort alone.
* **Portability.** The GEO parser gives the same result for a plain file, a gzip file and files with LF, CRLF, CR or doubled-CR line
  endings, and skips blank lines in the header and the table (the 2.0 fixture wrote `\r\r\n` through Windows text mode; the parser
  tests for doubled CR and blank lines fail against the 2.0 parser). Nothing calls `read_csv(float_precision=...)`, which pandas 3.1
  deprecates. No two files differ only by case and every relative Markdown link matches the case of its target (version 2.0 had
  `docs/REPRODUCIBILITY.md` where its git history had `docs/reproducibility.md`). The inherited modules write under
  `BIOAGE_DATA_DIR`, not into the source tree.
* **TreeSHAP arithmetic.** The `shap` package accumulates tree attributions in single precision, so the efficiency identity holds to
  about 1e-7 to 1e-4 years, not 1e-8. The tolerance is therefore set by the method (1e-8 for `linear_exact` and
  `sampling_shapley`, 1e-3 for `shap_tree`) and written into the explanation; a test pins both and checks that an error of 5e-3
  years still fails.
* **Downloads.** URLs are restricted to an allow-list of hosts and plain HTTP to remote hosts is refused; size limits apply;
  an HTML error page is rejected and not kept; SHA-256 checksums are recorded; a tampered or upstream-changed cached file is detected.
  In the development workspace these ran against **local stand-in servers** only; the real servers were used once, on the project
  owner's machine (see below).
* **Inherited repository providers.** Version 1.0 had providers for SRA, ENA, ArrayExpress, BioStudies, GDC, TCGA, PRIDE,
  ProteomeXchange, MetaboLights and NCBI whose `download` wrote a generated sample table and reported it as a completed download,
  and a GEO provider that did the same when the real download failed. They now return a `FAILED` result with no files and say that
  the download is not implemented (search and preview still work); GEO returns `FAILED` when its download fails. Fourteen tests
  cover this, including a check that a local file named like the series is not used as a substitute. Run against the original
  providers, twelve of them fail, so they do detect the old behaviour. One more test scans every provider's `download` method
  for table-building or random-number calls; it is a tripwire, not a proof. Another covers the GEO search: up to 2.1.0 it also
  asked the live NCBI service and listed the answers as studies with made-up sample counts and tissue; it now answers from a
  curated list of four series, and the test fails on any name lookup or any result outside that list (it fails against the 2.1.0
  source). The real GEO and NHANES path is the one in
  `bioage fetch`, tested here only against local stand-in servers and run once against the real servers on another machine (see
  below).
* **Simulators.** Output is deterministic for a seed, can never be mistaken for real data (the provenance record, the
  `cgSIM` probe names and the report stamp all say so), and the clinical simulation is consistent with PhenoAge.
* **Run store and API.** Run and dataset ids cannot escape their folders; error responses are JSON and leak no paths or internals;
  Host and Origin checks work; the API has no route that accepts a model file, and a bundle with a wrong checksum or type is
  refused; reports escape untrusted names (a dataset called `<script>`, a run label and a feature name all render as text).
* **Interface wiring.** There is no JavaScript test runner in the project, so one pytest checks what breaks silently: that every
  `import` in the interface resolves, every view the router names exists, and every API path the interface calls is a real route.
  It was itself checked by deleting an import and by calling an undefined path; both made it fail.

## What the simulated demo shows

These numbers come from `bioage demo` on **simulated data**. They show that the pipeline behaves as it should when the truth is
known. They are not estimates for any human population, and the clinical simulator was deliberately given only a weak age signal.

| | Simulated clinical cohort | Simulated methylation cohort |
| --- | --- | --- |
| Samples x features | 800 x 9 | 400 x 1,200 |
| Cross-validation | 3 repeats of 5 folds | 2 repeats of 5 folds |
| Baseline MAE (predict the training mean) | 14.59 years | 16.38 years |
| Best model | ridge | elastic net |
| MAE of the best model | 11.42 [10.92, 11.96] | 2.61 [2.42, 2.81] |
| Skill against the baseline | 0.217 | 0.840 |
| R-squared | 0.325 | 0.969 |
| Calibration slope | 0.32 | 0.94 |
| Corrected t-test against the baseline | p < 1e-9 | p < 1e-11 |
| 90% interval: held-out coverage | 0.902 | 0.901 |
| Coverage by age tercile (young, middle, old) | 0.86, 0.99, 0.86 | 0.90, 0.93, 0.88 |
| Interval half-width | 22.4 years | 5.5 years |
| Label-permutation null MAE (shuffled ages) | mean 14.60, minimum 14.59 (10 shuffles) | mean 16.44, minimum 16.36 (5 shuffles) |
| Permutation p-value | 0.091 (the smallest 10 shuffles can give) | 0.167 (the smallest 5 shuffles can give) |
| Reference formula, not ranked | PhenoAge: MAE 7.7, bias -6.5 years | Horvath and Hannum: not scored (no coefficient files) |

What to take from it:

* With shuffled ages the pipeline falls back to the baseline in both cohorts (null skill about zero), so it is not leaking.
* The observed error lies far below every shuffled-age error. The p-values are large only because the demo runs few shuffles;
  `bioage run --permutations 200` reports a p-value as small as 0.005.
* The calibration slope of 0.32 on the clinical cohort is regression to the mean from a weak signal, and the 22-year interval is
  the honest consequence. Coverage by tercile (0.86, 0.99, 0.86) shows the limit of one interval width for all ages.
* Stress tests on the clinical cohort: adding noise of half a standard deviation to every feature raises the ridge MAE from 11.41 to
  11.73; deleting half of all test entries at random raises it to 12.72.
* Dropping one marker at a time changes the ridge MAE by at most 0.26 years (glucose), so no single marker carries the model.
* PhenoAge has a bias of -6.5 years on the simulated clinical cohort because the simulator is not NHANES III. That number says
  nothing about PhenoAge, and PhenoAge is not ranked against the trained models in any case: it takes age as an input.

## Real-data results from another machine

Version 2.0.0 was run against the real servers by the project owner, on Windows 11 with Python 3.12.10, 16 CPUs, numpy 2.5.5,
pandas 3.1.1, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1 and PyTorch 2.15.0, with seed 0. The code was 2.0.0 plus a small hotfix in
four files (the GEO parser skips blank lines, a test fixture writes bytes, one test tolerance was loosened, two `.gitignore` lines)
whose intent version 2.1 includes. The development workspace for this release has no route to the CDC or NCBI servers, so
**none of the numbers below were reproduced here**. They are copied from the JSON reports of that run (`bioage-validation/1` and
`bioage-external/1`); the reports themselves are not part of the repository. The run is one run on one machine: treat it as the
first real-data evidence that the pipeline works on the real files, and as a source of questions, not as a benchmark.

**NHANES 2017-2018.** 4,540 adults aged 20 to 79 (mean 49.2) with all nine blood markers, out of 9,254 people in the demographics
file; unweighted. 3 repeats of 5-fold cross-validation, 500 bootstrap resamples, 200 label permutations.

| Model | MAE, years | R-squared | Skill against the baseline |
| --- | ---: | ---: | ---: |
| Baseline: predict the training mean | 14.20 | 0.00 | 0 |
| Ridge | 13.03 | 0.04 | 0.08 |
| Elastic net | 13.00 | 0.05 | 0.08 |
| Random forest | 11.38 | 0.29 | 0.20 |
| Histogram gradient boosting (best) | 11.27 [11.04, 11.49] | 0.29 [0.27, 0.31] | 0.21 [0.19, 0.22] |

* The best model beats the baseline by 2.9 years of MAE (corrected resampled t-test, p = 3e-12) and ridge by 1.8 years (p = 3e-10).
  The two tree models beat the two linear ones by about 1.6 to 1.7 years, which suggests nonlinear structure or interactions that
  the linear models cannot use; that was not investigated.
* With ages shuffled and the whole protocol rerun 200 times, the null MAE averaged 14.23 (smallest 14.17) against an observed 11.29,
  so p = 0.005, the smallest value 200 shuffles can give. The pipeline does not leak on this data.
* Even the best model has a calibration slope of 0.29: its predictions are compressed towards the middle of the age range, and the
  90% interval is 22.5 years wide on each side. The intervals covered 0.90 of held-out people overall and 0.84, 0.99 and 0.86 in the
  youngest, middle and oldest third (20-40, 40-60, 60-79).
* Removing one marker at a time raised the best model's MAE most for glucose (+0.74 years, 95% interval 0.59 to 0.90), then mean
  cell volume (+0.45) and red-cell distribution width (+0.35).
* PhenoAge, applied to the same 4,540 people, had an MAE of 6.26 years. That is **not comparable** with the rows above: PhenoAge takes
  chronological age as an input and was trained on mortality. Version 2.0 drew it in the model-comparison figure next to the trained
  models, which invited exactly that comparison; version 2.1 shows it only as a reference formula.

**External validation, NHANES 2017-2018 to 2015-2016.** Histogram gradient boosting fitted on the 4,540 people of 2017-2018 and
scored once on the 4,787 of 2015-2016.

| | Value |
| --- | --- |
| MAE, years | 11.02 [10.82, 11.25] |
| Baseline MAE (the training cohort's mean age) | 14.09 |
| R-squared, calibration slope | 0.30 [0.28, 0.32], 0.34 [0.32, 0.35] |
| Cohort-shift AUC (can a classifier tell the cohorts apart?) | 0.87 |
| Largest standardised mean differences | albumin +0.78, alkaline phosphatase -0.35; the other seven markers 0.06 or less |
| Warnings in the 2.0 report | none |

* The error on the other cycle (11.0) is about the same as the cross-validated error within 2017-2018 (11.3), so this run gives no
  sign that cross-validation within one cycle was optimistic.
* The two markers that differ most are albumin and alkaline phosphatase, which are two of the analytes for which CDC documents a
  change of instrument and laboratory between these cycles and recommends an adjustment. The pattern is consistent with a
  measurement difference rather than a difference between the populations, but nothing here tests that. BioAge-X applies no
  adjustment (see [LIMITATIONS.md](LIMITATIONS.md), item 11).
* The 2.0 report contained no warning although the AUC was 0.87 and one marker differed by 0.78 standard deviations. That gap is
  closed in 2.1, which would have printed two warnings and the note on the laboratory change.

**GEO GSE40279**, whole-blood methylation (450k) from Hannum et al.: 656 samples (338 female, 318 male), ages 19 to 101 (mean
64.0). The 20,000 highest-variance probes of 473,034 were kept before modelling (a label-free filter); 2,000 more were screened by
correlation with age inside every training fold. 2 repeats of 5-fold cross-validation, 200 bootstrap resamples, 200 permutations.

| Model | MAE, years | R-squared | Skill against the baseline |
| --- | ---: | ---: | ---: |
| Baseline: predict the training mean | 11.91 [11.33, 12.55] | 0.00 | 0 |
| Elastic net (best) | 4.99 [4.66, 5.31] | 0.80 [0.76, 0.84] | 0.58 |
| Ridge | 5.08 | 0.80 | 0.57 |
| Random forest | 5.82 | 0.75 | 0.51 |

* Elastic net and ridge are a tie (difference 0.09 years, corrected t-test p = 0.47); both beat the baseline by about 7 years.
  The elastic net kept about 120 probes (median of the folds).
* Shuffled ages, 200 times: null MAE averaged 13.14 (smallest 12.24) against an observed 4.95; p = 0.005, the floor for 200 shuffles.
* 90% intervals: 0.90 coverage overall; 0.89, 0.97 and 0.85 in the youngest (19-58), middle (58-71) and oldest (71-101) third.
* **Horvath and Hannum were not scored.** Only 7 of the 353 Horvath probes and 4 of the 71 Hannum probes were among the 20,000
  kept, and BioAge-X refuses to score a clock on partial coverage. Version 2.1.1 reads every probe of an official coefficient table
  that is present in `data/reference/` into a block that only the clocks use (version 2.1.0 put them in the model matrix, which was
  an error; see the changelog); it has not yet been run on the real series. Where Hannum is scored on this series it is flagged
  in-sample, because that clock was fitted on these 656 people, and Horvath is not ranked there either, because it may have been
  fitted on them too (not confirmed; see [LIMITATIONS.md](LIMITATIONS.md)).
* This is **not a clock benchmark**. It is one cohort from one study, and the folds split samples that share arrays and plates, so
  batch structure is shared between training and test and the figures are likely to be optimistic for new data. `bioage run
  --group-column plate` (2.1) keeps each plate in one fold and is the check to run next.

**Time and memory.** NHANES validation: 809 seconds. GEO: 3,014 seconds to download (1.18 GB) and parse, with 265 MB peak memory,
and 13,893 seconds (3.9 hours) to validate, with the permutation test running one shuffle after another. Version 2.1 runs the
shuffles in parallel with identical results; the effect on this run was not measured. The `bioage demo` took 375 seconds on this
machine, against two to three minutes on the 2-CPU development workspace; the data and runs folders were in a folder synchronised by
a cloud-storage client, which is a precaution to avoid, not a measured cause.

**What this run does not show.** Nothing about outcomes (mortality, disease), about any cohort other than these three files, or
about Python versions, operating systems and library versions other than the ones listed. The NHANES numbers are unweighted, so they
describe the people in the file, not the US population. Docker was not available on that machine, so the image has still never been
built.

## Not verified

* **Reproduction of the real-data run.** The numbers above come from one run on one Windows machine and were not repeated in the
  development workspace (no route to the servers) or anywhere else.
* **Versions 2.1.0 to 3.0.0 on real data.** These releases were tested on simulated data and local stand-in servers. The 3.0
  analyses (nested selection, subgroups, survival) and the mortality download have never met real files.
  No real series has been rebuilt and scored since 2.0: that includes the reading of clock probes on GSE40279 (and whether the model
  matrix then equals the one the 2.0 run used), the cohort-shift warnings on real NHANES files, and the speed-up of the parallel
  permutation test on the 200-shuffle GEO run.
* **Whether Horvath's clock was trained on GSE40279.** Not settled; see [LIMITATIONS.md](LIMITATIONS.md). The clock is reported as
  possibly in-sample there and is not ranked.
* **PhenoAge coefficients** were entered from the paper and checked against a second transcription of the same equations. They
  have not been compared with the authors' own implementation. Its agreement with age on real NHANES (MAE 6.3 years, r = 0.87) is
  partly built in, so it is not a check of the coefficients either.
* **Horvath and Hannum clocks** have only been exercised against planted truth and, on the Windows machine, as far as the probe
  check. Their coefficient tables are not distributed with the project; where the ones used in that run came from is the owner's
  record, and the report names the file and its SHA-256.
* **XGBoost and TreeSHAP** were not installed in the development workspace. They were exercised in the Windows run, where the
  efficiency errors were 4.5e-7 years (scikit-learn trees) and 5.4e-5 years (XGBoost). The 2.1 tolerance was set from those numbers
  and has not been run against `shap` here.
* **Lint.** `ruff` could not be installed in the development workspace. The unused imports, unused variables and f-strings without
  placeholders that ruff's default rules report (136 in the Windows audit) were removed with a small checker written for the
  purpose, and that checker also looked for undefined names; ruff itself may still report something the checker does not look for.
* **Operating systems and Python versions.** Linux with Python 3.13 (development workspace) and Windows 11 with Python 3.12 (2.0
  only). macOS, Python 3.10, 3.11 and 3.14 have not been tried. The CI matrix for Linux, Windows and macOS is written but has not
  run.
* **Browsers.** Chromium only.
* **Docker.** The image has never been built.
