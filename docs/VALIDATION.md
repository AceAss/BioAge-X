# Validation

This page says what has been checked about the **software**, how to repeat each check, and what has not been checked. It makes no
claim about ageing biology: every trained model reported here was fitted to simulated data.

## In one paragraph

The test suite has 246 tests: 241 pass, 5 skip because optional packages are not installed, none fail (Python 3.13, scikit-learn
1.9.1). The tests include positive controls (a leaky procedure that the protocol must *not* reproduce), planted-truth recovery on
simulated cohorts, an independent re-implementation of PhenoAge, and checks that two runs with the same seed give the same bytes.
The web interface was exercised in headless Chromium at desktop and phone widths in light and dark themes. Nothing was checked
against a real cohort, because the workspace used for development had no route to the NHANES or GEO servers.

## Repeat the checks

```bash
pip install -e ".[web,dev]"
python -m pytest tests -q            # 241 passed, 5 skipped on the development machine (about a minute on 2 CPUs)
bioage demo                          # fits both simulated cohorts end to end and writes HTML reports
pip install playwright && playwright install chromium
python scripts/ui_smoke.py           # optional: 7 pages x desktop/phone x light/dark in headless Chromium
```

`scripts/ui_smoke.py` builds its own throw-away data and run folders, so it leaves nothing behind. It fails if a page writes a
console error or warning, throws, scrolls sideways, is empty, shows an unrendered value (`undefined`, `NaN`, `[object`), or lacks the
simulated-data stamp. It was itself checked by injecting a layout fault and a console error: both were reported and the exit
status was 1.

## The test suite

| File | Tests | What it establishes |
| --- | ---: | --- |
| `test_protocol.py` | 42 | splitting, preprocessing, leakage controls, metrics, uncertainty, model comparison, planted-truth recovery, determinism, external validation (details below) |
| `test_data_layer.py` | 61 | the dataset container, NHANES and GEO parsing, the downloader, the dataset store, the simulators |
| `test_clocks.py` | 22 | PhenoAge against an independent implementation; coefficient-file handling for Horvath and Hannum; no embedded methylation weights |
| `test_runs.py` | 20 | the run folder, background execution, cancellation, recovery, model bundles, report escaping |
| `test_shap_consistency.py` | 13 | attributions add up to the prediction minus the base value, and match closed forms where those exist |
| `test_api.py` | 13 | the HTTP API over a real socket, security headers, error shapes, and that every module and API path the interface uses exists |
| `test_cli.py` | 7 | every command, one-line errors, the refusal to bind publicly, the example configurations |
| `test_upload.py` | 6 | the CSV upload format and its error messages |
| `test_notebook.py` | 1 | the quickstart notebook runs cell by cell and its text is true (simulated stamp, skill against the baseline, shuffled-age control, acceleration correlations); against the old 1.0 notebook it fails |
| `test_paths.py` | 3 | where the data and runs folders live: the environment variables win; a source checkout keeps them next to the code; an installed copy uses the working directory |
| `test_data_leakage.py`, `test_preprocessing.py`, `test_models.py`, `test_metrics.py`, `test_profiler.py` | 5, 3, 5, 2, 2 | inherited tests, updated to the 2.0 interfaces |
| `test_acquisition.py`, `test_network.py` | 37, 1 | inherited layers (23 inherited tests plus 14 new ones that keep downloads honest, see below); 1 test in each file skips without `httpx` |
| `test_ai_and_integrations.py`, `test_integrations.py`, `test_gnn.py` | skipped | whole files skip without `httpx` or `torch` |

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
  covariate-shift AUC, and age-range and modality mismatches are reported or refused.

### Other properties worth knowing

* **PhenoAge** matches a separate textbook transcription of the published equations (written to share no code with the library) to
  within 1e-6 years on 200 random profiles. It stays finite when the mortality score saturates, rises with age, returns NaN rather
  than clipping a non-positive CRP, and propagates missing inputs.
* **Clock files.** A coefficient table must have the published number of probes (353 for Horvath, 71 for Hannum); malformed tables
  are rejected, partial coverage is refused, and missing probes are never imputed. A regression test checks that the clock module
  holds no hand-typed Horvath or Hannum weights (an earlier version shipped some; the test looks for two of those probe ids).
* **Downloads.** URLs are restricted to an allow-list of hosts and plain HTTP to remote hosts is refused; size limits apply;
  an HTML error page is rejected and not kept; SHA-256 checksums are recorded; a tampered or upstream-changed cached file is detected.
  These were run against **local stand-in servers**, never against the real servers.
* **Inherited repository providers.** Version 1.0 had providers for SRA, ENA, ArrayExpress, BioStudies, GDC, TCGA, PRIDE,
  ProteomeXchange, MetaboLights and NCBI whose `download` wrote a generated sample table and reported it as a completed download,
  and a GEO provider that did the same when the real download failed. They now return a `FAILED` result with no files and say that
  the download is not implemented (search and preview still work); GEO returns `FAILED` when its download fails. Fourteen tests
  cover this, including a check that a local file named like the series is not used as a substitute. Run against the original
  providers, twelve of them fail, so they do detect the old behaviour. One more test scans every provider's `download` method
  for table-building or random-number calls; it is a tripwire, not a proof. The real GEO and NHANES path is the one in
  `bioage fetch`, tested only against local stand-in servers.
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
| Reference clock | PhenoAge: MAE 7.7, bias -6.5 years | Horvath and Hannum: not scored (no coefficient files) |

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
  nothing about PhenoAge.

## Not verified

* **Real cohorts.** No NHANES or GEO file has been downloaded or analysed. The parsers were tested on files written to match the
  published layouts and on local stand-in servers; the first real download may reveal a layout the tests did not anticipate.
* **PhenoAge coefficients** were entered from the paper and checked against a second transcription of the same equations. They
  have not been compared with the authors' own implementation or with NHANES outputs.
* **Horvath and Hannum clocks** have only been exercised against planted truth, because the official coefficient tables are not
  distributed with the project.
* **XGBoost and TreeSHAP** are not installed here; their code paths are not run (see [LIMITATIONS.md](LIMITATIONS.md)).
* **Other Python versions and operating systems.** One Python version (3.13) on Linux. Results can differ in the last digits with
  other library versions.
* **Browsers.** Chromium only.
* **Docker.** The image has not been built.
