# Changelog

## 3.0.0

Version 3.0 asks the question that age-prediction error cannot answer, whether the age gap matters, and measures the optimism of
picking the best model. It also fixes several ways an ordinary spreadsheet file could be read wrongly without any warning. The new
analyses have been run on simulated data and local stand-ins only, never on real files.

### Added

* **Age gap and death.** With follow-up, a run can test each model's residual age gap (and PhenoAge's) against mortality: Cox models
  of age, age squared and sex with and without the gap, hazard ratios per standard deviation and per 5 years, Holm-adjusted
  likelihood-ratio tests, Harrell's C with a bootstrap interval for the change, and a proportional-hazards test. Fewer than 10 deaths
  give no hazard ratio; thin data and short follow-up are flagged. Reports and the web page show a hazard-ratio figure. Rows that
  share a group value (repeated examinations) get cluster-robust errors when there are 30 or more groups.
* **NHANES linked mortality.** `bioage outcomes <dataset>` (or a button on the Datasets page) downloads the NCHS public-use Linked
  Mortality File of each cycle and links it. Uploads can name follow-up time and death columns; the simulator now generates follow-up.
* **Nested model selection** (on by default with two or more models): the choice is repeated inside every training fold, and the report
  gives the error of the whole procedure, how often each model won, and the optimism of the best model's figure.
* **Subgroups.** Error, age-adjusted gap, skill and interval coverage of the best model by sex, ethnicity, cycle, batch, plate, site and
  other recorded groups.
* **Holm-adjusted p-values** for the comparisons of the best model with the others.
* **Audit** findings for fewer groups than folds, and for a `group` column that the folds ignore.
* **Reading files.** UTF-8, UTF-16 and Windows-1252; commas, semicolons or tabs; decimal commas; Excel's `sep=` line; a clear message
  for Excel workbooks and binary files. Every guess that changes how values are read is reported.
* **Prediction.** The id column is carried into the results (`bioage predict --id-column`, the web form, `id` in JSON rows), and each
  prediction says how many inputs cannot be right (`n_implausible_inputs`) and whether the age is possible (`plausible_prediction`).

### Changed (may affect scripts)

* The report schema is now `bioage-validation/2` (only additions: `nested_selection`, `subgroups`, `outcomes`, Holm fields).
* `bioage predict` writes a first column with the id (or `row`), and two new columns; `--age-column` defaults to finding `age`.
* Columns named `id`, `sample_id`, `SEQN`, `subject_id` or `participant_id`, pandas index columns and row numbers are **no longer used
  as predictors** in uploads. A model that used one before will differ; that column should never have been a predictor.
* `predict` requests with `ages` need one number from 0 to 120, or null, per row. A blank age no longer removes age acceleration for
  every row, only for that one.
* An unknown model name is refused when the run is requested rather than after it starts.
* With a group column, bootstrap intervals, model comparisons and the permutation null now respect the groups. Before, they treated
  every row as independent, which made them too optimistic for repeated examinations. Without a group column, results are unchanged.
* The web form no longer ticks "keep groups together" by itself for a public study, where a `group` column usually marks cases and
  controls rather than people.
* Text in prediction files that a spreadsheet would run as a formula is prefixed with an apostrophe.

### Fixed

* A semicolon file with decimal commas could be read with every number as text. One cell such as `<0,1` made its whole column text.
  Single non-numeric cells are now counted and reported instead.
* Without a sample id column, an identifier or row number in the file became a predictor, and in a file sorted by age that alone could
  predict age.
* Unrecognised sex codes, PhenoAge columns that were ignored or spelled differently, and values in the wrong unit are reported at upload.
* Rebuilding a dataset deleted the old copy before moving the new one into place, so a failure there (a file held open on Windows)
  could lose it or leave it half removed. The old copy is now set aside and restored if the move fails.
* An upload just over the 100 MB limit was refused with status 400 instead of 413.

### Known gaps

The mortality download has never been run against CDC's server, and no 3.0 analysis has seen real data. The Cox model has been checked
against independent references written for the tests and a published analysis, not against R or lifelines. Mortality follow-up in the
public files is short and partly synthetic (see [docs/LIMITATIONS.md](docs/LIMITATIONS.md)).

## 2.1.1

Version 2.1.1 corrects a design error in 2.1.0. **Do not use 2.1.0 on real data.** The error was in the 2.1.0 change that let the
Horvath and Hannum clocks be scored; the numbers of the 2.0 run on real data do not depend on it. It also removes a defect of the inherited GEO search, described under
*Fixed*.

### Fixed

* **Clock CpGs no longer reach the models.** In 2.1.0, `bioage fetch geo_gse40279` added the CpGs of the official Horvath and Hannum
  tables found in `data/reference/` to the feature matrix, so every model could train on them. Those clocks chose their CpGs using
  age labels, Hannum's from the very 656 samples of GSE40279. A model that can pick among them is told in advance which sites carry
  the signal in the samples it is tested on, so its cross-validated error on that series would have been optimistic, by an amount
  that was not measured, and the model results would have depended on whether the tables happened to be installed when the series
  was built. The CpGs are still read, so that the clocks can be scored with full coverage, but they are stored in a separate block
  (`Dataset.reference_X`, saved as `reference_X.npz`) that only the clocks read. The model matrix is the one the variance filter
  selects, with or without tables, so its fingerprint no longer depends on them and should equal that of a 2.0 build of the same
  series (not yet checked on the real file). A series built by 2.1.0 has the clock CpGs inside its model matrix: build it again with
  `bioage fetch geo_gse40279`, which reuses the downloaded file.
* **The inherited GEO search no longer invents entries.** `GEOProvider.search`, in the layer inherited from 1.0 that neither the
  command line nor the web interface uses, asked the live NCBI service whenever the curated list gave fewer matches than the
  limit, and listed every identifier that came back as a study with a fixed sample count (120), tissue ("Blood / Clinical
  Cohort") and age-metadata flag that were not read from the service, under an accession made from a database identifier that is
  not a GEO accession. The same code is in 1.0, 2.0 and 2.1.0. Search now answers from the curated list of four series and makes
  no network call. It was the only connection to another machine that a run of the suite without the optional packages made.

### Changed

* **Horvath is not ranked on GSE40279.** The 2013 paper trained the clock on 39 data sets. One of them (its data set 3) is a large
  whole-blood study of healthy individuals that the paper cites to the group that deposited GSE40279, and an independent analysis
  (Dhingra et al., PLoS ONE 2019) lists GSE40279 among the data sets drawn from those used to develop the clock. Neither source says
  outright that the series was in the training half, and the paper's text gives no accession number, so the overlap is not
  confirmed. The report now says that the clock "may have been fitted on this series (not confirmed)", shows it with the reference
  formulas and does not rank it (`possibly_fitted_on_this_dataset`). The Hannum clock is still flagged as certainly in-sample there.
  The paper's table of data sets (Additional file 1) would settle the question; see [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
* **Report and parser.** `dataset.n_reference_features` appears when a data set has a reference block. In the GEO parser the argument
  `always_keep` of 2.1.0 is now `reference_probes`, and its result is returned in `SeriesMatrix.reference`, not in the matrix.
* **Tests.** The suite collects 306 tests, six more than 2.1.0. Run against the unchanged 2.1.0 source, 10 of them fail and 293 pass,
  so they detect what they were written for. One of them plants a block that is almost a copy of age and checks that not one model
  prediction changes when the block is present.

### Known gaps

Neither 2.1.0 nor 2.1.1 has been run on real data. Untested there: whether the model matrix of the real series built by 2.1.1 has the
fingerprint of the 2.0 build, and how the clocks score once their CpGs are present. A run of the suite without the optional
packages was watched once for connections to other machines (a throwaway check, not part of the suite): it found one, the GEO
search fixed above, and none after the fix. The tests that need `httpx` exercise the inherited integrations layer, skip in the
development workspace and were not watched, so for a full installation the suite is not known to be offline. The other gaps of
2.1.0 stand (see below and [docs/VALIDATION.md](docs/VALIDATION.md)).

## 2.1.0

Version 2.1 responds to the first run of 2.0 on real data. The project owner ran 2.0 on Windows 11 with Python 3.12 and every
optional package installed, against the live NHANES and GEO servers: 270 tests passed, 2 failed and 1 skipped, and models were
validated on NHANES 2017-2018 and GEO GSE40279 and tested on NHANES 2015-2016 (numbers and caveats in
[docs/VALIDATION.md](docs/VALIDATION.md)).
That run showed that the pipeline works on the real files. It also showed two failing tests, a figure that placed PhenoAge next to
models that never see age, a cross-cohort result that carried no warning although the cohorts differed, Horvath and Hannum clocks
that could not be scored because a variance filter had removed their probes, and a validation that took 3.9 hours. This release
deals with those. The models, the splits and the statistics are unchanged, and the stored outputs of the quickstart notebook are
reproduced digit for digit.

### Added

* **Parallel permutation test.** The label-permutation test repeats the whole protocol once per shuffle (200 times in the real GEO
  run, which took 3.9 hours), and it can now use several processes: `permutation_workers` in the configuration and
  `bioage run --workers N` on the command line, by default up to 8. All shuffles are drawn before any process starts, so the result
  does not depend on the number of workers; the tests compare one worker with two. The speed-up on the real series was not measured.
* **`bioage run --group-column COLUMN`**, so that samples sharing a value (a subject, or the plate of a methylation array) are never
  split between training and test. The configuration field existed in 2.0.
* **Cohort-shift warnings.** An external validation now warns when the two cohorts are easy to tell apart (adversarial AUC of 0.70
  or more) or when a marker's mean differs by 0.5 standard deviations or more, and names the markers. The real NHANES 2017-2018 to
  2015-2016 run had an AUC of 0.87 and an albumin difference of 0.78 standard deviations and no warning.
* **NHANES laboratory-change note.** CDC documents a change of instrument and laboratory for the standard biochemistry profile
  between the 2015-2016 and 2017-2018 cycles and recommends an adjustment for some analytes. Every NHANES data set now says so in
  its notes, and an external validation across the change says so in its warnings. BioAge-X applies no adjustment and embeds no
  equations.
* **Clock probes kept in GEO builds.** `bioage fetch geo_gse40279` keeps every CpG of an official coefficient table found in
  `data/reference/` in addition to the highest-variance probes, so that Horvath and Hannum can be scored with full coverage (in the
  real 2.0 run only 7 of 353 and 4 of 71 probes survived and both clocks were refused). Running the command again reuses the
  downloaded file and only repeats the parse. It also reports its progress. **Correction (2.1.1):** this release put those CpGs
  into the model matrix, and the statement that the list uses no sample information was wrong, because the clocks chose their CpGs
  with age labels. 2.1.1 stores them in a separate block that no model reads.
* **Report fields.** For each reference formula: `rankable`, `not_ranked_because`, `uses_age_as_input` and
  `fitted_on_this_dataset`. In explanations: `efficiency_tolerance`. In the cohort-shift block: `thresholds`. The `data_kind` of an
  external run can be `mixed`.
* **CI.** Windows and macOS jobs next to Linux, and a lint job (`ruff` with its default rules, configured in `pyproject.toml`).
* **Tests.** The suite collects 300 tests, up from 243. Run against the unchanged 2.0 source, 38 of them fail and 259 pass, so the new
  tests detect what they were written for ([docs/VALIDATION.md](docs/VALIDATION.md)). New test modules check that every relative
  Markdown link resolves with its exact case and that no two files differ only by case, and that the inherited layers write under
  `BIOAGE_DATA_DIR`.

### Changed

* **PhenoAge is no longer ranked.** It takes chronological age as one of its ten inputs, so its error against age is partly built in.
  The report and the web interface show it in a table called "Reference formulas, not ranked" and no longer draw it in the
  model-comparison figure. A clock that was fitted on the series it is scored on (Hannum on GSE40279), or that has partial probe
  coverage, is treated in the same way. Reports written by 2.0 are read correctly.
* **Mixed-kind external runs.** An external validation of a model fitted on one kind of data and tested on another is stamped *Mixed
  data*. In 2.0 the stamp showed only the test cohort's kind, so a model fitted on simulated data and scored on real data looked
  real. The form that starts such a run says so before it is submitted, and the run list shows the same stamp.
* **Long run names** no longer squeeze the header of the report page and of the standalone report: the title wraps and the details
  box is at most 300 pixels wide.
* **TreeSHAP tolerance** is set by method: 1e-8 years for the exact and sampling methods, 1e-3 years for `shap_tree`, which computes
  in float32 inside the shap library (errors seen on the Windows run: 4.5e-7 years for scikit-learn trees, 5.4e-5 for XGBoost). The
  tolerance is written into the explanation.
* **The inherited layers write under `BIOAGE_DATA_DIR`** (the repository-search cache, the files its providers download and the
  tables they import, the online-lookup cache and its provenance records). In 2.0 they wrote relative to the current directory or
  into the source tree. `.gitignore` now covers what they write and keeps the placeholder files.
* **Lint.** The 136 findings of `ruff check` with its default rules in the Windows audit (unused imports and variables, f-strings
  without placeholders, duplicate dictionary keys) were removed, and no name that another module or a test imports was removed with
  them. `ruff` itself could not be run in the development workspace; see [docs/VALIDATION.md](docs/VALIDATION.md).
* **Documentation.** METHODS, LIMITATIONS, VALIDATION, DATA, API, DESIGN, reproducibility and the READMEs describe the above. The
  validation page reports the Windows run, marked as one run on one machine that was not reproduced here.

### Fixed

* **Two tests failed on Windows.** The line-ending test wrote its fixture in text mode, which turns `\r\n` into `\r\r\n` there; the
  fixture now writes bytes, and the GEO parser itself now accepts LF, CRLF, CR or a mixture and ignores blank lines. The TreeSHAP
  test compared float32 arithmetic with a double-precision tolerance (see above).
* **The progress bar moved backwards.** With the permutation test and the ablation switched on, a run reported 99%, then 50% to 80%
  during the ablation, then 100%, and 92% while the final model was fitted. The stages now report in the order in which they run,
  and the final model, the attributions and the report share the last tenth of the bar.
* **`read_csv(float_precision=...)`**, which pandas 3.1 deprecates, is no longer used; nothing depended on it, because the features
  and target are stored bit-exact in `X.npz`.
* **Two names for one file.** 2.0 shipped `docs/REPRODUCIBILITY.md`, a case-only rename of the 1.0 file `docs/reproducibility.md`.
  On Windows and macOS the two names are the same file, and elsewhere a repository could hold both. The original name is back, and
  a test fails if two paths in the repository ever differ only by case.
* **The 2.0.0 list of removed files** (below) was incomplete.

### Known gaps

The numbers of the real-data run were not reproduced in the development workspace, which has no route to the servers. Version 2.1
itself has not been run on real data: the retention of clock probes on the real series, the new shift warnings on real NHANES files
and the speed-up of the parallel permutation test are untested there. `ruff`, the CI matrix for Windows and macOS, Python 3.10,
3.11 and 3.14, browsers other than Chromium and the Docker image have not been run, and TreeSHAP and XGBoost were exercised only in
the Windows run. See [docs/VALIDATION.md](docs/VALIDATION.md) ("Not verified") and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## 2.0.0

Version 2.0 turns the project from a demonstration into a validation workbench. The model-fitting code was rebuilt around an
evaluation protocol, the web layer was replaced, and the claims were reduced to what has been checked.

### Added

* **Validation protocol**: age-balanced repeated cross-validation with group support, preprocessing and tuning inside the folds, a
  mean-age baseline, bootstrap intervals, calibration, cross-conformal prediction intervals with held-out coverage, age-adjusted
  acceleration, corrected resampled t-tests and Wilcoxon tests, label-permutation test, noise and missing-data stress tests, feature
  ablation, external validation with covariate-shift diagnostics, and a pre-flight audit that blocks runs on unusable data.
  See [docs/METHODS.md](docs/METHODS.md).
* **Real-data pathway**: NHANES 2015-2018 and GEO GSE40279 parsers, a downloader with a host allow-list, size limits and recorded
  checksums, CSV import with an explicit format, and simulators whose output is stamped as simulated everywhere.
* **Reference clocks**: PhenoAge built in with its published constants; Horvath and Hannum scored only from official coefficient
  tables supplied by the user, with strict size checks and no imputation.
* **Runs**: a file-based run store, background execution with cancellation and recovery, standalone HTML and Markdown reports,
  predictions files, checksummed model bundles, predictions with intervals and out-of-range warnings, labelled explanations.
* **Interfaces**: the `bioage` command (`datasets`, `fetch`, `import`, `run`, `external`, `runs`, `show`, `predict`, `models`,
  `clocks`, `doctor`, `demo`, `serve`), a JSON API ([docs/API.md](docs/API.md)) and a web interface ([docs/DESIGN.md](docs/DESIGN.md)).
* **Notebook**: a new quickstart (`notebooks/01_quickstart_bioage_x.ipynb`) that runs the protocol on simulated data and explains how
  to read the result, with the outputs of a real execution stored in it and a test that runs it. The 1.0 notebook no longer ran (it
  imported classes that were replaced) and scored a model on the rows it was trained on.
* **Project**: `pyproject.toml`, requirements files, Dockerfile, CI workflow, example configurations, `scripts/ui_smoke.py`, and
  documentation ([docs/](docs/README.md)). The test suite has 241 passing tests and 5 skipped.

### Changed

* The inherited repository connectors for SRA, ENA, ArrayExpress, BioStudies, GDC, TCGA, PRIDE, ProteomeXchange, MetaboLights and NCBI
  no longer write a generated sample table and report it as a completed download: `download` returns a `FAILED` result with no
  files and says that downloads are not implemented (search and preview are unchanged). The GEO connector no longer falls back to a
  generated matrix when the download fails, and no longer copies a local file named like the series.
* The web layer is a Starlette API with a static interface and no build step; it replaces the Next.js and FastAPI layer. The interface
  was redesigned from scratch.
* By default `data/` and `runs/` sit next to the code in a source checkout and in the working directory for an installed copy; the
  environment variables `BIOAGE_DATA_DIR` and `BIOAGE_RUNS_DIR` override both.
* The README, citation and security policy were rewritten to say only what has been verified.

### Removed

* `data/public/GSE40279_Hannum_Blood_Benchmark.csv`. It was an 80-row table named after a GEO series but with probe names such as
  `cg_hannum_016` that do not exist on the array, so it was not data from GEO. `bioage fetch geo_gse40279` downloads the real series.
* Hand-typed methylation coefficients. Clock weights now come only from official files.
* The FastAPI service (`apps/api/`, 25 files) and the Next.js application (`apps/frontend/`, 40 files) with their two Dockerfiles,
  replaced by the Starlette app in `bioage/web/`.
* Eleven modules of the 1.0 evaluation and reporting code that the 2.0 protocol and report replaced: `bioage/evaluation/` (`ablation`,
  `cross_validation`, `external_validation`, `robustness`, `uncertainty`), `bioage/reporting/` (`figures`, `manuscript_report`,
  `pdf_export`, `report_generator`), `bioage/benchmarks/multi_omics_evaluator.py` and `bioage/utils/synthetic_data.py`. The three
  YAML pipeline configurations (replaced by the JSON ones in `configs/`), the five scripts of `scripts/` and the two test modules
  that exercised the removed code (`test_benchmarks.py`, `test_prompt7_research_rigor.py`).
* Sixteen 1.0 documents (architecture, data-format, model-card and methodology notes, and the 1.0 release and audit reports). Four
  documents for the optional layers moved to [docs/legacy/](docs/legacy/) with a notice.
* An unverified contact address in the security policy.

(The first published version of this list said "eight documents" and left out the code, scripts, tests and configurations above.
2.1.0 corrected it against a file-by-file comparison with the 1.0 archive, which gives 109 removed files.)

### Known gaps

No real cohort has been analysed and the live downloads have not been run against the real servers. XGBoost and TreeSHAP paths were
not exercised, the inherited optional layers were not re-validated, and the Docker image and the CI matrix were not run. See
[docs/VALIDATION.md](docs/VALIDATION.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## 1.0.0

The version in the uploaded archive: multi-omics biological-age modelling with a Next.js front end, a FastAPI back end and optional network-biology
layers.
