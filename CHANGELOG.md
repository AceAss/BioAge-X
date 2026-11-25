# Changelog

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
* Eight documents that described the removed stack. Four documents for the optional layers moved to [docs/legacy/](docs/legacy/) with
  a notice.
* An unverified contact address in the security policy.

### Known gaps

No real cohort has been analysed and the live downloads have not been run against the real servers. XGBoost and TreeSHAP paths were
not exercised, the inherited optional layers were not re-validated, and the Docker image and the CI matrix were not run. See
[docs/VALIDATION.md](docs/VALIDATION.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## 1.0.0

The version in the uploaded archive: multi-omics biological-age modelling with a Next.js front end, a FastAPI back end and optional network-biology
layers.
