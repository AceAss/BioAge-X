# BioAge-X

A workbench for validating biological-age models. You give it a cohort with ages, it fits several models under a protocol designed
to catch the usual mistakes, and it tells you how far the results can be trusted: against a baseline that always guesses the
average age, against a published formula, against shuffled ages, against a second cohort, and, where follow-up exists, against
who died.

It works with cohort data you download or upload, and it includes a simulator so that every feature can be tried without any data.

> **Status.** The demonstration tables below come from **simulated** data. The download code has been run against the live CDC
> and NCBI servers once, by the project owner on a Windows machine, and models were validated on real NHANES and GEO data; that
> run is reported in [docs/VALIDATION.md](docs/VALIDATION.md) with what it does and does not show, and nobody has reproduced it
> since. The analyses added in 3.0 have only been run on simulated data and local stand-ins. The tool is a research instrument, not
> a diagnostic: an estimate of biological age is a statistical quantity about a model, not a medical finding.

## Quick start

Python 3.10 or newer.

```bash
pip install -e ".[web]"      # numpy, pandas, scipy, scikit-learn, plus the small web server
bioage demo                  # validates two simulated cohorts end to end and writes HTML reports under runs/
bioage serve                 # the web app, at http://127.0.0.1:8000
```

The demo takes two to three minutes on a 2-CPU Linux machine and took about six on one Windows laptop. Open the web app to see the
same runs, or run `bioage show <run id>` for the results as Markdown.

## What it does

* **Validates honestly.** Age-balanced repeated cross-validation with every preprocessing step (log transforms, missing-value
  handling, feature screening, scaling) fitted inside each training fold, tuning inside the training fold, and a baseline model
  that predicts the training mean. Whole groups (for example, one person's repeated samples) are never split between train and test.
* **Compares.** Ridge, elastic net, random forest and gradient boosting (XGBoost if installed) against the baseline. For blood
  chemistry it also scores PhenoAge, which is built in with its published constants, as a reference formula: PhenoAge takes age as
  an input, so it is not ranked against models that never see age.
* **Checks the checks.** A label-permutation test (does the pipeline find structure in shuffled ages?), noise and missing-data
  stress tests, feature ablation, and a pre-flight audit that stops a run on data that cannot give a valid answer (an age column
  hidden among the features, duplicated rows, too few samples).
* **Asks whether the age gap matters.** With follow-up (NHANES linked mortality, your own columns, or the simulator), Cox models test
  whether people with a higher age gap die sooner at the same age and sex, with hazard ratios, concordance and a proportional-hazards
  check.
* **Measures its own optimism.** Nested selection repeats the choice of model inside every training fold; comparisons with the best
  model are Holm-adjusted; errors and interval coverage are broken down by sex, ethnicity, batch and other recorded groups.
* **Transfers.** Fit on one cohort and test on another, with covariate-shift diagnostics, warnings when the cohorts differ enough to
  explain a large error, and a refusal to compare different measurement types.
* **Quantifies uncertainty.** Bootstrap intervals for every metric, cross-conformal prediction intervals checked against held-out
  coverage, a calibration slope, and age-adjusted acceleration that does not simply grow with age.
* **Applies the model.** Estimate one person or a whole CSV (ids carried through), with a prediction interval, warnings for values
  that look like the wrong unit, cannot be right, or lie outside anything seen in training, and a per-prediction explanation labelled
  with how it was computed.
* **Reads real files.** Commas, semicolons or tabs, decimal commas, UTF-8, UTF-16 or Windows code pages; every guess that changes
  how values are read is reported.
* **Reports.** A self-contained HTML report (no scripts, no outside requests), a Markdown version, JSON, and a predictions CSV.

What is deliberately not here: made-up clock coefficients. Horvath and Hannum clocks need their official coefficient tables, which
you place in `data/reference/`; without them those clocks are reported as unavailable rather than approximated. GrimAge and
DunedinPACE are not supported. See [data/reference/README.md](data/reference/README.md).

## Commands

```text
bioage datasets                         what can be fetched and what is already local
bioage fetch <source>                   download a real cohort, or generate a simulated one
bioage import <file.csv> --name NAME    add your own cohort (one row per sample, an age column, numeric measurements;
                                        optionally --followup-column and --event-column)
bioage outcomes <dataset>               link NCHS mortality follow-up to a downloaded NHANES dataset
bioage run <dataset> [--config FILE]    validate models; flags such as --models --repeats --permutations --workers --group-column
                                        --stress --ablation --outcome mortality --no-nested
bioage external <train> <test>          fit on one dataset and test on another
bioage runs | show <run>                list runs; print one as Markdown
bioage predict <run> <file.csv>         apply a run's final model to new samples
bioage models | clocks                  the model zoo; the status of each reference clock
bioage doctor                           check the environment and optional packages
bioage demo | serve                     the simulated demo; the web app
```

Ready-made configurations are in [configs/](configs/README.md) (`quick`, `standard`, `thorough`).

## Real data

| Source | What | Command |
| --- | --- | --- |
| NHANES 2015-2018 (CDC) | nine blood biomarkers and age, adults 20 to 79, 2015-2016, 2017-2018 or both pooled | `bioage fetch nhanes_2017_2018` |
| NCHS linked mortality (CDC) | death and follow-up time to 31 December 2019 for those NHANES participants | `bioage outcomes nhanes_2017_2018` |
| GEO GSE40279 | whole-blood 450k methylation (Hannum et al. 2013) | `bioage fetch geo_gse40279` |
| Your own CSV | any numeric measurements with an age column | `bioage import cohort.csv --name mine` |

Downloads need network access, are limited to an allow-list of hosts, and record the URL, size and SHA-256 of every file. Details,
formats and the exclusion rules are in [docs/DATA.md](docs/DATA.md). Two things to know:

* NHANES measured the standard biochemistry profile with a different instrument at a different laboratory in 2017-2018 than in
  2015-2016, and CDC recommends adjusting for it for some analytes. BioAge-X applies no adjustment, says so in the data set's notes,
  and warns when an external validation crosses the change.
* To score the Horvath and Hannum clocks on a GEO series, place the official coefficient tables in `data/reference/` **before**
  `bioage fetch geo_gse40279`, so that their probes are read; if you add them later, run the command again (the downloaded file is
  reused). Those CpGs are stored in a separate block that only the clocks read: no model is ever trained on them, and the model
  matrix is the same with or without the tables. Keep `BIOAGE_DATA_DIR` and `BIOAGE_RUNS_DIR` out of folders that a cloud-storage
  client synchronises.

## What the simulated demo shows

These are **simulated** cohorts, and the numbers show that the pipeline behaves correctly when the truth is known. They say
nothing about any human population. Full tables, including intervals, are in [docs/VALIDATION.md](docs/VALIDATION.md).

| | Clinical (800 x 9) | Methylation (400 x 1,200) |
| --- | --- | --- |
| Baseline MAE (guess the average age) | 14.6 years | 16.4 years |
| Best model | ridge, MAE 11.4 | elastic net, MAE 2.6 |
| Shuffled ages | falls back to the baseline | falls back to the baseline |
| 90% interval, held-out coverage | 0.90 | 0.90 |

**Real data, kept apart.** One run on real data, made by the project owner and not reproduced elsewhere: on 4,540 NHANES 2017-2018
adults the best model (histogram gradient boosting) had a cross-validated MAE of 11.3 years against 14.2 for guessing the mean age,
and with shuffled ages the protocol fell back to the baseline; on 656 GEO GSE40279 samples the elastic net had an MAE of 5.0
against 11.9. The folds split samples that share arrays and plates, so the methylation figures are probably optimistic for new
data, and the clinical model's predictions are strongly compressed towards the middle of the age range (calibration slope 0.29).
Tables, intervals and caveats are in [docs/VALIDATION.md](docs/VALIDATION.md).

## How far to trust it

* Verified: 410 automated tests pass and 6 skip on the development machine (Linux, Python 3.13; the skips need `httpx` or `torch`),
  including positive controls for leakage, an independent re-implementation of PhenoAge, planted-truth recovery, the Cox model
  against a published analysis and a brute-force likelihood, and byte-identical re-runs with the same seed whatever the number of
  worker processes. Run against the previous source, the new tests fail, as they should (2.1 against 2.0: 38; 2.1.1 against 2.1.0:
  10; 3.0 against 2.1.1: 28 fail, 4 error and four new files cannot be imported).
  The web interface was exercised in headless Chromium at desktop and phone widths in light and dark themes. Version 2.0 was also
  run on Windows 11 with Python 3.12 and every optional package, against the live servers (270 tests passed there and 2 failed;
  2.1 fixes both).
* Not verified: versions 2.1.1 and 3.0 on real data or on Windows, the download of the mortality files, any comparison of the Cox
  model with R or lifelines, and any reproduction of the real-data run; macOS, Python 3.10, 3.11 and
  3.14; browsers other than Chromium; the Docker image (never built); the CI matrix and `ruff` (written, not run in the
  development workspace); PhenoAge's constants against the authors' own code.
* Inherited layers (repository connectors, knowledge-base clients, network biology, graph neural networks) come from version 1.0.
  They are kept, with their dependencies in the `integrations` and `gnn` extras, but they are not part of the validated workflow and
  their live-network and GPU paths are not exercised here. Since 2.1 they write under `BIOAGE_DATA_DIR`. Most repository connectors can search and preview but **cannot
  download**; they say so instead of returning a stand-in table (version 1.0 returned generated tables).

Read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before using a result for anything but learning the tool.

## Layout

```text
bioage/
  data/          dataset container, NHANES, GEO and mortality parsers, downloader, store, CSV reading, upload, simulators
  preprocessing/ in-fold preprocessing
  models/        model zoo, final-model bundle
  evaluation/    protocol, metrics, intervals, statistics, audit, subgroups, survival, outcomes, external validation
  benchmarks/    PhenoAge and the coefficient-file reference clocks
  explainability/ attributions with labelled methods
  reporting/     standalone HTML and Markdown report, SVG charts, design tokens
  web/           Starlette API and the static interface (no build step)
  runs.py        run store and background execution
  cli.py         the bioage command
  acquisition/ ai/ gnn/ ingestion/ integrations/ network/ pathways/ utils/   inherited from 1.0 (see below)
configs/  docs/  notebooks/  scripts/  tests/  data/
```

## Development

```bash
pip install -e ".[web,dev]"
python -m pytest tests -q
ruff check .                    # the rules are in pyproject.toml; CI runs the same command
python scripts/ui_smoke.py      # optional; needs playwright and a Chromium install
```

`notebooks/01_quickstart_bioage_x.ipynb` walks through a validation on simulated data and shows how to read the result; a test runs
it, so it cannot go stale unnoticed.

See [CONTRIBUTING.md](CONTRIBUTING.md). The documentation index is [docs/README.md](docs/README.md): methods, data, validation,
reproducibility, API, design and limitations.

## Optional extras

| Extra | Adds |
| --- | --- |
| `boost` | XGBoost model. Never substituted silently when missing |
| `explain` | TreeSHAP attributions. Otherwise sampling-based Shapley values are used and labelled as such |
| `integrations`, `gnn` | version 1.0 layers, not validated since |

## Citing, licence, security

Citation details are in [CITATION.cff](CITATION.cff). The code is released under the Apache License 2.0 ([LICENSE](LICENSE)).
Report security problems as described in [SECURITY.md](SECURITY.md).

## Changes

See [CHANGELOG.md](CHANGELOG.md).
