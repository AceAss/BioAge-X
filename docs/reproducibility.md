# Reproducibility

A result from BioAge-X can be repeated if you keep four things: the **run folder**, the **dataset fingerprint**, the **seed** and the
**environment versions**. Each run records all four on its own.

## Checked

On the development machine (Python 3.13, 2 CPUs), two runs with identical settings produced the same `predictions.csv` byte for byte
and the same `report.json` apart from the `run` block (id, label, time), `timing_seconds` and each model's `fit_seconds_mean`. A third run made from nothing but the `config`
recorded in the first run's `spec.json` matched the first one in the same way. A different seed gives a different partition.
Other library versions or CPU architectures can change results in the last digits, which is why the versions are recorded.

## The run folder

`bioage run` and the web app both write one folder per run under `runs/` (or `BIOAGE_RUNS_DIR`). Nothing outside the folder is needed
to read it.

| File | Written | Holds |
| --- | --- | --- |
| `spec.json` | at creation | what was asked: kind, dataset id, label, creation time (UTC) and the full configuration |
| `status.json` | throughout | state (`queued`, `running`, `completed`, `failed`, `cancelled`), progress, stage, message, error |
| `report.json` | on success | every number in the report (below) |
| `report.html` | on success | the same report as one self-contained page: no scripts, no outside requests |
| `predictions.csv` | on success | out-of-fold predictions for every sample, from the best model |
| `model.joblib` | on success | the final model, fitted on all samples |
| `model.json` | on success | the model's metadata (below), including the SHA-256 of `model.joblib` |
| `explanation.json` | on success | attributions for the final model, labelled with the method that produced them |
| `audit.json` | when the audit blocks | the findings that stopped the run |
| `error.log` | on failure | the traceback, for debugging; it is never sent to the browser |

A failed run keeps its folder and says why. `error_kind` in `status.json` is `audit` (the pre-flight audit found a critical problem),
`rejected` (the request cannot be run, for example two cohorts with different modalities), `exception` (a bug or a resource problem)
or `interrupted` (the process stopped while the run was in progress; the next start marks it so).

The run id is `YYYYMMDD-HHMMSS-` and six hex digits: the time to the second, two hex digits for the fraction of the second (in
256ths) and four random hex digits, so ids sort by creation time. The time in the id is the machine's local time; every `created_at`
and `*_at` field inside the files is UTC.

### What `report.json` contains

| Key | Content |
| --- | --- |
| `schema`, `kind`, `run` | report format version, `validation` or `external`, run id, label and time |
| `protocol` | the configuration plus plain-language statements of splitting, preprocessing, tuning, baseline and the uncertainty caveat |
| `dataset` | name, modality, size, age summary, missingness, feature groups, the number of reference-only features (clock CpGs that only the clocks read), **fingerprint**, **provenance** and units |
| `audit` | the pre-flight findings, each with a severity |
| `models`, `ranking`, `best_model` | per-model metrics with intervals, calibration, residual acceleration, conformal coverage; the order by MAE; the winner |
| `comparisons` | the best model against each other model and the baseline: corrected resampled t-test, paired out-of-fold error difference with an interval, Wilcoxon test |
| `reference_clocks` | PhenoAge scores, and Horvath or Hannum scores when official coefficient files are present; otherwise why they are absent. Each scored formula has `rankable` and, when it is false, `not_ranked_because` (it takes age as an input, it was fitted on this series, or its probe coverage is partial) |
| `permutation`, `stress`, `ablation` | the optional checks, or a statement that they were not run and why |
| `importance` | per-feature importance with its method and selection frequency |
| `environment`, `timing_seconds` | versions of Python, numpy, pandas, scipy, scikit-learn and BioAge-X, the platform and the CPU count; stage timings |

### What `model.json` contains

The model id and label, modality, feature names and units, the dataset id, fingerprint and kind (so a model trained on simulated data
says so wherever it goes), the training ranges and medians of each feature, the calibration line used for residual acceleration, the
interval half-width, a cross-validation summary, the preprocessing description, the environment, and `bundle_sha256`.

## Seeds

One integer, `seed` (default 0), controls the validation. Each stage takes its own stream from it, so adding a bootstrap or a
permutation run does not change the partitions:

| Use | Stream |
| --- | --- |
| Repeat `r` of cross-validation | `seed + r` for the partition and for the model's `random_state` |
| Bootstrap intervals | `seed + 101` |
| Label permutation: the shuffles, then the partition of shuffle `b` | `seed + 7`, then `seed + 500 + b` |
| Ablation bootstraps, item `i` | `seed + i` |

All shuffled age vectors are drawn before any worker process starts, so the number of workers (`permutation_workers`, `--workers`)
does not change which shuffle is used where.

The exact offsets are in `bioage/evaluation/protocol.py`. The simulators have a separate seed, recorded in the dataset's provenance
(`processing`), because the data seed and the validation seed answer different questions.

## Dataset identity

`dataset.fingerprint` is a SHA-256 over the feature names, the sample ids, every value as 64-bit floats, and the ages, in order. Two
datasets with the same fingerprint are the same table. A change to one value, one id, or the order of columns changes it. The
reference-only block of a methylation series (clock CpGs that no model reads) is not part of it: the fingerprint is that of the model
matrix, which is the same with or without the clock tables.

For downloads, `dataset.provenance.files` also lists each raw file with its URL, size, SHA-256 and download time, so a later download
can be compared with what was analysed. For uploads, the provenance records the file name, the number of rows and columns read, the
rows dropped for lacking a numeric age, the non-numeric columns that were ignored, and the modality that was inferred.

## Repeating a result

```bash
# 1. The same data. A simulated dataset regenerates identically; a real one must have the same fingerprint.
bioage fetch synthetic_clinical

# 2. The same settings. Take the "config" object out of the run's spec.json and pass it back in:
python -c "import json,sys; json.dump(json.load(open(sys.argv[1]))['config'], open('config.json','w'), indent=1)" runs/<run-id>/spec.json
bioage run synthetic_clinical --config config.json --label "re-run"

# 3. Compare. The two report.json files should match apart from the run block, timing_seconds and each model's fit_seconds_mean.
bioage show <new-run-id>
```

`configs/` holds three ready-made configurations (`quick`, `standard`, `thorough`); see `configs/README.md`. Flags on the command line
override the file.

## What to publish with a result

* the whole run folder, or at least `report.json`, `spec.json` and `model.json`;
* the dataset's accession number and, if it was not downloaded by this tool, its fingerprint and how it was processed;
* the version printed by `bioage --version` and the `environment` block of the report;
* the statement printed at the top of every report: whether the data were real, simulated or uploaded.

## Limits

* Keep `BIOAGE_DATA_DIR` and `BIOAGE_RUNS_DIR` out of folders that a cloud-storage client synchronises (OneDrive, Dropbox, iCloud).
  A GEO download is over a gigabyte and a run writes many files. This is a precaution; the Windows run described in
  [VALIDATION.md](VALIDATION.md) worked in a synchronised folder, and no slowdown was traced to it.
* Results are deterministic for one set of library versions. Floating-point differences between versions or architectures can move
  numbers in the last digits, and in rare cases change a tie in model ranking.
* `permutation_workers` does not change results: the permutation test gave identical numbers for one and for several workers in the
  tests (with the default `n_jobs`), and the 2.0 stored outputs of the quickstart notebook are reproduced digit for digit. Inside a
  worker each model uses `n_jobs=1`, so the caveat in the next item applies if you also set `n_jobs` above 1 yourself.
* `n_jobs` is part of the configuration for a reason: changing it changes the order of floating-point sums. For the ridge, elastic
  net, random forest and gradient boosting models, predictions from `n_jobs` 1 and 2 differed by up to 4e-14 years in a check, never
  by more. Keep it the same when you want byte-identical files.
* The model bundle is a pickle. Load only bundles you created yourself. The web app and `bioage predict` verify the SHA-256 in
  `model.json` before unpickling and refuse a bundle that has none. That detects accidental damage and a swapped bundle; it cannot
  detect a bundle that was malicious from the start, or an attacker who can rewrite both files.
