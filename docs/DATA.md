# Data

BioAge-X separates three kinds of data and says which one you are looking at on every screen, report and prediction.

| Kind | Stamp | How it gets here | What it can show |
| --- | --- | --- | --- |
| **Real cohort** | none (source and citation recorded) | `bioage fetch nhanes_2017_2018` and friends, from the original provider over HTTPS | evidence about real people, subject to the limits in [LIMITATIONS.md](LIMITATIONS.md) |
| **Uploaded** | *Uploaded data* | your own CSV through the web app or `bioage import` | whatever your data support; BioAge-X cannot verify where the numbers came from |
| **Simulated** | *Simulated data* | `synthetic_clinical`, `synthetic_methylation`, generated locally | that the software and the protocol work, because the planted truth is known. Nothing biological |

## Catalogue

| Id | Contents | Samples x features |
| --- | --- | --- |
| `nhanes_2017_2018` | CDC NHANES blood chemistry: the nine PhenoAge inputs, ages 20 to 79 (the top-coded 80-and-over group is excluded) | cycle-dependent |
| `nhanes_2015_2016` | the same variables for the previous cycle | cycle-dependent |
| `nhanes_2015_2018` | both cycles pooled | cycle-dependent |
| `geo_gse40279` | whole-blood 450k methylation (Hannum et al. 2013), most variable probes kept | 656 donors in the paper (not confirmed by a download here) x up to 20,000 |
| `synthetic_clinical` | 800 simulated people, nine biomarkers driven by age and a latent deviation | 800 x 9 |
| `synthetic_methylation` | 400 simulated people, 1,200 probes (`cgSIM...` ids, which cannot collide with real Illumina ids) with planted age-associated probes | 400 x 1,200 |

**Status of the real-cohort downloads.** The download code (`bioage/data/fetch.py`, `nhanes.py`, `geo.py`) accepts HTTPS only,
writes to a temporary file and renames it only after the file validates (SAS transport files are parsed, GEO series matrices are
checked), records every file's SHA-256 and size in `manifest.json`, reuses a file whose checksum still matches, reports a refresh that
returns different bytes instead of accepting it, and never extracts an archive. It was tested against local stand-in servers.
**It has not been run against the live CDC or NCBI servers**, because the development environment had no internet access. Your first
download is therefore the first real test; failures name the file and the reason. If a provider has moved a file, set
`BIOAGE_NHANES_BASE_URL` or `BIOAGE_GEO_BASE_URL` to a mirror.

## The feature matrix

* One row per sample, one column per feature, all numeric. Missing values are allowed (they are handled inside each fold).
* Clinical features use fixed names and units so that published formulas can be applied: `albumin_g_L`, `creatinine_umol_L`,
  `glucose_mmol_L`, `crp_mg_dL`, `lymphocyte_pct`, `mcv_fL`, `rdw_pct`, `alp_U_L`, `wbc_10e3_uL`. `unit_check` warns when a column
  looks as if it is in the wrong unit.
* Methylation features are beta values (0 to 1) named by probe id.
* The target is age in years. Ages must lie between 0 and 120.

## Uploading your own CSV

Web app: **Datasets, Upload**. Command line: `bioage import FILE.csv --name "My cohort" --age-column age`.

| Requirement | Detail |
| --- | --- |
| Layout | one row per sample; the first row is the header; comma, semicolon or tab separated; UTF-8 |
| Age column | required; years, 0 to 120; rows without an age are dropped and counted |
| Sample id column | optional; must be unique. Without it, ids are generated |
| Sex column | optional; stored as metadata (`m`/`f`, `male`/`female`) and never used as a feature |
| Group column | optional; samples that share a value (a person with repeated visits, a family) are never split between train and test |
| Features | every other numeric column. At least two. Non-numeric columns are ignored and listed |
| Size limits | 100 MB, 200,000 rows, 50,000 columns, at least 20 samples |
| Data type | `clinical` or `methylation`; if you do not say, it is inferred from the shape and value range, and the report says it was inferred |

Every problem is reported with what to change in the file. The upload is stamped *Uploaded data*, and is audited before it can be used
(see [METHODS.md](METHODS.md), section 3): a feature that equals the age, a group column that does not exist, or too few samples
stops the run with the reason shown.

## On disk

`$BIOAGE_DATA_DIR` (default `./data`):

* `datasets/<id>/`: `X.npz` (features and ages, stored in binary so a reload is bit-for-bit identical), `meta.csv`, `axes.json`,
  and `dataset.json` (name, modality, provenance, feature groups and units, summary)
* `raw/`: provider downloads and `manifest.json`
* `reference/`: coefficient tables you place there (see `data/reference/README.md`)

Deleting a dataset in the web app removes its folder. Runs keep their own copy of what they need (the report records the fingerprint
and source), so deleting a dataset does not alter an existing report.
