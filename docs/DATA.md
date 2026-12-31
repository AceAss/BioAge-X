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
| `nhanes_2017_2018` | CDC NHANES blood chemistry: the nine PhenoAge inputs, ages 20 to 79 (the top-coded 80-and-over group is excluded) | 4,540 x 9 in the Windows run (see below) |
| `nhanes_2015_2016` | the same variables for the previous cycle | 4,787 x 9 in the same run |
| `nhanes_2015_2018` | both cycles pooled; see the note on the laboratory change below | cycle-dependent |
| `geo_gse40279` | whole-blood 450k methylation (Hannum et al. 2013): the most variable probes, plus the CpGs of any official clock table in `data/reference/` | 656 x 20,000 (the 20,000 highest-variance of 473,034 probes) in the Windows run |
| `synthetic_clinical` | 800 simulated people, nine biomarkers driven by age and a latent deviation, with simulated follow-up | 800 x 9 |
| `synthetic_methylation` | 400 simulated people, 1,200 probes (`cgSIM...` ids, which cannot collide with real Illumina ids) with planted age-associated probes | 400 x 1,200 |

**Status of the real-cohort downloads.** The download code (`bioage/data/fetch.py`, `nhanes.py`, `geo.py`) accepts HTTPS only,
writes to a temporary file and renames it only after the file validates (SAS transport files are parsed, GEO series matrices are
checked), records every file's SHA-256 and size in `manifest.json`, reuses a file whose checksum still matches, reports a refresh that
returns different bytes instead of accepting it, and never extracts an archive. In development it was tested against local stand-in
servers only. The project owner has since run it once against the live servers (Windows 11, Python 3.12): the NHANES 2015-2016 and
2017-2018 files and GEO series GSE40279 (a 1.18 GB download) were fetched, validated and parsed without error, and models were
validated on them ([VALIDATION.md](VALIDATION.md)). That run has not been reproduced elsewhere, so a failure on your machine is still
possible; failures name the file and the reason. If a provider has moved a file, set `BIOAGE_NHANES_BASE_URL` or
`BIOAGE_GEO_BASE_URL` to a mirror.

**Re-parsing a GEO series.** `bioage fetch geo_gse40279` reuses the downloaded file when its checksum still matches (`--refresh`
downloads it again), so running it again costs only the parse (the real series took about 50 minutes to download and parse in the
Windows run). Do this after you add a coefficient table to `data/reference/`: the build then also reads every CpG of that table and
stores those that the variance filter dropped in a separate block (`reference_X`, saved as `reference_X.npz` next to the data set).
Only the clocks read that block. A model is trained on the highest-variance probes alone, because a clock chose its CpGs using age
labels, in the case of Hannum from the very samples of GSE40279, and offering them to a model would leak information about those
labels into its candidate features. The model matrix, and so its fingerprint, is the same with or without the tables. The data set's
notes say how many clock CpGs were found or that no table was present.

**Mortality follow-up for NHANES.** After fetching a cycle, `bioage outcomes nhanes_2017_2018` downloads the NCHS public-use
Linked Mortality File for it (from `ftp.cdc.gov`, follow-up to 31 December 2019) and stores time and vital status beside the data
set; the web app has the same as a button on the Datasets page. A file downloaded by hand can be placed in
`data/raw/mortality/` under its original name. `BIOAGE_MORTALITY_BASE_URL` points to a mirror. See
[METHODS.md](METHODS.md), section 14.

**NHANES and the 2017-2018 laboratory change.** CDC documents that the standard biochemistry profile was measured with a different
instrument at a different laboratory in 2017-2018 than in 2015-2016, and recommends adjusting for it for some analytes (among them
albumin and alkaline phosphatase) when cycles are compared or combined ([CDC documentation for 2017-2018](https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/BIOPRO_J.htm)).
BioAge-X applies no adjustment, so `nhanes_2015_2018` carries the cycle label in its metadata and every NHANES data set says so in
its notes. If you pool the cycles, include `cycle` as a group or stratum in your own analysis, or apply CDC's published adjustment
before importing the table with `bioage import`.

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
| Layout | one row per sample; the first row is the header; separated by commas, semicolons or tabs; decimal commas are read in semicolon and tab files; UTF-8 preferred (UTF-16 and Windows-1252 are recognised and said so) |
| Age column | required; years, 0 to 120; rows without an age are dropped and counted |
| Sample id column | optional; must be unique. Without it, a column named `id`, `sample_id`, `SEQN`, `subject_id` or `participant_id` is used if it is unique, else ids are generated. Identifier and row-number columns are never features |
| Sex column | optional; stored as metadata (`m`/`f`, `male`/`female`) and never used as a feature |
| Group column | optional; samples that share a value (a person with repeated visits, a family) are never split between train and test |
| Features | every other numeric column. At least two. Mostly non-numeric columns are ignored and listed; single non-numeric cells (such as `<0.1`) are treated as missing and counted |
| Follow-up | optional: a time column (months or years from sampling) and a death column (1/0, yes/no or dead/alive), to test age gaps against death |
| Size limits | 100 MB, 200,000 rows, 50,000 columns, at least 20 samples |
| Data type | `clinical` or `methylation`; if you do not say, it is inferred from the shape and value range, and the report says it was inferred |

Every problem is reported with what to change in the file. The upload is stamped *Uploaded data*, and is audited before it can be used
(see [METHODS.md](METHODS.md), section 3): a feature that equals the age, a group column that does not exist, or too few samples
stops the run with the reason shown.

## On disk

`$BIOAGE_DATA_DIR` (default `./data`):

* `datasets/<id>/`: `X.npz` (features and ages, stored in binary so a reload is bit-for-bit identical), `meta.csv`, `axes.json`,
  `outcomes.csv` when there is follow-up, and `dataset.json` (name, modality, provenance, feature groups and units, summary)
* `raw/`: provider downloads and `manifest.json`
* `reference/`: coefficient tables you place there (see `data/reference/README.md`)

Deleting a dataset in the web app removes its folder. Runs keep their own copy of what they need (the report records the fingerprint
and source), so deleting a dataset does not alter an existing report.
