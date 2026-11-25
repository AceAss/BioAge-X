# data/

BioAge-X writes here (or to `$BIOAGE_DATA_DIR`) and reads from here. Nothing in this folder is committed except this file
and placeholders; see `docs/DATA.md` for the formats and the provenance rules.

| Folder | What it holds | Who writes it |
| --- | --- | --- |
| `datasets/<id>/` | Datasets in BioAge-X's own format: `X.npz` (features and ages, bit-exact), `meta.csv`, `axes.json`, `dataset.json` (name, modality, provenance, units) | BioAge-X (`fetch`, `import`, the web app) |
| `raw/` | Files downloaded from the original providers, with `manifest.json` recording each file's SHA-256 and size | `bioage fetch` |
| `reference/` | Official coefficient tables for published clocks, placed there by you (see `reference/README.md`) | you |

Other folders (`cache/`, `example/`, `processed/`) belong to the optional layers inherited from BioAge-X 1.0 and are not used by the
validation workbench.

`example/aging_network_edges.csv` is a short list of gene and protein relations typed in by the authors of version 1.0 as a
demonstration for the optional network layer. It was not exported from a database, and its `weight` column is an illustrative
number, not a measurement or a confidence from any source. Do not use it as biological evidence.

## Real, simulated and uploaded data

* **Real cohorts** are downloaded from the original provider over HTTPS (`bioage fetch nhanes_2017_2018`,
  `bioage fetch geo_gse40279`). The download code checks file type and size, records a checksum, and never extracts archives.
  It has been tested against local stand-in servers, **not** against the live CDC or NCBI servers (the development environment
  had no internet access). The first live download is therefore the first real test; if it fails, the error says why.
* **Simulated cohorts** (`synthetic_clinical`, `synthetic_methylation`) are generated locally with a planted ageing signal and are
  stamped *Simulated data* everywhere they appear. They show that the software and the protocol work. They are evidence about
  nothing biological.
* **Uploaded CSV files** are stamped *Uploaded data*: BioAge-X cannot verify where those numbers came from.
