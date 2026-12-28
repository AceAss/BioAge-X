# Reference clock coefficients

BioAge-X can score published DNA-methylation clocks as references next to its own models, **but it does not ship their
coefficients and it will not invent them.** A clock runs only when you place the authors' official coefficient table here.

| Clock | File name to use | Expected CpGs | Where the table comes from |
| --- | --- | --- | --- |
| Horvath 2013 (pan-tissue) | `horvath2013_coefficients.csv` | 353 (plus intercept) | Supplementary data of Horvath S. *Genome Biol.* 2013;14:R115 |
| Hannum 2013 (blood) | `hannum2013_coefficients.csv` | 71 | Supplementary data of Hannum G, et al. *Mol Cell.* 2013;49:359-367 |

The file needs a probe-id column (for example `CpGmarker`, `probe`, `cpg`) and a coefficient column (`CoefficientTraining`, `coef`,
`weight`, `beta`, ...). The row for the intercept, if present, is labelled `(Intercept)`.

What BioAge-X does with the table:

* **Refuses a table of the wrong size.** A different number of CpGs than the published set means it is not the published clock.
* Refuses unreadable files and duplicated probes, and records the file's SHA-256 in the report.
* Uses it as published: no rescaling, no re-fitting, no imputation of missing probes. If probes are missing from your data, the
  report says the clock could not be scored instead of scoring a different clock.
* Applies the Horvath age transformation exactly as published.
* Takes the intercept from the row labelled `(Intercept)`. **If there is no such row it assumes an intercept of 0** and says so in
  the report. Check the supplement of the paper for the clock you use, and add an `(Intercept)` row if the authors list one,
  because a wrong intercept shifts every score by a constant.

`bioage clocks` prints the state of every reference clock (`ready`, `needs_coefficients`, `invalid_coefficients`, `not applicable`).

PhenoAge needs no file: its published formula (Levine et al. 2018, *Aging* 10:573-591) is built in and is applied to the nine blood
biomarkers as published. Note that PhenoAge takes chronological age as an input, so its agreement with age is partly built in, and
that it was trained to predict mortality risk, not to predict age. For that reason BioAge-X shows it as a reference formula and does
not rank it against the trained models.

**Add the tables before you build a GEO series.** When `bioage fetch geo_gse40279` builds the data set it also reads the CpGs of every
valid table found in this folder and stores them in a separate block that only the clocks use; otherwise a clock can be left with a
handful of its sites and refused for partial coverage (on the real series, 7 of 353 Horvath and 4 of 71 Hannum probes survived in
version 2.0). No model is trained on that block, because a clock chose its CpGs using age labels, and the model matrix is the same
with or without the tables. If you add a table afterwards, run `bioage fetch geo_gse40279` again: the downloaded file is reused and
only the parsing is repeated. A clock that was fitted on the series you score it on (Hannum on GSE40279) is flagged in-sample and is
not ranked; the Horvath clock is not ranked on that series either, because it may have been fitted on it (the 2013 paper does not
settle this). GrimAge and DunedinPACE are not implemented.
