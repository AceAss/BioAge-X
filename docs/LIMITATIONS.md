# Limitations

Read this before using a number from BioAge-X in a paper, a grant, or a decision.

## What the software is

A validation workbench: it fits age predictors to the data you give it, estimates how well they would generalise, and records the
evidence. It is research software, not a medical device, and nothing it prints is clinical advice.

## What a result can and cannot support

1. **Simulated results show that the pipeline works, not that anything is true about ageing.** Every simulated cohort is stamped as such.
   Most numbers quoted in [VALIDATION.md](VALIDATION.md) come from simulations. The separate section on real data reports one run
   of version 2.0 on NHANES and GEO that was made on another machine and has not been reproduced.
2. **Predicting chronological age is not measuring health.** A low error against age says the model can read age from the markers.
   The best age predictor is not necessarily the best health predictor. A run can test whether the age gap is associated with death
   when follow-up is available, but an association in one cohort is not evidence that changing the gap changes anyone's risk, and
   nothing here looks at disease or response to an intervention.
3. **Cross-validation estimates are optimistic about new cohorts.** Folds come from one cohort, so site, batch, protocol and ancestry
   effects are shared between train and test. Use *Test on a second cohort*, and read the covariate-shift AUC next to it.
4. **The reported best model is slightly flattered.** It is chosen on the same out-of-fold predictions that are then reported. The
   nested-selection line of the report estimates the error without that optimism.
5. **Bootstrap intervals are narrow on purpose of construction.** They reflect the evaluation sample only, not retraining. Compare
   models with the corrected resampled t-test, and treat differences of a fraction of a year as ties.
6. **Regression to the mean is expected.** A calibration slope below 1 is normal for age predictors. Raw acceleration then correlates
   with age; use the residual acceleration.
7. **Prediction intervals have one width for all ages**, and their coverage guarantee needs exchangeable data. Check the coverage by
   age tercile in the report.
8. **Top-coded and truncated ages** (NHANES tops out at 80) compress the top of the age range and bias slopes. The audit warns about it.
9. **Attributions describe the fitted model**, not causes of ageing, and correlated features share credit in a way that depends on the
   background sample.
10. **PhenoAge is not a competitor.** It takes chronological age as one of its inputs and was trained on mortality, so its distance
    from age is not an out-of-sample prediction of age. It is shown as a reference formula, outside the ranking. A clock that was
    fitted on the series being scored (Hannum on GSE40279) is in-sample and is not ranked either.
11. **Mortality follow-up is short, partly synthetic and unweighted.** The public NHANES files follow people to 31 December
    2019, a few years at most for these cycles, so deaths are few and many reflect illness already present at the examination.
    NCHS replaced some follow-up times and causes of death with synthetic values. Survey weights are not used, the Cox models
    adjust only for age and sex (not smoking, weight or diagnoses), and p-values are adjusted across the predictors of one
    table only. Repeated rows of one person are allowed for only when they share a group value: with fewer than 30 groups the
    mortality results treat them as independent and say so, and without a group column nothing can know that they belong
    together.
12. **NHANES cycles are not interchangeable.** The standard biochemistry profile was measured with a different instrument at a
    different laboratory in 2017-2018 than in 2015-2016. CDC recommends adjusting for this for some analytes (among them albumin and
    alkaline phosphatase) when cycles are compared or combined, and BioAge-X applies no adjustment. In the real run, albumin was 0.78
    standard deviations higher in 2017-2018 and the two cohorts could be told apart with an AUC of 0.87, so part of an
    external-validation result between these cycles is a measurement difference. A pooled 2015-2018 table carries the cycle in its
    metadata for the same reason.
13. **Interval coverage is not even across ages.** In the real runs the nominal 90% intervals covered 0.90 overall but about 0.84-0.89
    of the youngest third and 0.85-0.86 of the oldest third, against 0.97-0.99 in the middle, because one width is used for every age.

## Not handled

Disease incidence and other outcomes besides death, cause-specific mortality, survey-weighted estimates, longitudinal change and
test-retest reliability, sex- or ancestry-specific models, methylation batch or cell-composition adjustment, and the clocks GrimAge
and DunedinPACE.

## Not verified in this release

* The **live downloads** of NHANES (CDC) and GEO (NCBI) were never run in the development workspace (no internet access); they were
  tested there against local stand-in servers. They were run once, on Windows 11 with Python 3.12, by the project owner; that run
  is reported in [VALIDATION.md](VALIDATION.md) and has not been reproduced elsewhere.
* **Version 3.0 has not been run on real data.** Its new analyses (nested selection, subgroups, the Cox models and the mortality
  linkage) were tested on simulated data and on hand-made files in the NCHS layout; the download of the mortality files from CDC has
  never been run.
* The **real GEO run was made before** the clock probes were read: Horvath and Hannum were not scored on it (7 of 353 and 4 of 71
  probes survived the variance filter). Version 2.1.1 reads them into a block that only the clocks use, but no real series has been
  rebuilt and scored with it yet.
* **Whether the Horvath clock was trained on GSE40279 is not settled.** The 2013 paper trained it on 39 data sets; one of them (its
  "data set 3") is a large whole-blood study of healthy individuals that the paper cites to the group that deposited GSE40279, and
  an independent analysis (Dhingra et al., PLoS ONE 2019;14:e0207834, Table 2) lists GSE40279 among the data sets drawn from those
  used to develop the clock. The paper's text does not
  give the accession number and neither source says outright that GSE40279 was in the training half. Until someone checks the
  paper's table of data sets (Additional file 1 of Genome Biology 2013;14:R115), BioAge-X reports the clock as possibly in-sample on
  GSE40279 and does not rank it there. If the table shows that the series was not used, the flag can be removed.
* The **optional back-ends** XGBoost and SHAP were not installed in the development workspace and their tests skip there. They were
  installed and exercised in the Windows run. Version 2.1 sets the TreeSHAP tolerance from the errors seen in that run (4.5e-7 and
  5.4e-5 years) but has not itself been run against `shap`.
* The **inherited layers** from BioAge-X 1.0 (`bioage/acquisition`, `integrations`, `gnn`, `ai`, `network`, `pathways`) are not part
  of the validated workflow. Their tests skip without their dependencies (httpx, torch).
* **Repository connectors can mostly not download.** The inherited connectors for SRA, ENA, ArrayExpress, BioStudies, GDC, TCGA, PRIDE,
  ProteomeXchange, MetaboLights and NCBI search and preview only; their `download` reports `FAILED`. (Version 1.0 wrote a
  generated table and reported success.) Use `bioage fetch` for NHANES and GEO, or download a file yourself and `bioage import` it.
  The GEO connector's search looks only in a curated list of four series; up to version 2.1.0 it also asked the live NCBI service
  and listed the answers with made-up sample counts and tissue.
* The **CI matrix** (Python 3.10 to 3.13 on Linux, and Python 3.12 on Windows and macOS) is configured but has not been run. The
  suite was run on Python 3.13 on Linux in the development workspace and on Python 3.12 on Windows (273 tests; the two failures
  there were fixed in 2.1 and re-checked only on Linux). macOS and Python 3.10, 3.11 and 3.14 have not been tried.
* The **Docker image** has never been built: neither the development workspace nor the Windows machine had Docker.
* **Version 2.1 itself** was run only in the development workspace, not on the Windows machine.
* The web interface was checked in headless Chromium at desktop and phone widths in light and dark themes, not in Safari or Firefox.
