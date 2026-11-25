# Limitations

Read this before using a number from BioAge-X in a paper, a grant, or a decision.

## What the software is

A validation workbench: it fits age predictors to the data you give it, estimates how well they would generalise, and records the
evidence. It is research software, not a medical device, and nothing it prints is clinical advice.

## What a result can and cannot support

1. **Simulated results show that the pipeline works, not that anything is true about ageing.** Every simulated cohort is stamped as such.
   The numbers quoted in [VALIDATION.md](VALIDATION.md) come from simulations.
2. **Predicting chronological age is not measuring health.** A low error against age says the model can read age from the markers.
   Whether the residual (age acceleration) predicts mortality, disease or response to an intervention needs outcome data that
   BioAge-X does not analyse. The best age predictor is not necessarily the best health predictor.
3. **Cross-validation estimates are optimistic about new cohorts.** Folds come from one cohort, so site, batch, protocol and ancestry
   effects are shared between train and test. Use *Test on a second cohort*, and read the covariate-shift AUC next to it.
4. **The reported best model is slightly flattered.** It is chosen on the same out-of-fold predictions that are then reported.
5. **Bootstrap intervals are narrow on purpose of construction.** They reflect the evaluation sample only, not retraining. Compare
   models with the corrected resampled t-test, and treat differences of a fraction of a year as ties.
6. **Regression to the mean is expected.** A calibration slope below 1 is normal for age predictors. Raw acceleration then correlates
   with age; use the residual acceleration.
7. **Prediction intervals have one width for all ages**, and their coverage guarantee needs exchangeable data. Check the coverage by
   age tercile in the report.
8. **Top-coded and truncated ages** (NHANES tops out at 80) compress the top of the age range and bias slopes. The audit warns about it.
9. **Attributions describe the fitted model**, not causes of ageing, and correlated features share credit in a way that depends on the
   background sample.

## Not handled

Outcome validation (survival, incidence), longitudinal change and test-retest reliability, sex- or ancestry-specific models,
methylation batch or cell-composition adjustment, correction for multiple comparisons, nested selection of the best model, and the
clocks GrimAge and DunedinPACE.

## Not verified in this release

* The **live downloads** of NHANES (CDC) and GEO (NCBI) have not been run (no internet access during development). They were tested
  against local stand-in servers only.
* The **optional back-ends** XGBoost and SHAP have not been run (not installed in the environment): their code paths exist, and the
  tests for them skip when the package is missing.
* The **inherited layers** from BioAge-X 1.0 (`bioage/acquisition`, `integrations`, `gnn`, `ai`, `network`, `pathways`) are not part
  of the validated workflow. Their tests skip without their dependencies (httpx, torch).
* **Repository connectors can mostly not download.** The inherited connectors for SRA, ENA, ArrayExpress, BioStudies, GDC, TCGA, PRIDE,
  ProteomeXchange, MetaboLights and NCBI search and preview only; their `download` reports `FAILED`. (Version 1.0 wrote a
  generated table and reported success.) Use `bioage fetch` for NHANES and GEO, or download a file yourself and `bioage import` it.
* The **Python 3.10 to 3.12** CI matrix is configured but has not been run from here; the suite was run on Python 3.13.
* The **Docker image** has not been built here.
* The web interface was checked in headless Chromium at desktop and phone widths in light and dark themes, not in Safari or Firefox.
