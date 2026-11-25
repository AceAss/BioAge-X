# Methods

Everything below is implemented in `bioage/evaluation/protocol.py` unless another file is named. Every report records its configuration,
seeds, software versions and the data fingerprint, so each number can be traced to the settings that produced it.

## 1. The question

Given a table of measurements (blood biomarkers or CpG methylation) for people of known chronological age, BioAge-X fits models that
predict age, estimates how well each would predict age in people it has not seen, and says how far that estimate can be trusted.

"Biological age" here means *the model's predicted age*, and "age acceleration" means predicted age minus what is expected for that
chronological age (section 7). Nothing in this software tests whether either predicts health outcomes. That needs outcome data
(mortality, disease onset) which BioAge-X does not handle.

## 2. Data

One `Dataset` (`bioage/data/schema.py`) holds the feature matrix X (samples by features), the target y (age in years), sample
metadata, the modality (`clinical` or `methylation`), named feature groups and units, and a provenance record (`real`, `synthetic`
or `upload`; source; citation; checksums). `Dataset.fingerprint()` is a SHA-256 over feature names, sample ids, values and ages, so a
report can say exactly which table it was computed on. See [DATA.md](DATA.md).

## 3. Pre-flight audit

Before anything is fitted, `audit_dataset` (`bioage/evaluation/leakage.py`) looks for problems that make results meaningless. A
*critical* finding stops the run; other findings appear in the report.

| Finding | Severity | What triggers it |
| --- | --- | --- |
| `target_leakage` | critical or warning | critical: the target column is among the features, a feature is named like the target (such as `age` or `chronological_age`), or a feature correlates with age at \|r\| >= 0.999. Warning: another feature has "age" in its name |
| `too_few_samples` | critical | fewer than `max(20, 4 x folds)` samples |
| `missing_group_column` | critical | the chosen group column is not in the sample metadata |
| `small_sample` | warning | fewer than 100 samples |
| `duplicate_samples` | warning | identical feature vectors under different sample ids (replicates should share a group) |
| `narrow_age_range` | warning | ages span less than 20 years |
| `top_coded_age` | warning | more than 5% of samples at age 80, 85 or 90 (a top-coded survey age) |
| `empty_features` | warning | features that are entirely missing |
| `unit_check` | warning | clinical values whose range suggests the wrong unit (for example glucose in mg/dL) |
| `wide_data`, `missing_features`, `constant_features`, `synthetic` | info | more features than samples; features over 20% missing; constant features; simulated data |

## 4. Preprocessing, refitted inside every fold

`FoldPreprocessor` (`bioage/preprocessing/pipeline.py`) learns everything it applies from the training fold only, so no statistic of a
held-out sample can influence how that sample is processed. In order:

1. natural-log transform of named right-skewed columns (clinical default: `crp_mg_dL`); non-positive values become missing, never clipped
2. drop features whose training-fold missing fraction exceeds 20%
3. impute the remaining gaps with the training-fold median
4. drop constant features
5. for methylation, keep the 2,000 features with the largest absolute Pearson correlation with age, measured on the training fold
6. z-score with the training-fold mean and standard deviation

One step happens before splitting: when a methylation series is built from GEO, the loader keeps the most variable probes
(`top_variance`, default 20,000). Variance does not use ages, so this prefilter cannot leak the target.

## 5. Models

| Id | Model | Hyperparameters, chosen by inner cross-validation on the training fold only |
| --- | --- | --- |
| `mean` | predicts the training-fold mean age | none; this is the baseline every model must beat |
| `ridge` | ridge regression | penalty over 25 values from 0.01 to 10,000 (`RidgeCV`) |
| `elasticnet` | elastic net | `ElasticNetCV`, 5-fold; mixing ratios 0.2, 0.5, 0.8 and 0.95 and 30 penalty values (the common choice for methylation clocks) |
| `random_forest` | random forest | 300 trees, minimum leaf 3, one third of features per split |
| `hist_gradient_boosting` | histogram gradient boosting (scikit-learn) | 400 iterations, learning rate 0.05, 15 leaves, L2 1.0 |
| `xgboost` | XGBoost | available only if `xgboost` is installed; **never substituted silently** |

`bioage models` lists what is available in the current environment and why anything is not.

## 6. Cross-validation

* **Repeated, age-stratified k-fold** (default 5 folds, 3 repeats). Samples are binned by age quantile so every fold has a similar age
  distribution. With a `group_column`, `StratifiedGroupKFold` keeps every group (a person with repeated visits, a family) wholly in
  train or wholly in test. Two invariants are asserted on every split: each sample is tested exactly once per repeat, and train and
  test folds never overlap.
* Each sample receives one out-of-fold prediction per repeat. Metrics are computed on the pooled predictions of a repeat, then
  averaged over repeats; the report also shows the spread across repeats.
* The baseline predicts the mean age of each training fold.
* Models are ranked by mean absolute error. The best model is chosen on the same predictions it is reported on, which makes its
  figure slightly optimistic; the external validation in section 12 is the remedy.

## 7. Metrics

`error = predicted - chronological`, in years. Reported: MAE (the headline), RMSE, median absolute error, R-squared (can be
negative, meaning worse than the mean), Pearson r, Spearman rho, mean error (bias), **skill** (`1 - MAE / MAE of the baseline`),
the **calibration slope and intercept** (predicted age regressed on chronological age; a slope below 1 is regression to the mean:
the old are under-predicted and the young over-predicted) and `age_bias_r` (correlation of the error with age).

Because raw age acceleration (predicted minus chronological) is mechanically correlated with age whenever the slope is not 1, the
report works with **residual age acceleration**: the residual of predicted age regressed on chronological age. That is the quantity to
compare across people or groups.

## 8. Uncertainty

* **Bootstrap 95% intervals** (default 500 resamples, percentile method) over samples of the pooled out-of-fold predictions. They
  describe sampling variation of the evaluation set only, not variation from retraining, so they are optimistic.
* **Prediction intervals** are cross-conformal absolute-error intervals at level 1 - alpha (default 90%). For every held-out fold, the
  half-width is the finite-sample-corrected quantile of the absolute out-of-fold residuals of the *other* folds, and coverage is
  measured on the held-out fold. The report gives the nominal level, the held-out coverage, the mean width, the width used for new
  predictions, and coverage by age tercile. The intervals have one width for all ages, and the guarantee holds for exchangeable data.

## 9. Comparing models

* `paired_comparison`: per-sample difference in absolute error between two models, with a bootstrap interval and a Wilcoxon
  signed-rank p-value. It ignores variance from retraining.
* `corrected_resampled_ttest` (Nadeau and Bengio, 2003): a t-test on the fold-level MAE differences that inflates the variance by the
  test-to-train ratio, because the training sets of different folds overlap.

Both are reported. Neither is adjusted for multiple comparisons, and a "significant" difference of a fraction of a year is rarely a
scientifically meaningful one.

## 10. Label-permutation null

For the best model, ages are shuffled across samples and the **entire** protocol (screening, tuning, fitting, prediction) is rerun
`permutation_runs` times. The p-value is `(1 + #{null MAE <= observed MAE}) / (B + 1)`, and the smallest possible value, `1 / (B + 1)`,
is printed next to it. A leak-free pipeline on shuffled labels falls back to the baseline (null skill near zero or negative); a
pipeline that still beats the baseline on shuffled ages has a leak.

## 11. Stress tests, ablation, importance

* **Stress** (optional): the trained pipeline is applied to held-out folds after adding Gaussian noise of 0.1, 0.25 and 0.5 training
  standard deviations per feature, and after deleting 5, 10, 25 and 50% of entries completely at random. Training data are untouched.
* **Ablation** (optional): re-fit without each feature (only when there are at most 25 features) and without each named feature
  group (only when there are several), on the first repeat's splits; the report gives the change in MAE with a bootstrap interval.
  When neither is possible the report says the check was skipped and why.
* **Permutation importance** on held-out folds: the increase in MAE when one feature is shuffled (three shuffles per fold).
* **Attributions** (`bioage/explainability/shap_engine.py`), in years of predicted age: exact Shapley values for linear models
  (`linear_exact`), TreeSHAP when the optional `shap` package is installed (`shap_tree`), and otherwise a Monte-Carlo permutation
  estimate (`sampling_shapley`) with a reported standard error. Every explanation carries its method name, and its attributions are
  checked to add up to the prediction minus the base value. They are marginal attributions of the fitted model, not causal effects.

## 12. External validation

`external_validation` fits the chosen model on one cohort with no access to the other, then scores it on the second cohort exactly
once. Features are matched by name and only shared features are used (those dropped are listed); cohorts of different modalities
are refused. It reports MAE, RMSE, R-squared, r, calibration slope and bias with bootstrap intervals, the skill against predicting
the first cohort's mean age, a warning when the second cohort's ages lie outside the training range, and a **covariate-shift
diagnostic**: the cross-validated AUC of a classifier that tries to tell the two cohorts apart (0.5 means indistinguishable) with
the features whose standardised means differ most.

## 13. Reference clocks

* **PhenoAge** (Levine et al., 2018) is built in with its published coefficients and is scored on clinical data that contain its nine
  inputs. It also needs chronological age as an input, so some agreement with age is built in, and it was trained to predict mortality
  risk rather than age.
* **Horvath (2013) and Hannum (2013)** run only when you supply the authors' official coefficient table in `data/reference/`
  (see `data/reference/README.md`). BioAge-X refuses a table with the wrong number of probes, never rescales it, never imputes
  missing probes, and records its SHA-256. Without the file the report says the clock was not scored.
* GrimAge and DunedinPACE are not implemented.

An earlier version of this project shipped short, hand-typed "subsets" of the Horvath and Hannum clocks with invented weights. They
could not be reproduced from the papers and have been removed.

## 14. Final model and new predictions

After validation, the best model is refitted on all samples and stored with the training ranges, medians and the conformal
half-width. For a new person, BioAge-X returns the predicted age, an interval, an attribution for each feature, and a warning for
every value outside the range seen in training. A table of many people can be scored from a CSV file. Only model files written by
the same installation (and checked against a recorded SHA-256) are ever loaded; uploaded model files are refused.

## 15. What is not done

Outcome validation (mortality, disease), longitudinal or test-retest analysis, sex- or ancestry-specific models, correction for
methylation batch or cell-type composition, adjustment for multiple comparisons, and nested selection of the "best" model. These
are listed in [LIMITATIONS.md](LIMITATIONS.md) because they change what a result can be used for.

## References

* Levine ME, et al. An epigenetic biomarker of aging for lifespan and healthspan. *Aging* 2018;10(4):573-591.
* Horvath S. DNA methylation age of human tissues and cell types. *Genome Biol* 2013;14:R115.
* Hannum G, et al. Genome-wide methylation profiles reveal quantitative views of human aging rates. *Mol Cell* 2013;49(2):359-367.
* Nadeau C, Bengio Y. Inference for the generalization error. *Machine Learning* 2003;52:239-281.
* Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *NeurIPS* 2017.
* Barber RF, et al. Predictive inference with the jackknife+. *Annals of Statistics* 2021;49(1):486-507 (the cross-conformal idea).
* Ojala M, Garriga GC. Permutation tests for studying classifier performance. *JMLR* 2010;11:1833-1863.
