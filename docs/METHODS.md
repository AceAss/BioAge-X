# Methods

Everything below is implemented in `bioage/evaluation/protocol.py` unless another file is named. Every report records its configuration,
seeds, software versions and the data fingerprint, so each number can be traced to the settings that produced it.

## 1. The question

Given a table of measurements (blood biomarkers or CpG methylation) for people of known chronological age, BioAge-X fits models that
predict age, estimates how well each would predict age in people it has not seen, and says how far that estimate can be trusted.

"Biological age" here means *the model's predicted age*, and "age acceleration" means predicted age minus what is expected for that
chronological age (section 7). A model can predict age well and still say nothing about health. Where follow-up is available,
section 14 tests whether the age gap is associated with death; disease onset and other outcomes are not handled.

## 2. Data

One `Dataset` (`bioage/data/schema.py`) holds the feature matrix X (samples by features), the target y (age in years), sample
metadata, the modality (`clinical` or `methylation`), named feature groups and units, optional follow-up (months from sampling and a
death indicator, section 14), and a provenance record (`real`, `synthetic` or `upload`; source; citation; checksums). `Dataset.fingerprint()` is a SHA-256 over feature names, sample ids, values and ages, so a
report can say exactly which table it was computed on. See [DATA.md](DATA.md).

## 3. Pre-flight audit

Before anything is fitted, `audit_dataset` (`bioage/evaluation/leakage.py`) looks for problems that make results meaningless. A
*critical* finding stops the run; other findings appear in the report.

| Finding | Severity | What triggers it |
| --- | --- | --- |
| `target_leakage` | critical or warning | critical: the target column is among the features, a feature is named like the target (such as `age` or `chronological_age`), or a feature correlates with age at \|r\| >= 0.999. Warning: another feature has "age" in its name |
| `too_few_samples` | critical | fewer than `max(20, 4 x folds)` samples |
| `missing_group_column` | critical | the chosen group column is not in the sample metadata |
| `too_few_groups` | critical | the chosen group column has fewer different values than there are folds |
| `unused_group_column` | warning | rows share a value of the `group` column, but the folds are not told to keep them together |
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
* **Grouped rows** are not independent evidence. When rows share a group value, the bootstrap intervals draw whole groups, the
  Wilcoxon test compares one mean difference per group, the permutation null moves whole groups' ages, and the mortality analysis
  allows for the grouping (sections 8 to 14). A missing group value is its own group.
* Each sample receives one out-of-fold prediction per repeat. Metrics are computed on the pooled predictions of a repeat, then
  averaged over repeats; the report also shows the spread across repeats.
* The baseline predicts the mean age of each training fold.
* Models are ranked by mean absolute error. The best model is chosen on the same predictions it is reported on, which makes its
  figure slightly optimistic. Nested selection (below) measures how much; a second cohort (section 12) is the stronger check.

### Nested selection

With two or more models besides the baseline, and `nested_selection` on (the default), the choice of the best model is repeated
inside every outer training fold: an inner cross-validation (`inner_splits` folds, default 3, groups kept whole) scores each
candidate on that training fold alone, and the winner's prediction of the untouched outer fold is taken. The pooled predictions
estimate the error of the whole procedure *pick the best model, then use it* (Varma and Simon, 2006). The outer predictions are
reused rather than refitted, so the extra cost is `inner_splits` fits per candidate and fold. The report gives this error with its
bootstrap interval, how often each model won, and the difference from the best model's error. Permutation, stress and ablation
runs still use the best model. Nested selection is skipped, with a note, when some training fold holds fewer than two groups.

## 7. Metrics

`error = predicted - chronological`, in years. Reported: MAE (the headline), RMSE, median absolute error, R-squared (can be
negative, meaning worse than the mean), Pearson r, Spearman rho, mean error (bias), **skill** (`1 - MAE / MAE of the baseline`),
the **calibration slope and intercept** (predicted age regressed on chronological age; a slope below 1 is regression to the mean:
the old are under-predicted and the young over-predicted) and `age_bias_r` (correlation of the error with age).

Because raw age acceleration (predicted minus chronological) is mechanically correlated with age whenever the slope is not 1, the
report works with **residual age acceleration**: the residual of predicted age regressed on chronological age. That is the quantity to
compare across people or groups.

## 8. Uncertainty

* **Bootstrap 95% intervals** (default 500 resamples, percentile method) over samples of the pooled out-of-fold predictions, or
  over whole groups when rows share one. They describe sampling variation of the evaluation set only, not variation from retraining, so they are optimistic.
* **Prediction intervals** are cross-conformal absolute-error intervals at level 1 - alpha (default 90%). For every held-out fold, the
  half-width is the finite-sample-corrected quantile of the absolute out-of-fold residuals of the *other* folds, and coverage is
  measured on the held-out fold. The report gives the nominal level, the held-out coverage, the mean width, the width used for new
  predictions, and coverage by age tercile. The intervals have one width for all ages, and the guarantee holds for exchangeable data.

## 9. Comparing models

* `paired_comparison`: per-sample difference in absolute error between two models, with a bootstrap interval and a Wilcoxon
  signed-rank p-value. It ignores variance from retraining. With grouped rows the interval draws whole groups and the test takes
  one mean difference per group.
* `corrected_resampled_ttest` (Nadeau and Bengio, 2003): a t-test on the fold-level MAE differences that inflates the variance by the
  test-to-train ratio, because the training sets of different folds overlap.

Both are reported, each with a Holm (1979) adjustment over its family of comparisons (the best model against every other one),
which controls the chance of one or more false positives without assuming independence. A "significant" difference of a fraction of
a year is still rarely a scientifically meaningful one.

## 10. Label-permutation null

For the best model, ages are shuffled across samples and the **entire** protocol (screening, tuning, fitting, prediction) is rerun
`permutation_runs` times. The p-value is `(1 + #{null MAE <= observed MAE}) / (B + 1)`, and the smallest possible value, `1 / (B + 1)`,
is printed next to it. A leak-free pipeline on shuffled labels falls back to the baseline (null skill near zero or negative); a
pipeline that still beats the baseline on shuffled ages has a leak. With grouped rows each group's mean age moves to another
group and every row keeps its offset from that mean, so the shuffled data are grouped as the real data are.

The shuffles are independent, so they run in parallel (`permutation_workers`, or `bioage run --workers N`; the default is up to 8
processes). The result does not depend on the number of workers: every shuffled label vector is drawn up front from one generator
(`seed + 7`), shuffle `b` always uses the splits seeded `seed + 500 + b`, and the results are collected in order, so one worker and
eight workers give the same numbers. Inside a worker each model is fitted with `n_jobs=1`, so the processes do not compete for
the same CPUs. The permutation test is the slowest step by construction: it refits the best model `folds x permutation_runs` times
(1,000 fits for 200 shuffles and 5 folds) where the cross-validation itself needs `folds x repeats` fits per model. Version 2.0 ran the shuffles one
after another, and the real GEO validation (656 samples, 20,000 probes, 200 shuffles) took 3.9 hours on 16 CPUs.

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
  checked to add up to the prediction minus the base value, within a tolerance that depends on the method: 1e-8 years where the
  arithmetic is exact or in double precision (`linear_exact`, `sampling_shapley`) and 1e-3 years for `shap_tree`, because the
  `shap` package accumulates tree attributions in single precision (observed efficiency errors were 4.5e-7 years for scikit-learn
  trees and 5.4e-5 years for XGBoost). The tolerance used is written into the explanation. They are marginal attributions of the
  fitted model, not causal effects.
* **Subgroups** (`bioage/evaluation/subgroups.py`): for the best model, MAE, bias, mean age-adjusted gap, skill against the baseline
  and interval coverage within the groups the data record (sex, race and ethnicity as NHANES codes it, survey cycle, batch, plate,
  centre or site, cohort, smoking status, or a `group` column with at most 30 values). Groups of fewer than 30 are listed with
  their size only. These are descriptions, not tests.

## 12. External validation

`external_validation` fits the chosen model on one cohort with no access to the other, then scores it on the second cohort exactly
once. Features are matched by name and only shared features are used (those dropped are listed); cohorts of different modalities
are refused. It reports MAE, RMSE, R-squared, r, calibration slope and bias with bootstrap intervals, the skill against predicting
the first cohort's mean age, a warning when the second cohort's ages lie outside the training range, and a **covariate-shift
diagnostic**: the cross-validated AUC of a classifier that tries to tell the two cohorts apart (0.5 means indistinguishable) with
the features whose standardised means differ most.

The report turns two of those numbers into plain warnings, using conventional cut-offs that were not tuned on any data in this
repository: an adversarial AUC of 0.70 or more ("the cohorts are easy to tell apart") and a standardised mean difference of 0.5
or more in any feature, which is named with its sign. A warning says that the two cohorts differ, not why. Where the cause is
documented, the report adds it: NHANES changed the instrument and laboratory for the standard biochemistry profile between the
2015-2016 and 2017-2018 cycles, and CDC recommends adjusting for this for some analytes (among them albumin and alkaline
phosphatase) when cycles are compared or combined. BioAge-X applies **no** such adjustment: the regression equations are CDC's
to publish and none is embedded here. An external validation between the two cycles therefore carries the warning, and so does every
NHANES table that pools them (as a note in its provenance).

When one cohort is real and the other simulated or uploaded, the run is stamped **Mixed data**, never with the kind of the test
cohort alone.

## 13. Reference clocks

* **PhenoAge** (Levine et al., 2018) is built in with its published coefficients and is scored on clinical data that contain its nine
  inputs. It also takes chronological age as its tenth input (weight 0.0804 per year), so its agreement with age is partly built
  in, and it was trained to predict mortality risk rather than age. For both reasons its error against age is **not an
  out-of-sample prediction of age, and PhenoAge is not ranked** against the trained models: it appears in its own block,
  "Reference formulas, not ranked", and is left out of the model-comparison figure. Its meaningful output is the acceleration
  (the part of its estimate that age does not explain), not its distance from age. In the real NHANES 2017-2018 run reported in
  [VALIDATION.md](VALIDATION.md) its mean absolute error was 6.3 years while the best trained model scored 11.3; that gap says
  nothing about which is the better estimate of biological age.
* **Horvath (2013) and Hannum (2013)** run only when you supply the authors' official coefficient table in `data/reference/`
  (see `data/reference/README.md`). BioAge-X refuses a table with the wrong number of probes, never rescales it, never imputes
  missing probes, and records its SHA-256. Without the file the report says the clock was not scored. A clock that was fitted on
  the series being evaluated is flagged as in-sample (the Hannum clock on GSE40279) and is not ranked either, and neither is a
  clock that could not be scored on all of its probes. The Horvath clock is treated the same way on GSE40279 as a precaution: its
  2013 paper trained it on 39 data sets, one of which is a large whole-blood study of healthy individuals cited to the group that
  deposited GSE40279, but the paper's text does not give the accession number. Whether the two are the same series has not been
  confirmed, so the report says that the clock "may have been fitted on this series (not confirmed)".
* When a GEO methylation series is built, the CpGs of any official coefficient table found in `data/reference/` are read as well and
  kept in a separate block that only the clocks use, so the variance filter cannot thin a clock to a handful of its sites (version
  2.0 kept 7 of 353 Horvath and 4 of 71 Hannum probes on GSE40279 and therefore refused to score either). They are kept apart because
  a clock chose its CpGs with age labels, in Hannum's case from the samples of GSE40279 themselves: a model that could choose among
  them would be told in advance which sites carry the signal in the very samples it is tested on. Version 2.1.0 did add them to the
  model matrix; 2.1.1 corrects that, and the model matrix is now the same with or without the tables. Tables added after a series
  was built take effect when you run `bioage fetch geo_gse40279` again; the downloaded file is reused, only the parsing is repeated.
* GrimAge and DunedinPACE are not implemented.

An earlier version of this project shipped short, hand-typed "subsets" of the Horvath and Hannum clocks with invented weights. They
could not be reproduced from the papers and have been removed.

## 14. Testing the age gap against death

When a data set has follow-up (the NHANES linked mortality files, your own follow-up columns, or the simulator), a run with
`outcome: "mortality"` asks whether, at the same age and sex, people with a higher age gap die sooner
(`bioage/evaluation/outcomes.py` and `survival.py`).

* **The gap** is the residual of the out-of-fold predicted age on chronological age (section 7). No model ever saw the outcome.
* **Two Cox models**, fitted by Newton-Raphson with Efron's handling of tied times: age and age squared (plus sex, when it is
  recorded for at least 90% of participants), and the same terms plus the gap in standard deviations.
* **Reported:** the hazard ratio per standard deviation and per 5 years with 95% Wald intervals; the likelihood-ratio p-value,
  Holm-adjusted across predictors; Harrell's C with and without the gap, with a bootstrap interval for the difference (people are
  resampled, risk scores stay fixed); and the Grambsch-Therneau test of proportional hazards.
* **Grouped rows** (repeated examinations, families): with 30 or more groups, the intervals and p-values come from the
  cluster-robust variance (Lin and Wei, 1989) in place of the likelihood-ratio test, the C-index bootstrap draws whole groups, the
  proportional-hazards test uses one row per group (the longest follow-up), and the minimum of 10 deaths counts groups with a
  death. With fewer than 30 groups that variance is itself unreliable: rows are treated as independent and the result says that
  this is too optimistic if a group is one person.
* **Refusals and flags:** no hazard ratio with fewer than 10 deaths, for a model whose terms are collinear or whose estimate does
  not converge (for example when all deaths fall in one sex), or for an age gap that is the same for everyone; a warning when there are fewer than 10 deaths per model term, or
  the median follow-up is under 5 years.
* **PhenoAge**, when it can be computed, is tested the same way. It was built to predict mortality, so it is a positive control rather
  than a competitor on equal terms.

**NHANES follow-up.** `bioage outcomes nhanes_2017_2018` downloads the NCHS public-use Linked Mortality File of each cycle
(follow-up to 31 December 2019) and links it by respondent number. A participant has follow-up when NCHS marks them eligible for
linkage, with a known vital status and a follow-up time counted from the examination, when the blood was drawn. NCHS replaced some
follow-up times and causes of death in the public files with synthetic values; vital status was not changed. Survey weights are not
used. Features, ages and the data fingerprint are unchanged by linking.

The Cox model is tested against a loop-by-loop partial likelihood with numerical optimisation, the published 6-mercaptopurine
analysis (Freireich et al., 1963), the log-rank test and a planted hazard ratio; the cluster-robust error against a jackknife over
clusters and against copied rows.

## 15. Final model and new predictions

After validation, the best model is refitted on all samples and stored with the training ranges, medians and the conformal
half-width. For a new person, BioAge-X returns the predicted age, an interval, an attribution for each feature, and a warning for
every value outside the range seen in training. A table of many people can be scored from a CSV file. Only model files written by
the same installation (and checked against a recorded SHA-256) are ever loaded; uploaded model files are refused.

Each prediction also carries `n_implausible_inputs` (values far outside anything expected in a living adult in the model's units,
which usually means a unit mix-up; for methylation, values outside 0 to 1) and `plausible_prediction` (a predicted age between 0 and
130). An id column in the file is copied to the results.

## 16. What is not done

Outcomes other than death (disease onset, hospital admission), cause-specific mortality and competing risks, survey-weighted
estimates, longitudinal or test-retest analysis, sex- or ancestry-specific models, correction for methylation batch or cell-type
composition, and adjustment of p-values across runs. These are listed in [LIMITATIONS.md](LIMITATIONS.md) because they change what a
result can be used for.

## References

* Levine ME, et al. An epigenetic biomarker of aging for lifespan and healthspan. *Aging* 2018;10(4):573-591.
* Horvath S. DNA methylation age of human tissues and cell types. *Genome Biol* 2013;14:R115.
* Hannum G, et al. Genome-wide methylation profiles reveal quantitative views of human aging rates. *Mol Cell* 2013;49(2):359-367.
* Nadeau C, Bengio Y. Inference for the generalization error. *Machine Learning* 2003;52:239-281.
* Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *NeurIPS* 2017.
* Barber RF, et al. Predictive inference with the jackknife+. *Annals of Statistics* 2021;49(1):486-507 (the cross-conformal idea).
* Ojala M, Garriga GC. Permutation tests for studying classifier performance. *JMLR* 2010;11:1833-1863.
* Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 2006;7:91.
* Holm S. A simple sequentially rejective multiple test procedure. *Scand J Statist* 1979;6(2):65-70.
* Cox DR. Regression models and life-tables. *J R Stat Soc B* 1972;34(2):187-220.
* Efron B. The efficiency of Cox's likelihood function for censored data. *J Am Stat Assoc* 1977;72(359):557-565.
* Harrell FE, et al. Evaluating the yield of medical tests. *JAMA* 1982;247(18):2543-2546.
* Grambsch PM, Therneau TM. Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika* 1994;81(3):515-526.
* National Center for Health Statistics. [Public-use Linked Mortality Files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm).
* Lin DY, Wei LJ. The robust inference for the Cox proportional hazards model. Journal of the American Statistical Association.
  1989;84:1074-1078.
