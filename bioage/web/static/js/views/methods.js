import { h, stamp } from "../dom.js";

const b = (t) => h("b", null, t);
const p = (...k) => h("p", { class: "prose" }, k);
const li = (...k) => h("li", null, k);
const ref = (text, href) => (href ? h("a", { href, target: "_blank", rel: "noopener noreferrer" }, text) : text);

export async function render(root) {
  root.append(
    h("h1", null, "Methods"),
    h("p", { class: "lede" }, "What BioAge-X computes, how it checks its own work, and where its results should not be trusted."),

    h("h2", { style: "margin-top:1.6rem" }, "What the models do"),
    p("BioAge-X fits models that predict chronological age from blood biomarkers or from DNA methylation, then measures how well they do that for people they were not trained on. The gap between a person's predicted and actual age is called age acceleration. Whether that gap means anything about health is a separate question. When follow-up is available (linked mortality for the NHANES cohorts, or follow-up columns in your own file), BioAge-X tests it against death; it does not use disease outcomes."),
    p("Published clocks such as Horvath's and Hannum's are included only as references, and only when you supply the authors' official coefficient table. PhenoAge is computed from its published formula; note that it takes chronological age as an input, so its agreement with age is partly built in."),

    h("h2", null, "How a validation run works"),
    h("ol", { class: "prose" },
      li(b("The data are audited first. "), "Features that are a copy of age, constant or duplicated features, too few samples, identical rows and group structure that would leak between folds are reported, and a critical finding stops the run before anything is trained."),
      li(b("Samples are split by age. "), "Folds are stratified on age quantiles so every fold covers the whole age range, and the whole procedure is repeated with different random splits. If rows share a person, they stay together in one fold."),
      li(b("Everything learned from data stays inside the fold. "), "Missing-value rules, imputation, log transforms, feature screening, scaling and the tuning of each model's settings are fitted on the training part only, and tuning uses an inner cross-validation within it."),
      li(b("Only unseen samples are scored. "), "Every prediction that enters a metric comes from a model that never saw that sample."),
      li(b("A model must beat guessing the average age. "), "The baseline predicts the training fold's mean age for everyone. Skill is the share of the baseline's error that a model removes; zero means no better than the baseline."),
      li(b("Uncertainty is reported, and its limits are stated. "), "Intervals around each error are bootstrap percentiles over samples, which ignore the variation from retraining and so are somewhat optimistic. Models are compared with the corrected resampled t-test, which allows for overlapping training sets. Single-person prediction intervals come from cross-conformal calibration, and the share of held-out samples they actually covered is reported next to the share they were meant to cover."),
      li(b("Attempts to break the result. "), "Refitting on shuffled ages should give no skill; adding noise and removing values shows how quickly accuracy falls; leaving out each feature or group shows what the model depends on."),
      li(b("Choosing the best model is checked too. "), "Comparisons between models carry Holm-adjusted p values, and nested selection repeats the choice inside each training fold, so the error of picking a winner is measured rather than assumed."),
      li(b("The groups in your data are looked at one by one. "), "Error, age-adjusted gap and interval coverage are reported by sex, race or ethnicity, batch and other recorded groups, when a group has at least 30 samples."),
      li(b("The final model is fitted on all samples and explained. "), "Attributions are in years of predicted age. They are exact for linear models and Shapley values estimated by sampling otherwise, with their sampling error, and the method is always named.")),

    h("h2", null, "Testing the age gap against death"),
    p("The gap used is the part of the predicted age that chronological age does not explain (the residual). For each model, and each published clock that can be computed, a Cox proportional-hazards model of age, age squared and sex (when recorded) is fitted with and without that gap. The report gives the hazard ratio per standard deviation and per 5 years, a likelihood-ratio p value (Holm-adjusted across predictors), Harrell’s C with and without the gap, and a check of proportional hazards. Nothing is trained on the outcome."),
    p("At least 10 deaths are needed for a hazard ratio, and fewer than 10 per model term are flagged as exploratory. NHANES linked mortality files are public-use: NCHS altered some follow-up times and causes of death to protect participants (vital status is unchanged), follow-up ends in 2019, and survey weights are not used, so results describe the examined participants rather than the US population. An association with death does not show that the gap measures a rate of ageing."),

    h("h2", null, "What the labels on results mean"),
    h("table", { "aria-label": "Data labels" }, h("tbody", null,
      h("tr", null, h("td", { style: "white-space:nowrap" }, stamp("real")), h("td", null, "A public cohort downloaded from its original source, with its accession, licence and citation recorded. Download size and fingerprint are checked.")),
      h("tr", null, h("td", null, stamp("upload")), h("td", null, "A file you supplied. BioAge-X audits it but cannot check where the numbers came from.")),
      h("tr", null, h("td", null, stamp("synthetic")), h("td", null, "Generated here with a known answer planted in it. Results on these data show that the software and statistics work. They say nothing about human ageing.")))),

    h("h2", null, "Reading a report"),
    h("ul", { class: "prose" },
      li(b("Typical error (MAE) "), "is the average number of years a prediction is off by, to be read against the baseline's error."),
      li(b("A calibration slope below 1 "), "is the usual pull toward the average: older people are predicted younger and younger people older. It is why raw acceleration correlates with age and why the report also gives age-adjusted acceleration."),
      li(b("Interval coverage "), "should be close to its nominal level, both overall and within each age band. A large gap means the interval should not be trusted."),
      li(b("Importance and attribution "), "describe the fitted model. They are not evidence that a feature causes ageing."),
      li(b("A hazard ratio above 1 "), "means that, among people of the same age and sex, those rated older by the model died sooner. An interval that includes 1 is compatible with no association.")),

    h("h2", null, "What has been checked"),
    p("The automated tests run the statistics against simulated cohorts with a known answer. They check that planted age-related features are recovered, that models trained on shuffled ages fall back to the baseline, that prediction intervals cover about their stated share of held-out samples, that attributions add up to each prediction, and that preprocessing never sees held-out samples. The Cox model is checked against a published analysis, a brute-force likelihood and the log-rank test, and a planted hazard ratio is recovered. The data layer is tested end to end with hand-written files in the real formats (NHANES SAS transport files and GEO series matrices) served from a local stand-in for the download servers."),
    p(b("Checked only once, on another machine: "), "live downloads from CDC and NCBI. The project owner ran them once on Windows 11, and nobody has reproduced that run; docs/VALIDATION.md has the results and what they do not show. If the real files differ from what the readers expect, a download stops with a message instead of guessing. The optional XGBoost and SHAP integrations are used only when those packages are installed, and are never silently replaced by something else."),

    h("h2", null, "Limits you should keep in mind"),
    h("ul", { class: "prose" },
      li("Cross-validation within one cohort shows how well a model reproduces ages in that cohort. It does not show how it behaves in other populations, assays or clinics. Use an external cohort for that; the Runs page can test a model on a second dataset."),
      li("NHANES is cross-sectional and its oldest participants have their age recorded as 80 or more, so they are excluded."),
      li("A model fitted to chronological age is not designed to predict health. The mortality analysis shows whether its gap happens to carry that information in one cohort, with short follow-up."),
      li("Models fitted to small samples are unstable. The audit warns below 100 samples, and the intervals will be wide."),
      li("Nothing here is a medical device, and an age-acceleration estimate for a person must not be used to diagnose or to decide treatment.")),

    h("h2", null, "References"),
    h("ul", { class: "prose small", style: "font-size:.95rem" },
      li("Levine ME, et al. An epigenetic biomarker of aging for lifespan and healthspan. ", h("i", null, "Aging"), " 2018;10(4):573-591."),
      li("Horvath S. DNA methylation age of human tissues and cell types. ", h("i", null, "Genome Biology"), " 2013;14:R115."),
      li("Hannum G, et al. Genome-wide methylation profiles reveal quantitative views of human aging rates. ", h("i", null, "Molecular Cell"), " 2013;49(2):359-367. Data: ", ref("GEO GSE40279", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279"), "."),
      li("Nadeau C, Bengio Y. Inference for the generalization error. ", h("i", null, "Machine Learning"), " 2003;52:239-281."),
      li("Vovk V. Cross-conformal predictors. ", h("i", null, "Annals of Mathematics and Artificial Intelligence"), " 2015;74:9-28."),
      li("Cox DR. Regression models and life-tables. ", h("i", null, "Journal of the Royal Statistical Society B"), " 1972;34(2):187-220."),
      li("Harrell FE, et al. Evaluating the yield of medical tests. ", h("i", null, "JAMA"), " 1982;247(18):2543-2546."),
      li("Grambsch PM, Therneau TM. Proportional hazards tests and diagnostics based on weighted residuals. ", h("i", null, "Biometrika"), " 1994;81(3):515-526."),
      li("Holm S. A simple sequentially rejective multiple test procedure. ", h("i", null, "Scandinavian Journal of Statistics"), " 1979;6(2):65-70."),
      li("National Center for Health Statistics. ", ref("Public-use Linked Mortality Files", "https://www.cdc.gov/nchs/data-linkage/mortality-public.htm"), "."),
      li("Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. ", h("i", null, "Advances in Neural Information Processing Systems"), " 2017;30."),
      li("National Center for Health Statistics. ", ref("National Health and Nutrition Examination Survey", "https://www.cdc.gov/nchs/nhanes/"), ". Centers for Disease Control and Prevention.")));
}
