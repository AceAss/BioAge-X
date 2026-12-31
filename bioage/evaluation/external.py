"""External validation: fit on one cohort, evaluate on another that played no part in training or tuning.

Reports accuracy with bootstrap CIs, the baseline and skill relative to the *training* cohort's mean age, and
diagnostics of how different the two cohorts are (age range, per-feature standardised mean differences, and an
adversarial classifier that tries to tell the cohorts apart). Large shifts explain poor transfer; they do not excuse it.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from bioage.data.nhanes import lab_change_warning
from bioage.evaluation import outcomes as outcome_mod
from bioage.evaluation import stats as st
from bioage.models import zoo

# Conventional cut-offs, not tuned on any data in this repository: an AUC of 0.7 is the usual lower bound of "acceptable"
# discrimination, and a standardised mean difference of 0.5 is Cohen's "medium" effect. A cohort pair that crosses either
# line is flagged so that a large error is not read as a failure of the model alone.
SHIFT_AUC_WARN = 0.70
SHIFT_SMD_WARN = 0.5


def covariate_shift(train_X: pd.DataFrame, test_X: pd.DataFrame, seed: int = 0, max_rows: int = 3000) -> Dict[str, Any]:
    cols = list(train_X.columns)
    mu = train_X.median()
    sd = train_X.std(ddof=0).replace(0, np.nan)
    smd = ((test_X[cols].mean() - train_X.mean()) / sd).dropna()
    top = smd.reindex(smd.abs().sort_values(ascending=False).index)[:10]
    rng = np.random.default_rng(seed)
    a = train_X.iloc[rng.permutation(len(train_X))[:max_rows]]
    b = test_X[cols].iloc[rng.permutation(len(test_X))[:max_rows]]
    Z = pd.concat([a, b]).fillna(mu)
    lab = np.r_[np.zeros(len(a)), np.ones(len(b))]
    auc: Optional[float] = None
    if min(len(a), len(b)) >= 10:
        k = min(5, int(min(len(a), len(b))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=seed), Z.to_numpy(), lab,
                                     cv=StratifiedKFold(k, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        auc = float(roc_auc_score(lab, prob))
    return {"adversarial_auc": auc,
            "adversarial_note": "Cross-validated AUC of a classifier separating the two cohorts: 0.5 = indistinguishable, 1.0 = trivially separable.",
            "smd_note": "Difference of the cohort means in units of the training cohort's standard deviation.",
            "thresholds": {"adversarial_auc": SHIFT_AUC_WARN, "abs_smd": SHIFT_SMD_WARN},
            "largest_standardised_mean_differences": [{"feature": str(k), "smd": float(v)} for k, v in top.items()]}


def shift_warnings(shift: Dict[str, Any]) -> List[str]:
    """Plain-language warnings for a cohort pair whose measurements differ enough to affect transfer."""
    out: List[str] = []
    auc = shift.get("adversarial_auc")
    if auc is not None and auc >= SHIFT_AUC_WARN:
        out.append(f"The two cohorts are easy to tell apart from their measurements (adversarial AUC {auc:.2f}; 0.5 means "
                   "indistinguishable). A different assay, instrument, protocol or population can raise the error here.")
    big = [d for d in shift.get("largest_standardised_mean_differences", []) if abs(d["smd"]) >= SHIFT_SMD_WARN]
    if big:
        names = ", ".join(f"{d['feature']} ({d['smd']:+.2f} SD)" for d in big[:3]) + (f" and {len(big) - 3} more" if len(big) > 3 else "")
        out.append(f"Large difference in the cohort means: {names}. Differences this size often come from a change of laboratory "
                   "method, units or population rather than from ageing; read the data documentation before interpreting the error.")
    return out


def _nhanes_cycles(ds) -> List[str]:
    """Cycle labels of an NHANES data set built by BioAge-X (read from its attrition table, so 2.0 data sets qualify too)."""
    if "National Health and Nutrition Examination Survey" not in (getattr(ds.provenance, "source", "") or ""):
        return []
    attrition = (getattr(ds, "extras", None) or {}).get("attrition")
    return [str(k) for k in attrition] if isinstance(attrition, dict) else []


def external_validation(train_ds, test_ds, model_id: str = "ridge", *, seed: int = 0, n_bootstrap: int = 500,
                        n_jobs: Optional[int] = None, prep_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if train_ds.modality != test_ds.modality:
        raise ValueError(f"Cohorts have different modalities ({train_ds.modality} vs {test_ds.modality}).")
    shared = [c for c in train_ds.X.columns if c in set(test_ds.X.columns)]
    if len(shared) < min(3, train_ds.X.shape[1]):
        raise ValueError(f"The cohorts share only {len(shared)} feature(s); external validation is not meaningful.")
    only_train = [c for c in train_ds.X.columns if c not in set(shared)]
    only_test = [c for c in test_ds.X.columns if c not in set(shared)]
    Xtr, ytr = train_ds.X[shared], train_ds.y.to_numpy(dtype=float)
    Xte, yte = test_ds.X[shared], test_ds.y.to_numpy(dtype=float)

    kw = {**zoo.default_prep_kwargs(train_ds.modality, shared), **(prep_overrides or {})}
    pipe = zoo.build_pipeline(model_id, seed=seed, n_jobs=n_jobs, prep_kwargs=kw)
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    metrics = st.basic_metrics(yte, pred)
    base_mae = st.baseline_mae(float(ytr.mean()), yte)
    metrics["skill"] = st.skill_score(metrics["mae"], base_mae)
    groups = test_ds.meta["group"].to_numpy() if "group" in test_ds.meta.columns else None
    ci = st.bootstrap_ci(yte, pred, metrics=("mae", "rmse", "r2", "pearson_r", "calibration_slope", "bias"),
                         n_boot=n_bootstrap, seed=seed, groups=groups) if n_bootstrap > 0 else {}
    lo, hi = float(ytr.min()), float(ytr.max())
    warnings_out: List[str] = []
    outside = float(((yte < lo) | (yte > hi)).mean())
    if outside > 0.05:
        warnings_out.append(f"{outside:.0%} of external samples lie outside the training age range ({lo:.0f}-{hi:.0f}); "
                            "the model is extrapolating for them.")
    if only_train or only_test:
        warnings_out.append(f"Only the {len(shared)} shared features were used ({len(only_train)} training-only, {len(only_test)} test-only dropped).")
    if abs(metrics["bias"]) > 0.25 * metrics["mae"]:
        warnings_out.append("Large systematic bias: predictions are shifted relative to chronological age in the external cohort.")
    if train_ds.provenance.kind != "real" or test_ds.provenance.kind != "real":
        warnings_out.append("At least one cohort is simulated or uploaded; treat this as a software check, not scientific evidence.")
    shift = covariate_shift(Xtr, Xte, seed=seed)
    warnings_out.extend(shift_warnings(shift))
    lab = lab_change_warning(_nhanes_cycles(train_ds), _nhanes_cycles(test_ds))
    if lab:
        warnings_out.append(lab)

    # follow-up of the external cohort: the frozen model's age gap, and the reference clocks', tested against death
    outcomes = None
    if test_ds.outcomes is not None:
        predictions: Dict[str, Any] = {model_id: pd.Series(pred, index=test_ds.X.index)}
        names, kinds = {model_id: zoo.MODELS[model_id].label}, {}
        for cid, name, series in outcome_mod.reference_predictions(test_ds):
            predictions[cid], names[cid], kinds[cid] = series, name, "reference"
        outcomes = outcome_mod.analyse(test_ds, predictions, labels=names, kinds=kinds, n_boot=n_bootstrap, seed=seed)

    return {
        "model": model_id, "train_dataset": train_ds.id, "test_dataset": test_ds.id,
        "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_features": len(shared),
        "metrics": metrics, "ci95": {k: list(v) for k, v in ci.items()},
        "baseline_mae": base_mae,
        "age_range": {"train": [lo, hi], "test": [float(yte.min()), float(yte.max())], "test_fraction_outside_train_range": outside},
        "shift": shift, "warnings": warnings_out, "outcomes": outcomes,
        "predictions": [{"sample_id": str(i), "chronological": float(a), "predicted": float(b)}
                        for i, a, b in zip(test_ds.X.index, yte, pred)],
    }
