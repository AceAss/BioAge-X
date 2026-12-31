"""Pre-flight audit for data leakage and other validation hazards.

The audit runs before every validation. Critical findings stop the run; warnings are recorded in the report.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from bioage.evaluation.stats import group_codes

TARGET_LIKE_NAMES = {"age", "chronological_age", "chron_age", "age_years", "true_age_acceleration",
                     "age_acceleration", "biological_age", "dnam_age", "pred_age", "predicted_age"}
_TOKEN = re.compile(r"[^a-z0-9]+")
_FOLLOW_UP_HINTS = ("mortstat", "permth", "ucod", "eligstat", "deceased", "death", "died", "follow_up", "followup")


def _tokens(name: str) -> List[str]:
    return [t for t in _TOKEN.split(str(name).lower()) if t]


class DataLeakageDetector:
    """Static checks for target leakage and split overlap."""

    @staticmethod
    def audit_features(X: pd.DataFrame, y: pd.Series, age_col_name: str = "chronological_age") -> Dict[str, Any]:
        issues: List[str] = []
        if age_col_name in X.columns:
            issues.append(f"CRITICAL: target column '{age_col_name}' is present in the feature matrix.")
        for col in X.columns:
            low = str(col).lower()
            if low in TARGET_LIKE_NAMES and col != age_col_name:
                issues.append(f"CRITICAL: feature '{col}' looks like the target or a quantity derived from it.")
            elif "age" in _tokens(low) and low not in TARGET_LIKE_NAMES:
                issues.append(f"WARNING: feature '{col}' has 'age' in its name; confirm it is not derived from the target.")
            elif any(h in low for h in _FOLLOW_UP_HINTS):
                issues.append(f"WARNING: feature '{col}' looks like follow-up or death information, which should not be a predictor; "
                              "give it as the follow-up or event column instead.")
        yv = np.asarray(y, dtype=float)
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                continue
            v = X[col].to_numpy(dtype=float)
            ok = np.isfinite(v) & np.isfinite(yv)
            if ok.sum() > 5 and np.std(v[ok]) > 1e-9 and np.std(yv[ok]) > 0:
                r = float(np.corrcoef(v[ok], yv[ok])[0, 1])
                if abs(r) >= 0.999:
                    issues.append(f"CRITICAL: feature '{col}' has |r| = {abs(r):.4f} with the target.")
        return {"is_leakage_free": not any(i.startswith("CRITICAL") for i in issues), "issues": issues,
                "audited_feature_count": int(X.shape[1]), "sample_count": int(X.shape[0])}

    @staticmethod
    def audit_splits(train_indices, test_indices) -> Dict[str, Any]:
        overlap = sorted(set(map(int, train_indices)) & set(map(int, test_indices)))
        return {"has_split_overlap": bool(overlap), "overlapping_sample_count": len(overlap),
                "overlapping_indices": overlap[:10]}


def _finding(severity: str, code: str, message: str) -> Dict[str, str]:
    return {"severity": severity, "code": code, "message": message}


def audit_dataset(ds, *, n_splits: int = 5, group_column: Optional[str] = None) -> Dict[str, Any]:
    """Audit a ``Dataset`` before modelling. ``ok`` is False when a critical finding exists."""
    found: List[Dict[str, str]] = []
    X, y = ds.X, ds.y
    n, p = X.shape

    for line in DataLeakageDetector.audit_features(X, y, ds.target)["issues"]:
        sev, msg = line.split(": ", 1)
        found.append(_finding(sev.lower(), "target_leakage", msg))

    if n < max(20, 4 * n_splits):
        found.append(_finding("critical", "too_few_samples",
                              f"{n} samples is too few for {n_splits}-fold cross-validation (need at least {max(20, 4 * n_splits)})."))
    elif n < 100:
        found.append(_finding("warning", "small_sample", f"Only {n} samples: error estimates will be very uncertain."))
    if p > n:
        found.append(_finding("info", "wide_data", f"{p} features for {n} samples; feature screening and penalised models are used."))

    arr = X.to_numpy(dtype=np.float64)
    miss = np.isnan(arr)
    all_nan = int(miss.all(axis=0).sum())
    if all_nan:
        found.append(_finding("warning", "empty_features", f"{all_nan} feature(s) are entirely missing and will be dropped."))
    heavy = int((miss.mean(axis=0) > 0.20).sum())
    if heavy:
        found.append(_finding("info", "missing_features", f"{heavy} feature(s) exceed 20% missing values and will be dropped inside each fold."))
    with np.errstate(all="ignore"):
        const = int((np.nanstd(arr, axis=0) == 0).sum())
    if const:
        found.append(_finding("info", "constant_features", f"{const} constant feature(s) carry no information."))

    # exact duplicate feature vectors under different sample ids (technical replicates or accidental copies)
    if n <= 20000 and p <= 5000:
        rounded = pd.DataFrame(np.round(arr, 6))
        dup = int(rounded.duplicated(keep=False).sum())
        if dup:
            found.append(_finding("warning", "duplicate_samples",
                                  f"{dup} samples have a feature vector identical to another sample. If they are replicates of "
                                  "the same person, set a group column so that they stay in the same fold."))

    age = y.to_numpy()
    span = float(age.max() - age.min())
    if span < 20:
        found.append(_finding("warning", "narrow_age_range", f"Ages span only {span:.0f} years; R-squared will be low even for a good model."))
    top = float((age >= age.max() - 1e-9).mean())
    if top > 0.05 and age.max() in (80.0, 85.0, 90.0):
        found.append(_finding("warning", "top_coded_age", f"{top:.0%} of samples sit at age {age.max():g}, which looks top-coded."))

    if group_column is not None and group_column not in ds.meta.columns:
        found.append(_finding("critical", "missing_group_column", f"Group column '{group_column}' is not in the sample metadata."))
    elif group_column is not None:
        n_groups = ds.meta[group_column].astype(str).nunique()
        if n_groups < n_splits:
            found.append(_finding("critical", "too_few_groups", f"Group column '{group_column}' has {n_groups} different value(s), "
                                  f"fewer than the {n_splits} folds. Use fewer folds, or a finer grouping."))
    elif "group" in ds.meta.columns and group_codes(ds.meta["group"].to_numpy()) is not None:
        found.append(_finding("warning", "unused_group_column", "Some rows share a value in the 'group' column, but the folds do not "
                              "keep them together, so one person could be in both training and test. Run with --group-column group "
                              "(in the web form, tick the box)."))

    if ds.modality == "clinical":
        from bioage.benchmarks.clocks import check_units
        for w in check_units(X):
            found.append(_finding("warning", "unit_check", w))

    if ds.provenance.kind == "synthetic":
        found.append(_finding("info", "synthetic", "Simulated data: results validate the software, not any biology."))

    return {"ok": not any(f["severity"] == "critical" for f in found), "findings": found,
            "n_samples": int(n), "n_features": int(p)}
