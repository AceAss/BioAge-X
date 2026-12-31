"""Where does the best model do worse? Errors, age-adjusted gap and interval coverage within recorded subgroups.

The groups come from the dataset's own metadata (sex, race and ethnicity as NHANES records it, batch or plate, cohort, the user's
group column). Nothing is fitted here: every number summarises the out-of-fold predictions that the report already uses.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from bioage.evaluation import stats as st

MIN_N = 30          # smaller groups are listed with their size only
MAX_LEVELS = 30     # a column with more values than this is an identifier, not a group

# NHANES RIDRETH1, the race/Hispanic-origin variable kept in the NHANES metadata
RIDRETH1 = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black",
            5: "Other race, including multiracial"}
_SEX = {"M": "Male", "F": "Female"}
# metadata columns that describe groups people or samples belong to, by lower-case name
TITLES = {"sex": "Sex", "race_ethnicity_code": "Race and ethnicity (NHANES)", "ethnicity": "Ethnicity", "race": "Race",
          "cycle": "Survey cycle", "batch": "Batch", "plate": "Plate", "source": "Source", "center": "Centre", "centre": "Centre",
          "site": "Site", "cohort": "Cohort", "smoker": "Smoker", "smoking_status": "Smoking status", "group": "Group"}


def _labels(column: str, values: pd.Series) -> pd.Series:
    """Readable level names; missing values become "Not recorded"."""
    name = column.strip().lower()
    def label(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
            return "Not recorded"
        if name == "race_ethnicity_code":
            return RIDRETH1.get(int(float(v)), f"code {v}")
        if name == "sex":
            return _SEX.get(str(v).strip().upper(), str(v))
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v).strip()
    return values.astype("object").map(label)


def _boot_mean(values: np.ndarray, n_boot: int, rng, codes: Optional[np.ndarray] = None) -> Optional[List[float]]:
    """95% bootstrap interval of the mean, drawing values, or whole groups when ``codes`` repeat."""
    if n_boot <= 0 or values.size < 2:
        return None
    units = None if codes is None else np.unique(codes, return_inverse=True)[1].ravel()
    if units is None or units.max() + 1 == values.size:
        means = values[rng.integers(0, values.size, (n_boot, values.size))].mean(axis=1)
    else:
        total, count = np.bincount(units, weights=values), np.bincount(units)
        if count.size < 2:
            return None
        drawn = rng.integers(0, count.size, (n_boot, count.size))
        means = total[drawn].sum(axis=1) / count[drawn].sum(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def analyse(meta: pd.DataFrame, age: np.ndarray, predicted: np.ndarray, baseline: np.ndarray, *,
            covered: Optional[np.ndarray] = None, n_boot: int = 500, seed: int = 0,
            groups: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Summaries by subgroup.

    ``predicted`` is the out-of-fold prediction of one model (averaged over repeats), ``baseline`` the mean age of the training
    fold that predicted each sample (averaged likewise) and ``covered`` the share of repeats in which the conformal interval
    contained the true age. ``groups`` (one code per row) makes the intervals draw whole groups.
    """
    age = np.asarray(age, dtype=float)
    error = np.asarray(predicted, dtype=float) - age
    base_error = np.asarray(baseline, dtype=float) - age
    gap = st.residual_acceleration(age, predicted)
    rng = np.random.default_rng(seed)
    columns: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for column in meta.columns:
        name = str(column).strip().lower()
        if name not in TITLES:
            continue
        levels = _labels(str(column), meta[column])
        counts = levels.value_counts()
        if not 2 <= len(counts) <= MAX_LEVELS:
            if len(counts) > MAX_LEVELS:
                skipped.append(str(column))
            continue
        rows: List[Dict[str, Any]] = []
        for level in sorted(counts.index, key=lambda v: (v == "Not recorded", v)):
            keep = (levels == level).to_numpy()
            row: Dict[str, Any] = {"level": level, "n": int(keep.sum()), "age_mean": float(age[keep].mean()),
                                   "age_sd": float(age[keep].std(ddof=1)) if keep.sum() > 1 else 0.0}
            if keep.sum() >= MIN_N:
                abs_err = np.abs(error[keep])
                base = float(np.abs(base_error[keep]).mean())
                row.update({
                    "mae": float(abs_err.mean()), "mae_ci95": _boot_mean(abs_err, n_boot, rng, None if groups is None else groups[keep]),
                    "bias": float(error[keep].mean()),
                    "gap_mean": float(np.nanmean(gap[keep])),
                    "gap_mean_ci95": _boot_mean(gap[keep], n_boot, rng, None if groups is None else groups[keep]),
                    "skill": st.skill_score(float(abs_err.mean()), base),
                })
                if covered is not None:
                    row["coverage"] = float(np.mean(covered[keep]))
            rows.append(row)
        if sum(r["n"] >= MIN_N for r in rows):
            columns.append({"column": str(column), "title": TITLES[name], "levels": rows})
    notes = [
        "Groups differ in their age mix, and error depends on age, so compare MAE together with the age columns.",
        "The age-adjusted gap is the mean residual of predicted age after removing its linear trend on chronological age over all "
        "participants: above zero, the model rates this group as older than others of the same age.",
        f"Groups smaller than {MIN_N} are listed with their size only. These are descriptions, not tests; no multiplicity "
        "adjustment is applied.",
    ]
    if skipped:
        notes.append(f"Columns with more than {MAX_LEVELS} values were not treated as groups: {skipped}.")
    return {"min_n": MIN_N, "columns": columns, "notes": notes}
