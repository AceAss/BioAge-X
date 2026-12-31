"""Statistical building blocks for validating age predictors.

Conventions used throughout BioAge-X
------------------------------------
* ``error = predicted - chronological``; MAE is in years.
* R^2 is the coefficient of determination against the mean of the observed ages. It can be
  negative, which is informative (worse than predicting the mean).
* ``calibration_slope`` is the slope of predicted age regressed on chronological age. A slope
  below one means regression to the mean: older people are under-predicted and younger people
  over-predicted. ``age_bias_r`` is the correlation between the error and chronological age.
* Raw age acceleration (predicted - chronological) is mechanically correlated with age whenever
  the slope is not one. ``residual_acceleration`` removes that dependence and is what should be
  compared across people and groups.
* Confidence intervals are percentile bootstraps over samples, or over whole groups when rows
  share one (repeated examinations of a person). They describe sampling variation of the
  evaluation set, not variation from retraining, and are therefore optimistic for
  cross-validated estimates.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sps

METRIC_NAMES = ("mae", "rmse", "median_ae", "r2", "pearson_r", "spearman_rho",
                "bias", "calibration_slope", "calibration_intercept", "age_bias_r")


def _clean(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"Length mismatch: {y.shape[0]} observed vs {p.shape[0]} predicted.")
    ok = np.isfinite(y) & np.isfinite(p)
    return y[ok], p[ok]


def group_codes(values) -> Optional[np.ndarray]:
    """One integer per row from a grouping column, or None when no two rows share a value. A missing value is its own group."""
    if values is None:
        return None
    seen: Dict[str, int] = {}
    codes = np.empty(len(values), dtype=np.int64)
    for i, value in enumerate(np.asarray(values, dtype=object)):
        key = str(value).strip()
        if value is None or key.lower() in ("", "nan", "none", "<na>"):
            key = f"\0row {i}"
        codes[i] = seen.setdefault(key, len(seen))
    return codes if len(seen) < codes.size else None


def bootstrap_indices(rng, n: int, codes: Optional[np.ndarray] = None) -> np.ndarray:
    """Row numbers of one bootstrap replicate: rows drawn with replacement, or whole groups when ``codes`` is given."""
    if codes is None:
        return rng.integers(0, n, n)
    units = int(codes.max()) + 1
    drawn = np.bincount(rng.integers(0, units, units), minlength=units)
    return np.repeat(np.arange(n), drawn[codes])


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def basic_metrics(y_true, y_pred) -> Dict[str, float]:
    y, p = _clean(y_true, y_pred)
    n = y.size
    if n < 3:
        raise ValueError(f"Need at least 3 paired observations, got {n}.")
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if np.ptp(y) > 0 and np.ptp(p) > 0:
        lr = sps.linregress(y, p)
        slope, intercept = float(lr.slope), float(lr.intercept)
        rho = float(sps.spearmanr(y, p).statistic)
    else:
        slope = intercept = rho = float("nan")
    return {
        "n": float(n),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err ** 2))),
        "median_ae": float(np.median(np.abs(err))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "pearson_r": _safe_corr(y, p),
        "spearman_rho": rho,
        "bias": float(np.mean(err)),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "age_bias_r": _safe_corr(err, y),
    }


def baseline_mae(y_train_mean: float, y_true) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - y_train_mean)))


def skill_score(mae: float, baseline: float) -> float:
    """1 - MAE/MAE_baseline: 0 = no better than predicting the mean age, 1 = perfect."""
    return float(1.0 - mae / baseline) if baseline > 0 else float("nan")


def bootstrap_ci(
    y_true, y_pred, metrics: Sequence[str] = ("mae", "rmse", "r2", "pearson_r"),
    n_boot: int = 1000, alpha: float = 0.05, seed: int = 0, groups=None,
) -> Dict[str, Tuple[float, float]]:
    """Percentile bootstrap CIs for the named metrics, over samples, or over whole groups when ``groups`` repeat."""
    if groups is not None:
        both = np.isfinite(np.asarray(y_true, dtype=float).ravel()) & np.isfinite(np.asarray(y_pred, dtype=float).ravel())
        groups = np.asarray(groups, dtype=object)[both]
    y, p = _clean(y_true, y_pred)
    n = y.size
    codes = group_codes(groups)
    rng = np.random.default_rng(seed)
    draws = {m: np.empty(n_boot) for m in metrics}
    for b in range(n_boot):
        idx = bootstrap_indices(rng, n, codes)
        yb, pb = y[idx], p[idx]
        err = pb - yb
        for m in metrics:
            if m == "mae":
                draws[m][b] = np.mean(np.abs(err))
            elif m == "rmse":
                draws[m][b] = math.sqrt(np.mean(err ** 2))
            elif m == "bias":
                draws[m][b] = np.mean(err)
            elif m == "median_ae":
                draws[m][b] = np.median(np.abs(err))
            elif m == "r2":
                tot = np.sum((yb - yb.mean()) ** 2)
                draws[m][b] = 1.0 - np.sum(err ** 2) / tot if tot > 0 else np.nan
            elif m == "pearson_r":
                draws[m][b] = _safe_corr(yb, pb)
            elif m == "calibration_slope":
                draws[m][b] = sps.linregress(yb, pb).slope if np.ptp(yb) > 0 else np.nan
            elif m == "age_bias_r":
                draws[m][b] = _safe_corr(err, yb)
            else:
                raise ValueError(f"Unsupported bootstrap metric: {m}")
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {m: (float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))) for m, v in draws.items()}


def residual_acceleration(y_true, y_pred) -> np.ndarray:
    """Residual of predicted age regressed on chronological age (uncorrelated with age by construction)."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    ok = np.isfinite(y) & np.isfinite(p)
    out = np.full(y.shape, np.nan)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0:
        return out
    lr = sps.linregress(y[ok], p[ok])
    out[ok] = p[ok] - (lr.intercept + lr.slope * y[ok])
    return out


def binned_errors(y_true, y_pred, edges: Sequence[float], min_n: int = 5) -> list:
    """MAE and bias within chronological-age bins; bins smaller than ``min_n`` are reported without a value."""
    y, p = _clean(y_true, y_pred)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        last = hi == edges[-1]
        m = (y >= lo) & ((y <= hi) if last else (y < hi))
        k = int(m.sum())
        row = {"lo": float(lo), "hi": float(hi), "n": k, "mae": None, "bias": None}
        if k >= min_n:
            err = p[m] - y[m]
            row["mae"] = float(np.mean(np.abs(err)))
            row["bias"] = float(np.mean(err))
        rows.append(row)
    return rows


def paired_comparison(y_true, pred_a, pred_b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
                      groups=None) -> Dict[str, float]:
    """Compare two predictors on the same samples: mean(|e_a|) - mean(|e_b|), bootstrap CI, Wilcoxon p.

    When ``groups`` repeat, the bootstrap draws whole groups and the Wilcoxon test compares one mean difference per group.
    """
    y = np.asarray(y_true, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[ok] - y[ok]) - np.abs(b[ok] - y[ok])
    n = d.size
    if n < 5:
        raise ValueError("Need at least 5 paired samples to compare models.")
    codes = None if groups is None else group_codes(np.asarray(groups, dtype=object)[ok])
    rng = np.random.default_rng(seed)
    boots = np.array([d[bootstrap_indices(rng, n, codes)].mean() for _ in range(n_boot)])
    units = d if codes is None else np.bincount(codes, weights=d) / np.bincount(codes)
    if np.allclose(units, 0):
        p_val = 1.0
    else:
        p_val = float(sps.wilcoxon(units, zero_method="wilcox").pvalue)
    return {
        "n": float(n),
        "mae_a": float(np.mean(np.abs(a[ok] - y[ok]))),
        "mae_b": float(np.mean(np.abs(b[ok] - y[ok]))),
        "mae_diff_a_minus_b": float(d.mean()),
        "ci_low": float(np.percentile(boots, 100 * alpha / 2)),
        "ci_high": float(np.percentile(boots, 100 * (1 - alpha / 2))),
        "wilcoxon_p": p_val,
    }


def corrected_resampled_ttest(diffs, test_train_ratio: float) -> Dict[str, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test for per-fold score differences from repeated k-fold CV.

    ``diffs`` are the differences in a fold-level score (here MAE) between two models over every fold of every
    repeat; ``test_train_ratio`` is n_test / n_train of one fold. The naive t-test treats the J = k x r fold scores
    as independent although their training sets overlap, which makes it far too liberal; the correction inflates
    the variance by the ``test_train_ratio`` term.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    j = d.size
    if j < 3:
        raise ValueError("Need at least three fold-level differences.")
    var = float(np.var(d, ddof=1))
    mean = float(np.mean(d))
    if var == 0.0:
        return {"mean_diff": mean, "t": float("inf") if mean != 0 else 0.0, "df": float(j - 1),
                "p_value": 0.0 if mean != 0 else 1.0}
    t = mean / math.sqrt((1.0 / j + test_train_ratio) * var)
    return {"mean_diff": mean, "t": float(t), "df": float(j - 1), "p_value": float(2.0 * sps.t.sf(abs(t), j - 1))}


def holm_adjust(p_values: Sequence[float]) -> list:
    """Holm's step-down adjustment for a family of p values (Holm, 1979).

    Controls the chance of one or more false positives in the family without assuming independence. Entries that are None or
    NaN stay None and do not count towards the family size.
    """
    p = [float("nan") if v is None else float(v) for v in p_values]
    order = sorted((i for i, v in enumerate(p) if math.isfinite(v)), key=lambda i: p[i])
    out: list = [None] * len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        out[i] = running
    return out


def conformal_quantile(abs_residuals: Iterable[float], alpha: float = 0.1) -> float:
    """Finite-sample-corrected (1 - alpha) quantile of absolute residuals (split / cross-conformal)."""
    r = np.sort(np.asarray(list(abs_residuals), dtype=float))
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        return float("nan")
    k = int(math.ceil((n + 1) * (1 - alpha)))
    return float(r[min(k, n) - 1])


def to_jsonable(obj):
    """Recursively convert numpy scalars/arrays and non-finite floats into JSON-safe values."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
