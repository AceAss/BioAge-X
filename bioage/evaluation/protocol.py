"""The validation protocol: how every number in a BioAge-X report is produced.

* Repeated, age-stratified k-fold cross-validation (every sample is predicted by models that never saw it).
* All preprocessing (missing-value handling, imputation, feature screening, scaling) is part of the model
  pipeline and is refitted inside each training fold; hyperparameters are tuned by inner cross-validation on the
  training fold only (ridge: efficient leave-one-out; elastic net: inner 5-fold).
* A mean-age baseline is evaluated with the same splits; skill = 1 - MAE / MAE_baseline.
* Headline metrics are the mean over repeats of the pooled out-of-fold metric; bootstrap CIs resample samples (whole
  groups when a group column marks rows that belong together, such as repeated examinations of one person) and
  therefore describe sampling variation of the evaluation set, not retraining variation (they are optimistic).
* Conformal prediction intervals are calibrated on the out-of-fold residuals of the *other* folds, and their
  empirical coverage is measured on the held-out fold.
* The best model is picked from the same out-of-fold errors that are reported for it, so its number is slightly optimistic.
  Nested selection repeats the choice inside every training fold and scores the chosen model on the untouched fold.
* Comparisons against the best model are Holm-adjusted; the best model's errors are also broken down by recorded subgroup.
* When follow-up is linked, the age gap of every predictor is tested against death (see ``bioage.evaluation.outcomes``).
* Optional: label-permutation null (detects leakage and tests whether skill exceeds chance), noise / missingness
  stress tests, leave-one-feature-out ablation.
"""

from __future__ import annotations

import os
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from bioage import __version__
from bioage.evaluation import outcomes as outcome_mod
from bioage.evaluation import stats as st
from bioage.evaluation import subgroups as subgroup_mod
from bioage.evaluation.leakage import audit_dataset
from bioage.models import zoo

ProgressFn = Callable[[str, float, str], None]
METRICS = ("mae", "rmse", "median_ae", "r2", "pearson_r", "spearman_rho", "bias",
           "calibration_slope", "calibration_intercept", "age_bias_r")
CI_METRICS = ("mae", "rmse", "r2", "pearson_r", "skill", "calibration_slope")
STRESS_NOISE = (0.1, 0.25, 0.5)        # added Gaussian noise, in training-set SDs of each feature
STRESS_MISSING = (0.05, 0.10, 0.25, 0.50)  # fraction of test entries set missing completely at random
OUTCOMES = ("mortality",)                  # what the age gaps can be tested against when follow-up is linked
MAIN_SHARE = 0.85                          # the part of the progress bar taken by the cross-validation (and nested selection)


class RunCancelled(Exception):
    """Raised when the caller asks a running validation to stop."""


class ValidationBlocked(ValueError):
    """The pre-flight audit found a critical problem; no model was trained."""

    def __init__(self, audit: Dict[str, Any]):
        self.audit = audit
        msgs = [f["message"] for f in audit["findings"] if f["severity"] == "critical"]
        super().__init__("Validation blocked by the data audit: " + " | ".join(msgs))


# ------------------------------------------------------------------------------------------------ config
@dataclass
class ValidationConfig:
    models: Optional[List[str]] = None
    n_splits: int = 5
    n_repeats: int = 3
    seed: int = 0
    n_bootstrap: int = 500
    conformal_alpha: float = 0.10
    permutation_runs: int = 0
    stress: bool = False
    ablation: bool = False
    group_column: Optional[str] = None
    n_jobs: Optional[int] = None
    permutation_workers: Optional[int] = None   # processes for the permutation null; None = up to 8, 1 = this process only
    prep_overrides: Dict[str, Any] = field(default_factory=dict)
    reference_clocks: bool = True
    nested_selection: bool = True               # choose the model again inside every training fold (needs two or more models)
    inner_splits: int = 3                       # folds of the inner cross-validation used by nested selection
    outcome: Optional[str] = None               # "mortality": test the age gaps against the dataset's follow-up

    def validate(self) -> "ValidationConfig":
        if not 2 <= self.n_splits <= 20:
            raise ValueError("n_splits must be between 2 and 20.")
        if not 1 <= self.n_repeats <= 50:
            raise ValueError("n_repeats must be between 1 and 50.")
        if not 0 <= self.n_bootstrap <= 20000:
            raise ValueError("n_bootstrap must be between 0 and 20000.")
        if not 0.0 < self.conformal_alpha < 1.0:
            raise ValueError("conformal_alpha must be in (0, 1).")
        if not 0 <= self.permutation_runs <= 2000:
            raise ValueError("permutation_runs must be between 0 and 2000.")
        if self.permutation_workers is not None and not 1 <= int(self.permutation_workers) <= 64:
            raise ValueError("permutation_workers must be between 1 and 64.")
        if not 2 <= self.inner_splits <= 10:
            raise ValueError("inner_splits must be between 2 and 10.")
        if self.outcome is not None and self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {list(OUTCOMES)}.")
        if self.models is not None:
            if isinstance(self.models, str) or not all(isinstance(m, str) for m in self.models):
                raise ValueError("models must be a list of model ids.")
            unknown = [m for m in self.models if m not in zoo.MODELS]
            if unknown:
                raise ValueError(f"Unknown model(s): {unknown}. Known: {sorted(zoo.MODELS)}")
        allowed_prep = {"screen_k", "max_missing", "log_columns", "impute"}
        bad = set(self.prep_overrides) - allowed_prep
        if bad:
            raise ValueError(f"Unsupported preprocessing override(s): {sorted(bad)}")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ValidationConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown configuration key(s): {sorted(unknown)}")
        return cls(**d).validate()


@dataclass
class ValidationResult:
    report: Dict[str, Any]
    oof: pd.DataFrame
    best_model: str
    splits: List[List[Tuple[np.ndarray, np.ndarray]]]
    linear_coefs: Dict[str, np.ndarray] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- splitting
def _strata(y: np.ndarray, n_splits: int, max_bins: int = 5) -> np.ndarray:
    n = y.size
    for b in range(min(max_bins, max(1, n // (n_splits * 4))), 1, -1):
        try:
            q = pd.qcut(y, q=b, labels=False, duplicates="drop")
        except ValueError:
            continue
        q = np.asarray(q, dtype=float)
        if np.isnan(q).any():
            continue
        q = q.astype(int)
        if np.bincount(q).min() >= n_splits:
            return q
    return np.zeros(n, dtype=int)


def make_splits(y, n_splits: int, seed: int, groups=None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Age-stratified (quantile bins) shuffled k-fold; group-aware when ``groups`` is given."""
    y = np.asarray(y, dtype=float)
    strata = _strata(y, n_splits)
    if groups is None:
        it = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(y.size), strata)
    else:
        it = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(y.size), strata, np.asarray(groups))
    out = [(np.sort(tr), np.sort(te)) for tr, te in it]
    # invariants that make the whole protocol meaningful
    seen = np.concatenate([te for _, te in out])
    assert len(seen) == len(np.unique(seen)) == y.size, "every sample must be tested exactly once"
    assert all(not (set(tr) & set(te)) for tr, te in out), "train and test folds must be disjoint"
    return out


# ------------------------------------------------------------------------------------------------ helpers
def _hyper(est) -> Dict[str, Any]:
    h: Dict[str, Any] = {}
    for a in ("alpha_", "l1_ratio_"):
        if hasattr(est, a):
            h[a.rstrip("_")] = float(getattr(est, a))
    if hasattr(est, "coef_") and getattr(est, "coef_", None) is not None:
        c = np.asarray(est.coef_).ravel()
        h["n_nonzero"] = int((c != 0).sum())
    if hasattr(est, "n_iter_") and np.ndim(est.n_iter_) == 0:
        h["n_iter"] = int(est.n_iter_)
    return h


def _coef_full(pipe, p_full: int) -> Optional[np.ndarray]:
    est = pipe.named_steps["model"]
    c = getattr(est, "coef_", None)
    if c is None:
        return None
    full = np.zeros(p_full)
    full[pipe.named_steps["prep"].kept_idx_] = np.asarray(c, dtype=float).ravel()
    return full


def _fit(proto, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray):
    pipe = clone(proto)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(X.iloc[tr], y[tr])
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return pipe, time.perf_counter() - t0, n_conv


def _bootstrap_ci(y: np.ndarray, oofs: List[np.ndarray], base_oofs: List[np.ndarray], n_boot: int, seed: int,
                  alpha: float = 0.05, codes: Optional[np.ndarray] = None) -> Dict[str, Optional[List[float]]]:
    """Percentile bootstrap of the repeat-averaged metric over samples, or over groups (``codes``); vectorised over repeats."""
    if n_boot <= 0:
        return {k: None for k in CI_METRICS}
    n = y.size
    rng = np.random.default_rng(seed)
    P = np.stack(oofs)
    E = P - y
    BE = np.stack(base_oofs) - y
    draws = {k: np.empty(n_boot) for k in CI_METRICS}
    for b in range(n_boot):
        idx = st.bootstrap_indices(rng, n, codes)
        yb, e, be, pb = y[idx], E[:, idx], BE[:, idx], P[:, idx]
        mae_r = np.abs(e).mean(axis=1)
        draws["mae"][b] = mae_r.mean()
        draws["rmse"][b] = np.sqrt((e ** 2).mean(axis=1)).mean()
        yc = yb - yb.mean()
        sxx = float((yc ** 2).sum())
        draws["r2"][b] = (1.0 - (e ** 2).sum(axis=1) / sxx).mean() if sxx > 0 else np.nan
        pc = pb - pb.mean(axis=1, keepdims=True)
        sxy = (pc * yc).sum(axis=1)
        syy = (pc ** 2).sum(axis=1)
        with np.errstate(all="ignore"):
            draws["pearson_r"][b] = np.nanmean(sxy / np.sqrt(sxx * syy)) if np.any(syy > 0) else np.nan
            draws["calibration_slope"][b] = np.nanmean(np.where(syy > 0, sxy / sxx, np.nan)) if np.any(syy > 0) else np.nan
            draws["skill"][b] = (1.0 - mae_r / np.abs(be).mean(axis=1)).mean()
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out: Dict[str, Optional[List[float]]] = {}
    for k, v in draws.items():
        out[k] = None if np.isnan(v).all() else [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))]
    return out


def _mean_sd(values: Sequence[float]) -> Dict[str, Optional[float]]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "sd_repeats": None}
    return {"mean": float(v.mean()), "sd_repeats": float(v.std(ddof=1)) if v.size > 1 else 0.0}


def _conformal_block(y: np.ndarray, oofs: List[np.ndarray], splits_per_repeat, alpha: float) -> Tuple[Dict[str, Any], np.ndarray]:
    """Cross-conformal absolute-error intervals with an honest, held-out coverage estimate.

    Returns the summary and, per sample, the share of repeats whose interval contained the true age (for subgroup coverage).
    """
    coverages, widths, deploy = [], [], []
    covered_by_sample = np.zeros(y.size)
    for oof, splits in zip(oofs, splits_per_repeat):
        res = np.abs(y - oof)
        deploy.append(st.conformal_quantile(res, alpha))
        for _, te in splits:
            rest = np.ones(y.size, dtype=bool)
            rest[te] = False
            q = st.conformal_quantile(res[rest], alpha)
            hit = res[te] <= q
            coverages.append(float(hit.mean()))
            widths.append(q)
            covered_by_sample[te] += hit
    covered_by_sample /= len(oofs)
    edges = np.quantile(y, [0, 1 / 3, 2 / 3, 1.0])
    terciles = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y >= lo) & ((y <= hi) if hi == edges[-1] else (y < hi))
        terciles.append({"age_lo": float(lo), "age_hi": float(hi), "n": int(m.sum()),
                         "coverage": float(covered_by_sample[m].mean()) if m.any() else None})
    return ({"alpha": alpha, "target_coverage": 1.0 - alpha,
             "coverage_mean": float(np.mean(coverages)), "coverage_sd": float(np.std(coverages, ddof=1)) if len(coverages) > 1 else 0.0,
             "half_width_cv_mean": float(np.mean(widths)), "half_width_deploy": float(np.mean(deploy)),
             "coverage_by_age_tercile": terciles,
             "note": "Calibrated on the out-of-fold residuals of the other folds; coverage is measured on the held-out fold. "
                     "Approximate (cross-conformal): the guarantee is for exchangeable data, and intervals have one width for all ages."},
            covered_by_sample)


def _fold_permutation_importance(pipe, X_te: pd.DataFrame, y_te: np.ndarray, rng, n_perm: int = 3) -> np.ndarray:
    base = float(np.mean(np.abs(pipe.predict(X_te) - y_te)))
    out = np.zeros(X_te.shape[1])
    Xp = X_te.copy()
    for j, col in enumerate(X_te.columns):
        orig = X_te[col].to_numpy().copy()
        deltas = []
        for _ in range(n_perm):
            Xp[col] = rng.permutation(orig)
            deltas.append(float(np.mean(np.abs(pipe.predict(Xp) - y_te))) - base)
        Xp[col] = orig
        out[j] = np.mean(deltas)
    return out


def _stress(pipe, X_te: pd.DataFrame, sd_train: np.ndarray, rng) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    arr = X_te.to_numpy(dtype=float)
    for lam in STRESS_NOISE:
        noisy = pd.DataFrame(arr + rng.normal(0.0, 1.0, arr.shape) * (lam * sd_train), index=X_te.index, columns=X_te.columns)
        out[f"noise_{lam:g}"] = pipe.predict(noisy)
    for q in STRESS_MISSING:
        holed = arr.copy()
        holed[rng.random(arr.shape) < q] = np.nan
        out[f"missing_{q:g}"] = pipe.predict(pd.DataFrame(holed, index=X_te.index, columns=X_te.columns))
    return out


def _seeded(proto, seed: int):
    """A copy of ``proto`` whose estimator uses ``seed`` (estimators without a random state are unaffected)."""
    p = clone(proto)
    if "random_state" in p.named_steps["model"].get_params():
        p.named_steps["model"].set_params(random_state=seed)
    return p


def _nested_selection(X: pd.DataFrame, y: np.ndarray, groups, splits_all, candidates: List[str], protos: Dict[str, Any],
                      oofs: Dict[str, List[np.ndarray]], cfg: ValidationConfig, say, start: float,
                      should_stop) -> Tuple[List[np.ndarray], List[str]]:
    """Choose a model inside each outer training fold by inner cross-validation, then take its prediction of the held-out fold.

    The outer prediction of model m for a fold was fitted on exactly that training fold, so it is reused rather than refitted;
    the choice never sees the held-out fold.
    """
    nested = [np.full(y.size, np.nan) for _ in splits_all]
    chosen: List[str] = []
    total = len(splits_all) * cfg.n_splits * len(candidates) * cfg.inner_splits
    done = 0
    for r, splits in enumerate(splits_all):
        for k, (tr, te) in enumerate(splits):
            X_tr, y_tr = X.iloc[tr], y[tr]
            g_tr = None if groups is None else groups[tr]
            n_inner = cfg.inner_splits if g_tr is None else min(cfg.inner_splits, len(np.unique(g_tr)))
            inner = make_splits(y_tr, n_inner, cfg.seed + 1000 * (r + 1) + k, g_tr)
            scores: Dict[str, float] = {}
            for m in candidates:
                proto = _seeded(protos[m], cfg.seed + r)
                errors = []
                for i, (itr, ite) in enumerate(inner):
                    _check(should_stop)
                    say("select", start + (MAIN_SHARE - start) * done / total,
                        f"Nested selection: repeat {r + 1}/{cfg.n_repeats}, fold {k + 1}/{cfg.n_splits}, {zoo.MODELS[m].label}")
                    pipe, _, _ = _fit(proto, X_tr, y_tr, itr)
                    errors.append(np.abs(pipe.predict(X_tr.iloc[ite]) - y_tr[ite]))
                    done += 1
                scores[m] = float(np.mean(np.concatenate(errors)))
            winner = min(candidates, key=lambda m: scores[m])   # ties go to the model listed first
            chosen.append(winner)
            nested[r][te] = oofs[winner][r][te]
    return nested, chosen


def _permuted_ages(y: np.ndarray, codes: Optional[np.ndarray], rng) -> np.ndarray:
    """Ages shuffled for the permutation test. With grouped rows, each group's mean age moves to another group and every row
    keeps its offset from that mean, so the shuffled data keep the grouping."""
    if codes is None:
        return rng.permutation(y)
    means = np.bincount(codes, weights=y) / np.bincount(codes)
    return rng.permutation(means)[codes] + (y - means[codes])


def _nested_block(y: np.ndarray, nested: List[np.ndarray], base_oofs: List[np.ndarray], chosen: List[str],
                  candidates: List[str], best_mae: float, cfg: ValidationConfig,
                  codes: Optional[np.ndarray] = None) -> Dict[str, Any]:
    per_rep = [st.basic_metrics(y, o) for o in nested]
    base_mae = [float(np.mean(np.abs(b - y))) for b in base_oofs]
    metrics = {k: _mean_sd([pm[k] for pm in per_rep]) for k in ("mae", "rmse", "r2", "pearson_r", "calibration_slope")}
    metrics["skill"] = _mean_sd([st.skill_score(pm["mae"], b) for pm, b in zip(per_rep, base_mae)])
    for k, v in _bootstrap_ci(y, nested, base_oofs, cfg.n_bootstrap, cfg.seed + 211, codes=codes).items():
        if k in metrics:
            metrics[k]["ci95"] = v
    return {
        "candidates": candidates, "inner_splits": cfg.inner_splits, "metrics": metrics,
        "selected_counts": {m: chosen.count(m) for m in candidates}, "n_choices": len(chosen),
        "optimism_mae": metrics["mae"]["mean"] - best_mae,
        "note": "The model is chosen by inner cross-validation inside every training fold and scored on the untouched fold, so this "
                "estimates the error of the whole procedure 'pick the best model, then use it', without the optimism of picking the "
                "winner from the reported errors. Permutation, stress and ablation runs use the best model, not this procedure.",
    }


def _cv_once(proto, X: pd.DataFrame, y: np.ndarray, splits) -> np.ndarray:
    oof = np.full(y.size, np.nan)
    for tr, te in splits:
        pipe, _, _ = _fit(proto, X, y, tr)
        oof[te] = pipe.predict(X.iloc[te])
    return oof


def _one_permutation(proto, X: pd.DataFrame, yp: np.ndarray, n_splits: int, seed: int, groups) -> Tuple[float, float, float]:
    """The whole protocol (screening, tuning, fitting) on shuffled ages; returns MAE, skill against the mean-age baseline, R2.

    Everything it needs comes in as arguments and every random choice is fixed by ``seed`` and ``proto``'s own random state,
    so the result does not depend on which process runs it or in what order.
    """
    splits_b = make_splits(yp, n_splits, seed, groups)
    oof_b = _cv_once(proto, X, yp, splits_b)
    base_b = np.empty(yp.size)
    for tr, te in splits_b:
        base_b[te] = yp[tr].mean()
    mae_b = float(np.mean(np.abs(oof_b - yp)))
    return mae_b, st.skill_score(mae_b, float(np.mean(np.abs(base_b - yp)))), st.basic_metrics(yp, oof_b)["r2"]


def resolve_permutation_workers(requested: Optional[int], n_tasks: int) -> int:
    """How many processes to use: what was asked for, else the CPU count capped at 8, never more than there are tasks."""
    if requested is not None:
        w = int(requested)
    else:
        w = min(os.cpu_count() or 1, 8)
    return max(1, min(w, max(1, n_tasks)))


def _check(stop: Optional[Callable[[], bool]]) -> None:
    if stop is not None and stop():
        raise RunCancelled("Validation cancelled.")


def environment_info() -> Dict[str, Any]:
    import scipy
    import sklearn
    return {"bioage": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "cpu_count": os.cpu_count()}


# --------------------------------------------------------------------------------------------- main entry
def run_validation(ds, cfg: Optional[ValidationConfig] = None, *, progress: Optional[ProgressFn] = None,
                   should_stop: Optional[Callable[[], bool]] = None) -> ValidationResult:
    cfg = (cfg or ValidationConfig()).validate()
    t_start = time.perf_counter()
    say = progress or (lambda stage, frac, msg: None)

    if cfg.outcome and ds.outcomes is None:
        raise ValueError("This dataset has no follow-up to test the age gaps against. For an NHANES dataset link it first "
                         f"(`bioage outcomes {ds.id}`); for your own data, import it with follow-up and event columns.")
    audit = audit_dataset(ds, n_splits=cfg.n_splits, group_column=cfg.group_column)
    if not audit["ok"]:
        raise ValidationBlocked(audit)

    requested = list(cfg.models) if cfg.models else zoo.default_models(ds.modality)
    unknown = [m for m in requested if m not in zoo.MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Known: {sorted(zoo.MODELS)}")
    unavailable = [m for m in requested if not zoo.MODELS[m].available()]
    if unavailable:
        raise RuntimeError(f"Model(s) not available in this environment: {unavailable}")
    model_ids = ["mean"] + [m for m in dict.fromkeys(requested) if m != "mean"]

    X, y_ser = ds.X, ds.y
    y = y_ser.to_numpy(dtype=float)
    n, p = X.shape
    groups = ds.meta[cfg.group_column].to_numpy() if cfg.group_column else None
    codes = st.group_codes(groups)     # None unless some rows share a group
    prep_kw = {**zoo.default_prep_kwargs(ds.modality, X.columns), **cfg.prep_overrides}
    if "log_columns" in prep_kw:
        prep_kw["log_columns"] = tuple(prep_kw["log_columns"])

    splits_all = [make_splits(y, cfg.n_splits, cfg.seed + r, groups) for r in range(cfg.n_repeats)]
    base_oofs: List[np.ndarray] = []
    for splits in splits_all:
        b = np.empty(n)
        for tr, te in splits:
            b[te] = y[tr].mean()
        base_oofs.append(b)

    oofs: Dict[str, List[np.ndarray]] = {m: [] for m in model_ids}
    fold_rows: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_ids}
    coefs: Dict[str, List[np.ndarray]] = {m: [] for m in model_ids}
    importances: Dict[str, List[np.ndarray]] = {m: [] for m in model_ids}
    stress_pool: Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]] = {m: {} for m in model_ids}
    prep_summary: Dict[str, Any] = {}
    do_perm_importance = p <= 60

    total_steps = len(model_ids) * cfg.n_repeats * cfg.n_splits
    candidates = [m for m in model_ids if m != "mean"]
    # the inner cross-validation of nested selection needs two groups or more in every training fold
    few_groups = groups is not None and any(len(np.unique(groups[tr])) < 2 for splits in splits_all for tr, _ in splits)
    will_nest = bool(cfg.nested_selection and len(candidates) >= 2 and not few_groups)
    inner_fits = len(candidates) * cfg.n_repeats * cfg.n_splits * cfg.inner_splits if will_nest else 0
    main_end = MAIN_SHARE * total_steps / (total_steps + inner_fits)
    protos = {m: zoo.build_pipeline(m, seed=cfg.seed, n_jobs=cfg.n_jobs, prep_kwargs=prep_kw) for m in model_ids}
    step = 0
    for m in model_ids:
        for r, splits in enumerate(splits_all):
            proto_r = _seeded(protos[m], cfg.seed + r)
            oof = np.full(n, np.nan)
            for k, (tr, te) in enumerate(splits):
                _check(should_stop)
                say("validate", main_end * step / total_steps, f"{zoo.MODELS[m].label}: repeat {r + 1}/{cfg.n_repeats}, fold {k + 1}/{cfg.n_splits}")
                pipe, secs, n_conv = _fit(proto_r, X, y, tr)
                pred = pipe.predict(X.iloc[te])
                oof[te] = pred
                fold_rows[m].append({
                    "repeat": r, "fold": k, "n_train": int(tr.size), "n_test": int(te.size),
                    "mae": float(np.mean(np.abs(pred - y[te]))),
                    "baseline_mae": float(np.mean(np.abs(base_oofs[r][te] - y[te]))),
                    "fit_seconds": round(secs, 4), "convergence_warnings": int(n_conv),
                    "hyperparameters": _hyper(pipe.named_steps["model"]),
                })
                if r == 0 and k == 0 and m not in prep_summary:
                    prep_summary[m] = pipe.named_steps["prep"].describe()
                c = _coef_full(pipe, p)
                if c is not None:
                    coefs[m].append(c)
                if r == 0 and m != "mean":
                    rng = np.random.default_rng(cfg.seed * 1009 + 17 * k)
                    if do_perm_importance:
                        importances[m].append(_fold_permutation_importance(pipe, X.iloc[te], y[te], rng))
                    if cfg.stress:
                        sd = X.iloc[tr].std(ddof=0).to_numpy(dtype=float)
                        for cond, pr in _stress(pipe, X.iloc[te], sd, rng).items():
                            stress_pool[m].setdefault(cond, []).append((y[te], pr))
                step += 1
            if np.isnan(oof).any():
                raise RuntimeError("Internal error: some samples were never predicted out-of-fold.")
            oofs[m].append(oof)

    nested_oofs, chosen = None, []
    if will_nest:
        nested_oofs, chosen = _nested_selection(X, y, groups, splits_all, candidates, protos, oofs, cfg, say, main_end, should_stop)

    say("summarise", 0.9, "Summarising results")
    models_out: Dict[str, Any] = {}
    pred_mean: Dict[str, np.ndarray] = {}
    pred_sd: Dict[str, np.ndarray] = {}
    covered: Dict[str, np.ndarray] = {}
    for m in model_ids:
        per_rep = [st.basic_metrics(y, o) for o in oofs[m]]
        base_mae_rep = [float(np.mean(np.abs(b - y))) for b in base_oofs]
        mae_rep = [pm["mae"] for pm in per_rep]
        skill_rep = [st.skill_score(a, b) for a, b in zip(mae_rep, base_mae_rep)]
        metrics = {k: _mean_sd([pm[k] for pm in per_rep]) for k in METRICS}
        metrics["skill"] = _mean_sd(skill_rep)
        ci = _bootstrap_ci(y, oofs[m], base_oofs, cfg.n_bootstrap, cfg.seed + 101, codes=codes)
        for k, v in ci.items():
            if k in metrics:
                metrics[k]["ci95"] = v
        pm = np.mean(np.stack(oofs[m]), axis=0)
        ps = np.std(np.stack(oofs[m]), axis=0, ddof=1) if cfg.n_repeats > 1 else np.zeros(n)
        pred_mean[m], pred_sd[m] = pm, ps
        edges = list(np.linspace(np.floor(y.min()), np.ceil(y.max()), 7))
        hyper = [f["hyperparameters"] for f in fold_rows[m] if f["hyperparameters"]]
        hyper_summary = {k: {"median": float(np.median([h[k] for h in hyper if k in h])),
                             "min": float(np.min([h[k] for h in hyper if k in h])),
                             "max": float(np.max([h[k] for h in hyper if k in h]))}
                         for k in {k for h in hyper for k in h}}
        conformal = None
        if m != "mean":
            conformal, covered[m] = _conformal_block(y, oofs[m], splits_all, cfg.conformal_alpha)
        models_out[m] = {
            "label": zoo.MODELS[m].label, "family": zoo.MODELS[m].family,
            "metrics": metrics,
            "baseline_mae": _mean_sd(base_mae_rep),
            "fold_mae": [f["mae"] for f in fold_rows[m]],
            "binned_errors": st.binned_errors(y, pm, edges),
            "conformal": conformal,
            "hyperparameters": hyper_summary,
            "fit_seconds_mean": float(np.mean([f["fit_seconds"] for f in fold_rows[m]])),
            "convergence_warnings": int(sum(f["convergence_warnings"] for f in fold_rows[m])),
            "preprocessing": prep_summary.get(m),
        }

    contenders = [m for m in model_ids if m != "mean"]
    ranking = sorted(contenders, key=lambda m: models_out[m]["metrics"]["mae"]["mean"]) if contenders else ["mean"]
    best = ranking[0]

    # paired comparisons against the best model: Nadeau-Bengio corrected t-test on fold MAEs + descriptive Wilcoxon
    comparisons = []
    ratio = 1.0 / (cfg.n_splits - 1)
    for m in model_ids:
        if m == best:
            continue
        diffs = np.array([a["mae"] - b["mae"] for a, b in zip(fold_rows[best], fold_rows[m])])
        entry: Dict[str, Any] = {"best": best, "other": m}
        try:
            entry["corrected_t_test"] = st.corrected_resampled_ttest(diffs, ratio) if diffs.size >= 3 else None
            entry["paired_oof"] = st.paired_comparison(y, pred_mean[best], pred_mean[m], seed=cfg.seed, groups=codes)
        except ValueError:
            entry["paired_oof"] = None
        comparisons.append(entry)
    # Holm: the best model is compared with every other one, so the p values of that family are adjusted together
    for key, field_name in (("corrected_t_test", "p_value"), ("paired_oof", "wilcoxon_p")):
        rows = [c[key] for c in comparisons if c.get(key)]
        for row, adjusted in zip(rows, st.holm_adjust([row[field_name] for row in rows])):
            row[f"{field_name}_holm"] = adjusted

    nested = None
    if nested_oofs is not None:
        nested = _nested_block(y, nested_oofs, base_oofs, chosen, candidates, models_out[best]["metrics"]["mae"]["mean"], cfg,
                               codes=codes)
    elif len(candidates) >= 2 and cfg.nested_selection:
        nested = {"skipped": "Nested selection needs at least two groups in every training fold, and this run has too few groups."}
    elif len(candidates) >= 2:
        nested = {"skipped": "Nested selection was turned off for this run."}
    else:
        nested = {"skipped": "Only one model besides the baseline was run, so there was nothing to select."}

    subgroups = None
    if contenders:
        subgroups = subgroup_mod.analyse(ds.meta, y, pred_mean[best], np.mean(np.stack(base_oofs), axis=0),
                                         covered=covered.get(best), n_boot=min(cfg.n_bootstrap, 500), seed=cfg.seed, groups=codes)
        subgroups.update(model=best, label=models_out[best]["label"], target_coverage=1.0 - cfg.conformal_alpha)

    # reference clocks (fixed published formulas; nothing is trained on this data)
    clocks_out: List[Dict[str, Any]] = []
    clock_cols: Dict[str, pd.Series] = {}
    if cfg.reference_clocks:
        from bioage.benchmarks import clocks as ck
        for row in ck.clock_status(ds):
            if row["state"] in ("not_applicable", "not_supported"):
                continue  # the clock is simply not about this kind of data
            if row["state"] != "ready":
                # applicable but cannot run: say so in the report instead of leaving the clock out silently
                clocks_out.append({"clock": row["id"], "name": row["name"], "skipped": row["detail"], "state": row["state"], "action": row["action"]})
                continue
            try:
                res = ck.evaluate_clock(row["id"], ds)
            except ck.ClockUnavailable as exc:
                clocks_out.append({"clock": row["id"], "skipped": str(exc)})
                continue
            preds = pd.Series({d["sample_id"]: d["predicted"] for d in res["predictions"]})
            ok = preds.index
            res = {k: v for k, v in res.items() if k != "predictions"}
            if cfg.n_bootstrap > 0:
                ci_c = st.bootstrap_ci(y_ser.loc[ok], preds, metrics=("mae", "rmse", "r2", "pearson_r"), n_boot=min(cfg.n_bootstrap, 500),
                                       seed=cfg.seed, groups=None if codes is None else codes[X.index.get_indexer(ok)])
                res["ci95"] = {k: list(v) for k, v in ci_c.items()}
            clocks_out.append(res)
            clock_cols[res["clock"]] = preds.reindex(X.index)

    # follow-up: the gaps of the trained models (out-of-fold) and of the reference clocks, tested against death
    outcome_result = None
    if cfg.outcome:
        say("outcomes", 0.9, "Testing the age gaps against follow-up")
        predictions: Dict[str, Any] = {m: pred_mean[m] for m in contenders}
        names = {m: models_out[m]["label"] for m in contenders}
        kinds: Dict[str, str] = {}
        for c in clocks_out:
            cid = c.get("clock")
            if cid in clock_cols:
                predictions[cid], names[cid], kinds[cid] = clock_cols[cid], c.get("name", cid), "reference"
        outcome_result = outcome_mod.analyse(ds, predictions, labels=names, kinds=kinds, n_boot=cfg.n_bootstrap, seed=cfg.seed,
                                             group_column=cfg.group_column)

    # Progress milestones follow the order in which the stages run, so that a progress bar never moves backwards: the
    # cross-validation and nested selection take the first 0.85, the summary and follow-up bring it to 0.90, the permutation test
    # runs up to 0.95 (up to 0.99 when no ablation follows it) and the ablation takes what is left before 1.0 at the very end.
    will_ablate = bool(cfg.ablation and contenders)
    perm_end = 0.95 if will_ablate else 0.99

    # permutation null for the best model
    permutation = None
    if cfg.permutation_runs > 0 and contenders:
        rng = np.random.default_rng(cfg.seed + 7)
        # drawn up front: the same shuffles for any worker count
        perms = [_permuted_ages(y, codes, rng) for _ in range(cfg.permutation_runs)]
        workers = resolve_permutation_workers(cfg.permutation_workers, cfg.permutation_runs)
        # With several processes each model runs single-threaded, so that the processes do not fight over the CPUs.
        proto = zoo.build_pipeline(best, seed=cfg.seed, n_jobs=(1 if workers > 1 else cfg.n_jobs), prep_kwargs=prep_kw)
        null_mae, null_skill, null_r2 = [], [], []

        def _take(b: int, res: Tuple[float, float, float]) -> None:
            _check(should_stop)
            say("permutation", 0.9 + (perm_end - 0.9) * (b + 1) / cfg.permutation_runs, f"Label-permutation run {b + 1}/{cfg.permutation_runs}")
            null_mae.append(res[0])
            null_skill.append(res[1])
            null_r2.append(res[2])

        if workers == 1:
            for b in range(cfg.permutation_runs):
                _check(should_stop)
                _take(b, _one_permutation(proto, X, perms[b], cfg.n_splits, cfg.seed + 500 + b, groups))
        else:
            from joblib import Parallel, delayed
            jobs = (delayed(_one_permutation)(proto, X, perms[b], cfg.n_splits, cfg.seed + 500 + b, groups)
                    for b in range(cfg.permutation_runs))
            with warnings.catch_warnings():
                # joblib warns when a cancelled run abandons queued tasks; that is exactly what cancelling means here.
                warnings.filterwarnings("ignore", message=".*tasks have been successfully executed.*", category=UserWarning)
                with Parallel(n_jobs=workers, backend="loky", return_as="generator") as parallel:
                    for b, res in enumerate(parallel(jobs)):   # results arrive in order, as they finish
                        _take(b, res)
        obs_mae = float(np.mean(np.abs(oofs[best][0] - y)))
        permutation = {
            "model": best, "n_permutations": cfg.permutation_runs, "observed_mae": obs_mae,
            "null_mae_mean": float(np.mean(null_mae)), "null_mae_min": float(np.min(null_mae)),
            "null_skill_mean": float(np.mean(null_skill)), "null_skill_max": float(np.max(null_skill)),
            "null_r2_mean": float(np.nanmean(null_r2)),
            "p_value": float((1 + np.sum(np.asarray(null_mae) <= obs_mae)) / (cfg.permutation_runs + 1)),
            "min_possible_p": float(1 / (cfg.permutation_runs + 1)),
            "interpretation": "Ages were shuffled across samples and the entire protocol (screening, tuning, fitting) was rerun. "
                              "A leak-free pipeline falls back to the baseline (null skill near 0 or below).",
        }

    stress = None
    if cfg.stress:
        stress = {}
        for m in contenders:
            clean = float(np.mean(np.abs(np.concatenate([oofs[m][0][te] for _, te in splits_all[0]]) - np.concatenate([y[te] for _, te in splits_all[0]]))))
            conds = {}
            for cond, parts in stress_pool[m].items():
                yy = np.concatenate([a for a, _ in parts])
                pp = np.concatenate([b for _, b in parts])
                conds[cond] = float(np.mean(np.abs(pp - yy)))
            stress[m] = {"clean_mae": clean, "conditions": conds,
                         "noise_unit": "added Gaussian noise, in training-set SDs per feature",
                         "missing_unit": "fraction of test entries removed completely at random, then median-imputed"}

    importance = _summarise_importance(X.columns, contenders, importances, coefs, models_out, ds)

    def ablation_say(stage: str, frac: float, msg: str) -> None:
        say(stage, perm_end + (0.99 - perm_end) * frac, msg)

    ablation = _run_ablation(ds, best, prep_kw, splits_all[0], cfg, models_out, ablation_say, should_stop) if will_ablate else None

    oof_table = pd.DataFrame({"chronological_age": y}, index=X.index)
    for m in model_ids:
        oof_table[f"{m}__pred"] = pred_mean[m]
        if cfg.n_repeats > 1:
            oof_table[f"{m}__pred_sd"] = pred_sd[m]
        if m != "mean":
            oof_table[f"{m}__resid_accel"] = st.residual_acceleration(y, pred_mean[m])
    for cid, s in clock_cols.items():
        oof_table[f"{cid}__pred"] = s
    if nested_oofs is not None:
        oof_table["nested_selection__pred"] = np.mean(np.stack(nested_oofs), axis=0)
    for c in ds.meta.columns:
        if c in ("sex", "cycle", "true_age_acceleration", "smoker", "batch"):
            oof_table[f"meta__{c}"] = ds.meta[c].to_numpy()

    say("done", 1.0, "Validation complete")
    report = {
        "schema": "bioage-validation/2",
        "protocol": {
            "config": cfg.to_dict(),
            "splitting": f"{cfg.n_repeats} x {cfg.n_splits}-fold, stratified on age quantile bins"
                         + (f", grouped by '{cfg.group_column}'" if cfg.group_column else ""),
            "preprocessing": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in prep_kw.items()},
                              "scope": "refitted inside every training fold"},
            "tuning": "inner cross-validation on each training fold only",
            "baseline": "training-fold mean age, evaluated on the same held-out folds",
            "uncertainty": f"CIs are percentile bootstraps over {'samples' if codes is None else 'whole groups'} of the evaluation set "
                           "(optimistic: they ignore retraining variance)",
        },
        "dataset": {k: v for k, v in ds.summary().items() if k != "description"} | {
            "provenance": ds.provenance.to_dict(), "feature_units": ds.feature_units},
        "audit": audit,
        "models": models_out, "ranking": ranking, "best_model": best, "comparisons": comparisons,
        "nested_selection": nested, "subgroups": subgroups, "outcomes": outcome_result,
        "reference_clocks": clocks_out, "permutation": permutation, "stress": stress, "importance": importance,
        "ablation": ablation, "environment": environment_info(),
        "timing_seconds": round(time.perf_counter() - t_start, 2),
    }
    linear = {m: np.mean(np.stack(c), axis=0) for m, c in coefs.items() if c}
    return ValidationResult(report=st.to_jsonable(report), oof=oof_table, best_model=best, splits=splits_all, linear_coefs=linear)


def _summarise_importance(columns, contenders, importances, coefs, models_out, ds, top: int = 50) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cols = np.asarray(list(columns), dtype=object)
    for m in contenders:
        if coefs[m]:
            C = np.stack(coefs[m])
            freq = (C != 0).mean(axis=0)
            mean_abs = np.abs(C).mean(axis=0)
            sign = np.where((np.sign(C) == np.sign(C.mean(axis=0))).mean(axis=0) >= 0.8, np.sign(C.mean(axis=0)), 0.0)
            order = np.argsort(-mean_abs, kind="stable")[:top]
            out[m] = {"method": "standardised coefficient magnitude across folds",
                      "unit": "years of predicted age per 1 SD of the feature (training-fold scale)",
                      "features": [{"name": str(cols[j]), "importance": float(mean_abs[j]), "selection_frequency": float(freq[j]),
                                    "sign": float(sign[j])} for j in order if mean_abs[j] > 0]}
        elif importances[m]:
            D = np.stack(importances[m])
            mean, sd = D.mean(axis=0), D.std(axis=0, ddof=1) if D.shape[0] > 1 else np.zeros(D.shape[1])
            order = np.argsort(-mean, kind="stable")[:top]
            out[m] = {"method": "held-out permutation importance (increase in MAE when a feature is shuffled)",
                      "unit": "years of MAE",
                      "features": [{"name": str(cols[j]), "importance": float(mean[j]), "sd_folds": float(sd[j])} for j in order]}
        else:
            out[m] = {"method": "not computed", "features": [],
                      "note": "Permutation importance is skipped for non-linear models with more than 60 features."}
    return out


def _run_ablation(ds, model_id, prep_kw, splits, cfg, models_out, say, should_stop) -> Dict[str, Any]:
    X, y = ds.X, ds.y.to_numpy(dtype=float)
    p = X.shape[1]
    groups = {g: [c for c in cols if c in X.columns] for g, cols in ds.feature_groups.items()}
    items: List[Tuple[str, List[str], str]] = []
    if p <= 25:
        items += [(c, [c], "feature") for c in X.columns]
    if len([g for g in groups if groups[g]]) > 1:
        items += [(g, cols, "group") for g, cols in groups.items() if cols and len(cols) < p]
    if not items:
        return {"model": model_id, "reference_mae": None, "rows": [],
                "skipped": f"Not run: this dataset has {p} features and no separate feature groups. Leave-one-feature-out ablation needs at most 25 features, or several named feature groups to leave out.",
                "note": ""}
    proto = zoo.build_pipeline(model_id, seed=cfg.seed, n_jobs=cfg.n_jobs, prep_kwargs=prep_kw)
    full = _cv_once(proto, X, y, splits)
    full_err = np.abs(full - y)
    rows = []
    for i, (name, cols, kind) in enumerate(items):
        _check(should_stop)
        say("ablation", i / len(items), f"Ablation: without {name}")   # 0 to 1 within this stage; the caller places it
        sub = X.drop(columns=cols)
        pk = dict(prep_kw)
        if "log_columns" in pk:
            pk["log_columns"] = tuple(c for c in pk["log_columns"] if c in sub.columns)
        proto_s = zoo.build_pipeline(model_id, seed=cfg.seed, n_jobs=cfg.n_jobs, prep_kwargs=pk)
        err = np.abs(_cv_once(proto_s, sub, y, splits) - y)
        d = err - full_err
        rng = np.random.default_rng(cfg.seed + i)
        boots = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(500)]
        rows.append({"name": name, "kind": kind, "n_removed": len(cols), "delta_mae": float(d.mean()),
                     "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]})
    rows.sort(key=lambda r: -r["delta_mae"])
    return {"model": model_id, "reference_mae": float(full_err.mean()), "rows": rows,
            "note": "delta_mae > 0 means the model is worse without the feature (same splits, single repeat)."}
