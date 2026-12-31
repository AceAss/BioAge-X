"""Time-to-event methods for one question: does an age gap predict death?

The Cox proportional hazards model (Efron or Breslow handling of tied times), Harrell's concordance index and the
Grambsch-Therneau check of the proportional-hazards assumption, written on NumPy and SciPy so that the base installation
needs no survival package. The tests compare them with a loop-by-loop implementation of the same partial likelihood, with
finite-difference derivatives, with the log-rank test, with the published analysis of the 6-mercaptopurine leukaemia trial
(Freireich et al., Blood 1963) and with simulations that have a known hazard ratio.

Rows that are not independent (repeated examinations of one person) get the cluster-robust sandwich variance of Lin and Wei
(JASA 1989) and a bootstrap that draws whole clusters.

This is not a survival library: no strata, no weights, no time-varying covariates, right censoring only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sps

Z95 = float(sps.norm.ppf(0.975))
_MAX_STANDARDISED_COEF = 50.0  # beyond this log hazard ratio per SD the search has certainly run away
_COLLINEAR = 1e-10             # smallest over largest eigenvalue of the information at zero
_BLOCK_CELLS = 4_000_000       # events x subjects compared at once, which bounds the memory of the concordance
_MAX_BOOT_CELLS = 5e11         # events x subjects x replicates: larger problems get fewer bootstrap replicates (at least 100)


def _check(time, event, X) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=float).ravel()
    e = np.asarray(event, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if not (t.size == e.size == X.shape[0]):
        raise ValueError("time, event and covariates must have one row per subject.")
    if t.size < 2:
        raise ValueError("Need at least two subjects.")
    if not (np.isfinite(t).all() and np.isfinite(e).all() and np.isfinite(X).all()):
        raise ValueError("time, event and covariates must be finite (drop subjects with missing values first).")
    if (t < 0).any():
        raise ValueError("Follow-up times cannot be negative.")
    if not np.isin(e, (0.0, 1.0)).all():
        raise ValueError("event must be 0 (censored) or 1 (event).")
    return t, e.astype(bool), X


class _RiskSets:
    """Subjects sorted by time, with the positions of every distinct event time, so that risk-set sums are cumulative sums."""

    def __init__(self, t: np.ndarray, e: np.ndarray):
        self.order = np.argsort(t, kind="stable")
        ts, es = t[self.order], e[self.order]
        self.event_times = np.unique(ts[es])
        self.start = np.searchsorted(ts, self.event_times, side="left")     # first subject still at risk at each event time
        died = np.flatnonzero(es)                                          # positions of the events at each of these times
        self.tied = np.split(died, np.searchsorted(ts[died], self.event_times[1:], side="left"))


def _partial_likelihood(beta: np.ndarray, Z: np.ndarray, rs: _RiskSets, efron: bool):
    """Log partial likelihood, gradient and Hessian at ``beta`` for covariates ``Z`` given in time order."""
    n, p = Z.shape
    eta = Z @ beta
    eta = eta - eta.max()                      # the partial likelihood does not change, and exp() cannot overflow
    w = np.exp(eta)
    wz = w[:, None] * Z
    wzz = wz[:, :, None] * Z[:, None, :]
    # sums over everyone from each position to the end (the risk set of a time starts at its first position)
    c0 = np.cumsum(w[::-1])[::-1]
    c1 = np.cumsum(wz[::-1], axis=0)[::-1]
    c2 = np.cumsum(wzz[::-1], axis=0)[::-1]

    ll, grad, hess = 0.0, np.zeros(p), np.zeros((p, p))
    for start, ev in zip(rs.start, rs.tied):
        d = ev.size
        s0, s1, s2 = c0[start], c1[start], c2[start]
        ll += float(eta[ev].sum())
        grad += Z[ev].sum(axis=0)
        if efron and d > 1:
            f = np.arange(d) / d
            t0 = s0 - f * w[ev].sum()
            t1 = s1[None, :] - f[:, None] * wz[ev].sum(axis=0)
            t2 = s2[None, :, :] - f[:, None, None] * wzz[ev].sum(axis=0)
            ll -= float(np.log(t0).sum())
            mean = t1 / t0[:, None]
            grad -= mean.sum(axis=0)
            hess -= (t2 / t0[:, None, None]).sum(axis=0) - mean.T @ mean
        else:
            ll -= d * float(np.log(s0))
            mean = s1 / s0
            grad -= d * mean
            hess -= d * (s2 / s0 - np.outer(mean, mean))
    return ll, grad, hess


def cox_ph(time, event, X, *, ties: str = "efron", max_iter: int = 60, tol: float = 1e-10) -> Dict[str, Any]:
    """Fit a Cox model by Newton-Raphson with step halving. Returns plain numbers (no objects).

    ``X`` holds one covariate per column; constant or collinear columns are not estimable and raise. Coefficients are log hazard
    ratios per unit of each column. ``converged`` is False when the likelihood has no finite maximum (for example a covariate
    that separates events from non-events), and the other numbers of such a fit mean nothing.
    """
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be 'efron' or 'breslow'.")
    t, e, X = _check(time, event, X)
    n, p = X.shape
    if p == 0:
        raise ValueError("No covariates.")
    n_events = int(e.sum())
    if n_events == 0:
        raise ValueError("No events: a Cox model needs at least one.")
    mean, sd = X.mean(axis=0), X.std(axis=0)
    if (sd <= 1e-12 * (np.abs(mean) + 1.0)).any():
        raise ValueError("A covariate is constant, so its coefficient cannot be estimated.")
    rs = _RiskSets(t, e)
    Z = ((X - mean) / sd)[rs.order]
    efron = ties == "efron"

    beta = np.zeros(p)
    ll, grad, hess = _partial_likelihood(beta, Z, rs, efron)
    ll0, grad0, hess0 = ll, grad.copy(), hess.copy()
    eig = np.linalg.eigvalsh(-hess0)
    if not eig[0] > _COLLINEAR * max(eig[-1], 0.0):
        raise ValueError("The covariates are collinear, or one does not vary among the people at risk, so the model cannot be "
                         "estimated.")
    converged, stalled, it = False, 0, 0
    for it in range(1, max_iter + 1):
        try:
            step = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:                    # the information vanishes only when a coefficient runs away
            break
        for _ in range(40):                              # step halving: never accept a step that lowers the likelihood
            cand = beta + step
            ll_new, grad_new, hess_new = _partial_likelihood(cand, Z, rs, efron)
            if np.isfinite(ll_new) and ll_new >= ll - 1e-12:
                break
            step = step / 2.0
        else:
            break
        gain = ll_new - ll
        beta, ll, grad, hess = cand, ll_new, grad_new, hess_new
        if np.abs(beta).max() > _MAX_STANDARDISED_COEF:
            break
        if gain <= tol * (abs(ll) + tol) and np.abs(grad).max() < 1e-5 * max(1, n_events):
            # When the likelihood has no maximum, the gain and the gradient fade while the next Newton step stays large;
            # at a real maximum that step is tiny (R's coxph warns by the same criterion).
            if _step_is_small(hess, grad, beta):
                converged = True
                break
            stalled += 1
            if stalled >= 5:
                break

    try:
        var_z = np.linalg.inv(-hess)
    except np.linalg.LinAlgError:
        var_z, converged = np.linalg.pinv(-hess), False
    coef = beta / sd
    var = var_z / np.outer(sd, sd)
    se = np.sqrt(np.clip(np.diag(var), 0.0, None))
    z = np.divide(coef, se, out=np.zeros_like(coef), where=se > 0)
    lr = max(0.0, 2.0 * (ll - ll0))
    wald = float(beta @ (-hess) @ beta)
    score = float(grad0 @ np.linalg.solve(-hess0, grad0))
    with np.errstate(over="ignore"):                  # only a fit without a finite maximum can overflow here
        hr = np.exp(coef)
        ci = np.exp(np.column_stack([coef - Z95 * se, coef + Z95 * se]))
    return {
        "coef": coef.tolist(), "se": se.tolist(), "z": z.tolist(), "p": (2.0 * sps.norm.sf(np.abs(z))).tolist(),
        "hr": hr.tolist(), "ci95_hr": ci.tolist(),
        "var": var.tolist(), "loglik_null": float(ll0), "loglik": float(ll),
        "lr_chi2": float(lr), "lr_df": p, "lr_p": float(sps.chi2.sf(lr, p)),
        "wald_chi2": wald, "wald_p": float(sps.chi2.sf(wald, p)),
        "score_chi2": score, "score_p": float(sps.chi2.sf(score, p)),
        "n": n, "n_events": n_events, "iterations": it, "converged": bool(converged), "ties": ties,
        "means": mean.tolist(),
    }


def _step_is_small(hess: np.ndarray, grad: np.ndarray, beta: np.ndarray) -> bool:
    try:
        step = np.linalg.solve(-hess, grad)
    except np.linalg.LinAlgError:
        return False
    return bool((np.abs(step) <= 1e-5 * (1.0 + np.abs(beta))).all())


def score_residuals(time, event, X, fit: Dict[str, Any]) -> np.ndarray:
    """Each subject's share of the score at the fitted coefficients (Efron or Breslow, as fitted); the rows sum to the score."""
    t, e, X = _check(time, event, X)
    n, p = X.shape
    rs = _RiskSets(t, e)
    Xs = (X - np.asarray(fit["means"]))[rs.order]
    eta = Xs @ np.asarray(fit["coef"])
    w = np.exp(eta - eta.max())
    wx = w[:, None] * Xs
    c0 = np.cumsum(w[::-1])[::-1]
    c1 = np.cumsum(wx[::-1], axis=0)[::-1]
    efron = fit.get("ties", "efron") == "efron"
    hazard = np.zeros(rs.event_times.size)              # sum of 1/S0 over the deaths at each event time
    weighted = np.zeros((rs.event_times.size, p))       # and of the risk-set mean over S0
    resid = np.zeros((n, p))
    for j, (start, ev) in enumerate(zip(rs.start, rs.tied)):
        d = ev.size
        share = np.arange(d) / d if efron else np.zeros(d)
        s0 = c0[start] - share * w[ev].sum()
        means = (c1[start] - share[:, None] * wx[ev].sum(axis=0)) / s0[:, None]
        hazard[j] = np.sum(1.0 / s0)
        weighted[j] = np.sum(means / s0[:, None], axis=0)
        resid[ev] += Xs[ev] - means.mean(axis=0)
        # under Efron the tied deaths count only partly in the later steps of their own time
        resid[ev] += w[ev, None] * (Xs[ev] * np.sum(share / s0) - np.sum(share[:, None] * means / s0[:, None], axis=0))
    cum_hazard = np.concatenate([[0.0], np.cumsum(hazard)])
    cum_weighted = np.vstack([np.zeros(p), np.cumsum(weighted, axis=0)])
    seen = np.searchsorted(rs.event_times, t[rs.order], side="right")     # event times each subject was at risk for
    resid -= w[:, None] * (Xs * cum_hazard[seen][:, None] - cum_weighted[seen])
    out = np.empty_like(resid)
    out[rs.order] = resid
    return out


def cluster_robust_se(time, event, X, fit: Dict[str, Any], clusters) -> np.ndarray:
    """Sandwich standard errors with the rows of one cluster added together (R's ``coxph(..., cluster=)``)."""
    influence = score_residuals(time, event, X, fit) @ np.asarray(fit["var"])
    codes = np.unique(np.asarray(clusters), return_inverse=True)[1].ravel()
    if codes.size != influence.shape[0]:
        raise ValueError("clusters must have one value per subject.")
    totals = np.zeros((codes.max() + 1, influence.shape[1]))
    np.add.at(totals, codes, influence)
    return np.sqrt((totals ** 2).sum(axis=0))


def linear_predictor(fit: Dict[str, Any], X) -> np.ndarray:
    """Risk score (higher = higher hazard) of a fitted model, centred on the fitting data."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return (X - np.asarray(fit["means"])) @ np.asarray(fit["coef"])


# --------------------------------------------------------------------------------------------- concordance
def _blocks(events: np.ndarray, n: int):
    size = max(1, _BLOCK_CELLS // n)
    for start in range(0, events.size, size):
        yield events[start:start + size]


def _pairs(time: np.ndarray, event: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """For the events in ``rows``: which subjects are comparable with each (their order of death is known)."""
    at = time[rows][:, None]
    return ((time > at) | ((time == at) & ~event)).astype(np.float32)


def _agreement(comp: np.ndarray, risk: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """1 where the one who died first has the higher risk score, 0.5 where the scores are equal."""
    mine = risk[rows][:, None]
    return comp * ((mine > risk).astype(np.float32) + 0.5 * (mine == risk).astype(np.float32))


def concordance_index(time, event, risk) -> Dict[str, Any]:
    """Harrell's C: of the pairs whose order of death is known, the share in which the one who died first had the higher risk.

    A pair is comparable when the subject with the shorter follow-up had the event; a censored subject whose follow-up equals an
    event time counts as having outlived it. Two events at the same time are not comparable. 0.5 is chance.
    """
    t, e, _ = _check(time, event, np.asarray(risk, dtype=float))
    r = np.asarray(risk, dtype=float).ravel()
    n_pairs = agreeing = 0.0
    for rows in _blocks(np.flatnonzero(e), t.size):
        comp = _pairs(t, e, rows)
        n_pairs += float(comp.sum(dtype=np.float64))
        agreeing += float(_agreement(comp, r, rows).sum(dtype=np.float64))
    return {"c": agreeing / n_pairs if n_pairs else float("nan"), "n_pairs": int(n_pairs)}


def concordance_difference(time, event, risk_a, risk_b, *, n_boot: int = 500, seed: int = 0, clusters=None) -> Dict[str, Any]:
    """C of ``risk_b`` minus C of ``risk_a`` with a percentile bootstrap; the risk scores stay fixed.

    The bootstrap draws subjects, or whole clusters when ``clusters`` is given.
    """
    t, e, _ = _check(time, event, np.asarray(risk_a, dtype=float))
    ra, rb = np.asarray(risk_a, dtype=float).ravel(), np.asarray(risk_b, dtype=float).ravel()
    n, events = t.size, np.flatnonzero(e)
    codes = None if clusters is None else np.unique(np.asarray(clusters), return_inverse=True)[1].ravel()
    units = n if codes is None else int(codes.max()) + 1
    replicates = 0
    if n_boot > 0 and events.size:
        replicates = int(min(n_boot, max(100, _MAX_BOOT_CELLS // (events.size * n))))
    rng = np.random.default_rng(seed)
    weight = np.empty((replicates, n), dtype=np.float32)             # how often each subject is in each replicate
    for b in range(replicates):
        drawn = np.bincount(rng.integers(0, units, units), minlength=units)
        weight[b] = drawn if codes is None else drawn[codes]
    n_pairs = sum_a = sum_b = 0.0
    boot_pairs, boot_diff = np.zeros(replicates), np.zeros(replicates)
    for rows in _blocks(events, n):
        comp = _pairs(t, e, rows)
        agree_a, agree_b = _agreement(comp, ra, rows), _agreement(comp, rb, rows)
        n_pairs += float(comp.sum(dtype=np.float64))
        sum_a += float(agree_a.sum(dtype=np.float64))
        sum_b += float(agree_b.sum(dtype=np.float64))
        if replicates:
            mine = weight[:, rows].T.astype(np.float64)
            boot_pairs += (mine * (comp @ weight.T)).sum(axis=0)
            boot_diff += (mine * ((agree_b - agree_a) @ weight.T)).sum(axis=0)
    if not n_pairs:
        return {"c_a": float("nan"), "c_b": float("nan"), "difference": float("nan"), "ci95": None}
    c_a, c_b = sum_a / n_pairs, sum_b / n_pairs
    ci = None
    usable = boot_pairs > 0
    if usable.any():
        draws = boot_diff[usable] / boot_pairs[usable]
        ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    return {"c_a": c_a, "c_b": c_b, "difference": c_b - c_a, "ci95": ci, "replicates": replicates}


# ------------------------------------------------------------------------------- proportional hazards check
def _km_transform(t: np.ndarray, e: np.ndarray, times: np.ndarray) -> np.ndarray:
    """1 - S(t-), the Kaplan-Meier estimate just before each of ``times`` (all event times)."""
    ts = np.sort(t)
    uniq, counts = np.unique(t[e], return_counts=True)
    at_risk = t.size - np.searchsorted(ts, uniq, side="left")
    deaths = counts.astype(float)
    surv_after = np.cumprod(1.0 - deaths / at_risk)
    before = np.concatenate([[1.0], surv_after[:-1]])
    return 1.0 - before[np.searchsorted(uniq, times)]


def ph_test(time, event, X, fit: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Grambsch-Therneau score test of proportional hazards, in the approximate form of R's ``cox.zph`` before survival 3.0.

    Time is transformed to 1 minus the Kaplan-Meier survival estimate. A small p value for a covariate says that its hazard
    ratio changes over follow-up, so a single number summarises it badly. It has little power with few events.
    """
    t, e, X = _check(time, event, X)
    fit = fit or cox_ph(t, e.astype(float), X)
    beta = np.asarray(fit["coef"])
    V = np.asarray(fit["var"])
    efron = fit.get("ties", "efron") == "efron"
    rs = _RiskSets(t, e)
    Xs = (X - np.asarray(fit["means"]))[rs.order]
    eta = Xs @ beta
    w = np.exp(eta - eta.max())
    wx = w[:, None] * Xs
    c0 = np.cumsum(w[::-1])[::-1]
    c1 = np.cumsum(wx[::-1], axis=0)[::-1]
    resid: List[np.ndarray] = []
    at: List[float] = []
    for u, start, ev in zip(rs.event_times, rs.start, rs.tied):
        d = ev.size
        s0, s1 = c0[start], c1[start]
        if efron and d > 1:
            f = np.arange(d) / d
            mean = ((s1[None, :] - f[:, None] * wx[ev].sum(axis=0)) / (s0 - f * w[ev].sum())[:, None]).mean(axis=0)
        else:
            mean = s1 / s0
        for k in ev:
            resid.append(Xs[k] - mean)
            at.append(u)
    r = np.asarray(resid)
    g = _km_transform(t, e, np.asarray(at))
    xx = g - g.mean()
    sxx = float(xx @ xx)
    d_total = r.shape[0]
    p = X.shape[1]
    if sxx <= 0 or d_total < 3:
        return {"p": [None] * p, "chi2": [None] * p, "global_p": None, "global_chi2": None, "transform": "km"}
    u_vec = xx @ r
    scaled = u_vec @ V * d_total
    chi2 = scaled ** 2 / (np.diag(V) * d_total * sxx)
    glob = float(u_vec @ V @ u_vec) * d_total / sxx
    return {"p": [float(v) for v in sps.chi2.sf(chi2, 1)], "chi2": [float(v) for v in chi2],
            "global_p": float(sps.chi2.sf(glob, p)), "global_chi2": glob, "transform": "km"}
