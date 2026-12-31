"""The Cox model, the concordance index and the proportional-hazards check, against independent references.

The references are a loop-by-loop partial likelihood written here (not the vectorised one in the package), numerical
optimisation and finite differences of it, the log-rank test written from its definition, the published analysis of the
6-mercaptopurine trial and simulations with a known hazard ratio.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize

from bioage.evaluation import survival as sv


# ------------------------------------------------------------------------------------------------ references
def brute_loglik(beta, time, event, X, efron=True):
    eta = X @ beta
    total = 0.0
    for u in np.unique(time[event == 1]):
        died = [j for j in range(len(time)) if time[j] == u and event[j] == 1]
        at_risk = [j for j in range(len(time)) if time[j] >= u]
        risk_sum = sum(np.exp(eta[j]) for j in at_risk)
        died_sum = sum(np.exp(eta[j]) for j in died)
        total += sum(eta[j] for j in died)
        for k in range(len(died)):
            share = k / len(died) if efron else 0.0
            total -= np.log(risk_sum - share * died_sum)
    return float(total)


def brute_concordance(time, event, risk):
    num = den = 0.0
    for i in range(len(time)):
        if not event[i]:
            continue
        for j in range(len(time)):
            if time[j] > time[i] or (time[j] == time[i] and not event[j]):
                den += 1
                num += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return num / den, den


def log_rank(time, event, group):
    """Mantel-Haenszel log-rank chi-square for two groups, from its definition."""
    observed = expected = variance = 0.0
    for u in np.unique(time[event == 1]):
        at_risk = time >= u
        n, n1 = at_risk.sum(), (at_risk & (group == 1)).sum()
        d = ((time == u) & (event == 1)).sum()
        d1 = ((time == u) & (event == 1) & (group == 1)).sum()
        observed += d1
        expected += d * n1 / n
        if n > 1:
            variance += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    return float((observed - expected) ** 2 / variance)


# Freireich et al., Blood 1963;21:699-716: weeks in remission; event = relapse (1) or censored (0).
SIX_MP = [(6, 1), (6, 1), (6, 1), (6, 0), (7, 1), (9, 0), (10, 1), (10, 0), (11, 0), (13, 1), (16, 1), (17, 0), (19, 0),
          (20, 0), (22, 1), (23, 1), (25, 0), (32, 0), (32, 0), (34, 0), (35, 0)]
PLACEBO = [(t, 1) for t in (1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23)]


def freireich():
    rows = [(t, e, 0.0) for t, e in SIX_MP] + [(t, e, 1.0) for t, e in PLACEBO]
    t, e, x = (np.array(c, dtype=float) for c in zip(*rows))
    return t, e, x


def random_survival(n=90, p=3, seed=0, rounding=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * [1.0, 3.0, 0.2][:p]
    t = rng.exponential(10.0 / np.exp(X @ np.array([0.5, -0.1, 1.5][:p])))
    c = rng.exponential(15.0, n)
    time = np.round(np.minimum(t, c), rounding)  # rounding makes ties
    return time, (t <= c).astype(float), X


# ================================================================================================= Cox model
class TestCox:
    @pytest.mark.parametrize("ties", ["efron", "breslow"])
    def test_likelihood_estimates_and_variance_match_the_brute_force(self, ties):
        time, event, X = random_survival(seed=4, rounding=0)          # many tied times
        assert len(np.unique(time[event == 1])) < event.sum()
        fit = sv.cox_ph(time, event, X, ties=ties)
        assert fit["converged"]
        efron = ties == "efron"
        assert fit["loglik_null"] == pytest.approx(brute_loglik(np.zeros(3), time, event, X, efron), abs=1e-8)
        coef = np.array(fit["coef"])
        assert fit["loglik"] == pytest.approx(brute_loglik(coef, time, event, X, efron), abs=1e-8)
        best = optimize.minimize(lambda b: -brute_loglik(b, time, event, X, efron), np.zeros(3), method="BFGS",
                                 options={"gtol": 1e-7})
        assert coef == pytest.approx(best.x, abs=1e-4)
        h = 1e-4
        hess = np.array([[(brute_loglik(coef + h * (a + b), time, event, X, efron) - brute_loglik(coef + h * (a - b), time, event, X, efron)
                           - brute_loglik(coef - h * (a - b), time, event, X, efron) + brute_loglik(coef - h * (a + b), time, event, X, efron))
                          / (4 * h * h) for b in np.eye(3)] for a in np.eye(3)])
        assert np.sqrt(np.diag(np.linalg.inv(-hess))) == pytest.approx(np.array(fit["se"]), rel=1e-3)

    def test_the_published_6mp_analysis_is_reproduced(self):
        time, event, x = freireich()
        efron = sv.cox_ph(time, event, x)
        breslow = sv.cox_ph(time, event, x, ties="breslow")
        assert efron["coef"][0] == pytest.approx(1.572, abs=5e-3) and efron["se"][0] == pytest.approx(0.412, abs=5e-3)
        assert breslow["coef"][0] == pytest.approx(1.509, abs=5e-3) and breslow["se"][0] == pytest.approx(0.410, abs=5e-3)
        assert efron["hr"][0] == pytest.approx(4.82, abs=0.03) and efron["ci95_hr"][0][0] < 4.82 < efron["ci95_hr"][0][1]
        assert log_rank(time, event, x) == pytest.approx(16.79, abs=0.01)

    def test_score_test_without_ties_is_the_log_rank_test(self):
        rng = np.random.default_rng(8)
        group = (rng.random(120) < 0.5).astype(float)
        time = rng.exponential(1.0 / (1.0 + group))
        event = (rng.random(120) < 0.7).astype(float)
        assert sv.cox_ph(time, event, group)["score_chi2"] == pytest.approx(log_rank(time, event, group), rel=1e-8)

    def test_recovers_a_planted_hazard_ratio_and_the_interval_covers_it(self):
        rng = np.random.default_rng(1)
        covered, estimates = 0, []
        for _ in range(200):
            x = rng.normal(size=300)
            t = rng.exponential(np.exp(-0.7 * x))
            c = rng.exponential(2.0, 300)
            fit = sv.cox_ph(np.minimum(t, c), (t <= c).astype(float), x)
            estimates.append(fit["coef"][0])
            covered += fit["ci95_hr"][0][0] <= np.exp(0.7) <= fit["ci95_hr"][0][1]
        assert np.mean(estimates) == pytest.approx(0.7, abs=0.03)
        assert 0.90 <= covered / 200 <= 0.99

    def test_scaling_a_covariate_scales_its_coefficient_and_nothing_else(self):
        time, event, X = random_survival(seed=2)
        a = sv.cox_ph(time, event, X)
        b = sv.cox_ph(time, event, X * [10.0, 1.0, 1.0] + [5.0, 0.0, 0.0])
        assert b["coef"][0] == pytest.approx(a["coef"][0] / 10.0, rel=1e-6)
        assert b["coef"][1:] == pytest.approx(a["coef"][1:], rel=1e-6)
        assert b["loglik"] == pytest.approx(a["loglik"], abs=1e-6) and b["wald_chi2"] == pytest.approx(a["wald_chi2"], rel=1e-6)

    def test_refuses_what_cannot_be_estimated_and_flags_what_has_no_maximum(self):
        t = np.arange(1.0, 11.0)
        e = np.ones(10)
        x = np.r_[np.ones(5), np.zeros(5)]
        with pytest.raises(ValueError, match="constant"):
            sv.cox_ph(t, e, np.ones(10))
        with pytest.raises(ValueError, match="No events"):
            sv.cox_ph(t, np.zeros(10), x)
        with pytest.raises(ValueError, match="negative"):
            sv.cox_ph(-t, e, x)
        with pytest.raises(ValueError, match="0 .censored. or 1"):
            sv.cox_ph(t, e * 2, x)
        with pytest.raises(ValueError, match="collinear"):
            sv.cox_ph(t, e, np.column_stack([x, x]))
        with pytest.raises(ValueError, match="finite"):
            sv.cox_ph(t, e, np.where(x > 0, np.nan, x))
        separated = sv.cox_ph(t, e, x)        # everyone with x = 1 dies before everyone with x = 0
        assert not separated["converged"]


# ============================================================================================ concordance
class TestConcordance:
    def test_matches_the_pair_by_pair_definition(self):
        time, event, X = random_survival(n=120, seed=5, rounding=0)
        risk = np.round(X @ [1.0, -0.2, 2.0], 1)                      # ties in the risk score as well
        expected, pairs = brute_concordance(time, event, risk)
        got = sv.concordance_index(time, event, risk)
        assert got["c"] == pytest.approx(expected, rel=1e-6) and got["n_pairs"] == pairs

    def test_difference_and_its_bootstrap(self):
        time, event, X = random_survival(n=200, seed=6)
        a, b = X[:, 1], X @ [0.5, -0.1, 1.5]
        res = sv.concordance_difference(time, event, a, b, n_boot=200, seed=3)
        assert res["c_a"] == pytest.approx(brute_concordance(time, event, a)[0], rel=1e-6)
        assert res["c_b"] == pytest.approx(brute_concordance(time, event, b)[0], rel=1e-6)
        lo, hi = res["ci95"]
        assert lo <= res["difference"] <= hi and lo > 0          # the true risk score clearly beats a noise covariate
        again = sv.concordance_difference(time, event, a, b, n_boot=200, seed=3)
        assert again == res

    def test_nothing_comparable_is_not_a_number(self):
        assert np.isnan(sv.concordance_index(np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([0.0, 1.0]))["c"])


# ================================================================================ proportional hazards
class TestProportionalHazards:
    def test_type_one_error_is_near_nominal_under_proportional_hazards(self):
        rng = np.random.default_rng(11)
        small = 0
        for _ in range(200):
            x = rng.normal(size=200)
            t = rng.exponential(np.exp(-0.5 * x))
            c = rng.exponential(2.0, 200)
            time, event = np.minimum(t, c), (t <= c).astype(float)
            small += sv.ph_test(time, event, x)["p"][0] < 0.05
        assert 0.01 <= small / 200 <= 0.10

    def test_detects_a_hazard_ratio_that_reverses(self):
        rng = np.random.default_rng(12)
        group = (rng.random(600) < 0.5).astype(float)
        # hazard 2.0 before t=0.5 and 0.25 after it for group 1, constant 0.8 for group 0
        e1 = rng.exponential(1.0, 600)
        t1 = np.where(e1 < 1.0, e1 / 2.0, 0.5 + (e1 - 1.0) / 0.25)
        time = np.where(group == 1, t1, rng.exponential(1.25, 600))
        event = np.ones(600)
        res = sv.ph_test(time, event, group)
        assert res["p"][0] < 1e-6 and res["global_p"] < 1e-6


# ================================================================================ fits that must not be trusted
def test_collinear_covariates_are_refused_however_the_rounding_falls():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        a, b = rng.normal(50, 10, 400), rng.normal(0, 1, 400)
        time, event = rng.exponential(10.0, 400), (rng.random(400) < 0.5).astype(float)
        two = np.where(a > 50, 1.1, -1.6)                               # two distinct values: the square adds nothing
        for X in ([a, 3 * a + 7], [a, b, a + b], [two, two ** 2]):
            with pytest.raises(ValueError, match="collinear"):
                sv.cox_ph(time, event, np.column_stack(X))


def test_an_exposure_group_without_events_is_not_reported_as_converged():
    rng = np.random.default_rng(0)
    x = np.zeros(2000)
    x[:20] = 1.0
    time = rng.exponential(10.0, 2000)
    event = (time < 10).astype(float)
    event[x == 1] = 0.0                                                  # the maximum lies at minus infinity
    assert not sv.cox_ph(time, event, x)["converged"]


# ================================================================================ rows that are not independent
@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_score_residuals_sum_to_the_gradient_of_the_partial_likelihood(ties):
    time, event, X = random_survival(n=80, seed=3, rounding=0)          # many tied times
    fit = sv.cox_ph(time, event, X, ties=ties)
    assert np.abs(sv.score_residuals(time, event, X, fit).sum(axis=0)).max() < 1e-6
    beta = np.array([0.3, -0.2, 0.5])                                    # away from the maximum the sum is the score there
    total = sv.score_residuals(time, event, X, {**fit, "coef": beta}).sum(axis=0)
    step = 1e-6
    numeric = [(brute_loglik(beta + d, time, event, X, ties == "efron") - brute_loglik(beta - d, time, event, X, ties == "efron"))
               / (2 * step) for d in np.eye(3) * step]
    np.testing.assert_allclose(total, numeric, rtol=1e-4)


def test_the_robust_error_matches_the_jackknife_over_clusters():
    rng = np.random.default_rng(11)
    clusters = np.repeat(np.arange(80), 4)
    x = np.repeat(rng.normal(size=80), 4) + rng.normal(0, 0.3, 320)
    frailty = np.repeat(rng.gamma(2.0, 0.5, 80), 4)                      # rows of a cluster share their risk
    time = rng.exponential(1.0 / (frailty * np.exp(0.5 * x)))
    event = (time < 2.0).astype(float)
    time = np.minimum(time, 2.0)
    fit = sv.cox_ph(time, event, x)
    robust = sv.cluster_robust_se(time, event, x, fit, clusters)[0]
    left_out = np.array([sv.cox_ph(time[clusters != g], event[clusters != g], x[clusters != g])["coef"][0] for g in range(80)])
    jackknife = np.sqrt(79 / 80 * np.sum((left_out - left_out.mean()) ** 2))
    assert robust == pytest.approx(jackknife, rel=0.1) and robust > fit["se"][0]


def test_copying_every_row_changes_the_plain_error_but_not_the_robust_one():
    time, event, X = random_survival(n=60, seed=2)
    ids = np.arange(60)
    fit = sv.cox_ph(time, event, X, ties="breslow")
    robust = sv.cluster_robust_se(time, event, X, fit, ids)
    copies = sv.cox_ph(np.tile(time, 3), np.tile(event, 3), np.tile(X, (3, 1)), ties="breslow")
    np.testing.assert_allclose(sv.cluster_robust_se(np.tile(time, 3), np.tile(event, 3), np.tile(X, (3, 1)), copies,
                                                    np.tile(ids, 3)), robust, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(copies["se"]) * np.sqrt(3), fit["se"], rtol=1e-6)


def test_the_concordance_does_not_depend_on_how_many_events_are_compared_at_once(monkeypatch):
    time, event, X = random_survival(n=150, seed=8, rounding=0)
    a, b = X[:, 0], X @ [1.0, 0.5, -0.5]
    whole = sv.concordance_difference(time, event, a, b, n_boot=60, seed=3)
    whole_clustered = sv.concordance_difference(time, event, a, b, n_boot=60, seed=3, clusters=np.arange(150) // 3)
    monkeypatch.setattr(sv, "_BLOCK_CELLS", 300)                         # two events per block
    assert sv.concordance_difference(time, event, a, b, n_boot=60, seed=3) == pytest.approx(whole)
    assert sv.concordance_difference(time, event, a, b, n_boot=60, seed=3, clusters=np.arange(150) // 3) == pytest.approx(whole_clustered)
    assert sv.concordance_index(time, event, a)["c"] == pytest.approx(brute_concordance(time, event, a)[0])
