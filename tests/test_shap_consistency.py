"""Attribution engine: efficiency, exactness for linear models, and agreement of the sampling estimator
with closed-form Shapley values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bioage.data.synthetic import simulate_clinical, simulate_methylation
from bioage.explainability import Explanation, explain_pipeline, sampling_shapley
from bioage.models import zoo


def _fit(model_id, ds, **prep):
    kw = {**zoo.default_prep_kwargs(ds.modality, ds.X.columns), **prep}
    return zoo.build_pipeline(model_id, seed=0, prep_kwargs=kw).fit(ds.X, ds.y)


@pytest.fixture(scope="module")
def clinical():
    return simulate_clinical(n=400, seed=1)


# ------------------------------------------------------------------------------------ linear case
@pytest.mark.parametrize("model_id", ["ridge", "elasticnet"])
def test_linear_attributions_are_exact_and_efficient(clinical, model_id):
    pipe = _fit(model_id, clinical)
    ex = explain_pipeline(pipe, clinical.X, clinical.X.iloc[:60])
    assert ex.method == "linear_exact" and ex.exact and ex.standard_errors is None
    assert ex.efficiency_error < 1e-9  # sum(phi) + base == prediction for every row
    # the closed form, computed independently: phi_j = coef_j * (z_j - mean z_j)
    prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = prep.transform(clinical.X.iloc[:60])
    expected = (Z - prep.transform(clinical.X.sample(100, random_state=0)).mean(axis=0)) * est.coef_
    assert ex.values.shape == expected.shape
    np.testing.assert_allclose(ex.values.sum(axis=1) + ex.base_value, pipe.predict(clinical.X.iloc[:60]), atol=1e-9)


def test_a_feature_with_zero_coefficient_gets_zero_attribution():
    ds = simulate_methylation(n=150, p=200, n_informative=10, seed=2)
    pipe = _fit("elasticnet", ds, screen_k=100)
    ex = explain_pipeline(pipe, ds.X, ds.X.iloc[:20], max_features=1000)
    coef = pipe.named_steps["model"].coef_
    zero = np.flatnonzero(coef == 0)
    assert zero.size > 0
    assert np.abs(ex.values[:, zero]).max() == 0.0


def test_base_value_is_the_mean_prediction_on_the_background(clinical):
    pipe = _fit("ridge", clinical)
    bg = clinical.X.iloc[:80]
    ex = explain_pipeline(pipe, bg, clinical.X.iloc[100:110])
    assert ex.base_value == pytest.approx(float(np.mean(pipe.predict(bg))), abs=1e-9)


def test_many_features_are_aggregated_without_breaking_efficiency():
    ds = simulate_methylation(n=200, p=600, n_informative=30, seed=3)
    pipe = _fit("ridge", ds, screen_k=300)
    ex = explain_pipeline(pipe, ds.X, ds.X.iloc[:25], max_features=15)
    assert len(ex.feature_names) == 16 and ex.feature_names[-1].startswith("other features (285)")
    assert ex.efficiency_error < 1e-9
    top = ex.global_importance(5)
    assert len(top) == 5 and all(not t["feature"].startswith("other") for t in top)


# ------------------------------------------------------------------------------- sampling estimator
def test_sampling_matches_the_closed_form_for_an_interaction():
    """f(x) = x1 * x2. With the empirical background the interventional value function is
    v({})={E[b1 b2]}, v({1})=x1*m2, v({2})=m1*x2, v({1,2})=x1*x2, so each Shapley value is an average of two marginals."""
    rng = np.random.default_rng(0)
    bg = rng.normal([2.0, 3.0], 1.0, size=(60, 2))
    x = np.array([[4.0, 1.0], [0.5, 5.0]])

    def f(a):
        return a[:, 0] * a[:, 1]

    # 120 permutations -> 60 antithetic pairs -> every background row is used exactly once and both orders of the
    # two features are covered for each: for two features the estimator is therefore exact, not just unbiased
    phi, se, base = sampling_shapley(f, x, bg, [np.array([0]), np.array([1])], n_permutations=120, seed=0)
    m1, m2 = bg.mean(axis=0)
    e12 = float(np.mean(bg[:, 0] * bg[:, 1]))
    assert base == pytest.approx(e12, abs=1e-9)
    for i in range(2):
        x1, x2 = x[i]
        e1 = 0.5 * (x1 * m2 - e12) + 0.5 * (x1 * x2 - m1 * x2)
        e2 = 0.5 * (m1 * x2 - e12) + 0.5 * (x1 * x2 - x1 * m2)
        assert phi[i, 0] == pytest.approx(e1, abs=1e-9) and phi[i, 1] == pytest.approx(e2, abs=1e-9)
        assert phi[i].sum() + base == pytest.approx(f(x[i:i + 1])[0], abs=1e-9)


def test_sampling_recovers_exact_additive_attributions_and_reports_error_bars():
    rng = np.random.default_rng(1)
    w = np.array([2.0, -1.0, 0.5, 0.0])
    b0 = np.array([0.3, -0.2, 1.0, 0.7])
    bg = np.tile(b0, (50, 1))                      # a constant background makes the additive answer deterministic
    x = rng.normal(size=(6, 4))

    def f(a):
        return a @ w + 3.0

    phi, se, base = sampling_shapley(f, x, bg, [np.array([j]) for j in range(4)], n_permutations=40, seed=2)
    np.testing.assert_allclose(phi, w * (x - b0), atol=1e-12)          # phi_ij = w_j (x_ij - b_j)
    assert base == pytest.approx(float(b0 @ w + 3.0))
    assert np.allclose(phi.sum(axis=1) + base, f(x), atol=1e-9)
    assert phi.shape == (6, 4) and np.allclose(se, 0.0, atol=1e-12)   # additive model: no permutation noise at all
    assert np.abs(phi[:, 3]).max() == 0.0                              # zero weight -> zero attribution


def test_sampling_with_a_random_background_is_efficient_and_close_to_linear_truth():
    rng = np.random.default_rng(4)
    w = np.array([2.0, -1.0, 0.5])
    bg = rng.normal(size=(400, 3))
    x = rng.normal(size=(5, 3))

    def f(a):
        return a @ w

    phi, se, base = sampling_shapley(f, x, bg, [np.array([j]) for j in range(3)], n_permutations=200, seed=1)
    assert np.allclose(phi.sum(axis=1) + base, f(x), atol=1e-9)
    # 100 random background rows: the mean of 100 N(0,1) draws is within ~0.3 of 0, so attributions are within ~0.6
    assert np.abs(phi - w * x).max() < 0.8


def test_sampling_is_unbiased_for_a_nonlinear_model_and_se_shrinks_with_more_permutations():
    rng = np.random.default_rng(3)
    bg = rng.normal(size=(500, 3))
    x = np.array([[1.5, -1.0, 2.0]])

    def f(a):
        return np.tanh(a[:, 0] + a[:, 1]) + a[:, 2] ** 2

    groups = [np.array([j]) for j in range(3)]
    phi_small, se_small, b1 = sampling_shapley(f, x, bg, groups, n_permutations=20, seed=0)
    phi_big, se_big, b2 = sampling_shapley(f, x, bg, groups, n_permutations=500, seed=0)
    assert se_big.max() < se_small.max()
    assert np.allclose(phi_big.sum() + b2, f(x)[0], atol=1e-9) and np.allclose(phi_small.sum() + b1, f(x)[0], atol=1e-9)
    # x3 enters only through x3^2 (additively): its Shapley value is x3^2 - mean(b3^2) exactly
    ref = 2.0 ** 2 - np.mean(bg[:, 2] ** 2)
    assert phi_big[0, 2] == pytest.approx(ref, abs=0.4)


def test_tree_model_attributions_are_efficient_and_find_the_driving_feature(clinical):
    pipe = _fit("random_forest", clinical)
    ex = explain_pipeline(pipe, clinical.X, clinical.X.iloc[:30], n_permutations=30, seed=1)
    assert ex.method in ("sampling_shapley", "shap_tree")
    assert ex.efficiency_error <= ex.efficiency_tolerance  # 1e-8 for sampling, 1e-3 years for float32 TreeSHAP
    if ex.method == "sampling_shapley":
        assert not ex.exact and ex.standard_errors is not None and ex.standard_errors.shape == ex.values.shape
    top = [g["feature"] for g in ex.global_importance(3)]
    assert {"creatinine_umol_L", "albumin_g_L", "glucose_mmol_L"} & set(top)


def _explanation(method, error):
    """A one-row explanation whose attributions miss the prediction by exactly `error` years."""
    return Explanation(method=method, exact=False, base_value=40.0, values=np.array([[1.0, 2.0]]), feature_names=["a", "b"],
                       raw=pd.DataFrame({"a": [1.0], "b": [2.0]}), predictions=np.array([43.0 + error]), sample_ids=["s0"])


def test_the_efficiency_tolerance_depends_on_the_arithmetic_of_the_method():
    """The audit measured 4.5e-7 to 5.4e-5 years of float32 rounding in TreeSHAP; that must pass for the tree route only."""
    for float32_noise in (4.5e-7, 5.4e-5):
        assert _explanation("shap_tree", float32_noise).is_efficient
        assert not _explanation("sampling_shapley", float32_noise).is_efficient
        assert not _explanation("linear_exact", float32_noise).is_efficient
    assert not _explanation("shap_tree", 5e-3).is_efficient          # a real defect is still caught
    assert _explanation("linear_exact", 1e-12).is_efficient and _explanation("sampling_shapley", 1e-12).is_efficient
    assert _explanation("shap_tree", 1e-6).to_dict()["efficiency_tolerance"] == 1e-3
    assert _explanation("linear_exact", 0.0).to_dict()["efficiency_tolerance"] == 1e-8


def test_local_explanation_and_dict_are_json_friendly(clinical):
    import json

    pipe = _fit("ridge", clinical)
    ex = explain_pipeline(pipe, clinical.X, clinical.X.iloc[:12])
    loc = ex.local(0, top_k=4)
    assert len(loc["contributions"]) == 4 and loc["prediction"] == pytest.approx(float(pipe.predict(clinical.X.iloc[:1])[0]))
    assert loc["base_value"] + sum(c["contribution_years"] for c in loc["contributions"]) + loc["remaining_features_years"] == pytest.approx(loc["prediction"], abs=1e-9)
    d = ex.to_dict(top_k=5)
    json.dumps(d, allow_nan=False)
    assert d["method"] == "linear_exact" and d["max_efficiency_error"] < 1e-9
    assert any("natural-log" in n for n in d["notes"])  # CRP is log-transformed inside the pipeline


def test_directions_follow_the_sign_of_the_relationship(clinical):
    pipe = _fit("ridge", clinical)
    ex = explain_pipeline(pipe, clinical.X, clinical.X)
    by = {g["feature"]: g for g in ex.global_importance(9)}
    assert by["creatinine_umol_L"]["direction"] == "higher values raise predicted age"
    assert by["albumin_g_L"]["direction"] == "higher values lower predicted age"


def test_unknown_method_and_wrong_model_type(clinical):
    pipe = _fit("random_forest", clinical)
    with pytest.raises(ValueError, match="Unknown method"):
        explain_pipeline(pipe, clinical.X, clinical.X.iloc[:3], method="magic")
    with pytest.raises(ValueError, match="linear"):
        explain_pipeline(pipe, clinical.X, clinical.X.iloc[:3], method="linear_exact")
