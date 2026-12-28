"""Reference clocks: PhenoAge against an independent implementation, DNAm clocks against planted truth."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from bioage import paths
from bioage.benchmarks import clocks as clocks_module
from bioage.benchmarks.clocks import (
    CLOCKS, ClockCoefficientError, ClockUnavailable, CoefficientTable, PHENOAGE_REFERENCE, PHENOAGE_TABLE1,
    check_units, clock_status, convert_units, evaluate_clock, horvath_anti_trafo, horvath_trafo, phenoage,
    predict_dnam,
)
from bioage.data.schema import KIND_SYNTHETIC, Dataset, Provenance
from bioage.data.synthetic import simulate_clinical, simulate_methylation

HEALTHY_40 = dict(albumin_g_L=45.0, creatinine_umol_L=70.0, glucose_mmol_L=5.0, crp_mg_dL=0.1,
                  lymphocyte_pct=30.0, mcv_fL=90.0, rdw_pct=13.0, alp_U_L=60.0, wbc_10e3_uL=6.0,
                  chronological_age=40.0)

# Weights as printed in Levine et al. 2018, Table 1 (ALP rounded to 0.0019 there).
LEVINE = {"albumin_g_L": -0.0336, "creatinine_umol_L": 0.0095, "glucose_mmol_L": 0.1953, "lncrp": 0.0954,
          "lymphocyte_pct": -0.0120, "mcv_fL": 0.0268, "rdw_pct": 0.3306, "alp_U_L": 0.00188,
          "wbc_10e3_uL": 0.0554, "age": 0.0804}


def naive_phenoage(row) -> float:
    """Textbook transcription of the paper's equations, deliberately sharing no code with the library."""
    xb = (-19.907 + LEVINE["albumin_g_L"] * row["albumin_g_L"] + LEVINE["creatinine_umol_L"] * row["creatinine_umol_L"]
          + LEVINE["glucose_mmol_L"] * row["glucose_mmol_L"] + LEVINE["lncrp"] * math.log(row["crp_mg_dL"])
          + LEVINE["lymphocyte_pct"] * row["lymphocyte_pct"] + LEVINE["mcv_fL"] * row["mcv_fL"]
          + LEVINE["rdw_pct"] * row["rdw_pct"] + LEVINE["alp_U_L"] * row["alp_U_L"]
          + LEVINE["wbc_10e3_uL"] * row["wbc_10e3_uL"] + LEVINE["age"] * row["chronological_age"])
    g = 0.0076927
    mortality = 1.0 - math.exp(-math.exp(xb) * (math.exp(120 * g) - 1.0) / g)
    return math.log(-0.00553 * math.log(1.0 - mortality)) / 0.090165 + 141.50225


# ------------------------------------------------------------------------------ PhenoAge
def test_phenoage_reference_example():
    out = phenoage(pd.DataFrame([HEALTHY_40]))
    assert out["linear_predictor"].iloc[0] == pytest.approx(-9.98617, abs=1e-4)
    assert out["mortality_score"].iloc[0] == pytest.approx(0.0090373, abs=1e-6)
    assert out["phenoage"].iloc[0] == pytest.approx(31.7100, abs=1e-3)
    assert out["phenoage_acceleration"].iloc[0] == pytest.approx(31.7100 - 40.0, abs=1e-3)


def test_phenoage_matches_independent_implementation_on_random_profiles():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "albumin_g_L": rng.normal(43, 3, n), "creatinine_umol_L": rng.normal(78, 14, n),
        "glucose_mmol_L": rng.normal(5.3, 0.8, n), "crp_mg_dL": np.exp(rng.normal(-1.6, 0.9, n)),
        "lymphocyte_pct": rng.normal(30, 7, n), "mcv_fL": rng.normal(90, 4, n), "rdw_pct": rng.normal(13.2, 0.9, n),
        "alp_U_L": rng.normal(70, 20, n).clip(20), "wbc_10e3_uL": rng.normal(6.5, 1.6, n).clip(2.5),
        "chronological_age": rng.uniform(20, 79, n),
    })
    ours = phenoage(df)["phenoage"].to_numpy()
    theirs = np.array([naive_phenoage(r) for r in df.to_dict("records")])
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_phenoage_is_finite_when_mortality_saturates():
    """The naive ln(-ln(1 - M)) form returns inf/NaN once M rounds to 1; the library form must not."""
    sick = dict(HEALTHY_40, albumin_g_L=22.0, creatinine_umol_L=350.0, glucose_mmol_L=22.0, crp_mg_dL=15.0,
                lymphocyte_pct=6.0, rdw_pct=20.0, wbc_10e3_uL=25.0, chronological_age=79.0)
    out = phenoage(pd.DataFrame([sick]))
    assert out["mortality_score"].iloc[0] == pytest.approx(1.0, abs=1e-9)
    assert np.isfinite(out["phenoage"].iloc[0])
    assert out["phenoage"].iloc[0] > 100  # very poor profile -> very old biological age


def test_phenoage_increases_with_chronological_age():
    df = pd.DataFrame([dict(HEALTHY_40, chronological_age=a) for a in range(25, 76, 5)])
    pa = phenoage(df)["phenoage"].to_numpy()
    assert np.all(np.diff(pa) > 0)
    # chronological age enters linearly with weight 0.0804: 1 year of age -> 0.0804/0.090165 years of PhenoAge
    assert np.diff(pa)[0] == pytest.approx(5 * 0.0804 / 0.090165, rel=1e-9)


def test_phenoage_nonpositive_crp_is_nan_not_clipped():
    df = pd.DataFrame([dict(HEALTHY_40, crp_mg_dL=0.0), dict(HEALTHY_40, crp_mg_dL=-1.0), HEALTHY_40])
    out = phenoage(df)
    assert out["phenoage"].isna().tolist() == [True, True, False]


def test_phenoage_missing_inputs_propagate_and_missing_columns_raise():
    df = pd.DataFrame([HEALTHY_40, dict(HEALTHY_40, rdw_pct=np.nan)])
    assert phenoage(df)["phenoage"].isna().tolist() == [False, True]
    with pytest.raises(ValueError, match="albumin_g_L"):
        phenoage(df.drop(columns="albumin_g_L"))


def test_table1_rounding_changes_phenoage_by_a_negligible_amount():
    df = pd.DataFrame([HEALTHY_40])
    diff = phenoage(df, PHENOAGE_TABLE1)["phenoage"].iloc[0] - phenoage(df, PHENOAGE_REFERENCE)["phenoage"].iloc[0]
    assert 0 < diff < 0.1  # 0.00002 x ALP 60 / 0.0902


def test_unit_conversion_and_unit_checks():
    conv = pd.DataFrame({"albumin_g_L": [4.3], "creatinine_umol_L": [0.9], "glucose_mmol_L": [100.0], "crp_mg_dL": [3.0]})
    out = convert_units(conv, {"albumin_g_L": "g/dL", "creatinine_umol_L": "mg/dL",
                               "glucose_mmol_L": "mg/dL", "crp_mg_dL": "mg/L"})
    assert out.iloc[0].to_dict() == pytest.approx({"albumin_g_L": 43.0, "creatinine_umol_L": 79.56,
                                                   "glucose_mmol_L": 5.55, "crp_mg_dL": 0.3})
    with pytest.raises(ValueError):
        convert_units(conv, {"albumin_g_L": "stone"})

    wrong = pd.DataFrame([dict(HEALTHY_40, albumin_g_L=4.5, creatinine_umol_L=0.9, glucose_mmol_L=95.0)])
    warns = check_units(wrong)
    assert len(warns) == 3
    assert all("unit" in w.lower() or "plausible" in w.lower() for w in warns)
    assert check_units(pd.DataFrame([HEALTHY_40])) == []


# ------------------------------------------------------------------------------ DNAm clocks
def _write_table(path, n, seed=0, intercept=None, ids=None, sep=",", header=("CpGmarker", "CoefficientTraining")):
    rng = np.random.default_rng(seed)
    ids = ids if ids is not None else [f"cg{100000 + i:08d}" for i in range(n)]
    rows = [(i, w) for i, w in zip(ids, rng.uniform(0.0, 2.0, len(ids)))]
    if intercept is not None:
        rows.insert(0, ("(Intercept)", intercept))
    pd.DataFrame(rows, columns=list(header)).to_csv(path, index=False, sep=sep)
    return path


def test_coefficient_table_reads_intercept_and_checks_size(tmp_path):
    p = _write_table(tmp_path / "ok.csv", 71, intercept=20.5)
    t = CoefficientTable.from_csv(p, name="Hannum", expected_n=71)
    assert len(t.weights) == 71 and t.intercept == 20.5 and len(t.sha256) == 64
    assert "assumed to be 0" not in " ".join(t.notes)

    with pytest.raises(ClockCoefficientError, match="expected 71"):
        CoefficientTable.from_csv(_write_table(tmp_path / "short.csv", 40), name="Hannum", expected_n=71)

    t0 = CoefficientTable.from_csv(_write_table(tmp_path / "noicpt.csv", 10), name="x")
    assert t0.intercept == 0.0 and any("intercept" in n for n in t0.notes)


def test_coefficient_table_rejects_malformed_files(tmp_path):
    dup = _write_table(tmp_path / "dup.csv", 3, ids=["cg1", "cg2", "cg1"])
    with pytest.raises(ClockCoefficientError, match="duplicated"):
        CoefficientTable.from_csv(dup, name="x")
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(bad, index=False)
    with pytest.raises(ClockCoefficientError, match="probe column"):
        CoefficientTable.from_csv(bad, name="x")
    (tmp_path / "empty.csv").write_text("")
    with pytest.raises(ClockCoefficientError):
        CoefficientTable.from_csv(tmp_path / "empty.csv", name="x")


def test_coefficient_table_autodetects_separator(tmp_path):
    p = _write_table(tmp_path / "tab.tsv", 12, sep="\t", header=("Probe", "Coef"))
    assert len(CoefficientTable.from_csv(p, name="x").weights) == 12
    p2 = _write_table(tmp_path / "semi.csv", 12, sep=";", header=("ID", "Weight"))
    assert len(CoefficientTable.from_csv(p2, name="x").weights) == 12


def test_horvath_transform_round_trip():
    age = np.array([0.0, 0.5, 5.0, 19.9, 20.0, 20.1, 45.0, 79.0, 100.0])
    np.testing.assert_allclose(horvath_anti_trafo(horvath_trafo(age)), age, atol=1e-10)
    assert horvath_trafo(np.array([20.0]))[0] == pytest.approx(0.0)


def _planted_methylation_dataset(n=150, n_probes=71, seed=2, include_extra=40):
    """Samples whose age IS the clock's output: a clock implementation that is right recovers it exactly."""
    rng = np.random.default_rng(seed)
    ids = [f"cg{100000 + i:08d}" for i in range(n_probes)]
    extra = [f"cg{900000 + i:08d}" for i in range(include_extra)]
    beta = pd.DataFrame(rng.uniform(0.05, 0.95, (n, n_probes + include_extra)), columns=ids + extra,
                        index=[f"S{i}" for i in range(n)])
    return ids, beta


def test_predict_dnam_identity_matches_manual_dot_product(tmp_path):
    ids, beta = _planted_methylation_dataset()
    t = CoefficientTable.from_csv(_write_table(tmp_path / "c.csv", 71, intercept=30.0), name="Hannum", expected_n=71)
    pred = predict_dnam(t, beta, "identity")
    manual = 30.0 + beta[ids].to_numpy() @ t.weights.loc[ids].to_numpy()
    np.testing.assert_allclose(pred.predicted_age.to_numpy(), manual)
    assert pred.status == "complete" and pred.n_probes_present == 71 and pred.missing_probes == []


def test_predict_dnam_refuses_partial_coverage_unless_asked(tmp_path):
    ids, beta = _planted_methylation_dataset()
    t = CoefficientTable.from_csv(_write_table(tmp_path / "c.csv", 71, intercept=30.0), name="Hannum", expected_n=71)
    thin = beta.drop(columns=ids[:5])
    with pytest.raises(ClockUnavailable, match="5 of 71"):
        predict_dnam(t, thin)
    part = predict_dnam(t, thin, allow_partial=True)
    assert part.status == "partial" and part.n_probes_present == 66 and len(part.missing_probes) == 5
    with pytest.raises(ClockUnavailable, match="none of its"):
        predict_dnam(t, beta[beta.columns[71:]])


def test_predict_dnam_never_imputes_missing_betas(tmp_path):
    ids, beta = _planted_methylation_dataset()
    beta.iloc[3, 0] = np.nan
    t = CoefficientTable.from_csv(_write_table(tmp_path / "c.csv", 71, intercept=30.0), name="Hannum", expected_n=71)
    pred = predict_dnam(t, beta)
    assert pred.n_samples_nan == 1 and np.isnan(pred.predicted_age.iloc[3])


def _install_clock_file(clock_id, n, intercept):
    spec = CLOCKS[clock_id]
    paths.reference_dir().mkdir(parents=True, exist_ok=True)
    return _write_table(paths.reference_dir() / spec.coefficient_file, n, intercept=intercept)


def test_clock_status_states_without_and_with_coefficient_files():
    states = {r["id"]: r["state"] for r in clock_status()}
    assert states["phenoage"] == "ready"
    assert states["horvath2013"] == "needs_coefficients" and states["hannum2013"] == "needs_coefficients"
    assert states["grimage"] == "not_supported" and states["dunedinpace"] == "not_supported"

    _install_clock_file("hannum2013", 71, 30.0)
    assert {r["id"]: r["state"] for r in clock_status()}["hannum2013"] == "ready"


def test_clock_status_detects_wrong_size_partial_and_no_overlap(tmp_path):
    _install_clock_file("hannum2013", 50, 30.0)  # not 71
    assert {r["id"]: r["state"] for r in clock_status()}["hannum2013"] == "invalid_coefficients"

    _install_clock_file("hannum2013", 71, 30.0)
    ids, beta = _planted_methylation_dataset()
    full = _dataset_from(beta, np.full(len(beta), 50.0))
    part = _dataset_from(beta.drop(columns=ids[:3]), np.full(len(beta), 50.0))
    none = _dataset_from(beta[beta.columns[71:]], np.full(len(beta), 50.0))
    clin = simulate_clinical(n=40)

    def st(ds):
        return {r["id"]: r["state"] for r in clock_status(ds)}["hannum2013"]

    assert st(full) == "ready" and st(part) == "partial" and st(none) == "no_overlap" and st(clin) == "not_applicable"


def _dataset_from(beta, age, ds_id="planted"):
    return Dataset(id=ds_id, name="planted", X=beta, y=pd.Series(age, index=beta.index),
                   meta=pd.DataFrame(index=beta.index), modality="methylation",
                   provenance=Provenance(kind=KIND_SYNTHETIC, source="test"))


def test_evaluate_clock_recovers_planted_truth():
    _install_clock_file("hannum2013", 71, 30.0)
    ids, beta = _planted_methylation_dataset()
    table = CoefficientTable.from_csv(paths.reference_dir() / CLOCKS["hannum2013"].coefficient_file, name="h", expected_n=71)
    age = predict_dnam(table, beta).predicted_age.to_numpy()
    assert 0 < age.min() and age.max() < 130
    res = evaluate_clock("hannum2013", _dataset_from(beta, age))
    assert res["status"] == "complete" and res["n_scored"] == len(beta)
    assert res["metrics"]["mae"] == pytest.approx(0.0, abs=1e-9)
    assert res["metrics"]["calibration_slope"] == pytest.approx(1.0)
    assert any("trained on" in c for c in res["caveats"])  # in-sample warning is always attached
    assert len(res["predictions"]) == len(beta)


def test_evaluate_clock_horvath_uses_the_age_transform():
    _install_clock_file("horvath2013", 353, -0.5)
    rng = np.random.default_rng(5)
    table = CoefficientTable.from_csv(paths.reference_dir() / CLOCKS["horvath2013"].coefficient_file, name="h", expected_n=353)
    table.weights[:] = table.weights.to_numpy() * 0.01  # keep the linear predictor in a realistic range
    out_file = paths.reference_dir() / CLOCKS["horvath2013"].coefficient_file
    pd.DataFrame({"CpGmarker": ["(Intercept)", *table.weights.index],
                  "CoefficientTraining": [-0.5, *table.weights.to_numpy()]}).to_csv(out_file, index=False)
    # scale each sample's betas so the linear predictor crosses zero and both branches of the transform are used
    scale = np.linspace(0.0, 2.0, 60)[:, None]
    beta = pd.DataFrame(rng.uniform(0.0, 1.0, (60, 353)) * scale, columns=table.weights.index,
                        index=[f"S{i}" for i in range(60)])
    xb = -0.5 + beta.to_numpy() @ table.weights.to_numpy()
    assert (xb < 0).any() and (xb >= 0).any()
    expected = horvath_anti_trafo(xb)
    assert 0 < expected.min() and expected.max() < 130
    res = evaluate_clock("horvath2013", _dataset_from(beta, expected))
    got = np.array([p["predicted"] for p in res["predictions"]])
    np.testing.assert_allclose(got, expected, atol=1e-8)
    assert res["metrics"]["mae"] == pytest.approx(0.0, abs=1e-8)
    assert not np.allclose(got, xb)  # the transform really was applied


def test_evaluate_clock_error_paths():
    ds = simulate_methylation(n=30, p=60, n_informative=5)
    with pytest.raises(ClockUnavailable, match="coefficient file not found"):
        evaluate_clock("hannum2013", ds)
    with pytest.raises(ClockUnavailable, match="authors"):
        evaluate_clock("grimage", ds)
    with pytest.raises(ClockUnavailable, match="clinical"):
        evaluate_clock("phenoage", ds)
    with pytest.raises(KeyError):
        evaluate_clock("nope", ds)
    _install_clock_file("hannum2013", 71, 30.0)
    with pytest.raises(ClockUnavailable, match="none of its"):  # simulated probes are 'cgSIM...' and never match
        evaluate_clock("hannum2013", ds)


def test_evaluate_phenoage_on_simulated_clinical_cohort():
    ds = simulate_clinical(n=300)
    res = evaluate_clock("phenoage", ds)
    assert res["status"] == "complete" and res["n_scored"] == 300
    assert res["metrics"]["pearson_r"] > 0.7  # age is an input of the formula, so a high correlation is expected
    assert any("mortality" in c for c in res["caveats"])
    assert all(set(p) >= {"sample_id", "chronological", "predicted", "residual_acceleration"} for p in res["predictions"])


def test_no_embedded_methylation_coefficients():
    """Regression guard: an earlier version shipped hand-typed 'subsets' of Horvath/Hannum weights."""
    from bioage.benchmarks import clocks
    src = open(clocks.__file__).read()
    assert "cg09809672" not in src and "cg16867657" not in src
    assert CLOCKS["horvath2013"].expected_n == 353 and CLOCKS["hannum2013"].expected_n == 71


# ------------------------------------------------------------------------------ which formulas are ranked
def test_phenoage_is_flagged_as_taking_age_and_is_not_ranked():
    res = evaluate_clock("phenoage", simulate_clinical(n=300))
    assert res["uses_age_as_input"] is True and res["rankable"] is False
    assert "chronological age" in res["not_ranked_because"]
    assert any("one of its ten inputs" in c for c in res["caveats"])


def test_phenoage_error_against_age_depends_on_the_age_it_is_given():
    """Why PhenoAge is not ranked: give it the wrong ages and its apparent accuracy collapses."""
    ds = simulate_clinical(n=400, seed=5)
    frame = ds.X.copy()
    frame["chronological_age"] = ds.y.to_numpy()
    truth = ds.y.to_numpy()
    honest = float(np.mean(np.abs(phenoage(frame)["phenoage"].to_numpy() - truth)))
    wrong = frame.assign(chronological_age=np.random.default_rng(0).permutation(truth))
    shuffled = float(np.mean(np.abs(phenoage(wrong)["phenoage"].to_numpy() - truth)))
    assert shuffled > 1.5 * honest


def test_a_clock_fitted_on_the_evaluated_series_is_not_ranked_but_other_series_are():
    _install_clock_file("hannum2013", 71, 30.0)
    ids, beta = _planted_methylation_dataset()
    table = CoefficientTable.from_csv(paths.reference_dir() / CLOCKS["hannum2013"].coefficient_file, name="h", expected_n=71)
    age = predict_dnam(table, beta).predicted_age.to_numpy()
    own = evaluate_clock("hannum2013", _dataset_from(beta, age, ds_id="geo_gse40279"))
    other = evaluate_clock("hannum2013", _dataset_from(beta, age, ds_id="some_other_series"))
    assert own["fitted_on_this_dataset"] is True and own["rankable"] is False and "fitted on this series" in own["not_ranked_because"]
    assert any("in-sample" in c for c in own["caveats"])
    assert other["fitted_on_this_dataset"] is False and other["rankable"] is True and other["not_ranked_because"] == ""
    assert own["uses_age_as_input"] is False                    # a methylation clock never receives age


def test_horvath_is_not_ranked_on_the_series_it_may_have_been_fitted_on():
    """The 2013 paper's training data include a large whole-blood study that it cites to the group that deposited GSE40279.
    The paper's text does not give the accession, so the overlap is not confirmed: the clock is reported as possibly in-sample
    and left out of the ranking, and no one is told that it was certainly in-sample."""
    _install_clock_file("horvath2013", 353, -0.5)
    path = paths.reference_dir() / CLOCKS["horvath2013"].coefficient_file
    table = CoefficientTable.from_csv(path, name="h", expected_n=353)
    table.weights[:] = table.weights.to_numpy() * 0.01
    pd.DataFrame({"CpGmarker": ["(Intercept)", *table.weights.index],
                  "CoefficientTraining": [-0.5, *table.weights.to_numpy()]}).to_csv(path, index=False)
    rng = np.random.default_rng(5)
    scale = np.linspace(0.0, 2.0, 60)[:, None]
    beta = pd.DataFrame(rng.uniform(0.0, 1.0, (60, 353)) * scale, columns=table.weights.index, index=[f"S{i}" for i in range(60)])
    age = horvath_anti_trafo(-0.5 + beta.to_numpy() @ table.weights.to_numpy())
    own = evaluate_clock("horvath2013", _dataset_from(beta, age, ds_id="geo_gse40279"))
    other = evaluate_clock("horvath2013", _dataset_from(beta, age, ds_id="some_other_series"))
    assert own["possibly_fitted_on_this_dataset"] is True and own["fitted_on_this_dataset"] is False
    assert own["rankable"] is False and "may have been fitted" in own["not_ranked_because"] and "not confirmed" in own["not_ranked_because"]
    assert any("may have been fitted on this series" in c for c in own["caveats"])
    assert other["possibly_fitted_on_this_dataset"] is False and other["rankable"] is True and other["not_ranked_because"] == ""
    assert "does not give the accession" in CLOCKS["horvath2013"].trained_on                  # what the spec says it knows
    assert CLOCKS["hannum2013"].possibly_fitted_on_datasets == () and CLOCKS["hannum2013"].fitted_on_datasets == ("geo_gse40279",)


def test_clocks_read_the_reference_block_as_well_as_the_model_matrix():
    _install_clock_file("hannum2013", 71, 30.0)
    ids, beta = _planted_methylation_dataset()
    table = CoefficientTable.from_csv(paths.reference_dir() / CLOCKS["hannum2013"].coefficient_file, name="h", expected_n=71)
    age = predict_dnam(table, beta).predicted_age.to_numpy()
    model_cols = ids[:30] + list(beta.columns[71:])
    split = Dataset(id="planted", name="planted", X=beta[model_cols], y=pd.Series(age, index=beta.index),
                    meta=pd.DataFrame(index=beta.index), modality="methylation",
                    provenance=Provenance(kind=KIND_SYNTHETIC, source="test"), reference_X=beta[ids[30:]])
    assert not set(ids[30:]) & set(split.X.columns) and split.n_reference_features == 41
    assert {r["id"]: r["state"] for r in clock_status(split)}["hannum2013"] == "ready"
    res = evaluate_clock("hannum2013", split)
    assert res["status"] == "complete" and res["n_probes_present"] == 71
    assert res["metrics"]["mae"] == pytest.approx(0.0, abs=1e-6)
    bare = _dataset_from(beta[model_cols], age)                                  # the same samples without the block
    assert {r["id"]: r["state"] for r in clock_status(bare)}["hannum2013"] == "partial"
    with pytest.raises(ClockUnavailable, match="missing"):
        evaluate_clock("hannum2013", bare)


def test_the_reference_block_never_reaches_a_model_and_changes_no_model_result():
    """Version 2.1.0 put the clock CpGs into the model matrix. A block that is almost a copy of age shows what that allows."""
    from bioage.evaluation.protocol import ValidationConfig, run_validation
    _install_clock_file("hannum2013", 71, 30.0)
    ids = [f"cg{100000 + i:08d}" for i in range(71)]
    base = simulate_methylation(n=90, p=60, n_informative=8, seed=1)
    rng = np.random.default_rng(12)
    z = ((base.y - base.y.mean()) / base.y.std()).to_numpy()
    block = pd.DataFrame(rng.uniform(0.2, 0.8, (base.n_samples, 71)), index=base.X.index, columns=ids)
    block[ids[0]] = 0.5 + 0.1 * z + rng.normal(0, 0.005, base.n_samples)           # a CpG that a model would love
    with_block = Dataset(id=base.id, name=base.name, X=base.X, y=base.y, meta=base.meta, modality=base.modality,
                         provenance=base.provenance, reference_X=block)
    cfg = ValidationConfig(models=["ridge"], n_repeats=1, n_bootstrap=0)
    a = run_validation(with_block, cfg)
    b = run_validation(base, cfg)
    assert set(a.oof.columns) - set(b.oof.columns) and all("hannum2013" in c for c in set(a.oof.columns) - set(b.oof.columns))
    pd.testing.assert_frame_equal(a.oof[list(b.oof.columns)], b.oof)               # not one model prediction differs
    assert a.report["models"]["ridge"]["metrics"] == b.report["models"]["ridge"]["metrics"]
    assert a.report["dataset"]["n_features"] == b.report["dataset"]["n_features"] == 60
    assert a.report["dataset"]["n_reference_features"] == 71 and "n_reference_features" not in b.report["dataset"]
    clocks_a = {c["clock"]: c for c in a.report["reference_clocks"]}
    clocks_b = {c["clock"]: c for c in b.report["reference_clocks"]}
    assert clocks_a["hannum2013"]["status"] == "complete" and clocks_a["hannum2013"]["metrics"]["mae"] > 0   # scored, from the block
    assert "metrics" not in clocks_b["hannum2013"] and clocks_b["hannum2013"]["state"] == "no_overlap"        # cannot run without it


def test_reference_probe_ids_reads_only_valid_official_tables_and_never_raises():
    nothing = clocks_module.reference_probe_ids()
    assert nothing == {"probes": set(), "tables": [], "skipped": []}
    _install_clock_file("hannum2013", 71, 30.0)
    bad = paths.reference_dir() / CLOCKS["horvath2013"].coefficient_file          # 40 weights where 353 are expected
    _write_table(bad, 40)
    got = clocks_module.reference_probe_ids()
    assert len(got["probes"]) == 71 and [t["clock"] for t in got["tables"]] == ["hannum2013"]
    assert len(got["tables"][0]["sha256"]) == 64 and got["tables"][0]["n_probes"] == 71
    assert [s["clock"] for s in got["skipped"]] == ["horvath2013"] and "expected 353" in got["skipped"][0]["reason"]
