"""Does an age gap predict death: the analysis recovers a planted hazard ratio and refuses to guess when it cannot."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bioage.data.synthetic import FOLLOW_UP_LOG_HR_PER_YEAR, simulate_clinical
from bioage.evaluation import outcomes
from bioage.evaluation.external import external_validation


@pytest.fixture(scope="module")
def cohort():
    return simulate_clinical(n=3000, seed=5)


def _predictors(ds):
    rng = np.random.default_rng(1)
    truth = ds.y + ds.meta["true_age_acceleration"]
    noise = pd.Series(ds.y.to_numpy() + rng.normal(0, 4, ds.n_samples), index=ds.X.index)
    return {"truth": truth, "noise": noise}


def _rows(result):
    return {r["predictor"]: r for r in result["results"]}


def test_the_planted_hazard_ratio_is_recovered_and_noise_is_not_associated(cohort):
    res = outcomes.analyse(cohort, _predictors(cohort), n_boot=100)
    assert res["status"] == "ok" and res["adjusted_for"] == ["age", "age squared", "sex"]
    rows = _rows(res)
    truth, noise = rows["truth"], rows["noise"]
    planted = np.exp(5 * FOLLOW_UP_LOG_HR_PER_YEAR)
    assert truth["ci95_per_5_years"][0] <= planted <= truth["ci95_per_5_years"][1]
    assert truth["p_lr"] < 1e-10 and truth["delta_c"] > 0 and truth["delta_c_ci95"][0] > 0
    assert noise["p_lr"] > 0.05 and abs(noise["hr_per_sd"] - 1) < 0.15
    assert truth["p_holm"] >= truth["p_lr"] and noise["p_holm"] >= noise["p_lr"]
    assert truth["c_base"] == pytest.approx(noise["c_base"])            # the same baseline model and the same participants
    assert res["outcome"]["sha256"] == cohort.outcomes_sha256() and res["outcome"]["type"] == "simulated"
    assert not any("unstable" in w for w in res["warnings"])


def test_a_prediction_series_is_matched_by_sample_id_not_by_position(cohort):
    preds = _predictors(cohort)
    shuffled = {k: v.sample(frac=1.0, random_state=3) for k, v in preds.items()}
    a, b = outcomes.analyse(cohort, preds, n_boot=0), outcomes.analyse(cohort, shuffled, n_boot=0)
    assert _rows(a)["truth"]["hr_per_sd"] == pytest.approx(_rows(b)["truth"]["hr_per_sd"], rel=1e-12)


def test_missing_predictions_reduce_that_predictor_only(cohort):
    preds = _predictors(cohort)
    preds["truth"] = preds["truth"].iloc[500:]
    rows = _rows(outcomes.analyse(cohort, preds, n_boot=0))
    assert rows["truth"]["n"] == cohort.n_samples - 500 and rows["noise"]["n"] == cohort.n_samples


def test_without_sex_the_model_is_adjusted_for_age_alone_and_says_so(cohort):
    ds = replace(cohort, meta=cohort.meta.drop(columns="sex"))
    res = outcomes.analyse(ds, _predictors(ds), n_boot=0)
    assert res["adjusted_for"] == ["age", "age squared"] and any("Sex" in w for w in res["warnings"])


def test_too_few_deaths_means_no_hazard_ratio(cohort):
    died = cohort.outcomes["event"] == 1
    keep = cohort.outcomes.copy()
    keep.loc[died, "event"] = 0.0
    keep.loc[keep.index[died][: outcomes.MIN_EVENTS - 1], "event"] = 1.0
    res = outcomes.analyse(replace(cohort, outcomes=keep), _predictors(cohort), n_boot=0)
    assert res["status"] == "too_few_events"
    assert all(r["status"] == "too_few_events" and "hr_per_sd" not in r for r in res["results"])


def test_few_events_are_flagged_as_exploratory(cohort):
    died = cohort.outcomes["event"] == 1
    keep = cohort.outcomes.copy()
    keep.loc[keep.index[died][25:], "event"] = 0.0
    res = outcomes.analyse(replace(cohort, outcomes=keep), _predictors(cohort), n_boot=0)
    assert res["status"] == "ok" and any("exploratory" in w for w in res["warnings"])


def test_without_follow_up_there_is_nothing_to_report(cohort):
    ds = replace(cohort, outcomes=None)
    assert outcomes.analyse(ds, _predictors(ds))["status"] == "no_follow_up"


def test_external_validation_tests_the_transferred_gap_too():
    res = external_validation(simulate_clinical(n=400, seed=1), simulate_clinical(n=600, seed=2), "ridge", n_bootstrap=0)
    rows = _rows(res["outcomes"])
    assert set(rows) == {"ridge", "phenoage"} and rows["ridge"]["status"] == "ok" and rows["phenoage"]["kind"] == "reference"


def _with_rows_per_person(ds, k):
    """Every participant examined k times: the same person, follow-up and features, so no new information."""
    ids = [f"{i}-{v}" for v in range(k) for i in ds.X.index]
    X, meta, follow_up = (pd.concat([frame] * k) for frame in (ds.X, ds.meta.assign(group=ds.X.index), ds.outcomes))
    y = pd.concat([ds.y] * k)
    X.index = meta.index = follow_up.index = y.index = pd.Index(ids, name=ds.X.index.name)
    return replace(ds, X=X, y=y, meta=meta, outcomes=follow_up)


def test_repeated_rows_of_one_person_do_not_count_as_new_information():
    ds = simulate_clinical(n=900, seed=7)
    once = _rows(outcomes.analyse(ds, _predictors(ds), n_boot=100))["truth"]
    repeated = _with_rows_per_person(ds, 5)
    preds = {name: pd.Series(np.tile(values.to_numpy(), 5), index=repeated.X.index) for name, values in _predictors(ds).items()}
    res = outcomes.analyse(repeated, preds, n_boot=100)
    row = _rows(res)["truth"]
    assert row["test"] == "robust Wald" and row["p_lr"] is None and row["groups"] == 900
    assert row["groups_with_events"] == once["events"] and row["events"] == 5 * once["events"]
    width = lambda r: np.log(r["ci95"][1]) - np.log(r["ci95"][0])
    assert width(row) == pytest.approx(width(once), rel=0.15)            # not narrower by a factor of the square root of five
    assert res["clustered"] == {"column": "group", "groups": 900} and any("not treated as independent" in n for n in res["notes"])
    assert any("cluster-robust Wald" in n for n in res["notes"])


def test_a_few_shared_group_values_are_warned_about_rather_than_modelled():
    ds = simulate_clinical(n=600, seed=7)
    plates = replace(ds, meta=ds.meta.assign(group=[f"plate{i % 8}" for i in range(ds.n_samples)]))
    res = outcomes.analyse(plates, _predictors(plates), n_boot=50)
    assert res["clustered"] is None and _rows(res)["truth"]["test"] == "likelihood ratio"
    assert any("8 values for 600 rows" in w for w in res["warnings"])


def test_a_gap_that_is_only_rounding_noise_is_not_analysed(cohort):
    res = outcomes.analyse(cohort, {"linear": cohort.y * 0.5 + 25}, n_boot=0)
    assert res["results"][0]["status"] == "not_estimable" and "same for every participant" in res["results"][0]["detail"]


def test_two_distinct_ages_still_give_an_estimate(cohort):
    two = replace(cohort, y=pd.Series(np.where(cohort.y > 50, 63.0, 36.0), index=cohort.y.index))
    res = outcomes.analyse(two, {"truth": two.y + cohort.meta["true_age_acceleration"]}, n_boot=0)
    assert res["results"][0]["status"] == "ok" and res["results"][0]["ci95"][0] > 1
