"""Validation protocol: leakage control, statistical behaviour against planted truth, reproducibility."""

from __future__ import annotations

import json
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

from bioage.data.schema import KIND_SYNTHETIC, Dataset, Provenance
from bioage.data.synthetic import simulate_clinical, simulate_methylation
from bioage.evaluation import protocol
from bioage.evaluation import stats as st
from bioage.evaluation.external import external_validation
from bioage.evaluation.leakage import DataLeakageDetector, audit_dataset
from bioage.evaluation.protocol import (
    RunCancelled, ValidationBlocked, ValidationConfig, make_splits, run_validation,
)
from bioage.models import zoo
from bioage.preprocessing.pipeline import FoldPreprocessor


def _ds(X, y, ds_id="t", modality="clinical", meta=None):
    idx = [f"r{i}" for i in range(len(X))]
    X = pd.DataFrame(np.asarray(X), index=idx, columns=list(X.columns) if hasattr(X, "columns") else [f"f{j}" for j in range(np.asarray(X).shape[1])])
    return Dataset(id=ds_id, name=ds_id, X=X, y=pd.Series(np.asarray(y), index=idx),
                   meta=meta if meta is not None else pd.DataFrame(index=idx), modality=modality,
                   provenance=Provenance(kind=KIND_SYNTHETIC, source="test"))


@pytest.fixture(scope="module")
def clinical():
    return simulate_clinical(n=500, seed=3)


@pytest.fixture(scope="module")
def clinical_run(clinical):
    return run_validation(clinical, ValidationConfig(models=["ridge", "random_forest"], n_repeats=2, n_bootstrap=200,
                                                     permutation_runs=4, stress=True, ablation=True))


# ====================================================================================== splitting
class TestSplits:
    def test_every_sample_is_tested_exactly_once_and_folds_are_disjoint(self):
        y = np.random.default_rng(0).uniform(20, 80, 237)
        splits = make_splits(y, 5, seed=1)
        tests = np.concatenate([te for _, te in splits])
        assert sorted(tests) == list(range(237))
        for tr, te in splits:
            assert not set(tr) & set(te) and len(tr) + len(te) == 237

    def test_folds_are_balanced_on_age(self):
        y = np.random.default_rng(1).uniform(20, 80, 400)
        means = [y[te].mean() for _, te in make_splits(y, 5, seed=2)]
        assert max(means) - min(means) < 2.0  # unstratified folds of 80 would typically differ by ~3-4 years

    def test_seed_controls_the_partition(self):
        y = np.random.default_rng(2).uniform(20, 80, 120)
        a, b, c = make_splits(y, 4, 0), make_splits(y, 4, 0), make_splits(y, 4, 1)
        assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
        assert not all(np.array_equal(x[1], z[1]) for x, z in zip(a, c))

    def test_grouped_splits_never_separate_a_group(self):
        rng = np.random.default_rng(3)
        groups = np.repeat(np.arange(60), 3)  # 60 people with 3 samples each
        y = np.repeat(rng.uniform(20, 80, 60), 3) + rng.normal(0, 0.5, 180)
        for tr, te in make_splits(y, 5, seed=0, groups=groups):
            assert not set(groups[tr]) & set(groups[te])

    def test_tiny_or_constant_ages_still_split(self):
        assert len(make_splits(np.full(30, 50.0), 5, 0)) == 5
        assert len(make_splits(np.arange(20.0), 5, 0)) == 5


# ============================================================================== preprocessing
class TestFoldPreprocessor:
    def test_statistics_come_from_the_training_data_only(self):
        train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]})
        test = pd.DataFrame({"a": [100.0, np.nan], "b": [1.0, 2.0]})
        prep = FoldPreprocessor(standardize=False).fit(train)
        out = prep.transform(test)
        assert out[1, 0] == pytest.approx(3.0)  # imputed with the TRAIN median of a (3.0), not the test data
        assert prep.center_.tolist() == [3.0, 30.0]
        std = FoldPreprocessor().fit(train)
        z = std.transform(train)
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-12)

    def test_transform_cannot_change_what_was_learned(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(40, 6)), columns=list("abcdef"))
        y = X["a"] * 3 + rng.normal(size=40)
        prep = FoldPreprocessor(screen_k=2).fit(X, y)
        before = (prep.kept_idx_.copy(), prep.mean_.copy(), prep.scale_.copy())
        prep.transform(pd.DataFrame(rng.normal(5, 9, size=(10, 6)), columns=list("abcdef")))
        assert np.array_equal(before[0], prep.kept_idx_) and np.array_equal(before[1], prep.mean_) and np.array_equal(before[2], prep.scale_)
        assert "a" in prep.get_feature_names_out()

    def test_drops_sparse_and_constant_features_and_records_why(self):
        X = pd.DataFrame({"ok": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10], "sparse": [np.nan] * 6 + [1.0] * 4,
                          "const": [2.0] * 10, "also_ok": np.arange(10.0) ** 2})
        prep = FoldPreprocessor(max_missing=0.2).fit(X)
        assert list(prep.get_feature_names_out()) == ["ok", "also_ok"]
        assert prep.dropped_["too_many_missing"] == ["sparse"] and prep.dropped_["constant"] == ["const"]
        assert prep.describe()["n_features_out"] == 2

    def test_log_transform_treats_nonpositive_as_missing(self):
        X = pd.DataFrame({"crp": [0.5, 1.0, 2.0, 0.0, -3.0, 4.0, 1.5, 0.7, 2.2, 3.1]})
        prep = FoldPreprocessor(log_columns=("crp",), standardize=False, max_missing=0.5).fit(X)
        out = prep.transform(X).ravel()
        assert out[0] == pytest.approx(np.log(0.5)) and np.isfinite(out).all()
        assert out[3] == out[4] == pytest.approx(prep.center_[0])  # imputed, never clipped to a tiny positive number

    def test_column_order_and_missing_columns(self):
        X = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [4.0, 3, 5, 1]})
        prep = FoldPreprocessor(standardize=False).fit(X)
        np.testing.assert_array_equal(prep.transform(X[["b", "a"]]), prep.transform(X))
        with pytest.raises(ValueError, match="missing"):
            prep.transform(X[["a"]])
        with pytest.raises(ValueError, match="requires the training target"):
            FoldPreprocessor(screen_k=1).fit(pd.DataFrame(np.random.rand(10, 3), columns=list("xyz")))

    def test_clone_and_pickle_round_trip(self):
        X = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 4)), columns=list("abcd"))
        prep = FoldPreprocessor(screen_k=3).fit(X, X["a"] + 0.1)
        assert not hasattr(clone(prep), "kept_idx_")  # clone is unfitted
        again = pickle.loads(pickle.dumps(prep))
        np.testing.assert_array_equal(again.transform(X), prep.transform(X))


# =========================================================================== leakage controls
class TestLeakageControl:
    def test_screening_inside_folds_removes_the_selection_bias_that_screening_outside_folds_creates(self):
        """Hastie, Tibshirani & Friedman, ESL section 7.10.2: select features on ALL the data, then cross-validate.

        Features and target are pure noise, so honest skill is zero. The leaky procedure reports a large apparent skill;
        the protocol's fold-internal screening does not. The control proves the test has the power to detect the leak.
        """
        rng = np.random.default_rng(0)
        n, p = 80, 3000
        X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"n{j}" for j in range(p)])
        y = rng.uniform(20, 80, n)
        ds = _ds(X, y, modality="methylation")

        # leaky: screen on everything first
        r = np.abs([np.corrcoef(X.iloc[:, j], y)[0, 1] for j in range(p)])
        top = np.argsort(-r)[:30]
        leaky = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 13)), X.iloc[:, top].to_numpy(), y, cv=KFold(5, shuffle=True, random_state=0))
        leaky_skill = 1 - np.mean(np.abs(leaky - y)) / np.mean(np.abs(y - y.mean()))
        assert leaky_skill > 0.15

        honest = run_validation(ds, ValidationConfig(models=["ridge"], n_repeats=2, n_bootstrap=0, reference_clocks=False,
                                                     prep_overrides={"screen_k": 30}))
        skill = honest.report["models"]["ridge"]["metrics"]["skill"]["mean"]
        assert skill < 0.05  # indistinguishable from (or worse than) the baseline
        assert honest.report["models"]["ridge"]["metrics"]["r2"]["mean"] < 0.05

    def test_label_permutation_null_collapses_to_the_baseline(self, clinical_run):
        perm = clinical_run.report["permutation"]
        assert perm["n_permutations"] == 4 and abs(perm["null_skill_mean"]) < 0.03 and perm["null_skill_max"] < 0.06
        assert perm["observed_mae"] < perm["null_mae_min"]  # real skill is far outside the null
        assert perm["p_value"] == pytest.approx(1 / 5)      # the smallest p-value 4 permutations can give

    def test_audit_blocks_target_leakage_and_tiny_samples(self):
        rng = np.random.default_rng(0)
        age = rng.uniform(20, 80, 60)
        X = pd.DataFrame({"x": rng.normal(size=60), "chronological_age_copy": age * 2 + 1})
        with pytest.raises(ValidationBlocked, match="chronological_age_copy"):
            run_validation(_ds(X, age), ValidationConfig(models=["ridge"]))
        named = pd.DataFrame({"x": rng.normal(size=60), "true_age_acceleration": rng.normal(size=60)})
        assert not audit_dataset(_ds(named, age))["ok"]
        with pytest.raises(ValidationBlocked, match="too few"):
            run_validation(_ds(pd.DataFrame({"x": rng.normal(size=12)}), rng.uniform(20, 80, 12)), ValidationConfig(models=["ridge"]))

    def test_legacy_detector_api(self):
        df = pd.DataFrame({"chronological_age": [30.0, 50.0, 70.0], "cg1": [0.2, 0.5, 0.8]})
        audit = DataLeakageDetector.audit_features(df, df["chronological_age"])
        assert not audit["is_leakage_free"] and any("chronological_age" in i for i in audit["issues"])
        ov = DataLeakageDetector.audit_splits(np.array([0, 1, 2, 3, 4]), np.array([4, 5, 6]))
        assert ov["has_split_overlap"] and ov["overlapping_sample_count"] == 1 and 4 in ov["overlapping_indices"]

    def test_audit_flags_duplicates_narrow_ranges_and_top_coding(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
        X.iloc[5] = X.iloc[4]
        age = np.r_[rng.uniform(70, 80, 90), np.full(10, 80.0)]
        codes = {f["code"] for f in audit_dataset(_ds(X, age))["findings"]}
        assert {"duplicate_samples", "narrow_age_range", "top_coded_age"} <= codes

    def test_group_column_must_exist(self, clinical):
        with pytest.raises(ValidationBlocked, match="Group column"):
            run_validation(clinical, ValidationConfig(models=["ridge"], group_column="nope"))


# ============================================================================== statistics
class TestStatisticalBehaviour:
    def test_baseline_has_zero_skill_and_models_beat_it(self, clinical_run):
        m = clinical_run.report["models"]
        assert abs(m["mean"]["metrics"]["skill"]["mean"]) < 0.01
        assert m["mean"]["metrics"]["r2"]["mean"] < 0.01  # predicting the training mean never explains held-out variance
        for k in ("ridge", "random_forest"):
            lo, hi = m[k]["metrics"]["skill"]["ci95"]
            assert 0.1 < m[k]["metrics"]["skill"]["mean"] < 0.5 and lo > 0.05

    def test_ranking_and_best_model_follow_mae(self, clinical_run):
        r = clinical_run.report
        maes = [r["models"][m]["metrics"]["mae"]["mean"] for m in r["ranking"]]
        assert maes == sorted(maes) and r["best_model"] == r["ranking"][0] and "mean" not in r["ranking"]

    def test_confidence_intervals_contain_the_estimate(self, clinical_run):
        for o in clinical_run.report["models"].values():
            for name in ("mae", "rmse"):
                mt = o["metrics"][name]
                assert mt["ci95"][0] <= mt["mean"] <= mt["ci95"][1]

    def test_conformal_coverage_is_close_to_nominal_on_held_out_folds(self, clinical_run):
        c = clinical_run.report["models"]["ridge"]["conformal"]
        assert abs(c["coverage_mean"] - 0.90) < 0.04
        assert c["half_width_deploy"] > 0 and len(c["coverage_by_age_tercile"]) == 3

    def test_calibration_slope_shows_regression_to_the_mean(self, clinical_run):
        s = clinical_run.report["models"]["ridge"]["metrics"]
        assert 0.1 < s["calibration_slope"]["mean"] < 0.7 and s["age_bias_r"]["mean"] < -0.3

    def test_residual_acceleration_is_uncorrelated_with_age_while_raw_acceleration_is_not(self, clinical, clinical_run):
        oof = clinical_run.oof
        raw = oof["ridge__pred"] - oof["chronological_age"]
        resid = oof["ridge__resid_accel"]
        assert abs(np.corrcoef(resid, oof["chronological_age"])[0, 1]) < 1e-8
        assert np.corrcoef(raw, oof["chronological_age"])[0, 1] < -0.3

    def test_paired_comparison_uses_the_corrected_test(self, clinical_run):
        comp = clinical_run.report["comparisons"]
        assert {c["other"] for c in comp} == {"mean", "ridge", "random_forest"} - {clinical_run.best_model}
        vs_mean = next(c for c in comp if c["other"] == "mean")
        assert vs_mean["corrected_t_test"]["p_value"] < 0.01 and vs_mean["corrected_t_test"]["df"] == 9
        assert vs_mean["paired_oof"]["mae_diff_a_minus_b"] < 0

    def test_nadeau_bengio_correction_is_more_conservative_than_the_naive_t(self):
        d = np.array([-0.5, -0.3, -0.6, -0.2, -0.4, -0.35, -0.45, -0.25, -0.5, -0.3])
        naive = st.corrected_resampled_ttest(d, 0.0)
        corrected = st.corrected_resampled_ttest(d, 1 / 4)
        assert corrected["p_value"] > naive["p_value"] and abs(corrected["t"]) < abs(naive["t"])
        with pytest.raises(ValueError):
            st.corrected_resampled_ttest([1.0, 2.0], 0.25)

    def test_reference_clock_is_reported_separately_from_trained_models(self, clinical_run):
        clocks = clinical_run.report["reference_clocks"]
        assert [c["clock"] for c in clocks] == ["phenoage"] and clocks[0]["n_scored"] == 500
        assert "phenoage__pred" in clinical_run.oof.columns and "phenoage" not in clinical_run.report["models"]

    def test_stress_tests_degrade_gracefully(self, clinical_run):
        s = clinical_run.report["stress"]["ridge"]
        assert s["conditions"]["missing_0.5"] > s["clean_mae"] and s["conditions"]["noise_0.1"] < s["clean_mae"] * 1.1

    def test_ablation_deltas_are_ordered_and_have_intervals(self, clinical_run):
        a = clinical_run.report["ablation"]
        deltas = [r["delta_mae"] for r in a["rows"]]
        assert deltas == sorted(deltas, reverse=True)
        assert all(r["ci95"][0] <= r["ci95"][1] for r in a["rows"]) and len(a["rows"]) == 9

    def test_report_is_strict_json(self, clinical_run):
        json.dumps(clinical_run.report, allow_nan=False)
        assert clinical_run.report["schema"] == "bioage-validation/2"
        assert clinical_run.report["dataset"]["provenance"]["kind"] == "synthetic"


class TestPlantedTruth:
    def test_elastic_net_recovers_the_planted_methylation_probes(self):
        ds = simulate_methylation(n=350, p=800, n_informative=40, seed=5)
        res = run_validation(ds, ValidationConfig(models=["elasticnet"], n_repeats=1, n_bootstrap=0, reference_clocks=False))
        truth = set(ds.extras["truth"]["informative_features"])
        top = [f["name"] for f in res.report["importance"]["elasticnet"]["features"][:30]]
        assert len(truth & set(top)) >= 20  # a random pick of 30 from 800 probes would contain ~1.5
        assert res.report["models"]["elasticnet"]["metrics"]["skill"]["mean"] > 0.8
        freq = {f["name"]: f["selection_frequency"] for f in res.report["importance"]["elasticnet"]["features"]}
        assert np.mean([freq[t] for t in truth if t in freq]) > 0.6  # chosen in most folds: the selection is stable

    def test_residual_acceleration_tracks_the_planted_biological_age_offset(self):
        ds = simulate_methylation(n=400, p=600, n_informative=50, seed=6)
        res = run_validation(ds, ValidationConfig(models=["ridge"], n_repeats=1, n_bootstrap=0, reference_clocks=False))
        r = np.corrcoef(res.oof["ridge__resid_accel"], ds.meta["true_age_acceleration"])[0, 1]
        assert r > 0.3  # simulated biological age = age + delta; the clock should partly recover delta


# ============================================================================== behaviour
class TestBehaviour:
    def test_same_seed_same_results_different_seed_different_partition(self, clinical):
        cfg = dict(models=["ridge"], n_repeats=2, n_bootstrap=50, reference_clocks=False)
        a = run_validation(clinical, ValidationConfig(**cfg, seed=4))
        b = run_validation(clinical, ValidationConfig(**cfg, seed=4))
        c = run_validation(clinical, ValidationConfig(**cfg, seed=5))
        pd.testing.assert_frame_equal(a.oof, b.oof)
        assert not np.allclose(a.oof["ridge__pred"], c.oof["ridge__pred"])

    def test_cancellation(self, clinical):
        calls = {"n": 0}

        def stop():
            calls["n"] += 1
            return calls["n"] > 3
        with pytest.raises(RunCancelled):
            run_validation(clinical, ValidationConfig(models=["ridge"]), should_stop=stop)

    @pytest.mark.parametrize("model", ["ridge", "random_forest"])
    def test_the_permutation_null_does_not_depend_on_the_number_of_worker_processes(self, clinical, model):
        """The shuffles are drawn before any work starts and every permutation is seeded alone, so 1 process and 2 agree exactly."""
        cfg = dict(models=[model], n_repeats=1, n_splits=3, n_bootstrap=0, permutation_runs=4, reference_clocks=False, seed=2)
        one = run_validation(clinical, ValidationConfig(**cfg, permutation_workers=1)).report["permutation"]
        two = run_validation(clinical, ValidationConfig(**cfg, permutation_workers=2)).report["permutation"]
        assert one == two and one["n_permutations"] == 4

    def test_the_permutation_null_respects_groups_in_parallel(self, clinical):
        n = 2 * (len(clinical.y) // 2)
        idx = [f"r{i}" for i in range(n)]                      # the labels _ds() gives the rows, so the metadata lines up
        groups = pd.DataFrame({"person": np.repeat(np.arange(n // 2), 2)}, index=idx)   # two samples per person
        ds = _ds(clinical.X.iloc[:n], clinical.y.iloc[:n], meta=groups)
        cfg = dict(models=["ridge"], n_repeats=1, n_splits=3, n_bootstrap=0, permutation_runs=3, reference_clocks=False,
                   group_column="person")
        one = run_validation(ds, ValidationConfig(**cfg, permutation_workers=1)).report["permutation"]
        two = run_validation(ds, ValidationConfig(**cfg, permutation_workers=2)).report["permutation"]
        assert one == two

    def test_parallel_permutations_can_be_cancelled_and_report_progress(self, clinical):
        seen, calls = [], {"n": 0}

        def stop():
            calls["n"] += 1
            return calls["n"] > 12        # lets the cross-validation finish, then stops during the permutation stage
        cfg = ValidationConfig(models=["ridge"], n_repeats=1, n_splits=3, n_bootstrap=0, permutation_runs=40,
                               reference_clocks=False, permutation_workers=2)
        with pytest.raises(RunCancelled):
            run_validation(clinical, cfg, should_stop=stop, progress=lambda stage, frac, msg: seen.append((stage, frac)))
        assert any(stage == "permutation" for stage, _ in seen)

    def test_worker_count_is_validated_and_resolved(self):
        from bioage.evaluation.protocol import resolve_permutation_workers
        with pytest.raises(ValueError, match="permutation_workers"):
            ValidationConfig(permutation_workers=0).validate()
        with pytest.raises(ValueError, match="permutation_workers"):
            ValidationConfig(permutation_workers=65).validate()
        assert resolve_permutation_workers(1, 200) == 1
        assert resolve_permutation_workers(16, 3) == 3            # never more processes than permutations
        assert resolve_permutation_workers(None, 1) == 1
        assert 1 <= resolve_permutation_workers(None, 200) <= 8   # automatic choice is capped

    def test_progress_is_monotone_and_ends_at_one(self, clinical):
        seen = []
        run_validation(clinical, ValidationConfig(models=["ridge"], n_repeats=1, n_bootstrap=0, reference_clocks=False),
                       progress=lambda stage, frac, msg: seen.append(frac))
        assert seen == sorted(seen) and seen[-1] == 1.0 and 0.0 <= seen[0] < 0.2

    @pytest.mark.parametrize("workers", [1, 2])
    def test_progress_stays_monotone_with_every_optional_stage(self, clinical, workers):
        # Version 2.0 reported 99% at the end of the permutation test and then 50% to 80% during the ablation that follows it.
        seen = []
        cfg = ValidationConfig(models=["ridge"], n_repeats=1, n_splits=3, n_bootstrap=0, permutation_runs=3, permutation_workers=workers,
                               stress=True, ablation=True, reference_clocks=False)
        run_validation(clinical, cfg, progress=lambda stage, frac, msg: seen.append((stage, frac)))
        fractions = [frac for _, frac in seen]
        stages = [stage for stage, _ in seen]
        assert "permutation" in stages and "ablation" in stages
        assert fractions == sorted(fractions), seen
        assert fractions[-1] == 1.0 and max(f for s, f in seen if s != "done") < 1.0

    def test_config_validation(self):
        for bad in ({"n_splits": 1}, {"n_repeats": 0}, {"conformal_alpha": 1.5}, {"prep_overrides": {"nonsense": 1}}):
            with pytest.raises(ValueError):
                ValidationConfig.from_dict(bad)
        with pytest.raises(ValueError, match="Unknown configuration"):
            ValidationConfig.from_dict({"n_split": 5})
        assert ValidationConfig.from_dict(ValidationConfig(n_repeats=2).to_dict()).n_repeats == 2

    def test_unknown_and_unavailable_models(self, clinical):
        with pytest.raises(ValueError, match="Unknown model"):
            run_validation(clinical, ValidationConfig(models=["nope"]))
        if not zoo.MODELS["xgboost"].available():
            with pytest.raises(RuntimeError, match="not available"):
                run_validation(clinical, ValidationConfig(models=["xgboost"]))  # never silently replaced by another algorithm

    def test_groups_are_respected_end_to_end(self):
        rng = np.random.default_rng(0)
        people = np.repeat(np.arange(80), 3)
        age = np.repeat(rng.uniform(20, 80, 80), 3)
        X = pd.DataFrame({"a": age * 0.1 + rng.normal(0, 1, 240), "b": rng.normal(size=240)})
        meta = pd.DataFrame({"person": people}, index=[f"r{i}" for i in range(240)])
        res = run_validation(_ds(X, age, meta=meta), ValidationConfig(models=["ridge"], n_repeats=1, n_bootstrap=0,
                                                                      reference_clocks=False, group_column="person"))
        for tr, te in res.splits[0]:
            assert not set(people[tr]) & set(people[te])

    def test_skipped_optional_checks_are_stated_not_silently_dropped(self, monkeypatch, tmp_path):
        """Ablation on a 500-feature array and the published methylation clocks (no coefficient files) cannot run; the report must say so."""
        monkeypatch.setenv("BIOAGE_DATA_DIR", str(tmp_path))
        ds = simulate_methylation(n=150, p=500, n_informative=20, seed=2)
        rep = run_validation(ds, ValidationConfig(models=["ridge"], n_repeats=1, n_bootstrap=0, ablation=True, reference_clocks=True)).report
        assert rep["ablation"]["rows"] == [] and "500 features" in rep["ablation"]["skipped"]
        skipped = {c["clock"]: c for c in rep["reference_clocks"]}
        assert {"horvath2013", "hannum2013"} <= set(skipped)
        assert all(c["state"] == "needs_coefficients" and "coefficient" in c["skipped"] and "metrics" not in c for c in skipped.values())
        json.dumps(rep, allow_nan=False)

    def test_methylation_hyperparameters_and_screening_are_reported(self):
        ds = simulate_methylation(n=200, p=500, n_informative=20, seed=1)
        res = run_validation(ds, ValidationConfig(models=["elasticnet"], n_repeats=1, n_bootstrap=0, reference_clocks=False,
                                                  prep_overrides={"screen_k": 100}))
        o = res.report["models"]["elasticnet"]
        assert o["preprocessing"]["n_features_out"] == 100 and o["preprocessing"]["dropped_by_screen"] > 0
        assert {"alpha", "l1_ratio", "n_nonzero"} <= set(o["hyperparameters"])


# ============================================================================ choosing the best model, and follow-up
class TestNestedSelection:
    def test_each_fold_takes_one_candidates_prediction_and_the_counts_add_up(self, clinical):
        res = run_validation(clinical, ValidationConfig(models=["ridge", "random_forest"], n_repeats=1, n_bootstrap=50,
                                                        reference_clocks=False))
        nested = res.report["nested_selection"]
        assert sum(nested["selected_counts"].values()) == nested["n_choices"] == 5
        oof = res.oof
        for _, te in res.splits[0]:
            fold = oof.iloc[te]
            assert any(np.allclose(fold["nested_selection__pred"], fold[f"{m}__pred"]) for m in ("ridge", "random_forest"))
        best = res.report["models"][res.best_model]["metrics"]["mae"]["mean"]
        assert nested["optimism_mae"] == pytest.approx(nested["metrics"]["mae"]["mean"] - best)
        lo, hi = nested["metrics"]["mae"]["ci95"]
        assert lo <= nested["metrics"]["mae"]["mean"] <= hi

    def test_the_choice_for_a_fold_never_sees_that_fold(self, clinical):
        from bioage.evaluation.protocol import _nested_selection
        X, y = clinical.X, clinical.y.to_numpy(dtype=float)
        cfg = ValidationConfig(models=["ridge", "random_forest"], n_repeats=1)
        protos = {m: zoo.build_pipeline(m, prep_kwargs=zoo.default_prep_kwargs("clinical", X.columns)) for m in cfg.models}
        splits = [make_splits(y, cfg.n_splits, 0)]
        oofs = {m: [np.zeros(y.size)] for m in cfg.models}

        def chosen(target):
            return _nested_selection(X, target, None, splits, cfg.models, protos, oofs, cfg, lambda *a: None, 0.0, None)[1]

        changed = y.copy()
        held_out = splits[0][0][1]
        changed[held_out] = 100.0 - changed[held_out]        # scramble the ages of the first held-out fold only
        assert chosen(changed)[0] == chosen(y)[0]

    def test_it_says_why_it_was_not_run(self, clinical):
        one = run_validation(clinical, ValidationConfig(models=["ridge"], n_repeats=1, n_bootstrap=0, reference_clocks=False))
        off = run_validation(clinical, ValidationConfig(models=["ridge", "elasticnet"], n_repeats=1, n_bootstrap=0,
                                                        reference_clocks=False, nested_selection=False))
        assert "one model" in one.report["nested_selection"]["skipped"]
        assert "turned off" in off.report["nested_selection"]["skipped"]
        assert "nested_selection__pred" not in off.oof.columns

    def test_comparisons_with_the_best_model_are_holm_adjusted(self, clinical_run):
        rows = clinical_run.report["comparisons"]
        assert len(rows) == 2
        for c in rows:
            assert c["corrected_t_test"]["p_value_holm"] >= c["corrected_t_test"]["p_value"]
            assert c["paired_oof"]["wilcoxon_p_holm"] >= c["paired_oof"]["wilcoxon_p"]

    def test_the_best_models_subgroups_are_reported(self, clinical_run, clinical):
        sub = clinical_run.report["subgroups"]
        assert sub["model"] == clinical_run.best_model
        sex = next(c for c in sub["columns"] if c["column"] == "sex")
        assert sum(r["n"] for r in sex["levels"]) == clinical.n_samples
        assert all({"mae", "gap_mean", "coverage", "skill"} <= set(r) for r in sex["levels"])


class TestFollowUp:
    def test_an_outcome_without_follow_up_fails_before_anything_is_trained(self, clinical):
        seen = []
        with pytest.raises(ValueError, match="no follow-up"):
            run_validation(replace(clinical, outcomes=None), ValidationConfig(outcome="mortality"),
                           progress=lambda *a: seen.append(a))
        assert seen == []

    def test_every_model_and_phenoage_are_tested_against_death(self, clinical):
        res = run_validation(clinical, ValidationConfig(models=["ridge", "elasticnet"], n_repeats=1, n_bootstrap=50,
                                                        outcome="mortality"))
        out = res.report["outcomes"]
        assert out["status"] == "ok" and out["outcome"]["type"] == "simulated"
        rows = {r["predictor"]: r for r in out["results"]}
        assert set(rows) == {"ridge", "elasticnet", "phenoage"} and rows["phenoage"]["kind"] == "reference"
        assert all(r["status"] == "ok" and r["p_holm"] >= r["p_lr"] for r in rows.values())
        json.dumps(res.report, allow_nan=False)

    def test_without_the_option_no_outcome_is_analysed(self, clinical_run):
        assert clinical_run.report["outcomes"] is None

    def test_configuration_is_checked_up_front(self):
        for bad, message in (({"outcome": "frailty"}, "outcome"), ({"inner_splits": 1}, "inner_splits"),
                             ({"models": ["nope"]}, "Unknown model"), ({"models": "ridge"}, "list")):
            with pytest.raises(ValueError, match=message):
                ValidationConfig.from_dict(bad)


# ======================================================================== external validation
class TestExternalValidation:
    def test_transfer_between_cohorts_and_shift_diagnostics(self):
        a = simulate_clinical(n=600, seed=1)
        b = simulate_clinical(n=400, seed=2)
        out = external_validation(a, b, "ridge", n_bootstrap=100)
        assert out["n_train"] == 600 and out["n_test"] == 400 and out["n_features"] == 9
        assert out["metrics"]["skill"] > 0.1 and out["metrics"]["mae"] < out["baseline_mae"]
        lo, hi = out["ci95"]["mae"]
        assert lo <= out["metrics"]["mae"] <= hi
        assert out["shift"]["adversarial_auc"] < 0.65  # same generator: the cohorts should be indistinguishable
        assert any("simulated" in w for w in out["warnings"])
        assert not any("easy to tell apart" in w or "Large difference" in w for w in out["warnings"])  # nothing to flag

    def test_a_shifted_cohort_is_detected(self):
        a = simulate_clinical(n=500, seed=1)
        shifted = simulate_clinical(n=500, seed=2)
        X = shifted.X.copy()
        X["albumin_g_L"] -= 6.0
        X["creatinine_umol_L"] *= 1.35
        b = Dataset(id="shifted", name="shifted", X=X, y=shifted.y, meta=shifted.meta, modality="clinical", provenance=shifted.provenance)
        out = external_validation(a, b, "ridge", n_bootstrap=0)
        assert out["shift"]["adversarial_auc"] > 0.9
        assert out["shift"]["largest_standardised_mean_differences"][0]["feature"] in ("albumin_g_L", "creatinine_umol_L")
        assert any("bias" in w.lower() for w in out["warnings"])
        assert any("easy to tell apart" in w for w in out["warnings"])
        large = next(w for w in out["warnings"] if w.startswith("Large difference"))
        assert "albumin_g_L" in large and "creatinine_umol_L" in large and "SD" in large
        assert out["shift"]["thresholds"] == {"adversarial_auc": 0.70, "abs_smd": 0.5}

    def test_shift_warnings_on_the_numbers_of_a_real_nhanes_cross_cycle_run(self):
        """Audit regression: NHANES 2017-18 vs 2015-16 gave AUC 0.87 and albumin +0.78 SD, and the 2.0 report showed no warning."""
        from bioage.evaluation.external import shift_warnings
        got = shift_warnings({"adversarial_auc": 0.868, "largest_standardised_mean_differences": [
            {"feature": "albumin_g_L", "smd": 0.78}, {"feature": "alp_U_L", "smd": -0.35}]})
        assert len(got) == 2 and "0.87" in got[0] and "albumin_g_L (+0.78 SD)" in got[1] and "alp_U_L" not in got[1]

    def test_shift_warning_thresholds_are_inclusive_and_quiet_below(self):
        from bioage.evaluation.external import shift_warnings

        def row(smd):
            return [{"feature": "f", "smd": smd}]

        assert shift_warnings({"adversarial_auc": 0.70, "largest_standardised_mean_differences": row(0.5)}) != []
        assert len(shift_warnings({"adversarial_auc": 0.70, "largest_standardised_mean_differences": row(-0.5)})) == 2
        assert shift_warnings({"adversarial_auc": 0.699, "largest_standardised_mean_differences": row(0.499)}) == []
        assert shift_warnings({"adversarial_auc": None, "largest_standardised_mean_differences": []}) == []
        many = [{"feature": f"f{i}", "smd": 1.0 + i} for i in range(5)]
        assert "and 2 more" in shift_warnings({"adversarial_auc": 0.5, "largest_standardised_mean_differences": many})[0]

    def test_age_range_mismatch_and_modality_mismatch(self):
        a = simulate_clinical(n=500, seed=1)
        young = simulate_clinical(n=300, seed=2)
        b = Dataset(id="young", name="y", X=young.X, y=young.y.clip(20, 35), meta=young.meta, modality="clinical", provenance=young.provenance)
        out = external_validation(a, b, "ridge", n_bootstrap=0)
        assert out["age_range"]["test"][1] <= 35
        with pytest.raises(ValueError, match="modalities"):
            external_validation(a, simulate_methylation(n=60, p=100, n_informative=5), "ridge")


class TestGroupedRows:
    """Repeated examinations of one person must not be treated as independent anywhere."""

    def test_the_bootstrap_draws_whole_groups(self):
        rng = np.random.default_rng(0)
        y = rng.uniform(20, 80, 120)
        err = rng.normal(0, 5, 120)
        rows = st.bootstrap_ci(y, y + err, metrics=("mae",), n_boot=600)["mae"]
        copies = st.bootstrap_ci(np.tile(y, 5), np.tile(y + err, 5), metrics=("mae",), n_boot=600, groups=np.tile(np.arange(120), 5))["mae"]
        naive = st.bootstrap_ci(np.tile(y, 5), np.tile(y + err, 5), metrics=("mae",), n_boot=600)["mae"]
        width = lambda ci: ci[1] - ci[0]
        assert width(copies) == pytest.approx(width(rows), rel=0.15) and width(naive) < 0.6 * width(copies)
        assert st.group_codes(["a", "b", None, "nan", ""]) is None          # missing values never form one big group
        assert st.group_codes(["a", "b", "a"]).tolist() == [0, 1, 0]

    def test_permuted_ages_move_between_groups_and_keep_offsets(self):
        codes = np.repeat(np.arange(30), 3)
        y = np.repeat(np.linspace(30, 70, 30), 3) + np.tile([0.0, 2.0, 4.0], 30)
        shuffled = protocol._permuted_ages(y, codes, np.random.default_rng(1))
        np.testing.assert_allclose(np.diff(shuffled.reshape(30, 3), axis=1), np.diff(y.reshape(30, 3), axis=1))
        np.testing.assert_allclose(np.sort(shuffled.reshape(30, 3)[:, 0]), np.sort(y.reshape(30, 3)[:, 0]))
        assert not np.allclose(shuffled, y)

    def test_too_few_groups_skip_nested_selection_instead_of_failing(self):
        ds = simulate_clinical(n=120, seed=1)
        ds = replace(ds, meta=ds.meta.assign(group=[f"g{i % 2}" for i in range(ds.n_samples)]))
        res = run_validation(ds, ValidationConfig(models=["ridge", "elasticnet"], n_splits=2, n_repeats=1, n_bootstrap=0,
                                                  permutation_runs=0, stress=False, ablation=False, reference_clocks=False,
                                                  group_column="group"))
        assert "at least two groups" in res.report["nested_selection"]["skipped"]

    def test_the_audit_names_group_problems(self):
        ds = simulate_clinical(n=120, seed=1)
        shared = replace(ds, meta=ds.meta.assign(group=[f"g{i % 3}" for i in range(ds.n_samples)]))
        codes = lambda audit: {f["code"] for f in audit["findings"]}
        assert "unused_group_column" in codes(audit_dataset(shared, n_splits=5))
        assert "too_few_groups" in codes(audit_dataset(shared, n_splits=5, group_column="group"))
        assert not codes(audit_dataset(ds, n_splits=5)) & {"unused_group_column", "too_few_groups"}
