"""The run store and model bundles: a run is a directory of plain files; a bundle predicts with honest uncertainty."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import time

import joblib
import numpy as np
import pytest

from bioage import runs
from bioage.data import catalog
from bioage.data.synthetic import simulate_clinical, simulate_methylation
from bioage.evaluation.protocol import ValidationConfig, run_validation
from bioage.models.bundle import BUNDLE_FILE, META_FILE, ModelBundle, fit_bundle
from bioage.reporting import render_html, render_markdown

FAST = {"n_repeats": 1, "n_splits": 3, "n_bootstrap": 0, "models": ["ridge"], "reference_clocks": False}


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """One completed run with every optional section switched on, shared by the read-only tests."""
    root = tmp_path_factory.mktemp("shared")
    mp = pytest.MonkeyPatch()
    mp.setenv("BIOAGE_DATA_DIR", str(root / "data"))
    mp.setenv("BIOAGE_RUNS_DIR", str(root / "runs"))
    try:
        ds = catalog.build_source("synthetic_clinical")
        cfg = {**FAST, "models": ["ridge", "random_forest"], "n_bootstrap": 50, "permutation_runs": 2, "stress": True,
               "ablation": True, "reference_clocks": True}
        rid = runs.create_run(ds.id, cfg, label="shared run")
        status = runs.execute_run(rid)
        assert status["state"] == "completed", status
        yield {"data": root / "data", "runs": root / "runs", "id": rid, "ds": ds}
    finally:
        mp.undo()


@pytest.fixture
def use_shared(shared, monkeypatch):
    monkeypatch.setenv("BIOAGE_DATA_DIR", str(shared["data"]))
    monkeypatch.setenv("BIOAGE_RUNS_DIR", str(shared["runs"]))
    return shared


def _small_run(label="t", cfg=None, dataset_id="synthetic_clinical"):
    if not (catalog.valid_dataset_id(dataset_id) and (catalog.paths.datasets_dir() / dataset_id / "dataset.json").exists()):
        catalog.build_source(dataset_id)
    return runs.create_run(dataset_id, {**FAST, **(cfg or {})}, label=label)


# ----------------------------------------------------------------------------------------------- ids
def test_run_ids_are_validated_and_cannot_escape_the_store():
    assert runs.valid_run_id("20261119-081500-a1b2c3")
    for bad in ["../x", "20261119-081500-A1B2C3", "", None, "20261119-081500-a1b2c3/../..", "abc", 12]:
        assert not runs.valid_run_id(bad)
    with pytest.raises(ValueError):
        runs.run_dir("../../etc")
    with pytest.raises(FileNotFoundError):
        runs.get_run("20990101-000000-000000")


def test_create_run_validates_the_request_before_storing_anything():
    catalog.build_source("synthetic_clinical")
    with pytest.raises(FileNotFoundError):
        runs.create_run("synthetic_methylation")
    with pytest.raises(ValueError):
        runs.create_run("../etc/passwd")
    with pytest.raises(ValueError):
        runs.create_run("synthetic_clinical", kind="bogus")
    with pytest.raises(ValueError, match="Unknown configuration"):
        runs.create_run("synthetic_clinical", {"n_split": 5})
    with pytest.raises(ValueError, match="n_splits"):
        runs.create_run("synthetic_clinical", {"n_splits": 1})
    with pytest.raises(ValueError, match="test_dataset_id"):
        runs.create_run("synthetic_clinical", kind="external")
    with pytest.raises(ValueError, match="unknown or unavailable"):
        runs.create_run("synthetic_clinical", kind="external", test_dataset_id="synthetic_clinical", model="deep_magic")
    assert runs.list_runs() == []


# -------------------------------------------------------------------------------- a completed run
def test_completed_run_has_every_artifact(use_shared):
    r = runs.get_run(use_shared["id"])
    assert r["state"] == "completed" and r["progress"] == 1.0 and r["spec"]["label"] == "shared run"
    assert {"spec.json", "status.json", "report.json", "report.html", "predictions.csv", "model.joblib", "model.json",
            "explanation.json"} <= set(r["artifacts"])
    s = r["summary"]
    assert s["kind"] == "validation" and s["data_kind"] == "synthetic" and s["best_model"] in ("ridge", "random_forest")
    assert 0 < s["mae"] < s["mae"] / max(1e-9, 1 - s["skill"]) + 1e-9
    rep = runs.load_report(use_shared["id"])
    assert rep["kind"] == "validation" and rep["run"]["run_id"] == use_shared["id"]
    assert rep["permutation"]["n_permutations"] == 2 and rep["stress"] and rep["ablation"]
    assert [c["clock"] for c in rep["reference_clocks"]] == ["phenoage"]


def test_predictions_file_matches_the_report(use_shared):
    rep, pred = runs.load_report(use_shared["id"]), runs.load_predictions(use_shared["id"])
    for m in ("ridge", "random_forest", "mean"):
        mae = float(np.mean(np.abs(pred[f"{m}__pred"] - pred["chronological_age"])))
        assert mae == pytest.approx(rep["models"][m]["metrics"]["mae"]["mean"], abs=1e-4)  # one repeat: identical
    assert pred.shape[0] == use_shared["ds"].n_samples and "meta__sex" in pred.columns


def test_html_report_is_self_contained_and_labelled(use_shared):
    html = (use_shared["runs"] / use_shared["id"] / "report.html").read_text()
    assert "Simulated data" in html and "Figure 1." in html and "Mean-age baseline" in html
    for forbidden in ("<script", "src=", 'href="http', "@import", "url(http"):
        assert forbidden not in html
    assert html.count("<svg") >= 4 and html.count("<table") >= 6 and html.count("<details>") >= 3  # charts have table twins
    # A collapsed <details> prints as nothing, so every table also has a copy that only the print stylesheet shows.
    assert html.count('<div class="twin-print">') == html.count("<details>")
    assert ".twin-print{display:none}" in html and "@media print" in html and ".twin-print{display:block" in html
    md = render_markdown(runs.load_report(use_shared["id"]))
    assert "| Method |" in md and "simulated" in md.lower()


def test_phenoage_is_listed_apart_from_the_ranked_comparison(use_shared):
    """PhenoAge takes age as an input, so drawing its error next to age-blind models would mislead."""
    html = (use_shared["runs"] / use_shared["id"] / "report.html").read_text()
    figure_one = re.search(r"<figure.*?</figure>", html, re.S).group(0)
    assert "Mean absolute error by method" in figure_one and "PhenoAge" not in figure_one
    block = html.split("Reference formulas, not ranked", 1)[1]
    assert "PhenoAge (blood chemistry)" in block and "It takes chronological age as one of its inputs." in block
    md = render_markdown(runs.load_report(use_shared["id"]))
    assert "(published formula)" not in md and "not ranked against the trained models" in md.lower()


def test_reports_written_before_2_1_keep_phenoage_apart_too(use_shared):
    """Version 2.0 reports carry no ranking flag; viewing one in a newer version must not put PhenoAge back in the figure."""
    rep = runs.load_report(use_shared["id"])
    for c in rep["reference_clocks"]:
        for key in ("rankable", "not_ranked_because", "uses_age_as_input", "fitted_on_this_dataset"):
            c.pop(key, None)
    html = render_html(rep)
    assert "PhenoAge" not in re.search(r"<figure.*?</figure>", html, re.S).group(0)
    assert "It takes chronological age as one of its inputs." in html.split("Reference formulas, not ranked", 1)[1]


def test_an_external_run_is_stamped_mixed_when_the_two_cohorts_differ_in_kind():
    base = {"kind": "external", "model": "ridge", "metrics": {"mae": 5.0, "r2": 0.5, "skill": 0.4}, "n_test": 10}
    for train, test, expected in [("real", "real", "real"), ("synthetic", "synthetic", "synthetic"),
                                  ("real", "synthetic", "mixed"), ("synthetic", "real", "mixed"), ("real", "upload", "mixed")]:
        got = runs.summarise_report({**base, "train": {"kind": train}, "test": {"kind": test}})
        assert got["data_kind"] == expected, (train, test)


def test_report_escapes_untrusted_names(use_shared):
    rep = runs.load_report(use_shared["id"])
    oof = runs.load_predictions(use_shared["id"]).set_index("sample_id")
    rep["dataset"]["name"] = "<script>alert(1)</script>"
    rep["run"]["label"] = "x\"><img src=x onerror=alert(1)>"
    best = rep["best_model"]
    rep["importance"][best]["features"][0]["name"] = "<b onmouseover=1>feat"
    labelled = render_html(rep, oof=oof)
    rep["run"]["label"] = None  # the title then falls back to the dataset name
    unlabelled = render_html(rep, oof=oof)
    for html in (labelled, unlabelled):
        assert "<script>alert" not in html and "<img src=x" not in html and "<b onmouseover" not in html
        assert "&lt;b onmouseover=1&gt;feat" in html
    assert "&lt;img src=x" in labelled and "&lt;script&gt;alert(1)&lt;/script&gt;" in unlabelled


def test_explanation_is_efficient_and_labelled_with_its_method(use_shared):
    ex = runs.load_explanation(use_shared["id"])
    assert ex["summary"]["method"] in ("linear_exact", "sampling_shapley", "shap_tree")
    assert ex["summary"]["max_efficiency_error"] <= ex["summary"]["efficiency_tolerance"]
    assert ex["points"] and all(len(v["value"]) == len(v["phi"]) for v in ex["points"].values())


# ------------------------------------------------------------------------------------------- bundles
def test_bundle_predicts_with_intervals_and_acceleration(use_shared):
    b = runs.load_bundle(use_shared["id"])
    ds = use_shared["ds"]
    X, age = ds.X.iloc[:25], ds.y.iloc[:25].to_numpy()
    out = b.predict(X, age)
    np.testing.assert_allclose(out["predicted_age"], b.pipeline.predict(X))
    hw = runs.load_report(use_shared["id"])["models"][b.model_id]["conformal"]["half_width_deploy"]
    np.testing.assert_allclose(out["upper"] - out["lower"], 2 * hw)
    np.testing.assert_allclose(out["acceleration_raw"], out["predicted_age"] - age)
    np.testing.assert_allclose(out["acceleration_residual"],
                               out["predicted_age"] - (b.calibration["intercept"] + b.calibration["slope"] * age))
    assert (out["n_features_outside_training_range"] == 0).all() and (out["n_features_missing"] == 0).all()
    assert b.dataset_kind == "synthetic" and b.dataset_fingerprint == ds.fingerprint()


def test_bundle_flags_out_of_range_and_survives_missing_values(use_shared):
    b = runs.load_bundle(use_shared["id"])
    X = use_shared["ds"].X.iloc[:5].copy()
    X.iloc[0, 0] = X.iloc[:, 0].max() * 10
    X.iloc[1, 1] = np.nan
    out = b.predict(X)
    assert out["n_features_outside_training_range"].iloc[0] >= 1 and out["n_features_missing"].iloc[1] == 1
    assert np.isfinite(out["predicted_age"]).all() and "acceleration_raw" not in out
    assert any("missing" in w for w in b.check_inputs(X))
    with pytest.raises(ValueError, match="Missing required"):
        b.predict(X.drop(columns=[X.columns[0]]))
    with pytest.raises(ValueError, match="one value per row"):
        b.predict(X, [40, 50])


def test_bundle_with_a_wrong_checksum_or_wrong_type_is_refused(use_shared, tmp_path):
    src = use_shared["runs"] / use_shared["id"]
    bad = tmp_path / "tampered"
    bad.mkdir()
    for name in (BUNDLE_FILE, META_FILE):
        shutil.copy(src / name, bad / name)
    ModelBundle.load(bad)  # intact copy loads
    with open(bad / BUNDLE_FILE, "ab") as fh:
        fh.write(b"\x00")
    with pytest.raises(ValueError, match="checksum"):
        ModelBundle.load(bad)
    other = tmp_path / "other"
    other.mkdir()
    joblib.dump({"not": "a bundle"}, other / BUNDLE_FILE)
    (other / META_FILE).write_text(json.dumps({"bundle_sha256": hashlib.sha256((other / BUNDLE_FILE).read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="not a BioAge-X model bundle"):
        ModelBundle.load(other)
    with pytest.raises(FileNotFoundError):
        ModelBundle.load(tmp_path / "nothing")


class _Tripwire:
    def __reduce__(self):  # unpickling this object calls _trip()
        return (_trip, ())


_TRIPPED: list = []


def _trip():
    _TRIPPED.append(1)
    return {"tripped": True}


def test_a_bundle_without_a_recorded_checksum_is_refused_before_it_is_unpickled(tmp_path):
    folder = tmp_path / "no_meta"
    folder.mkdir()
    joblib.dump(_Tripwire(), folder / BUNDLE_FILE)
    with pytest.raises(ValueError, match="checksum"):
        ModelBundle.load(folder)
    (folder / META_FILE).write_text(json.dumps({"bundle_sha256": None}))
    with pytest.raises(ValueError, match="checksum"):
        ModelBundle.load(folder)
    (folder / META_FILE).write_text(json.dumps({"bundle_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="checksum"):
        ModelBundle.load(folder)
    assert _TRIPPED == []  # none of the refusals ran the pickle


def test_bundle_metadata_is_readable_json_without_unpickling(use_shared):
    meta = json.loads((use_shared["runs"] / use_shared["id"] / META_FILE).read_text())
    assert meta["dataset_kind"] == "synthetic" and meta["n_features"] == 9 and meta["bundle_sha256"]
    assert meta["interval"]["alpha"] == 0.1 and "preprocessing" in meta and "feature_ranges" in meta["training"]


# -------------------------------------------------------------------------------- failure and control
def test_a_run_blocked_by_the_audit_records_why_and_trains_nothing():
    ds = simulate_clinical(n=200, seed=1)
    leaky = dataclasses.replace(ds, id="leaky_age_copy", X=ds.X.assign(age_copy=ds.y))
    catalog.save_dataset(leaky)
    rid = runs.create_run("leaky_age_copy", FAST)
    st = runs.execute_run(rid)
    assert st["state"] == "failed" and st["error_kind"] == "audit" and "blocked" in st["error"].lower()
    files = set(runs.get_run(rid)["artifacts"])
    assert "audit.json" in files and "model.joblib" not in files and "report.json" not in files
    assert any(f["severity"] == "critical" for f in json.loads((runs.run_dir(rid) / "audit.json").read_text())["findings"])


def test_cancelled_run_stops_cleanly():
    rid = _small_run()
    st = runs.execute_run(rid, should_stop=lambda: True)
    assert st["state"] == "cancelled" and "model.joblib" not in runs.get_run(rid)["artifacts"]


def test_unexpected_errors_are_recorded_with_a_traceback(monkeypatch):
    rid = _small_run()

    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(runs, "run_validation", boom)
    st = runs.execute_run(rid)
    assert st["state"] == "failed" and st["error_kind"] == "exception" and "disk on fire" in st["error"]
    assert "Traceback" in (runs.run_dir(rid) / "error.log").read_text()


def test_recover_marks_interrupted_runs_as_failed_and_leaves_others_alone():
    stale, fresh = _small_run("stale"), _small_run("fresh")
    runs._set_status(stale, state="running")
    done = _small_run("done")
    runs.execute_run(done)
    assert runs.RunManager().recover() == 2  # queued ("fresh") and running ("stale") are both unfinished
    assert runs.get_run(stale)["error_kind"] == "interrupted" and runs.get_run(fresh)["state"] == "failed"
    assert runs.get_run(done)["state"] == "completed"


def test_manager_runs_jobs_in_the_background_and_reports_progress():
    mgr = runs.RunManager()
    try:
        rid = _small_run("bg")
        mgr.submit(rid)
        deadline = time.time() + 90
        while time.time() < deadline and runs.get_run(rid)["state"] not in ("completed", "failed", "cancelled"):
            time.sleep(0.2)
        r = runs.get_run(rid)
        assert r["state"] == "completed", r
        assert mgr.cancel(rid) is False  # nothing left to cancel
    finally:
        mgr.shutdown()


def test_the_progress_of_a_run_never_moves_backwards(monkeypatch):
    # Version 2.0 showed 100% when the validation ended and 92% while the final model was fitted afterwards.
    seen = []
    original = runs._set_status

    def spy(run_id, **updates):
        if "progress" in updates:
            seen.append(updates["progress"])
        return original(run_id, **updates)

    monkeypatch.setattr(runs, "_set_status", spy)
    rid = _small_run("monotone", {"permutation_runs": 2, "ablation": True, "stress": True})
    assert runs.execute_run(rid)["state"] == "completed"
    assert len(seen) > 5 and seen == sorted(seen), seen
    assert seen[-1] == 1.0 and max(seen[:-1]) < 1.0


def test_cancelling_before_the_job_starts(monkeypatch):
    mgr = runs.RunManager(max_workers=1)
    try:
        gate = runs.threading.Event()
        first = _small_run("blocker")
        second = _small_run("victim")
        orig = runs.execute_run
        monkeypatch.setattr(runs, "execute_run", lambda rid, should_stop=None: (gate.wait(5), orig(rid, should_stop=should_stop))[1])
        mgr.submit(first)
        mgr.submit(second)
        assert mgr.cancel(second) is True
        gate.set()
        deadline = time.time() + 60
        while time.time() < deadline and runs.get_run(second)["state"] in ("queued", "running"):
            time.sleep(0.1)
        assert runs.get_run(second)["state"] == "cancelled"
    finally:
        mgr.shutdown()


def test_delete_run_rules():
    rid = _small_run()
    runs._set_status(rid, state="running")
    with pytest.raises(ValueError, match="Cancel"):
        runs.delete_run(rid)
    runs._set_status(rid, state="failed")
    assert runs.delete_run(rid) is True and not runs.run_dir(rid).exists()
    assert runs.delete_run(rid) is False
    assert runs.list_runs() == []


# ------------------------------------------------------------------------------------- external run
def test_external_validation_run_end_to_end():
    train = simulate_clinical(n=300, seed=1)
    test = dataclasses.replace(simulate_clinical(n=120, seed=2), id="sim_other_site", name="Simulated other site")
    catalog.save_dataset(dataclasses.replace(train, id="sim_main_site", name="Simulated main site"))
    catalog.save_dataset(test)
    rid = runs.create_run("sim_main_site", {"seed": 3, "n_bootstrap": 100}, kind="external", test_dataset_id="sim_other_site", model="ridge")
    st = runs.execute_run(rid)
    assert st["state"] == "completed", st
    r = runs.get_run(rid)
    assert r["summary"]["kind"] == "external" and r["summary"]["n_test"] == 120 and np.isfinite(r["summary"]["mae"])
    rep = runs.load_report(rid)
    assert rep["schema"] == "bioage-external/1" and rep["train"]["kind"] == rep["test"]["kind"] == "synthetic"
    assert any("simulated" in w.lower() for w in rep["warnings"])
    pred = runs.load_predictions(rid)
    assert list(pred.columns) == ["sample_id", "chronological", "predicted"] and len(pred) == 120
    html = (runs.run_dir(rid) / "report.html").read_text()
    assert "Simulated data" in html and "Figure 1." in html and "Standardised mean difference" in html and "<script" not in html
    assert "model.joblib" not in r["artifacts"]  # external validation produces a report, not a deployable model


def test_a_methylation_bundle_flags_values_that_cannot_be_beta_values():
    ds = simulate_methylation(n=80, p=60, n_informative=10, seed=4)
    result = run_validation(ds, ValidationConfig(n_repeats=1, n_splits=3, n_bootstrap=0, models=["ridge"]))
    bundle = fit_bundle(ds, result)
    X = ds.X.iloc[:3].copy()
    X.iloc[1, :2] = [1.7, -0.2]
    out = bundle.predict(X)
    assert out["n_implausible_inputs"].tolist() == [0, 2, 0] and out["plausible_prediction"].all()
    assert any("far outside" in w for w in bundle.check_inputs(X))
