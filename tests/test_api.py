"""The HTTP API, exercised over a real socket (uvicorn in a thread, requests as the client)."""

from __future__ import annotations

import threading
import time

import pytest
import requests

pytest.importorskip("uvicorn")
pytest.importorskip("starlette")
pytest.importorskip("multipart")
import uvicorn  # noqa: E402

from bioage import runs  # noqa: E402
from bioage.data import catalog  # noqa: E402
from bioage.data.synthetic import simulate_clinical  # noqa: E402
from tests.helpers.fixtures import nhanes_dataset, serve_mortality  # noqa: E402

FAST = {"n_repeats": 1, "n_splits": 3, "n_bootstrap": 0, "models": ["ridge"], "reference_clocks": False}


class Client:
    def __init__(self, base: str):
        self.base = base

    def req(self, method, path, **kw):
        kw.setdefault("timeout", 30)
        return requests.request(method, self.base + path, **kw)

    def get(self, path, **kw):
        return self.req("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.req("POST", path, json=body, **kw) if body is not None or "files" not in kw else self.req("POST", path, **kw)

    def delete(self, path, **kw):
        return self.req("DELETE", path, **kw)

    def wait_run(self, rid, timeout=120):
        end = time.time() + timeout
        while time.time() < end:
            r = self.get(f"/api/runs/{rid}").json()
            if r["state"] in ("completed", "failed", "cancelled"):
                return r
            time.sleep(0.15)
        raise AssertionError("run did not finish")

    def build(self, source="synthetic_clinical"):
        job = self.post("/api/datasets/build", {"source_id": source}).json()
        end = time.time() + 60
        while job["state"] in ("queued", "running") and time.time() < end:
            time.sleep(0.1)
            job = self.get(f"/api/jobs/{job['job_id']}").json()
        assert job["state"] == "completed", job
        return job["dataset_id"]


@pytest.fixture(scope="module")
def base_url():
    from bioage.web.app import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    end = time.time() + 15
    while not (server.started and server.servers) and time.time() < end:
        time.sleep(0.05)
    assert server.started, "server did not start"
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    t.join(15)


@pytest.fixture
def api(base_url):
    return Client(base_url)


@pytest.fixture
def done_run(api):
    ds_id = api.build()
    r = api.post("/api/runs", {"dataset_id": ds_id, "config": {**FAST, "models": ["ridge", "random_forest"]}, "label": "api test"})
    assert r.status_code == 201, r.text
    rid = r.json()["run_id"]
    assert api.wait_run(rid)["state"] == "completed"
    return rid


# ------------------------------------------------------------------------------------------- basics
def test_health_overview_catalogue_and_models(api):
    assert api.get("/api/health").json()["status"] == "ok"
    ov = api.get("/api/overview").json()
    assert ov["n_datasets"] == 0 and ov["n_runs"] == 0 and set(ov["optional_packages"]) == {"xgboost", "shap"}
    src = {s["id"]: s for s in api.get("/api/sources").json()["sources"]}
    assert src["nhanes_2017_2018"]["status"] == "not_downloaded" and src["synthetic_clinical"]["status"] == "not_generated"
    m = api.get("/api/models").json()
    assert {x["id"] for x in m["models"]} >= {"mean", "ridge", "elasticnet", "random_forest"} and m["config_defaults"]["n_splits"] == 5
    assert "ridge" in m["defaults"]["clinical"]
    css = api.get("/tokens.css")
    assert css.status_code == 200 and "--s1" in css.text and css.headers["content-type"].startswith("text/css")


def test_security_headers_host_and_origin_checks(api, base_url):
    r = api.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff" and "frame-ancestors" in r.headers["content-security-policy"]
    assert r.headers["cache-control"] == "no-store" and "script-src" not in r.headers["content-security-policy"].replace("default-src", "")
    bad = api.get("/api/health", headers={"Host": "evil.example.com"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_host"
    cross = api.post("/api/datasets/build", {"source_id": "synthetic_clinical"}, headers={"Origin": "https://evil.example.com"})
    assert cross.status_code == 403 and cross.json()["error"]["code"] == "bad_origin"
    same = api.post("/api/datasets/build", {"source_id": "nope"}, headers={"Origin": base_url})
    assert same.status_code == 400  # passed the origin check, then failed validation


def test_errors_are_json_and_do_not_leak_paths_or_internals(api, monkeypatch, tmp_path):
    assert api.get("/api/runs/not-an-id").status_code == 400
    r = api.get("/api/runs/20990101-000000-000000")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found" and str(tmp_path) not in r.text
    assert api.get("/api/datasets/Bad..Id").status_code == 400
    assert api.get("/api/datasets/nothing-here").status_code == 404
    assert api.post("/api/runs", {"dataset_id": "synthetic_clinical"}).status_code == 404
    assert api.post("/api/runs", ["not", "an", "object"]).status_code == 400
    assert api.req("POST", "/api/runs", data="{not json", headers={"Content-Type": "application/json"}).status_code == 400
    assert api.get("/api/jobs/doesnotexist").status_code == 404

    def boom():
        raise RuntimeError("secret internal detail /root/.ssh/id_rsa")

    monkeypatch.setattr(runs, "list_runs", lambda *a, **k: boom())
    r = api.get("/api/runs")
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error" and "secret" not in r.text and "id_rsa" not in r.text


# -------------------------------------------------------------------------------------------- data
def test_build_a_simulated_dataset_and_inspect_it(api):
    ds_id = api.build()
    listed = api.get("/api/datasets").json()["datasets"]
    assert [d["id"] for d in listed] == [ds_id] and listed[0]["kind"] == "synthetic" and listed[0]["n_samples"] == 800
    d = api.get(f"/api/datasets/{ds_id}").json()
    assert d["n_features_total"] == 9 and "albumin_g_L" in d["feature_names"] and d["feature_units"]
    a = api.post("/api/audit", {"dataset_id": ds_id}).json()
    assert a["ok"] is True and a["n_samples"] == 800
    assert api.get("/api/sources").json()["sources"][0]["status"] in ("not_downloaded", "ready", "not_generated")
    assert api.post("/api/datasets/build", {"source_id": "nope"}).status_code == 400
    clk = {c["id"]: c for c in api.get(f"/api/clocks?dataset_id={ds_id}").json()["clocks"]}
    assert clk["phenoage"]["state"] == "ready" and clk["horvath2013"]["state"] in ("needs_coefficients", "not_applicable")
    assert api.delete(f"/api/datasets/{ds_id}").json() == {"deleted": True}
    assert api.get("/api/datasets").json()["datasets"] == []


def test_upload_a_csv_and_get_clear_errors(api):
    ds = simulate_clinical(n=60, seed=4)
    df = ds.X.copy()
    df.insert(0, "age", ds.y.to_numpy())
    buf = df.to_csv(index=False).encode()
    r = api.post("/api/datasets/upload", files={"file": ("cohort.csv", buf, "text/csv")}, data={"name": "My cohort", "age_column": "age"})
    assert r.status_code == 201, r.text
    d = r.json()["dataset"]
    assert d["kind"] == "upload" and d["n_samples"] == 60 and d["id"].startswith("upload-my-cohort-")
    r = api.post("/api/datasets/upload", files={"file": ("c.csv", buf, "text/csv")}, data={"name": "x", "age_column": "years"})
    assert r.status_code == 400 and "No age column named 'years'" in r.json()["error"]["message"]
    r = api.post("/api/datasets/upload", files={"file": ("c.csv", b"age,a\n1,2\n", "text/csv")}, data={"name": "tiny"})
    assert r.status_code == 400 and "at least 20" in r.json()["error"]["message"]
    r = api.req("POST", "/api/datasets/upload", data={"name": "no file"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "no_file"


def test_an_oversized_upload_is_refused_as_too_large(api, monkeypatch):
    monkeypatch.setattr("bioage.web.app.MAX_BYTES", 4096)   # a file just over the limit passes the request-size check
    r = api.post("/api/datasets/upload", files={"file": ("big.csv", b"x" * 4097, "text/csv")}, data={"name": "big"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large", r.text
    assert api.get("/api/datasets").json()["datasets"] == []


# --------------------------------------------------------------------------------------------- runs
def test_run_lifecycle_and_artifacts(api, done_run):
    rid = done_run
    run = api.get(f"/api/runs/{rid}").json()
    assert run["state"] == "completed" and run["summary"]["data_kind"] == "synthetic" and run["spec"]["label"] == "api test"
    assert [r["run_id"] for r in api.get("/api/runs").json()["runs"]] == [rid]
    rep = api.get(f"/api/runs/{rid}/report").json()
    assert rep["kind"] == "validation" and rep["best_model"] in ("ridge", "random_forest")
    pred = api.get(f"/api/runs/{rid}/predictions").json()
    assert pred["truncated"] is False and pred["n_total"] == 800 and "chronological_age" in pred["data"]
    assert len(pred["data"]["chronological_age"]) == 800
    html = api.get(f"/api/runs/{rid}/report.html")
    assert html.headers["content-type"].startswith("text/html") and "sandbox" in html.headers["content-security-policy"]
    assert "Simulated data" in html.text and "attachment" in api.get(f"/api/runs/{rid}/report.html?download=1").headers["content-disposition"]
    assert api.get(f"/api/runs/{rid}/report.md").text.startswith("# Validation on")
    csv = api.get(f"/api/runs/{rid}/predictions.csv")
    assert csv.headers["content-disposition"].startswith("attachment") and csv.text.splitlines()[0].startswith("sample_id,chronological_age")
    model = api.get(f"/api/runs/{rid}/model").json()
    assert "bundle_sha256" not in model and model["dataset_kind"] == "synthetic" and "albumin_g_L" in model["feature_ranges"] if "feature_ranges" in model else True
    assert model["training"]["feature_ranges"]["albumin_g_L"]["median"] > 0
    summary = api.get(f"/api/runs/{rid}/explanation").json()["summary"]
    assert summary["max_efficiency_error"] <= summary["efficiency_tolerance"]
    assert api.post(f"/api/runs/{rid}/cancel").json() == {"cancelled": False}
    assert api.delete(f"/api/runs/{rid}").json() == {"deleted": True}
    assert api.get(f"/api/runs/{rid}").status_code == 404


def test_a_large_predictions_table_is_sampled_for_plots_but_reports_the_true_size(api, done_run, monkeypatch):
    monkeypatch.setattr("bioage.web.app.MAX_PREDICTION_POINTS", 100)
    pred = api.get(f"/api/runs/{done_run}/predictions").json()
    assert pred["truncated"] is True and pred["n_total"] == 800 and pred["n_returned"] == 100
    assert all(len(v) == 100 for v in pred["data"].values())
    assert len(api.get(f"/api/runs/{done_run}/predictions.csv").text.strip().splitlines()) == 801  # the download keeps every row


def test_invalid_run_requests_are_rejected_with_messages(api):
    ds_id = api.build()
    for body, needle in [({"dataset_id": ds_id, "config": {"n_splits": 1}}, "n_splits"), ({"dataset_id": ds_id, "config": {"bogus": 1}}, "Unknown configuration"),
                         ({"dataset_id": ds_id, "kind": "external"}, "test_dataset_id"), ({"dataset_id": ds_id, "label": "x" * 200}, "label")]:
        r = api.post("/api/runs", body)
        assert r.status_code == 400 and needle in r.json()["error"]["message"], (body, r.text)
    assert api.get("/api/runs").json()["runs"] == []


def test_a_leaky_dataset_is_blocked_and_the_reason_is_available(api):
    ds = simulate_clinical(n=120, seed=2)
    df = ds.X.copy()
    df.insert(0, "age", ds.y.to_numpy())
    df["age_in_days"] = df["age"] * 365.25
    up = api.post("/api/datasets/upload", files={"file": ("l.csv", df.to_csv(index=False).encode(), "text/csv")}, data={"name": "leaky"})
    ds_id = up.json()["dataset"]["id"]
    audit = api.post("/api/audit", {"dataset_id": ds_id}).json()
    assert audit["ok"] is False
    rid = api.post("/api/runs", {"dataset_id": ds_id, "config": FAST}).json()["run_id"]
    run = api.wait_run(rid)
    assert run["state"] == "failed" and run["error_kind"] == "audit" and "audit.json" in run["artifacts"]
    stored = api.get(f"/api/runs/{rid}/audit")
    assert stored.status_code == 200 and stored.json()["ok"] is False
    assert any(f["severity"] == "critical" for f in stored.json()["findings"])
    (runs.run_dir(rid) / "audit.json").unlink()
    gone = api.get(f"/api/runs/{rid}/audit")
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "no_audit"


# ---------------------------------------------------------------------------------------- predicting
def test_predict_with_intervals_acceleration_and_an_explanation(api, done_run):
    rid = done_run
    model = api.get(f"/api/runs/{rid}/model").json()
    feats = model["feature_names"]
    med = {f: model["training"]["feature_ranges"][f]["median"] for f in feats}
    rows = [dict(med), {**med, "creatinine_umol_L": med["creatinine_umol_L"] * 1.6}]
    r = api.post(f"/api/runs/{rid}/predict", {"rows": rows, "ages": [50, 50]})
    assert r.status_code == 200, r.text
    out = r.json()
    p = out["predictions"]
    assert len(p) == 2 and p[0]["lower"] < p[0]["predicted_age"] < p[0]["upper"]
    assert "acceleration_residual" in p[0] and "acceleration_raw" in p[1] and p[0]["n_features_missing"] == 0
    assert "simulated" in out["data_note"] and out["model"]["dataset_kind"] == "synthetic" and out["model"]["interval_half_width"] > 0
    assert api.post(f"/api/runs/{rid}/predict", {"rows": rows}).json()["predictions"][0].get("acceleration_raw") is None
    bad = api.post(f"/api/runs/{rid}/predict", {"rows": [{"albumin_g_L": 40}]})
    assert bad.status_code == 400 and "Missing required" in bad.json()["error"]["message"]
    assert api.post(f"/api/runs/{rid}/predict", {"rows": []}).status_code == 400
    assert api.post(f"/api/runs/{rid}/predict", {"rows": [med] * 5001}).status_code == 413
    ex = api.post(f"/api/runs/{rid}/explain", {"row": med}).json()
    loc = ex["local"]
    assert loc["prediction"] == pytest.approx(p[0]["predicted_age"])
    assert loc["base_value"] + sum(c["contribution_years"] for c in loc["contributions"]) + loc["remaining_features_years"] == pytest.approx(loc["prediction"], abs=1e-6)
    assert api.post(f"/api/runs/{rid}/explain", {"row": {"albumin_g_L": 1}}).status_code == 400


def test_predict_from_a_csv_file(api, done_run):
    rid = done_run
    ds = simulate_clinical(n=15, seed=9)
    df = ds.X.copy()
    df["age"] = ds.y.to_numpy()
    r = api.post(f"/api/runs/{rid}/predict-csv", files={"file": ("new.csv", df.to_csv(index=False).encode(), "text/csv")}, data={"age_column": "age"})
    assert r.status_code == 200, r.text
    assert len(r.json()["predictions"]) == 15 and "acceleration_residual" in r.json()["predictions"][0]
    r = api.post(f"/api/runs/{rid}/predict-csv", files={"file": ("new.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 400 and "Missing required" in r.json()["error"]["message"]
    # a European export with ids, one blank age and a unit mistake: ids come back, only that row lacks an acceleration,
    # and the impossible value is flagged
    df = df.reset_index(drop=True)
    df.insert(0, "SEQN", [f"{i:04d}" for i in range(len(df))])
    df.loc[1, "age"] = None
    df.loc[2, "albumin_g_L"] = 4.2  # g/dL where g/L is expected
    body = df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    out = api.post(f"/api/runs/{rid}/predict-csv", files={"file": ("eu.csv", body, "text/csv")}).json()
    p = out["predictions"]
    assert out["id_column"] == "SEQN" and [x["id"] for x in p[:3]] == ["0000", "0001", "0002"]
    assert p[1]["chronological_age"] is None and p[1]["acceleration_residual"] is None and p[0]["acceleration_residual"] is not None
    assert [x["n_implausible_inputs"] for x in p[:3]] == [0, 0, 1] and all(x["plausible_prediction"] for x in p)
    assert any("decimal comma" in w for w in out["warnings"]) and any("albumin_g_L = 4.2" in w for w in out["warnings"])
    r = api.post(f"/api/runs/{rid}/predict-csv", files={"file": ("eu.csv", body, "text/csv")}, data={"id_column": "who"})
    assert r.status_code == 400 and "No id column named 'who'" in r.json()["error"]["message"]


def test_predict_from_rows_keeps_ids_and_ages_line_up_with_them(api, done_run):
    rid = done_run
    feats = api.get(f"/api/runs/{rid}/model").json()
    med = {f: feats["training"]["feature_ranges"][f]["median"] for f in feats["feature_names"]}
    out = api.post(f"/api/runs/{rid}/predict", {"rows": [{"id": "a", **med}, {"id": "b", **med}], "ages": [None, 52]}).json()
    p = out["predictions"]
    assert [x["id"] for x in p] == ["a", "b"] and p[0]["acceleration_raw"] is None and p[1]["acceleration_raw"] is not None
    for ages in ([50], [50, "fifty"], [50, 500], "50"):
        r = api.post(f"/api/runs/{rid}/predict", {"rows": [med, med], "ages": ages})
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_ages", ages


def test_external_validation_over_the_api(api):
    a = api.build("synthetic_clinical")
    m = api.build("synthetic_methylation")
    bad = api.post("/api/runs", {"dataset_id": a, "kind": "external", "test_dataset_id": m, "model": "ridge"})
    rid = bad.json()["run_id"]
    assert api.wait_run(rid)["state"] == "failed"  # clinical and methylation features do not overlap: refused, with a reason
    run = api.get(f"/api/runs/{rid}").json()
    assert run["error_kind"] == "rejected" and run["error"] == "Cohorts have different modalities (clinical vs methylation)."


# ----------------------------------------------------------------------------------------- the interface
def test_the_interface_is_served_and_every_module_and_api_call_it_uses_exists(api):
    """There is no JavaScript test runner here, so check the wiring that breaks silently: imports, views, and API paths."""
    import re

    from starlette.routing import Route

    from bioage.web.app import STATIC_DIR, create_app

    page = api.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    for needle in ('lang="en"', 'name="viewport"', '<script type="module" src="/js/main.js">', 'href="/app.css"', 'id="main"'):
        assert needle in page.text, needle
    assert "default-src 'self'" in page.headers["content-security-policy"]

    js_files = sorted(STATIC_DIR.rglob("*.js"))
    names = {f.name for f in js_files}
    assert names >= {"main.js", "api.js", "dom.js", "charts.js", "shared.js", "theme.js", "runs.js", "run.js", "datasets.js", "predict.js", "methods.js"}
    static_import = re.compile(r"""(?:^|\n)\s*(?:import|export)\b[^;]*?\sfrom\s*["'](\.{1,2}/[^"']+)["']""")
    for f in js_files:
        for rel in static_import.findall(f.read_text(encoding="utf-8")):
            assert (f.parent / rel).resolve().is_file(), f"{f.relative_to(STATIC_DIR)} imports {rel}, which does not exist"
        url = "/" + f.relative_to(STATIC_DIR).as_posix()
        r = api.get(url)
        assert r.status_code == 200 and "javascript" in r.headers["content-type"], url

    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    views = set(re.findall(r'view:\s*"(\w+)"', router))
    assert views == {"runs", "run", "datasets", "predict", "methods"}
    for view in views:
        assert re.search(r"export\s+(async\s+)?function\s+render\s*\(", (STATIC_DIR / "js" / "views" / f"{view}.js").read_text(encoding="utf-8")), view

    # every API path the views call is a route the server defines
    patterns = [re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", r.path) + "$") for r in create_app().routes if isinstance(r, Route) and r.path.startswith("/api")]
    called = set()
    for f in [*(STATIC_DIR / "js" / "views").glob("*.js"), STATIC_DIR / "js" / "shared.js", STATIC_DIR / "js" / "main.js"]:
        for _, path in re.findall(r"""\bapi\(\s*(["`])(/[^"`]*)\1""", f.read_text(encoding="utf-8")):
            called.add(re.sub(r"\$\{[^}]*\}", "x", path.split("?")[0]))
    assert len(called) >= 10, called
    for path in sorted(called):
        assert any(p.match("/api" + path) for p in patterns), f"the interface calls /api{path}, which the server does not define"


# ---------------------------------------------------------------------------------------- follow-up
def test_uploaded_follow_up_reaches_the_report_and_bad_requests_are_explained(api):
    ds = simulate_clinical(n=400, seed=5)
    df = ds.X.copy()
    df.insert(0, "age", ds.y.to_numpy())
    df["followed_months"] = ds.outcomes["time_months"].to_numpy()
    df["died"] = ds.outcomes["event"].to_numpy().astype(int)
    buf = df.to_csv(index=False).encode()
    fields = {"name": "followed", "followup_column": "followed_months", "event_column": "died"}
    r = api.post("/api/datasets/upload", files={"file": ("f.csv", buf, "text/csv")}, data=fields)
    assert r.status_code == 201, r.text
    d = r.json()["dataset"]
    assert d["outcomes"]["n_events"] == int(ds.outcomes["event"].sum()) and d["outcomes"]["type"] == "user_follow_up"
    assert d["n_features"] == 9 and d["mortality_linkable"] is False
    half = api.post("/api/datasets/upload", files={"file": ("f.csv", buf, "text/csv")}, data={"name": "half", "followup_column": "followed_months"})
    assert half.status_code == 400 and "both" in half.json()["error"]["message"]
    rid = api.post("/api/runs", {"dataset_id": d["id"], "config": {**FAST, "outcome": "mortality"}}).json()["run_id"]
    assert api.wait_run(rid)["state"] == "completed"
    out = api.get(f"/api/runs/{rid}/report").json()["outcomes"]
    assert out["status"] == "ok" and out["results"][0]["predictor"] == "ridge" and out["results"][0]["hr_per_sd"] > 0
    refused = api.post(f"/api/datasets/{d['id']}/outcomes", {})
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "not_linkable"


def test_outcome_runs_need_follow_up_and_unknown_models_are_refused(api):
    ds_id = api.build("synthetic_methylation")
    r = api.post("/api/runs", {"dataset_id": ds_id, "config": {**FAST, "outcome": "mortality"}})
    assert r.status_code == 400 and "no follow-up" in r.json()["error"]["message"]
    r = api.post("/api/runs", {"dataset_id": ds_id, "config": {**FAST, "models": ["no_such_model"]}})
    assert r.status_code == 400 and "Unknown model" in r.json()["error"]["message"]
    assert api.get("/api/runs").json()["runs"] == []


def test_linking_mortality_to_an_nhanes_dataset_runs_as_a_job(api, tmp_path, local_http_server, monkeypatch):
    www, url = local_http_server
    monkeypatch.setenv("BIOAGE_MORTALITY_BASE_URL", url)
    ds = nhanes_dataset(tmp_path)
    catalog.save_dataset(ds)
    listed = api.get("/api/datasets").json()["datasets"][0]
    assert listed["mortality_linkable"] is True and listed["outcomes"] is None

    def finish(job):
        end = time.time() + 30
        while job["state"] in ("queued", "running") and time.time() < end:
            time.sleep(0.05)
            job = api.get(f"/api/jobs/{job['job_id']}").json()
        return job

    missing = finish(api.post(f"/api/datasets/{ds.id}/outcomes", {}).json())  # the file is not on the server yet
    assert missing["state"] == "failed" and str(tmp_path) not in missing["error"]
    serve_mortality(www, ds)
    r = api.post(f"/api/datasets/{ds.id}/outcomes")   # ``refresh`` is the only field, so no body is needed
    assert r.status_code == 202, r.text
    done = finish(r.json())
    assert done["state"] == "completed" and done["dataset_id"] == ds.id, done
    detail = api.get(f"/api/datasets/{ds.id}").json()
    assert detail["outcomes"]["type"] == "linked_mortality" and detail["outcomes"]["n_events"] > 0
    assert detail["fingerprint"] == ds.fingerprint()
    assert api.post("/api/datasets/nothing-here/outcomes", {}).status_code == 404
