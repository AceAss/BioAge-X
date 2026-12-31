"""HTTP API and static web interface (Starlette).

The app has no login: it is meant to run on your own machine, and the CLI refuses to bind to another address unless
told to. Requests are checked for an allowed ``Host`` (against DNS rebinding) and for a matching ``Origin`` on writes
(against cross-site forms). The app never accepts model files: the only pickles it ever loads are the bundles that
this installation wrote into its own run folders, and those are checked against a recorded SHA-256 first.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from bioage import __version__, paths, runs
from bioage.benchmarks import clocks
from bioage.data import catalog
from bioage.data.csvio import ID_COLUMNS, prediction_columns, read_table
from bioage.data.upload import MAX_BYTES, dataset_from_csv
from bioage.evaluation.leakage import audit_dataset
from bioage.evaluation.protocol import ValidationConfig
from bioage.evaluation.stats import to_jsonable
from bioage.explainability import explain_pipeline
from bioage.models import zoo
from bioage.reporting import render_markdown

log = logging.getLogger("bioage.web")
STATIC_DIR = Path(__file__).parent / "static"
TOKENS_CSS = Path(__file__).resolve().parent.parent / "reporting" / "assets" / "tokens.css"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
MAX_PREDICT_ROWS = 5000
MAX_PREDICT_CSV_BYTES = 20 * 1024 * 1024
MAX_PREDICTION_POINTS = 4000
APP_CSP = ("default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; base-uri 'none'; "
           "frame-ancestors 'self'; form-action 'self'")
REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox"


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _clean(msg: str) -> str:
    """Never echo server paths back to a client."""
    for p, tag in ((paths.runs_dir(), "<runs>"), (paths.data_dir(), "<data>"), (paths.PROJECT_ROOT, "<app>")):
        msg = msg.replace(str(p), tag)
    return msg


def err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": _clean(message)}}, status_code=status)


def ok(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(to_jsonable(data), status_code=status)


# ------------------------------------------------------------------------------------------ guard
def _hostname(host: str) -> str:
    h = host.strip().lower()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def allowed_hosts() -> set:
    extra = {h.strip().lower() for h in os.environ.get("BIOAGE_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return LOCAL_HOSTS | extra


class Guard(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        host = request.headers.get("host", "")
        if _hostname(host) not in allowed_hosts():
            return err(400, "bad_host", "This address is not allowed. Open the app at http://localhost with the port you started it on.")
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc.lower() != host.lower():
                return err(403, "bad_origin", "Cross-site requests are not accepted.")
        resp = await call_next(request)
        path = request.url.path
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store" if path.startswith("/api/") else "no-cache"
        resp.headers["Content-Security-Policy"] = REPORT_CSP if path.endswith("/report.html") else APP_CSP
        return resp


# -------------------------------------------------------------------------------------------- jobs
class BuildJobs:
    """Dataset builds and follow-up linking (downloads can take minutes) run in a small thread pool and are polled by the UI."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bioage-build")

    def submit(self, source_id: str, refresh: bool) -> Dict[str, Any]:
        return self._start(source_id, lambda progress: catalog.build_source(source_id, refresh=refresh, progress=progress).id)

    def submit_follow_up(self, dataset_id: str, refresh: bool) -> Dict[str, Any]:
        return self._start(f"outcomes:{dataset_id}", lambda progress: catalog.link_mortality(dataset_id, refresh=refresh, progress=progress).id)

    def _start(self, source_id: str, task: Callable[[Any], str]) -> Dict[str, Any]:
        """Run ``task(progress)`` in the pool; it returns the id of the dataset it made or changed."""
        with self._lock:
            for j in self._jobs.values():
                if j["source_id"] == source_id and j["state"] in ("queued", "running"):
                    return dict(j)
            job = {"job_id": uuid.uuid4().hex[:12], "source_id": source_id, "state": "queued", "message": "Queued",
                   "fraction": 0.0, "error": None, "dataset_id": None, "started_at": time.time()}
            self._jobs[job["job_id"]] = job
            for old in sorted(self._jobs.values(), key=lambda j: j["started_at"])[:-50]:
                self._jobs.pop(old["job_id"], None)
        self._pool.submit(self._run, job["job_id"], task)
        return dict(job)

    def _update(self, job_id: str, **kw: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kw)

    def _run(self, job_id: str, task: Callable[[Any], str]) -> None:
        src = self._jobs[job_id]["source_id"]
        self._update(job_id, state="running", message="Starting")
        try:
            ds_id = task(lambda m, f: self._update(job_id, message=m, fraction=f if f is not None else 0.0))
            self._update(job_id, state="completed", message="Ready", fraction=1.0, dataset_id=ds_id)
        except Exception as exc:  # noqa: BLE001 - reported to the user, details stay in the server log
            log.warning("job %s failed: %s", src, exc)
            self._update(job_id, state="failed", error=_clean(f"{type(exc).__name__}: {exc}"), message="Failed")

    def get(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise ApiError(404, "not_found", "No such job.")
            return dict(self._jobs[job_id])


# -------------------------------------------------------------------------------------------- state
_bundles: Dict[str, Any] = {}
_bundle_lock = threading.Lock()


def get_bundle(run_id: str):
    if not runs.valid_run_id(run_id):
        raise ApiError(400, "invalid_run_id", "Invalid run id.")
    path = runs.run_dir(run_id) / "model.joblib"
    if not path.exists():
        raise ApiError(404, "no_model", "This run did not produce a model (external validations only produce a report).")
    stamp = path.stat().st_mtime
    with _bundle_lock:
        hit = _bundles.get(run_id)
        if hit and hit[0] == stamp:
            return hit[1]
    bundle = runs.load_bundle(run_id)
    with _bundle_lock:
        _bundles[run_id] = (stamp, bundle)
        while len(_bundles) > 4:
            _bundles.pop(next(iter(_bundles)))
    return bundle


def _json_body(request_json: Any) -> Dict[str, Any]:
    if not isinstance(request_json, dict):
        raise ApiError(400, "invalid_body", "Send a JSON object.")
    return request_json


async def _body(request: Request) -> Dict[str, Any]:
    try:
        return _json_body(await request.json())
    except ValueError:
        raise ApiError(400, "invalid_body", "The request body is not valid JSON.") from None


def _run_id(request: Request) -> str:
    rid = request.path_params["run_id"]
    if not runs.valid_run_id(rid):
        raise ApiError(400, "invalid_run_id", "Invalid run id.")
    return rid


def _dataset_summary(ds_id: str) -> Dict[str, Any]:
    for d in catalog.list_datasets():
        if d["id"] == ds_id:
            return d
    raise ApiError(404, "not_found", f"Dataset {ds_id!r} is not available locally.")


# ----------------------------------------------------------------------------------------- handlers
async def health(request: Request):
    return ok({"status": "ok", "version": __version__})


async def overview(request: Request):
    opt = {n: importlib.util.find_spec(n) is not None for n in ("xgboost", "shap")}
    return ok({"version": __version__, "optional_packages": opt, "n_datasets": len(catalog.list_datasets()), "n_runs": len(runs.list_runs())})


async def sources(request: Request):
    return ok({"sources": catalog.list_sources()})


async def datasets(request: Request):
    return ok({"datasets": catalog.list_datasets()})


async def dataset_detail(request: Request):
    ds_id = request.path_params["dataset_id"]
    if not catalog.valid_dataset_id(ds_id):
        raise ApiError(400, "invalid_dataset_id", "Invalid dataset id.")
    d = _dataset_summary(ds_id)

    def load():
        ds = catalog.load_dataset(ds_id)
        return {"feature_names": list(ds.X.columns[:300]), "n_features_total": int(ds.X.shape[1]), "feature_units": ds.feature_units}

    return ok({**d, **await run_in_threadpool(load)})


async def dataset_delete(request: Request):
    ds_id = request.path_params["dataset_id"]
    if not catalog.valid_dataset_id(ds_id):
        raise ApiError(400, "invalid_dataset_id", "Invalid dataset id.")
    return ok({"deleted": await run_in_threadpool(catalog.delete_dataset, ds_id)})


async def dataset_build(request: Request):
    body = await _body(request)
    src = body.get("source_id")
    if src not in catalog.SOURCES:
        raise ApiError(400, "unknown_source", f"Unknown source {src!r}.")
    return ok(request.app.state.jobs.submit(src, bool(body.get("refresh"))), 202)


async def dataset_outcomes(request: Request):
    """Link NCHS mortality follow-up to a saved NHANES dataset, as a background job."""
    ds_id = request.path_params["dataset_id"]
    if not catalog.valid_dataset_id(ds_id):
        raise ApiError(400, "invalid_dataset_id", "Invalid dataset id.")
    body = await _body(request) if await request.body() else {}   # ``refresh`` is the only field, so no body is fine
    if not _dataset_summary(ds_id).get("mortality_linkable"):
        raise ApiError(400, "not_linkable", "Mortality linkage is available for the NHANES datasets that BioAge-X downloads; "
                                            "for your own data, upload it with follow-up and death columns.")
    return ok(request.app.state.jobs.submit_follow_up(ds_id, bool(body.get("refresh"))), 202)


async def job_status(request: Request):
    return ok(request.app.state.jobs.get(request.path_params["job_id"]))


async def dataset_upload(request: Request):
    if int(request.headers.get("content-length") or 0) > MAX_BYTES + 1_000_000:
        raise ApiError(413, "too_large", f"The file is larger than the {MAX_BYTES // 2**20} MB limit.")
    form = await request.form(max_files=1, max_fields=12)
    up = form.get("file")
    if up is None or not hasattr(up, "read"):
        raise ApiError(400, "no_file", "Choose a CSV file to upload.")
    data = await up.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:   # the request-size check above allows for multipart overhead, so check the file itself too
        raise ApiError(413, "too_large", f"The file is larger than the {MAX_BYTES // 2**20} MB limit.")

    def f(k):
        return (str(form.get(k)).strip() or None) if form.get(k) is not None else None

    def build():
        ds = dataset_from_csv(data, name=f("name") or "", age_column=f("age_column") or "age", id_column=f("id_column"), sex_column=f("sex_column"),
                              group_column=f("group_column"), modality=f("modality"), filename=Path(up.filename or "upload.csv").name[:80],
                              followup_column=f("followup_column"), event_column=f("event_column"), followup_unit=f("followup_unit") or "months")
        catalog.save_dataset(ds)
        return ds.id

    return ok({"dataset": _dataset_summary(await run_in_threadpool(build))}, 201)


async def audit(request: Request):
    ds_id = (await _body(request)).get("dataset_id")
    if not isinstance(ds_id, str):
        raise ApiError(400, "invalid_body", "dataset_id is required.")
    return ok(await run_in_threadpool(lambda: audit_dataset(catalog.load_dataset(ds_id))))


async def models(request: Request):
    cfg = ValidationConfig()
    return ok({"models": zoo.list_models(), "defaults": {m: zoo.default_models(m) for m in zoo.DEFAULT_MODELS},
               "config_defaults": cfg.to_dict() if hasattr(cfg, "to_dict") else dataclasses.asdict(cfg)})


async def clock_list(request: Request):
    ds_id = request.query_params.get("dataset_id")
    return ok({"clocks": await run_in_threadpool(lambda: clocks.clock_status(catalog.load_dataset(ds_id) if ds_id else None))})


async def runs_list(request: Request):
    return ok({"runs": await run_in_threadpool(runs.list_runs)})


async def runs_create(request: Request):
    body = await _body(request)
    label = body.get("label")
    if label is not None and (not isinstance(label, str) or len(label) > 120):
        raise ApiError(400, "invalid_label", "The label must be text of at most 120 characters.")
    rid = await run_in_threadpool(lambda: runs.create_run(
        body.get("dataset_id") or "", body.get("config") if isinstance(body.get("config"), dict) else None,
        kind=body.get("kind") or "validation", test_dataset_id=body.get("test_dataset_id"), model=body.get("model"), label=(label or "").strip() or None))
    request.app.state.manager.submit(rid)
    return ok(runs.get_run(rid), 201)


async def run_detail(request: Request):
    return ok(runs.get_run(_run_id(request)))


async def run_cancel(request: Request):
    return ok({"cancelled": request.app.state.manager.cancel(_run_id(request))})


async def run_delete(request: Request):
    rid = _run_id(request)
    deleted = await run_in_threadpool(runs.delete_run, rid)
    with _bundle_lock:
        _bundles.pop(rid, None)
    return ok({"deleted": deleted})


async def run_report(request: Request):
    return ok(await run_in_threadpool(runs.load_report, _run_id(request)))


async def run_predictions(request: Request):
    rid = _run_id(request)
    df = await run_in_threadpool(runs.load_predictions, rid)
    total = int(len(df))
    truncated = total > MAX_PREDICTION_POINTS
    if truncated:  # the plots only need a sample; the CSV download always has every row
        df = df.sample(n=MAX_PREDICTION_POINTS, random_state=0).sort_index()
    return ok({"n_total": total, "n_returned": int(len(df)), "truncated": truncated, "columns": list(df.columns),
               "data": {c: df[c].tolist() for c in df.columns}})


async def run_explanation(request: Request):
    return ok(await run_in_threadpool(runs.load_explanation, _run_id(request)))


async def run_model(request: Request):
    rid = _run_id(request)
    path = runs.run_dir(rid) / "model.json"
    if not path.exists():
        raise ApiError(404, "no_model", "This run did not produce a model.")
    import json
    meta = json.loads(path.read_text())
    meta.pop("bundle_sha256", None)
    return ok(meta)


async def run_audit(request: Request):
    p = runs.run_dir(_run_id(request)) / "audit.json"
    if not p.exists():
        raise ApiError(404, "no_audit", "This run has no stored audit.")
    import json
    return ok(json.loads(p.read_text()))


async def run_html(request: Request):
    rid = _run_id(request)
    p = runs.run_dir(rid) / "report.html"
    if not p.exists():
        raise ApiError(404, "no_report", "This run has no report yet.")
    headers = {"Content-Disposition": f'attachment; filename="bioage-{rid}.html"'} if request.query_params.get("download") else {}
    return Response(p.read_bytes(), media_type="text/html; charset=utf-8", headers=headers)


async def run_markdown(request: Request):
    rep = await run_in_threadpool(runs.load_report, _run_id(request))
    return Response(render_markdown(rep), media_type="text/markdown; charset=utf-8")


async def run_csv(request: Request):
    rid = _run_id(request)
    p = runs.run_dir(rid) / "predictions.csv"
    if not p.exists():
        raise ApiError(404, "no_predictions", "This run has no predictions file.")
    return Response(p.read_bytes(), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="bioage-{rid}-predictions.csv"'})


def _apply(bundle, df: pd.DataFrame, ages: Optional[Any], ids: Optional[Any] = None, notes: Sequence[str] = ()) -> Dict[str, Any]:
    warns = list(notes) + bundle.check_inputs(df)
    out = bundle.predict(df, ages)
    note = None
    if bundle.dataset_kind != "real":
        note = (f"This model was trained on {'simulated' if bundle.dataset_kind == 'synthetic' else 'uploaded'} data. "
                "Its predictions show how the software behaves and are not meaningful for real people.")
    return {"model": {"id": bundle.model_id, "label": zoo.MODELS[bundle.model_id].label, "dataset_id": bundle.dataset_id, "dataset_kind": bundle.dataset_kind,
                      "interval_alpha": bundle.interval["alpha"], "interval_half_width": bundle.interval["half_width"],
                      "cv_mae": bundle.cv_summary.get("mae")},
            "warnings": warns, "data_note": note, "predictions": _records(out, ids)}


def _records(out: pd.DataFrame, ids: Optional[Any]) -> List[Dict[str, Any]]:
    """One object per prediction, with the person's own id first when there is one."""
    records = out.reset_index(drop=True).to_dict(orient="records")
    if ids is None:
        return records
    return [{"id": None if pd.isna(i) else str(i), **r} for i, r in zip(ids, records)]


async def predict(request: Request):
    rid = _run_id(request)
    body = await _body(request)
    rows, ages = body.get("rows"), body.get("ages")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ApiError(400, "invalid_rows", "rows must be a non-empty list of objects, one per person, keyed by feature name.")
    if len(rows) > MAX_PREDICT_ROWS:
        raise ApiError(413, "too_many_rows", f"At most {MAX_PREDICT_ROWS} rows per request.")

    if ages is not None and ages != []:
        if not isinstance(ages, list) or len(ages) != len(rows) or not all(
                a is None or (isinstance(a, (int, float)) and not isinstance(a, bool) and 0 <= a <= 120) for a in ages):
            raise ApiError(400, "invalid_ages", "ages must be a list with one number from 0 to 120, or null, for each row.")

    def work():
        bundle = get_bundle(rid)
        df = pd.DataFrame(rows)
        known = ages is not None and any(a is not None for a in ages)
        # an "id" sent with a row comes back with its prediction, unless the model happens to have a feature of that name
        ids = [r.get("id") for r in rows] if "id" not in bundle.feature_names and any(r.get("id") is not None for r in rows) else None
        return _apply(bundle, df, np.array([np.nan if a is None else a for a in ages], dtype=float) if known else None, ids)

    return ok(await run_in_threadpool(work))


async def predict_csv(request: Request):
    rid = _run_id(request)
    if int(request.headers.get("content-length") or 0) > MAX_PREDICT_CSV_BYTES + 100_000:
        raise ApiError(413, "too_large", "The file is larger than 20 MB.")
    form = await request.form(max_files=1, max_fields=6)
    up = form.get("file")
    if up is None or not hasattr(up, "read"):
        raise ApiError(400, "no_file", "Choose a CSV file.")
    data = await up.read(MAX_PREDICT_CSV_BYTES + 1)
    if len(data) > MAX_PREDICT_CSV_BYTES:
        raise ApiError(413, "too_large", "The file is larger than 20 MB.")
    age_col = (str(form.get("age_column") or "").strip()) or None
    id_col = (str(form.get("id_column") or "").strip()) or None

    def work():
        df, notes = read_table(data, nrows=MAX_PREDICT_ROWS * 4 + 1, text_columns=[id_col] if id_col else ID_COLUMNS)
        if len(df) > MAX_PREDICT_ROWS * 4:
            raise ValueError(f"At most {MAX_PREDICT_ROWS * 4} rows per file.")
        ids_from, ages, age_notes = prediction_columns(df, id_col, age_col)
        out = _apply(get_bundle(rid), df, ages, df[ids_from] if ids_from else None, notes + age_notes)
        out["id_column"] = ids_from
        return out

    return ok(await run_in_threadpool(work))


async def explain_one(request: Request):
    rid = _run_id(request)
    row = (await _body(request)).get("row")
    if not isinstance(row, dict):
        raise ApiError(400, "invalid_row", "row must be an object keyed by feature name.")

    def work():
        bundle = get_bundle(rid)
        missing = [c for c in bundle.feature_names if c not in row]
        if missing:
            raise ValueError(f"Missing required feature(s): {missing[:6]}")
        X = pd.DataFrame([row])[bundle.feature_names].apply(pd.to_numeric, errors="coerce")
        ex = explain_pipeline(bundle.pipeline, bundle.background, X, n_permutations=60, seed=0)
        return {"local": ex.local(0, top_k=12), "notes": ex.notes}

    return ok(await run_in_threadpool(work))


async def tokens_css(request: Request):
    return FileResponse(TOKENS_CSS, media_type="text/css")


# ------------------------------------------------------------------------------------------- app
async def _api_error(request: Request, exc: ApiError):
    return err(exc.status, exc.code, exc.message)


async def _bad_request(request: Request, exc: Exception):
    return err(400, "invalid_request", str(exc))


async def _not_found(request: Request, exc: Exception):
    return err(404, "not_found", str(exc))


async def _internal(request: Request, exc: Exception):
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return err(500, "internal_error", "Something went wrong on the server. The details are in the server log.")


def create_app() -> Starlette:
    manager = runs.RunManager(max_workers=int(os.environ.get("BIOAGE_WORKERS", "1")))
    jobs = BuildJobs()

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        recovered = manager.recover()
        if recovered:
            log.warning("marked %d unfinished run(s) from a previous session as failed", recovered)
        yield
        manager.shutdown()

    api = [
        Route("/api/health", health), Route("/api/overview", overview), Route("/api/sources", sources),
        Route("/api/datasets", datasets), Route("/api/datasets/build", dataset_build, methods=["POST"]),
        Route("/api/datasets/upload", dataset_upload, methods=["POST"]),
        Route("/api/datasets/{dataset_id}", dataset_detail), Route("/api/datasets/{dataset_id}", dataset_delete, methods=["DELETE"]),
        Route("/api/datasets/{dataset_id}/outcomes", dataset_outcomes, methods=["POST"]),
        Route("/api/jobs/{job_id}", job_status), Route("/api/audit", audit, methods=["POST"]),
        Route("/api/models", models), Route("/api/clocks", clock_list),
        Route("/api/runs", runs_list), Route("/api/runs", runs_create, methods=["POST"]),
        Route("/api/runs/{run_id}", run_detail), Route("/api/runs/{run_id}", run_delete, methods=["DELETE"]),
        Route("/api/runs/{run_id}/cancel", run_cancel, methods=["POST"]),
        Route("/api/runs/{run_id}/report", run_report), Route("/api/runs/{run_id}/audit", run_audit), Route("/api/runs/{run_id}/report.html", run_html),
        Route("/api/runs/{run_id}/report.md", run_markdown), Route("/api/runs/{run_id}/predictions", run_predictions),
        Route("/api/runs/{run_id}/predictions.csv", run_csv), Route("/api/runs/{run_id}/explanation", run_explanation),
        Route("/api/runs/{run_id}/model", run_model), Route("/api/runs/{run_id}/predict", predict, methods=["POST"]),
        Route("/api/runs/{run_id}/predict-csv", predict_csv, methods=["POST"]), Route("/api/runs/{run_id}/explain", explain_one, methods=["POST"]),
        Route("/tokens.css", tokens_css),
    ]
    app = Starlette(routes=api + [Mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="ui")],
                    middleware=[Middleware(Guard)], lifespan=lifespan,
                    exception_handlers={ApiError: _api_error, ValueError: _bad_request, FileNotFoundError: _not_found, Exception: _internal})
    app.state.manager, app.state.jobs = manager, jobs
    return app


app = create_app()
