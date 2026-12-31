"""Run store: every validation or external-validation job is a directory of plain files.

    <runs_dir>/<run_id>/
        spec.json         what was asked (dataset ids, configuration, label)
        status.json       state machine: queued -> running -> completed | failed | cancelled
        report.json       the full results (schema bioage-validation/1 or bioage-external/1)
        predictions.csv   out-of-fold predictions per sample and model
        model.joblib      final model fitted on all data (+ model.json, a readable description)
        explanation.json  attributions for the final model
        report.html       a self-contained, printable report
        error.log         traceback when a run fails

Nothing here needs a database. Files are written atomically so a crash never leaves half-written JSON.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from bioage import paths
from bioage.data import catalog
from bioage.data.csvio import safe_frame
from bioage.evaluation.protocol import (
    RunCancelled, ValidationBlocked, ValidationConfig, run_validation,
)
from bioage.evaluation.stats import to_jsonable

RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
STATES = ("queued", "running", "completed", "failed", "cancelled")
KINDS = ("validation", "external")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{secrets.token_hex(3)}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _write_json(path: Path, obj: Any) -> None:
    _atomic_write(path, json.dumps(to_jsonable(obj), indent=2, allow_nan=False))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def valid_run_id(run_id: str) -> bool:
    return isinstance(run_id, str) and bool(RUN_ID.match(run_id))


def run_dir(run_id: str) -> Path:
    if not valid_run_id(run_id):
        raise ValueError(f"Invalid run id: {run_id!r}")
    return paths.runs_dir() / run_id


def _new_id() -> str:
    """``YYYYMMDD-HHMMSS-`` + 1/256-second tick + 4 random hex digits: ids sort by creation time even within one second."""
    now = datetime.now()
    return now.strftime("%Y%m%d-%H%M%S") + "-" + f"{int(now.microsecond / 1e6 * 256):02x}" + secrets.token_hex(2)


# ---------------------------------------------------------------------------------------------- create
def create_run(dataset_id: str, config: Optional[Dict[str, Any]] = None, *, kind: str = "validation",
               label: Optional[str] = None, test_dataset_id: Optional[str] = None, model: Optional[str] = None) -> str:
    """Validate the request and write a queued run. Raises ValueError/FileNotFoundError before anything is stored."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}.")
    if not catalog.valid_dataset_id(dataset_id):
        raise ValueError(f"Invalid dataset id: {dataset_id!r}")
    if not (paths.datasets_dir() / dataset_id / "dataset.json").exists():
        raise FileNotFoundError(f"Dataset {dataset_id!r} is not available locally.")
    spec: Dict[str, Any] = {"kind": kind, "dataset_id": dataset_id, "label": (label or "").strip()[:120] or None,
                            "created_at": _now()}
    if kind == "validation":
        spec["config"] = ValidationConfig.from_dict(config).to_dict()
        if spec["config"].get("outcome") and not (paths.datasets_dir() / dataset_id / "outcomes.csv").exists():
            raise ValueError("This dataset has no follow-up to test the age gaps against. Link mortality follow-up to it first "
                             f"(Datasets page, or `bioage outcomes {dataset_id}`), or import your data with follow-up columns.")
    else:
        if not test_dataset_id or not catalog.valid_dataset_id(test_dataset_id):
            raise ValueError("External validation needs a valid test_dataset_id.")
        if not (paths.datasets_dir() / test_dataset_id / "dataset.json").exists():
            raise FileNotFoundError(f"Dataset {test_dataset_id!r} is not available locally.")
        from bioage.models import zoo
        model = model or "ridge"
        if model not in zoo.MODELS or not zoo.MODELS[model].available():
            raise ValueError(f"Model {model!r} is unknown or unavailable.")
        spec.update({"test_dataset_id": test_dataset_id, "model": model, "config": {"seed": int((config or {}).get("seed", 0)),
                                                                                  "n_bootstrap": int((config or {}).get("n_bootstrap", 500))}})
    rid = _new_id()
    d = paths.runs_dir() / rid
    d.mkdir(parents=True, exist_ok=False)
    _write_json(d / "spec.json", spec)
    _set_status(rid, state="queued", progress=0.0, message="Waiting to start", created_at=spec["created_at"])
    return rid


def _set_status(run_id: str, **updates: Any) -> Dict[str, Any]:
    d = run_dir(run_id)
    cur: Dict[str, Any] = {}
    f = d / "status.json"
    if f.exists():
        try:
            cur = _read_json(f)
        except (OSError, ValueError):
            cur = {}
    cur.update(updates)
    _write_json(f, cur)
    return cur


# ----------------------------------------------------------------------------------------------- execute
PROTOCOL_SHARE = 0.9   # the part of a validation run's progress bar that the protocol itself covers


class _Throttle:
    """Write progress to disk at most a few times per second."""

    def __init__(self, run_id: str, every: float = 0.3):
        self.run_id, self.every, self.last = run_id, every, 0.0

    def __call__(self, stage: str, frac: float, msg: str) -> None:
        now = time.monotonic()
        if now - self.last >= self.every or frac >= 1.0:
            self.last = now
            _set_status(self.run_id, progress=round(float(frac), 4), stage=stage, message=msg)


def execute_run(run_id: str, *, should_stop: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Run a queued job to completion (synchronously) and return its final status."""
    d = run_dir(run_id)
    spec = _read_json(d / "spec.json")
    _set_status(run_id, state="running", started_at=_now(), progress=0.0, stage="load", message="Loading dataset", error=None)
    prog = _Throttle(run_id)
    try:
        ds = catalog.load_dataset(spec["dataset_id"])
        if spec["kind"] == "validation":
            _execute_validation(run_id, d, spec, ds, prog, should_stop)
        else:
            _execute_external(run_id, d, spec, ds, prog)
        return _set_status(run_id, state="completed", progress=1.0, stage="done", message="Completed", finished_at=_now())
    except RunCancelled:
        return _set_status(run_id, state="cancelled", message="Cancelled by user", finished_at=_now())
    except ValidationBlocked as exc:
        _write_json(d / "audit.json", exc.audit)
        return _set_status(run_id, state="failed", error=str(exc), error_kind="audit", message="Blocked by the data audit",
                           finished_at=_now())
    except ValueError as exc:  # the data or settings were rejected: the message is written for the user, no type prefix
        (d / "error.log").write_text(traceback.format_exc())
        return _set_status(run_id, state="failed", error=str(exc), error_kind="rejected", message="Rejected", finished_at=_now())
    except Exception as exc:  # noqa: BLE001 - a job must never take the worker down
        (d / "error.log").write_text(traceback.format_exc())
        return _set_status(run_id, state="failed", error=f"{type(exc).__name__}: {exc}", error_kind="exception",
                           message="Failed", finished_at=_now())


def _execute_validation(run_id, d: Path, spec, ds, prog, should_stop) -> None:
    from bioage.explainability import explain_pipeline
    from bioage.models.bundle import fit_bundle
    from bioage.reporting import render_html

    cfg = ValidationConfig.from_dict(spec["config"])

    def protocol_progress(stage: str, frac: float, msg: str) -> None:
        # The protocol counts from 0 to 1 for itself. Fitting the final model, the attributions and the report come after it and
        # take the last tenth of the bar, so that the bar never moves backwards (2.0 went from 100% back to 92%).
        prog(stage, PROTOCOL_SHARE * float(frac), msg)

    result = run_validation(ds, cfg, progress=protocol_progress, should_stop=should_stop)
    report = result.report
    report["kind"] = "validation"
    report["run"] = {"run_id": run_id, "label": spec.get("label"), "created_at": spec["created_at"]}
    _write_json(d / "report.json", report)
    safe_frame(result.oof).to_csv(d / "predictions.csv", index_label="sample_id", float_format="%.6g")

    _set_status(run_id, progress=0.92, stage="finalise", message="Fitting the final model")
    bundle = fit_bundle(ds, result, n_jobs=cfg.n_jobs)
    bundle.save(d)
    _set_status(run_id, progress=0.96, stage="explain", message="Computing attributions")
    rows = ds.X.sample(n=min(200, len(ds.X)), random_state=cfg.seed)
    ex = explain_pipeline(bundle.pipeline, bundle.background, rows, max_features=30, n_permutations=30, seed=cfg.seed)
    top = [g["feature"] for g in ex.global_importance(12)]
    points = {f: {"value": [float(v) for v in ex.raw[f].to_numpy()[:200]],
                  "phi": [float(v) for v in ex.values[:200, ex.feature_names.index(f)]]} for f in top}
    _write_json(d / "explanation.json", {"model": bundle.model_id, "summary": ex.to_dict(top_k=20, local_rows=3), "points": points})
    _set_status(run_id, progress=0.99, stage="report", message="Writing the report")
    (d / "report.html").write_text(render_html(report, explanation=ex.to_dict(top_k=12, local_rows=0), oof=result.oof))


def _execute_external(run_id, d: Path, spec, train_ds, prog) -> None:
    from bioage.evaluation.external import external_validation
    from bioage.reporting import render_html

    prog("external", 0.1, "Loading the test cohort")
    test_ds = catalog.load_dataset(spec["test_dataset_id"])
    prog("external", 0.3, "Fitting on the training cohort and predicting the test cohort")
    res = external_validation(train_ds, test_ds, spec["model"], seed=spec["config"]["seed"], n_bootstrap=spec["config"]["n_bootstrap"])
    preds = res.pop("predictions")
    res.update({"schema": "bioage-external/1", "kind": "external",
                "run": {"run_id": run_id, "label": spec.get("label"), "created_at": spec["created_at"]},
                "train": {"id": train_ds.id, "name": train_ds.name, "kind": train_ds.provenance.kind, "fingerprint": train_ds.fingerprint()},
                "test": {"id": test_ds.id, "name": test_ds.name, "kind": test_ds.provenance.kind, "fingerprint": test_ds.fingerprint()}})
    _write_json(d / "report.json", res)
    preds = pd.DataFrame(preds)
    safe_frame(preds).to_csv(d / "predictions.csv", index=False, float_format="%.6g")
    (d / "report.html").write_text(render_html(res, oof=preds))


# ------------------------------------------------------------------------------------------------ query
def get_run(run_id: str) -> Dict[str, Any]:
    d = run_dir(run_id)
    if not d.exists():
        raise FileNotFoundError(f"Run {run_id} not found.")
    spec = _read_json(d / "spec.json")
    status = _read_json(d / "status.json") if (d / "status.json").exists() else {"state": "failed", "message": "status missing"}
    out = {"run_id": run_id, **status, "spec": spec,
           "artifacts": sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.endswith(".tmp"))}
    if status.get("state") == "completed" and (d / "report.json").exists():
        out["summary"] = summarise_report(_read_json(d / "report.json"))
    return out


def summarise_report(report: Dict[str, Any]) -> Dict[str, Any]:
    if report.get("kind") == "external":
        tk, ek = report["train"]["kind"], report["test"]["kind"]
        return {"kind": "external", "model": report["model"], "mae": report["metrics"]["mae"], "r2": report["metrics"]["r2"],
                "skill": report["metrics"]["skill"], "n_test": report["n_test"],
                "data_kind": tk if tk == ek else "mixed"}  # the stamp covers both cohorts, not only the one that was scored
    best = report["best_model"]
    m = report["models"][best]["metrics"]
    return {"kind": "validation", "best_model": best, "mae": m["mae"]["mean"], "mae_ci95": m["mae"].get("ci95"),
            "r2": m["r2"]["mean"], "skill": m["skill"]["mean"], "n_samples": report["dataset"]["n_samples"],
            "dataset": report["dataset"]["id"], "data_kind": report["dataset"]["kind"],
            "n_models": len(report["models"]) - 1}


def list_runs(limit: int = 200) -> List[Dict[str, Any]]:
    root = paths.runs_dir()
    if not root.exists():
        return []
    rows = []
    for d in sorted((p for p in root.iterdir() if p.is_dir() and valid_run_id(p.name)), reverse=True)[:limit]:
        try:
            rows.append(get_run(d.name))
        except (OSError, ValueError, KeyError):
            continue
    return rows


def load_report(run_id: str) -> Dict[str, Any]:
    f = run_dir(run_id) / "report.json"
    if not f.exists():
        raise FileNotFoundError("This run has no report yet.")
    return _read_json(f)


def load_predictions(run_id: str) -> pd.DataFrame:
    f = run_dir(run_id) / "predictions.csv"
    if not f.exists():
        raise FileNotFoundError("This run has no predictions yet.")
    # ids stay text (007 is not 7). Numbers were written with %.6g, so exact float parsing has nothing to add.
    return pd.read_csv(f, dtype={"sample_id": str})


def load_explanation(run_id: str) -> Dict[str, Any]:
    f = run_dir(run_id) / "explanation.json"
    if not f.exists():
        raise FileNotFoundError("This run has no explanation.")
    return _read_json(f)


def load_bundle(run_id: str):
    from bioage.models.bundle import ModelBundle
    return ModelBundle.load(run_dir(run_id))


def delete_run(run_id: str) -> bool:
    d = run_dir(run_id)
    if not d.exists():
        return False
    if _read_json(d / "status.json").get("state") == "running":
        raise ValueError("Cancel the run before deleting it.")
    shutil.rmtree(d)
    return True


# ------------------------------------------------------------------------------------------------ manager
class RunManager:
    """Executes runs on a small background pool and supports cancellation."""

    def __init__(self, max_workers: int = 1):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="bioage-run")
        self._cancel: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def recover(self) -> int:
        """Mark runs left 'queued' or 'running' by a previous process as failed (nothing is resumed silently)."""
        n = 0
        root = paths.runs_dir()
        if not root.exists():
            return 0
        for d in root.iterdir():
            if d.is_dir() and valid_run_id(d.name) and (d / "status.json").exists():
                try:
                    st = _read_json(d / "status.json")
                except (OSError, ValueError):
                    continue
                if st.get("state") in ("queued", "running"):
                    _set_status(d.name, state="failed", error="Interrupted: the server stopped before this run finished.",
                                error_kind="interrupted", message="Interrupted", finished_at=_now())
                    n += 1
        return n

    def submit(self, run_id: str) -> None:
        ev = threading.Event()
        with self._lock:
            self._cancel[run_id] = ev
        self._pool.submit(self._job, run_id, ev)

    def _job(self, run_id: str, ev: threading.Event) -> None:
        try:
            if ev.is_set():
                _set_status(run_id, state="cancelled", message="Cancelled before it started", finished_at=_now())
                return
            execute_run(run_id, should_stop=ev.is_set)
        finally:
            with self._lock:
                self._cancel.pop(run_id, None)

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            ev = self._cancel.get(run_id)
        if ev is None:
            return False
        ev.set()
        return True

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
