"""A fitted, self-describing model: pipeline + what it was trained on + how far to trust it.

Security note: bundles are stored with joblib (pickle). Loading a pickle executes code, so only load bundles that
you created yourself. The web application never accepts uploaded model files.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sps

from bioage import __version__
from bioage.evaluation.stats import to_jsonable
from bioage.models import zoo

BUNDLE_FILE = "model.joblib"
META_FILE = "model.json"


@dataclass
class ModelBundle:
    pipeline: Any
    model_id: str
    modality: str
    feature_names: List[str]
    feature_units: Dict[str, str]
    dataset_id: str
    dataset_fingerprint: str
    dataset_kind: str
    training: Dict[str, Any]
    calibration: Dict[str, float]
    interval: Dict[str, float]
    cv_summary: Dict[str, Any]
    background: pd.DataFrame
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    environment: Dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------------------------ prediction
    def predict(self, rows: pd.DataFrame, chronological_age: Optional[Any] = None) -> pd.DataFrame:
        """Predict biological age with a conformal interval and, when ages are supplied, age acceleration.

        ``acceleration_residual`` is the distance from the line that relates predicted to chronological age in the
        out-of-fold validation (so it is uncorrelated with age); ``acceleration_raw`` is predicted minus chronological.
        """
        missing = [c for c in self.feature_names if c not in rows.columns]
        if missing:
            raise ValueError(f"Missing required feature(s): {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        X = rows[self.feature_names].apply(pd.to_numeric, errors="coerce")
        pred = np.asarray(self.pipeline.predict(X), dtype=float)
        hw = float(self.interval["half_width"])
        out = pd.DataFrame({"predicted_age": pred, "lower": pred - hw, "upper": pred + hw}, index=rows.index)
        rng = self.training["feature_ranges"]
        outside = np.zeros(len(X), dtype=int)
        for c in self.feature_names:
            lo, hi = rng[c]["min"], rng[c]["max"]
            v = X[c].to_numpy(dtype=float)
            outside += ((v < lo) | (v > hi)).astype(int)
        out["n_features_outside_training_range"] = outside
        out["n_features_missing"] = X.isna().sum(axis=1).to_numpy()
        if chronological_age is not None:
            age = np.asarray(chronological_age, dtype=float).ravel()
            if age.shape[0] != len(out):
                raise ValueError("chronological_age must have one value per row.")
            out["chronological_age"] = age
            out["acceleration_raw"] = pred - age
            out["acceleration_residual"] = pred - (self.calibration["intercept"] + self.calibration["slope"] * age)
        return out

    def check_inputs(self, rows: pd.DataFrame) -> List[str]:
        """Human-readable warnings about the supplied rows (units, missing values, out-of-range values)."""
        warns: List[str] = []
        X = rows[[c for c in self.feature_names if c in rows.columns]].apply(pd.to_numeric, errors="coerce")
        if self.modality == "clinical":
            from bioage.benchmarks.clocks import check_units
            try:
                warns += check_units(X)
            except Exception:  # noqa: BLE001 - unit checks are advisory only
                pass
        miss = int(X.isna().to_numpy().sum())
        if miss:
            warns.append(f"{miss} missing value(s) will be replaced by the training median of each feature.")
        return warns

    # --------------------------------------------------------------------------------------- storage
    def meta(self) -> Dict[str, Any]:
        return to_jsonable({
            "bioage_version": __version__, "model_id": self.model_id, "model_label": zoo.MODELS[self.model_id].label,
            "modality": self.modality, "n_features": len(self.feature_names), "feature_names": self.feature_names,
            "feature_units": self.feature_units, "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint, "dataset_kind": self.dataset_kind,
            "training": self.training, "calibration": self.calibration, "interval": self.interval,
            "cv_summary": self.cv_summary, "created_at": self.created_at, "environment": self.environment,
            "preprocessing": self.pipeline.named_steps["prep"].describe(),
        })

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / (BUNDLE_FILE + ".tmp")
        joblib.dump(self, tmp, compress=3)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        os.replace(tmp, directory / BUNDLE_FILE)
        meta = self.meta()
        meta["bundle_sha256"] = digest
        (directory / META_FILE).write_text(json.dumps(meta, indent=2, allow_nan=False))
        return directory / BUNDLE_FILE

    @staticmethod
    def load(directory: Path) -> "ModelBundle":
        path = Path(directory) / BUNDLE_FILE
        if not path.exists():
            raise FileNotFoundError(f"No model bundle in {directory}.")
        # The checksum is verified before the file is unpickled, and a bundle with no recorded checksum is refused outright:
        # unpickling runs code, so nothing unverified may reach joblib.load.
        meta_path = Path(directory) / META_FILE
        if not meta_path.exists():
            raise ValueError(f"No recorded checksum for this model bundle ({META_FILE} is missing); refusing to load it.")
        expected = json.loads(meta_path.read_text()).get("bundle_sha256")
        if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Model bundle does not match its recorded checksum; refusing to load it.")
        obj = joblib.load(path)
        if not isinstance(obj, ModelBundle):
            raise ValueError("File is not a BioAge-X model bundle.")
        return obj


def fit_bundle(ds, result, model_id: Optional[str] = None, *, seed: int = 0, n_jobs: Optional[int] = None,
               max_background: int = 100) -> ModelBundle:
    """Fit ``model_id`` (default: best in ``result``) on the whole dataset and attach validation-derived calibration."""
    from bioage.evaluation.protocol import ValidationConfig, environment_info  # local: avoids an import cycle

    model_id = model_id or result.best_model
    report = result.report
    cfg = ValidationConfig.from_dict(report["protocol"]["config"])
    prep_kw = {**zoo.default_prep_kwargs(ds.modality, ds.X.columns), **cfg.prep_overrides}
    if "log_columns" in prep_kw:
        prep_kw["log_columns"] = tuple(prep_kw["log_columns"])
    pipe = zoo.build_pipeline(model_id, seed=cfg.seed, n_jobs=n_jobs or cfg.n_jobs, prep_kwargs=prep_kw)
    pipe.fit(ds.X, ds.y.to_numpy(dtype=float))

    y = ds.y.to_numpy(dtype=float)
    pred_oof = result.oof[f"{model_id}__pred"].to_numpy(dtype=float)
    lr = sps.linregress(y, pred_oof) if np.ptp(pred_oof) > 0 else None
    calibration = {"slope": float(lr.slope) if lr else 0.0, "intercept": float(lr.intercept) if lr else float(pred_oof.mean())}
    conf = report["models"][model_id].get("conformal") or {}
    interval = {"alpha": float(conf.get("alpha", cfg.conformal_alpha)),
                "half_width": float(conf.get("half_width_deploy", np.nan))}
    mm = report["models"][model_id]["metrics"]
    cv_summary = {k: mm[k]["mean"] for k in ("mae", "rmse", "r2", "pearson_r", "skill", "calibration_slope")}
    cv_summary["mae_ci95"] = mm["mae"].get("ci95")
    cv_summary["validation"] = report["protocol"]["splitting"]

    q = ds.X.quantile([0.01, 0.99])
    ranges = {c: {"min": float(ds.X[c].min()), "max": float(ds.X[c].max()),
                  "p01": float(q.loc[0.01, c]), "p99": float(q.loc[0.99, c]), "median": float(ds.X[c].median())}
              for c in ds.X.columns} if ds.X.shape[1] <= 5000 else {}
    if not ranges:  # very wide matrices: keep the summary cheap
        mn, mx = ds.X.min(), ds.X.max()
        ranges = {c: {"min": float(mn[c]), "max": float(mx[c]), "p01": float(mn[c]), "p99": float(mx[c]), "median": float("nan")}
                  for c in ds.X.columns}
    training = {"n_samples": int(ds.n_samples), "age_min": float(y.min()), "age_max": float(y.max()),
                "age_mean": float(y.mean()), "age_sd": float(y.std()), "feature_ranges": ranges}
    bg = ds.X.sample(n=min(max_background, len(ds.X)), random_state=seed)
    env = environment_info()
    return ModelBundle(pipeline=pipe, model_id=model_id, modality=ds.modality, feature_names=list(ds.X.columns),
                       feature_units=dict(ds.feature_units), dataset_id=ds.id, dataset_fingerprint=ds.fingerprint(),
                       dataset_kind=ds.provenance.kind, training=training, calibration=calibration, interval=interval,
                       cv_summary=cv_summary, background=bg, environment={k: str(v) for k, v in env.items()})
