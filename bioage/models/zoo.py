"""Model zoo: every predictor is an sklearn ``Pipeline`` of ``FoldPreprocessor`` -> estimator.

Because preprocessing lives inside the pipeline, cloning and refitting the pipeline in each cross-validation fold
is all that is needed to keep held-out data out of every fitted quantity.

Nothing is substituted silently: a model that needs an optional package (xgboost) is reported as unavailable
instead of being replaced by a different algorithm under the same name.
"""

from __future__ import annotations

import importlib.util
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.pipeline import Pipeline

from bioage.preprocessing.pipeline import FoldPreprocessor

# Methylation matrices have tens of thousands of columns; screening to this many (inside each fold) keeps fits fast.
DEFAULT_SCREEN_K = {"methylation": 2000}
DEFAULT_LOG_COLUMNS = ("crp_mg_dL",)  # hs-CRP is strongly right-skewed; PhenoAge itself uses ln(CRP)


def _elasticnet_cv(l1_ratio: Sequence[float], n_alphas: int, seed: int, n_jobs: Optional[int]) -> ElasticNetCV:
    params = inspect.signature(ElasticNetCV.__init__).parameters
    kw: Dict[str, Any] = dict(l1_ratio=list(l1_ratio), cv=5, max_iter=5000, tol=1e-3, random_state=seed, n_jobs=n_jobs)
    kw["n_alphas" if "n_alphas" in params else "alphas"] = n_alphas  # sklearn >= 1.7 takes an int in `alphas`
    return ElasticNetCV(**kw)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    family: str
    description: str
    build: Callable[[int, Optional[int]], BaseEstimator]
    standardize: bool = True
    linear: bool = False
    requires: Optional[str] = None  # importable module name

    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None


def _build_xgboost(seed: int, n_jobs: Optional[int]):
    import xgboost as xgb  # only reached when available()

    return xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.6,
                            reg_lambda=2.0, random_state=seed, n_jobs=n_jobs or 1)


MODELS: Dict[str, ModelSpec] = {m.id: m for m in [
    ModelSpec("mean", "Mean-age baseline", "baseline",
              "Predicts the training-set mean age for everyone. Any useful model must beat this.",
              lambda seed, n_jobs: DummyRegressor(strategy="mean"), standardize=False),
    ModelSpec("ridge", "Ridge regression", "linear",
              "L2-penalised linear model; penalty chosen by efficient leave-one-out cross-validation.",
              lambda seed, n_jobs: RidgeCV(alphas=np.logspace(-2, 4, 25)), linear=True),
    ModelSpec("elasticnet", "Elastic net", "linear",
              "L1+L2-penalised linear model (the family behind published epigenetic clocks); penalty and L1 ratio "
              "chosen by inner 5-fold cross-validation.",
              lambda seed, n_jobs: _elasticnet_cv([0.2, 0.5, 0.8, 0.95], 30, seed, n_jobs), linear=True),
    ModelSpec("random_forest", "Random forest", "tree",
              "Bagged regression trees; captures non-linear and interaction effects.",
              lambda seed, n_jobs: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.33,
                                                         n_jobs=n_jobs, random_state=seed), standardize=False),
    ModelSpec("hist_gradient_boosting", "Gradient boosting (histogram)", "boosting",
              "scikit-learn histogram gradient boosting with early stopping on an internal validation split.",
              lambda seed, n_jobs: HistGradientBoostingRegressor(
                  max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed),
              standardize=False),
    ModelSpec("xgboost", "XGBoost", "boosting", "Gradient-boosted trees (requires the optional xgboost package).",
              _build_xgboost, standardize=False, requires="xgboost"),
]}

DEFAULT_MODELS: Dict[str, List[str]] = {
    "clinical": ["mean", "ridge", "elasticnet", "random_forest", "hist_gradient_boosting"],
    "methylation": ["mean", "elasticnet", "ridge", "random_forest"],
}


def list_models() -> List[Dict[str, Any]]:
    out = []
    for m in MODELS.values():
        out.append({"id": m.id, "label": m.label, "family": m.family, "description": m.description,
                    "available": m.available(), "linear": m.linear,
                    "unavailable_reason": None if m.available() else f"requires the optional package '{m.requires}'"})
    return out


def default_models(modality: str) -> List[str]:
    return [m for m in DEFAULT_MODELS.get(modality, DEFAULT_MODELS["clinical"]) if MODELS[m].available()]


def default_prep_kwargs(modality: str, feature_names: Sequence[str]) -> Dict[str, Any]:
    log_cols = tuple(c for c in DEFAULT_LOG_COLUMNS if c in set(feature_names)) if modality == "clinical" else ()
    return {"log_columns": log_cols, "screen_k": DEFAULT_SCREEN_K.get(modality), "max_missing": 0.20}


def build_pipeline(model_id: str, *, seed: int = 0, n_jobs: Optional[int] = None,
                   prep_kwargs: Optional[Dict[str, Any]] = None) -> Pipeline:
    spec = MODELS.get(model_id)
    if spec is None:
        raise KeyError(f"Unknown model {model_id!r}. Known: {sorted(MODELS)}")
    if not spec.available():
        raise RuntimeError(f"Model {spec.label!r} is unavailable: it requires the optional package '{spec.requires}'.")
    kw = dict(prep_kwargs or {})
    kw["standardize"] = spec.standardize
    return Pipeline([("prep", FoldPreprocessor(**kw)), ("model", spec.build(seed, n_jobs))])


def fresh(pipe: Pipeline) -> Pipeline:
    """An unfitted copy (all learned state discarded)."""
    return clone(pipe)
