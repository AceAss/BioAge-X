"""Fold-internal preprocessing.

``FoldPreprocessor`` learns *everything* it applies (which features survive, the imputation values, the
screening ranking, the scaling constants) from the data passed to ``fit`` and nothing else. Placed as the first
step of an sklearn ``Pipeline`` it is refitted inside every cross-validation fold, so no statistic of a held-out
sample can influence how that sample is processed.

Order of operations
    1. optional natural-log transform of strictly positive, right-skewed columns (``log_columns``);
       non-positive values become missing, never clipped
    2. drop features whose training missing fraction exceeds ``max_missing``
    3. impute the remaining gaps with the training median (or mean)
    4. drop constant features
    5. optional univariate screen: keep the ``screen_k`` features with the largest |Pearson r| with the target,
       measured on the training data only
    6. optional z-scoring with training mean and standard deviation
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _as_frame(X, names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D feature matrix.")
    cols = list(names) if names is not None else [f"x{i}" for i in range(arr.shape[1])]
    if len(cols) != arr.shape[1]:
        raise ValueError(f"Expected {len(cols)} columns, got {arr.shape[1]}.")
    return pd.DataFrame(arr, columns=cols)


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        log_columns: Sequence[str] = (),
        max_missing: float = 0.20,
        impute: str = "median",
        screen_k: Optional[int] = None,
        standardize: bool = True,
    ):
        self.log_columns = log_columns
        self.max_missing = max_missing
        self.impute = impute
        self.screen_k = screen_k
        self.standardize = standardize

    # ------------------------------------------------------------------ helpers
    def _values(self, X) -> np.ndarray:
        df = _as_frame(X, getattr(self, "feature_names_in_", None))
        missing = [c for c in self.feature_names_in_ if c not in df.columns]
        if missing:
            raise ValueError(f"Input is missing {len(missing)} training feature(s), e.g. {missing[:3]}.")
        arr = df[list(self.feature_names_in_)].to_numpy(dtype=np.float64, copy=True)
        if self._log_idx_.size:
            sub = arr[:, self._log_idx_]
            with np.errstate(invalid="ignore", divide="ignore"):
                arr[:, self._log_idx_] = np.where(sub > 0, np.log(np.where(sub > 0, sub, 1.0)), np.nan)
        return arr

    # ---------------------------------------------------------------------- fit
    def fit(self, X, y=None):
        if self.impute not in ("median", "mean"):
            raise ValueError("impute must be 'median' or 'mean'.")
        df = _as_frame(X)
        self.feature_names_in_ = np.array([str(c) for c in df.columns], dtype=object)
        df = df.copy()
        df.columns = list(self.feature_names_in_)
        log_set = {str(c) for c in self.log_columns}
        self._log_idx_ = np.array([i for i, c in enumerate(self.feature_names_in_) if c in log_set], dtype=int)
        self.n_features_in_ = len(self.feature_names_in_)

        arr = self._values(df)
        n = arr.shape[0]
        if n < 2:
            raise ValueError("Need at least two training samples.")
        miss_frac = np.isnan(arr).mean(axis=0)
        keep = miss_frac <= self.max_missing
        dropped: Dict[str, List[str]] = {"too_many_missing": list(self.feature_names_in_[~keep])}
        if not keep.any():
            raise ValueError("Every feature exceeds the missing-value limit; nothing left to model.")

        with np.errstate(all="ignore"):
            center = np.nanmedian(arr, axis=0) if self.impute == "median" else np.nanmean(arr, axis=0)
        filled = np.where(np.isnan(arr), center[None, :], arr)
        var = filled.var(axis=0)
        nonconst = var > 0
        dropped["constant"] = list(self.feature_names_in_[keep & ~nonconst])
        keep &= nonconst
        if not keep.any():
            raise ValueError("All remaining features are constant in the training data.")

        dropped["not_screened"] = []
        idx = np.flatnonzero(keep)
        if self.screen_k is not None and idx.size > self.screen_k:
            if y is None:
                raise ValueError("screen_k requires the training target to be passed to fit().")
            yy = np.asarray(y, dtype=np.float64).ravel()
            if yy.shape[0] != n:
                raise ValueError("X and y have different lengths.")
            yc = yy - yy.mean()
            sub = filled[:, idx]
            subc = sub - sub.mean(axis=0)
            denom = np.sqrt((subc ** 2).sum(axis=0) * (yc ** 2).sum())
            with np.errstate(all="ignore"):
                r = np.abs((subc * yc[:, None]).sum(axis=0) / denom)
            r = np.nan_to_num(r, nan=-1.0)
            order = np.argsort(-r, kind="stable")[: self.screen_k]
            chosen = np.sort(idx[order])
            dropped["not_screened"] = list(self.feature_names_in_[np.setdiff1d(idx, chosen)][:50])
            self.n_not_screened_ = int(idx.size - chosen.size)
            idx = chosen
        else:
            self.n_not_screened_ = 0

        self.kept_idx_ = idx
        self.center_ = center[idx]
        sub = filled[:, idx]
        self.mean_ = sub.mean(axis=0)
        sd = sub.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        self.feature_names_out_ = self.feature_names_in_[idx]
        self.missing_fraction_ = miss_frac[idx]
        self.dropped_ = dropped
        self.n_dropped_ = {k: (len(v) if k != "not_screened" else self.n_not_screened_) for k, v in dropped.items()}
        self.is_fitted_ = True
        return self

    # ---------------------------------------------------------------- transform
    def transform(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("FoldPreprocessor is not fitted.")
        arr = self._values(X)[:, self.kept_idx_]
        arr = np.where(np.isnan(arr), self.center_[None, :], arr)
        if self.standardize:
            arr = (arr - self.mean_) / self.scale_
        return arr

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)

    def describe(self) -> Dict[str, object]:
        """Compact, JSON-friendly summary of what was learned (for reports)."""
        return {
            "n_features_in": int(self.n_features_in_),
            "n_features_out": int(len(self.kept_idx_)),
            "dropped_too_many_missing": int(self.n_dropped_["too_many_missing"]),
            "dropped_constant": int(self.n_dropped_["constant"]),
            "dropped_by_screen": int(self.n_dropped_["not_screened"]),
            "log_transformed": [str(c) for c in self.feature_names_in_[self._log_idx_]],
            "impute": self.impute,
            "standardized": bool(self.standardize),
            "screen_k": self.screen_k,
        }
