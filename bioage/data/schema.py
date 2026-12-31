"""The Dataset container: features, target, sample metadata and provenance.

Every dataset that enters the platform, whether downloaded, simulated or
uploaded, is represented by the same object. Provenance is mandatory and
travels with the data, so that a result can always be traced back to what
the numbers actually are (a real cohort, a simulation, a user upload).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

KIND_REAL = "real"
KIND_SYNTHETIC = "synthetic"
KIND_UPLOAD = "upload"
VALID_KINDS = (KIND_REAL, KIND_SYNTHETIC, KIND_UPLOAD)

TARGET_COLUMN = "chronological_age"
OUTCOME_COLUMNS = ("time_months", "event", "cause")   # follow-up in months, 1 = died, cause of death code where known
_FLOAT32_FEATURE_THRESHOLD = 5000  # wide matrices (methylation arrays) are stored as float32


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class Provenance:
    """Where the numbers came from and what was done to them."""

    kind: str
    source: str
    accession: Optional[str] = None
    url: Optional[str] = None
    retrieved_at: Optional[str] = None
    license: Optional[str] = None
    citation: Optional[str] = None
    files: List[Dict[str, Any]] = field(default_factory=list)
    processing: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in VALID_KINDS:
            raise ValueError(f"Provenance.kind must be one of {VALID_KINDS}, got {self.kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Provenance":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def _canonical_features(X: pd.DataFrame) -> pd.DataFrame:
    dtype = np.float32 if X.shape[1] > _FLOAT32_FEATURE_THRESHOLD else np.float64
    return X.astype(dtype)


def _canonical_outcomes(outcomes: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """One row per sample, in the order of ``index``, with NaN where follow-up is unknown."""
    o = outcomes.copy()
    o.index = o.index.astype(str)
    if not o.index.is_unique:
        raise ValueError("Follow-up rows must be unique per sample.")
    if not o.index.isin(index).all():
        raise ValueError("Follow-up refers to samples that are not in the dataset.")
    missing = [c for c in OUTCOME_COLUMNS[:2] if c not in o.columns]
    if missing:
        raise ValueError(f"Follow-up needs the column(s) {missing}.")
    if "cause" not in o.columns:
        o["cause"] = np.nan
    o = o.reindex(index)[list(OUTCOME_COLUMNS)].apply(pd.to_numeric, errors="coerce").astype(float)
    time, event = o["time_months"].to_numpy(), o["event"].to_numpy()
    if (np.isnan(time) != np.isnan(event)).any():
        raise ValueError("Each sample needs both a follow-up time and an event indicator, or neither.")
    known = ~np.isnan(time)
    if not np.isfinite(time[known]).all() or (time[known] < 0).any():
        raise ValueError("Follow-up times must be non-negative numbers.")
    if not np.isin(event[known], (0.0, 1.0)).all():
        raise ValueError("The event indicator must be 0 (censored) or 1 (died).")
    o.index.name = None
    return o


def _swap_in(tmp: Path, final: Path) -> None:
    """Move the directory ``tmp`` to ``final``. An existing copy is renamed aside first and deleted afterwards, so that if the
    move fails (on Windows, while another process still has one of its files open) the old copy stays as it was."""
    if not final.exists():
        os.replace(tmp, final)
        return
    aside = Path(tempfile.mkdtemp(prefix=f".{final.name}.old.", dir=final.parent))
    aside.rmdir()  # only the unused name is wanted
    os.replace(final, aside)
    try:
        os.replace(tmp, final)
    except OSError:
        os.replace(aside, final)
        raise
    shutil.rmtree(aside, ignore_errors=True)


@dataclass
class Dataset:
    """Samples x features matrix with a chronological-age target."""

    id: str
    name: str
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    modality: str
    provenance: Provenance
    target: str = TARGET_COLUMN
    feature_groups: Dict[str, List[str]] = field(default_factory=dict)
    feature_units: Dict[str, str] = field(default_factory=dict)
    description: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)
    # Columns that only published reference formulas may read, such as the CpGs of a clock that are not in ``X``. A model is
    # trained on ``X`` alone: the clocks chose their CpGs with age labels, often from the samples evaluated here, so offering
    # those columns to a model would let information about the labels into its candidate features. Same samples as ``X``,
    # no column in common with it; not part of the fingerprint.
    reference_X: Optional[pd.DataFrame] = None
    # Follow-up for time-to-event analysis (columns ``OUTCOME_COLUMNS``), indexed like ``X``, NaN where unknown. It is what a model is
    # judged against, never an input to one, and it is not part of the fingerprint, so linking it later changes no earlier result.
    outcomes: Optional[pd.DataFrame] = None
    outcome_info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = self.X.copy()
        self.X.index = self.X.index.astype(str)
        self.X.columns = self.X.columns.astype(str)
        if not self.X.index.is_unique:
            raise ValueError("Sample identifiers must be unique.")
        if not self.X.columns.is_unique:
            raise ValueError("Feature names must be unique.")
        non_numeric = [c for c in self.X.columns if not pd.api.types.is_numeric_dtype(self.X[c])]
        if non_numeric:
            raise ValueError(f"Feature matrix must be numeric; non-numeric columns: {non_numeric[:5]}")
        self.X = _canonical_features(self.X)

        y = pd.Series(self.y).copy()
        positional = isinstance(y.index, pd.RangeIndex) and len(y) == len(self.X)
        y.index = y.index.astype(str)
        if y.index.equals(self.X.index):
            pass
        elif y.index.is_unique and set(y.index) == set(self.X.index):
            y = y.reindex(self.X.index)
        elif positional:
            y = pd.Series(y.to_numpy(), index=self.X.index)
        else:
            raise ValueError("Target index does not match the feature matrix index.")
        self.y = pd.to_numeric(y, errors="coerce").astype(float).rename(self.target)
        if not np.isfinite(self.y.to_numpy()).all():
            raise ValueError("Chronological age contains missing or non-finite values.")
        if (self.y < 0).any() or (self.y > 130).any():
            raise ValueError("Chronological age outside the plausible range [0, 130] years.")

        self.meta = self.meta.copy()
        self.meta.index = self.meta.index.astype(str)
        if not self.meta.index.equals(self.X.index):
            self.meta = self.meta.reindex(self.X.index)
        self.X.index.name = self.y.index.name = self.meta.index.name = None  # one canonical, unnamed sample index
        if not self.feature_groups:
            self.feature_groups = {self.modality: list(self.X.columns)}

        if self.reference_X is not None:
            ref = self.reference_X.copy()
            ref.index = ref.index.astype(str)
            ref.columns = ref.columns.astype(str)
            if not ref.index.is_unique or set(ref.index) != set(self.X.index):
                raise ValueError("The reference block must cover exactly the samples of the feature matrix.")
            ref = ref.reindex(self.X.index)
            ref = ref.loc[:, ~ref.columns.isin(self.X.columns)]      # a column already in X is read from X
            if not ref.columns.is_unique:
                raise ValueError("Reference feature names must be unique.")
            non_numeric = [c for c in ref.columns if not pd.api.types.is_numeric_dtype(ref[c])]
            if non_numeric:
                raise ValueError(f"The reference block must be numeric; non-numeric columns: {non_numeric[:5]}")
            ref.index.name = None
            self.reference_X = _canonical_features(ref) if ref.shape[1] else None

        if self.outcomes is not None:
            self.outcomes = _canonical_outcomes(self.outcomes, self.X.index)

    # ------------------------------------------------------------------ views
    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_reference_features(self) -> int:
        """Columns that only reference formulas read (not counted in ``n_features``)."""
        return 0 if self.reference_X is None else int(self.reference_X.shape[1])

    def outcome_summary(self) -> Optional[Dict[str, Any]]:
        """Counts of the linked follow-up, or None when the dataset has none."""
        if self.outcomes is None:
            return None
        known = self.outcomes.dropna(subset=["time_months", "event"])
        years = known["time_months"].to_numpy(dtype=float) / 12.0
        info = self.outcome_info
        return {"type": info.get("type"), "description": info.get("description"), "n_with_follow_up": int(len(known)),
                "n_events": int(known["event"].sum()),
                # rounded half up here, once: Python and the browser round a tie such as 3.25 differently
                "median_follow_up_years": float(np.floor(np.median(years) * 10 + 0.5 + 1e-9) / 10) if years.size else None,
                "max_follow_up_years": float(years.max()) if years.size else None}

    def outcomes_sha256(self) -> Optional[str]:
        """SHA-256 of the follow-up table in sample order, so a report says exactly which outcomes it used."""
        if self.outcomes is None:
            return None
        h = hashlib.sha256()
        h.update("\x1f".join(self.X.index).encode())
        h.update(np.ascontiguousarray(np.nan_to_num(self.outcomes.to_numpy(dtype=np.float64), nan=-1.0)).tobytes())
        return h.hexdigest()

    def fingerprint(self) -> str:
        """SHA-256 over feature names, sample ids, values and target (order-sensitive)."""
        h = hashlib.sha256()
        h.update("\x1f".join(self.X.columns).encode())
        h.update(b"\x1e")
        h.update("\x1f".join(self.X.index).encode())
        h.update(b"\x1e")
        h.update(np.ascontiguousarray(self.X.to_numpy(dtype=np.float64)).tobytes())
        h.update(np.ascontiguousarray(self.y.to_numpy(dtype=np.float64)).tobytes())
        return h.hexdigest()

    def summary(self, bins: int = 12) -> Dict[str, Any]:
        age = self.y.to_numpy(dtype=float)
        counts, edges = np.histogram(age, bins=bins)
        miss = self.X.isna()
        out: Dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "kind": self.provenance.kind,
            "modality": self.modality,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "age": {
                "mean": float(np.mean(age)),
                "sd": float(np.std(age, ddof=1)) if len(age) > 1 else 0.0,
                "median": float(np.median(age)),
                "min": float(np.min(age)),
                "max": float(np.max(age)),
                "histogram": {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]},
            },
            "missingness": {
                "overall_fraction": float(miss.to_numpy().mean()) if miss.size else 0.0,
                "features_with_missing": int((miss.sum(axis=0) > 0).sum()),
                "max_feature_fraction": float(miss.mean(axis=0).max()) if miss.shape[1] else 0.0,
                "samples_with_missing": int((miss.sum(axis=1) > 0).sum()),
            },
            "feature_groups": {k: len(v) for k, v in self.feature_groups.items()},
            "fingerprint": self.fingerprint(),
            "description": self.description,
            "created_at": self.created_at,
            "meta_columns": [str(c) for c in self.meta.columns],
        }
        if self.n_reference_features:
            out["n_reference_features"] = self.n_reference_features
        if self.outcomes is not None:
            out["outcomes"] = self.outcome_summary()
        for col in ("sex",):
            if col in self.meta.columns:
                vc = self.meta[col].astype("object").fillna("unknown").astype(str).value_counts()
                out[col] = {str(k): int(v) for k, v in vc.items()}
        return out

    # ------------------------------------------------------------ persistence
    def save(self, root: str | Path) -> Path:
        """Write to <root>/<id>/ atomically (temp dir + rename)."""
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        final = root / self.id
        tmp = Path(tempfile.mkdtemp(prefix=f".{self.id}.", dir=root))
        try:
            # X and y are stored in binary so that a reload is bit-for-bit identical (CSV float parsing is not).
            # The target is also written into meta.csv, purely so that the table is readable on its own.
            np.savez_compressed(tmp / "X.npz", X=self.X.to_numpy(), y=self.y.to_numpy(dtype=np.float64))
            reference_columns: List[str] = []
            if self.reference_X is not None and self.reference_X.shape[1]:
                np.savez_compressed(tmp / "reference_X.npz", X=self.reference_X.to_numpy())
                reference_columns = list(self.reference_X.columns)
            meta = self.meta.copy()
            meta.insert(0, self.target, self.y.to_numpy())
            meta.to_csv(tmp / "meta.csv", index_label="sample_id")
            if self.outcomes is not None:
                self.outcomes.to_csv(tmp / "outcomes.csv", index_label="sample_id")
            (tmp / "axes.json").write_text(json.dumps({
                "columns": list(self.X.columns),
                "index": list(self.X.index),
                "reference_columns": reference_columns,
            }))
            (tmp / "dataset.json").write_text(json.dumps({
                "id": self.id,
                "name": self.name,
                "modality": self.modality,
                "target": self.target,
                "description": self.description,
                "created_at": self.created_at,
                "provenance": self.provenance.to_dict(),
                "feature_groups": self.feature_groups,
                "feature_units": self.feature_units,
                "extras": self.extras,
                "outcome_info": self.outcome_info,
                "summary": self.summary(),
            }, indent=2))
            _swap_in(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return final

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        path = Path(path)
        info = json.loads((path / "dataset.json").read_text())
        axes = json.loads((path / "axes.json").read_text())
        with np.load(path / "X.npz") as z:
            values = z["X"]
            y_exact = z["y"] if "y" in z.files else None
        X = pd.DataFrame(values, index=axes["index"], columns=axes["columns"])
        reference_X = None
        if axes.get("reference_columns") and (path / "reference_X.npz").exists():
            with np.load(path / "reference_X.npz") as zr:
                reference_X = pd.DataFrame(zr["X"], index=axes["index"], columns=axes["reference_columns"])
        # No float_precision argument: pandas 3.1 deprecates it, and nothing here needs it. The target and the features come
        # back bit-exact from X.npz (the fingerprint hashes only those), and the CSV is a readable copy of the metadata.
        meta = pd.read_csv(path / "meta.csv", index_col="sample_id", dtype={"sample_id": str})
        meta.index = meta.index.astype(str)
        outcomes = None
        if (path / "outcomes.csv").exists():
            outcomes = pd.read_csv(path / "outcomes.csv", index_col="sample_id", dtype={"sample_id": str})
        target = info.get("target", TARGET_COLUMN)
        y_csv = meta.pop(target)
        y = pd.Series(y_exact, index=X.index) if y_exact is not None else y_csv
        return cls(
            id=info["id"], name=info["name"], X=X, y=y, meta=meta, modality=info["modality"],
            provenance=Provenance.from_dict(info["provenance"]), target=target,
            feature_groups=info.get("feature_groups", {}), feature_units=info.get("feature_units", {}),
            description=info.get("description", ""), extras=info.get("extras", {}),
            created_at=info.get("created_at", utc_now()), reference_X=reference_X,
            outcomes=outcomes, outcome_info=info.get("outcome_info", {}),
        )
