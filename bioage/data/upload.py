"""Build a :class:`Dataset` from a user's CSV (one row per sample).

Uploaded data are labelled ``kind="upload"`` everywhere they appear: BioAge-X cannot verify where they came from.
Every problem is reported as a ``ValueError`` with a message that says what to change in the file.
"""

from __future__ import annotations

import csv
import io
import re
import secrets
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from bioage.data.schema import KIND_UPLOAD, Dataset, Provenance, utc_now

MAX_BYTES = 100 * 1024 * 1024
MAX_ROWS = 200_000
MAX_COLS = 50_000
MIN_SAMPLES = 20
_MALE, _FEMALE = {"m", "male", "man"}, {"f", "female", "woman"}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "upload"
    return s if s[0].isalnum() else "u" + s


def _read(source: Union[str, Path, bytes, io.IOBase], max_bytes: int) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.stat().st_size > max_bytes:
            raise ValueError(f"The file is larger than the {max_bytes // 2**20} MB limit.")
        raw = p.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    else:
        raw = source.read()
    if len(raw) > max_bytes:
        raise ValueError(f"The file is larger than the {max_bytes // 2**20} MB limit.")
    if not raw.strip():
        raise ValueError("The file is empty.")
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        sep = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    header = [h.strip() for h in next(csv.reader(io.StringIO(text), delimiter=sep), [])]
    seen = {h for i, h in enumerate(header) if h in header[:i]}
    if seen:  # pandas would silently rename repeated headers (a, a.1), so look at the raw header row
        raise ValueError(f"Duplicate column names: {sorted(seen)[:5]}. Column names must be unique.")
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, low_memory=False, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"The file could not be read as a table: {exc}") from None
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) > MAX_ROWS:
        raise ValueError(f"More than {MAX_ROWS:,} rows; split the file or subsample it.")
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"More than {MAX_COLS:,} columns.")
    return df


def _find(df: pd.DataFrame, wanted: str, what: str) -> str:
    if wanted in df.columns:
        return wanted
    lower = {c.lower(): c for c in df.columns}
    if wanted.lower() in lower:
        return lower[wanted.lower()]
    hint = [c for c in df.columns if what.lower() in c.lower()][:5]
    raise ValueError(f"No {what} column named {wanted!r}." + (f" Did you mean one of {hint}?" if hint else
                                                             f" Columns found: {list(df.columns[:8])}{' ...' if df.shape[1] > 8 else ''}."))


def dataset_from_csv(source, *, name: str, age_column: str = "age", id_column: Optional[str] = None,
                     sex_column: Optional[str] = None, group_column: Optional[str] = None, modality: Optional[str] = None,
                     ds_id: Optional[str] = None, units: Optional[Dict[str, str]] = None, filename: str = "upload.csv",
                     max_bytes: int = MAX_BYTES) -> Dataset:
    name = (name or "").strip()
    if not name:
        raise ValueError("Give the dataset a name.")
    if modality not in (None, "clinical", "methylation"):
        raise ValueError("modality must be 'clinical' or 'methylation'.")
    df = _read(source, max_bytes)
    age_col = _find(df, age_column, "age")
    reserved = {age_col}
    id_col = _find(df, id_column, "sample id") if id_column else None
    sex_col = _find(df, sex_column, "sex") if sex_column else None
    grp_col = _find(df, group_column, "group") if group_column else None
    reserved |= {c for c in (id_col, sex_col, grp_col) if c}
    notes: List[str] = ["Uploaded by the user; BioAge-X cannot verify where these numbers came from."]
    processing: List[str] = [f"Read {len(df)} rows and {df.shape[1]} columns from {filename}."]

    age = pd.to_numeric(df[age_col], errors="coerce")
    keep = age.notna() & np.isfinite(age)
    if (~keep).any():
        notes.append(f"{int((~keep).sum())} row(s) without a numeric age were dropped.")
    df, age = df.loc[keep].reset_index(drop=True), age.loc[keep].reset_index(drop=True)
    if len(df) < MIN_SAMPLES:
        raise ValueError(f"Only {len(df)} sample(s) have an age; at least {MIN_SAMPLES} are needed.")
    if (age < 0).any() or (age > 120).any():
        raise ValueError("Ages must be in years between 0 and 120; check the age column's units.")

    if id_col:
        ids = df[id_col].astype(str).str.strip()
        if ids.duplicated().any():
            raise ValueError(f"Sample ids in {id_col!r} are not unique (for example {ids[ids.duplicated()].iloc[0]!r}).")
    else:
        ids = pd.Series([f"UPL-{i:05d}" for i in range(len(df))])

    feats: Dict[str, pd.Series] = {}
    ignored: List[str] = []
    for c in df.columns:
        if c in reserved:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        nonblank = df[c].notna().sum()
        if nonblank == 0 or v.notna().sum() < 0.5 * nonblank or v.notna().sum() == 0:
            ignored.append(c)
            continue
        feats[c] = v.astype(float).replace([np.inf, -np.inf], np.nan)
    if ignored:
        notes.append(f"{len(ignored)} non-numeric or empty column(s) were ignored: {ignored[:6]}{' ...' if len(ignored) > 6 else ''}.")
    if len(feats) < 2:
        raise ValueError("Fewer than two numeric feature columns were found. Put one biomarker or CpG per column.")
    X = pd.DataFrame(feats)
    X.index = ids.to_numpy()

    if modality is None:
        sample = X.iloc[:100].to_numpy(dtype=float)
        finite = sample[np.isfinite(sample)]
        modality = "methylation" if X.shape[1] >= 200 and finite.size and np.mean((finite >= 0) & (finite <= 1)) > 0.9 else "clinical"
        processing.append(f"Modality inferred as {modality!r} from the shape and range of the values; override it if that is wrong.")

    meta = pd.DataFrame(index=X.index)
    if sex_col:
        s = df[sex_col].astype(str).str.strip().str.lower()
        meta["sex"] = np.where(s.isin(_MALE), "M", np.where(s.isin(_FEMALE), "F", "unknown"))
    if grp_col:
        meta["group"] = df[grp_col].astype(str).to_numpy()
    base = ds_id or f"upload-{slugify(name)}-{secrets.token_hex(2)}"
    return Dataset(
        id=base, name=name, X=X, y=pd.Series(age.to_numpy(), index=X.index), meta=meta, modality=modality,
        provenance=Provenance(kind=KIND_UPLOAD, source=f"User upload: {filename}", retrieved_at=utc_now(), processing=processing, notes=notes),
        feature_units=dict(units or {}), description=f"Uploaded CSV with {X.shape[0]} samples and {X.shape[1]} features.")
