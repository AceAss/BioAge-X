"""Build a :class:`Dataset` from a user's CSV (one row per sample).

Uploaded data are labelled ``kind="upload"`` everywhere they appear: BioAge-X cannot verify where they came from.
Every problem is reported as a ``ValueError`` with a message that says what to change in the file.
"""

from __future__ import annotations

import io
import re
import secrets
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bioage.benchmarks.clocks import PHENOAGE_INPUTS, check_units
from bioage.data.csvio import ID_COLUMNS, read_table
from bioage.data.schema import KIND_UPLOAD, Dataset, Provenance, utc_now

MAX_BYTES = 100 * 1024 * 1024
MAX_ROWS = 200_000
MAX_COLS = 50_000
MIN_SAMPLES = 20
_MALE, _FEMALE = {"m", "male", "man"}, {"f", "female", "woman"}
_DIED = {"1", "yes", "true", "dead", "died", "deceased", "event"}
_ALIVE = {"0", "no", "false", "alive", "censored"}
FOLLOW_UP_UNITS = ("months", "years")


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "upload"
    return s if s[0].isalnum() else "u" + s


def _read(source: Union[str, Path, bytes, io.IOBase], max_bytes: int, text_columns: Sequence[str] = ()) -> Tuple[pd.DataFrame, List[str]]:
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
    df, notes = read_table(raw, nrows=MAX_ROWS + 1, text_columns=text_columns)
    if len(df) > MAX_ROWS:
        raise ValueError(f"More than {MAX_ROWS:,} rows; split the file or subsample it.")
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"More than {MAX_COLS:,} columns.")
    return df, notes


def _find(df: pd.DataFrame, wanted: str, what: str) -> str:
    if wanted in df.columns:
        return wanted
    lower = {c.lower(): c for c in df.columns}
    if wanted.lower() in lower:
        return lower[wanted.lower()]
    hint = [c for c in df.columns if what.lower() in c.lower()][:5]
    raise ValueError(f"No {what} column named {wanted!r}." + (f" Did you mean one of {hint}?" if hint else
                                                             f" Columns found: {list(df.columns[:8])}{' ...' if df.shape[1] > 8 else ''}."))


_ROW_NUMBER_NAMES = re.compile(r"(?:unnamed: \d+|index|row|rowid|row_number)", re.IGNORECASE)


def _identifiers(df: pd.DataFrame, reserved) -> Tuple[List[str], List[str]]:
    """Columns that name the rows, and columns that only number them. Neither may ever be a predictor: in a file sorted by
    age or by clinic a row number predicts age very well and means nothing."""
    named = [c for c in df.columns if c not in reserved and c.lower() in ID_COLUMNS]
    first = df.columns[0]
    if first == "Unnamed: 0" and first not in reserved:  # pandas writes its index under an empty header
        named.append(first)
    numbered = []
    for c in df.columns:
        if c in reserved or c in named or not _ROW_NUMBER_NAMES.fullmatch(c):
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if len(v) and v.notna().all() and v.is_unique and (v % 1 == 0).all() and v.max() - v.min() == len(v) - 1:
            numbered.append(c)
    return named, numbered


def _follow_up(df: pd.DataFrame, time_col: str, event_col: str, unit: str, ids, notes: List[str]) -> pd.DataFrame:
    """Follow-up time and death indicator from two user columns; a sample missing either has no follow-up."""
    time = pd.to_numeric(df[time_col], errors="coerce")
    if (df[time_col].notna() & time.isna()).any():
        raise ValueError(f"The follow-up column {time_col!r} must hold numbers ({unit}).")
    if (time < 0).any():
        raise ValueError(f"Follow-up times in {time_col!r} cannot be negative.")
    raw = df[event_col]
    text = raw.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
    event = pd.Series(np.where(text.isin(_DIED), 1.0, np.where(text.isin(_ALIVE), 0.0, np.nan)), index=df.index)
    unknown = raw.notna() & (text != "") & event.isna()
    if unknown.any():
        raise ValueError(f"The event column {event_col!r} must say 1 or 0 (or dead/alive, yes/no); found {raw[unknown].iloc[0]!r}.")
    known = time.notna() & event.notna()
    if not known.any():
        raise ValueError("No sample has both a follow-up time and an event indicator.")
    if (~known).any():
        notes.append(f"{int((~known).sum())} sample(s) lack follow-up; they are used for age modelling but not for outcome analysis.")
    months = time.to_numpy(dtype=float) * (12.0 if unit == "years" else 1.0)
    return pd.DataFrame({"time_months": np.where(known, months, np.nan), "event": np.where(known, event, np.nan)}, index=ids)


def dataset_from_csv(source, *, name: str, age_column: str = "age", id_column: Optional[str] = None,
                     sex_column: Optional[str] = None, group_column: Optional[str] = None, modality: Optional[str] = None,
                     ds_id: Optional[str] = None, units: Optional[Dict[str, str]] = None, filename: str = "upload.csv",
                     max_bytes: int = MAX_BYTES, followup_column: Optional[str] = None, event_column: Optional[str] = None,
                     followup_unit: str = "months") -> Dataset:
    name = (name or "").strip()
    if not name:
        raise ValueError("Give the dataset a name.")
    if modality not in (None, "clinical", "methylation"):
        raise ValueError("modality must be 'clinical' or 'methylation'.")
    if bool(followup_column) != bool(event_column):
        raise ValueError("Give both the follow-up time column and the event column, or neither.")
    if followup_unit not in FOLLOW_UP_UNITS:
        raise ValueError("followup_unit must be 'months' or 'years'.")
    df, read_notes = _read(source, max_bytes, [id_column] if id_column else ID_COLUMNS)
    age_col = _find(df, age_column, "age")
    reserved = {age_col}
    id_col = _find(df, id_column, "sample id") if id_column else None
    sex_col = _find(df, sex_column, "sex") if sex_column else None
    grp_col = _find(df, group_column, "group") if group_column else None
    time_col = _find(df, followup_column, "follow-up") if followup_column else None
    event_col = _find(df, event_column, "event") if event_column else None
    reserved |= {c for c in (id_col, sex_col, grp_col, time_col, event_col) if c}
    named_ids, row_numbers = _identifiers(df, reserved)
    reserved |= set(named_ids) | set(row_numbers)
    notes: List[str] = ["Uploaded by the user; BioAge-X cannot verify where these numbers came from."] + read_notes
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

    if not id_col:
        for c in named_ids:
            values = df[c].astype(str).str.strip()
            if df[c].notna().all() and (values != "").all() and values.is_unique:
                id_col = c
                notes.append(f"{c!r} was used as the sample id, not as a predictor.")
                break
    others = [c for c in named_ids + row_numbers if c != id_col]
    if others:
        notes.append(f"{others} look like identifiers or row numbers and were not used as predictors.")

    if id_col:
        ids = df[id_col].astype(str).str.strip()
        blank = df[id_col].isna() | (ids == "")
        if blank.any():
            raise ValueError(f"{int(blank.sum())} row(s) have no sample id in {id_col!r}. Give every row an id, or leave the "
                             "sample id column unset to have rows numbered for you.")
        if ids.duplicated().any():
            raise ValueError(f"Sample ids in {id_col!r} are not unique (for example {ids[ids.duplicated()].iloc[0]!r}).")
    else:
        ids = pd.Series([f"UPL-{i:05d}" for i in range(len(df))])
    outcomes = _follow_up(df, time_col, event_col, followup_unit, ids.to_numpy(), notes) if time_col else None

    feats: Dict[str, pd.Series] = {}
    ignored: List[str] = []
    unreadable: List[str] = []
    for c in df.columns:
        if c in reserved:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        nonblank = df[c].notna().sum()
        if nonblank == 0 or v.notna().sum() < 0.5 * nonblank or v.notna().sum() == 0:
            ignored.append(c)
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            bad = df[c].notna() & (df[c].astype(str).str.strip() != "") & v.isna()
            if bad.any():
                unreadable.append(f"{c}: {int(bad.sum())}, for example {str(df[c][bad].iloc[0]).strip()[:12]!r}")
        feats[c] = v.astype(float).replace([np.inf, -np.inf], np.nan)
    if ignored:
        notes.append(f"{len(ignored)} non-numeric or empty column(s) were ignored: {ignored[:6]}{' ...' if len(ignored) > 6 else ''}.")
    if unreadable:
        notes.append(f"Some cells are not numbers and were treated as missing ({'; '.join(unreadable[:6])}"
                     f"{'; ...' if len(unreadable) > 6 else ''}).")
    canonical = {name.lower(): name for name in PHENOAGE_INPUTS}
    lost = [c for c in ignored if c.lower() in canonical]
    if lost:
        notes.append(f"The PhenoAge measurement(s) {lost} were ignored because they hold no numbers or mostly text, so the models "
                     "and the PhenoAge comparison cannot use them.")
    misspelt = [f"{c} (expected {canonical[c.lower()]})" for c in feats if c.lower() in canonical and c != canonical[c.lower()]]
    if misspelt:
        notes.append(f"Some columns are PhenoAge measurements spelled differently: {', '.join(misspelt)}. Use the exact names to "
                     "compare with PhenoAge.")
    if len(feats) < 2:
        raise ValueError("Fewer than two numeric feature columns were found. Put one biomarker or CpG per column.")
    X = pd.DataFrame(feats)
    X.index = ids.to_numpy()

    if modality is None:
        sample = X.iloc[:100].to_numpy(dtype=float)
        finite = sample[np.isfinite(sample)]
        modality = "methylation" if X.shape[1] >= 200 and finite.size and np.mean((finite >= 0) & (finite <= 1)) > 0.9 else "clinical"
        processing.append(f"Modality inferred as {modality!r} from the shape and range of the values; override it if that is wrong.")

    if modality == "clinical":
        notes.extend(check_units(X))

    meta = pd.DataFrame(index=X.index)
    if sex_col:
        s = df[sex_col].astype(str).str.strip().str.lower()
        code = np.where(s.isin(_MALE), "M", np.where(s.isin(_FEMALE), "F", "unknown"))
        meta["sex"] = code
        odd = df[sex_col].notna().to_numpy() & (code == "unknown")
        if odd.any():
            found = sorted({str(v).strip()[:12] for v in df[sex_col][odd]})[:4]
            notes.append(f"{int(odd.sum())} row(s) have a value in {sex_col!r} that is not recognised as male or female "
                         f"({', '.join(map(repr, found))}) and are recorded as unknown. Use M and F, or male and female.")
    if grp_col:
        meta["group"] = df[grp_col].astype(str).to_numpy()
    outcome_info = {} if outcomes is None else {
        "type": "user_follow_up", "description": f"Follow-up from the uploaded columns {time_col!r} and {event_col!r}",
        "notes": ["Supplied by the user; BioAge-X cannot verify it."]}
    base = ds_id or f"upload-{slugify(name)}-{secrets.token_hex(2)}"
    return Dataset(
        id=base, name=name, X=X, y=pd.Series(age.to_numpy(), index=X.index), meta=meta, modality=modality,
        provenance=Provenance(kind=KIND_UPLOAD, source=f"User upload: {filename}", retrieved_at=utc_now(), processing=processing, notes=notes),
        feature_units=dict(units or {}), description=f"Uploaded CSV with {X.shape[0]} samples and {X.shape[1]} features.",
        outcomes=outcomes, outcome_info=outcome_info)
