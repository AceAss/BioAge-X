"""Streaming parser for NCBI GEO "series matrix" files.

A series matrix is a tab-separated text file with a block of ``!Series_*`` /
``!Sample_*`` header lines followed by the data table::

    !Sample_geo_accession   "GSM1"  "GSM2"
    !Sample_characteristics_ch1   "age (y): 67"  "age (y): 24"
    !series_matrix_table_begin
    "ID_REF"  "GSM1"  "GSM2"
    "cg00000029"  0.51  0.47
    !series_matrix_table_end

Illumina 450K cohorts such as GSE40279 contain ~470,000 probes. Holding the full
table as float64 would need several gigabytes, so the parser is line-oriented
and can keep only a probe whitelist or the K highest-variance probes
(``top_variance``). Variance is label-free, so this pre-filter does not leak the
target into later cross-validation. ``reference_probes`` names a fixed list of probes (for
example the CpGs of a published clock) that are read as well but returned in a separate
block, ``SeriesMatrix.reference``. They are never part of the matrix a model is trained on:
a published clock chose its CpGs with age labels, often from the very samples evaluated
here, so offering them to a model would let information about those labels into its
candidate features. The model matrix is therefore the same whatever list is given.
"""

from __future__ import annotations

import gzip
import heapq
import io
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

TABLE_BEGIN = "!series_matrix_table_begin"
TABLE_END = "!series_matrix_table_end"
_NULL_TOKENS = {"", "null", "na", "nan", "n/a", "none", "."}


class GeoParseError(ValueError):
    """Raised when a series matrix is malformed or lacks required information."""


@dataclass
class SeriesMatrix:
    samples: pd.DataFrame
    matrix: pd.DataFrame  # samples x probes: what a model may be trained on
    info: Dict[str, Any] = field(default_factory=dict)
    # samples x probes: the requested reference probes that are not in ``matrix``; only reference formulas read them
    reference: Optional[pd.DataFrame] = None


def _open_text(path: Path | str):
    path = Path(path)
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace", newline="")
    return open(path, "rt", encoding="utf-8", errors="replace", newline="")


def _file_fraction(fh, size: int) -> Optional[float]:
    """How far through the file a text handle has read, from the position of the underlying binary file.

    For ``.gz`` files this is the position in the *compressed* file, which is what the download size refers to. Returns
    None when the position cannot be read; progress reporting must never be able to break a parse.
    """
    if size <= 0:
        return None
    try:
        buf = fh.buffer
        raw = getattr(buf, "fileobj", None) or buf
        return max(0.0, min(0.999, raw.tell() / size))
    except (AttributeError, OSError, ValueError):
        return None


def _unquote(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        token = token[1:-1]
    return token


def _split_row(line: str) -> List[str]:
    return [_unquote(t) for t in line.rstrip("\r\n").split("\t")]


def _to_float(token: str) -> float:
    t = token.strip().strip('"')
    if t.lower() in _NULL_TOKENS:
        return float("nan")
    try:
        return float(t)
    except ValueError:
        return float("nan")


def _parse_values(raw: str, n_expected: int) -> np.ndarray:
    """Fast path via numpy, falling back to a tolerant per-token parse."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr = np.fromstring(raw, dtype=np.float64, sep="\t")  # text mode (binary mode is the deprecated one)
        if arr.shape[0] == n_expected:
            return arr
    except ValueError:
        pass
    toks = raw.rstrip("\r\n").split("\t")
    if len(toks) != n_expected:
        raise GeoParseError(
            f"Data row has {len(toks)} values but the header declares {n_expected} samples."
        )
    return np.array([_to_float(t) for t in toks], dtype=np.float64)


def normalise_key(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip().lower())


def _characteristics_frame(rows: List[List[str]], n_samples: int) -> pd.DataFrame:
    """Turn ``key: value`` cells of the ``!Sample_characteristics_ch1`` rows into columns."""
    cols: Dict[str, List[Optional[str]]] = {}
    for r_i, row in enumerate(rows):
        for s_i in range(n_samples):
            cell = row[s_i] if s_i < len(row) else ""
            if ":" in cell:
                k, v = cell.split(":", 1)
                key = normalise_key(k)
            else:
                key, v = f"characteristic_{r_i + 1}", cell
            col = cols.setdefault(key, [None] * n_samples)
            if col[s_i] is None:
                col[s_i] = v.strip()
    return pd.DataFrame(cols)


def parse_series_matrix(
    path: str | Path,
    *,
    probes: Optional[Iterable[str]] = None,
    top_variance: Optional[int] = None,
    max_missing_fraction: float = 0.10,
    dtype: Any = np.float32,
    reference_probes: Optional[Iterable[str]] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> SeriesMatrix:
    """Parse a GEO series matrix (optionally gzip-compressed).

    Line endings may be LF, CRLF, CR or a mixture, and blank lines are ignored, so a file gives the same result whichever
    platform saved or converted it.

    Parameters
    ----------
    probes:
        Keep only these probe identifiers.
    top_variance:
        Keep only the K probes with the largest (NaN-aware) variance across samples among
        those whose missing fraction is at most ``max_missing_fraction``.
    reference_probes:
        With ``top_variance``: probe identifiers that are read as well, whatever their variance or missingness (a probe
        with no value at all is skipped), and returned in ``SeriesMatrix.reference`` unless the variance filter kept them
        anyway. They take no part in the variance selection, so ``matrix`` is identical with and without this list. It is
        typically the CpGs of a published clock, which the variance filter would otherwise thin out.
    progress:
        Called with the fraction of the file read, roughly every two thousand probes.
    """
    if probes is not None and top_variance is not None:
        raise ValueError("Use either `probes` or `top_variance`, not both.")
    if reference_probes is not None and top_variance is None:
        raise ValueError("`reference_probes` is only meaningful together with `top_variance`.")
    whitelist: Optional[Set[str]] = set(probes) if probes is not None else None
    forced: Set[str] = {str(x) for x in reference_probes} if reference_probes is not None else set()
    forced_items: List[Tuple[float, int, str, np.ndarray]] = []
    file_size = Path(path).stat().st_size if progress is not None and Path(path).exists() else 0

    series: Dict[str, List[str]] = {}
    sample_rows: Dict[str, List[List[str]]] = {}
    header: Optional[List[str]] = None
    kept_ids: List[str] = []
    kept_rows: List[np.ndarray] = []
    heap: List[Tuple[float, int, str, np.ndarray]] = []
    n_seen = 0
    in_table = False
    saw_end = False

    with _open_text(path) as fh:
        for raw in fh:
            if raw.isspace():  # a blank line; also what is left of a CR CR LF ending after the line is split
                continue
            if not in_table:
                if raw.startswith(TABLE_BEGIN):
                    in_table = True
                    continue
                if raw.startswith("!Series_"):
                    parts = _split_row(raw)
                    series.setdefault(parts[0], []).extend(parts[1:])
                elif raw.startswith("!Sample_"):
                    parts = _split_row(raw)
                    sample_rows.setdefault(parts[0], []).append(parts[1:])
                continue

            if raw.startswith(TABLE_END):
                saw_end = True
                break
            if header is None:
                header = _split_row(raw)
                if len(header) < 2:
                    raise GeoParseError("Data table header has no sample columns.")
                continue

            tab = raw.find("\t")
            if tab < 0:
                continue
            probe = _unquote(raw[:tab])
            n_seen += 1
            if progress is not None and n_seen % 2000 == 0:
                frac = _file_fraction(fh, file_size)
                if frac is not None:
                    progress(frac)
            if whitelist is not None and probe not in whitelist:
                continue
            values = _parse_values(raw[tab + 1:], len(header) - 1)
            if top_variance is not None:
                miss = float(np.isnan(values).mean())
                stored = None
                if probe in forced and miss < 1.0:
                    # Read for the reference formulas only. The probe still competes for a place in the model matrix
                    # exactly like every other probe, so the selection below does not depend on this list.
                    stored = values.astype(dtype)
                    forced_items.append((0.0, n_seen, probe, stored))
                if miss > max_missing_fraction:
                    continue
                var = float(np.nanvar(values)) if miss < 1.0 else float("nan")
                if not np.isfinite(var):
                    continue
                item = (var, n_seen, probe, stored if stored is not None else values.astype(dtype))
                if len(heap) < top_variance:
                    heapq.heappush(heap, item)
                elif var > heap[0][0]:
                    heapq.heapreplace(heap, item)
            else:
                kept_ids.append(probe)
                kept_rows.append(values.astype(dtype))

    if header is None:
        raise GeoParseError("No data table found (missing '!series_matrix_table_begin').")
    if not saw_end:
        raise GeoParseError("Series matrix is truncated: '!series_matrix_table_end' not found.")

    sample_ids = header[1:]
    reference: Optional[pd.DataFrame] = None
    n_reference_apart = 0
    if top_variance is not None:
        selected = sorted(heap, key=lambda t: t[1])  # file order, so the result is deterministic
        kept_ids = [h[2] for h in selected]
        kept_rows = [h[3] for h in selected]
        if forced:
            in_matrix = set(kept_ids)
            apart = sorted((f for f in forced_items if f[2] not in in_matrix), key=lambda t: t[1])
            n_reference_apart = len(apart)
            rmat = np.vstack([f[3] for f in apart]) if apart else np.empty((0, len(sample_ids)), dtype=dtype)
            reference = pd.DataFrame(rmat.T, index=sample_ids, columns=[f[2] for f in apart])

    mat = np.vstack(kept_rows) if kept_rows else np.empty((0, len(sample_ids)), dtype=dtype)
    matrix = pd.DataFrame(mat.T, index=sample_ids, columns=kept_ids)

    n = len(sample_ids)
    samples = pd.DataFrame(index=sample_ids)
    for key, name in (("!Sample_title", "title"), ("!Sample_source_name_ch1", "source_name")):
        if key in sample_rows:
            vals = sample_rows[key][0]
            if len(vals) == n:
                samples[name] = vals
    if "!Sample_characteristics_ch1" in sample_rows:
        chars = _characteristics_frame(sample_rows["!Sample_characteristics_ch1"], n)
        chars.index = sample_ids
        samples = pd.concat([samples, chars], axis=1)

    def first(key: str) -> Optional[str]:
        v = series.get(key)
        return v[0] if v else None

    info = {
        "series_accession": first("!Series_geo_accession"),
        "title": first("!Series_title"),
        "platform_ids": sorted(set(series.get("!Series_platform_id", []))),
        "n_samples": n,
        "n_probes_in_file": n_seen,
        "n_probes_kept": len(kept_ids),
        "n_reference_probes_requested": len(forced),
        "n_reference_probes_found": len(forced_items),
        "n_reference_probes_apart": n_reference_apart,
        "prefilter": (
            (f"top {top_variance} probes by variance (labels not used)"
             + (f"; {n_reference_apart} further reference probes kept apart from the model matrix" if forced else ""))
            if top_variance is not None
            else ("probe whitelist" if whitelist is not None else "none")
        ),
    }
    return SeriesMatrix(samples=samples, matrix=matrix, info=info, reference=reference)


# ----------------------------------------------------------------- metadata
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _age_unit_factor(key: str, value: str) -> float:
    text = f"{key} {value}".lower()
    if "month" in text or re.search(r"\bmo\b", text):
        return 1.0 / 12.0
    if "week" in text:
        return 1.0 / 52.18
    if re.search(r"\bday", text):
        return 1.0 / 365.25
    return 1.0


def _age_key_rank(key: str) -> Optional[int]:
    k = normalise_key(key)
    if re.fullmatch(r"age( ?\((y|yr|yrs|year|years)\))?", k):
        return 0
    if k.startswith("age"):
        return 1
    if "chronological age" in k or "donor age" in k or "age at" in k:
        return 2
    return None


def extract_age(samples: pd.DataFrame) -> Tuple[pd.Series, str]:
    """Return (age in years, name of the characteristic used)."""
    candidates = sorted(
        (c for c in samples.columns if _age_key_rank(c) is not None),
        key=lambda c: _age_key_rank(c),
    )
    for col in candidates:
        ages: List[float] = []
        for v in samples[col].astype("object"):
            m = _NUM.search(str(v)) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None
            ages.append(float(m.group()) * _age_unit_factor(col, str(v)) if m else float("nan"))
        s = pd.Series(ages, index=samples.index, name="chronological_age")
        if s.notna().mean() >= 0.5:
            return s, col
    raise GeoParseError(
        "No usable age characteristic found. Available characteristics: "
        + ", ".join(map(str, samples.columns))
    )


def extract_sex(samples: pd.DataFrame) -> Optional[pd.Series]:
    for col in samples.columns:
        if normalise_key(col) in {"sex", "gender"}:
            mapped = samples[col].astype("object").map(
                lambda v: {"f": "F", "female": "F", "m": "M", "male": "M"}.get(str(v).strip().lower(), np.nan)
            )
            return mapped.rename("sex")
    return None


def to_dataset_frames(sm: SeriesMatrix) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, str]:
    """Split a parsed series matrix into (X, y, meta, age_key). Rows without an age are dropped."""
    age, age_key = extract_age(sm.samples)
    keep = age.notna()
    X = sm.matrix.loc[keep].astype(np.float32 if sm.matrix.shape[1] > 5000 else np.float64)
    y = age.loc[keep]
    meta = sm.samples.loc[keep].copy()
    meta = meta.drop(columns=[age_key], errors="ignore")
    sex = extract_sex(sm.samples)
    if sex is not None:
        meta["sex"] = sex.loc[keep]
    return X, y, meta, age_key
