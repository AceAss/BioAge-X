"""Reading the CSV files people actually have, and writing CSV files that are safe to open in a spreadsheet.

Spreadsheet programs export UTF-8 (with or without a byte-order mark), UTF-16 or a Windows code page; they separate columns
with commas, semicolons or tabs; and in many countries they write three and a half as ``3,5``. All of that is handled here,
once, and every guess that changes how values are read is reported back as a note.
"""

from __future__ import annotations

import codecs
import csv
import io
import re
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_DELIMITERS = (",", ";", "\t")
_PLAIN_NUMBER = re.compile(r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?$")
# Whole cells only, so that dates (12.03.2024) and version-like strings are not mistaken for numbers.
_COMMA_NUMBER = r"[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+),\d+(?:[eE][+-]?\d+)?"  # 3,5 and 1.234,5
_POINT_NUMBER = r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?"
_GROUPED = r"[+-]?[1-9]\d{0,2}(?:{sep}\d{3})+"  # 7,400 or 7.400: a thousands separator, or a decimal mark
_COMMA_CELL = re.compile(rf"^\s*{_COMMA_NUMBER}\s*$")
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def decode(raw: bytes) -> Tuple[str, Optional[str]]:
    """Text of a CSV file, and a note when the encoding was not UTF-8."""
    if raw.startswith(b"PK\x03\x04") or raw.startswith(b"\xd0\xcf\x11\xe0"):
        raise ValueError("This is an Excel workbook, not a CSV file. In Excel use File, Save As, 'CSV UTF-8', and upload that file.")
    try:
        if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            return raw.decode("utf-32"), "The file was read as UTF-32."
        if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return raw.decode("utf-16"), "The file was read as UTF-16."
    except UnicodeDecodeError:
        raise ValueError("The file starts like a UTF-16 or UTF-32 text file but cannot be decoded; save it again as CSV UTF-8.") from None
    if b"\x00" in raw[:65536]:
        raise ValueError("This looks like a binary file, not a CSV file.")
    try:
        return raw.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp1252"), "The file is not UTF-8; it was read as Windows-1252 (Western European). Check names with accents."
    except UnicodeDecodeError:  # five byte values are undefined in cp1252; latin-1 maps every byte
        return raw.decode("latin-1"), "The file is not UTF-8; it was read as Latin-1. Check names with accents."


def _header(line: str, delimiter: str) -> List[str]:
    return next(csv.reader(io.StringIO(line), delimiter=delimiter), [])


def _delimiter(text: str) -> str:
    """The separator that splits the header line into the most columns (a header rarely contains decimal commas)."""
    first = text.split("\n", 1)[0]
    return max(_DELIMITERS, key=lambda d: (len(_header(first, d)), -_DELIMITERS.index(d)))


def _cells(pattern: str, body: str) -> List[str]:
    """Cells of a semicolon- or tab-separated body that match ``pattern`` from end to end."""
    return re.findall(rf'(?:^|[;\t]) *"?({pattern})"? *(?=[;\t\r\n]|$)', body, re.MULTILINE)


def _decimal_mark(delimiter: str, body: str) -> Tuple[str, Optional[str]]:
    """Whether numbers use a decimal comma, judged on the start of the file, and a note saying how that was decided."""
    if delimiter not in (";", "\t"):
        return ".", None
    sample = body[:1_000_000]
    commas = _cells(_COMMA_NUMBER, sample)
    if not commas:
        return ".", None
    # A tab-separated file can come from anywhere. If every comma sits where a thousands separator would, do not guess.
    grouped = re.compile(_GROUPED.replace("{sep}", ","))
    if delimiter == "\t" and all(grouped.fullmatch(c) for c in commas):
        return ".", (f"Values such as {commas[0]!r} could be thousands (with a separator) or decimals (with a comma), so they "
                     "were left as text. Remove thousands separators, or write decimals with a point.")
    if len(commas) < len(_cells(_POINT_NUMBER, sample)):
        return ".", None
    return ",", "Numbers were read with a decimal comma (3,5 is three and a half)."


def read_table(raw: bytes, *, nrows: Optional[int] = None, text_columns: Iterable[str] = ()) -> Tuple[pd.DataFrame, List[str]]:
    """Read CSV bytes into a table with stripped column names, and notes about how it was read.

    ``text_columns`` (matched case-insensitively) are kept as text, so that sample ids keep their leading zeros.
    """
    if not raw.strip():
        raise ValueError("The file is empty.")
    text, encoding_note = decode(raw)
    notes = [encoding_note] if encoding_note else []
    delimiter = None
    first = text.split("\n", 1)[0].strip()
    if len(first) == 5 and first.lower().startswith("sep="):  # Excel's own hint line
        delimiter, text = first[4], text.split("\n", 1)[1] if "\n" in text else ""
    delimiter = delimiter or _delimiter(text)
    header = [h.strip() for h in _header(text.split("\n", 1)[0], delimiter)]
    seen = {h for i, h in enumerate(header) if h in header[:i]}
    if seen:  # pandas would silently rename repeated headers (a, a.1), so look at the raw header row
        raise ValueError(f"Duplicate column names: {sorted(seen)[:5]}. Column names must be unique.")
    decimal, decimal_note = _decimal_mark(delimiter, text.split("\n", 1)[1] if "\n" in text else "")
    if decimal_note:
        notes.append(decimal_note)
    wanted = {c.strip().lower() for c in text_columns if c}
    raw_header = _header(text.split("\n", 1)[0], delimiter)
    dtype = {name: str for name in raw_header if name.strip().lower() in wanted}
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, decimal=decimal, dtype=dtype, low_memory=False, nrows=nrows)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"The file could not be read as a table: {exc}") from None
    df.columns = [str(c).strip() for c in df.columns]
    if decimal == ",":
        notes.extend(_finish_decimal_commas(df, wanted))
    return df, notes


def _finish_decimal_commas(df: pd.DataFrame, text_columns: Iterable[str]) -> List[str]:
    """Columns pandas left as text in a decimal-comma file: one odd cell (``<0,1``, a point) is enough for that.

    Their comma numbers are rewritten with a point, so that they can be read as numbers; other cells are left alone.
    """
    grouped, doubtful = re.compile(rf"\s*{_GROUPED.replace('{sep}', chr(92) + '.')}\s*"), []
    for c in df.columns:
        if c.lower() in text_columns or pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        hit = df[c].str.match(_COMMA_CELL, na=False)
        if hit.any():
            plain = df[c].str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            df[c] = df[c].where(~hit, plain)
        as_point = df[c].str.fullmatch(grouped, na=False) & ~hit
        if as_point.any():
            doubtful.append(f"{df[c][as_point].iloc[0].strip()!r} in {c}")
    if not doubtful:
        return []
    return [f"Values such as {doubtful[0]} were read with the point as a decimal mark. If it separates thousands, remove it."]


def safe_cell(value: Any) -> Any:
    """A text value that a spreadsheet would run as a formula (=, +, -, @) gets a leading apostrophe; numbers do not."""
    if isinstance(value, str) and value.startswith(_FORMULA_START) and not _PLAIN_NUMBER.match(value):
        return "'" + value
    return value


def safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``df`` whose text (values, index and column names) is safe to write to CSV."""
    out = df.copy()
    out.columns = [safe_cell(c) for c in out.columns]
    out.index = pd.Index([safe_cell(v) for v in out.index], name=out.index.name)
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]) and not pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].map(safe_cell)
    return out


def find_column(columns: Sequence[str], wanted: Sequence[str]) -> Optional[str]:
    """The first column whose name matches one of ``wanted``, ignoring case."""
    lower = {c.lower(): c for c in columns}
    return next((lower[w.lower()] for w in wanted if w.lower() in lower), None)


ID_COLUMNS = ("id", "sample_id", "seqn", "subject_id", "participant_id")
AGE_COLUMNS = ("age", "chronological_age")


def prediction_columns(df: pd.DataFrame, id_column: Optional[str] = None,
                       age_column: Optional[str] = None) -> Tuple[Optional[str], Optional[np.ndarray], List[str]]:
    """The id column and the ages in a table of people to predict for.

    A column the caller names must exist; otherwise the usual names are looked for. There is one age per row, NaN where
    the file has none that can be used, so that one blank cell does not remove acceleration for everyone else.
    """
    def pick(named: Optional[str], usual: Sequence[str], what: str) -> Optional[str]:
        if not named:
            return find_column(df.columns, usual)
        found = find_column(df.columns, [named.strip()])
        if found is None:
            raise ValueError(f"No {what} column named {named!r}. Columns found: {list(df.columns[:8])}{' ...' if df.shape[1] > 8 else ''}.")
        return found

    notes: List[str] = []
    id_col = pick(id_column, ID_COLUMNS, "id")
    age_col = pick(age_column, AGE_COLUMNS, "age")
    if age_col is None:
        return id_col, None, notes
    ages = pd.to_numeric(df[age_col], errors="coerce").to_numpy(dtype=float)
    outside = ~np.isnan(ages) & ((ages < 0) | (ages > 120))
    if outside.any():
        notes.append(f"{int(outside.sum())} age(s) outside 0 to 120 years were ignored; ages must be in years.")
        ages = np.where(outside, np.nan, ages)
    if np.isnan(ages).all():
        notes.append(f"The column {age_col!r} holds no usable ages, so age acceleration is not reported.")
        return id_col, None, notes
    missing = int(np.isnan(ages).sum() - outside.sum())
    if missing:
        notes.append(f"{missing} row(s) have no usable age in {age_col!r}; they get a prediction but no age acceleration.")
    return id_col, ages, notes
