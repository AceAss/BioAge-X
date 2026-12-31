"""NCHS public-use Linked Mortality Files for the NHANES cycles that BioAge-X reads.

NCHS links NHANES participants to the National Death Index and publishes one fixed-width file per survey cycle with vital status
and follow-up time, followed up to 31 December 2019. To protect participants, some follow-up times and causes of death in the
public files were replaced with synthetic values; vital status was not changed. BioAge-X reads the files to ask whether a model's
age gap is associated with death, and does not alter them.

Layout (1-based columns), as in NCHS's read-in programs: SEQN 1-6, ELIGSTAT 15, MORTSTAT 16, UCOD_LEADING 17-19, DIABETES 20,
HYPERTEN 21, PERMTH_INT 43-45, PERMTH_EXM 46-48. Follow-up is in person-months. PERMTH_EXM counts from the examination, which is
when the blood was drawn, so the examination is the time origin here.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from bioage.data.fetch import FetchError, FileRecord, Progress, fetch_to_raw
from bioage.data.schema import KIND_REAL, Dataset

DEFAULT_BASE_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality"
INFO_URL = "https://www.cdc.gov/nchs/data-linkage/mortality-public.htm"
FOLLOW_UP_END = "2019-12-31"
CYCLE_FILES: Dict[str, str] = {
    "2015-2016": "NHANES_2015_2016_MORT_2019_PUBLIC.dat",
    "2017-2018": "NHANES_2017_2018_MORT_2019_PUBLIC.dat",
}
# name -> (first column, last column), 1-based and inclusive
FIELDS: Dict[str, Tuple[int, int]] = {
    "seqn": (1, 6), "eligstat": (15, 15), "mortstat": (16, 16), "ucod_leading": (17, 19), "diabetes": (20, 20),
    "hyperten": (21, 21), "permth_int": (43, 45), "permth_exm": (46, 48),
}
CAUSES: Dict[int, str] = {
    1: "Diseases of heart", 2: "Malignant neoplasms", 3: "Chronic lower respiratory diseases", 4: "Accidents (unintentional injuries)",
    5: "Cerebrovascular diseases", 6: "Alzheimer's disease", 7: "Diabetes mellitus", 8: "Influenza and pneumonia",
    9: "Nephritis, nephrotic syndrome and nephrosis", 10: "All other causes",
}
PERTURBATION_NOTE = ("NCHS replaced some follow-up times and causes of death in the public-use files with synthetic values to protect "
                     "participants; vital status was not changed.")
_MAX_BAD_FRACTION = 0.01


def base_url() -> str:
    return os.environ.get("BIOAGE_MORTALITY_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def file_url(cycle: str) -> str:
    return f"{base_url()}/{CYCLE_FILES[cycle]}"


def raw_rel_path(cycle: str) -> str:
    return f"mortality/{CYCLE_FILES[cycle]}"


# ---------------------------------------------------------------- parsing
def _number(text: str, allowed: Optional[Iterable[int]] = None) -> float:
    """Blank and "." mean missing; anything else must be a whole number (from ``allowed`` when given)."""
    if text in ("", "."):
        return np.nan
    if not (text.isascii() and text.isdigit()):
        raise ValueError(text)
    value = int(text)
    if allowed is not None and value not in allowed:
        raise ValueError(text)
    return float(value)


def _record(line: str) -> Dict[str, float]:
    raw = {name: line[first - 1:last].strip() for name, (first, last) in FIELDS.items()}
    seqn = _number(raw["seqn"])
    eligibility = _number(raw["eligstat"], (1, 2, 3))
    if np.isnan(seqn) or np.isnan(eligibility):
        raise ValueError(line)
    return {"seqn": int(seqn), "eligstat": eligibility, "mortstat": _number(raw["mortstat"], (0, 1)),
            "ucod_leading": _number(raw["ucod_leading"]), "diabetes": _number(raw["diabetes"], (0, 1)),
            "hyperten": _number(raw["hyperten"], (0, 1)), "permth_int": _number(raw["permth_int"]),
            "permth_exm": _number(raw["permth_exm"])}


def parse_lmf(path: Path | str) -> pd.DataFrame:
    """Read one Linked Mortality File. Raises ``ValueError`` when the file is something else (an error page, for example)."""
    name = Path(path).name
    lines = [ln for ln in Path(path).read_bytes().decode("latin-1").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"{name} is empty.")
    rows: List[Dict[str, float]] = []
    bad: List[int] = []
    for number, line in enumerate(lines, 1):
        try:
            rows.append(_record(line))
        except ValueError:
            bad.append(number)
    if not rows or len(bad) > _MAX_BAD_FRACTION * len(lines):
        raise ValueError(f"{name} does not look like an NCHS public-use Linked Mortality File: {len(bad)} of {len(lines)} lines "
                         f"could not be read (first at line {bad[0]}).")
    table = pd.DataFrame(rows)
    if table["seqn"].duplicated().any():
        raise ValueError(f"{name} lists a respondent twice.")
    return table


def validate_lmf(path: Path) -> None:
    try:
        parse_lmf(path)
    except ValueError as exc:
        raise FetchError(str(exc)) from exc


def fetch_files(cycles: Iterable[str], raw_root: Path, *, refresh: bool = False,
                progress: Optional[Progress] = None) -> Dict[str, FileRecord]:
    """Download (or reuse) the file of each cycle. A file already placed in ``<raw_root>/mortality/`` by hand is used as it is."""
    cycles = list(cycles)
    records: Dict[str, FileRecord] = {}
    for i, cycle in enumerate(cycles):
        if progress:
            progress(f"Mortality follow-up for NHANES {cycle}", i / max(1, len(cycles)))
        records[cycle] = fetch_to_raw(file_url(cycle), raw_rel_path(cycle), raw_root, validator=validate_lmf, refresh=refresh)
    return records


# ---------------------------------------------------------------- linkage
def link(meta: pd.DataFrame, tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """Follow-up for every participant in ``meta`` (columns ``cycle`` and ``seqn``), missing where NCHS gives none.

    A participant has follow-up when linkage-eligible (ELIGSTAT 1) with a known vital status and a follow-up time from the
    examination. Deaths carry the leading-cause code.
    """
    outcomes = pd.DataFrame(np.nan, index=meta.index, columns=["time_months", "event", "cause"])
    counts: Dict[str, Dict[str, int]] = {}
    for cycle in sorted(meta["cycle"].astype(str).unique()):
        rows = meta.index[meta["cycle"].astype(str) == cycle]
        found = tables[cycle].set_index("seqn").reindex(meta.loc[rows, "seqn"].astype("int64").to_numpy())
        in_file = found["eligstat"].notna().to_numpy()
        eligible = (found["eligstat"] == 1).to_numpy()
        usable = eligible & found["mortstat"].notna().to_numpy() & found["permth_exm"].notna().to_numpy()
        died = usable & (found["mortstat"] == 1).to_numpy()
        outcomes.loc[rows[usable], "time_months"] = found["permth_exm"].to_numpy()[usable]
        outcomes.loc[rows[usable], "event"] = found["mortstat"].to_numpy()[usable]
        outcomes.loc[rows[died], "cause"] = found["ucod_leading"].to_numpy()[died]
        counts[cycle] = {"participants": int(len(rows)), "in_mortality_file": int(in_file.sum()),
                         "eligible_for_linkage": int(eligible.sum()), "with_follow_up_from_exam": int(usable.sum()),
                         "deaths": int(died.sum())}
    return outcomes, counts


def _is_nhanes(kind: str, accession: Optional[str], meta_columns) -> bool:
    columns = set() if meta_columns is None else set(meta_columns)
    return kind == KIND_REAL and "NHANES" in (accession or "") and {"cycle", "seqn"} <= columns


def is_nhanes(ds: Dataset) -> bool:
    return _is_nhanes(ds.provenance.kind, ds.provenance.accession, ds.meta.columns)


def listed_as_linkable(entry: Dict[str, Any]) -> bool:
    """A quick version of ``linkable`` for an entry of the dataset listing, without loading the data."""
    return _is_nhanes(entry.get("kind"), (entry.get("provenance") or {}).get("accession"), entry.get("meta_columns"))


def linkable(ds: Dataset) -> Optional[str]:
    """None when mortality follow-up can be linked to ``ds``, else the reason it cannot."""
    if not is_nhanes(ds):
        return "Mortality linkage is available for the NHANES datasets that BioAge-X downloads; other data need their own follow-up."
    unsupported = sorted(set(ds.meta["cycle"].astype(str)) - set(CYCLE_FILES))
    if unsupported:
        return f"No mortality file is catalogued for the cycle(s) {unsupported}."
    return None


def attach_mortality(ds: Dataset, raw_root: Path, *, refresh: bool = False, progress: Optional[Progress] = None) -> Dataset:
    """A copy of an NHANES dataset with its follow-up linked; features, ages and fingerprint are unchanged."""
    reason = linkable(ds)
    if reason:
        raise ValueError(reason)
    cycles = sorted(set(ds.meta["cycle"].astype(str)))
    records = fetch_files(cycles, raw_root, refresh=refresh, progress=progress)
    tables = {c: parse_lmf(records[c].path) for c in cycles}
    outcomes, counts = link(ds.meta, tables)
    if not outcomes["event"].notna().any():
        raise ValueError("None of the participants could be matched to the mortality file(s); the files may belong to another survey.")
    info: Dict[str, Any] = {
        "type": "linked_mortality",
        "description": f"All-cause mortality from the NCHS public-use Linked Mortality Files, followed to {FOLLOW_UP_END}",
        "time_origin": "examination (when the blood was drawn)",
        "follow_up_end": FOLLOW_UP_END,
        "url": INFO_URL,
        "counts": counts,
        "files": [r.to_dict() for r in records.values()],
        "notes": [PERTURBATION_NOTE],
    }
    return replace(ds, outcomes=outcomes, outcome_info=info)
