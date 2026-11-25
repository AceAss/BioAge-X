"""NHANES (CDC/NCHS) loader for the nine PhenoAge blood biomarkers.

Files used (continuous NHANES, one set per two-year cycle, suffix ``_I`` = 2015-2016,
``_J`` = 2017-2018):

    DEMO    RIDAGEYR (age, years; top-coded at 80), RIAGENDR, RIDSTATR, WTMEC2YR, RIDRETH1
    BIOPRO  LBDSALSI albumin g/L          (conventional: LBXSAL g/dL   x 10)
            LBDSCRSI creatinine umol/L    (conventional: LBXSCR mg/dL  x 88.4)
            LBDSGLSI glucose mmol/L       (conventional: LBXSGL mg/dL  x 0.0555)
            LBXSAPSI alkaline phosphatase IU/L
    CBC     LBXWBCSI WBC 1000 cells/uL, LBXLYPCT lymphocyte %, LBXMCVSI MCV fL, LBXRDW RDW %
    HSCRP   LBXHSCRP high-sensitivity C-reactive protein, mg/L  (-> mg/dL: x 0.1)

Variable names, labels and units were checked against the CDC documentation pages
for the 2017-2018 files (DEMO_J, BIOPRO_J, CBC_J, HSCRP_J). The 2015-2016 files use the
same names; confirm against the CDC codebook before relying on a new cycle.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from bioage.data.fetch import FileRecord, Progress, fetch_to_raw, validate_xpt
from bioage.data.schema import KIND_REAL, Dataset, Provenance

DEFAULT_BASE_URL = "https://wwwn.cdc.gov"
COMPONENTS = ("DEMO", "BIOPRO", "CBC", "HSCRP")


@dataclass(frozen=True)
class NhanesCycle:
    label: str
    suffix: str
    folder: int  # data live under .../Public/<folder>/DataFiles/


CYCLES: Dict[str, NhanesCycle] = {
    "2015-2016": NhanesCycle("2015-2016", "I", 2015),
    "2017-2018": NhanesCycle("2017-2018", "J", 2017),
}

# canonical feature name -> (unit, ordered candidate sources (component, variable, multiplier))
BIOMARKERS: Dict[str, Tuple[str, List[Tuple[str, str, float]]]] = {
    "albumin_g_L": ("g/L", [("BIOPRO", "LBDSALSI", 1.0), ("BIOPRO", "LBXSAL", 10.0)]),
    "creatinine_umol_L": ("umol/L", [("BIOPRO", "LBDSCRSI", 1.0), ("BIOPRO", "LBXSCR", 88.4)]),
    "glucose_mmol_L": ("mmol/L", [("BIOPRO", "LBDSGLSI", 1.0), ("BIOPRO", "LBXSGL", 0.0555)]),
    "crp_mg_dL": ("mg/dL", [("HSCRP", "LBXHSCRP", 0.1)]),
    "lymphocyte_pct": ("%", [("CBC", "LBXLYPCT", 1.0)]),
    "mcv_fL": ("fL", [("CBC", "LBXMCVSI", 1.0)]),
    "rdw_pct": ("%", [("CBC", "LBXRDW", 1.0)]),
    "alp_U_L": ("U/L", [("BIOPRO", "LBXSAPSI", 1.0)]),
    "wbc_10e3_uL": ("10^3 cells/uL", [("CBC", "LBXWBCSI", 1.0)]),
}
FEATURES: List[str] = list(BIOMARKERS)

CITATION = (
    "Centers for Disease Control and Prevention (CDC), National Center for Health Statistics (NCHS). "
    "National Health and Nutrition Examination Survey Data. Hyattsville, MD: U.S. Department of Health "
    "and Human Services, CDC."
)


def base_url() -> str:
    return os.environ.get("BIOAGE_NHANES_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def xpt_filename(component: str, cycle: NhanesCycle) -> str:
    return f"{component}_{cycle.suffix}.xpt"


def xpt_url(component: str, cycle: NhanesCycle) -> str:
    return f"{base_url()}/Nchs/Data/Nhanes/Public/{cycle.folder}/DataFiles/{xpt_filename(component, cycle)}"


def raw_rel_path(component: str, cycle: NhanesCycle) -> str:
    return f"nhanes/{cycle.label}/{xpt_filename(component, cycle)}"


def read_xpt(path: Path | str) -> pd.DataFrame:
    df = pd.read_sas(str(path), format="xport", encoding="utf-8")
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SEQN" not in df.columns:
        raise ValueError(f"{Path(path).name} has no SEQN (respondent sequence number) column.")
    # pandas decodes the IBM-float zero of a SAS transport file as 5.397605e-79 rather than 0.
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df.loc[df[col].abs() < 1e-60, col] = 0.0
    df["SEQN"] = df["SEQN"].astype("int64")
    return df


def fetch_cycle_files(
    cycle: NhanesCycle,
    raw_root: Path,
    *,
    refresh: bool = False,
    progress: Optional[Progress] = None,
) -> List[FileRecord]:
    records = []
    for i, comp in enumerate(COMPONENTS):
        if progress:
            progress(f"NHANES {cycle.label}: {comp}", i / len(COMPONENTS))
        records.append(
            fetch_to_raw(xpt_url(comp, cycle), raw_rel_path(comp, cycle), raw_root,
                         validator=validate_xpt, refresh=refresh, progress=None)
        )
    return records


def harmonise_cycle(
    frames: Dict[str, pd.DataFrame],
    cycle: NhanesCycle,
    *,
    age_min: float = 20.0,
    age_max: float = 79.0,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Merge the four component tables of one cycle into PhenoAge input units.

    Returns the analysis table (one row per retained participant, canonical feature columns plus
    age and covariates) and a dictionary with attrition counts and the variables actually used.
    """
    missing_files = [c for c in COMPONENTS if c not in frames]
    if missing_files:
        raise ValueError(f"Missing NHANES components for {cycle.label}: {missing_files}")
    demo = frames["DEMO"]
    for needed in ("RIDAGEYR", "RIAGENDR"):
        if needed not in demo.columns:
            raise ValueError(f"DEMO file lacks {needed}.")

    merged = demo.copy()
    for comp in ("BIOPRO", "CBC", "HSCRP"):
        part = frames[comp].drop_duplicates("SEQN")
        dup = [c for c in part.columns if c != "SEQN" and c in merged.columns]
        merged = merged.merge(part.drop(columns=dup), on="SEQN", how="left")

    counts: Dict[str, object] = {"participants_in_demo_file": int(len(merged))}

    if "RIDSTATR" in merged.columns:
        merged = merged[merged["RIDSTATR"] == 2]
    counts["after_examined_status"] = int(len(merged))

    age = pd.to_numeric(merged["RIDAGEYR"], errors="coerce")
    merged = merged[(age >= age_min) & (age <= age_max)]
    counts["after_age_filter"] = int(len(merged))

    table = pd.DataFrame(index=merged.index)
    used: Dict[str, str] = {}
    for canonical, (unit, sources) in BIOMARKERS.items():
        values = None
        for comp, var, mult in sources:
            if var in merged.columns:
                values = pd.to_numeric(merged[var], errors="coerce") * mult
                used[canonical] = f"{comp}.{var}" + ("" if mult == 1.0 else f" x {mult:g}") + f" -> {unit}"
                break
        if values is None:
            raise ValueError(
                f"None of {[s[1] for s in sources]} found for '{canonical}' in cycle {cycle.label}."
            )
        table[canonical] = values
    table.loc[table["crp_mg_dL"] <= 0, "crp_mg_dL"] = np.nan  # ln(CRP) is undefined at or below zero

    table["chronological_age"] = pd.to_numeric(merged["RIDAGEYR"], errors="coerce")
    table["sex"] = merged["RIAGENDR"].map({1: "M", 2: "F", 1.0: "M", 2.0: "F"})
    table["exam_weight"] = pd.to_numeric(merged.get("WTMEC2YR"), errors="coerce") if "WTMEC2YR" in merged else np.nan
    table["race_ethnicity_code"] = pd.to_numeric(merged.get("RIDRETH1"), errors="coerce") if "RIDRETH1" in merged else np.nan
    table["cycle"] = cycle.label
    table["seqn"] = merged["SEQN"].astype("int64")

    complete = table[FEATURES].notna().all(axis=1) & table["chronological_age"].notna()
    counts["with_all_nine_biomarkers"] = int(complete.sum())
    counts["dropped_missing_biomarker"] = int((~complete).sum())
    table = table[complete].copy()
    table.index = [f"{cycle.label}:{s}" for s in table["seqn"]]
    counts["variables_used"] = used
    return table, counts


def build_dataset(
    cycles: Sequence[str],
    raw_root: Path,
    *,
    age_min: float = 20.0,
    age_max: float = 79.0,
    records: Optional[Sequence[FileRecord]] = None,
) -> Dataset:
    """Read already-downloaded cycle files and assemble a Dataset."""
    if not cycles:
        raise ValueError("Select at least one NHANES cycle.")
    tables: List[pd.DataFrame] = []
    attrition: Dict[str, Dict[str, object]] = {}
    for label in cycles:
        if label not in CYCLES:
            raise ValueError(f"Unsupported NHANES cycle {label!r}. Supported: {sorted(CYCLES)}")
        cyc = CYCLES[label]
        frames = {}
        for comp in COMPONENTS:
            p = Path(raw_root) / raw_rel_path(comp, cyc)
            if not p.exists():
                raise FileNotFoundError(f"{p} not found; download the cycle first.")
            frames[comp] = read_xpt(p)
        table, counts = harmonise_cycle(frames, cyc, age_min=age_min, age_max=age_max)
        tables.append(table)
        attrition[label] = counts
    full = pd.concat(tables)

    years = sorted(int(l[:4]) for l in cycles) + sorted(int(l[-4:]) for l in cycles)
    ds_id = f"nhanes_{min(years)}_{max(years)}"
    processing = []
    for label, c in attrition.items():
        processing.append(
            f"{label}: {c['participants_in_demo_file']} in DEMO -> {c['after_examined_status']} examined "
            f"-> {c['after_age_filter']} aged {age_min:g}-{age_max:g} -> {c['with_all_nine_biomarkers']} with all nine biomarkers"
        )
    notes = [
        "NHANES is a complex multistage probability survey. All analyses in BioAge-X are unweighted; the exam "
        "weight is kept in the sample metadata (exam_weight) but is not used by any model or metric.",
        "Age (RIDAGEYR) is top-coded at 80 in public-use files, so participants aged 80 or over are excluded.",
        "Glucose comes from the standard biochemistry profile and is not restricted to fasting participants.",
        "hs-CRP is converted from mg/L to mg/dL (x 0.1) because the PhenoAge coefficients are defined on ln(CRP in mg/dL).",
    ]
    prov = Provenance(
        kind=KIND_REAL,
        source="CDC/NCHS National Health and Nutrition Examination Survey",
        accession="NHANES " + ", ".join(cycles),
        url="https://wwwn.cdc.gov/nchs/nhanes/",
        retrieved_at=max((r.retrieved_at for r in records), default=None) if records else None,
        license="NCHS public-use data files; see the NCHS data use restrictions.",
        citation=CITATION,
        files=[r.to_dict() for r in (records or [])],
        processing=processing,
        notes=notes,
    )
    meta = full[["sex", "exam_weight", "race_ethnicity_code", "cycle", "seqn"]].copy()
    return Dataset(
        id=ds_id,
        name=f"NHANES {', '.join(cycles)} - blood biochemistry",
        X=full[FEATURES],
        y=full["chronological_age"],
        meta=meta,
        modality="clinical",
        provenance=prov,
        feature_groups={"clinical": list(FEATURES)},
        feature_units={k: v[0] for k, v in BIOMARKERS.items()},
        description=(
            "Nine blood biomarkers used by Levine's PhenoAge, from US adults examined in NHANES. "
            "Target: age in years at examination."
        ),
        extras={"variable_map": attrition[cycles[0]]["variables_used"], "attrition": attrition,
                "age_range": [age_min, age_max]},
    )


def fetch_and_build(
    cycles: Sequence[str],
    raw_root: Path,
    *,
    refresh: bool = False,
    progress: Optional[Progress] = None,
    age_min: float = 20.0,
    age_max: float = 79.0,
) -> Dataset:
    records: List[FileRecord] = []
    for label in cycles:
        if label not in CYCLES:
            raise ValueError(f"Unsupported NHANES cycle {label!r}. Supported: {sorted(CYCLES)}")
        records.extend(fetch_cycle_files(CYCLES[label], raw_root, refresh=refresh, progress=progress))
    if progress:
        progress("Assembling dataset", 0.95)
    return build_dataset(cycles, raw_root, age_min=age_min, age_max=age_max, records=records)
