"""Reference ageing clocks, implemented only where they can be implemented faithfully.

PhenoAge (clinical)
    Levine et al. 2018, Aging 10(4):573-591. Nine blood biomarkers plus chronological age.
    The nine weights printed in Table 1 of the paper were cross-checked against two independent
    implementations of the published equations.

DNA-methylation clocks (Horvath 2013, Hannum 2013)
    These are defined by 353 and 71 published CpG weights. BioAge-X does NOT embed them. An earlier
    version of this module shipped short hand-typed "subsets" with invented weights, which cannot be
    reproduced from the papers and produced meaningless "benchmark" numbers. The clocks here read the
    authors' official coefficient table from ``data/reference/`` and refuse to run when it is missing,
    has the wrong number of probes, or does not cover the dataset, instead of silently rescaling.

Not implemented: GrimAge and DunedinPACE (they need large coefficient sets and DNAm protein
surrogates that are distributed by their authors). They are listed with that status, not faked.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from bioage import paths
from bioage.data.nhanes import FEATURES
from bioage.evaluation.stats import basic_metrics, residual_acceleration

PHENOAGE_INPUTS: Tuple[str, ...] = tuple(FEATURES)

# ---------------------------------------------------------------------------- PhenoAge
@dataclass(frozen=True)
class PhenoAgeCoefficients:
    """Linear predictor and mortality-to-age transform of PhenoAge.

    ``weights`` act on the raw biomarker (in the units named by the column) except ``crp_mg_dL``, which
    is applied to ln(CRP in mg/dL); ``age`` acts on chronological age in years.
    """

    name: str
    intercept: float
    weights: Mapping[str, float]
    gamma: float = 0.0076927          # Gompertz parameter of the 10-year mortality model
    horizon_months: int = 120
    age_offset: float = 141.50225
    age_scale_a: float = 0.00553
    age_scale_b: float = 0.090165


_W = {
    "albumin_g_L": -0.0336, "creatinine_umol_L": 0.0095, "glucose_mmol_L": 0.1953, "crp_mg_dL": 0.0954,
    "lymphocyte_pct": -0.0120, "mcv_fL": 0.0268, "rdw_pct": 0.3306, "alp_U_L": 0.00188,
    "wbc_10e3_uL": 0.0554, "age": 0.0804,
}
# Reference implementation constants (ALP weight 0.00188, intercept -19.907).
PHENOAGE_REFERENCE = PhenoAgeCoefficients("levine2018-reference", intercept=-19.907, weights=_W)
# Weights exactly as rounded in Table 1 of the paper (ALP 0.0019). Differs by well under a year.
PHENOAGE_TABLE1 = PhenoAgeCoefficients("levine2018-table1-rounded", intercept=-19.907, weights={**_W, "alp_U_L": 0.0019})

# (unit conversion factor to the canonical unit, typical plausible median range in canonical units)
_PLAUSIBLE_MEDIAN = {
    "albumin_g_L": (30.0, 55.0), "creatinine_umol_L": (40.0, 150.0), "glucose_mmol_L": (3.0, 12.0),
    "crp_mg_dL": (0.01, 2.0), "lymphocyte_pct": (10.0, 50.0), "mcv_fL": (70.0, 110.0),
    "rdw_pct": (10.0, 18.0), "alp_U_L": (30.0, 200.0), "wbc_10e3_uL": (3.0, 14.0),
}
# Single values far outside anything expected in a living adult, in the same units. Much wider than the ranges above, so
# that real illness is not flagged; a unit mix-up is usually a factor of ten or more and falls outside them.
HARD_LIMITS = {
    "albumin_g_L": (8.0, 70.0), "creatinine_umol_L": (10.0, 3000.0), "glucose_mmol_L": (1.0, 60.0),
    "crp_mg_dL": (0.0, 70.0), "lymphocyte_pct": (1.0, 99.0), "mcv_fL": (50.0, 160.0),
    "rdw_pct": (8.0, 40.0), "alp_U_L": (5.0, 5000.0), "wbc_10e3_uL": (0.1, 500.0),
}
# conventional -> canonical unit
UNIT_CONVERSIONS: Dict[str, Dict[str, float]] = {
    "albumin_g_L": {"g/dL": 10.0, "g/L": 1.0},
    "creatinine_umol_L": {"mg/dL": 88.4, "umol/L": 1.0},
    "glucose_mmol_L": {"mg/dL": 0.0555, "mmol/L": 1.0},
    "crp_mg_dL": {"mg/L": 0.1, "mg/dL": 1.0},
}


def convert_units(df: pd.DataFrame, units: Mapping[str, str]) -> pd.DataFrame:
    """Convert columns from the stated unit into the canonical PhenoAge unit, e.g. ``{"crp_mg_dL": "mg/L"}``."""
    out = df.copy()
    for col, unit in units.items():
        table = UNIT_CONVERSIONS.get(col)
        if table is None or unit not in table:
            raise ValueError(f"No conversion from {unit!r} for {col!r}; known: {table}")
        out[col] = out[col] * table[unit]
    return out


def check_units(df: pd.DataFrame) -> List[str]:
    """Warnings when a column's median falls outside the plausible adult range for its canonical unit.

    A wrong unit (g/dL instead of g/L, mg/L instead of mg/dL ...) is the commonest way to get a nonsense
    PhenoAge, and the formula itself cannot detect it.
    """
    warnings: List[str] = []
    for col, (lo, hi) in _PLAUSIBLE_MEDIAN.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        med = float(values.median())
        if not math.isfinite(med):
            continue
        if not (lo <= med <= hi):
            hint = ""
            if col in UNIT_CONVERSIONS:
                hint = f" Check the unit (expected {'/'.join(k for k, v in UNIT_CONVERSIONS[col].items() if v == 1.0)})."
            what = "value" if values.notna().sum() == 1 else "median"
            warnings.append(f"{col}: {what} {med:.3g} is outside the plausible range {lo:g}-{hi:g}.{hint}")
    return warnings


def phenoage_linear_predictor(df: pd.DataFrame, coef: PhenoAgeCoefficients = PHENOAGE_REFERENCE,
                              age_col: str = "chronological_age") -> pd.Series:
    missing = [c for c in PHENOAGE_INPUTS if c not in df.columns]
    if age_col not in df.columns:
        missing.append(age_col)
    if missing:
        raise ValueError(f"PhenoAge needs columns {missing}.")
    xb = pd.Series(coef.intercept, index=df.index, dtype=float)
    for col in PHENOAGE_INPUTS:
        v = pd.to_numeric(df[col], errors="coerce").astype(float)
        if col == "crp_mg_dL":
            v = v.where(v > 0)  # ln undefined at or below zero -> NaN, never silently clipped
            v = np.log(v)
        xb = xb + coef.weights[col] * v
    xb = xb + coef.weights["age"] * pd.to_numeric(df[age_col], errors="coerce").astype(float)
    return xb


def phenoage(df: pd.DataFrame, coef: PhenoAgeCoefficients = PHENOAGE_REFERENCE,
             age_col: str = "chronological_age") -> pd.DataFrame:
    """Compute PhenoAge for every row.

    10-year mortality score  M = 1 - exp(-H),  H = exp(xb) * (exp(gamma*120) - 1) / gamma
    PhenoAge = offset + ln(a * H) / b       (identical to offset + ln(-a * ln(1 - M)) / b, but stable for M -> 1)
    """
    xb = phenoage_linear_predictor(df, coef, age_col)
    with np.errstate(over="ignore", invalid="ignore"):
        h = np.exp(np.clip(xb, -700, 700)) * math.expm1(coef.gamma * coef.horizon_months) / coef.gamma
        mortality = -np.expm1(-h)
        age = coef.age_offset + np.log(coef.age_scale_a * h) / coef.age_scale_b
    out = pd.DataFrame({"linear_predictor": xb, "mortality_score": mortality, "phenoage": age}, index=df.index)
    out["phenoage_acceleration"] = out["phenoage"] - pd.to_numeric(df[age_col], errors="coerce")
    return out


# --------------------------------------------------------------------- DNAm clocks
class ClockCoefficientError(ValueError):
    """The coefficient table is unusable (wrong size, unreadable, duplicated probes)."""


class ClockUnavailable(RuntimeError):
    """The clock cannot be run on this data (no coefficient file, no probe overlap, wrong modality)."""


def horvath_trafo(age, adult_age: float = 20.0):
    age = np.asarray(age, dtype=float)
    return np.where(age <= adult_age, np.log(age + 1.0) - np.log(adult_age + 1.0), (age - adult_age) / (adult_age + 1.0))


def horvath_anti_trafo(x, adult_age: float = 20.0):
    x = np.asarray(x, dtype=float)
    return np.where(x < 0, (1.0 + adult_age) * np.exp(x) - 1.0, (1.0 + adult_age) * x + adult_age)


_PROBE_KEYS = ("cpgmarker", "probe", "probeid", "cpg", "cpgid", "id", "marker", "term", "name")
_COEF_KEYS = ("coefficienttraining", "coefficient", "coefficients", "coef", "weight", "beta", "estimate", "value")
_INTERCEPT_NAMES = {"(intercept)", "intercept"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@dataclass
class CoefficientTable:
    name: str
    weights: pd.Series          # probe id -> coefficient
    intercept: float
    source_file: str = ""
    sha256: str = ""
    notes: List[str] = field(default_factory=list)

    @classmethod
    def from_csv(cls, path: str | Path, *, name: str, expected_n: Optional[int] = None,
                 intercept: Optional[float] = None) -> "CoefficientTable":
        path = Path(path)
        try:
            df = pd.read_csv(path, sep=None, engine="python")
        except Exception as exc:  # pandas raises several parser types
            raise ClockCoefficientError(f"Cannot read coefficient table {path.name}: {exc}") from exc
        norm_cols = {_norm(str(c)): c for c in df.columns}
        probe_col = next((norm_cols[k] for k in _PROBE_KEYS if k in norm_cols), None)
        coef_col = next((norm_cols[k] for k in _COEF_KEYS if k in norm_cols), None)
        if probe_col is None or coef_col is None:
            raise ClockCoefficientError(
                f"{path.name}: could not find a probe column and a coefficient column among {list(df.columns)}.")
        ids = df[probe_col].astype(str).str.strip()
        vals = pd.to_numeric(df[coef_col], errors="coerce")
        notes: List[str] = []
        is_icpt = ids.str.lower().isin(_INTERCEPT_NAMES)
        file_intercept = float(vals[is_icpt].iloc[0]) if is_icpt.any() else None
        if intercept is None:
            intercept = file_intercept if file_intercept is not None else 0.0
            if file_intercept is None:
                notes.append("No intercept row in the file; intercept assumed to be 0.")
        body = pd.DataFrame({"id": ids[~is_icpt], "w": vals[~is_icpt]}).dropna()
        body = body[body["id"] != ""]
        if body["id"].duplicated().any():
            raise ClockCoefficientError(f"{path.name}: duplicated probe identifiers.")
        if expected_n is not None and len(body) != expected_n:
            raise ClockCoefficientError(
                f"{path.name}: expected {expected_n} CpG weights for {name}, found {len(body)}. "
                "This is not the published coefficient set.")
        if len(body) == 0:
            raise ClockCoefficientError(f"{path.name}: no coefficients found.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return cls(name=name, weights=pd.Series(body["w"].to_numpy(float), index=body["id"].to_numpy()),
                   intercept=float(intercept), source_file=path.name, sha256=digest, notes=notes)


@dataclass
class ClockSpec:
    id: str
    name: str
    kind: str                      # "clinical" | "methylation"
    citation: str
    expected_n: Optional[int] = None
    transform: str = "identity"    # "identity" | "horvath"
    coefficient_file: Optional[str] = None
    supported: bool = True
    unsupported_reason: str = ""
    trained_on: str = ""
    uses_age_input: bool = False            # chronological age is one of the formula's own inputs
    fitted_on_datasets: Tuple[str, ...] = ()  # catalogue dataset ids whose samples were used to fit the published weights
    # catalogue dataset ids that may have been among those samples (the paper does not settle it): treated as in-sample for
    # ranking purposes, and reported as "may have been fitted" rather than "was fitted"
    possibly_fitted_on_datasets: Tuple[str, ...] = ()


CLOCKS: Dict[str, ClockSpec] = {c.id: c for c in [
    ClockSpec("phenoage", "PhenoAge (blood chemistry)", "clinical",
              "Levine ME, et al. An epigenetic biomarker of aging for lifespan and healthspan. Aging. 2018;10(4):573-591.",
              trained_on="NHANES III (training) with mortality follow-up", uses_age_input=True),
    ClockSpec("horvath2013", "Horvath pan-tissue clock", "methylation",
              "Horvath S. DNA methylation age of human tissues and cell types. Genome Biol. 2013;14:R115.",
              expected_n=353, transform="horvath", coefficient_file="horvath2013_coefficients.csv",
              trained_on="39 data sets described in the original paper. One of them is a large whole-blood study of healthy "
                         "individuals that the paper cites to the group that deposited GSE40279, but the paper's text does not "
                         "give the accession number, so whether it is the same series is not confirmed",
              possibly_fitted_on_datasets=("geo_gse40279",)),
    ClockSpec("hannum2013", "Hannum blood clock", "methylation",
              "Hannum G, et al. Genome-wide methylation profiles reveal quantitative views of human aging rates. "
              "Mol Cell. 2013;49(2):359-367.",
              expected_n=71, transform="identity", coefficient_file="hannum2013_coefficients.csv",
              trained_on="GSE40279 (in-sample if evaluated on that series)", fitted_on_datasets=("geo_gse40279",)),
    ClockSpec("grimage", "GrimAge", "methylation", "Lu AT, et al. DNA methylation GrimAge strongly predicts "
              "lifespan and healthspan. Aging. 2019;11(2):303-327.", supported=False,
              unsupported_reason="Needs DNAm surrogates for plasma proteins and smoking pack-years distributed by its authors."),
    ClockSpec("dunedinpace", "DunedinPACE", "methylation", "Belsky DW, et al. DunedinPACE, a DNA methylation biomarker "
              "of the pace of aging. eLife. 2022;11:e73420.", supported=False,
              unsupported_reason="Requires the authors' 173-probe model and reference means (R package DunedinPACE)."),
]}


def coefficient_path(spec: ClockSpec) -> Optional[Path]:
    return (paths.reference_dir() / spec.coefficient_file) if spec.coefficient_file else None


def load_dnam_table(spec: ClockSpec) -> CoefficientTable:
    p = coefficient_path(spec)
    if p is None or not p.exists():
        raise ClockUnavailable(
            f"{spec.name}: coefficient file not found at {p}. Download the authors' supplementary coefficient "
            f"table, save it there, and re-run (see data/reference/README.md).")
    return CoefficientTable.from_csv(p, name=spec.name, expected_n=spec.expected_n)


@dataclass
class DNAmPrediction:
    predicted_age: pd.Series
    n_probes_total: int
    n_probes_present: int
    missing_probes: List[str]
    n_samples_nan: int
    status: str                      # "complete" | "partial"


def predict_dnam(table: CoefficientTable, betas: pd.DataFrame, transform: str = "identity",
                 *, allow_partial: bool = False) -> DNAmPrediction:
    present = [p for p in table.weights.index if p in betas.columns]
    missing = [p for p in table.weights.index if p not in betas.columns]
    if not present:
        raise ClockUnavailable(f"{table.name}: none of its {len(table.weights)} probes are in the dataset.")
    if missing and not allow_partial:
        raise ClockUnavailable(
            f"{table.name}: {len(missing)} of {len(table.weights)} probes are missing from the dataset "
            f"(e.g. {', '.join(missing[:3])}). Refusing to extrapolate; pass allow_partial=True to compute a "
            "non-comparable partial score.")
    w = table.weights.loc[present].to_numpy(float)
    sub = betas[present].to_numpy(float)
    xb = table.intercept + sub @ w            # NaN propagates: no silent imputation
    age = horvath_anti_trafo(xb) if transform == "horvath" else xb
    s = pd.Series(age, index=betas.index, name=table.name)
    return DNAmPrediction(s, len(table.weights), len(present), missing, int(s.isna().sum()),
                          "complete" if not missing else "partial")


def _formula_inputs(dataset) -> pd.DataFrame:
    """The columns a published formula may read: the model matrix plus the dataset's reference-only block, if it has one."""
    ref = getattr(dataset, "reference_X", None)
    return dataset.X if ref is None or ref.shape[1] == 0 else pd.concat([dataset.X, ref], axis=1)


def reference_probe_ids() -> Dict[str, Any]:
    """CpG identifiers of the official clock tables that are present in ``data/reference/``.

    Used when a methylation series is built, so that the clocks can be scored with full coverage although a label-free
    variance filter thins out the CpGs they need. Those CpGs are stored apart from the model matrix (``Dataset.reference_X``).
    Never raises: a missing, unreadable or wrong-sized table is listed under ``skipped`` and contributes no probes.
    """
    probes: set = set()
    tables: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for spec in CLOCKS.values():
        if not spec.supported or spec.kind != "methylation" or not spec.coefficient_file:
            continue
        p = coefficient_path(spec)
        if p is None or not p.exists():
            continue
        try:
            table = CoefficientTable.from_csv(p, name=spec.name, expected_n=spec.expected_n)
        except ClockCoefficientError as exc:
            skipped.append({"clock": spec.id, "reason": str(exc)})
            continue
        ids = {str(i) for i in table.weights.index}
        probes |= ids
        tables.append({"clock": spec.id, "name": spec.name, "file": table.source_file, "sha256": table.sha256, "n_probes": len(ids)})
    return {"probes": probes, "tables": tables, "skipped": skipped}


# ------------------------------------------------------------------ registry API
def clock_status(dataset=None) -> List[Dict[str, Any]]:
    """Whether each clock can run on ``dataset`` (None = just describe the clocks)."""
    rows: List[Dict[str, Any]] = []
    for spec in CLOCKS.values():
        row: Dict[str, Any] = {"id": spec.id, "name": spec.name, "kind": spec.kind, "citation": spec.citation,
                               "trained_on": spec.trained_on, "state": "", "detail": "", "action": ""}
        if not spec.supported:
            row.update(state="not_supported", detail=spec.unsupported_reason)
        elif spec.kind == "clinical":
            if dataset is None:
                row.update(state="ready", detail="Built in. Needs the nine biomarkers in canonical units plus age.")
            elif dataset.modality != "clinical":
                row.update(state="not_applicable", detail=f"Dataset modality is {dataset.modality}.")
            else:
                miss = [c for c in PHENOAGE_INPUTS if c not in dataset.X.columns]
                if miss:
                    row.update(state="needs_inputs", detail=f"Missing biomarker columns: {', '.join(miss)}.")
                else:
                    warns = check_units(dataset.X)
                    row.update(state="ready", detail="All nine biomarkers present."
                               + (" Unit warnings: " + " ".join(warns) if warns else ""))
        else:
            p = coefficient_path(spec)
            if dataset is not None and dataset.modality != "methylation":
                row.update(state="not_applicable", detail=f"Dataset modality is {dataset.modality}.")
            elif p is None or not p.exists():
                row.update(state="needs_coefficients",
                           detail=f"Official coefficient table not found at data/reference/{spec.coefficient_file}.",
                           action="Download the supplementary coefficient table from the original paper.")
            else:
                try:
                    table = CoefficientTable.from_csv(p, name=spec.name, expected_n=spec.expected_n)
                    if dataset is None:
                        row.update(state="ready", detail=f"{len(table.weights)} CpG weights loaded (sha256 {table.sha256[:12]}).")
                    else:
                        have = int(table.weights.index.isin(_formula_inputs(dataset).columns).sum())
                        if have == len(table.weights):
                            row.update(state="ready", detail=f"All {have} clock CpGs are present.")
                        elif have == 0:
                            row.update(state="no_overlap", detail="None of the clock CpGs are in this dataset.")
                        else:
                            row.update(state="partial", detail=f"{have} of {len(table.weights)} clock CpGs present; "
                                       "refusing to run without all of them.")
                except ClockCoefficientError as exc:
                    row.update(state="invalid_coefficients", detail=str(exc))
        rows.append(row)
    return rows


def evaluate_clock(clock_id: str, dataset, *, allow_partial: bool = False,
                   coefficients: PhenoAgeCoefficients = PHENOAGE_REFERENCE) -> Dict[str, Any]:
    """Run a reference clock on a dataset and compare it with chronological age."""
    spec = CLOCKS.get(clock_id)
    if spec is None:
        raise KeyError(f"Unknown clock {clock_id!r}")
    if not spec.supported:
        raise ClockUnavailable(f"{spec.name}: {spec.unsupported_reason}")
    caveats: List[str] = []
    if spec.kind == "clinical":
        if dataset.modality != "clinical":
            raise ClockUnavailable(f"{spec.name} needs a clinical biomarker dataset.")
        frame = dataset.X.copy()
        frame["chronological_age"] = dataset.y
        caveats += check_units(dataset.X)
        res = phenoage(frame, coefficients)
        pred = res["phenoage"]
        extra = {"coefficient_set": coefficients.name,
                 "mortality_score_median": float(np.nanmedian(res["mortality_score"]))}
        n_missing = int(pred.isna().sum())
        status = "complete"
        caveats.append("PhenoAge takes chronological age as one of its ten inputs, so its error against age is partly built in "
                       "and is not an out-of-sample prediction of age. It is shown for reference and is not ranked against "
                       "models that never see age. Its meaningful output is the acceleration (PhenoAge minus age). It was "
                       "derived from NHANES III to predict mortality risk and is not retrained here.")
    else:
        if dataset.modality != "methylation":
            raise ClockUnavailable(f"{spec.name} needs a methylation dataset.")
        table = load_dnam_table(spec)
        out = predict_dnam(table, _formula_inputs(dataset), spec.transform, allow_partial=allow_partial)
        pred = out.predicted_age
        n_missing = out.n_samples_nan
        status = out.status
        extra = {"n_probes_total": out.n_probes_total, "n_probes_present": out.n_probes_present,
                 "coefficient_file_sha256": table.sha256}
        if spec.trained_on:
            caveats.append(f"{spec.name} was trained on {spec.trained_on}.")
        if dataset.id in spec.fitted_on_datasets:
            caveats.append(f"{spec.name} was fitted on this series, so its error here is in-sample. It is shown for reference "
                           "and is not ranked against models that were evaluated on held-out samples.")
        elif dataset.id in spec.possibly_fitted_on_datasets:
            caveats.append(f"{spec.name} may have been fitted on this series (not confirmed), so its error here may be in-sample. "
                           "It is shown for reference and is not ranked against models that were evaluated on held-out samples.")
        if status == "partial":
            caveats.append("PARTIAL probe coverage: this score is not comparable with the published clock.")
    ok = pred.notna()
    if ok.sum() < 3:
        raise ClockUnavailable(f"{spec.name}: fewer than three samples could be scored.")
    m = basic_metrics(dataset.y[ok], pred[ok])
    accel = residual_acceleration(dataset.y[ok].to_numpy(), pred[ok].to_numpy())
    in_sample = dataset.id in spec.fitted_on_datasets
    possibly = dataset.id in spec.possibly_fitted_on_datasets and not in_sample
    reason = ("it takes chronological age as one of its inputs" if spec.uses_age_input
              else "it was fitted on this series" if in_sample
              else "it may have been fitted on this series (not confirmed)" if possibly
              else "its probe coverage is partial" if status == "partial" else "")
    return {
        "clock": spec.id, "name": spec.name, "dataset": dataset.id, "status": status,
        "uses_age_as_input": bool(spec.uses_age_input), "fitted_on_this_dataset": bool(in_sample),
        "possibly_fitted_on_this_dataset": bool(possibly),
        "rankable": not reason, "not_ranked_because": reason,
        "n_scored": int(ok.sum()), "n_not_scored": n_missing, "metrics": m, "caveats": caveats,
        "predictions": [{"sample_id": str(i), "chronological": float(dataset.y[i]), "predicted": float(pred[i]),
                         "residual_acceleration": float(a)}
                        for i, a in zip(pred[ok].index, accel)],
        **extra,
    }
