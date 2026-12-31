"""Dataset catalogue: what can be fetched, what is on disk, and how to build it."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from bioage import paths
from bioage.data import geo as geo_mod
from bioage.data import mortality as mortality_mod
from bioage.data import nhanes as nhanes_mod
from bioage.data.fetch import Progress, fetch_to_raw, validate_gzip
from bioage.data.schema import KIND_REAL, KIND_SYNTHETIC, Dataset, Provenance
from bioage.data.synthetic import simulate_clinical, simulate_methylation

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
GEO_DEFAULT_BASE = "https://ftp.ncbi.nlm.nih.gov"


def valid_dataset_id(ds_id: str) -> bool:
    return bool(_ID_RE.match(ds_id or ""))


def _check_id(ds_id: str) -> str:
    if not valid_dataset_id(ds_id):
        raise ValueError(f"Invalid dataset id {ds_id!r}: use lowercase letters, digits, '_' or '-'.")
    return ds_id


@dataclass(frozen=True)
class SourceSpec:
    id: str
    title: str
    kind: str
    modality: str
    summary: str
    citation: str
    homepage: str
    download: str  # human-readable size / requirement note
    needs_network: bool


SOURCES: Dict[str, SourceSpec] = {s.id: s for s in [
    SourceSpec(
        id="nhanes_2017_2018", title="NHANES 2017-2018: blood biochemistry", kind=KIND_REAL, modality="clinical",
        summary="US adults examined by CDC/NCHS. Nine blood biomarkers used by PhenoAge plus age and sex.",
        citation=nhanes_mod.CITATION, homepage="https://wwwn.cdc.gov/nchs/nhanes/",
        download="4 small SAS transport files (a few MB in total)", needs_network=True),
    SourceSpec(
        id="nhanes_2015_2016", title="NHANES 2015-2016: blood biochemistry", kind=KIND_REAL, modality="clinical",
        summary="Previous two-year NHANES cycle with the same nine biomarkers.",
        citation=nhanes_mod.CITATION, homepage="https://wwwn.cdc.gov/nchs/nhanes/",
        download="4 small SAS transport files (a few MB in total)", needs_network=True),
    SourceSpec(
        id="nhanes_2015_2018", title="NHANES 2015-2018 (two cycles pooled)", kind=KIND_REAL, modality="clinical",
        summary="Both cycles pooled for a larger adult sample.",
        citation=nhanes_mod.CITATION, homepage="https://wwwn.cdc.gov/nchs/nhanes/",
        download="8 small SAS transport files", needs_network=True),
    SourceSpec(
        id="geo_gse40279", title="GEO GSE40279: whole-blood methylation (Hannum et al.)", kind=KIND_REAL,
        modality="methylation",
        summary="Illumina 450K whole-blood methylation with donor ages; the standard benchmark for blood clocks.",
        citation="Hannum G, et al. Genome-wide methylation profiles reveal quantitative views of human aging rates. "
                 "Mol Cell. 2013;49(2):359-367. doi:10.1016/j.molcel.2012.10.016",
        homepage="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279",
        download="One gzip series-matrix file, several hundred MB; parsed in a streaming pass", needs_network=True),
    SourceSpec(
        id="synthetic_clinical", title="Simulated blood biochemistry", kind=KIND_SYNTHETIC, modality="clinical",
        summary="Simulation with a planted aging signal. For software validation only.",
        citation="BioAge-X simulator", homepage="", download="Generated locally in under a second", needs_network=False),
    SourceSpec(
        id="synthetic_methylation", title="Simulated methylation array", kind=KIND_SYNTHETIC, modality="methylation",
        summary="Simulation with planted age-associated probes. For software validation only.",
        citation="BioAge-X simulator", homepage="", download="Generated locally in a few seconds", needs_network=False),
]}


# ---------------------------------------------------------------- local store
def save_dataset(ds: Dataset) -> Path:
    _check_id(ds.id)
    return ds.save(paths.datasets_dir())


def load_dataset(ds_id: str) -> Dataset:
    _check_id(ds_id)
    p = paths.datasets_dir() / ds_id
    if not (p / "dataset.json").exists():
        raise FileNotFoundError(f"Dataset {ds_id!r} is not available locally.")
    return Dataset.load(p)


def delete_dataset(ds_id: str) -> bool:
    _check_id(ds_id)
    p = paths.datasets_dir() / ds_id
    if p.exists():
        shutil.rmtree(p)
        return True
    return False


def list_datasets() -> List[Dict[str, Any]]:
    root = paths.datasets_dir()
    out: List[Dict[str, Any]] = []
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        info_file = d / "dataset.json"
        if d.name.startswith(".") or not info_file.exists():
            continue
        try:
            info = json.loads(info_file.read_text())
        except json.JSONDecodeError:
            continue
        s = info.get("summary", {})
        out.append({
            "id": info["id"], "name": info["name"], "modality": info["modality"],
            "kind": info["provenance"]["kind"], "n_samples": s.get("n_samples"),
            "n_features": s.get("n_features"), "age": s.get("age"),
            "created_at": info.get("created_at"), "description": info.get("description", ""),
            "provenance": info["provenance"], "fingerprint": s.get("fingerprint"),
            "missingness": s.get("missingness"), "feature_groups": s.get("feature_groups"),
            "sex": s.get("sex"), "meta_columns": s.get("meta_columns"), "outcomes": s.get("outcomes"),
        })
        out[-1]["mortality_linkable"] = mortality_mod.listed_as_linkable(out[-1])
    return out


def list_sources() -> List[Dict[str, Any]]:
    have = {d["id"] for d in list_datasets()}
    rows = []
    for spec in SOURCES.values():
        row = asdict(spec)
        row["status"] = "ready" if spec.id in have else "not_downloaded" if spec.needs_network else "not_generated"
        rows.append(row)
    return rows


def link_mortality(ds_id: str, *, refresh: bool = False, progress: Optional[Progress] = None) -> Dataset:
    """Link NCHS mortality follow-up to a saved NHANES dataset (downloading the files if needed) and save it."""
    ds = mortality_mod.attach_mortality(load_dataset(ds_id), paths.raw_dir(), refresh=refresh, progress=progress)
    save_dataset(ds)
    return ds


def _keep_follow_up(ds: Dataset) -> Dataset:
    """A rebuild of identical data keeps the follow-up that was linked to it earlier."""
    if ds.outcomes is not None:
        return ds
    try:
        old = load_dataset(ds.id)
    except (FileNotFoundError, ValueError, OSError, KeyError):
        return ds
    if old.outcomes is None or old.fingerprint() != ds.fingerprint():
        return ds
    return replace(ds, outcomes=old.outcomes, outcome_info=old.outcome_info)


# ---------------------------------------------------------------- GEO helpers
def geo_stub(accession: str) -> str:
    m = re.fullmatch(r"GSE(\d+)", accession.upper())
    if not m:
        raise ValueError(f"Not a GEO series accession: {accession!r}")
    digits = m.group(1)
    return "GSE" + (digits[:-3] if len(digits) > 3 else "") + "nnn"


def geo_matrix_url(accession: str) -> str:
    import os
    base = os.environ.get("BIOAGE_GEO_BASE_URL", GEO_DEFAULT_BASE).rstrip("/")
    acc = accession.upper()
    return f"{base}/geo/series/{geo_stub(acc)}/{acc}/matrix/{acc}_series_matrix.txt.gz"


def build_geo_dataset(
    accession: str, raw_root: Path, *, top_variance: int = 20000, refresh: bool = False,
    progress: Optional[Progress] = None,
) -> Dataset:
    acc = accession.upper()
    rel = f"geo/{acc}/{acc}_series_matrix.txt.gz"
    rec = fetch_to_raw(geo_matrix_url(acc), rel, raw_root, validator=validate_gzip,
                       refresh=refresh, progress=progress)
    from bioage.benchmarks import clocks as clock_mod  # imported here: the clocks module imports the data package

    ref = clock_mod.reference_probe_ids()
    if progress:
        progress(f"Parsing {acc} (streaming)", 0.5)

    def _parse_progress(frac: float) -> None:
        if progress:
            progress(f"Parsing {acc}: {frac:.0%} of the file read", 0.5 + 0.45 * frac)

    sm = geo_mod.parse_series_matrix(Path(raw_root) / rel, top_variance=top_variance,
                                     reference_probes=ref["probes"] or None, progress=_parse_progress)
    X, y, meta, age_key = geo_mod.to_dataset_frames(sm)
    ref_X = sm.reference.loc[X.index] if sm.reference is not None and sm.reference.shape[1] else None
    n_found = sm.info["n_reference_probes_found"]
    n_apart = sm.info["n_reference_probes_apart"]
    notes = [
        f"Age was read from the GEO sample characteristic '{age_key}'.",
        f"The {sm.info['n_probes_kept']} highest-variance probes of {sm.info['n_probes_in_file']} were kept "
        "(a label-free filter applied before modelling). These are the only probes a model is trained on.",
        "Beta values are used exactly as deposited in the series matrix; no further normalisation was applied.",
    ]
    if ref["tables"]:
        names = " and ".join(t["name"] for t in ref["tables"])
        notes.append(f"{n_found} of the CpGs of the official {names} coefficient table(s) found in data/reference/ are in this "
                     f"series; {n_apart} of them were not among the highest-variance probes and are stored in a separate block "
                     "that only the clocks read. No model ever sees them: a clock chose its CpGs using age labels, often from the "
                     "very samples evaluated here, so offering them to a model would leak information about those labels. "
                     "The model matrix is the same with or without the tables.")
    else:
        notes.append("No official clock coefficient table was in data/reference/ when this dataset was built, so the clocks "
                     "cannot be scored with full probe coverage. Add the tables and run `bioage fetch geo_gse40279` again; "
                     "the downloaded file is reused and the model matrix does not change.")
    for sk in ref["skipped"]:
        notes.append(f"A clock table was not used ({sk['clock']}): {sk['reason']}")
    if acc == "GSE40279":
        notes.append("The Hannum clock was trained on this cohort, so its accuracy here is in-sample and optimistic. The "
                     "Horvath clock's development data may include it as well (not confirmed from the paper's text), so "
                     "its accuracy here may be optimistic too.")
    prov = Provenance(
        kind=KIND_REAL, source=f"NCBI GEO {acc}", accession=acc,
        url=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}",
        retrieved_at=rec.retrieved_at, license="Public GEO submission; check the series page for terms of use.",
        citation=SOURCES["geo_gse40279"].citation if acc == "GSE40279" else None,
        files=[rec.to_dict()],
        processing=[f"{sm.info['n_samples']} samples in file; {X.shape[0]} with a parseable age; "
                    f"platform(s): {', '.join(sm.info['platform_ids']) or 'unknown'}"],
        notes=notes,
    )
    return Dataset(
        id=f"geo_{acc.lower()}", name=f"{acc}: " + (sm.info.get("title") or "GEO methylation series"),
        X=X, y=y, meta=meta, modality="methylation", provenance=prov,
        feature_groups={"methylation": list(X.columns)},
        description=f"DNA methylation beta values from GEO series {acc}.",
        extras={"series": sm.info,
                "reference_probes": {"tables": ref["tables"], "n_found": n_found, "n_reference_only": n_apart}},
        reference_X=ref_X,
    )


# ------------------------------------------------------------------ building
def build_source(
    source_id: str, *, refresh: bool = False, progress: Optional[Progress] = None, save: bool = True,
) -> Dataset:
    """Fetch (if needed), parse and register a catalogued dataset."""
    if source_id not in SOURCES:
        raise KeyError(f"Unknown source {source_id!r}. Known: {sorted(SOURCES)}")
    raw_root = paths.raw_dir()
    if source_id == "synthetic_clinical":
        ds = simulate_clinical()
    elif source_id == "synthetic_methylation":
        ds = simulate_methylation()
    elif source_id.startswith("nhanes_"):
        cycles = {"nhanes_2017_2018": ["2017-2018"], "nhanes_2015_2016": ["2015-2016"],
                  "nhanes_2015_2018": ["2015-2016", "2017-2018"]}[source_id]
        ds = nhanes_mod.fetch_and_build(cycles, raw_root, refresh=refresh, progress=progress)
    elif source_id == "geo_gse40279":
        ds = build_geo_dataset("GSE40279", raw_root, refresh=refresh, progress=progress)
    else:  # pragma: no cover - guarded by SOURCES
        raise KeyError(source_id)
    if save:
        ds = _keep_follow_up(ds)
        save_dataset(ds)
    return ds
