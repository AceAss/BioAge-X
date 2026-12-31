"""Builders for format-faithful NHANES and GEO fixtures with known contents."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from tests.helpers.xport import write_xpt


def nhanes_frames(n: int = 120, seed: int = 3, si_units: bool = True) -> Dict[str, pd.DataFrame]:
    """Raw NHANES-style component tables for one cycle, including the awkward cases.

    Cases planted on purpose: infants and 80-year-olds (age top-coded at 80), participants who were
    interviewed but not examined (RIDSTATR == 1), and participants missing a biomarker.
    """
    rng = np.random.default_rng(seed)
    seqn = np.arange(93703, 93703 + n, dtype=float)
    age = rng.integers(0, 81, n).astype(float)
    age[:3] = [0.0, 80.0, 80.0]
    status = np.full(n, 2.0)
    status[5:9] = 1.0
    demo = pd.DataFrame({
        "SEQN": seqn, "RIDSTATR": status, "RIAGENDR": rng.integers(1, 3, n).astype(float),
        "RIDAGEYR": age, "RIDRETH1": rng.integers(1, 6, n).astype(float),
        "WTMEC2YR": rng.uniform(5000, 90000, n),
    })
    alb_gdl = rng.normal(4.3, 0.3, n)
    cr_mgdl = rng.normal(0.9, 0.2, n).clip(0.3)
    glu_mgdl = rng.normal(100, 15, n).clip(60)
    biopro = pd.DataFrame({"SEQN": seqn, "LBXSAPSI": rng.normal(70, 18, n).clip(25)})
    if si_units:
        biopro["LBDSALSI"] = alb_gdl * 10
        biopro["LBDSCRSI"] = cr_mgdl * 88.4
        biopro["LBDSGLSI"] = glu_mgdl * 0.0555
    else:
        biopro["LBXSAL"] = alb_gdl
        biopro["LBXSCR"] = cr_mgdl
        biopro["LBXSGL"] = glu_mgdl
    cbc = pd.DataFrame({
        "SEQN": seqn, "LBXWBCSI": rng.normal(6.5, 1.5, n).clip(2.5), "LBXLYPCT": rng.normal(30, 6, n).clip(5),
        "LBXMCVSI": rng.normal(89, 4, n), "LBXRDW": rng.normal(13.2, 0.8, n).clip(11),
    })
    hscrp = pd.DataFrame({"SEQN": seqn, "LBXHSCRP": np.exp(rng.normal(0.7, 1.0, n))})
    # participants without a CBC / CRP result: drop their rows entirely, as NHANES does
    cbc = cbc.drop(index=[10, 11])
    hscrp = hscrp.drop(index=[12])
    biopro.loc[13, "LBXSAPSI"] = np.nan
    return {"DEMO": demo, "BIOPRO": biopro, "CBC": cbc, "HSCRP": hscrp}


def write_nhanes_cycle(root: Path, label: str = "2017-2018", suffix: str = "J", folder: int = 2017,
                       layout: str = "raw", **kw) -> Dict[str, pd.DataFrame]:
    """Write the four XPT files.

    layout="raw"  -> <root>/nhanes/<label>/<NAME>_<suffix>.xpt          (the local cache layout)
    layout="www"  -> <root>/Nchs/Data/Nhanes/Public/<folder>/DataFiles/ (what the CDC server exposes)
    """
    frames = nhanes_frames(**kw)
    out = root / "nhanes" / label if layout == "raw" else root / "Nchs" / "Data" / "Nhanes" / "Public" / str(folder) / "DataFiles"
    out.mkdir(parents=True, exist_ok=True)
    for comp, df in frames.items():
        write_xpt(out / f"{comp}_{suffix}.xpt", df)
    return frames


def lmf_line(seqn, eligstat=1, mortstat=None, ucod=None, diabetes=None, hyperten=None, permth_int=None, permth_exm=None) -> str:
    """One fixed-width record of an NCHS public-use Linked Mortality File (1-based columns, as in NCHS's read-in programs)."""
    chars = [" "] * 48
    for (first, last), value in (((1, 6), seqn), ((15, 15), eligstat), ((16, 16), mortstat),
                                 ((17, 19), None if ucod is None else f"{ucod:03d}"), ((20, 20), diabetes), ((21, 21), hyperten),
                                 ((43, 45), permth_int), ((46, 48), permth_exm)):
        if value is not None:
            chars[first - 1:last] = str(value).rjust(last - first + 1)
    return "".join(chars)


def write_lmf(path: Path, rows: List[dict], eol: str = "\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(lmf_line(**r) + eol for r in rows).encode("ascii"))
    return path


def write_series_matrix(path: Path, ages: List[object], probes: Dict[str, List[object]],
                        age_key: str = "age (y)", sexes: Optional[List[str]] = None,
                        accession: str = "GSE40279", gz: bool = True, truncate: bool = False) -> Path:
    n = len(ages)
    gsm = [f"GSM{1000 + i}" for i in range(n)]

    def q(xs):
        return "\t".join(f'"{x}"' for x in xs)

    lines = [
        '!Series_title\t"Fixture methylation series"',
        f'!Series_geo_accession\t"{accession}"',
        '!Series_platform_id\t"GPL13534"',
        "!Sample_title\t" + q([f"sample {i}" for i in range(n)]),
        "!Sample_geo_accession\t" + q(gsm),
        "!Sample_characteristics_ch1\t" + q([f"{'gender' if False else 'ethnicity'}: Caucasian"] * n),
    ]
    if sexes is not None:
        lines.append("!Sample_characteristics_ch1\t" + q([f"gender: {s}" for s in sexes]))
    lines.append("!Sample_characteristics_ch1\t" + q([f"{age_key}: {a}" for a in ages]))
    lines.append("!series_matrix_table_begin")
    lines.append('"ID_REF"\t' + q(gsm))
    for pid, vals in probes.items():
        lines.append(f'"{pid}"\t' + "\t".join(str(v) for v in vals))
    if not truncate:
        lines.append("!series_matrix_table_end")
    text = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(path, "wb") as fh:
            fh.write(text.encode())
    else:
        # Bytes, not write_text(): text mode would turn "\n" into "\r\n" on Windows and make the fixture differ by platform.
        Path(path).write_bytes(text.encode("utf-8"))
    return Path(path)


def nhanes_dataset(tmp_path, cycles=("2017-2018",)):
    """An NHANES dataset built from fixture XPT files written under ``<tmp>/data/raw``."""
    from bioage.data import nhanes

    raw = tmp_path / "data" / "raw"
    for label in cycles:
        write_nhanes_cycle(raw, label=label, suffix=nhanes.CYCLES[label].suffix, folder=nhanes.CYCLES[label].folder, n=120)
    return nhanes.build_dataset(list(cycles), raw)


def linkage_rows(ds, cycle: str):
    """One record per participant of ``cycle``, cycling through the linkage situations."""
    seqn = ds.meta.loc[ds.meta["cycle"] == cycle, "seqn"].astype(int).tolist()
    situations = [
        {"eligstat": 1, "mortstat": 0, "permth_int": 30, "permth_exm": 29},
        {"eligstat": 1, "mortstat": 1, "ucod": 1, "permth_int": 12, "permth_exm": 11},
        {"eligstat": 2},                                                       # under 18 at linkage: not eligible
        {"eligstat": 3},                                                       # insufficient identifying data
        {"eligstat": 1, "mortstat": 0, "permth_int": 30},                      # interviewed follow-up only
        None,                                                                  # not in the mortality file at all
    ]
    return [dict(situations[i % len(situations)], seqn=s) for i, s in enumerate(seqn) if situations[i % len(situations)]], seqn


def serve_mortality(www, ds, cycle="2017-2018"):
    """Write the mortality file for ``cycle`` where a local HTTP server will serve it; returns its path."""
    from bioage.data import mortality

    rows, _ = linkage_rows(ds, cycle)
    return write_lmf(www / mortality.CYCLE_FILES[cycle], rows, eol="\r\n")
