"""Self-contained, printable reports (HTML and Markdown) for validation and external-validation runs.

The HTML has no external requests: styles, charts (inline SVG) and a table twin for every chart are embedded.
All dataset-derived strings are escaped; reports can therefore be generated for uploaded data safely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from bioage.reporting import svgplots as sv
from bioage.reporting.svgplots import esc, fnum

_TOKENS = (Path(__file__).parent / "assets" / "tokens.css").read_text().split("@media (prefers-color-scheme: dark)")[0]

KIND_LABEL = {"real": "Real cohort data", "synthetic": "Simulated data", "upload": "Uploaded data",
              "mixed": "Mixed data"}
KIND_NOTE = {
    "synthetic": "These data are simulated. The numbers show that the software and the protocol work; they are not evidence about human ageing.",
    "upload": "These data were uploaded by the user and could not be independently verified by BioAge-X.",
    "mixed": "One cohort is real and the other is simulated or uploaded. Treat the result as a software check, not as evidence about human ageing.",
}


def split_clocks(rep: Dict[str, Any]):
    """Reference formulas that were scored, split into (ranked next to the trained models, shown apart, reason lookup).

    A formula is shown apart when comparing its error with the trained models would be unfair: PhenoAge takes chronological
    age as one of its inputs, and a clock that was fitted on the evaluated series is scored on its own training samples.
    Reports written before version 2.1 carry no flag; PhenoAge is the only formula they could have scored.
    """
    shown = [c for c in rep.get("reference_clocks", []) if c.get("metrics")]

    def ranked(c: Dict[str, Any]) -> bool:
        return bool(c["rankable"]) if "rankable" in c else c.get("clock") != "phenoage"

    def reason(c: Dict[str, Any]) -> str:
        return c.get("not_ranked_because") or ("it takes chronological age as one of its inputs" if c.get("clock") == "phenoage" else "")

    return [c for c in shown if ranked(c)], [c for c in shown if not ranked(c)], reason

CSS = _TOKENS + sv.PLOT_CSS + """
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.6 var(--serif)}
main{max-width:920px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:2rem;line-height:1.2;margin:0 0 .5rem;letter-spacing:-.01em;overflow-wrap:anywhere}
h2{font-size:1.35rem;margin:3rem 0 .75rem;padding-top:1rem;border-top:1px solid var(--rule)}
h3{font:600 1rem var(--sans);margin:1.5rem 0 .4rem}
p,li{max-width:70ch}
.sans,table,figcaption,dl.figs,.label,.stamp,.note{font-family:var(--sans)}
header.top{display:grid;grid-template-columns:minmax(0,1fr) minmax(250px,300px);gap:24px;align-items:start;margin-bottom:1.5rem}
@media(max-width:700px){header.top{grid-template-columns:1fr}}
.label{border:1px solid var(--rule-2);padding:10px 14px;font-size:12.5px;min-width:0;background:var(--sheet)}
.label dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:3px 14px}
.label dt{color:var(--ink-3)} .label dd{margin:0;overflow-wrap:anywhere}
.stamp{display:inline-block;font-size:12.5px;font-weight:600;border:1.5px solid var(--ink-2);color:var(--ink-2);padding:1px 8px;border-radius:2px}
.stamp-synthetic,.stamp-mixed{border-color:var(--warn-line);color:var(--warn-ink);background:var(--warn-wash)}
.stamp-upload{border-color:var(--rule-2)}
.note{border-left:3px solid var(--warn-line);background:var(--warn-wash);color:var(--warn-ink);padding:8px 12px;font-size:14px;max-width:70ch;margin:1rem 0}
.note.bad{border-color:var(--bad);background:var(--bad-wash);color:var(--bad)}
dl.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:0;margin:1.5rem 0;border-top:1px solid var(--rule-2);border-bottom:1px solid var(--rule)}
dl.figs div{padding:10px 14px 10px 0}
dl.figs dt{font-size:13px;color:var(--ink-3)} dl.figs dd{margin:0;font-size:1.6rem;font-weight:600;letter-spacing:-.01em}
dl.figs dd small{font-size:.8rem;font-weight:400;color:var(--ink-3)}
figure{margin:1.5rem 0;break-inside:avoid}
figcaption{font-size:13.5px;color:var(--ink-2);max-width:78ch;margin-top:6px}
figcaption b{color:var(--ink)}
details{font-family:var(--sans);font-size:13px;margin-top:6px} summary{cursor:pointer;color:var(--accent)}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:.5rem 0 1rem;font-variant-numeric:tabular-nums}
th,td{padding:5px 10px 5px 0;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--ink-2);border-bottom:1px solid var(--rule-2)}
td.n,th.n{text-align:right;padding-right:14px}
tr.best td{font-weight:600}
code{font-family:var(--mono);font-size:.88em}
.caveats li{margin:.3rem 0}
.small{font-size:13.5px;color:var(--ink-2)}
.tw{overflow-x:auto;max-width:100%}
@media print{.tw{overflow:visible}}
footer{margin-top:4rem;font:12.5px var(--sans);color:var(--ink-3);border-top:1px solid var(--rule);padding-top:12px}
.twin-print{display:none}
@media print{body{font-size:11pt}main{max-width:none;padding:0}h2{break-after:avoid}details{display:none}.twin-print{display:block;margin-top:.5rem}}
"""


class Raw(str):
    """A string that is already safe HTML."""


def _td(x: Any) -> str:
    return str(x) if isinstance(x, Raw) else esc(x)


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]], *, numeric: Sequence[int] = (), best_row: Optional[int] = None) -> str:
    th = "".join(f'<th class="{"n" if i in numeric else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = []
    for r_i, r in enumerate(rows):
        tds = "".join(f'<td class="{"n" if i in numeric else ""}">{_td(c)}</td>' for i, c in enumerate(r))
        body.append(f'<tr{" class=best" if r_i == best_row else ""}>{tds}</tr>')
    # the wrapper lets a wide table scroll on its own on a narrow screen instead of widening the whole page
    return f"<div class=\"tw\"><table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def figure(num: int, svg: str, caption: str, twin: str = "", twin_label: str = "Show the data behind this figure") -> str:
    # On screen the table sits in a collapsed <details>; on paper a collapsed <details> would hide it, so the same table is
    # also emitted in a block that only the print stylesheet shows (the report runs no script, so CSS is the only switch).
    det = f'<details><summary>{esc(twin_label)}</summary>{twin}</details><div class="twin-print">{twin}</div>' if twin else ""
    return f'<figure>{svg}<figcaption><b>Figure {num}.</b> {caption}</figcaption>{det}</figure>'


def stamp(kind: str) -> str:
    return f'<span class="stamp stamp-{esc(kind)}">{esc(KIND_LABEL.get(kind, kind))}</span>'


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _p(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _ci(m: Dict[str, Any], d: int = 2) -> str:
    ci = m.get("ci95")
    return f"{fnum(m.get('mean'), d)} [{fnum(ci[0], d)}, {fnum(ci[1], d)}]" if ci else fnum(m.get("mean"), d)


def _signed(value: float, d: int = 2) -> str:
    """A signed number that never reads as "-0.00"."""
    return f"{round(float(value), d) + 0.0:+.{d}f}"


def _pct(value: float, d: int = 1) -> str:
    """A share as a percentage that never reads as "-0.0%"."""
    return f"{round(float(value) * 100, d) + 0.0:.{d}f}%"


def _and(items: Sequence[str]) -> str:
    """"age, age squared and sex"."""
    items = list(items)
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


def _est(value: Any, ci: Optional[Sequence[float]], d: int = 2, *, signed: bool = False) -> str:
    """An estimate with its 95% interval, e.g. ``+0.94 [+0.10, +1.80]``."""
    f = (lambda v: _signed(v, d)) if signed else (lambda v: f"{v:.{d}f}")
    if value is None or not np.isfinite(value):
        return "n/a"
    return f(value) + (f" [{f(ci[0])}, {f(ci[1])}]" if ci else "")


def _outcome_row(rep: Dict[str, Any], predictor: str) -> Optional[Dict[str, Any]]:
    rows = (rep.get("outcomes") or {}).get("results") or []
    return next((r for r in rows if r["predictor"] == predictor and r.get("status") == "ok"), None)


def _deaths(row: Dict[str, Any]) -> int:
    """Deaths behind a row of the mortality table: with grouped rows, the number of groups in which someone died."""
    return row.get("groups_with_events", row["events"])


def _cox_tests(res: Dict[str, Any]) -> str:
    grouped = any(r.get("test") == "robust Wald" for r in res.get("results", []))
    return "cluster-robust Wald tests, because rows are grouped" if grouped else "likelihood-ratio tests"


def _outcome_sentence(rep: Dict[str, Any], predictor: str) -> str:
    """One line for the summary: what a model's age gap says about death, without causal language."""
    row = _outcome_row(rep, predictor)
    if not row:
        return ""
    o = rep["outcomes"]["outcome"]
    lo, hi = row["ci95"]
    same = " and sex" if "sex" in rep["outcomes"]["adjusted_for"] else ""
    tail = ", which is compatible with no association" if lo <= 1.0 <= hi else ""
    sim = "In the <b>simulated</b> follow-up, over" if o.get("type") == "simulated" else "Over"
    return (f'<p>{sim} a median {fnum(o["median_follow_up_years"])} years ({_deaths(row)} deaths), a predicted age one standard deviation '
            f'({fnum(row["sd_years"])} years) higher than usual for that age{same} went with a hazard of death <b>{fnum(row["hr_per_sd"], 2)} '
            f'times</b> as high (95% CI {fnum(lo, 2)} to {fnum(hi, 2)}){tail}.</p>')


def _nested_html(rep: Dict[str, Any]) -> List[str]:
    nested = rep.get("nested_selection")
    if not nested:
        return []
    out = ["<h3>Does choosing the best model flatter its error?</h3>"]
    if nested.get("skipped"):
        out.append(f'<p class="sans small">{esc(nested["skipped"])}</p>')
        return out
    mae = nested["metrics"]["mae"]
    ci = mae.get("ci95") or [None, None]
    best = rep["models"][rep["best_model"]]
    counts = ", ".join(f"{rep['models'][k]['label']} {v}" for k, v in nested["selected_counts"].items() if v)
    out.append(f'<p>The best model is picked after seeing every model\u2019s error, so its own figure is slightly optimistic. Nested selection '
               f'repeats the choice inside each training fold ({nested["inner_splits"]}-fold inner cross-validation) and scores the chosen '
               f'model on the untouched fold: MAE <b>{fnum(mae["mean"], 2)} years</b> (95% CI {fnum(ci[0], 2)} to {fnum(ci[1], 2)}), against '
               f'{fnum(best["metrics"]["mae"]["mean"], 2)} for {esc(best["label"])} alone (difference {_signed(nested["optimism_mae"])}). '
               f'Chosen across {nested["n_choices"]} training folds: {esc(counts)}.</p>')
    return out


def _subgroups_html(rep: Dict[str, Any]) -> List[str]:
    sub = rep.get("subgroups")
    if not sub or not sub.get("columns"):
        return []
    target = sub.get("target_coverage", 0.9)
    out = [f'<h2>Subgroups</h2><p>The best model, {esc(sub["label"])}, within the groups recorded in the data.</p>']
    headers = ["Group", "Samples", "Age, mean (SD)", "MAE [95% CI]", "Age-adjusted gap [95% CI]", "Skill", f"Held by {target:.0%} interval"]
    for col in sub["columns"]:
        rows = []
        for r in col["levels"]:
            age = f"{fnum(r['age_mean'])} ({fnum(r['age_sd'])})"
            if "mae" not in r:
                rows.append([r["level"], r["n"], age, f"fewer than {sub['min_n']}", "", "", ""])
                continue
            rows.append([r["level"], r["n"], age, _est(r["mae"], r.get("mae_ci95")), _est(r["gap_mean"], r.get("gap_mean_ci95"), signed=True),
                         f"{r['skill']:.0%}" if r.get("skill") is not None else "n/a", f"{r['coverage']:.0%}" if "coverage" in r else "n/a"])
        out.append(f'<h3>{esc(col["title"])}</h3>' + table(headers, rows, numeric=(1, 2, 3, 4, 5, 6)))
    out.append('<ul class="sans small">' + "".join(f"<li>{esc(n)}</li>" for n in sub.get("notes", [])) + "</ul>")
    return out


def _follow_up_data_html(rep: Dict[str, Any]) -> List[str]:
    """Where the follow-up came from, and for linked mortality how each survey cycle was joined."""
    outcome = (rep.get("outcomes") or {}).get("outcome") or {}
    if not outcome:
        return []
    out = ["<h3>Follow-up data</h3>" + table(["Field", "Value"], [
        ["Description", outcome.get("description") or "n/a"], ["Time origin", outcome.get("time_origin") or "n/a"],
        ["URL", outcome.get("url") or "n/a"], ["SHA-256 of the follow-up table", outcome.get("sha256") or "n/a"]])]
    counts = outcome.get("counts") or {}
    if counts:
        out.append(table(["Cycle", "Participants", "In mortality file", "Eligible", "With follow-up", "Deaths"],
                         [[cycle, c["participants"], c["in_mortality_file"], c["eligible_for_linkage"], c["with_follow_up_from_exam"], c["deaths"]]
                          for cycle, c in counts.items()], numeric=(1, 2, 3, 4, 5)))
    return out


def _outcomes_html(rep: Dict[str, Any], highlight: str, n_fig: int) -> Tuple[List[str], int]:
    res = rep.get("outcomes")
    if not res:
        return [], n_fig
    out = [f'<h2>Does the age gap predict death?</h2><p>{esc(res["question"])}</p>']
    if res.get("status") == "no_follow_up":
        out.append('<p class="sans small">No follow-up is linked to this dataset.</p>')
        return out, n_fig
    o = res["outcome"]
    grouped = res.get("clustered")
    who = (f'{o["n_with_follow_up"]} rows from {grouped["groups"]} groups', f'{o["n_events"]} rows record a death') if grouped else \
          (f'{o["n_with_follow_up"]} participants', f'{o["n_events"]} of them died')
    out.append(f'<p>{who[0]} have follow-up (median {fnum(o["median_follow_up_years"])} years, longest '
               f'{fnum(o["max_follow_up_years"])}); {who[1]}. '
               + ("" if o.get("type") == "simulated" else f'{esc(o.get("description") or "")}. ') + f'Each model below adds '
               f'its age gap to a Cox model of {esc(_and(res["adjusted_for"]))}.</p>')
    if o.get("type") == "simulated":
        out.append('<div class="note"><b>Simulated follow-up.</b> These deaths were generated by the simulator; they show the analysis works, '
                   'nothing about people.</div>')
    out.extend(f'<div class="note">{esc(w)}</div>' for w in res.get("warnings", []))
    fitted = [r for r in res["results"] if r["status"] == "ok"]
    if fitted:
        chart = sv.hazard_forest([{"label": r["label"], "value": r["hr_per_sd"], "lo": r["ci95"][0], "hi": r["ci95"][1],
                                   "kind": "clock" if r["kind"] == "reference" else "best" if r["predictor"] == highlight else "model"}
                                  for r in fitted])
        twin = table(["Age gap of", "n", "Deaths", "SD (years)", "HR per SD [95% CI]", "HR per 5 years", "p (Holm)", "C without → with", "Change in C [95% CI]",
                      "Proportional hazards p"],
                     [[r["label"], r["n"], _deaths(r), fnum(r["sd_years"]), _est(r["hr_per_sd"], r["ci95"]), fnum(r["hr_per_5_years"], 2), _p(r.get("p_holm")),
                       f"{fnum(r['c_base'], 3)} → {fnum(r['c_full'], 3)}", _est(r["delta_c"], r.get("delta_c_ci95"), 3, signed=True), _p(r.get("ph_p"))] for r in fitted],
                     numeric=(1, 2, 3, 4, 5, 6, 7, 8, 9))
        cap = ("Hazard ratio of death for an age gap one standard deviation above that expected at the same chronological age, adjusted for "
               f"{esc(_and(res['adjusted_for']))}. Whiskers are 95% confidence intervals.")
        out.append(figure(n_fig, chart, cap, twin))
        n_fig += 1
    out.extend(f'<p class="sans small"><b>{esc(r["label"])}:</b> {esc(r.get("detail") or r["status"])}</p>' for r in res["results"] if r["status"] != "ok")
    out.append('<ul class="sans small">' + "".join(f"<li>{esc(n)}</li>" for n in res.get("notes", [])) + "</ul>")
    return out, n_fig


def _md(value: Any) -> str:
    """A value that is safe inside a Markdown table cell (metadata values come from the user's files)."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _label_box(rep: Dict[str, Any], rows: Sequence[Sequence[str]]) -> str:
    items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in rows)
    return f'<aside class="label" aria-label="Run label"><dl>{items}</dl></aside>'


def _page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{esc(title)}</title><style>{CSS}</style></head><body><main>{body}'
            f'<footer>Generated by BioAge-X. Every number in this report is reproducible from the run folder '
            f'(report.json, predictions.csv); nothing is fetched from the network when this page is opened.</footer></main></body></html>')


# ======================================================================================== validation report
def _bins_table(bins: Sequence[Dict[str, Any]]) -> str:
    return table(["Age band (years)", "Samples", "MAE", "Mean error (bias)"],
                 [[f"{b['lo']:.0f} to {b['hi']:.0f}", b["n"], fnum(b["mae"], 2), fnum(b["bias"], 2)] for b in bins], numeric=(1, 2, 3))


def render_html(report: Dict[str, Any], *, explanation: Optional[Dict[str, Any]] = None, oof: Optional[pd.DataFrame] = None) -> str:
    if report.get("kind") == "external" or report.get("schema") == "bioage-external/1":
        return _external_html(report, oof)
    return _validation_html(report, explanation, oof)


def _validation_html(rep: Dict[str, Any], explanation: Optional[Dict[str, Any]], oof: Optional[pd.DataFrame]) -> str:
    ds, run = rep["dataset"], rep.get("run", {})
    best = rep["best_model"]
    bm = rep["models"][best]
    mm = bm["metrics"]
    base = bm["baseline_mae"]["mean"]
    kind = ds["kind"]
    skill = mm["skill"]["mean"]
    cov = (bm.get("conformal") or {}).get("coverage_mean")
    out: List[str] = []

    # ---- header
    title = run.get("label") or f"Validation on {ds['name']}"
    label = _label_box(rep, [("Run", run.get("run_id", "n/a")), ("Dataset", f"{ds['name']} ({ds['id']})" if ds.get("name") and ds["name"] != ds["id"] else ds["id"]), ("Fingerprint", str(ds.get("fingerprint", ""))[:16]),
                             ("Samples", f"{ds['n_samples']} × {ds['n_features']} features"), ("Modality", ds["modality"]),
                             ("Created", str(run.get("created_at", "")).replace("T", " ")), ("Software", f"BioAge-X {rep['environment'].get('bioage', '')}")])
    out.append(f'<header class="top"><div><p class="sans" style="margin:0 0 6px">{stamp(kind)}</p><h1>{esc(title)}</h1>'
               f'<p class="sans" style="margin:0;color:var(--ink-2)">How well can each model predict chronological age in people it has not seen?</p></div>{label}</header>')
    if kind in KIND_NOTE:
        out.append(f'<div class="note"><b>{esc(KIND_LABEL[kind])}.</b> {esc(KIND_NOTE[kind])}</div>')

    # ---- summary
    if skill is not None and skill > 0.02:
        verdict = f"so the model removes {skill:.0%} of that error"
    else:
        verdict = "so this model does not beat simply guessing the average age"
    out.append(
        f'<p>On <b>{ds["n_samples"]}</b> samples aged {ds["age"]["min"]:.0f} to {ds["age"]["max"]:.0f} years, the best model, '
        f'<b>{esc(bm["label"])}</b>, was off by <b>{fnum(mm["mae"]["mean"])} years</b> on average (95% CI {fnum((mm["mae"].get("ci95") or [None, None])[0])} to '
        f'{fnum((mm["mae"].get("ci95") or [None, None])[1])}) when predicting chronological age for samples it had not been trained on. '
        f'Always guessing the average age is off by {fnum(base)} years, {verdict}.</p>')
    out.append(_outcome_sentence(rep, best))
    figs = [("Typical error (MAE)", f"{fnum(mm['mae']['mean'])} <small>years</small>"), ("Guess-the-average error", f"{fnum(base)} <small>years</small>"),
            ("Error removed (skill)", f"{skill:.0%}" if skill is not None else "n/a"), ("R²", fnum(mm["r2"]["mean"], 2))]
    if cov is not None:
        figs.append((f"Held-out coverage of the {1 - bm['conformal']['alpha']:.0%} interval", f"{cov:.0%}"))
    out.append('<dl class="figs">' + "".join(f"<div><dt>{esc(k)}</dt><dd>{v}</dd></div>" for k, v in figs) + "</dl>")

    # ---- audit
    out.append("<h2>Data audit before training</h2>")
    finds = rep["audit"]["findings"]
    if finds:
        out.append(table(["Severity", "Check", "Finding"], [[f["severity"], f["code"], f["message"]] for f in finds]))
    else:
        out.append('<p class="sans">No problems were found. The audit checks for duplicate or constant features, features that are a copy of age, '
                   "too few samples, identical samples and group structure that would leak between folds.</p>")

    # ---- model comparison
    out.append("<h2>Accuracy</h2>")
    trained = sorted((m for m in rep["models"] if m != "mean"), key=lambda m: rep["models"][m]["metrics"]["mae"]["mean"])
    rows = [{"label": rep["models"][m]["label"], "value": rep["models"][m]["metrics"]["mae"]["mean"],
             "lo": (rep["models"][m]["metrics"]["mae"].get("ci95") or [None, None])[0], "hi": (rep["models"][m]["metrics"]["mae"].get("ci95") or [None, None])[1],
             "kind": "best" if m == best else "model"} for m in trained]
    clocks, apart, why = split_clocks(rep)
    for c in clocks:
        ci = (c.get("ci95") or {}).get("mae")
        rows.append({"label": c["name"], "value": c["metrics"]["mae"], "lo": ci[0] if ci else None, "hi": ci[1] if ci else None, "kind": "clock"})
    trows = []
    for m in trained + ["mean"]:
        mt = rep["models"][m]["metrics"]
        trows.append([rep["models"][m]["label"], _ci(mt["mae"]), fnum(mt["rmse"]["mean"], 2), fnum(mt["r2"]["mean"], 3), fnum(mt["pearson_r"]["mean"], 3),
                      f"{mt['skill']['mean']:.1%}" if mt["skill"]["mean"] is not None else "n/a", fnum(mt["calibration_slope"]["mean"], 2),
                      fnum(rep["models"][m]["fit_seconds_mean"], 2)])
    for c in clocks:
        mt = c["metrics"]
        trows.append([Raw(esc(c["name"]) + " (published formula)"), fnum(mt["mae"], 2), fnum(mt["rmse"], 2), fnum(mt["r2"], 3), fnum(mt["pearson_r"], 3), "n/a",
                      fnum(mt["calibration_slope"], 2), "n/a"])
    twin = table(["Method", "MAE [95% CI]", "RMSE", "R²", "r", "Skill", "Slope", "Fit (s)"], trows, numeric=(1, 2, 3, 4, 5, 6, 7), best_row=0)
    cap = ("Mean absolute error of each method, in years of age. Dots are repeat-averaged out-of-fold results and whiskers are 95% bootstrap intervals over "
           "samples." + (" Orange rows are published formulas applied as they are; nothing was trained on this data for them." if clocks else ""))
    out.append(figure(1, sv.forest(rows, baseline=base), cap, twin))
    if apart:
        out.append("<h3>Reference formulas, not ranked</h3>")
        out.append('<p class="sans" style="font-size:13.5px;color:var(--ink-2)">These published formulas were computed on the same samples. '
                   "They are kept out of the comparison above because it would not be fair to the trained models.</p>")
        out.append(table(["Formula", "MAE (years)", "r with age", "Why it is not ranked"],
                         [[c["name"], fnum(c["metrics"]["mae"], 2), fnum(c["metrics"]["pearson_r"], 3), why(c)[:1].upper() + why(c)[1:] + "."] for c in apart],
                         numeric=(1, 2)))
    for c in clocks + apart:
        for cv in c.get("caveats", []):
            out.append(f'<p class="sans" style="font-size:13.5px;color:var(--ink-2)"><b>{esc(c["name"])}:</b> {esc(cv)}</p>')
    for c in rep.get("reference_clocks", []):
        if c.get("skipped"):
            out.append(f'<p class="sans" style="font-size:13.5px;color:var(--ink-2)"><b>{esc(c.get("name", c.get("clock", "")))}:</b> not run. {esc(c["skipped"])} '
                       f'{esc(c.get("action") or "")}</p>')

    n_fig = 2
    if oof is not None and f"{best}__pred" in oof and "chronological_age" in oof:
        out.append(figure(n_fig, sv.scatter_pred_vs_age(oof["chronological_age"], oof[f"{best}__pred"]),
                          f"Predicted against chronological age for {esc(bm['label'])}; every point is an out-of-fold prediction (averaged over repeats). "
                          f"A slope below 1 means the model pulls predictions toward the average: the old are predicted younger and the young older.",
                          _bins_table(bm["binned_errors"]), "Show the error by age band as a table"))
        n_fig += 1
    bins = bm["binned_errors"]
    out.append(figure(n_fig, sv.columns([{"label": f"{b['lo']:.0f}–{b['hi']:.0f}", "value": b["mae"], "n": b["n"]} for b in bins]),
                      "Mean absolute error within bands of chronological age. Errors are usually largest at the ends of the age range.",
                      _bins_table(bins), "Show the data behind this figure"))
    n_fig += 1

    cmp_rows, adjusted = [], False
    for c in rep.get("comparisons", []):
        po, ct = c.get("paired_oof") or {}, c.get("corrected_t_test") or {}
        adjusted = adjusted or "p_value_holm" in ct or "wilcoxon_p_holm" in po
        cmp_rows.append([f"{rep['models'][c['best']]['label']} vs {rep['models'][c['other']]['label']}",
                         f"{fnum(po.get('mae_diff_a_minus_b'), 2)} [{fnum(po.get('ci_low'), 2)}, {fnum(po.get('ci_high'), 2)}]" if po else "n/a",
                         _p(po.get("wilcoxon_p_holm", po.get("wilcoxon_p"))) if po else "n/a",
                         _p(ct.get("p_value_holm", ct.get("p_value"))) if ct else "n/a"])
    if cmp_rows:
        out.append("<h3>Is the best model really better than the others?</h3>")
        out.append(table(["Comparison", "MAE difference (years) [95% CI]", "Wilcoxon p", "Corrected t-test p"], cmp_rows, numeric=(1, 2, 3)))
        out.append('<p class="sans small">A negative difference favours the first model. The corrected resampled t-test '
                   "(Nadeau and Bengio, 2003) accounts for training sets that overlap between folds; the Wilcoxon test treats samples as independent and is descriptive only."
                   + (f" p values are adjusted for the {len(cmp_rows)} comparisons (Holm)." if adjusted else "") + "</p>")
    out.extend(_nested_html(rep))

    # ---- calibration and uncertainty
    out.append("<h2>Bias and uncertainty</h2>")
    if oof is not None and f"{best}__resid_accel" in oof:
        out.append(figure(n_fig, sv.histogram(oof[f"{best}__resid_accel"]),
                          "Residual age acceleration: predicted age minus the value expected for that chronological age (the fitted line in Figure 2). "
                          "Unlike raw acceleration, it is uncorrelated with age by construction, so it can be compared across people.",
                          table(["Statistic", "Value"], [["Standard deviation (years)", fnum(float(np.nanstd(oof[f'{best}__resid_accel'], ddof=1)), 2)],
                                                         ["Raw acceleration vs age, correlation r", fnum(mm["age_bias_r"]["mean"], 3)]], numeric=(1,))))
        n_fig += 1
    conf = bm.get("conformal")
    if conf:
        terc = "".join(f"<tr><td>{t['age_lo']:.0f} to {t['age_hi']:.0f}</td><td class='n'>{t['n']}</td><td class='n'>{fnum((t['coverage'] or float('nan')) * 100, 1)}%</td></tr>" for t in conf["coverage_by_age_tercile"])
        out.append(f'<p>Prediction intervals for single samples use cross-conformal calibration. A nominal {conf["target_coverage"]:.0%} interval has a half-width of '
                   f'<b>±{fnum(conf["half_width_deploy"])} years</b>, and it covered the true age in <b>{conf["coverage_mean"]:.1%}</b> of held-out samples '
                   f'(fold-to-fold SD {conf["coverage_sd"]:.1%}). Coverage by age tercile:</p>'
                   f'<div class="tw"><table><thead><tr><th>Age band (years)</th><th class="n">Samples</th><th class="n">Coverage</th></tr></thead><tbody>{terc}</tbody></table></div>'
                   f'<p class="sans" style="font-size:13.5px;color:var(--ink-2)">{esc(conf["note"])}</p>')

    out.extend(_subgroups_html(rep))
    section, n_fig = _outcomes_html(rep, best, n_fig)
    out.extend(section)

    # ---- importance
    imp = (rep.get("importance") or {}).get(best)
    if imp and imp.get("features"):
        feats = imp["features"][:12]
        out.append("<h2>What the best model relies on</h2>")
        key = "importance"
        out.append(figure(n_fig, sv.hbars([{"label": f["name"], "value": f[key]} for f in feats], xlabel=imp["unit"], title="Feature importance", decimals=2),
                          f"{esc(_cap(imp['method']))}. This describes the fitted model, not causes of ageing.",
                          table(["Feature", "Importance", "Selected in folds", "Direction"],
                                [[f["name"], fnum(f["importance"], 3), f"{f['selection_frequency']:.0%}" if "selection_frequency" in f else "n/a",
                                  {1.0: "raises predicted age", -1.0: "lowers predicted age", 0.0: "unstable sign"}.get(f.get("sign"), "n/a")] for f in feats], numeric=(1, 2))))
        n_fig += 1
    if explanation and explanation.get("global"):
        g = explanation["global"][:12]
        out.append(figure(n_fig, sv.hbars([{"label": r["feature"], "value": r["mean_abs_years"]} for r in g], xlabel="Mean absolute attribution (years of predicted age)",
                                          title="Mean absolute attribution", decimals=2),
                          f"Attributions of the final model, method: <b>{esc(explanation['method'])}</b>{' (exact)' if explanation.get('exact') else ' (estimated; see standard errors in explanation.json)'}. "
                          "Each sample's attributions add up to its prediction minus the base value.",
                          table(["Feature", "Mean |attribution| (years)", "Mean signed (years)", "Direction"],
                                [[r["feature"], fnum(r["mean_abs_years"], 3), fnum(r["mean_signed_years"], 3), r.get("direction") or "n/a"] for r in g], numeric=(1, 2))))
        n_fig += 1

    # ---- robustness
    perm, stress, abl = rep.get("permutation"), rep.get("stress"), rep.get("ablation")
    if perm or stress or abl:
        out.append("<h2>Robustness checks</h2>")
    if perm:
        out.append(f'<h3>Label-permutation test</h3><p>{esc(perm["interpretation"])} This was done {perm["n_permutations"]} times. '
                   f'The best model\u2019s real MAE is {fnum(perm["observed_mae"])} years; with shuffled ages the mean MAE is {fnum(perm["null_mae_mean"])} '
                   f'(skill {_pct(perm["null_skill_mean"])} on average, never above {_pct(perm["null_skill_max"])}). Permutation p = {_p(perm["p_value"])}; '
                   f'the smallest p this many permutations can give is {_p(perm["min_possible_p"])}.</p>')
    if stress:
        conds = list(next(iter(stress.values()))["conditions"])
        names = {"noise": "Gaussian noise", "missing": "Values removed"}
        rows_s = []
        for cnd in conds:
            kind_c, val = cnd.split("_")
            lab = f"{names[kind_c]}: {float(val):g} SD" if kind_c == "noise" else f"{names[kind_c]}: {float(val):.0%}"
            rows_s.append([lab] + [fnum(stress[m]["conditions"][cnd], 2) for m in stress])
        rows_s.insert(0, ["Clean test data"] + [fnum(stress[m]["clean_mae"], 2) for m in stress])
        out.append("<h3>Noise and missing data</h3>" + table(["Condition (MAE, years)"] + [rep["models"][m]["label"] for m in stress], rows_s, numeric=tuple(range(1, len(stress) + 1))))
        out.append('<p class="sans" style="font-size:13.5px;color:var(--ink-2)">Noise is added to test samples only, in standard deviations of each feature. Removed values are filled with the training median.</p>')
    if abl and abl.get("skipped"):
        out.append(f'<h3>What happens without each feature?</h3><p class="sans" style="font-size:13.5px;color:var(--ink-2)">{esc(abl["skipped"])}</p>')
    if abl and abl.get("rows"):
        out.append("<h3>What happens without each feature?</h3>" + table(["Removed", "Type", "Change in MAE (years) [95% CI]"],
                   [[r["name"], r["kind"], f"{r['delta_mae']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"] for r in abl["rows"][:12]], numeric=(2,)))
        out.append(f'<p class="sans" style="font-size:13.5px;color:var(--ink-2)">{esc(abl["note"])}</p>')

    # ---- methods
    proto = rep["protocol"]
    prov = ds.get("provenance", {})
    out.append("<h2>Methods</h2>")
    out.append(f'<ul class="caveats"><li><b>Splitting.</b> {esc(proto["splitting"])}. Every sample is predicted only by models that did not see it.</li>'
               f'<li><b>Preprocessing.</b> {esc(_cap(proto["preprocessing"]["scope"]))}: missing-value handling, imputation, feature screening and scaling are fitted on the training fold only.</li>'
               f'<li><b>Tuning.</b> {esc(_cap(proto["tuning"]))}.</li><li><b>Baseline.</b> {esc(_cap(proto["baseline"]))}.</li>'
               f'<li><b>Intervals.</b> {esc(_cap(proto["uncertainty"]))}.</li>'
               + (f'<li><b>Follow-up.</b> Cox proportional-hazards models with Efron ties; {_cox_tests(rep["outcomes"])}; Harrell\u2019s C with '
                  f'bootstrap intervals for the change; Grambsch\u2013Therneau check of proportionality.</li>' if rep.get("outcomes") else "")
               + "</ul>")
    out.extend(_follow_up_data_html(rep))
    out.append("<h3>Data provenance</h3>" + table(["Field", "Value"], [
        ["Source", prov.get("source") or "n/a"], ["Accession", prov.get("accession") or "n/a"], ["URL", prov.get("url") or "n/a"],
        ["Licence", prov.get("license") or "n/a"], ["Citation", prov.get("citation") or "n/a"], ["Retrieved", prov.get("retrieved_at") or "n/a"],
        ["Processing", "; ".join(prov.get("processing") or []) or "n/a"], ["Notes", "; ".join(prov.get("notes") or []) or "n/a"]]))
    env = rep["environment"]
    out.append("<h3>Environment</h3>" + table(["Package", "Version"], [[k, v] for k, v in env.items() if k != "platform"] + [["platform", env.get("platform", "")]]))
    out.append("<h3>Configuration</h3><pre class=\"sans\" style=\"font-size:12.5px;overflow:auto\">" + esc(__import__("json").dumps(proto["config"], indent=1)) + "</pre>")
    return _page(f"BioAge-X: {title}", "".join(out))


# ======================================================================================== external report
def _external_html(rep: Dict[str, Any], oof: Optional[pd.DataFrame]) -> str:
    tr, te, run = rep["train"], rep["test"], rep.get("run", {})
    m = rep["metrics"]
    base = rep["baseline_mae"]
    title = run.get("label") or f"External validation: {te['name']}"
    out: List[str] = []
    label = _label_box(rep, [("Run", run.get("run_id", "n/a")), ("Trained on", tr["id"]), ("Tested on", te["id"]),
                             ("Train / test", f"{rep['n_train']} / {rep['n_test']} samples"), ("Features", str(rep["n_features"])),
                             ("Model", rep["model"]), ("Created", str(run.get("created_at", "")).replace("T", " "))])
    out.append(f'<header class="top"><div><p class="sans" style="margin:0 0 6px">{stamp(tr["kind"])} {stamp(te["kind"]) if te["kind"] != tr["kind"] else ""}</p>'
               f'<h1>{esc(title)}</h1><p class="sans" style="margin:0;color:var(--ink-2)">A model fitted on one cohort, applied unchanged to another.</p></div>{label}</header>')
    for k in {tr["kind"], te["kind"]}:
        if k in KIND_NOTE:
            out.append(f'<div class="note"><b>{esc(KIND_LABEL[k])}.</b> {esc(KIND_NOTE[k])}</div>')
    ci = rep.get("ci95", {}).get("mae")
    skill = m["skill"]
    out.append(f'<p>A <b>{esc(rep["model"])}</b> model fitted on <b>{esc(tr["name"])}</b> ({rep["n_train"]} samples) was applied without refitting to <b>{esc(te["name"])}</b> '
               f'({rep["n_test"]} samples). It was off by <b>{fnum(m["mae"])} years</b>'
               f'{" (95% CI " + fnum(ci[0]) + " to " + fnum(ci[1]) + ")" if ci else ""} on average. Guessing the training cohort’s average age would be off by {fnum(base)} years, '
               f'a skill of {skill:.0%}.</p>')
    out.append('<dl class="figs">' + "".join(f"<div><dt>{esc(k)}</dt><dd>{v}</dd></div>" for k, v in [
        ("Typical error (MAE)", f"{fnum(m['mae'])} <small>years</small>"), ("Guess-the-average error", f"{fnum(base)} <small>years</small>"),
        ("Error removed (skill)", f"{skill:.0%}"), ("R²", fnum(m["r2"], 2)), ("Mean error (bias)", f"{fnum(m['bias'])} <small>years</small>")]) + "</dl>")
    out.append(_outcome_sentence(rep, rep["model"]))
    if rep.get("warnings"):
        out.append("".join(f'<div class="note"><b>Warning.</b> {esc(w)}</div>' for w in rep["warnings"]))
    out.append("<h2>Predictions in the external cohort</h2>")
    if oof is not None and {"chronological", "predicted"} <= set(oof.columns):
        out.append(figure(1, sv.scatter_pred_vs_age(oof["chronological"], oof["predicted"]),
                          "Predicted against chronological age in the external cohort. The model was not refitted or recalibrated on these samples."))
    cis = rep.get("ci95", {})
    out.append(table(["Metric", "Value", "95% CI"], [[k, fnum(m.get(k), 3), f"[{fnum(cis[k][0], 3)}, {fnum(cis[k][1], 3)}]" if k in cis else "n/a"]
                                                   for k in ("mae", "rmse", "r2", "pearson_r", "calibration_slope", "bias")], numeric=(1, 2)))
    section, _ = _outcomes_html(rep, rep["model"], 2)
    section += _follow_up_data_html(rep)
    out.extend(section)
    out.append("<h2>How different are the cohorts?</h2>")
    sh, ar = rep["shift"], rep["age_range"]
    auc = sh.get("adversarial_auc")
    out.append(f'<p>Training ages span {ar["train"][0]:.0f} to {ar["train"][1]:.0f}; test ages span {ar["test"][0]:.0f} to {ar["test"][1]:.0f} '
               f'({ar["test_fraction_outside_train_range"]:.0%} of test samples are outside the training range). '
               f'{"A classifier tells the two cohorts apart with an AUC of <b>" + fnum(auc, 2) + "</b> (0.5 means indistinguishable). " if auc is not None else ""}'
               f'The largest differences in feature means, in training standard deviations:</p>')
    out.append(table(["Feature", "Standardised mean difference"], [[r["feature"], f"{r['smd']:+.2f}"] for r in sh["largest_standardised_mean_differences"]], numeric=(1,)))
    return _page(f"BioAge-X: {title}", "".join(out))


# ======================================================================================== markdown
def _outcomes_md(report: Dict[str, Any]) -> List[str]:
    res = report.get("outcomes") or {}
    if not res:
        return []
    o = res.get("outcome") or {}
    fitted = [r for r in res.get("results", []) if r.get("status") == "ok"]
    lines = ["## Follow-up: does the age gap predict death?", "",
             f"{o.get('n_with_follow_up', 0)} participants with follow-up, {o.get('n_events', 0)} deaths; adjusted for "
             f"{_and(res.get('adjusted_for', []))}." + (" The follow-up is SIMULATED." if o.get("type") == "simulated" else ""), ""]
    if fitted:
        lines += ["| Age gap of | HR per SD [95% CI] | p (Holm) | Change in C |", "|---|---|---|---|"]
        lines += [f"| {r['label']} | {_est(r['hr_per_sd'], r['ci95'])} | {_p(r.get('p_holm'))} | {_est(r['delta_c'], r.get('delta_c_ci95'), 3, signed=True)} |"
                  for r in fitted]
        lines.append("")
    lines += [f"- {w}" for w in res.get("warnings", [])]
    lines += [f"- {r['label']}: {r.get('detail') or r['status']}" for r in res.get("results", []) if r.get("status") != "ok"]
    lines.append("")
    return lines


def render_markdown(report: Dict[str, Any]) -> str:
    if report.get("kind") == "external":
        m, cis = report["metrics"], report.get("ci95", {})
        lines = [f"# External validation: {report['train']['name']} → {report['test']['name']}", "",
                 f"*Training data: {KIND_LABEL.get(report['train']['kind'])}; test data: {KIND_LABEL.get(report['test']['kind'])}.*", "",
                 "| Metric | Value | 95% CI |", "|---|---|---|"]
        for k in ("mae", "rmse", "r2", "pearson_r", "calibration_slope", "bias"):
            lines.append(f"| {k} | {fnum(m.get(k), 3)} | {('[%s, %s]' % (fnum(cis[k][0], 3), fnum(cis[k][1], 3))) if k in cis else 'n/a'} |")
        lines += ["", f"Baseline MAE (training mean age): {fnum(report['baseline_mae'], 2)} years; skill {m['skill']:.1%}.", ""]
        lines += [f"- Warning: {w}" for w in report.get("warnings", [])]
        lines += [""] + _outcomes_md(report)
        return "\n".join(lines) + "\n"
    ds = report["dataset"]
    lines = [f"# Validation on {ds['name']}", "", f"*{KIND_LABEL.get(ds['kind'], ds['kind'])}; {ds['n_samples']} samples, {ds['n_features']} features; "
             f"{report['protocol']['splitting']}.*", ""]
    if ds["kind"] in KIND_NOTE:
        lines += [f"> {KIND_NOTE[ds['kind']]}", ""]
    lines += ["| Method | MAE (years) [95% CI] | RMSE | R² | Skill |", "|---|---|---|---|---|"]
    for m in sorted(report["models"], key=lambda k: report["models"][k]["metrics"]["mae"]["mean"]):
        mt = report["models"][m]["metrics"]
        lines.append(f"| {report['models'][m]['label']} | {_ci(mt['mae'])} | {fnum(mt['rmse']['mean'], 2)} | {fnum(mt['r2']['mean'], 3)} | "
                     f"{mt['skill']['mean']:.1%} |" if mt["skill"]["mean"] is not None else f"| {report['models'][m]['label']} | {_ci(mt['mae'])} | n/a | n/a | n/a |")
    ranked_clocks, apart_clocks, why = split_clocks(report)
    for c in ranked_clocks:
        lines.append(f"| {c['name']} (published formula) | {fnum(c['metrics']['mae'], 2)} | {fnum(c['metrics']['rmse'], 2)} | {fnum(c['metrics']['r2'], 3)} | n/a |")
    lines += ["", f"Best model: **{report['models'][report['best_model']]['label']}**. All figures are out-of-fold; bootstrap intervals describe the evaluation "
              "set only and are optimistic about retraining variance.", ""]
    if apart_clocks:
        lines += ["Reference formulas, not ranked against the trained models:", ""]
        lines += [f"- {c['name']}: MAE {fnum(c['metrics']['mae'], 2)} years, r {fnum(c['metrics']['pearson_r'], 3)}. Not ranked because {why(c)}." for c in apart_clocks]
        lines.append("")
    nested = report.get("nested_selection") or {}
    if nested.get("metrics"):
        lines += [f"Nested selection (model chosen inside every training fold): MAE {_ci(nested['metrics']['mae'])} years; "
                  f"difference from the best model {_signed(nested['optimism_mae'])}.", ""]
    lines += _outcomes_md(report)
    sub = report.get("subgroups") or {}
    for col in sub.get("columns", []):
        lines += [f"## {col['title']} ({sub['label']})", "", "| Group | n | MAE [95% CI] | Age-adjusted gap |", "|---|---|---|---|"]
        lines += [f"| {_md(r['level'])} | {r['n']} | {_est(r.get('mae'), r.get('mae_ci95'))} | {_est(r.get('gap_mean'), None, signed=True)} |"
                  for r in col["levels"]]
        lines.append("")
    return "\n".join(lines) + "\n"
