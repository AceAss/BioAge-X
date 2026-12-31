"""Small, dependency-free SVG charts for the printable report.

Design rules (shared with the web app, see docs/DESIGN.md): hairline solid gridlines, 2 px lines, bars at most
24 px thick with a 4 px rounded data end, a surface-coloured ring around dots, selective direct labels, text in
ink tokens (never in a series colour), and a legend whenever there are two or more kinds of mark. Colours are CSS
variables from ``assets/tokens.css`` so the same SVG works in light, dark and print.
"""

from __future__ import annotations

import html
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats as sps

PLOT_CSS = """
.plot{width:100%;height:auto;display:block;overflow:visible}
.plot text{font-family:var(--sans);font-size:12px;fill:var(--ink-3)}
.plot .t-ink{fill:var(--ink)}
.plot .t-2{fill:var(--ink-2)}
.plot .t-b{font-weight:600}
.plot .halo{paint-order:stroke;stroke:var(--page);stroke-width:4px;stroke-linejoin:round}
.plot .grid{stroke:var(--rule);stroke-width:1;fill:none}
.plot .axis{stroke:var(--rule-2);stroke-width:1;fill:none}
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def fnum(x, d: int = 1) -> str:
    try:
        return "n/a" if x is None or not math.isfinite(float(x)) else f"{round(float(x), d) + 0.0:.{d}f}"   # never "-0.00"
    except (TypeError, ValueError):
        return "n/a"


def nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step - 1e-9) * step
    out, v = [], start
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _lin(d0: float, d1: float, r0: float, r1: float):
    span = (d1 - d0) or 1.0
    return lambda v: r0 + (v - d0) / span * (r1 - r0)


def _tick_label(v: float) -> str:
    return f"{v:g}" if abs(v) < 1e4 else f"{v / 1000:g}K"


def _svg(width: int, height: int, label: str, body: Sequence[str], max_width: Optional[int] = None) -> str:
    style = f' style="max-width:{max_width}px"' if max_width else ""
    return (f'<svg class="plot" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(label)}"{style} '
            f'xmlns="http://www.w3.org/2000/svg">' + "".join(body) + "</svg>")


def _round_top(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    r = min(r, w / 2, max(h, 0.0))
    if h <= 0:
        return ""
    return (f"M{x:.2f},{y + h:.2f}L{x:.2f},{y + r:.2f}Q{x:.2f},{y:.2f} {x + r:.2f},{y:.2f}"
            f"L{x + w - r:.2f},{y:.2f}Q{x + w:.2f},{y:.2f} {x + w:.2f},{y + r:.2f}L{x + w:.2f},{y + h:.2f}Z")


def _round_right(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    r = min(r, h / 2, max(w, 0.0))
    if w <= 0:
        return ""
    return (f"M{x:.2f},{y:.2f}L{x + w - r:.2f},{y:.2f}Q{x + w:.2f},{y:.2f} {x + w:.2f},{y + r:.2f}"
            f"L{x + w:.2f},{y + h - r:.2f}Q{x + w:.2f},{y + h:.2f} {x + w - r:.2f},{y + h:.2f}L{x:.2f},{y + h:.2f}Z")


def _legend_item(x: float, y: float, kind: str, colour: str, text: str) -> str:
    if kind == "dot":
        key = f'<circle cx="{x + 5}" cy="{y}" r="4.5" fill="{colour}"/>'
    elif kind == "bar":
        key = f'<rect x="{x}" y="{y - 5}" width="10" height="10" rx="2" fill="{colour}"/>'
    else:
        key = f'<line x1="{x}" x2="{x + 14}" y1="{y}" y2="{y}" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
    off = 18 if kind == "line" else 15
    return key + f'<text x="{x + off}" y="{y + 4}" class="t-2 halo">{esc(text)}</text>'


# --------------------------------------------------------------------------------------------------- scatter
def scatter_pred_vs_age(y, pred, *, max_points: int = 1200, seed: int = 0, title: str = "Predicted versus chronological age") -> str:
    y, p = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    W, H, ml, mr, mt, mb = 640, 480, 54, 16, 14, 48
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    pad = 0.04 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    sx, sy = _lin(lo, hi, ml, W - mr), _lin(lo, hi, H - mb, mt)
    ticks = nice_ticks(lo, hi, 6)
    body: List[str] = []
    for t in ticks:
        body.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                    f'<line class="grid" y1="{mt}" y2="{H - mb}" x1="{sx(t):.1f}" x2="{sx(t):.1f}"/>')
        body.append(f'<text x="{ml - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_tick_label(t)}</text>'
                    f'<text x="{sx(t):.1f}" y="{H - mb + 18}" text-anchor="middle">{_tick_label(t)}</text>')
    body.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{H - mb}" y2="{H - mb}"/>')
    body.append(f'<text x="{(ml + W - mr) / 2:.0f}" y="{H - 8}" text-anchor="middle" class="t-2">Chronological age (years)</text>')
    body.append(f'<text transform="translate(14 {(mt + H - mb) / 2:.0f}) rotate(-90)" text-anchor="middle" class="t-2">Predicted age (years)</text>')
    body.append(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" stroke="var(--control)" stroke-width="1.5"/>')
    idx = np.arange(y.size)
    if y.size > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(y.size, max_points, replace=False))
    body.append('<g fill="var(--s1)" fill-opacity="0.42">' + "".join(
        f'<circle cx="{sx(y[i]):.1f}" cy="{sy(p[i]):.1f}" r="3"/>' for i in idx) + "</g>")
    slope = None
    if y.size > 2 and np.ptp(y) > 0 and np.ptp(p) > 0:
        lr = sps.linregress(y, p)
        slope = float(lr.slope)
        x0, x1 = float(y.min()), float(y.max())
        body.append(f'<line x1="{sx(x0):.1f}" y1="{sy(lr.intercept + lr.slope * x0):.1f}" x2="{sx(x1):.1f}" '
                    f'y2="{sy(lr.intercept + lr.slope * x1):.1f}" stroke="var(--ink)" stroke-width="2" stroke-linecap="round"/>')
    ly = mt + 14
    body.append(_legend_item(ml + 10, ly, "dot", "var(--s1)", "Sample (out-of-fold prediction)"))
    body.append(_legend_item(ml + 10, ly + 20, "line", "var(--control)", "Perfect prediction"))
    if slope is not None:
        body.append(_legend_item(ml + 10, ly + 40, "line", "var(--ink)", f"Fitted line, slope {slope:.2f}"))
    shown = f" ({idx.size} of {y.size} points drawn)" if idx.size < y.size else ""
    return _svg(W, H, f"{title}: {y.size} samples{shown}", body, max_width=640)


# ---------------------------------------------------------------------------------------------------- forest
def forest(rows: Sequence[Dict], *, baseline: Optional[float] = None, xlabel: str = "Mean absolute error (years)",
           title: str = "Mean absolute error by method") -> str:
    """Dot-and-whisker plot. rows: {label, value, lo, hi, kind in {'best','model','clock'}}."""
    W, ml, mr, mt = 720, 196, 150, 30
    pitch = 32
    H = mt + pitch * len(rows) + 62
    vmax = max([r["value"] for r in rows] + [r.get("hi") or 0 for r in rows] + [baseline or 0]) * 1.06
    sx = _lin(0, vmax, ml, W - mr)
    body: List[str] = []
    for t in nice_ticks(0, vmax, 6):
        body.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{mt - 6}" y2="{H - 58}"/>'
                    f'<text x="{sx(t):.1f}" y="{H - 40}" text-anchor="middle">{_tick_label(t)}</text>')
    body.append(f'<text x="{(ml + W - mr) / 2:.0f}" y="{H - 22}" text-anchor="middle" class="t-2">{esc(xlabel)}</text>')
    body.append(f'<text x="{W - mr + 14}" y="{mt - 12}" class="t-2">MAE [95% CI]</text>')
    if baseline is not None:
        bx = sx(baseline)
        body.append(f'<line x1="{bx:.1f}" x2="{bx:.1f}" y1="{mt - 6}" y2="{H - 58}" stroke="var(--base)" stroke-width="2"/>'
                    f'<text x="{bx:.1f}" y="{mt - 12}" text-anchor="middle" class="t-2">Mean-age baseline {fnum(baseline)}</text>')
    colour = {"best": "var(--s1)", "model": "var(--s1)", "clock": "var(--s2)"}
    for i, r in enumerate(rows):
        cy = mt + pitch * i + pitch / 2
        c = colour.get(r.get("kind", "model"), "var(--s1)")
        weight = " t-b t-ink" if r.get("kind") == "best" else " t-ink"
        body.append(f'<text x="{ml - 12}" y="{cy + 4:.1f}" text-anchor="end" class="{weight.strip()}">{esc(r["label"])}</text>')
        lo, hi = r.get("lo"), r.get("hi")
        if lo is not None and hi is not None:
            body.append(f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{c}" stroke-width="2" stroke-linecap="round"/>')
        body.append(f'<circle cx="{sx(r["value"]):.1f}" cy="{cy:.1f}" r="{5.5 if r.get("kind") == "best" else 4.5}" fill="{c}" stroke="var(--page)" stroke-width="2"/>')
        txt = fnum(r["value"]) + (f"  [{fnum(lo)}, {fnum(hi)}]" if lo is not None and hi is not None else "")
        body.append(f'<text x="{W - mr + 14}" y="{cy + 4:.1f}" class="t-2" style="font-variant-numeric:tabular-nums">{txt}</text>')
    ly = H - 8
    items = [("dot", "var(--s1)", "Trained model"), ("dot", "var(--s2)", "Published formula"), ("line", "var(--base)", "Mean-age baseline")]
    x = ml
    for kind, col, text in items:
        if (text.startswith("Published") and not any(r.get("kind") == "clock" for r in rows)) or (text.startswith("Mean") and baseline is None):
            continue
        body.append(_legend_item(x, ly, kind, col, text))
        x += 30 + 6.6 * len(text)
    return _svg(W, H + 6, title, body)


# -------------------------------------------------------------------------------------------------- columns
def columns(rows: Sequence[Dict], *, ylabel: str = "Mean absolute error (years)", title: str = "Error by age band") -> str:
    """rows: {label, value or None, n}. Columns are at most 24 px wide with a rounded top."""
    W, H, ml, mr, mt, mb = 720, 300, 56, 16, 22, 56
    vmax = max([r["value"] for r in rows if r.get("value") is not None] + [1.0]) * 1.18
    sy = _lin(0, vmax, H - mb, mt)
    slot = (W - ml - mr) / max(1, len(rows))
    body: List[str] = []
    for t in nice_ticks(0, vmax, 5):
        body.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                    f'<text x="{ml - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_tick_label(t)}</text>')
    body.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{H - mb}" y2="{H - mb}"/>')
    body.append(f'<text transform="translate(14 {(mt + H - mb) / 2:.0f}) rotate(-90)" text-anchor="middle" class="t-2">{esc(ylabel)}</text>')
    for i, r in enumerate(rows):
        cx = ml + slot * (i + 0.5)
        bw = min(24.0, slot * 0.5)
        if r.get("value") is not None:
            top = sy(r["value"])
            body.append(f'<path d="{_round_top(cx - bw / 2, top, bw, (H - mb) - top)}" fill="var(--s1)"/>'
                        f'<text x="{cx:.1f}" y="{top - 6:.1f}" text-anchor="middle" class="t-ink">{fnum(r["value"])}</text>')
        body.append(f'<text x="{cx:.1f}" y="{H - mb + 18}" text-anchor="middle" class="t-ink">{esc(r["label"])}</text>'
                    f'<text x="{cx:.1f}" y="{H - mb + 34}" text-anchor="middle">{"n=" + str(r["n"]) if r.get("value") is not None else "n=" + str(r["n"]) + " (too few)"}</text>')
    return _svg(W, H, title, body)


# ------------------------------------------------------------------------------------------------ histogram
def histogram(values, *, bins: int = 16, xlabel: str = "Residual age acceleration (years)",
              title: str = "Distribution of residual age acceleration") -> str:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    W, H, ml, mr, mt, mb = 720, 260, 56, 16, 18, 48
    counts, edges = np.histogram(v, bins=bins)
    sx, sy = _lin(edges[0], edges[-1], ml, W - mr), _lin(0, max(counts.max(), 1) * 1.1, H - mb, mt)
    body: List[str] = []
    for t in nice_ticks(0, counts.max() * 1.1, 4):
        body.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                    f'<text x="{ml - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_tick_label(t)}</text>')
    for c, a, b in zip(counts, edges[:-1], edges[1:]):
        if c:
            x, w = sx(a) + 1, max(0.5, sx(b) - sx(a) - 2)
            body.append(f'<path d="{_round_top(x, sy(c), w, (H - mb) - sy(c))}" fill="var(--s1)"/>')
    body.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{H - mb}" y2="{H - mb}"/>')
    for t in nice_ticks(edges[0], edges[-1], 7):
        body.append(f'<text x="{sx(t):.1f}" y="{H - mb + 18}" text-anchor="middle">{_tick_label(t)}</text>')
    if edges[0] < 0 < edges[-1]:
        body.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{mt}" y2="{H - mb}" stroke="var(--ink-2)" stroke-width="1"/>')
    body.append(f'<text x="{(ml + W - mr) / 2:.0f}" y="{H - 8}" text-anchor="middle" class="t-2">{esc(xlabel)}</text>')
    body.append(f'<text transform="translate(14 {(mt + H - mb) / 2:.0f}) rotate(-90)" text-anchor="middle" class="t-2">Samples</text>')
    body.append(f'<text x="{W - mr}" y="{mt + 6}" text-anchor="end" class="t-2">SD {fnum(np.std(v, ddof=1))} years, n = {v.size}</text>')
    return _svg(W, H, title, body)


# ---------------------------------------------------------------------------------------------------- hbars
def hbars(rows: Sequence[Dict], *, xlabel: str, title: str, decimals: int = 2, label_w: int = 200) -> str:
    """Horizontal bars. rows: {label, value}. Values are drawn from zero; the value is printed at the tip."""
    W, mr, mt, pitch = 720, 70, 8, 26
    H = mt + pitch * len(rows) + 46
    vmax = max([r["value"] for r in rows] + [1e-9]) * 1.12
    sx = _lin(0, vmax, label_w, W - mr)
    body: List[str] = []
    for t in nice_ticks(0, vmax, 5):
        body.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{mt}" y2="{H - 40}"/>'
                    f'<text x="{sx(t):.1f}" y="{H - 24}" text-anchor="middle">{_tick_label(t)}</text>')
    body.append(f'<text x="{(label_w + W - mr) / 2:.0f}" y="{H - 6}" text-anchor="middle" class="t-2">{esc(xlabel)}</text>')
    for i, r in enumerate(rows):
        cy = mt + pitch * i + pitch / 2
        w = max(sx(r["value"]) - label_w, 0)
        body.append(f'<text x="{label_w - 10}" y="{cy + 4:.1f}" text-anchor="end" class="t-ink">{esc(r["label"])}</text>'
                    f'<path d="{_round_right(label_w, cy - 7, w, 14)}" fill="var(--s1)"/>'
                    f'<text x="{label_w + w + 8:.1f}" y="{cy + 4:.1f}" class="t-2">{fnum(r["value"], decimals)}</text>')
    return _svg(W, H, title, body)


# --------------------------------------------------------------------------------------------- hazard ratios
_HR_TICKS = (1.0, 0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0)   # 1 first: always drawn


def hazard_forest(rows: Sequence[Dict], *, title: str = "Hazard ratio of death per standard deviation of age gap") -> str:
    """Hazard ratios with 95% intervals on a log axis, with a line at 1. rows: {label, value, lo, hi, kind}."""
    W, ml, mr, mt, pitch = 720, 196, 130, 30, 32
    H = mt + pitch * len(rows) + 62
    lo = min([r["lo"] for r in rows] + [1.0]) / 1.08
    hi = max([r["hi"] for r in rows] + [1.0]) * 1.08
    lo, hi = max(lo, 0.1), min(hi, 10.0)          # an interval wider than this is drawn to the edge; the numbers are beside it
    sx = _lin(math.log(lo), math.log(hi), ml, W - mr)
    x = lambda v: sx(math.log(min(max(v, lo), hi)))
    body: List[str] = []
    ticks: List[float] = []
    for t in _HR_TICKS:
        if lo <= t <= hi and all(abs(x(t) - x(u)) >= 34 for u in ticks):   # a tick is added only where its label has room
            ticks.append(t)
    for t in ticks:
        body.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt - 6}" y2="{H - 58}"/>'
                    f'<text x="{x(t):.1f}" y="{H - 40}" text-anchor="middle">{t:g}</text>')
    body.append(f'<line x1="{x(1.0):.1f}" x2="{x(1.0):.1f}" y1="{mt - 6}" y2="{H - 58}" stroke="var(--base)" stroke-width="2"/>'
                f'<text x="{x(1.0):.1f}" y="{mt - 12}" text-anchor="middle" class="t-2">No association</text>')
    body.append(f'<text x="{(ml + W - mr) / 2:.0f}" y="{H - 22}" text-anchor="middle" class="t-2">Hazard ratio per SD of age gap (log scale)</text>')
    body.append(f'<text x="{W - mr + 14}" y="{mt - 12}" class="t-2">HR [95% CI]</text>')
    colour = {"best": "var(--s1)", "model": "var(--s1)", "clock": "var(--s2)"}
    for i, r in enumerate(rows):
        cy = mt + pitch * i + pitch / 2
        c = colour.get(r.get("kind", "model"), "var(--s1)")
        weight = "t-b t-ink" if r.get("kind") == "best" else "t-ink"
        body.append(f'<text x="{ml - 12}" y="{cy + 4:.1f}" text-anchor="end" class="{weight}">{esc(r["label"])}</text>')
        body.append(f'<line x1="{x(r["lo"]):.1f}" x2="{x(r["hi"]):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{c}" stroke-width="2" stroke-linecap="round"/>')
        body.append(f'<circle cx="{x(r["value"]):.1f}" cy="{cy:.1f}" r="{5.5 if r.get("kind") == "best" else 4.5}" fill="{c}" stroke="var(--page)" stroke-width="2"/>')
        body.append(f'<text x="{W - mr + 14}" y="{cy + 4:.1f}" class="t-2" style="font-variant-numeric:tabular-nums">'
                    f'{fnum(r["value"], 2)}  [{fnum(r["lo"], 2)}, {fnum(r["hi"], 2)}]</text>')
    ly, lx = H - 8, ml
    for kind, col, text in (("dot", "var(--s1)", "Trained model"), ("dot", "var(--s2)", "Published formula")):
        if text.startswith("Published") and not any(r.get("kind") == "clock" for r in rows):
            continue
        body.append(_legend_item(lx, ly, kind, col, text))
        lx += 30 + 6.6 * len(text)
    return _svg(W, H + 6, title, body)
