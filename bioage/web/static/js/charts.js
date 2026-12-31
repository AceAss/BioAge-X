// SVG charts, drawn from JSON with plain DOM calls. Same design rules as the printable report:
// hairline grid, 2 px lines, columns/bars <= 24 px with a 4 px rounded data end, a surface ring around dots,
// selective direct labels, text in ink tokens, a legend whenever there are two kinds of mark, and a table twin
// (see figure()). Colours are CSS variables, so charts follow the light/dark theme.
import { h, fmt } from "./dom.js";

const NS = "http://www.w3.org/2000/svg";

export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null && v !== false) el.setAttribute(k, v);
  for (const k of kids.flat(Infinity)) if (k != null && k !== false) el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return el;
}

const lin = (d0, d1, r0, r1) => { const span = (d1 - d0) || 1; return (v) => r0 + ((v - d0) / span) * (r1 - r0); };
const tl = (v) => (Math.abs(v) < 1e4 ? String(+v.toFixed(6)) : `${v / 1000}K`);
const f1 = (v) => (Number.isFinite(v) ? v.toFixed(1) : "n/a");

// One SVG unit equals one CSS pixel at the width of the column a chart sits in, so 12 px type stays 12 px on a phone as on a
// desktop. Below NARROW the charts switch to layouts with wrapped labels and fewer columns instead of shrinking.
const NARROW = 560;
const CH = 6.3; // average glyph width at 12 px, used to wrap and fit labels
function colWidth(max = 720) {
  const m = document.querySelector("main");
  const w = m && m.clientWidth > 0 ? m.clientWidth - 48 : max;
  return Math.max(272, Math.min(max, Math.round(w)));
}
const fitN = (px) => Math.max(8, Math.floor(px / CH));
function wrap(text, n) {
  const out = []; let cur = "";
  for (const w of String(text).split(/\s+/)) {
    if (cur && (cur + " " + w).length > n) { out.push(cur); cur = w; } else cur = cur ? `${cur} ${w}` : w;
  }
  if (cur) out.push(cur);
  return out.length ? out : [""];
}
// One <text> of 1 to 3 lines, centred on cy (14 px line height).
function lines(ls, x, cy, anchor, cls) {
  const n = ls.length;
  return s("text", { x, y: cy + 4 - (n - 1) * 7, "text-anchor": anchor, class: cls }, ls.map((ln, i) => s("tspan", { x, dy: i === 0 ? 0 : 14 }, ln)));
}

export function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / Math.max(1, n), mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function root(w, hgt, label, kids, maxWidth) {
  const el = s("svg", { class: "plot", viewBox: `0 0 ${w} ${hgt}`, role: "img", "aria-label": label }, kids);
  if (maxWidth) el.style.maxWidth = `${maxWidth}px`;
  return el;
}

const roundTop = (x, y, w, hh, r = 4) => { r = Math.min(r, w / 2, Math.max(hh, 0)); return hh <= 0 ? "" : `M${x},${y + hh}L${x},${y + r}Q${x},${y} ${x + r},${y}L${x + w - r},${y}Q${x + w},${y} ${x + w},${y + r}L${x + w},${y + hh}Z`; };
const roundRight = (x, y, w, hh, r = 4) => { r = Math.min(r, hh / 2, Math.max(w, 0)); return w <= 0 ? "" : `M${x},${y}L${x + w - r},${y}Q${x + w},${y} ${x + w},${y + r}L${x + w},${y + hh - r}Q${x + w},${y + hh} ${x + w - r},${y + hh}L${x},${y + hh}Z`; };
const roundLeft = (x, y, w, hh, r = 4) => { r = Math.min(r, hh / 2, Math.max(w, 0)); return w <= 0 ? "" : `M${x + w},${y}L${x + r},${y}Q${x},${y} ${x},${y + r}L${x},${y + hh - r}Q${x},${y + hh} ${x + r},${y + hh}L${x + w},${y + hh}Z`; };

// ------------------------------------------------------------------------------------------ tooltip
let tipEl = null;
function tip() {
  if (!tipEl) { tipEl = h("div", { class: "tooltip", role: "tooltip" }); document.body.append(tipEl); }
  return tipEl;
}
function placeTip(x, y) {
  const t = tip(), pad = 14;
  t.style.display = "block";
  const w = t.offsetWidth, hh = t.offsetHeight;
  t.style.left = `${Math.max(8, Math.min(x + pad, window.innerWidth - w - 8))}px`;
  t.style.top = `${y + pad + hh > window.innerHeight ? Math.max(8, y - hh - pad) : y + pad}px`;
}
export function showTip(lines, x, y) {
  const t = tip();
  t.replaceChildren(...lines.map((ln, i) => h("div", null, i === 0 ? h("b", null, ln) : ln)));
  placeTip(x, y);
}
export const hideTip = () => { if (tipEl) tipEl.style.display = "none"; };
export function attachTip(el, lines) {
  el.addEventListener("pointermove", (e) => showTip(lines, e.clientX, e.clientY));
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); showTip(lines, r.left + r.width / 2, r.top + r.height / 2); });
  el.addEventListener("blur", hideTip);
  el.setAttribute("tabindex", "0");
  return el;
}

function legendItem(x, y, kind, colour, text) {
  const key = kind === "dot" ? s("circle", { cx: x + 5, cy: y, r: 4.5, fill: colour })
    : kind === "bar" ? s("rect", { x, y: y - 5, width: 10, height: 10, rx: 2, fill: colour })
    : s("line", { x1: x, x2: x + 14, y1: y, y2: y, stroke: colour, "stroke-width": 2, "stroke-linecap": "round" });
  return [key, s("text", { x: x + (kind === "line" ? 18 : 15), y: y + 4, class: "t-2 halo" }, text)];
}

// ------------------------------------------------------------------------------------------- figure
export function figure(num, chart, caption, twin, twinLabel = "Show the data behind this figure") {
  return h("figure", null, chart,
    h("figcaption", null, h("b", null, `Figure ${num}. `), caption),
    twin ? h("details", null, h("summary", null, twinLabel), twin) : null);
}

// -------------------------------------------------------------------------------------- error ruler
export function errorRuler({ label, mae, lo, hi, baseline }) {
  const W = colWidth(), nar = W < NARROW;
  const ml = nar ? 112 : 200, mr = nar ? 80 : 120, mt = 6, pitch = nar ? 50 : 46, H = mt + pitch * 2 + 52;
  const vmax = Math.max(baseline, hi ?? mae, mae) * 1.08, sx = lin(0, vmax, ml, W - mr);
  const kids = [];
  for (const t of niceTicks(0, vmax, nar ? 4 : 6)) kids.push(s("line", { class: "grid", x1: sx(t), x2: sx(t), y1: mt, y2: H - 46 }), s("text", { x: sx(t), y: H - 28, "text-anchor": "middle" }, tl(t)));
  kids.push(s("text", { x: (ml + W - mr) / 2, y: H - 8, "text-anchor": "middle", class: "t-2" }, nar ? "Typical error, years (lower is better)" : "Mean absolute error, in years of age (lower is better)"));
  const rows = [{ name: "Guess the average age", v: baseline, c: "var(--base)", b: false }, { name: label, v: mae, c: "var(--s1)", b: true, lo, hi }];
  rows.forEach((r, i) => {
    const cy = mt + pitch * i + pitch / 2;
    const bar = s("path", { d: roundRight(ml, cy - 12, sx(r.v) - ml, 24), fill: r.c, class: "grow" });
    kids.push(lines(nar ? wrap(r.name, fitN(ml - 10)) : [r.name], ml - 10, cy, "end", `t-ink${r.b ? " t-b" : ""}`), bar,
      s("text", { x: Math.max(sx(r.v), r.hi != null ? sx(r.hi) : 0) + 14, y: cy + 4, class: "t-ink t-b" }, `${f1(r.v)} years`));
    if (r.lo != null && r.hi != null) {
      kids.push(s("g", { stroke: "var(--ink)", "stroke-width": 2, "stroke-linecap": "round" }, s("line", { x1: sx(r.lo), x2: sx(r.hi), y1: cy, y2: cy }),
        s("line", { x1: sx(r.lo), x2: sx(r.lo), y1: cy - 6, y2: cy + 6 }), s("line", { x1: sx(r.hi), x2: sx(r.hi), y1: cy - 6, y2: cy + 6 })));
    }
    const hit = s("rect", { class: "hit", x: ml, y: cy - pitch / 2 + 4, width: W - ml, height: pitch - 8 });
    attachTip(hit, r.lo != null ? [r.name, `Typical error ${f1(r.v)} years`, `95% interval ${f1(r.lo)} to ${f1(r.hi)}`] : [r.name, `Typical error ${f1(r.v)} years`]);
    kids.push(hit);
  });
  return root(W, H, `Typical error: ${label} ${f1(mae)} years, guessing the average age ${f1(baseline)} years`, kids);
}

// ----------------------------------------------------------------------------------------------- forest
export function forest(rows, baseline) {
  const W = colWidth(), nar = W < NARROW;
  const ml = nar ? 120 : 196, mr = nar ? 44 : 150, mt = 30, pitch = nar ? 40 : 32;
  // Legend items wrap onto another line when they would pass the right edge.
  const items = [["dot", "var(--s1)", "Trained model", true], ["dot", "var(--s2)", "Published formula", rows.some((r) => r.kind === "clock")], ["line", "var(--base)", "Mean-age baseline", baseline != null]].filter((it) => it[3]);
  const lx0 = nar ? 4 : ml, placed = []; let lx = lx0, ln = 0;
  for (const it of items) { const w = 30 + 6.6 * it[2].length; if (lx > lx0 && lx + w > W - 4) { lx = lx0; ln++; } placed.push([lx, ln, it]); lx += w; }
  const Hb = mt + pitch * rows.length + 62, H = Hb + 18 * ln;
  const vmax = Math.max(...rows.map((r) => Math.max(r.value, r.hi ?? 0)), baseline ?? 0) * 1.06, sx = lin(0, vmax, ml, W - mr);
  const kids = [];
  for (const t of niceTicks(0, vmax, nar ? 4 : 6)) kids.push(s("line", { class: "grid", x1: sx(t), x2: sx(t), y1: mt - 6, y2: Hb - 58 }), s("text", { x: sx(t), y: Hb - 40, "text-anchor": "middle" }, tl(t)));
  kids.push(s("text", { x: (ml + W - mr) / 2, y: Hb - 22, "text-anchor": "middle", class: "t-2" }, "Mean absolute error (years)"));
  if (!nar) kids.push(s("text", { x: W - mr + 14, y: mt - 12, class: "t-2" }, "MAE [95% CI]"));
  if (baseline != null) kids.push(s("line", { x1: sx(baseline), x2: sx(baseline), y1: mt - 6, y2: Hb - 58, stroke: "var(--base)", "stroke-width": 2 }), s("text", { x: sx(baseline) - 6, y: mt - 12, "text-anchor": "end", class: "t-2 halo" }, `Mean-age baseline ${f1(baseline)}`));
  const colour = { best: "var(--s1)", model: "var(--s1)", clock: "var(--s2)" };
  rows.forEach((r, i) => {
    const cy = mt + pitch * i + pitch / 2, c = colour[r.kind] || "var(--s1)";
    kids.push(lines(nar ? wrap(r.label, fitN(ml - 12)) : [r.label], ml - 12, cy, "end", `t-ink${r.kind === "best" ? " t-b" : ""}`));
    if (r.lo != null && r.hi != null) kids.push(s("line", { x1: sx(r.lo), x2: sx(r.hi), y1: cy, y2: cy, stroke: c, "stroke-width": 2, "stroke-linecap": "round" }));
    kids.push(s("circle", { cx: sx(r.value), cy, r: r.kind === "best" ? 5.5 : 4.5, fill: c, stroke: "var(--page)", "stroke-width": 2 }),
      s("text", { x: W - mr + (nar ? 8 : 14), y: cy + 4, class: "t-2", style: "font-variant-numeric:tabular-nums" }, f1(r.value) + (!nar && r.lo != null ? `  [${f1(r.lo)}, ${f1(r.hi)}]` : "")));
    const hit = s("rect", { class: "hit", x: 0, y: cy - pitch / 2, width: W, height: pitch });
    attachTip(hit, [r.label, `MAE ${fmt.num(r.value, 2)} years`, ...(r.lo != null ? [`95% interval ${fmt.num(r.lo, 2)} to ${fmt.num(r.hi, 2)}`] : []), ...(r.tip || [])]);
    kids.push(hit);
  });
  for (const [x, line, [kind, col, text]] of placed) kids.push(legendItem(x, Hb - 8 + 18 * line, kind, col, text));
  return root(W, H + 6, "Mean absolute error by method, with 95% intervals", kids);
}

// ----------------------------------------------------------------------------------------- hazard ratios
const HR_TICKS = [1, 0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10];   // the same list as the printable report
// Hazard ratios with 95% intervals on a log scale, with a line at 1 (no association). 1 is always a tick; the rest
// are added only where their labels have room.
export function hazardForest(rows) {
  const W = colWidth(), nar = W < NARROW;
  const ml = nar ? 120 : 196, mr = nar ? 44 : 150, mt = 30, pitch = nar ? 40 : 32;
  const items = [["dot", "var(--s1)", "Trained model", rows.some((r) => r.kind !== "clock")], ["dot", "var(--s2)", "Published formula", rows.some((r) => r.kind === "clock")]].filter((it) => it[3]);
  const lx0 = nar ? 4 : ml, placed = []; let lx = lx0, ln = 0;
  for (const it of items) { const w = 30 + 6.6 * it[2].length; if (lx > lx0 && lx + w > W - 4) { lx = lx0; ln++; } placed.push([lx, ln, it]); lx += w; }
  const xl = nar ? wrap("Hazard ratio per SD of age gap (log scale)", fitN(W - 16)) : ["Hazard ratio per SD of age gap (log scale)"];
  const Hb = mt + pitch * rows.length + 62 + 14 * (xl.length - 1), H = Hb + 18 * ln;
  const lo = Math.max(0.1, Math.min(1, ...rows.map((r) => r.lo)) / 1.08), hi = Math.min(10, Math.max(1, ...rows.map((r) => r.hi)) * 1.08);
  const scale = lin(Math.log(lo), Math.log(hi), ml, W - mr), sx = (v) => scale(Math.log(Math.min(Math.max(v, lo), hi)));
  const ticks = [], kids = [], axisY = Hb - 58 - 14 * (xl.length - 1);
  for (const t of HR_TICKS) if (t >= lo && t <= hi && ticks.every((u) => Math.abs(sx(t) - sx(u)) >= 34)) ticks.push(t);
  for (const t of ticks) kids.push(s("line", { class: "grid", x1: sx(t), x2: sx(t), y1: mt - 6, y2: axisY }), s("text", { x: sx(t), y: axisY + 18, "text-anchor": "middle" }, String(t)));
  kids.push(s("line", { x1: sx(1), x2: sx(1), y1: mt - 6, y2: axisY, stroke: "var(--base)", "stroke-width": 2 }), s("text", { x: sx(1), y: mt - 12, "text-anchor": "middle", class: "t-2 halo" }, "No association"));
  xl.forEach((line, k) => kids.push(s("text", { x: nar ? W / 2 : (ml + W - mr) / 2, y: axisY + 36 + 14 * k, "text-anchor": "middle", class: "t-2" }, line)));
  if (!nar) kids.push(s("text", { x: W - mr + 14, y: mt - 12, class: "t-2" }, "HR [95% CI]"));
  const colour = { best: "var(--s1)", model: "var(--s1)", clock: "var(--s2)" };
  rows.forEach((r, i) => {
    const cy = mt + pitch * i + pitch / 2, c = colour[r.kind] || "var(--s1)";
    kids.push(lines(nar ? wrap(r.label, fitN(ml - 12)) : [r.label], ml - 12, cy, "end", `t-ink${r.kind === "best" ? " t-b" : ""}`),
      s("line", { x1: sx(r.lo), x2: sx(r.hi), y1: cy, y2: cy, stroke: c, "stroke-width": 2, "stroke-linecap": "round" }),
      s("circle", { cx: sx(r.value), cy, r: r.kind === "best" ? 5.5 : 4.5, fill: c, stroke: "var(--page)", "stroke-width": 2 }),
      s("text", { x: W - mr + (nar ? 8 : 14), y: cy + 4, class: "t-2", style: "font-variant-numeric:tabular-nums" }, fmt.num(r.value, 2) + (nar ? "" : `  [${fmt.num(r.lo, 2)}, ${fmt.num(r.hi, 2)}]`)));
    const hit = s("rect", { class: "hit", x: 0, y: cy - pitch / 2, width: W, height: pitch });
    attachTip(hit, [r.label, `Hazard ratio ${fmt.num(r.value, 2)} per SD`, `95% interval ${fmt.num(r.lo, 2)} to ${fmt.num(r.hi, 2)}`, ...(r.tip || [])]);
    kids.push(hit);
  });
  if (items.length > 1) for (const [x, line, [kind, col, text]] of placed) kids.push(legendItem(x, Hb - 8 + 18 * line, kind, col, text));
  return root(W, H + 6, "Hazard ratio of death per standard deviation of age gap, with 95% intervals", kids);
}

// ---------------------------------------------------------------------------------------------- scatter
export function scatter(y, p, { sampleIds = null, pointLabel = "Sample (out-of-fold prediction)" } = {}) {
  const W = colWidth(640), nar = W < NARROW;
  const H = nar ? Math.round(W * 0.95) : 480, ml = nar ? 40 : 54, mr = nar ? 10 : 16, mt = 14, mb = nar ? 44 : 48;
  const idx = []; for (let i = 0; i < y.length; i++) if (Number.isFinite(y[i]) && Number.isFinite(p[i])) idx.push(i);
  const ys = idx.map((i) => y[i]), ps = idx.map((i) => p[i]);
  let lo = Math.min(...ys, ...ps), hi = Math.max(...ys, ...ps); const pad = 0.04 * ((hi - lo) || 1); lo -= pad; hi += pad;
  const sx = lin(lo, hi, ml, W - mr), sy = lin(lo, hi, H - mb, mt), kids = [];
  for (const t of niceTicks(lo, hi, nar ? 4 : 6)) kids.push(s("line", { class: "grid", x1: ml, x2: W - mr, y1: sy(t), y2: sy(t) }), s("line", { class: "grid", y1: mt, y2: H - mb, x1: sx(t), x2: sx(t) }),
    s("text", { x: ml - 8, y: sy(t) + 4, "text-anchor": "end" }, tl(t)), s("text", { x: sx(t), y: H - mb + 18, "text-anchor": "middle" }, tl(t)));
  kids.push(s("line", { class: "axis", x1: ml, x2: W - mr, y1: H - mb, y2: H - mb }),
    s("text", { x: (ml + W - mr) / 2, y: H - 8, "text-anchor": "middle", class: "t-2" }, "Chronological age (years)"),
    s("text", { transform: `translate(${nar ? 11 : 14} ${(mt + H - mb) / 2}) rotate(-90)`, "text-anchor": "middle", class: "t-2" }, "Predicted age (years)"),
    s("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), stroke: "var(--control)", "stroke-width": 1.5 }));
  kids.push(s("g", { fill: "var(--s1)", "fill-opacity": 0.42 }, idx.map((i) => s("circle", { cx: sx(y[i]).toFixed(1), cy: sy(p[i]).toFixed(1), r: nar ? 2.6 : 3 }))));
  const n = ys.length, my = ys.reduce((a, b) => a + b, 0) / n, mp = ps.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0; for (let k = 0; k < n; k++) { sxy += (ys[k] - my) * (ps[k] - mp); sxx += (ys[k] - my) ** 2; }
  const slope = sxx > 0 ? sxy / sxx : null;
  if (slope != null) { const b = mp - slope * my, x0 = Math.min(...ys), x1 = Math.max(...ys); kids.push(s("line", { x1: sx(x0), y1: sy(b + slope * x0), x2: sx(x1), y2: sy(b + slope * x1), stroke: "var(--ink)", "stroke-width": 2, "stroke-linecap": "round" })); }
  const ly = mt + 14;
  kids.push(legendItem(ml + 10, ly, "dot", "var(--s1)", pointLabel), legendItem(ml + 10, ly + 20, "line", "var(--control)", "Perfect prediction"));
  if (slope != null) kids.push(legendItem(ml + 10, ly + 40, "line", "var(--ink)", `Fitted line, slope ${slope.toFixed(2)}`));
  const ring = s("circle", { r: 6, fill: "none", stroke: "var(--ink)", "stroke-width": 2, style: "display:none;pointer-events:none" });
  const cap = s("rect", { class: "hit", x: ml, y: mt, width: W - ml - mr, height: H - mt - mb });
  cap.addEventListener("pointermove", (e) => {
    const r = cap.ownerSVGElement.getBoundingClientRect(), k = W / r.width, mx = (e.clientX - r.left) * k, my2 = (e.clientY - r.top) * k;
    let best = -1, bd = 14 * 14;
    for (const i of idx) { const dx = sx(y[i]) - mx, dy = sy(p[i]) - my2, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best < 0) { ring.style.display = "none"; hideTip(); return; }
    ring.setAttribute("cx", sx(y[best])); ring.setAttribute("cy", sy(p[best])); ring.style.display = "block";
    showTip([sampleIds ? String(sampleIds[best]) : `Sample ${best + 1}`, `Chronological age ${f1(y[best])}`, `Predicted age ${f1(p[best])}`, `Error ${(p[best] - y[best] >= 0 ? "+" : "") + f1(p[best] - y[best])} years`], e.clientX, e.clientY);
  });
  cap.addEventListener("pointerleave", () => { ring.style.display = "none"; hideTip(); });
  kids.push(cap, ring);
  return root(W, H, `Predicted against chronological age, ${n} samples`, kids, 640);
}

// ---------------------------------------------------------------------------------------------- columns
export function columns(rows, ylabel = "Mean absolute error (years)") {
  const W = colWidth(), nar = W < NARROW;
  const H = 300, ml = nar ? 46 : 56, mr = nar ? 10 : 16, mt = 22, mb = 56;
  const vmax = Math.max(1, ...rows.filter((r) => r.value != null).map((r) => r.value)) * 1.18, sy = lin(0, vmax, H - mb, mt), slot = (W - ml - mr) / rows.length, kids = [];
  const every = slot < 36 ? 2 : 1; // skip alternate band labels rather than let them touch
  for (const t of niceTicks(0, vmax, 5)) kids.push(s("line", { class: "grid", x1: ml, x2: W - mr, y1: sy(t), y2: sy(t) }), s("text", { x: ml - 8, y: sy(t) + 4, "text-anchor": "end" }, tl(t)));
  kids.push(s("line", { class: "axis", x1: ml, x2: W - mr, y1: H - mb, y2: H - mb }), s("text", { transform: `translate(${nar ? 11 : 14} ${(mt + H - mb) / 2}) rotate(-90)`, "text-anchor": "middle", class: "t-2" }, ylabel));
  rows.forEach((r, i) => {
    const cx = ml + slot * (i + 0.5), bw = Math.min(24, slot * 0.5);
    if (r.value != null) { const top = sy(r.value); kids.push(s("path", { d: roundTop(cx - bw / 2, top, bw, H - mb - top), fill: "var(--s1)" }), s("text", { x: cx, y: top - 6, "text-anchor": "middle", class: "t-ink" }, f1(r.value))); }
    if (i % every === 0) kids.push(s("text", { x: cx, y: H - mb + 18, "text-anchor": "middle", class: "t-ink" }, r.label), s("text", { x: cx, y: H - mb + 34, "text-anchor": "middle" }, r.value != null ? `n=${r.n}` : `n=${r.n}${nar ? "" : " (too few)"}`));
    const hit = s("rect", { class: "hit", x: cx - slot / 2, y: mt, width: slot, height: H - mb - mt + 40 });
    attachTip(hit, [`Age ${r.label}`, r.value != null ? `MAE ${fmt.num(r.value, 2)} years` : "Too few samples", `${r.n} samples`, ...(r.bias != null ? [`Mean error ${r.bias >= 0 ? "+" : ""}${fmt.num(r.bias, 2)} years`] : [])]);
    kids.push(hit);
  });
  return root(W, H, "Mean absolute error by age band", kids);
}

// -------------------------------------------------------------------------------------------- histogram
export function histogram(values, bins = 16, xlabel = "Residual age acceleration (years)") {
  const W = colWidth(), nar = W < NARROW;
  const v = values.filter(Number.isFinite), H = 260, ml = nar ? 46 : 56, mr = nar ? 10 : 16, mt = 18, mb = 48;
  let a = Math.min(...v), b = Math.max(...v); if (a === b) { a -= 1; b += 1; }
  const step = (b - a) / bins, counts = new Array(bins).fill(0);
  for (const x of v) counts[Math.min(bins - 1, Math.floor((x - a) / step))]++;
  const sx = lin(a, b, ml, W - mr), sy = lin(0, Math.max(...counts, 1) * 1.1, H - mb, mt), kids = [];
  for (const t of niceTicks(0, Math.max(...counts, 1) * 1.1, 4)) kids.push(s("line", { class: "grid", x1: ml, x2: W - mr, y1: sy(t), y2: sy(t) }), s("text", { x: ml - 8, y: sy(t) + 4, "text-anchor": "end" }, tl(t)));
  counts.forEach((c, i) => {
    const x0 = a + i * step, x1 = x0 + step;
    if (c) kids.push(s("path", { d: roundTop(sx(x0) + 1, sy(c), Math.max(0.5, sx(x1) - sx(x0) - 2), H - mb - sy(c)), fill: "var(--s1)" }));
    const hit = s("rect", { class: "hit", x: sx(x0), y: mt, width: sx(x1) - sx(x0), height: H - mb - mt });
    hit.addEventListener("pointermove", (e) => showTip([`${f1(x0)} to ${f1(x1)} years`, `${c} samples`], e.clientX, e.clientY)); hit.addEventListener("pointerleave", hideTip);
    kids.push(hit);
  });
  kids.push(s("line", { class: "axis", x1: ml, x2: W - mr, y1: H - mb, y2: H - mb }));
  for (const t of niceTicks(a, b, nar ? 5 : 7)) kids.push(s("text", { x: sx(t), y: H - mb + 18, "text-anchor": "middle" }, tl(t)));
  if (a < 0 && b > 0) kids.push(s("line", { x1: sx(0), x2: sx(0), y1: mt, y2: H - mb, stroke: "var(--ink-2)", "stroke-width": 1 }));
  const mean = v.reduce((p, q) => p + q, 0) / v.length, sd = Math.sqrt(v.reduce((p, q) => p + (q - mean) ** 2, 0) / Math.max(1, v.length - 1));
  kids.push(s("text", { x: (ml + W - mr) / 2, y: H - 8, "text-anchor": "middle", class: "t-2" }, xlabel), s("text", { transform: `translate(${nar ? 11 : 14} ${(mt + H - mb) / 2}) rotate(-90)`, "text-anchor": "middle", class: "t-2" }, "Samples"),
    s("text", { x: W - mr, y: mt + 6, "text-anchor": "end", class: "t-2" }, `SD ${f1(sd)} years, n = ${v.length}`));
  return root(W, H, "Distribution of residual age acceleration", kids);
}

// ------------------------------------------------------------------------------------------------ hbars
export function hbars(rows, { xlabel, decimals = 2, labelW = 200 } = {}) {
  const W = colWidth(), nar = W < NARROW;
  const lw = nar ? 124 : labelW, mr = nar ? 46 : 70, mt = 8, pitch = nar ? 36 : 26;
  const xl = wrap(xlabel || "", nar ? fitN(W - 16) : 80), H0 = mt + pitch * rows.length + 46, H = H0 + 14 * (xl.length - 1);
  const vmax = Math.max(1e-9, ...rows.map((r) => r.value)) * 1.12, sx = lin(0, vmax, lw, W - mr), kids = [];
  for (const t of niceTicks(0, vmax, nar ? 4 : 5)) kids.push(s("line", { class: "grid", x1: sx(t), x2: sx(t), y1: mt, y2: H0 - 40 }), s("text", { x: sx(t), y: H0 - 24, "text-anchor": "middle" }, tl(t)));
  xl.forEach((ln, k) => kids.push(s("text", { x: nar ? W / 2 : (lw + W - mr) / 2, y: H0 - 6 + 14 * k, "text-anchor": "middle", class: "t-2" }, ln)));
  rows.forEach((r, i) => {
    const cy = mt + pitch * i + pitch / 2, w = Math.max(sx(r.value) - lw, 0);
    kids.push(lines(nar ? wrap(r.label, fitN(lw - 10)) : [r.label], lw - 10, cy, "end", "t-ink"), s("path", { d: roundRight(lw, cy - 7, w, 14), fill: "var(--s1)" }), s("text", { x: lw + w + 8, y: cy + 4, class: "t-2" }, r.value.toFixed(decimals)));
    const hit = s("rect", { class: "hit", x: 0, y: cy - pitch / 2, width: W, height: pitch }); attachTip(hit, [r.label, `${r.value.toFixed(3)}`, ...(r.tip || [])]); kids.push(hit);
  });
  return root(W, H, xlabel, kids);
}

// -------------------------------------------------------------------------- predict: age ruler and rows
export function ageRuler({ predicted, lower, upper, age, trainMin, trainMax, alpha }) {
  const W = colWidth(), nar = W < NARROW;
  const ml = nar ? 16 : 28, mr = nar ? 16 : 28, ay = 92;
  const cap = wrap(`Years of age. The grey band is the age range of the training data (${f1(trainMin)} to ${f1(trainMax)}).`, fitN(W - 16)), H = 168 + 14 * (cap.length - 1);
  const lo = Math.floor(Math.min(trainMin - 5, lower - 3, age ?? Infinity) / 10) * 10, hi = Math.ceil(Math.max(trainMax + 5, upper + 3, age ?? -Infinity) / 10) * 10, sx = lin(lo, hi, ml, W - mr), kids = [];
  kids.push(s("rect", { x: sx(trainMin), y: ay - 7, width: sx(trainMax) - sx(trainMin), height: 14, fill: "var(--wash)", rx: 2 }),
    s("line", { class: "axis", x1: ml, x2: W - mr, y1: ay, y2: ay }));
  const tickEvery = nar && hi - lo > 60 ? 20 : 10;
  for (let t = lo; t <= hi; t += tickEvery) kids.push(s("line", { class: "axis", x1: sx(t), x2: sx(t), y1: ay, y2: ay + 5 }), s("text", { x: sx(t), y: ay + 20, "text-anchor": "middle" }, t));
  cap.forEach((ln, k) => kids.push(s("text", { x: W / 2, y: 162 + 14 * k, "text-anchor": "middle", class: "t-2" }, ln)));
  const ib = s("rect", { x: sx(lower), y: ay - 5, width: Math.max(2, sx(upper) - sx(lower)), height: 10, rx: 5, fill: "var(--s1)", "fill-opacity": 0.35 });
  kids.push(ib);
  if (age != null) kids.push(s("line", { x1: sx(age), x2: sx(age), y1: ay - 22, y2: ay + 22, stroke: "var(--ink)", "stroke-width": 2 }), s("text", { x: Math.min(W - 4 - 6.9 * 22 / 2, Math.max(4 + 6.9 * 22 / 2, sx(age))), y: ay + 40, "text-anchor": "middle", class: "t-ink halo" }, `Chronological age ${f1(age)}`));
  const intervalText = `${Math.round((1 - alpha) * 100)}% prediction interval ${f1(lower)} to ${f1(upper)}`, half = Math.min(W / 2 - 4, (CH * intervalText.length) / 2);
  const px = Math.min(W - 4 - half, Math.max(4 + half, sx(predicted)));
  kids.push(s("circle", { cx: sx(predicted), cy: ay, r: 8, fill: "var(--s1)", stroke: "var(--page)", "stroke-width": 2 }),
    s("text", { x: px, y: 22, "text-anchor": "middle", class: "t-ink t-b", style: "font-size:15px" }, `Predicted age ${f1(predicted)}`),
    s("text", { x: px, y: 42, "text-anchor": "middle", class: "t-2" }, intervalText));
  const hit = s("rect", { class: "hit", x: sx(lower), y: ay - 14, width: Math.max(4, sx(upper) - sx(lower)), height: 28 });
  attachTip(hit, [`Predicted age ${f1(predicted)} years`, `${Math.round((1 - alpha) * 100)}% interval ${f1(lower)} to ${f1(upper)}`, ...(age != null ? [`Chronological age ${f1(age)}`] : [])]); kids.push(hit);
  return root(W, H, `Predicted age ${f1(predicted)}, interval ${f1(lower)} to ${f1(upper)}`, kids);
}

export function rangeRows(items) {
  // items: {label, unit, value, min, p01, median, p99, max}. On a phone each row is two lines: name and value above, the range below.
  const W = colWidth(), nar = W < NARROW;
  const ml = nar ? 8 : 230, mr = nar ? 8 : 190, mt = 6, pitch = nar ? 54 : 34, H = mt + pitch * items.length + 8, kids = [];
  items.forEach((it, i) => {
    const top = mt + pitch * i, cy = nar ? top + 38 : top + pitch / 2, has = Number.isFinite(it.value), out = has && (it.value < it.min || it.value > it.max);
    const d0 = Math.min(it.min, has ? it.value : it.min), d1 = Math.max(it.max, has ? it.value : it.max), padv = 0.05 * ((d1 - d0) || 1), sx = lin(d0 - padv, d1 + padv, ml, W - mr);
    const valueText = has ? `${+it.value.toFixed(3)} ${it.unit || ""}${out ? (it.value > it.max ? "  above range" : "  below range") : ""}` : "missing";
    kids.push(nar ? s("text", { x: 2, y: top + 16, class: "t-ink" }, it.label) : s("text", { x: ml - 14, y: cy + 4, "text-anchor": "end", class: "t-ink" }, it.label),
      s("line", { x1: sx(it.min), x2: sx(it.max), y1: cy, y2: cy, stroke: "var(--control)", "stroke-width": 1.5 }),
      s("rect", { x: sx(it.p01), y: cy - 6, width: Math.max(2, sx(it.p99) - sx(it.p01)), height: 12, fill: "var(--wash)", stroke: "var(--control)", "stroke-width": 1, rx: 2 }),
      s("line", { x1: sx(it.median), x2: sx(it.median), y1: cy - 8, y2: cy + 8, stroke: "var(--ink-3)", "stroke-width": 2 }));
    if (has) kids.push(s("circle", { cx: sx(it.value), cy, r: 5.5, fill: out ? "var(--raise)" : "var(--s1)", stroke: "var(--page)", "stroke-width": 2 }));
    kids.push(nar ? s("text", { x: W - 2, y: top + 16, "text-anchor": "end", class: out ? "t-b" : "t-2", style: out ? "fill:var(--bad)" : null }, valueText)
      : s("text", { x: W - mr + 14, y: cy + 4, class: out ? "t-b" : "t-2", style: out ? "fill:var(--bad)" : null }, valueText));
    const hit = s("rect", { class: "hit", x: 0, y: top, width: W, height: pitch });
    attachTip(hit, [it.label, `Training median ${+it.median.toFixed(3)} ${it.unit || ""}`, `Middle 98%: ${+it.p01.toFixed(3)} to ${+it.p99.toFixed(3)}`, `Full range: ${+it.min.toFixed(3)} to ${+it.max.toFixed(3)}`]); kids.push(hit);
  });
  return root(W, H, "Where each value sits in the training data", kids);
}

export function contribBars(local, nameOf = (f) => f.replace(/_/g, " ")) {
  const rows = local.contributions.map((c) => ({ label: c.value != null ? `${nameOf(c.feature)}  ${+c.value.toFixed(3)}` : nameOf(c.feature), v: c.contribution_years, se: c.se }));
  if (Math.abs(local.remaining_features_years) > 1e-9) rows.push({ label: "all other features", v: local.remaining_features_years });
  const W = colWidth(), nar = W < NARROW, stackLegend = W < 340;
  const ml = nar ? 46 : 280, mr = nar ? 46 : 40, mt = 26, pitch = nar ? 46 : 28, Hb = mt + pitch * rows.length + 54, H = Hb + (nar && stackLegend ? 18 : 0);
  const m = Math.max(...rows.map((r) => Math.abs(r.v)), 0.5) * 1.2, sx = lin(-m, m, ml, W - mr), x0 = sx(0), kids = [];
  for (const t of niceTicks(-m, m, nar ? 4 : 6)) kids.push(s("line", { class: "grid", x1: sx(t), x2: sx(t), y1: mt - 6, y2: Hb - 52 }), s("text", { x: sx(t), y: Hb - 34, "text-anchor": "middle" }, tl(t)));
  kids.push(s("text", { x: (ml + W - mr) / 2, y: Hb - 16, "text-anchor": "middle", class: "t-2" }, "Effect on predicted age (years)"), s("line", { x1: x0, x2: x0, y1: mt - 6, y2: Hb - 52, stroke: "var(--ink-2)", "stroke-width": 1 }));
  rows.forEach((r, i) => {
    const top = mt + pitch * i, cy = nar ? top + 30 : top + pitch / 2, w = Math.abs(sx(r.v) - x0), pos = r.v >= 0;
    kids.push(nar ? s("text", { x: 2, y: top + 12, class: "t-ink" }, r.label) : s("text", { x: ml - 14, y: cy + 4, "text-anchor": "end", class: "t-ink" }, r.label),
      s("path", { d: pos ? roundRight(x0, cy - 8, w, 16) : roundLeft(x0 - w, cy - 8, w, 16), fill: pos ? "var(--raise)" : "var(--lower)" }),
      s("text", { x: pos ? x0 + w + 8 : x0 - w - 8, y: cy + 4, "text-anchor": pos ? "start" : "end", class: "t-2" }, `${pos ? "+" : "−"}${Math.abs(r.v).toFixed(2)}`));
    const hit = s("rect", { class: "hit", x: 0, y: top, width: W, height: pitch });
    attachTip(hit, [r.label, `${pos ? "Raises" : "Lowers"} predicted age by ${Math.abs(r.v).toFixed(2)} years`, ...(r.se != null ? [`Sampling error ±${r.se.toFixed(2)} years`] : [])]); kids.push(hit);
  });
  const lx = nar ? 4 : ml;
  kids.push(legendItem(lx, Hb - 2, "bar", "var(--raise)", "Raises predicted age"), legendItem(nar && stackLegend ? lx : lx + 170, Hb - 2 + (nar && stackLegend ? 18 : 0), "bar", "var(--lower)", "Lowers predicted age"));
  return root(W, H + 4, "Contribution of each feature to this prediction", kids);
}
