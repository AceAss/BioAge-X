// Tiny DOM helpers. Strings are always inserted as text nodes, never as HTML, so dataset names,
// feature names and error messages from uploaded files cannot inject markup.

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "value") el.value = v;
      else if (k === "checked" || k === "disabled" || k === "selected") el[k] = !!v;
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
  }
  append(el, kids);
  return el;
}

export function append(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k == null || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return el;
}

export const clear = (el) => { el.replaceChildren(); return el; };

// A value that rounds to zero is shown as "0.00", never "-0.00", which would read as a direction that is not there.
const fixed = (x, d) => x.toFixed(d).replace(/^-(0(\.0*)?)$/, "$1");

export const fmt = {
  num: (x, d = 1) => (x == null || !Number.isFinite(x) ? "n/a" : fixed(x, d)),
  pct: (x, d = 0) => (x == null || !Number.isFinite(x) ? "n/a" : fixed(x * 100, d) + "%"),
  p: (p) => (p == null || !Number.isFinite(p) ? "n/a" : p < 0.001 ? "<0.001" : p.toFixed(3)),
  when: (iso) => { if (!iso) return ""; const d = new Date(iso); return isNaN(d) ? String(iso) : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }); },
  int: (x) => (x == null ? "n/a" : Number(x).toLocaleString()),
  ci: (m, d = 2) => (m && m.ci95 ? `${fmt.num(m.mean, d)} [${fmt.num(m.ci95[0], d)}, ${fmt.num(m.ci95[1], d)}]` : fmt.num(m && m.mean, d)),
};

export const KIND = { real: "Real cohort data", synthetic: "Simulated data", upload: "Uploaded data", mixed: "Mixed data" };
export const stamp = (kind) => h("span", { class: `stamp ${kind}` }, KIND[kind] || kind);
export const stateStamp = (state) => h("span", { class: `stamp state-${state}` }, { queued: "Queued", running: "Running", completed: "Completed", failed: "Failed", cancelled: "Cancelled" }[state] || state);

export function toast(message, kind = "info", ms = 5000) {
  const t = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" }, message);
  document.getElementById("toasts").append(t);
  setTimeout(() => t.remove(), ms);
}

export function progress(frac) {
  const i = h("i");
  i.style.width = `${Math.round(Math.max(0, Math.min(1, frac || 0)) * 100)}%`;
  return h("div", { class: "bar", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round((frac || 0) * 100) }, i);
}

export function table(headers, rows, { numeric = [], bestRow = null, onRow = null, label = null, stack = false } = {}) {
  // stack: on a phone each row becomes a block with "Header: value" lines (CSS .stack), for tables too wide to scroll sensibly.
  const t = h("table", { "aria-label": label, class: stack ? "stack" : null },
    h("thead", null, h("tr", null, headers.map((x, i) => h("th", { class: numeric.includes(i) ? "n" : "" }, x)))),
    h("tbody", null, rows.map((r, ri) => {
      const tr = h("tr", { class: [ri === bestRow ? "best" : "", onRow ? "click" : ""].join(" ").trim() || null }, r.map((c, i) => h("td", { class: numeric.includes(i) ? "n" : "", "data-label": stack && i > 0 ? headers[i] : null }, c)));
      if (onRow) { tr.tabIndex = 0; tr.addEventListener("click", (e) => { if (!e.target.closest("a,button")) onRow(ri); }); tr.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target === tr) onRow(ri); }); }
      return tr;
    })));
  return h("div", { class: "tablewrap" }, t);
}

export function note(kind, ...kids) { return h("div", { class: `note ${kind === "warn" ? "" : kind}`.trim(), role: kind === "bad" ? "alert" : null }, kids); }

export function labelBox(rows) {
  return h("aside", { class: "label", "aria-label": "Run label" }, h("dl", null, rows.flatMap(([k, v]) => [h("dt", null, k), h("dd", null, v)])));
}
