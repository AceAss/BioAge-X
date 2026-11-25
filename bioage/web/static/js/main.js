// Hash router. Each view is a module exporting render(root, ctx) -> optional cleanup function; views are loaded on demand.
import { h, clear } from "./dom.js";
import { ApiError } from "./api.js";

const ROUTES = [
  { re: /^#?\/?$/, nav: "runs", view: "runs" },
  { re: /^#\/runs\/?$/, nav: "runs", view: "runs" },
  { re: /^#\/runs\/([0-9A-Za-z-]{6,64})\/?$/, nav: "runs", view: "run", ctx: (m) => ({ id: m[1] }) },
  { re: /^#\/datasets\/?$/, nav: "datasets", view: "datasets" },
  { re: /^#\/predict(?:\/([0-9A-Za-z-]{6,64}))?\/?$/, nav: "predict", view: "predict", ctx: (m) => ({ id: m[1] || null }) },
  { re: /^#\/methods\/?$/, nav: "methods", view: "methods" },
];
const TITLES = { runs: "Runs", run: "Run", datasets: "Datasets", predict: "Predict", methods: "Methods" };

const root = document.getElementById("main");
let cleanup = null, token = 0;

function matchRoute() {
  const [path, queryString] = (location.hash || "#/runs").split("?");
  for (const r of ROUTES) {
    const m = path.match(r.re);
    if (m) return { ...r, ctx: { ...(r.ctx ? r.ctx(m) : {}), query: Object.fromEntries(new URLSearchParams(queryString || "")) } };
  }
  return null;
}

function failure(err, retry) {
  const gone = err instanceof ApiError && err.status === 404;
  return h("div", { class: "note bad", role: "alert" }, h("b", null, gone ? "Not found. " : "Something went wrong. "), err?.message || String(err),
    h("p", { style: "margin:.6rem 0 0" }, gone ? h("a", { href: "#/runs" }, "Back to runs") : h("button", { class: "btn small", type: "button", onclick: retry }, "Try again")));
}

async function go() {
  const my = ++token;
  if (cleanup) { try { cleanup(); } catch (e) { /* a view's cleanup must not block navigation */ } cleanup = null; }
  const route = matchRoute() || { nav: "runs", view: "runs", ctx: { query: {} } };
  for (const a of document.querySelectorAll("#nav a")) {
    if (a.dataset.route === route.nav) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  document.title = `${TITLES[route.view] || "BioAge-X"} | BioAge-X`;
  clear(root).append(h("p", { class: "muted", role: "status" }, "Loading"));
  window.scrollTo(0, 0);
  try {
    const mod = await import(`./views/${route.view}.js`);
    if (my !== token) return;
    clear(root);
    const fn = await mod.render(root, route.ctx);
    if (my !== token) { if (typeof fn === "function") fn(); return; }
    cleanup = typeof fn === "function" ? fn : null;
  } catch (e) {
    if (my !== token || e?.name === "AbortError") return;
    clear(root).append(failure(e, go));
  }
}

// ---- theme: follow the system unless the person chose one, and remember the choice
const themeButton = document.getElementById("theme");
const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
const paintTheme = () => { themeButton.textContent = dark() ? "Use light theme" : "Use dark theme"; };
themeButton.addEventListener("click", () => {
  const next = dark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("bioage-theme", next); } catch (e) { /* storage can be blocked */ }
  paintTheme();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", paintTheme);
paintTheme();

addEventListener("hashchange", () => { go().then(() => root.focus({ preventScroll: true })); });
go();
