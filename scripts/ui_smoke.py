#!/usr/bin/env python3
"""Optional browser smoke test of the web interface. It is not part of the pytest suite.

It needs the web extra plus Playwright and a Chromium build:

    pip install -e ".[web]" playwright requests && playwright install chromium

The script starts the app on a free local port with throw-away data and run folders, builds the SIMULATED clinical
cohort (which has simulated follow-up), creates one validation run with an outcome analysis, one run that the audit
blocks, and one external validation on a second cohort with follow-up, then opens every page
in headless Chromium at desktop and phone widths, in light and dark colour schemes. It fails when a page writes a console
error or warning, throws, scrolls sideways, has no heading, shows an unrendered value ("undefined", "NaN", "[object"), skips a
heading level, has a control without a name, or shows no focus ring on its first keyboard stops.

    python scripts/ui_smoke.py                 # exit status 0 when every check passes
    python scripts/ui_smoke.py --out shots     # also save full-page screenshots into ./shots
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAST = {"n_repeats": 1, "n_splits": 3, "n_bootstrap": 100, "permutation_runs": 2, "models": ["ridge", "elasticnet"]}
# What each page that shows follow-up, groups or model choice must contain.
NEEDS = {"report": ["Does the age gap predict death?", "Subgroups", "Does choosing the best model flatter its error?"],
         "external": ["Does the age gap predict death?"], "datasets": ["people followed"]}
VIEWPORTS = [("desktop", 1280, 900), ("phone", 390, 844)]
UNRENDERED = re.compile(r"\bundefined\b|\bNaN\b|\[object")

# Basic structure, not an accessibility audit: one h1, no skipped heading levels, landmarks, and a name for every control.
STRUCTURE_JS = """() => {
  const out = [];
  const levels = [...document.querySelectorAll('h1,h2,h3,h4,h5,h6')].map((e) => +e.tagName[1]);
  const h1s = levels.filter((l) => l === 1).length;
  if (h1s !== 1) out.push(`expected one h1, found ${h1s}`);
  levels.forEach((l, i) => { if (i && l > levels[i - 1] + 1) out.push(`heading level jumps from h${levels[i - 1]} to h${l}`); });
  if (!document.querySelector('main')) out.push('no main landmark');
  if (!document.querySelector('nav, [role=navigation]')) out.push('no navigation landmark');
  // textContent, not innerText: text inside a collapsed <details> is not rendered, so innerText is empty there.
  const name = (e) => (e.getAttribute('aria-label') || e.getAttribute('aria-labelledby') || e.textContent || e.title
    || (e.labels && e.labels.length && e.labels[0].textContent) || '').trim();
  for (const e of document.querySelectorAll('button, a[href], input:not([type=hidden]), select, textarea, summary')) {
    if (!name(e)) out.push(`control without a name: <${e.tagName.toLowerCase()}${e.id ? ' id=' + e.id : ''}>`);
  }
  return out;
}"""
# The report page: the model-comparison figure must not rank a formula that is not a prediction of age (PhenoAge takes age as an
# input), that formula must appear in its own block, and a long run name must not squeeze the title against the details box.
REPORT_JS = """() => {
  const out = [];
  const h3 = [...document.querySelectorAll('h3')].find((e) => /Reference formulas, not ranked/.test(e.textContent));
  if (!h3) out.push('no "Reference formulas, not ranked" block');
  else {
    let e = h3.nextElementSibling;
    while (e && !(e.matches('table') || e.querySelector('table'))) e = e.nextElementSibling;
    if (!e || !/PhenoAge/i.test(e.textContent)) out.push('PhenoAge is missing from the reference-formula table');
  }
  const fig = [...document.querySelectorAll('figure')].find((f) => f.textContent.includes('Figure 1. '));
  if (!fig) out.push('Figure 1 not found');
  else if (/PhenoAge/i.test(fig.textContent)) out.push('PhenoAge appears in Figure 1 or its table');
  const head = document.querySelector('.sheet-head');
  if (head && head.children.length > 1 && innerWidth > 800) {
    const t = head.children[0].getBoundingClientRect().width, l = head.children[1].getBoundingClientRect().width;
    if (l > 310) out.push(`the details box is ${Math.round(l)}px wide (limit 300)`);
    if (t < 0.45 * head.getBoundingClientRect().width) out.push(`the title column is only ${Math.round(t)}px of ${Math.round(head.getBoundingClientRect().width)}px`);
  }
  return out;
}"""
FOCUS_JS = """() => {
  const e = document.activeElement;
  if (!e || e === document.body) return null;
  const cs = getComputedStyle(e);
  return { tag: e.tagName.toLowerCase(), text: (e.innerText || e.getAttribute('aria-label') || '').trim().slice(0, 30), style: cs.outlineStyle, width: parseFloat(cs.outlineWidth) };
}"""


def start_server():
    import uvicorn

    from bioage.web.app import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.time() + 20
    while not (server.started and server.servers) and time.time() < end:
        time.sleep(0.05)
    if not server.started:
        raise SystemExit("the server did not start")
    return server, thread, f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"


def prepare(base: str) -> tuple:
    """Create the data and runs the pages need, through the public API. Returns the run ids by role and the dataset ids."""
    import requests

    from bioage.data.synthetic import simulate_clinical

    def call(method, path, **kw):
        r = requests.request(method, base + path, timeout=60, **kw)
        r.raise_for_status()
        return r.json()

    def wait(run_id):
        end = time.time() + 180
        while time.time() < end:
            run = call("GET", f"/api/runs/{run_id}")
            if run["state"] in ("completed", "failed", "cancelled"):
                return run
            time.sleep(0.2)
        raise SystemExit(f"run {run_id} did not finish")

    job = call("POST", "/api/datasets/build", json={"source_id": "synthetic_clinical"})
    while job["state"] in ("queued", "running"):
        time.sleep(0.1)
        job = call("GET", f"/api/jobs/{job['job_id']}")
    train = job["dataset_id"]

    def upload(name, ds, leaky=False, follow_up=False):
        df = ds.X.copy()
        df.insert(0, "age", ds.y.to_numpy())
        data = {"name": name}
        if leaky:
            df["age_in_days"] = df["age"] * 365.25
        if follow_up:
            df["followed_months"] = ds.outcomes["time_months"].to_numpy()
            df["died"] = ds.outcomes["event"].to_numpy().astype(int)
            data.update(followup_column="followed_months", event_column="died")
        files = {"file": (f"{name}.csv", df.to_csv(index=False).encode(), "text/csv")}
        return call("POST", "/api/datasets/upload", files=files, data=data)["dataset"]["id"]

    second = upload("second clinic (simulated)", simulate_clinical(n=300, seed=5), follow_up=True)
    leaky = upload("leaky upload (simulated)", simulate_clinical(n=120, seed=2), leaky=True)

    ids = {}
    long_name = "smoke: validation of a simulated clinical cohort with a deliberately long run name that wraps over several lines"
    ids["report"] = call("POST", "/api/runs", json={"dataset_id": train, "config": {**FAST, "outcome": "mortality"}, "label": long_name})["run_id"]
    ids["blocked"] = call("POST", "/api/runs", json={"dataset_id": leaky, "config": FAST, "label": "smoke: blocked"})["run_id"]
    ids["external"] = call("POST", "/api/runs", json={"dataset_id": train, "kind": "external", "test_dataset_id": second,
                                                      "model": "ridge", "label": "smoke: external"})["run_id"]
    states = {role: wait(rid)["state"] for role, rid in ids.items()}
    expected = {"report": "completed", "blocked": "failed", "external": "completed"}
    if states != expected:
        raise SystemExit(f"unexpected run states {states}, expected {expected}")
    return ids, {"train": train, "second": second, "leaky": leaky}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="directory for full-page screenshots")
    args = ap.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed: pip install playwright && playwright install chromium", file=sys.stderr)
        return 2

    work = Path(tempfile.mkdtemp(prefix="bioage-smoke-"))
    import os

    os.environ["BIOAGE_DATA_DIR"] = str(work / "data")
    os.environ["BIOAGE_RUNS_DIR"] = str(work / "runs")
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    server, thread, base = start_server()
    problems, checked = [], 0
    try:
        ids, dataset_ids = prepare(base)
        pages = [("runs", "/#/runs"), ("report", f"/#/runs/{ids['report']}"), ("blocked", f"/#/runs/{ids['blocked']}"),
                 ("external", f"/#/runs/{ids['external']}"), ("datasets", "/#/datasets"), ("predict", f"/#/predict/{ids['report']}"),
                 ("methods", "/#/methods")]
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            for scheme in ("light", "dark"):
                for label, width, height in VIEWPORTS:
                    phone = width < 500
                    ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme, is_mobile=phone, has_touch=phone)
                    page = ctx.new_page()
                    tag = f"{label}/{scheme}"
                    page.on("console", lambda m, tag=tag: problems.append(f"{tag}: console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
                    page.on("pageerror", lambda e, tag=tag: problems.append(f"{tag}: uncaught error: {e}"))
                    for name, path in pages:
                        checked += 1
                        try:
                            page.goto(base + path)
                            page.wait_for_selector("h1", timeout=20000)
                            page.wait_for_timeout(700)
                            if name == "predict":
                                page.click("text=Fill with training medians", timeout=10000)
                                page.fill("#p-age", "55")
                                page.click("button:has-text('Predict biological age')", timeout=10000)
                                page.wait_for_selector("text=Figure 3", timeout=30000)
                                page.wait_for_timeout(300)
                            scroll, client = page.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
                            if scroll > client + 1:
                                problems.append(f"{tag} {name}: page scrolls sideways ({scroll}px wide in a {client}px window)")
                            text = page.inner_text("main")
                            if not text.strip():
                                problems.append(f"{tag} {name}: main area is empty")
                            for needle in NEEDS.get(name, []):
                                if needle not in text:
                                    problems.append(f"{tag} {name}: '{needle}' is missing")
                            bad = UNRENDERED.search(text)
                            if bad:
                                problems.append(f"{tag} {name}: unrendered value '{bad.group(0)}' in the page text")
                            if name in ("report", "external") and "Simulated data" not in page.inner_text("body"):
                                problems.append(f"{tag} {name}: the simulated-data stamp is missing")
                            for finding in page.evaluate(STRUCTURE_JS):
                                problems.append(f"{tag} {name}: {finding}")
                            if name == "report":
                                for finding in page.evaluate(REPORT_JS):
                                    problems.append(f"{tag} {name}: {finding}")
                            if name == "runs":  # a simulated cohort tested on an uploaded one: the form must say what the stamp will be
                                page.select_option("#x-train", dataset_ids["train"])
                                page.select_option("#x-test", dataset_ids["second"])
                                if "Mixed data" not in page.inner_text("form:has(#x-train)"):
                                    problems.append(f"{tag} {name}: no 'Mixed data' hint when the two cohorts differ in kind")
                                page.select_option("#x-train", dataset_ids["second"])
                                page.select_option("#x-test", dataset_ids["leaky"])
                                if "Mixed data" in page.inner_text("form:has(#x-train)"):
                                    problems.append(f"{tag} {name}: the hint stayed after both cohorts became the same kind")
                                page.select_option("#x-train", dataset_ids["train"])
                                page.select_option("#x-test", dataset_ids["second"])
                                if "Mixed data" not in page.locator("tr", has_text="smoke: external").first.inner_text():
                                    problems.append(f"{tag} {name}: the list does not stamp an external run on two kinds of cohort as mixed")
                            page.evaluate("document.activeElement && document.activeElement.blur()")
                            for _ in range(6):  # the first keyboard stops must show where the focus is
                                page.keyboard.press("Tab")
                                stop = page.evaluate(FOCUS_JS)
                                if stop and (stop["style"] == "none" or stop["width"] == 0):
                                    problems.append(f"{tag} {name}: no visible focus ring on <{stop['tag']}> '{stop['text']}'")
                            if out:
                                page.screenshot(path=str(out / f"{label}_{scheme}_{name}.png"), full_page=True)
                        except Exception as exc:  # a timeout or missing element is a finding, not a crash
                            problems.append(f"{tag} {name}: {type(exc).__name__}: {str(exc).strip().splitlines()[0]}")
                    ctx.close()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(15)
        shutil.rmtree(work, ignore_errors=True)

    if problems:
        print(f"{len(problems)} problem(s) in {checked} page views:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"OK: {checked} page views (7 pages x desktop and phone x light and dark): no console messages, no sideways scrolling, sound heading and landmark structure, named controls, visible focus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
