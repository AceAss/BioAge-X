import { h, fmt, stamp, stateStamp, progress, toast, note, clear, append, KIND } from "../dom.js";
import { api, poll } from "../api.js";
import { findingsTable, waitForJob, datasetLabel, followUpText, QUICK_CONFIG } from "../shared.js";

const b = (t) => h("b", null, t);

export async function render(root, ctx) {
  const [dsRes, modRes, runRes] = await Promise.all([api("/datasets"), api("/models"), api("/runs")]);
  const datasets = dsRes.datasets, models = modRes.models.filter((m) => m.id !== "mean"), defaults = modRes.defaults, cfg0 = modRes.config_defaults;
  let runs = runRes.runs, alive = true, stopPoll = null;
  const kindOf = (id) => datasets.find((d) => d.id === id)?.kind;
  const nameOf = (id) => datasets.find((d) => d.id === id)?.name || id;
  // What a run was done on: the report's own record once it exists; before that, the kinds of the data sets it was started with
  // (an external run on a real and a simulated cohort is "mixed", never just the kind of the test cohort).
  const runKind = (r) => {
    const ids = r.spec.kind === "external" ? [r.spec.dataset_id, r.spec.test_dataset_id] : [r.spec.dataset_id];
    const kinds = ids.map(kindOf);
    return kinds.every((k) => k && k === kinds[0]) ? kinds[0] : kinds.every(Boolean) ? "mixed" : undefined;
  };
  const modelLabel = (id) => modRes.models.find((m) => m.id === id)?.label || String(id || "").replace(/_/g, " ");

  const top = h("div"), formHost = h("div"), listHost = h("div");
  root.append(h("h1", null, "Validation runs"),
    h("p", { class: "lede" }, "A run tests how well each model predicts age in people it was not trained on, then writes a report you can check and print."), top, listHost, formHost);
  // Once there are runs, results come first and the two forms follow; the buttons above the list lead to them.
  const jump = (id) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    el.querySelector("select, input")?.focus({ preventScroll: true });
  };

  // ---------------------------------------------------------------------------------- first run
  async function quickStart(btn, status) {
    btn.disabled = true;
    const say = (t) => { status.textContent = t; };
    try {
      say("Generating the simulated cohort");
      const job = await api("/datasets/build", { method: "POST", body: { source_id: "synthetic_clinical" } });
      const done = await waitForJob(job.job_id, { alive: () => alive, onUpdate: (j) => say(`${j.message || "Working"}${j.fraction ? ` (${Math.round(j.fraction * 100)}%)` : ""}`) });
      say("Starting the validation");
      const run = await api("/runs", { method: "POST", body: { dataset_id: done.dataset_id, config: QUICK_CONFIG, label: "Quick check on a simulated cohort" } });
      location.hash = `#/runs/${run.run_id}`;
    } catch (e) {
      if (e?.name === "AbortError") return;
      btn.disabled = false; say(""); toast(e.message, "error", 9000);
    }
  }

  function emptyState() {
    const status = h("span", { class: "small muted", role: "status" });
    const btn = h("button", { class: "btn primary", type: "button", onclick: () => quickStart(btn, status) }, "Generate a simulated cohort and validate it");
    return h("div", { class: "empty" },
      h("p", { style: "margin:0" }, b("Nothing has been validated yet.")),
      h("ol", null,
        h("li", null, "Pick a dataset. Real public cohorts are downloaded on the Datasets page; a simulated cohort can be generated in one click."),
        h("li", null, "Start a validation. On a simulated cohort it takes a few seconds."),
        h("li", null, "Read the report. It compares each model with simply guessing the average age and shows how sure the estimates are.")),
      h("div", { class: "row" }, btn, status),
      h("p", { class: "small muted", style: "margin:.8rem 0 0" }, "The simulated cohort is labelled as simulated wherever it appears. What it shows is that the software works, not anything about real people."));
  }

  // ---------------------------------------------------------------------------------- form
  function buildForm() {
    if (!datasets.length) {
      return runs.length ? h("div", null, h("h2", null, "New validation"), h("p", { class: "prose" }, "There is no data to validate at the moment. ", h("a", { href: "#/datasets" }, "Add a dataset"), " first.")) : h("div");
    }
    const pre = ctx.query?.dataset && datasets.some((d) => d.id === ctx.query.dataset) ? ctx.query.dataset : datasets[0].id;
    const sel = h("select", { id: "f-dataset" }, datasets.map((d) => h("option", { value: d.id, selected: d.id === pre }, datasetLabel(d))));
    const checks = models.map((m) => h("label", null, h("input", { type: "checkbox", name: "model", value: m.id, disabled: !m.available }),
      h("span", null, b(m.label), h("br"), h("span", { class: "small muted" }, m.available ? m.description : `Not installed: ${m.unavailable_reason}.`))));
    const syncModels = () => { const d = datasets.find((x) => x.id === sel.value), want = new Set(defaults[d?.modality] || defaults.clinical); for (const c of checks) { const i = c.querySelector("input"); i.checked = want.has(i.value) && !i.disabled; } };
    const num = (id, v, min, max, step = 1) => h("input", { type: "number", id, value: v, min, max, step });
    const repeats = num("f-repeats", cfg0.n_repeats, 1, 50), folds = num("f-folds", cfg0.n_splits, 2, 20), label = h("input", { type: "text", id: "f-label", maxlength: 120, placeholder: "Optional, e.g. First check of the NHANES cohort", style: "width:100%" });
    const boot = num("f-boot", cfg0.n_bootstrap, 0, 20000, 100), perm = num("f-perm", cfg0.permutation_runs, 0, 2000, 10), seed = num("f-seed", cfg0.seed, 0, 999999);
    const level = h("select", { id: "f-level" }, [[0.2, "80%"], [0.1, "90%"], [0.05, "95%"]].map(([a, t]) => h("option", { value: a, selected: a === cfg0.conformal_alpha }, t)));
    const stress = h("input", { type: "checkbox", id: "f-stress" }), ablate = h("input", { type: "checkbox", id: "f-ablate" }), clocks = h("input", { type: "checkbox", id: "f-clocks", checked: cfg0.reference_clocks });
    const grp = h("input", { type: "checkbox", id: "f-group" });
    const grpLabel = h("label", { for: "f-group" }, grp, h("span", null, "Keep rows with the same group value together in each fold ", h("span", { class: "muted" }, "(the dataset has a group column)")));
    const syncGroup = () => { const d = datasets.find((x) => x.id === sel.value), has = !!d?.meta_columns?.includes("group"); grpLabel.style.display = has ? "" : "none"; grp.checked = has && d.kind !== "real"; };   // a public study's "group" is usually case or control, not a person
    // Testing the age gap against death needs follow-up; offer to link it when the data set could have it.
    const outcome = h("input", { type: "checkbox", id: "f-outcome" }), outcomeText = h("span");
    const outcomeLabel = h("label", { for: "f-outcome" }, outcome, outcomeText), outcomeOffer = h("p", { class: "small muted", style: "margin:7px 0 0" });
    const outcomeHead = h("div", { class: "lab" }, "Follow-up"), outcomeBody = h("div", { class: "checks col" }, outcomeLabel, outcomeOffer);
    const syncOutcome = () => {
      const d = datasets.find((x) => x.id === sel.value), has = !!d?.outcomes;
      outcomeHead.style.display = outcomeBody.style.display = has || d?.mortality_linkable ? "" : "none";
      outcomeLabel.style.display = has ? "" : "none"; outcomeOffer.style.display = has ? "none" : "";
      outcome.checked = has;
      outcomeText.replaceChildren(...(has ? ["Test whether the age gap predicts death ", h("span", { class: "muted" }, `(${followUpText(d.outcomes)})`)] : []));
      outcomeOffer.replaceChildren(...(has ? [] : [h("a", { href: "#/datasets" }, "Link mortality follow-up"), " on the Datasets page to test whether the age gap predicts death."]));
    };
    const nested = h("input", { type: "checkbox", id: "f-nested", checked: cfg0.nested_selection });
    const inner = num("f-inner", cfg0.inner_splits, 2, 10);
    sel.addEventListener("change", () => { syncModels(); syncGroup(); syncOutcome(); auditHost.replaceChildren(); });
    const msg = h("div", { role: "alert" }), auditHost = h("div");
    const read = () => {
      const picked = checks.map((c) => c.querySelector("input")).filter((i) => i.checked).map((i) => i.value);
      if (!picked.length) throw new Error("Choose at least one model.");
      const n = (el, def) => { const v = parseFloat(el.value); return Number.isFinite(v) ? v : def; };
      return { dataset_id: sel.value, label: label.value.trim() || null, config: {
        models: picked, n_repeats: n(repeats, 3), n_splits: n(folds, 5), n_bootstrap: n(boot, 500), permutation_runs: n(perm, 0), seed: n(seed, 0), conformal_alpha: parseFloat(level.value),
        stress: stress.checked, ablation: ablate.checked, reference_clocks: clocks.checked, group_column: grp.checked ? "group" : null,
        outcome: outcome.checked ? "mortality" : null, nested_selection: nested.checked, inner_splits: n(inner, 3) } };
    };
    const startBtn = h("button", { class: "btn primary", type: "submit" }, "Start validation");
    const auditBtn = h("button", { class: "btn", type: "button", onclick: async () => {
      auditBtn.disabled = true; msg.replaceChildren();
      try { const a = await api("/audit", { method: "POST", body: { dataset_id: sel.value } });
        append(clear(auditHost), [h("h3", null, "Data check"),
          a.ok ? note("info", b("No blocking problems. "), a.findings.length ? "Warnings and notes are listed below." : "Nothing to report.") : note("bad", b("This dataset would be stopped before training. "), "Fix the problems marked as blocking, then upload it again."),
          a.findings.length ? findingsTable(a.findings) : null,
          h("p", { class: "small muted" }, "The check looks for features that are a copy of age, constant or duplicated features, too few samples, identical rows and group structure that would leak between folds.")]);
      } catch (e) { msg.replaceChildren(note("bad", e.message)); } finally { auditBtn.disabled = false; }
    } }, "Check the data");
    const form = h("form", { class: "form", novalidate: true, onsubmit: async (e) => {
      e.preventDefault(); msg.replaceChildren(); startBtn.disabled = true;
      try { const run = await api("/runs", { method: "POST", body: read() }); location.hash = `#/runs/${run.run_id}`; }
      catch (err) { msg.replaceChildren(note("bad", err.message)); startBtn.disabled = false; }
    } },
      h("label", { for: "f-dataset" }, "Dataset", h("span", { class: "hint" }, "The people and measurements to test on.")), sel,
      h("div", { class: "lab" }, "Models", h("span", { class: "hint" }, "The mean-age baseline is always added for comparison.")), h("div", { class: "checks" }, checks),
      outcomeHead, outcomeBody,
      h("label", { for: "f-repeats" }, "Repeats", h("span", { class: "hint" }, "How many times the whole procedure is repeated with different random splits.")), repeats,
      h("label", { for: "f-folds" }, "Folds", h("span", { class: "hint" }, "Each repeat splits the people into this many parts; every part is predicted by models that never saw it.")), folds,
      h("label", { for: "f-label" }, "Name", h("span", { class: "hint" }, "Shown on the report.")), label,
      h("div", { style: "grid-column:1/-1" }, h("details", { class: "adv" }, h("summary", null, "Advanced options"),
        h("div", { class: "form", style: "margin-top:12px" },
          h("label", { for: "f-boot" }, "Bootstrap resamples", h("span", { class: "hint" }, "For the 95% intervals around each error. 0 turns them off.")), boot,
          h("label", { for: "f-level" }, "Prediction interval", h("span", { class: "hint" }, "Share of unseen samples a single-person interval should cover.")), level,
          h("label", { for: "f-perm" }, "Permutation runs", h("span", { class: "hint" }, "Refits on shuffled ages to show what chance looks like. 0 skips it; 50 or more is useful.")), perm,
          h("label", { for: "f-seed" }, "Random seed", h("span", { class: "hint" }, "The same seed on the same data gives the same numbers.")), seed,
          h("label", { for: "f-inner" }, "Inner folds", h("span", { class: "hint" }, "Used to choose the model again inside each training fold.")), inner,
          h("div", { class: "lab" }, "Extra checks"), h("div", { class: "checks col" },
            h("label", { for: "f-nested" }, nested, h("span", null, "Estimate the error of choosing the best model (nested selection)")),
            h("label", { for: "f-stress" }, stress, h("span", null, "Test with added noise and missing values")),
            h("label", { for: "f-ablate" }, ablate, h("span", null, "Refit without each feature, one at a time (slower)")),
            h("label", { for: "f-clocks" }, clocks, h("span", null, "Compare with published clocks that apply to this data")), grpLabel)))),
      h("div", { class: "row", style: "grid-column:1/-1" }, startBtn, auditBtn));
    syncModels(); syncGroup(); syncOutcome();
    return h("div", { id: "new-validation" }, h("h2", null, "New validation"), form, msg, auditHost);
  }

  // ---------------------------------------------------------------------------------- external test
  function buildExternal() {
    if (datasets.length < 2) return h("div");
    const opt = (d, sel) => h("option", { value: d.id, selected: sel }, datasetLabel(d));
    const train = h("select", { id: "x-train" }, datasets.map((d, i) => opt(d, i === 0))), test = h("select", { id: "x-test" }, datasets.map((d) => opt(d, false)));
    // Suggest a second cohort of the same kind of measurement (a model fitted on blood chemistry cannot be scored on methylation),
    // and follow the "fit on" choice until the person picks one themselves.
    let picked = false;
    const pickTest = () => {
      const tr = datasets.find((d) => d.id === train.value), other = datasets.filter((d) => d.id !== train.value);
      test.value = (other.find((d) => d.modality === tr?.modality) || other[0] || datasets[0]).id;
    };
    train.addEventListener("change", () => { if (!picked) pickTest(); });
    test.addEventListener("change", () => { picked = true; });
    pickTest();
    // Say before the run starts what the stamp on its report will be when the two cohorts are not of the same kind.
    const kindHint = h("div", { style: "grid-column:1/-1", "aria-live": "polite" });
    const syncKindHint = () => {
      const tr = datasets.find((d) => d.id === train.value), te = datasets.find((d) => d.id === test.value);
      kindHint.replaceChildren();
      if (!tr || !te || tr.id === te.id) return;
      const name = (k) => (KIND[k] || k).toLowerCase();
      if (tr.kind !== te.kind) kindHint.append(note("warn", b("Mixed data. "), `The model is fitted on ${name(tr.kind)} and tested on ${name(te.kind)}. The report will be stamped "Mixed data": read it as a check that the software works, not as evidence about people.`));
      else if (tr.kind === "synthetic") kindHint.append(note("warn", b("Simulated data. "), "Both cohorts are simulated. The report shows that the software and the protocol work; it is not evidence about human ageing."));
      if (te.outcomes) kindHint.append(h("p", { class: "small muted" }, `The second cohort has follow-up, so the report also tests the age gap against death (${followUpText(te.outcomes)}).`));
    };
    train.addEventListener("change", syncKindHint);
    test.addEventListener("change", syncKindHint);
    syncKindHint();
    const model = h("select", { id: "x-model" }, models.filter((m) => m.available).map((m) => h("option", { value: m.id, selected: m.id === "ridge" }, m.label)));
    const label = h("input", { type: "text", id: "x-label", maxlength: 120, placeholder: "Optional" }), msg = h("div", { role: "alert" });
    const go = h("button", { class: "btn primary", type: "submit" }, "Start external test");
    const form = h("form", { class: "form", novalidate: true, onsubmit: async (e) => {
      e.preventDefault(); msg.replaceChildren();
      if (train.value === test.value) { msg.append(note("bad", "Choose two different datasets. Testing a model on the data it was fitted on says nothing about new people.")); return; }
      go.disabled = true;
      try { const run = await api("/runs", { method: "POST", body: { kind: "external", dataset_id: train.value, test_dataset_id: test.value, model: model.value, label: label.value.trim() || null, config: { seed: 0, n_bootstrap: 500 } } }); location.hash = `#/runs/${run.run_id}`; }
      catch (err) { msg.replaceChildren(note("bad", err.message)); go.disabled = false; }
    } },
      h("label", { for: "x-train" }, "Fit the model on", h("span", { class: "hint" }, "The cohort the model learns from.")), train,
      h("label", { for: "x-test" }, "Then test it on", h("span", { class: "hint" }, "A different cohort. The model is not refitted or recalibrated on it.")), test,
      h("label", { for: "x-model" }, "Model"), model,
      h("label", { for: "x-label" }, "Name"), label,
      kindHint,
      h("div", { style: "grid-column:1/-1" }, go));
    return h("div", { id: "second-cohort" }, h("h2", null, "Test on a second cohort"),
      h("p", { class: "prose" }, "Cross-validation inside one cohort says how well a model reproduces ages there. This is the stronger test: fit on one cohort and score a different one. Both must measure the same features."), form, msg);
  }

  // ---------------------------------------------------------------------------------- list
  const live = new Map();
  const signature = (rs) => rs.map((r) => `${r.run_id}:${r.state}`).join("|");
  function resultCell(r) {
    const s = r.summary;
    if (r.state === "completed" && s) {
      const what = s.kind === "external" ? `${modelLabel(s.model)}, applied to a second cohort` : modelLabel(s.best_model);
      return [h("div", null, b(`${fmt.num(s.mae)} years`), " typical error"), h("div", { class: "small muted" }, `${what}; ${s.skill != null && s.skill > 0.02 ? `${fmt.pct(s.skill)} less error than guessing the average` : "no better than guessing the average"}`)];
    }
    if (r.state === "failed") return h("span", { class: "small" }, r.error_kind === "audit" ? "Blocked by the data check" : r.error_kind === "rejected" ? (r.error || "Rejected") : "Did not finish");
    if (r.state === "cancelled") return h("span", { class: "small muted" }, "Cancelled");
    const bar = progress(r.progress), msg = h("div", { class: "small muted" }, r.message || "");
    live.set(r.run_id, { bar, msg });
    return [bar, msg];
  }
  function drawList() {
    live.clear();
    if (!runs.length) { listHost.replaceChildren(); return; }
    const rows = runs.map((r) => {
      const ext = r.spec.kind === "external", kind = r.summary?.data_kind || runKind(r);
      const cancel = (r.state === "running" || r.state === "queued") ? h("button", { class: "btn link small", type: "button", onclick: async (e) => { e.target.disabled = true; try { await api(`/runs/${r.run_id}/cancel`, { method: "POST" }); toast("Cancelling after the current step."); } catch (err) { toast(err.message, "error"); } } }, "Cancel") : null;
      return h("tr", null,
        h("td", null, h("a", { href: `#/runs/${r.run_id}` }, r.spec.label || (ext ? `External test on ${nameOf(r.spec.test_dataset_id)}` : nameOf(r.spec.dataset_id))),
          h("div", { class: "small muted" }, ext ? `Trained on ${nameOf(r.spec.dataset_id)}` : `${nameOf(r.spec.dataset_id)}`)),
        h("td", null, kind ? stamp(kind) : null), h("td", null, resultCell(r)),
        h("td", null, stateStamp(r.state), cancel ? h("div", null, cancel) : null), h("td", { class: "small muted", "data-label": "Started" }, fmt.when(r.created_at || r.spec.created_at)));
    });
    const jumps = h("div", { class: "row", style: "margin-bottom:12px" },
      datasets.length ? h("button", { class: "btn primary", type: "button", onclick: () => jump("new-validation") }, "New validation") : null,
      datasets.length > 1 ? h("button", { class: "btn", type: "button", onclick: () => jump("second-cohort") }, "Test on a second cohort") : null);
    listHost.replaceChildren(h("h2", null, "Runs"), jumps, h("div", { class: "tablewrap" }, h("table", { "aria-label": "Validation runs", class: "stack" },
      h("thead", null, h("tr", null, ["Run", "Data", "Result", "Status", "Started"].map((x) => h("th", null, x)))), h("tbody", null, rows))));
  }

  function drawAll() {
    top.replaceChildren(...(runs.length ? [] : [emptyState()]));
    drawList();
  }
  drawAll();
  formHost.append(buildForm(), buildExternal());
  if (ctx.query?.dataset && runs.length) jump("new-validation");  // arrived from "Validate" on the Datasets page

  const active = () => runs.some((r) => r.state === "queued" || r.state === "running");
  const refresh = () => {
    if (stopPoll) stopPoll();
    if (!active()) return;
    stopPoll = poll(async () => {
      const fresh = (await api("/runs")).runs, changed = signature(fresh) !== signature(runs);
      runs = fresh;
      if (changed) drawAll();
      else for (const r of runs) { const l = live.get(r.run_id); if (l) { l.bar.firstChild.style.width = `${Math.round((r.progress || 0) * 100)}%`; l.msg.textContent = r.message || ""; } }
      return !active();
    }, 1200, (e) => toast(e.message, "error"));
  };
  refresh();
  return () => { alive = false; if (stopPoll) stopPoll(); };
}
