import { h, fmt, stamp, stateStamp, table, progress, toast, note, clear, labelBox, KIND } from "../dom.js";
import { api, poll } from "../api.js";
import { figure, errorRuler, forest, scatter, columns, histogram, hbars } from "../charts.js";
import { findingsTable, featureName, METHOD_NAMES } from "../shared.js";
import { linkageTable, nestedSection, outcomeSentence, outcomesSection, subgroupsSection } from "../outcomes.js";

const NOTE = {
  synthetic: "The numbers show that the software and the protocol work. They are not evidence about human ageing.",
  upload: "BioAge-X cannot verify where these numbers came from.",
  mixed: "One cohort is real and the other is simulated or uploaded. Treat the result as a software check, not as evidence about human ageing.",
};
const prose = (...k) => h("p", { class: "prose" }, k);
const small = (...k) => h("p", { class: "small muted", style: "max-width:78ch" }, k);
const b = (t) => h("b", null, t);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });

export async function render(root, ctx) {
  let stop = null, alive = true;
  const run0 = await api(`/runs/${ctx.id}`);
  const names = await api("/datasets").then((r) => Object.fromEntries(r.datasets.map((d) => [d.id, d.name])), () => ({}));
  run0.dataset_name = names[run0.spec.dataset_id] || run0.spec.dataset_id; run0.test_name = names[run0.spec.test_dataset_id] || run0.spec.test_dataset_id;
  document.title = `${run0.spec.label || run0.dataset_name} | BioAge-X`;
  if (run0.state === "completed") { await drawDone(root, run0); return; }
  const view = drawPending(root, run0);
  if (run0.state === "queued" || run0.state === "running") {
    stop = poll(async () => {
      const r = Object.assign(await api(`/runs/${ctx.id}`), { dataset_name: run0.dataset_name, test_name: run0.test_name });
      if (!alive) return true;
      if (r.state === "queued" || r.state === "running") { view.update(r); return false; }
      clear(root);
      if (r.state === "completed") await drawDone(root, r); else drawPending(root, r);
      return true;
    }, 900, (e) => toast(e.message, "error"));
  }
  return () => { alive = false; if (stop) stop(); };
}

function back() { return h("p", { class: "small" }, h("a", { href: "#/runs" }, "All runs")); }

// Builds the page for a run that is not finished. While it runs, update() changes only the progress text and bar so
// that buttons are never replaced under the pointer.
function drawPending(root, run) {
  const stateHost = h("p", null, stateStamp(run.state)), ext = run.spec.kind === "external", cfg = run.spec.config || {};
  const settings = ext ? `Fit on ${run.dataset_name}, tested on ${run.test_name}, using ${run.spec.model}.`
    : `${run.spec.label ? `${run.dataset_name}: ` : ""}${cfg.n_repeats} repeat${cfg.n_repeats > 1 ? "s" : ""} of ${cfg.n_splits}-fold cross-validation${cfg.models ? ` with ${cfg.models.length} model${cfg.models.length > 1 ? "s" : ""}` : ""}; ${[cfg.nested_selection && (!cfg.models || cfg.models.length > 1) ? "nested model selection" : null, cfg.outcome ? "age gaps tested against death" : null, cfg.permutation_runs ? `${cfg.permutation_runs} permutation runs` : null, cfg.stress ? "stress test" : null, cfg.ablation ? "ablation" : null].filter(Boolean).join(", ") || "no extra checks"}.`;
  root.append(back(), h("h1", null, run.spec.label || (ext ? `External test on ${run.test_name}` : `Validation of ${run.dataset_name}`)),
    h("p", { class: "lede" }, settings), h("p", { class: "small muted" }, `Run ${run.run_id}`), stateHost);
  let update = () => {};
  if (run.state === "queued" || run.state === "running") {
    const fill = h("i"), bar = h("div", { class: "bar", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100 }, fill), msg = h("p", { class: "small muted", role: "status" });
    update = (r) => { const pct = Math.round((r.progress || 0) * 100); fill.style.width = `${pct}%`; bar.setAttribute("aria-valuenow", pct); msg.textContent = `${pct}%  ${r.message || ""}`; stateHost.replaceChildren(stateStamp(r.state)); };
    update(run);
    root.append(h("div", { style: "max-width:520px" }, bar, msg),
      h("button", { class: "btn", type: "button", onclick: async (e) => { e.target.disabled = true; try { await api(`/runs/${run.run_id}/cancel`, { method: "POST" }); toast("Cancelling after the current step."); } catch (err) { toast(err.message, "error"); } } }, "Cancel run"));
  } else if (run.state === "cancelled") {
    root.append(note("info", "This run was cancelled before it finished. Nothing was saved except its settings."), h("button", { class: "btn danger", type: "button", onclick: () => del(run.run_id) }, "Delete run"));
  } else {
    root.append(note("bad", b(run.error_kind === "audit" ? "Blocked by the data check. " : "The run did not finish. "), (run.error || "No details were recorded.").replace(/^Validation blocked by the data audit:\s*/i, "")));
    if (run.error_kind === "audit") {
      const host = h("div"); root.append(host);
      api(`/runs/${run.run_id}/audit`).then((a) => host.append(h("h2", null, "Findings"), findingsTable(a.findings), small("Fix the data and add it again. The check exists to stop a model from being trained on a mistake.")), () => {});
    }
    root.append(h("p", null, h("button", { class: "btn danger", type: "button", onclick: () => del(run.run_id) }, "Delete run")));
  }
  return { update };
}

async function del(id) {
  if (!confirm("Delete this run and everything it produced? This cannot be undone.")) return;
  try { await api(`/runs/${id}`, { method: "DELETE" }); toast("Run deleted."); location.hash = "#/runs"; } catch (e) { toast(e.message, "error"); }
}


async function drawDone(root, run) {
  const rep = await api(`/runs/${run.run_id}/report`);
  if (rep.kind === "external") return drawExternal(root, run, rep);
  return drawValidation(root, run, rep);
}

// -------------------------------------------------------------------------------------------- validation
async function drawValidation(root, run, rep) {
  const ds = rep.dataset, best = rep.best_model, bm = rep.models[best], mm = bm.metrics, base = bm.baseline_mae.mean, skill = mm.skill.mean, kind = ds.kind;
  const hasModel = run.artifacts.includes("model.joblib"), hasExpl = run.artifacts.includes("explanation.json");
  const [pred, expl] = await Promise.all([api(`/runs/${run.run_id}/predictions`).catch(() => null), hasExpl ? api(`/runs/${run.run_id}/explanation`).catch(() => null) : null]);
  const title = rep.run.label || `Validation on ${ds.name}`;
  let n = 1;

  root.append(back(), h("div", { class: "sheet-head" },
    h("div", null, h("p", { style: "margin:0 0 6px" }, stamp(kind)), h("h1", null, title), h("p", { class: "lede", style: "margin-bottom:0" }, "How well can each model predict chronological age in people it has not seen?")),
    labelBox([["Run", rep.run.run_id], ["Dataset", ds.name && ds.name !== ds.id ? `${ds.name} (${ds.id})` : ds.id], ["Fingerprint", String(ds.fingerprint || "").slice(0, 16)], ["Samples", `${ds.n_samples} × ${ds.n_features} features`], ["Modality", ds.modality], ["Created", fmt.when(rep.run.created_at)], ["Software", `BioAge-X ${rep.environment.bioage || ""}`]])));
  if (NOTE[kind]) root.append(note("warn", b(`${KIND[kind]}. `), NOTE[kind]));

  const ci = mm.mae.ci95 || [null, null];
  root.append(prose("On ", b(String(ds.n_samples)), ` samples aged ${fmt.num(ds.age.min, 0)} to ${fmt.num(ds.age.max, 0)} years, the best model, `, b(bm.label), ", was off by ", b(`${fmt.num(mm.mae.mean)} years`),
    ` on average${ci[0] != null ? ` (95% CI ${fmt.num(ci[0])} to ${fmt.num(ci[1])})` : ""} when predicting chronological age for samples it had not been trained on. Always guessing the average age is off by ${fmt.num(base)} years, `,
    skill != null && skill > 0.02 ? `so the model removes ${fmt.pct(skill)} of that error.` : "so this model does not beat simply guessing the average age."));
  const sentence = outcomeSentence(rep.outcomes, best);
  if (sentence) root.append(sentence);
  root.append(figure(n++, errorRuler({ label: bm.label, mae: mm.mae.mean, lo: ci[0], hi: ci[1], baseline: base }), "Typical prediction error of the best model compared with guessing the average age for everyone. The black whisker is the 95% bootstrap interval over samples."));
  const figs = [["Typical error (MAE)", [fmt.num(mm.mae.mean), h("small", null, " years")]], ["Guess-the-average error", [fmt.num(base), h("small", null, " years")]], ["Error removed (skill)", skill != null ? fmt.pct(skill) : "n/a"], ["R²", fmt.num(mm.r2.mean, 2)]];
  if (bm.conformal) figs.push([`Held-out coverage, ${fmt.pct(1 - bm.conformal.alpha)} interval`, fmt.pct(bm.conformal.coverage_mean)]);
  root.append(h("dl", { class: "figs" }, figs.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v)))));

  const actions = h("div", { class: "row" });
  if (hasModel) actions.append(h("a", { class: "btn primary", href: `#/predict/${run.run_id}` }, "Predict with this model"));
  actions.append(h("a", { class: "btn", href: `/api/runs/${run.run_id}/report.html`, target: "_blank", rel: "noopener" }, "Open printable report"), h("a", { class: "btn", href: `/api/runs/${run.run_id}/report.html?download=1` }, "Download report"),
    h("a", { class: "btn", href: `/api/runs/${run.run_id}/predictions.csv` }, "Download predictions (CSV)"), h("button", { class: "btn danger", type: "button", onclick: () => del(run.run_id) }, "Delete run"));
  root.append(actions);
  const sections = [["audit", "Data audit"], ["accuracy", "Accuracy"], ["bias", "Bias and uncertainty"]];
  if (rep.subgroups?.columns?.length) sections.push(["subgroups", "Subgroups"]);
  if (rep.outcomes) sections.push(["outcomes", "Age gap and death"]);
  const imp = (rep.importance || {})[best];
  if (imp && imp.features?.length) sections.push(["reliance", "What the model relies on"]);
  if (rep.permutation || rep.stress || rep.ablation) sections.push(["robust", "Robustness checks"]);
  sections.push(["methods", "Methods"]);
  root.append(h("nav", { class: "index", "aria-label": "On this page" }, sections.map(([id, t]) => h("button", { class: "btn link", type: "button", onclick: () => scrollTo(id) }, t))));

  // ---- audit
  root.append(h("h2", { id: "audit" }, "Data audit before training"));
  const finds = rep.audit.findings;
  root.append(finds.length ? findingsTable(finds) : small("No problems were found. The audit checks for duplicate or constant features, features that are a copy of age, too few samples, identical samples and group structure that would leak between folds."));

  // ---- accuracy
  root.append(h("h2", { id: "accuracy" }, "Accuracy"));
  const trained = Object.keys(rep.models).filter((m) => m !== "mean").sort((x, y) => rep.models[x].metrics.mae.mean - rep.models[y].metrics.mae.mean);
  const rows = trained.map((m) => { const mt = rep.models[m].metrics; return { label: rep.models[m].label, value: mt.mae.mean, lo: mt.mae.ci95?.[0], hi: mt.mae.ci95?.[1], kind: m === best ? "best" : "model", tip: [`RMSE ${fmt.num(mt.rmse.mean, 2)}, R² ${fmt.num(mt.r2.mean, 3)}`, `Skill ${mt.skill.mean != null ? fmt.pct(mt.skill.mean, 1) : "n/a"}`] }; });
  // A formula whose error would be unfair to compare with the trained models is shown apart. PhenoAge takes age as an input;
  // reports from before 2.1 carry no flag, and PhenoAge was the only formula they could have scored.
  const scored = (rep.reference_clocks || []).filter((c) => c.metrics);
  const isRanked = (c) => (c.rankable !== undefined ? !!c.rankable : c.clock !== "phenoage");
  const whyApart = (c) => c.not_ranked_because || (c.clock === "phenoage" ? "it takes chronological age as one of its inputs" : "");
  const clocks = scored.filter(isRanked), apart = scored.filter((c) => !isRanked(c));
  for (const c of clocks) rows.push({ label: c.name, value: c.metrics.mae, lo: c.ci95?.mae?.[0], hi: c.ci95?.mae?.[1], kind: "clock", tip: ["Published formula, nothing was trained on this data"] });
  const trows = [...trained, "mean"].map((m) => { const mt = rep.models[m].metrics; return [rep.models[m].label, fmt.ci(mt.mae), fmt.num(mt.rmse.mean, 2), fmt.num(mt.r2.mean, 3), fmt.num(mt.pearson_r.mean, 3), mt.skill.mean != null ? fmt.pct(mt.skill.mean, 1) : "n/a", fmt.num(mt.calibration_slope.mean, 2), fmt.num(rep.models[m].fit_seconds_mean, 2)]; });
  for (const c of clocks) trows.push([`${c.name} (published formula)`, fmt.num(c.metrics.mae, 2), fmt.num(c.metrics.rmse, 2), fmt.num(c.metrics.r2, 3), fmt.num(c.metrics.pearson_r, 3), "n/a", fmt.num(c.metrics.calibration_slope, 2), "n/a"]);
  root.append(figure(n++, forest(rows, base), `Mean absolute error of each method, in years of age. Dots are repeat-averaged out-of-fold results and whiskers are 95% bootstrap intervals over samples.${clocks.length ? " Orange rows are published formulas applied as they are; nothing was trained on this data for them." : ""}`,
    table(["Method", "MAE [95% CI]", "RMSE", "R²", "r", "Skill", "Slope", "Fit (s)"], trows, { numeric: [1, 2, 3, 4, 5, 6, 7], bestRow: 0 })));
  if (apart.length) root.append(h("h3", null, "Reference formulas, not ranked"),
    small("These published formulas were computed on the same samples. They are kept out of the comparison above because it would not be fair to the trained models."),
    table(["Formula", "MAE (years)", "r with age", "Why it is not ranked"], apart.map((c) => [c.name, fmt.num(c.metrics.mae, 2), fmt.num(c.metrics.pearson_r, 3), `${cap(whyApart(c))}.`]), { numeric: [1, 2] }));
  for (const c of [...clocks, ...apart]) for (const cv of c.caveats || []) root.append(small(b(`${c.name}: `), cv));
  for (const c of (rep.reference_clocks || []).filter((x) => x.skipped)) root.append(small(b(`${c.name || c.clock}: `), `not run. ${c.skipped} ${c.action || ""}`));

  const binsTable = table(["Age band (years)", "Samples", "MAE", "Mean error (bias)"], bm.binned_errors.map((x) => [`${fmt.num(x.lo, 0)} to ${fmt.num(x.hi, 0)}`, x.n, fmt.num(x.mae, 2), fmt.num(x.bias, 2)]), { numeric: [1, 2, 3] });
  if (pred && pred.data[`${best}__pred`]) root.append(figure(n++, scatter(pred.data.chronological_age, pred.data[`${best}__pred`], { sampleIds: pred.data.sample_id }),
    [`Predicted against chronological age for ${bm.label}; every point is an out-of-fold prediction (averaged over repeats)${pred.truncated ? "; a random subset is drawn" : ""}. A slope below 1 means the model pulls predictions toward the average: the old are predicted younger and the young older.`], binsTable, "Show the error by age band as a table"));
  root.append(figure(n++, columns(bm.binned_errors.map((x) => ({ label: `${fmt.num(x.lo, 0)}–${fmt.num(x.hi, 0)}`, value: x.mae, n: x.n, bias: x.bias }))), "Mean absolute error within bands of chronological age. Errors are usually largest at the ends of the age range.", binsTable));

  const cmp = rep.comparisons || [];
  if (cmp.length) {
    let adjusted = false;
    const crow = cmp.map((c) => {
      const po = c.paired_oof || {}, ct = c.corrected_t_test || {};
      adjusted = adjusted || "wilcoxon_p_holm" in po || "p_value_holm" in ct;
      return [`${rep.models[c.best].label} vs ${rep.models[c.other].label}`, po.ci_low != null ? `${fmt.num(po.mae_diff_a_minus_b, 2)} [${fmt.num(po.ci_low, 2)}, ${fmt.num(po.ci_high, 2)}]` : "n/a",
        fmt.p(po.wilcoxon_p_holm ?? po.wilcoxon_p), fmt.p(ct.p_value_holm ?? ct.p_value)];
    });
    root.append(h("h3", null, "Is the best model really better than the others?"), table(["Comparison", "MAE difference (years) [95% CI]", "Wilcoxon p", "Corrected t-test p"], crow, { numeric: [1, 2, 3], stack: true }),
      small(`A negative difference favours the first model. The corrected resampled t-test (Nadeau and Bengio, 2003) accounts for training sets that overlap between folds; the Wilcoxon test treats samples as independent and is descriptive only.${adjusted ? ` p values are adjusted for the ${cmp.length} comparisons (Holm).` : ""}`));
  }
  root.append(...nestedSection(rep));

  // ---- bias and uncertainty
  root.append(h("h2", { id: "bias" }, "Bias and uncertainty"));
  const ra = pred && pred.data[`${best}__resid_accel`];
  if (ra) {
    const v = ra.filter(Number.isFinite), m = v.reduce((p, q) => p + q, 0) / v.length, sd = Math.sqrt(v.reduce((p, q) => p + (q - m) ** 2, 0) / Math.max(1, v.length - 1));
    root.append(figure(n++, histogram(ra), "Residual age acceleration: predicted age minus the value expected for that chronological age (the fitted line in Figure 3). Unlike raw acceleration, it is uncorrelated with age by construction, so it can be compared across people.",
      table(["Statistic", "Value"], [["Standard deviation (years)", fmt.num(sd, 2)], ["Raw acceleration vs age, correlation r", fmt.num(mm.age_bias_r.mean, 3)]], { numeric: [1] })));
  }
  const cf = bm.conformal;
  if (cf) {
    root.append(prose(`Prediction intervals for single samples use cross-conformal calibration. A nominal ${fmt.pct(cf.target_coverage)} interval has a half-width of `, b(`±${fmt.num(cf.half_width_deploy)} years`), ", and it covered the true age in ", b(fmt.pct(cf.coverage_mean, 1)), ` of held-out samples (fold-to-fold SD ${fmt.pct(cf.coverage_sd, 1)}). Coverage by age tercile:`),
      table(["Age band (years)", "Samples", "Coverage"], cf.coverage_by_age_tercile.map((t) => [`${fmt.num(t.age_lo, 0)} to ${fmt.num(t.age_hi, 0)}`, t.n, t.coverage != null ? fmt.pct(t.coverage, 1) : "n/a"]), { numeric: [1, 2] }), small(cf.note));
  }

  // ---- subgroups and follow-up
  root.append(...subgroupsSection(rep.subgroups));
  if (rep.outcomes) root.append(...outcomesSection(rep.outcomes, { highlight: best, nextFigure: () => n++ }));

  // ---- reliance
  if (imp && imp.features?.length) {
    root.append(h("h2", { id: "reliance" }, "What the model relies on"));
    const feats = imp.features.slice(0, 12), dirs = { 1: "raises predicted age", "-1": "lowers predicted age", 0: "unstable sign" };
    root.append(figure(n++, hbars(feats.map((f) => ({ label: featureName(f.name), value: f.importance })), { xlabel: cap(imp.unit) }), `${cap(imp.method)}. This describes the fitted model, not causes of ageing.`,
      table(["Feature", "Importance", "Selected in folds", "Direction"], feats.map((f) => [featureName(f.name), fmt.num(f.importance, 3), f.selection_frequency != null ? fmt.pct(f.selection_frequency) : "n/a", dirs[f.sign] || "n/a"]), { numeric: [1, 2] })));
    const g = expl?.summary?.global?.slice(0, 12);
    if (g?.length) root.append(figure(n++, hbars(g.map((r) => ({ label: featureName(r.feature), value: r.mean_abs_years })), { xlabel: "Mean absolute attribution (years of predicted age)" }),
      [`Attributions of the final model fitted on all samples: `, b(METHOD_NAMES[expl.summary.method] || expl.summary.method), expl.summary.exact ? ". " : ", so they carry sampling error (standard errors are in the downloadable explanation file). ", "Each sample's attributions add up to its prediction minus the base value."],
      table(["Feature", "Mean |attribution| (years)", "Mean signed (years)", "Direction"], g.map((r) => [featureName(r.feature), fmt.num(r.mean_abs_years, 3), fmt.num(r.mean_signed_years, 3), r.direction || "n/a"]), { numeric: [1, 2] })));
  }

  // ---- robustness
  if (rep.permutation || rep.stress || rep.ablation) root.append(h("h2", { id: "robust" }, "Robustness checks"));
  const pm = rep.permutation;
  if (pm) root.append(h("h3", null, "Label-permutation test"), prose(`${pm.interpretation} This was done ${pm.n_permutations} times. The best model’s real MAE is ${fmt.num(pm.observed_mae)} years; with shuffled ages the mean MAE is ${fmt.num(pm.null_mae_mean)} (skill ${fmt.pct(pm.null_skill_mean, 1)} on average, never above ${fmt.pct(pm.null_skill_max, 1)}). Permutation p = ${fmt.p(pm.p_value)}; the smallest p this many permutations can give is ${fmt.p(pm.min_possible_p)}.`));
  const st = rep.stress;
  if (st) {
    const ms = Object.keys(st), conds = Object.keys(st[ms[0]].conditions), nm = (c) => { const [k, v] = c.split("_"); return k === "noise" ? `Gaussian noise: ${+v} SD` : `Values removed: ${fmt.pct(+v)}`; };
    root.append(h("h3", null, "Noise and missing data"), table(["Condition (MAE, years)", ...ms.map((m) => rep.models[m].label)], [["Clean test data", ...ms.map((m) => fmt.num(st[m].clean_mae, 2))], ...conds.map((c) => [nm(c), ...ms.map((m) => fmt.num(st[m].conditions[c], 2))])], { numeric: ms.map((_, i) => i + 1), stack: true }),
      small("Noise is added to test samples only, in standard deviations of each feature. Removed values are filled with the training median."));
  }
  if (rep.ablation?.skipped) root.append(h("h3", null, "What happens without each feature?"), small(rep.ablation.skipped));
  if (rep.ablation?.rows?.length) root.append(h("h3", null, "What happens without each feature?"), table(["Removed", "Type", "Change in MAE (years) [95% CI]"], rep.ablation.rows.slice(0, 12).map((r) => [featureName(r.name), r.kind, `${r.delta_mae >= 0 ? "+" : ""}${fmt.num(r.delta_mae, 2)} [${r.ci95[0] >= 0 ? "+" : ""}${fmt.num(r.ci95[0], 2)}, ${r.ci95[1] >= 0 ? "+" : ""}${fmt.num(r.ci95[1], 2)}]`]), { numeric: [2] }), small(rep.ablation.note));

  // ---- methods
  const pr = rep.protocol, pv = ds.provenance || {};
  root.append(h("h2", { id: "methods" }, "Methods"), h("ul", { class: "prose" }, [
    h("li", null, b("Splitting. "), `${pr.splitting}. Every sample is predicted only by models that did not see it.`),
    h("li", null, b("Preprocessing. "), `${cap(pr.preprocessing.scope)}: missing-value handling, imputation, feature screening and scaling are fitted on the training fold only.`),
    h("li", null, b("Tuning. "), `${cap(pr.tuning)}.`), h("li", null, b("Baseline. "), `${cap(pr.baseline)}.`), h("li", null, b("Intervals. "), `${cap(pr.uncertainty)}.`),
    rep.outcomes?.results ? h("li", null, b("Follow-up. "), "Cox proportional-hazards models with Efron ties; likelihood-ratio tests; Harrell’s C with bootstrap intervals for the change; Grambsch–Therneau check of proportionality.") : null]),
    ...followUpData(rep.outcomes),
    h("h3", null, "Data provenance"), table(["Field", "Value"], [["Source", pv.source], ["Accession", pv.accession], ["URL", pv.url], ["Licence", pv.license], ["Citation", pv.citation], ["Retrieved", pv.retrieved_at], ["Processing", (pv.processing || []).join("; ")], ["Notes", (pv.notes || []).join("; ")]].filter(([, v]) => v)),
    h("h3", null, "Environment"), table(["Package", "Version"], Object.entries(rep.environment).map(([k, v]) => [k, v])),
    h("h3", null, "Configuration"), h("pre", { class: "small", style: "overflow:auto" }, JSON.stringify(pr.config, null, 1)));
}

// Where the follow-up came from, for the methods section.
function followUpData(oc) {
  const o = oc?.outcome;
  if (!o) return [];
  return [h("h3", null, "Follow-up data"), table(["Field", "Value"], [["Description", o.description], ["Time origin", o.time_origin], ["URL", o.url], ["SHA-256 of the follow-up table", o.sha256]].filter(([, v]) => v)), linkageTable(oc)];
}

// ------------------------------------------------------------------------------------------------ external
async function drawExternal(root, run, rep) {
  const tr = rep.train, te = rep.test, m = rep.metrics, base = rep.baseline_mae, ci = rep.ci95?.mae, pred = await api(`/runs/${run.run_id}/predictions`).catch(() => null);
  const modelName = await api("/models").then((r) => r.models.find((x) => x.id === rep.model)?.label || rep.model, () => rep.model);
  const title = rep.run.label || `External validation: ${te.name}`;
  root.append(back(), h("div", { class: "sheet-head" }, h("div", null, h("p", { style: "margin:0 0 6px" }, stamp(tr.kind), " ", te.kind !== tr.kind ? stamp(te.kind) : null), h("h1", null, title), h("p", { class: "lede" }, "A model fitted on one cohort, applied unchanged to another.")),
    labelBox([["Run", rep.run.run_id], ["Trained on", tr.id], ["Tested on", te.id], ["Train / test", `${rep.n_train} / ${rep.n_test} samples`], ["Features", String(rep.n_features)], ["Model", modelName], ["Created", fmt.when(rep.run.created_at)]])));
  for (const k of new Set([tr.kind, te.kind])) if (NOTE[k]) root.append(note("warn", b(`${KIND[k]}. `), NOTE[k]));
  root.append(prose("A ", b(modelName), " model fitted on ", b(tr.name), ` (${rep.n_train} samples) was applied without refitting to `, b(te.name), ` (${rep.n_test} samples). It was off by `, b(`${fmt.num(m.mae)} years`),
    ci ? ` (95% CI ${fmt.num(ci[0])} to ${fmt.num(ci[1])})` : "", ` on average. Guessing the training cohort’s average age would be off by ${fmt.num(base)} years, a skill of ${fmt.pct(m.skill)}.`));
  let n = 1;
  const sentence = outcomeSentence(rep.outcomes, rep.model);
  if (sentence) root.append(sentence);
  root.append(figure(n++, errorRuler({ label: `${modelName} on ${te.name}`, mae: m.mae, lo: ci?.[0], hi: ci?.[1], baseline: base }), "Typical error in the external cohort compared with guessing the training cohort’s average age."));
  root.append(h("dl", { class: "figs" }, [["Typical error (MAE)", [fmt.num(m.mae), h("small", null, " years")]], ["Guess-the-average error", [fmt.num(base), h("small", null, " years")]], ["Error removed (skill)", fmt.pct(m.skill)], ["R²", fmt.num(m.r2, 2)], ["Mean error (bias)", [fmt.num(m.bias), h("small", null, " years")]]].map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v)))));
  for (const w of (rep.warnings || []).filter((x) => !/simulated or uploaded/i.test(x))) root.append(note("warn", b("Warning. "), w));
  root.append(h("div", { class: "row" }, h("a", { class: "btn", href: `/api/runs/${run.run_id}/report.html`, target: "_blank", rel: "noopener" }, "Open printable report"), h("a", { class: "btn", href: `/api/runs/${run.run_id}/predictions.csv` }, "Download predictions (CSV)"), h("button", { class: "btn danger", type: "button", onclick: () => del(run.run_id) }, "Delete run")));
  root.append(h("h2", null, "Predictions in the external cohort"));
  if (pred) root.append(figure(n++, scatter(pred.data.chronological, pred.data.predicted, { sampleIds: pred.data.sample_id, pointLabel: "Sample (external cohort)" }), "Predicted against chronological age in the external cohort. The model was not refitted or recalibrated on these samples."));
  const cis = rep.ci95 || {};
  const METRICS = [["mae", "Mean absolute error (years)"], ["rmse", "Root-mean-square error (years)"], ["r2", "R\u00b2"], ["pearson_r", "Correlation with age (r)"], ["calibration_slope", "Calibration slope"], ["bias", "Mean error, predicted minus actual (years)"]];
  root.append(table(["Metric", "Value", "95% CI"], METRICS.map(([k, name]) => [name, fmt.num(m[k], 3), cis[k] ? `[${fmt.num(cis[k][0], 3)}, ${fmt.num(cis[k][1], 3)}]` : "n/a"]), { numeric: [1, 2] }));
  if (rep.outcomes) root.append(...outcomesSection(rep.outcomes, { highlight: rep.model, nextFigure: () => n++ }), ...followUpData(rep.outcomes));
  const sh = rep.shift, ar = rep.age_range;
  root.append(h("h2", null, "How different are the cohorts?"), prose(`Training ages span ${fmt.num(ar.train[0], 0)} to ${fmt.num(ar.train[1], 0)}; test ages span ${fmt.num(ar.test[0], 0)} to ${fmt.num(ar.test[1], 0)} (${fmt.pct(ar.test_fraction_outside_train_range)} of test samples are outside the training range). `,
    sh.adversarial_auc != null ? ["A classifier tells the two cohorts apart with an AUC of ", b(fmt.num(sh.adversarial_auc, 2)), " (0.5 means indistinguishable). "] : "", "The largest differences in feature means, in training standard deviations:"),
    table(["Feature", "Standardised mean difference"], sh.largest_standardised_mean_differences.map((r) => [featureName(r.feature), `${r.smd >= 0 ? "+" : ""}${fmt.num(r.smd, 2)}`]), { numeric: [1] }));
}
