import { h, fmt, stamp, note, table, toast, clear, append, KIND } from "../dom.js";
import { api } from "../api.js";
import { figure, ageRuler, rangeRows, contribBars, histogram, scatter } from "../charts.js";
import { featureName } from "../shared.js";

const b = (t) => h("b", null, t);
const pretty = featureName;
const MAX_FORM_FEATURES = 40;
const NOT_REAL = { synthetic: "This model was trained on simulated data. Its predictions show how the software behaves and mean nothing for a real person.",
  upload: "This model was trained on uploaded data that BioAge-X could not verify. Treat its predictions accordingly." };

function download(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  const a = h("a", { href: url, download: name }); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 2000);
}
// Text that a spreadsheet would run as a formula gets a leading apostrophe; the server does the same in its own files.
const csvCell = (v) => {
  if (v == null) return "";
  if (typeof v === "number") return String(v);
  let t = String(v);
  if (/^[=+\-@\t\r]/.test(t) && !/^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$/.test(t)) t = `'${t}`;
  return `"${t.replace(/"/g, '""')}"`;
};
const signedYears = (v) => (v == null || !Number.isFinite(v) ? "n/a" : `${v >= 0 ? "+" : ""}${fmt.num(v)}`);
// One box for everything the server had to say about the input, rather than a stack of boxes.
const warningBox = (list) => (!list?.length ? null : list.length === 1 ? note("warn", list[0])
  : note("warn", b("Check these before using the results."), h("ul", null, list.map((w) => h("li", null, w)))));

export async function render(root, ctx) {
  const [runRes, modRes, dsRes] = await Promise.all([api("/runs"), api("/models"), api("/datasets")]);
  const usable = runRes.runs.filter((r) => r.state === "completed" && r.artifacts.includes("model.joblib"));
  const modelName = (id) => modRes.models.find((m) => m.id === id)?.label || id;
  const dsName = (id) => dsRes.datasets.find((d) => d.id === id)?.name || id;

  root.append(h("h1", null, "Predict"), h("p", { class: "lede" }, "Estimate biological age for one person or for a whole file, using a model that a validation run has already fitted and checked."));
  if (!usable.length) {
    root.append(h("div", { class: "empty" }, h("p", { style: "margin:0" }, b("There is no model to predict with yet.")),
      h("p", null, "A model is fitted at the end of every validation run on a single dataset. Run one first, then come back here."), h("a", { class: "btn primary", href: "#/runs" }, "Go to runs")));
    return;
  }

  const body = h("div"), pick = h("select", { id: "p-run", style: "width:100%" }, usable.map((r) => {
    const s = r.summary || {};
    return h("option", { value: r.run_id }, `${r.spec.label || dsName(r.spec.dataset_id)}: ${modelName(s.best_model)}, typical error ${fmt.num(s.mae)} years`);
  }));
  const wanted = ctx.id && usable.some((r) => r.run_id === ctx.id) ? ctx.id : usable[0].run_id;
  pick.value = wanted;
  append(root, [h("div", { style: "max-width:640px;margin-bottom:6px" }, h("label", { for: "p-run", style: "display:block;font-weight:600;margin-bottom:3px" }, "Model from run"), pick),
    ctx.id && wanted !== ctx.id ? note("warn", "That run did not produce a model, so another one is shown.") : null, body]);

  let token = 0;
  async function load(runId) {
    const my = ++token;
    clear(body).append(h("p", { class: "muted", role: "status" }, "Loading the model"));
    try {
      const meta = await api(`/runs/${runId}/model`);
      if (my !== token) return;
      draw(runId, meta);
    } catch (e) { if (my === token) clear(body).append(note("bad", e.message)); }
  }
  pick.addEventListener("change", () => { history.replaceState(null, "", `#/predict/${pick.value}`); load(pick.value); });
  history.replaceState(null, "", `#/predict/${wanted}`);
  await load(wanted);

  // ----------------------------------------------------------------------------------------------
  function draw(runId, meta) {
    const feats = meta.feature_names, units = meta.feature_units || {}, rng = meta.training.feature_ranges || {}, kind = meta.dataset_kind;
    const tr = meta.training, alpha = meta.interval.alpha, cv = meta.cv_summary || {};
    const single = h("div", { role: "tabpanel" }), many = h("div", { role: "tabpanel", hidden: true });
    const tabBtn = (label, panel, selected) => h("button", { type: "button", role: "tab", "aria-selected": String(selected) }, label);
    const t1 = tabBtn("One person", single, true), t2 = tabBtn("Many people (CSV file)", many, false);
    const show = (which) => { t1.setAttribute("aria-selected", which === 1); t2.setAttribute("aria-selected", which === 2); single.hidden = which !== 1; many.hidden = which !== 2; };
    t1.addEventListener("click", () => show(1)); t2.addEventListener("click", () => show(2));
    append(clear(body), [
      h("p", { style: "margin:.8rem 0 .4rem" }, stamp(kind)),
      NOT_REAL[kind] ? note("warn", b(`${KIND[kind]}. `), NOT_REAL[kind]) : null,
      h("p", { class: "prose" }, b(meta.model_label), ` was fitted on ${fmt.int(tr.n_samples)} samples aged ${fmt.num(tr.age_min, 0)} to ${fmt.num(tr.age_max, 0)} (${dsName(meta.dataset_id)}). On samples it had not seen it was off by ${fmt.num(cv.mae)} years on average, and a ${fmt.pct(1 - alpha)} prediction interval is `, b(`±${fmt.num(meta.interval.half_width)} years`), ". ",
        h("a", { href: `#/runs/${runId}` }, "Open the validation report"), "."),
      h("div", { class: "tabs", role: "tablist" }, t1, t2), single, many]);
    drawSingle(single, runId, meta, { feats, units, rng, tr, alpha, kind });
    drawMany(many, runId, meta, { feats, kind });
  }

  // ------------------------------------------------------------------------------------ one person
  function drawSingle(host, runId, meta, { feats, units, rng, tr, alpha }) {
    if (feats.length > MAX_FORM_FEATURES) {
      host.append(h("p", { class: "prose" }, `This model uses ${fmt.int(feats.length)} measurements, too many to type by hand. Use the CSV tab: one row per person, one column per measurement.`));
      return;
    }
    const inputs = new Map(), out = h("div", { "aria-live": "polite" });
    const grid = h("div", { class: "grid2" }, feats.map((f) => {
      const r = rng[f], u = units[f] || "";
      const inp = h("input", { type: "number", step: "any", inputmode: "decimal", id: `p-${f}`, name: f });
      inputs.set(f, inp);
      return h("div", null, h("label", { for: `p-${f}` }, pretty(f), u ? h("span", null, `  ${u}`) : null), inp,
        r ? h("span", { class: "small muted" }, `Seen in training: ${+r.p01.toFixed(3)} to ${+r.p99.toFixed(3)} (typical ${Number.isFinite(r.median) ? +r.median.toFixed(3) : "n/a"})`) : null);
    }));
    const age = h("input", { type: "number", step: "any", min: 0, max: 120, id: "p-age", style: "width:7.5em" });
    const msg = h("div", { role: "alert" }), go = h("button", { class: "btn primary", type: "submit" }, "Predict biological age");
    const values = () => Object.fromEntries(feats.map((f) => { const v = inputs.get(f).value.trim(); return [f, v === "" ? null : Number(v)]; }));

    const form = h("form", { novalidate: true, onsubmit: async (e) => {
      e.preventDefault(); msg.replaceChildren(); out.replaceChildren();
      const row = values(), bad = feats.find((f) => row[f] != null && !Number.isFinite(row[f]));
      if (bad) { msg.append(note("bad", `${pretty(bad)} is not a number.`)); return; }
      if (feats.every((f) => row[f] == null)) { msg.append(note("bad", "Enter at least one measurement.")); return; }
      const a = age.value.trim() === "" ? null : Number(age.value);
      if (a != null && !(a >= 0 && a <= 120)) { msg.append(note("bad", "Chronological age must be between 0 and 120 years.")); return; }
      go.disabled = true;
      try {
        const res = await api(`/runs/${runId}/predict`, { method: "POST", body: { rows: [row], ages: a == null ? null : [a] } });
        showSingle(out, runId, res, row, a, { feats, units, rng, tr, alpha });
      } catch (err) { msg.append(note("bad", err.message)); } finally { go.disabled = false; }
    } },
      h("p", { class: "prose", style: "margin-top:0" }, "Enter the measurements you have. Anything left blank is treated as missing and replaced by the typical value from training, which makes the estimate less certain."),
      grid,
      h("div", { style: "margin:1rem 0" }, h("label", { for: "p-age", style: "font-weight:600;display:block;margin-bottom:3px" }, "Chronological age (years), optional"), age,
        h("span", { class: "small muted", style: "display:block;max-width:60ch;margin-top:3px" }, "With it, the result also shows how far the estimate is from this person's actual age.")),
      h("div", { class: "row" }, go,
        h("button", { class: "btn", type: "button", onclick: () => { for (const f of feats) if (rng[f] && Number.isFinite(rng[f].median)) inputs.get(f).value = +rng[f].median.toFixed(3); } }, "Fill with training medians"),
        h("button", { class: "btn", type: "reset", onclick: () => { out.replaceChildren(); msg.replaceChildren(); } }, "Clear")));
    host.append(form, msg, out);
  }

  async function showSingle(out, runId, res, row, age, { feats, units, rng, tr, alpha }) {
    const p = res.predictions[0], lo = p.lower, hi = p.upper, hasInt = Number.isFinite(lo) && Number.isFinite(hi), kids = [];
    kids.push(h("h2", null, "Result"));
    if (res.warnings?.length) kids.push(warningBox(res.warnings));
    if (!p.plausible_prediction) kids.push(note("bad", b("This result does not make sense. "), "The predicted age is outside 0 to 130 years, so the values are not what the model expects. Check the units."));
    if (p.n_features_outside_training_range > 0) kids.push(note("warn", b("Outside the training range. "), `${p.n_features_outside_training_range} value${p.n_features_outside_training_range > 1 ? "s are" : " is"} beyond anything the model saw in training, so the prediction may be unreliable. Check the units.`));
    const figs = [["Predicted biological age", [fmt.num(p.predicted_age), h("small", null, " years")]]];
    if (hasInt) figs.push([`${fmt.pct(1 - alpha)} prediction interval`, `${fmt.num(lo)} to ${fmt.num(hi)}`]);
    if (age != null) figs.push(["Predicted minus actual age", [signedYears(p.acceleration_raw), h("small", null, " years")]], ["Age-adjusted acceleration", [signedYears(p.acceleration_residual), h("small", null, " years")]]);
    kids.push(h("dl", { class: "figs" }, figs.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v)))));
    if (hasInt) kids.push(figure(1, ageRuler({ predicted: p.predicted_age, lower: lo, upper: hi, age, trainMin: tr.age_min, trainMax: tr.age_max, alpha }),
      `The dot is the model's estimate and the bar is the ${fmt.pct(1 - alpha)} prediction interval: in validation, that share of unseen people had a true age inside an interval of this width.`));
    else kids.push(note("info", "No prediction interval is stored for this model."));
    if (age != null) kids.push(h("p", { class: "small muted", style: "max-width:70ch" }, "Age-adjusted acceleration is measured from the line that relates predicted to actual age in validation, so it does not simply grow with age. It is a statistical quantity about the model, not a diagnosis."));
    const items = feats.filter((f) => rng[f] && Number.isFinite(rng[f].median)).map((f) => ({ label: pretty(f), unit: units[f] || "", value: row[f] == null ? NaN : row[f], min: rng[f].min, p01: rng[f].p01, median: rng[f].median, p99: rng[f].p99, max: rng[f].max }));
    if (items.length) {
      const position = (it) => !Number.isFinite(it.value) ? "Missing, replaced by the median" : it.value > it.max ? "Above the training range" : it.value < it.min ? "Below the training range"
        : it.value > it.p99 || it.value < it.p01 ? "In the outer 2%" : "Within the middle 98%";
      const twin = table(["Measurement", "Your value", "Training median", "Middle 98%", "Full range", "Position"],
        items.map((it) => [it.label, Number.isFinite(it.value) ? `${+it.value.toFixed(3)} ${it.unit}`.trim() : "missing", `${+it.median.toFixed(3)}`,
          `${+it.p01.toFixed(3)} to ${+it.p99.toFixed(3)}`, `${+it.min.toFixed(3)} to ${+it.max.toFixed(3)}`, position(it)]),
        { numeric: [1, 2], stack: true, label: "Where each value sits among the training samples" });
      kids.push(figure(2, rangeRows(items), "Where each value sits among the training samples. The box holds the middle 98%, the thin line the full range and the tick the median. A red dot is outside everything seen in training.", twin));
    }
    const why = h("div"); kids.push(why);
    out.replaceChildren(...kids);
    if (!feats.some((f) => row[f] != null)) return;
    why.append(h("p", { class: "small muted", role: "status" }, "Working out which measurements mattered"));
    try {
      const ex = await api(`/runs/${runId}/explain`, { method: "POST", body: { row } });
      if (!out.contains(why)) return;
      const l = ex.local;
      const signed = (v) => `${v >= 0 ? "+" : "\u2212"}${Math.abs(v).toFixed(2)}`;
      const twin = table(["Measurement", "Value", "Effect on predicted age (years)"], [
        [`Average prediction on training samples`, "", fmt.num(l.base_value, 2)],
        ...l.contributions.map((c) => [pretty(c.feature), c.value != null ? String(+c.value.toFixed(3)) : "missing", signed(c.contribution_years)]),
        ...(Math.abs(l.remaining_features_years) > 1e-9 ? [["All other features", "", signed(l.remaining_features_years)]] : [])],
        { numeric: [1, 2], stack: true, label: "Effect of each measurement on this prediction" });
      why.replaceChildren(h("h2", null, "Why this prediction"),
        figure(3, contribBars(l, pretty), [`Starting from the average prediction on training samples (${fmt.num(l.base_value)} years), each bar shows how much one measurement pushed this estimate up or down. The bars add up to the predicted age. Method: ${l.exact ? "exact for a linear model" : "Shapley values estimated by sampling"}. This describes the model, not the causes of ageing.`], twin));
    } catch (e) { why.replaceChildren(h("p", { class: "small muted" }, `The explanation is not available: ${e.message}`)); }
  }

  // ------------------------------------------------------------------------------------ many people
  function drawMany(host, runId, meta, { feats }) {
    const file = h("input", { type: "file", id: "m-file", accept: ".csv,.tsv,.txt,text/csv" });
    const idCol = h("input", { type: "text", id: "m-id", placeholder: "Optional, e.g. SEQN" }), ageCol = h("input", { type: "text", id: "m-age", placeholder: "Optional, e.g. age" });
    const out = h("div", { "aria-live": "polite" }), msg = h("div", { role: "alert" }), go = h("button", { class: "btn primary", type: "submit" }, "Predict for every row");
    const cols = feats.length > 12 ? `${feats.slice(0, 12).join(", ")} and ${feats.length - 12} more` : feats.join(", ");
    host.append(
      h("p", { class: "prose", style: "margin-top:0" }, `The file needs a header row and one column for each of the ${fmt.int(feats.length)} measurements the model uses, named exactly as below. Other columns are ignored. Commas, semicolons or tabs can separate the columns, and decimal commas are understood.`),
      h("details", { class: "adv" }, h("summary", null, "Required columns"), h("p", { class: "small", style: "max-width:78ch" }, h("code", null, cols)),
        h("button", { class: "btn small", type: "button", onclick: () => download(`bioage-template-${runId}.csv`, `${["id", ...feats, "age"].map(csvCell).join(",")}\n`) }, "Download an empty template")),
      h("form", { class: "form", novalidate: true, onsubmit: async (e) => {
        e.preventDefault(); msg.replaceChildren(); out.replaceChildren();
        if (!file.files[0]) { msg.append(note("bad", "Choose a CSV file first.")); return; }
        go.disabled = true; go.textContent = "Predicting";
        const fd = new FormData(); fd.append("file", file.files[0]);
        if (idCol.value.trim()) fd.append("id_column", idCol.value.trim());
        if (ageCol.value.trim()) fd.append("age_column", ageCol.value.trim());
        try { showMany(out, runId, await api(`/runs/${runId}/predict-csv`, { method: "POST", form: fd }), meta); }
        catch (err) { msg.append(note("bad", err.message)); } finally { go.disabled = false; go.textContent = "Predict for every row"; }
      } },
        h("label", { for: "m-file" }, "CSV file", h("span", { class: "hint" }, "Up to 20 MB.")), file,
        h("label", { for: "m-id" }, "ID column", h("span", { class: "hint" }, "Copied to the results so you can match them to people. id, sample_id and SEQN are found automatically.")), idCol,
        h("label", { for: "m-age" }, "Age column", h("span", { class: "hint" }, "Adds age acceleration to the results. A column named age is found automatically.")), ageCol,
        h("div", { style: "grid-column:1/-1" }, go)), msg, out);
  }

  function showMany(out, runId, res, meta) {
    const rows = res.predictions, n = rows.length, hasAge = rows.some((r) => r.chronological_age != null), hasId = n > 0 && "id" in rows[0], kids = [h("h2", null, "Results")];
    const idHead = hasId ? res.id_column || "ID" : "Row", idOf = (r, i) => (hasId ? r.id ?? "" : i + 1);
    if (res.warnings?.length) kids.push(warningBox(res.warnings));
    const outside = rows.filter((r) => r.n_features_outside_training_range > 0).length, missing = rows.filter((r) => r.n_features_missing > 0).length;
    const nonsense = rows.filter((r) => !r.plausible_prediction).length;
    const pa = rows.map((r) => r.predicted_age).filter(Number.isFinite), mean = pa.reduce((x, y) => x + y, 0) / (pa.length || 1);
    const rowsOf = (k) => `${fmt.int(k)} row${k === 1 ? "" : "s"}`;
    kids.push(h("p", { class: "prose" }, `Predicted ages for `, b(rowsOf(n)), `, averaging ${fmt.num(mean)} years. `, outside ? `${rowsOf(outside)} ${outside === 1 ? "has" : "have"} at least one value outside the training range. ` : "", missing ? `${rowsOf(missing)} ${missing === 1 ? "has" : "have"} missing values, replaced by training medians.` : ""));
    if (nonsense) kids.push(note("bad", `${rowsOf(nonsense)} ${nonsense === 1 ? "has" : "have"} a predicted age outside 0 to 130 years. Check the units in those rows.`));
    let fig = 1;
    if (pa.length > 1) kids.push(figure(fig++, histogram(pa, 16, "Predicted age (years)"), "Distribution of predicted ages in the file."));
    if (hasAge) {
      const known = rows.filter((r) => r.chronological_age != null);
      kids.push(figure(fig++, scatter(known.map((r) => r.chronological_age), known.map((r) => r.predicted_age), { pointLabel: "Person in the file" }), "Predicted against the age supplied in the file."));
    }
    const head = [idHead, "Predicted age", "Interval", ...(hasAge ? ["Actual age", "Age-adjusted acceleration"] : []), "Outside range", "Missing"];
    const fmtRow = (r, i) => [String(idOf(r, i)), fmt.num(r.predicted_age), Number.isFinite(r.lower) ? `${fmt.num(r.lower)} to ${fmt.num(r.upper)}` : "n/a", ...(hasAge ? [fmt.num(r.chronological_age), signedYears(r.acceleration_residual)] : []), String(r.n_features_outside_training_range), String(r.n_features_missing)];
    kids.push(h("h3", null, n > 25 ? "First 25 rows" : "All rows"), table(head, rows.slice(0, 25).map(fmtRow), { numeric: head.map((_, i) => i).filter((i) => i !== 2 && (i !== 0 || !hasId)), label: "Predictions" }));
    const keys = ["predicted_age", "lower", "upper", ...(hasAge ? ["chronological_age", "acceleration_raw", "acceleration_residual"] : []), "n_features_outside_training_range", "n_features_missing", "n_implausible_inputs"];
    const lines = [[csvCell(hasId ? idHead : "row"), ...keys].join(","), ...rows.map((r, i) => [csvCell(idOf(r, i)), ...keys.map((k) => csvCell(Number.isFinite(r[k]) ? +r[k].toFixed(4) : r[k]))].join(","))];
    kids.push(h("button", { class: "btn", type: "button", onclick: () => download(`bioage-predictions-${runId}.csv`, `${lines.join("\n")}\n`) }, "Download all results (CSV)"));
    out.replaceChildren(...kids);
  }
}
