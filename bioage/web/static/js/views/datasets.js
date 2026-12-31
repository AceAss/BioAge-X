import { h, fmt, stamp, progress, toast, note, table, clear } from "../dom.js";
import { api } from "../api.js";
import { waitForJob, followUpText } from "../shared.js";

const b = (t) => h("b", null, t);
const MODALITY = { clinical: "Clinical biomarkers", methylation: "DNA methylation" };
const STATUS = { ready: "Ready", not_downloaded: "Not downloaded", not_generated: "Not generated" };

export async function render(root, ctx) {
  let alive = true;
  const srcHost = h("div"), localHost = h("div"), uploadHost = h("div");
  const jobs = new Map(); // source id -> {fraction, message, error}
  const linking = new Map(); // dataset id -> the same, for mortality follow-up
  let sources = [], datasets = [];

  root.append(h("h1", null, "Datasets"),
    h("p", { class: "lede" }, "A dataset is a table of samples with a known age and the measurements to predict it from. Real cohorts come from their original public sources, simulated ones are generated here, and your own CSV files can be added."),
    srcHost, localHost, uploadHost);

  async function load() {
    [sources, datasets] = await Promise.all([api("/sources").then((r) => r.sources), api("/datasets").then((r) => r.datasets)]);
    drawSources(); drawLocal();
  }

  // -------------------------------------------------------------------------------- sources
  function getButton(s) {
    const busy = jobs.get(s.id)?.running, ready = s.status === "ready";
    const label = s.kind === "synthetic" ? (ready ? "Generate again" : "Generate") : ready ? "Download again" : "Download";
    return h("button", { class: ready ? "btn small" : "btn small primary", type: "button", disabled: busy, onclick: () => build(s, ready) }, busy ? "Working" : label);
  }
  async function build(s, refresh) {
    const st = { running: true, fraction: 0, message: "Starting", error: null };
    jobs.set(s.id, st); drawSources();
    try {
      const job = await api("/datasets/build", { method: "POST", body: { source_id: s.id, refresh } });
      await waitForJob(job.job_id, { alive: () => alive, onUpdate: (j) => { st.fraction = j.fraction || 0; st.message = j.message || ""; paintJob(s.id); } });
      jobs.delete(s.id); toast(`${s.title} is ready.`);
    } catch (e) {
      if (e?.name === "AbortError") return;
      st.running = false; st.error = e.message;
    }
    if (alive) await load();
  }
  function paintJob(id) {
    const el = srcHost.querySelector(`[data-job="${id}"]`), st = jobs.get(id);
    if (!el || !st) return;
    el.querySelector(".bar > i").style.width = `${Math.round(st.fraction * 100)}%`;
    el.querySelector(".msg").textContent = st.message;
  }
  function drawSources() {
    const rows = sources.map((s) => {
      const st = jobs.get(s.id);
      return h("tr", null,
        h("td", null, h("div", null, b(s.title), " ", stamp(s.kind)), h("div", { class: "small muted", style: "max-width:60ch" }, s.summary),
          h("details", { class: "small", style: "margin-top:4px" }, h("summary", { style: "cursor:pointer;color:var(--accent)" }, "Source and citation"),
            h("p", { style: "margin:.4rem 0;max-width:60ch" }, s.citation), s.homepage ? h("p", { style: "margin:.2rem 0" }, h("a", { href: s.homepage, target: "_blank", rel: "noopener noreferrer" }, "Original source")) : null,
            h("p", { class: "muted", style: "margin:.2rem 0" }, s.needs_network ? `Needs internet access. ${s.download}` : s.download))),
        h("td", { "data-label": "Type" }, MODALITY[s.modality] || s.modality), h("td", { "data-label": "Status" }, STATUS[s.status] || s.status),
        h("td", { style: "min-width:190px" }, st?.running ? h("div", { "data-job": s.id }, progress(st.fraction), h("div", { class: "small muted msg" }, st.message)) : getButton(s),
          st?.error ? h("div", { class: "err-detail", role: "alert" }, b("The download did not complete. "), "Check that this machine can reach the internet, then try again.",
            h("details", null, h("summary", null, "Technical detail"), st.error)) : null));
    });
    srcHost.replaceChildren(h("h2", { style: "border-top:0;padding-top:0;margin-top:1.4rem" }, "Sources"),
      h("div", { class: "tablewrap" }, h("table", { "aria-label": "Data sources", class: "stack" }, h("thead", null, h("tr", null, ["Source", "Type", "Status", ""].map((x) => h("th", null, x)))), h("tbody", null, rows))),
      h("p", { class: "small muted", style: "max-width:78ch" }, "Downloads are checked against their expected size and fingerprint, use HTTPS only, and need internet access from the machine running BioAge-X. Nothing is downloaded until you ask."));
  }

  // -------------------------------------------------------------------------------- local
  function provenance(d) {
    const p = d.provenance || {}, rows = [["Source", p.source], ["Accession", p.accession], ["URL", p.url], ["Licence", p.license], ["Citation", p.citation], ["Retrieved", p.retrieved_at], ["Processing", (p.processing || []).join(" ")], ["Notes", (p.notes || []).join(" ")],
      ["Missing values", d.missingness ? `${fmt.pct(d.missingness.overall_fraction, 1)} of cells; ${d.missingness.features_with_missing} features affected` : null],
      ["Feature groups", d.feature_groups && Object.keys(d.feature_groups).length ? Object.entries(d.feature_groups).map(([k, v]) => `${k} (${v})`).join(", ") : null],
      ["Sex", d.sex ? Object.entries(d.sex).map(([k, v]) => `${k} ${v}`).join(", ") : null], ["Fingerprint", d.fingerprint]].filter(([, v]) => v);
    return h("details", { class: "small", style: "margin-top:4px" }, h("summary", { style: "cursor:pointer;color:var(--accent)" }, "Provenance and details"),
      h("div", { class: "label", style: "border:0;padding:6px 0;background:none;min-width:0;font-size:13px;max-width:70ch" }, h("dl", null, rows.flatMap(([k, v]) => [h("dt", null, k), h("dd", null, String(v))]))));
  }
  // -------------------------------------------------------------------------------- follow-up
  async function link(d) {
    const st = { running: true, fraction: 0, message: "Starting", error: null };
    linking.set(d.id, st); drawLocal();
    try {
      const job = await api(`/datasets/${encodeURIComponent(d.id)}/outcomes`, { method: "POST", body: {} });
      await waitForJob(job.job_id, { alive: () => alive, onUpdate: (j) => {
        st.fraction = j.fraction || 0; st.message = j.message || "";
        const el = localHost.querySelector(`[data-link="${d.id}"]`);
        if (el) { el.querySelector(".bar > i").style.width = `${Math.round(st.fraction * 100)}%`; el.querySelector(".msg").textContent = st.message; }
      } });
      linking.delete(d.id); toast("Mortality follow-up linked.");
    } catch (e) {
      if (e?.name === "AbortError") return;
      st.running = false; st.error = e.message;
    }
    if (alive) await load();
  }
  function followUp(d) {
    const st = linking.get(d.id);
    if (st?.running) return h("div", { "data-link": d.id, style: "max-width:320px;margin-top:6px" }, progress(st.fraction), h("div", { class: "small muted msg", role: "status" }, st.message));
    const out = [];
    if (d.outcomes) out.push(h("div", { class: "small", style: "margin-top:4px" }, `Follow-up: ${followUpText(d.outcomes)}`));
    else if (d.mortality_linkable) out.push(h("div", { class: "row small", style: "margin-top:6px" }, h("button", { class: "btn small", type: "button", onclick: () => link(d) }, "Link mortality follow-up"),
      h("span", { class: "muted" }, "NCHS public-use files, joined by respondent number")));
    if (st?.error) out.push(h("div", { class: "err-detail", role: "alert" }, b("Follow-up was not linked. "), st.error));
    return out;
  }

  // -------------------------------------------------------------------------------- local
  function drawLocal() {
    if (!datasets.length) { localHost.replaceChildren(h("h2", null, "Your datasets"), h("p", { class: "prose" }, "Nothing here yet. Generate a simulated cohort or download a real one above, or upload a CSV file below.")); return; }
    const rows = datasets.map((d) => h("tr", null,
      h("td", null, h("div", null, b(d.name), " ", stamp(d.kind)), d.description ? h("div", { class: "small muted", style: "max-width:60ch" }, d.description) : null, followUp(d), provenance(d)),
      h("td", { "data-label": "Type" }, MODALITY[d.modality] || d.modality), h("td", { class: "n", "data-label": "Samples" }, fmt.int(d.n_samples)), h("td", { class: "n", "data-label": "Features" }, fmt.int(d.n_features)),
      h("td", { class: "n nw", "data-label": "Ages" }, d.age ? `${fmt.num(d.age.min, 0)} to ${fmt.num(d.age.max, 0)}` : "n/a"), h("td", { class: "small muted", "data-label": "Added" }, fmt.when(d.created_at)),
      h("td", null, h("div", { class: "row", style: "flex-wrap:nowrap" }, h("a", { class: "btn small primary", href: `#/runs?dataset=${encodeURIComponent(d.id)}` }, "Validate"),
        h("button", { class: "btn small danger", type: "button", onclick: () => remove(d) }, "Delete")))));
    localHost.replaceChildren(h("h2", null, "Your datasets"), h("div", { class: "tablewrap" }, h("table", { "aria-label": "Local datasets", class: "stack" },
      h("thead", null, h("tr", null, [["Dataset"], ["Type"], ["Samples", 1], ["Features", 1], ["Ages", 1], ["Added"], [""]].map(([t, n]) => h("th", { class: n ? "n" : "" }, t)))), h("tbody", null, rows))));
  }
  async function remove(d) {
    if (!confirm(`Delete "${d.name}" from this machine? Runs that used it keep their reports. Downloaded data can be fetched again.`)) return;
    try { await api(`/datasets/${encodeURIComponent(d.id)}`, { method: "DELETE" }); toast("Dataset deleted."); await load(); } catch (e) { toast(e.message, "error"); }
  }

  // -------------------------------------------------------------------------------- upload
  function drawUpload() {
    const file = h("input", { type: "file", id: "u-file", accept: ".csv,text/csv", required: true });
    const name = h("input", { type: "text", id: "u-name", maxlength: 80, placeholder: "e.g. Clinic pilot, 2024", style: "width:100%" });
    const age = h("input", { type: "text", id: "u-age", value: "age" }), sid = h("input", { type: "text", id: "u-id", placeholder: "Optional" }), sex = h("input", { type: "text", id: "u-sex", placeholder: "Optional" }), grp = h("input", { type: "text", id: "u-grp", placeholder: "Optional" });
    const mod = h("select", { id: "u-mod" }, h("option", { value: "" }, "Detect automatically"), h("option", { value: "clinical" }, "Clinical biomarkers"), h("option", { value: "methylation" }, "DNA methylation"));
    const fu = h("input", { type: "text", id: "u-fu", placeholder: "Optional, e.g. months_followed" }), died = h("input", { type: "text", id: "u-died", placeholder: "Optional, e.g. died" });
    const unit = h("select", { id: "u-unit" }, h("option", { value: "months" }, "Months"), h("option", { value: "years" }, "Years"));
    const out = h("div"), btn = h("button", { class: "btn primary", type: "submit" }, "Upload dataset");
    file.addEventListener("change", () => { if (!name.value && file.files[0]) name.value = file.files[0].name.replace(/\.csv$/i, "").replace(/[_-]+/g, " ").slice(0, 80); });
    const form = h("form", { class: "form", onsubmit: async (e) => {
      e.preventDefault(); out.replaceChildren();
      if (!file.files[0]) { out.append(note("bad", "Choose a CSV file first.")); return; }
      btn.disabled = true; btn.textContent = "Uploading";
      const fd = new FormData(); fd.append("file", file.files[0]); fd.append("name", name.value.trim());
      for (const [k, el] of [["age_column", age], ["id_column", sid], ["sex_column", sex], ["group_column", grp], ["modality", mod], ["followup_column", fu], ["event_column", died]]) if (el.value.trim()) fd.append(k, el.value.trim());
      if (fu.value.trim() || died.value.trim()) fd.append("followup_unit", unit.value);
      try {
        const r = await api("/datasets/upload", { method: "POST", form: fd }), notes = r.dataset.provenance?.notes || [];
        out.append(note("info", b(`${r.dataset.name} was added. `), `${fmt.int(r.dataset.n_samples)} samples and ${fmt.int(r.dataset.n_features)} features. `, r.dataset.outcomes ? `Follow-up: ${followUpText(r.dataset.outcomes)}. ` : "", h("a", { href: `#/runs?dataset=${encodeURIComponent(r.dataset.id)}` }, "Validate it"), ".",
          notes.length ? h("div", { class: "small", style: "margin-top:6px" }, notes.join(" ")) : null));
        form.reset(); age.value = "age"; await load();
      } catch (err) { out.append(note("bad", err.message)); } finally { btn.disabled = false; btn.textContent = "Upload dataset"; }
    } },
      h("label", { for: "u-file" }, "CSV file", h("span", { class: "hint" }, "One row per sample, a header row, up to 100 MB.")), file,
      h("label", { for: "u-name" }, "Name", h("span", { class: "hint" }, "How the dataset is listed.")), name,
      h("label", { for: "u-age" }, "Age column", h("span", { class: "hint" }, "Chronological age in years.")), age,
      h("label", { for: "u-id" }, "Sample ID column", h("span", { class: "hint" }, "Optional. Columns named id or SEQN are found on their own and are never used to predict.")), sid,
      h("label", { for: "u-sex" }, "Sex column"), sex,
      h("label", { for: "u-grp" }, "Group column", h("span", { class: "hint" }, "Rows from the same person share a value, so they stay in the same fold.")), grp,
      h("label", { for: "u-mod" }, "Data type"), mod,
      h("div", { style: "grid-column:1/-1" }, h("details", { class: "adv" }, h("summary", null, "Follow-up, to test the age gap against death (optional)"),
        h("div", { class: "form", style: "margin-top:12px" },
          h("label", { for: "u-fu" }, "Follow-up time column", h("span", { class: "hint" }, "How long each person was followed.")), fu,
          h("label", { for: "u-died" }, "Death column", h("span", { class: "hint" }, "1 or 0, yes or no, dead or alive.")), died,
          h("label", { for: "u-unit" }, "Time unit"), unit),
        h("p", { class: "small muted", style: "max-width:70ch" }, "Give both columns or neither. They are kept out of the measurements, and a person missing either is left out of the follow-up analysis only."))),
      h("div", { style: "grid-column:1/-1" }, btn));
    uploadHost.replaceChildren(h("h2", null, "Add your own data"),
      h("p", { class: "prose" }, "Every other column must be a numeric measurement. Rows without a numeric age are dropped and counted. Uploaded data is labelled as uploaded, because BioAge-X cannot check where the numbers came from; ", b("it is audited before any model is trained on it"), "."),
      form, out);
  }

  drawUpload();
  await load();
  return () => { alive = false; };
}
