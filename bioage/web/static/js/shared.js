// Helpers used by more than one view.
import { h, fmt, table } from "./dom.js";
import { api, poll } from "./api.js";

export const SEVERITY = { critical: "Blocks the run", warning: "Warning", info: "Note" };

export function findingsTable(findings) {
  const order = { critical: 0, warning: 1, info: 2 };
  const rows = [...findings].sort((a, b) => (order[a.severity] ?? 3) - (order[b.severity] ?? 3));
  return table(["Severity", "Finding"], rows.map((f) => [h("span", { class: `sev ${f.severity}` }, SEVERITY[f.severity] || f.severity), f.message]));
}

// Resolves with the finished job; rejects with the job's error. `alive()` lets a view stop the wait when the person navigates away.
export function waitForJob(jobId, { onUpdate, alive = () => true } = {}) {
  return new Promise((resolve, reject) => {
    poll(async () => {
      if (!alive()) { reject(Object.assign(new Error("Stopped"), { name: "AbortError" })); return true; }
      const j = await api(`/jobs/${jobId}`);
      if (onUpdate) onUpdate(j);
      if (j.state === "completed") { resolve(j); return true; }
      if (j.state === "failed") { reject(new Error(j.error || "The build failed.")); return true; }
      return false;
    }, 700, reject);
  });
}

// "4,321 people followed (median 2.3 years), 87 deaths" for a dataset that has follow-up.
export const followUpText = (o) => `${fmt.int(o.n_with_follow_up)} people followed (median ${fmt.num(o.median_follow_up_years)} years), ${fmt.int(o.n_events)} deaths${o.type === "simulated" ? ", simulated" : o.type === "linked_mortality" ? ", NCHS linked mortality" : ""}`;

export const KIND_SHORT = { real: "real cohort", synthetic: "simulated", upload: "uploaded" };
export const datasetLabel = (d) => `${d.name}: ${d.n_samples != null ? d.n_samples.toLocaleString() : "?"} samples${d.kind !== "real" ? `, ${KIND_SHORT[d.kind] || d.kind}` : ""}`;

// The one-click first run: a simulated clinical cohort, validated with a short but complete protocol.
export const QUICK_CONFIG = { n_repeats: 2, n_bootstrap: 200, permutation_runs: 20, stress: true, ablation: false, outcome: "mortality" };

// Readable names for the nine standard blood biomarkers. Anything else (probe ids, uploaded column names) is shown as it is.
const FEATURE_NAMES = { albumin_g_L: "Albumin", creatinine_umol_L: "Creatinine", glucose_mmol_L: "Glucose", crp_mg_dL: "C-reactive protein", lymphocyte_pct: "Lymphocyte %",
  mcv_fL: "Mean cell volume", rdw_pct: "Red cell width (RDW)", alp_U_L: "Alkaline phosphatase", wbc_10e3_uL: "White blood cells" };
export const featureName = (n) => FEATURE_NAMES[n] || n;

export const METHOD_NAMES = { linear_exact: "exact linear attributions", shap_tree: "SHAP TreeExplainer", sampling_shapley: "Shapley values estimated by sampling" };
