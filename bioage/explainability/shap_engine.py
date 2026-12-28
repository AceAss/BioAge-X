"""Feature attributions in years of predicted age, with the method always stated.

Three methods, chosen automatically and reported in every result:

``linear_exact``
    For models that are linear in the preprocessed features (ridge, elastic net). With independent features the
    Shapley value of feature j is ``w_j * (z_j - mean(z_j))`` and the base value is the mean prediction on the
    background sample (Lundberg & Lee 2017, linear case). This is exact, not an approximation.
``shap_tree``
    ``shap.TreeExplainer`` with interventional perturbation, used only if the optional ``shap`` package is
    installed and the model is a supported tree ensemble.
``sampling_shapley``
    Monte-Carlo permutation estimate of interventional Shapley values for any model (antithetic orderings, a shared
    random background sample). Unbiased; its sampling error is reported as a standard error per attribution. The
    attributions of every row add up exactly to ``prediction - base_value`` whichever method produced them.

Attributions are marginal ("interventional") and treat features as independent; correlated features share credit
in a way that depends on the background distribution. They describe the fitted model, not causal effects on ageing.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# Short, general descriptions for a few well-known ageing loci (educational annotation only).
GENE_ANNOTATIONS = {
    "ELOVL2": "Very long-chain fatty acid elongation. Hallmark Horvath epigenetic clock locus.",
    "FHL2": "Four and a half LIM domains 2. Structural/transcriptional co-regulator associated with vascular aging.",
    "CDKN2A": "Cyclin-dependent kinase inhibitor 2A (p16INK4a). Driver of cellular senescence and cell-cycle arrest.",
    "TP53": "Tumor suppressor p53. Regulator of DNA damage response, apoptosis, and cellular senescence.",
    "SIRT1": "NAD-dependent deacetylase sirtuin-1. Linked to mitochondrial biogenesis and longevity pathways.",
    "IL6": "Interleukin-6. Pro-inflammatory cytokine in the senescence-associated secretory phenotype.",
    "TNF": "Tumor necrosis factor. Mediator of chronic low-grade systemic inflammation.",
    "FOXO3": "Forkhead box O3. Longevity-associated transcription factor regulating stress resistance and autophagy.",
    "MTOR": "Mechanistic target of rapamycin. Nutrient sensor with roles in aging phenotypes.",
    "TERT": "Telomerase reverse transcriptase. Maintains telomeres; expression declines with replicative age.",
    "GDF15": "Growth differentiation factor 15. Circulating marker elevated in mitochondrial stress and aging.",
    "KLOTHO": "Anti-aging humoral factor regulating insulin/IGF-1 signalling.",
}

OTHER = "other features"

# Largest |sum(attributions) + base - prediction|, in years, that counts as "adds up". See Explanation.efficiency_tolerance.
EXACT_EFFICIENCY_TOLERANCE = 1e-8
TREE_SHAP_EFFICIENCY_TOLERANCE = 1e-3


@dataclass
class Explanation:
    method: str
    exact: bool
    base_value: float
    values: np.ndarray                    # n_rows x n_names, years of predicted age
    feature_names: List[str]              # may end with an aggregate "other features" column
    raw: pd.DataFrame                     # raw input values of the explained rows
    predictions: np.ndarray
    sample_ids: List[str]
    standard_errors: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)

    @property
    def efficiency_error(self) -> float:
        """max |sum(attributions) + base - prediction| over rows, in years.

        Zero up to double-precision rounding for ``linear_exact`` and ``sampling_shapley``. ``shap_tree`` runs in float32 inside
        the shap library, so its sum matches the model output only to float32 rounding; see ``efficiency_tolerance``.
        """
        return float(np.max(np.abs(self.values.sum(axis=1) + self.base_value - self.predictions)))

    @property
    def efficiency_tolerance(self) -> float:
        """The largest efficiency error, in years, that counts as correct for this method.

        1e-8 where the arithmetic is double precision. For TreeSHAP 1e-3 years (about nine hours), roughly twenty times the
        largest error seen so far (5.4e-5 years, XGBoost with shap 0.54 on Windows) and far below anything that matters for an age.
        """
        return TREE_SHAP_EFFICIENCY_TOLERANCE if self.method == "shap_tree" else EXACT_EFFICIENCY_TOLERANCE

    @property
    def is_efficient(self) -> bool:
        return self.efficiency_error <= self.efficiency_tolerance

    def global_importance(self, top_k: int = 20) -> List[Dict[str, Any]]:
        mean_abs = np.abs(self.values).mean(axis=0)
        out = []
        for j in np.argsort(-mean_abs, kind="stable"):
            name = self.feature_names[j]
            if name.startswith(OTHER):
                continue
            direction = None
            if name in self.raw.columns and self.values.shape[0] > 2:
                x = self.raw[name].to_numpy(dtype=float)
                ok = np.isfinite(x)
                if ok.sum() > 2 and np.std(x[ok]) > 0 and np.std(self.values[ok, j]) > 0:
                    r = float(np.corrcoef(x[ok], self.values[ok, j])[0, 1])
                    direction = "higher values raise predicted age" if r > 0.1 else (
                        "higher values lower predicted age" if r < -0.1 else "mixed / non-monotonic")
            out.append({"feature": name, "mean_abs_years": float(mean_abs[j]),
                        "mean_signed_years": float(self.values[:, j].mean()), "direction": direction,
                        "note": GENE_ANNOTATIONS.get(name.split("_")[-1].upper())})
            if len(out) >= top_k:
                break
        return out

    def local(self, i: int = 0, top_k: int = 10) -> Dict[str, Any]:
        phi = self.values[i]
        order = np.argsort(-np.abs(phi), kind="stable")[:top_k]
        shown = [{"feature": self.feature_names[j], "contribution_years": float(phi[j]),
                  "value": (float(self.raw[self.feature_names[j]].iloc[i]) if self.feature_names[j] in self.raw.columns else None),
                  "se": (float(self.standard_errors[i, j]) if self.standard_errors is not None else None)} for j in order]
        rest = float(phi.sum() - sum(c["contribution_years"] for c in shown))
        return {"sample_id": self.sample_ids[i], "method": self.method, "exact": self.exact,
                "base_value": float(self.base_value), "prediction": float(self.predictions[i]),
                "contributions": shown, "remaining_features_years": rest}

    def to_dict(self, top_k: int = 20, local_rows: int = 5) -> Dict[str, Any]:
        return {"method": self.method, "exact": self.exact, "base_value": float(self.base_value),
                "n_rows": int(self.values.shape[0]), "max_efficiency_error": self.efficiency_error,
                "efficiency_tolerance": self.efficiency_tolerance,
                "notes": self.notes, "global": self.global_importance(top_k),
                "local": [self.local(i) for i in range(min(local_rows, self.values.shape[0]))]}


# ------------------------------------------------------------------------------------------- methods
def sampling_shapley(f: Callable[[np.ndarray], np.ndarray], Z: np.ndarray, Zbg: np.ndarray,
                     groups: Sequence[np.ndarray], n_permutations: int = 40, seed: int = 0):
    """Monte-Carlo interventional Shapley values for the feature groups ``groups`` (column index arrays).

    Returns (phi, standard_error, base_value) with ``phi.sum(1) + base == f(Z)`` for every row.
    """
    rng = np.random.default_rng(seed)
    n, p = Z.shape
    G = len(groups)
    T = max(2, n_permutations + (n_permutations % 2))
    half = T // 2
    pick = rng.choice(len(Zbg), size=half, replace=len(Zbg) < half)
    B = np.concatenate([Zbg[pick], Zbg[pick]])                     # antithetic pairs share a background row
    base = float(np.mean(f(B)))
    # orderings: one random order per (row, pair) and its reverse
    o_half = np.stack([[rng.permutation(G) for _ in range(half)] for _ in range(n)]) if G > 1 else np.zeros((n, half, 1), dtype=int)
    orders = np.concatenate([o_half, o_half[:, :, ::-1]], axis=1)  # n x T x G
    R = n * T
    cur = np.repeat(B[None, :, :], n, axis=0).reshape(R, p).copy()
    Xrep = np.repeat(Z, T, axis=0)
    flat = orders.reshape(R, G)
    prev = f(cur)
    contrib = np.zeros((R, G))
    rows_all = np.arange(R)
    for k in range(G):
        gk = flat[:, k]
        for g in range(G):
            sel = np.flatnonzero(gk == g)
            if sel.size:
                cols = groups[g]
                cur[np.ix_(sel, cols)] = Xrep[np.ix_(sel, cols)]
        now = f(cur)
        contrib[rows_all, gk] = now - prev
        prev = now
    contrib = contrib.reshape(n, T, G)
    # average within antithetic pairs first so the standard error reflects independent draws
    pair = 0.5 * (contrib[:, :half, :] + contrib[:, half:, :])
    phi = pair.mean(axis=1)
    se = pair.std(axis=1, ddof=1) / np.sqrt(half) if half > 1 else np.full_like(phi, np.nan)
    return phi, se, base


def _tree_shap(model, Zbg: np.ndarray, Z: np.ndarray):
    import shap  # optional dependency; only reached when installed

    explainer = shap.TreeExplainer(model, data=Zbg, feature_perturbation="interventional")
    phi = np.asarray(explainer.shap_values(Z, check_additivity=False))
    return phi, float(np.ravel(explainer.expected_value)[0])


def _is_linear(model) -> bool:
    return hasattr(model, "coef_") and hasattr(model, "intercept_")


def _is_shap_tree(model) -> bool:
    mod = type(model).__module__
    return type(model).__name__ in ("RandomForestRegressor", "GradientBoostingRegressor", "ExtraTreesRegressor",
                                    "XGBRegressor") or mod.startswith("xgboost")


def _group_top(phi: np.ndarray, names: List[str], max_features: int):
    """Keep the ``max_features`` largest mean-|phi| columns and sum the rest into one aggregate column."""
    p = phi.shape[1]
    if p <= max_features:
        return phi, names, None
    keep = np.sort(np.argsort(-np.abs(phi).mean(axis=0), kind="stable")[:max_features])
    rest = np.setdiff1d(np.arange(p), keep)
    out = np.concatenate([phi[:, keep], phi[:, rest].sum(axis=1, keepdims=True)], axis=1)
    return out, [names[j] for j in keep] + [f"{OTHER} ({rest.size})"], (keep, rest)


def explain_pipeline(pipe, background: pd.DataFrame, rows: pd.DataFrame, *, method: str = "auto",
                     max_features: int = 30, n_permutations: int = 40, max_background: int = 100,
                     seed: int = 0) -> Explanation:
    """Explain ``pipe`` (FoldPreprocessor -> estimator) for ``rows`` relative to ``background`` (raw feature frames)."""
    if method not in ("auto", "linear_exact", "shap_tree", "sampling_shapley"):
        raise ValueError(f"Unknown method {method!r}.")
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = [str(n) for n in prep.get_feature_names_out()]
    rng = np.random.default_rng(seed)
    if len(background) > max_background:
        background = background.iloc[rng.permutation(len(background))[:max_background]]
    Zbg, Z = prep.transform(background), prep.transform(rows)
    preds = np.asarray(pipe.predict(rows), dtype=float)
    notes: List[str] = ["Attributions are in years of predicted age and are marginal (interventional); they describe the model, not causal effects."]
    if prep.describe().get("log_transformed"):
        notes.append("Features " + ", ".join(prep.describe()["log_transformed"]) + " enter the model on a natural-log scale.")

    chosen = method
    if method == "auto":
        chosen = "linear_exact" if _is_linear(model) else (
            "shap_tree" if (_is_shap_tree(model) and importlib.util.find_spec("shap") is not None) else "sampling_shapley")
    if chosen == "linear_exact" and not _is_linear(model):
        raise ValueError("linear_exact requires a linear model.")

    se = None
    exact = False
    if chosen == "linear_exact":
        coef = np.asarray(model.coef_, dtype=float).ravel()
        phi = (Z - Zbg.mean(axis=0)) * coef
        base = float(np.asarray(model.predict(Zbg)).mean())
        exact = True
    elif chosen == "shap_tree":
        try:
            phi, base = _tree_shap(model, Zbg, Z)
        except Exception as exc:  # noqa: BLE001 - any failure falls back to the model-agnostic estimator
            notes.append(f"shap.TreeExplainer failed ({type(exc).__name__}); used sampling Shapley instead.")
            chosen = "sampling_shapley"
    if chosen == "sampling_shapley":
        p = Z.shape[1]
        if p > max_features:
            imp = getattr(model, "feature_importances_", None)
            score = np.asarray(imp, dtype=float) if imp is not None else np.abs(
                [np.corrcoef(Zbg[:, j], model.predict(Zbg))[0, 1] if np.std(Zbg[:, j]) > 0 else 0.0 for j in range(p)])
            top = np.sort(np.argsort(-np.nan_to_num(score), kind="stable")[:max_features])
            rest = np.setdiff1d(np.arange(p), top)
            groups = [np.array([j]) for j in top] + [rest]
            gnames = [names[j] for j in top] + [f"{OTHER} ({rest.size})"]
            notes.append(f"Sampling was restricted to the {max_features} most important features; the other {rest.size} are one group.")
        else:
            groups, gnames = [np.array([j]) for j in range(p)], names
        phi, se, base = sampling_shapley(lambda a: np.asarray(model.predict(a), dtype=float), Z, Zbg, groups, n_permutations, seed)
        names_out = gnames
        notes.append(f"Monte-Carlo estimate from {n_permutations} permutations per row; see standard errors.")
        values, final_names = phi, names_out
    else:
        values, final_names, grouped = _group_top(phi, names, max_features)
        if grouped is not None and se is not None:
            se = None

    raw = rows.copy()
    raw.columns = [str(c) for c in raw.columns]
    return Explanation(method=chosen, exact=exact, base_value=float(base), values=np.asarray(values, dtype=float),
                       feature_names=list(final_names), raw=raw, predictions=preds,
                       sample_ids=[str(i) for i in rows.index], standard_errors=se, notes=notes)
